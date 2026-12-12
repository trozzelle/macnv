/*
 * test_macnv_libcublas.c — Offline ASan/UBSan unit tests for libcublas.c
 * against an in-process mock AF_UNIX Wire v3 server.
 *
 * SPDX-License-Identifier: MIT
 */
#define _POSIX_C_SOURCE 200809L

#include "macnv/cublas_v2.h"
#include "macnv/cuda_driver.h"
#include "macnv/wire.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* In-process mock Wire v3 server                                            */
/* ------------------------------------------------------------------------- */

#define MAX_MOCK_ALLOCS 32u
#define MAX_MOCK_KERNELS 64u
#define MAX_MOCK_LAUNCHES 256u

struct mock_alloc {
	uint64_t devptr;
	size_t size;
	uint8_t *buf;
	bool in_use;
};

struct mock_kernel_desc {
	uint64_t kernel_id;
	char name[64];
	bool in_use;
};

struct mock_launch_rec {
	char kernel_name[64];
	uint64_t stream_id;
	uint32_t gx;
	uint32_t gy;
	uint32_t gz;
	uint32_t bx;
	uint32_t by;
	uint32_t bz;
	uint32_t dyn_smem;
	uint32_t params_len;
	uint8_t params[256];
};

struct mock_server {
	int listen_fd;
	char sock_path[108];
	pthread_t tid;
	pthread_mutex_t mu;
	struct mock_alloc allocs[MAX_MOCK_ALLOCS];
	uint64_t next_devptr;
	uint64_t next_handle;
	uint64_t next_kernel_id;

	struct mock_kernel_desc kernels[MAX_MOCK_KERNELS];
	struct mock_launch_rec launches[MAX_MOCK_LAUNCHES];
	uint32_t num_launches;

	uint32_t module_load_calls;
	uint32_t get_kernel_calls;
	uint32_t malloc_calls;
	uint32_t free_calls;
	uint32_t memset_calls;
	uint32_t dtoh_calls;
};

static struct mock_alloc *find_alloc(struct mock_server *s, uint64_t ptr, size_t len, size_t *off)
{
	for (size_t i = 0; i < MAX_MOCK_ALLOCS; ++i) {
		if (!s->allocs[i].in_use)
			continue;
		if (ptr >= s->allocs[i].devptr &&
		    ptr - s->allocs[i].devptr + len <= s->allocs[i].size) {
			*off = (size_t)(ptr - s->allocs[i].devptr);
			return &s->allocs[i];
		}
	}
	return NULL;
}

static const char *find_kernel_name(const struct mock_server *s, uint64_t kernel_id)
{
	for (size_t i = 0; i < MAX_MOCK_KERNELS; ++i) {
		if (s->kernels[i].in_use && s->kernels[i].kernel_id == kernel_id)
			return s->kernels[i].name;
	}
	return "<unknown>";
}

static uint64_t register_kernel_name(struct mock_server *s, const char *name)
{
	for (size_t i = 0; i < MAX_MOCK_KERNELS; ++i) {
		if (s->kernels[i].in_use && strcmp(s->kernels[i].name, name) == 0)
			return s->kernels[i].kernel_id;
	}
	for (size_t i = 0; i < MAX_MOCK_KERNELS; ++i) {
		if (!s->kernels[i].in_use) {
			s->kernels[i].in_use = true;
			s->kernels[i].kernel_id = s->next_kernel_id++;
			snprintf(s->kernels[i].name, sizeof(s->kernels[i].name), "%s", name);
			return s->kernels[i].kernel_id;
		}
	}
	return 0;
}

static int send_reply(int fd, uint16_t op, uint32_t req_id, int32_t status, const void *payload,
                      uint32_t payload_len)
{
	struct macnv_msg_hdr hdr = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = op,
		.flags = 0u,
		.req_id = req_id,
		.payload_len = payload_len,
		.status = status,
	};
	return macnv_wire_send(fd, &hdr, payload, NULL, 0u);
}

static void *mock_server_thread(void *arg)
{
	struct mock_server *s = (struct mock_server *)arg;
	int cfd = accept(s->listen_fd, NULL, NULL);
	if (cfd < 0)
		return NULL;

	for (;;) {
		struct macnv_msg_hdr hdr;
		uint8_t *payload = NULL;
		int rc = macnv_wire_recv(cfd, &hdr, &payload, NULL, NULL, 0u);
		if (rc != 0)
			break;

		pthread_mutex_lock(&s->mu);
		switch (hdr.op) {
		case MACNV_OP_CUDA_INFO: {
			struct macnv_cuda_info_resp resp;
			memset(&resp, 0, sizeof(resp));
			resp.vendor_id = 0x10deu;
			resp.device_id = 0x2684u;
			resp.cc_major = 8u;
			resp.cc_minor = 9u;
			resp.sm_count = 128u;
			resp.warp_size = 32u;
			resp.max_threads_per_block = 1024u;
			resp.max_shared_per_block = 49152u;
			resp.max_shared_per_sm = 102400u;
			resp.total_mem = 24ull * 1024ull * 1024ull * 1024ull;
			snprintf(resp.name, sizeof(resp.name), "Mock RTX 4090");
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_MALLOC: {
			struct macnv_cuda_malloc_req req;
			memcpy(&req, payload, sizeof(req));
			s->malloc_calls++;
			int slot = -1;
			for (int i = 0; i < (int)MAX_MOCK_ALLOCS; ++i) {
				if (!s->allocs[i].in_use) {
					slot = i;
					break;
				}
			}
			if (slot < 0) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_ENOMEM, NULL, 0u);
				break;
			}
			uint8_t *buf = (uint8_t *)calloc(1, (size_t)req.nbytes);
			if (!buf) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_ENOMEM, NULL, 0u);
				break;
			}
			uint64_t dp = s->next_devptr;
			s->next_devptr += ((req.nbytes + 0xffffull) & ~0xffffull);
			s->allocs[slot].devptr = dp;
			s->allocs[slot].size = (size_t)req.nbytes;
			s->allocs[slot].buf = buf;
			s->allocs[slot].in_use = true;
			struct macnv_cuda_malloc_resp resp = {.devptr = dp};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_FREE: {
			struct macnv_cuda_free_req req;
			memcpy(&req, payload, sizeof(req));
			s->free_calls++;
			for (size_t i = 0; i < MAX_MOCK_ALLOCS; ++i) {
				if (s->allocs[i].in_use && s->allocs[i].devptr == req.devptr) {
					free(s->allocs[i].buf);
					s->allocs[i].buf = NULL;
					s->allocs[i].in_use = false;
					break;
				}
			}
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		}
		case MACNV_OP_CUDA_MEMCPY_HTOD: {
			struct macnv_cuda_memcpy_htod_req req;
			memcpy(&req, payload, sizeof(req));
			size_t off = 0;
			struct mock_alloc *a =
				find_alloc(s, req.dst_devptr, (size_t)req.nbytes, &off);
			if (!a) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL, 0u);
				break;
			}
			memcpy(a->buf + off, payload + sizeof(req), (size_t)req.nbytes);
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		}
		case MACNV_OP_CUDA_MEMCPY_DTOH: {
			struct macnv_cuda_memcpy_dtoh_req req;
			memcpy(&req, payload, sizeof(req));
			s->dtoh_calls++;
			size_t off = 0;
			struct mock_alloc *a =
				find_alloc(s, req.src_devptr, (size_t)req.nbytes, &off);
			if (!a) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL, 0u);
				break;
			}
			send_reply(cfd, hdr.op, hdr.req_id, 0, a->buf + off, (uint32_t)req.nbytes);
			break;
		}
		case MACNV_OP_CUDA_MEMSET: {
			struct macnv_cuda_memset_req req;
			memcpy(&req, payload, sizeof(req));
			s->memset_calls++;
			size_t off = 0;
			struct mock_alloc *a =
				find_alloc(s, req.dst_devptr, (size_t)req.nbytes, &off);
			if (!a) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL, 0u);
				break;
			}
			memset(a->buf + off, (int)(req.value & 0xffu), (size_t)req.nbytes);
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		}
		case MACNV_OP_CUDA_MODULE_LOAD: {
			s->module_load_calls++;
			struct macnv_cuda_handle_resp resp = {.handle = s->next_handle++};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_MODULE_UNLOAD:
		case MACNV_OP_CUDA_STREAM_DESTROY:
		case MACNV_OP_CUDA_STREAM_SYNC:
		case MACNV_OP_CUDA_GRAPH_BEGIN:
		case MACNV_OP_CUDA_GRAPH_DESTROY:
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		case MACNV_OP_CUDA_STREAM_CREATE:
		case MACNV_OP_CUDA_GRAPH_END: {
			struct macnv_cuda_handle_resp resp = {.handle = s->next_handle++};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_GET_KERNEL: {
			struct macnv_cuda_get_kernel_req req;
			memcpy(&req, payload, sizeof(req));
			s->get_kernel_calls++;
			char kname[64];
			size_t ncopy = req.name_len < sizeof(kname) - 1u ? req.name_len
			                                                 : sizeof(kname) - 1u;
			memcpy(kname, payload + sizeof(req), ncopy);
			kname[ncopy] = '\0';

			uint64_t kid = register_kernel_name(s, kname);
			assert(kid != 0);

			struct macnv_cuda_get_kernel_resp resp;
			memset(&resp, 0, sizeof(resp));
			resp.kernel_id = kid;
			resp.max_threads = 1024u;
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_LAUNCH: {
			assert((hdr.flags & MACNV_FLAG_NOREPLY) != 0u);
			struct macnv_cuda_launch_req req;
			memcpy(&req, payload, sizeof(req));
			if (s->num_launches < MAX_MOCK_LAUNCHES) {
				struct mock_launch_rec *rec = &s->launches[s->num_launches++];
				memset(rec, 0, sizeof(*rec));
				snprintf(rec->kernel_name, sizeof(rec->kernel_name), "%s",
				         find_kernel_name(s, req.kernel_id));
				rec->stream_id = req.stream_id;
				rec->gx = req.gx;
				rec->gy = req.gy;
				rec->gz = req.gz;
				rec->bx = req.bx;
				rec->by = req.by;
				rec->bz = req.bz;
				rec->dyn_smem = req.dyn_smem;
				rec->params_len = req.params_len;
				if (req.params_len <= sizeof(rec->params))
					memcpy(rec->params, payload + sizeof(req), req.params_len);
			}
			break;
		}
		default:
			send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_ENOSYS, NULL, 0u);
			break;
		}
		pthread_mutex_unlock(&s->mu);
		free(payload);
	}

	close(cfd);
	return NULL;
}

static void start_mock_server(struct mock_server *s)
{
	memset(s, 0, sizeof(*s));
	pthread_mutex_init(&s->mu, NULL);
	s->next_devptr = 0x100000000ull;
	s->next_handle = 100ull;
	s->next_kernel_id = 0x5000ull;

	snprintf(s->sock_path, sizeof(s->sock_path), "/tmp/test_macnv_libcublas_%d.sock",
	         (int)getpid());
	unlink(s->sock_path);

	s->listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
	assert(s->listen_fd >= 0);

	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", s->sock_path);
	assert(bind(s->listen_fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
	assert(listen(s->listen_fd, 4) == 0);

	assert(setenv("MACNV_SOCKET", s->sock_path, 1) == 0);
	assert(pthread_create(&s->tid, NULL, mock_server_thread, s) == 0);
}

static void stop_mock_server(struct mock_server *s)
{
	close(s->listen_fd);
	unlink(s->sock_path);
	pthread_mutex_lock(&s->mu);
	for (size_t i = 0; i < MAX_MOCK_ALLOCS; ++i) {
		if (s->allocs[i].in_use) {
			free(s->allocs[i].buf);
			s->allocs[i].buf = NULL;
			s->allocs[i].in_use = false;
		}
	}
	pthread_mutex_unlock(&s->mu);
	pthread_mutex_destroy(&s->mu);
}

static void reset_launches(struct mock_server *s, CUstream stream)
{
	assert(cuStreamSynchronize(stream) == CUDA_SUCCESS);
	pthread_mutex_lock(&s->mu);
	s->num_launches = 0;
	pthread_mutex_unlock(&s->mu);
}

static struct mock_launch_rec get_launch_synced(struct mock_server *s, CUstream stream,
                                                uint32_t idx)
{
	assert(cuStreamSynchronize(stream) == CUDA_SUCCESS);
	pthread_mutex_lock(&s->mu);
	assert(idx < s->num_launches);
	struct mock_launch_rec rec = s->launches[idx];
	pthread_mutex_unlock(&s->mu);
	return rec;
}

static uint32_t get_launch_count_synced(struct mock_server *s, CUstream stream)
{
	assert(cuStreamSynchronize(stream) == CUDA_SUCCESS);
	pthread_mutex_lock(&s->mu);
	uint32_t n = s->num_launches;
	pthread_mutex_unlock(&s->mu);
	return n;
}

/* ------------------------------------------------------------------------- */
/* Dummy ELF64 cubin setup                                                   */
/* ------------------------------------------------------------------------- */

static void create_dummy_cubin(char *dir_buf, size_t dir_sz, char *cubin_path, size_t path_sz)
{
	snprintf(dir_buf, dir_sz, "/tmp/test_macnv_cubin_%d", (int)getpid());
	mkdir(dir_buf, 0755);
	snprintf(cubin_path, path_sz, "%s/gemm.sm_89.cubin", dir_buf);

	uint8_t elf64[64];
	memset(elf64, 0, sizeof(elf64));
	elf64[0] = 0x7fu;
	elf64[1] = 'E';
	elf64[2] = 'L';
	elf64[3] = 'F';
	elf64[4] = 2u;  /* ELFCLASS64 */
	elf64[5] = 1u;  /* ELFDATA2LSB */
	elf64[6] = 1u;  /* EV_CURRENT */
	elf64[16] = 2u; /* ET_EXEC */
	elf64[18] = 0xbeu;
	elf64[20] = 1u;
	elf64[52] = 64u; /* e_ehsize */

	FILE *f = fopen(cubin_path, "wb");
	assert(f != NULL);
	assert(fwrite(elf64, 1, sizeof(elf64), f) == sizeof(elf64));
	fclose(f);
}

/* ------------------------------------------------------------------------- */
/* Test cases                                                                */
/* ------------------------------------------------------------------------- */

static void test_lifecycle_and_status(struct mock_server *s, const char *kernel_dir)
{
	/* Missing cubin path refuses cublasCreate cleanly without latching failure. */
	assert(setenv("MACNV_KERNEL_DIR", "/tmp/nonexistent_macnv_kernels_xyz", 1) == 0);
	assert(setenv("MACNV_HOME", "/tmp/nonexistent_macnv_home_xyz", 1) == 0);
	assert(setenv("HOME", "/tmp/nonexistent_user_home_xyz", 1) == 0);

	cublasHandle_t h = (cublasHandle_t)(uintptr_t)0xdeadbeefull;
	assert(cublasCreate_v2(&h) == CUBLAS_STATUS_NOT_INITIALIZED);
	assert(h == NULL);

	assert(setenv("MACNV_KERNEL_DIR", kernel_dir, 1) == 0);
	assert(cublasCreate(NULL) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasDestroy(NULL) == CUBLAS_STATUS_NOT_INITIALIZED);

	assert(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS && h != NULL);
	assert(s->module_load_calls == 1u);

	/* Second handle reuses cached CUmodule without reloading cubin. */
	cublasHandle_t h2 = NULL;
	assert(cublasCreate_v2(&h2) == CUBLAS_STATUS_SUCCESS && h2 != NULL);
	assert(s->module_load_calls == 1u);
	assert(cublasDestroy_v2(h2) == CUBLAS_STATUS_SUCCESS);

	/* Stream get/set */
	cudaStream_t st = (cudaStream_t)(uintptr_t)0x1234ull;
	assert(cublasGetStream(h, &st) == CUBLAS_STATUS_SUCCESS && st == NULL);
	assert(cublasGetStream(h, NULL) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasGetStream(NULL, &st) == CUBLAS_STATUS_NOT_INITIALIZED);

	CUstream cust = NULL;
	assert(cuStreamCreate(&cust, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS);
	assert(cublasSetStream(h, (cudaStream_t)cust) == CUBLAS_STATUS_SUCCESS);
	assert(cublasGetStream(h, &st) == CUBLAS_STATUS_SUCCESS && st == (cudaStream_t)cust);
	assert(cublasSetStream(h, NULL) == CUBLAS_STATUS_SUCCESS);
	assert(cuStreamDestroy_v2(cust) == CUDA_SUCCESS);

	/* Math mode get/set */
	cublasMath_t mm = CUBLAS_PEDANTIC_MATH;
	assert(cublasGetMathMode(h, &mm) == CUBLAS_STATUS_SUCCESS && mm == CUBLAS_DEFAULT_MATH);
	assert(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH) == CUBLAS_STATUS_SUCCESS);
	assert(cublasGetMathMode(h, &mm) == CUBLAS_STATUS_SUCCESS &&
	       mm == CUBLAS_TF32_TENSOR_OP_MATH);
	assert(cublasGetMathMode(h, NULL) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSetMathMode(NULL, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_NOT_INITIALIZED);

	/* Workspace validation */
	assert(cublasSetWorkspace(NULL, NULL, 0) == CUBLAS_STATUS_NOT_INITIALIZED);
	assert(cublasSetWorkspace(h, NULL, 4096) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSetWorkspace(h, (void *)(uintptr_t)0x200000000ull, 4096) ==
	       CUBLAS_STATUS_SUCCESS);
	assert(cublasSetWorkspace(h, NULL, 0) == CUBLAS_STATUS_SUCCESS);

	/* Status names and strings */
	assert(strcmp(cublasGetStatusName(CUBLAS_STATUS_SUCCESS), "CUBLAS_STATUS_SUCCESS") == 0);
	assert(strcmp(cublasGetStatusName(CUBLAS_STATUS_NOT_INITIALIZED),
	              "CUBLAS_STATUS_NOT_INITIALIZED") == 0);
	assert(strcmp(cublasGetStatusName(CUBLAS_STATUS_ALLOC_FAILED),
	              "CUBLAS_STATUS_ALLOC_FAILED") == 0);
	assert(strcmp(cublasGetStatusName(CUBLAS_STATUS_INVALID_VALUE),
	              "CUBLAS_STATUS_INVALID_VALUE") == 0);
	assert(strcmp(cublasGetStatusName(CUBLAS_STATUS_EXECUTION_FAILED),
	              "CUBLAS_STATUS_EXECUTION_FAILED") == 0);
	assert(strcmp(cublasGetStatusName(CUBLAS_STATUS_NOT_SUPPORTED),
	              "CUBLAS_STATUS_NOT_SUPPORTED") == 0);
	assert(strcmp(cublasGetStatusName((cublasStatus_t)999), "CUBLAS_STATUS_UNKNOWN") == 0);
	assert(cublasGetStatusString(CUBLAS_STATUS_NOT_SUPPORTED) != NULL);
	assert(cublasGetStatusString((cublasStatus_t)999) != NULL);

	assert(cublasDestroy(h) == CUBLAS_STATUS_SUCCESS);
}

static void check_contract_row(cublasHandle_t h, const void *A, const void *B, void *C,
                               const void *const *Ap, const void *const *Bp, void *const *Cp,
                               cudaDataType at, cudaDataType bt, cudaDataType ct,
                               cublasComputeType_t cm, cublasStatus_t want)
{
	static const float one_f = 1.0f;
	static const float zero_f = 0.0f;
	static const uint16_t one_h = 0x3c00u;
	static const uint16_t zero_h = 0x0000u;

	const void *al = (cm == CUBLAS_COMPUTE_16F || cm == CUBLAS_COMPUTE_16F_PEDANTIC)
	                         ? (const void *)&one_h
	                         : (const void *)&one_f;
	const void *be = (cm == CUBLAS_COMPUTE_16F || cm == CUBLAS_COMPUTE_16F_PEDANTIC)
	                         ? (const void *)&zero_h
	                         : (const void *)&zero_f;

	assert(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 32, 32, 32, al, A, at, 32, B, bt, 32, be,
	                    C, ct, 32, cm, CUBLAS_GEMM_DEFAULT) == want);
	assert(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 32, 32, 32, al, A, at, 32,
	                                  1024, B, bt, 32, 1024, be, C, ct, 32, 1024, 2, cm,
	                                  CUBLAS_GEMM_DEFAULT) == want);
	assert(cublasGemmBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 32, 32, 32, al, Ap, at, 32, Bp, bt,
	                           32, be, Cp, ct, 32, 2, cm, CUBLAS_GEMM_DEFAULT) == want);
}

static void test_gemm_contract_and_validation(struct mock_server *s, cublasHandle_t h,
                                              CUdeviceptr dA, CUdeviceptr dB, CUdeviceptr dC,
                                              CUdeviceptr dAp, CUdeviceptr dBp, CUdeviceptr dCp)
{
	const void *A = (const void *)(uintptr_t)dA;
	const void *B = (const void *)(uintptr_t)dB;
	void *C = (void *)(uintptr_t)dC;
	const void *const *Ap = (const void *const *)(uintptr_t)dAp;
	const void *const *Bp = (const void *const *)(uintptr_t)dBp;
	void *const *Cp = (void *const *)(uintptr_t)dCp;

	/* Allowed contracts */
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F,
	                   CUBLAS_COMPUTE_32F, CUBLAS_STATUS_SUCCESS);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
	                   CUBLAS_COMPUTE_32F, CUBLAS_STATUS_SUCCESS);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F,
	                   CUBLAS_COMPUTE_16F, CUBLAS_STATUS_SUCCESS);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F,
	                   CUBLAS_COMPUTE_16F_PEDANTIC, CUBLAS_STATUS_SUCCESS);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F,
	                   CUBLAS_COMPUTE_32F, CUBLAS_STATUS_SUCCESS);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
	                   CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_STATUS_SUCCESS);

	/* Rejected contracts */
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_16F, CUDA_R_16BF, CUDA_R_32F,
	                   CUBLAS_COMPUTE_32F, CUBLAS_STATUS_NOT_SUPPORTED);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F,
	                   CUBLAS_COMPUTE_32F, CUBLAS_STATUS_NOT_SUPPORTED);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_32F, CUDA_R_16F, CUDA_R_32F,
	                   CUBLAS_COMPUTE_32F, CUBLAS_STATUS_NOT_SUPPORTED);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F,
	                   CUBLAS_COMPUTE_16F, CUBLAS_STATUS_NOT_SUPPORTED);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F,
	                   CUBLAS_COMPUTE_16F, CUBLAS_STATUS_NOT_SUPPORTED);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
	                   CUBLAS_COMPUTE_64F, CUBLAS_STATUS_NOT_SUPPORTED);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
	                   CUBLAS_COMPUTE_32I, CUBLAS_STATUS_NOT_SUPPORTED);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F,
	                   CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_STATUS_NOT_SUPPORTED);
	check_contract_row(h, A, B, C, Ap, Bp, Cp, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
	                   CUBLAS_COMPUTE_16F, CUBLAS_STATUS_NOT_SUPPORTED);

	/* Bad ops, dims, leading dims, null pointers */
	float one = 1.0f, zero = 0.0f;
	assert(cublasGemmEx(NULL, CUBLAS_OP_N, CUBLAS_OP_N, 32, 32, 32, &one, A, CUDA_R_32F, 32, B,
	                    CUDA_R_32F, 32, &zero, C, CUDA_R_32F, 32, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_NOT_INITIALIZED);
	assert(cublasSgemm(h, (cublasOperation_t)99, CUBLAS_OP_N, 32, 32, 32, &one,
	                   (const float *)A, 32, (const float *)B, 32, &zero, (float *)C,
	                   32) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSgemm(h, CUBLAS_OP_N, (cublasOperation_t)-1, 32, 32, 32, &one,
	                   (const float *)A, 32, (const float *)B, 32, &zero, (float *)C,
	                   32) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, -1, 32, 32, &one, (const float *)A, 32,
	                   (const float *)B, 32, &zero, (float *)C,
	                   32) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, -1, 32, &one, (const float *)A, 32,
	                   (const float *)B, 32, &zero, (float *)C,
	                   32) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 32, -1, &one, (const float *)A, 32,
	                   (const float *)B, 32, &zero, (float *)C,
	                   32) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 32, 16, &one, (const float *)A, 31,
	                   (const float *)B, 16, &zero, (float *)C,
	                   32) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 32, 64, &one, (const float *)A, 63,
	                   (const float *)B, 64, &zero, (float *)C,
	                   16) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, 16, 32, 64, &one, (const float *)A, 16,
	                   (const float *)B, 31, &zero, (float *)C,
	                   16) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 32, 32, &one, (const float *)A, 32,
	                   (const float *)B, 32, &zero, (float *)C,
	                   31) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 32, 32, NULL, (const float *)A, 32,
	                   (const float *)B, 32, &zero, (float *)C,
	                   32) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 32, 32, &one, NULL, 32,
	                   (const float *)B, 32, &zero, (float *)C,
	                   32) == CUBLAS_STATUS_INVALID_VALUE);
	assert(cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 32, 32, &one, A,
	                                  CUDA_R_32F, 32, 0, B, CUDA_R_32F, 32, 0, &zero, C,
	                                  CUDA_R_32F, 32, 0, -1, CUBLAS_COMPUTE_32F,
	                                  CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_INVALID_VALUE);

	/* Zero-extent is a clean no-op */
	reset_launches(s, NULL);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 0, 32, 32, &one, (const float *)A, 1,
	                   (const float *)B, 32, &zero, (float *)C, 1) == CUBLAS_STATUS_SUCCESS);
	assert(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 32, 32, &one,
	                                 (const float *)A, 32, 0, (const float *)B, 32, 0, &zero,
	                                 (float *)C, 32, 0, 0) == CUBLAS_STATUS_SUCCESS);
	assert(get_launch_count_synced(s, NULL) == 0u);
}

static void test_half_scalar_decoding(struct mock_server *s, cublasHandle_t h, CUdeviceptr dA,
                                      CUdeviceptr dB, CUdeviceptr dC)
{
	reset_launches(s, NULL);

	/* 1.5f = 0x3e00, -0.25f = 0xb400 */
	uint16_t alpha_h = 0x3e00u;
	uint16_t beta_h = 0xb400u;

	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, 64, 128, 64, &alpha_h,
	                    (const void *)(uintptr_t)dA, CUDA_R_16F, 64,
	                    (const void *)(uintptr_t)dB, CUDA_R_16F, 128, &beta_h,
	                    (void *)(uintptr_t)dC, CUDA_R_16F, 64, CUBLAS_COMPUTE_16F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	/* Subnormal half: 0x0200 = 2^-15, 0x0001 = 2^-24, 0x0000 = 0.0f */
	uint16_t sub_h = 0x0200u;
	uint16_t zero_h = 0x0000u;
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 64, 128, 64, &sub_h,
	                    (const void *)(uintptr_t)dA, CUDA_R_16F, 64,
	                    (const void *)(uintptr_t)dB, CUDA_R_16F, 64, &zero_h,
	                    (void *)(uintptr_t)dC, CUDA_R_16F, 64, CUBLAS_COMPUTE_16F_PEDANTIC,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	uint16_t min_sub_h = 0x0001u;
	uint16_t inf_h = 0x7c00u;
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 64, 128, 64, &min_sub_h,
	                    (const void *)(uintptr_t)dA, CUDA_R_16F, 64,
	                    (const void *)(uintptr_t)dB, CUDA_R_16F, 64, &inf_h,
	                    (void *)(uintptr_t)dC, CUDA_R_16F, 64, CUBLAS_COMPUTE_16F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	assert(get_launch_count_synced(s, NULL) == 3u);
	struct mock_launch_rec r0 = get_launch_synced(s, NULL, 0u);
	struct mock_launch_rec r1 = get_launch_synced(s, NULL, 1u);
	struct mock_launch_rec r2 = get_launch_synced(s, NULL, 2u);

	assert(strcmp(r0.kernel_name, "tinyblas_gemm_f16_tc2s_nt") == 0);
	assert(r0.params_len == 0x54u);
	float got_alpha = 0.0f, got_beta = 0.0f;
	memcpy(&got_alpha, r0.params + 0x48, sizeof(got_alpha));
	memcpy(&got_beta, r0.params + 0x4c, sizeof(got_beta));
	assert(got_alpha == 1.5f);
	assert(got_beta == -0.25f);

	memcpy(&got_alpha, r1.params + 0x48, sizeof(got_alpha));
	memcpy(&got_beta, r1.params + 0x4c, sizeof(got_beta));
	assert(got_alpha == (1.0f / 32768.0f));
	assert(got_beta == 0.0f);

	memcpy(&got_alpha, r2.params + 0x48, sizeof(got_alpha));
	memcpy(&got_beta, r2.params + 0x4c, sizeof(got_beta));
	assert(got_alpha == (1.0f / 16777216.0f));
	assert(isinf(got_beta) && got_beta > 0.0f);
}

static void test_fp32_selection_and_tf32_override(struct mock_server *s, cublasHandle_t h,
                                                  CUdeviceptr dA, CUdeviceptr dB, CUdeviceptr dC)
{
	const float alpha = 2.0f, beta = 0.5f;
	reset_launches(s, NULL);

	/* 0: Default math -> scalar tinyblas_gemm_f32 */
	assert(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, 100, 50, 64, &alpha,
	                   (const float *)(uintptr_t)dA, 100, (const float *)(uintptr_t)dB, 50,
	                   &beta, (float *)(uintptr_t)dC, 100) == CUBLAS_STATUS_SUCCESS);

	/* 1: TF32 math mode -> tinyblas_gemm_f32_tc */
	assert(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH) == CUBLAS_STATUS_SUCCESS);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, 100, 50, 64, &alpha,
	                   (const float *)(uintptr_t)dA, 100, (const float *)(uintptr_t)dB, 50,
	                   &beta, (float *)(uintptr_t)dC, 100) == CUBLAS_STATUS_SUCCESS);

	/* 2: COMPUTE_32F_FAST_TF32 under DEFAULT_MATH -> tinyblas_gemm_f32_tc */
	assert(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS);
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 32, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_32F, 128,
	                    (const void *)(uintptr_t)dB, CUDA_R_32F, 32, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 128, CUBLAS_COMPUTE_32F_FAST_TF32,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	/* 3: MACNV_CUBLAS_TF32=0 forces scalar tinyblas_gemm_f32 even for FAST_TF32 */
	assert(setenv("MACNV_CUBLAS_TF32", "0", 1) == 0);
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 32, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_32F, 128,
	                    (const void *)(uintptr_t)dB, CUDA_R_32F, 32, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 128, CUBLAS_COMPUTE_32F_FAST_TF32,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	/* 4: MACNV_CUBLAS_TF32=1 forces TF32 under DEFAULT_MATH + COMPUTE_32F */
	assert(setenv("MACNV_CUBLAS_TF32", "1", 1) == 0);
	assert(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 32, &alpha,
	                   (const float *)(uintptr_t)dA, 128, (const float *)(uintptr_t)dB, 32,
	                   &beta, (float *)(uintptr_t)dC, 128) == CUBLAS_STATUS_SUCCESS);
	unsetenv("MACNV_CUBLAS_TF32");

	/* 5: COMPUTE_32F_PEDANTIC rejects TF32 */
	assert(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH) == CUBLAS_STATUS_SUCCESS);
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 64, 64, 32, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_32F, 64,
	                    (const void *)(uintptr_t)dB, CUDA_R_32F, 32, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F_PEDANTIC,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
	assert(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS);

	assert(get_launch_count_synced(s, NULL) == 6u);

	struct mock_launch_rec r0 = get_launch_synced(s, NULL, 0u);
	assert(strcmp(r0.kernel_name, "tinyblas_gemm_f32") == 0);
	assert(r0.gx == 7u && r0.gy == 4u && r0.gz == 1u);
	assert(r0.bx == 16u && r0.by == 16u && r0.bz == 1u);
	assert(r0.params_len == 0x48u);

	struct mock_launch_rec r1 = get_launch_synced(s, NULL, 1u);
	assert(strcmp(r1.kernel_name, "tinyblas_gemm_f32_tc") == 0);
	assert(r1.gx == 2u && r1.gy == 1u && r1.gz == 1u);
	assert(r1.bx == 128u && r1.by == 1u && r1.bz == 1u);
	assert(r1.params_len == 0x5cu);

	struct mock_launch_rec r2 = get_launch_synced(s, NULL, 2u);
	assert(strcmp(r2.kernel_name, "tinyblas_gemm_f32_tc") == 0);

	struct mock_launch_rec r3 = get_launch_synced(s, NULL, 3u);
	assert(strcmp(r3.kernel_name, "tinyblas_gemm_f32") == 0);

	struct mock_launch_rec r4 = get_launch_synced(s, NULL, 4u);
	assert(strcmp(r4.kernel_name, "tinyblas_gemm_f32_tc") == 0);

	struct mock_launch_rec r5 = get_launch_synced(s, NULL, 5u);
	assert(strcmp(r5.kernel_name, "tinyblas_gemm_f32") == 0);
}

static void test_fp16_bf16_and_splitk(struct mock_server *s, cublasHandle_t h, CUdeviceptr dA,
                                      CUdeviceptr dB, CUdeviceptr dC)
{
	const float alpha = 1.0f, beta = 0.0f;
	reset_launches(s, NULL);
	uint32_t mallocs_before = s->malloc_calls;

	/* 0: Large aligned FP16 (2048x2048 -> blocks128 = 256 >= 2*128) -> tc2 (128x128, 256 thr) */
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, 2048, 2048, 512, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16F, 2048,
	                    (const void *)(uintptr_t)dB, CUDA_R_16F, 2048, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 2048, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	/* 1: Medium aligned BF16 (256x256 -> blocks128 = 4 < 256, gy=4 != 1) -> tc2s (64x64, 128 thr) */
	assert(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 256, 256, 512, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16BF, 512,
	                    (const void *)(uintptr_t)dB, CUDA_R_16BF, 512, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 256, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	/* Non-splitting GEMMs must NOT allocate split-K workspace */
	assert(s->malloc_calls == mallocs_before);

	/* 2: Small-N aligned BF16 (256x32x2048, sm_count=128) -> lazy ws/cnt + tc2k (S=16) */
	assert(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 256, 32, 2048, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16BF, 2048,
	                    (const void *)(uintptr_t)dB, CUDA_R_16BF, 2048, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 256, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
	assert(s->malloc_calls == mallocs_before + 2u); /* ws + cnt */
	assert(s->memset_calls >= 1u);

	/* 3: Second splitting GEMM (2048x32x2048, sm_count=128) -> reuses ws/cnt, S=4 */
	assert(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 2048, 32, 2048, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16BF, 2048,
	                    (const void *)(uintptr_t)dB, CUDA_R_16BF, 2048, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 2048, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
	assert(s->malloc_calls == mallocs_before + 2u);

	/* 4: MACNV_CUBLAS_SPLITK=0 disables split-K -> tc2s */
	assert(setenv("MACNV_CUBLAS_SPLITK", "0", 1) == 0);
	assert(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 256, 32, 2048, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16BF, 2048,
	                    (const void *)(uintptr_t)dB, CUDA_R_16BF, 2048, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 256, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
	unsetenv("MACNV_CUBLAS_SPLITK");

	/* 5: Unaligned FP16 -> tinyblas_gemm_f16_tc */
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 33, 33, 33, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16F, 33,
	                    (const void *)(uintptr_t)dB, CUDA_R_16F, 33, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 33, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	/* 6: Misaligned pointer FP16 (dA + 2) -> tinyblas_gemm_f16_tc */
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 64, 64, 64, &alpha,
	                    (const void *)(uintptr_t)(dA + 2u), CUDA_R_16F, 64,
	                    (const void *)(uintptr_t)dB, CUDA_R_16F, 64, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 64, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	/* 7: Unaligned BF16 -> tinyblas_gemm_f32 (scalar fallback) */
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 33, 33, 33, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16BF, 33,
	                    (const void *)(uintptr_t)dB, CUDA_R_16BF, 33, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 33, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	/* 8,9: MACNV_CUBLAS_TC2=0 disables tc2 -> f16 uses f16_tc, bf16 uses f32 */
	assert(setenv("MACNV_CUBLAS_TC2", "0", 1) == 0);
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 256, 256, 256, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16F, 256,
	                    (const void *)(uintptr_t)dB, CUDA_R_16F, 256, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 256, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
	assert(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 256, 256, 256, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16BF, 256,
	                    (const void *)(uintptr_t)dB, CUDA_R_16BF, 256, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 256, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
	unsetenv("MACNV_CUBLAS_TC2");

	assert(get_launch_count_synced(s, NULL) == 10u);

	struct mock_launch_rec r0 = get_launch_synced(s, NULL, 0u);
	assert(strcmp(r0.kernel_name, "tinyblas_gemm_f16_tc2_nt") == 0);
	assert(r0.gx == 16u && r0.gy == 16u && r0.gz == 1u);
	assert(r0.bx == 256u && r0.params_len == 0x54u);

	struct mock_launch_rec r1 = get_launch_synced(s, NULL, 1u);
	assert(strcmp(r1.kernel_name, "tinyblas_gemm_bf16_tc2s_tn") == 0);
	assert(r1.gx == 4u && r1.gy == 4u && r1.gz == 1u);
	assert(r1.bx == 128u && r1.params_len == 0x54u);

	struct mock_launch_rec r2 = get_launch_synced(s, NULL, 2u);
	assert(strcmp(r2.kernel_name, "tinyblas_gemm_bf16_tc2k_tn") == 0);
	assert(r2.gx == 4u && r2.gy == 1u && r2.gz == 16u);
	assert(r2.bx == 128u && r2.params_len == 0x6cu);
	uint64_t ws_val = 0, cnt_val = 0;
	int32_t S_val = 0;
	memcpy(&ws_val, r2.params + 0x58, sizeof(ws_val));
	memcpy(&cnt_val, r2.params + 0x60, sizeof(cnt_val));
	memcpy(&S_val, r2.params + 0x68, sizeof(S_val));
	assert(ws_val != 0 && cnt_val != 0 && S_val == 16);

	struct mock_launch_rec r3 = get_launch_synced(s, NULL, 3u);
	assert(strcmp(r3.kernel_name, "tinyblas_gemm_bf16_tc2k_tn") == 0);
	assert(r3.gx == 32u && r3.gy == 1u && r3.gz == 4u);
	memcpy(&S_val, r3.params + 0x68, sizeof(S_val));
	assert(S_val == 4);

	struct mock_launch_rec r4 = get_launch_synced(s, NULL, 4u);
	assert(strcmp(r4.kernel_name, "tinyblas_gemm_bf16_tc2s_tn") == 0);
	assert(r4.gx == 4u && r4.gy == 1u && r4.gz == 1u);

	struct mock_launch_rec r5 = get_launch_synced(s, NULL, 5u);
	assert(strcmp(r5.kernel_name, "tinyblas_gemm_f16_tc") == 0);
	assert(r5.bx == 128u && r5.params_len == 0x5cu);

	struct mock_launch_rec r6 = get_launch_synced(s, NULL, 6u);
	assert(strcmp(r6.kernel_name, "tinyblas_gemm_f16_tc") == 0);

	struct mock_launch_rec r7 = get_launch_synced(s, NULL, 7u);
	assert(strcmp(r7.kernel_name, "tinyblas_gemm_f32") == 0);
	int32_t in_dt = -1;
	memcpy(&in_dt, r7.params + 0x40, sizeof(in_dt));
	assert(in_dt == 2);

	struct mock_launch_rec r8 = get_launch_synced(s, NULL, 8u);
	assert(strcmp(r8.kernel_name, "tinyblas_gemm_f16_tc") == 0);

	struct mock_launch_rec r9 = get_launch_synced(s, NULL, 9u);
	assert(strcmp(r9.kernel_name, "tinyblas_gemm_f32") == 0);
}

static void test_stream_capture_safety(struct mock_server *s, CUdeviceptr dA, CUdeviceptr dB,
                                       CUdeviceptr dC, CUdeviceptr dAp, CUdeviceptr dBp,
                                       CUdeviceptr dCp)
{
	cublasHandle_t h_cap = NULL;
	assert(cublasCreate_v2(&h_cap) == CUBLAS_STATUS_SUCCESS);

	CUstream cap_st = NULL;
	assert(cuStreamCreate(&cap_st, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS);
	assert(cublasSetStream_v2(h_cap, (cudaStream_t)cap_st) == CUBLAS_STATUS_SUCCESS);

	reset_launches(s, cap_st);
	uint32_t mallocs_before = s->malloc_calls;
	uint32_t memsets_before = s->memset_calls;
	uint32_t dtoh_before = s->dtoh_calls;

	assert(cuStreamBeginCapture_v2(cap_st, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);

	/* Split-K eligible shape during capture on a fresh handle must skip split-K -> tc2s */
	const float alpha = 1.0f, beta = 0.0f;
	assert(cublasGemmEx(h_cap, CUBLAS_OP_T, CUBLAS_OP_N, 256, 32, 2048, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16BF, 2048,
	                    (const void *)(uintptr_t)dB, CUDA_R_16BF, 2048, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 256, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);

	assert(s->malloc_calls == mallocs_before);
	assert(s->memset_calls == memsets_before);

	/* Pointer-array batched entry points must reject active capture cleanly */
	assert(cublasSgemmBatched(h_cap, CUBLAS_OP_N, CUBLAS_OP_N, 16, 16, 16, &alpha,
	                          (const float *const *)(uintptr_t)dAp, 16,
	                          (const float *const *)(uintptr_t)dBp, 16, &beta,
	                          (float *const *)(uintptr_t)dCp, 16,
	                          2) == CUBLAS_STATUS_NOT_SUPPORTED);
	assert(cublasGemmBatchedEx(h_cap, CUBLAS_OP_N, CUBLAS_OP_N, 16, 16, 16, &alpha,
	                           (const void *const *)(uintptr_t)dAp, CUDA_R_32F, 16,
	                           (const void *const *)(uintptr_t)dBp, CUDA_R_32F, 16, &beta,
	                           (void *const *)(uintptr_t)dCp, CUDA_R_32F, 16, 2,
	                           CUBLAS_COMPUTE_32F,
	                           CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_NOT_SUPPORTED);
	assert(cublasStrsmBatched(
		       h_cap, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
		       CUBLAS_DIAG_NON_UNIT, 16, 16, &alpha, (const float *const *)(uintptr_t)dAp,
		       16, (float *const *)(uintptr_t)dCp, 16, 2) == CUBLAS_STATUS_NOT_SUPPORTED);
	assert(s->dtoh_calls == dtoh_before);

	CUgraph graph = NULL;
	assert(cuStreamEndCapture(cap_st, &graph) == CUDA_SUCCESS);
	assert(cuGraphDestroy(graph) == CUDA_SUCCESS);

	assert(get_launch_count_synced(s, cap_st) == 1u);
	struct mock_launch_rec cap_rec = get_launch_synced(s, cap_st, 0u);
	assert(strcmp(cap_rec.kernel_name, "tinyblas_gemm_bf16_tc2s_tn") == 0);
	assert(cap_rec.gz == 1u);
	assert(cap_rec.stream_id != 0u);

	/* After capture ends, the same handle can now lazily allocate and split-K! */
	reset_launches(s, cap_st);
	assert(cublasGemmEx(h_cap, CUBLAS_OP_T, CUBLAS_OP_N, 256, 32, 2048, &alpha,
	                    (const void *)(uintptr_t)dA, CUDA_R_16BF, 2048,
	                    (const void *)(uintptr_t)dB, CUDA_R_16BF, 2048, &beta,
	                    (void *)(uintptr_t)dC, CUDA_R_32F, 256, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
	assert(s->malloc_calls == mallocs_before + 2u);
	struct mock_launch_rec post_rec = get_launch_synced(s, cap_st, 0u);
	assert(strcmp(post_rec.kernel_name, "tinyblas_gemm_bf16_tc2k_tn") == 0);
	assert(post_rec.gz == 16u);

	assert(cublasDestroy_v2(h_cap) == CUBLAS_STATUS_SUCCESS);
	assert(cuStreamDestroy_v2(cap_st) == CUDA_SUCCESS);
}

static void test_batched_and_trsm(struct mock_server *s, cublasHandle_t h, CUdeviceptr dA,
                                  CUdeviceptr dB, CUdeviceptr dC, CUdeviceptr dAp, CUdeviceptr dBp,
                                  CUdeviceptr dCp)
{
	const float alpha = 1.25f, beta = -0.5f;

	/* 1. cublasSgemmStridedBatched: default math loops scalar f32, TF32 uses f32_tc */
	reset_launches(s, NULL);
	assert(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS);
	assert(cublasSgemmStridedBatched(
		       h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 16, 8, &alpha, (const float *)(uintptr_t)dA,
		       32, 256, (const float *)(uintptr_t)dB, 8, 128, &beta, (float *)(uintptr_t)dC,
		       32, 512, 3) == CUBLAS_STATUS_SUCCESS);
	assert(get_launch_count_synced(s, NULL) == 3u);
	for (uint32_t i = 0; i < 3u; ++i) {
		struct mock_launch_rec rec = get_launch_synced(s, NULL, i);
		assert(strcmp(rec.kernel_name, "tinyblas_gemm_f32") == 0);
		uint64_t pA = 0, pB = 0, pC = 0;
		memcpy(&pA, rec.params + 0x00, sizeof(pA));
		memcpy(&pB, rec.params + 0x08, sizeof(pB));
		memcpy(&pC, rec.params + 0x10, sizeof(pC));
		assert(pA == dA + (uint64_t)i * 256ull * 4ull);
		assert(pB == dB + (uint64_t)i * 128ull * 4ull);
		assert(pC == dC + (uint64_t)i * 512ull * 4ull);
	}

	reset_launches(s, NULL);
	assert(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH) == CUBLAS_STATUS_SUCCESS);
	assert(cublasSgemmStridedBatched(
		       h, CUBLAS_OP_N, CUBLAS_OP_N, 32, 16, 8, &alpha, (const float *)(uintptr_t)dA,
		       32, 256, (const float *)(uintptr_t)dB, 8, 128, &beta, (float *)(uintptr_t)dC,
		       32, 512, 3) == CUBLAS_STATUS_SUCCESS);
	assert(get_launch_count_synced(s, NULL) == 1u);
	struct mock_launch_rec tcrec = get_launch_synced(s, NULL, 0u);
	assert(strcmp(tcrec.kernel_name, "tinyblas_gemm_f32_tc") == 0);
	assert(tcrec.gz == 3u);
	assert(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) == CUBLAS_STATUS_SUCCESS);

	/* 2. cublasSgemmBatched */
	reset_launches(s, NULL);
	assert(cublasSgemmBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 16, 16, 16, &alpha,
	                          (const float *const *)(uintptr_t)dAp, 16,
	                          (const float *const *)(uintptr_t)dBp, 16, &beta,
	                          (float *const *)(uintptr_t)dCp, 16, 2) == CUBLAS_STATUS_SUCCESS);
	assert(get_launch_count_synced(s, NULL) == 2u);
	struct mock_launch_rec b0 = get_launch_synced(s, NULL, 0u);
	struct mock_launch_rec b1 = get_launch_synced(s, NULL, 1u);
	uint64_t a0 = 0, a1 = 0;
	memcpy(&a0, b0.params, sizeof(a0));
	memcpy(&a1, b1.params, sizeof(a1));
	assert(a0 == dA);
	assert(a1 == dA + 4096ull);

	/* 3. cublasGemmBatchedEx */
	reset_launches(s, NULL);
	assert(cublasGemmBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &alpha,
	                           (const void *const *)(uintptr_t)dAp, CUDA_R_16BF, 64,
	                           (const void *const *)(uintptr_t)dBp, CUDA_R_16BF, 64, &beta,
	                           (void *const *)(uintptr_t)dCp, CUDA_R_32F, 64, 2,
	                           CUBLAS_COMPUTE_32F,
	                           CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
	assert(get_launch_count_synced(s, NULL) == 2u);
	assert(strcmp(get_launch_synced(s, NULL, 0u).kernel_name, "tinyblas_gemm_bf16_tc2s_tn") ==
	       0);

	/* 4. cublasStrsmBatched */
	assert(cublasStrsmBatched(
		       h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
		       CUBLAS_DIAG_NON_UNIT, 16, 16, &alpha, (const float *const *)(uintptr_t)dAp,
		       16, (float *const *)(uintptr_t)dCp, 16, 2) == CUBLAS_STATUS_NOT_SUPPORTED);
	assert(cublasStrsmBatched(
		       h, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
		       CUBLAS_DIAG_NON_UNIT, 16, 16, &alpha, (const float *const *)(uintptr_t)dAp,
		       16, (float *const *)(uintptr_t)dCp, 16, 2) == CUBLAS_STATUS_NOT_SUPPORTED);
	assert(cublasStrsmBatched(
		       h, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
		       CUBLAS_DIAG_NON_UNIT, 16, 16, &alpha, (const float *const *)(uintptr_t)dAp,
		       16, (float *const *)(uintptr_t)dCp, 16, 2) == CUBLAS_STATUS_NOT_SUPPORTED);
	assert(cublasStrsmBatched(
		       h, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
		       16, 16, &alpha, (const float *const *)(uintptr_t)dAp, 16,
		       (float *const *)(uintptr_t)dCp, 16, 2) == CUBLAS_STATUS_NOT_SUPPORTED);

	reset_launches(s, NULL);
	assert(cublasStrsmBatched(h, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
	                          CUBLAS_DIAG_NON_UNIT, 300, 16, &alpha,
	                          (const float *const *)(uintptr_t)dAp, 16,
	                          (float *const *)(uintptr_t)dCp, 300, 2) == CUBLAS_STATUS_SUCCESS);
	assert(get_launch_count_synced(s, NULL) == 2u);
	struct mock_launch_rec tr0 = get_launch_synced(s, NULL, 0u);
	assert(strcmp(tr0.kernel_name, "tinyblas_trsm_rupn_f32") == 0);
	assert(tr0.gx == 2u && tr0.gy == 1u && tr0.gz == 1u);
	assert(tr0.bx == 256u && tr0.by == 1u && tr0.bz == 1u);
	assert(tr0.params_len == 0x24u);
	int32_t tr_k = 0, tr_n = 0;
	float tr_alpha = 0.0f;
	memcpy(&tr_k, tr0.params + 0x10, sizeof(tr_k));
	memcpy(&tr_n, tr0.params + 0x14, sizeof(tr_n));
	memcpy(&tr_alpha, tr0.params + 0x20, sizeof(tr_alpha));
	assert(tr_k == 300 && tr_n == 16 && tr_alpha == 1.25f);
}

int main(void)
{
	char cubin_dir[256];
	char cubin_path[512];
	create_dummy_cubin(cubin_dir, sizeof(cubin_dir), cubin_path, sizeof(cubin_path));

	struct mock_server srv;
	start_mock_server(&srv);

	test_lifecycle_and_status(&srv, cubin_dir);

	cublasHandle_t h = NULL;
	assert(cublasCreate_v2(&h) == CUBLAS_STATUS_SUCCESS);

	CUdeviceptr dA = 0, dB = 0, dC = 0, dAp = 0, dBp = 0, dCp = 0;
	assert(cuMemAlloc_v2(&dA, 64u << 10) == CUDA_SUCCESS);
	assert(cuMemAlloc_v2(&dB, 64u << 10) == CUDA_SUCCESS);
	assert(cuMemAlloc_v2(&dC, 64u << 10) == CUDA_SUCCESS);
	assert(cuMemAlloc_v2(&dAp, 16u) == CUDA_SUCCESS);
	assert(cuMemAlloc_v2(&dBp, 16u) == CUDA_SUCCESS);
	assert(cuMemAlloc_v2(&dCp, 16u) == CUDA_SUCCESS);

	/* Ensure 16-byte alignment of mock allocations. */
	assert((dA & 15u) == 0u && (dB & 15u) == 0u && (dC & 15u) == 0u);

	uint64_t hp[2];
	hp[0] = dA;
	hp[1] = dA + 4096ull;
	assert(cuMemcpyHtoD_v2(dAp, hp, sizeof(hp)) == CUDA_SUCCESS);
	hp[0] = dB;
	hp[1] = dB + 4096ull;
	assert(cuMemcpyHtoD_v2(dBp, hp, sizeof(hp)) == CUDA_SUCCESS);
	hp[0] = dC;
	hp[1] = dC + 8192ull;
	assert(cuMemcpyHtoD_v2(dCp, hp, sizeof(hp)) == CUDA_SUCCESS);

	test_gemm_contract_and_validation(&srv, h, dA, dB, dC, dAp, dBp, dCp);
	test_half_scalar_decoding(&srv, h, dA, dB, dC);
	test_fp32_selection_and_tf32_override(&srv, h, dA, dB, dC);
	test_fp16_bf16_and_splitk(&srv, h, dA, dB, dC);
	test_stream_capture_safety(&srv, dA, dB, dC, dAp, dBp, dCp);
	test_batched_and_trsm(&srv, h, dA, dB, dC, dAp, dBp, dCp);
	/* cuBLASLt compatibility surface: handle and descriptor lifecycle succeeds so callers can
	 * reach their capability probe; heuristic queries and matmul fail closed. */
	{
		typedef struct cublasLtContext *cublasLtHandle_t;
		typedef struct cublasLtMatmulDescStruct *cublasLtMatmulDesc_t;
		typedef struct cublasLtMatrixLayoutStruct *cublasLtMatrixLayout_t;
		typedef struct cublasLtMatmulPreferenceStruct *cublasLtMatmulPreference_t;
		extern cublasStatus_t cublasLtCreate(cublasLtHandle_t *);
		extern cublasStatus_t cublasLtDestroy(cublasLtHandle_t);
		extern cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *,
		                                               cublasComputeType_t, cudaDataType);
		extern cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t);
		extern cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t, int,
		                                                     const void *, size_t);
		extern cublasStatus_t cublasLtMatrixLayoutCreate(
			cublasLtMatrixLayout_t *, cudaDataType, uint64_t, uint64_t, int64_t);
		extern cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t);
		extern cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t, int,
		                                                       const void *, size_t);
		extern cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *);
		extern cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t);
		extern cublasStatus_t cublasLtMatmulAlgoGetHeuristic(
			cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
			cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
			cublasLtMatmulPreference_t, int, void *, int *);
		extern cublasStatus_t cublasLtMatmul(
			cublasLtHandle_t, cublasLtMatmulDesc_t, const void *, const void *,
			cublasLtMatrixLayout_t, const void *, cublasLtMatrixLayout_t, const void *,
			const void *, cublasLtMatrixLayout_t, void *, cublasLtMatrixLayout_t,
			const void *, void *, size_t, void *);
		cublasLtHandle_t lt = NULL;
		assert(cublasLtCreate(NULL) == CUBLAS_STATUS_INVALID_VALUE);
		assert(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS && lt != NULL);

		assert(cublasLtMatmulDescCreate(NULL, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
		       CUBLAS_STATUS_INVALID_VALUE);
		assert(cublasLtMatrixLayoutCreate(NULL, CUDA_R_32F, 4, 4, 4) ==
		       CUBLAS_STATUS_INVALID_VALUE);
		assert(cublasLtMatmulPreferenceCreate(NULL) == CUBLAS_STATUS_INVALID_VALUE);

		cublasLtMatmulDesc_t md = NULL;
		cublasLtMatrixLayout_t la = NULL;
		cublasLtMatrixLayout_t lb = NULL;
		cublasLtMatmulPreference_t mp = NULL;
		assert(cublasLtMatmulDescCreate(&md, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
		               CUBLAS_STATUS_SUCCESS &&
		       md != NULL);
		assert(cublasLtMatrixLayoutCreate(&la, CUDA_R_32F, 4, 4, 4) ==
		               CUBLAS_STATUS_SUCCESS &&
		       la != NULL);
		assert(cublasLtMatrixLayoutCreate(&lb, CUDA_R_32F, 4, 4, 4) ==
		               CUBLAS_STATUS_SUCCESS &&
		       lb != NULL && lb != la);
		assert(cublasLtMatmulPreferenceCreate(&mp) == CUBLAS_STATUS_SUCCESS && mp != NULL);

		const int32_t attr_val = 1;
		assert(cublasLtMatmulDescSetAttribute(md, 0, &attr_val, sizeof(attr_val)) ==
		       CUBLAS_STATUS_SUCCESS);
		assert(cublasLtMatrixLayoutSetAttribute(la, 0, &attr_val, sizeof(attr_val)) ==
		       CUBLAS_STATUS_SUCCESS);
		assert(cublasLtMatmulDescSetAttribute(NULL, 0, &attr_val, sizeof(attr_val)) ==
		       CUBLAS_STATUS_INVALID_VALUE);
		assert(cublasLtMatmulDescSetAttribute(md, 0, NULL, sizeof(attr_val)) ==
		       CUBLAS_STATUS_INVALID_VALUE);
		assert(cublasLtMatrixLayoutSetAttribute(NULL, 0, &attr_val, sizeof(attr_val)) ==
		       CUBLAS_STATUS_INVALID_VALUE);
		assert(cublasLtMatrixLayoutSetAttribute(la, 0, NULL, sizeof(attr_val)) ==
		       CUBLAS_STATUS_INVALID_VALUE);
		/* A descriptor of the wrong kind is rejected and left intact. */
		assert(cublasLtMatmulDescSetAttribute((cublasLtMatmulDesc_t)(void *)la, 0,
		                                      &attr_val, sizeof(attr_val)) ==
		       CUBLAS_STATUS_INVALID_VALUE);
		assert(cublasLtMatmulDescDestroy((cublasLtMatmulDesc_t)(void *)la) ==
		       CUBLAS_STATUS_INVALID_VALUE);

		int found = 99;
		assert(cublasLtMatmulAlgoGetHeuristic(lt, md, la, lb, lb, lb, mp, 1, NULL,
		                                      &found) == CUBLAS_STATUS_NOT_SUPPORTED &&
		       found == 0);
		assert(cublasLtMatmul(lt, md, NULL, NULL, la, NULL, lb, NULL, NULL, lb, NULL, lb,
		                      NULL, NULL, 0u, NULL) == CUBLAS_STATUS_NOT_SUPPORTED);

		assert(cublasLtMatmulPreferenceDestroy(mp) == CUBLAS_STATUS_SUCCESS);
		assert(cublasLtMatrixLayoutDestroy(lb) == CUBLAS_STATUS_SUCCESS);
		assert(cublasLtMatrixLayoutDestroy(la) == CUBLAS_STATUS_SUCCESS);
		assert(cublasLtMatmulDescDestroy(md) == CUBLAS_STATUS_SUCCESS);
		assert(cublasLtMatmulDescDestroy(NULL) == CUBLAS_STATUS_SUCCESS);
		assert(cublasLtMatrixLayoutDestroy(NULL) == CUBLAS_STATUS_SUCCESS);
		assert(cublasLtMatmulPreferenceDestroy(NULL) == CUBLAS_STATUS_SUCCESS);
		assert(cublasLtDestroy(lt) == CUBLAS_STATUS_SUCCESS);
		assert(cublasLtDestroy(NULL) == CUBLAS_STATUS_INVALID_VALUE);
	}

	assert(cublasDestroy_v2(h) == CUBLAS_STATUS_SUCCESS);
	assert(cuMemFree_v2(dA) == CUDA_SUCCESS);
	assert(cuMemFree_v2(dB) == CUDA_SUCCESS);
	assert(cuMemFree_v2(dC) == CUDA_SUCCESS);
	assert(cuMemFree_v2(dAp) == CUDA_SUCCESS);
	assert(cuMemFree_v2(dBp) == CUDA_SUCCESS);
	assert(cuMemFree_v2(dCp) == CUDA_SUCCESS);

	/* Close socketpair/client before joining mock server thread cleanly. */
	unlink(cubin_path);
	rmdir(cubin_dir);
	stop_mock_server(&srv);

	printf("test_macnv_libcublas: ALL PASSED\n");
	return 0;
}
