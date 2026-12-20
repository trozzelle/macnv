/*
 * test_macnv_libcuda.c — Offline unit tests for libcuda.c against an in-process
 * mock AF_UNIX Wire v3 server thread.
 *
 * SPDX-License-Identifier: MIT
 */
#define _POSIX_C_SOURCE 200809L

#include "macnv/cuda_driver.h"
#include "macnv/wire.h"

#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* In-process mock Wire v3 server                                            */
/* ------------------------------------------------------------------------- */

#define MAX_MOCK_ALLOCS 32u

struct mock_alloc {
	uint64_t devptr;
	size_t size;
	uint8_t *buf;
	bool in_use;
};

struct mock_server {
	int listen_fd;
	char sock_path[108];
	pthread_t tid;
	pthread_mutex_t mu;
	struct mock_alloc allocs[MAX_MOCK_ALLOCS];
	uint64_t next_devptr;
	uint64_t next_handle;

	/* Observed state for assertions */
	uint32_t htod_calls;
	uint32_t dtoh_calls;
	uint32_t launch_calls;
	uint32_t graph_destroy_calls;
	uint32_t event_query_count;
	bool event_ready;
	int32_t event_elapsed_status;
	int64_t event_elapsed_ns;

	struct macnv_cuda_launch_req last_launch;
	uint8_t last_launch_params[256];
	uint32_t last_launch_params_len;

	uint32_t mod_load_inline_calls;
	uint32_t mod_load_fd_calls;
	uint64_t last_mod_nbytes;
	uint8_t last_mod_tail[4];
	int32_t mod_load_force_status;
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
		int in_fd = -1;
		uint32_t in_nfds = 0;
		int rc = macnv_wire_recv(cfd, &hdr, &payload, &in_fd, &in_nfds, 1u);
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
		case MACNV_OP_CUDA_MEM_INFO: {
			struct macnv_cuda_mem_info_resp resp = {
				.free_bytes = 20ull * 1024ull * 1024ull * 1024ull,
				.total_bytes = 24ull * 1024ull * 1024ull * 1024ull,
			};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_MALLOC: {
			struct macnv_cuda_malloc_req req;
			memcpy(&req, payload, sizeof(req));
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
			s->htod_calls++;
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
		case MACNV_OP_CUDA_MEMCPY_DTOD: {
			struct macnv_cuda_memcpy_dtod_req req;
			memcpy(&req, payload, sizeof(req));
			size_t doff = 0, soff = 0;
			struct mock_alloc *da =
				find_alloc(s, req.dst_devptr, (size_t)req.nbytes, &doff);
			struct mock_alloc *sa =
				find_alloc(s, req.src_devptr, (size_t)req.nbytes, &soff);
			if (!da || !sa) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL, 0u);
				break;
			}
			memmove(da->buf + doff, sa->buf + soff, (size_t)req.nbytes);
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		}
		case MACNV_OP_CUDA_MEMSET: {
			struct macnv_cuda_memset_req req;
			memcpy(&req, payload, sizeof(req));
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
			if (s->mod_load_force_status != 0) {
				if (in_fd >= 0) {
					close(in_fd);
					in_fd = -1;
				}
				send_reply(cfd, hdr.op, hdr.req_id, s->mod_load_force_status, NULL,
				           0u);
				break;
			}
			struct macnv_cuda_module_load_req req;
			if (hdr.payload_len < sizeof(req)) {
				if (in_fd >= 0)
					close(in_fd);
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL, 0u);
				break;
			}
			memcpy(&req, payload, sizeof(req));
			if (hdr.flags & MACNV_FLAG_HAS_FDS) {
				if (in_nfds != 1u || in_fd < 0 || hdr.payload_len != sizeof(req) ||
				    req.nbytes < 4u || req.nbytes > MACNV_CUDA_MAX_MODULE_BYTES) {
					if (in_fd >= 0)
						close(in_fd);
					send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL,
					           0u);
					break;
				}
				uint8_t head[4] = {0}, tail[4] = {0};
				struct stat st;
				if (fstat(in_fd, &st) != 0 || !S_ISREG(st.st_mode) ||
				    (uint64_t)st.st_size < req.nbytes ||
				    pread(in_fd, head, 4, 0) != 4 ||
				    pread(in_fd, tail, 4, (off_t)(req.nbytes - 4u)) != 4 ||
				    memcmp(head,
				           "\x7f"
				           "ELF",
				           4) != 0) {
					close(in_fd);
					send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL,
					           0u);
					break;
				}
				close(in_fd);
				in_fd = -1;
				s->mod_load_fd_calls++;
				s->last_mod_nbytes = req.nbytes;
				memcpy(s->last_mod_tail, tail, 4u);
			} else {
				if (in_fd >= 0) {
					close(in_fd);
					in_fd = -1;
					send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL,
					           0u);
					break;
				}
				s->mod_load_inline_calls++;
				s->last_mod_nbytes = req.nbytes;
				if (req.nbytes >= 4u &&
				    hdr.payload_len == sizeof(req) + (uint32_t)req.nbytes)
					memcpy(s->last_mod_tail,
					       payload + sizeof(req) + req.nbytes - 4u, 4u);
			}
			struct macnv_cuda_handle_resp resp = {.handle = s->next_handle++};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_MODULE_UNLOAD:
		case MACNV_OP_CUDA_STREAM_DESTROY:
		case MACNV_OP_CUDA_STREAM_SYNC:
		case MACNV_OP_CUDA_STREAM_WAIT_EVENT:
		case MACNV_OP_CUDA_EVENT_DESTROY:
		case MACNV_OP_CUDA_EVENT_RECORD:
		case MACNV_OP_CUDA_GRAPH_BEGIN:
		case MACNV_OP_CUDA_GRAPH_LAUNCH:
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		case MACNV_OP_CUDA_EVENT_SYNC:
			s->event_ready = true;
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		case MACNV_OP_CUDA_EVENT_QUERY: {
			s->event_query_count++;
			struct macnv_cuda_event_query_resp resp = {
				.ready = s->event_ready ? 1u : 0u,
				.reserved = 0u,
			};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_EVENT_ELAPSED: {
			if (s->event_elapsed_status != 0) {
				send_reply(cfd, hdr.op, hdr.req_id, s->event_elapsed_status, NULL,
				           0u);
			} else {
				struct macnv_cuda_event_elapsed_resp resp = {
					.elapsed_ns = (uint64_t)s->event_elapsed_ns,
				};
				send_reply(cfd, hdr.op, hdr.req_id, 0, &resp,
				           (uint32_t)sizeof(resp));
			}
			break;
		}
		case MACNV_OP_CUDA_STREAM_CREATE:
		case MACNV_OP_CUDA_EVENT_CREATE:
		case MACNV_OP_CUDA_GRAPH_END: {
			struct macnv_cuda_handle_resp resp = {.handle = s->next_handle++};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_GRAPH_DESTROY:
			s->graph_destroy_calls++;
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		case MACNV_OP_CUDA_GET_KERNEL: {
			struct macnv_cuda_get_kernel_resp resp;
			memset(&resp, 0, sizeof(resp));
			resp.kernel_id = 0xBEEF0001ull;
			resp.num_params = 3u;
			resp.param_base = 0x160u;
			resp.static_smem = 1024u;
			resp.regs = 32u;
			resp.max_threads = 512u;
			resp.params[0].offset = 0u;
			resp.params[0].size = 8u; /* uint64_t ptr */
			resp.params[1].offset = 8u;
			resp.params[1].size = 4u; /* uint32_t n */
			resp.params[2].offset = 12u;
			resp.params[2].size = 4u; /* float alpha */
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_GET_GLOBAL: {
			struct macnv_cuda_get_global_resp resp = {
				.devptr = 0xCAFE0000ull,
				.nbytes = 256u,
			};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_LAUNCH: {
			assert((hdr.flags & MACNV_FLAG_NOREPLY) != 0u);
			memcpy(&s->last_launch, payload, sizeof(s->last_launch));
			s->last_launch_params_len = s->last_launch.params_len;
			if (s->last_launch_params_len <= sizeof(s->last_launch_params))
				memcpy(s->last_launch_params, payload + sizeof(s->last_launch),
				       s->last_launch_params_len);
			s->launch_calls++;
			break;
		}
		default:
			send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_ENOSYS, NULL, 0u);
			break;
		}
		pthread_mutex_unlock(&s->mu);
		if (in_fd >= 0)
			close(in_fd);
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

	snprintf(s->sock_path, sizeof(s->sock_path), "/tmp/test_macnv_libcuda_%d.sock",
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
	/* Close listening socket and clean up allocations. */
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

/* ------------------------------------------------------------------------- */
/* Test cases                                                                */
/* ------------------------------------------------------------------------- */

static void test_init_and_device(void)
{
	assert(cuInit(1u) == CUDA_ERROR_INVALID_VALUE);
	assert(cuInit(0u) == CUDA_SUCCESS);

	int ver = 0;
	assert(cuDriverGetVersion(&ver) == CUDA_SUCCESS && ver >= 12000);

	int count = 0;
	assert(cuDeviceGetCount(&count) == CUDA_SUCCESS && count == 1);

	CUdevice dev = -1;
	assert(cuDeviceGet(&dev, 0) == CUDA_SUCCESS && dev == 0);
	assert(cuDeviceGet(&dev, 1) == CUDA_ERROR_INVALID_DEVICE);

	char name[64];
	assert(cuDeviceGetName(name, (int)sizeof(name), dev) == CUDA_SUCCESS);
	assert(strcmp(name, "Mock RTX 4090") == 0);

	int val = 0;
	assert(cuDeviceGetAttribute(&val, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) ==
	               CUDA_SUCCESS &&
	       val == 8);
	assert(cuDeviceGetAttribute(&val, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) ==
	               CUDA_SUCCESS &&
	       val == 9);
	assert(cuDeviceGetAttribute(&val, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) ==
	               CUDA_SUCCESS &&
	       val == 128);
	assert(cuDeviceGetAttribute(&val, CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev) == CUDA_SUCCESS &&
	       val == 32);

	size_t total = 0;
	assert(cuDeviceTotalMem_v2(&total, dev) == CUDA_SUCCESS);
	assert(total == 24ull * 1024ull * 1024ull * 1024ull);

	char bus[32];
	assert(cuDeviceGetPCIBusId(bus, (int)sizeof(bus), dev) == CUDA_SUCCESS);
	assert(strlen(bus) > 0);
	CUdevice by_pci = -1;
	assert(cuDeviceGetByPCIBusId(&by_pci, bus) == CUDA_SUCCESS && by_pci == 0);
	assert(cuDeviceGetByPCIBusId(&by_pci, "00000000:00:00.0") == CUDA_SUCCESS && by_pci == 0);
	assert(cuDeviceGetByPCIBusId(&by_pci, "00:00.0") == CUDA_SUCCESS && by_pci == 0);
	assert(cuDeviceGetByPCIBusId(&by_pci, "00:00") == CUDA_SUCCESS && by_pci == 0);
	assert(cuDeviceGetByPCIBusId(&by_pci, "0000:01:00.0") == CUDA_ERROR_INVALID_DEVICE);
	assert(cuDeviceGetByPCIBusId(&by_pci, "not-a-pci-id") == CUDA_ERROR_INVALID_VALUE);
	assert(cuDeviceGetByPCIBusId(NULL, bus) == CUDA_ERROR_INVALID_VALUE);
	assert(cuDeviceGetByPCIBusId(&by_pci, NULL) == CUDA_ERROR_INVALID_VALUE);

	int peer = -1;
	assert(cuDeviceCanAccessPeer(&peer, 0, 0) == CUDA_SUCCESS && peer == 0);
}

static void test_contexts(void)
{
	CUcontext pctx = NULL;
	unsigned int flags = 99;
	int active = -1;

	assert(cuDevicePrimaryCtxGetState(0, &flags, &active) == CUDA_SUCCESS && active == 0);
	assert(cuDevicePrimaryCtxRetain(&pctx, 0) == CUDA_SUCCESS && pctx != NULL);
	assert(cuDevicePrimaryCtxGetState(0, &flags, &active) == CUDA_SUCCESS && active == 1);
	assert(cuCtxDestroy_v2(pctx) == CUDA_ERROR_INVALID_CONTEXT);

	CUcontext ctx1 = NULL, cur = NULL, popped = NULL;
	assert(cuCtxCreate_v2(&ctx1, 0, 0) == CUDA_SUCCESS && ctx1 != NULL);
	assert(cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == ctx1);

	CUdevice cdev = -1;
	assert(cuCtxGetDevice(&cdev) == CUDA_SUCCESS && cdev == 0);
	assert(cuCtxSynchronize() == CUDA_SUCCESS);

	assert(cuCtxPushCurrent_v2(pctx) == CUDA_SUCCESS);
	assert(cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == pctx);
	assert(cuCtxPopCurrent_v2(&popped) == CUDA_SUCCESS && popped == pctx);
	assert(cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == ctx1);

	assert(cuCtxSetCurrent(NULL) == CUDA_SUCCESS);
	assert(cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == NULL);
	assert(cuCtxSetCurrent(ctx1) == CUDA_SUCCESS);
	assert(cuCtxDestroy_v2(ctx1) == CUDA_SUCCESS);
	assert(cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS);
	assert(cuDevicePrimaryCtxGetState(0, &flags, &active) == CUDA_SUCCESS && active == 0);
}

static void test_memory_and_chunking(struct mock_server *s)
{
	size_t free_b = 0, total_b = 0;
	assert(cuMemGetInfo_v2(&free_b, &total_b) == CUDA_SUCCESS);
	assert(free_b > 0 && total_b >= free_b);

	/* >16 MiB (20 MiB) HtoD + DtoH round-trip */
	const size_t big_sz = 20u * 1024u * 1024u;
	uint8_t *src = (uint8_t *)malloc(big_sz);
	uint8_t *dst = (uint8_t *)calloc(1, big_sz);
	assert(src && dst);
	for (size_t i = 0; i < big_sz; ++i)
		src[i] = (uint8_t)((i * 131u + 17u) & 0xffu);

	CUdeviceptr d_big = 0;
	assert(cuMemAlloc_v2(&d_big, big_sz) == CUDA_SUCCESS && d_big != 0);

	s->htod_calls = 0;
	s->dtoh_calls = 0;
	assert(cuMemcpyHtoD_v2(d_big, src, big_sz) == CUDA_SUCCESS);
	assert(s->htod_calls == 2u); /* 16 MiB + 4 MiB */

	assert(cuMemcpyDtoH_v2(dst, d_big, big_sz) == CUDA_SUCCESS);
	assert(s->dtoh_calls == 2u);
	assert(memcmp(src, dst, big_sz) == 0);

	assert(cuMemFree_v2(d_big) == CUDA_SUCCESS);
	free(src);
	free(dst);

	/* DtoD, memsetD8, memsetD32 (uniform + arbitrary 32-bit pattern) */
	CUdeviceptr d_a = 0, d_b = 0;
	assert(cuMemAlloc_v2(&d_a, 1024u) == CUDA_SUCCESS);
	assert(cuMemAlloc_v2(&d_b, 1024u) == CUDA_SUCCESS);

	assert(cuMemsetD8_v2(d_a, 0x5Au, 1024u) == CUDA_SUCCESS);
	assert(cuMemcpyDtoD_v2(d_b, d_a, 1024u) == CUDA_SUCCESS);
	uint8_t check8[1024];
	assert(cuMemcpyDtoH_v2(check8, d_b, sizeof(check8)) == CUDA_SUCCESS);
	for (size_t i = 0; i < sizeof(check8); ++i)
		assert(check8[i] == 0x5Au);

	/* Uniform 32-bit pattern */
	assert(cuMemsetD32_v2(d_a, 0xABABABABu, 256u) == CUDA_SUCCESS);
	uint32_t check32[256];
	assert(cuMemcpyDtoH_v2(check32, d_a, sizeof(check32)) == CUDA_SUCCESS);
	for (size_t i = 0; i < 256u; ++i)
		assert(check32[i] == 0xABABABABu);

	/* Non-uniform 32-bit pattern */
	assert(cuMemsetD32_v2(d_a, 0x12345678u, 256u) == CUDA_SUCCESS);
	assert(cuMemcpyDtoH_v2(check32, d_a, sizeof(check32)) == CUDA_SUCCESS);
	for (size_t i = 0; i < 256u; ++i)
		assert(check32[i] == 0x12345678u);

	assert(cuMemFree_v2(d_a) == CUDA_SUCCESS);
	assert(cuMemFree_v2(d_b) == CUDA_SUCCESS);

	/* Host alloc (16 KiB aligned) */
	void *hp = NULL;
	assert(cuMemHostAlloc(&hp, 4096u, 0u) == CUDA_SUCCESS && hp != NULL);
	assert(((uintptr_t)hp & 16383u) == 0u);
	assert(cuMemFreeHost(hp) == CUDA_SUCCESS);
}

static void test_modules_and_launch(struct mock_server *s)
{
	/* PTX refusal */
	const char *ptx = ".version 8.0\n.target sm_89\n";
	CUmodule mod = NULL;
	assert(cuModuleLoadData(&mod, ptx) == CUDA_ERROR_NOT_SUPPORTED);

	/* Minimal valid ELF64 header (64 bytes) */
	uint8_t elf64[64];
	memset(elf64, 0, sizeof(elf64));
	elf64[0] = 0x7fu;
	elf64[1] = 'E';
	elf64[2] = 'L';
	elf64[3] = 'F';
	elf64[4] = 2u; /* ELFCLASS64 */
	elf64[5] = 1u; /* ELFDATA2LSB */

	assert(cuModuleLoadData(&mod, elf64) == CUDA_SUCCESS && mod != NULL);
	pthread_mutex_lock(&s->mu);
	assert(s->mod_load_inline_calls == 1u && s->mod_load_fd_calls == 0u);
	pthread_mutex_unlock(&s->mu);

	/* <=16 MiB regular ELF file (inline path) and non-ELF file via cuModuleLoad */
	{
		uint8_t small_elf[64];
		memcpy(small_elf, elf64, sizeof(small_elf));
		small_elf[60] = 0xaau;
		small_elf[61] = 0xbbu;
		small_elf[62] = 0xccu;
		small_elf[63] = 0xddu;

		char small_tmpl[] = "/tmp/macnv_libcuda_small_XXXXXX";
		int sfd = mkstemp(small_tmpl);
		assert(sfd >= 0);
		assert(write(sfd, small_elf, sizeof(small_elf)) == (ssize_t)sizeof(small_elf));
		close(sfd);

		CUmodule small_file_mod = NULL;
		assert(cuModuleLoad(&small_file_mod, small_tmpl) == CUDA_SUCCESS &&
		       small_file_mod != NULL);
		(void)unlink(small_tmpl);
		pthread_mutex_lock(&s->mu);
		assert(s->mod_load_inline_calls == 2u && s->mod_load_fd_calls == 0u);
		assert(s->last_mod_nbytes == sizeof(small_elf));
		assert(s->last_mod_tail[0] == 0xaau && s->last_mod_tail[1] == 0xbbu &&
		       s->last_mod_tail[2] == 0xccu && s->last_mod_tail[3] == 0xddu);
		pthread_mutex_unlock(&s->mu);
		assert(cuModuleUnload(small_file_mod) == CUDA_SUCCESS);

		char ptx_tmpl[] = "/tmp/macnv_libcuda_ptx_XXXXXX";
		int pfd = mkstemp(ptx_tmpl);
		assert(pfd >= 0);
		assert(write(pfd, ptx, strlen(ptx)) == (ssize_t)strlen(ptx));
		close(pfd);
		CUmodule ptx_mod = NULL;
		assert(cuModuleLoad(&ptx_mod, ptx_tmpl) == CUDA_ERROR_NOT_SUPPORTED);
		(void)unlink(ptx_tmpl);
	}

	/* >16 MiB ELF64 cubin via cuModuleLoadData uses FD-backed transfer */
	{
		const size_t big_sz = 18u * 1024u * 1024u;
		uint8_t *big_elf = (uint8_t *)calloc(1, big_sz);
		assert(big_elf != NULL);
		big_elf[0] = 0x7fu;
		big_elf[1] = 'E';
		big_elf[2] = 'L';
		big_elf[3] = 'F';
		big_elf[4] = 2u;
		big_elf[5] = 1u;
		/* One section header at offset 64 covering [128, big_sz). */
		uint64_t shoff = 64u;
		uint16_t shentsize = 64u;
		uint16_t shnum = 1u;
		memcpy(big_elf + 40, &shoff, 8);
		memcpy(big_elf + 58, &shentsize, 2);
		memcpy(big_elf + 60, &shnum, 2);
		uint32_t sh_type = 1u; /* SHT_PROGBITS */
		uint64_t sh_offset = 128u;
		uint64_t sh_size = big_sz - 128u;
		memcpy(big_elf + 64 + 4, &sh_type, 4);
		memcpy(big_elf + 64 + 24, &sh_offset, 8);
		memcpy(big_elf + 64 + 32, &sh_size, 8);
		big_elf[big_sz - 4] = 0x11u;
		big_elf[big_sz - 3] = 0x22u;
		big_elf[big_sz - 2] = 0x33u;
		big_elf[big_sz - 1] = 0x44u;

		CUmodule big_mod = NULL;
		assert(cuModuleLoadData(&big_mod, big_elf) == CUDA_SUCCESS && big_mod != NULL);
		pthread_mutex_lock(&s->mu);
		assert(s->mod_load_fd_calls == 1u);
		assert(s->last_mod_nbytes == big_sz);
		assert(s->last_mod_tail[0] == 0x11u && s->last_mod_tail[1] == 0x22u &&
		       s->last_mod_tail[2] == 0x33u && s->last_mod_tail[3] == 0x44u);
		pthread_mutex_unlock(&s->mu);
		assert(cuModuleUnload(big_mod) == CUDA_SUCCESS);

		/* Also test cuModuleLoad from a >16 MiB file on disk */
		char tmpl[] = "/tmp/macnv_libcuda_big_XXXXXX";
		int tfd = mkstemp(tmpl);
		assert(tfd >= 0);
		big_elf[big_sz - 1] = 0x55u;
		size_t woff = 0;
		while (woff < big_sz) {
			ssize_t w = write(tfd, big_elf + woff, big_sz - woff);
			assert(w > 0);
			woff += (size_t)w;
		}
		close(tfd);
		CUmodule file_mod = NULL;
		assert(cuModuleLoad(&file_mod, tmpl) == CUDA_SUCCESS && file_mod != NULL);
		pthread_mutex_lock(&s->mu);
		assert(s->mod_load_fd_calls == 2u);
		assert(s->last_mod_nbytes == big_sz);
		assert(s->last_mod_tail[3] == 0x55u);
		pthread_mutex_unlock(&s->mu);
		assert(cuModuleUnload(file_mod) == CUDA_SUCCESS);

		/* Daemon -MACNV_LX_EIO / -MACNV_LX_EINVAL on module load map to INVALID_IMAGE,
		 * while -MACNV_LX_ENOMEM stays OUT_OF_MEMORY. */
		CUmodule bad_mod = NULL;
		pthread_mutex_lock(&s->mu);
		s->mod_load_force_status = -MACNV_LX_EIO;
		pthread_mutex_unlock(&s->mu);
		assert(cuModuleLoad(&bad_mod, tmpl) == CUDA_ERROR_INVALID_IMAGE);
		assert(cuModuleLoadData(&bad_mod, big_elf) == CUDA_ERROR_INVALID_IMAGE);

		pthread_mutex_lock(&s->mu);
		s->mod_load_force_status = -MACNV_LX_EINVAL;
		pthread_mutex_unlock(&s->mu);
		assert(cuModuleLoad(&bad_mod, tmpl) == CUDA_ERROR_INVALID_IMAGE);
		assert(cuModuleLoadData(&bad_mod, big_elf) == CUDA_ERROR_INVALID_IMAGE);
		assert(cuModuleLoadData(&bad_mod, elf64) == CUDA_ERROR_INVALID_IMAGE);

		pthread_mutex_lock(&s->mu);
		s->mod_load_force_status = -MACNV_LX_ENOMEM;
		pthread_mutex_unlock(&s->mu);
		assert(cuModuleLoad(&bad_mod, tmpl) == CUDA_ERROR_OUT_OF_MEMORY);
		assert(cuModuleLoadData(&bad_mod, big_elf) == CUDA_ERROR_OUT_OF_MEMORY);

		pthread_mutex_lock(&s->mu);
		s->mod_load_force_status = 0;
		pthread_mutex_unlock(&s->mu);
		(void)unlink(tmpl);

		/* Reject ELF64 claiming > MACNV_CUDA_MAX_MODULE_BYTES */
		uint64_t too_big = MACNV_CUDA_MAX_MODULE_BYTES + 1u - 128u;
		memcpy(big_elf + 64 + 32, &too_big, 8);
		assert(cuModuleLoadData(&bad_mod, big_elf) == CUDA_ERROR_INVALID_IMAGE);
		free(big_elf);

		/* Reject regular file > MACNV_CUDA_MAX_MODULE_BYTES */
		char big_tmpl[] = "/tmp/macnv_libcuda_ovf_XXXXXX";
		int bfd = mkstemp(big_tmpl);
		assert(bfd >= 0);
		assert(ftruncate(bfd, (off_t)(MACNV_CUDA_MAX_MODULE_BYTES + 1u)) == 0);
		close(bfd);
		assert(cuModuleLoad(&bad_mod, big_tmpl) == CUDA_ERROR_INVALID_IMAGE);
		(void)unlink(big_tmpl);
	}

	CUdeviceptr gptr = 0;
	size_t gsz = 0;
	assert(cuModuleGetGlobal_v2(&gptr, &gsz, mod, "g_const") == CUDA_SUCCESS);
	assert(gptr == 0xCAFE0000ull && gsz == 256u);

	CUfunction fn = NULL;
	assert(cuModuleGetFunction(&fn, mod, "saxpy") == CUDA_SUCCESS && fn != NULL);

	int attr = 0;
	assert(cuFuncGetAttribute(&attr, CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == CUDA_SUCCESS &&
	       attr == 32);
	assert(cuFuncGetAttribute(&attr, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) == CUDA_SUCCESS &&
	       attr == 1024);
	assert(cuFuncGetAttribute(&attr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) ==
	               CUDA_SUCCESS &&
	       attr == 512);
	assert(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 32768) ==
	       CUDA_SUCCESS);
	assert(cuFuncGetAttribute(&attr, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn) ==
	               CUDA_SUCCESS &&
	       attr == 32768);
	assert(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, -1) ==
	       CUDA_ERROR_INVALID_VALUE);
	assert(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 262144) ==
	       CUDA_ERROR_INVALID_VALUE);
	assert(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 50) ==
	       CUDA_SUCCESS);
	assert(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 101) ==
	       CUDA_ERROR_INVALID_VALUE);
	int blocks = 0;
	assert(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&blocks, fn, 256, 0, 0) ==
	               CUDA_SUCCESS &&
	       blocks >= 1);

	/* Launch via kernelParams (NOREPLY) + sync */
	uint64_t arg_ptr = 0x100020000ull;
	uint32_t arg_n = 4096u;
	float arg_alpha = 2.5f;
	void *kparams[3] = {&arg_ptr, &arg_n, &arg_alpha};

	assert(cuLaunchKernel(fn, 16, 1, 1, 256, 1, 1, 0, NULL, kparams, NULL) == CUDA_SUCCESS);
	assert(cuStreamSynchronize(NULL) == CUDA_SUCCESS);

	pthread_mutex_lock(&s->mu);
	assert(s->launch_calls == 1u);
	assert(s->last_launch.kernel_id == 0xBEEF0001ull);
	assert(s->last_launch.gx == 16u && s->last_launch.bx == 256u);
	assert(s->last_launch_params_len == 16u);
	uint64_t got_ptr = 0;
	uint32_t got_n = 0;
	float got_alpha = 0.0f;
	memcpy(&got_ptr, s->last_launch_params + 0, 8);
	memcpy(&got_n, s->last_launch_params + 8, 4);
	memcpy(&got_alpha, s->last_launch_params + 12, 4);
	pthread_mutex_unlock(&s->mu);
	assert(got_ptr == arg_ptr && got_n == arg_n && got_alpha == arg_alpha);

	/* Launch via cuLaunchKernelEx + extra buffer */
	uint8_t packed[16];
	memset(packed, 0xCC, sizeof(packed));
	size_t packed_sz = sizeof(packed);
	void *extra[] = {
		CU_LAUNCH_PARAM_BUFFER_POINTER,
		packed,
		CU_LAUNCH_PARAM_BUFFER_SIZE,
		&packed_sz,
		CU_LAUNCH_PARAM_END,
	};
	CUlaunchConfig cfg = {
		.gridDimX = 4,
		.gridDimY = 1,
		.gridDimZ = 1,
		.blockDimX = 128,
		.blockDimY = 1,
		.blockDimZ = 1,
		.sharedMemBytes = 512,
		.hStream = NULL,
		.attrs = (CUlaunchAttribute *)&packed,
		.numAttrs = 1,
	};
	assert(cuLaunchKernelEx(&cfg, fn, NULL, extra) == CUDA_SUCCESS);
	assert(cuStreamSynchronize(NULL) == CUDA_SUCCESS);

	pthread_mutex_lock(&s->mu);
	assert(s->launch_calls == 2u);
	assert(s->last_launch.dyn_smem == 512u);
	assert(s->last_launch_params_len == 16u);
	assert(memcmp(s->last_launch_params, packed, 16) == 0);
	pthread_mutex_unlock(&s->mu);

	free(fn);
	assert(cuModuleUnload(mod) == CUDA_SUCCESS);
}

static void test_streams_events_graphs(struct mock_server *s)
{
	CUstream st = NULL;
	CUevent ev = NULL;
	assert(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS && st != NULL);
	assert(cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS && ev != NULL);

	s->event_ready = false;
	assert(cuEventRecord(ev, st) == CUDA_SUCCESS);
	assert(cuEventQuery(ev) == CUDA_ERROR_NOT_READY);
	assert(cuStreamWaitEvent(st, ev, 0u) == CUDA_SUCCESS);
	assert(cuEventSynchronize(ev) == CUDA_SUCCESS);
	assert(cuEventQuery(ev) == CUDA_SUCCESS);

	/* Hardware event elapsed timing (positive, negative, not-ready, disabled/invalid) */
	CUevent ev2 = NULL;
	assert(cuEventCreate(&ev2, CU_EVENT_DEFAULT) == CUDA_SUCCESS && ev2 != NULL);
	assert(cuEventRecord(ev2, st) == CUDA_SUCCESS);

	float elapsed_ms = 0.0f;
	s->event_elapsed_status = 0;
	s->event_elapsed_ns = 2500000; /* 2.5 ms */
	assert(cuEventElapsedTime(&elapsed_ms, ev, ev2) == CUDA_SUCCESS);
	assert(elapsed_ms > 2.49f && elapsed_ms < 2.51f);

	s->event_elapsed_ns = -1250000; /* -1.25 ms */
	assert(cuEventElapsedTime(&elapsed_ms, ev2, ev) == CUDA_SUCCESS);
	assert(elapsed_ms < -1.24f && elapsed_ms > -1.26f);

	s->event_elapsed_status = -MACNV_LX_EAGAIN;
	assert(cuEventElapsedTime(&elapsed_ms, ev, ev2) == CUDA_ERROR_NOT_READY);

	s->event_elapsed_status = -MACNV_LX_EBADF;
	assert(cuEventElapsedTime(&elapsed_ms, ev, ev2) == CUDA_ERROR_INVALID_HANDLE);

	assert(cuEventElapsedTime(NULL, ev, ev2) == CUDA_ERROR_INVALID_VALUE);
	assert(cuEventElapsedTime(&elapsed_ms, NULL, ev2) == CUDA_ERROR_INVALID_HANDLE);
	assert(cuEventElapsedTime(&elapsed_ms, ev, NULL) == CUDA_ERROR_INVALID_HANDLE);
	s->event_elapsed_status = 0;
	assert(cuEventDestroy_v2(ev2) == CUDA_SUCCESS);
	/* Graph capture, instantiate, launch, refcounted destroy */
	CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
	assert(cuStreamIsCapturing(st, &cap) == CUDA_SUCCESS &&
	       cap == CU_STREAM_CAPTURE_STATUS_NONE);
	assert(cuStreamBeginCapture_v2(st, CU_STREAM_CAPTURE_MODE_GLOBAL) == CUDA_SUCCESS);
	assert(cuStreamIsCapturing(st, &cap) == CUDA_SUCCESS &&
	       cap == CU_STREAM_CAPTURE_STATUS_ACTIVE);

	CUgraph g = NULL;
	CUgraphExec ge = NULL;
	assert(cuStreamEndCapture(st, &g) == CUDA_SUCCESS && g != NULL);
	assert(cuStreamIsCapturing(st, &cap) == CUDA_SUCCESS &&
	       cap == CU_STREAM_CAPTURE_STATUS_NONE);

	assert(cuGraphInstantiate(&ge, g, NULL, NULL, 0) == CUDA_SUCCESS && ge != NULL);
	assert(cuGraphLaunch(ge, st) == CUDA_SUCCESS);

	assert(cuGraphDestroy(g) == CUDA_SUCCESS);
	assert(s->graph_destroy_calls == 0u); /* still held by ge */
	assert(cuGraphExecDestroy(ge) == CUDA_SUCCESS);
	assert(s->graph_destroy_calls == 1u);

	assert(cuEventDestroy_v2(ev) == CUDA_SUCCESS);
	assert(cuStreamDestroy_v2(st) == CUDA_SUCCESS);
}

static void test_not_supported_and_errors(void)
{
	CUdeviceptr dp = 0;
	assert(cuMemHostGetDevicePointer_v2(&dp, NULL, 0) == CUDA_ERROR_INVALID_VALUE);
	void *fallback_hp = NULL;
	assert(cuMemHostAlloc(&fallback_hp, 4096u, 0u) == CUDA_SUCCESS && fallback_hp != NULL);
	assert(cuMemHostGetDevicePointer_v2(&dp, fallback_hp, 0) == CUDA_ERROR_NOT_SUPPORTED);
	assert(cuMemFreeHost(fallback_hp) == CUDA_SUCCESS);
	assert(cuMemHostAlloc(&fallback_hp, 4096u, CU_MEMHOSTALLOC_DEVICEMAP) ==
	       CUDA_ERROR_NOT_SUPPORTED);
	float ms = 0.0f;
	assert(cuEventElapsedTime(&ms, NULL, NULL) == CUDA_ERROR_INVALID_HANDLE);
	assert(cuLaunchCooperativeKernel(NULL, 1, 1, 1, 1, 1, 1, 0, NULL, NULL) ==
	       CUDA_ERROR_NOT_SUPPORTED);

	CUgraphExecUpdateResult res = CU_GRAPH_EXEC_UPDATE_SUCCESS;
	assert(cuGraphExecUpdate(NULL, NULL, NULL, &res) == CUDA_ERROR_NOT_SUPPORTED);
	assert(res == CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED);

	const char *str = NULL;
	assert(cuGetErrorName(CUDA_ERROR_NOT_SUPPORTED, &str) == CUDA_SUCCESS);
	assert(strcmp(str, "CUDA_ERROR_NOT_SUPPORTED") == 0);
	assert(cuGetErrorString(CUDA_SUCCESS, &str) == CUDA_SUCCESS);
	assert(strcmp(str, "no error") == 0);
}

int main(void)
{
	struct mock_server srv;
	start_mock_server(&srv);

	test_init_and_device();
	test_contexts();
	test_memory_and_chunking(&srv);
	test_modules_and_launch(&srv);
	test_streams_events_graphs(&srv);
	test_not_supported_and_errors();

	stop_mock_server(&srv);
	printf("test_macnv_libcuda: PASS\n");
	return 0;
}
