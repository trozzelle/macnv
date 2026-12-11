/*
 * test_macnv_phase3_live.c — Live Apple Silicon Metal + NVIDIA RTX 3090
 * end-to-end verification gate for macnv Phase 3:
 *   1. Pinned DART slab allocation via cuMemHostAlloc + cuMemHostGetDevicePointer_v2
 *      + cudaHostGetDevicePointer + direct GPU access via cuMemcpyDtoD / cuMemsetD8.
 *   2. Zero-copy Apple Silicon Metal <-> RTX 3090 4-slot cross-GPU ring round-trip
 *      (16 iterations x 64 KiB: Metal MSL producer -> RTX 3090 copy2d kernel directly
 *      across pinned DART slab GPU VAs -> Metal MSL XOR consumer -> bit-exact verify).
 *   3. Zero-copy Apple Silicon Metal <-> RTX 3090 cuBLAS SGEMM round-trip directly in
 *      one shared pinned DART slab (Metal writes A & B -> RTX 3090 cublasSgemm writes C
 *      -> Metal adds bias -> exact CPU reference parity).
 *   4. Abrupt child process exit (_exit without freeing 1 MiB pinned slab) -> macnvd
 *      reclaims slab bytes automatically.
 *   5. Live power telemetry (MACNV_OP_POWER_GET) and read-only / writable POWER_SET gate.
 */
#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv/cublas_v2.h"
#include "macnv/cuda_driver.h"
#include "macnv/cuda_runtime.h"
#include "macnv/metal.h"
#include "macnv/metal_cuda.h"
#include "macnv/metal_ring.h"
#include "macnv/wire.h"

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK_CU(expr)                                                                             \
	do {                                                                                       \
		CUresult _r = (expr);                                                              \
		if (_r != CUDA_SUCCESS) {                                                          \
			const char *_n = NULL;                                                     \
			cuGetErrorName(_r, &_n);                                                   \
			fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__, __LINE__, #expr,  \
			        (int)_r, _n ? _n : "?");                                           \
			exit(1);                                                                   \
		}                                                                                  \
	} while (0)

#define CHECK_RT(expr)                                                                             \
	do {                                                                                       \
		cudaError_t _r = (expr);                                                           \
		if (_r != cudaSuccess) {                                                           \
			fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__, __LINE__, #expr,  \
			        (int)_r, cudaGetErrorName(_r));                                    \
			exit(1);                                                                   \
		}                                                                                  \
	} while (0)

#define CHECK_BLAS(expr)                                                                           \
	do {                                                                                       \
		cublasStatus_t _r = (expr);                                                        \
		if (_r != CUBLAS_STATUS_SUCCESS) {                                                 \
			fprintf(stderr, "FAIL %s:%d: %s -> %d\n", __FILE__, __LINE__, #expr,       \
			        (int)_r);                                                          \
			exit(1);                                                                   \
		}                                                                                  \
	} while (0)

#define CHECK_ZERO(expr)                                                                           \
	do {                                                                                       \
		int _r = (expr);                                                                   \
		if (_r != 0) {                                                                     \
			fprintf(stderr, "FAIL %s:%d: %s -> %d\n", __FILE__, __LINE__, #expr, _r);  \
			exit(1);                                                                   \
		}                                                                                  \
	} while (0)

static int adapter_host_alloc(void **pp, size_t bytesize, unsigned int flags)
{
	return (int)cuMemHostAlloc(pp, bytesize, flags);
}

static int adapter_host_get_devptr(uint64_t *pdptr, void *p, unsigned int flags)
{
	CUdeviceptr dp = 0;
	CUresult cr = cuMemHostGetDevicePointer_v2(&dp, p, flags);
	if (cr != CUDA_SUCCESS)
		return (int)cr;
	*pdptr = (uint64_t)dp;
	return 0;
}

static int adapter_host_free(void *p)
{
	return (int)cuMemFreeHost(p);
}

static uint64_t query_slab_used(const char *sock_path, uint64_t *pool_out, uint32_t *nslabs_out)
{
	int fd = -1;
	CHECK_ZERO(macnv_wire_connect(sock_path, &fd));
	struct macnv_slab_info_resp info;
	int32_t st = 0;
	CHECK_ZERO(macnv_wire_slab_info(fd, 1, &info, &st));
	close(fd);
	assert(st == 0);
	if (pool_out)
		*pool_out = info.pool_bytes;
	if (nslabs_out)
		*nslabs_out = info.nslabs;
	return info.used_bytes;
}

static const char *k_msl_fill_u32 = "#include <metal_stdlib>\n"
				    "using namespace metal;\n"
				    "kernel void fill_u32(device uint *buf [[buffer(0)]],\n"
				    "                     constant uint &seed [[buffer(1)]],\n"
				    "                     uint tid [[thread_position_in_grid]]) {\n"
				    "    buf[tid] = seed + tid * 3u + 7u;\n"
				    "}\n";

static const char *k_msl_xor_u32 = "#include <metal_stdlib>\n"
				   "using namespace metal;\n"
				   "kernel void xor_u32(device uint *buf [[buffer(0)]],\n"
				   "                    constant uint &mask [[buffer(1)]],\n"
				   "                    uint tid [[thread_position_in_grid]]) {\n"
				   "    buf[tid] = buf[tid] ^ mask;\n"
				   "}\n";

static const char *k_msl_fill_gemm =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"kernel void fill_gemm(device float *base [[buffer(0)]],\n"
	"                      constant uint &n [[buffer(1)]],\n"
	"                      uint tid [[thread_position_in_grid]]) {\n"
	"    uint nn = n * n;\n"
	"    if (tid < nn) {\n"
	"        uint r = tid % n;\n"
	"        uint c = tid / n;\n"
	"        base[tid] = float((r + 1u) + (c % 5u)) * 0.25f;\n"
	"        base[nn + tid] = float((c + 1u) + (r % 3u)) * 0.5f;\n"
	"        base[2u * nn + tid] = 0.0f;\n"
	"    }\n"
	"}\n";

static const char *k_msl_bias_f32 = "#include <metal_stdlib>\n"
				    "using namespace metal;\n"
				    "kernel void bias_f32(device float *buf [[buffer(0)]],\n"
				    "                     constant float &bias [[buffer(1)]],\n"
				    "                     uint tid [[thread_position_in_grid]]) {\n"
				    "    buf[tid] += bias;\n"
				    "}\n";

int main(int argc, char **argv)
{
	if (argc >= 2 && strcmp(argv[1], "--crash-slab-child") == 0) {
		CHECK_CU(cuInit(0));
		void *leaked = NULL;
		CHECK_CU(cuMemHostAlloc(&leaked, 1024u * 1024u, CU_MEMHOSTALLOC_DEVICEMAP));
		assert(leaked != NULL);
		memset(leaked, 0xCC, 4096u);
		_exit(0);
	}

	const char *sock_path = getenv("MACNV_SOCKET");
	if (!sock_path || !sock_path[0])
		sock_path = MACNV_DEFAULT_SOCK_PATH;

	CHECK_CU(cuInit(0));
	CUdevice dev = -1;
	CHECK_CU(cuDeviceGet(&dev, 0));
	char nv_name[256] = {0};
	CHECK_CU(cuDeviceGetName(nv_name, sizeof(nv_name), dev));
	CUcontext ctx = NULL;
	CHECK_CU(cuDevicePrimaryCtxRetain(&ctx, dev));
	CHECK_CU(cuCtxSetCurrent(ctx));

	macnv_metal_ctx_t *mctx = NULL;
	CHECK_ZERO(macnv_metal_ctx_create(&mctx));
	struct macnv_metal_device_info minfo;
	CHECK_ZERO(macnv_metal_get_device_info(mctx, &minfo));

	uint64_t pool_bytes = 0;
	uint32_t nslabs = 0;
	uint64_t baseline_used = query_slab_used(sock_path, &pool_bytes, &nslabs);
	printf("phase3-live: Metal='%s' (unified=%u) <-> NVIDIA='%s' | slabs=%u pool=%llu MiB "
	       "baseline_used=%llu KiB\n",
	       minfo.name, minfo.has_unified_memory, nv_name, nslabs,
	       (unsigned long long)(pool_bytes >> 20), (unsigned long long)(baseline_used >> 10));
	assert(pool_bytes > 0 && nslabs > 0);

	/* 1. Direct pinned DART slab + GPU VA access */
	{
		void *hp = NULL;
		CHECK_CU(cuMemHostAlloc(&hp, 256u * 1024u, CU_MEMHOSTALLOC_DEVICEMAP));
		assert(hp != NULL && (((uintptr_t)hp) & 16383u) == 0);
		CUdeviceptr dp = 0, dp_off = 0;
		CHECK_CU(cuMemHostGetDevicePointer_v2(&dp, hp, 0));
		CHECK_CU(cuMemHostGetDevicePointer_v2(&dp_off, (uint8_t *)hp + 16384u, 0));
		assert(dp != 0 && dp_off == dp + 16384u);

		void *rt_dp = NULL;
		CHECK_RT(cudaHostGetDevicePointer(&rt_dp, hp, 0));
		assert((CUdeviceptr)(uintptr_t)rt_dp == dp);

		/* Write first 16 KiB on CPU, GPU D2D copies into second 16 KiB directly in DART! */
		uint32_t *w = (uint32_t *)hp;
		for (uint32_t i = 0; i < 4096u; ++i) {
			w[i] = 0x12340000u + i;
			w[4096u + i] = 0u;
		}
		macnv_metal_barrier_publish();
		CHECK_CU(cuMemcpyDtoD_v2(dp_off, dp, 16384u));
		CHECK_CU(cuCtxSynchronize());
		macnv_metal_barrier_acquire();
		for (uint32_t i = 0; i < 4096u; ++i)
			assert(w[4096u + i] == 0x12340000u + i);

		/* GPU memset directly on pinned DART slab VA. */
		CHECK_CU(cuMemsetD8_v2(dp, 0x5Au, 16384u));
		CHECK_CU(cuCtxSynchronize());
		macnv_metal_barrier_acquire();
		for (size_t i = 0; i < 16384u; ++i)
			assert(((const uint8_t *)hp)[i] == 0x5Au);

		CHECK_CU(cuMemFreeHost(hp));
		assert(query_slab_used(sock_path, NULL, NULL) == baseline_used);
		printf("  [PASS] pinned_dart_slab_direct_gpu_access\n");
	}

	/* 2. Zero-copy Metal <-> RTX 3090 4-slot cross-GPU ring round-trip */
	{
		const struct macnv_metal_cuda_fns cfns = {
			.host_alloc = adapter_host_alloc,
			.host_get_device_pointer = adapter_host_get_devptr,
			.host_free = adapter_host_free,
		};
		const uint32_t nslots = 4u;
		const size_t slot_bytes = 64u * 1024u;
		const size_t arena_bytes = (size_t)nslots * slot_bytes;
		const uint32_t words_per_slot = (uint32_t)(slot_bytes / sizeof(uint32_t));

		macnv_metal_buf_t *buf_in = NULL;
		macnv_metal_buf_t *buf_out = NULL;
		CHECK_ZERO(macnv_metal_cuda_alloc(mctx, &cfns, arena_bytes, 0u,
		                                  MACNV_METAL_FLAG_ZERO_COPY_ONLY, &buf_in));
		CHECK_ZERO(macnv_metal_cuda_alloc(mctx, &cfns, arena_bytes, 0u,
		                                  MACNV_METAL_FLAG_ZERO_COPY_ONLY, &buf_out));

		struct macnv_metal_buf_info bi, bo;
		CHECK_ZERO(macnv_metal_buf_get_info(buf_in, &bi));
		CHECK_ZERO(macnv_metal_buf_get_info(buf_out, &bo));
		assert(bi.is_zero_copy && bo.is_zero_copy);
		assert(bi.nv_gpuva != 0 && bo.nv_gpuva != 0);

		macnv_metal_ring_t *ring = NULL;
		CHECK_ZERO(macnv_metal_ring_create_for_buf(buf_in, nslots, slot_bytes, &ring));

		char err[256] = {0};
		macnv_metal_pipeline_t *p_fill = NULL;
		macnv_metal_pipeline_t *p_xor = NULL;
		CHECK_ZERO(macnv_metal_pipeline_compile_msl(mctx, k_msl_fill_u32, "fill_u32",
		                                            &p_fill, err, sizeof(err)));
		CHECK_ZERO(macnv_metal_pipeline_compile_msl(mctx, k_msl_xor_u32, "xor_u32", &p_xor,
		                                            err, sizeof(err)));

		const uint32_t xor_mask = 0xA5A55A5Au;
		for (uint32_t iter = 0; iter < 16u; ++iter) {
			struct macnv_metal_ring_slot wslot;
			CHECK_ZERO(macnv_metal_ring_acquire_write(ring, 5000000000ULL, &wslot));
			uint32_t seed = (iter + 1u) * 100000u + wslot.slot_index * 1000u;
			/* Apple Silicon Metal writes directly into zero-copy DART slab slot. */
			CHECK_ZERO(macnv_metal_dispatch_1d(mctx, p_fill, buf_in, wslot.byte_offset,
			                                   &seed, sizeof(seed), words_per_slot,
			                                   true));
			CHECK_ZERO(macnv_metal_ring_publish(ring, wslot.slot_index, slot_bytes,
			                                    MACNV_METAL_DIR_METAL_TO_NV, iter));
			struct macnv_metal_ring_slot rslot;
			CHECK_ZERO(macnv_metal_ring_acquire_read(ring, 5000000000ULL, &rslot));
			assert(rslot.slot_index == wslot.slot_index && rslot.tag == iter);

			/* RTX 3090 copy2d compute kernel reads buf_in directly over Thunderbolt
			 * DART and writes buf_out directly over Thunderbolt DART (zero staging). */
			CHECK_RT(cudaMemcpy2DAsync(
				(void *)(uintptr_t)(bo.nv_gpuva + rslot.byte_offset), 4096u,
				(const void *)(uintptr_t)(bi.nv_gpuva + rslot.byte_offset), 4096u,
				4096u, slot_bytes / 4096u, cudaMemcpyDeviceToDevice, NULL));
			CHECK_RT(cudaDeviceSynchronize());

			CHECK_ZERO(macnv_metal_buf_sync_to_metal(buf_out, rslot.byte_offset,
			                                         slot_bytes));
			/* Apple Silicon Metal XORs RTX 3090's output in-place. */
			CHECK_ZERO(macnv_metal_dispatch_1d(mctx, p_xor, buf_out, rslot.byte_offset,
			                                   &xor_mask, sizeof(xor_mask),
			                                   words_per_slot, true));

			const uint32_t *out_w =
				(const uint32_t *)((const uint8_t *)bo.cpu_ptr + rslot.byte_offset);
			for (uint32_t t = 0; t < words_per_slot; ++t) {
				uint32_t expect = (seed + t * 3u + 7u) ^ xor_mask;
				if (out_w[t] != expect) {
					fprintf(stderr,
					        "FAIL ring mismatch iter=%u slot=%u tid=%u "
					        "got=0x%08x expect=0x%08x\n",
					        iter, rslot.slot_index, t, out_w[t], expect);
					exit(1);
				}
			}
			CHECK_ZERO(macnv_metal_ring_release_read(ring, rslot.slot_index));
		}
		macnv_metal_pipeline_destroy(p_xor);
		macnv_metal_pipeline_destroy(p_fill);
		CHECK_ZERO(macnv_metal_ring_destroy(ring));
		CHECK_ZERO(macnv_metal_buf_destroy(buf_out));
		CHECK_ZERO(macnv_metal_buf_destroy(buf_in));
		assert(query_slab_used(sock_path, NULL, NULL) == baseline_used);
		printf("  [PASS] zero_copy_metal_rtx3090_ring_16x64k (is_zero_copy=true)\n");
	}

	/* 3. Zero-copy Metal <-> RTX 3090 cuBLAS SGEMM directly on one shared DART slab */
	{
		const struct macnv_metal_cuda_fns cfns = {
			.host_alloc = adapter_host_alloc,
			.host_get_device_pointer = adapter_host_get_devptr,
			.host_free = adapter_host_free,
		};
		const uint32_t N = 64u;
		const size_t mat_bytes = (size_t)N * N * sizeof(float);
		const size_t total_bytes = 3u * mat_bytes; /* 48 KiB -> rounded to 48 KiB (3x16K) */

		macnv_metal_buf_t *buf = NULL;
		CHECK_ZERO(macnv_metal_cuda_alloc(mctx, &cfns, total_bytes, 0u,
		                                  MACNV_METAL_FLAG_ZERO_COPY_ONLY, &buf));
		struct macnv_metal_buf_info bi;
		CHECK_ZERO(macnv_metal_buf_get_info(buf, &bi));
		assert(bi.is_zero_copy);

		char err[256] = {0};
		macnv_metal_pipeline_t *p_fill = NULL;
		macnv_metal_pipeline_t *p_bias = NULL;
		CHECK_ZERO(macnv_metal_pipeline_compile_msl(mctx, k_msl_fill_gemm, "fill_gemm",
		                                            &p_fill, err, sizeof(err)));
		CHECK_ZERO(macnv_metal_pipeline_compile_msl(mctx, k_msl_bias_f32, "bias_f32",
		                                            &p_bias, err, sizeof(err)));

		/* Metal fills A and B directly in the shared DART slab. */
		CHECK_ZERO(
			macnv_metal_dispatch_1d(mctx, p_fill, buf, 0u, &N, sizeof(N), N * N, true));
		CHECK_ZERO(macnv_metal_buf_sync_to_nv(buf, 0u, total_bytes));

		/* RTX 3090 computes C = A * B directly from/to the same DART slab GPU VAs! */
		cublasHandle_t blas = NULL;
		CHECK_BLAS(cublasCreate_v2(&blas));
		float alpha = 1.0f, beta = 0.0f;
		const float *dA = (const float *)(uintptr_t)(bi.nv_gpuva);
		const float *dB = (const float *)(uintptr_t)(bi.nv_gpuva + mat_bytes);
		float *dC = (float *)(uintptr_t)(bi.nv_gpuva + 2u * mat_bytes);
		CHECK_BLAS(cublasSgemm_v2(blas, CUBLAS_OP_N, CUBLAS_OP_N, (int)N, (int)N, (int)N,
		                          &alpha, dA, (int)N, dB, (int)N, &beta, dC, (int)N));
		CHECK_RT(cudaDeviceSynchronize());
		CHECK_BLAS(cublasDestroy_v2(blas));

		/* Metal adds bias = 1.5f directly to C in the shared DART slab. */
		float bias = 1.5f;
		CHECK_ZERO(macnv_metal_buf_sync_to_metal(buf, 2u * mat_bytes, mat_bytes));
		CHECK_ZERO(macnv_metal_dispatch_1d(mctx, p_bias, buf, 2u * mat_bytes, &bias,
		                                   sizeof(bias), N * N, true));

		/* Verify exact parity against CPU reference (column-major). */
		const float *hA = (const float *)bi.cpu_ptr;
		const float *hB = hA + (size_t)N * N;
		const float *hC = hB + (size_t)N * N;
		double max_err = 0.0;
		for (uint32_t col = 0; col < N; ++col) {
			for (uint32_t row = 0; row < N; ++row) {
				double acc = 0.0;
				for (uint32_t k = 0; k < N; ++k)
					acc += (double)hA[row + k * N] * (double)hB[k + col * N];
				double expect = acc + (double)bias;
				double diff = fabs((double)hC[row + col * N] - expect);
				if (diff > max_err)
					max_err = diff;
			}
		}
		assert(max_err < 1e-2);
		macnv_metal_pipeline_destroy(p_bias);
		macnv_metal_pipeline_destroy(p_fill);
		CHECK_ZERO(macnv_metal_buf_destroy(buf));
		assert(query_slab_used(sock_path, NULL, NULL) == baseline_used);
		printf("  [PASS] zero_copy_metal_rtx3090_cublas_sgemm (64x64 max_err=%.6f)\n",
		       max_err);
	}

	/* 4. Client crash-disconnect slab leak check */
	{
		pid_t pid = fork();
		assert(pid >= 0);
		if (pid == 0) {
			execl(argv[0], argv[0], "--crash-slab-child", (char *)NULL);
			_exit(127);
		}
		int wstatus = 0;
		assert(waitpid(pid, &wstatus, 0) == pid);
		assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

		uint64_t after = UINT64_MAX;
		for (int tries = 0; tries < 50; ++tries) {
			after = query_slab_used(sock_path, NULL, NULL);
			if (after == baseline_used)
				break;
			usleep(20000);
		}
		assert(after == baseline_used);
		printf("  [PASS] crash_disconnect_slab_reclaim (used=%llu KiB == baseline)\n",
		       (unsigned long long)(after >> 10));
	}

	/* 5. Power telemetry & read-only / writable POWER_SET gate */
	{
		struct macnv_power_state_resp ps;
		int32_t st = 0;
		CHECK_ZERO(macnv_wire_power_get(sock_path, &ps, &st));
		assert(st == 0);
		printf("  [INFO] power_get: caps=0x%x src=0x%x now=%u mW limit=%u mW (min=%u "
		       "default=%u max=%u; 0 = unknown)\n",
		       ps.caps_mask, ps.source_mask, ps.power_now_mw, ps.power_limit_current_mw,
		       ps.power_limit_min_mw, ps.power_limit_default_mw, ps.power_limit_max_mw);
		assert((ps.caps_mask & MACNV_POWER_CAP_POWER_NOW) != 0);
		assert((ps.caps_mask & MACNV_POWER_CAP_POWER_LIMIT) != 0);
		assert(ps.power_limit_current_mw > 0);

		struct macnv_power_set_req req;
		memset(&req, 0, sizeof(req));
		req.set_mask = MACNV_POWER_FIELD_POWER_LIMIT;
		if (ps.power_limit_min_mw < ps.power_limit_max_mw) {
			/* Writable: test safe lower cap and restore default. */
			req.power_limit_mw = ps.power_limit_default_mw - 20000u;
			CHECK_ZERO(macnv_wire_power_set(sock_path, &req, &ps, &st));
			assert(st == 0 && ps.power_limit_current_mw == req.power_limit_mw);
			memset(&req, 0, sizeof(req));
			req.reset_mask = MACNV_POWER_FIELD_POWER_LIMIT;
			CHECK_ZERO(macnv_wire_power_set(sock_path, &req, &ps, &st));
			assert(st == 0);
			printf("  [PASS] power_control_writable_roundtrip\n");
		} else {
			/*
			 * Graceful read-only fallback on GSP-RM 570.144 MIT headers: only the enforced
			 * limit is known, so every bound reads 0 (unknown).
			 */
			assert(ps.power_limit_min_mw == 0 && ps.power_limit_default_mw == 0 &&
			       ps.power_limit_max_mw == 0);
			req.power_limit_mw = ps.power_limit_current_mw;
			CHECK_ZERO(macnv_wire_power_set(sock_path, &req, &ps, &st));
			assert(st == -MACNV_LX_EOPNOTSUPP);
			printf("  [PASS] power_telemetry_and_graceful_readonly_fallback\n");
		}
	}

	macnv_metal_ctx_destroy(mctx);
	printf("test_macnv_phase3_live: ALL PASSED\n");
	return 0;
}
