/*
 * libcublas.c — macnv Phase 2 cuBLAS v2 shim layered strictly on libcuda.
 *
 * SPDX-License-Identifier: MIT
 *
 * Zero dependency on tinynv or Wire v3; all device memory, module loading,
 * stream queries, and kernel launches go through include/macnv/cuda_driver.h.
 */
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "macnv/cublas_v2.h"
#include "macnv/cuda_driver.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Handle, module cache, and kernel parameter ABI                            */
/* ------------------------------------------------------------------------- */

#define SPLITK_WS_BYTES (8u << 20)
#define SPLITK_CNT_N 16384u
#define KERNEL_CACHE_CAP 64u

struct cublasContext {
	CUstream stream;
	cublasMath_t math_mode;
	CUdeviceptr ws;
	CUdeviceptr cnt;
	size_t ws_bytes;
	int ws_owned;
	int ws_refused;
	int sm_count;
};

struct kernel_entry {
	char name[64];
	CUfunction func;
};

static pthread_mutex_t g_mod_mu = PTHREAD_MUTEX_INITIALIZER;
static CUmodule g_mod = NULL;
static int g_mod_cc_major = -1;
static int g_mod_cc_minor = -1;
static struct kernel_entry g_kernel_cache[KERNEL_CACHE_CAP];

struct __attribute__((packed)) gemm_f32_params {
	uint64_t A;
	uint64_t B;
	uint64_t C;
	int32_t m;
	int32_t n;
	int32_t k;
	int32_t lda;
	int32_t ldb;
	int32_t ldc;
	float alpha;
	float beta;
	int32_t opA;
	int32_t opB;
	int32_t in_dtype;
	int32_t out_dtype;
};

_Static_assert(offsetof(struct gemm_f32_params, A) == 0x00 &&
                       offsetof(struct gemm_f32_params, B) == 0x08 &&
                       offsetof(struct gemm_f32_params, C) == 0x10 &&
                       offsetof(struct gemm_f32_params, m) == 0x18 &&
                       offsetof(struct gemm_f32_params, alpha) == 0x30 &&
                       offsetof(struct gemm_f32_params, opA) == 0x38 &&
                       offsetof(struct gemm_f32_params, out_dtype) == 0x44 &&
                       sizeof(struct gemm_f32_params) == 0x48,
               "gemm_f32_params ABI mismatch");

struct __attribute__((packed)) gemm_tc_params {
	uint64_t A;
	uint64_t B;
	uint64_t C;
	int64_t sA;
	int64_t sB;
	int64_t sC;
	int32_t m;
	int32_t n;
	int32_t k;
	int32_t lda;
	int32_t ldb;
	int32_t ldc;
	float alpha;
	float beta;
	int32_t opA;
	int32_t opB;
	int32_t out_dtype;
};

_Static_assert(offsetof(struct gemm_tc_params, A) == 0x00 &&
                       offsetof(struct gemm_tc_params, sA) == 0x18 &&
                       offsetof(struct gemm_tc_params, m) == 0x30 &&
                       offsetof(struct gemm_tc_params, alpha) == 0x48 &&
                       offsetof(struct gemm_tc_params, opA) == 0x50 &&
                       offsetof(struct gemm_tc_params, out_dtype) == 0x58 &&
                       sizeof(struct gemm_tc_params) == 0x5c,
               "gemm_tc_params ABI mismatch");

struct __attribute__((packed)) gemm_tc2_params {
	uint64_t A;
	uint64_t B;
	uint64_t C;
	int64_t sA;
	int64_t sB;
	int64_t sC;
	int32_t m;
	int32_t n;
	int32_t k;
	int32_t lda;
	int32_t ldb;
	int32_t ldc;
	float alpha;
	float beta;
	int32_t out_dtype;
};

_Static_assert(offsetof(struct gemm_tc2_params, A) == 0x00 &&
                       offsetof(struct gemm_tc2_params, sA) == 0x18 &&
                       offsetof(struct gemm_tc2_params, m) == 0x30 &&
                       offsetof(struct gemm_tc2_params, alpha) == 0x48 &&
                       offsetof(struct gemm_tc2_params, out_dtype) == 0x50 &&
                       sizeof(struct gemm_tc2_params) == 0x54,
               "gemm_tc2_params ABI mismatch");

struct __attribute__((packed)) gemm_tc2k_params {
	uint64_t A;
	uint64_t B;
	uint64_t C;
	int64_t sA;
	int64_t sB;
	int64_t sC;
	int32_t m;
	int32_t n;
	int32_t k;
	int32_t lda;
	int32_t ldb;
	int32_t ldc;
	float alpha;
	float beta;
	int32_t out_dtype;
	uint32_t pad;
	uint64_t ws;
	uint64_t cnt;
	int32_t S;
};

_Static_assert(offsetof(struct gemm_tc2k_params, out_dtype) == 0x50 &&
                       offsetof(struct gemm_tc2k_params, ws) == 0x58 &&
                       offsetof(struct gemm_tc2k_params, cnt) == 0x60 &&
                       offsetof(struct gemm_tc2k_params, S) == 0x68 &&
                       sizeof(struct gemm_tc2k_params) == 0x6c,
               "gemm_tc2k_params ABI mismatch");

struct __attribute__((packed)) trsm_rupn_f32_params {
	uint64_t A;
	uint64_t X;
	int32_t k;
	int32_t n;
	int32_t lda;
	int32_t ldb;
	float alpha;
};

_Static_assert(offsetof(struct trsm_rupn_f32_params, A) == 0x00 &&
                       offsetof(struct trsm_rupn_f32_params, X) == 0x08 &&
                       offsetof(struct trsm_rupn_f32_params, k) == 0x10 &&
                       offsetof(struct trsm_rupn_f32_params, alpha) == 0x20 &&
                       sizeof(struct trsm_rupn_f32_params) == 0x24,
               "trsm_rupn_f32_params ABI mismatch");

/* ------------------------------------------------------------------------- */
/* Dynamic per-arch cubin loader & kernel cache                              */
/* ------------------------------------------------------------------------- */

static const char *const tc2_names[2][8] = {
	{
		"tinyblas_gemm_f16_tc2_nn",
		"tinyblas_gemm_f16_tc2_nt",
		"tinyblas_gemm_f16_tc2_tn",
		"tinyblas_gemm_f16_tc2_tt",
		"tinyblas_gemm_f16_tc2s_nn",
		"tinyblas_gemm_f16_tc2s_nt",
		"tinyblas_gemm_f16_tc2s_tn",
		"tinyblas_gemm_f16_tc2s_tt",
	},
	{
		"tinyblas_gemm_bf16_tc2_nn",
		"tinyblas_gemm_bf16_tc2_nt",
		"tinyblas_gemm_bf16_tc2_tn",
		"tinyblas_gemm_bf16_tc2_tt",
		"tinyblas_gemm_bf16_tc2s_nn",
		"tinyblas_gemm_bf16_tc2s_nt",
		"tinyblas_gemm_bf16_tc2s_tn",
		"tinyblas_gemm_bf16_tc2s_tt",
	},
};

static const char *const tc2k_names[2][4] = {
	{
		"tinyblas_gemm_f16_tc2k_nn",
		"tinyblas_gemm_f16_tc2k_nt",
		"tinyblas_gemm_f16_tc2k_tn",
		"tinyblas_gemm_f16_tc2k_tt",
	},
	{
		"tinyblas_gemm_bf16_tc2k_nn",
		"tinyblas_gemm_bf16_tc2k_nt",
		"tinyblas_gemm_bf16_tc2k_tn",
		"tinyblas_gemm_bf16_tc2k_tt",
	},
};

static int try_load_cubin_path(const char *path, CUmodule *out_mod)
{
	if (!path || path[0] == '\0')
		return -1;
	if (access(path, R_OK) != 0)
		return -1;
	return cuModuleLoad(out_mod, path) == CUDA_SUCCESS ? 0 : -1;
}

static int ensure_module_loaded_locked(int cc_major, int cc_minor)
{
	if (g_mod != NULL && g_mod_cc_major == cc_major && g_mod_cc_minor == cc_minor)
		return 0;

	if (g_mod != NULL) {
		(void)cuModuleUnload(g_mod);
		g_mod = NULL;
		g_mod_cc_major = -1;
		g_mod_cc_minor = -1;
		memset(g_kernel_cache, 0, sizeof(g_kernel_cache));
	}

	char cubin_name[64];
	snprintf(cubin_name, sizeof(cubin_name), "gemm.sm_%d%d.cubin", cc_major, cc_minor);

	char path[PATH_MAX];
	CUmodule mod = NULL;

	/* 1. MACNV_KERNEL_DIR */
	const char *kdir = getenv("MACNV_KERNEL_DIR");
	if (kdir && kdir[0] != '\0') {
		snprintf(path, sizeof(path), "%s/%s", kdir, cubin_name);
		if (try_load_cubin_path(path, &mod) == 0)
			goto loaded;
	}

	/* 2. <dylib-dir>/../share/macnv/kernels */
	Dl_info dli;
	if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &dli) != 0 && dli.dli_fname &&
	    dli.dli_fname[0] != '\0') {
		const char *slash = strrchr(dli.dli_fname, '/');
		if (slash) {
			size_t dir_len = (size_t)(slash - dli.dli_fname);
			if (dir_len == 0)
				dir_len = 1;
			if (dir_len < PATH_MAX) {
				snprintf(path, sizeof(path), "%.*s/../share/macnv/kernels/%s",
				         (int)dir_len, dli.dli_fname, cubin_name);
				if (try_load_cubin_path(path, &mod) == 0)
					goto loaded;
			}
		}
	}

	/* 3. MACNV_HOME/share/macnv/kernels */
	const char *mhome = getenv("MACNV_HOME");
	if (mhome && mhome[0] != '\0') {
		snprintf(path, sizeof(path), "%s/share/macnv/kernels/%s", mhome, cubin_name);
		if (try_load_cubin_path(path, &mod) == 0)
			goto loaded;
	}

	/* 4. $HOME/.local/macnv/share/macnv/kernels */
	const char *home = getenv("HOME");
	if (home && home[0] != '\0') {
		snprintf(path, sizeof(path), "%s/.local/macnv/share/macnv/kernels/%s", home,
		         cubin_name);
		if (try_load_cubin_path(path, &mod) == 0)
			goto loaded;
	}

	return -1;

loaded:
	g_mod = mod;
	g_mod_cc_major = cc_major;
	g_mod_cc_minor = cc_minor;
	return 0;
}

static CUfunction resolve_kernel(const char *name)
{
	if (!name || name[0] == '\0')
		return NULL;

	pthread_mutex_lock(&g_mod_mu);
	if (!g_mod) {
		pthread_mutex_unlock(&g_mod_mu);
		return NULL;
	}

	size_t free_slot = KERNEL_CACHE_CAP;
	for (size_t i = 0; i < KERNEL_CACHE_CAP; ++i) {
		if (g_kernel_cache[i].name[0] == '\0') {
			if (free_slot == KERNEL_CACHE_CAP)
				free_slot = i;
			continue;
		}
		if (strcmp(g_kernel_cache[i].name, name) == 0) {
			CUfunction fn = g_kernel_cache[i].func;
			pthread_mutex_unlock(&g_mod_mu);
			return fn;
		}
	}

	CUfunction fn = NULL;
	CUresult cr = cuModuleGetFunction(&fn, g_mod, name);
	if (cr != CUDA_SUCCESS)
		fn = NULL;

	if (free_slot < KERNEL_CACHE_CAP && (cr == CUDA_SUCCESS || cr == CUDA_ERROR_NOT_FOUND)) {
		snprintf(g_kernel_cache[free_slot].name, sizeof(g_kernel_cache[free_slot].name),
		         "%s", name);
		g_kernel_cache[free_slot].func = fn;
	}

	pthread_mutex_unlock(&g_mod_mu);
	return fn;
}

/* ------------------------------------------------------------------------- */
/* Environment overrides & kernel policy helpers                             */
/* ------------------------------------------------------------------------- */

static int env_flag_enabled(const char *name, int default_val)
{
	const char *e = getenv(name);
	if (!e || e[0] == '\0')
		return default_val;
	if (strcmp(e, "0") == 0)
		return 0;
	return 1;
}

static int splitk_enabled(void)
{
	return env_flag_enabled("MACNV_CUBLAS_SPLITK", 1);
}

static int tc2_enabled(void)
{
	return env_flag_enabled("MACNV_CUBLAS_TC2", 1);
}

static int tf32_requested(const struct cublasContext *h, cublasComputeType_t ct)
{
	const char *e = getenv("MACNV_CUBLAS_TF32");
	if (e && e[0] != '\0') {
		if (strcmp(e, "0") == 0)
			return 0;
		if (strcmp(e, "1") == 0)
			return 1;
	}

	if (ct == CUBLAS_COMPUTE_32F_PEDANTIC)
		return 0;

	if (h) {
		if ((h->math_mode & CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) != 0)
			return 0;
		if (h->math_mode == CUBLAS_PEDANTIC_MATH)
			return 0;
	}

	if (ct == CUBLAS_COMPUTE_32F_FAST_TF32 || ct == CUBLAS_COMPUTE_32F_FAST_16F ||
	    ct == CUBLAS_COMPUTE_32F_FAST_16BF)
		return 1;

	if (h &&
	    (h->math_mode == CUBLAS_TF32_TENSOR_OP_MATH || h->math_mode == CUBLAS_TENSOR_OP_MATH))
		return 1;

	return 0;
}

static int splitk_plan(int m, int n, int k, int batch, int sm_count, size_t ws_cap)
{
	if (m <= 0 || n <= 0 || k <= 0 || batch <= 0 || sm_count <= 0)
		return 1;
	long long gx = ((long long)m + 63) / 64;
	long long gy = ((long long)n + 63) / 64;
	if (gy != 1)
		return 1;

	int S = 1;
	while (gx * (long long)S < (long long)sm_count && S < 16)
		S *= 2;
	while (S > 1 && k < 128 * S)
		S /= 2;
	if (S == 1)
		return 1;

	if ((long long)batch * (long long)S * gx * gy * 64LL * 64LL * 4LL > (long long)ws_cap ||
	    (long long)batch * gx * gy > (long long)SPLITK_CNT_N ||
	    (long long)batch * (long long)S > 65535LL)
		return 1;

	return S;
}

static int splitk_workspace(struct cublasContext *h)
{
	if (!h)
		return -1;
	if (h->ws && h->cnt)
		return 0;

	CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
	if (cuStreamIsCapturing(h->stream, &cap) != CUDA_SUCCESS ||
	    cap != CU_STREAM_CAPTURE_STATUS_NONE)
		return -1;

	if (h->ws_refused)
		return -1;

	if (!h->ws) {
		if (cuMemAlloc_v2(&h->ws, SPLITK_WS_BYTES) != CUDA_SUCCESS) {
			h->ws = 0;
			h->ws_bytes = 0;
			h->ws_owned = 0;
			h->ws_refused = 1;
			return -1;
		}
		h->ws_bytes = SPLITK_WS_BYTES;
		h->ws_owned = 1;
	}

	if (!h->cnt) {
		if (cuMemAlloc_v2(&h->cnt, (size_t)SPLITK_CNT_N * sizeof(uint32_t)) !=
		            CUDA_SUCCESS ||
		    cuMemsetD32Async(h->cnt, 0u, SPLITK_CNT_N, h->stream) != CUDA_SUCCESS) {
			if (h->cnt) {
				(void)cuMemFree_v2(h->cnt);
				h->cnt = 0;
			}
			if (h->ws && h->ws_owned) {
				(void)cuMemFree_v2(h->ws);
				h->ws = 0;
				h->ws_bytes = 0;
				h->ws_owned = 0;
			}
			h->ws_refused = 1;
			return -1;
		}
	}

	return 0;
}

/* ------------------------------------------------------------------------- */
/* Type contract, scalar decoding, and validation                            */
/* ------------------------------------------------------------------------- */

static int dtype_code(cudaDataType t)
{
	switch (t) {
	case CUDA_R_32F:
		return 0;
	case CUDA_R_16F:
		return 1;
	case CUDA_R_16BF:
		return 2;
	default:
		return -1;
	}
}

static float half_bits_to_float(uint16_t h)
{
	uint32_t sign = ((uint32_t)(h >> 15)) & 1u;
	uint32_t exp = ((uint32_t)(h >> 10)) & 0x1fu;
	uint32_t man = ((uint32_t)h) & 0x3ffu;
	uint32_t f;

	if (exp == 0u) {
		if (man == 0u) {
			f = sign << 31;
		} else {
			int e = 0;
			do {
				e++;
				man <<= 1;
			} while ((man & 0x400u) == 0u);
			man &= 0x3ffu;
			f = (sign << 31) | ((uint32_t)(127 - 15 + 1 - e) << 23) | (man << 13);
		}
	} else if (exp == 0x1fu) {
		f = (sign << 31) | (0xffu << 23) | (man << 13);
	} else {
		f = (sign << 31) | ((exp - 15u + 127u) << 23) | (man << 13);
	}

	float out;
	memcpy(&out, &f, sizeof(out));
	return out;
}

static float cublas_scalar(const void *p, cublasComputeType_t ct)
{
	if (ct == CUBLAS_COMPUTE_16F || ct == CUBLAS_COMPUTE_16F_PEDANTIC) {
		uint16_t h;
		memcpy(&h, p, sizeof(h));
		return half_bits_to_float(h);
	}
	float f;
	memcpy(&f, p, sizeof(f));
	return f;
}

static int gemm_contract(cudaDataType At, cudaDataType Bt, cudaDataType Ct, cublasComputeType_t ct,
                         int *in_dtype, int *out_dtype)
{
	*in_dtype = dtype_code(At);
	*out_dtype = dtype_code(Ct);
	if (*in_dtype < 0 || *out_dtype < 0 || dtype_code(Bt) != *in_dtype)
		return -1;

	int c32 = (ct == CUBLAS_COMPUTE_32F || ct == CUBLAS_COMPUTE_32F_PEDANTIC);
	int c16 = (ct == CUBLAS_COMPUTE_16F || ct == CUBLAS_COMPUTE_16F_PEDANTIC);

	if (*in_dtype == 0) {
		int fast32 = ct == CUBLAS_COMPUTE_32F_FAST_TF32 ||
		             ct == CUBLAS_COMPUTE_32F_FAST_16F ||
		             ct == CUBLAS_COMPUTE_32F_FAST_16BF;
		return (c32 || fast32) ? 0 : -1;
	}
	if (*in_dtype == 1)
		return (c32 || (c16 && *out_dtype == 1)) ? 0 : -1;

	return c32 ? 0 : -1;
}

static int parse_op(cublasOperation_t op, int *out_op)
{
	switch (op) {
	case CUBLAS_OP_N:
		*out_op = 0;
		return 0;
	case CUBLAS_OP_T:
	case CUBLAS_OP_C:
		*out_op = 1;
		return 0;
	default:
		return -1;
	}
}

static cublasStatus_t validate_gemm_args(cublasOperation_t transa, cublasOperation_t transb, int m,
                                         int n, int k, int lda, int ldb, int ldc, int batch,
                                         const void *alpha, const void *beta, int *oa_out,
                                         int *ob_out)
{
	int oa = 0, ob = 0;
	if (parse_op(transa, &oa) != 0 || parse_op(transb, &ob) != 0)
		return CUBLAS_STATUS_INVALID_VALUE;
	if (m < 0 || n < 0 || k < 0 || batch < 0)
		return CUBLAS_STATUS_INVALID_VALUE;

	int req_lda = oa == 0 ? m : k;
	int req_ldb = ob == 0 ? k : n;
	if (req_lda < 1)
		req_lda = 1;
	if (req_ldb < 1)
		req_ldb = 1;
	int req_ldc = m < 1 ? 1 : m;

	if (lda < req_lda || ldb < req_ldb || ldc < req_ldc)
		return CUBLAS_STATUS_INVALID_VALUE;
	if (!alpha || !beta)
		return CUBLAS_STATUS_INVALID_VALUE;

	*oa_out = oa;
	*ob_out = ob;
	return CUBLAS_STATUS_SUCCESS;
}

/* ------------------------------------------------------------------------- */
/* Kernel launch dispatch                                                    */
/* ------------------------------------------------------------------------- */

static cublasStatus_t launch_kernel_params(CUfunction fn, unsigned int gx, unsigned int gy,
                                           unsigned int gz, unsigned int bx, unsigned int by,
                                           unsigned int bz, CUstream stream, void *params,
                                           size_t params_sz)
{
	size_t sz = params_sz;
	void *extra[] = {
		CU_LAUNCH_PARAM_BUFFER_POINTER,
		params,
		CU_LAUNCH_PARAM_BUFFER_SIZE,
		&sz,
		CU_LAUNCH_PARAM_END,
	};
	CUresult cr = cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0u, stream, NULL, extra);
	return cr == CUDA_SUCCESS ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_EXECUTION_FAILED;
}

static cublasStatus_t launch_gemm_scalar(struct cublasContext *h, int oa, int ob, int m, int n,
                                         int k, float alpha, const void *A, int lda, long long sA,
                                         const void *B, int ldb, long long sB, float beta, void *C,
                                         int ldc, long long sC, int batch, int in_dtype,
                                         int out_dtype)
{
	CUfunction kern = resolve_kernel("tinyblas_gemm_f32");
	if (!kern)
		return CUBLAS_STATUS_NOT_INITIALIZED;

	unsigned int bx = 16u;
	unsigned int by = 16u;
	unsigned int gx = (unsigned int)((m + 15) / 16);
	unsigned int gy = (unsigned int)((n + 15) / 16);
	size_t isz = in_dtype == 0 ? 4u : 2u;
	size_t osz = out_dtype == 0 ? 4u : 2u;

	struct gemm_f32_params p;
	memset(&p, 0, sizeof(p));
	p.m = m;
	p.n = n;
	p.k = k;
	p.lda = lda;
	p.ldb = ldb;
	p.ldc = ldc;
	p.alpha = alpha;
	p.beta = beta;
	p.opA = oa;
	p.opB = ob;
	p.in_dtype = in_dtype;
	p.out_dtype = out_dtype;

	for (int b = 0; b < batch; ++b) {
		p.A = (uint64_t)((uintptr_t)A + (size_t)((long long)b * sA * (long long)isz));
		p.B = (uint64_t)((uintptr_t)B + (size_t)((long long)b * sB * (long long)isz));
		p.C = (uint64_t)((uintptr_t)C + (size_t)((long long)b * sC * (long long)osz));

		cublasStatus_t st = launch_kernel_params(kern, gx, gy, 1u, bx, by, 1u, h->stream,
		                                         &p, sizeof(p));
		if (st != CUBLAS_STATUS_SUCCESS)
			return st;
	}
	return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t launch_gemm_tc(struct cublasContext *h, int oa, int ob, int m, int n, int k,
                                     float alpha, const void *A, int lda, long long sA,
                                     const void *B, int ldb, long long sB, float beta, void *C,
                                     int ldc, long long sC, int batch, int in_dtype, int out_dtype,
                                     cublasComputeType_t ct)
{
	int v2 = (in_dtype == 1 || in_dtype == 2) && tc2_enabled() &&
	         ((oa == 0 ? m : k) % 8 == 0) && (lda % 8 == 0) && ((ob == 0 ? k : n) % 8 == 0) &&
	         (ldb % 8 == 0) && (((uintptr_t)A & 15u) == 0u) && (((uintptr_t)B & 15u) == 0u) &&
	         (sA % 8 == 0) && (sB % 8 == 0);

	if (v2) {
		int sm_count = h->sm_count > 0 ? h->sm_count : 1;
		long long blocks128 = (long long)((m + 127) / 128) * (long long)((n + 127) / 128) *
		                      (long long)batch;
		int small = (blocks128 < 2LL * (long long)sm_count);
		size_t ws_cap = h->ws ? h->ws_bytes : SPLITK_WS_BYTES;
		int dt_idx = (in_dtype == 2) ? 1 : 0;
		int S = (small && splitk_enabled()) ? splitk_plan(m, n, k, batch, sm_count, ws_cap)
		                                    : 1;
		CUfunction kk = (S > 1) ? resolve_kernel(tc2k_names[dt_idx][oa * 2 + ob]) : NULL;
		if (S > 1 && kk != NULL && splitk_workspace(h) == 0) {
			struct gemm_tc2k_params q2;
			memset(&q2, 0, sizeof(q2));
			q2.A = (uint64_t)(uintptr_t)A;
			q2.B = (uint64_t)(uintptr_t)B;
			q2.C = (uint64_t)(uintptr_t)C;
			q2.sA = sA;
			q2.sB = sB;
			q2.sC = sC;
			q2.m = m;
			q2.n = n;
			q2.k = k;
			q2.lda = lda;
			q2.ldb = ldb;
			q2.ldc = ldc;
			q2.alpha = alpha;
			q2.beta = beta;
			q2.out_dtype = out_dtype;
			q2.ws = h->ws;
			q2.cnt = h->cnt;
			q2.S = S;

			unsigned int gx = (unsigned int)((m + 63) / 64);
			unsigned int gy = (unsigned int)((n + 63) / 64);
			unsigned int gz = (unsigned int)(batch * S);
			return launch_kernel_params(kk, gx, gy, gz, 128u, 1u, 1u, h->stream, &q2,
			                            sizeof(q2));
		}

		CUfunction kern = resolve_kernel(tc2_names[dt_idx][(small ? 4 : 0) + oa * 2 + ob]);
		if (kern) {
			int tile = small ? 64 : 128;
			unsigned int nthreads = small ? 128u : 256u;
			unsigned int gx = (unsigned int)((m + tile - 1) / tile);
			unsigned int gy = (unsigned int)((n + tile - 1) / tile);
			size_t osz = out_dtype == 0 ? 4u : 2u;

			struct gemm_tc2_params q;
			memset(&q, 0, sizeof(q));
			q.sA = sA;
			q.sB = sB;
			q.sC = sC;
			q.m = m;
			q.n = n;
			q.k = k;
			q.lda = lda;
			q.ldb = ldb;
			q.ldc = ldc;
			q.alpha = alpha;
			q.beta = beta;
			q.out_dtype = out_dtype;

			for (int b0 = 0; b0 < batch; b0 += 65535) {
				int nb = (batch - b0 < 65535) ? (batch - b0) : 65535;
				q.A = (uint64_t)((uintptr_t)A + (size_t)((long long)b0 * sA * 2LL));
				q.B = (uint64_t)((uintptr_t)B + (size_t)((long long)b0 * sB * 2LL));
				q.C = (uint64_t)((uintptr_t)C +
				                 (size_t)((long long)b0 * sC * (long long)osz));

				cublasStatus_t st = launch_kernel_params(
					kern, gx, gy, (unsigned int)nb, nthreads, 1u, 1u, h->stream,
					&q, sizeof(q));
				if (st != CUBLAS_STATUS_SUCCESS)
					return st;
			}
			return CUBLAS_STATUS_SUCCESS;
		}
	}

	/* BF16 falls back to scalar GEMM when misaligned or when TC2 is disabled. */
	if (in_dtype == 2)
		return CUBLAS_STATUS_NOT_SUPPORTED;

	if (in_dtype == 0 && !tf32_requested(h, ct))
		return CUBLAS_STATUS_NOT_SUPPORTED;

	const char *kname = (in_dtype == 0) ? "tinyblas_gemm_f32_tc" : "tinyblas_gemm_f16_tc";
	CUfunction kern = resolve_kernel(kname);
	if (!kern)
		return CUBLAS_STATUS_NOT_SUPPORTED;

	struct gemm_tc_params p;
	memset(&p, 0, sizeof(p));
	p.sA = sA;
	p.sB = sB;
	p.sC = sC;
	p.m = m;
	p.n = n;
	p.k = k;
	p.lda = lda;
	p.ldb = ldb;
	p.ldc = ldc;
	p.alpha = alpha;
	p.beta = beta;
	p.opA = oa;
	p.opB = ob;
	p.out_dtype = out_dtype;

	unsigned int gx = (unsigned int)((m + 63) / 64);
	unsigned int gy = (unsigned int)((n + 63) / 64);
	size_t esz = in_dtype == 0 ? 4u : 2u;
	size_t osz = out_dtype == 0 ? 4u : 2u;

	for (int b0 = 0; b0 < batch; b0 += 65535) {
		int nb = (batch - b0 < 65535) ? (batch - b0) : 65535;
		p.A = (uint64_t)((uintptr_t)A + (size_t)((long long)b0 * sA * (long long)esz));
		p.B = (uint64_t)((uintptr_t)B + (size_t)((long long)b0 * sB * (long long)esz));
		p.C = (uint64_t)((uintptr_t)C + (size_t)((long long)b0 * sC * (long long)osz));

		cublasStatus_t st = launch_kernel_params(kern, gx, gy, (unsigned int)nb, 128u, 1u,
		                                         1u, h->stream, &p, sizeof(p));
		if (st != CUBLAS_STATUS_SUCCESS)
			return st;
	}
	return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t dispatch_gemm(struct cublasContext *h, int oa, int ob, int m, int n, int k,
                                    float alpha, const void *A, int lda, long long sA,
                                    const void *B, int ldb, long long sB, float beta, void *C,
                                    int ldc, long long sC, int batch, int in_dtype, int out_dtype,
                                    cublasComputeType_t ct)
{
	if (!A || !B || !C)
		return CUBLAS_STATUS_INVALID_VALUE;

	cublasStatus_t st = launch_gemm_tc(h, oa, ob, m, n, k, alpha, A, lda, sA, B, ldb, sB, beta,
	                                   C, ldc, sC, batch, in_dtype, out_dtype, ct);
	if (st != CUBLAS_STATUS_NOT_SUPPORTED)
		return st;

	return launch_gemm_scalar(h, oa, ob, m, n, k, alpha, A, lda, sA, B, ldb, sB, beta, C, ldc,
	                          sC, batch, in_dtype, out_dtype);
}

/* ------------------------------------------------------------------------- */
/* Public cuBLAS v2 API                                                      */
/* ------------------------------------------------------------------------- */

cublasStatus_t cublasCreate_v2(cublasHandle_t *handle)
{
	if (!handle)
		return CUBLAS_STATUS_INVALID_VALUE;
	*handle = NULL;

	if (cuInit(0u) != CUDA_SUCCESS)
		return CUBLAS_STATUS_NOT_INITIALIZED;

	CUdevice dev = 0;
	if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
		if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS)
			return CUBLAS_STATUS_NOT_INITIALIZED;
	}

	int cc_major = 0, cc_minor = 0, sm_count = 0;
	if (cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) !=
	            CUDA_SUCCESS ||
	    cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) !=
	            CUDA_SUCCESS ||
	    cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) !=
	            CUDA_SUCCESS) {
		return CUBLAS_STATUS_NOT_INITIALIZED;
	}
	if (sm_count <= 0)
		sm_count = 1;

	pthread_mutex_lock(&g_mod_mu);
	int mod_rc = ensure_module_loaded_locked(cc_major, cc_minor);
	pthread_mutex_unlock(&g_mod_mu);
	if (mod_rc != 0)
		return CUBLAS_STATUS_NOT_INITIALIZED;

	if (!resolve_kernel("tinyblas_gemm_f32"))
		return CUBLAS_STATUS_NOT_INITIALIZED;

	struct cublasContext *ctx = (struct cublasContext *)calloc(1, sizeof(*ctx));
	if (!ctx)
		return CUBLAS_STATUS_ALLOC_FAILED;

	ctx->stream = NULL;
	ctx->math_mode = CUBLAS_DEFAULT_MATH;
	ctx->sm_count = sm_count;
	*handle = ctx;
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t handle)
{
	if (!handle)
		return CUBLAS_STATUS_NOT_INITIALIZED;
	if (handle->ws && handle->ws_owned)
		(void)cuMemFree_v2(handle->ws);
	if (handle->cnt)
		(void)cuMemFree_v2(handle->cnt);
	free(handle);
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId)
{
	if (!handle)
		return CUBLAS_STATUS_NOT_INITIALIZED;
	handle->stream = (CUstream)streamId;
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, cudaStream_t *streamId)
{
	if (!handle)
		return CUBLAS_STATUS_NOT_INITIALIZED;
	if (!streamId)
		return CUBLAS_STATUS_INVALID_VALUE;
	*streamId = (cudaStream_t)handle->stream;
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode)
{
	if (!handle)
		return CUBLAS_STATUS_NOT_INITIALIZED;
	handle->math_mode = mode;
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetMathMode(cublasHandle_t handle, cublasMath_t *mode)
{
	if (!handle)
		return CUBLAS_STATUS_NOT_INITIALIZED;
	if (!mode)
		return CUBLAS_STATUS_INVALID_VALUE;
	*mode = handle->math_mode;
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t handle, void *workspace,
                                     size_t workspaceSizeInBytes)
{
	if (!handle)
		return CUBLAS_STATUS_NOT_INITIALIZED;
	if (!workspace && workspaceSizeInBytes > 0u)
		return CUBLAS_STATUS_INVALID_VALUE;

	if (handle->ws && handle->ws_owned)
		(void)cuMemFree_v2(handle->ws);

	handle->ws = (CUdeviceptr)(uintptr_t)workspace;
	handle->ws_bytes = workspace ? workspaceSizeInBytes : 0u;
	handle->ws_owned = 0;
	handle->ws_refused = 0;
	return CUBLAS_STATUS_SUCCESS;
}

const char *cublasGetStatusName(cublasStatus_t status)
{
	switch (status) {
	case CUBLAS_STATUS_SUCCESS:
		return "CUBLAS_STATUS_SUCCESS";
	case CUBLAS_STATUS_NOT_INITIALIZED:
		return "CUBLAS_STATUS_NOT_INITIALIZED";
	case CUBLAS_STATUS_ALLOC_FAILED:
		return "CUBLAS_STATUS_ALLOC_FAILED";
	case CUBLAS_STATUS_INVALID_VALUE:
		return "CUBLAS_STATUS_INVALID_VALUE";
	case CUBLAS_STATUS_ARCH_MISMATCH:
		return "CUBLAS_STATUS_ARCH_MISMATCH";
	case CUBLAS_STATUS_MAPPING_ERROR:
		return "CUBLAS_STATUS_MAPPING_ERROR";
	case CUBLAS_STATUS_EXECUTION_FAILED:
		return "CUBLAS_STATUS_EXECUTION_FAILED";
	case CUBLAS_STATUS_INTERNAL_ERROR:
		return "CUBLAS_STATUS_INTERNAL_ERROR";
	case CUBLAS_STATUS_NOT_SUPPORTED:
		return "CUBLAS_STATUS_NOT_SUPPORTED";
	case CUBLAS_STATUS_LICENSE_ERROR:
		return "CUBLAS_STATUS_LICENSE_ERROR";
	default:
		return "CUBLAS_STATUS_UNKNOWN";
	}
}

const char *cublasGetStatusString(cublasStatus_t status)
{
	switch (status) {
	case CUBLAS_STATUS_SUCCESS:
		return "CUBLAS_STATUS_SUCCESS";
	case CUBLAS_STATUS_NOT_INITIALIZED:
		return "CUBLAS_STATUS_NOT_INITIALIZED";
	case CUBLAS_STATUS_ALLOC_FAILED:
		return "CUBLAS_STATUS_ALLOC_FAILED";
	case CUBLAS_STATUS_INVALID_VALUE:
		return "CUBLAS_STATUS_INVALID_VALUE";
	case CUBLAS_STATUS_ARCH_MISMATCH:
		return "CUBLAS_STATUS_ARCH_MISMATCH";
	case CUBLAS_STATUS_MAPPING_ERROR:
		return "CUBLAS_STATUS_MAPPING_ERROR";
	case CUBLAS_STATUS_EXECUTION_FAILED:
		return "CUBLAS_STATUS_EXECUTION_FAILED";
	case CUBLAS_STATUS_INTERNAL_ERROR:
		return "CUBLAS_STATUS_INTERNAL_ERROR";
	case CUBLAS_STATUS_NOT_SUPPORTED:
		return "CUBLAS_STATUS_NOT_SUPPORTED";
	case CUBLAS_STATUS_LICENSE_ERROR:
		return "CUBLAS_STATUS_LICENSE_ERROR";
	default:
		return "CUBLAS_STATUS_UNKNOWN";
	}
}

cublasStatus_t cublasSgemm_v2(cublasHandle_t handle, cublasOperation_t transa,
                              cublasOperation_t transb, int m, int n, int k, const float *alpha,
                              const float *A, int lda, const float *B, int ldb, const float *beta,
                              float *C, int ldc)
{
	return cublasGemmEx(handle, transa, transb, m, n, k, alpha, A, CUDA_R_32F, lda, B,
	                    CUDA_R_32F, ldb, beta, C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F,
	                    CUBLAS_GEMM_DEFAULT);
}

cublasStatus_t cublasGemmEx(cublasHandle_t handle, cublasOperation_t transa,
                            cublasOperation_t transb, int m, int n, int k, const void *alpha,
                            const void *A, cudaDataType Atype, int lda, const void *B,
                            cudaDataType Btype, int ldb, const void *beta, void *C,
                            cudaDataType Ctype, int ldc, cublasComputeType_t computeType,
                            cublasGemmAlgo_t algo)
{
	return cublasGemmStridedBatchedEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, 0,
	                                  B, Btype, ldb, 0, beta, C, Ctype, ldc, 0, 1, computeType,
	                                  algo);
}

cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t handle, cublasOperation_t transa,
                                          cublasOperation_t transb, int m, int n, int k,
                                          const void *alpha, const void *A, cudaDataType Atype,
                                          int lda, long long int strideA, const void *B,
                                          cudaDataType Btype, int ldb, long long int strideB,
                                          const void *beta, void *C, cudaDataType Ctype, int ldc,
                                          long long int strideC, int batchCount,
                                          cublasComputeType_t computeType, cublasGemmAlgo_t algo)
{
	(void)algo;
	if (!handle)
		return CUBLAS_STATUS_NOT_INITIALIZED;

	int in_dtype = 0, out_dtype = 0;
	if (gemm_contract(Atype, Btype, Ctype, computeType, &in_dtype, &out_dtype) != 0)
		return CUBLAS_STATUS_NOT_SUPPORTED;

	int oa = 0, ob = 0;
	cublasStatus_t v = validate_gemm_args(transa, transb, m, n, k, lda, ldb, ldc, batchCount,
	                                      alpha, beta, &oa, &ob);
	if (v != CUBLAS_STATUS_SUCCESS)
		return v;

	if (m == 0 || n == 0 || batchCount == 0)
		return CUBLAS_STATUS_SUCCESS;

	float alpha_f = cublas_scalar(alpha, computeType);
	float beta_f = cublas_scalar(beta, computeType);

	return dispatch_gemm(handle, oa, ob, m, n, k, alpha_f, A, lda, (long long)strideA, B, ldb,
	                     (long long)strideB, beta_f, C, ldc, (long long)strideC, batchCount,
	                     in_dtype, out_dtype, computeType);
}

cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle, cublasOperation_t transa,
                                         cublasOperation_t transb, int m, int n, int k,
                                         const float *alpha, const float *A, int lda,
                                         long long int strideA, const float *B, int ldb,
                                         long long int strideB, const float *beta, float *C,
                                         int ldc, long long int strideC, int batchCount)
{
	return cublasGemmStridedBatchedEx(handle, transa, transb, m, n, k, alpha, A, CUDA_R_32F,
	                                  lda, strideA, B, CUDA_R_32F, ldb, strideB, beta, C,
	                                  CUDA_R_32F, ldc, strideC, batchCount, CUBLAS_COMPUTE_32F,
	                                  CUBLAS_GEMM_DEFAULT);
}

static cublasStatus_t launch_batched_gemm(struct cublasContext *h, cublasOperation_t transa,
                                          cublasOperation_t transb, int m, int n, int k,
                                          const void *alpha, const void *const Aarray[], int lda,
                                          const void *const Barray[], int ldb, const void *beta,
                                          void *const Carray[], int ldc, int batchCount,
                                          int in_dtype, int out_dtype,
                                          cublasComputeType_t computeType)
{
	if (!h)
		return CUBLAS_STATUS_NOT_INITIALIZED;

	int oa = 0, ob = 0;
	cublasStatus_t v = validate_gemm_args(transa, transb, m, n, k, lda, ldb, ldc, batchCount,
	                                      alpha, beta, &oa, &ob);
	if (v != CUBLAS_STATUS_SUCCESS)
		return v;

	CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
	if (cuStreamIsCapturing(h->stream, &cap) != CUDA_SUCCESS ||
	    cap != CU_STREAM_CAPTURE_STATUS_NONE)
		return CUBLAS_STATUS_NOT_SUPPORTED;

	if (m == 0 || n == 0 || batchCount == 0)
		return CUBLAS_STATUS_SUCCESS;

	if (!Aarray || !Barray || !Carray)
		return CUBLAS_STATUS_INVALID_VALUE;

	size_t ptr_bytes = (size_t)batchCount * sizeof(void *);
	const void **Ah = (const void **)malloc(ptr_bytes);
	const void **Bh = (const void **)malloc(ptr_bytes);
	void **Ch = (void **)malloc(ptr_bytes);
	if (!Ah || !Bh || !Ch) {
		free((void *)Ah);
		free((void *)Bh);
		free(Ch);
		return CUBLAS_STATUS_ALLOC_FAILED;
	}

	cublasStatus_t rc = CUBLAS_STATUS_EXECUTION_FAILED;
	if (cuMemcpyDtoHAsync_v2((void *)Ah, (CUdeviceptr)(uintptr_t)Aarray, ptr_bytes,
	                         h->stream) == CUDA_SUCCESS &&
	    cuMemcpyDtoHAsync_v2((void *)Bh, (CUdeviceptr)(uintptr_t)Barray, ptr_bytes,
	                         h->stream) == CUDA_SUCCESS &&
	    cuMemcpyDtoHAsync_v2((void *)Ch, (CUdeviceptr)(uintptr_t)Carray, ptr_bytes,
	                         h->stream) == CUDA_SUCCESS &&
	    cuStreamSynchronize(h->stream) == CUDA_SUCCESS) {
		float alpha_f = cublas_scalar(alpha, computeType);
		float beta_f = cublas_scalar(beta, computeType);
		rc = CUBLAS_STATUS_SUCCESS;
		for (int i = 0; i < batchCount && rc == CUBLAS_STATUS_SUCCESS; ++i) {
			rc = dispatch_gemm(h, oa, ob, m, n, k, alpha_f, Ah[i], lda, 0, Bh[i], ldb,
			                   0, beta_f, Ch[i], ldc, 0, 1, in_dtype, out_dtype,
			                   computeType);
		}
	}

	free((void *)Ah);
	free((void *)Bh);
	free(Ch);
	return rc;
}

cublasStatus_t cublasSgemmBatched(cublasHandle_t handle, cublasOperation_t transa,
                                  cublasOperation_t transb, int m, int n, int k, const float *alpha,
                                  const float *const Aarray[], int lda, const float *const Barray[],
                                  int ldb, const float *beta, float *const Carray[], int ldc,
                                  int batchCount)
{
	return launch_batched_gemm(handle, transa, transb, m, n, k, alpha,
	                           (const void *const *)Aarray, lda, (const void *const *)Barray,
	                           ldb, beta, (void *const *)Carray, ldc, batchCount, 0, 0,
	                           CUBLAS_COMPUTE_32F);
}

cublasStatus_t cublasGemmBatchedEx(cublasHandle_t handle, cublasOperation_t transa,
                                   cublasOperation_t transb, int m, int n, int k, const void *alpha,
                                   const void *const Aarray[], cudaDataType Atype, int lda,
                                   const void *const Barray[], cudaDataType Btype, int ldb,
                                   const void *beta, void *const Carray[], cudaDataType Ctype,
                                   int ldc, int batchCount, cublasComputeType_t computeType,
                                   cublasGemmAlgo_t algo)
{
	(void)algo;
	if (!handle)
		return CUBLAS_STATUS_NOT_INITIALIZED;

	int in_dtype = 0, out_dtype = 0;
	if (gemm_contract(Atype, Btype, Ctype, computeType, &in_dtype, &out_dtype) != 0)
		return CUBLAS_STATUS_NOT_SUPPORTED;

	return launch_batched_gemm(handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb,
	                           beta, Carray, ldc, batchCount, in_dtype, out_dtype, computeType);
}

cublasStatus_t cublasStrsmBatched(cublasHandle_t handle, cublasSideMode_t side,
                                  cublasFillMode_t uplo, cublasOperation_t trans,
                                  cublasDiagType_t diag, int m, int n, const float *alpha,
                                  const float *const A[], int lda, float *const B[], int ldb,
                                  int batchCount)
{
	if (!handle)
		return CUBLAS_STATUS_NOT_INITIALIZED;

	if (side != CUBLAS_SIDE_RIGHT || uplo != CUBLAS_FILL_MODE_UPPER || trans != CUBLAS_OP_N ||
	    diag != CUBLAS_DIAG_NON_UNIT)
		return CUBLAS_STATUS_NOT_SUPPORTED;

	if (m < 0 || n < 0 || batchCount < 0)
		return CUBLAS_STATUS_INVALID_VALUE;

	int req_lda = n < 1 ? 1 : n;
	int req_ldb = m < 1 ? 1 : m;
	if (lda < req_lda || ldb < req_ldb || !alpha)
		return CUBLAS_STATUS_INVALID_VALUE;

	CUstreamCaptureStatus cap = CU_STREAM_CAPTURE_STATUS_NONE;
	if (cuStreamIsCapturing(handle->stream, &cap) != CUDA_SUCCESS ||
	    cap != CU_STREAM_CAPTURE_STATUS_NONE)
		return CUBLAS_STATUS_NOT_SUPPORTED;

	CUfunction kern = resolve_kernel("tinyblas_trsm_rupn_f32");
	if (!kern)
		return CUBLAS_STATUS_NOT_INITIALIZED;

	if (m == 0 || n == 0 || batchCount == 0)
		return CUBLAS_STATUS_SUCCESS;

	if (!A || !B)
		return CUBLAS_STATUS_INVALID_VALUE;

	size_t ptr_bytes = (size_t)batchCount * sizeof(void *);
	const void **Ah = (const void **)malloc(ptr_bytes);
	void **Bh = (void **)malloc(ptr_bytes);
	if (!Ah || !Bh) {
		free((void *)Ah);
		free(Bh);
		return CUBLAS_STATUS_ALLOC_FAILED;
	}

	cublasStatus_t rc = CUBLAS_STATUS_EXECUTION_FAILED;
	if (cuMemcpyDtoHAsync_v2((void *)Ah, (CUdeviceptr)(uintptr_t)A, ptr_bytes,
	                         handle->stream) == CUDA_SUCCESS &&
	    cuMemcpyDtoHAsync_v2((void *)Bh, (CUdeviceptr)(uintptr_t)B, ptr_bytes,
	                         handle->stream) == CUDA_SUCCESS &&
	    cuStreamSynchronize(handle->stream) == CUDA_SUCCESS) {
		unsigned int bx = 256u;
		unsigned int gx = (unsigned int)((m + 255) / 256);
		rc = CUBLAS_STATUS_SUCCESS;
		for (int i = 0; i < batchCount && rc == CUBLAS_STATUS_SUCCESS; ++i) {
			if (!Ah[i] || !Bh[i]) {
				rc = CUBLAS_STATUS_INVALID_VALUE;
				break;
			}
			struct trsm_rupn_f32_params p = {
				.A = (uint64_t)(uintptr_t)Ah[i],
				.X = (uint64_t)(uintptr_t)Bh[i],
				.k = m,
				.n = n,
				.lda = lda,
				.ldb = ldb,
				.alpha = *alpha,
			};
			rc = launch_kernel_params(kern, gx, 1u, 1u, bx, 1u, 1u, handle->stream, &p,
			                          sizeof(p));
		}
	}

	free((void *)Ah);
	free(Bh);
	return rc;
}

/* ------------------------------------------------------------------------- */
/* cuBLASLt link-compatibility entry points. Handle and descriptor lifecycle  */
/* succeeds so callers can probe capability; heuristic queries and matmul     */
/* fail closed with CUBLAS_STATUS_NOT_SUPPORTED so they take their fallback.  */
/* ------------------------------------------------------------------------- */

typedef struct cublasLtContext *cublasLtHandle_t;
typedef struct cublasLtMatmulDescStruct *cublasLtMatmulDesc_t;
typedef struct cublasLtMatrixLayoutStruct *cublasLtMatrixLayout_t;
typedef struct cublasLtMatmulPreferenceStruct *cublasLtMatmulPreference_t;

cublasStatus_t cublasLtCreate(cublasLtHandle_t *lighthandle);
cublasStatus_t cublasLtDestroy(cublasLtHandle_t lighthandle);
cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *matmulDesc,
                                        cublasComputeType_t computeType, cudaDataType scaleType);
cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc);
cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc, int attr,
                                              const void *buf, size_t sizeInBytes);
cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *matLayout, cudaDataType type,
                                          uint64_t rows, uint64_t cols, int64_t ld);
cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout);
cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t matLayout, int attr,
                                                const void *buf, size_t sizeInBytes);
cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *pref);
cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref);
cublasStatus_t
cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc,
                               cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
                               cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
                               cublasLtMatmulPreference_t preference, int requestedAlgoCount,
                               void *heuristicResultsArray, int *returnAlgoCount);
cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc,
                              const void *alpha, const void *A, cublasLtMatrixLayout_t Adesc,
                              const void *B, cublasLtMatrixLayout_t Bdesc, const void *beta,
                              const void *C, cublasLtMatrixLayout_t Cdesc, void *D,
                              cublasLtMatrixLayout_t Ddesc, const void *algo, void *workspace,
                              size_t workspaceSizeInBytes, void *stream);

struct cublasLtContext {
	uint32_t magic;
};

struct cublasLtMatmulDescStruct {
	uint32_t magic;
};

struct cublasLtMatrixLayoutStruct {
	uint32_t magic;
};

struct cublasLtMatmulPreferenceStruct {
	uint32_t magic;
};

#define CUBLASLT_HANDLE_MAGIC 0x4C54424Cu
#define CUBLASLT_MATMUL_DESC_MAGIC 0x4C544D44u
#define CUBLASLT_MATRIX_LAYOUT_MAGIC 0x4C544D4Cu
#define CUBLASLT_MATMUL_PREF_MAGIC 0x4C544D50u

/* Destroying NULL is a no-op; a non-NULL object must carry the expected magic tag. */
static cublasStatus_t lt_object_destroy(uint32_t *obj, uint32_t magic)
{
	if (!obj)
		return CUBLAS_STATUS_SUCCESS;
	if (*obj != magic)
		return CUBLAS_STATUS_INVALID_VALUE;
	*obj = 0u;
	free(obj);
	return CUBLAS_STATUS_SUCCESS;
}

/* Attributes are accepted but not retained: no matmul algorithm is ever selected. */
static cublasStatus_t lt_object_set_attribute(const uint32_t *obj, uint32_t magic, const void *buf,
                                              size_t sizeInBytes)
{
	if (!obj || *obj != magic)
		return CUBLAS_STATUS_INVALID_VALUE;
	if (!buf || sizeInBytes == 0u)
		return CUBLAS_STATUS_INVALID_VALUE;
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtCreate(cublasLtHandle_t *lighthandle)
{
	if (!lighthandle)
		return CUBLAS_STATUS_INVALID_VALUE;
	struct cublasLtContext *ctx = (struct cublasLtContext *)calloc(1u, sizeof(*ctx));
	if (!ctx)
		return CUBLAS_STATUS_ALLOC_FAILED;
	ctx->magic = CUBLASLT_HANDLE_MAGIC;
	*lighthandle = ctx;
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtDestroy(cublasLtHandle_t lighthandle)
{
	if (!lighthandle)
		return CUBLAS_STATUS_INVALID_VALUE;
	if (lighthandle->magic != CUBLASLT_HANDLE_MAGIC)
		return CUBLAS_STATUS_INVALID_VALUE;
	lighthandle->magic = 0u;
	free(lighthandle);
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *matmulDesc,
                                        cublasComputeType_t computeType, cudaDataType scaleType)
{
	(void)computeType;
	(void)scaleType;
	if (!matmulDesc)
		return CUBLAS_STATUS_INVALID_VALUE;
	struct cublasLtMatmulDescStruct *desc =
		(struct cublasLtMatmulDescStruct *)calloc(1u, sizeof(*desc));
	*matmulDesc = desc;
	if (!desc)
		return CUBLAS_STATUS_ALLOC_FAILED;
	desc->magic = CUBLASLT_MATMUL_DESC_MAGIC;
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t matmulDesc)
{
	return lt_object_destroy(matmulDesc ? &matmulDesc->magic : NULL,
	                         CUBLASLT_MATMUL_DESC_MAGIC);
}

cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t matmulDesc, int attr,
                                              const void *buf, size_t sizeInBytes)
{
	(void)attr;
	return lt_object_set_attribute(matmulDesc ? &matmulDesc->magic : NULL,
	                               CUBLASLT_MATMUL_DESC_MAGIC, buf, sizeInBytes);
}

cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *matLayout, cudaDataType type,
                                          uint64_t rows, uint64_t cols, int64_t ld)
{
	(void)type;
	(void)rows;
	(void)cols;
	(void)ld;
	if (!matLayout)
		return CUBLAS_STATUS_INVALID_VALUE;
	struct cublasLtMatrixLayoutStruct *layout =
		(struct cublasLtMatrixLayoutStruct *)calloc(1u, sizeof(*layout));
	*matLayout = layout;
	if (!layout)
		return CUBLAS_STATUS_ALLOC_FAILED;
	layout->magic = CUBLASLT_MATRIX_LAYOUT_MAGIC;
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t matLayout)
{
	return lt_object_destroy(matLayout ? &matLayout->magic : NULL,
	                         CUBLASLT_MATRIX_LAYOUT_MAGIC);
}

cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t matLayout, int attr,
                                                const void *buf, size_t sizeInBytes)
{
	(void)attr;
	return lt_object_set_attribute(matLayout ? &matLayout->magic : NULL,
	                               CUBLASLT_MATRIX_LAYOUT_MAGIC, buf, sizeInBytes);
}

cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *pref)
{
	if (!pref)
		return CUBLAS_STATUS_INVALID_VALUE;
	struct cublasLtMatmulPreferenceStruct *p =
		(struct cublasLtMatmulPreferenceStruct *)calloc(1u, sizeof(*p));
	*pref = p;
	if (!p)
		return CUBLAS_STATUS_ALLOC_FAILED;
	p->magic = CUBLASLT_MATMUL_PREF_MAGIC;
	return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t pref)
{
	return lt_object_destroy(pref ? &pref->magic : NULL, CUBLASLT_MATMUL_PREF_MAGIC);
}

cublasStatus_t
cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t operationDesc,
                               cublasLtMatrixLayout_t Adesc, cublasLtMatrixLayout_t Bdesc,
                               cublasLtMatrixLayout_t Cdesc, cublasLtMatrixLayout_t Ddesc,
                               cublasLtMatmulPreference_t preference, int requestedAlgoCount,
                               void *heuristicResultsArray, int *returnAlgoCount)
{
	(void)lightHandle;
	(void)operationDesc;
	(void)Adesc;
	(void)Bdesc;
	(void)Cdesc;
	(void)Ddesc;
	(void)preference;
	(void)requestedAlgoCount;
	(void)heuristicResultsArray;
	if (returnAlgoCount)
		*returnAlgoCount = 0;
	return CUBLAS_STATUS_NOT_SUPPORTED;
}

cublasStatus_t cublasLtMatmul(cublasLtHandle_t lightHandle, cublasLtMatmulDesc_t computeDesc,
                              const void *alpha, const void *A, cublasLtMatrixLayout_t Adesc,
                              const void *B, cublasLtMatrixLayout_t Bdesc, const void *beta,
                              const void *C, cublasLtMatrixLayout_t Cdesc, void *D,
                              cublasLtMatrixLayout_t Ddesc, const void *algo, void *workspace,
                              size_t workspaceSizeInBytes, void *stream)
{
	(void)lightHandle;
	(void)computeDesc;
	(void)alpha;
	(void)A;
	(void)Adesc;
	(void)B;
	(void)Bdesc;
	(void)beta;
	(void)C;
	(void)Cdesc;
	(void)D;
	(void)Ddesc;
	(void)algo;
	(void)workspace;
	(void)workspaceSizeInBytes;
	(void)stream;
	return CUBLAS_STATUS_NOT_SUPPORTED;
}
