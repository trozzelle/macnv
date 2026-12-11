/*
 * test_macnv_phase2_live.c — Live NVIDIA GPU Phase 2 verification gate:
 *   1. Hardware GPU event timing (cuEventElapsedTime & cudaEventElapsedTime)
 *   2. libcudart parity (props, MemGetInfo delta, memcpy/memset, strided
 *      cudaMemcpy2DAsync via copy2d.sm_<XY>.cubin, CUDA Graph capture/replay)
 *   3. libcublas numerical parity against CPU reference:
 *      - cublasSgemm_v2 (NN/NT/TN/TT, non-trivial alpha/beta)
 *      - cublasGemmEx FP16->FP16 (COMPUTE_16F half scalars)
 *      - cublasGemmEx FP16->FP32 (COMPUTE_32F aligned tc2/split-K & unaligned tc)
 *      - cublasGemmEx BF16->FP32 (COMPUTE_32F bf16_tc2)
 *      - cublasGemmStridedBatchedEx (FP32 & FP16)
 *      - cublasGemmEx captured inside a cudaGraph and replayed 5x
 *
 * SPDX-License-Identifier: MIT
 */
#include "macnv/cublas_v2.h"
#include "macnv/cuda_driver.h"
#include "macnv/cuda_runtime.h"

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
			fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__, __LINE__, #expr,  \
			        (int)_r, cublasGetStatusName(_r));                                 \
			exit(1);                                                                   \
		}                                                                                  \
	} while (0)

/* ------------------------------------------------------------------------- */
/* IEEE-754 half / bf16 conversion helpers for CPU reference                 */
/* ------------------------------------------------------------------------- */

static uint16_t f32_to_f16(float x)
{
	uint32_t u = 0;
	memcpy(&u, &x, sizeof(u));
	uint32_t sign = (u >> 16) & 0x8000u;
	int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
	uint32_t mant = u & 0x7fffffu;

	if (exp <= 0) {
		if (exp < -10)
			return (uint16_t)sign;
		mant |= 0x800000u;
		uint32_t shift = (uint32_t)(14 - exp);
		return (uint16_t)(sign | (mant >> shift));
	}
	if (exp >= 31)
		return (uint16_t)(sign | 0x7c00u);
	return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static float f16_to_f32(uint16_t h)
{
	uint32_t sign = ((uint32_t)(h >> 15)) & 1u;
	uint32_t exp = ((uint32_t)(h >> 10)) & 0x1fu;
	uint32_t man = (uint32_t)h & 0x3ffu;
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
	float out = 0.0f;
	memcpy(&out, &f, sizeof(out));
	return out;
}

static uint16_t f32_to_bf16(float x)
{
	uint32_t u = 0;
	memcpy(&u, &x, sizeof(u));
	u += 0x7fffu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b)
{
	uint32_t u = (uint32_t)b << 16;
	float out = 0.0f;
	memcpy(&out, &u, sizeof(out));
	return out;
}

static float det_val(int idx)
{
	int v = ((idx * 37 + 13) % 19) - 9;
	return (float)v * 0.125f;
}

/* Column-major reference GEMM: C = alpha * op(A) * op(B) + beta * C */
static void cpu_gemm_colmajor(int transa, int transb, int m, int n, int k, float alpha,
                              const float *A, int lda, const float *B, int ldb, float beta,
                              float *C, int ldc)
{
	for (int j = 0; j < n; ++j) {
		for (int i = 0; i < m; ++i) {
			double acc = 0.0;
			for (int p = 0; p < k; ++p) {
				double a = transa ? (double)A[i * lda + p] : (double)A[p * lda + i];
				double b = transb ? (double)B[p * ldb + j] : (double)B[j * ldb + p];
				acc += a * b;
			}
			double prev = (double)C[j * ldc + i];
			C[j * ldc + i] = (float)((double)alpha * acc + (double)beta * prev);
		}
	}
}

/* ------------------------------------------------------------------------- */
/* 1. libcudart Live Parity                                                  */
/* ------------------------------------------------------------------------- */

static void test_cudart_live(void)
{
	int count = 0;
	CHECK_RT(cudaGetDeviceCount(&count));
	assert(count >= 1);

	struct cudaDeviceProp prop;
	CHECK_RT(cudaGetDeviceProperties(&prop, 0));
	printf("[live] device 0: %s (sm_%d%d, %d SMs, %.2f GiB)\n", prop.name, prop.major,
	       prop.minor, prop.multiProcessorCount,
	       (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
	assert(prop.major >= 8);
	assert(prop.multiProcessorCount > 0);
	assert(prop.totalGlobalMem > (1ull << 30));

	/* MemGetInfo delta before/after 64 MiB allocation */
	size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0, free2 = 0, total2 = 0;
	CHECK_RT(cudaMemGetInfo(&free0, &total0));
	assert(total0 > 0 && free0 <= total0);

	const size_t alloc_sz = 64u << 20;
	void *d_tmp = NULL;
	CHECK_RT(cudaMalloc(&d_tmp, alloc_sz));
	CHECK_RT(cudaMemGetInfo(&free1, &total1));
	printf("[live] MemGetInfo: before=%.1f MiB, after_64MiB=%.1f MiB (delta=%.1f MiB)\n",
	       (double)free0 / (1024.0 * 1024.0), (double)free1 / (1024.0 * 1024.0),
	       (double)(free0 - free1) / (1024.0 * 1024.0));
	assert(free0 >= free1 + alloc_sz);

	CHECK_RT(cudaFree(d_tmp));
	CHECK_RT(cudaMemGetInfo(&free2, &total2));
	assert(free2 >= free0 - (1u << 20));

	/* MemsetAsync + H2D/D2H + strided cudaMemcpy2DAsync (hits copy2d.sm_86.cubin) */
	const size_t rows = 128u;
	const size_t width = 256u;
	const size_t spitch = 512u;
	const size_t dpitch = 384u;
	const size_t sbytes = rows * spitch;
	const size_t dbytes = rows * dpitch;

	uint8_t *h_src = (uint8_t *)malloc(sbytes);
	uint8_t *h_dst = (uint8_t *)malloc(dbytes);
	assert(h_src && h_dst);
	for (size_t r = 0; r < rows; ++r) {
		for (size_t c = 0; c < spitch; ++c)
			h_src[r * spitch + c] = (uint8_t)((r * 31u + c * 7u + 5u) & 0xffu);
	}

	void *d_src = NULL, *d_dst = NULL;
	CHECK_RT(cudaMalloc(&d_src, sbytes));
	CHECK_RT(cudaMalloc(&d_dst, dbytes));

	cudaStream_t st = NULL;
	CHECK_RT(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

	CHECK_RT(cudaMemcpyAsync(d_src, h_src, sbytes, cudaMemcpyHostToDevice, st));
	CHECK_RT(cudaMemsetAsync(d_dst, 0xA5, dbytes, st));
	CHECK_RT(cudaMemcpy2DAsync(d_dst, dpitch, d_src, spitch, width, rows,
	                           cudaMemcpyDeviceToDevice, st));
	CHECK_RT(cudaMemcpyAsync(h_dst, d_dst, dbytes, cudaMemcpyDeviceToHost, st));
	CHECK_RT(cudaStreamSynchronize(st));

	for (size_t r = 0; r < rows; ++r) {
		for (size_t c = 0; c < dpitch; ++c) {
			uint8_t expected = (c < width) ? h_src[r * spitch + c] : 0xA5u;
			if (h_dst[r * dpitch + c] != expected) {
				fprintf(stderr,
				        "FAIL copy2d mismatch at (%zu,%zu): got 0x%02x want "
				        "0x%02x\n",
				        r, c, h_dst[r * dpitch + c], expected);
				exit(1);
			}
		}
	}
	printf("[live] libcudart strided cudaMemcpy2DAsync (%zux%zu, spitch=%zu, dpitch=%zu): "
	       "PASS\n",
	       rows, width, spitch, dpitch);

	/* CUDA Graph capture & 10x replay of strided copy2d */
	CHECK_RT(cudaMemset(d_dst, 0x33, dbytes));
	CHECK_RT(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
	CHECK_RT(cudaMemcpy2DAsync(d_dst, dpitch, d_src, spitch, width, rows,
	                           cudaMemcpyDeviceToDevice, st));
	cudaGraph_t g = NULL;
	CHECK_RT(cudaStreamEndCapture(st, &g));
	assert(g != NULL);

	/* Verify seal-without-run: d_dst must still contain 0x33 */
	CHECK_RT(cudaMemcpy(h_dst, d_dst, dbytes, cudaMemcpyDeviceToHost));
	assert(h_dst[0] == 0x33u);

	cudaGraphExec_t ge = NULL;
	CHECK_RT(cudaGraphInstantiate(&ge, g, NULL, NULL, 0));
	for (int rep = 0; rep < 10; ++rep)
		CHECK_RT(cudaGraphLaunch(ge, st));
	CHECK_RT(cudaStreamSynchronize(st));

	CHECK_RT(cudaMemcpy(h_dst, d_dst, dbytes, cudaMemcpyDeviceToHost));
	for (size_t r = 0; r < rows; ++r) {
		for (size_t c = 0; c < width; ++c)
			assert(h_dst[r * dpitch + c] == h_src[r * spitch + c]);
	}
	printf("[live] libcudart CUDA Graph capture + 10x replay (copy2d): PASS\n");

	CHECK_RT(cudaGraphExecDestroy(ge));
	CHECK_RT(cudaGraphDestroy(g));
	CHECK_RT(cudaStreamDestroy(st));
	CHECK_RT(cudaFree(d_dst));
	CHECK_RT(cudaFree(d_src));
	free(h_dst);
	free(h_src);
}

/* ------------------------------------------------------------------------- */
/* 2. libcublas Live Numerical Parity + Graph Capture                        */
/* ------------------------------------------------------------------------- */

static void verify_sgemm_case(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                              int n, int k, float alpha, float beta)
{
	int oa = (ta != CUBLAS_OP_N);
	int ob = (tb != CUBLAS_OP_N);
	int lda = oa ? k : m;
	int ldb = ob ? n : k;
	int ldc = m;
	size_t nA = (size_t)lda * (size_t)(oa ? m : k);
	size_t nB = (size_t)ldb * (size_t)(ob ? k : n);
	size_t nC = (size_t)ldc * (size_t)n;

	float *hA = (float *)malloc(nA * sizeof(float));
	float *hB = (float *)malloc(nB * sizeof(float));
	float *hC = (float *)malloc(nC * sizeof(float));
	float *refC = (float *)malloc(nC * sizeof(float));
	assert(hA && hB && hC && refC);

	for (size_t i = 0; i < nA; ++i)
		hA[i] = det_val((int)i + 1);
	for (size_t i = 0; i < nB; ++i)
		hB[i] = det_val((int)i + 101);
	for (size_t i = 0; i < nC; ++i) {
		hC[i] = det_val((int)i + 211);
		refC[i] = hC[i];
	}

	cpu_gemm_colmajor(oa, ob, m, n, k, alpha, hA, lda, hB, ldb, beta, refC, ldc);

	float *dA = NULL, *dB = NULL, *dC = NULL;
	CHECK_RT(cudaMalloc((void **)&dA, nA * sizeof(float)));
	CHECK_RT(cudaMalloc((void **)&dB, nB * sizeof(float)));
	CHECK_RT(cudaMalloc((void **)&dC, nC * sizeof(float)));
	CHECK_RT(cudaMemcpy(dA, hA, nA * sizeof(float), cudaMemcpyHostToDevice));
	CHECK_RT(cudaMemcpy(dB, hB, nB * sizeof(float), cudaMemcpyHostToDevice));
	CHECK_RT(cudaMemcpy(dC, hC, nC * sizeof(float), cudaMemcpyHostToDevice));

	CHECK_BLAS(cublasSgemm_v2(h, ta, tb, m, n, k, &alpha, dA, lda, dB, ldb, &beta, dC, ldc));
	CHECK_RT(cudaMemcpy(hC, dC, nC * sizeof(float), cudaMemcpyDeviceToHost));

	float max_err = 0.0f;
	for (size_t i = 0; i < nC; ++i) {
		float e = fabsf(hC[i] - refC[i]);
		if (e > max_err)
			max_err = e;
	}
	if (max_err > 1e-3f) {
		fprintf(stderr, "FAIL Sgemm (%d,%d) %dx%dx%d max_err=%g\n", oa, ob, m, n, k,
		        (double)max_err);
		exit(1);
	}

	CHECK_RT(cudaFree(dC));
	CHECK_RT(cudaFree(dB));
	CHECK_RT(cudaFree(dA));
	free(refC);
	free(hC);
	free(hB);
	free(hA);
}

static void verify_gemm_ex_case(cublasHandle_t h, const char *label, cublasOperation_t ta,
                                cublasOperation_t tb, int m, int n, int k, cudaDataType dt_in,
                                cudaDataType dt_out, cublasComputeType_t ct, float alpha,
                                float beta, float tol)
{
	int oa = (ta != CUBLAS_OP_N);
	int ob = (tb != CUBLAS_OP_N);
	int lda = oa ? k : m;
	int ldb = ob ? n : k;
	int ldc = m;
	size_t nA = (size_t)lda * (size_t)(oa ? m : k);
	size_t nB = (size_t)ldb * (size_t)(ob ? k : n);
	size_t nC = (size_t)ldc * (size_t)n;
	size_t isz = (dt_in == CUDA_R_32F) ? 4u : 2u;
	size_t osz = (dt_out == CUDA_R_32F) ? 4u : 2u;

	float *refA = (float *)malloc(nA * sizeof(float));
	float *refB = (float *)malloc(nB * sizeof(float));
	float *refC = (float *)malloc(nC * sizeof(float));
	uint8_t *rawA = (uint8_t *)malloc(nA * isz);
	uint8_t *rawB = (uint8_t *)malloc(nB * isz);
	uint8_t *rawC = (uint8_t *)malloc(nC * osz);
	assert(refA && refB && refC && rawA && rawB && rawC);

	for (size_t i = 0; i < nA; ++i) {
		float v = det_val((int)i + 3);
		if (dt_in == CUDA_R_16F) {
			uint16_t h16 = f32_to_f16(v);
			memcpy(rawA + i * 2u, &h16, 2u);
			refA[i] = f16_to_f32(h16);
		} else {
			uint16_t b16 = f32_to_bf16(v);
			memcpy(rawA + i * 2u, &b16, 2u);
			refA[i] = bf16_to_f32(b16);
		}
	}
	for (size_t i = 0; i < nB; ++i) {
		float v = det_val((int)i + 59);
		if (dt_in == CUDA_R_16F) {
			uint16_t h16 = f32_to_f16(v);
			memcpy(rawB + i * 2u, &h16, 2u);
			refB[i] = f16_to_f32(h16);
		} else {
			uint16_t b16 = f32_to_bf16(v);
			memcpy(rawB + i * 2u, &b16, 2u);
			refB[i] = bf16_to_f32(b16);
		}
	}
	for (size_t i = 0; i < nC; ++i) {
		float v = det_val((int)i + 137);
		if (dt_out == CUDA_R_16F) {
			uint16_t h16 = f32_to_f16(v);
			memcpy(rawC + i * 2u, &h16, 2u);
			refC[i] = f16_to_f32(h16);
		} else {
			memcpy(rawC + i * 4u, &v, 4u);
			refC[i] = v;
		}
	}

	uint16_t alpha16 = f32_to_f16(alpha);
	uint16_t beta16 = f32_to_f16(beta);
	const void *p_alpha = (ct == CUBLAS_COMPUTE_16F) ? (const void *)&alpha16 : &alpha;
	const void *p_beta = (ct == CUBLAS_COMPUTE_16F) ? (const void *)&beta16 : &beta;
	float eff_alpha = (ct == CUBLAS_COMPUTE_16F) ? f16_to_f32(alpha16) : alpha;
	float eff_beta = (ct == CUBLAS_COMPUTE_16F) ? f16_to_f32(beta16) : beta;

	cpu_gemm_colmajor(oa, ob, m, n, k, eff_alpha, refA, lda, refB, ldb, eff_beta, refC, ldc);

	void *dA = NULL, *dB = NULL, *dC = NULL;
	CHECK_RT(cudaMalloc(&dA, nA * isz));
	CHECK_RT(cudaMalloc(&dB, nB * isz));
	CHECK_RT(cudaMalloc(&dC, nC * osz));
	CHECK_RT(cudaMemcpy(dA, rawA, nA * isz, cudaMemcpyHostToDevice));
	CHECK_RT(cudaMemcpy(dB, rawB, nB * isz, cudaMemcpyHostToDevice));
	CHECK_RT(cudaMemcpy(dC, rawC, nC * osz, cudaMemcpyHostToDevice));

	CHECK_BLAS(cublasGemmEx(h, ta, tb, m, n, k, p_alpha, dA, dt_in, lda, dB, dt_in, ldb, p_beta,
	                        dC, dt_out, ldc, ct, CUBLAS_GEMM_DEFAULT));
	CHECK_RT(cudaMemcpy(rawC, dC, nC * osz, cudaMemcpyDeviceToHost));

	float max_err = 0.0f;
	for (size_t i = 0; i < nC; ++i) {
		float got = 0.0f;
		if (dt_out == CUDA_R_16F) {
			uint16_t h16 = 0;
			memcpy(&h16, rawC + i * 2u, 2u);
			got = f16_to_f32(h16);
		} else {
			memcpy(&got, rawC + i * 4u, 4u);
		}
		float e = fabsf(got - refC[i]);
		if (e > max_err)
			max_err = e;
	}
	printf("[live] libcublas %-28s %dx%dx%d max_err=%.6f (tol=%.4f)\n", label, m, n, k,
	       (double)max_err, (double)tol);
	if (max_err > tol) {
		fprintf(stderr, "FAIL %s max_err=%g > tol=%g\n", label, (double)max_err,
		        (double)tol);
		exit(1);
	}

	CHECK_RT(cudaFree(dC));
	CHECK_RT(cudaFree(dB));
	CHECK_RT(cudaFree(dA));
	free(rawC);
	free(rawB);
	free(rawA);
	free(refC);
	free(refB);
	free(refA);
}

static void test_cublas_and_events_live(void)
{
	cublasHandle_t h = NULL;
	CHECK_BLAS(cublasCreate_v2(&h));

	/* FP32 NN/NT/TN/TT */
	verify_sgemm_case(h, CUBLAS_OP_N, CUBLAS_OP_N, 67, 53, 71, 1.75f, -0.5f);
	verify_sgemm_case(h, CUBLAS_OP_N, CUBLAS_OP_T, 64, 48, 80, 1.25f, 0.25f);
	verify_sgemm_case(h, CUBLAS_OP_T, CUBLAS_OP_N, 48, 64, 96, -0.75f, 0.5f);
	verify_sgemm_case(h, CUBLAS_OP_T, CUBLAS_OP_T, 128, 128, 128, 1.0f, 0.0f);
	printf("[live] libcublas Sgemm_v2 (NN/NT/TN/TT): PASS\n");

	/* FP16 -> FP16 with COMPUTE_16F half scalars (tc2) */
	verify_gemm_ex_case(h, "FP16->FP16 COMPUTE_16F tc2", CUBLAS_OP_N, CUBLAS_OP_N, 128, 128,
	                    128, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, 1.5f, 0.25f, 0.05f);

	/* FP16 -> FP32 aligned (hits tc2k split-K on small n) */
	verify_gemm_ex_case(h, "FP16->FP32 COMPUTE_32F splitK", CUBLAS_OP_T, CUBLAS_OP_N, 128, 32,
	                    512, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F, 1.0f, 0.5f, 0.05f);

	/* FP16 -> FP32 unaligned (hits tinyblas_gemm_f16_tc) */
	verify_gemm_ex_case(h, "FP16->FP32 COMPUTE_32F tc", CUBLAS_OP_N, CUBLAS_OP_T, 37, 29, 45,
	                    CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F, 1.25f, -0.25f, 0.05f);

	/* BF16 -> FP32 aligned (hits bf16_tc2) */
	verify_gemm_ex_case(h, "BF16->FP32 COMPUTE_32F tc2", CUBLAS_OP_N, CUBLAS_OP_N, 128, 128,
	                    128, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F, 1.0f, 0.0f, 0.1f);

	/* StridedBatchedEx (FP32 & FP16) */
	{
		const int m = 64, n = 64, k = 64, batch = 4;
		const long long sA = (long long)(m * k);
		const long long sB = (long long)(k * n);
		const long long sC = (long long)(m * n);
		float *hA = (float *)malloc((size_t)(batch * sA) * sizeof(float));
		float *hB = (float *)malloc((size_t)(batch * sB) * sizeof(float));
		float *hC = (float *)calloc((size_t)(batch * sC), sizeof(float));
		float *refC = (float *)calloc((size_t)(batch * sC), sizeof(float));
		uint16_t *hA16 = (uint16_t *)malloc((size_t)(batch * sA) * sizeof(uint16_t));
		uint16_t *hB16 = (uint16_t *)malloc((size_t)(batch * sB) * sizeof(uint16_t));
		float *refA16 = (float *)malloc((size_t)(batch * sA) * sizeof(float));
		float *refB16 = (float *)malloc((size_t)(batch * sB) * sizeof(float));
		assert(hA && hB && hC && refC && hA16 && hB16 && refA16 && refB16);

		for (long long i = 0; i < batch * sA; ++i) {
			hA[i] = det_val((int)i + 7);
			hA16[i] = f32_to_f16(hA[i]);
			refA16[i] = f16_to_f32(hA16[i]);
		}
		for (long long i = 0; i < batch * sB; ++i) {
			hB[i] = det_val((int)i + 83);
			hB16[i] = f32_to_f16(hB[i]);
			refB16[i] = f16_to_f32(hB16[i]);
		}

		float alpha = 1.0f, beta = 0.0f;
		void *dA = NULL, *dB = NULL, *dC = NULL;
		CHECK_RT(cudaMalloc(&dA, (size_t)(batch * sA) * sizeof(float)));
		CHECK_RT(cudaMalloc(&dB, (size_t)(batch * sB) * sizeof(float)));
		CHECK_RT(cudaMalloc(&dC, (size_t)(batch * sC) * sizeof(float)));
		CHECK_RT(cudaMemcpy(dA, hA, (size_t)(batch * sA) * sizeof(float),
		                    cudaMemcpyHostToDevice));
		CHECK_RT(cudaMemcpy(dB, hB, (size_t)(batch * sB) * sizeof(float),
		                    cudaMemcpyHostToDevice));

		CHECK_BLAS(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
		                                     (const float *)dA, m, sA, (const float *)dB, k,
		                                     sB, &beta, (float *)dC, m, sC, batch));
		CHECK_RT(cudaMemcpy(hC, dC, (size_t)(batch * sC) * sizeof(float),
		                    cudaMemcpyDeviceToHost));
		for (int b = 0; b < batch; ++b) {
			cpu_gemm_colmajor(0, 0, m, n, k, alpha, hA + b * sA, m, hB + b * sB, k,
			                  beta, refC + b * sC, m);
			for (long long i = 0; i < sC; ++i)
				assert(fabsf(hC[b * sC + i] - refC[b * sC + i]) < 1e-3f);
		}

		/* FP16 StridedBatchedEx -> FP32 */
		CHECK_RT(cudaMemcpy(dA, hA16, (size_t)(batch * sA) * sizeof(uint16_t),
		                    cudaMemcpyHostToDevice));
		CHECK_RT(cudaMemcpy(dB, hB16, (size_t)(batch * sB) * sizeof(uint16_t),
		                    cudaMemcpyHostToDevice));
		CHECK_BLAS(cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
		                                      dA, CUDA_R_16F, m, sA, dB, CUDA_R_16F, k, sB,
		                                      &beta, dC, CUDA_R_32F, m, sC, batch,
		                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
		CHECK_RT(cudaMemcpy(hC, dC, (size_t)(batch * sC) * sizeof(float),
		                    cudaMemcpyDeviceToHost));
		for (int b = 0; b < batch; ++b) {
			memset(refC + b * sC, 0, (size_t)sC * sizeof(float));
			cpu_gemm_colmajor(0, 0, m, n, k, alpha, refA16 + b * sA, m, refB16 + b * sB,
			                  k, beta, refC + b * sC, m);
			for (long long i = 0; i < sC; ++i)
				assert(fabsf(hC[b * sC + i] - refC[b * sC + i]) < 0.05f);
		}
		printf("[live] libcublas StridedBatched (FP32 & FP16, batch=%d): PASS\n", batch);

		CHECK_RT(cudaFree(dC));
		CHECK_RT(cudaFree(dB));
		CHECK_RT(cudaFree(dA));
		free(refB16);
		free(refA16);
		free(hB16);
		free(hA16);
		free(refC);
		free(hC);
		free(hB);
		free(hA);
	}

	/* cublasGemmEx captured inside a cudaGraph and replayed 5x (fresh handle, no pre-alloc ws) */
	{
		cublasHandle_t hg = NULL;
		CHECK_BLAS(cublasCreate_v2(&hg));
		cudaStream_t st = NULL;
		CHECK_RT(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
		CHECK_BLAS(cublasSetStream_v2(hg, st));

		const int m = 128, n = 32, k = 512;
		uint16_t *hA = (uint16_t *)malloc((size_t)(m * k) * sizeof(uint16_t));
		uint16_t *hB = (uint16_t *)malloc((size_t)(k * n) * sizeof(uint16_t));
		float *refA = (float *)malloc((size_t)(m * k) * sizeof(float));
		float *refB = (float *)malloc((size_t)(k * n) * sizeof(float));
		float *refC = (float *)calloc((size_t)(m * n), sizeof(float));
		float *hC = (float *)calloc((size_t)(m * n), sizeof(float));
		assert(hA && hB && refA && refB && refC && hC);

		for (int i = 0; i < m * k; ++i) {
			hA[i] = f32_to_f16(det_val(i + 11));
			refA[i] = f16_to_f32(hA[i]);
		}
		for (int i = 0; i < k * n; ++i) {
			hB[i] = f32_to_f16(det_val(i + 29));
			refB[i] = f16_to_f32(hB[i]);
		}
		cpu_gemm_colmajor(0, 0, m, n, k, 1.0f, refA, m, refB, k, 0.0f, refC, m);

		void *dA = NULL, *dB = NULL, *dC = NULL;
		CHECK_RT(cudaMalloc(&dA, (size_t)(m * k) * sizeof(uint16_t)));
		CHECK_RT(cudaMalloc(&dB, (size_t)(k * n) * sizeof(uint16_t)));
		CHECK_RT(cudaMalloc(&dC, (size_t)(m * n) * sizeof(float)));
		CHECK_RT(cudaMemcpy(dA, hA, (size_t)(m * k) * sizeof(uint16_t),
		                    cudaMemcpyHostToDevice));
		CHECK_RT(cudaMemcpy(dB, hB, (size_t)(k * n) * sizeof(uint16_t),
		                    cudaMemcpyHostToDevice));
		CHECK_RT(cudaMemset(dC, 0, (size_t)(m * n) * sizeof(float)));

		float alpha = 1.0f, beta = 0.0f;
		CHECK_RT(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
		CHECK_BLAS(cublasGemmEx(hg, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dA,
		                        CUDA_R_16F, m, dB, CUDA_R_16F, k, &beta, dC, CUDA_R_32F, m,
		                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
		cudaGraph_t g = NULL;
		CHECK_RT(cudaStreamEndCapture(st, &g));

		cudaGraphExec_t ge = NULL;
		CHECK_RT(cudaGraphInstantiate(&ge, g, NULL, NULL, 0));
		for (int rep = 0; rep < 5; ++rep) {
			CHECK_RT(cudaMemsetAsync(dC, 0, (size_t)(m * n) * sizeof(float), st));
			CHECK_RT(cudaGraphLaunch(ge, st));
			CHECK_RT(cudaStreamSynchronize(st));
			CHECK_RT(cudaMemcpy(hC, dC, (size_t)(m * n) * sizeof(float),
			                    cudaMemcpyDeviceToHost));
			for (int i = 0; i < m * n; ++i)
				assert(fabsf(hC[i] - refC[i]) < 0.05f);
		}
		printf("[live] libcublas cublasGemmEx CUDA Graph capture + 5x replay: PASS\n");

		CHECK_RT(cudaGraphExecDestroy(ge));
		CHECK_RT(cudaGraphDestroy(g));
		CHECK_RT(cudaStreamDestroy(st));
		CHECK_BLAS(cublasDestroy_v2(hg));
		CHECK_RT(cudaFree(dC));
		CHECK_RT(cudaFree(dB));
		CHECK_RT(cudaFree(dA));
		free(hC);
		free(refC);
		free(refB);
		free(refA);
		free(hB);
		free(hA);
	}

	/* 3. Hardware GPU Event Timing (cuEventElapsedTime & cudaEventElapsedTime) */
	{
		const int m = 1024, n = 1024, k = 1024;
		void *dA = NULL, *dB = NULL, *dC = NULL;
		CHECK_RT(cudaMalloc(&dA, (size_t)(m * k) * sizeof(uint16_t)));
		CHECK_RT(cudaMalloc(&dB, (size_t)(k * n) * sizeof(uint16_t)));
		CHECK_RT(cudaMalloc(&dC, (size_t)(m * n) * sizeof(float)));
		CHECK_RT(cudaMemset(dA, 0x3c, (size_t)(m * k) * sizeof(uint16_t)));
		CHECK_RT(cudaMemset(dB, 0x3c, (size_t)(k * n) * sizeof(uint16_t)));
		CHECK_RT(cudaMemset(dC, 0, (size_t)(m * n) * sizeof(float)));

		cudaStream_t st = NULL;
		CHECK_RT(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
		CHECK_BLAS(cublasSetStream_v2(h, st));

		cudaEvent_t ev_start = NULL, ev_end = NULL, ev_notime = NULL, ev_unrec = NULL;
		CHECK_RT(cudaEventCreate(&ev_start));
		CHECK_RT(cudaEventCreate(&ev_end));
		CHECK_RT(cudaEventCreateWithFlags(&ev_notime, cudaEventDisableTiming));
		CHECK_RT(cudaEventCreate(&ev_unrec));

		float alpha = 1.0f, beta = 0.0f;
		CHECK_RT(cudaEventRecord(ev_start, st));
		for (int it = 0; it < 8; ++it) {
			CHECK_BLAS(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dA,
			                        CUDA_R_16F, m, dB, CUDA_R_16F, k, &beta, dC,
			                        CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
			                        CUBLAS_GEMM_DEFAULT));
		}
		CHECK_RT(cudaEventRecord(ev_end, st));
		CHECK_RT(cudaEventRecord(ev_notime, st));

		/* Probe unsynced query/elapsed (may be NotReady or Success if GPU already finished) */
		float probe_ms = 0.0f;
		cudaError_t qerr = cudaEventQuery(ev_end);
		assert(qerr == cudaErrorNotReady || qerr == cudaSuccess);
		assert(cudaGetLastError() == cudaSuccess); /* Query NotReady must not poison TLS */
		cudaError_t eerr = cudaEventElapsedTime(&probe_ms, ev_start, ev_end);
		assert(eerr == cudaErrorNotReady || eerr == cudaSuccess);
		(void)cudaGetLastError();

		CHECK_RT(cudaEventSynchronize(ev_end));
		CHECK_RT(cudaEventSynchronize(ev_notime));

		float rt_fwd = 0.0f, rt_rev = 0.0f, cu_fwd = 0.0f, cu_rev = 0.0f;
		CHECK_RT(cudaEventElapsedTime(&rt_fwd, ev_start, ev_end));
		CHECK_RT(cudaEventElapsedTime(&rt_rev, ev_end, ev_start));
		CHECK_CU(cuEventElapsedTime(&cu_fwd, (CUevent)ev_start, (CUevent)ev_end));
		CHECK_CU(cuEventElapsedTime(&cu_rev, (CUevent)ev_end, (CUevent)ev_start));

		printf("[live] hardware GPU event timing (8x 1024^3 FP16 GEMM): "
		       "fwd=%.4f ms, rev=%.4f ms (probe=%s)\n",
		       (double)rt_fwd, (double)rt_rev, cudaGetErrorName(eerr));
		assert(rt_fwd > 0.001f && rt_fwd < 5000.0f);
		assert(rt_rev < -0.001f && fabsf(rt_fwd + rt_rev) < 1e-4f);
		assert(fabsf(cu_fwd - rt_fwd) < 1e-5f);
		assert(fabsf(cu_rev - rt_rev) < 1e-5f);

		/* DISABLE_TIMING & unrecorded events must fail with InvalidResourceHandle */
		assert(cudaEventElapsedTime(&rt_fwd, ev_notime, ev_end) ==
		       cudaErrorInvalidResourceHandle);
		assert(cuEventElapsedTime(&cu_fwd, (CUevent)ev_notime, (CUevent)ev_end) ==
		       CUDA_ERROR_INVALID_HANDLE);
		assert(cudaEventElapsedTime(&rt_fwd, ev_start, ev_unrec) ==
		       cudaErrorInvalidResourceHandle);
		(void)cudaGetLastError();

		CHECK_RT(cudaEventDestroy(ev_unrec));
		CHECK_RT(cudaEventDestroy(ev_notime));
		CHECK_RT(cudaEventDestroy(ev_end));
		CHECK_RT(cudaEventDestroy(ev_start));
		CHECK_RT(cudaStreamDestroy(st));
		CHECK_RT(cudaFree(dC));
		CHECK_RT(cudaFree(dB));
		CHECK_RT(cudaFree(dA));
	}

	CHECK_BLAS(cublasDestroy_v2(h));
}

int main(void)
{
	test_cudart_live();
	test_cublas_and_events_live();
	printf("test_macnv_phase2_live: ALL PASSED\n");
	return 0;
}
