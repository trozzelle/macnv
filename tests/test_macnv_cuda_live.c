/*
 * Live RTX 3090 end-to-end verification gate for macnv Phase 1:
 *   1. cuInit + device info + cuMemGetInfo_v2
 *   2. cuMemAlloc + HtoD + .cubin load + 64x NOREPLY pipelined launches + DtoH exact check
 *   3. CUDA Graph capture + 10x graph replay exact check
 *   4. Abrupt child process exit (_exit without freeing 64 MiB) -> macnvd reclaims VRAM
 */
#include "macnv/cuda_driver.h"

#include <assert.h>
#include <math.h>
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

int main(int argc, char **argv)
{
	if (argc >= 2 && strcmp(argv[1], "--crash-alloc-child") == 0) {
		CHECK_CU(cuInit(0));
		CUdevice cdev = -1;
		CHECK_CU(cuDeviceGet(&cdev, 0));
		CUcontext cctx = NULL;
		CHECK_CU(cuDevicePrimaryCtxRetain(&cctx, cdev));
		CHECK_CU(cuCtxSetCurrent(cctx));
		CUdeviceptr leaked = 0;
		CHECK_CU(cuMemAlloc_v2(&leaked, 64ull << 20));
		_exit(0);
	}
	if (argc < 2) {
		fprintf(stderr, "Usage: %s <vec_add.cubin>\n", argv[0]);
		return 2;
	}
	const char *cubin_path = argv[1];

	CHECK_CU(cuInit(0));
	int ndev = 0;
	CHECK_CU(cuDeviceGetCount(&ndev));
	assert(ndev >= 1);

	CUdevice dev = -1;
	CHECK_CU(cuDeviceGet(&dev, 0));
	char name[256] = {0};
	CHECK_CU(cuDeviceGetName(name, sizeof(name), dev));
	int maj = 0, min = 0, sms = 0;
	CHECK_CU(cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
	CHECK_CU(cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
	CHECK_CU(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));

	CUcontext ctx = NULL;
	CHECK_CU(cuDevicePrimaryCtxRetain(&ctx, dev));
	CHECK_CU(cuCtxSetCurrent(ctx));

	size_t free_b = 0, total_b = 0;
	CHECK_CU(cuMemGetInfo_v2(&free_b, &total_b));
	printf("live: %s (sm_%d%d, %d SMs, %zu / %zu MiB free)\n", name, maj, min, sms,
	       free_b >> 20, total_b >> 20);
	assert(maj >= 8 && sms > 0 && total_b > 0);

	/* 2. Vector add (1M floats) + 64x NOREPLY pipelined launches */
	const unsigned int N = 1u << 20;
	const size_t bytes = (size_t)N * sizeof(float);
	float *ha = malloc(bytes);
	float *hb = malloc(bytes);
	float *ho = calloc(N, sizeof(float));
	assert(ha && hb && ho);
	for (unsigned int i = 0; i < N; ++i) {
		ha[i] = (float)(i % 1024) * 0.25f;
		hb[i] = (float)((i * 7u) % 512) * 0.5f;
	}

	CUdeviceptr da = 0, db = 0, dout = 0;
	CHECK_CU(cuMemAlloc_v2(&da, bytes));
	CHECK_CU(cuMemAlloc_v2(&db, bytes));
	CHECK_CU(cuMemAlloc_v2(&dout, bytes));
	CHECK_CU(cuMemcpyHtoD_v2(da, ha, bytes));
	CHECK_CU(cuMemcpyHtoD_v2(db, hb, bytes));
	CHECK_CU(cuMemsetD8_v2(dout, 0, bytes));

	CUmodule mod = NULL;
	CUfunction fn = NULL;
	CHECK_CU(cuModuleLoad(&mod, cubin_path));
	CHECK_CU(cuModuleGetFunction(&fn, mod, "vec_add_f32"));

	CUstream stream = NULL;
	CHECK_CU(cuStreamCreate(&stream, 0));

	unsigned int n_arg = N;
	void *kparams[] = {&da, &db, &dout, &n_arg};
	unsigned int grid_x = (N + 255u) / 256u;

	for (int iter = 0; iter < 64; ++iter) {
		CHECK_CU(cuLaunchKernel(fn, grid_x, 1, 1, 256, 1, 1, 0, stream, kparams, NULL));
	}
	CHECK_CU(cuStreamSynchronize(stream));
	CHECK_CU(cuMemcpyDtoH_v2(ho, dout, bytes));

	for (unsigned int i = 0; i < N; ++i) {
		float want = ha[i] + hb[i];
		if (fabsf(ho[i] - want) > 1e-5f) {
			fprintf(stderr, "FAIL mismatch at %u: got %f want %f\n", i, ho[i], want);
			return 1;
		}
	}
	printf("live: 64x NOREPLY pipelined vec_add_f32 (%u elems) EXACT PASS\n", N);

	/* 3. CUDA Graph capture + 10x replay */
	CHECK_CU(cuMemsetD8_v2(dout, 0, bytes));
	memset(ho, 0, bytes);
	CHECK_CU(cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
	CHECK_CU(cuLaunchKernel(fn, grid_x, 1, 1, 256, 1, 1, 0, stream, kparams, NULL));
	CUgraph graph = NULL;
	CHECK_CU(cuStreamEndCapture(stream, &graph));
	CUgraphExec gexec = NULL;
	CHECK_CU(cuGraphInstantiate(&gexec, graph, NULL, NULL, 0));
	for (int iter = 0; iter < 10; ++iter) {
		CHECK_CU(cuGraphLaunch(gexec, stream));
	}
	CHECK_CU(cuStreamSynchronize(stream));
	CHECK_CU(cuMemcpyDtoH_v2(ho, dout, bytes));
	for (unsigned int i = 0; i < N; ++i) {
		float want = ha[i] + hb[i];
		if (fabsf(ho[i] - want) > 1e-5f) {
			fprintf(stderr, "FAIL graph mismatch at %u: got %f want %f\n", i, ho[i],
				want);
			return 1;
		}
	}
	printf("live: 10x CUDA Graph replay EXACT PASS\n");

	CHECK_CU(cuGraphExecDestroy(gexec));
	CHECK_CU(cuGraphDestroy(graph));
	CHECK_CU(cuStreamDestroy_v2(stream));
	CHECK_CU(cuModuleUnload(mod));
	CHECK_CU(cuMemFree_v2(dout));
	CHECK_CU(cuMemFree_v2(db));
	CHECK_CU(cuMemFree_v2(da));
	free(ho);
	free(hb);
	free(ha);

	/* 4. Crash-client VRAM reclaim check */
	size_t free_before = 0, total_before = 0;
	CHECK_CU(cuMemGetInfo_v2(&free_before, &total_before));

	pid_t pid = fork();
	assert(pid >= 0);
	if (pid == 0) {
		execl(argv[0], argv[0], "--crash-alloc-child", (char *)NULL);
		_exit(127);
	}
	int status = 0;
	assert(waitpid(pid, &status, 0) == pid);
	assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);

	size_t free_after = 0, total_after = 0;
	for (int i = 0; i < 20; ++i) {
		CHECK_CU(cuMemGetInfo_v2(&free_after, &total_after));
		if (free_after >= free_before)
			break;
		usleep(20000);
	}
	printf("live: crash-client 64 MiB reclaim check: free_before=%zu MiB free_after=%zu MiB\n",
	       free_before >> 20, free_after >> 20);
	assert(free_after + (1ull << 20) >= free_before);

	CHECK_CU(cuDevicePrimaryCtxRelease(dev));
	printf("test_macnv_cuda_live: PASS\n");
	return 0;
}
