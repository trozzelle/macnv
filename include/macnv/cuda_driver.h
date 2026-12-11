/*
 * macnv/cuda_driver.h — CUDA Driver API (libcuda) declarations for macnv.
 *
 * SPDX-License-Identifier: MIT
 *
 * Pure C11 header matching NVIDIA's CUDA Driver API ABI for Phase 1.
 */
#ifndef MACNV_CUDA_DRIVER_H
#define MACNV_CUDA_DRIVER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum cudaError_enum {
	CUDA_SUCCESS               = 0,
	CUDA_ERROR_INVALID_VALUE   = 1,
	CUDA_ERROR_OUT_OF_MEMORY   = 2,
	CUDA_ERROR_NOT_INITIALIZED = 3,
	CUDA_ERROR_DEINITIALIZED   = 4,
	CUDA_ERROR_NO_DEVICE       = 100,
	CUDA_ERROR_INVALID_DEVICE  = 101,
	CUDA_ERROR_INVALID_IMAGE   = 200,
	CUDA_ERROR_INVALID_CONTEXT = 201,
	CUDA_ERROR_INVALID_HANDLE  = 400,
	CUDA_ERROR_NOT_FOUND       = 500,
	CUDA_ERROR_NOT_READY       = 600,
	CUDA_ERROR_LAUNCH_FAILED   = 719,
	CUDA_ERROR_NOT_SUPPORTED   = 801,
	CUDA_ERROR_UNKNOWN         = 999,
} CUresult;

typedef int      CUdevice;
typedef uint64_t CUdeviceptr;

typedef struct CUctx_st       *CUcontext;
typedef struct CUmod_st       *CUmodule;
typedef struct CUfunc_st      *CUfunction;
typedef struct CUstream_st    *CUstream;
typedef struct CUevent_st     *CUevent;
typedef struct CUgraph_st     *CUgraph;
typedef struct CUgraphExec_st *CUgraphExec;
typedef struct CUgraphNode_st *CUgraphNode;

typedef int CUjit_option;

typedef enum CUdevice_attribute_enum {
	CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK                = 1,
	CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X                      = 2,
	CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y                      = 3,
	CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z                      = 4,
	CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X                       = 5,
	CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y                       = 6,
	CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z                       = 7,
	CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK          = 8,
	CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY                = 9,
	CU_DEVICE_ATTRIBUTE_WARP_SIZE                            = 10,
	CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK              = 12,
	CU_DEVICE_ATTRIBUTE_CLOCK_RATE                           = 13,
	CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT                 = 16,
	CU_DEVICE_ATTRIBUTE_INTEGRATED                           = 18,
	CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY                  = 19,
	CU_DEVICE_ATTRIBUTE_COMPUTE_MODE                         = 20,
	CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS                   = 31,
	CU_DEVICE_ATTRIBUTE_PCI_BUS_ID                           = 33,
	CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID                        = 34,
	CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE                    = 36,
	CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH              = 37,
	CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE                        = 38,
	CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR       = 39,
	CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT                   = 40,
	CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING                   = 41,
	CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID                        = 50,
	CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR             = 75,
	CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR             = 76,
	CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81,
	CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY                       = 83,
	CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH                   = 95,
	CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN    = 97,
} CUdevice_attribute;

typedef enum CUfunction_attribute_enum {
	CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK             = 0,
	CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES                 = 1,
	CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES                  = 2,
	CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES                  = 3,
	CU_FUNC_ATTRIBUTE_NUM_REGS                          = 4,
	CU_FUNC_ATTRIBUTE_PTX_VERSION                       = 5,
	CU_FUNC_ATTRIBUTE_BINARY_VERSION                    = 6,
	CU_FUNC_ATTRIBUTE_CACHE_MODE_CA                     = 7,
	CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES     = 8,
	CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT  = 9,
} CUfunction_attribute;

typedef enum CUstreamCaptureMode_enum {
	CU_STREAM_CAPTURE_MODE_GLOBAL       = 0,
	CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1,
	CU_STREAM_CAPTURE_MODE_RELAXED      = 2,
} CUstreamCaptureMode;

typedef enum CUstreamCaptureStatus_enum {
	CU_STREAM_CAPTURE_STATUS_NONE        = 0,
	CU_STREAM_CAPTURE_STATUS_ACTIVE      = 1,
	CU_STREAM_CAPTURE_STATUS_INVALIDATED = 2,
} CUstreamCaptureStatus;

typedef enum CUgraphExecUpdateResult_enum {
	CU_GRAPH_EXEC_UPDATE_SUCCESS                           = 0,
	CU_GRAPH_EXEC_UPDATE_ERROR                             = 1,
	CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED            = 2,
	CU_GRAPH_EXEC_UPDATE_ERROR_NODE_TYPE_CHANGED           = 3,
	CU_GRAPH_EXEC_UPDATE_ERROR_FUNCTION_CHANGED            = 4,
	CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED          = 5,
	CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED               = 6,
	CU_GRAPH_EXEC_UPDATE_ERROR_UNSUPPORTED_FUNCTION_CHANGE = 7,
} CUgraphExecUpdateResult;

typedef struct CUlaunchAttribute_st {
	int           id;
	unsigned char pad[4];
	uint64_t      value[2];
} CUlaunchAttribute;

typedef struct CUlaunchConfig_st {
	unsigned int       gridDimX;
	unsigned int       gridDimY;
	unsigned int       gridDimZ;
	unsigned int       blockDimX;
	unsigned int       blockDimY;
	unsigned int       blockDimZ;
	unsigned int       sharedMemBytes;
	CUstream           hStream;
	CUlaunchAttribute *attrs;
	unsigned int       numAttrs;
} CUlaunchConfig;

#define CU_LAUNCH_PARAM_END            ((void *)0x00)
#define CU_LAUNCH_PARAM_BUFFER_POINTER ((void *)0x01)
#define CU_LAUNCH_PARAM_BUFFER_SIZE    ((void *)0x02)

#define CU_STREAM_DEFAULT      0x0u
#define CU_STREAM_NON_BLOCKING 0x1u

#define CU_EVENT_DEFAULT        0x0u
#define CU_EVENT_BLOCKING_SYNC  0x1u
#define CU_EVENT_DISABLE_TIMING 0x2u

#define CU_MEMHOSTALLOC_PORTABLE      0x01u
#define CU_MEMHOSTALLOC_DEVICEMAP     0x02u
#define CU_MEMHOSTALLOC_WRITECOMBINED 0x04u

/* Initialization & Device Management */
CUresult cuInit(unsigned int Flags);
CUresult cuDriverGetVersion(int *driverVersion);
CUresult cuDeviceGetCount(int *count);
CUresult cuDeviceGet(CUdevice *device, int ordinal);
CUresult cuDeviceGetName(char *name, int len, CUdevice dev);
CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev);
CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev);
CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev);
CUresult cuDeviceCanAccessPeer(int *canAccessPeer, CUdevice dev, CUdevice peerDev);

/* Context Management */
CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev);
CUresult cuDevicePrimaryCtxRelease(CUdevice dev);
CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active);
CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev);
CUresult cuCtxDestroy_v2(CUcontext ctx);
CUresult cuCtxSetCurrent(CUcontext ctx);
CUresult cuCtxGetCurrent(CUcontext *pctx);
CUresult cuCtxPushCurrent_v2(CUcontext ctx);
CUresult cuCtxPopCurrent_v2(CUcontext *pctx);
CUresult cuCtxSynchronize(void);
CUresult cuCtxGetDevice(CUdevice *device);

/* Memory Management */
CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize);
CUresult cuMemFree_v2(CUdeviceptr dptr);
CUresult cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes);
CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount);
CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount,
			      CUstream hStream);
CUresult cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount);
CUresult cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount,
			      CUstream hStream);
CUresult cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount);
CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount,
			      CUstream hStream);
CUresult cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N);
CUresult cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream);
CUresult cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N);
CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream);
CUresult cuMemHostAlloc(void **pp, size_t bytesize, unsigned int Flags);
CUresult cuMemFreeHost(void *p);
CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr *pdptr, void *p, unsigned int Flags);

/* Module & Kernel Management */
CUresult cuModuleLoad(CUmodule *module, const char *fname);
CUresult cuModuleLoadData(CUmodule *module, const void *image);
CUresult cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions,
			    CUjit_option *options, void **optionValues);
CUresult cuModuleUnload(CUmodule hmod);
CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);
CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name);
CUresult cuFuncGetAttribute(int *pi, CUfunction_attribute attrib, CUfunction hfunc);
CUresult cuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute attrib, int value);
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *numBlocks, CUfunction func,
							      int blockSize,
							      size_t dynamicSMemSize,
							      unsigned int flags);
CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
			unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
			unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream,
			void **kernelParams, void **extra);
CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **kernelParams,
			  void **extra);
CUresult cuLaunchCooperativeKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
				   unsigned int gridDimZ, unsigned int blockDimX,
				   unsigned int blockDimY, unsigned int blockDimZ,
				   unsigned int sharedMemBytes, CUstream hStream,
				   void **kernelParams);

/* Stream Management */
CUresult cuStreamCreate(CUstream *phStream, unsigned int Flags);
CUresult cuStreamDestroy_v2(CUstream hStream);
CUresult cuStreamSynchronize(CUstream hStream);
CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags);
CUresult cuStreamBeginCapture_v2(CUstream hStream, CUstreamCaptureMode mode);
CUresult cuStreamEndCapture(CUstream hStream, CUgraph *phGraph);
CUresult cuStreamIsCapturing(CUstream hStream, CUstreamCaptureStatus *captureStatus);

/* Event Management */
CUresult cuEventCreate(CUevent *phEvent, unsigned int Flags);
CUresult cuEventDestroy_v2(CUevent hEvent);
CUresult cuEventRecord(CUevent hEvent, CUstream hStream);
CUresult cuEventSynchronize(CUevent hEvent);
CUresult cuEventQuery(CUevent hEvent);
CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd);

/* Graph Management */
CUresult cuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph, CUgraphNode *phErrorNode,
			    char *logBuffer, size_t bufferSize);
CUresult cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec, CUgraph hGraph,
				     unsigned long long flags);
CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream);
CUresult cuGraphExecUpdate(CUgraphExec hGraphExec, CUgraph hGraph, CUgraphNode *hErrorNode_out,
			   CUgraphExecUpdateResult *updateResult_out);
CUresult cuGraphDestroy(CUgraph hGraph);
CUresult cuGraphExecDestroy(CUgraphExec hGraphExec);

/* Error Handling */
CUresult cuGetErrorName(CUresult error, const char **pStr);
CUresult cuGetErrorString(CUresult error, const char **pStr);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_CUDA_DRIVER_H */
