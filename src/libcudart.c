/*
 * libcudart.c — macnv Phase 2 CUDA Runtime API shim layered strictly over libcuda.
 *
 * SPDX-License-Identifier: MIT
 *
 * Depends solely on include/macnv/cuda_driver.h (libcuda.dylib), never on
 * tinynv or macnv_wire directly.
 */
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "macnv/cuda_runtime.h"
#include "macnv/cuda_driver.h"
#include "cudart_fatbin.h"

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Internal constants and data structures                                    */
/* ------------------------------------------------------------------------- */

#define MACNV_RUNTIME_VER 12040
#define LAUNCH_STACK_MAX 32u
#define CLASSIC_PARAM_BUF_MAX 16384u
#define COPY2D_MAX_ROWS_PER_GRID 65535u
#define HASH_TOMBSTONE ((const void *)(uintptr_t)1)

struct fatbin_rec {
	const void *fat_cubin;
	CUmodule mod;
	bool load_attempted;
	char **cubin_names;
	char **canon_names;
	size_t num_cubin_names;
	struct fatbin_rec *next;
};

struct func_entry {
	const void *host_fun;
	struct fatbin_rec *fb;
	char *device_name;
	CUfunction cu_func;
	bool resolved;
};

struct var_entry {
	const void *host_var;
	struct fatbin_rec *fb;
	char *device_name;
	CUdeviceptr devptr;
	size_t size;
	bool resolved;
};

struct dev_alloc_rec {
	uintptr_t base;
	size_t size;
};

struct call_config_frame {
	dim3 grid;
	dim3 block;
	size_t shmem;
	cudaStream_t stream;
};

/* ------------------------------------------------------------------------- */
/* Global and thread-local state                                             */
/* ------------------------------------------------------------------------- */

static pthread_mutex_t g_rt_mu = PTHREAD_MUTEX_INITIALIZER;

static bool g_initialized = false;
static int g_dev_count = 0;
static int g_current_dev = 0;
static CUdevice g_dev = 0;
static CUcontext g_primary_ctx = NULL;
static bool g_primary_ctx_retained = false;

/* Cached device properties */
static char g_dev_name[256];
static size_t g_total_mem = 0;
static uint32_t g_cc_major = 0;
static uint32_t g_cc_minor = 0;
static int g_sm_count = 0;
static int g_warp_size = 32;
static int g_max_tpb = 1024;
static int g_max_smem_blk = 49152;
static int g_max_smem_sm = 65536;
static int g_max_smem_optin = 49152;

/* Registered fatbins */
static struct fatbin_rec *g_fatbins = NULL;

/* Open-addressing hash tables for hostFun and hostVar */
static struct func_entry *g_func_table = NULL;
static size_t g_func_cap = 0;
static size_t g_func_count = 0;

static struct var_entry *g_var_table = NULL;
static size_t g_var_cap = 0;
static size_t g_var_count = 0;

/* Active device allocations (for cudaMemcpyDefault pointer classification) */
static struct dev_alloc_rec *g_dev_allocs = NULL;
static size_t g_dev_alloc_len = 0;
static size_t g_dev_alloc_cap = 0;
static uintptr_t g_dev_addr_min = UINTPTR_MAX;
static uintptr_t g_dev_addr_max = 0;

/* Dynamic copy2d kernel */
static bool g_copy2d_tried = false;
static CUmodule g_copy2d_mod = NULL;
static CUfunction g_copy2d_fn = NULL;

/* Thread-local error and launch configuration state */
static _Thread_local cudaError_t g_last_error = cudaSuccess;

static _Thread_local struct call_config_frame g_call_stack[LAUNCH_STACK_MAX];
static _Thread_local size_t g_call_depth = 0;

static _Thread_local struct call_config_frame g_classic_cfg;
static _Thread_local uint8_t g_classic_params[CLASSIC_PARAM_BUF_MAX];
static _Thread_local size_t g_classic_params_len = 0;
static _Thread_local bool g_classic_configured = false;

/* ------------------------------------------------------------------------- */
/* Helpers                                                                   */
/* ------------------------------------------------------------------------- */

static cudaError_t cu_to_cuda(CUresult cr)
{
	switch (cr) {
	case CUDA_SUCCESS:
		return cudaSuccess;
	case CUDA_ERROR_INVALID_VALUE:
		return cudaErrorInvalidValue;
	case CUDA_ERROR_OUT_OF_MEMORY:
		return cudaErrorMemoryAllocation;
	case CUDA_ERROR_NOT_INITIALIZED:
	case CUDA_ERROR_DEINITIALIZED:
		return cudaErrorInitializationError;
	case CUDA_ERROR_NO_DEVICE:
		return cudaErrorNoDevice;
	case CUDA_ERROR_INVALID_DEVICE:
		return cudaErrorInvalidDevice;
	case CUDA_ERROR_INVALID_IMAGE:
		return cudaErrorInvalidImage;
	case CUDA_ERROR_INVALID_CONTEXT:
	case CUDA_ERROR_INVALID_HANDLE:
		return cudaErrorInvalidResourceHandle;
	case CUDA_ERROR_NOT_FOUND:
		return cudaErrorNotFound;
	case CUDA_ERROR_NOT_READY:
		return cudaErrorNotReady;
	case CUDA_ERROR_LAUNCH_FAILED:
		return cudaErrorLaunchFailure;
	case CUDA_ERROR_NOT_SUPPORTED:
		return cudaErrorNotSupported;
	default:
		return cudaErrorUnknown;
	}
}

static cudaError_t record_err(cudaError_t err)
{
	if (err != cudaSuccess)
		g_last_error = err;
	return err;
}

static bool is_default_stream(cudaStream_t s)
{
	return (uintptr_t)s <= 2u;
}

static CUstream to_cu_stream(cudaStream_t s)
{
	return is_default_stream(s) ? NULL : (CUstream)s;
}

static size_t hash_ptr(const void *p, size_t cap)
{
	uintptr_t x = (uintptr_t)p;
	x ^= x >> 17;
	x *= 0x9E3779B97F4A7C15ULL;
	x ^= x >> 29;
	return (size_t)x & (cap - 1u);
}

static int query_attr_fallback(CUdevice_attribute attr, CUdevice dev, int fallback)
{
	int v = 0;
	if (cuDeviceGetAttribute(&v, attr, dev) == CUDA_SUCCESS)
		return v;
	return fallback;
}

/* Caller holds g_rt_mu. */
static cudaError_t ensure_init_locked(void)
{
	if (g_initialized)
		return cudaSuccess;

	CUresult cr = cuInit(0u);
	if (cr != CUDA_SUCCESS)
		return cu_to_cuda(cr);

	int ndev = 0;
	cr = cuDeviceGetCount(&ndev);
	if (cr != CUDA_SUCCESS)
		return cu_to_cuda(cr);
	if (ndev <= 0)
		return cudaErrorNoDevice;

	CUdevice dev = 0;
	cr = cuDeviceGet(&dev, 0);
	if (cr != CUDA_SUCCESS)
		return cu_to_cuda(cr);

	CUcontext pctx = NULL;
	cr = cuDevicePrimaryCtxRetain(&pctx, dev);
	if (cr != CUDA_SUCCESS)
		return cu_to_cuda(cr);

	CUcontext cur = NULL;
	if (cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == NULL)
		(void)cuCtxSetCurrent(pctx);

	memset(g_dev_name, 0, sizeof(g_dev_name));
	(void)cuDeviceGetName(g_dev_name, (int)sizeof(g_dev_name), dev);
	size_t total_mem = 0;
	(void)cuDeviceTotalMem_v2(&total_mem, dev);

	int maj = query_attr_fallback(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev, 0);
	int min = query_attr_fallback(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev, 0);

	g_dev_count = ndev;
	g_current_dev = 0;
	g_dev = dev;
	g_primary_ctx = pctx;
	g_primary_ctx_retained = true;
	g_total_mem = total_mem;
	g_cc_major = maj > 0 ? (uint32_t)maj : 0u;
	g_cc_minor = min >= 0 ? (uint32_t)min : 0u;
	g_sm_count = query_attr_fallback(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev, 0);
	g_warp_size = query_attr_fallback(CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev, 32);
	g_max_tpb = query_attr_fallback(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev, 1024);
	g_max_smem_blk =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev, 49152);
	g_max_smem_sm = query_attr_fallback(
		CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev, 65536);
	g_max_smem_optin = query_attr_fallback(
		CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev, g_max_smem_blk);
	g_initialized = true;

	return cudaSuccess;
}

static cudaError_t ensure_init(void)
{
	pthread_mutex_lock(&g_rt_mu);
	cudaError_t err = ensure_init_locked();
	pthread_mutex_unlock(&g_rt_mu);
	return err;
}

/* ------------------------------------------------------------------------- */
/* Hash tables for registered functions and variables                        */
/* ------------------------------------------------------------------------- */

static struct func_entry *func_lookup_locked(const void *host_fun)
{
	if (!host_fun || host_fun == HASH_TOMBSTONE || g_func_cap == 0u)
		return NULL;
	for (size_t i = hash_ptr(host_fun, g_func_cap);; i = (i + 1u) & (g_func_cap - 1u)) {
		const void *k = g_func_table[i].host_fun;
		if (k == NULL)
			return NULL;
		if (k == host_fun)
			return &g_func_table[i];
	}
}

static int func_rehash_locked(size_t new_cap)
{
	struct func_entry *nt = (struct func_entry *)calloc(new_cap, sizeof(*nt));
	if (!nt)
		return -ENOMEM;

	size_t live = 0u;
	for (size_t i = 0; i < g_func_cap; ++i) {
		const void *k = g_func_table[i].host_fun;
		if (!k || k == HASH_TOMBSTONE)
			continue;
		size_t j = hash_ptr(k, new_cap);
		while (nt[j].host_fun != NULL)
			j = (j + 1u) & (new_cap - 1u);
		nt[j] = g_func_table[i];
		live++;
	}

	free(g_func_table);
	g_func_table = nt;
	g_func_cap = new_cap;
	g_func_count = live;
	return 0;
}

static int func_insert_locked(const void *host_fun, struct fatbin_rec *fb, const char *device_name)
{
	if (!host_fun || host_fun == HASH_TOMBSTONE || !device_name)
		return -EINVAL;

	if ((g_func_count + 1u) * 2u > g_func_cap) {
		size_t ncap = g_func_cap ? g_func_cap * 2u : 1024u;
		if (func_rehash_locked(ncap) != 0)
			return -ENOMEM;
	}

	size_t first_tomb = SIZE_MAX;
	size_t i = hash_ptr(host_fun, g_func_cap);
	for (;;) {
		const void *k = g_func_table[i].host_fun;
		if (k == NULL) {
			size_t dst = (first_tomb != SIZE_MAX) ? first_tomb : i;
			char *dup = strdup(device_name);
			if (!dup)
				return -ENOMEM;
			g_func_table[dst].host_fun = host_fun;
			g_func_table[dst].fb = fb;
			g_func_table[dst].device_name = dup;
			g_func_table[dst].cu_func = NULL;
			g_func_table[dst].resolved = false;
			if (first_tomb == SIZE_MAX)
				g_func_count++;
			return 0;
		}
		if (k == HASH_TOMBSTONE && first_tomb == SIZE_MAX)
			first_tomb = i;
		else if (k == host_fun) {
			char *dup = strdup(device_name);
			if (!dup)
				return -ENOMEM;
			free(g_func_table[i].device_name);
			g_func_table[i].fb = fb;
			g_func_table[i].device_name = dup;
			g_func_table[i].cu_func = NULL;
			g_func_table[i].resolved = false;
			return 0;
		}
		i = (i + 1u) & (g_func_cap - 1u);
	}
}

static struct var_entry *var_lookup_locked(const void *host_var)
{
	if (!host_var || host_var == HASH_TOMBSTONE || g_var_cap == 0u)
		return NULL;
	for (size_t i = hash_ptr(host_var, g_var_cap);; i = (i + 1u) & (g_var_cap - 1u)) {
		const void *k = g_var_table[i].host_var;
		if (k == NULL)
			return NULL;
		if (k == host_var)
			return &g_var_table[i];
	}
}

static int var_rehash_locked(size_t new_cap)
{
	struct var_entry *nt = (struct var_entry *)calloc(new_cap, sizeof(*nt));
	if (!nt)
		return -ENOMEM;

	size_t live = 0u;
	for (size_t i = 0; i < g_var_cap; ++i) {
		const void *k = g_var_table[i].host_var;
		if (!k || k == HASH_TOMBSTONE)
			continue;
		size_t j = hash_ptr(k, new_cap);
		while (nt[j].host_var != NULL)
			j = (j + 1u) & (new_cap - 1u);
		nt[j] = g_var_table[i];
		live++;
	}

	free(g_var_table);
	g_var_table = nt;
	g_var_cap = new_cap;
	g_var_count = live;
	return 0;
}

static int var_insert_locked(const void *host_var, struct fatbin_rec *fb, const char *device_name)
{
	if (!host_var || host_var == HASH_TOMBSTONE || !device_name)
		return -EINVAL;

	if ((g_var_count + 1u) * 2u > g_var_cap) {
		size_t ncap = g_var_cap ? g_var_cap * 2u : 256u;
		if (var_rehash_locked(ncap) != 0)
			return -ENOMEM;
	}

	size_t first_tomb = SIZE_MAX;
	size_t i = hash_ptr(host_var, g_var_cap);
	for (;;) {
		const void *k = g_var_table[i].host_var;
		if (k == NULL) {
			size_t dst = (first_tomb != SIZE_MAX) ? first_tomb : i;
			char *dup = strdup(device_name);
			if (!dup)
				return -ENOMEM;
			g_var_table[dst].host_var = host_var;
			g_var_table[dst].fb = fb;
			g_var_table[dst].device_name = dup;
			g_var_table[dst].devptr = 0u;
			g_var_table[dst].size = 0u;
			g_var_table[dst].resolved = false;
			if (first_tomb == SIZE_MAX)
				g_var_count++;
			return 0;
		}
		if (k == HASH_TOMBSTONE && first_tomb == SIZE_MAX)
			first_tomb = i;
		else if (k == host_var) {
			char *dup = strdup(device_name);
			if (!dup)
				return -ENOMEM;
			free(g_var_table[i].device_name);
			g_var_table[i].fb = fb;
			g_var_table[i].device_name = dup;
			g_var_table[i].devptr = 0u;
			g_var_table[i].size = 0u;
			g_var_table[i].resolved = false;
			return 0;
		}
		i = (i + 1u) & (g_var_cap - 1u);
	}
}

/* ------------------------------------------------------------------------- */
/* Active device pointer tracking                                            */
/* ------------------------------------------------------------------------- */

static void dev_alloc_track_locked(uintptr_t base, size_t size)
{
	if (base == 0u || size == 0u)
		return;
	if (g_dev_alloc_len == g_dev_alloc_cap) {
		size_t ncap = g_dev_alloc_cap ? g_dev_alloc_cap * 2u : 64u;
		struct dev_alloc_rec *na =
			(struct dev_alloc_rec *)realloc(g_dev_allocs, ncap * sizeof(*na));
		if (!na)
			return;
		g_dev_allocs = na;
		g_dev_alloc_cap = ncap;
	}
	g_dev_allocs[g_dev_alloc_len].base = base;
	g_dev_allocs[g_dev_alloc_len].size = size;
	g_dev_alloc_len++;
	if (base < g_dev_addr_min)
		g_dev_addr_min = base;
	uintptr_t end_addr = (size <= UINTPTR_MAX - base) ? (base + size) : UINTPTR_MAX;
	if (end_addr > g_dev_addr_max)
		g_dev_addr_max = end_addr;
}

static void dev_alloc_untrack_locked(uintptr_t base)
{
	for (size_t i = 0; i < g_dev_alloc_len; ++i) {
		if (g_dev_allocs[i].base == base) {
			g_dev_allocs[i] = g_dev_allocs[--g_dev_alloc_len];
			return;
		}
	}
}

static bool is_device_ptr(const void *p)
{
	if (!p)
		return false;
	uintptr_t addr = (uintptr_t)p;

	pthread_mutex_lock(&g_rt_mu);
	bool found = false;
	if (g_dev_alloc_len > 0u && addr >= g_dev_addr_min && addr < g_dev_addr_max) {
		for (size_t i = 0; i < g_dev_alloc_len; ++i) {
			uintptr_t base = g_dev_allocs[i].base;
			size_t sz = g_dev_allocs[i].size;
			if (addr >= base && (size_t)(addr - base) < sz) {
				found = true;
				break;
			}
		}
	}
	if (!found && g_var_cap > 0u) {
		for (size_t i = 0; i < g_var_cap; ++i) {
			if (!g_var_table[i].host_var || g_var_table[i].host_var == HASH_TOMBSTONE)
				continue;
			if (g_var_table[i].resolved && g_var_table[i].devptr != 0u) {
				uintptr_t base = (uintptr_t)g_var_table[i].devptr;
				size_t sz = g_var_table[i].size;
				if (addr >= base && (size_t)(addr - base) < sz) {
					found = true;
					break;
				}
			}
		}
	}
	pthread_mutex_unlock(&g_rt_mu);
	return found;
}

static cudaMemcpyKind resolve_memcpy_kind(const void *dst, const void *src, cudaMemcpyKind kind)
{
	if (kind != cudaMemcpyDefault)
		return kind;
	bool d_dev = is_device_ptr(dst);
	bool s_dev = is_device_ptr(src);
	if (!s_dev && d_dev)
		return cudaMemcpyHostToDevice;
	if (s_dev && !d_dev)
		return cudaMemcpyDeviceToHost;
	if (s_dev && d_dev)
		return cudaMemcpyDeviceToDevice;
	return cudaMemcpyHostToHost;
}

/* ------------------------------------------------------------------------- */
/* Lazy fatbin loading and kernel/variable resolution                        */
/* ------------------------------------------------------------------------- */

/* Caller holds g_rt_mu. */
static void fatbin_unload_locked(struct fatbin_rec *fb)
{
	if (!fb)
		return;
	if (fb->mod) {
		(void)cuModuleUnload(fb->mod);
		fb->mod = NULL;
	}
	macnv_cubin_free_kernel_list(fb->cubin_names, fb->num_cubin_names);
	macnv_cubin_free_kernel_list(fb->canon_names, fb->num_cubin_names);
	fb->cubin_names = NULL;
	fb->canon_names = NULL;
	fb->num_cubin_names = 0u;
	fb->load_attempted = false;
}

/* Caller holds g_rt_mu. */
static void ensure_fatbin_loaded_locked(struct fatbin_rec *fb)
{
	if (!fb || fb->load_attempted || !fb->fat_cubin)
		return;
	fb->load_attempted = true;

	uint32_t target_sm = g_cc_major * 10u + g_cc_minor;
	const void *cubin = NULL;
	size_t cubin_len = 0u;
	if (macnv_fatbin_extract_cubin(fb->fat_cubin, target_sm, &cubin, &cubin_len) != 0)
		return;

	if (cuModuleLoadData(&fb->mod, cubin) != CUDA_SUCCESS) {
		fb->mod = NULL;
		return;
	}

	if (macnv_cubin_list_kernels(cubin, cubin_len, &fb->cubin_names, &fb->num_cubin_names) ==
	            0 &&
	    fb->num_cubin_names > 0u) {
		fb->canon_names = (char **)calloc(fb->num_cubin_names, sizeof(char *));
		if (fb->canon_names) {
			for (size_t i = 0; i < fb->num_cubin_names; ++i) {
				fb->canon_names[i] =
					macnv_canonicalize_kernel_name(fb->cubin_names[i]);
			}
		}
	}
}

/* Caller holds g_rt_mu. */
static const char *match_kernel_in_fatbin_locked(const struct fatbin_rec *fb, const char *req)
{
	if (!fb || !req || fb->num_cubin_names == 0u || !fb->cubin_names)
		return NULL;

	for (size_t i = 0; i < fb->num_cubin_names; ++i) {
		if (fb->cubin_names[i] && strcmp(req, fb->cubin_names[i]) == 0)
			return fb->cubin_names[i];
	}

	size_t rlen = strlen(req);
	if (strncmp(req, "_ZL", 3u) == 0) {
		char *alt = (char *)malloc(rlen);
		if (alt) {
			alt[0] = '_';
			alt[1] = 'Z';
			memcpy(alt + 2, req + 3, rlen - 3u + 1u);
			for (size_t i = 0; i < fb->num_cubin_names; ++i) {
				if (fb->cubin_names[i] && strcmp(alt, fb->cubin_names[i]) == 0) {
					free(alt);
					return fb->cubin_names[i];
				}
			}
			free(alt);
		}
	} else if (strncmp(req, "_Z", 2u) == 0) {
		char *alt = (char *)malloc(rlen + 2u);
		if (alt) {
			alt[0] = '_';
			alt[1] = 'Z';
			alt[2] = 'L';
			memcpy(alt + 3, req + 2, rlen - 2u + 1u);
			for (size_t i = 0; i < fb->num_cubin_names; ++i) {
				if (fb->cubin_names[i] && strcmp(alt, fb->cubin_names[i]) == 0) {
					free(alt);
					return fb->cubin_names[i];
				}
			}
			free(alt);
		}
	}

	if (!fb->canon_names)
		return macnv_match_kernel_name(req, fb->cubin_names, fb->num_cubin_names);

	char *req_canon = macnv_canonicalize_kernel_name(req);
	if (!req_canon)
		return NULL;

	const char *matched = NULL;
	for (size_t i = 0; i < fb->num_cubin_names; ++i) {
		if (fb->canon_names[i] && strcmp(req_canon, fb->canon_names[i]) == 0) {
			matched = fb->cubin_names[i];
			break;
		}
	}
	free(req_canon);
	return matched;
}

static cudaError_t resolve_function(const void *host_fun, CUfunction *out_fn, const char **out_name)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return err;

	pthread_mutex_lock(&g_rt_mu);
	struct func_entry *ent = func_lookup_locked(host_fun);
	if (!ent || !ent->fb) {
		pthread_mutex_unlock(&g_rt_mu);
		return cudaErrorInvalidDeviceFunction;
	}

	if (ent->resolved) {
		CUfunction fn = ent->cu_func;
		if (out_name)
			*out_name = ent->device_name;
		pthread_mutex_unlock(&g_rt_mu);
		if (!fn)
			return cudaErrorInvalidDeviceFunction;
		*out_fn = fn;
		return cudaSuccess;
	}

	ensure_fatbin_loaded_locked(ent->fb);
	CUfunction fn = NULL;
	if (ent->fb->mod != NULL) {
		if (cuModuleGetFunction(&fn, ent->fb->mod, ent->device_name) != CUDA_SUCCESS) {
			fn = NULL;
			if (strncmp(ent->device_name, "_ZL", 3u) == 0) {
				size_t nlen = strlen(ent->device_name);
				char *alt = (char *)malloc(nlen);
				if (alt) {
					alt[0] = '_';
					alt[1] = 'Z';
					memcpy(alt + 2, ent->device_name + 3, nlen - 3u + 1u);
					if (cuModuleGetFunction(&fn, ent->fb->mod, alt) !=
					    CUDA_SUCCESS)
						fn = NULL;
					free(alt);
				}
			}
			if (!fn) {
				const char *matched =
					match_kernel_in_fatbin_locked(ent->fb, ent->device_name);
				if (matched) {
					if (cuModuleGetFunction(&fn, ent->fb->mod, matched) !=
					    CUDA_SUCCESS)
						fn = NULL;
				}
			}
		}
	}

	ent->cu_func = fn;
	ent->resolved = true;
	if (out_name)
		*out_name = ent->device_name;
	pthread_mutex_unlock(&g_rt_mu);

	if (!fn)
		return cudaErrorInvalidDeviceFunction;
	*out_fn = fn;
	return cudaSuccess;
}

static cudaError_t resolve_variable(const void *host_var, CUdeviceptr *out_dptr, size_t *out_size)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return err;

	pthread_mutex_lock(&g_rt_mu);
	struct var_entry *ent = var_lookup_locked(host_var);
	if (!ent || !ent->fb) {
		pthread_mutex_unlock(&g_rt_mu);
		return cudaErrorInvalidValue;
	}

	if (!ent->resolved) {
		ensure_fatbin_loaded_locked(ent->fb);
		if (ent->fb->mod != NULL) {
			CUdeviceptr dptr = 0u;
			size_t sz = 0u;
			if (cuModuleGetGlobal_v2(&dptr, &sz, ent->fb->mod, ent->device_name) ==
			    CUDA_SUCCESS) {
				ent->devptr = dptr;
				ent->size = sz;
			}
		}
		ent->resolved = true;
	}

	CUdeviceptr dp = ent->devptr;
	size_t sz = ent->size;
	pthread_mutex_unlock(&g_rt_mu);

	if (dp == 0u)
		return cudaErrorNotFound;
	*out_dptr = dp;
	*out_size = sz;
	return cudaSuccess;
}

/* ------------------------------------------------------------------------- */
/* Dynamic copy2d kernel loading                                             */
/* ------------------------------------------------------------------------- */

static bool try_kernel_candidate(const char *dir, const char *suffix, const char *filename,
                                 CUmodule *mod_out, CUfunction *fn_out)
{
	if (!dir || dir[0] == '\0')
		return false;

	char path[1024];
	int n;
	if (suffix && suffix[0] != '\0')
		n = snprintf(path, sizeof(path), "%s/%s/%s", dir, suffix, filename);
	else
		n = snprintf(path, sizeof(path), "%s/%s", dir, filename);

	if (n <= 0 || (size_t)n >= sizeof(path))
		return false;
	if (access(path, R_OK) != 0)
		return false;

	CUmodule mod = NULL;
	if (cuModuleLoad(&mod, path) != CUDA_SUCCESS || !mod)
		return false;

	CUfunction fn = NULL;
	if (cuModuleGetFunction(&fn, mod, "tinycudart_copy2d") != CUDA_SUCCESS || !fn) {
		(void)cuModuleUnload(mod);
		return false;
	}

	*mod_out = mod;
	*fn_out = fn;
	return true;
}

/* Caller holds g_rt_mu. */
static CUfunction get_copy2d_kernel_locked(void)
{
	if (g_copy2d_tried)
		return g_copy2d_fn;
	g_copy2d_tried = true;

	char filename[64];
	snprintf(filename, sizeof(filename), "copy2d.sm_%u%u.cubin", g_cc_major, g_cc_minor);

	/* 1. MACNV_KERNEL_DIR */
	const char *env_kdir = getenv("MACNV_KERNEL_DIR");
	if (try_kernel_candidate(env_kdir, NULL, filename, &g_copy2d_mod, &g_copy2d_fn))
		return g_copy2d_fn;

	/* 2. <dylib-dir>/../share/macnv/kernels via dladdr */
	Dl_info dl_info;
	memset(&dl_info, 0, sizeof(dl_info));
	if (dladdr((const void *)&get_copy2d_kernel_locked, &dl_info) != 0 && dl_info.dli_fname) {
		char dylib_dir[1024];
		snprintf(dylib_dir, sizeof(dylib_dir), "%s", dl_info.dli_fname);
		char *slash = strrchr(dylib_dir, '/');
		if (slash) {
			if (slash == dylib_dir)
				dylib_dir[1] = '\0';
			else
				*slash = '\0';
			if (try_kernel_candidate(dylib_dir, "../share/macnv/kernels", filename,
			                         &g_copy2d_mod, &g_copy2d_fn))
				return g_copy2d_fn;
		}
	}

	/* 3. MACNV_HOME/share/macnv/kernels */
	const char *env_home = getenv("MACNV_HOME");
	if (try_kernel_candidate(env_home, "share/macnv/kernels", filename, &g_copy2d_mod,
	                         &g_copy2d_fn))
		return g_copy2d_fn;

	/* 4. $HOME/.local/macnv/share/macnv/kernels */
	const char *user_home = getenv("HOME");
	if (try_kernel_candidate(user_home, ".local/macnv/share/macnv/kernels", filename,
	                         &g_copy2d_mod, &g_copy2d_fn))
		return g_copy2d_fn;

	return NULL;
}

static CUresult launch_copy2d_kernel(CUstream stream, CUdeviceptr dst, size_t dpitch,
                                     CUdeviceptr src, size_t spitch, size_t width, size_t height)
{
	pthread_mutex_lock(&g_rt_mu);
	CUfunction fn = get_copy2d_kernel_locked();
	pthread_mutex_unlock(&g_rt_mu);
	if (!fn)
		return CUDA_ERROR_NOT_FOUND;

	uint64_t align_mask = (uint64_t)dst | (uint64_t)src | (uint64_t)dpitch | (uint64_t)spitch |
	                      (uint64_t)width;
	int32_t vec = ((align_mask & 15u) == 0u)  ? 16
	              : ((align_mask & 7u) == 0u) ? 8
	              : ((align_mask & 3u) == 0u) ? 4
	                                          : 1;

	uint64_t units = (uint64_t)width / (uint64_t)(uint32_t)vec;
	unsigned int gx = (unsigned int)((units + 255u) / 256u);
	if (gx > 4096u)
		gx = 4096u;
	if (gx == 0u)
		gx = 1u;

	uint8_t prm[52];
	size_t prm_sz = sizeof(prm);
	void *extra[] = {
		CU_LAUNCH_PARAM_BUFFER_POINTER,
		prm,
		CU_LAUNCH_PARAM_BUFFER_SIZE,
		&prm_sz,
		CU_LAUNCH_PARAM_END,
	};

	for (size_t r0 = 0; r0 < height; r0 += COPY2D_MAX_ROWS_PER_GRID) {
		size_t rows = height - r0;
		if (rows > COPY2D_MAX_ROWS_PER_GRID)
			rows = COPY2D_MAX_ROWS_PER_GRID;

		uint64_t p_src = (uint64_t)src + (uint64_t)r0 * (uint64_t)spitch;
		uint64_t p_dst = (uint64_t)dst + (uint64_t)r0 * (uint64_t)dpitch;
		int64_t p_spitch = (int64_t)spitch;
		int64_t p_dpitch = (int64_t)dpitch;
		int64_t p_width = (int64_t)width;
		int64_t p_height = (int64_t)rows;
		int32_t p_vec = vec;

		memcpy(prm + 0, &p_src, 8u);
		memcpy(prm + 8, &p_dst, 8u);
		memcpy(prm + 16, &p_spitch, 8u);
		memcpy(prm + 24, &p_dpitch, 8u);
		memcpy(prm + 32, &p_width, 8u);
		memcpy(prm + 40, &p_height, 8u);
		memcpy(prm + 48, &p_vec, 4u);

		CUresult cr = cuLaunchKernel(fn, gx, (unsigned int)rows, 1u, 256u, 1u, 1u, 0u,
		                             stream, NULL, extra);
		if (cr != CUDA_SUCCESS)
			return cr;
	}

	return CUDA_SUCCESS;
}

/* ------------------------------------------------------------------------- */
/* Compiler internal registration and call configuration ABI                 */
/* ------------------------------------------------------------------------- */

void **__cudaRegisterFatBinary(void *fatCubin)
{
	struct fatbin_rec *fb = (struct fatbin_rec *)calloc(1, sizeof(*fb));
	if (!fb)
		return NULL;
	fb->fat_cubin = fatCubin;

	pthread_mutex_lock(&g_rt_mu);
	fb->next = g_fatbins;
	g_fatbins = fb;
	pthread_mutex_unlock(&g_rt_mu);

	return (void **)fb;
}

void __cudaRegisterFatBinaryEnd(void **fatCubinHandle)
{
	(void)fatCubinHandle;
}

void __cudaUnregisterFatBinary(void **fatCubinHandle)
{
	struct fatbin_rec *fb = (struct fatbin_rec *)fatCubinHandle;
	if (!fb)
		return;

	pthread_mutex_lock(&g_rt_mu);
	struct fatbin_rec **pp = &g_fatbins;
	while (*pp) {
		if (*pp == fb) {
			*pp = fb->next;
			break;
		}
		pp = &(*pp)->next;
	}

	for (size_t i = 0; i < g_func_cap; ++i) {
		if (g_func_table[i].host_fun && g_func_table[i].host_fun != HASH_TOMBSTONE &&
		    g_func_table[i].fb == fb) {
			free(g_func_table[i].device_name);
			g_func_table[i].host_fun = HASH_TOMBSTONE;
			g_func_table[i].fb = NULL;
			g_func_table[i].device_name = NULL;
			g_func_table[i].cu_func = NULL;
			g_func_table[i].resolved = false;
		}
	}

	for (size_t i = 0; i < g_var_cap; ++i) {
		if (g_var_table[i].host_var && g_var_table[i].host_var != HASH_TOMBSTONE &&
		    g_var_table[i].fb == fb) {
			free(g_var_table[i].device_name);
			g_var_table[i].host_var = HASH_TOMBSTONE;
			g_var_table[i].fb = NULL;
			g_var_table[i].device_name = NULL;
			g_var_table[i].devptr = 0u;
			g_var_table[i].size = 0u;
			g_var_table[i].resolved = false;
		}
	}

	fatbin_unload_locked(fb);
	pthread_mutex_unlock(&g_rt_mu);
	free(fb);
}

void __cudaRegisterFunction(void **fatCubinHandle, const char *hostFun, char *deviceFun,
                            const char *deviceName, int thread_limit, void *tid, void *bid,
                            void *bDim, void *gDim, int *wSize)
{
	(void)thread_limit;
	(void)tid;
	(void)bid;
	(void)bDim;
	(void)gDim;
	(void)wSize;

	struct fatbin_rec *fb = (struct fatbin_rec *)fatCubinHandle;
	const char *name = deviceName ? deviceName : deviceFun;
	if (!fb || !hostFun || !name || !name[0])
		return;

	pthread_mutex_lock(&g_rt_mu);
	(void)func_insert_locked(hostFun, fb, name);
	pthread_mutex_unlock(&g_rt_mu);
}

void __cudaRegisterVar(void **fatCubinHandle, char *hostVar, char *deviceAddress,
                       const char *deviceName, int ext, size_t size, int constant, int global)
{
	(void)ext;
	(void)size;
	(void)constant;
	(void)global;

	struct fatbin_rec *fb = (struct fatbin_rec *)fatCubinHandle;
	const char *name = deviceName ? deviceName : deviceAddress;
	if (!fb || !hostVar || !name || !name[0])
		return;

	pthread_mutex_lock(&g_rt_mu);
	(void)var_insert_locked(hostVar, fb, name);
	pthread_mutex_unlock(&g_rt_mu);
}

unsigned int __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem,
                                         cudaStream_t stream)
{
	if (g_call_depth >= LAUNCH_STACK_MAX)
		return 1u;
	g_call_stack[g_call_depth].grid = gridDim;
	g_call_stack[g_call_depth].block = blockDim;
	g_call_stack[g_call_depth].shmem = sharedMem;
	g_call_stack[g_call_depth].stream = stream;
	g_call_depth++;
	return 0u;
}

cudaError_t __cudaPopCallConfiguration(dim3 *gridDim, dim3 *blockDim, size_t *sharedMem,
                                       cudaStream_t *stream)
{
	if (g_call_depth == 0u)
		return record_err(cudaErrorInvalidConfiguration);
	g_call_depth--;
	if (gridDim)
		*gridDim = g_call_stack[g_call_depth].grid;
	if (blockDim)
		*blockDim = g_call_stack[g_call_depth].block;
	if (sharedMem)
		*sharedMem = g_call_stack[g_call_depth].shmem;
	if (stream)
		*stream = g_call_stack[g_call_depth].stream;
	return cudaSuccess;
}

/* ------------------------------------------------------------------------- */
/* Error Handling                                                            */
/* ------------------------------------------------------------------------- */

cudaError_t cudaGetLastError(void)
{
	cudaError_t err = g_last_error;
	g_last_error = cudaSuccess;
	return err;
}

cudaError_t cudaPeekAtLastError(void)
{
	return g_last_error;
}

const char *cudaGetErrorName(cudaError_t error)
{
	switch (error) {
	case cudaSuccess:
		return "cudaSuccess";
	case cudaErrorInvalidValue:
		return "cudaErrorInvalidValue";
	case cudaErrorMemoryAllocation:
		return "cudaErrorMemoryAllocation";
	case cudaErrorInitializationError:
		return "cudaErrorInitializationError";
	case cudaErrorInvalidConfiguration:
		return "cudaErrorInvalidConfiguration";
	case cudaErrorInvalidPitchValue:
		return "cudaErrorInvalidPitchValue";
	case cudaErrorInvalidMemcpyDirection:
		return "cudaErrorInvalidMemcpyDirection";
	case cudaErrorInvalidDeviceFunction:
		return "cudaErrorInvalidDeviceFunction";
	case cudaErrorNoDevice:
		return "cudaErrorNoDevice";
	case cudaErrorInvalidDevice:
		return "cudaErrorInvalidDevice";
	case cudaErrorInvalidImage:
		return "cudaErrorInvalidImage";
	case cudaErrorInvalidResourceHandle:
		return "cudaErrorInvalidResourceHandle";
	case cudaErrorNotFound:
		return "cudaErrorNotFound";
	case cudaErrorNotReady:
		return "cudaErrorNotReady";
	case cudaErrorLaunchFailure:
		return "cudaErrorLaunchFailure";
	case cudaErrorNotSupported:
		return "cudaErrorNotSupported";
	case cudaErrorStreamCaptureUnsupported:
		return "cudaErrorStreamCaptureUnsupported";
	case cudaErrorStreamCaptureInvalidated:
		return "cudaErrorStreamCaptureInvalidated";
	case cudaErrorUnknown:
	default:
		return "cudaErrorUnknown";
	}
}

const char *cudaGetErrorString(cudaError_t error)
{
	switch (error) {
	case cudaSuccess:
		return "no error";
	case cudaErrorInvalidValue:
		return "invalid argument";
	case cudaErrorMemoryAllocation:
		return "out of memory";
	case cudaErrorInitializationError:
		return "initialization error";
	case cudaErrorInvalidConfiguration:
		return "invalid configuration argument";
	case cudaErrorInvalidPitchValue:
		return "invalid pitch value";
	case cudaErrorInvalidMemcpyDirection:
		return "invalid copy direction for memcpy";
	case cudaErrorInvalidDeviceFunction:
		return "invalid device function";
	case cudaErrorNoDevice:
		return "no CUDA-capable device is detected";
	case cudaErrorInvalidDevice:
		return "invalid device ordinal";
	case cudaErrorInvalidImage:
		return "device kernel image is invalid";
	case cudaErrorInvalidResourceHandle:
		return "invalid resource handle";
	case cudaErrorNotFound:
		return "named symbol not found";
	case cudaErrorNotReady:
		return "device not ready";
	case cudaErrorLaunchFailure:
		return "unspecified launch failure";
	case cudaErrorNotSupported:
		return "operation not supported";
	case cudaErrorStreamCaptureUnsupported:
		return "operation not permitted when stream is capturing";
	case cudaErrorStreamCaptureInvalidated:
		return "operation failed due to a previous error during capture";
	case cudaErrorUnknown:
	default:
		return "unknown error";
	}
}

/* ------------------------------------------------------------------------- */
/* Device Management                                                         */
/* ------------------------------------------------------------------------- */

cudaError_t cudaGetDeviceCount(int *count)
{
	if (!count)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess) {
		*count = 0;
		return record_err(err);
	}
	pthread_mutex_lock(&g_rt_mu);
	*count = g_dev_count;
	pthread_mutex_unlock(&g_rt_mu);
	return cudaSuccess;
}

cudaError_t cudaGetDevice(int *device)
{
	if (!device)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	pthread_mutex_lock(&g_rt_mu);
	*device = g_current_dev;
	pthread_mutex_unlock(&g_rt_mu);
	return cudaSuccess;
}

cudaError_t cudaSetDevice(int device)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	pthread_mutex_lock(&g_rt_mu);
	int ndev = g_dev_count;
	CUcontext pctx = g_primary_ctx;
	pthread_mutex_unlock(&g_rt_mu);

	if (device < 0 || device >= ndev)
		return record_err(cudaErrorInvalidDevice);

	pthread_mutex_lock(&g_rt_mu);
	g_current_dev = device;
	pthread_mutex_unlock(&g_rt_mu);
	if (pctx)
		(void)cuCtxSetCurrent(pctx);
	return cudaSuccess;
}

cudaError_t cudaSetDeviceFlags(unsigned int flags)
{
	(void)flags;
	cudaError_t err = ensure_init();
	return record_err(err);
}

cudaError_t cudaDeviceReset(void)
{
	pthread_mutex_lock(&g_rt_mu);
	for (struct fatbin_rec *fb = g_fatbins; fb != NULL; fb = fb->next)
		fatbin_unload_locked(fb);

	for (size_t i = 0; i < g_func_cap; ++i) {
		if (g_func_table[i].host_fun && g_func_table[i].host_fun != HASH_TOMBSTONE) {
			g_func_table[i].cu_func = NULL;
			g_func_table[i].resolved = false;
		}
	}
	for (size_t i = 0; i < g_var_cap; ++i) {
		if (g_var_table[i].host_var && g_var_table[i].host_var != HASH_TOMBSTONE) {
			g_var_table[i].devptr = 0u;
			g_var_table[i].size = 0u;
			g_var_table[i].resolved = false;
		}
	}

	if (g_copy2d_mod) {
		(void)cuModuleUnload(g_copy2d_mod);
		g_copy2d_mod = NULL;
	}
	g_copy2d_fn = NULL;
	g_copy2d_tried = false;

	g_dev_alloc_len = 0u;
	g_dev_addr_min = UINTPTR_MAX;
	g_dev_addr_max = 0u;

	bool was_retained = g_primary_ctx_retained;
	CUdevice dev = g_dev;
	g_primary_ctx_retained = false;
	g_primary_ctx = NULL;
	g_initialized = false;
	g_current_dev = 0;
	pthread_mutex_unlock(&g_rt_mu);

	if (was_retained) {
		(void)cuCtxSynchronize();
		(void)cuDevicePrimaryCtxRelease(dev);
	}
	return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize(void)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuCtxSynchronize()));
}

cudaError_t cudaDeviceGetAttribute(int *value, cudaDeviceAttr attr, int device)
{
	if (!value)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	pthread_mutex_lock(&g_rt_mu);
	int ndev = g_dev_count;
	CUdevice dev = g_dev;
	pthread_mutex_unlock(&g_rt_mu);

	if (device < 0 || device >= ndev)
		return record_err(cudaErrorInvalidDevice);

	int v = 0;
	CUresult cr = cuDeviceGetAttribute(&v, (CUdevice_attribute)attr, dev);
	if (cr == CUDA_SUCCESS) {
		*value = v;
		return cudaSuccess;
	}

	switch (attr) {
	case cudaDevAttrMaxPitch:
		*value = 2147483647;
		return cudaSuccess;
	case cudaDevAttrClockRate:
		*value = 1700000;
		return cudaSuccess;
	case cudaDevAttrTextureAlignment:
		*value = 512;
		return cudaSuccess;
	case cudaDevAttrGpuOverlap:
	case cudaDevAttrStreamPrioritiesSupported:
	case cudaDevAttrGlobalL1CacheSupported:
	case cudaDevAttrLocalL1CacheSupported:
	case cudaDevAttrComputePreemptionSupported:
	case cudaDevAttrCanUseHostPointerForRegisteredMem:
		*value = 1;
		return cudaSuccess;
	case cudaDevAttrKernelExecTimeout:
	case cudaDevAttrEccEnabled:
	case cudaDevAttrTccDriver:
	case cudaDevAttrIsMultiGpuBoard:
	case cudaDevAttrMultiGpuBoardGroupID:
	case cudaDevAttrHostNativeAtomicSupported:
	case cudaDevAttrPageableMemoryAccess:
	case cudaDevAttrConcurrentManagedAccess:
	case cudaDevAttrMemoryPoolsSupported:
	case cudaDevAttrGPUDirectRDMASupported:
		*value = 0;
		return cudaSuccess;
	case cudaDevAttrMemoryClockRate:
		*value = 9751000;
		return cudaSuccess;
	case cudaDevAttrGlobalMemoryBusWidth:
		*value = 384;
		return cudaSuccess;
	case cudaDevAttrL2CacheSize:
		*value = 6291456;
		return cudaSuccess;
	case cudaDevAttrMaxRegistersPerMultiprocessor:
		*value = 65536;
		return cudaSuccess;
	case cudaDevAttrSingleToDoublePrecisionPerfRatio:
		*value = 64;
		return cudaSuccess;
	case cudaDevAttrMaxBlocksPerMultiprocessor:
		*value = 32;
		return cudaSuccess;
	case cudaDevAttrReservedSharedMemoryPerBlock:
		*value = 1024;
		return cudaSuccess;
	default:
		return record_err(cudaErrorInvalidValue);
	}
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp *prop, int device)
{
	if (!prop)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	pthread_mutex_lock(&g_rt_mu);
	int ndev = g_dev_count;
	CUdevice dev = g_dev;
	size_t total_mem = g_total_mem;
	int cc_maj = (int)g_cc_major;
	int cc_min = (int)g_cc_minor;
	int sm_count = g_sm_count;
	int warp_size = g_warp_size;
	int max_tpb = g_max_tpb;
	int max_smem_blk = g_max_smem_blk;
	int max_smem_sm = g_max_smem_sm;
	int max_smem_optin = g_max_smem_optin;
	char name_copy[256];
	memcpy(name_copy, g_dev_name, sizeof(name_copy));
	pthread_mutex_unlock(&g_rt_mu);

	if (device < 0 || device >= ndev)
		return record_err(cudaErrorInvalidDevice);

	memset(prop, 0, sizeof(*prop));
	snprintf(prop->name, sizeof(prop->name), "%s", name_copy);
	prop->totalGlobalMem = total_mem;
	prop->sharedMemPerBlock = (size_t)max_smem_blk;
	prop->sharedMemPerMultiprocessor = (size_t)max_smem_sm;
	prop->sharedMemPerBlockOptin = (size_t)max_smem_optin;
	prop->regsPerBlock =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, dev, 65536);
	prop->regsPerMultiprocessor = 65536;
	prop->warpSize = warp_size > 0 ? warp_size : 32;
	prop->memPitch = 2147483647u;
	prop->maxThreadsPerBlock = max_tpb > 0 ? max_tpb : 1024;
	prop->maxThreadsDim[0] =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, dev, 1024);
	prop->maxThreadsDim[1] =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, dev, 1024);
	prop->maxThreadsDim[2] = query_attr_fallback(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, dev, 64);
	prop->maxGridSize[0] =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, dev, 2147483647);
	prop->maxGridSize[1] = query_attr_fallback(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, dev, 65535);
	prop->maxGridSize[2] = query_attr_fallback(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, dev, 65535);
	prop->totalConstMem =
		(size_t)query_attr_fallback(CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY, dev, 65536);
	prop->major = cc_maj;
	prop->minor = cc_min;
	prop->multiProcessorCount = sm_count;
	prop->maxThreadsPerMultiProcessor =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev, 1536);
	prop->maxBlocksPerMultiProcessor = 32;
	prop->reservedSharedMemoryPerBlock = 1024u;
	prop->textureAlignment = 512u;
	prop->texturePitchAlignment = 32u;
	prop->deviceOverlap = 1;
	prop->concurrentKernels =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS, dev, 1);
	prop->asyncEngineCount =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, dev, 1);
	prop->unifiedAddressing =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, dev, 1);
	prop->integrated = query_attr_fallback(CU_DEVICE_ATTRIBUTE_INTEGRATED, dev, 0);
	prop->canMapHostMemory =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, dev, 0);
	prop->computeMode = query_attr_fallback(CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, dev, 0);
	prop->pciDomainID = query_attr_fallback(CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, dev, 0);
	prop->pciBusID = query_attr_fallback(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, dev, 0);
	prop->pciDeviceID = query_attr_fallback(CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, dev, 0);
	prop->managedMemory = query_attr_fallback(CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, dev, 0);
	prop->cooperativeLaunch =
		query_attr_fallback(CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, dev, 0);
	prop->clockRate = 1700000;
	prop->memoryClockRate = 9751000;
	prop->memoryBusWidth = 384;
	prop->l2CacheSize = 6291456;
	prop->streamPrioritiesSupported = 1;
	prop->globalL1CacheSupported = 1;
	prop->localL1CacheSupported = 1;
	prop->computePreemptionSupported = 1;
	prop->canUseHostPointerForRegisteredMem = 1;
	prop->singleToDoublePrecisionPerfRatio = 64;
	return cudaSuccess;
}

cudaError_t cudaGetDeviceProperties_v2(cudaDeviceProp *prop, int device)
{
	return cudaGetDeviceProperties(prop, device);
}

cudaError_t cudaDeviceGetPCIBusId(char *pciBusId, int len, int device)
{
	if (!pciBusId || len <= 0)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	pthread_mutex_lock(&g_rt_mu);
	int ndev = g_dev_count;
	CUdevice dev = g_dev;
	pthread_mutex_unlock(&g_rt_mu);

	if (device < 0 || device >= ndev)
		return record_err(cudaErrorInvalidDevice);
	return record_err(cu_to_cuda(cuDeviceGetPCIBusId(pciBusId, len, dev)));
}

cudaError_t cudaDeviceGetByPCIBusId(int *device, const char *pciBusId)
{
	if (!device || !pciBusId)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	CUdevice dev = 0;
	CUresult cr = cuDeviceGetByPCIBusId(&dev, pciBusId);
	if (cr != CUDA_SUCCESS)
		return record_err(cu_to_cuda(cr));
	*device = (int)dev;
	return record_err(cudaSuccess);
}

cudaError_t cudaDeviceCanAccessPeer(int *canAccessPeer, int device, int peerDevice)
{
	if (!canAccessPeer)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	pthread_mutex_lock(&g_rt_mu);
	int ndev = g_dev_count;
	CUdevice dev = g_dev;
	pthread_mutex_unlock(&g_rt_mu);

	if (device < 0 || device >= ndev || peerDevice < 0 || peerDevice >= ndev)
		return record_err(cudaErrorInvalidDevice);
	return record_err(cu_to_cuda(cuDeviceCanAccessPeer(canAccessPeer, dev, dev)));
}

cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags)
{
	(void)flags;
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	pthread_mutex_lock(&g_rt_mu);
	int ndev = g_dev_count;
	pthread_mutex_unlock(&g_rt_mu);
	if (peerDevice < 0 || peerDevice >= ndev)
		return record_err(cudaErrorInvalidDevice);
	return record_err(cudaErrorNotSupported);
}

cudaError_t cudaDriverGetVersion(int *driverVersion)
{
	if (!driverVersion)
		return record_err(cudaErrorInvalidValue);
	return record_err(cu_to_cuda(cuDriverGetVersion(driverVersion)));
}

cudaError_t cudaRuntimeGetVersion(int *runtimeVersion)
{
	if (!runtimeVersion)
		return record_err(cudaErrorInvalidValue);
	*runtimeVersion = MACNV_RUNTIME_VER;
	return cudaSuccess;
}

/* ------------------------------------------------------------------------- */
/* Memory Management                                                         */
/* ------------------------------------------------------------------------- */

cudaError_t cudaMalloc(void **devPtr, size_t size)
{
	if (!devPtr)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	if (size == 0u) {
		*devPtr = NULL;
		return cudaSuccess;
	}

	CUdeviceptr dp = 0u;
	CUresult cr = cuMemAlloc_v2(&dp, size);
	if (cr != CUDA_SUCCESS)
		return record_err(cu_to_cuda(cr));

	pthread_mutex_lock(&g_rt_mu);
	dev_alloc_track_locked((uintptr_t)dp, size);
	pthread_mutex_unlock(&g_rt_mu);

	*devPtr = (void *)(uintptr_t)dp;
	return cudaSuccess;
}

cudaError_t cudaFree(void *devPtr)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	if (!devPtr)
		return cudaSuccess;

	CUresult cr = cuMemFree_v2((CUdeviceptr)(uintptr_t)devPtr);
	if (cr == CUDA_SUCCESS) {
		pthread_mutex_lock(&g_rt_mu);
		dev_alloc_untrack_locked((uintptr_t)devPtr);
		pthread_mutex_unlock(&g_rt_mu);
	}
	return record_err(cu_to_cuda(cr));
}

cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuMemGetInfo_v2(free_bytes, total_bytes)));
}

cudaError_t cudaMallocHost(void **ptr, size_t size)
{
	if (!ptr)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuMemHostAlloc(ptr, size, 0u)));
}

cudaError_t cudaHostAlloc(void **pHost, size_t size, unsigned int flags)
{
	if (!pHost)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuMemHostAlloc(pHost, size, flags)));
}

cudaError_t cudaFreeHost(void *ptr)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuMemFreeHost(ptr)));
}

cudaError_t cudaHostRegister(void *ptr, size_t size, unsigned int flags)
{
	(void)ptr;
	(void)size;
	(void)flags;
	return record_err(cudaErrorNotSupported);
}

cudaError_t cudaHostUnregister(void *ptr)
{
	(void)ptr;
	return cudaSuccess;
}

cudaError_t cudaHostGetDevicePointer(void **pDevice, void *pHost, unsigned int flags)
{
	if (!pDevice || !pHost || flags != 0u)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	CUdeviceptr dptr = 0;
	CUresult cr = cuMemHostGetDevicePointer_v2(&dptr, pHost, flags);
	if (cr != CUDA_SUCCESS)
		return record_err(cu_to_cuda(cr));
	*pDevice = (void *)(uintptr_t)dptr;
	return cudaSuccess;
}

cudaError_t cudaMallocManaged(void **devPtr, size_t size, unsigned int flags)
{
	(void)devPtr;
	(void)size;
	(void)flags;
	return record_err(cudaErrorNotSupported);
}

static cudaError_t memcpy_async_resolved(void *dst, const void *src, size_t count,
                                         cudaMemcpyKind kind, cudaStream_t stream)
{
	CUstream hstream = to_cu_stream(stream);
	CUresult cr;

	switch (kind) {
	case cudaMemcpyHostToHost:
		memcpy(dst, src, count);
		return cudaSuccess;
	case cudaMemcpyHostToDevice:
		cr = cuMemcpyHtoDAsync_v2((CUdeviceptr)(uintptr_t)dst, src, count, hstream);
		return cu_to_cuda(cr);
	case cudaMemcpyDeviceToHost:
		cr = cuMemcpyDtoHAsync_v2(dst, (CUdeviceptr)(uintptr_t)src, count, hstream);
		return cu_to_cuda(cr);
	case cudaMemcpyDeviceToDevice:
		cr = cuMemcpyDtoDAsync_v2((CUdeviceptr)(uintptr_t)dst, (CUdeviceptr)(uintptr_t)src,
		                          count, hstream);
		return cu_to_cuda(cr);
	default:
		return cudaErrorInvalidMemcpyDirection;
	}
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t count, cudaMemcpyKind kind,
                            cudaStream_t stream)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	if (count == 0u)
		return cudaSuccess;
	if (!dst || !src)
		return record_err(cudaErrorInvalidValue);

	cudaMemcpyKind resolved = resolve_memcpy_kind(dst, src, kind);
	err = memcpy_async_resolved(dst, src, count, resolved, stream);
	return record_err(err);
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, cudaMemcpyKind kind)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	if (count == 0u)
		return cudaSuccess;
	if (!dst || !src)
		return record_err(cudaErrorInvalidValue);

	cudaMemcpyKind resolved = resolve_memcpy_kind(dst, src, kind);
	err = memcpy_async_resolved(dst, src, count, resolved, NULL);
	if (err != cudaSuccess)
		return record_err(err);

	if (resolved != cudaMemcpyHostToHost) {
		CUresult cr = cuStreamSynchronize(NULL);
		if (cr != CUDA_SUCCESS)
			return record_err(cu_to_cuda(cr));
	}
	return cudaSuccess;
}

cudaError_t cudaMemcpyPeerAsync(void *dst, int dstDevice, const void *src, int srcDevice,
                                size_t count, cudaStream_t stream)
{
	(void)dstDevice;
	(void)srcDevice;
	return cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice, stream);
}

cudaError_t cudaMemcpyToSymbolAsync(const void *symbol, const void *src, size_t count,
                                    size_t offset, cudaMemcpyKind kind, cudaStream_t stream)
{
	if (!symbol)
		return record_err(cudaErrorInvalidValue);
	CUdeviceptr dp = 0u;
	size_t sym_sz = 0u;
	cudaError_t err = resolve_variable(symbol, &dp, &sym_sz);
	if (err != cudaSuccess)
		return record_err(err);

	if (offset > sym_sz || count > sym_sz - offset)
		return record_err(cudaErrorInvalidValue);
	if (count == 0u)
		return cudaSuccess;
	if (!src)
		return record_err(cudaErrorInvalidValue);

	if (kind == cudaMemcpyDefault)
		kind = is_device_ptr(src) ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;

	if (kind == cudaMemcpyHostToDevice)
		return record_err(cu_to_cuda(
			cuMemcpyHtoDAsync_v2(dp + offset, src, count, to_cu_stream(stream))));
	if (kind == cudaMemcpyDeviceToDevice)
		return record_err(cu_to_cuda(cuMemcpyDtoDAsync_v2(
			dp + offset, (CUdeviceptr)(uintptr_t)src, count, to_cu_stream(stream))));
	return record_err(cudaErrorInvalidMemcpyDirection);
}

cudaError_t cudaMemcpyToSymbol(const void *symbol, const void *src, size_t count, size_t offset,
                               cudaMemcpyKind kind)
{
	cudaError_t err = cudaMemcpyToSymbolAsync(symbol, src, count, offset, kind, NULL);
	if (err != cudaSuccess)
		return err;
	if (count > 0u) {
		CUresult cr = cuStreamSynchronize(NULL);
		if (cr != CUDA_SUCCESS)
			return record_err(cu_to_cuda(cr));
	}
	return cudaSuccess;
}

cudaError_t cudaMemcpyFromSymbol(void *dst, const void *symbol, size_t count, size_t offset,
                                 cudaMemcpyKind kind)
{
	if (!symbol)
		return record_err(cudaErrorInvalidValue);
	CUdeviceptr dp = 0u;
	size_t sym_sz = 0u;
	cudaError_t err = resolve_variable(symbol, &dp, &sym_sz);
	if (err != cudaSuccess)
		return record_err(err);

	if (offset > sym_sz || count > sym_sz - offset)
		return record_err(cudaErrorInvalidValue);
	if (count == 0u)
		return cudaSuccess;
	if (!dst)
		return record_err(cudaErrorInvalidValue);

	if (kind == cudaMemcpyDefault)
		kind = is_device_ptr(dst) ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;

	if (kind == cudaMemcpyDeviceToHost)
		return record_err(cu_to_cuda(cuMemcpyDtoH_v2(dst, dp + offset, count)));
	if (kind == cudaMemcpyDeviceToDevice)
		return record_err(cu_to_cuda(
			cuMemcpyDtoD_v2((CUdeviceptr)(uintptr_t)dst, dp + offset, count)));
	return record_err(cudaErrorInvalidMemcpyDirection);
}

static cudaError_t memcpy2d_async_resolved(void *dst, size_t dpitch, const void *src, size_t spitch,
                                           size_t width, size_t height, cudaMemcpyKind kind,
                                           cudaStream_t stream)
{
	if (kind != cudaMemcpyHostToHost && kind != cudaMemcpyHostToDevice &&
	    kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyDeviceToDevice)
		return cudaErrorInvalidMemcpyDirection;

	CUstream hstream = to_cu_stream(stream);

	if ((dpitch == width && spitch == width) || height == 1u) {
		if (width > SIZE_MAX / height)
			return cudaErrorInvalidValue;
		return memcpy_async_resolved(dst, src, width * height, kind, stream);
	}

	if (kind == cudaMemcpyDeviceToDevice) {
		CUdeviceptr ddst = (CUdeviceptr)(uintptr_t)dst;
		CUdeviceptr dsrc = (CUdeviceptr)(uintptr_t)src;
		CUresult kcr =
			launch_copy2d_kernel(hstream, ddst, dpitch, dsrc, spitch, width, height);
		if (kcr == CUDA_SUCCESS)
			return cudaSuccess;
		if (kcr != CUDA_ERROR_NOT_FOUND)
			return cu_to_cuda(kcr);
	}

	const uint8_t *s_bytes = (const uint8_t *)src;
	uint8_t *d_bytes = (uint8_t *)dst;
	for (size_t r = 0; r < height; ++r) {
		cudaError_t rerr = memcpy_async_resolved(d_bytes + r * dpitch, s_bytes + r * spitch,
		                                         width, kind, stream);
		if (rerr != cudaSuccess)
			return rerr;
	}
	return cudaSuccess;
}

cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
                              size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	if (width > dpitch || width > spitch)
		return record_err(cudaErrorInvalidValue);
	if (width == 0u || height == 0u)
		return cudaSuccess;
	if (!dst || !src)
		return record_err(cudaErrorInvalidValue);

	cudaMemcpyKind resolved = resolve_memcpy_kind(dst, src, kind);
	err = memcpy2d_async_resolved(dst, dpitch, src, spitch, width, height, resolved, stream);
	return record_err(err);
}

cudaError_t cudaMemcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
                         size_t height, cudaMemcpyKind kind)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	if (width > dpitch || width > spitch)
		return record_err(cudaErrorInvalidValue);
	if (width == 0u || height == 0u)
		return cudaSuccess;
	if (!dst || !src)
		return record_err(cudaErrorInvalidValue);

	cudaMemcpyKind resolved = resolve_memcpy_kind(dst, src, kind);
	err = memcpy2d_async_resolved(dst, dpitch, src, spitch, width, height, resolved, NULL);
	if (err != cudaSuccess)
		return record_err(err);

	if (resolved != cudaMemcpyHostToHost) {
		CUresult cr = cuStreamSynchronize(NULL);
		if (cr != CUDA_SUCCESS)
			return record_err(cu_to_cuda(cr));
	}
	return cudaSuccess;
}

cudaError_t cudaMemsetAsync(void *devPtr, int value, size_t count, cudaStream_t stream)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	if (count == 0u)
		return cudaSuccess;
	if (!devPtr)
		return record_err(cudaErrorInvalidValue);

	CUresult cr = cuMemsetD8Async((CUdeviceptr)(uintptr_t)devPtr, (unsigned char)(value & 0xff),
	                              count, to_cu_stream(stream));
	return record_err(cu_to_cuda(cr));
}

cudaError_t cudaMemset(void *devPtr, int value, size_t count)
{
	cudaError_t err = cudaMemsetAsync(devPtr, value, count, NULL);
	if (err != cudaSuccess)
		return err;
	if (count > 0u) {
		CUresult cr = cuStreamSynchronize(NULL);
		if (cr != CUDA_SUCCESS)
			return record_err(cu_to_cuda(cr));
	}
	return cudaSuccess;
}

/* ------------------------------------------------------------------------- */
/* Execution & Occupancy                                                     */
/* ------------------------------------------------------------------------- */

cudaError_t cudaConfigureCall(dim3 gridDim, dim3 blockDim, size_t sharedMem, cudaStream_t stream)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	g_classic_cfg.grid = gridDim;
	g_classic_cfg.block = blockDim;
	g_classic_cfg.shmem = sharedMem;
	g_classic_cfg.stream = stream;
	g_classic_params_len = 0u;
	memset(g_classic_params, 0, sizeof(g_classic_params));
	g_classic_configured = true;
	return cudaSuccess;
}

cudaError_t cudaSetupArgument(const void *arg, size_t size, size_t offset)
{
	if (!g_classic_configured)
		return record_err(cudaErrorInvalidConfiguration);
	if (!arg && size > 0u)
		return record_err(cudaErrorInvalidValue);
	if (size > sizeof(g_classic_params) || offset > sizeof(g_classic_params) - size)
		return record_err(cudaErrorInvalidValue);

	if (size > 0u)
		memcpy(g_classic_params + offset, arg, size);
	if (offset + size > g_classic_params_len)
		g_classic_params_len = offset + size;
	return cudaSuccess;
}

cudaError_t cudaLaunch(const void *func)
{
	if (!g_classic_configured)
		return record_err(cudaErrorInvalidConfiguration);
	g_classic_configured = false;

	CUfunction fn = NULL;
	cudaError_t err = resolve_function(func, &fn, NULL);
	if (err != cudaSuccess)
		return record_err(err);

	size_t plen = g_classic_params_len;
	void *extra[] = {
		CU_LAUNCH_PARAM_BUFFER_POINTER,
		g_classic_params,
		CU_LAUNCH_PARAM_BUFFER_SIZE,
		&plen,
		CU_LAUNCH_PARAM_END,
	};
	CUresult cr = cuLaunchKernel(
		fn, g_classic_cfg.grid.x, g_classic_cfg.grid.y, g_classic_cfg.grid.z,
		g_classic_cfg.block.x, g_classic_cfg.block.y, g_classic_cfg.block.z,
		(unsigned int)g_classic_cfg.shmem, to_cu_stream(g_classic_cfg.stream), NULL, extra);
	return record_err(cu_to_cuda(cr));
}

cudaError_t cudaLaunchKernel(const void *func, dim3 gridDim, dim3 blockDim, void **args,
                             size_t sharedMem, cudaStream_t stream)
{
	CUfunction fn = NULL;
	cudaError_t err = resolve_function(func, &fn, NULL);
	if (err != cudaSuccess)
		return record_err(err);

	CUresult cr = cuLaunchKernel(fn, gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y,
	                             blockDim.z, (unsigned int)sharedMem, to_cu_stream(stream),
	                             args, NULL);
	return record_err(cu_to_cuda(cr));
}

cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t *config, const void *func, void **args)
{
	if (!config)
		return record_err(cudaErrorInvalidValue);
	for (unsigned int i = 0; i < config->numAttrs; ++i) {
		if (!config->attrs)
			return record_err(cudaErrorInvalidValue);
		if (config->attrs[i].id == cudaLaunchAttributeCooperative &&
		    config->attrs[i].val.cooperative != 0)
			return record_err(cudaErrorNotSupported);
	}

	CUfunction fn = NULL;
	cudaError_t err = resolve_function(func, &fn, NULL);
	if (err != cudaSuccess)
		return record_err(err);

	CUlaunchConfig cu_cfg = {
		.gridDimX = config->gridDim.x,
		.gridDimY = config->gridDim.y,
		.gridDimZ = config->gridDim.z,
		.blockDimX = config->blockDim.x,
		.blockDimY = config->blockDim.y,
		.blockDimZ = config->blockDim.z,
		.sharedMemBytes = (unsigned int)config->dynamicSmemBytes,
		.hStream = to_cu_stream(config->stream),
		.attrs = NULL,
		.numAttrs = 0u,
	};
	return record_err(cu_to_cuda(cuLaunchKernelEx(&cu_cfg, fn, args, NULL)));
}

cudaError_t cudaLaunchCooperativeKernel(const void *func, dim3 gridDim, dim3 blockDim, void **args,
                                        size_t sharedMem, cudaStream_t stream)
{
	(void)func;
	(void)gridDim;
	(void)blockDim;
	(void)args;
	(void)sharedMem;
	(void)stream;
	return record_err(cudaErrorNotSupported);
}

cudaError_t cudaFuncSetAttribute(const void *func, cudaFuncAttribute attr, int value)
{
	CUfunction fn = NULL;
	cudaError_t err = resolve_function(func, &fn, NULL);
	if (err != cudaSuccess)
		return record_err(err);

	if (attr == cudaFuncAttributeMaxDynamicSharedMemorySize)
		return record_err(cu_to_cuda(cuFuncSetAttribute(
			fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, value)));
	if (attr == cudaFuncAttributePreferredSharedMemoryCarveout)
		return record_err(cu_to_cuda(cuFuncSetAttribute(
			fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, value)));
	if (attr > cudaFuncAttributePreferredSharedMemoryCarveout && attr < cudaFuncAttributeMax)
		return cudaSuccess;
	return record_err(cudaErrorInvalidValue);
}

cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *attr, const void *func)
{
	if (!attr)
		return record_err(cudaErrorInvalidValue);

	CUfunction fn = NULL;
	cudaError_t err = resolve_function(func, &fn, NULL);
	if (err != cudaSuccess)
		return record_err(err);

	memset(attr, 0, sizeof(*attr));
	int v = 0;

	if (cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) == CUDA_SUCCESS)
		attr->sharedSizeBytes = (size_t)v;
	if (cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, fn) == CUDA_SUCCESS)
		attr->constSizeBytes = (size_t)v;
	if (cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn) == CUDA_SUCCESS)
		attr->localSizeBytes = (size_t)v;
	if (cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) == CUDA_SUCCESS)
		attr->maxThreadsPerBlock = v;
	if (cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == CUDA_SUCCESS)
		attr->numRegs = v;
	if (cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_PTX_VERSION, fn) == CUDA_SUCCESS)
		attr->ptxVersion = v;
	if (cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_BINARY_VERSION, fn) == CUDA_SUCCESS)
		attr->binaryVersion = v;
	if (cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_CACHE_MODE_CA, fn) == CUDA_SUCCESS)
		attr->cacheModeCA = v;
	if (cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn) ==
	    CUDA_SUCCESS)
		attr->maxDynamicSharedSizeBytes = v;
	if (cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, fn) ==
	    CUDA_SUCCESS)
		attr->preferredShmemCarveout = v;

	return cudaSuccess;
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *numBlocks, const void *func,
                                                                   int blockSize,
                                                                   size_t dynamicSMemSize,
                                                                   unsigned int flags)
{
	if (!numBlocks)
		return record_err(cudaErrorInvalidValue);

	CUfunction fn = NULL;
	cudaError_t err = resolve_function(func, &fn, NULL);
	if (err != cudaSuccess) {
		*numBlocks = 0;
		return record_err(err);
	}

	CUresult cr = cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, fn, blockSize,
	                                                                   dynamicSMemSize, flags);
	return record_err(cu_to_cuda(cr));
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, const void *func,
                                                          int blockSize, size_t dynamicSMemSize)
{
	return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
		numBlocks, func, blockSize, dynamicSMemSize, cudaOccupancyDefault);
}

/* ------------------------------------------------------------------------- */
/* Stream Management                                                         */
/* ------------------------------------------------------------------------- */

cudaError_t cudaStreamCreate(cudaStream_t *pStream)
{
	return cudaStreamCreateWithFlags(pStream, cudaStreamDefault);
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *pStream, unsigned int flags)
{
	if (!pStream)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	CUstream st = NULL;
	CUresult cr = cuStreamCreate(&st, flags);
	if (cr != CUDA_SUCCESS)
		return record_err(cu_to_cuda(cr));
	*pStream = (cudaStream_t)st;
	return cudaSuccess;
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t *pStream, unsigned int flags, int priority)
{
	(void)priority;
	return cudaStreamCreateWithFlags(pStream, flags);
}

cudaError_t cudaStreamDestroy(cudaStream_t stream)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	if (is_default_stream(stream))
		return record_err(cudaErrorInvalidResourceHandle);
	return record_err(cu_to_cuda(cuStreamDestroy_v2((CUstream)stream)));
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuStreamSynchronize(to_cu_stream(stream))));
}

cudaError_t cudaStreamQuery(cudaStream_t stream)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
	err = cudaStreamIsCapturing(stream, &cap);
	if (err != cudaSuccess)
		return record_err(err);
	if (cap == cudaStreamCaptureStatusActive)
		return record_err(cudaErrorStreamCaptureUnsupported);
	if (cap == cudaStreamCaptureStatusInvalidated)
		return record_err(cudaErrorStreamCaptureInvalidated);

	CUevent ev = NULL;
	CUresult cr = cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING);
	if (cr != CUDA_SUCCESS)
		return record_err(cu_to_cuda(cr));

	cr = cuEventRecord(ev, to_cu_stream(stream));
	if (cr == CUDA_SUCCESS)
		cr = cuEventQuery(ev);
	(void)cuEventDestroy_v2(ev);
	err = cu_to_cuda(cr);
	return (err == cudaErrorNotReady) ? err : record_err(err);
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(
		cu_to_cuda(cuStreamWaitEvent(to_cu_stream(stream), (CUevent)event, flags)));
}

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	if (is_default_stream(stream))
		return record_err(cudaErrorStreamCaptureUnsupported);
	return record_err(
		cu_to_cuda(cuStreamBeginCapture_v2((CUstream)stream, (CUstreamCaptureMode)mode)));
}

cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t *pGraph)
{
	if (!pGraph)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	if (is_default_stream(stream))
		return record_err(cudaErrorStreamCaptureUnsupported);

	CUgraph g = NULL;
	CUresult cr = cuStreamEndCapture((CUstream)stream, &g);
	if (cr != CUDA_SUCCESS)
		return record_err(cu_to_cuda(cr));
	*pGraph = (cudaGraph_t)g;
	return cudaSuccess;
}

cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus *pCaptureStatus)
{
	if (!pCaptureStatus)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	if (is_default_stream(stream)) {
		*pCaptureStatus = cudaStreamCaptureStatusNone;
		return cudaSuccess;
	}

	CUstreamCaptureStatus cu_cap = CU_STREAM_CAPTURE_STATUS_NONE;
	CUresult cr = cuStreamIsCapturing((CUstream)stream, &cu_cap);
	if (cr != CUDA_SUCCESS)
		return record_err(cu_to_cuda(cr));

	*pCaptureStatus = (cudaStreamCaptureStatus)cu_cap;
	return cudaSuccess;
}

cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, cudaStreamCaptureStatus *pCaptureStatus,
                                     unsigned long long *pId)
{
	cudaError_t err = cudaStreamIsCapturing(stream, pCaptureStatus);
	if (err != cudaSuccess)
		return err;
	if (pId)
		*pId = (*pCaptureStatus == cudaStreamCaptureStatusActive)
		               ? (unsigned long long)(uintptr_t)stream
		               : 0ull;
	return cudaSuccess;
}

cudaError_t cudaStreamGetCaptureInfo_v2(cudaStream_t stream,
                                        cudaStreamCaptureStatus *captureStatus_out,
                                        unsigned long long *id_out, cudaGraph_t *graph_out,
                                        const cudaGraphNode_t **dependencies_out,
                                        size_t *numDependencies_out)
{
	cudaError_t err = cudaStreamGetCaptureInfo(stream, captureStatus_out, id_out);
	if (err != cudaSuccess)
		return err;
	if (graph_out)
		*graph_out = NULL;
	if (dependencies_out)
		*dependencies_out = NULL;
	if (numDependencies_out)
		*numDependencies_out = 0u;
	return cudaSuccess;
}

/* ------------------------------------------------------------------------- */
/* Event Management                                                          */
/* ------------------------------------------------------------------------- */

cudaError_t cudaEventCreate(cudaEvent_t *event)
{
	return cudaEventCreateWithFlags(event, cudaEventDefault);
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, unsigned int flags)
{
	if (!event)
		return record_err(cudaErrorInvalidValue);
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	CUevent ev = NULL;
	CUresult cr = cuEventCreate(&ev, flags);
	if (cr != CUDA_SUCCESS)
		return record_err(cu_to_cuda(cr));
	*event = (cudaEvent_t)ev;
	return cudaSuccess;
}

cudaError_t cudaEventDestroy(cudaEvent_t event)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuEventDestroy_v2((CUevent)event)));
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuEventRecord((CUevent)event, to_cu_stream(stream))));
}

cudaError_t cudaEventSynchronize(cudaEvent_t event)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuEventSynchronize((CUevent)event)));
}

cudaError_t cudaEventQuery(cudaEvent_t event)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	err = cu_to_cuda(cuEventQuery((CUevent)event));
	return (err == cudaErrorNotReady) ? err : record_err(err);
}

cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuEventElapsedTime(ms, (CUevent)start, (CUevent)end)));
}

/* ------------------------------------------------------------------------- */
/* Graph Management                                                          */
/* ------------------------------------------------------------------------- */

cudaError_t cudaGraphInstantiate(cudaGraphExec_t *pGraphExec, cudaGraph_t graph,
                                 cudaGraphNode_t *pErrorNode, char *pLogBuffer, size_t bufferSize)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	CUgraphExec ge = NULL;
	CUresult cr = cuGraphInstantiate(&ge, (CUgraph)graph, (CUgraphNode *)pErrorNode, pLogBuffer,
	                                 bufferSize);
	if (cr != CUDA_SUCCESS)
		return record_err(cu_to_cuda(cr));
	if (pGraphExec)
		*pGraphExec = (cudaGraphExec_t)ge;
	return cudaSuccess;
}

cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *pGraphExec, cudaGraph_t graph,
                                          unsigned long long flags)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);

	CUgraphExec ge = NULL;
	CUresult cr = cuGraphInstantiateWithFlags(&ge, (CUgraph)graph, flags);
	if (cr != CUDA_SUCCESS)
		return record_err(cu_to_cuda(cr));
	if (pGraphExec)
		*pGraphExec = (cudaGraphExec_t)ge;
	return cudaSuccess;
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuGraphLaunch((CUgraphExec)graphExec, to_cu_stream(stream))));
}

cudaError_t cudaGraphExecUpdate(cudaGraphExec_t hGraphExec, cudaGraph_t hGraph,
                                cudaGraphNode_t *hErrorNode_out,
                                cudaGraphExecUpdateResult *updateResult_out)
{
	CUgraphExecUpdateResult cu_res = CU_GRAPH_EXEC_UPDATE_SUCCESS;
	CUresult cr = cuGraphExecUpdate((CUgraphExec)hGraphExec, (CUgraph)hGraph,
	                                (CUgraphNode *)hErrorNode_out, &cu_res);
	if (updateResult_out)
		*updateResult_out = (cudaGraphExecUpdateResult)cu_res;
	return record_err(cu_to_cuda(cr));
}

cudaError_t cudaGraphDestroy(cudaGraph_t graph)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuGraphDestroy((CUgraph)graph)));
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec)
{
	cudaError_t err = ensure_init();
	if (err != cudaSuccess)
		return record_err(err);
	return record_err(cu_to_cuda(cuGraphExecDestroy((CUgraphExec)graphExec)));
}
