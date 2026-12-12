/*
 * macnv/metal_cuda.h — Header-only CUDA driver adapter for libmacnv_metal.
 *
 * SPDX-License-Identifier: MIT
 *
 * Allocates page-rounded, device-mapped host memory through caller-supplied CUDA driver
 * function pointers (cuMemHostAlloc / cuMemHostGetDevicePointer / cuMemFreeHost, linked or
 * resolved with dlsym), wraps it as a zero-copy MTLBuffer, and rolls back with zero leaks
 * on any failure. No compile-time or link-time dependency on CUDA headers.
 */
#ifndef MACNV_METAL_CUDA_H
#define MACNV_METAL_CUDA_H

#include "macnv/metal.h"

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Matches CU_MEMHOSTALLOC_DEVICEMAP. */
#define MACNV_METAL_CUDA_HOSTALLOC_DEVICEMAP 0x02u

/* Signatures of cuMemHostAlloc, cuMemHostGetDevicePointer, cuMemFreeHost (0 == success). */
struct macnv_metal_cuda_fns {
	int (*host_alloc)(void **pp, size_t bytesize, unsigned int flags);
	int (*host_get_device_pointer)(uint64_t *pdptr, void *p, unsigned int flags);
	int (*host_free)(void *p);
};

struct macnv_metal_cuda_backing_ {
	int (*host_free)(void *p);
};

static inline void macnv_metal_cuda_backing_free_(void *backing_ctx, void *cpu_ptr, size_t size)
{
	struct macnv_metal_cuda_backing_ *closure = (struct macnv_metal_cuda_backing_ *)backing_ctx;
	(void)size;
	if (!closure)
		return;
	if (cpu_ptr)
		(void)closure->host_free(cpu_ptr);
	free(closure);
}

/*
 * Allocate `size` bytes (rounded up to MACNV_METAL_PAGE_SIZE) with
 * host_alloc(cuda_flags | MACNV_METAL_CUDA_HOSTALLOC_DEVICEMAP), resolve its device
 * pointer, and wrap it via macnv_metal_buf_wrap(ctx, ..., metal_flags, ...). Destroying the
 * returned buffer releases the MTLBuffer and then calls host_free on the allocation.
 *
 * Returns 0 or a negative errno: -EINVAL (bad arguments), -ENOMEM (host_alloc failed),
 * -EIO (no device pointer), or the macnv_metal_buf_wrap() error (e.g. -EXDEV). On any error
 * the allocation and internal closure are already freed and *out_buf is NULL.
 */
static inline int macnv_metal_cuda_alloc(macnv_metal_ctx_t *ctx,
                                         const struct macnv_metal_cuda_fns *fns, size_t size,
                                         unsigned int cuda_flags, uint32_t metal_flags,
                                         macnv_metal_buf_t **out_buf)
{
	const size_t page_mask = (size_t)(MACNV_METAL_PAGE_SIZE - 1u);
	struct macnv_metal_cuda_backing_ *closure;
	void *cpu_ptr = NULL;
	uint64_t dptr = 0u;
	size_t aligned;
	int rc;

	if (out_buf)
		*out_buf = NULL;
	if (!ctx || !fns || !fns->host_alloc || !fns->host_get_device_pointer || !fns->host_free ||
	    !out_buf || size == 0u || size > SIZE_MAX - page_mask)
		return -EINVAL;

	aligned = (size + page_mask) & ~page_mask;

	closure = (struct macnv_metal_cuda_backing_ *)malloc(sizeof(*closure));
	if (!closure)
		return -ENOMEM;
	closure->host_free = fns->host_free;

	if (fns->host_alloc(&cpu_ptr, aligned, cuda_flags | MACNV_METAL_CUDA_HOSTALLOC_DEVICEMAP) !=
	            0 ||
	    !cpu_ptr) {
		free(closure);
		return -ENOMEM;
	}

	if (fns->host_get_device_pointer(&dptr, cpu_ptr, 0u) != 0 || dptr == 0u) {
		rc = -EIO;
		goto rollback;
	}

	rc = macnv_metal_buf_wrap(ctx, cpu_ptr, dptr, aligned, metal_flags,
	                          macnv_metal_cuda_backing_free_, closure, out_buf);
	if (rc == 0)
		return 0;

rollback:
	(void)fns->host_free(cpu_ptr);
	free(closure);
	return rc;
}

#ifdef __cplusplus
}
#endif

#endif /* MACNV_METAL_CUDA_H */
