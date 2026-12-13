/*
 * macnv/metal.h — Pure-C11 public ABI for libmacnv_metal.
 *
 * SPDX-License-Identifier: MIT
 *
 * Wraps page-aligned host mappings that the NVIDIA GPU also reaches (macnv slabs,
 * CUDA mapped host allocations) as zero-copy Apple Silicon MTLBuffers, with explicit
 * release-before-free teardown, a staged-copy A/B baseline mode, ring attachment, and
 * pure-C Metal compute helpers.
 *
 * No compile-time or link-time dependency on CUDA, macnvd, or Objective-C headers; the
 * implementation links only Metal.framework and Foundation.framework.
 */
#ifndef MACNV_METAL_H
#define MACNV_METAL_H

#include "macnv/metal_ring.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Wrap flags for macnv_metal_buf_wrap(). */
#define MACNV_METAL_FLAG_ZERO_COPY_ONLY (0u)
#define MACNV_METAL_FLAG_ALLOW_STAGED (1u << 0)
#define MACNV_METAL_FLAG_FORCE_STAGED (1u << 1)

typedef struct macnv_metal_ctx macnv_metal_ctx_t;
typedef struct macnv_metal_buf macnv_metal_buf_t;
typedef struct macnv_metal_pipeline macnv_metal_pipeline_t;

typedef void (*macnv_metal_backing_free_fn)(void *backing_ctx, void *cpu_ptr, size_t size);

struct macnv_metal_device_info {
	char name[128];
	uint64_t recommended_max_working_set_bytes;
	uint64_t max_buffer_length;
	uint32_t has_unified_memory;
	uint32_t supports_metal4;
};

struct macnv_metal_buf_info {
	void *cpu_ptr;     /* host virtual address aligned to the host page size */
	uint64_t nv_gpuva; /* NVIDIA GPU virtual address of the same memory */
	size_t size;       /* non-zero multiple of the host page size */
	void *mtl_buffer;  /* opaque id<MTLBuffer>, owned by the macnv_metal_buf_t */
	bool is_zero_copy; /* true iff backed by newBufferWithBytesNoCopy: */
};

/* Context and Metal device lifecycle. */
int macnv_metal_ctx_create(macnv_metal_ctx_t **out_ctx);
/* Waits for committed work, then releases the queue and device. Wrapped buffers may outlive it. */
void macnv_metal_ctx_destroy(macnv_metal_ctx_t *ctx);
int macnv_metal_get_device_info(const macnv_metal_ctx_t *ctx,
                                struct macnv_metal_device_info *out_info);
void *macnv_metal_ctx_mtl_device(const macnv_metal_ctx_t *ctx);
void *macnv_metal_ctx_mtl_queue(const macnv_metal_ctx_t *ctx);

/*
 * Wrap a host mapping into an MTLBuffer. Align cpu_ptr and size to the host page
 * size (sysconf(_SC_PAGESIZE): 16 KiB on native arm64, 4 KiB on x86_64 under Rosetta 2).
 *
 * MACNV_METAL_FLAG_ZERO_COPY_ONLY (default) requires newBufferWithBytesNoCopy: and returns
 * -EXDEV when Metal refuses the range. ALLOW_STAGED falls back to a private shared-storage
 * copy; FORCE_STAGED always uses one. On any error backing_free is NOT invoked and the
 * caller keeps ownership of cpu_ptr.
 */
int macnv_metal_buf_wrap(macnv_metal_ctx_t *ctx, void *cpu_ptr, uint64_t nv_gpuva, size_t size,
                         uint32_t flags, macnv_metal_backing_free_fn backing_free,
                         void *backing_ctx, macnv_metal_buf_t **out_buf);

int macnv_metal_buf_get_info(const macnv_metal_buf_t *buf, struct macnv_metal_buf_info *out_info);

/* Active-user counting; a ring attached via macnv_metal_ring_create_for_buf() holds one. */
int macnv_metal_buf_retain_user(macnv_metal_buf_t *buf);
void macnv_metal_buf_release_user(macnv_metal_buf_t *buf);

/*
 * Destroy a wrapped buffer. Returns -EBUSY while active users remain. Otherwise first waits
 * for every dispatch committed on it with wait_completed == false, then releases the
 * id<MTLBuffer> inside an explicit @autoreleasepool strictly BEFORE invoking
 * backing_free(backing_ctx, cpu_ptr, size). It never touches the buffer's context, which may
 * already have been destroyed.
 */
int macnv_metal_buf_destroy(macnv_metal_buf_t *buf);

/*
 * Directional coherence hooks over [offset, offset + bytes).
 * Zero-copy buffers run only the ARM64 outer-shareable barrier (no memcpy). Staged buffers
 * copy between cpu_ptr and the MTLBuffer contents in the named direction, then fence.
 */
int macnv_metal_buf_sync_to_nv(macnv_metal_buf_t *buf, size_t offset, size_t bytes);
int macnv_metal_buf_sync_to_metal(macnv_metal_buf_t *buf, size_t offset, size_t bytes);

/*
 * Create a ring over the whole buffer. The ring holds one active user on `buf` until it is
 * destroyed, and publishes sync through macnv_metal_buf_sync_to_nv/_to_metal.
 */
int macnv_metal_ring_create_for_buf(macnv_metal_buf_t *buf, uint32_t slot_count, size_t slot_stride,
                                    macnv_metal_ring_t **out_ring);

/* Pure-C Metal compute helpers: compile MSL, dispatch a 1D grid at byte_offset, wait idle. */
int macnv_metal_pipeline_compile_msl(macnv_metal_ctx_t *ctx, const char *msl_source,
                                     const char *fn_name, macnv_metal_pipeline_t **out_pipe,
                                     char *err_buf, size_t err_cap);
void macnv_metal_pipeline_destroy(macnv_metal_pipeline_t *pipe);

/*
 * Bind `buf` at byte_offset to buffer(0) and optional const_bytes (<= 4096) to buffer(1),
 * then dispatch thread_count threads. With wait_completed == false the dispatch is only
 * committed; macnv_metal_buf_destroy() waits for it.
 */
int macnv_metal_dispatch_1d(macnv_metal_ctx_t *ctx, macnv_metal_pipeline_t *pipe,
                            macnv_metal_buf_t *buf, size_t byte_offset, const void *const_bytes,
                            size_t const_len, uint32_t thread_count, bool wait_completed);

int macnv_metal_queue_wait_idle(macnv_metal_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_METAL_H */
