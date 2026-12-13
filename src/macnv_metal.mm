/*
 * macnv_metal.mm — libmacnv_metal implementation.
 *
 * SPDX-License-Identifier: MIT
 *
 * Objective-C++ with manual retain/release (-fno-objc-arc). Wraps 16 KiB-aligned host
 * mappings shared with the NVIDIA GPU as zero-copy MTLBuffers, releases them inside an
 * explicit @autoreleasepool strictly before the backing memory is freed, provides a staged
 * A/B fallback, attaches handoff rings, and exposes pure-C MSL compute helpers.
 *
 * Links ONLY -framework Metal -framework Foundation.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "macnv/metal.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <unistd.h>

#if __has_feature(objc_arc)
#error "macnv_metal.mm must be compiled with -fno-objc-arc"
#endif

namespace
{

constexpr size_t kMaxConstBytes = 4096u;

/*
 * Native arm64 macOS uses 16 KiB pages, whereas x86_64 processes under
 * Rosetta 2 have 4 KiB vm_page_size (mmap returns 4 KiB-aligned addresses,
 * which Metal's newBufferWithBytesNoCopy: accepts zero-copy).
 */
uintptr_t host_page_mask()
{
	long ps = sysconf(_SC_PAGESIZE);
	if (ps <= 0)
		return static_cast<uintptr_t>(MACNV_METAL_PAGE_SIZE - 1u);
	return static_cast<uintptr_t>(ps) - 1u;
}

} // namespace

struct macnv_metal_ctx {
	id<MTLDevice> device;
	id<MTLCommandQueue> queue;
	struct macnv_metal_device_info info;
};

struct macnv_metal_buf {
	void *cpu_ptr;
	uint64_t nv_gpuva;
	size_t size;
	id<MTLBuffer> mtl_buffer;
	bool is_zero_copy;
	macnv_metal_backing_free_fn backing_free;
	void *backing_ctx;
	std::atomic<uint32_t> active_users;
	/*
	 * Asynchronous dispatches committed on this buffer whose completion handler has not run
	 * yet. Owned by the buffer; each pending completion handler holds its own reference, so
	 * waiting on it needs neither the context nor any polling.
	 */
	dispatch_group_t inflight;
};

struct macnv_metal_pipeline {
	id<MTLComputePipelineState> pso;
};

static void write_err_msg(char *err_buf, size_t err_cap, const char *msg)
{
	if (!err_buf || err_cap == 0u)
		return;
	std::snprintf(err_buf, err_cap, "%s", msg ? msg : "unknown Metal error");
}

static int buf_ring_retain(void *ctx)
{
	return macnv_metal_buf_retain_user(static_cast<macnv_metal_buf_t *>(ctx));
}

static void buf_ring_release(void *ctx)
{
	macnv_metal_buf_release_user(static_cast<macnv_metal_buf_t *>(ctx));
}

static int buf_ring_sync(void *ctx, uint32_t direction, size_t offset, size_t bytes)
{
	auto *buf = static_cast<macnv_metal_buf_t *>(ctx);
	if (direction == MACNV_METAL_DIR_METAL_TO_NV)
		return macnv_metal_buf_sync_to_nv(buf, offset, bytes);
	if (direction == MACNV_METAL_DIR_NV_TO_METAL)
		return macnv_metal_buf_sync_to_metal(buf, offset, bytes);
	return -EINVAL;
}

static const struct macnv_metal_ring_ops k_buf_ring_ops = {
	buf_ring_retain,
	buf_ring_release,
	buf_ring_sync,
};

static bool sync_range_valid(const macnv_metal_buf_t *buf, size_t offset, size_t bytes)
{
	return buf && offset <= buf->size && bytes <= buf->size - offset;
}

extern "C" {

int macnv_metal_ctx_create(macnv_metal_ctx_t **out_ctx)
{
	if (!out_ctx)
		return -EINVAL;
	*out_ctx = nullptr;

	id<MTLDevice> device = nil;
	id<MTLCommandQueue> queue = nil;
	struct macnv_metal_device_info info;
	std::memset(&info, 0, sizeof(info));

	@autoreleasepool {
		device = MTLCreateSystemDefaultDevice();
		if (device == nil)
			return -ENODEV;

		queue = [device newCommandQueue];
		if (queue == nil) {
			[device release];
			return -ENOMEM;
		}

		NSString *ns_name = [device name];
		const char *utf8_name = ns_name != nil ? [ns_name UTF8String] : nullptr;
		if (utf8_name)
			std::snprintf(info.name, sizeof(info.name), "%s", utf8_name);

		info.recommended_max_working_set_bytes =
			static_cast<uint64_t>([device recommendedMaxWorkingSetSize]);
		info.max_buffer_length = static_cast<uint64_t>([device maxBufferLength]);
		info.has_unified_memory = [device hasUnifiedMemory] ? 1u : 0u;
		info.supports_metal4 = 0u;
#if defined(__MAC_26_0)
		if (@available(macOS 26.0, *)) {
			if ([device supportsFamily:MTLGPUFamilyMetal4])
				info.supports_metal4 = 1u;
		}
#endif
	}

	auto *ctx = new (std::nothrow) macnv_metal_ctx();
	if (!ctx) {
		@autoreleasepool {
			[queue release];
			[device release];
		}
		return -ENOMEM;
	}

	ctx->device = device;
	ctx->queue = queue;
	ctx->info = info;
	*out_ctx = ctx;
	return 0;
}

void macnv_metal_ctx_destroy(macnv_metal_ctx_t *ctx)
{
	if (!ctx)
		return;

	/* Let committed work finish before the queue and device go away. */
	if (ctx->queue)
		(void)macnv_metal_queue_wait_idle(ctx);
	@autoreleasepool {
		[ctx->queue release];
		ctx->queue = nil;
		[ctx->device release];
		ctx->device = nil;
	}
	delete ctx;
}

int macnv_metal_get_device_info(const macnv_metal_ctx_t *ctx,
                                struct macnv_metal_device_info *out_info)
{
	if (!ctx || !out_info)
		return -EINVAL;
	*out_info = ctx->info;
	return 0;
}

void *macnv_metal_ctx_mtl_device(const macnv_metal_ctx_t *ctx)
{
	return ctx ? static_cast<void *>(ctx->device) : nullptr;
}

void *macnv_metal_ctx_mtl_queue(const macnv_metal_ctx_t *ctx)
{
	return ctx ? static_cast<void *>(ctx->queue) : nullptr;
}

int macnv_metal_buf_wrap(macnv_metal_ctx_t *ctx, void *cpu_ptr, uint64_t nv_gpuva, size_t size,
                         uint32_t flags, macnv_metal_backing_free_fn backing_free,
                         void *backing_ctx, macnv_metal_buf_t **out_buf)
{
	if (!out_buf)
		return -EINVAL;
	*out_buf = nullptr;

	if (!ctx || !ctx->device || !cpu_ptr || size == 0u)
		return -EINVAL;
	const uintptr_t page_mask = host_page_mask();
	if ((reinterpret_cast<uintptr_t>(cpu_ptr) & page_mask) != 0u ||
	    (static_cast<uintptr_t>(size) & page_mask) != 0u)
		return -EINVAL;

	const uint32_t staged_flags = MACNV_METAL_FLAG_ALLOW_STAGED | MACNV_METAL_FLAG_FORCE_STAGED;
	if ((flags & ~staged_flags) != 0u)
		return -EINVAL;
	if (ctx->info.max_buffer_length > 0u &&
	    static_cast<uint64_t>(size) > ctx->info.max_buffer_length)
		return -EINVAL;

	id<MTLBuffer> mb = nil;
	bool is_zero_copy = false;
	int rc = 0;

	@autoreleasepool {
		if ((flags & MACNV_METAL_FLAG_FORCE_STAGED) == 0u) {
			mb = [ctx->device newBufferWithBytesNoCopy:cpu_ptr
							    length:size
							   options:MTLResourceStorageModeShared
						       deallocator:nil];
			is_zero_copy = mb != nil;
		}

		if (mb == nil) {
			if ((flags & staged_flags) != 0u) {
				mb = [ctx->device newBufferWithLength:size
							      options:MTLResourceStorageModeShared];
				if (mb == nil)
					rc = -ENOMEM;
			} else {
				rc = -EXDEV;
			}
		}
	}
	if (rc != 0)
		return rc;

	dispatch_group_t inflight = dispatch_group_create();
	auto *buf = inflight ? new (std::nothrow) macnv_metal_buf() : nullptr;
	if (!buf) {
		if (inflight)
			dispatch_release(inflight);
		@autoreleasepool {
			[mb release];
		}
		return -ENOMEM;
	}

	buf->cpu_ptr = cpu_ptr;
	buf->nv_gpuva = nv_gpuva;
	buf->size = size;
	buf->mtl_buffer = mb;
	buf->is_zero_copy = is_zero_copy;
	buf->backing_free = backing_free;
	buf->backing_ctx = backing_ctx;
	buf->active_users.store(0u, std::memory_order_relaxed);
	buf->inflight = inflight;

	*out_buf = buf;
	return 0;
}

int macnv_metal_buf_get_info(const macnv_metal_buf_t *buf, struct macnv_metal_buf_info *out_info)
{
	if (!buf || !out_info)
		return -EINVAL;

	out_info->cpu_ptr = buf->cpu_ptr;
	out_info->nv_gpuva = buf->nv_gpuva;
	out_info->size = buf->size;
	out_info->mtl_buffer = static_cast<void *>(buf->mtl_buffer);
	out_info->is_zero_copy = buf->is_zero_copy;
	return 0;
}

int macnv_metal_buf_retain_user(macnv_metal_buf_t *buf)
{
	if (!buf)
		return -EINVAL;

	uint32_t cur = buf->active_users.load(std::memory_order_relaxed);
	do {
		if (cur == UINT32_MAX)
			return -EOVERFLOW;
	} while (!buf->active_users.compare_exchange_weak(cur, cur + 1u, std::memory_order_acq_rel,
	                                                  std::memory_order_relaxed));
	return 0;
}

void macnv_metal_buf_release_user(macnv_metal_buf_t *buf)
{
	if (!buf)
		return;

	uint32_t cur = buf->active_users.load(std::memory_order_relaxed);
	while (cur > 0u) {
		if (buf->active_users.compare_exchange_weak(
			    cur, cur - 1u, std::memory_order_acq_rel, std::memory_order_relaxed))
			return;
	}
}

int macnv_metal_buf_destroy(macnv_metal_buf_t *buf)
{
	if (!buf)
		return -EINVAL;
	if (buf->active_users.load(std::memory_order_acquire) != 0u)
		return -EBUSY;

	/*
	 * Asynchronous dispatches may still access the backing memory: block until every one of
	 * their completion handlers ran. Command buffers keep their queue alive, so this holds
	 * even when the context was destroyed first.
	 */
	(void)dispatch_group_wait(buf->inflight, DISPATCH_TIME_FOREVER);
	dispatch_release(buf->inflight);
	buf->inflight = nullptr;

	/* Release the MTLBuffer inside an explicit pool BEFORE the backing memory goes away. */
	@autoreleasepool {
		[buf->mtl_buffer release];
		buf->mtl_buffer = nil;
	}

	macnv_metal_backing_free_fn backing_free = buf->backing_free;
	void *backing_ctx = buf->backing_ctx;
	void *cpu_ptr = buf->cpu_ptr;
	size_t size = buf->size;
	delete buf;

	if (backing_free)
		backing_free(backing_ctx, cpu_ptr, size);
	return 0;
}

int macnv_metal_buf_sync_to_nv(macnv_metal_buf_t *buf, size_t offset, size_t bytes)
{
	if (!sync_range_valid(buf, offset, bytes))
		return -EINVAL;

	if (!buf->is_zero_copy && bytes > 0u) {
		int rc = 0;
		@autoreleasepool {
			const auto *src = static_cast<const uint8_t *>([buf->mtl_buffer contents]);
			if (!src)
				rc = -EIO;
			else
				std::memcpy(static_cast<uint8_t *>(buf->cpu_ptr) + offset,
				            src + offset, bytes);
		}
		if (rc != 0)
			return rc;
	}

	macnv_metal_barrier_publish();
	return 0;
}

int macnv_metal_buf_sync_to_metal(macnv_metal_buf_t *buf, size_t offset, size_t bytes)
{
	if (!sync_range_valid(buf, offset, bytes))
		return -EINVAL;

	macnv_metal_barrier_acquire();

	if (!buf->is_zero_copy && bytes > 0u) {
		int rc = 0;
		@autoreleasepool {
			auto *dst = static_cast<uint8_t *>([buf->mtl_buffer contents]);
			if (!dst)
				rc = -EIO;
			else
				std::memcpy(dst + offset,
				            static_cast<const uint8_t *>(buf->cpu_ptr) + offset,
				            bytes);
		}
		if (rc != 0)
			return rc;
	}
	return 0;
}

int macnv_metal_ring_create_for_buf(macnv_metal_buf_t *buf, uint32_t slot_count, size_t slot_stride,
                                    macnv_metal_ring_t **out_ring)
{
	if (!buf || !out_ring)
		return -EINVAL;
	return macnv_metal_ring_create(slot_count, slot_stride, buf->size, &k_buf_ring_ops, buf,
	                               out_ring);
}

int macnv_metal_pipeline_compile_msl(macnv_metal_ctx_t *ctx, const char *msl_source,
                                     const char *fn_name, macnv_metal_pipeline_t **out_pipe,
                                     char *err_buf, size_t err_cap)
{
	if (err_buf && err_cap > 0u)
		err_buf[0] = '\0';
	if (!out_pipe)
		return -EINVAL;
	*out_pipe = nullptr;

	if (!ctx || !ctx->device || !msl_source || !fn_name) {
		write_err_msg(err_buf, err_cap, "invalid arguments to pipeline compile");
		return -EINVAL;
	}

	id<MTLComputePipelineState> pso = nil;
	int rc = 0;

	@autoreleasepool {
		NSString *ns_src = [NSString stringWithUTF8String:msl_source];
		NSString *ns_fn = [NSString stringWithUTF8String:fn_name];
		if (ns_src == nil || ns_fn == nil) {
			write_err_msg(err_buf, err_cap,
			              "invalid UTF-8 in MSL source or function name");
			return -EINVAL;
		}

		NSError *err = nil;
		id<MTLLibrary> lib = [ctx->device newLibraryWithSource:ns_src
							       options:nil
								 error:&err];
		if (lib == nil) {
			write_err_msg(err_buf, err_cap,
			              err != nil ? [[err localizedDescription] UTF8String]
			                         : "Metal library compilation failed");
			return -EINVAL;
		}

		id<MTLFunction> fn = [lib newFunctionWithName:ns_fn];
		[lib release];
		if (fn == nil) {
			write_err_msg(err_buf, err_cap, "MSL kernel function not found");
			return -ENOENT;
		}

		err = nil;
		pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
		[fn release];
		if (pso == nil) {
			write_err_msg(err_buf, err_cap,
			              err != nil ? [[err localizedDescription] UTF8String]
			                         : "Metal compute pipeline creation failed");
			rc = -EINVAL;
		}
	}
	if (rc != 0)
		return rc;

	auto *pipe = new (std::nothrow) macnv_metal_pipeline();
	if (!pipe) {
		@autoreleasepool {
			[pso release];
		}
		return -ENOMEM;
	}

	pipe->pso = pso;
	*out_pipe = pipe;
	return 0;
}

void macnv_metal_pipeline_destroy(macnv_metal_pipeline_t *pipe)
{
	if (!pipe)
		return;

	@autoreleasepool {
		[pipe->pso release];
		pipe->pso = nil;
	}
	delete pipe;
}

int macnv_metal_dispatch_1d(macnv_metal_ctx_t *ctx, macnv_metal_pipeline_t *pipe,
                            macnv_metal_buf_t *buf, size_t byte_offset, const void *const_bytes,
                            size_t const_len, uint32_t thread_count, bool wait_completed)
{
	if (!ctx || !ctx->queue || !pipe || !pipe->pso || !buf || !buf->mtl_buffer)
		return -EINVAL;
	if (thread_count == 0u || byte_offset >= buf->size || (byte_offset & 3u) != 0u)
		return -EINVAL;
	if ((const_len > 0u && !const_bytes) || const_len > kMaxConstBytes)
		return -EINVAL;

	int rc = 0;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		if (enc == nil)
			return -ENOMEM;

		[enc setComputePipelineState:pipe->pso];
		[enc setBuffer:buf->mtl_buffer
			 offset:static_cast<NSUInteger>(byte_offset)
			atIndex:0];
		if (const_len > 0u)
			[enc setBytes:const_bytes
				 length:static_cast<NSUInteger>(const_len)
				atIndex:1];

		NSUInteger max_tg = [pipe->pso maxTotalThreadsPerThreadgroup];
		if (max_tg == 0u)
			max_tg = 1u;
		NSUInteger tc = static_cast<NSUInteger>(thread_count);
		NSUInteger tg = tc < max_tg ? tc : max_tg;

		[enc dispatchThreads:MTLSizeMake(tc, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
		[enc endEncoding];
		if (!wait_completed) {
			/*
			 * buf_destroy() waits for this handler before releasing the backing memory.
			 * The handler only touches the group, which the copied block retains, never
			 * the buffer.
			 */
			dispatch_group_t group = buf->inflight;
			dispatch_group_enter(group);
			[cb addCompletedHandler:^(id<MTLCommandBuffer>) {
			  dispatch_group_leave(group);
			}];
		}
		[cb commit];

		if (wait_completed) {
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted)
				rc = -EIO;
		}
	}
	return rc;
}

int macnv_metal_queue_wait_idle(macnv_metal_ctx_t *ctx)
{
	if (!ctx || !ctx->queue)
		return -EINVAL;

	int rc = 0;
	@autoreleasepool {
		id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
		if (cb == nil)
			return -ENOMEM;

		[cb commit];
		[cb waitUntilCompleted];
		if ([cb status] != MTLCommandBufferStatusCompleted)
			rc = -EIO;
	}
	return rc;
}

} /* extern "C" */
