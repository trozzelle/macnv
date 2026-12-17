/*
 * macnv_wsi_metal.mm (SPDX-License-Identifier: MIT)
 *
 * Objective-C++ (manual retain/release, -fno-objc-arc) implementation of
 * libmacnv_wsi_metal.dylib — presents swapchain images that live in
 * 16 KiB-aligned macnv slabs on a CAMetalLayer. Each image is wrapped by
 * libmacnv_metal as an MTLBuffer and exposed as a linear MTLTexture, so no
 * pixel is copied on the CPU. A dedicated worker thread waits on the
 * producer fence, then blits the image into the layer's next drawable (or
 * draws a fullscreen textured quad when size or format differ).
 *
 * Links Metal, QuartzCore, CoreGraphics, Foundation and libmacnv_metal.dylib.
 */

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include "macnv/metal.h"
#include "macnv/wsi_metal.h"

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

static_assert(MACNV_WSI_METAL_ABI_VERSION == 1u, "ABI version changed");

/* The telemetry object is read by external tools: its layout is part of the public contract and
 * must be identical on arm64 and x86_64. */
static_assert(alignof(macnv_wsi_stats_shm) == 8u, "stats shm alignment");
static_assert(offsetof(macnv_wsi_stats_shm, magic) == 0u, "stats shm magic offset");
static_assert(offsetof(macnv_wsi_stats_shm, version) == 4u, "stats shm version offset");
static_assert(offsetof(macnv_wsi_stats_shm, pid) == 8u, "stats shm pid offset");
static_assert(offsetof(macnv_wsi_stats_shm, generation) == 12u, "stats shm generation offset");
static_assert(offsetof(macnv_wsi_stats_shm, width) == 16u, "stats shm width offset");
static_assert(offsetof(macnv_wsi_stats_shm, height) == 20u, "stats shm height offset");
static_assert(offsetof(macnv_wsi_stats_shm, present_mode) == 24u, "stats shm mode offset");
static_assert(offsetof(macnv_wsi_stats_shm, ring_size) == 28u, "stats shm ring_size offset");
static_assert(offsetof(macnv_wsi_stats_shm, frames_presented) == 32u, "stats shm presented");
static_assert(offsetof(macnv_wsi_stats_shm, frames_dropped) == 40u, "stats shm dropped");
static_assert(offsetof(macnv_wsi_stats_shm, fence_timeouts) == 48u, "stats shm timeouts");
static_assert(offsetof(macnv_wsi_stats_shm, drawable_misses) == 56u, "stats shm misses");
static_assert(offsetof(macnv_wsi_stats_shm, last_present_ns) == 64u, "stats shm last present");
static_assert(offsetof(macnv_wsi_stats_shm, reserved) == 72u, "stats shm reserved offset");
static_assert(offsetof(macnv_wsi_stats_shm, present_ts_ns) == 128u, "stats shm header size");
static_assert(sizeof(macnv_wsi_stats_shm) == 8320u, "stats shm size");
static_assert(sizeof(macnv_wsi_stats_shm) <= 16384u, "stats shm must fit one 16 KiB page");
static_assert(MACNV_WSI_STATS_RING == 1024u, "stats ring size");

namespace
{

constexpr uint64_t kFenceTimeoutNs = 2000000000ull;

/* Largest 2D texture edge every supported GPU is guaranteed to accept; larger images are refused. */
constexpr uint32_t kMaxTextureDim = 16384u;

const char *const kQuadMsl = "#include <metal_stdlib>\n"
			     "using namespace metal;\n"
			     "struct VOut { float4 pos [[position]]; float2 uv; };\n"
			     "vertex VOut wsi_quad_vs(uint vid [[vertex_id]]) {\n"
			     "    float2 p = float2((vid << 1) & 2, vid & 2);\n"
			     "    VOut o;\n"
			     "    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);\n"
			     "    o.uv = float2(p.x, 1.0 - p.y);\n"
			     "    return o;\n"
			     "}\n"
			     "fragment float4 wsi_quad_fs(VOut in [[stage_in]],\n"
			     "                            texture2d<float> tex [[texture(0)]]) {\n"
			     "    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
			     "    return tex.sample(s, in.uv);\n"
			     "}\n";

struct format_info {
	MTLPixelFormat image_fmt; /* format of the image texture */
	MTLPixelFormat layer_fmt; /* format CAMetalLayer must be given */
	uint32_t bpp;
};

bool lookup_format(uint32_t vk_format, format_info *out)
{
	switch (vk_format) {
	case MACNV_WSI_FMT_B8G8R8A8_UNORM:
		*out = {MTLPixelFormatBGRA8Unorm, MTLPixelFormatBGRA8Unorm, 4u};
		return true;
	case MACNV_WSI_FMT_B8G8R8A8_SRGB:
		*out = {MTLPixelFormatBGRA8Unorm_sRGB, MTLPixelFormatBGRA8Unorm_sRGB, 4u};
		return true;
	/* CAMetalLayer has no RGBA8 formats; those images take the render pass. */
	case MACNV_WSI_FMT_R8G8B8A8_UNORM:
		*out = {MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm, 4u};
		return true;
	case MACNV_WSI_FMT_R8G8B8A8_SRGB:
		*out = {MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatBGRA8Unorm_sRGB, 4u};
		return true;
	case MACNV_WSI_FMT_A2B10G10R10_UNORM:
		*out = {MTLPixelFormatRGB10A2Unorm, MTLPixelFormatRGB10A2Unorm, 4u};
		return true;
	case MACNV_WSI_FMT_R16G16B16A16_SFLOAT:
		*out = {MTLPixelFormatRGBA16Float, MTLPixelFormatRGBA16Float, 8u};
		return true;
	default:
		return false;
	}
}

bool is_metal_layer(const void *p)
{
	if (!p)
		return false;
	return [static_cast<id>(const_cast<void *>(p)) isKindOfClass:[CAMetalLayer class]];
}

struct image_slot {
	macnv_metal_buf_t *buf;
	id<MTLTexture> tex;
	bool staged;            /* texture is refreshed from the staged buffer */
	const void *staged_src; /* staged buffer contents */
	size_t sync_bytes;      /* bytes_per_row * height */
	uint32_t bytes_per_row;
};

struct frame {
	uint32_t idx;
	uint64_t token;
};

} /* namespace */

struct macnv_wsi_metal {
	macnv_metal_ctx_t *ctx;
	CAMetalLayer *layer;
	id<MTLRenderPipelineState> quad_pso;

	macnv_wsi_wait_fence_fn wait_fn;
	macnv_wsi_release_image_fn release_fn;
	void *cb_ctx;

	uint32_t mode;
	uint32_t image_count;
	uint32_t width;
	uint32_t height;
	MTLPixelFormat image_fmt;
	MTLPixelFormat layer_fmt;
	bool all_zero_copy;
	image_slot slots[MACNV_WSI_METAL_MAX_IMAGES];

	/* Present queue. FIFO/IMMEDIATE: ring[head..head+count). MAILBOX: ring[0] when count == 1. */
	pthread_mutex_t mu;
	pthread_cond_t cv_work;
	pthread_cond_t cv_space;
	frame ring[MACNV_WSI_METAL_MAX_IMAGES];
	uint32_t head;
	uint32_t count;
	uint32_t present_waiters = 0; /* producers inside present(); guarded by mu */
	bool stopping;
	bool sync_inited;
	bool worker_started;
	pthread_t worker;
	macnv_wsi_metal
		*next_active; /* registry link of presenters bound to a layer (g_active_mu) */
	bool stats_attached = false; /* counted in g_stats_refs (g_active_mu) */

	std::atomic<uint32_t> inflight;
	std::atomic<uint64_t> frames_enqueued;
	std::atomic<uint64_t> frames_presented;
	std::atomic<uint64_t> frames_dropped;
	std::atomic<uint64_t> fence_timeouts;
	std::atomic<uint64_t> drawable_misses;
};

namespace
{

/*
 * Process-wide telemetry object (see wsi_metal.h). g_stats_refs counts every live presenter and,
 * with g_stats_name, is guarded by g_active_mu. g_stats_shm is only written while holding both
 * g_active_mu and g_stats_publish_mu; every publisher reads it and writes through it under
 * g_stats_publish_mu, so unmapping after clearing it cannot race a publisher.
 */
pthread_mutex_t g_stats_publish_mu = PTHREAD_MUTEX_INITIALIZER;
macnv_wsi_stats_shm *g_stats_shm = nullptr;
int g_stats_refs = 0;
char g_stats_name[32];

uint64_t monotonic_ns()
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

/* One frame reached the layer. */
void stats_note_presented()
{
	const uint64_t now = monotonic_ns();

	pthread_mutex_lock(&g_stats_publish_mu);
	if (macnv_wsi_stats_shm *s = g_stats_shm) {
		const uint64_t n = __atomic_load_n(&s->frames_presented, __ATOMIC_RELAXED);
		__atomic_store_n(&s->present_ts_ns[n % MACNV_WSI_STATS_RING], now,
		                 __ATOMIC_RELAXED);
		__atomic_store_n(&s->last_present_ns, now, __ATOMIC_RELAXED);
		__atomic_store_n(&s->frames_presented, n + 1u, __ATOMIC_RELEASE);
	}
	pthread_mutex_unlock(&g_stats_publish_mu);
}

/* Count one dropped frame, fence timeout or drawable miss. */
void stats_bump(uint64_t macnv_wsi_stats_shm::*counter)
{
	pthread_mutex_lock(&g_stats_publish_mu);
	if (macnv_wsi_stats_shm *s = g_stats_shm)
		__atomic_fetch_add(&(s->*counter), 1u, __ATOMIC_RELAXED);
	pthread_mutex_unlock(&g_stats_publish_mu);
}

void release_frame(macnv_wsi_metal *wsi, uint32_t idx)
{
	wsi->release_fn(wsi->cb_ctx, idx);
}

/* Encode the copy of one image into the drawable. Returns false if nothing could be encoded. */
bool encode_present(macnv_wsi_metal *wsi, id<MTLCommandBuffer> cmd, id<MTLTexture> src,
                    id<MTLTexture> dst)
{
	const bool same = [dst width] == [src width] && [dst height] == [src height] &&
	                  [dst pixelFormat] == [src pixelFormat];
	if (same) {
		id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
		if (blit == nil)
			return false;
		[blit copyFromTexture:src
			      sourceSlice:0
			      sourceLevel:0
			     sourceOrigin:MTLOriginMake(0, 0, 0)
			       sourceSize:MTLSizeMake([src width], [src height], 1)
				toTexture:dst
			 destinationSlice:0
			 destinationLevel:0
			destinationOrigin:MTLOriginMake(0, 0, 0)];
		[blit endEncoding];
		return true;
	}

	if ([dst pixelFormat] != wsi->layer_fmt)
		return false;
	MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = dst;
	rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:rp];
	if (enc == nil)
		return false;
	[enc setRenderPipelineState:wsi->quad_pso];
	[enc setFragmentTexture:src atIndex:0];
	[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[enc endEncoding];
	return true;
}

void process_frame(macnv_wsi_metal *wsi, const frame &f)
{
	if (wsi->wait_fn && wsi->wait_fn(wsi->cb_ctx, f.token, kFenceTimeoutNs) != 0) {
		wsi->fence_timeouts.fetch_add(1u, std::memory_order_relaxed);
		stats_bump(&macnv_wsi_stats_shm::fence_timeouts);
		release_frame(wsi, f.idx);
		return;
	}

	image_slot &slot = wsi->slots[f.idx];
	bool submitted = false;

	@autoreleasepool {
		if (macnv_metal_buf_sync_to_metal(slot.buf, 0, slot.sync_bytes) == 0) {
			if (slot.staged) {
				[slot.tex
					replaceRegion:MTLRegionMake2D(0, 0, wsi->width, wsi->height)
					  mipmapLevel:0
					    withBytes:slot.staged_src
					  bytesPerRow:slot.bytes_per_row];
			}

			id<CAMetalDrawable> drawable = [wsi->layer nextDrawable];
			if (drawable != nil) {
				id<MTLCommandQueue> queue = static_cast<id<MTLCommandQueue>>(
					macnv_metal_ctx_mtl_queue(wsi->ctx));
				id<MTLCommandBuffer> cmd = [queue commandBuffer];
				if (cmd != nil &&
				    encode_present(wsi, cmd, slot.tex, [drawable texture])) {
					const uint32_t idx = f.idx;
					wsi->inflight.fetch_add(1u, std::memory_order_acq_rel);
					[cmd presentDrawable:drawable];
					[cmd addCompletedHandler:^(id<MTLCommandBuffer> done) {
					  if ([done status] == MTLCommandBufferStatusCompleted) {
						  wsi->frames_presented.fetch_add(
							  1u, std::memory_order_relaxed);
						  stats_note_presented();
					  } else {
						  wsi->drawable_misses.fetch_add(
							  1u, std::memory_order_relaxed);
						  stats_bump(&macnv_wsi_stats_shm::drawable_misses);
					  }
					  release_frame(wsi, idx);
					  /* Last access to wsi: destroy polls this counter. */
					  wsi->inflight.fetch_sub(1u, std::memory_order_acq_rel);
					}];
					[cmd commit];
					submitted = true;
				}
			} else {
				wsi->drawable_misses.fetch_add(1u, std::memory_order_relaxed);
				stats_bump(&macnv_wsi_stats_shm::drawable_misses);
				release_frame(wsi, f.idx);
				return;
			}
		}
	}

	if (!submitted) {
		wsi->drawable_misses.fetch_add(1u, std::memory_order_relaxed);
		stats_bump(&macnv_wsi_stats_shm::drawable_misses);
		release_frame(wsi, f.idx);
	}
}

void *worker_main(void *arg)
{
	auto *wsi = static_cast<macnv_wsi_metal *>(arg);

	for (;;) {
		frame f;

		pthread_mutex_lock(&wsi->mu);
		while (!wsi->stopping && wsi->count == 0u)
			pthread_cond_wait(&wsi->cv_work, &wsi->mu);
		if (wsi->stopping) {
			pthread_mutex_unlock(&wsi->mu);
			break;
		}
		f = wsi->ring[wsi->head];
		wsi->head = (wsi->head + 1u) % MACNV_WSI_METAL_MAX_IMAGES;
		wsi->count--;
		pthread_cond_signal(&wsi->cv_space);
		pthread_mutex_unlock(&wsi->mu);

		process_frame(wsi, f);
	}
	return nullptr;
}

id<MTLRenderPipelineState> build_quad_pipeline(id<MTLDevice> device, MTLPixelFormat fmt)
{
	id<MTLRenderPipelineState> pso = nil;
	@autoreleasepool {
		NSError *err = nil;
		NSString *src = [NSString stringWithUTF8String:kQuadMsl];
		id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
		if (lib == nil)
			return nil;
		id<MTLFunction> vs = [lib newFunctionWithName:@"wsi_quad_vs"];
		id<MTLFunction> fs = [lib newFunctionWithName:@"wsi_quad_fs"];
		if (vs != nil && fs != nil) {
			MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
			d.vertexFunction = vs;
			d.fragmentFunction = fs;
			d.colorAttachments[0].pixelFormat = fmt;
			pso = [device newRenderPipelineStateWithDescriptor:d error:&err];
			[d release];
		}
		[vs release];
		[fs release];
		[lib release];
	}
	return pso;
}

/*
 * Presenters that currently drive a CAMetalLayer. A layer serves one presenter
 * at a time, so create() retires whichever presenter it finds bound to the
 * layer before reconfiguring it. The list is intrusive (next_active), so
 * registering cannot fail. Callers serialize create() for one layer and the
 * destruction of the presenter it retires, as swapchain re-creation requires.
 */
pthread_mutex_t g_active_mu = PTHREAD_MUTEX_INITIALIZER;
macnv_wsi_metal *g_active_head = nullptr;

void registry_add(macnv_wsi_metal *wsi)
{
	pthread_mutex_lock(&g_active_mu);
	wsi->next_active = g_active_head;
	g_active_head = wsi;
	pthread_mutex_unlock(&g_active_mu);
}

/* No-op when wsi is not registered. */
void registry_remove(macnv_wsi_metal *wsi)
{
	pthread_mutex_lock(&g_active_mu);
	for (macnv_wsi_metal **pp = &g_active_head; *pp; pp = &(*pp)->next_active) {
		if (*pp == wsi) {
			*pp = wsi->next_active;
			wsi->next_active = nullptr;
			break;
		}
	}
	pthread_mutex_unlock(&g_active_mu);
}

/* Map a fresh telemetry object for this process; null when it is disabled or unavailable. g_active_mu held. */
macnv_wsi_stats_shm *stats_map_new()
{
	const char *env = std::getenv("MACNV_WSI_STATS");
	if (env && std::strcmp(env, "0") == 0)
		return nullptr;

	const int pid = static_cast<int>(getpid());
	char name[sizeof(g_stats_name)];
	const int len = std::snprintf(name, sizeof(name), MACNV_WSI_STATS_SHM_FMT, pid);
	if (len <= 0 || static_cast<size_t>(len) >= sizeof(name))
		return nullptr;

	/* A leftover object of a previous process with this pid cannot be resized again. */
	(void)shm_unlink(name);
	const int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd < 0)
		return nullptr;
	void *p = MAP_FAILED;
	if (ftruncate(fd, static_cast<off_t>(sizeof(macnv_wsi_stats_shm))) == 0)
		p = mmap(nullptr, sizeof(macnv_wsi_stats_shm), PROT_READ | PROT_WRITE, MAP_SHARED,
		         fd, 0);
	close(fd);
	if (p == MAP_FAILED) {
		(void)shm_unlink(name);
		return nullptr;
	}

	auto *s = static_cast<macnv_wsi_stats_shm *>(p);
	std::memset(s, 0, sizeof(*s));
	s->version = MACNV_WSI_STATS_VERSION;
	s->pid = static_cast<uint32_t>(pid);
	s->ring_size = MACNV_WSI_STATS_RING;
	std::memcpy(g_stats_name, name, static_cast<size_t>(len) + 1u);
	return s;
}

/*
 * Publish the newest presenter's geometry in the telemetry object, creating the object when it is
 * the first presenter. Telemetry never fails a create. Must run once creation cannot fail.
 */
void stats_attach(macnv_wsi_metal *wsi)
{
	pthread_mutex_lock(&g_active_mu);
	const bool fresh = g_stats_shm == nullptr;
	macnv_wsi_stats_shm *s = fresh ? stats_map_new() : g_stats_shm;
	if (s) {
		pthread_mutex_lock(&g_stats_publish_mu);
		const uint32_t gen = __atomic_load_n(&s->generation, __ATOMIC_RELAXED);
		__atomic_store_n(&s->generation, gen + 1u, __ATOMIC_RELAXED);
		__atomic_thread_fence(__ATOMIC_RELEASE);
		__atomic_store_n(&s->width, wsi->width, __ATOMIC_RELAXED);
		__atomic_store_n(&s->height, wsi->height, __ATOMIC_RELAXED);
		__atomic_store_n(&s->present_mode, wsi->mode, __ATOMIC_RELAXED);
		__atomic_store_n(&s->generation, gen + 2u, __ATOMIC_RELEASE);
		if (fresh) {
			/* Readers see a valid object only once the header is complete. */
			__atomic_store_n(&s->magic, MACNV_WSI_STATS_MAGIC, __ATOMIC_RELEASE);
			g_stats_shm = s;
		}
		pthread_mutex_unlock(&g_stats_publish_mu);
	}
	g_stats_refs++;
	wsi->stats_attached = true;
	pthread_mutex_unlock(&g_active_mu);
}

/*
 * Drop wsi's reference; the last one unpublishes, unmaps and unlinks the object. Call only once no
 * worker or completion handler of wsi can publish any more (after quiesce()).
 */
void stats_detach(macnv_wsi_metal *wsi)
{
	pthread_mutex_lock(&g_active_mu);
	if (wsi->stats_attached) {
		wsi->stats_attached = false;
		if (--g_stats_refs == 0) {
			pthread_mutex_lock(&g_stats_publish_mu);
			macnv_wsi_stats_shm *s = g_stats_shm;
			g_stats_shm = nullptr;
			pthread_mutex_unlock(&g_stats_publish_mu);
			if (s) {
				(void)munmap(s, sizeof(*s));
				(void)shm_unlink(g_stats_name);
			}
		}
	}
	pthread_mutex_unlock(&g_active_mu);
}

macnv_wsi_metal *registry_find(CAMetalLayer *layer)
{
	macnv_wsi_metal *found = nullptr;

	pthread_mutex_lock(&g_active_mu);
	for (macnv_wsi_metal *p = g_active_head; p; p = p->next_active) {
		if (p->layer == layer) {
			found = p;
			break;
		}
	}
	pthread_mutex_unlock(&g_active_mu);
	return found;
}

/*
 * Block until every producer that entered present() has left it. The last
 * producer to leave a stopping presenter broadcasts cv_work.
 */
void drain_present_waiters(macnv_wsi_metal *wsi)
{
	pthread_mutex_lock(&wsi->mu);
	while (wsi->present_waiters > 0u)
		pthread_cond_wait(&wsi->cv_work, &wsi->mu);
	pthread_mutex_unlock(&wsi->mu);
}

/*
 * Retire a presenter without freeing it: reject new frames, release the
 * unstarted ones, join the worker, wait for every producer still inside
 * present() and for all in-flight GPU work, then unregister it. Idempotent.
 * Afterwards present() returns -ESHUTDOWN and get_stats() and destroy() keep
 * working until teardown() frees the presenter.
 */
void quiesce(macnv_wsi_metal *wsi)
{
	if (wsi->sync_inited) {
		frame dropped[MACNV_WSI_METAL_MAX_IMAGES];
		uint32_t n = 0;

		pthread_mutex_lock(&wsi->mu);
		wsi->stopping = true;
		while (wsi->count > 0u) {
			dropped[n++] = wsi->ring[wsi->head];
			wsi->head = (wsi->head + 1u) % MACNV_WSI_METAL_MAX_IMAGES;
			wsi->count--;
		}
		pthread_cond_broadcast(&wsi->cv_work);
		pthread_cond_broadcast(&wsi->cv_space);
		pthread_mutex_unlock(&wsi->mu);

		for (uint32_t i = 0; i < n; i++)
			release_frame(wsi, dropped[i].idx);

		if (wsi->worker_started) {
			pthread_join(wsi->worker, nullptr);
			wsi->worker_started = false;
		}
		drain_present_waiters(wsi);
	}

	/* The Metal queue and every completion handler must be done with wsi. */
	if (wsi->ctx)
		(void)macnv_metal_queue_wait_idle(wsi->ctx);
	while (wsi->inflight.load(std::memory_order_acquire) != 0u)
		usleep(200);

	registry_remove(wsi);
}

/* Retire every presenter still bound to layer (normally at most one). */
void quiesce_layer_presenters(CAMetalLayer *layer)
{
	while (macnv_wsi_metal *old = registry_find(layer))
		quiesce(old);
}

/* Strict reverse teardown; also used to unwind a partially built presenter. */
void teardown(macnv_wsi_metal *wsi)
{
	/* 1. Stop the worker, drain producers, wait for the Metal queue and completion handlers. */
	quiesce(wsi);
	stats_detach(wsi);

	/* 2. Release textures, pipeline and layer inside an autorelease pool. */
	@autoreleasepool {
		for (uint32_t i = 0; i < wsi->image_count; i++) {
			[wsi->slots[i].tex release];
			wsi->slots[i].tex = nil;
		}
		[wsi->quad_pso release];
		wsi->quad_pso = nil;
		[wsi->layer release];
		wsi->layer = nil;
	}

	/* 3. Buffers, then the context. */
	for (uint32_t i = 0; i < wsi->image_count; i++) {
		if (wsi->slots[i].buf) {
			(void)macnv_metal_buf_destroy(wsi->slots[i].buf);
			wsi->slots[i].buf = nullptr;
		}
	}
	if (wsi->ctx)
		macnv_metal_ctx_destroy(wsi->ctx);

	/* 4. Synchronization objects last: a producer that entered present() while the resources
	 * were being released has to be gone before they are destroyed. */
	if (wsi->sync_inited) {
		drain_present_waiters(wsi);
		pthread_cond_destroy(&wsi->cv_space);
		pthread_cond_destroy(&wsi->cv_work);
		pthread_mutex_destroy(&wsi->mu);
	}
	delete wsi;
}

int validate_images(const struct macnv_wsi_image_desc *images, uint32_t image_count,
                    format_info *fmt_out)
{
	if (!images || image_count == 0u || image_count > MACNV_WSI_METAL_MAX_IMAGES)
		return -EINVAL;

	if (!lookup_format(images[0].vk_format, fmt_out))
		return -EINVAL;

	const long host_ps = sysconf(_SC_PAGESIZE);
	const uintptr_t page_mask = host_ps > 0
	                                    ? static_cast<uintptr_t>(host_ps) - 1u
	                                    : static_cast<uintptr_t>(MACNV_METAL_PAGE_SIZE - 1u);

	for (uint32_t i = 0; i < image_count; i++) {
		const struct macnv_wsi_image_desc &img = images[i];

		if (img.width == 0u || img.height == 0u || img.bytes_per_row == 0u)
			return -EINVAL;
		if (img.width > kMaxTextureDim || img.height > kMaxTextureDim)
			return -EINVAL;
		if (img.vk_format != images[0].vk_format || img.width != images[0].width ||
		    img.height != images[0].height)
			return -EINVAL;
		if (!img.cpu_ptr || (reinterpret_cast<uintptr_t>(img.cpu_ptr) & page_mask) != 0u)
			return -EINVAL;
		if (img.map_size == 0u || (static_cast<uintptr_t>(img.map_size) & page_mask) != 0u)
			return -EINVAL;
		if (static_cast<uint64_t>(img.bytes_per_row) <
		    static_cast<uint64_t>(img.width) * fmt_out->bpp)
			return -EINVAL;
		if (img.map_size < static_cast<size_t>(img.bytes_per_row) * img.height)
			return -EINVAL;
	}
	return 0;
}

} /* namespace */

extern "C" {

uint32_t macnv_wsi_metal_abi_version(void)
{
	return MACNV_WSI_METAL_ABI_VERSION;
}

int macnv_wsi_metal_query_layer_extent(const void *ca_metal_layer, uint32_t *width_out,
                                       uint32_t *height_out, float *scale_out)
{
	if (!width_out || !height_out || !is_metal_layer(ca_metal_layer))
		return -EINVAL;

	@autoreleasepool {
		CAMetalLayer *layer =
			static_cast<CAMetalLayer *>(const_cast<void *>(ca_metal_layer));
		const CGFloat scale = [layer contentsScale];
		const CGSize bounds = layer.bounds.size;
		const CGSize size =
			(bounds.width <= 0 || bounds.height <= 0)
				? layer.drawableSize
				: CGSizeMake(bounds.width * scale, bounds.height * scale);
		*width_out = size.width >= 1.0 ? static_cast<uint32_t>(size.width) : 0u;
		*height_out = size.height >= 1.0 ? static_cast<uint32_t>(size.height) : 0u;
		if (scale_out)
			*scale_out = static_cast<float>(scale);
	}
	return 0;
}

int macnv_wsi_metal_create(const void *ca_metal_layer, const struct macnv_wsi_image_desc *images,
                           uint32_t image_count, uint32_t present_mode,
                           macnv_wsi_wait_fence_fn wait_fn, macnv_wsi_release_image_fn release_fn,
                           void *cb_ctx, struct macnv_wsi_metal **out_wsi)
{
	if (!out_wsi)
		return -EINVAL;
	*out_wsi = nullptr;

	if (!release_fn || present_mode > MACNV_WSI_PRESENT_IMMEDIATE ||
	    !is_metal_layer(ca_metal_layer))
		return -EINVAL;

	CAMetalLayer *const layer = static_cast<CAMetalLayer *>(const_cast<void *>(ca_metal_layer));

	format_info fmt;
	int rc = validate_images(images, image_count, &fmt);
	if (rc != 0)
		return rc;

	auto *wsi = new (std::nothrow) macnv_wsi_metal();
	if (!wsi)
		return -ENOMEM;

	wsi->wait_fn = wait_fn;
	wsi->release_fn = release_fn;
	wsi->cb_ctx = cb_ctx;
	wsi->mode = present_mode;
	wsi->width = images[0].width;
	wsi->height = images[0].height;
	wsi->image_fmt = fmt.image_fmt;
	wsi->layer_fmt = fmt.layer_fmt;
	wsi->all_zero_copy = true;
	wsi->inflight.store(0u);
	wsi->frames_enqueued.store(0u);
	wsi->frames_presented.store(0u);
	wsi->frames_dropped.store(0u);
	wsi->fence_timeouts.store(0u);
	wsi->drawable_misses.store(0u);

	rc = macnv_metal_ctx_create(&wsi->ctx);
	if (rc != 0) {
		wsi->ctx = nullptr;
		delete wsi;
		return rc;
	}

	const char *allow_staged = std::getenv("MACNV_WSI_ALLOW_STAGED");
	const uint32_t wrap_flags = (allow_staged && std::strcmp(allow_staged, "1") == 0)
	                                    ? MACNV_METAL_FLAG_ALLOW_STAGED
	                                    : MACNV_METAL_FLAG_ZERO_COPY_ONLY;

	id<MTLDevice> device = static_cast<id<MTLDevice>>(macnv_metal_ctx_mtl_device(wsi->ctx));
	const NSUInteger align = [device minimumLinearTextureAlignmentForPixelFormat:fmt.image_fmt];
	CGColorSpaceRef srgb = nullptr;

	/* image_count is only advanced as slots are populated so teardown stays exact. */
	for (uint32_t i = 0; i < image_count; i++) {
		const struct macnv_wsi_image_desc &img = images[i];
		image_slot &slot = wsi->slots[i];
		struct macnv_metal_buf_info info;

		rc = macnv_metal_buf_wrap(wsi->ctx, img.cpu_ptr, 0, img.map_size, wrap_flags,
		                          nullptr, nullptr, &slot.buf);
		if (rc != 0)
			goto fail;
		wsi->image_count = i + 1u;

		slot.bytes_per_row = img.bytes_per_row;
		slot.sync_bytes = static_cast<size_t>(img.bytes_per_row) * img.height;

		rc = macnv_metal_buf_get_info(slot.buf, &info);
		if (rc != 0)
			goto fail;

		@autoreleasepool {
			id<MTLBuffer> mb = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			MTLTextureDescriptor *desc = [MTLTextureDescriptor
				texture2DDescriptorWithPixelFormat:fmt.image_fmt
							     width:img.width
							    height:img.height
							 mipmapped:NO];
			desc.usage = MTLTextureUsageShaderRead;
			desc.storageMode = MTLStorageModeShared;

			const bool aligned = (align == 0u) || (img.bytes_per_row % align == 0u);
			if (info.is_zero_copy) {
				if (!aligned) {
					rc = -EINVAL;
				} else {
					slot.tex = [mb newTextureWithDescriptor:desc
									 offset:0
								    bytesPerRow:img.bytes_per_row];
					if (slot.tex == nil)
						rc = -EIO;
				}
			} else {
				slot.staged = true;
				slot.staged_src = [mb contents];
				slot.tex = [device newTextureWithDescriptor:desc];
				if (slot.tex == nil || slot.staged_src == nullptr)
					rc = -EIO;
				wsi->all_zero_copy = false;
			}
		}
		if (rc != 0)
			goto fail;
	}

	wsi->quad_pso = build_quad_pipeline(device, fmt.layer_fmt);
	if (wsi->quad_pso == nil) {
		rc = -EIO;
		goto fail;
	}

	if (pthread_mutex_init(&wsi->mu, nullptr) != 0) {
		rc = -ENOMEM;
		goto fail;
	}
	if (pthread_cond_init(&wsi->cv_work, nullptr) != 0) {
		pthread_mutex_destroy(&wsi->mu);
		rc = -ENOMEM;
		goto fail;
	}
	if (pthread_cond_init(&wsi->cv_space, nullptr) != 0) {
		pthread_cond_destroy(&wsi->cv_work);
		pthread_mutex_destroy(&wsi->mu);
		rc = -ENOMEM;
		goto fail;
	}
	wsi->sync_inited = true;

	srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
	if (!srgb) {
		rc = -ENOMEM;
		goto fail;
	}

	/* Only retain the layer here: its properties stay as the caller left them until nothing
	 * below can fail. */
	[layer retain];
	wsi->layer = layer;

	if (pthread_create(&wsi->worker, nullptr, worker_main, wsi) != 0) {
		rc = -EAGAIN;
		goto fail;
	}
	wsi->worker_started = true;

	/* Creation succeeds from here on. The new worker idles until the first present(), so any
	 * presenter still driving this layer is retired before the layer is reconfigured. */
	quiesce_layer_presenters(layer);

	@autoreleasepool {
		if (layer.device != device)
			layer.device = device;
		layer.pixelFormat = fmt.layer_fmt;
		layer.drawableSize = CGSizeMake(wsi->width, wsi->height);
		layer.opaque = YES;
		layer.colorspace = srgb;
		layer.framebufferOnly = NO;
		layer.displaySyncEnabled = (present_mode == MACNV_WSI_PRESENT_IMMEDIATE) ? NO : YES;
		layer.allowsNextDrawableTimeout = YES;
	}

	CGColorSpaceRelease(srgb);
	stats_attach(wsi);
	registry_add(wsi);
	*out_wsi = wsi;
	return 0;

fail:
	CGColorSpaceRelease(srgb);
	teardown(wsi);
	return rc;
}

int macnv_wsi_metal_present(struct macnv_wsi_metal *wsi, uint32_t image_index, uint64_t fence_token)
{
	if (!wsi || image_index >= wsi->image_count)
		return -EINVAL;

	bool dropped = false;
	uint32_t dropped_idx = 0;

	pthread_mutex_lock(&wsi->mu);
	if (wsi->mode == MACNV_WSI_PRESENT_MAILBOX) {
		if (wsi->stopping) {
			pthread_mutex_unlock(&wsi->mu);
			return -ESHUTDOWN;
		}
		if (wsi->count == 1u) {
			dropped = true;
			dropped_idx = wsi->ring[wsi->head].idx;
			/* release_fn runs after the unlock; teardown waits for this producer. */
			wsi->present_waiters++;
		} else {
			wsi->count = 1u;
		}
		wsi->ring[wsi->head] = {image_index, fence_token};
	} else {
		/* teardown frees wsi only once every producer has left this wait. */
		wsi->present_waiters++;
		while (!wsi->stopping && wsi->count == wsi->image_count)
			pthread_cond_wait(&wsi->cv_space, &wsi->mu);
		wsi->present_waiters--;
		if (wsi->stopping) {
			/* The last producer out wakes the teardown waiting for the drain. */
			if (wsi->present_waiters == 0u)
				pthread_cond_broadcast(&wsi->cv_work);
			pthread_mutex_unlock(&wsi->mu);
			return -ESHUTDOWN;
		}
		wsi->ring[(wsi->head + wsi->count) % MACNV_WSI_METAL_MAX_IMAGES] = {image_index,
		                                                                    fence_token};
		wsi->count++;
	}
	wsi->frames_enqueued.fetch_add(1u, std::memory_order_relaxed);
	if (dropped) {
		wsi->frames_dropped.fetch_add(1u, std::memory_order_relaxed);
		stats_bump(&macnv_wsi_stats_shm::frames_dropped);
	}
	pthread_cond_signal(&wsi->cv_work);
	pthread_mutex_unlock(&wsi->mu);

	if (dropped) {
		release_frame(wsi, dropped_idx);

		pthread_mutex_lock(&wsi->mu);
		wsi->present_waiters--;
		if (wsi->stopping && wsi->present_waiters == 0u)
			pthread_cond_broadcast(&wsi->cv_work);
		pthread_mutex_unlock(&wsi->mu);
	}
	return 0;
}

int macnv_wsi_metal_get_stats(const struct macnv_wsi_metal *wsi, struct macnv_wsi_stats *out)
{
	if (!wsi || !out)
		return -EINVAL;

	out->frames_enqueued = wsi->frames_enqueued.load(std::memory_order_relaxed);
	out->frames_presented = wsi->frames_presented.load(std::memory_order_relaxed);
	out->frames_dropped = wsi->frames_dropped.load(std::memory_order_relaxed);
	out->fence_timeouts = wsi->fence_timeouts.load(std::memory_order_relaxed);
	out->drawable_misses = wsi->drawable_misses.load(std::memory_order_relaxed);
	out->all_zero_copy = wsi->all_zero_copy;
	return 0;
}

void macnv_wsi_metal_destroy(struct macnv_wsi_metal *wsi)
{
	if (!wsi)
		return;
	teardown(wsi);
}

} /* extern "C" */
