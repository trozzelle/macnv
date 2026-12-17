/*
 * macnv/wsi_metal.h — Pure-C11 public ABI for libmacnv_wsi_metal.dylib.
 *
 * SPDX-License-Identifier: MIT
 *
 * Zero-copy CAMetalLayer presenter for Vulkan swapchain staging images backed
 * by page-aligned macnv DART slabs. Each swapchain image is wrapped as a
 * linear MTLTexture over the slab (no CPU copy), and a dedicated worker thread
 * waits on the producer's fence, then blits (or, when size/format differ,
 * draws) the image into the layer's next drawable.
 *
 * Formats use VkFormat numeric values so a Vulkan WSI layer can forward them
 * unchanged; no Vulkan, Objective-C, or Metal header is needed to include
 * this file. The CAMetalLayer is passed as an opaque pointer.
 *
 * Error convention: 0 on success, negative POSIX errno on failure.
 */
#ifndef MACNV_WSI_METAL_H
#define MACNV_WSI_METAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MACNV_WSI_METAL_ABI_VERSION 1u

#define MACNV_WSI_METAL_MAX_IMAGES 16u

enum macnv_wsi_present_mode {
	/* Every frame is shown in order; vsync-locked. */
	MACNV_WSI_PRESENT_FIFO = 0,
	/* Vsync-locked; only the newest not-yet-started frame is kept. */
	MACNV_WSI_PRESENT_MAILBOX = 1,
	/* Every frame is shown in order; not vsync-locked. */
	MACNV_WSI_PRESENT_IMMEDIATE = 2,
};

/* Supported formats (values match VkFormat). */
enum macnv_wsi_format {
	MACNV_WSI_FMT_R8G8B8A8_UNORM = 37,
	MACNV_WSI_FMT_R8G8B8A8_SRGB = 43,
	MACNV_WSI_FMT_B8G8R8A8_UNORM = 44,
	MACNV_WSI_FMT_B8G8R8A8_SRGB = 50,
	MACNV_WSI_FMT_A2B10G10R10_UNORM = 64,
	MACNV_WSI_FMT_R16G16B16A16_SFLOAT = 97,
};

/*
 * One swapchain image backed by a slab. Align cpu_ptr and map_size to the host page
 * size (sysconf(_SC_PAGESIZE): 16 KiB on native arm64, 4 KiB on x86_64 under Rosetta 2).
 * bytes_per_row must be 256-byte aligned and >= width * bpp, and
 * map_size >= (size_t)bytes_per_row * height. All images of one presenter must
 * share width, height, and vk_format; width and height are in [1, 16384].
 */
struct macnv_wsi_image_desc {
	void *cpu_ptr;
	size_t map_size;
	uint32_t width;
	uint32_t height;
	uint32_t bytes_per_row;
	uint32_t vk_format;
};

struct macnv_wsi_stats {
	uint64_t frames_enqueued;  /* accepted by present() */
	uint64_t frames_presented; /* completed on the GPU and handed to the layer */
	uint64_t frames_dropped;   /* superseded in MAILBOX mode before pickup */
	uint64_t fence_timeouts;   /* wait_fn reported a non-zero result */
	uint64_t drawable_misses;  /* frame skipped: no drawable or submission failure */
	bool all_zero_copy;        /* every image is a linear texture over its slab */
};

/*
 * Process-wide frame telemetry. While at least one presenter exists, the
 * library publishes a RAM-backed POSIX shared-memory object named
 * MACNV_WSI_STATS_SHM_FMT (formatted with the process id) that external tools
 * can map read-only to observe presented frame counts and timestamps without
 * any disk I/O or cooperation from the presenting thread. The object is
 * unlinked when the last presenter is destroyed; if the process is killed
 * without destroying its presenters, /macnv_wsi_<pid> persists until that pid
 * is reused by another presenting process or reboot, so external readers should
 * verify that pid is still alive. Setting MACNV_WSI_STATS=0 in the environment
 * while no presenter exists disables it; creation also continues silently if
 * the object cannot be created.
 *
 * The layout is fixed-width and identical on arm64 and x86_64. The counters
 * cover every presenter of the process. Timestamps are CLOCK_MONOTONIC
 * nanoseconds.
 *
 * Ring reader protocol: frames_presented is stored with release semantics after
 * present_ts_ns[(frames_presented - 1) % ring_size] has been written. A reader
 * loads frames_presented with acquire semantics, copies the desired range from
 * present_ts_ns[], issues an acquire fence, reloads frames_presented as n2, and
 * discards any copied entries at indices <= n2 - ring_size (when n2 >= ring_size)
 * so an in-flight overwrite of the oldest slot cannot mix a newer timestamp in.
 *
 * Header seqlock protocol: generation is even while the header is stable and
 * odd while width, height, and present_mode are being rewritten; it advances by
 * 2 every time a presenter is created. A reader loads generation with acquire
 * semantics and retries while odd, reads width, height, and present_mode,
 * issues an acquire fence, reloads generation, and retries if it changed.
 */
#define MACNV_WSI_STATS_MAGIC 0x4D575349u
#define MACNV_WSI_STATS_VERSION 1u
#define MACNV_WSI_STATS_RING 1024u
#define MACNV_WSI_STATS_SHM_FMT "/macnv_wsi_%d"

struct macnv_wsi_stats_shm {
	uint32_t magic;
	uint32_t version;
	uint32_t pid;
	uint32_t generation;
	uint32_t width;
	uint32_t height;
	uint32_t present_mode; /* enum macnv_wsi_present_mode of the newest presenter */
	uint32_t ring_size;    /* MACNV_WSI_STATS_RING */
	uint64_t frames_presented;
	uint64_t frames_dropped;
	uint64_t fence_timeouts;
	uint64_t drawable_misses;
	uint64_t last_present_ns;
	uint64_t reserved[7];
	uint64_t present_ts_ns[MACNV_WSI_STATS_RING];
};

/*
 * Blocks until the producer's work for fence_token has finished, or until
 * timeout_ns elapses. Returns 0 when signalled, non-zero on timeout/error.
 * Called from the presenter's worker thread.
 */
typedef int (*macnv_wsi_wait_fence_fn)(void *ctx, uint64_t fence_token, uint64_t timeout_ns);

/*
 * Called exactly once for every frame accepted by present(), when the
 * presenter no longer reads the image (after GPU completion, or immediately
 * if the frame is dropped, skipped, or discarded at destroy or when a
 * replacement presenter retires this one). May be invoked from the worker
 * thread, a Metal completion thread, the thread calling present() (MAILBOX
 * drops), or the thread calling destroy() or creating the replacement.
 */
typedef void (*macnv_wsi_release_image_fn)(void *ctx, uint32_t image_index);

struct macnv_wsi_metal;

uint32_t macnv_wsi_metal_abi_version(void);

/*
 * Report the surface extent in pixels (bounds * contentsScale) and its
 * contentsScale. Empty bounds fall back to drawableSize. scale_out may be NULL.
 */
int macnv_wsi_metal_query_layer_extent(const void *ca_metal_layer, uint32_t *width_out,
                                       uint32_t *height_out, float *scale_out);

/*
 * Create a presenter bound to ca_metal_layer (retained). present_mode is an
 * enum macnv_wsi_present_mode value. wait_fn may be NULL (frames are treated
 * as already signalled); release_fn is required.
 *
 * A layer is driven by one presenter at a time. If a presenter created by this
 * library is still bound to ca_metal_layer, create() first retires it: its
 * unstarted frames are released, its worker stops, producers blocked in
 * present() return -ESHUTDOWN, and in-flight GPU work completes. The retired
 * presenter then only supports get_stats() and destroy(). The layer is
 * reconfigured once creation can no longer fail, so a failed create leaves
 * both the layer and any bound presenter untouched.
 *
 * Images are wrapped zero-copy by default and the call fails with -EXDEV if
 * Metal cannot alias a slab. Setting MACNV_WSI_ALLOW_STAGED=1 in the
 * environment permits a staged copy fallback instead (all_zero_copy then
 * reports false).
 */
int macnv_wsi_metal_create(const void *ca_metal_layer, const struct macnv_wsi_image_desc *images,
                           uint32_t image_count, uint32_t present_mode,
                           macnv_wsi_wait_fence_fn wait_fn, macnv_wsi_release_image_fn release_fn,
                           void *cb_ctx, struct macnv_wsi_metal **out_wsi);

/*
 * Queue image_index for presentation once fence_token is signalled.
 * FIFO/IMMEDIATE block while image_count frames are already queued.
 * Returns -EINVAL for a bad index and -ESHUTDOWN once the presenter is being
 * destroyed or has been retired by a replacement; producers blocked at that
 * moment return -ESHUTDOWN too, and destroy() waits for every thread still
 * inside present() before it frees wsi.
 */
int macnv_wsi_metal_present(struct macnv_wsi_metal *wsi, uint32_t image_index,
                            uint64_t fence_token);

int macnv_wsi_metal_get_stats(const struct macnv_wsi_metal *wsi, struct macnv_wsi_stats *out);

/*
 * Strict reverse teardown: discard unstarted frames (release_fn each), join
 * the worker, wait for producers still inside present() and for in-flight GPU
 * work, release textures and pipelines, destroy the slab-wrapping buffers,
 * release the retained layer, then destroy the Metal context. The slabs
 * themselves remain owned by the caller.
 */
void macnv_wsi_metal_destroy(struct macnv_wsi_metal *wsi);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_WSI_METAL_H */
