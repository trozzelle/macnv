/*
 * test_macnv_wsi_metal.mm (SPDX-License-Identifier: MIT)
 *
 * Offline test for libmacnv_wsi_metal.dylib on Apple Silicon Metal using an
 * unattached CAMetalLayer and shm_open + MAP_SHARED slabs: argument
 * rejection, texture dimension cap, zero-copy FIFO presentation with
 * fence/release ordering, MAILBOX superseding, size/format mismatch render
 * pass, rapid create/present/destroy teardown, destroy waiting for producers
 * still inside present(), replacing a live presenter on the same layer (and
 * leaving other layers' presenters alone), re-creating after destroy, and
 * failed creates leaving the layer and its presenter alone, and the shared-memory frame
 * telemetry object (publication, frame timestamps, replacement, unlink, opt-out).
 */

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include "macnv/wsi_metal.h"

#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <atomic>

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
			return 1;                                                                  \
		}                                                                                  \
	} while (0)

static const size_t kPage = 16384u;
static unsigned g_shm_seq = 0;

static void *alloc_shm_slab(size_t size)
{
	char name[32];
	snprintf(name, sizeof(name), "/cm_w_%d_%u", (int)getpid(), ++g_shm_seq);

	int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd < 0)
		return MAP_FAILED;
	(void)shm_unlink(name);

	if (ftruncate(fd, (off_t)size) != 0) {
		close(fd);
		return MAP_FAILED;
	}
	void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	return p;
}

/* Mock producer/consumer shared by wait_fn and release_fn. */
struct mock {
	pthread_mutex_t mu;
	pthread_cond_t cv;
	uint64_t waited[64];
	uint32_t n_waited;
	uint32_t released[64];
	uint32_t n_released;
	bool block_enabled;
	uint64_t block_token;
	bool block_entered;
	bool block_open;
	/* release_fn parks its caller while it reports release_block_idx. */
	bool release_block_enabled;
	uint32_t release_block_idx;
	bool release_block_entered;
	bool release_block_open;
};

static void mock_init(mock *m)
{
	memset(m, 0, sizeof(*m));
	pthread_mutex_init(&m->mu, nullptr);
	pthread_cond_init(&m->cv, nullptr);
}

static void mock_fini(mock *m)
{
	pthread_cond_destroy(&m->cv);
	pthread_mutex_destroy(&m->mu);
}

static int mock_wait(void *ctx, uint64_t token, uint64_t timeout_ns)
{
	(void)timeout_ns;
	auto *m = static_cast<mock *>(ctx);
	pthread_mutex_lock(&m->mu);
	if (m->n_waited < 64u)
		m->waited[m->n_waited++] = token;
	if (m->block_enabled && token == m->block_token) {
		m->block_entered = true;
		pthread_cond_broadcast(&m->cv);
		while (!m->block_open)
			pthread_cond_wait(&m->cv, &m->mu);
	}
	pthread_mutex_unlock(&m->mu);
	return 0;
}

static void mock_release(void *ctx, uint32_t idx)
{
	auto *m = static_cast<mock *>(ctx);
	pthread_mutex_lock(&m->mu);
	if (m->n_released < 64u)
		m->released[m->n_released++] = idx;
	pthread_cond_broadcast(&m->cv);
	if (m->release_block_enabled && idx == m->release_block_idx) {
		m->release_block_entered = true;
		pthread_cond_broadcast(&m->cv);
		while (!m->release_block_open)
			pthread_cond_wait(&m->cv, &m->mu);
	}
	pthread_mutex_unlock(&m->mu);
}

static bool timed_wait_locked(mock *m, const struct timespec *deadline)
{
	return pthread_cond_timedwait(&m->cv, &m->mu, deadline) == 0;
}

static struct timespec deadline_in(int seconds)
{
	struct timespec ts;
	clock_gettime(CLOCK_REALTIME, &ts);
	ts.tv_sec += seconds;
	return ts;
}

/* Wait (<= 10s) until at least n releases have been observed. */
static bool wait_released(mock *m, uint32_t n)
{
	struct timespec dl = deadline_in(10);
	pthread_mutex_lock(&m->mu);
	while (m->n_released < n) {
		if (!timed_wait_locked(m, &dl))
			break;
	}
	bool ok = m->n_released >= n;
	pthread_mutex_unlock(&m->mu);
	return ok;
}

/* Wait (<= 10 s) until *flag, guarded by m->mu, is set. */
static bool wait_mock_flag(mock *m, const bool *flag)
{
	struct timespec dl = deadline_in(10);
	pthread_mutex_lock(&m->mu);
	while (!*flag) {
		if (!timed_wait_locked(m, &dl))
			break;
	}
	bool ok = *flag;
	pthread_mutex_unlock(&m->mu);
	return ok;
}

static bool wait_blocked(mock *m)
{
	return wait_mock_flag(m, &m->block_entered);
}

static bool wait_release_blocked(mock *m)
{
	return wait_mock_flag(m, &m->release_block_entered);
}

static void mock_unblock(mock *m)
{
	pthread_mutex_lock(&m->mu);
	m->block_open = true;
	pthread_cond_broadcast(&m->cv);
	pthread_mutex_unlock(&m->mu);
}

static void mock_unblock_release(mock *m)
{
	pthread_mutex_lock(&m->mu);
	m->release_block_open = true;
	pthread_cond_broadcast(&m->cv);
	pthread_mutex_unlock(&m->mu);
}

static CAMetalLayer *make_layer(uint32_t w, uint32_t h)
{
	CAMetalLayer *l = [CAMetalLayer layer];
	l.drawableSize = CGSizeMake(w, h);
	return l;
}

struct slabs {
	void *ptr[16];
	uint32_t n;
	size_t size;
};

static bool slabs_alloc(slabs *s, uint32_t n, uint32_t w, uint32_t h, uint32_t bpr)
{
	s->n = 0;
	size_t need = (size_t)bpr * h;
	s->size = (need + kPage - 1u) & ~(kPage - 1u);
	for (uint32_t i = 0; i < n; i++) {
		void *p = alloc_shm_slab(s->size);
		if (p == MAP_FAILED)
			return false;
		memset(p, (int)(0x10u * (i + 1u)), s->size);
		s->ptr[s->n++] = p;
	}
	(void)w;
	return true;
}

static void slabs_free(slabs *s)
{
	for (uint32_t i = 0; i < s->n; i++)
		munmap(s->ptr[i], s->size);
	s->n = 0;
}

static void fill_descs(macnv_wsi_image_desc *d, const slabs *s, uint32_t w, uint32_t h,
                       uint32_t bpr, uint32_t fmt)
{
	for (uint32_t i = 0; i < s->n; i++) {
		d[i].cpu_ptr = s->ptr[i];
		d[i].map_size = s->size;
		d[i].width = w;
		d[i].height = h;
		d[i].bytes_per_row = bpr;
		d[i].vk_format = fmt;
	}
}

static int test_invalid_args(void)
{
	CHECK(macnv_wsi_metal_abi_version() == MACNV_WSI_METAL_ABI_VERSION);
	CHECK(macnv_wsi_metal_abi_version() == 1u);

	CAMetalLayer *layer = make_layer(256, 256);
	slabs s;
	CHECK(slabs_alloc(&s, 3, 256, 256, 1024));
	macnv_wsi_image_desc d[17];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);
	for (int i = 3; i < 17; i++)
		d[i] = d[0];

	mock m;
	mock_init(&m);
	macnv_wsi_metal *w = nullptr;
	const uint32_t fifo = MACNV_WSI_PRESENT_FIFO;

	CHECK(macnv_wsi_metal_create(layer, d, 3, fifo, mock_wait, mock_release, &m, nullptr) ==
	      -EINVAL);
	CHECK(macnv_wsi_metal_create(nullptr, d, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	CHECK(w == nullptr);
	NSObject *not_layer = [[NSObject alloc] init];
	CHECK(macnv_wsi_metal_create(not_layer, d, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	[not_layer release];
	CHECK(macnv_wsi_metal_create(layer, nullptr, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	CHECK(macnv_wsi_metal_create(layer, d, 0, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	CHECK(macnv_wsi_metal_create(layer, d, 17, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	CHECK(macnv_wsi_metal_create(layer, d, 3, 3u, mock_wait, mock_release, &m, &w) == -EINVAL);
	CHECK(macnv_wsi_metal_create(layer, d, 3, fifo, mock_wait, nullptr, &m, &w) == -EINVAL);

	macnv_wsi_image_desc bad[3];
	auto reset = [&]() { memcpy(bad, d, sizeof(bad)); };

	reset();
	bad[1].width = 0;
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[1].height = 0;
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[1].bytes_per_row = 0;
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[0].bytes_per_row = 512; /* < width * 4 */
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[2].cpu_ptr = (uint8_t *)s.ptr[2] + 4096;
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[2].cpu_ptr = nullptr;
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[1].map_size = s.size - 4096;
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[1].map_size = 0;
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[1].map_size = kPage; /* aligned but < bytes_per_row * height */
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[1].vk_format = 9999;
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[0].vk_format = 9999;
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	reset();
	bad[2].width = 128; /* mixed extents */
	CHECK(macnv_wsi_metal_create(layer, bad, 3, fifo, mock_wait, mock_release, &m, &w) ==
	      -EINVAL);
	CHECK(w == nullptr);

	CHECK(macnv_wsi_metal_present(nullptr, 0, 0) == -EINVAL);
	CHECK(macnv_wsi_metal_get_stats(nullptr, nullptr) == -EINVAL);
	macnv_wsi_metal_destroy(nullptr);

	/* A valid create still works after all the rejected ones, then rejects bad index. */
	CHECK(macnv_wsi_metal_create(layer, d, 3, fifo, mock_wait, mock_release, &m, &w) == 0);
	CHECK(w != nullptr);
	CHECK(macnv_wsi_metal_present(w, 3, 0) == -EINVAL);
	macnv_wsi_stats st;
	CHECK(macnv_wsi_metal_get_stats(w, nullptr) == -EINVAL);
	CHECK(macnv_wsi_metal_get_stats(w, &st) == 0);
	CHECK(st.frames_enqueued == 0u);
	macnv_wsi_metal_destroy(w);
	CHECK(m.n_released == 0u);

	mock_fini(&m);
	slabs_free(&s);
	return 0;
}

static int test_layer_extent(void)
{
	CAMetalLayer *layer = make_layer(320, 200);
	uint32_t w = 0, h = 0;
	float scale = 0.0f;
	CHECK(macnv_wsi_metal_query_layer_extent(layer, &w, &h, &scale) == 0);
	CHECK(w == 320u && h == 200u);
	CHECK(scale > 0.0f);
	CHECK(macnv_wsi_metal_query_layer_extent(layer, &w, &h, nullptr) == 0);

	/* Resizing or changing displays must override a fixed drawable size. */
	layer.bounds = CGRectMake(0, 0, 100, 50);
	layer.contentsScale = 2.0;
	layer.drawableSize = CGSizeMake(320, 200);
	CHECK(macnv_wsi_metal_query_layer_extent(layer, &w, &h, &scale) == 0);
	CHECK(w == 200u && h == 100u);
	CHECK(scale == 2.0f);
	layer.bounds = CGRectMake(0, 0, 150, 80);
	CHECK(macnv_wsi_metal_query_layer_extent(layer, &w, &h, nullptr) == 0);
	CHECK(w == 300u && h == 160u);
	layer.contentsScale = 1.0;
	CHECK(macnv_wsi_metal_query_layer_extent(layer, &w, &h, nullptr) == 0);
	CHECK(w == 150u && h == 80u);

	CHECK(macnv_wsi_metal_query_layer_extent(nullptr, &w, &h, &scale) == -EINVAL);
	CHECK(macnv_wsi_metal_query_layer_extent(layer, nullptr, &h, &scale) == -EINVAL);
	CHECK(macnv_wsi_metal_query_layer_extent(layer, &w, nullptr, &scale) == -EINVAL);
	NSObject *not_layer = [[NSObject alloc] init];
	CHECK(macnv_wsi_metal_query_layer_extent(not_layer, &w, &h, &scale) == -EINVAL);
	[not_layer release];
	return 0;
}

static int test_fifo_zero_copy(void)
{
	CAMetalLayer *layer = make_layer(256, 256);
	/* The worker must never wait forever for a drawable, whatever the layer was set to before. */
	layer.allowsNextDrawableTimeout = NO;
	layer.opaque = NO;
	slabs s;
	CHECK(slabs_alloc(&s, 3, 256, 256, 1024));
	macnv_wsi_image_desc d[3];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	mock m;
	mock_init(&m);
	macnv_wsi_metal *w = nullptr;
	CHECK(macnv_wsi_metal_create(layer, d, 3, MACNV_WSI_PRESENT_FIFO, mock_wait, mock_release,
	                             &m, &w) == 0);

	macnv_wsi_stats st;
	CHECK(macnv_wsi_metal_get_stats(w, &st) == 0);
	CHECK(st.all_zero_copy);
	CHECK(layer.pixelFormat == MTLPixelFormatBGRA8Unorm);
	CHECK(layer.framebufferOnly == NO);
	CHECK(layer.allowsNextDrawableTimeout == YES);
	CHECK(layer.opaque == YES);
	CHECK(layer.colorspace &&
	      CFEqual(CGColorSpaceGetName(layer.colorspace), kCGColorSpaceSRGB));
	CHECK(layer.displaySyncEnabled == YES);

	/* Swapchain discipline: reuse an image only after its release callback. */
	const uint32_t frames = 10;
	for (uint32_t i = 0; i < frames; i++) {
		if (i >= 3u)
			CHECK(wait_released(&m, i - 2u));
		CHECK(macnv_wsi_metal_present(w, i % 3u, 1000u + i) == 0);
	}
	CHECK(wait_released(&m, frames));

	pthread_mutex_lock(&m.mu);
	CHECK(m.n_waited == frames);
	CHECK(m.n_released == frames);
	for (uint32_t i = 0; i < frames; i++) {
		CHECK(m.waited[i] == 1000u + i);
		CHECK(m.released[i] == i % 3u);
	}
	pthread_mutex_unlock(&m.mu);

	CHECK(macnv_wsi_metal_get_stats(w, &st) == 0);
	CHECK(st.frames_enqueued == frames);
	CHECK(st.frames_presented == frames);
	CHECK(st.frames_dropped == 0u);
	CHECK(st.fence_timeouts == 0u);
	CHECK(st.drawable_misses == 0u);
	CHECK(st.all_zero_copy);

	macnv_wsi_metal_destroy(w);
	mock_fini(&m);
	slabs_free(&s);
	return 0;
}

static int test_mailbox_supersede(void)
{
	CAMetalLayer *layer = make_layer(256, 256);
	slabs s;
	CHECK(slabs_alloc(&s, 3, 256, 256, 1024));
	macnv_wsi_image_desc d[3];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	mock m;
	mock_init(&m);
	m.block_enabled = true;
	m.block_token = 100u;

	macnv_wsi_metal *w = nullptr;
	CHECK(macnv_wsi_metal_create(layer, d, 3, MACNV_WSI_PRESENT_MAILBOX, mock_wait,
	                             mock_release, &m, &w) == 0);
	CHECK(layer.displaySyncEnabled == YES);

	CHECK(macnv_wsi_metal_present(w, 0, 100u) == 0);
	CHECK(wait_blocked(&m)); /* worker picked up frame 0 and is parked in the fence wait */

	CHECK(macnv_wsi_metal_present(w, 1, 101u) == 0);
	CHECK(macnv_wsi_metal_present(w, 2, 102u) == 0);

	/* Frame 1 must be released right away, without frame 0 having completed. */
	CHECK(wait_released(&m, 1));
	pthread_mutex_lock(&m.mu);
	CHECK(m.n_released == 1u);
	CHECK(m.released[0] == 1u);
	pthread_mutex_unlock(&m.mu);

	macnv_wsi_stats st;
	CHECK(macnv_wsi_metal_get_stats(w, &st) == 0);
	CHECK(st.frames_enqueued == 3u);
	CHECK(st.frames_dropped == 1u);

	mock_unblock(&m);
	CHECK(wait_released(&m, 3));

	pthread_mutex_lock(&m.mu);
	CHECK(m.n_waited == 2u);
	CHECK(m.waited[0] == 100u);
	CHECK(m.waited[1] == 102u);
	CHECK(m.released[1] == 0u);
	CHECK(m.released[2] == 2u);
	pthread_mutex_unlock(&m.mu);

	CHECK(macnv_wsi_metal_get_stats(w, &st) == 0);
	CHECK(st.frames_presented == 2u);
	CHECK(st.frames_dropped == 1u);
	CHECK(st.all_zero_copy);

	macnv_wsi_metal_destroy(w);
	mock_fini(&m);
	slabs_free(&s);
	return 0;
}

static int run_mismatch(uint32_t layer_w, uint32_t layer_h, uint32_t img_w, uint32_t img_h,
                        uint32_t fmt, MTLPixelFormat expect_layer_fmt)
{
	CAMetalLayer *layer = make_layer(layer_w, layer_h);
	const uint32_t bpr = img_w * 4u;
	slabs s;
	CHECK(slabs_alloc(&s, 2, img_w, img_h, bpr));
	macnv_wsi_image_desc d[2];
	fill_descs(d, &s, img_w, img_h, bpr, fmt);

	mock m;
	mock_init(&m);
	macnv_wsi_metal *w = nullptr;
	CHECK(macnv_wsi_metal_create(layer, d, 2, MACNV_WSI_PRESENT_IMMEDIATE, mock_wait,
	                             mock_release, &m, &w) == 0);
	CHECK(layer.pixelFormat == expect_layer_fmt);
	CHECK(layer.displaySyncEnabled == NO);
	CHECK(layer.drawableSize.width == img_w && layer.drawableSize.height == img_h);
	/* Simulate a client changing drawable size after swapchain creation. */
	layer.drawableSize = CGSizeMake(layer_w, layer_h);

	for (uint32_t i = 0; i < 4; i++) {
		if (i >= 2u)
			CHECK(wait_released(&m, i - 1u));
		CHECK(macnv_wsi_metal_present(w, i % 2u, 7u + i) == 0);
	}
	CHECK(wait_released(&m, 4));

	macnv_wsi_stats st;
	CHECK(macnv_wsi_metal_get_stats(w, &st) == 0);
	CHECK(st.frames_enqueued == 4u);
	CHECK(st.frames_presented == 4u);
	CHECK(st.drawable_misses == 0u);
	CHECK(st.all_zero_copy);

	macnv_wsi_metal_destroy(w);
	mock_fini(&m);
	slabs_free(&s);
	return 0;
}

static int test_render_pass_fallback(void)
{
	/* 512x512 source onto a 256x256 layer: scaled draw. */
	CHECK(run_mismatch(256, 256, 512, 512, MACNV_WSI_FMT_B8G8R8A8_UNORM,
	                   MTLPixelFormatBGRA8Unorm) == 0);
	/* Same extent but RGBA8 source on a BGRA layer: swizzling draw. */
	CHECK(run_mismatch(256, 256, 256, 256, MACNV_WSI_FMT_R8G8B8A8_UNORM,
	                   MTLPixelFormatBGRA8Unorm) == 0);
	CHECK(run_mismatch(256, 256, 256, 256, MACNV_WSI_FMT_R8G8B8A8_SRGB,
	                   MTLPixelFormatBGRA8Unorm_sRGB) == 0);
	return 0;
}

static int test_other_formats(void)
{
	CHECK(run_mismatch(64, 64, 64, 64, MACNV_WSI_FMT_B8G8R8A8_SRGB,
	                   MTLPixelFormatBGRA8Unorm_sRGB) == 0);
	CHECK(run_mismatch(64, 64, 64, 64, MACNV_WSI_FMT_A2B10G10R10_UNORM,
	                   MTLPixelFormatRGB10A2Unorm) == 0);
	return 0;
}

static int test_fence_failure_releases(void)
{
	/* wait_fn returning non-zero must release the frame and count a timeout. */
	CAMetalLayer *layer = make_layer(256, 256);
	slabs s;
	CHECK(slabs_alloc(&s, 2, 256, 256, 1024));
	macnv_wsi_image_desc d[2];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	mock m;
	mock_init(&m);
	macnv_wsi_metal *w = nullptr;
	CHECK(macnv_wsi_metal_create(
		      layer, d, 2, MACNV_WSI_PRESENT_FIFO,
		      [](void *ctx, uint64_t, uint64_t) -> int {
			      (void)ctx;
			      return -ETIMEDOUT;
		      },
		      mock_release, &m, &w) == 0);
	CHECK(macnv_wsi_metal_present(w, 0, 1) == 0);
	CHECK(wait_released(&m, 1));
	macnv_wsi_stats st;
	CHECK(macnv_wsi_metal_get_stats(w, &st) == 0);
	CHECK(st.fence_timeouts == 1u);
	CHECK(st.frames_presented == 0u);
	macnv_wsi_metal_destroy(w);
	mock_fini(&m);
	slabs_free(&s);
	return 0;
}

static int test_rapid_teardown(void)
{
	for (int iter = 0; iter < 8; iter++) {
		const uint32_t mode = (uint32_t)(iter % 3);
		CAMetalLayer *layer = make_layer(256, 256);
		slabs s;
		CHECK(slabs_alloc(&s, 3, 256, 256, 1024));
		macnv_wsi_image_desc d[3];
		fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

		mock m;
		mock_init(&m);
		macnv_wsi_metal *w = nullptr;
		CHECK(macnv_wsi_metal_create(layer, d, 3, mode, mock_wait, mock_release, &m, &w) ==
		      0);
		/* In MAILBOX mode only the newest frame survives; others are dropped. */
		for (uint32_t i = 0; i < 3; i++)
			CHECK(macnv_wsi_metal_present(w, i, 50u + i) == 0);

		macnv_wsi_metal_destroy(w);

		/* Every accepted frame is released exactly once by the time destroy returns. */
		CHECK(m.n_released == 3u);
		uint32_t seen = 0;
		for (uint32_t i = 0; i < m.n_released; i++)
			seen |= 1u << m.released[i];
		CHECK(seen == 0x7u);

		mock_fini(&m);
		slabs_free(&s);
	}

	/* Destroy right after the worker's fence wait is released, with frames still queued. */
	{
		CAMetalLayer *layer = make_layer(256, 256);
		slabs s;
		CHECK(slabs_alloc(&s, 3, 256, 256, 1024));
		macnv_wsi_image_desc d[3];
		fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);
		mock m;
		mock_init(&m);
		m.block_enabled = true;
		m.block_token = 1u;
		macnv_wsi_metal *w = nullptr;
		CHECK(macnv_wsi_metal_create(layer, d, 3, MACNV_WSI_PRESENT_FIFO, mock_wait,
		                             mock_release, &m, &w) == 0);
		CHECK(macnv_wsi_metal_present(w, 0, 1u) == 0);
		CHECK(wait_blocked(&m));
		CHECK(macnv_wsi_metal_present(w, 1, 2u) == 0);
		CHECK(macnv_wsi_metal_present(w, 2, 3u) == 0);
		mock_unblock(&m);
		macnv_wsi_metal_destroy(w);
		CHECK(m.n_released == 3u);
		mock_fini(&m);
		slabs_free(&s);
	}
	return 0;
}

static int test_texture_dimension_cap(void)
{
	/* Some GPUs refuse 2D textures beyond 16384 texels per side (and Metal validation can abort
	 * doing so), so the presenter rejects larger images up front on every GPU. 16384 itself is
	 * valid. */
	const uint32_t cap = 16384u;
	struct shape {
		uint32_t w, h, bpr;
		bool valid;
	};
	const shape shapes[] = {
		{cap + 1u, 1u, 65792u, false},
		{1u, cap + 1u, 256u, false},
		{cap, 1u, cap * 4u, true},
		{1u, cap, 256u, true},
	};

	CAMetalLayer *layer = make_layer(256, 256);
	mock m;
	mock_init(&m);

	for (const shape &sh : shapes) {
		slabs s;
		CHECK(slabs_alloc(&s, 2, sh.w, sh.h, sh.bpr));
		macnv_wsi_image_desc d[2];
		fill_descs(d, &s, sh.w, sh.h, sh.bpr, MACNV_WSI_FMT_B8G8R8A8_UNORM);

		macnv_wsi_metal *w = nullptr;
		const int rc = macnv_wsi_metal_create(layer, d, 2, MACNV_WSI_PRESENT_FIFO,
		                                      mock_wait, mock_release, &m, &w);
		if (sh.valid) {
			CHECK(rc == 0);
			CHECK(w != nullptr);
			macnv_wsi_metal_destroy(w);
		} else {
			CHECK(rc == -EINVAL);
			CHECK(w == nullptr);
		}
		slabs_free(&s);
	}
	CHECK(m.n_released == 0u);

	mock_fini(&m);
	return 0;
}

/* Cross-thread scenarios: producers that are inside present() while the presenter goes away. */

struct present_job {
	macnv_wsi_metal *w = nullptr;
	uint32_t idx = 0;
	uint64_t token = 0;
	pthread_t th{};
	std::atomic<bool> started{false};
	std::atomic<bool> done{false};
	int rc = 0;
};

static void *present_job_main(void *arg)
{
	auto *j = static_cast<present_job *>(arg);
	j->started.store(true, std::memory_order_release);
	j->rc = macnv_wsi_metal_present(j->w, j->idx, j->token);
	j->done.store(true, std::memory_order_release);
	return nullptr;
}

struct destroy_job {
	macnv_wsi_metal *w = nullptr;
	pthread_t th{};
	std::atomic<bool> done{false};
};

static void *destroy_job_main(void *arg)
{
	auto *j = static_cast<destroy_job *>(arg);
	@autoreleasepool {
		macnv_wsi_metal_destroy(j->w);
	}
	j->done.store(true, std::memory_order_release);
	return nullptr;
}

struct create_job {
	CAMetalLayer *layer = nullptr;
	const macnv_wsi_image_desc *descs = nullptr;
	uint32_t count = 0;
	uint32_t mode = 0;
	mock *m = nullptr;
	macnv_wsi_metal *w = nullptr;
	int rc = -1;
	pthread_t th{};
	std::atomic<bool> done{false};
};

static void *create_job_main(void *arg)
{
	auto *j = static_cast<create_job *>(arg);
	@autoreleasepool {
		j->rc = macnv_wsi_metal_create(j->layer, j->descs, j->count, j->mode, mock_wait,
		                               mock_release, j->m, &j->w);
	}
	j->done.store(true, std::memory_order_release);
	return nullptr;
}

static bool wait_done(const std::atomic<bool> &flag, int timeout_ms)
{
	for (int i = 0; i < timeout_ms; i++) {
		if (flag.load(std::memory_order_acquire))
			return true;
		usleep(1000);
	}
	return flag.load(std::memory_order_acquire);
}

/* True while the thread is blocked in the kernel (here: inside a condition wait). */
static bool thread_is_parked(pthread_t th)
{
	thread_basic_info_data_t info;
	mach_msg_type_number_t n = THREAD_BASIC_INFO_COUNT;

	if (thread_info(pthread_mach_thread_np(th), THREAD_BASIC_INFO,
	                reinterpret_cast<thread_info_t>(&info), &n) != KERN_SUCCESS)
		return false;
	return info.run_state == TH_STATE_WAITING;
}

/* Wait (<= 10 s) until the producer has entered present() and stays blocked there. */
static bool wait_producer_parked(const present_job *j)
{
	for (int i = 0; i < 10000; i++) {
		if (j->started.load(std::memory_order_acquire) && thread_is_parked(j->th)) {
			usleep(50 * 1000);
			if (thread_is_parked(j->th) && !j->done.load(std::memory_order_acquire))
				return true;
		}
		usleep(1000);
	}
	return false;
}

static int test_destroy_drains_blocked_producers(void)
{
	CAMetalLayer *layer = make_layer(256, 256);
	slabs s;
	CHECK(slabs_alloc(&s, 2, 256, 256, 1024));
	macnv_wsi_image_desc d[2];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	mock m;
	mock_init(&m);
	m.block_enabled = true;
	m.block_token = 1u;
	macnv_wsi_metal *w = nullptr;
	CHECK(macnv_wsi_metal_create(layer, d, 2, MACNV_WSI_PRESENT_FIFO, mock_wait, mock_release,
	                             &m, &w) == 0);

	/* Park the worker in its fence wait and fill the queue: later producers block. */
	CHECK(macnv_wsi_metal_present(w, 0, 1u) == 0);
	CHECK(wait_blocked(&m));
	CHECK(macnv_wsi_metal_present(w, 1, 2u) == 0);
	CHECK(macnv_wsi_metal_present(w, 0, 3u) == 0);

	present_job prod[3];
	for (uint32_t i = 0; i < 3u; i++) {
		prod[i].w = w;
		prod[i].idx = i & 1u;
		prod[i].token = 10u + i;
		CHECK(pthread_create(&prod[i].th, nullptr, present_job_main, &prod[i]) == 0);
	}
	for (uint32_t i = 0; i < 3u; i++)
		CHECK(wait_producer_parked(&prod[i]));

	/* Producer 0 is held back from returning to user mode once destroy wakes it. destroy()
	 * must wait for it even though every other producer is long gone. */
	const mach_port_t held = pthread_mach_thread_np(prod[0].th);
	CHECK(thread_suspend(held) == KERN_SUCCESS);

	destroy_job dz;
	dz.w = w;
	CHECK(pthread_create(&dz.th, nullptr, destroy_job_main, &dz) == 0);

	/* Producers that are not held observe the shutdown right away. */
	CHECK(wait_done(prod[1].done, 10000));
	CHECK(wait_done(prod[2].done, 10000));

	mock_unblock(&m); /* the worker can finish: only producer 0 can still stall destroy */
	const bool destroyed_early = wait_done(dz.done, 300);

	CHECK(thread_resume(held) == KERN_SUCCESS);
	for (uint32_t i = 0; i < 3u; i++)
		pthread_join(prod[i].th, nullptr);
	pthread_join(dz.th, nullptr);

	CHECK(!destroyed_early);
	for (uint32_t i = 0; i < 3u; i++)
		CHECK(prod[i].rc == -ESHUTDOWN);
	/* Exactly the three accepted frames are released; rejected presents never were accepted. */
	CHECK(m.n_released == 3u);

	mock_fini(&m);
	slabs_free(&s);
	return 0;
}

static int test_destroy_waits_for_mailbox_drop_release(void)
{
	/* A MAILBOX producer runs release_fn for the frame it superseded after leaving the
	 * queue lock; destroy() must not return while it is still inside present(). */
	CAMetalLayer *layer = make_layer(256, 256);
	slabs s;
	CHECK(slabs_alloc(&s, 3, 256, 256, 1024));
	macnv_wsi_image_desc d[3];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	mock m;
	mock_init(&m);
	m.block_enabled = true;
	m.block_token = 100u;
	m.release_block_enabled = true;
	m.release_block_idx = 1u;
	macnv_wsi_metal *w = nullptr;
	CHECK(macnv_wsi_metal_create(layer, d, 3, MACNV_WSI_PRESENT_MAILBOX, mock_wait,
	                             mock_release, &m, &w) == 0);

	CHECK(macnv_wsi_metal_present(w, 0, 100u) == 0);
	CHECK(wait_blocked(&m)); /* worker parked in the fence wait with frame 0 */
	CHECK(macnv_wsi_metal_present(w, 1, 101u) == 0);

	/* Frame 2 supersedes frame 1; its producer parks inside release_fn for frame 1. */
	present_job prod;
	prod.w = w;
	prod.idx = 2;
	prod.token = 102u;
	CHECK(pthread_create(&prod.th, nullptr, present_job_main, &prod) == 0);
	CHECK(wait_release_blocked(&m));

	destroy_job dz;
	dz.w = w;
	CHECK(pthread_create(&dz.th, nullptr, destroy_job_main, &dz) == 0);
	mock_unblock(&m); /* the worker can finish: only the parked producer can stall destroy */
	const bool destroyed_early = wait_done(dz.done, 300);

	mock_unblock_release(&m);
	pthread_join(prod.th, nullptr);
	pthread_join(dz.th, nullptr);

	CHECK(!destroyed_early);
	CHECK(prod.rc == 0);
	CHECK(m.n_released == 3u);

	mock_fini(&m);
	slabs_free(&s);
	return 0;
}

static int run_replace_on_same_layer(bool destroy_old_first)
{
	CAMetalLayer *layer = make_layer(256, 256);
	slabs sa, sb;
	CHECK(slabs_alloc(&sa, 3, 256, 256, 1024));
	CHECK(slabs_alloc(&sb, 3, 256, 256, 1024));
	macnv_wsi_image_desc da[3], db[3];
	fill_descs(da, &sa, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);
	fill_descs(db, &sb, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_SRGB);

	mock m_old, m_new;
	mock_init(&m_old);
	mock_init(&m_new);
	m_old.block_enabled = true;
	m_old.block_token = 100u;

	macnv_wsi_metal *old_w = nullptr;
	CHECK(macnv_wsi_metal_create(layer, da, 3, MACNV_WSI_PRESENT_FIFO, mock_wait, mock_release,
	                             &m_old, &old_w) == 0);
	CHECK(layer.pixelFormat == MTLPixelFormatBGRA8Unorm);
	CHECK(layer.displaySyncEnabled == YES);

	/* The old worker is parked mid-fence with frame 100, three frames wait behind it and a
	 * further producer is blocked in present(). That producer is held back from returning once
	 * it is woken, so the old presenter still has a thread inside present() after its worker
	 * is gone. */
	CHECK(macnv_wsi_metal_present(old_w, 0, 100u) == 0);
	CHECK(wait_blocked(&m_old));
	CHECK(macnv_wsi_metal_present(old_w, 1, 101u) == 0);
	CHECK(macnv_wsi_metal_present(old_w, 2, 102u) == 0);
	CHECK(macnv_wsi_metal_present(old_w, 0, 103u) == 0);
	present_job blocked;
	blocked.w = old_w;
	blocked.idx = 1;
	blocked.token = 104u;
	CHECK(pthread_create(&blocked.th, nullptr, present_job_main, &blocked) == 0);
	CHECK(wait_producer_parked(&blocked));
	const mach_port_t held = pthread_mach_thread_np(blocked.th);
	CHECK(thread_suspend(held) == KERN_SUCCESS);

	/* Recreate on the same layer, as a swapchain re-creation would. */
	create_job cj;
	cj.layer = layer;
	cj.descs = db;
	cj.count = 3;
	cj.mode = MACNV_WSI_PRESENT_IMMEDIATE;
	cj.m = &m_new;
	CHECK(pthread_create(&cj.th, nullptr, create_job_main, &cj) == 0);

	/* The old presenter gives up its queued frames right away... */
	CHECK(wait_released(&m_old, 3));

	/* ...but create() waits for the old worker, and the layer keeps the old presenter's
	 * configuration until that worker is gone. */
	const bool created_during_fence = wait_done(cj.done, 300);
	const MTLPixelFormat fmt_during_fence = layer.pixelFormat;
	const BOOL sync_during_fence = layer.displaySyncEnabled;

	/* With the worker finished, create() still waits for the producer left inside present(). */
	mock_unblock(&m_old);
	const bool created_during_present = wait_done(cj.done, 300);
	const MTLPixelFormat fmt_during_present = layer.pixelFormat;
	const BOOL sync_during_present = layer.displaySyncEnabled;

	CHECK(thread_resume(held) == KERN_SUCCESS);
	pthread_join(cj.th, nullptr);
	pthread_join(blocked.th, nullptr);

	CHECK(!created_during_fence);
	CHECK(fmt_during_fence == MTLPixelFormatBGRA8Unorm);
	CHECK(sync_during_fence == YES);
	CHECK(!created_during_present);
	CHECK(fmt_during_present == MTLPixelFormatBGRA8Unorm);
	CHECK(sync_during_present == YES);
	CHECK(blocked.rc == -ESHUTDOWN);
	CHECK(cj.rc == 0);
	CHECK(cj.w != nullptr);
	macnv_wsi_metal *new_w = cj.w;

	/* The old presenter is drained: every accepted frame released once, in-flight work done. */
	CHECK(m_old.n_released == 4u);
	macnv_wsi_stats st;
	CHECK(macnv_wsi_metal_get_stats(old_w, &st) == 0);
	CHECK(st.frames_enqueued == 4u);
	CHECK(st.frames_presented == 1u);
	CHECK(st.drawable_misses == 0u);
	CHECK(macnv_wsi_metal_present(old_w, 0, 105u) == -ESHUTDOWN);

	/* The layer now follows the replacement, which presents normally. */
	CHECK(layer.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB);
	CHECK(layer.displaySyncEnabled == NO);
	for (uint32_t i = 0; i < 3u; i++)
		CHECK(macnv_wsi_metal_present(new_w, i, 200u + i) == 0);
	CHECK(wait_released(&m_new, 3));
	CHECK(macnv_wsi_metal_get_stats(new_w, &st) == 0);
	CHECK(st.frames_presented == 3u);
	CHECK(st.drawable_misses == 0u);

	if (destroy_old_first) {
		macnv_wsi_metal_destroy(old_w);
		/* Destroying the replaced presenter leaves the replacement fully functional. */
		CHECK(macnv_wsi_metal_present(new_w, 0, 300u) == 0);
		CHECK(wait_released(&m_new, 4));
		macnv_wsi_metal_destroy(new_w);
	} else {
		macnv_wsi_metal_destroy(new_w);
		macnv_wsi_metal_destroy(old_w);
	}
	CHECK(m_old.n_released == 4u);
	CHECK(m_new.n_released == (destroy_old_first ? 4u : 3u));

	mock_fini(&m_old);
	mock_fini(&m_new);
	slabs_free(&sa);
	slabs_free(&sb);
	return 0;
}

static int test_replace_presenter_on_same_layer(void)
{
	CHECK(run_replace_on_same_layer(true) == 0);
	CHECK(run_replace_on_same_layer(false) == 0);
	return 0;
}

static int test_failed_create_keeps_layer_and_presenter(void)
{
	/* A replacement that fails after its images are wrapped must neither touch the layer nor
	 * retire the presenter already bound to it. */
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	CHECK(dev != nil);
	const NSUInteger align =
		[dev minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatBGRA8Unorm];
	[dev release];
	if (align <= 1u) {
		printf("SKIP failed-create check: linear textures have no row alignment\n");
		return 0;
	}
	const uint32_t bad_bpr = 1025u; /* odd, so misaligned for every alignment above 1 */

	CAMetalLayer *layer = make_layer(256, 256);
	slabs good, bad;
	CHECK(slabs_alloc(&good, 2, 256, 256, 1024));
	CHECK(slabs_alloc(&bad, 2, 256, 256, bad_bpr));
	macnv_wsi_image_desc dg[2], db[2];
	fill_descs(dg, &good, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);
	fill_descs(db, &bad, 256, 256, bad_bpr, MACNV_WSI_FMT_B8G8R8A8_SRGB);

	mock m_live, m_failed;
	mock_init(&m_live);
	mock_init(&m_failed);
	macnv_wsi_metal *live = nullptr, *failed = nullptr;
	CHECK(macnv_wsi_metal_create(layer, dg, 2, MACNV_WSI_PRESENT_FIFO, mock_wait, mock_release,
	                             &m_live, &live) == 0);

	CHECK(macnv_wsi_metal_create(layer, db, 2, MACNV_WSI_PRESENT_IMMEDIATE, mock_wait,
	                             mock_release, &m_failed, &failed) == -EINVAL);
	CHECK(failed == nullptr);
	CHECK(layer.pixelFormat == MTLPixelFormatBGRA8Unorm);
	CHECK(layer.displaySyncEnabled == YES);

	/* The presenter that was already bound is still alive and presenting. */
	CHECK(macnv_wsi_metal_present(live, 0, 1u) == 0);
	CHECK(wait_released(&m_live, 1));
	macnv_wsi_stats st;
	CHECK(macnv_wsi_metal_get_stats(live, &st) == 0);
	CHECK(st.frames_presented == 1u);

	macnv_wsi_metal_destroy(live);
	CHECK(m_failed.n_released == 0u);

	mock_fini(&m_live);
	mock_fini(&m_failed);
	slabs_free(&good);
	slabs_free(&bad);
	return 0;
}

static int test_recreate_after_destroy_on_same_layer(void)
{
	/* A destroyed presenter must be forgotten by the layer registry: creating on the same
	 * layer again finds nothing to retire (and must not touch freed memory). */
	CAMetalLayer *layer = make_layer(256, 256);
	slabs s;
	CHECK(slabs_alloc(&s, 2, 256, 256, 1024));
	macnv_wsi_image_desc d[2];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	for (uint32_t round = 0; round < 3u; round++) {
		mock m;
		mock_init(&m);
		macnv_wsi_metal *w = nullptr;
		CHECK(macnv_wsi_metal_create(layer, d, 2, MACNV_WSI_PRESENT_FIFO, mock_wait,
		                             mock_release, &m, &w) == 0);
		CHECK(macnv_wsi_metal_present(w, 0, 1u + round) == 0);
		CHECK(wait_released(&m, 1));
		macnv_wsi_metal_destroy(w);
		CHECK(m.n_released == 1u);
		mock_fini(&m);
	}

	slabs_free(&s);
	return 0;
}

static int test_other_layers_keep_their_presenters(void)
{
	/* Only a presenter bound to the same layer is retired; presenters on other layers, and
	 * those layers' configuration, are left alone. */
	CAMetalLayer *layer_a = make_layer(256, 256);
	CAMetalLayer *layer_b = make_layer(256, 256);
	slabs sa, sb;
	CHECK(slabs_alloc(&sa, 2, 256, 256, 1024));
	CHECK(slabs_alloc(&sb, 2, 256, 256, 1024));
	macnv_wsi_image_desc da[2], db[2];
	fill_descs(da, &sa, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);
	fill_descs(db, &sb, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_SRGB);

	mock m_a, m_b;
	mock_init(&m_a);
	mock_init(&m_b);
	macnv_wsi_metal *a = nullptr, *b = nullptr;
	CHECK(macnv_wsi_metal_create(layer_a, da, 2, MACNV_WSI_PRESENT_FIFO, mock_wait,
	                             mock_release, &m_a, &a) == 0);
	CHECK(macnv_wsi_metal_create(layer_b, db, 2, MACNV_WSI_PRESENT_IMMEDIATE, mock_wait,
	                             mock_release, &m_b, &b) == 0);

	CHECK(layer_a.pixelFormat == MTLPixelFormatBGRA8Unorm);
	CHECK(layer_a.displaySyncEnabled == YES);
	CHECK(layer_b.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB);
	CHECK(layer_b.displaySyncEnabled == NO);

	CHECK(macnv_wsi_metal_present(a, 0, 1u) == 0);
	CHECK(macnv_wsi_metal_present(b, 0, 2u) == 0);
	CHECK(wait_released(&m_a, 1));
	CHECK(wait_released(&m_b, 1));
	macnv_wsi_stats st;
	CHECK(macnv_wsi_metal_get_stats(a, &st) == 0);
	CHECK(st.frames_presented == 1u);
	CHECK(macnv_wsi_metal_get_stats(b, &st) == 0);
	CHECK(st.frames_presented == 1u);

	macnv_wsi_metal_destroy(a);
	macnv_wsi_metal_destroy(b);
	mock_fini(&m_a);
	mock_fini(&m_b);
	slabs_free(&sa);
	slabs_free(&sb);
	return 0;
}

/* Map the telemetry object read-only like an external profiler. Returns nullptr (errno set) if
 * the object does not exist. */
static const macnv_wsi_stats_shm *open_stats_shm(void)
{
	char name[32];
	snprintf(name, sizeof(name), MACNV_WSI_STATS_SHM_FMT, (int)getpid());
	int fd = shm_open(name, O_RDONLY, 0);
	if (fd < 0)
		return nullptr;
	void *p = mmap(nullptr, sizeof(macnv_wsi_stats_shm), PROT_READ, MAP_SHARED, fd, 0);
	int saved = errno;
	close(fd);
	if (p == MAP_FAILED) {
		errno = saved;
		return nullptr;
	}
	return static_cast<const macnv_wsi_stats_shm *>(p);
}

static bool stats_shm_exists(void)
{
	char name[32];
	snprintf(name, sizeof(name), MACNV_WSI_STATS_SHM_FMT, (int)getpid());
	int fd = shm_open(name, O_RDONLY, 0);
	if (fd < 0)
		return false;
	close(fd);
	return true;
}

static uint64_t mono_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int test_stats_shm_lifecycle(void)
{
	/* No earlier presenter may have left the object behind. */
	CHECK(!stats_shm_exists());
	CHECK(errno == ENOENT);

	CAMetalLayer *layer = make_layer(256, 256);
	slabs s;
	CHECK(slabs_alloc(&s, 3, 256, 256, 1024));
	macnv_wsi_image_desc d[3];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	mock m;
	mock_init(&m);
	macnv_wsi_metal *w = nullptr;
	CHECK(macnv_wsi_metal_create(layer, d, 3, MACNV_WSI_PRESENT_FIFO, mock_wait, mock_release,
	                             &m, &w) == 0);

	/* (a) Creating a presenter publishes the object. */
	const macnv_wsi_stats_shm *shm = open_stats_shm();
	CHECK(shm != nullptr);
	CHECK(shm->magic == MACNV_WSI_STATS_MAGIC);
	CHECK(shm->version == MACNV_WSI_STATS_VERSION);
	CHECK(shm->pid == (uint32_t)getpid());
	CHECK((shm->generation & 1u) == 0u);
	CHECK(shm->generation != 0u);
	CHECK(shm->width == 256u);
	CHECK(shm->height == 256u);
	CHECK(shm->present_mode == MACNV_WSI_PRESENT_FIFO);
	CHECK(shm->ring_size == 1024u);
	CHECK(shm->ring_size == MACNV_WSI_STATS_RING);
	const uint64_t base = __atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE);
	CHECK(base == 0u);
	CHECK(shm->last_present_ns == 0u);

	/* (b) Presented frames advance the counter and fill the ring in order. */
	const uint32_t frames = 12;
	const uint64_t t_before = mono_ns();
	for (uint32_t i = 0; i < frames; i++) {
		if (i >= 3u)
			CHECK(wait_released(&m, i - 2u));
		CHECK(macnv_wsi_metal_present(w, i % 3u, 5000u + i) == 0);
	}
	CHECK(wait_released(&m, frames));
	const uint64_t t_after = mono_ns();

	const uint64_t presented = __atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE);
	CHECK(presented == base + frames);
	uint64_t prev = 0;
	for (uint32_t i = 0; i < frames; i++) {
		const uint64_t ts = shm->present_ts_ns[(base + i) % shm->ring_size];
		CHECK(ts != 0u);
		CHECK(ts >= prev);
		CHECK(ts >= t_before && ts <= t_after);
		prev = ts;
	}
	CHECK(shm->last_present_ns == prev);
	CHECK(shm->frames_dropped == 0u);
	CHECK(shm->fence_timeouts == 0u);
	CHECK(shm->drawable_misses == 0u);

	/* (c) Replacing the presenter on the layer keeps the object and bumps the generation. */
	const uint32_t gen_before = shm->generation;
	slabs s2;
	CHECK(slabs_alloc(&s2, 2, 128, 64, 512));
	macnv_wsi_image_desc d2[2];
	fill_descs(d2, &s2, 128, 64, 512, MACNV_WSI_FMT_B8G8R8A8_UNORM);
	mock m2;
	mock_init(&m2);
	macnv_wsi_metal *w2 = nullptr;
	CHECK(macnv_wsi_metal_create(layer, d2, 2, MACNV_WSI_PRESENT_MAILBOX, mock_wait,
	                             mock_release, &m2, &w2) == 0);
	CHECK(stats_shm_exists());
	CHECK(shm->magic == MACNV_WSI_STATS_MAGIC);
	CHECK(shm->generation == gen_before + 2u);
	CHECK(shm->width == 128u);
	CHECK(shm->height == 64u);
	CHECK(shm->present_mode == MACNV_WSI_PRESENT_MAILBOX);
	CHECK(__atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE) == presented);

	CHECK(macnv_wsi_metal_present(w2, 0, 9000u) == 0);
	CHECK(wait_released(&m2, 1));
	CHECK(__atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE) == presented + 1u);
	CHECK(shm->last_present_ns >= prev);

	/* The retired presenter going away must not take the object with it. */
	macnv_wsi_metal_destroy(w);
	CHECK(stats_shm_exists());
	CHECK(shm->generation == gen_before + 2u);

	/* (d) The last presenter unlinks the object. */
	macnv_wsi_metal_destroy(w2);
	CHECK(!stats_shm_exists());
	CHECK(errno == ENOENT);
	munmap(const_cast<macnv_wsi_stats_shm *>(shm), sizeof(macnv_wsi_stats_shm));

	/* A later presenter publishes a fresh object. */
	macnv_wsi_metal *w3 = nullptr;
	CHECK(macnv_wsi_metal_create(layer, d2, 2, MACNV_WSI_PRESENT_IMMEDIATE, mock_wait,
	                             mock_release, &m2, &w3) == 0);
	const macnv_wsi_stats_shm *shm3 = open_stats_shm();
	CHECK(shm3 != nullptr);
	CHECK(shm3->magic == MACNV_WSI_STATS_MAGIC);
	CHECK(shm3->frames_presented == 0u);
	CHECK(shm3->present_mode == MACNV_WSI_PRESENT_IMMEDIATE);
	macnv_wsi_metal_destroy(w3);
	CHECK(!stats_shm_exists());
	munmap(const_cast<macnv_wsi_stats_shm *>(shm3), sizeof(macnv_wsi_stats_shm));

	mock_fini(&m);
	mock_fini(&m2);
	slabs_free(&s);
	slabs_free(&s2);
	return 0;
}

static int test_stats_shm_disabled_by_env(void)
{
	CHECK(!stats_shm_exists());

	CAMetalLayer *layer = make_layer(256, 256);
	slabs s;
	CHECK(slabs_alloc(&s, 2, 256, 256, 1024));
	macnv_wsi_image_desc d[2];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	CHECK(setenv("MACNV_WSI_STATS", "0", 1) == 0);
	mock m;
	mock_init(&m);
	macnv_wsi_metal *w = nullptr;
	int rc = macnv_wsi_metal_create(layer, d, 2, MACNV_WSI_PRESENT_FIFO, mock_wait,
	                                mock_release, &m, &w);
	unsetenv("MACNV_WSI_STATS");
	CHECK(rc == 0);

	CHECK(!stats_shm_exists());
	CHECK(errno == ENOENT);

	/* Presentation, counters and teardown are unaffected. */
	CHECK(macnv_wsi_metal_present(w, 0, 1u) == 0);
	CHECK(macnv_wsi_metal_present(w, 1, 2u) == 0);
	CHECK(wait_released(&m, 2));
	macnv_wsi_stats st;
	CHECK(macnv_wsi_metal_get_stats(w, &st) == 0);
	CHECK(st.frames_presented == 2u);
	CHECK(!stats_shm_exists());
	macnv_wsi_metal_destroy(w);
	CHECK(!stats_shm_exists());

	/* A presenter created while stats are disabled still holds a reference so a later
	 * presenter that creates the object cannot unlink it while the first is still live. */
	CAMetalLayer *layer_b = make_layer(256, 256);
	mock m_a, m_b;
	mock_init(&m_a);
	mock_init(&m_b);
	macnv_wsi_metal *a = nullptr, *b = nullptr;
	CHECK(setenv("MACNV_WSI_STATS", "0", 1) == 0);
	rc = macnv_wsi_metal_create(layer, d, 2, MACNV_WSI_PRESENT_FIFO, mock_wait, mock_release,
	                            &m_a, &a);
	unsetenv("MACNV_WSI_STATS");
	CHECK(rc == 0);
	CHECK(!stats_shm_exists());

	CHECK(macnv_wsi_metal_create(layer_b, d, 2, MACNV_WSI_PRESENT_IMMEDIATE, mock_wait,
	                             mock_release, &m_b, &b) == 0);
	const macnv_wsi_stats_shm *shm = open_stats_shm();
	CHECK(shm != nullptr);
	CHECK(shm->magic == MACNV_WSI_STATS_MAGIC);

	macnv_wsi_metal_destroy(b);
	CHECK(stats_shm_exists());
	CHECK(macnv_wsi_metal_present(a, 0, 10u) == 0);
	CHECK(wait_released(&m_a, 1));
	CHECK(__atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE) == 1u);

	macnv_wsi_metal_destroy(a);
	CHECK(!stats_shm_exists());
	CHECK(errno == ENOENT);
	munmap(const_cast<macnv_wsi_stats_shm *>(shm), sizeof(macnv_wsi_stats_shm));

	mock_fini(&m_a);
	mock_fini(&m_b);
	mock_fini(&m);
	slabs_free(&s);
	return 0;
}

static int test_stats_shm_mailbox_drop(void)
{
	CHECK(!stats_shm_exists());

	CAMetalLayer *layer = make_layer(256, 256);
	slabs s;
	CHECK(slabs_alloc(&s, 3, 256, 256, 1024));
	macnv_wsi_image_desc d[3];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	mock m;
	mock_init(&m);
	m.block_enabled = true;
	m.block_token = 100u;

	macnv_wsi_metal *w = nullptr;
	CHECK(macnv_wsi_metal_create(layer, d, 3, MACNV_WSI_PRESENT_MAILBOX, mock_wait,
	                             mock_release, &m, &w) == 0);

	const macnv_wsi_stats_shm *shm = open_stats_shm();
	CHECK(shm != nullptr);
	CHECK(__atomic_load_n(&shm->frames_dropped, __ATOMIC_ACQUIRE) == 0u);

	CHECK(macnv_wsi_metal_present(w, 0, 100u) == 0);
	CHECK(wait_blocked(&m));
	CHECK(macnv_wsi_metal_present(w, 1, 101u) == 0);
	CHECK(macnv_wsi_metal_present(w, 2, 102u) == 0);
	CHECK(wait_released(&m, 1));
	CHECK(__atomic_load_n(&shm->frames_dropped, __ATOMIC_ACQUIRE) == 1u);

	mock_unblock(&m);
	CHECK(wait_released(&m, 3));
	CHECK(__atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE) == 2u);
	CHECK(__atomic_load_n(&shm->frames_dropped, __ATOMIC_ACQUIRE) == 1u);

	macnv_wsi_metal_destroy(w);
	CHECK(!stats_shm_exists());
	munmap(const_cast<macnv_wsi_stats_shm *>(shm), sizeof(macnv_wsi_stats_shm));
	mock_fini(&m);
	slabs_free(&s);
	return 0;
}

static int test_stats_shm_replaces_stale_object(void)
{
	CHECK(!stats_shm_exists());

	/* Simulate a stale shm object with a mismatched size left behind under our pid. */
	char name[32];
	snprintf(name, sizeof(name), MACNV_WSI_STATS_SHM_FMT, (int)getpid());
	int stale_fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
	CHECK(stale_fd >= 0);
	CHECK(ftruncate(stale_fd, 64) == 0);
	void *stale_p = mmap(nullptr, 64, PROT_READ | PROT_WRITE, MAP_SHARED, stale_fd, 0);
	CHECK(stale_p != MAP_FAILED);
	memset(stale_p, 0xA5, 64);
	munmap(stale_p, 64);
	close(stale_fd);
	CHECK(stats_shm_exists());

	CAMetalLayer *layer = make_layer(256, 256);
	slabs s;
	CHECK(slabs_alloc(&s, 2, 256, 256, 1024));
	macnv_wsi_image_desc d[2];
	fill_descs(d, &s, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	mock m;
	mock_init(&m);
	macnv_wsi_metal *w = nullptr;
	CHECK(macnv_wsi_metal_create(layer, d, 2, MACNV_WSI_PRESENT_FIFO, mock_wait, mock_release,
	                             &m, &w) == 0);

	int fd = shm_open(name, O_RDONLY, 0);
	CHECK(fd >= 0);
	struct stat st;
	CHECK(fstat(fd, &st) == 0);
	CHECK((size_t)st.st_size >= sizeof(macnv_wsi_stats_shm));
	close(fd);

	const macnv_wsi_stats_shm *shm = open_stats_shm();
	CHECK(shm != nullptr);
	CHECK(shm->magic == MACNV_WSI_STATS_MAGIC);
	CHECK(shm->version == MACNV_WSI_STATS_VERSION);
	CHECK(shm->pid == (uint32_t)getpid());
	CHECK((shm->generation & 1u) == 0u && shm->generation != 0u);
	CHECK(shm->width == 256u && shm->height == 256u);
	CHECK(shm->present_mode == MACNV_WSI_PRESENT_FIFO);
	CHECK(shm->ring_size == MACNV_WSI_STATS_RING);
	CHECK(__atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE) == 0u);

	CHECK(macnv_wsi_metal_present(w, 0, 1u) == 0);
	CHECK(wait_released(&m, 1));
	CHECK(__atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE) == 1u);

	macnv_wsi_metal_destroy(w);
	CHECK(!stats_shm_exists());
	CHECK(errno == ENOENT);
	munmap(const_cast<macnv_wsi_stats_shm *>(shm), sizeof(macnv_wsi_stats_shm));
	mock_fini(&m);
	slabs_free(&s);
	return 0;
}

static int test_stats_shm_two_layers_refcount(void)
{
	CHECK(!stats_shm_exists());

	CAMetalLayer *layer_a = make_layer(256, 256);
	CAMetalLayer *layer_b = make_layer(128, 64);
	slabs sa, sb;
	CHECK(slabs_alloc(&sa, 2, 256, 256, 1024));
	CHECK(slabs_alloc(&sb, 2, 128, 64, 512));
	macnv_wsi_image_desc da[2], db[2];
	fill_descs(da, &sa, 256, 256, 1024, MACNV_WSI_FMT_B8G8R8A8_UNORM);
	fill_descs(db, &sb, 128, 64, 512, MACNV_WSI_FMT_B8G8R8A8_UNORM);

	mock m_a, m_b;
	mock_init(&m_a);
	mock_init(&m_b);
	macnv_wsi_metal *a = nullptr, *b = nullptr;
	CHECK(macnv_wsi_metal_create(layer_a, da, 2, MACNV_WSI_PRESENT_FIFO, mock_wait,
	                             mock_release, &m_a, &a) == 0);

	const macnv_wsi_stats_shm *shm = open_stats_shm();
	CHECK(shm != nullptr);
	const uint32_t gen_a = __atomic_load_n(&shm->generation, __ATOMIC_ACQUIRE);
	CHECK((gen_a & 1u) == 0u && gen_a != 0u);
	CHECK(shm->width == 256u && shm->height == 256u);

	CHECK(macnv_wsi_metal_present(a, 0, 1u) == 0);
	CHECK(wait_released(&m_a, 1));
	CHECK(__atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE) == 1u);

	CHECK(macnv_wsi_metal_create(layer_b, db, 2, MACNV_WSI_PRESENT_IMMEDIATE, mock_wait,
	                             mock_release, &m_b, &b) == 0);
	CHECK(__atomic_load_n(&shm->generation, __ATOMIC_ACQUIRE) == gen_a + 2u);
	CHECK(shm->width == 128u && shm->height == 64u);
	CHECK(shm->present_mode == MACNV_WSI_PRESENT_IMMEDIATE);

	CHECK(macnv_wsi_metal_present(b, 0, 2u) == 0);
	CHECK(wait_released(&m_b, 1));
	CHECK(__atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE) == 2u);

	/* Destroying one presenter decrements the refcount without unlinking the shm. */
	macnv_wsi_metal_destroy(a);
	CHECK(stats_shm_exists());

	CHECK(macnv_wsi_metal_present(b, 0, 3u) == 0);
	CHECK(macnv_wsi_metal_present(b, 1, 4u) == 0);
	CHECK(wait_released(&m_b, 3));
	CHECK(__atomic_load_n(&shm->frames_presented, __ATOMIC_ACQUIRE) == 4u);

	/* Destroying the second presenter unlinks the shm. */
	macnv_wsi_metal_destroy(b);
	CHECK(!stats_shm_exists());
	CHECK(errno == ENOENT);
	munmap(const_cast<macnv_wsi_stats_shm *>(shm), sizeof(macnv_wsi_stats_shm));

	mock_fini(&m_a);
	mock_fini(&m_b);
	slabs_free(&sa);
	slabs_free(&sb);
	return 0;
}

static const char *g_filter;

#define RUN(fn)                                                                                    \
	do {                                                                                       \
		if (g_filter && !strstr(#fn, g_filter))                                            \
			break;                                                                     \
		@autoreleasepool {                                                                 \
			if (fn() != 0) {                                                           \
				fprintf(stderr, "FAILED: %s\n", #fn);                              \
				return 1;                                                          \
			}                                                                          \
		}                                                                                  \
		printf("PASS %s\n", #fn);                                                          \
	} while (0)

int main(int argc, char **argv)
{
	/* An optional argument runs only the tests whose name contains it. The alarm makes a
	 * wedged cross-thread scenario fail the run instead of hanging it. */
	if (argc > 1)
		g_filter = argv[1];
	alarm(180);

	RUN(test_invalid_args);
	RUN(test_texture_dimension_cap);
	RUN(test_layer_extent);
	RUN(test_fifo_zero_copy);
	RUN(test_mailbox_supersede);
	RUN(test_render_pass_fallback);
	RUN(test_other_formats);
	RUN(test_fence_failure_releases);
	RUN(test_rapid_teardown);
	RUN(test_destroy_drains_blocked_producers);
	RUN(test_destroy_waits_for_mailbox_drop_release);
	RUN(test_replace_presenter_on_same_layer);
	RUN(test_failed_create_keeps_layer_and_presenter);
	RUN(test_recreate_after_destroy_on_same_layer);
	RUN(test_other_layers_keep_their_presenters);
	RUN(test_stats_shm_lifecycle);
	RUN(test_stats_shm_disabled_by_env);
	RUN(test_stats_shm_mailbox_drop);
	RUN(test_stats_shm_replaces_stale_object);
	RUN(test_stats_shm_two_layers_refcount);
	printf("ALL PASS\n");
	return 0;
}
