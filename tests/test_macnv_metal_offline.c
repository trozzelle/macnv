/*
 * macnv metal offline tests (Apple Silicon, no NVIDIA GPU required): Metal context and
 * device info, wrap validation, 256 KiB shm_open + MAP_SHARED zero-copy MTLBuffers mutated
 * in place by an MSL compute kernel, the FORCE_STAGED A/B baseline, ring attachment with the
 * -EBUSY destroy guard, strict MTLBuffer-release-before-backing_free ordering, and destroy waiting
 * for asynchronous dispatches (also after the context was destroyed first). The header-only CUDA
 * adapter is covered by test_macnv_metal_adapters.c.
 *
 * Link with macnv_metal.mm, macnv_metal_ring.c, -framework Metal -framework Foundation.
 */

#include "macnv/metal.h"

#include <errno.h>
#include <fcntl.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define PAGE ((size_t)MACNV_METAL_PAGE_SIZE)

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
			return 1;                                                                  \
		}                                                                                  \
	} while (0)

static const char *k_affine_msl = "#include <metal_stdlib>\n"
				  "using namespace metal;\n"
				  "kernel void affine_u32(device uint *buf [[buffer(0)]],\n"
				  "                       constant uint &bias [[buffer(1)]],\n"
				  "                       uint id [[thread_position_in_grid]]) {\n"
				  "    buf[id] = buf[id] * 3u + bias;\n"
				  "}\n";

static unsigned g_shm_seq;

/* Unlinked POSIX shm object sized `size`; returns the fd (caller closes) or -1. */
static int open_shm(size_t size)
{
	char name[32];
	snprintf(name, sizeof(name), "/mnv_t_%d_%u", (int)getpid(), ++g_shm_seq);
	int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd < 0)
		return -1;
	(void)shm_unlink(name);
	if (ftruncate(fd, (off_t)size) != 0) {
		close(fd);
		return -1;
	}
	return fd;
}

/* Single-VMA MAP_SHARED mapping of an unlinked shm object (mirrors a macnvd slab). */
static void *alloc_shm_slab(size_t size)
{
	int fd = open_shm(size);
	if (fd < 0)
		return MAP_FAILED;
	void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	return ptr;
}

struct free_tracker {
	int calls;
	void *last_ptr;
	size_t last_size;
	bool do_munmap;
};

static void tracked_backing_free(void *backing_ctx, void *cpu_ptr, size_t size)
{
	struct free_tracker *tr = backing_ctx;
	tr->calls++;
	tr->last_ptr = cpu_ptr;
	tr->last_size = size;
	if (tr->do_munmap)
		munmap(cpu_ptr, size);
}

/* Objective-C runtime probes used only to observe MTLBuffer lifetime from C. */
static void objc_send_void(void *obj, const char *sel)
{
	((void (*)(id, SEL))objc_msgSend)((id)obj, sel_registerName(sel));
}

static unsigned long objc_retain_count(void *obj)
{
	return ((unsigned long (*)(id, SEL))objc_msgSend)((id)obj, sel_registerName("retainCount"));
}

static int test_ctx_and_device_info(void)
{
	struct macnv_metal_device_info info;
	memset(&info, 0, sizeof(info));

	CHECK(macnv_metal_ctx_create(NULL) == -EINVAL);
	CHECK(macnv_metal_get_device_info(NULL, &info) == -EINVAL);
	CHECK(macnv_metal_ctx_mtl_device(NULL) == NULL);
	CHECK(macnv_metal_ctx_mtl_queue(NULL) == NULL);
	CHECK(macnv_metal_queue_wait_idle(NULL) == -EINVAL);

	macnv_metal_ctx_t *ctx = NULL;
	CHECK(macnv_metal_ctx_create(&ctx) == 0);
	CHECK(ctx != NULL);
	CHECK(macnv_metal_get_device_info(ctx, NULL) == -EINVAL);
	CHECK(macnv_metal_get_device_info(ctx, &info) == 0);
	CHECK(info.name[0] != '\0');
	CHECK(info.max_buffer_length > 0u);
	CHECK(info.recommended_max_working_set_bytes > 0u);
#if defined(__aarch64__)
	CHECK(info.has_unified_memory == 1u);
#endif
	CHECK(macnv_metal_ctx_mtl_device(ctx) != NULL);
	CHECK(macnv_metal_ctx_mtl_queue(ctx) != NULL);
	CHECK(macnv_metal_queue_wait_idle(ctx) == 0);

	printf("  [ctx_and_device_info] device='%s' unified=%u max_buf=%llu MiB metal4=%u\n",
	       info.name, info.has_unified_memory,
	       (unsigned long long)(info.max_buffer_length >> 20), info.supports_metal4);

	macnv_metal_ctx_destroy(ctx);
	macnv_metal_ctx_destroy(NULL);
	return 0;
}

static int test_wrap_validation(void)
{
	macnv_metal_ctx_t *ctx = NULL;
	CHECK(macnv_metal_ctx_create(&ctx) == 0);
	struct macnv_metal_device_info info;
	CHECK(macnv_metal_get_device_info(ctx, &info) == 0);

	const size_t size = 2u * PAGE;
	void *ptr = alloc_shm_slab(size);
	CHECK(ptr != MAP_FAILED);

	struct free_tracker tr = {0};
	macnv_metal_buf_t *buf = (macnv_metal_buf_t *)(uintptr_t)0xdeadbeefULL;

	CHECK(macnv_metal_buf_wrap(NULL, ptr, 0u, size, 0u, tracked_backing_free, &tr, &buf) ==
	      -EINVAL);
	CHECK(buf == NULL);
	CHECK(macnv_metal_buf_wrap(ctx, NULL, 0u, size, 0u, tracked_backing_free, &tr, &buf) ==
	      -EINVAL);
	CHECK(macnv_metal_buf_wrap(ctx, (uint8_t *)ptr + 4096u, 0u, PAGE, 0u, tracked_backing_free,
	                           &tr, &buf) == -EINVAL);
	CHECK(macnv_metal_buf_wrap(ctx, ptr, 0u, 0u, 0u, tracked_backing_free, &tr, &buf) ==
	      -EINVAL);
	CHECK(macnv_metal_buf_wrap(ctx, ptr, 0u, PAGE + 4096u, 0u, tracked_backing_free, &tr,
	                           &buf) == -EINVAL);
	CHECK(macnv_metal_buf_wrap(ctx, ptr, 0u, size, 1u << 16, tracked_backing_free, &tr, &buf) ==
	      -EINVAL);
	CHECK(macnv_metal_buf_wrap(ctx, ptr, 0u, size, 0u, tracked_backing_free, &tr, NULL) ==
	      -EINVAL);
	if (info.max_buffer_length <= (uint64_t)(SIZE_MAX - PAGE)) {
		size_t too_big = ((size_t)info.max_buffer_length + PAGE) & ~(PAGE - 1u);
		CHECK(macnv_metal_buf_wrap(ctx, ptr, 0u, too_big, 0u, tracked_backing_free, &tr,
		                           &buf) == -EINVAL);
	}

	/* Unmappable range: -EXDEV under ZERO_COPY_ONLY, staged copy under ALLOW_STAGED. */
	void *prot_none = mmap(NULL, size, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	CHECK(prot_none != MAP_FAILED);
	CHECK(macnv_metal_buf_wrap(ctx, prot_none, 0u, size, MACNV_METAL_FLAG_ZERO_COPY_ONLY,
	                           tracked_backing_free, &tr, &buf) == -EXDEV);
	CHECK(buf == NULL);
	CHECK(tr.calls == 0);

	struct free_tracker tr_staged = {.do_munmap = true};
	CHECK(macnv_metal_buf_wrap(ctx, prot_none, 0u, size, MACNV_METAL_FLAG_ALLOW_STAGED,
	                           tracked_backing_free, &tr_staged, &buf) == 0);
	struct macnv_metal_buf_info bi;
	CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);
	CHECK(!bi.is_zero_copy && bi.mtl_buffer != NULL);
	CHECK(macnv_metal_buf_destroy(buf) == 0);
	CHECK(tr_staged.calls == 1 && tr_staged.last_ptr == prot_none &&
	      tr_staged.last_size == size);

	CHECK(macnv_metal_buf_get_info(NULL, &bi) == -EINVAL);
	CHECK(macnv_metal_buf_destroy(NULL) == -EINVAL);
	CHECK(macnv_metal_buf_retain_user(NULL) == -EINVAL);
	macnv_metal_buf_release_user(NULL);
	CHECK(macnv_metal_buf_sync_to_nv(NULL, 0u, 0u) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_metal(NULL, 0u, 0u) == -EINVAL);
	CHECK(tr.calls == 0);

	munmap(ptr, size);
	macnv_metal_ctx_destroy(ctx);
	return 0;
}

static int test_pipeline_compile_errors(void)
{
	macnv_metal_ctx_t *ctx = NULL;
	CHECK(macnv_metal_ctx_create(&ctx) == 0);

	char err[256];
	macnv_metal_pipeline_t *pipe = (macnv_metal_pipeline_t *)(uintptr_t)0x1u;
	CHECK(macnv_metal_pipeline_compile_msl(ctx, "kernel void broken(", "broken", &pipe, err,
	                                       sizeof(err)) == -EINVAL);
	CHECK(pipe == NULL);
	CHECK(err[0] != '\0');
	CHECK(macnv_metal_pipeline_compile_msl(ctx, k_affine_msl, "missing_fn", &pipe, err,
	                                       sizeof(err)) == -ENOENT);
	CHECK(strstr(err, "not found") != NULL);
	CHECK(macnv_metal_pipeline_compile_msl(NULL, k_affine_msl, "affine_u32", &pipe, err,
	                                       sizeof(err)) == -EINVAL);
	CHECK(macnv_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32", NULL, NULL, 0u) ==
	      -EINVAL);
	macnv_metal_pipeline_destroy(NULL);

	macnv_metal_ctx_destroy(ctx);
	return 0;
}

/*
 * 256 KiB shm_open + MAP_SHARED slab wrapped with newBufferWithBytesNoCopy:. The kernel
 * mutates the shared pages in place: results are read straight through cpu_ptr and through a
 * second, independent mapping of the same shm object, with no sync call and no memcpy.
 */
static int test_zero_copy_shm_256k_shader(void)
{
	macnv_metal_ctx_t *ctx = NULL;
	CHECK(macnv_metal_ctx_create(&ctx) == 0);

	const size_t size = 256u * 1024u;
	const uint32_t elems = (uint32_t)(size / sizeof(uint32_t));
	int fd = open_shm(size);
	CHECK(fd >= 0);
	void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	void *alias = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
	close(fd);
	CHECK(ptr != MAP_FAILED && alias != MAP_FAILED && ptr != alias);
	CHECK(((uintptr_t)ptr & (PAGE - 1u)) == 0u);

	struct free_tracker tr = {.do_munmap = true};
	macnv_metal_buf_t *buf = NULL;
	const uint64_t gpuva = 0x7f1234560000ULL;
	CHECK(macnv_metal_buf_wrap(ctx, ptr, gpuva, size, MACNV_METAL_FLAG_ZERO_COPY_ONLY,
	                           tracked_backing_free, &tr, &buf) == 0);

	struct macnv_metal_buf_info bi;
	memset(&bi, 0, sizeof(bi));
	CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);
	CHECK(bi.cpu_ptr == ptr && bi.nv_gpuva == gpuva && bi.size == size);
	CHECK(bi.mtl_buffer != NULL);
	CHECK(bi.is_zero_copy == true);

	char err[256];
	macnv_metal_pipeline_t *pipe = NULL;
	CHECK(macnv_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32", &pipe, err,
	                                       sizeof(err)) == 0);

	/* Full buffer, no sync calls at all. */
	uint32_t *u32 = ptr;
	const uint32_t *view = alias;
	for (uint32_t i = 0u; i < elems; i++)
		u32[i] = i;
	uint32_t bias = 7u;
	CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias, sizeof(bias), elems, true) == 0);
	for (uint32_t i = 0u; i < elems; i++) {
		CHECK(u32[i] == i * 3u + 7u);
		CHECK(view[i] == i * 3u + 7u);
	}

	/* Slice at byte_offset = 16 KiB touches only that page; barrier-only syncs. */
	for (uint32_t i = 0u; i < elems; i++)
		u32[i] = 1000u + i;
	const uint32_t slice = (uint32_t)(PAGE / sizeof(uint32_t));
	uint32_t bias2 = 11u;
	CHECK(macnv_metal_buf_sync_to_metal(buf, PAGE, PAGE) == 0);
	CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, PAGE, &bias2, sizeof(bias2), slice, true) ==
	      0);
	CHECK(macnv_metal_buf_sync_to_nv(buf, PAGE, PAGE) == 0);
	for (uint32_t i = 0u; i < elems; i++) {
		uint32_t base = 1000u + i;
		uint32_t want = (i >= slice && i < 2u * slice) ? base * 3u + 11u : base;
		CHECK(u32[i] == want && view[i] == want);
	}

	/* Async dispatch followed by queue_wait_idle. */
	CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias, sizeof(bias), elems, false) == 0);
	CHECK(macnv_metal_queue_wait_idle(ctx) == 0);
	CHECK(view[0] == 1000u * 3u + 7u);

	/* Dispatch and sync argument guards. */
	CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 2u, &bias, sizeof(bias), 1u, true) ==
	      -EINVAL);
	CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, size, &bias, sizeof(bias), 1u, true) ==
	      -EINVAL);
	CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias, sizeof(bias), 0u, true) ==
	      -EINVAL);
	CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, NULL, 4u, 1u, true) == -EINVAL);
	CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias, 4097u, 1u, true) == -EINVAL);
	CHECK(macnv_metal_dispatch_1d(NULL, pipe, buf, 0u, &bias, sizeof(bias), 1u, true) ==
	      -EINVAL);
	CHECK(macnv_metal_buf_sync_to_nv(buf, size, 1u) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_metal(buf, SIZE_MAX, 16u) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_nv(buf, size, 0u) == 0);

	macnv_metal_pipeline_destroy(pipe);
	CHECK(macnv_metal_buf_destroy(buf) == 0);
	CHECK(tr.calls == 1 && tr.last_ptr == ptr && tr.last_size == size);
	munmap(alias, size);
	macnv_metal_ctx_destroy(ctx);
	return 0;
}

/* FORCE_STAGED: the kernel works on a private copy; data moves only on explicit sync. */
static int test_force_staged_baseline(void)
{
	macnv_metal_ctx_t *ctx = NULL;
	CHECK(macnv_metal_ctx_create(&ctx) == 0);

	const size_t size = 4u * PAGE;
	const uint32_t elems = (uint32_t)(size / sizeof(uint32_t));
	const uint32_t slice = (uint32_t)(PAGE / sizeof(uint32_t));
	void *ptr = alloc_shm_slab(size);
	CHECK(ptr != MAP_FAILED);

	struct free_tracker tr = {.do_munmap = true};
	macnv_metal_buf_t *buf = NULL;
	CHECK(macnv_metal_buf_wrap(ctx, ptr, 0x1000u, size, MACNV_METAL_FLAG_FORCE_STAGED,
	                           tracked_backing_free, &tr, &buf) == 0);
	struct macnv_metal_buf_info bi;
	CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);
	CHECK(bi.is_zero_copy == false && bi.mtl_buffer != NULL && bi.cpu_ptr == ptr);

	macnv_metal_pipeline_t *pipe = NULL;
	CHECK(macnv_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32", &pipe, NULL, 0u) ==
	      0);

	uint32_t *u32 = ptr;
	for (uint32_t i = 0u; i < elems; i++)
		u32[i] = i ^ 0xA5A5u;
	CHECK(macnv_metal_buf_sync_to_metal(buf, 0u, size) == 0);
	uint32_t bias = 5u;
	CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias, sizeof(bias), elems, true) == 0);

	/* Host memory still holds pre-kernel data. */
	for (uint32_t i = 0u; i < elems; i++)
		CHECK(u32[i] == (i ^ 0xA5A5u));

	/* Partial sync copies exactly the second page back. */
	CHECK(macnv_metal_buf_sync_to_nv(buf, PAGE, PAGE) == 0);
	for (uint32_t i = 0u; i < elems; i++) {
		uint32_t base = i ^ 0xA5A5u;
		uint32_t want = (i >= slice && i < 2u * slice) ? base * 3u + 5u : base;
		CHECK(u32[i] == want);
	}

	CHECK(macnv_metal_buf_sync_to_nv(buf, 0u, size) == 0);
	for (uint32_t i = 0u; i < elems; i++)
		CHECK(u32[i] == (i ^ 0xA5A5u) * 3u + 5u);

	macnv_metal_pipeline_destroy(pipe);
	CHECK(macnv_metal_buf_destroy(buf) == 0);
	CHECK(tr.calls == 1);
	macnv_metal_ctx_destroy(ctx);
	return 0;
}

/* Ring over a wrapped buffer: -EBUSY destroy guard and full handoff in both modes. */
static int test_ring_attach_and_busy_guard(void)
{
	macnv_metal_ctx_t *ctx = NULL;
	CHECK(macnv_metal_ctx_create(&ctx) == 0);
	macnv_metal_pipeline_t *pipe = NULL;
	CHECK(macnv_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32", &pipe, NULL, 0u) ==
	      0);

	for (int mode = 0; mode < 2; mode++) {
		const uint32_t slots = 4u;
		const size_t stride = PAGE;
		const size_t arena = slots * stride;
		const uint32_t slot_elems = (uint32_t)(stride / sizeof(uint32_t));
		const uint32_t flags =
			mode == 0 ? MACNV_METAL_FLAG_ZERO_COPY_ONLY : MACNV_METAL_FLAG_FORCE_STAGED;

		void *ptr = alloc_shm_slab(arena);
		CHECK(ptr != MAP_FAILED);
		struct free_tracker tr = {.do_munmap = true};
		macnv_metal_buf_t *buf = NULL;
		CHECK(macnv_metal_buf_wrap(ctx, ptr, 0u, arena, flags, tracked_backing_free, &tr,
		                           &buf) == 0);

		macnv_metal_ring_t *ring = NULL;
		CHECK(macnv_metal_ring_create_for_buf(NULL, slots, stride, &ring) == -EINVAL);
		CHECK(macnv_metal_ring_create_for_buf(buf, slots, stride, NULL) == -EINVAL);
		CHECK(macnv_metal_ring_create_for_buf(buf, slots + 1u, stride, &ring) == -EINVAL);
		CHECK(ring == NULL);
		/* Failed creates take no active user; the final buf destroy proves it. */
		CHECK(macnv_metal_ring_create_for_buf(buf, slots, stride, &ring) == 0);
		CHECK(macnv_metal_buf_destroy(buf) == -EBUSY);
		CHECK(tr.calls == 0);

		/* 2 laps; even handoffs Metal -> NV, odd handoffs NV -> Metal. */
		for (uint32_t iter = 0u; iter < 2u * slots; iter++) {
			struct macnv_metal_ring_slot w, r;
			CHECK(macnv_metal_ring_acquire_write(ring, 0u, &w) == 0);
			CHECK(w.slot_index == iter % slots);
			CHECK(w.byte_offset == (size_t)(iter % slots) * stride);

			uint32_t *slot_u32 = (uint32_t *)((uint8_t *)ptr + w.byte_offset);
			uint32_t bias = 19u + iter;
			for (uint32_t i = 0u; i < slot_elems; i++)
				slot_u32[i] = (iter << 16) | i;

			if ((iter & 1u) == 0u) {
				/* Metal produces: seed, run the kernel, then the publish sync must make
				 * the results visible at cpu_ptr for the NV-side consumer. */
				CHECK(macnv_metal_buf_sync_to_metal(buf, w.byte_offset, stride) ==
				      0);
				CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, w.byte_offset, &bias,
				                              sizeof(bias), slot_elems, true) == 0);
				CHECK(macnv_metal_ring_publish(ring, w.slot_index, stride,
				                               MACNV_METAL_DIR_METAL_TO_NV,
				                               iter) == 0);
				CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r) == 0);
				CHECK(r.direction == MACNV_METAL_DIR_METAL_TO_NV);
			} else {
				/* NV produces host data; the publish sync must deliver it to Metal. */
				CHECK(macnv_metal_ring_publish(ring, w.slot_index, stride,
				                               MACNV_METAL_DIR_NV_TO_METAL,
				                               iter) == 0);
				CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r) == 0);
				CHECK(r.direction == MACNV_METAL_DIR_NV_TO_METAL);
				CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, r.byte_offset, &bias,
				                              sizeof(bias), slot_elems, true) == 0);
				CHECK(macnv_metal_buf_sync_to_nv(buf, r.byte_offset, stride) == 0);
			}
			CHECK(r.slot_index == w.slot_index && r.tag == iter && r.seq == iter + 1u);
			CHECK(r.payload_bytes == stride);

			for (uint32_t i = 0u; i < slot_elems; i++)
				CHECK(slot_u32[i] == ((iter << 16) | i) * 3u + bias);
			CHECK(macnv_metal_ring_release_read(ring, r.slot_index) == 0);
			CHECK(macnv_metal_buf_destroy(buf) == -EBUSY);
		}

		CHECK(macnv_metal_ring_destroy(ring) == 0);
		CHECK(macnv_metal_buf_destroy(buf) == 0);
		CHECK(tr.calls == 1 && tr.last_ptr == ptr);
	}

	macnv_metal_pipeline_destroy(pipe);
	macnv_metal_ctx_destroy(ctx);
	return 0;
}

struct order_probe {
	void *mtl_buffer;
	unsigned long retain_in_free;
	int calls;
};

static void order_probe_free(void *backing_ctx, void *cpu_ptr, size_t size)
{
	struct order_probe *p = backing_ctx;
	(void)cpu_ptr;
	(void)size;
	p->calls++;
	p->retain_in_free = objc_retain_count(p->mtl_buffer);
}

/*
 * The MTLBuffer must be released strictly before backing_free runs. The test holds its own
 * reference so the object survives destroy, then observes inside backing_free that the
 * library's reference is already gone. A second pass munmaps inside backing_free right after
 * GPU use, 32 times, which must never fault.
 */
static int test_strict_teardown_order(void)
{
	macnv_metal_ctx_t *ctx = NULL;
	CHECK(macnv_metal_ctx_create(&ctx) == 0);

	for (int mode = 0; mode < 2; mode++) {
		const uint32_t flags =
			mode == 0 ? MACNV_METAL_FLAG_ZERO_COPY_ONLY : MACNV_METAL_FLAG_FORCE_STAGED;
		void *ptr = alloc_shm_slab(PAGE);
		CHECK(ptr != MAP_FAILED);

		struct order_probe probe = {0};
		macnv_metal_buf_t *buf = NULL;
		CHECK(macnv_metal_buf_wrap(ctx, ptr, 0u, PAGE, flags, order_probe_free, &probe,
		                           &buf) == 0);
		struct macnv_metal_buf_info bi;
		CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);
		probe.mtl_buffer = bi.mtl_buffer;

		objc_send_void(bi.mtl_buffer, "retain");
		unsigned long before = objc_retain_count(bi.mtl_buffer);
		CHECK(before >= 2u);
		CHECK(macnv_metal_buf_destroy(buf) == 0);
		CHECK(probe.calls == 1);
		CHECK(probe.retain_in_free == before - 1u);
		objc_send_void(bi.mtl_buffer, "release");
		munmap(ptr, PAGE);
	}

	macnv_metal_pipeline_t *pipe = NULL;
	CHECK(macnv_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32", &pipe, NULL, 0u) ==
	      0);
	const size_t size = 4u * PAGE;
	const uint32_t elems = (uint32_t)(size / sizeof(uint32_t));
	for (int iter = 0; iter < 32; iter++) {
		void *ptr = alloc_shm_slab(size);
		CHECK(ptr != MAP_FAILED);
		struct free_tracker tr = {.do_munmap = true};
		macnv_metal_buf_t *buf = NULL;
		CHECK(macnv_metal_buf_wrap(ctx, ptr, 0u, size, MACNV_METAL_FLAG_ZERO_COPY_ONLY,
		                           tracked_backing_free, &tr, &buf) == 0);
		uint32_t *u32 = ptr;
		u32[0] = (uint32_t)iter;
		uint32_t bias = 1u;
		CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias, sizeof(bias), elems,
		                              true) == 0);
		CHECK(u32[0] == (uint32_t)iter * 3u + 1u);
		CHECK(macnv_metal_buf_destroy(buf) == 0);
		CHECK(tr.calls == 1 && tr.last_ptr == ptr && tr.last_size == size);
	}

	macnv_metal_pipeline_destroy(pipe);
	macnv_metal_ctx_destroy(ctx);
	return 0;
}

struct async_probe {
	uint32_t expect;
	size_t mismatches;
	int calls;
};

static void async_probe_free(void *backing_ctx, void *cpu_ptr, size_t size)
{
	struct async_probe *p = backing_ctx;
	const uint32_t *w = cpu_ptr;
	p->calls++;
	for (size_t i = 0; i < size / sizeof(uint32_t); i++) {
		if (w[i] != p->expect)
			p->mismatches++;
	}
	munmap(cpu_ptr, size);
}

/*
 * Destroying a buffer right after asynchronous dispatches must wait for them: backing_free must
 * observe every element updated by all of them before it unmaps the memory the GPU wrote.
 */
static int test_async_dispatch_destroy_waits(void)
{
	macnv_metal_ctx_t *ctx = NULL;
	CHECK(macnv_metal_ctx_create(&ctx) == 0);
	macnv_metal_pipeline_t *pipe = NULL;
	CHECK(macnv_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32", &pipe, NULL, 0u) ==
	      0);

	const size_t size = 256u * PAGE; /* 4 MiB */
	const uint32_t elems = (uint32_t)(size / sizeof(uint32_t));
	for (int iter = 0; iter < 8; iter++) {
		void *ptr = alloc_shm_slab(size);
		CHECK(ptr != MAP_FAILED);
		memset(ptr, 0, size);
		/* Eight x -> 3x + 1 passes over zero. */
		struct async_probe probe = {.expect = 3280u};
		macnv_metal_buf_t *buf = NULL;
		CHECK(macnv_metal_buf_wrap(ctx, ptr, 0u, size, MACNV_METAL_FLAG_ZERO_COPY_ONLY,
		                           async_probe_free, &probe, &buf) == 0);
		uint32_t bias = 1u;
		for (int k = 0; k < 8; k++)
			CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias, sizeof(bias),
			                              elems, false) == 0);
		CHECK(macnv_metal_buf_destroy(buf) == 0);
		CHECK(probe.calls == 1);
		CHECK(probe.mismatches == 0u);
	}

	macnv_metal_pipeline_destroy(pipe);
	macnv_metal_ctx_destroy(ctx);
	return 0;
}

/*
 * The context may go first: buf_destroy() never touches it, still waits for the asynchronous
 * dispatches committed on the buffer, and only then hands the backing memory back.
 */
static int test_ctx_destroy_before_buf_destroy(void)
{
	const size_t size = 256u * PAGE; /* 4 MiB */
	const uint32_t elems = (uint32_t)(size / sizeof(uint32_t));
	for (int iter = 0; iter < 4; iter++) {
		macnv_metal_ctx_t *ctx = NULL;
		CHECK(macnv_metal_ctx_create(&ctx) == 0);
		macnv_metal_pipeline_t *pipe = NULL;
		CHECK(macnv_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32", &pipe, NULL,
		                                       0u) == 0);
		void *ptr = alloc_shm_slab(size);
		CHECK(ptr != MAP_FAILED);
		memset(ptr, 0, size);
		struct async_probe probe = {.expect = 3280u};
		macnv_metal_buf_t *buf = NULL;
		CHECK(macnv_metal_buf_wrap(ctx, ptr, 0u, size, MACNV_METAL_FLAG_ZERO_COPY_ONLY,
		                           async_probe_free, &probe, &buf) == 0);
		uint32_t bias = 1u;
		for (int k = 0; k < 8; k++)
			CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias, sizeof(bias),
			                              elems, false) == 0);
		macnv_metal_pipeline_destroy(pipe);
		macnv_metal_ctx_destroy(ctx);
		CHECK(probe.calls == 0);
		CHECK(macnv_metal_buf_destroy(buf) == 0);
		CHECK(probe.calls == 1);
		CHECK(probe.mismatches == 0u);
	}
	return 0;
}

int main(void)
{
	static const struct {
		const char *name;
		int (*fn)(void);
	} suites[] = {
		{"ctx_and_device_info", test_ctx_and_device_info},
		{"wrap_validation", test_wrap_validation},
		{"pipeline_compile_errors", test_pipeline_compile_errors},
		{"zero_copy_shm_256k_shader", test_zero_copy_shm_256k_shader},
		{"force_staged_baseline", test_force_staged_baseline},
		{"ring_attach_and_busy_guard", test_ring_attach_and_busy_guard},
		{"strict_teardown_order", test_strict_teardown_order},
		{"async_dispatch_destroy_waits", test_async_dispatch_destroy_waits},
		{"ctx_destroy_before_buf_destroy", test_ctx_destroy_before_buf_destroy},
	};
	const size_t n = sizeof(suites) / sizeof(suites[0]);

	size_t failed = 0u;
	for (size_t i = 0u; i < n; i++) {
		int rc = suites[i].fn();
		printf("[%s] %s\n", rc == 0 ? "PASS" : "FAIL", suites[i].name);
		if (rc != 0)
			failed++;
	}
	printf("macnv_metal_offline: %zu/%zu suites passed\n", n - failed, n);
	return failed == 0u ? 0 : 1;
}
