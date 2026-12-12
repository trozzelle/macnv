/*
 * macnv metal adapter offline tests (Apple Silicon, no NVIDIA GPU required): the header-only
 * CUDA adapter in <macnv/metal_cuda.h> against mock cuMemHostAlloc / cuMemHostGetDevicePointer
 * / cuMemFreeHost functions backed by MAP_SHARED anonymous memory.
 *
 * Covers argument validation and the size-overflow boundary, page rounding and flag
 * forwarding, every rollback path (no leaked host allocation or closure, *out_buf always NULL),
 * the backing-free closure, zero-copy and staged sync helpers, ring attachment and publish-driven
 * sync, active-user counting, independent concurrent allocations, MTLBuffer-release-before-
 * host_free ordering, and buffer lifetime across asynchronous dispatches and context teardown.
 *
 * Link with macnv_metal.mm, macnv_metal_ring.c, -framework Metal -framework Foundation.
 */

#include "macnv/metal.h"

#include <errno.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

/*
 * The adapter's backing closure is heap-allocated inside the header. Route its malloc/free
 * through counters so every test can assert the closure is freed exactly once (and inject a
 * closure allocation failure). <stdlib.h> is already included, so only the header's own calls
 * are redirected.
 */
static int g_closure_allocs;
static int g_closure_frees;
static bool g_closure_malloc_fail;

static void *counting_malloc(size_t n)
{
	if (g_closure_malloc_fail)
		return NULL;
	void *p = malloc(n);
	if (p)
		g_closure_allocs++;
	return p;
}

static void counting_free(void *p)
{
	if (p)
		g_closure_frees++;
	free(p);
}

#define malloc counting_malloc
#define free counting_free
#include "macnv/metal_cuda.h"
#undef malloc
#undef free

static int closures_live(void)
{
	return g_closure_allocs - g_closure_frees;
}

#define PAGE ((size_t)MACNV_METAL_PAGE_SIZE)
#define PAGE_MASK (PAGE - 1u)

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
			return 1;                                                                  \
		}                                                                                  \
	} while (0)

/* CUDA driver values used by the mocks (no CUDA headers are needed). */
#define MOCK_CU_HOSTALLOC_PORTABLE 0x01u
#define MOCK_CU_HOSTALLOC_WRITECOMBINED 0x04u
#define MOCK_CUDA_ERROR_INVALID_VALUE 1
#define MOCK_CUDA_ERROR_OUT_OF_MEMORY 2
#define MOCK_CUDA_ERROR_INVALID_CONTEXT 201

static const char *k_affine_msl = "#include <metal_stdlib>\n"
				  "using namespace metal;\n"
				  "kernel void affine_u32(device uint *buf [[buffer(0)]],\n"
				  "                       constant uint &bias [[buffer(1)]],\n"
				  "                       uint id [[thread_position_in_grid]]) {\n"
				  "    buf[id] = buf[id] * 3u + bias;\n"
				  "}\n";

/* Objective-C runtime probes used only to observe MTLBuffer state from C. */
static void objc_send_void(void *obj, const char *sel)
{
	((void (*)(id, SEL))objc_msgSend)((id)obj, sel_registerName(sel));
}

static unsigned long objc_send_ulong(void *obj, const char *sel)
{
	return ((unsigned long (*)(id, SEL))objc_msgSend)((id)obj, sel_registerName(sel));
}

static void *mtl_contents(void *mtl_buffer)
{
	return ((void *(*)(id, SEL))objc_msgSend)((id)mtl_buffer, sel_registerName("contents"));
}

/* ---- Mock CUDA driver ---- */

enum mock_alloc_mode {
	MOCK_ALLOC_OK,         /* page-aligned read/write MAP_SHARED memory */
	MOCK_ALLOC_FAIL,       /* returns alloc_rc, *pp untouched */
	MOCK_ALLOC_NULL,       /* returns success with *pp == NULL */
	MOCK_ALLOC_MISALIGNED, /* 4 KiB past a 16 KiB boundary */
	MOCK_ALLOC_PROT_NONE,  /* page-aligned but inaccessible: Metal refuses zero-copy */
	MOCK_ALLOC_UNMAPPED,   /* page-aligned address that is never mapped or dereferenced */
};

#define MOCK_MAX_ALLOCS 8
#define MOCK_UNMAPPED_ADDR ((uintptr_t)1u << 40)

struct mock_alloc {
	void *base;      /* mmap() base, or NULL when unmapped */
	size_t map_size; /* mmap() length */
	void *ptr;       /* pointer handed to the adapter */
	size_t size;     /* size requested by the adapter */
	bool live;
};

struct mock_cuda {
	enum mock_alloc_mode alloc_mode;
	int alloc_rc;
	int get_dptr_rc;
	bool zero_dptr;
	int free_rc;
	uint64_t dptr_base;
	struct mock_alloc allocs[MOCK_MAX_ALLOCS];
	int alloc_calls;
	int get_dptr_calls;
	int free_calls;
	size_t last_alloc_size;
	unsigned int last_alloc_flags;
	unsigned int last_get_dptr_flags;
	void *last_get_dptr_ptr;
	void *last_freed;
	int unknown_frees;
	/* When set, host_free samples the MTLBuffer retain count before unmapping. */
	void *probe_mtl_buffer;
	unsigned long retain_in_free;
	/* When set, host_free counts uint32_t words != expect_word before unmapping. */
	bool verify_words;
	uint32_t expect_word;
	size_t word_mismatches;
};

static struct mock_cuda g_cu;

static void mock_cuda_reset(void)
{
	memset(&g_cu, 0, sizeof(g_cu));
	g_cu.alloc_rc = MOCK_CUDA_ERROR_OUT_OF_MEMORY;
	g_cu.dptr_base = 0x00007f0000000000ULL;
	g_closure_allocs = 0;
	g_closure_frees = 0;
	g_closure_malloc_fail = false;
}

static int mock_live_count(void)
{
	int n = 0;
	for (int i = 0; i < MOCK_MAX_ALLOCS; i++)
		n += g_cu.allocs[i].live ? 1 : 0;
	return n;
}

static int mock_find(const void *p)
{
	for (int i = 0; i < MOCK_MAX_ALLOCS; i++) {
		if (g_cu.allocs[i].live && g_cu.allocs[i].ptr == p)
			return i;
	}
	return -1;
}

/* Distinct, page-aligned NVIDIA VA per allocation slot. */
static uint64_t mock_dptr_for_slot(int slot)
{
	return g_cu.dptr_base + ((uint64_t)slot << 32);
}

static int mock_host_alloc(void **pp, size_t bytesize, unsigned int flags)
{
	g_cu.alloc_calls++;
	g_cu.last_alloc_size = bytesize;
	g_cu.last_alloc_flags = flags;
	if (g_cu.alloc_mode == MOCK_ALLOC_FAIL)
		return g_cu.alloc_rc;
	if (g_cu.alloc_mode == MOCK_ALLOC_NULL) {
		*pp = NULL;
		return 0;
	}

	int slot = -1;
	for (int i = 0; i < MOCK_MAX_ALLOCS; i++) {
		if (!g_cu.allocs[i].live) {
			slot = i;
			break;
		}
	}
	if (slot < 0)
		return MOCK_CUDA_ERROR_OUT_OF_MEMORY;

	struct mock_alloc *a = &g_cu.allocs[slot];
	memset(a, 0, sizeof(*a));
	a->size = bytesize;
	if (g_cu.alloc_mode == MOCK_ALLOC_UNMAPPED) {
		a->ptr = (void *)MOCK_UNMAPPED_ADDR;
	} else {
		const bool misaligned = g_cu.alloc_mode == MOCK_ALLOC_MISALIGNED;
		const int prot = g_cu.alloc_mode == MOCK_ALLOC_PROT_NONE ? PROT_NONE
		                                                         : PROT_READ | PROT_WRITE;
		a->map_size = misaligned ? bytesize + PAGE : bytesize;
		a->base = mmap(NULL, a->map_size, prot, MAP_SHARED | MAP_ANON, -1, 0);
		if (a->base == MAP_FAILED)
			return MOCK_CUDA_ERROR_OUT_OF_MEMORY;
		a->ptr = misaligned ? (uint8_t *)a->base + 4096u : a->base;
	}
	a->live = true;
	*pp = a->ptr;
	return 0;
}

static int mock_host_get_device_pointer(uint64_t *pdptr, void *p, unsigned int flags)
{
	g_cu.get_dptr_calls++;
	g_cu.last_get_dptr_flags = flags;
	g_cu.last_get_dptr_ptr = p;
	if (g_cu.get_dptr_rc != 0)
		return g_cu.get_dptr_rc;
	const int slot = mock_find(p);
	if (slot < 0)
		return MOCK_CUDA_ERROR_INVALID_VALUE;
	*pdptr = g_cu.zero_dptr ? 0u : mock_dptr_for_slot(slot);
	return 0;
}

static int mock_host_free(void *p)
{
	g_cu.free_calls++;
	g_cu.last_freed = p;
	const int slot = mock_find(p);
	if (slot < 0) {
		g_cu.unknown_frees++;
		return MOCK_CUDA_ERROR_INVALID_VALUE;
	}
	struct mock_alloc *a = &g_cu.allocs[slot];
	if (g_cu.probe_mtl_buffer)
		g_cu.retain_in_free = objc_send_ulong(g_cu.probe_mtl_buffer, "retainCount");
	if (g_cu.verify_words && a->base) {
		const uint32_t *w = a->ptr;
		for (size_t i = 0u; i < a->size / sizeof(uint32_t); i++) {
			if (w[i] != g_cu.expect_word)
				g_cu.word_mismatches++;
		}
	}
	if (a->base)
		munmap(a->base, a->map_size);
	memset(a, 0, sizeof(*a));
	return g_cu.free_rc;
}

static const struct macnv_metal_cuda_fns k_cuda_fns = {
	.host_alloc = mock_host_alloc,
	.host_get_device_pointer = mock_host_get_device_pointer,
	.host_free = mock_host_free,
};

/* ---- Suites ---- */

static int test_argument_validation(macnv_metal_ctx_t *ctx)
{
	macnv_metal_buf_t *const sentinel = (macnv_metal_buf_t *)(uintptr_t)0x1u;
	macnv_metal_buf_t *buf = sentinel;
	struct macnv_metal_cuda_fns bad;

	mock_cuda_reset();

	CHECK(macnv_metal_cuda_alloc(NULL, &k_cuda_fns, PAGE, 0u, 0u, &buf) == -EINVAL);
	CHECK(buf == NULL);
	buf = sentinel;
	CHECK(macnv_metal_cuda_alloc(ctx, NULL, PAGE, 0u, 0u, &buf) == -EINVAL);
	CHECK(buf == NULL);

	bad = k_cuda_fns;
	bad.host_alloc = NULL;
	buf = sentinel;
	CHECK(macnv_metal_cuda_alloc(ctx, &bad, PAGE, 0u, 0u, &buf) == -EINVAL);
	CHECK(buf == NULL);
	bad = k_cuda_fns;
	bad.host_get_device_pointer = NULL;
	buf = sentinel;
	CHECK(macnv_metal_cuda_alloc(ctx, &bad, PAGE, 0u, 0u, &buf) == -EINVAL);
	CHECK(buf == NULL);
	bad = k_cuda_fns;
	bad.host_free = NULL;
	buf = sentinel;
	CHECK(macnv_metal_cuda_alloc(ctx, &bad, PAGE, 0u, 0u, &buf) == -EINVAL);
	CHECK(buf == NULL);
	memset(&bad, 0, sizeof(bad));
	CHECK(macnv_metal_cuda_alloc(ctx, &bad, PAGE, 0u, 0u, &buf) == -EINVAL);

	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, PAGE, 0u, 0u, NULL) == -EINVAL);
	buf = sentinel;
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, 0u, 0u, 0u, &buf) == -EINVAL);
	CHECK(buf == NULL);
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, SIZE_MAX, 0u, 0u, &buf) == -EINVAL);
	/* The smallest size whose page round-up would overflow size_t. */
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, SIZE_MAX - PAGE_MASK + 1u, 0u, 0u, &buf) ==
	      -EINVAL);

	/* Validation never reaches the driver or allocates the closure. */
	CHECK(g_cu.alloc_calls == 0 && g_cu.get_dptr_calls == 0 && g_cu.free_calls == 0);
	CHECK(g_closure_allocs == 0);

	/* The largest size that still rounds up passes validation and reaches host_alloc. */
	g_cu.alloc_mode = MOCK_ALLOC_FAIL;
	buf = sentinel;
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, SIZE_MAX - PAGE_MASK, 0u, 0u, &buf) ==
	      -ENOMEM);
	CHECK(buf == NULL);
	CHECK(g_cu.alloc_calls == 1 && g_cu.last_alloc_size == (SIZE_MAX & ~PAGE_MASK));
	CHECK(g_cu.get_dptr_calls == 0 && g_cu.free_calls == 0);
	CHECK(g_closure_allocs == 1 && closures_live() == 0);
	return 0;
}

static int test_rounding_and_flags(macnv_metal_ctx_t *ctx)
{
	static const struct {
		size_t request;
		size_t expect;
	} sizes[] = {
		{1u, PAGE},
		{PAGE - 1u, PAGE},
		{PAGE, PAGE},
		{PAGE + 1u, 2u * PAGE},
		{20000u, 2u * PAGE},
		{3u * PAGE, 3u * PAGE},
		{3u * PAGE + 1u, 4u * PAGE},
	};
	static const struct {
		unsigned int cuda_flags;
		unsigned int expect;
	} flags[] = {
		{0u, MACNV_METAL_CUDA_HOSTALLOC_DEVICEMAP},
		{MOCK_CU_HOSTALLOC_PORTABLE,
	         MOCK_CU_HOSTALLOC_PORTABLE | MACNV_METAL_CUDA_HOSTALLOC_DEVICEMAP},
		{MACNV_METAL_CUDA_HOSTALLOC_DEVICEMAP, MACNV_METAL_CUDA_HOSTALLOC_DEVICEMAP},
		{MOCK_CU_HOSTALLOC_PORTABLE | MOCK_CU_HOSTALLOC_WRITECOMBINED,
	         MOCK_CU_HOSTALLOC_PORTABLE | MOCK_CU_HOSTALLOC_WRITECOMBINED |
	                 MACNV_METAL_CUDA_HOSTALLOC_DEVICEMAP},
	};

	for (size_t s = 0u; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
		for (size_t f = 0u; f < sizeof(flags) / sizeof(flags[0]); f++) {
			mock_cuda_reset();
			macnv_metal_buf_t *buf = NULL;
			CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, sizes[s].request,
			                             flags[f].cuda_flags,
			                             MACNV_METAL_FLAG_ZERO_COPY_ONLY, &buf) == 0);
			CHECK(buf != NULL);
			CHECK(g_cu.alloc_calls == 1 && g_cu.last_alloc_size == sizes[s].expect);
			CHECK(g_cu.last_alloc_flags == flags[f].expect);
			CHECK(g_cu.get_dptr_calls == 1 && g_cu.last_get_dptr_flags == 0u);
			CHECK(g_cu.last_get_dptr_ptr == g_cu.allocs[0].ptr);
			CHECK(g_cu.free_calls == 0 && mock_live_count() == 1);
			CHECK(g_closure_allocs == 1 && closures_live() == 1);

			struct macnv_metal_buf_info bi;
			memset(&bi, 0, sizeof(bi));
			CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);
			CHECK(bi.cpu_ptr == g_cu.allocs[0].ptr);
			CHECK(bi.nv_gpuva == mock_dptr_for_slot(0));
			CHECK(bi.size == sizes[s].expect && bi.is_zero_copy == true);
			CHECK(bi.mtl_buffer != NULL);
			CHECK(objc_send_ulong(bi.mtl_buffer, "length") == bi.size);
			CHECK(mtl_contents(bi.mtl_buffer) == bi.cpu_ptr);

			/* The whole rounded range is backed and shared with the MTLBuffer. */
			memset(bi.cpu_ptr, 0xA5, bi.size);
			const uint8_t *view = mtl_contents(bi.mtl_buffer);
			CHECK(view[0] == 0xA5u && view[bi.size - 1u] == 0xA5u);

			CHECK(macnv_metal_buf_destroy(buf) == 0);
			CHECK(g_cu.free_calls == 1 && g_cu.last_freed == bi.cpu_ptr);
			CHECK(g_cu.unknown_frees == 0 && mock_live_count() == 0);
			CHECK(closures_live() == 0);
			CHECK(g_cu.get_dptr_calls == 1);
		}
	}
	return 0;
}

/* Run one failing allocation and check *out_buf, the error, and that nothing is left live. */
static int expect_rollback(macnv_metal_ctx_t *ctx, uint32_t metal_flags, size_t size, int expect_rc,
                           int expect_frees)
{
	macnv_metal_buf_t *buf = (macnv_metal_buf_t *)(uintptr_t)0x1u;
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, size, 0u, metal_flags, &buf) == expect_rc);
	CHECK(buf == NULL);
	CHECK(g_cu.alloc_calls == 1);
	CHECK(g_cu.free_calls == expect_frees);
	CHECK(g_cu.unknown_frees == 0);
	CHECK(mock_live_count() == 0);
	CHECK(g_closure_allocs == 1 && closures_live() == 0);
	return 0;
}

static int test_rollback_paths(macnv_metal_ctx_t *ctx)
{
	struct macnv_metal_device_info info;
	CHECK(macnv_metal_get_device_info(ctx, &info) == 0);

	/* host_alloc errors map to -ENOMEM with nothing to free. */
	const int alloc_errors[] = {MOCK_CUDA_ERROR_OUT_OF_MEMORY, MOCK_CUDA_ERROR_INVALID_VALUE,
	                            MOCK_CUDA_ERROR_INVALID_CONTEXT, -1};
	for (size_t i = 0u; i < sizeof(alloc_errors) / sizeof(alloc_errors[0]); i++) {
		mock_cuda_reset();
		g_cu.alloc_mode = MOCK_ALLOC_FAIL;
		g_cu.alloc_rc = alloc_errors[i];
		CHECK(expect_rollback(ctx, 0u, PAGE, -ENOMEM, 0) == 0);
		CHECK(g_cu.get_dptr_calls == 0);
	}

	/* Closure allocation failure: -ENOMEM before the driver is touched. */
	mock_cuda_reset();
	g_closure_malloc_fail = true;
	macnv_metal_buf_t *buf = (macnv_metal_buf_t *)(uintptr_t)0x1u;
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, PAGE, 0u, 0u, &buf) == -ENOMEM);
	CHECK(buf == NULL && g_cu.alloc_calls == 0 && g_cu.free_calls == 0);
	CHECK(closures_live() == 0);

	/* host_alloc "success" with a NULL pointer is still -ENOMEM and frees nothing. */
	mock_cuda_reset();
	g_cu.alloc_mode = MOCK_ALLOC_NULL;
	CHECK(expect_rollback(ctx, 0u, PAGE, -ENOMEM, 0) == 0);
	CHECK(g_cu.get_dptr_calls == 0);

	/* Device-pointer errors and a zero device pointer free the allocation with -EIO. */
	const int dptr_errors[] = {MOCK_CUDA_ERROR_INVALID_VALUE, MOCK_CUDA_ERROR_INVALID_CONTEXT};
	for (size_t i = 0u; i < sizeof(dptr_errors) / sizeof(dptr_errors[0]); i++) {
		mock_cuda_reset();
		g_cu.get_dptr_rc = dptr_errors[i];
		CHECK(expect_rollback(ctx, 0u, 3u * PAGE, -EIO, 1) == 0);
		CHECK(g_cu.get_dptr_calls == 1 && g_cu.last_freed == g_cu.last_get_dptr_ptr);
	}
	mock_cuda_reset();
	g_cu.zero_dptr = true;
	CHECK(expect_rollback(ctx, 0u, PAGE, -EIO, 1) == 0);

	/* A host_free error during rollback does not change the reported error. */
	mock_cuda_reset();
	g_cu.zero_dptr = true;
	g_cu.free_rc = MOCK_CUDA_ERROR_INVALID_CONTEXT;
	CHECK(expect_rollback(ctx, 0u, PAGE, -EIO, 1) == 0);

	/* macnv_metal_buf_wrap() rejections are returned verbatim after a full rollback. */
	mock_cuda_reset();
	g_cu.alloc_mode = MOCK_ALLOC_MISALIGNED;
	CHECK(expect_rollback(ctx, 0u, PAGE, -EINVAL, 1) == 0);
	CHECK(g_cu.get_dptr_calls == 1);

	mock_cuda_reset();
	g_cu.alloc_mode = MOCK_ALLOC_PROT_NONE;
	CHECK(expect_rollback(ctx, MACNV_METAL_FLAG_ZERO_COPY_ONLY, 2u * PAGE, -EXDEV, 1) == 0);

	mock_cuda_reset();
	CHECK(expect_rollback(ctx, 1u << 7, PAGE, -EINVAL, 1) == 0);
	mock_cuda_reset();
	CHECK(expect_rollback(ctx, UINT32_MAX, PAGE, -EINVAL, 1) == 0);

	/* Larger than the device's maxBufferLength: wrap refuses before touching the memory. */
	if (info.max_buffer_length > 0u && info.max_buffer_length < SIZE_MAX - PAGE) {
		mock_cuda_reset();
		g_cu.alloc_mode = MOCK_ALLOC_UNMAPPED;
		const size_t huge = (size_t)info.max_buffer_length + 1u;
		CHECK(expect_rollback(ctx, MACNV_METAL_FLAG_ALLOW_STAGED, huge, -EINVAL, 1) == 0);
		CHECK(g_cu.last_alloc_size == ((huge + PAGE_MASK) & ~PAGE_MASK));
		CHECK(g_cu.last_freed == (void *)MOCK_UNMAPPED_ADDR);
	}

	/* A failed allocation leaves the mock reusable: the next one succeeds normally. */
	mock_cuda_reset();
	buf = NULL;
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, PAGE, 0u, 0u, &buf) == 0);
	CHECK(macnv_metal_buf_destroy(buf) == 0);
	CHECK(g_cu.free_calls == 1 && mock_live_count() == 0 && closures_live() == 0);
	return 0;
}

static struct macnv_metal_cuda_backing_ *new_closure(void)
{
	struct macnv_metal_cuda_backing_ *closure = counting_malloc(sizeof(*closure));
	if (closure)
		closure->host_free = mock_host_free;
	return closure;
}

static int test_backing_free_closure(void)
{
	/* NULL closure is a no-op. */
	mock_cuda_reset();
	macnv_metal_cuda_backing_free_(NULL, (void *)(uintptr_t)PAGE, PAGE);
	CHECK(g_cu.free_calls == 0 && g_closure_frees == 0);

	/* A NULL cpu_ptr frees only the closure. */
	struct macnv_metal_cuda_backing_ *closure = new_closure();
	CHECK(closure != NULL);
	macnv_metal_cuda_backing_free_(closure, NULL, PAGE);
	CHECK(g_cu.free_calls == 0 && closures_live() == 0);

	/* Otherwise host_free runs exactly once on cpu_ptr; size is not forwarded. */
	void *p = NULL;
	CHECK(mock_host_alloc(&p, 2u * PAGE, 0u) == 0);
	closure = new_closure();
	CHECK(closure != NULL);
	macnv_metal_cuda_backing_free_(closure, p, 1u);
	CHECK(g_cu.free_calls == 1 && g_cu.last_freed == p);
	CHECK(g_cu.unknown_frees == 0 && mock_live_count() == 0 && closures_live() == 0);

	/* host_free errors are ignored; the closure is still released. */
	CHECK(mock_host_alloc(&p, PAGE, 0u) == 0);
	g_cu.free_rc = MOCK_CUDA_ERROR_INVALID_CONTEXT;
	closure = new_closure();
	CHECK(closure != NULL);
	macnv_metal_cuda_backing_free_(closure, p, PAGE);
	CHECK(g_cu.free_calls == 2 && mock_live_count() == 0 && closures_live() == 0);
	CHECK(g_closure_allocs == 3 && g_closure_frees == 3);
	return 0;
}

static int check_sync_range_validation(macnv_metal_buf_t *buf, size_t size)
{
	CHECK(macnv_metal_buf_sync_to_nv(NULL, 0u, 0u) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_metal(NULL, 0u, 0u) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_nv(buf, 0u, size) == 0);
	CHECK(macnv_metal_buf_sync_to_metal(buf, 0u, size) == 0);
	CHECK(macnv_metal_buf_sync_to_nv(buf, size, 0u) == 0);
	CHECK(macnv_metal_buf_sync_to_metal(buf, size, 0u) == 0);
	CHECK(macnv_metal_buf_sync_to_nv(buf, size + 1u, 0u) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_metal(buf, size + 1u, 0u) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_nv(buf, 0u, size + 1u) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_metal(buf, 0u, size + 1u) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_nv(buf, PAGE, size) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_metal(buf, PAGE, size) == -EINVAL);
	/* offset + bytes wrapping around size_t must not pass the range check. */
	CHECK(macnv_metal_buf_sync_to_nv(buf, PAGE, SIZE_MAX) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_metal(buf, PAGE, SIZE_MAX) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_nv(buf, SIZE_MAX, 1u) == -EINVAL);
	CHECK(macnv_metal_buf_sync_to_metal(buf, SIZE_MAX, 1u) == -EINVAL);
	return 0;
}

static int test_zero_copy_sync(macnv_metal_ctx_t *ctx)
{
	mock_cuda_reset();
	const size_t size = 2u * PAGE;
	macnv_metal_buf_t *buf = NULL;
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, size, 0u, MACNV_METAL_FLAG_ALLOW_STAGED,
	                             &buf) == 0);
	struct macnv_metal_buf_info bi;
	CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);
	/* ALLOW_STAGED still prefers zero-copy when Metal accepts the range. */
	CHECK(bi.is_zero_copy == true && mtl_contents(bi.mtl_buffer) == bi.cpu_ptr);

	/* Zero-copy sync is a barrier only: it never copies or modifies data. */
	uint8_t *cpu = bi.cpu_ptr;
	for (size_t i = 0u; i < size; i++)
		cpu[i] = (uint8_t)(i * 7u);
	CHECK(macnv_metal_buf_sync_to_metal(buf, 0u, size) == 0);
	CHECK(macnv_metal_buf_sync_to_nv(buf, PAGE, PAGE) == 0);
	for (size_t i = 0u; i < size; i++)
		CHECK(cpu[i] == (uint8_t)(i * 7u));

	CHECK(check_sync_range_validation(buf, size) == 0);
	CHECK(g_cu.free_calls == 0);
	CHECK(macnv_metal_buf_destroy(buf) == 0);
	CHECK(g_cu.free_calls == 1 && mock_live_count() == 0);
	return 0;
}

static int test_staged_sync_and_dispatch(macnv_metal_ctx_t *ctx, macnv_metal_pipeline_t *pipe)
{
	/* Metal refuses an inaccessible range; ALLOW_STAGED falls back to a private copy. */
	mock_cuda_reset();
	g_cu.alloc_mode = MOCK_ALLOC_PROT_NONE;
	macnv_metal_buf_t *buf = NULL;
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, PAGE, 0u, MACNV_METAL_FLAG_ALLOW_STAGED,
	                             &buf) == 0);
	struct macnv_metal_buf_info bi;
	CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);
	CHECK(bi.is_zero_copy == false && bi.cpu_ptr == g_cu.allocs[0].ptr);
	CHECK(bi.nv_gpuva == mock_dptr_for_slot(0) && bi.size == PAGE);
	CHECK(mtl_contents(bi.mtl_buffer) != bi.cpu_ptr);
	CHECK(macnv_metal_buf_destroy(buf) == 0);
	CHECK(g_cu.free_calls == 1 && mock_live_count() == 0);

	/* FORCE_STAGED on accessible memory: directional copies of exactly the named range. */
	mock_cuda_reset();
	const size_t size = 2u * PAGE;
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, size, 0u, MACNV_METAL_FLAG_FORCE_STAGED,
	                             &buf) == 0);
	CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);
	CHECK(bi.is_zero_copy == false);
	uint8_t *cpu = bi.cpu_ptr;
	uint8_t *mtl = mtl_contents(bi.mtl_buffer);
	CHECK(mtl != NULL && mtl != cpu);

	memset(cpu, 0x11, size);
	memset(mtl, 0x00, size);
	CHECK(macnv_metal_buf_sync_to_metal(buf, PAGE, PAGE) == 0);
	CHECK(mtl[0] == 0x00u && mtl[PAGE - 1u] == 0x00u);
	CHECK(mtl[PAGE] == 0x11u && mtl[size - 1u] == 0x11u);

	memset(mtl, 0x22, 64u);
	CHECK(macnv_metal_buf_sync_to_nv(buf, 0u, 64u) == 0);
	CHECK(cpu[0] == 0x22u && cpu[63] == 0x22u && cpu[64] == 0x11u);
	CHECK(cpu[PAGE] == 0x11u);

	/* Zero-length syncs copy nothing. */
	memset(mtl, 0x33, size);
	CHECK(macnv_metal_buf_sync_to_nv(buf, 0u, 0u) == 0);
	CHECK(cpu[0] == 0x22u);
	CHECK(check_sync_range_validation(buf, size) == 0);

	/* Staged A/B: the kernel's result reaches cpu_ptr only after sync_to_nv. */
	uint32_t *u32 = bi.cpu_ptr;
	const uint32_t elems = (uint32_t)(size / sizeof(uint32_t));
	for (uint32_t i = 0u; i < elems; i++)
		u32[i] = i;
	CHECK(macnv_metal_buf_sync_to_metal(buf, 0u, size) == 0);
	uint32_t bias = 5u;
	CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias, sizeof(bias), elems, true) == 0);
	CHECK(u32[1] == 1u && u32[elems - 1u] == elems - 1u);
	CHECK(macnv_metal_buf_sync_to_nv(buf, 0u, size) == 0);
	for (uint32_t i = 0u; i < elems; i++)
		CHECK(u32[i] == i * 3u + 5u);

	CHECK(macnv_metal_buf_destroy(buf) == 0);
	CHECK(g_cu.free_calls == 1 && mock_live_count() == 0);
	return 0;
}

static int test_ring_interop(macnv_metal_ctx_t *ctx)
{
	for (int mode = 0; mode < 2; mode++) {
		const bool staged = mode == 1;
		const uint32_t slots = 4u;
		const size_t stride = PAGE;
		mock_cuda_reset();
		macnv_metal_buf_t *buf = NULL;
		CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, slots * stride - 100u,
		                             MOCK_CU_HOSTALLOC_PORTABLE,
		                             staged ? MACNV_METAL_FLAG_FORCE_STAGED
		                                    : MACNV_METAL_FLAG_ZERO_COPY_ONLY,
		                             &buf) == 0);
		struct macnv_metal_buf_info bi;
		CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);
		CHECK(bi.size == slots * stride && bi.is_zero_copy == !staged);
		uint8_t *cpu = bi.cpu_ptr;
		uint8_t *mtl = mtl_contents(bi.mtl_buffer);
		memset(cpu, 0, bi.size);
		if (staged)
			memset(mtl, 0, bi.size);

		/* Invalid creates take no active user (the final destroy proves it). */
		macnv_metal_ring_t *ring = (macnv_metal_ring_t *)(uintptr_t)0x1u;
		CHECK(macnv_metal_ring_create_for_buf(NULL, slots, stride, &ring) == -EINVAL);
		CHECK(macnv_metal_ring_create_for_buf(buf, slots, stride, NULL) == -EINVAL);
		ring = NULL;
		CHECK(macnv_metal_ring_create_for_buf(buf, slots + 1u, stride, &ring) == -EINVAL);
		CHECK(macnv_metal_ring_create_for_buf(buf, 0u, stride, &ring) == -EINVAL);
		CHECK(macnv_metal_ring_create_for_buf(buf, slots, stride + 1u, &ring) == -EINVAL);
		CHECK(macnv_metal_ring_create_for_buf(buf, slots, 0u, &ring) == -EINVAL);
		CHECK(ring == NULL);

		/* Two rings over one buffer each hold an active user. */
		macnv_metal_ring_t *ring_a = NULL, *ring_b = NULL;
		CHECK(macnv_metal_ring_create_for_buf(buf, slots, stride, &ring_a) == 0);
		CHECK(macnv_metal_ring_create_for_buf(buf, 2u, 2u * stride, &ring_b) == 0);
		CHECK(macnv_metal_buf_destroy(buf) == -EBUSY);
		CHECK(macnv_metal_ring_destroy(ring_b) == 0);
		CHECK(macnv_metal_buf_destroy(buf) == -EBUSY);
		CHECK(g_cu.free_calls == 0);

		struct macnv_metal_ring_stats st;
		CHECK(macnv_metal_ring_get_stats(ring_a, &st) == 0);
		CHECK(st.slot_count == slots && st.slot_stride == stride &&
		      st.arena_size == bi.size);

		/* Metal -> NV handoff of a partial payload: only payload_bytes are published. */
		struct macnv_metal_ring_slot w, r;
		CHECK(macnv_metal_ring_acquire_write(ring_a, 0u, &w) == 0);
		CHECK(w.slot_index == 0u && w.byte_offset == 0u && w.capacity == stride);
		uint8_t *metal_side = staged ? mtl : cpu;
		memset(metal_side + w.byte_offset, 0x5A, stride);
		CHECK(macnv_metal_ring_publish(ring_a, w.slot_index, 64u,
		                               MACNV_METAL_DIR_METAL_TO_NV, 0xA1u) == 0);
		CHECK(macnv_metal_ring_acquire_read(ring_a, 0u, &r) == 0);
		CHECK(r.slot_index == 0u && r.payload_bytes == 64u && r.tag == 0xA1u &&
		      r.seq == 1u);
		CHECK(r.direction == MACNV_METAL_DIR_METAL_TO_NV);
		CHECK(cpu[0] == 0x5Au && cpu[63] == 0x5Au);
		CHECK(cpu[64] == (staged ? 0x00u : 0x5Au));
		CHECK(macnv_metal_ring_release_read(ring_a, r.slot_index) == 0);

		/* NV -> Metal handoff on the next slot. */
		CHECK(macnv_metal_ring_acquire_write(ring_a, 0u, &w) == 0);
		CHECK(w.slot_index == 1u && w.byte_offset == stride);
		memset(cpu + w.byte_offset, 0xC3, stride);
		CHECK(macnv_metal_ring_publish(ring_a, w.slot_index, stride,
		                               MACNV_METAL_DIR_NV_TO_METAL, 0xB2u) == 0);
		CHECK(macnv_metal_ring_acquire_read(ring_a, 0u, &r) == 0);
		CHECK(r.slot_index == 1u && r.seq == 2u &&
		      r.direction == MACNV_METAL_DIR_NV_TO_METAL);
		CHECK(mtl[stride] == 0xC3u && mtl[2u * stride - 1u] == 0xC3u);
		CHECK(mtl[2u * stride] == 0x00u);
		CHECK(macnv_metal_ring_release_read(ring_a, r.slot_index) == 0);

		/* Invalid publishes leave the slot writable; an in-flight slot blocks destroy. */
		CHECK(macnv_metal_ring_acquire_write(ring_a, 0u, &w) == 0);
		CHECK(macnv_metal_ring_publish(ring_a, w.slot_index, 64u, 7u, 0u) == -EINVAL);
		CHECK(macnv_metal_ring_publish(ring_a, w.slot_index, stride + 1u,
		                               MACNV_METAL_DIR_METAL_TO_NV, 0u) == -EINVAL);
		CHECK(macnv_metal_ring_destroy(ring_a) == -EBUSY);
		CHECK(macnv_metal_buf_destroy(buf) == -EBUSY);
		CHECK(macnv_metal_ring_reset(ring_a) == 0);
		CHECK(macnv_metal_ring_get_stats(ring_a, &st) == 0);
		CHECK(st.publishes == 2u && st.releases == 2u && st.free_slots == slots);
		CHECK(st.bytes_published == 64u + stride && st.sync_errors == 0u);

		CHECK(macnv_metal_ring_destroy(ring_a) == 0);
		CHECK(g_cu.free_calls == 0);
		CHECK(macnv_metal_buf_destroy(buf) == 0);
		CHECK(g_cu.free_calls == 1 && g_cu.last_freed == bi.cpu_ptr);
		CHECK(mock_live_count() == 0);
	}
	return 0;
}

static int test_active_users(macnv_metal_ctx_t *ctx)
{
	CHECK(macnv_metal_buf_retain_user(NULL) == -EINVAL);
	macnv_metal_buf_release_user(NULL);
	CHECK(macnv_metal_buf_destroy(NULL) == -EINVAL);

	mock_cuda_reset();
	macnv_metal_buf_t *buf = NULL;
	CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, PAGE, 0u, 0u, &buf) == 0);

	CHECK(macnv_metal_buf_retain_user(buf) == 0);
	CHECK(macnv_metal_buf_retain_user(buf) == 0);
	CHECK(macnv_metal_buf_destroy(buf) == -EBUSY);
	macnv_metal_buf_release_user(buf);
	CHECK(macnv_metal_buf_destroy(buf) == -EBUSY);
	macnv_metal_buf_release_user(buf);

	/* Releasing at zero saturates instead of wrapping: one retain still blocks destroy. */
	macnv_metal_buf_release_user(buf);
	CHECK(macnv_metal_buf_retain_user(buf) == 0);
	CHECK(macnv_metal_buf_destroy(buf) == -EBUSY);
	CHECK(g_cu.free_calls == 0 && mock_live_count() == 1);
	macnv_metal_buf_release_user(buf);

	CHECK(macnv_metal_buf_destroy(buf) == 0);
	CHECK(g_cu.free_calls == 1 && mock_live_count() == 0);
	return 0;
}

static int test_independent_allocations(macnv_metal_ctx_t *ctx)
{
	enum { N = 5 };
	static const size_t req[N] = {1u, PAGE, 3u * PAGE + 7u, 2u * PAGE, 5u * PAGE};
	static const uint32_t mflags[N] = {
		MACNV_METAL_FLAG_ZERO_COPY_ONLY, MACNV_METAL_FLAG_FORCE_STAGED,
		MACNV_METAL_FLAG_ALLOW_STAGED,   MACNV_METAL_FLAG_ZERO_COPY_ONLY,
		MACNV_METAL_FLAG_FORCE_STAGED,
	};
	macnv_metal_buf_t *bufs[N] = {NULL};
	struct macnv_metal_buf_info infos[N];

	mock_cuda_reset();
	for (int i = 0; i < N; i++) {
		CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, req[i], 0u, mflags[i], &bufs[i]) ==
		      0);
		CHECK(macnv_metal_buf_get_info(bufs[i], &infos[i]) == 0);
		CHECK(infos[i].size == ((req[i] + PAGE_MASK) & ~PAGE_MASK));
		CHECK(infos[i].nv_gpuva == mock_dptr_for_slot(i));
		CHECK(infos[i].is_zero_copy == (mflags[i] != MACNV_METAL_FLAG_FORCE_STAGED));
		memset(infos[i].cpu_ptr, 0x10 + i, infos[i].size);
		for (int j = 0; j < i; j++) {
			CHECK(infos[i].cpu_ptr != infos[j].cpu_ptr);
			CHECK(infos[i].mtl_buffer != infos[j].mtl_buffer);
		}
	}
	CHECK(mock_live_count() == N && g_cu.free_calls == 0 && closures_live() == N);

	/* Out-of-order teardown frees exactly each buffer's own allocation. */
	static const int order[N] = {2, 0, 4, 1, 3};
	for (int k = 0; k < N; k++) {
		const int i = order[k];
		const uint8_t *p = infos[i].cpu_ptr;
		CHECK(p[0] == (uint8_t)(0x10 + i) && p[infos[i].size - 1u] == (uint8_t)(0x10 + i));
		CHECK(macnv_metal_buf_destroy(bufs[i]) == 0);
		CHECK(g_cu.free_calls == k + 1 && g_cu.last_freed == infos[i].cpu_ptr);
		CHECK(mock_live_count() == N - k - 1 && closures_live() == N - k - 1);
	}
	CHECK(g_cu.unknown_frees == 0);
	return 0;
}

static int test_teardown_order(macnv_metal_ctx_t *ctx)
{
	for (int mode = 0; mode < 2; mode++) {
		mock_cuda_reset();
		macnv_metal_buf_t *buf = NULL;
		CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, 2u * PAGE, 0u,
		                             mode == 0 ? MACNV_METAL_FLAG_ZERO_COPY_ONLY
		                                       : MACNV_METAL_FLAG_FORCE_STAGED,
		                             &buf) == 0);
		struct macnv_metal_buf_info bi;
		CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);

		/* Hold an extra reference so the MTLBuffer can be observed inside host_free. */
		objc_send_void(bi.mtl_buffer, "retain");
		const unsigned long before = objc_send_ulong(bi.mtl_buffer, "retainCount");
		g_cu.probe_mtl_buffer = bi.mtl_buffer;
		/* host_free failures are not surfaced by destroy. */
		g_cu.free_rc = MOCK_CUDA_ERROR_INVALID_CONTEXT;
		CHECK(macnv_metal_buf_destroy(buf) == 0);
		CHECK(g_cu.free_calls == 1 && g_cu.last_freed == bi.cpu_ptr);
		CHECK(g_cu.retain_in_free == before - 1u);
		CHECK(g_cu.get_dptr_calls == 1 && mock_live_count() == 0);
		objc_send_void(bi.mtl_buffer, "release");
	}
	return 0;
}

/*
 * Destroying a CUDA-backed buffer right after asynchronous dispatches waits for them before
 * host_free, also when the context and pipeline were destroyed first.
 */
static int test_async_dispatch_lifetime(void)
{
	const size_t size = 64u * PAGE; /* 1 MiB */
	const uint32_t elems = (uint32_t)(size / sizeof(uint32_t));
	for (int ctx_first = 0; ctx_first < 2; ctx_first++) {
		for (int iter = 0; iter < 4; iter++) {
			macnv_metal_ctx_t *ctx = NULL;
			CHECK(macnv_metal_ctx_create(&ctx) == 0);
			macnv_metal_pipeline_t *pipe = NULL;
			CHECK(macnv_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32",
			                                       &pipe, NULL, 0u) == 0);

			mock_cuda_reset();
			macnv_metal_buf_t *buf = NULL;
			CHECK(macnv_metal_cuda_alloc(ctx, &k_cuda_fns, size, 0u,
			                             MACNV_METAL_FLAG_ZERO_COPY_ONLY, &buf) == 0);
			struct macnv_metal_buf_info bi;
			CHECK(macnv_metal_buf_get_info(buf, &bi) == 0);
			memset(bi.cpu_ptr, 0, size);

			/* Six x -> 3x + 1 passes over zero. */
			g_cu.verify_words = true;
			g_cu.expect_word = 364u;
			uint32_t bias = 1u;
			for (int k = 0; k < 6; k++)
				CHECK(macnv_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias,
				                              sizeof(bias), elems, false) == 0);
			if (ctx_first) {
				macnv_metal_pipeline_destroy(pipe);
				macnv_metal_ctx_destroy(ctx);
				CHECK(g_cu.free_calls == 0);
			}
			CHECK(macnv_metal_buf_destroy(buf) == 0);
			CHECK(g_cu.free_calls == 1 && g_cu.word_mismatches == 0u);
			CHECK(mock_live_count() == 0);
			if (!ctx_first) {
				macnv_metal_pipeline_destroy(pipe);
				macnv_metal_ctx_destroy(ctx);
			}
		}
	}
	return 0;
}

int main(void)
{
	macnv_metal_ctx_t *ctx = NULL;
	int rc = macnv_metal_ctx_create(&ctx);
	if (rc != 0 || !ctx) {
		fprintf(stderr, "FAIL: macnv_metal_ctx_create returned %d\n", rc);
		return 1;
	}
	macnv_metal_pipeline_t *pipe = NULL;
	rc = macnv_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32", &pipe, NULL, 0u);
	if (rc != 0) {
		fprintf(stderr, "FAIL: macnv_metal_pipeline_compile_msl returned %d\n", rc);
		macnv_metal_ctx_destroy(ctx);
		return 1;
	}

	/* Suites share the mock driver state, so they run strictly in this order. */
	size_t n = 0u, failed = 0u;
#define RUN_SUITE(name, call)                                                                      \
	do {                                                                                       \
		const int suite_rc = (call);                                                       \
		printf("[%s] %s\n", suite_rc == 0 ? "PASS" : "FAIL", name);                        \
		n++;                                                                               \
		if (suite_rc != 0)                                                                 \
			failed++;                                                                  \
	} while (0)
	RUN_SUITE("argument_validation", test_argument_validation(ctx));
	RUN_SUITE("rounding_and_flags", test_rounding_and_flags(ctx));
	RUN_SUITE("rollback_paths", test_rollback_paths(ctx));
	RUN_SUITE("backing_free_closure", test_backing_free_closure());
	RUN_SUITE("zero_copy_sync", test_zero_copy_sync(ctx));
	RUN_SUITE("staged_sync_and_dispatch", test_staged_sync_and_dispatch(ctx, pipe));
	RUN_SUITE("ring_interop", test_ring_interop(ctx));
	RUN_SUITE("active_users", test_active_users(ctx));
	RUN_SUITE("independent_allocations", test_independent_allocations(ctx));
	RUN_SUITE("teardown_order", test_teardown_order(ctx));
	RUN_SUITE("async_dispatch_lifetime", test_async_dispatch_lifetime());
#undef RUN_SUITE

	macnv_metal_pipeline_destroy(pipe);
	macnv_metal_ctx_destroy(ctx);
	printf("macnv_metal_adapters: %zu/%zu suites passed\n", n - failed, n);
	return failed == 0u ? 0 : 1;
}
