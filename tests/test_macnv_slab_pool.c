/*
 * macnv DART slab pool tests: POSIX shm multi-segment adapter, pre-allocation, best-fit
 * split/coalesce, cross-slab non-coalescing, dynamic growth / oversized slabs / OOM, segment
 * validation, 4 KiB IOVA expansion across DART segment boundaries, VA->slab and slab fd lookups,
 * default teardown, argument validation, a multithreaded alloc/free stress run, owner isolation,
 * per-owner slab quotas, slabs retained for a live process, and whole-slab scrubbing outside the
 * pool lock.
 *
 * Link with -pthread on platforms that need it.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv_slab_pool.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_fail;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);   \
			g_fail++;                                                                  \
		}                                                                                  \
	} while (0)

#define KIB(n) ((size_t)(n) * 1024u)
#define PAGE ((size_t)MACNV_SLAB_PAGE_SIZE)
#define MMU ((size_t)MACNV_SLAB_MMU_PAGE_SIZE)

/* ------------------------------------------------------------------------- */
/* POSIX shm adapter                                                          */
/* ------------------------------------------------------------------------- */

struct shm_adapter {
	/* Explicit segment layout (used verbatim) or, when nlayout == 0, `split` generated segments. */
	const struct macnv_slab_segment *layout;
	size_t nlayout;
	size_t split;
	uint64_t next_iova; /* generated segments: disjoint, 1 MiB apart */
	int fail_after;     /* < 0: never; else fail call #fail_after on */
	unsigned alloc_calls;
	unsigned release_calls;
	unsigned name_seq;
	int fds[MACNV_SLAB_MAX_SLABS * 2];
	size_t nfds;
};

static int shm_alloc_slab(void *ctx, size_t requested_bytes, struct macnv_slab_backing *out)
{
	struct shm_adapter *a = (struct shm_adapter *)ctx;
	unsigned call_no = a->alloc_calls++;
	if (a->fail_after >= 0 && call_no >= (unsigned)a->fail_after)
		return -1;

	char name[32];
	snprintf(name, sizeof(name), "/mnvsp%d_%u", (int)getpid(), a->name_seq++);
	int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd < 0)
		return -1;
	shm_unlink(name);
	if (ftruncate(fd, (off_t)requested_bytes) != 0) {
		close(fd);
		return -1;
	}
	void *p = mmap(NULL, requested_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (p == MAP_FAILED) {
		close(fd);
		return -1;
	}
	out->cpu_base = (uint8_t *)p;
	out->size = requested_bytes;
	out->shm_fd = fd;
	if (a->nfds < sizeof(a->fds) / sizeof(a->fds[0]))
		a->fds[a->nfds++] = fd;

	if (a->nlayout > 0) {
		out->nsegments = a->nlayout;
		memcpy(out->segments, a->layout, a->nlayout * sizeof(a->layout[0]));
		return 0;
	}
	size_t nseg = a->split ? a->split : 1u;
	size_t seg_len = (requested_bytes / nseg) & ~(MMU - 1u);
	size_t off = 0;
	for (size_t i = 0; i < nseg; i++) {
		size_t len = (i + 1 == nseg) ? requested_bytes - off : seg_len;
		out->segments[i].iova = a->next_iova;
		out->segments[i].len = len;
		a->next_iova += len + (1u << 20);
		off += len;
	}
	out->nsegments = nseg;
	return 0;
}

static void shm_release_slab(void *ctx, const struct macnv_slab_backing *slab)
{
	struct shm_adapter *a = (struct shm_adapter *)ctx;
	a->release_calls++;
	munmap(slab->cpu_base, slab->size);
	close(slab->shm_fd);
}

static struct macnv_slab_allocator_ops shm_ops(struct shm_adapter *a)
{
	struct macnv_slab_allocator_ops ops = {
		.ctx = a,
		.alloc_slab = shm_alloc_slab,
		.release_slab = shm_release_slab,
	};
	return ops;
}

static struct shm_adapter shm_adapter_split(size_t split)
{
	struct shm_adapter a;
	memset(&a, 0, sizeof(a));
	a.split = split;
	a.next_iova = 0x40000000ULL;
	a.fail_after = -1;
	return a;
}

static struct shm_adapter shm_adapter_layout(const struct macnv_slab_segment *layout, size_t n)
{
	struct shm_adapter a = shm_adapter_split(1);
	a.layout = layout;
	a.nlayout = n;
	return a;
}

/* ------------------------------------------------------------------------- */
/* Arena adapter: hands out CPU-VA adjacent slabs from one mapping            */
/* ------------------------------------------------------------------------- */

struct arena_adapter {
	uint8_t *base;
	size_t size;
	size_t used;
	unsigned release_calls;
};

static int arena_alloc_slab(void *ctx, size_t requested_bytes, struct macnv_slab_backing *out)
{
	struct arena_adapter *a = (struct arena_adapter *)ctx;
	if (requested_bytes > a->size - a->used)
		return -1;
	out->cpu_base = a->base + a->used;
	out->size = requested_bytes;
	out->shm_fd = -1;
	out->nsegments = 1;
	out->segments[0].iova = 0x80000000ULL + a->used;
	out->segments[0].len = requested_bytes;
	a->used += requested_bytes;
	return 0;
}

static void arena_release_slab(void *ctx, const struct macnv_slab_backing *slab)
{
	(void)slab;
	((struct arena_adapter *)ctx)->release_calls++;
}

/* ------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* ------------------------------------------------------------------------- */

static struct macnv_slab_pool *make_pool(size_t initial, size_t max, size_t slab_size,
                                         const struct macnv_slab_allocator_ops *ops)
{
	struct macnv_slab_pool_config cfg = {
		.initial_slabs = initial,
		.max_slabs = max,
		.slab_size_bytes = slab_size,
		.page_size = PAGE,
	};
	struct macnv_slab_pool *pool = NULL;
	CHECK(macnv_slab_pool_create(&cfg, ops, &pool) == 0);
	CHECK(pool != NULL);
	return pool;
}

static bool all_bytes(const uint8_t *p, size_t len, uint8_t v)
{
	for (size_t i = 0; i < len; i++) {
		if (p[i] != v)
			return false;
	}
	return true;
}

/* Independent reference: IOVA of slab offset off under an explicit segment layout. */
static uint64_t ref_iova(const struct macnv_slab_segment *segs, uint64_t off)
{
	for (size_t i = 0;; i++) {
		if (off < segs[i].len)
			return segs[i].iova + off;
		off -= segs[i].len;
	}
}

/* ------------------------------------------------------------------------- */
/* Tests                                                                      */
/* ------------------------------------------------------------------------- */

static void test_preallocate(void)
{
	struct shm_adapter a = shm_adapter_split(2);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool *pool = make_pool(2, 2, KIB(256), &ops);
	if (!pool)
		return;

	struct macnv_slab_pool_stats st;
	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.slab_count == 2);
	CHECK(st.max_slab_count == 2);
	CHECK(st.pool_bytes == 2 * KIB(256));
	CHECK(st.used_bytes == 0);
	CHECK(st.alloc_count == 0 && st.free_count == 0);
	/* Second slab's last segment ends at the highest IOVA handed out. */
	CHECK(st.max_iova_end == a.next_iova - (1u << 20));
	CHECK(a.alloc_calls == 2);

	macnv_slab_pool_destroy(pool);
	CHECK(a.release_calls == 2);
}

static void test_best_fit_split_coalesce(void)
{
	/* One 128 KiB slab in 4 DART segments of 32 KiB, 16 KiB pages. */
	struct shm_adapter a = shm_adapter_split(4);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool *pool = make_pool(1, 1, 8 * PAGE, &ops);
	if (!pool)
		return;

	struct macnv_slab_alloc_info A, B, C, D, E;
	CHECK(macnv_slab_pool_alloc(pool, 1, &A) == 0); /* rounds up to one page */
	CHECK(macnv_slab_pool_alloc(pool, 2 * PAGE, &B) == 0);
	CHECK(macnv_slab_pool_alloc(pool, PAGE, &C) == 0);
	CHECK(macnv_slab_pool_alloc(pool, 4 * PAGE, &D) == 0);
	CHECK(A.alloc_size == PAGE && A.slab_offset == 0);
	CHECK(B.slab_offset == PAGE && C.slab_offset == 3 * PAGE && D.slab_offset == 4 * PAGE);
	CHECK((uint8_t *)B.cpu_addr == (uint8_t *)A.cpu_addr + PAGE);
	CHECK(A.slab_total_size == 8 * PAGE);
	CHECK(A.shm_fd >= 0 && A.shm_fd == D.shm_fd);
	/* B starts mid-segment 0 and ends mid-segment 1; D spans segments 2 and 3. */
	CHECK(B.first_iova == 0x40000000ULL + PAGE);
	CHECK(D.first_iova == 0x40000000ULL + 2 * (KIB(32) + (1u << 20)));

	CHECK(macnv_slab_pool_alloc(pool, 1, &E) == -1); /* full, no growth allowed */
	CHECK(E.cpu_addr == NULL);

	memset(A.cpu_addr, 0xA5, A.alloc_size);
	memset(B.cpu_addr, 0x5A, B.alloc_size); /* writes across a DART segment boundary */

	struct macnv_slab_pool_stats st;
	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.used_bytes == 8 * PAGE && st.peak_bytes == 8 * PAGE && st.alloc_count == 4);

	/* Two holes: B (2 pages) and D (4 pages); a 2-page request must take the tighter B hole. */
	CHECK(macnv_slab_pool_free(pool, B.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, D.cpu_addr) == 0);
	CHECK(macnv_slab_pool_alloc(pool, 2 * PAGE, &E) == 0);
	CHECK(E.cpu_addr == B.cpu_addr && E.slab_offset == B.slab_offset);
	CHECK(all_bytes((const uint8_t *)E.cpu_addr, E.alloc_size, 0)); /* zeroed on reuse */
	CHECK(macnv_slab_pool_free(pool, E.cpu_addr) == 0);

	/* Freeing C merges B+C+D into one 7-page block. */
	CHECK(macnv_slab_pool_free(pool, C.cpu_addr) == 0);
	CHECK(macnv_slab_pool_alloc(pool, 7 * PAGE, &E) == 0);
	CHECK(E.cpu_addr == B.cpu_addr);
	CHECK(macnv_slab_pool_free(pool, E.cpu_addr) == 0);

	/* Freeing A restores the full slab as one block. */
	CHECK(macnv_slab_pool_free(pool, A.cpu_addr) == 0);
	CHECK(macnv_slab_pool_alloc(pool, 8 * PAGE, &E) == 0);
	CHECK(E.cpu_addr == A.cpu_addr && E.alloc_size == 8 * PAGE);
	CHECK(all_bytes((const uint8_t *)E.cpu_addr, E.alloc_size, 0));

	/* Double free and interior pointers are rejected without touching accounting. */
	CHECK(macnv_slab_pool_free(pool, (uint8_t *)E.cpu_addr + PAGE) == -1);
	CHECK(macnv_slab_pool_free(pool, E.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, E.cpu_addr) == -1);

	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.used_bytes == 0);
	CHECK(st.peak_bytes == 8 * PAGE);
	CHECK(st.alloc_count == 7 && st.free_count == 7);
	macnv_slab_pool_destroy(pool);
	CHECK(a.release_calls == 1);
}

static void test_cross_slab_no_coalesce(void)
{
	struct arena_adapter arena = {.size = 2 * KIB(64)};
	void *map = mmap(NULL, arena.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
	CHECK(map != MAP_FAILED);
	if (map == MAP_FAILED)
		return;
	arena.base = (uint8_t *)map;
	struct macnv_slab_allocator_ops ops = {
		.ctx = &arena,
		.alloc_slab = arena_alloc_slab,
		.release_slab = arena_release_slab,
	};
	struct macnv_slab_pool *pool = make_pool(2, 2, KIB(64), &ops);
	if (!pool) {
		munmap(map, arena.size);
		return;
	}

	/* The two slabs are adjacent in CPU VA but must never form one block. */
	struct macnv_slab_alloc_info x, y, z;
	CHECK(macnv_slab_pool_alloc(pool, KIB(128), &x) == -1);
	CHECK(macnv_slab_pool_alloc(pool, KIB(64), &x) == 0);
	CHECK(macnv_slab_pool_alloc(pool, KIB(64), &y) == 0);
	CHECK(x.slab_id != y.slab_id);
	uint8_t *lo = (uint8_t *)x.cpu_addr < (uint8_t *)y.cpu_addr ? (uint8_t *)x.cpu_addr
	                                                            : (uint8_t *)y.cpu_addr;
	uint8_t *hi = lo == (uint8_t *)x.cpu_addr ? (uint8_t *)y.cpu_addr : (uint8_t *)x.cpu_addr;
	CHECK(lo + KIB(64) == hi);
	CHECK(macnv_slab_pool_free(pool, x.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, y.cpu_addr) == 0);

	CHECK(macnv_slab_pool_alloc(pool, KIB(128), &z) == -1);
	CHECK(macnv_slab_pool_alloc(pool, KIB(80), &z) == -1);
	CHECK(macnv_slab_pool_alloc(pool, KIB(64), &z) == 0);
	CHECK(macnv_slab_pool_free(pool, z.cpu_addr) == 0);

	macnv_slab_pool_destroy(pool);
	CHECK(arena.release_calls == 2);
	munmap(map, arena.size);
}

static void test_growth_and_oom(void)
{
	struct shm_adapter a = shm_adapter_split(2);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool *pool = make_pool(1, 3, KIB(64), &ops);
	if (!pool)
		return;

	struct macnv_slab_alloc_info s0, s1, big, more;
	CHECK(macnv_slab_pool_alloc(pool, KIB(64), &s0) == 0);
	CHECK(s0.slab_id == 0);
	CHECK(macnv_slab_pool_alloc(pool, KIB(16), &s1) == 0); /* grows a default-sized slab */
	CHECK(s1.slab_id == 1 && s1.slab_total_size == KIB(64));

	/* Oversized request: the new slab is sized to the request and spans its 2 segments. */
	CHECK(macnv_slab_pool_alloc(pool, KIB(200), &big) == 0);
	CHECK(big.slab_id == 2);
	CHECK(big.alloc_size == KIB(208) && big.slab_total_size == KIB(208));
	CHECK(big.slab_offset == 0);
	memset(big.cpu_addr, 0x11, big.alloc_size);

	/* At max_slabs: anything that does not fit an existing hole fails. */
	CHECK(macnv_slab_pool_alloc(pool, KIB(64), &more) == -1);
	CHECK(a.alloc_calls == 3);
	CHECK(macnv_slab_pool_alloc(pool, KIB(48), &more) == 0);
	CHECK(more.slab_id == 1);

	struct macnv_slab_pool_stats st;
	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.slab_count == 3 && st.max_slab_count == 3);
	CHECK(st.pool_bytes == KIB(64) + KIB(64) + KIB(208));
	CHECK(st.used_bytes == st.pool_bytes);
	macnv_slab_pool_destroy(pool);
	CHECK(a.release_calls == 3);

	/* Adapter failure during growth leaves the pool intact. */
	a = shm_adapter_split(1);
	ops = shm_ops(&a);
	a.fail_after = 1;
	pool = make_pool(1, 2, KIB(32), &ops);
	if (pool) {
		CHECK(macnv_slab_pool_alloc(pool, KIB(32), &s0) == 0);
		CHECK(macnv_slab_pool_alloc(pool, KIB(16), &s1) == -1);
		macnv_slab_pool_get_stats(pool, &st);
		CHECK(st.slab_count == 1 && st.used_bytes == KIB(32));
		CHECK(macnv_slab_pool_free(pool, s0.cpu_addr) == 0);
		macnv_slab_pool_destroy(pool);
	}

	/* Pre-allocation: first slab failing fails create; later failures keep what was made. */
	struct macnv_slab_pool_config cfg = {.initial_slabs = 3, .slab_size_bytes = KIB(32)};
	a = shm_adapter_split(1);
	ops = shm_ops(&a);
	a.fail_after = 0;
	CHECK(macnv_slab_pool_create(&cfg, &ops, &pool) == -1);
	CHECK(pool == NULL);
	a.alloc_calls = 0;
	a.fail_after = 2;
	CHECK(macnv_slab_pool_create(&cfg, &ops, &pool) == 0);
	if (pool) {
		macnv_slab_pool_get_stats(pool, &st);
		CHECK(st.slab_count == 2 && st.max_slab_count == 3);
		macnv_slab_pool_destroy(pool);
	}
	CHECK(a.release_calls == 2);
}

static void test_segment_validation(void)
{
	static const struct macnv_slab_segment misaligned_iova[] = {
		{0x100000, KIB(16)}, {0x200000, KIB(12)}, {0x300800, KIB(16)}};
	static const struct macnv_slab_segment odd_len[] = {
		{0x100000, KIB(16)}, {0x200000, KIB(6)}, {0x300000, KIB(16)}};
	static const struct macnv_slab_segment too_long[] = {{0x100000, KIB(16)},
	                                                     {0x200000, KIB(64)}};
	static const struct macnv_slab_segment overflow[] = {{0x100000, KIB(16)},
	                                                     {UINT64_MAX - 0xfff, KIB(16)}};
	static const struct macnv_slab_segment zero_len[] = {
		{0x100000, KIB(16)}, {0x200000, 0}, {0x300000, KIB(16)}};
	static const struct macnv_slab_segment unusable[] = {{0x100000, KIB(12)},
	                                                     {0x200000, KIB(20)}};
	struct {
		const struct macnv_slab_segment *layout;
		size_t n;
	} cases[] = {
		{misaligned_iova, 3}, {odd_len, 3}, {too_long, 2}, {overflow, 2}, {zero_len, 3},
	};

	/* Each layout keeps exactly the first 16 KiB segment usable. */
	for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
		struct shm_adapter a = shm_adapter_layout(cases[i].layout, cases[i].n);
		struct macnv_slab_allocator_ops ops = shm_ops(&a);
		struct macnv_slab_pool *pool = make_pool(1, 1, KIB(48), &ops);
		if (!pool)
			continue;
		struct macnv_slab_pool_stats st;
		macnv_slab_pool_get_stats(pool, &st);
		CHECK(st.pool_bytes == KIB(16));
		CHECK(st.max_iova_end == 0x100000 + KIB(16));
		struct macnv_slab_alloc_info info;
		CHECK(macnv_slab_pool_alloc(pool, KIB(32), &info) == -1);
		CHECK(macnv_slab_pool_alloc(pool, KIB(16), &info) == 0);
		CHECK(info.first_iova == 0x100000);
		CHECK(info.slab_total_size == KIB(48));
		uint64_t pages[8];
		size_t n = 0;
		CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, KIB(12), KIB(8), pages, 8, &n) ==
		      -1);
		macnv_slab_pool_destroy(pool);
	}

	/* 12 KiB + 20 KiB = 32 KiB rounds to two 16 KiB pages; the second page straddles segments. */
	struct shm_adapter a = shm_adapter_layout(unusable, 2);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool *pool = make_pool(1, 1, KIB(32), &ops);
	if (pool) {
		struct macnv_slab_alloc_info x, y;
		CHECK(macnv_slab_pool_alloc(pool, KIB(16), &x) == 0);
		CHECK(macnv_slab_pool_alloc(pool, KIB(16), &y) == 0);
		CHECK(y.first_iova == 0x200000 + KIB(4));
		macnv_slab_pool_destroy(pool);
	}

	/* A slab with no usable page is rejected and still released. */
	static const struct macnv_slab_segment tiny[] = {{0x100000, KIB(8)}};
	a = shm_adapter_layout(tiny, 1);
	ops = shm_ops(&a);
	pool = NULL;
	struct macnv_slab_pool_config cfg = {.initial_slabs = 1, .slab_size_bytes = KIB(16)};
	CHECK(macnv_slab_pool_create(&cfg, &ops, &pool) == -1);
	CHECK(a.alloc_calls == 1 && a.release_calls == 1);
}

static void test_expand_4k_pages(void)
{
	/* 64 KiB slab: segments of 12, 20, 8 and 24 KiB at scattered IOVAs. */
	static const struct macnv_slab_segment layout[] = {
		{0x7000000ULL, KIB(12)},
		{0x1000000ULL, KIB(20)},
		{0x9000000ULL, KIB(8)},
		{0x3000000ULL, KIB(24)},
	};
	struct shm_adapter a = shm_adapter_layout(layout, 4);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool *pool = make_pool(1, 1, KIB(64), &ops);
	if (!pool)
		return;

	uint64_t pages[32];
	size_t n = 0;

	/* Two segments: [4K, 20K) crosses the 12K boundary. */
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, KIB(4), KIB(16), pages, 4, &n) == 0);
	CHECK(n == 4);
	CHECK(pages[0] == 0x7001000ULL && pages[1] == 0x7002000ULL);
	CHECK(pages[2] == 0x1000000ULL && pages[3] == 0x1001000ULL);

	/* Three segments: [8K, 36K) touches segments 0, 1 and 2. */
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, KIB(8), KIB(28), pages, 32, &n) == 0);
	CHECK(n == 7);
	CHECK(pages[0] == 0x7002000ULL);
	for (size_t i = 0; i < 5; i++)
		CHECK(pages[1 + i] == 0x1000000ULL + i * MMU);
	CHECK(pages[6] == 0x9000000ULL);

	/* Whole slab against the reference walk. */
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, 0, KIB(64), pages, 16, &n) == 0);
	CHECK(n == 16);
	for (size_t i = 0; i < 16; i++)
		CHECK(pages[i] == ref_iova(layout, i * MMU));

	/* Allocations spanning segments are CPU-contiguous and report their first IOVA. */
	struct macnv_slab_alloc_info x, y;
	CHECK(macnv_slab_pool_alloc(pool, KIB(48), &x) == 0);
	CHECK(x.first_iova == 0x7000000ULL);
	memset(x.cpu_addr, 0x3C, x.alloc_size);
	CHECK(macnv_slab_pool_alloc(pool, KIB(16), &y) == 0);
	CHECK(y.slab_offset == KIB(48));
	CHECK(y.first_iova == 0x3000000ULL + KIB(8));
	CHECK(macnv_slab_pool_expand_4k_pages(pool, y.slab_id, y.slab_offset, y.alloc_size, pages,
	                                      4, &n) == 0);
	CHECK(n == 4 && pages[0] == y.first_iova && pages[3] == 0x3000000ULL + KIB(20));

	/* Invalid arguments leave *npages_out alone. */
	n = 99;
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 1, 0, KIB(4), pages, 32, &n) == -1);
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, KIB(2), KIB(4), pages, 32, &n) == -1);
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, 0, 0, pages, 32, &n) == -1);
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, 0, KIB(6), pages, 32, &n) == -1);
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, KIB(60), KIB(8), pages, 32, &n) == -1);
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, KIB(68), KIB(4), pages, 32, &n) == -1);
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, UINT64_MAX & ~(uint64_t)0xfff, KIB(8), pages,
	                                      32, &n) == -1);
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, 0, KIB(64), pages, 15, &n) == -1);
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, 0, KIB(4), NULL, 32, &n) == -1);
	CHECK(macnv_slab_pool_expand_4k_pages(pool, 0, 0, KIB(4), pages, 32, NULL) == -1);
	CHECK(macnv_slab_pool_expand_4k_pages(NULL, 0, 0, KIB(4), pages, 32, &n) == -1);
	CHECK(n == 99);

	macnv_slab_pool_destroy(pool);
}

static void test_va_to_slab_and_fd(void)
{
	struct shm_adapter a = shm_adapter_split(2);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool *pool = make_pool(2, 2, KIB(128), &ops);
	if (!pool)
		return;

	struct macnv_slab_alloc_info x, y;
	CHECK(macnv_slab_pool_alloc(pool, KIB(96), &x) == 0);
	CHECK(macnv_slab_pool_alloc(pool, KIB(64), &y) == 0); /* does not fit next to x */
	CHECK(x.slab_id != y.slab_id);

	uint32_t sid = 99;
	uint64_t off = 0, rem = 0;
	CHECK(macnv_slab_pool_va_to_slab(pool, (uint8_t *)y.cpu_addr + 5000, &sid, &off, &rem) ==
	      0);
	CHECK(sid == y.slab_id);
	CHECK(off == y.slab_offset + 5000);
	CHECK(rem == y.slab_total_size - off);
	CHECK(macnv_slab_pool_va_to_slab(pool, (uint8_t *)x.cpu_addr + KIB(128) - 1, &sid, &off,
	                                 &rem) == 0);
	CHECK(sid == x.slab_id && rem == 1);
	CHECK(macnv_slab_pool_va_to_slab(pool, x.cpu_addr, NULL, NULL, NULL) == 0);
	int local = 0;
	CHECK(macnv_slab_pool_va_to_slab(pool, &local, &sid, &off, &rem) == -1);
	CHECK(macnv_slab_pool_va_to_slab(pool, NULL, &sid, &off, &rem) == -1);
	CHECK(macnv_slab_pool_va_to_slab(NULL, x.cpu_addr, &sid, &off, &rem) == -1);

	size_t sz = 0;
	int fd = macnv_slab_pool_slab_fd(pool, y.slab_id, &sz);
	CHECK(fd >= 0 && fd == y.shm_fd && sz == y.slab_total_size);
	CHECK(macnv_slab_pool_slab_fd(pool, x.slab_id, NULL) == x.shm_fd);
	CHECK(macnv_slab_pool_slab_fd(pool, 2, &sz) == -1);
	CHECK(macnv_slab_pool_slab_fd(NULL, 0, &sz) == -1);

	/* The fd really shares the slab's pages. */
	struct stat st;
	CHECK(fstat(fd, &st) == 0 && (size_t)st.st_size >= sz);
	memset(y.cpu_addr, 0x77, y.alloc_size);
	void *view = mmap(NULL, sz, PROT_READ, MAP_SHARED, fd, 0);
	CHECK(view != MAP_FAILED);
	if (view != MAP_FAILED) {
		CHECK(all_bytes((const uint8_t *)view + y.slab_offset, y.alloc_size, 0x77));
		munmap(view, sz);
	}

	macnv_slab_pool_destroy(pool);
}

static void test_default_release(void)
{
	struct shm_adapter a = shm_adapter_split(3);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	ops.release_slab = NULL;
	struct macnv_slab_pool *pool = make_pool(2, 2, KIB(64), &ops);
	if (!pool)
		return;
	CHECK(a.nfds == 2);
	for (size_t i = 0; i < a.nfds; i++)
		CHECK(fcntl(a.fds[i], F_GETFD) != -1);
	macnv_slab_pool_destroy(pool);
	for (size_t i = 0; i < a.nfds; i++) {
		errno = 0;
		CHECK(fcntl(a.fds[i], F_GETFD) == -1 && errno == EBADF);
	}
	CHECK(a.release_calls == 0);
}

static void test_invalid_args(void)
{
	struct shm_adapter a = shm_adapter_split(1);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_allocator_ops none = {0};
	struct macnv_slab_pool *pool = NULL;

	CHECK(macnv_slab_pool_create(NULL, NULL, &pool) == -1 && pool == NULL);
	CHECK(macnv_slab_pool_create(NULL, &none, &pool) == -1);
	CHECK(macnv_slab_pool_create(NULL, &ops, NULL) == -1);
	struct macnv_slab_pool_config cfg = {.initial_slabs = 1, .page_size = KIB(12)};
	CHECK(macnv_slab_pool_create(&cfg, &ops, &pool) == -1);
	cfg.page_size = KIB(2);
	CHECK(macnv_slab_pool_create(&cfg, &ops, &pool) == -1);
	CHECK(a.alloc_calls == 0);

	/* Config clamping: max below initial is raised, above the hard cap is lowered. */
	cfg = (struct macnv_slab_pool_config){
		.initial_slabs = 2, .max_slabs = 1, .slab_size_bytes = KIB(16), .page_size = MMU};
	CHECK(macnv_slab_pool_create(&cfg, &ops, &pool) == 0);
	struct macnv_slab_pool_stats st;
	if (pool) {
		macnv_slab_pool_get_stats(pool, &st);
		CHECK(st.slab_count == 2 && st.max_slab_count == 2);

		struct macnv_slab_alloc_info info;
		CHECK(macnv_slab_pool_alloc(pool, MMU, &info) == 0);
		CHECK(info.alloc_size == MMU); /* 4 KiB pages honoured */
		CHECK(macnv_slab_pool_alloc(NULL, MMU, &info) == -1);
		CHECK(macnv_slab_pool_alloc(pool, 0, &info) == -1);
		CHECK(macnv_slab_pool_alloc(pool, SIZE_MAX, &info) == -1);
		CHECK(macnv_slab_pool_alloc(pool, SIZE_MAX - MMU * 4, &info) == -1);
		CHECK(macnv_slab_pool_alloc(pool, MMU, NULL) == -1);
		CHECK(macnv_slab_pool_free(pool, NULL) == -1);
		CHECK(macnv_slab_pool_free(NULL, &info) == -1);
		CHECK(macnv_slab_pool_free(pool, &info) == -1);
		macnv_slab_pool_destroy(pool);
	}
	cfg.max_slabs = 1000;
	CHECK(macnv_slab_pool_create(&cfg, &ops, &pool) == 0);
	if (pool) {
		macnv_slab_pool_get_stats(pool, &st);
		CHECK(st.max_slab_count == MACNV_SLAB_MAX_SLABS);
		macnv_slab_pool_destroy(pool);
	}

	macnv_slab_pool_get_stats(NULL, &st);
	CHECK(st.slab_count == 0 && st.pool_bytes == 0);
	macnv_slab_pool_get_stats(NULL, NULL);
	macnv_slab_pool_destroy(NULL);
}

/* ------------------------------------------------------------------------- */
/* Multithreaded stress                                                       */
/* ------------------------------------------------------------------------- */

#define STRESS_THREADS 8
#define STRESS_ITERS 3000
#define STRESS_SLOTS 16

struct stress_arg {
	struct macnv_slab_pool *pool;
	unsigned tid;
	atomic_int *errors;
};

static void *stress_thread(void *p)
{
	struct stress_arg *arg = (struct stress_arg *)p;
	struct macnv_slab_alloc_info live[STRESS_SLOTS];
	bool used[STRESS_SLOTS] = {false};
	uint8_t tag[STRESS_SLOTS];
	uint32_t rng = 0x9e3779b9u ^ (arg->tid * 2654435761u);

	for (unsigned it = 0; it < STRESS_ITERS; it++) {
		rng ^= rng << 13;
		rng ^= rng >> 17;
		rng ^= rng << 5;
		unsigned slot = rng % STRESS_SLOTS;
		if (used[slot]) {
			struct macnv_slab_alloc_info *in = &live[slot];
			if (!all_bytes((const uint8_t *)in->cpu_addr, in->alloc_size, tag[slot]) ||
			    macnv_slab_pool_free(arg->pool, in->cpu_addr) != 0)
				atomic_fetch_add(arg->errors, 1);
			used[slot] = false;
			continue;
		}
		size_t size = 1 + (rng >> 8) % KIB(48);
		struct macnv_slab_alloc_info *in = &live[slot];
		if (macnv_slab_pool_alloc(arg->pool, size, in) != 0 ||
		    !all_bytes((const uint8_t *)in->cpu_addr, in->alloc_size, 0)) {
			atomic_fetch_add(arg->errors, 1);
			continue;
		}
		tag[slot] = (uint8_t)(arg->tid * STRESS_SLOTS + slot + it);
		memset(in->cpu_addr, tag[slot], in->alloc_size);
		used[slot] = true;

		uint32_t sid = 0;
		uint64_t off = 0, rem = 0;
		uint64_t pages[KIB(48) / MMU];
		size_t n = 0;
		if (macnv_slab_pool_va_to_slab(arg->pool, (uint8_t *)in->cpu_addr + size - 1, &sid,
		                               &off, &rem) != 0 ||
		    sid != in->slab_id || off != in->slab_offset + size - 1 ||
		    macnv_slab_pool_expand_4k_pages(arg->pool, in->slab_id, in->slab_offset,
		                                    in->alloc_size, pages, KIB(48) / MMU,
		                                    &n) != 0 ||
		    n != in->alloc_size / MMU || pages[0] != in->first_iova)
			atomic_fetch_add(arg->errors, 1);
	}
	for (unsigned s = 0; s < STRESS_SLOTS; s++) {
		if (used[s] && macnv_slab_pool_free(arg->pool, live[s].cpu_addr) != 0)
			atomic_fetch_add(arg->errors, 1);
	}
	return NULL;
}

static void test_multithreaded_stress(void)
{
	struct shm_adapter a = shm_adapter_split(4);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool *pool = make_pool(2, 8, KIB(2048), &ops);
	if (!pool)
		return;

	atomic_int errors = 0;
	pthread_t th[STRESS_THREADS];
	struct stress_arg args[STRESS_THREADS];
	for (unsigned i = 0; i < STRESS_THREADS; i++) {
		args[i] = (struct stress_arg){.pool = pool, .tid = i, .errors = &errors};
		CHECK(pthread_create(&th[i], NULL, stress_thread, &args[i]) == 0);
	}
	for (unsigned i = 0; i < STRESS_THREADS; i++)
		pthread_join(th[i], NULL);
	CHECK(atomic_load(&errors) == 0);

	struct macnv_slab_pool_stats st;
	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.used_bytes == 0);
	CHECK(st.alloc_count == st.free_count && st.alloc_count > 0);
	CHECK(st.slab_count >= 2 && st.slab_count <= 8);
	CHECK(st.peak_bytes <= st.pool_bytes);

	/* Everything coalesced back: each slab is again a single free block. */
	struct macnv_slab_alloc_info whole[8];
	for (size_t i = 0; i < st.slab_count; i++)
		CHECK(macnv_slab_pool_alloc(pool, KIB(2048), &whole[i]) == 0);
	macnv_slab_pool_destroy(pool);
	CHECK(a.release_calls == a.alloc_calls);
}

/*
 * Owned allocations: two owners never share a slab (each slab is exported whole through its fd),
 * owner-0 allocations never enter an owned slab, an owner's emptied slab stays bound to it until
 * release_owner() zeroes and unbinds it, and an owner claiming a slab used by owner 0 gets it
 * zeroed.
 */
static void test_owner_isolation(void)
{
	struct shm_adapter a = shm_adapter_split(2);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool *pool = make_pool(2, 3, KIB(128), &ops);
	if (!pool)
		return;

	struct macnv_slab_alloc_info a1, a2, b1, b2, z, c1, c2, d1;
	CHECK(macnv_slab_pool_alloc_owned(pool, 101, 0, KIB(16), &a1) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 202, 0, KIB(16), &b1) == 0);
	CHECK(a1.slab_id != b1.slab_id && a1.shm_fd != b1.shm_fd);
	CHECK(macnv_slab_pool_alloc_owned(pool, 101, 0, KIB(32), &a2) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 202, 0, KIB(32), &b2) == 0);
	CHECK(a2.slab_id == a1.slab_id && b2.slab_id == b1.slab_id);
	memset(a1.cpu_addr, 0xA1, a1.alloc_size);
	memset(a2.cpu_addr, 0xA2, a2.alloc_size);
	memset(b1.cpu_addr, 0xB1, b1.alloc_size);

	/* Owner 0 cannot enter an owned slab, so it grows the last slab. */
	CHECK(macnv_slab_pool_alloc(pool, KIB(16), &z) == 0);
	CHECK(z.slab_id != a1.slab_id && z.slab_id != b1.slab_id);
	memset(z.cpu_addr, 0x5A, z.alloc_size);
	/* No empty unbound slab is left and the pool is at its ceiling. */
	CHECK(macnv_slab_pool_alloc_owned(pool, 303, 0, KIB(16), &c1) == -1);
	CHECK(c1.cpu_addr == NULL && c1.shm_fd == -1);

	/* Owner A's emptied slab stays bound to A: it may still map the slab. */
	uint8_t *slab_a = (uint8_t *)a1.cpu_addr - a1.slab_offset;
	CHECK(macnv_slab_pool_free(pool, a1.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, a2.cpu_addr) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 303, 0, KIB(16), &c1) == -1);
	CHECK(all_bytes(slab_a + a2.slab_offset, a2.alloc_size, 0xA2));

	/* Releasing A zeroes its slab and lets owner C take it cleanly. */
	macnv_slab_pool_release_owner(pool, 101);
	CHECK(all_bytes(slab_a, KIB(128), 0));
	CHECK(macnv_slab_pool_alloc_owned(pool, 303, 0, KIB(16), &c1) == 0);
	CHECK(c1.slab_id == a1.slab_id && c1.shm_fd == a1.shm_fd);

	/* Releasing an owner that still holds allocations changes nothing. */
	macnv_slab_pool_release_owner(pool, 202);
	macnv_slab_pool_release_owner(pool, 0);
	CHECK(all_bytes(b1.cpu_addr, b1.alloc_size, 0xB1));
	CHECK(macnv_slab_pool_alloc_owned(pool, 303, 0, KIB(16), &c2) == 0);
	CHECK(c2.slab_id == c1.slab_id);

	/* A slab emptied by owner 0 is zeroed before a new owner binds it. */
	uint8_t *slab_z = (uint8_t *)z.cpu_addr - z.slab_offset;
	CHECK(macnv_slab_pool_free(pool, z.cpu_addr) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 404, 0, KIB(16), &d1) == 0);
	CHECK(d1.slab_id == z.slab_id);
	CHECK(all_bytes(slab_z, KIB(128), 0));

	struct macnv_slab_pool_stats st;
	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.slab_count == 3 && st.used_bytes == KIB(16) * 3 + KIB(32) + KIB(16));

	CHECK(macnv_slab_pool_free(pool, b1.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, b2.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, c1.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, c2.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, d1.cpu_addr) == 0);
	macnv_slab_pool_destroy(pool);
	CHECK(a.release_calls == 3);
}

/* ------------------------------------------------------------------------- */
/* Retention, quota and scrubbing                                             */
/* ------------------------------------------------------------------------- */

static struct {
	struct macnv_slab_pool *pool;
	int calls;
	int lock_busy; /* the pool lock was held while scrubbing */
	int bad_state; /* the scrubbed slab was not SCRUBBING */
} g_scrub;
static atomic_int g_probe_done;

static void *pool_probe_thread(void *arg)
{
	struct macnv_slab_pool_stats st;
	(void)arg;
	macnv_slab_pool_get_stats(g_scrub.pool, &st);
	CHECK(st.bound_slab_count >= 1);
	atomic_store(&g_probe_done, 1);
	return NULL;
}

/* Whether another thread can take the pool lock within two seconds. */
static bool pool_lock_free(void)
{
	pthread_t t;
	atomic_store(&g_probe_done, 0);
	if (pthread_create(&t, NULL, pool_probe_thread, NULL) != 0)
		return false;
	for (int i = 0; i < 2000 && !atomic_load(&g_probe_done); i++)
		usleep(1000);
	bool ok = atomic_load(&g_probe_done) != 0;
	if (ok)
		pthread_join(t, NULL);
	else
		pthread_detach(t);
	return ok;
}

static void probe_scrub(void *ctx, void *base, size_t len)
{
	(void)ctx;
	g_scrub.calls++;
	if (!pool_lock_free()) {
		g_scrub.lock_busy++;
	} else {
		uint32_t id = UINT32_MAX;
		struct macnv_slab_state_info si;
		if (macnv_slab_pool_va_to_slab(g_scrub.pool, base, &id, NULL, NULL) != 0 ||
		    macnv_slab_pool_slab_state(g_scrub.pool, id, &si) != 0 ||
		    si.state != MACNV_SLAB_STATE_SCRUBBING)
			g_scrub.bad_state++;
	}
	memset(base, 0, len);
}

static enum macnv_slab_state slab_state_of(struct macnv_slab_pool *pool, uint32_t id, int32_t *pid)
{
	struct macnv_slab_state_info si;
	memset(&si, 0, sizeof(si));
	CHECK(macnv_slab_pool_slab_state(pool, id, &si) == 0);
	if (pid)
		*pid = si.retain_pid;
	return si.state;
}

/*
 * An owner that is gone while its process may still map its slab: the slab stays RETAINED for
 * that pid, unclaimable by any owner, until release_retained(pid) scrubs it outside the pool lock.
 */
static void test_retention_and_scrub(void)
{
	struct shm_adapter a = shm_adapter_split(1);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	ops.scrub_slab = probe_scrub;
	struct macnv_slab_pool *pool = make_pool(2, 2, KIB(128), &ops);
	if (!pool)
		return;
	memset(&g_scrub, 0, sizeof(g_scrub));
	g_scrub.pool = pool;

	struct macnv_slab_alloc_info x, y, z;
	CHECK(macnv_slab_pool_alloc_owned(pool, 11, 0, KIB(16), &x) == 0);
	uint8_t *slab_x = (uint8_t *)x.cpu_addr - x.slab_offset;
	memset(slab_x, 0xAB, KIB(128)); /* the client writes through its whole-slab mapping */
	CHECK(macnv_slab_pool_free(pool, x.cpu_addr) == 0);
	CHECK(macnv_slab_pool_retain_owner(pool, 11, 777) == 1);
	int32_t pid = 0;
	CHECK(slab_state_of(pool, x.slab_id, &pid) == MACNV_SLAB_STATE_RETAINED && pid == 777);
	struct macnv_slab_pool_stats st;
	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.retained_slab_count == 1);
	CHECK(st.bound_slab_count == 1);

	/* Nobody claims the retained slab, not even when the pool is exhausted. */
	CHECK(macnv_slab_pool_alloc_owned(pool, 22, 0, KIB(16), &y) == 0);
	CHECK(y.slab_id != x.slab_id);
	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.bound_slab_count == 2);
	CHECK(macnv_slab_pool_alloc_owned(pool, 33, 0, KIB(16), &z) == -1);
	CHECK(macnv_slab_pool_alloc(pool, KIB(16), &z) == -1);
	CHECK(all_bytes(slab_x, KIB(128), 0xAB));
	CHECK(g_scrub.calls == 0);

	/* Another process exiting changes nothing; the owning one releases and scrubs it. */
	CHECK(macnv_slab_pool_release_retained(pool, 778) == 0);
	CHECK(slab_state_of(pool, x.slab_id, NULL) == MACNV_SLAB_STATE_RETAINED);
	CHECK(macnv_slab_pool_release_retained(pool, 777) == 1);
	CHECK(g_scrub.calls == 1 && g_scrub.lock_busy == 0 && g_scrub.bad_state == 0);
	CHECK(all_bytes(slab_x, KIB(128), 0));
	CHECK(slab_state_of(pool, x.slab_id, &pid) == MACNV_SLAB_STATE_UNOWNED && pid == 0);
	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.bound_slab_count == 1);
	CHECK(macnv_slab_pool_release_retained(pool, 777) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 33, 0, KIB(16), &z) == 0);
	CHECK(z.slab_id == x.slab_id);
	CHECK(g_scrub.calls == 1); /* already clean: no second scrub */

	/* A slab still holding the gone owner's (quarantined) allocation is never retained. */
	CHECK(macnv_slab_pool_retain_owner(pool, 33, 999) == 0);
	CHECK(slab_state_of(pool, z.slab_id, NULL) == MACNV_SLAB_STATE_ACTIVE);
	/* pid <= 0 behaves like release_owner(). */
	CHECK(macnv_slab_pool_free(pool, z.cpu_addr) == 0);
	CHECK(macnv_slab_pool_retain_owner(pool, 33, 0) == 0);
	CHECK(slab_state_of(pool, z.slab_id, NULL) == MACNV_SLAB_STATE_UNOWNED);
	CHECK(g_scrub.calls == 2 && g_scrub.lock_busy == 0 && g_scrub.bad_state == 0);

	/* A slab dirtied by owner 0 is scrubbed outside the lock before an owner binds it. */
	CHECK(macnv_slab_pool_free(pool, y.cpu_addr) == 0);
	macnv_slab_pool_release_owner(pool, 22);
	CHECK(g_scrub.calls == 3);
	struct macnv_slab_alloc_info u, w;
	CHECK(macnv_slab_pool_alloc(pool, KIB(16), &u) == 0);
	memset(u.cpu_addr, 0x77, u.alloc_size);
	CHECK(macnv_slab_pool_free(pool, u.cpu_addr) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 44, 0, KIB(16), &w) == 0);
	CHECK(w.slab_id == u.slab_id);
	CHECK(g_scrub.calls == 4 && g_scrub.lock_busy == 0 && g_scrub.bad_state == 0);
	CHECK(all_bytes((uint8_t *)w.cpu_addr - w.slab_offset, KIB(128), 0));
	CHECK(slab_state_of(pool, w.slab_id, NULL) == MACNV_SLAB_STATE_ACTIVE);

	CHECK(macnv_slab_pool_slab_state(pool, 99, &(struct macnv_slab_state_info){0}) == -1);
	CHECK(macnv_slab_pool_slab_state(NULL, 0, &(struct macnv_slab_state_info){0}) == -1);
	CHECK(macnv_slab_pool_retain_owner(NULL, 1, 1) == 0);
	CHECK(macnv_slab_pool_release_retained(pool, -1) == 0);

	CHECK(macnv_slab_pool_free(pool, w.cpu_addr) == 0);
	macnv_slab_pool_destroy(pool);
	CHECK(a.release_calls == 2);
}

/* One owner cannot take more than max_slabs_per_owner slabs, and never grows the pool past it. */
static void test_owner_quota(void)
{
	struct shm_adapter a = shm_adapter_split(1);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool_config cfg = {
		.initial_slabs = 1,
		.max_slabs = 4,
		.slab_size_bytes = KIB(128),
		.page_size = PAGE,
		.max_slabs_per_owner = 2,
	};
	struct macnv_slab_pool *pool = NULL;
	CHECK(macnv_slab_pool_create(&cfg, &ops, &pool) == 0);
	if (!pool)
		return;

	struct macnv_slab_alloc_info p[3], q[2], o;
	CHECK(macnv_slab_pool_alloc_owned(pool, 5, 0, KIB(96), &p[0]) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 5, 0, KIB(96), &p[1]) == 0); /* grows slab #2 */
	CHECK(p[0].slab_id != p[1].slab_id);
	CHECK(macnv_slab_pool_alloc_owned(pool, 5, 0, KIB(96), &p[2]) == -1);
	CHECK(p[2].cpu_addr == NULL);
	/* What still fits the owner's own slabs is served. */
	CHECK(macnv_slab_pool_alloc_owned(pool, 5, 0, KIB(16), &p[2]) == 0);
	struct macnv_slab_pool_stats st;
	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.slab_count == 2 && st.max_slabs_per_owner == 2);

	/* Other owners and owner 0 still get the remaining slabs. */
	CHECK(macnv_slab_pool_alloc_owned(pool, 6, 0, KIB(96), &q[0]) == 0);
	CHECK(macnv_slab_pool_alloc(pool, KIB(96), &o) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 6, 0, KIB(96), &q[1]) == -1); /* pool at ceiling */
	macnv_slab_pool_get_stats(pool, &st);
	CHECK(st.slab_count == 4);

	/* Releasing one of its slabs lets the owner bind another. */
	CHECK(macnv_slab_pool_free(pool, p[1].cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, p[2].cpu_addr) == 0);
	macnv_slab_pool_release_owner(pool, 5); /* p[1]'s slab is empty now: unbound */
	CHECK(macnv_slab_pool_alloc_owned(pool, 6, 0, KIB(96), &q[1]) == 0);
	CHECK(q[1].slab_id == p[1].slab_id);

	CHECK(macnv_slab_pool_free(pool, p[0].cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, q[0].cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, q[1].cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, o.cpu_addr) == 0);
	macnv_slab_pool_destroy(pool);

	/* Defaults: max(1, max_slabs / 2), clamped to [1, max_slabs]. */
	const struct {
		size_t max, per, want;
	} cases[] = {{8, 0, 4}, {1, 0, 1}, {3, 0, 1}, {4, 9, 4}, {4, 1, 1}};
	for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
		struct shm_adapter b = shm_adapter_split(1);
		struct macnv_slab_allocator_ops bops = shm_ops(&b);
		struct macnv_slab_pool_config c = {
			.initial_slabs = 1,
			.max_slabs = cases[i].max,
			.slab_size_bytes = KIB(16),
			.max_slabs_per_owner = cases[i].per,
		};
		pool = NULL;
		CHECK(macnv_slab_pool_create(&c, &bops, &pool) == 0);
		macnv_slab_pool_get_stats(pool, &st);
		CHECK(st.max_slabs_per_owner == cases[i].want);
		macnv_slab_pool_destroy(pool);
	}
}

/*
 * The quota of an owner whose process is known also counts that process's other owners' slabs and
 * the slabs retained for it: one process cannot exceed it through more connections, nor by
 * reconnecting while its old slabs are retained.
 */
static void test_process_quota(void)
{
	struct shm_adapter a = shm_adapter_split(1);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool_config cfg = {
		.initial_slabs = 4,
		.max_slabs = 4,
		.slab_size_bytes = KIB(128),
		.page_size = PAGE,
		.max_slabs_per_owner = 2,
	};
	struct macnv_slab_pool *pool = NULL;
	CHECK(macnv_slab_pool_create(&cfg, &ops, &pool) == 0);
	if (!pool)
		return;

	struct macnv_slab_alloc_info p1, p2, p3, o, u, extra;
	struct macnv_slab_state_info si;
	CHECK(macnv_slab_pool_alloc_owned(pool, 1, 900, KIB(96), &p1) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 2, 900, KIB(96), &p2) == 0);
	CHECK(p1.slab_id != p2.slab_id);
	CHECK(macnv_slab_pool_slab_state(pool, p2.slab_id, &si) == 0);
	CHECK(si.state == MACNV_SLAB_STATE_ACTIVE && si.owner_id == 2 && si.owner_pid == 900);

	/* A third connection of process 900 is refused a slab while two free ones remain. */
	CHECK(macnv_slab_pool_alloc_owned(pool, 3, 900, KIB(16), &p3) == -1);
	CHECK(p3.cpu_addr == NULL);
	/* Its existing connections are still served from their own slabs. */
	CHECK(macnv_slab_pool_alloc_owned(pool, 2, 900, KIB(16), &extra) == 0);
	CHECK(extra.slab_id == p2.slab_id);
	CHECK(macnv_slab_pool_free(pool, extra.cpu_addr) == 0);
	/* Another process, and an owner whose process is unknown, are not affected. */
	CHECK(macnv_slab_pool_alloc_owned(pool, 4, 901, KIB(96), &o) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 5, 0, KIB(96), &u) == 0);
	CHECK(macnv_slab_pool_slab_state(pool, u.slab_id, &si) == 0);
	CHECK(si.owner_id == 5 && si.owner_pid == 0);

	/* Per-PID stats count active slabs + their free bytes, and retained slabs as quota only. */
	struct macnv_slab_pool_stats ps;
	struct macnv_slab_pid_usage pu;
	macnv_slab_pool_get_stats_for_pid(pool, 900, &ps, &pu);
	CHECK(ps.bound_slab_count == 4);
	CHECK(pu.quota_slabs == 2);
	CHECK(pu.active_free_bytes == KIB(256) - KIB(192));

	/* Connection 1 goes away while process 900 lives: its retained slab still counts. */
	CHECK(macnv_slab_pool_free(pool, p1.cpu_addr) == 0);
	macnv_slab_pool_get_stats_for_pid(pool, 900, &ps, &pu);
	CHECK(pu.quota_slabs == 2 && pu.active_free_bytes == KIB(256) - KIB(96));
	CHECK(macnv_slab_pool_retain_owner(pool, 1, 900) == 1);
	macnv_slab_pool_get_stats_for_pid(pool, 900, &ps, &pu);
	CHECK(pu.quota_slabs == 2 && pu.active_free_bytes == KIB(128) - KIB(96));
	CHECK(macnv_slab_pool_slab_state(pool, p1.slab_id, &si) == 0);
	CHECK(si.state == MACNV_SLAB_STATE_RETAINED && si.retain_pid == 900 && si.owner_pid == 0);
	CHECK(macnv_slab_pool_free(pool, o.cpu_addr) == 0);
	macnv_slab_pool_release_owner(pool, 4); /* a free slab is available again */
	CHECK(macnv_slab_pool_alloc_owned(pool, 3, 900, KIB(16), &p3) == -1);

	/* Once process 900 exits, its reconnecting owner may bind a slab again. */
	CHECK(macnv_slab_pool_release_retained(pool, 900) == 1);
	CHECK(macnv_slab_pool_alloc_owned(pool, 3, 900, KIB(16), &p3) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 6, 900, KIB(16), &extra) == -1);

	CHECK(macnv_slab_pool_free(pool, p2.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, p3.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, u.cpu_addr) == 0);
	macnv_slab_pool_destroy(pool);
}

/* Large (>= 2 MiB) allocations align to a 2 MiB DART IOVA boundary when doing so does not
 * sacrifice whole-slot packing capacity, leaving a reusable prefix block for smaller
 * allocations, coalescing cleanly on free, and preserving full slot density when a misaligned
 * slab has no 2 MiB alignment slack. */
static void test_huge_page_iova_alignment(void)
{
	const size_t mib = 1024u * 1024u;
	struct shm_adapter a = shm_adapter_split(1);
	/* Simulate Apple DART 16 KiB guard-page offset (+128 KiB off 2 MiB) with 2 MiB slack
	 * (10 MiB holds 2 x 4 MiB even after leading alignment pad). */
	a.next_iova = 0xb4020000ull;
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool *pool = make_pool(1, 1, 10u * mib, &ops);
	if (!pool)
		return;

	struct macnv_slab_alloc_info big1 = {0}, big1b = {0}, small = {0}, big2 = {0};
	CHECK(macnv_slab_pool_alloc(pool, 4u * mib, &big1) == 0);
	CHECK((big1.first_iova & (2u * mib - 1u)) == 0);
	CHECK(big1.first_iova == 0xb4200000ull);
	CHECK(big1.slab_offset == (2u * mib - KIB(128)));

	/* Second 4 MiB allocation packs immediately after big1, also 2 MiB aligned. */
	CHECK(macnv_slab_pool_alloc(pool, 4u * mib, &big1b) == 0);
	CHECK((big1b.first_iova & (2u * mib - 1u)) == 0);
	CHECK(big1b.first_iova == 0xb4600000ull);

	/* Leading prefix block (< 2 MiB) is immediately reusable by small allocations
	 * (use 256 KiB so best-fit chooses the 1,920 KiB prefix over the 128 KiB tail). */
	CHECK(macnv_slab_pool_alloc(pool, KIB(256), &small) == 0);
	CHECK(small.slab_id == big1.slab_id);
	CHECK(small.slab_offset == 0);
	CHECK(small.first_iova == 0xb4020000ull);

	/* Free all and verify complete coalescing: a full 10 MiB allocation fits via fallback. */
	CHECK(macnv_slab_pool_free(pool, big1.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, big1b.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, small.cpu_addr) == 0);
	CHECK(macnv_slab_pool_alloc(pool, 10u * mib, &big2) == 0);
	CHECK(big2.slab_offset == 0);
	CHECK(big2.first_iova == 0xb4020000ull);
	CHECK(macnv_slab_pool_free(pool, big2.cpu_addr) == 0);
	macnv_slab_pool_destroy(pool);

	/* Packing preservation: a misaligned 8 MiB slab (exact multiple of 4 MiB with no 2 MiB
	 * slack) must NOT pad the first 4 MiB alloc and strand the remaining ~2 MiB tail; both
	 * 4 MiB allocations must fit. */
	struct shm_adapter pa = shm_adapter_split(1);
	pa.next_iova = 0xb4020000ull;
	struct macnv_slab_allocator_ops pops = shm_ops(&pa);
	struct macnv_slab_pool *ppool = make_pool(1, 1, 8u * mib, &pops);
	if (!ppool)
		return;
	struct macnv_slab_alloc_info p1 = {0}, p2 = {0};
	CHECK(macnv_slab_pool_alloc(ppool, 4u * mib, &p1) == 0);
	CHECK(p1.slab_offset == 0);
	CHECK(macnv_slab_pool_alloc(ppool, 4u * mib, &p2) == 0);
	CHECK(p2.slab_offset == 4u * mib);
	CHECK(macnv_slab_pool_free(ppool, p1.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(ppool, p2.cpu_addr) == 0);
	macnv_slab_pool_destroy(ppool);

	/* Multi-segment IOVA phase mismatch: padding computed from segment 0 lands in segment 1
	 * at a non-2 MiB-aligned IOVA, so huge_pad_locked rejects the useless pad and falls back
	 * to an unpadded allocation at offset 0. */
	const struct macnv_slab_segment segs[2] = {
		{.iova = 0xb4020000ull, .len = 1u * mib},
		{.iova = 0xb8000000ull, .len = 9u * mib},
	};
	struct shm_adapter ma = shm_adapter_layout(segs, 2);
	struct macnv_slab_allocator_ops mops = shm_ops(&ma);
	struct macnv_slab_pool *mpool = make_pool(1, 1, 10u * mib, &mops);
	if (!mpool)
		return;

	struct macnv_slab_alloc_info mbig = {0};
	CHECK(macnv_slab_pool_alloc(mpool, 4u * mib, &mbig) == 0);
	CHECK(mbig.slab_offset == 0);
	CHECK(mbig.first_iova == 0xb4020000ull);
	CHECK(macnv_slab_pool_free(mpool, mbig.cpu_addr) == 0);
	macnv_slab_pool_destroy(mpool);
}

static void test_dump_diagnostics(void)
{
	const size_t mib = 1024u * 1024u;
	macnv_slab_pool_dump_diagnostics(NULL);

	struct shm_adapter a = shm_adapter_split(1);
	struct macnv_slab_allocator_ops ops = shm_ops(&a);
	struct macnv_slab_pool *pool = make_pool(3, 4, 2u * mib, &ops);
	if (!pool)
		return;

	struct macnv_slab_alloc_info a1 = {0}, a1b = {0}, a1c = {0}, a2 = {0};
	CHECK(macnv_slab_pool_alloc_owned(pool, 101u, 4242, 256u * 1024u, &a1) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 101u, 4242, 256u * 1024u, &a1b) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 101u, 4242, 512u * 1024u, &a1c) == 0);
	/* Free head (256 KiB) and tail (512 KiB -> coalesces to 1536 KiB), leaving 1 alloc and
	 * 2 free blocks inside the ACTIVE slab. */
	CHECK(macnv_slab_pool_free(pool, a1.cpu_addr) == 0);
	CHECK(macnv_slab_pool_free(pool, a1c.cpu_addr) == 0);
	CHECK(macnv_slab_pool_alloc_owned(pool, 202u, 4343, 256u * 1024u, &a2) == 0);
	CHECK(macnv_slab_pool_free(pool, a2.cpu_addr) == 0);
	CHECK(macnv_slab_pool_retain_owner(pool, 202u, 4343) == 1u);

	int pfd[2];
	CHECK(pipe(pfd) == 0);
	int saved_err = dup(STDERR_FILENO);
	CHECK(saved_err >= 0);
	fflush(stderr);
	CHECK(dup2(pfd[1], STDERR_FILENO) >= 0);
	close(pfd[1]);

	macnv_slab_pool_dump_diagnostics(pool);

	fflush(stderr);
	CHECK(dup2(saved_err, STDERR_FILENO) >= 0);
	close(saved_err);

	char buf[4096];
	ssize_t n = read(pfd[0], buf, sizeof(buf) - 1u);
	close(pfd[0]);
	CHECK(n > 0);
	if (n > 0) {
		buf[n] = '\0';
		CHECK(strstr(buf, "DART slab pool diagnostics:") != NULL);
		CHECK(strstr(buf, "slabs=3/4 bound=2 retained=1") != NULL);
		CHECK(strstr(buf, "ACTIVE owner=101 pid=4242 retain_pid=0): used=256/2048 KiB "
		                  "allocs=1 largest_free=1536 KiB free_blocks=2") != NULL);
		CHECK(strstr(buf, "RETAINED owner=0 pid=0 retain_pid=4343): used=0/2048 KiB "
		                  "allocs=0 largest_free=2048 KiB free_blocks=1") != NULL);
		CHECK(strstr(buf, "UNOWNED owner=0 pid=0 retain_pid=0): used=0/2048 KiB "
		                  "allocs=0 largest_free=2048 KiB free_blocks=1") != NULL);
	}

	CHECK(macnv_slab_pool_free(pool, a1b.cpu_addr) == 0);
	macnv_slab_pool_release_owner(pool, 101u);
	CHECK(macnv_slab_pool_release_retained(pool, 4343) == 1u);
	macnv_slab_pool_destroy(pool);
}

int main(void)
{
	test_preallocate();
	test_best_fit_split_coalesce();
	test_cross_slab_no_coalesce();
	test_growth_and_oom();
	test_segment_validation();
	test_expand_4k_pages();
	test_va_to_slab_and_fd();
	test_default_release();
	test_invalid_args();
	test_multithreaded_stress();
	test_owner_isolation();
	test_retention_and_scrub();
	test_owner_quota();
	test_process_quota();
	test_huge_page_iova_alignment();
	test_dump_diagnostics();

	if (g_fail) {
		fprintf(stderr, "test_macnv_slab_pool: FAIL (%d check(s))\n", g_fail);
		return 1;
	}
	printf("test_macnv_slab_pool: PASS\n");
	return 0;
}
