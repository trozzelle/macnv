/*
 * libFuzzer harness for the macnv DART slab pool.
 *
 * Input layout:
 *   bytes 0..3  pool config (page size, slab size, initial slabs, max slabs)
 *   rest        a byte stream consumed by both the operation loop (owned alloc / free / double
 *               free / interior free / va_to_slab / expand_4k_pages / release_owner /
 *               retain_owner / release_retained) and the
 *               in-memory mock slab adapter (failures, segment counts, lengths, IOVA gaps and
 *               injected invalid segments)
 *
 * Every successful allocation is checked for alignment, zeroing, overlap and its first IOVA, and
 * against a model of slab ownership: a slab never serves two owners until release_owner() frees
 * it, which must zero it; a slab retained for a process is never claimed until
 * release_retained() for that process zeroes it; no owner holds more than max_slabs_per_owner
 * slabs, and binding a slab never takes an owner's process (its owners' slabs plus the slabs
 * retained for it) past that quota. expand_4k_pages() results are checked against an independent
 * walk of the mock's segments. All slabs handed to the pool, including rejected ones, must be
 * released by the end.
 *
 * Build with:  cc -std=c11 -g -fsanitize=fuzzer,address,undefined -Iinclude -Isrc \
 *                 tests/fuzz/fuzz_slab_pool.c src/macnv_slab_pool.c
 * Without libFuzzer, -DMACNV_FUZZ_STANDALONE adds a main() that replays the files named on the
 * command line.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv_slab_pool.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_MAX_MOCK_SLABS (MACNV_SLAB_MAX_SLABS * 4u)
#define FUZZ_MAX_LIVE 64u
#define FUZZ_MAX_OPS 512u
#define FUZZ_MAX_PAGES 1024u
#define MMU ((uint64_t)MACNV_SLAB_MMU_PAGE_SIZE)
#define RETAINED_FOR(pid) ((1ULL << 63) | (uint64_t)(pid)) /* model: slab retained for pid */
#define PID_OF(owner) ((int32_t)(((owner) + 1u) / 2u))     /* model: owners 1, 2 share process 1 */

struct fuzz_in {
	const uint8_t *data;
	size_t size;
	size_t pos;
};

static uint8_t in_u8(struct fuzz_in *in)
{
	return in->pos < in->size ? in->data[in->pos++] : 0;
}

static uint16_t in_u16(struct fuzz_in *in)
{
	uint16_t lo = in_u8(in);
	return (uint16_t)(lo | ((uint16_t)in_u8(in) << 8));
}

struct mock_slab {
	uint8_t *mem;
	size_t size;
	size_t nseg;
	struct macnv_slab_segment seg[MACNV_SLAB_MAX_SEGMENTS];
	bool live;
};

struct mock {
	struct fuzz_in *in;
	struct mock_slab slabs[FUZZ_MAX_MOCK_SLABS];
	size_t nslabs;
	size_t live;
	uint64_t next_iova;
};

static int mock_alloc_slab(void *ctx, size_t requested_bytes, struct macnv_slab_backing *out)
{
	struct mock *m = (struct mock *)ctx;
	struct fuzz_in *in = m->in;
	if ((in_u8(in) & 7u) == 7u || m->nslabs == FUZZ_MAX_MOCK_SLABS)
		return -1;
	if (requested_bytes == 0 || requested_bytes % MMU != 0)
		abort(); /* the pool always asks for whole pages */
	uint8_t *mem = (uint8_t *)aligned_alloc((size_t)MMU, requested_bytes);
	if (!mem)
		return -1;
	memset(mem, 0xEE, requested_bytes); /* the pool must zero what it hands out */

	struct mock_slab *s = &m->slabs[m->nslabs];
	memset(s, 0, sizeof(*s));
	s->mem = mem;
	s->size = requested_bytes;
	s->live = true;

	size_t want = 1u + in_u8(in) % 6u;
	size_t off = 0;
	while (off < requested_bytes && s->nseg < want) {
		uint64_t len =
			(s->nseg + 1 == want) ? requested_bytes - off : (1u + in_u8(in) % 8u) * MMU;
		if (len > requested_bytes - off)
			len = requested_bytes - off;
		m->next_iova += (uint64_t)in_u8(in) * MMU;
		s->seg[s->nseg].iova = m->next_iova;
		s->seg[s->nseg].len = len;
		m->next_iova += len;
		off += (size_t)len;
		s->nseg++;
	}

	/* Occasionally hand back something the pool must trim or reject. */
	uint8_t corrupt = in_u8(in);
	size_t victim = in_u8(in) % s->nseg;
	switch (corrupt & 15u) {
	case 0:
		s->seg[victim].iova += 0x800;
		break;
	case 1:
		s->seg[victim].len = 0;
		break;
	case 2:
		s->seg[victim].len -= 0x800;
		break;
	case 3:
		s->seg[victim].len += MMU;
		break;
	case 4:
		s->seg[victim].iova = UINT64_MAX & ~(MMU - 1u);
		break;
	default:
		break;
	}

	out->cpu_base = mem;
	out->size = requested_bytes;
	out->shm_fd = (int)m->nslabs; /* identifies the mock slab; never a real fd */
	out->nsegments = s->nseg;
	memcpy(out->segments, s->seg, s->nseg * sizeof(s->seg[0]));
	if ((corrupt & 15u) == 5u)
		out->nsegments = (corrupt & 16u) ? 0 : MACNV_SLAB_MAX_SEGMENTS + 1u;
	m->nslabs++;
	m->live++;
	return 0;
}

static void mock_release_slab(void *ctx, const struct macnv_slab_backing *slab)
{
	struct mock *m = (struct mock *)ctx;
	if (slab->shm_fd < 0 || (size_t)slab->shm_fd >= m->nslabs)
		abort();
	struct mock_slab *s = &m->slabs[slab->shm_fd];
	if (!s->live || s->mem != slab->cpu_base || s->size != slab->size)
		abort(); /* released twice or with mangled backing */
	free(s->mem);
	s->live = false;
	m->live--;
}

/* Independent IOVA lookup over the mock's (uncorrupted prefix of) segments. */
static uint64_t ref_iova(const struct mock_slab *s, uint64_t off)
{
	for (size_t i = 0; i < s->nseg; i++) {
		if (off < s->seg[i].len)
			return s->seg[i].iova + off;
		off -= s->seg[i].len;
	}
	abort();
}

static const struct mock_slab *mock_for(struct mock *m, struct macnv_slab_pool *pool,
                                        uint32_t slab_id)
{
	size_t sz = 0;
	int fd = macnv_slab_pool_slab_fd(pool, slab_id, &sz);
	if (fd < 0 || (size_t)fd >= m->nslabs || !m->slabs[fd].live || m->slabs[fd].size != sz)
		abort();
	return &m->slabs[fd];
}

static void check_pages(struct mock *m, struct macnv_slab_pool *pool, uint32_t slab_id,
                        uint64_t off, size_t len, bool must_succeed)
{
	static uint64_t pages[FUZZ_MAX_PAGES];
	size_t n = 0;
	if (macnv_slab_pool_expand_4k_pages(pool, slab_id, off, len, pages, FUZZ_MAX_PAGES, &n) !=
	    0) {
		if (must_succeed)
			abort();
		return;
	}
	if (len == 0 || off % MMU != 0 || len % MMU != 0 || n != len / MMU)
		abort();
	const struct mock_slab *s = mock_for(m, pool, slab_id);
	for (size_t k = 0; k < n; k++) {
		if (pages[k] != ref_iova(s, off + k * MMU))
			abort();
	}
}

struct live_alloc {
	struct macnv_slab_alloc_info info;
	uint64_t owner;
	uint8_t tag;
};

static size_t live_in_slab(const struct live_alloc *live, size_t nlive, uint32_t slab_id)
{
	size_t n = 0;
	for (size_t i = 0; i < nlive; i++)
		n += live[i].info.slab_id == slab_id;
	return n;
}

static bool filled(const uint8_t *p, size_t len, uint8_t v)
{
	for (size_t i = 0; i < len; i++) {
		if (p[i] != v)
			return false;
	}
	return true;
}

static void check_alloc(struct mock *m, struct macnv_slab_pool *pool, size_t page_size, size_t want,
                        const struct macnv_slab_alloc_info *a, const struct live_alloc *live,
                        size_t nlive)
{
	const struct mock_slab *s = mock_for(m, pool, a->slab_id);
	if (a->alloc_size < want || a->alloc_size % page_size != 0 ||
	    a->slab_offset % page_size != 0 || a->slab_offset + a->alloc_size > s->size ||
	    (uint8_t *)a->cpu_addr != s->mem + a->slab_offset || a->slab_total_size != s->size ||
	    a->shm_fd != (int)(s - m->slabs) || a->first_iova != ref_iova(s, a->slab_offset) ||
	    !filled((const uint8_t *)a->cpu_addr, a->alloc_size, 0))
		abort();
	uintptr_t lo = (uintptr_t)a->cpu_addr;
	uintptr_t hi = lo + a->alloc_size;
	for (size_t i = 0; i < nlive; i++) {
		uintptr_t olo = (uintptr_t)live[i].info.cpu_addr;
		if (lo < olo + live[i].info.alloc_size && olo < hi)
			abort(); /* overlapping allocations */
	}
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
	struct fuzz_in in = {.data = data, .size = size};
	static struct mock m;
	memset(&m, 0, sizeof(m));
	m.in = &in;
	m.next_iova = 0x100000000ULL;

	struct macnv_slab_pool_config cfg = {0};
	cfg.page_size = (size_t)MMU << (in_u8(&in) % 3u);
	cfg.slab_size_bytes = (1u + in_u8(&in) % 16u) * 16384u;
	cfg.initial_slabs = 1u + in_u8(&in) % 3u;
	cfg.max_slabs = in_u8(&in) % 6u;
	cfg.max_slabs_per_owner = in_u8(&in) % 4u;
	struct macnv_slab_allocator_ops ops = {
		.ctx = &m,
		.alloc_slab = mock_alloc_slab,
		.release_slab = mock_release_slab,
	};

	struct macnv_slab_pool *pool = NULL;
	if (macnv_slab_pool_create(&cfg, &ops, &pool) != 0) {
		if (pool != NULL || m.live != 0)
			abort();
		return 0;
	}

	static struct live_alloc live[FUZZ_MAX_LIVE];
	static uint64_t slab_owner[MACNV_SLAB_MAX_SLABS]; /* model: 0 = unbound */
	memset(slab_owner, 0, sizeof(slab_owner));
	size_t nlive = 0;
	uint64_t bytes = 0;
	uint8_t next_tag = 1;

	for (unsigned op_no = 0; op_no < FUZZ_MAX_OPS && in.pos < in.size; op_no++) {
		uint8_t op = in_u8(&in) % 10u;
		size_t idx = nlive ? in_u8(&in) % nlive : 0;
		switch (op) {
		case 0:
		case 1: {
			if (nlive == FUZZ_MAX_LIVE)
				break;
			size_t scale = 1u + in_u8(&in) % 8u; /* reach oversized requests */
			size_t want =
				1u + ((size_t)in_u16(&in) * scale) % (cfg.slab_size_bytes * 2u);
			uint64_t owner = in_u8(&in) % 4u;
			struct macnv_slab_alloc_info a;
			if (macnv_slab_pool_alloc_owned(pool, owner, PID_OF(owner), want, &a) !=
			    0) {
				if (a.cpu_addr != NULL)
					abort();
				break;
			}
			check_alloc(&m, pool, cfg.page_size, want, &a, live, nlive);
			if (a.slab_id >= MACNV_SLAB_MAX_SLABS)
				abort();
			/* Bound to another owner, or claimed by an owner while holding data. */
			if (slab_owner[a.slab_id] != owner &&
			    (slab_owner[a.slab_id] != 0 ||
			     live_in_slab(live, nlive, a.slab_id) != 0))
				abort();
			bool bound_now = owner != 0 && slab_owner[a.slab_id] != owner;
			slab_owner[a.slab_id] = owner;
			if (bound_now) {
				/* Retain moves slabs to any pid, so only a fresh bind is bounded. */
				struct macnv_slab_pool_stats qs;
				size_t held = 0;
				macnv_slab_pool_get_stats(pool, &qs);
				for (uint32_t sid = 0; sid < MACNV_SLAB_MAX_SLABS; sid++) {
					uint64_t so = slab_owner[sid];
					held += (so != 0 && so < RETAINED_FOR(0) &&
					         PID_OF(so) == PID_OF(owner)) ||
					        so == RETAINED_FOR(PID_OF(owner));
				}
				if (held > qs.max_slabs_per_owner)
					abort(); /* per-process slab quota exceeded */
			}
			if (owner != 0) {
				struct macnv_slab_pool_stats qs;
				size_t held = 0;
				macnv_slab_pool_get_stats(pool, &qs);
				for (uint32_t sid = 0; sid < MACNV_SLAB_MAX_SLABS; sid++)
					held += slab_owner[sid] == owner;
				if (held > qs.max_slabs_per_owner)
					abort(); /* per-owner slab quota exceeded */
			}
			live[nlive].info = a;
			live[nlive].owner = owner;
			live[nlive].tag = next_tag;
			memset(a.cpu_addr, next_tag, a.alloc_size);
			next_tag = (uint8_t)(next_tag % 254u + 1u);
			bytes += a.alloc_size;
			nlive++;
			break;
		}
		case 2: { /* free, sometimes twice */
			if (nlive == 0)
				break;
			struct live_alloc l = live[idx];
			if (!filled((const uint8_t *)l.info.cpu_addr, l.info.alloc_size, l.tag) ||
			    macnv_slab_pool_free(pool, l.info.cpu_addr) != 0)
				abort();
			live[idx] = live[--nlive];
			bytes -= l.info.alloc_size;
			if ((in_u8(&in) & 1u) && macnv_slab_pool_free(pool, l.info.cpu_addr) != -1)
				abort();
			break;
		}
		case 3: { /* interior and foreign pointers are not allocations */
			int local = 0;
			if (macnv_slab_pool_free(pool, &local) != -1)
				abort();
			if (nlive == 0 || live[idx].info.alloc_size <= cfg.page_size)
				break;
			uint8_t *p = (uint8_t *)live[idx].info.cpu_addr + cfg.page_size;
			if (macnv_slab_pool_free(pool, p) != -1)
				abort();
			break;
		}
		case 4: { /* va_to_slab on an interior byte */
			if (nlive == 0)
				break;
			const struct macnv_slab_alloc_info *a = &live[idx].info;
			uint64_t delta = in_u16(&in) % a->alloc_size;
			uint32_t sid = UINT32_MAX;
			uint64_t off = 0, rem = 0;
			if (macnv_slab_pool_va_to_slab(pool, (const uint8_t *)a->cpu_addr + delta,
			                               &sid, &off, &rem) != 0 ||
			    sid != a->slab_id || off != a->slab_offset + delta ||
			    rem != a->slab_total_size - off)
				abort();
			break;
		}
		case 5: { /* expand an allocation's range: always valid */
			if (nlive == 0)
				break;
			const struct macnv_slab_alloc_info *a = &live[idx].info;
			uint64_t first = (in_u8(&in) * MMU) % a->alloc_size;
			uint64_t len = a->alloc_size - first;
			if (len / MMU > FUZZ_MAX_PAGES)
				len = FUZZ_MAX_PAGES * MMU;
			check_pages(&m, pool, a->slab_id, a->slab_offset + first, (size_t)len,
			            true);
			break;
		}
		case 6: { /* arbitrary expand request */
			struct macnv_slab_pool_stats st;
			macnv_slab_pool_get_stats(pool, &st);
			uint32_t sid = in_u8(&in) % (uint32_t)(st.slab_count + 1u);
			uint64_t off = in_u16(&in);
			size_t len = in_u8(&in);
			uint8_t unit = in_u8(&in);
			if (unit & 1u)
				off *= MMU;
			if (unit & 2u)
				len *= (size_t)MMU;
			check_pages(&m, pool, sid, off, len, false);
			break;
		}
		case 7: { /* release an owner: its empty slabs are zeroed and unbound */
			uint64_t owner = 1u + in_u8(&in) % 3u;
			macnv_slab_pool_release_owner(pool, owner);
			for (uint32_t sid = 0; sid < MACNV_SLAB_MAX_SLABS; sid++) {
				if (slab_owner[sid] != owner || live_in_slab(live, nlive, sid) != 0)
					continue;
				if (!filled(mock_for(&m, pool, sid)->mem, cfg.page_size, 0))
					abort();
				slab_owner[sid] = 0;
			}
			break;
		}
		case 8: { /* owner gone, process alive: its empty slabs are retained, not zeroed */
			uint64_t owner = 1u + in_u8(&in) % 3u;
			int32_t pid = (int32_t)(1u + in_u8(&in) % 3u);
			size_t want = 0;
			for (uint32_t sid = 0; sid < MACNV_SLAB_MAX_SLABS; sid++) {
				if (slab_owner[sid] != owner || live_in_slab(live, nlive, sid) != 0)
					continue;
				slab_owner[sid] = RETAINED_FOR(pid);
				want++;
			}
			if (macnv_slab_pool_retain_owner(pool, owner, pid) != want)
				abort();
			for (uint32_t sid = 0; sid < MACNV_SLAB_MAX_SLABS; sid++) {
				struct macnv_slab_state_info si;
				if (slab_owner[sid] != RETAINED_FOR(pid))
					continue;
				if (macnv_slab_pool_slab_state(pool, sid, &si) != 0 ||
				    si.state != MACNV_SLAB_STATE_RETAINED || si.retain_pid != pid)
					abort();
			}
			break;
		}
		case 9: { /* process exit: its retained slabs are zeroed and unbound */
			int32_t pid = (int32_t)(1u + in_u8(&in) % 3u);
			size_t want = 0;
			for (uint32_t sid = 0; sid < MACNV_SLAB_MAX_SLABS; sid++)
				want += slab_owner[sid] == RETAINED_FOR(pid);
			if (macnv_slab_pool_release_retained(pool, pid) != want)
				abort();
			for (uint32_t sid = 0; sid < MACNV_SLAB_MAX_SLABS; sid++) {
				if (slab_owner[sid] != RETAINED_FOR(pid))
					continue;
				if (!filled(mock_for(&m, pool, sid)->mem, cfg.page_size, 0))
					abort();
				slab_owner[sid] = 0;
			}
			break;
		}
		default:
			break;
		}
	}

	struct macnv_slab_pool_stats st;
	macnv_slab_pool_get_stats(pool, &st);
	if (st.used_bytes != bytes || st.alloc_count - st.free_count != nlive ||
	    st.used_bytes > st.pool_bytes || st.peak_bytes > st.pool_bytes ||
	    st.slab_count > st.max_slab_count || st.slab_count != m.live)
		abort();
	for (size_t i = 0; i < nlive; i++) {
		if (macnv_slab_pool_free(pool, live[i].info.cpu_addr) != 0)
			abort();
	}
	macnv_slab_pool_get_stats(pool, &st);
	if (st.used_bytes != 0)
		abort();
	macnv_slab_pool_destroy(pool);
	if (m.live != 0)
		abort(); /* every slab, accepted or rejected, was released exactly once */
	return 0;
}

#ifdef MACNV_FUZZ_STANDALONE
#define FUZZ_MAX_FILE_BYTES 65536u

int main(int argc, char **argv)
{
	int files_run = 0;
	for (int i = 1; i < argc; i++) {
		if (argv[i][0] == '-')
			continue; /* ignore libFuzzer flags (-max_total_time, -runs, etc.) */
		FILE *f = fopen(argv[i], "rb");
		if (!f) {
			perror(argv[i]);
			return 2;
		}
		uint8_t *buf = (uint8_t *)malloc(FUZZ_MAX_FILE_BYTES);
		size_t n = buf ? fread(buf, 1, FUZZ_MAX_FILE_BYTES, f) : 0;
		fclose(f);
		if (buf)
			(void)LLVMFuzzerTestOneInput(buf, n);
		free(buf);
		files_run++;
	}
	if (files_run == 0) {
		/* Built-in deterministic smoke corpus when libFuzzer is unavailable. */
		uint32_t rng = 0x51ab900du;
		uint8_t buf[1024];
		for (int iter = 0; iter < 2048; iter++) {
			rng = rng * 1664525u + 1013904223u;
			size_t len = (size_t)(rng % sizeof(buf));
			for (size_t j = 0; j < len; j++) {
				rng = rng * 1664525u + 1013904223u;
				buf[j] = (uint8_t)(rng >> 24);
			}
			(void)LLVMFuzzerTestOneInput(buf, len);
		}
	}
	return 0;
}
#endif
