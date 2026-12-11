/*
 * macnv: macnv_slab_pool.c
 *
 * DART slab pool: best-fit suballocation with split/coalesce over one CPU-VA contiguous extent per
 * slab, serialized dynamic growth through the slab adapter, VA->slab lookup, and 4 KiB IOVA
 * expansion across DART segment boundaries.
 *
 * Locking: dma_lock guards the slab table, block list, slab ownership and counters. grow_lock
 * serializes slab growth; dma_lock is never held across ops.alloc_slab(). A slab's backing is
 * immutable until destroy; its owner binding changes only under dma_lock.
 *
 * Ownership: a slab is either unbound (owner_id 0, shared by owner-0 allocations) or bound to one
 * non-zero owner. Owned allocations never land in a slab bound to another owner or holding
 * owner-0 allocations, so whole-slab exports (the shm fd) never expose another owner's bytes.
 */

#include "macnv_slab_pool.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define DEFAULT_INITIAL_SLABS 4u
#define DEFAULT_SLAB_SIZE (64ULL << 20)

struct slab_block {
	uint8_t *cpu;
	uint64_t slab_off;
	size_t size;
	uint32_t slab_id;
	bool used;
	struct slab_block *next;
	struct slab_block *prev;
};

struct pool_slab {
	struct macnv_slab_backing backing;
	uint64_t usable_bytes; /* [0, usable_bytes) is covered by valid segments */
	uint64_t owner_id;     /* 0 = unbound */
	size_t active_allocs;  /* live allocations in this slab */
	bool dirty;            /* usable range may hold bytes written since it was last zeroed */
};

struct macnv_slab_pool {
	pthread_mutex_t dma_lock;
	pthread_mutex_t grow_lock;
	struct macnv_slab_allocator_ops ops;
	size_t page_size;
	size_t default_slab_size;
	size_t max_slab_count;
	bool verbose;

	struct pool_slab slabs[MACNV_SLAB_MAX_SLABS];
	size_t slab_count;
	struct slab_block *blocks; /* blocks of one slab are adjacent and in address order */

	uint64_t pool_bytes;
	uint64_t used_bytes;
	uint64_t peak_bytes;
	uint64_t alloc_count;
	uint64_t free_count;
	uint64_t max_iova_end;
};

static bool is_power_of_two(size_t v)
{
	return v != 0 && (v & (v - 1u)) == 0;
}

static bool align_up_checked(size_t v, size_t align, size_t *out)
{
	if (v > SIZE_MAX - (align - 1u))
		return false;
	*out = (v + align - 1u) & ~(align - 1u);
	return true;
}

static void release_backing(const struct macnv_slab_allocator_ops *ops,
                            const struct macnv_slab_backing *slab)
{
	if (ops->release_slab) {
		ops->release_slab(ops->ctx, slab);
		return;
	}
	if (slab->cpu_base && slab->size > 0)
		munmap(slab->cpu_base, slab->size);
	if (slab->shm_fd >= 0)
		close(slab->shm_fd);
}

/*
 * Validates the adapter's segment list. Returns the usable byte count (0 if the slab is unusable)
 * and stores the number of segments that back it in *nvalid_out.
 */
static uint64_t slab_usable_bytes(const struct macnv_slab_backing *b, size_t page_size,
                                  size_t *nvalid_out, uint64_t *max_iova_end_out)
{
	*nvalid_out = 0;
	*max_iova_end_out = 0;
	if (!b->cpu_base || b->size == 0 || b->nsegments == 0 ||
	    b->nsegments > MACNV_SLAB_MAX_SEGMENTS ||
	    ((uintptr_t)b->cpu_base & (MACNV_SLAB_MMU_PAGE_SIZE - 1u)) != 0)
		return 0;

	uint64_t total = 0;
	size_t n = 0;
	for (; n < b->nsegments; n++) {
		uint64_t iova = b->segments[n].iova;
		uint64_t len = b->segments[n].len;
		if (len == 0 || (len & (MACNV_SLAB_MMU_PAGE_SIZE - 1u)) != 0 ||
		    (iova & (MACNV_SLAB_MMU_PAGE_SIZE - 1u)) != 0 || iova > UINT64_MAX - len ||
		    len > (uint64_t)b->size - total)
			break;
		total += len;
	}

	uint64_t usable = total & ~((uint64_t)page_size - 1u);
	if (usable == 0)
		return 0;

	/* Keep only segments that overlap the usable range; clip the last one for max_iova_end. */
	uint64_t start = 0;
	size_t nvalid = 0;
	uint64_t max_end = 0;
	while (start < usable) {
		uint64_t take = b->segments[nvalid].len;
		if (take > usable - start)
			take = usable - start;
		uint64_t end = b->segments[nvalid].iova + take;
		if (end > max_end)
			max_end = end;
		start += b->segments[nvalid].len;
		nvalid++;
	}
	*nvalid_out = nvalid;
	*max_iova_end_out = max_end;
	return usable;
}

/* Locates slab offset off (< usable_bytes) in the slab's segments. */
static uint64_t iova_at_locked(const struct pool_slab *s, uint64_t off)
{
	uint64_t seg_start = 0;
	size_t i = 0;
	while (off - seg_start >= s->backing.segments[i].len) {
		seg_start += s->backing.segments[i].len;
		i++;
	}
	return s->backing.segments[i].iova + (off - seg_start);
}

/*
 * Requests a slab from the adapter and installs it as one free block. Callers serialize add_slab
 * (grow_lock, or the single-threaded create), so slab_count cannot change between the capacity
 * check and the install; the adapter runs without dma_lock. On any failure the backing is released
 * and pool state is untouched. *usable_out receives the new slab's usable bytes.
 */
static int add_slab(struct macnv_slab_pool *pool, size_t requested_bytes, uint64_t *usable_out)
{
	pthread_mutex_lock(&pool->dma_lock);
	bool full = pool->slab_count >= pool->max_slab_count;
	pthread_mutex_unlock(&pool->dma_lock);
	if (full)
		return -1;

	size_t slab_size = 0;
	if (!align_up_checked(requested_bytes, pool->page_size, &slab_size))
		return -1;

	struct macnv_slab_backing backing;
	memset(&backing, 0, sizeof(backing));
	backing.shm_fd = -1;
	if (pool->ops.alloc_slab(pool->ops.ctx, slab_size, &backing) != 0)
		return -1;

	size_t nvalid = 0;
	uint64_t max_end = 0;
	uint64_t usable = slab_usable_bytes(&backing, pool->page_size, &nvalid, &max_end);
	if (usable == 0) {
		if (pool->verbose) {
			fprintf(stderr,
			        "[macnv] slab adapter returned an unusable slab (base=%p size=%zu "
			        "nseg=%zu)\n",
			        (void *)backing.cpu_base, backing.size, backing.nsegments);
		}
		release_backing(&pool->ops, &backing);
		return -1;
	}

	struct slab_block *b = (struct slab_block *)calloc(1, sizeof(*b));
	if (!b) {
		release_backing(&pool->ops, &backing);
		return -1;
	}
	b->cpu = backing.cpu_base;
	b->size = (size_t)usable;

	pthread_mutex_lock(&pool->dma_lock);
	size_t slab_id = pool->slab_count;
	struct pool_slab *s = &pool->slabs[slab_id];
	s->backing = backing;
	s->usable_bytes = usable;
	pool->slab_count++;

	b->slab_id = (uint32_t)slab_id;
	b->next = pool->blocks;
	if (pool->blocks)
		pool->blocks->prev = b;
	pool->blocks = b;

	pool->pool_bytes += usable;
	if (max_end > pool->max_iova_end)
		pool->max_iova_end = max_end;
	pthread_mutex_unlock(&pool->dma_lock);

	if (pool->verbose) {
		fprintf(stderr,
		        "[macnv] DART slab #%zu: cpu=%p size=%zu usable=%llu nseg=%zu/%zu "
		        "max_iova_end=0x%llx\n",
		        slab_id, (void *)backing.cpu_base, backing.size, (unsigned long long)usable,
		        nvalid, backing.nsegments, (unsigned long long)max_end);
	}
	*usable_out = usable;
	return 0;
}

int macnv_slab_pool_create(const struct macnv_slab_pool_config *cfg,
                           const struct macnv_slab_allocator_ops *ops, struct macnv_slab_pool **out)
{
	if (!out)
		return -1;
	*out = NULL;
	if (!ops || !ops->alloc_slab)
		return -1;

	size_t page_size = (cfg && cfg->page_size) ? cfg->page_size : MACNV_SLAB_PAGE_SIZE;
	if (!is_power_of_two(page_size) || page_size < MACNV_SLAB_MMU_PAGE_SIZE)
		return -1;

	size_t initial_slabs =
		(cfg && cfg->initial_slabs) ? cfg->initial_slabs : DEFAULT_INITIAL_SLABS;
	if (initial_slabs > MACNV_SLAB_MAX_SLABS)
		initial_slabs = MACNV_SLAB_MAX_SLABS;
	size_t max_slabs = (cfg && cfg->max_slabs) ? cfg->max_slabs : initial_slabs;
	if (max_slabs < initial_slabs)
		max_slabs = initial_slabs;
	if (max_slabs > MACNV_SLAB_MAX_SLABS)
		max_slabs = MACNV_SLAB_MAX_SLABS;
	size_t slab_size = (cfg && cfg->slab_size_bytes) ? cfg->slab_size_bytes : DEFAULT_SLAB_SIZE;

	struct macnv_slab_pool *pool = (struct macnv_slab_pool *)calloc(1, sizeof(*pool));
	if (!pool)
		return -1;
	if (pthread_mutex_init(&pool->dma_lock, NULL) != 0) {
		free(pool);
		return -1;
	}
	if (pthread_mutex_init(&pool->grow_lock, NULL) != 0) {
		pthread_mutex_destroy(&pool->dma_lock);
		free(pool);
		return -1;
	}
	pool->ops = *ops;
	pool->page_size = page_size;
	pool->default_slab_size = slab_size;
	pool->max_slab_count = max_slabs;
	pool->verbose = cfg ? cfg->verbose : false;

	for (size_t i = 0; i < initial_slabs; i++) {
		uint64_t usable = 0;
		if (add_slab(pool, slab_size, &usable) == 0)
			continue;
		if (pool->verbose)
			fprintf(stderr, "[macnv] failed to allocate DART slab %zu/%zu\n", i + 1,
			        initial_slabs);
		if (i == 0) {
			macnv_slab_pool_destroy(pool);
			return -1;
		}
		break;
	}

	*out = pool;
	return 0;
}

void macnv_slab_pool_destroy(struct macnv_slab_pool *pool)
{
	if (!pool)
		return;

	struct slab_block *cur = pool->blocks;
	while (cur) {
		struct slab_block *next = cur->next;
		free(cur);
		cur = next;
	}
	for (size_t i = 0; i < pool->slab_count; i++)
		release_backing(&pool->ops, &pool->slabs[i].backing);

	pthread_mutex_destroy(&pool->grow_lock);
	pthread_mutex_destroy(&pool->dma_lock);
	free(pool);
}

/*
 * Best-fitting free block of at least need bytes. With unbound_empty false, only slabs bound to
 * owner are searched (owner 0: the unbound slabs); with it true, only unbound slabs holding no
 * live allocation.
 */
static struct slab_block *best_fit_locked(struct macnv_slab_pool *pool, size_t need, uint64_t owner,
                                          bool unbound_empty)
{
	struct slab_block *best = NULL;
	for (struct slab_block *b = pool->blocks; b; b = b->next) {
		if (b->used || b->size < need)
			continue;
		const struct pool_slab *s = &pool->slabs[b->slab_id];
		bool eligible = unbound_empty ? (s->owner_id == 0 && s->active_allocs == 0)
		                              : s->owner_id == owner;
		if (!eligible)
			continue;
		if (!best || b->size < best->size) {
			best = b;
			if (b->size == need)
				break;
		}
	}
	return best;
}

/*
 * Claims the best-fitting free block for owner under dma_lock and fills *out. A non-zero owner
 * prefers its own slabs and otherwise binds an empty unbound slab, zeroing it first if it was
 * used since its last zeroing. Returns 1 if claimed, 0 if nothing fits, -1 on metadata
 * allocation failure.
 */
static int try_claim(struct macnv_slab_pool *pool, uint64_t owner, size_t need,
                     struct macnv_slab_alloc_info *out)
{
	pthread_mutex_lock(&pool->dma_lock);
	struct slab_block *best = best_fit_locked(pool, need, owner, false);
	if (!best && owner != 0)
		best = best_fit_locked(pool, need, owner, true);
	if (!best) {
		pthread_mutex_unlock(&pool->dma_lock);
		return 0;
	}

	if (best->size > need) {
		struct slab_block *rem = (struct slab_block *)calloc(1, sizeof(*rem));
		if (!rem) {
			pthread_mutex_unlock(&pool->dma_lock);
			return -1;
		}
		rem->cpu = best->cpu + need;
		rem->slab_off = best->slab_off + need;
		rem->size = best->size - need;
		rem->slab_id = best->slab_id;
		rem->prev = best;
		rem->next = best->next;
		if (best->next)
			best->next->prev = rem;
		best->next = rem;
		best->size = need;
	}
	best->used = true;
	pool->used_bytes += need;
	if (pool->used_bytes > pool->peak_bytes)
		pool->peak_bytes = pool->used_bytes;
	pool->alloc_count++;

	struct pool_slab *s = &pool->slabs[best->slab_id];
	if (s->owner_id != owner) {
		if (s->dirty)
			memset(s->backing.cpu_base, 0, (size_t)s->usable_bytes);
		s->owner_id = owner;
	}
	s->active_allocs++;
	s->dirty = true;
	out->cpu_addr = best->cpu;
	out->first_iova = iova_at_locked(s, best->slab_off);
	out->slab_id = best->slab_id;
	out->slab_offset = best->slab_off;
	out->alloc_size = need;
	out->slab_total_size = s->backing.size;
	out->shm_fd = s->backing.shm_fd;
	pthread_mutex_unlock(&pool->dma_lock);
	return 1;
}

int macnv_slab_pool_alloc(struct macnv_slab_pool *pool, size_t size,
                          struct macnv_slab_alloc_info *out)
{
	return macnv_slab_pool_alloc_owned(pool, 0, size, out);
}

int macnv_slab_pool_alloc_owned(struct macnv_slab_pool *pool, uint64_t owner_id, size_t size,
                                struct macnv_slab_alloc_info *out)
{
	if (!out)
		return -1;
	memset(out, 0, sizeof(*out));
	out->shm_fd = -1;
	if (!pool || size == 0)
		return -1;

	size_t need = 0;
	if (!align_up_checked(size, pool->page_size, &need))
		return -1;

	struct macnv_slab_alloc_info info;
	int rc = try_claim(pool, owner_id, need, &info);
	if (rc < 0)
		return -1;
	if (rc == 0) {
		/* Slow path: serialize growth, re-checking for blocks freed or added meanwhile. */
		pthread_mutex_lock(&pool->grow_lock);
		for (;;) {
			rc = try_claim(pool, owner_id, need, &info);
			if (rc != 0)
				break;

			size_t grow =
				need > pool->default_slab_size ? need : pool->default_slab_size;
			uint64_t usable = 0;
			if (add_slab(pool, grow, &usable) != 0 || usable < need) {
				if (pool->verbose) {
					struct macnv_slab_pool_stats st;
					macnv_slab_pool_get_stats(pool, &st);
					fprintf(stderr,
					        "[macnv] DART slab OOM: requested=%zu used=%llu "
					        "pool=%llu slabs=%zu/%zu\n",
					        need, (unsigned long long)st.used_bytes,
					        (unsigned long long)st.pool_bytes, st.slab_count,
					        st.max_slab_count);
				}
				rc = -1;
				break;
			}
		}
		pthread_mutex_unlock(&pool->grow_lock);
		if (rc < 0)
			return -1;
	}

	/* The block is exclusively ours; zero it without holding any lock. */
	memset(info.cpu_addr, 0, need);
	*out = info;
	return 0;
}

static void coalesce_with_next_locked(struct slab_block *a)
{
	if (!a || !a->next)
		return;
	struct slab_block *n = a->next;
	if (a->used || n->used || a->slab_id != n->slab_id || a->cpu + a->size != n->cpu)
		return;
	a->size += n->size;
	a->next = n->next;
	if (n->next)
		n->next->prev = a;
	free(n);
}

int macnv_slab_pool_free(struct macnv_slab_pool *pool, void *cpu_addr)
{
	if (!pool || !cpu_addr)
		return -1;

	pthread_mutex_lock(&pool->dma_lock);
	struct slab_block *b = pool->blocks;
	while (b && !(b->used && b->cpu == (uint8_t *)cpu_addr))
		b = b->next;
	if (!b) {
		pthread_mutex_unlock(&pool->dma_lock);
		return -1;
	}
	b->used = false;
	pool->used_bytes -= b->size;
	pool->free_count++;
	pool->slabs[b->slab_id].active_allocs--;
	struct slab_block *prev = b->prev;
	coalesce_with_next_locked(b);
	coalesce_with_next_locked(prev);
	pthread_mutex_unlock(&pool->dma_lock);
	return 0;
}

void macnv_slab_pool_release_owner(struct macnv_slab_pool *pool, uint64_t owner_id)
{
	if (!pool || owner_id == 0)
		return;

	pthread_mutex_lock(&pool->dma_lock);
	for (size_t i = 0; i < pool->slab_count; i++) {
		struct pool_slab *s = &pool->slabs[i];
		if (s->owner_id != owner_id || s->active_allocs != 0)
			continue;
		if (s->dirty)
			memset(s->backing.cpu_base, 0, (size_t)s->usable_bytes);
		s->dirty = false;
		s->owner_id = 0;
	}
	pthread_mutex_unlock(&pool->dma_lock);
}

int macnv_slab_pool_va_to_slab(struct macnv_slab_pool *pool, const void *va, uint32_t *slab_id,
                               uint64_t *slab_off, uint64_t *slab_rem)
{
	if (!pool || !va)
		return -1;

	uintptr_t p = (uintptr_t)va;
	int rc = -1;
	pthread_mutex_lock(&pool->dma_lock);
	for (size_t i = 0; i < pool->slab_count; i++) {
		uintptr_t base = (uintptr_t)pool->slabs[i].backing.cpu_base;
		size_t sz = pool->slabs[i].backing.size;
		if (p < base || p - base >= sz)
			continue;
		uint64_t off = (uint64_t)(p - base);
		if (slab_id)
			*slab_id = (uint32_t)i;
		if (slab_off)
			*slab_off = off;
		if (slab_rem)
			*slab_rem = (uint64_t)sz - off;
		rc = 0;
		break;
	}
	pthread_mutex_unlock(&pool->dma_lock);
	return rc;
}

int macnv_slab_pool_slab_fd(struct macnv_slab_pool *pool, uint32_t slab_id, size_t *slab_size_out)
{
	if (!pool)
		return -1;

	pthread_mutex_lock(&pool->dma_lock);
	if (slab_id >= pool->slab_count) {
		pthread_mutex_unlock(&pool->dma_lock);
		return -1;
	}
	int fd = pool->slabs[slab_id].backing.shm_fd;
	if (slab_size_out)
		*slab_size_out = pool->slabs[slab_id].backing.size;
	pthread_mutex_unlock(&pool->dma_lock);
	return fd;
}

int macnv_slab_pool_expand_4k_pages(struct macnv_slab_pool *pool, uint32_t slab_id,
                                    uint64_t slab_off, size_t len, uint64_t *pages_out,
                                    size_t max_pages, size_t *npages_out)
{
	if (!pool || !pages_out || !npages_out || len == 0 ||
	    (slab_off & (MACNV_SLAB_MMU_PAGE_SIZE - 1u)) != 0 ||
	    ((uint64_t)len & (MACNV_SLAB_MMU_PAGE_SIZE - 1u)) != 0)
		return -1;
	size_t npages = (size_t)((uint64_t)len / MACNV_SLAB_MMU_PAGE_SIZE);
	if (max_pages < npages)
		return -1;

	pthread_mutex_lock(&pool->dma_lock);
	if (slab_id >= pool->slab_count) {
		pthread_mutex_unlock(&pool->dma_lock);
		return -1;
	}
	const struct pool_slab *s = &pool->slabs[slab_id];
	if (slab_off > s->usable_bytes || (uint64_t)len > s->usable_bytes - slab_off) {
		pthread_mutex_unlock(&pool->dma_lock);
		return -1;
	}

	const struct macnv_slab_segment *seg = s->backing.segments;
	uint64_t seg_start = 0;
	uint64_t off = slab_off;
	for (size_t k = 0; k < npages; k++, off += MACNV_SLAB_MMU_PAGE_SIZE) {
		while (off - seg_start >= seg->len) {
			seg_start += seg->len;
			seg++;
		}
		pages_out[k] = seg->iova + (off - seg_start);
	}
	pthread_mutex_unlock(&pool->dma_lock);
	*npages_out = npages;
	return 0;
}

void macnv_slab_pool_get_stats(struct macnv_slab_pool *pool, struct macnv_slab_pool_stats *out)
{
	if (!out)
		return;
	memset(out, 0, sizeof(*out));
	if (!pool)
		return;

	pthread_mutex_lock(&pool->dma_lock);
	out->pool_bytes = pool->pool_bytes;
	out->used_bytes = pool->used_bytes;
	out->peak_bytes = pool->peak_bytes;
	out->alloc_count = pool->alloc_count;
	out->free_count = pool->free_count;
	out->slab_count = pool->slab_count;
	out->max_slab_count = pool->max_slab_count;
	out->max_iova_end = pool->max_iova_end;
	pthread_mutex_unlock(&pool->dma_lock);
}
