/*
 * macnv: macnv_slab_pool.c
 *
 * DART slab pool: best-fit suballocation with split/coalesce over one CPU-VA contiguous extent per
 * slab, serialized dynamic growth through the slab adapter, VA->slab lookup, and 4 KiB IOVA
 * expansion across DART segment boundaries.
 *
 * Locking: dma_lock guards the slab table, block list, slab states and counters. grow_lock
 * serializes slab growth; dma_lock is never held across ops.alloc_slab() or a whole-slab scrub. A
 * slab's backing is immutable until destroy; its state changes only under dma_lock.
 *
 * Ownership: a slab is UNOWNED (shared by owner-0 allocations), ACTIVE (bound to one non-zero
 * owner), RETAINED (its owner is gone, but a still-running process may map it) or SCRUBBING (being
 * zeroed outside dma_lock). Owned allocations never land in a slab bound to another owner, holding
 * owner-0 allocations, retained or being scrubbed, so whole-slab exports (the shm fd) never expose
 * another owner's bytes. The per-owner slab quota also covers every slab held for the owner's
 * process (its other owners' slabs and the slabs retained for it), so one process cannot exceed it
 * by opening several connections or by reconnecting while its old slabs are retained.
 */

#include "macnv_slab_pool.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define DEFAULT_INITIAL_SLABS 4u
#define DEFAULT_SLAB_SIZE (64ULL << 20)
#define HUGE_PAGE_ALIGN (2ULL << 20)
#define QUOTA_LOG_INTERVAL_NS 5000000000ULL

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
	uint64_t used_bytes;   /* live allocated bytes in this slab */
	enum macnv_slab_state state;
	uint64_t owner_id;    /* ACTIVE / SCRUBBING: bound (or binding) owner; otherwise 0 */
	int32_t owner_pid;    /* ACTIVE / SCRUBBING: that owner's process, or 0 when unknown */
	int32_t retain_pid;   /* RETAINED: the process that may still map the slab; otherwise 0 */
	size_t active_allocs; /* live allocations in this slab */
	bool dirty;           /* usable range may hold bytes written since it was last zeroed */
};

struct macnv_slab_pool {
	pthread_mutex_t dma_lock;
	pthread_mutex_t grow_lock;
	struct macnv_slab_allocator_ops ops;
	size_t page_size;
	size_t default_slab_size;
	size_t max_slab_count;
	size_t max_per_owner;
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
	uint64_t quota_log_last_ns;
	uint64_t quota_log_suppressed;
};

static uint64_t slab_now_ns(void)
{
	struct timespec ts;
	if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
		return 0;
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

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
	size_t per_owner =
		(cfg && cfg->max_slabs_per_owner) ? cfg->max_slabs_per_owner : max_slabs / 2u;
	if (per_owner < 1u)
		per_owner = 1u;
	if (per_owner > max_slabs)
		per_owner = max_slabs;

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
	pool->max_per_owner = per_owner;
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
 * Computes the leading byte padding required inside free block b so an allocation of need bytes
 * starts on a 2 MiB-aligned DART IOVA (enabling GPU 2 MiB huge-page PTEs). Returns false if b
 * cannot fit need bytes at a page-aligned, 2 MiB IOVA-aligned offset.
 */
static bool huge_pad_locked(const struct macnv_slab_pool *pool, const struct pool_slab *s,
                            const struct slab_block *b, size_t need, size_t *pad_out)
{
	if (need < HUGE_PAGE_ALIGN || b->size < need)
		return false;
	uint64_t iova = iova_at_locked(s, b->slab_off);
	uint64_t rem = iova & (HUGE_PAGE_ALIGN - 1u);
	size_t pad = rem ? (size_t)(HUGE_PAGE_ALIGN - rem) : 0u;
	if ((pad & (pool->page_size - 1u)) != 0 || pad > b->size || b->size - pad < need)
		return false;
	/* Avoid sacrificing whole-slot packing capacity when a slab/block lacks 2 MiB alignment
	 * slack (e.g. 8 x 16 MiB or 2 x 64 MiB inside a misaligned 128 MiB slab). Slabs sized
	 * with >= 2 MiB slack (such as 130 MiB) preserve both full slot density and 2 MiB
	 * huge-page alignment. */
	if (pad > 0 && (b->size - pad) / need < b->size / need)
		return false;
	/* Multi-segment slabs can change IOVA phase across a segment boundary; verify alignment. */
	if (pad > 0 && (iova_at_locked(s, b->slab_off + pad) & (HUGE_PAGE_ALIGN - 1u)) != 0)
		return false;
	*pad_out = pad;
	return true;
}

/*
 * Best-fitting free block of at least need bytes. With unbound_empty false, only slabs bound to
 * owner are searched (owner 0: the UNOWNED slabs); with it true, only UNOWNED slabs holding no
 * live allocation. For >= 2 MiB requests, prefers a block that can start on a 2 MiB-aligned IOVA
 * (returning the leading pad in *pad_out) and falls back to an unaligned fit if none exists.
 */
static struct slab_block *best_fit_locked(struct macnv_slab_pool *pool, size_t need, uint64_t owner,
                                          bool unbound_empty, size_t *pad_out)
{
	const enum macnv_slab_state want =
		(owner == 0 || unbound_empty) ? MACNV_SLAB_STATE_UNOWNED : MACNV_SLAB_STATE_ACTIVE;
	struct slab_block *best_plain = NULL;
	struct slab_block *best_huge = NULL;
	size_t best_huge_pad = 0;
	size_t best_huge_avail = SIZE_MAX;

	for (struct slab_block *b = pool->blocks; b; b = b->next) {
		if (b->used || b->size < need)
			continue;
		const struct pool_slab *s = &pool->slabs[b->slab_id];
		bool eligible = s->state == want &&
		                (unbound_empty ? s->active_allocs == 0 : s->owner_id == owner);
		if (!eligible)
			continue;
		if (!best_plain || b->size < best_plain->size)
			best_plain = b;
		size_t pad = 0;
		if (huge_pad_locked(pool, s, b, need, &pad)) {
			size_t avail = b->size - pad;
			if (!best_huge || avail < best_huge_avail ||
			    (avail == best_huge_avail && pad < best_huge_pad)) {
				best_huge = b;
				best_huge_pad = pad;
				best_huge_avail = avail;
				if (avail == need && pad == 0)
					break;
			}
		} else if (need < HUGE_PAGE_ALIGN && b->size == need) {
			break;
		}
	}
	if (best_huge) {
		*pad_out = best_huge_pad;
		return best_huge;
	}
	*pad_out = 0;
	return best_plain;
}

/* Zeroes a whole slab's usable range. Called without dma_lock while the slab is SCRUBBING. */
static void scrub_slab(const struct macnv_slab_pool *pool, const struct pool_slab *s)
{
	if (pool->ops.scrub_slab)
		pool->ops.scrub_slab(pool->ops.ctx, s->backing.cpu_base, (size_t)s->usable_bytes);
	else
		memset(s->backing.cpu_base, 0, (size_t)s->usable_bytes);
}

/*
 * Slabs held against the quota of owner (non-zero) and its process pid (> 0, or 0 when unknown):
 * slabs bound to owner or to another owner of pid, including those being scrubbed before their
 * owner gets them, and slabs RETAINED(pid).
 */
static size_t quota_slabs_locked(const struct macnv_slab_pool *pool, uint64_t owner, int32_t pid)
{
	size_t n = 0;
	for (size_t i = 0; i < pool->slab_count; i++) {
		const struct pool_slab *s = &pool->slabs[i];
		bool bound = s->owner_id != 0 && (s->state == MACNV_SLAB_STATE_ACTIVE ||
		                                  s->state == MACNV_SLAB_STATE_SCRUBBING);
		if (bound && (s->owner_id == owner || (pid > 0 && s->owner_pid == pid)))
			n++;
		else if (pid > 0 && s->state == MACNV_SLAB_STATE_RETAINED && s->retain_pid == pid)
			n++;
	}
	return n;
}

#define CLAIM_QUOTA (-2)

struct slab_diag_entry {
	uint32_t slab_id;
	enum macnv_slab_state state;
	uint64_t owner_id;
	int32_t owner_pid;
	int32_t retain_pid;
	uint64_t used_bytes;
	uint64_t usable_bytes;
	uint64_t largest_free;
	size_t active_allocs;
	size_t free_blocks;
};

static const char *slab_state_name(enum macnv_slab_state st)
{
	switch (st) {
	case MACNV_SLAB_STATE_UNOWNED:
		return "UNOWNED";
	case MACNV_SLAB_STATE_ACTIVE:
		return "ACTIVE";
	case MACNV_SLAB_STATE_RETAINED:
		return "RETAINED";
	case MACNV_SLAB_STATE_SCRUBBING:
		return "SCRUBBING";
	default:
		return "UNKNOWN";
	}
}

/* Rate-limited quota diagnostic dump: logs pool summary and per-slab occupancy/fragmentation
 * for owner/pid so OOM reports distinguish full slabs from fragmentation or retained slabs. */
static void log_quota_failure(struct macnv_slab_pool *pool, uint64_t owner_id, int32_t owner_pid,
                              size_t need)
{
	if (!pool->verbose)
		return;

	struct slab_diag_entry entries[MACNV_SLAB_MAX_SLABS];
	size_t nentries = 0;
	uint64_t pool_used = 0, pool_total = 0, max_iova_end = 0, suppressed = 0;
	size_t slab_count = 0, max_slab_count = 0, max_per_owner = 0, retained_count = 0;
	const uint64_t now = slab_now_ns();

	pthread_mutex_lock(&pool->dma_lock);
	if (pool->quota_log_last_ns != 0 && now >= pool->quota_log_last_ns &&
	    now - pool->quota_log_last_ns < QUOTA_LOG_INTERVAL_NS) {
		pool->quota_log_suppressed++;
		pthread_mutex_unlock(&pool->dma_lock);
		return;
	}
	suppressed = pool->quota_log_suppressed;
	pool->quota_log_suppressed = 0;
	pool->quota_log_last_ns = now ? now : 1u;

	pool_used = pool->used_bytes;
	pool_total = pool->pool_bytes;
	max_iova_end = pool->max_iova_end;
	slab_count = pool->slab_count;
	max_slab_count = pool->max_slab_count;
	max_per_owner = pool->max_per_owner;

	uint64_t largest_free_by_slab[MACNV_SLAB_MAX_SLABS] = {0};
	size_t free_blocks_by_slab[MACNV_SLAB_MAX_SLABS] = {0};
	for (const struct slab_block *b = pool->blocks; b; b = b->next) {
		if (!b->used && b->slab_id < pool->slab_count) {
			free_blocks_by_slab[b->slab_id]++;
			if ((uint64_t)b->size > largest_free_by_slab[b->slab_id])
				largest_free_by_slab[b->slab_id] = (uint64_t)b->size;
		}
	}

	for (size_t i = 0; i < pool->slab_count; i++) {
		const struct pool_slab *s = &pool->slabs[i];
		if (s->state == MACNV_SLAB_STATE_RETAINED)
			retained_count++;
		bool match = false;
		if (s->owner_id != 0 &&
		    (s->state == MACNV_SLAB_STATE_ACTIVE ||
		     s->state == MACNV_SLAB_STATE_SCRUBBING) &&
		    (s->owner_id == owner_id || (owner_pid > 0 && s->owner_pid == owner_pid))) {
			match = true;
		} else if (owner_pid > 0 && s->state == MACNV_SLAB_STATE_RETAINED &&
		           s->retain_pid == owner_pid) {
			match = true;
		}
		if (match && nentries < MACNV_SLAB_MAX_SLABS) {
			entries[nentries++] = (struct slab_diag_entry){
				.slab_id = (uint32_t)i,
				.state = s->state,
				.used_bytes = s->used_bytes,
				.usable_bytes = s->usable_bytes,
				.largest_free = largest_free_by_slab[i],
				.active_allocs = s->active_allocs,
				.free_blocks = free_blocks_by_slab[i],
			};
		}
	}
	pthread_mutex_unlock(&pool->dma_lock);

	fprintf(stderr,
	        "[macnv] DART slab quota: owner %llu (pid %d) already holds %zu slab(s) "
	        "(req=%zu used=%llu/%llu MiB slabs=%zu/%zu retained=%zu max_iova_end=0x%llx"
	        " suppressed=%llu)\n",
	        (unsigned long long)owner_id, (int)owner_pid, max_per_owner, need,
	        (unsigned long long)(pool_used >> 20), (unsigned long long)(pool_total >> 20),
	        slab_count, max_slab_count, retained_count, (unsigned long long)max_iova_end,
	        (unsigned long long)suppressed);
	for (size_t i = 0; i < nentries; i++) {
		const struct slab_diag_entry *e = &entries[i];
		fprintf(stderr,
		        "[macnv]   slab #%u (%s): used=%llu/%llu KiB allocs=%zu "
		        "largest_free=%llu KiB free_blocks=%zu\n",
		        e->slab_id, slab_state_name(e->state),
		        (unsigned long long)(e->used_bytes >> 10),
		        (unsigned long long)(e->usable_bytes >> 10), e->active_allocs,
		        (unsigned long long)(e->largest_free >> 10), e->free_blocks);
	}
}

/*
 * Claims the best-fitting free block for owner (of process pid) and fills *out. A non-zero owner
 * prefers its own slabs and otherwise binds an empty UNOWNED slab, if its slab quota allows; a
 * slab used since its last zeroing is scrubbed first, outside dma_lock. Returns 1 if claimed, 0 if
 * nothing fits, -1 on metadata allocation failure and CLAIM_QUOTA when the owner may not bind
 * another slab.
 */
static int try_claim(struct macnv_slab_pool *pool, uint64_t owner, int32_t pid, size_t need,
                     struct macnv_slab_alloc_info *out)
{
	pthread_mutex_lock(&pool->dma_lock);
	size_t pad = 0;
	struct slab_block *best = best_fit_locked(pool, need, owner, false, &pad);
	bool bind = false;
	if (!best && owner != 0) {
		if (quota_slabs_locked(pool, owner, pid) >= pool->max_per_owner) {
			pthread_mutex_unlock(&pool->dma_lock);
			return CLAIM_QUOTA;
		}
		best = best_fit_locked(pool, need, owner, true, &pad);
		bind = best != NULL;
	}
	if (!best) {
		pthread_mutex_unlock(&pool->dma_lock);
		return 0;
	}

	struct slab_block *prefix = NULL;
	struct slab_block *rem = NULL;
	if (pad > 0) {
		prefix = (struct slab_block *)calloc(1, sizeof(*prefix));
		if (!prefix) {
			pthread_mutex_unlock(&pool->dma_lock);
			return -1;
		}
	}
	if (best->size > pad + need) {
		rem = (struct slab_block *)calloc(1, sizeof(*rem));
		if (!rem) {
			free(prefix);
			pthread_mutex_unlock(&pool->dma_lock);
			return -1;
		}
	}
	if (prefix) {
		prefix->cpu = best->cpu;
		prefix->slab_off = best->slab_off;
		prefix->size = pad;
		prefix->slab_id = best->slab_id;
		prefix->prev = best->prev;
		prefix->next = best;
		if (best->prev)
			best->prev->next = prefix;
		else
			pool->blocks = prefix;
		best->prev = prefix;
		best->cpu += pad;
		best->slab_off += pad;
		best->size -= pad;
	}
	if (rem) {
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
	bool scrub = false;
	if (bind) {
		scrub = s->dirty;
		s->owner_id = owner;
		s->owner_pid = pid > 0 ? pid : 0;
		s->state = scrub ? MACNV_SLAB_STATE_SCRUBBING : MACNV_SLAB_STATE_ACTIVE;
	}
	s->active_allocs++;
	s->used_bytes += need;
	s->dirty = true;
	out->cpu_addr = best->cpu;
	out->first_iova = iova_at_locked(s, best->slab_off);
	out->slab_id = best->slab_id;
	out->slab_offset = best->slab_off;
	out->alloc_size = need;
	out->slab_total_size = s->backing.size;
	out->shm_fd = s->backing.shm_fd;
	pthread_mutex_unlock(&pool->dma_lock);

	if (scrub) {
		/* Nobody else can claim, free into or unbind a SCRUBBING slab. */
		scrub_slab(pool, s);
		pthread_mutex_lock(&pool->dma_lock);
		s->state = MACNV_SLAB_STATE_ACTIVE;
		pthread_mutex_unlock(&pool->dma_lock);
	}
	return 1;
}

int macnv_slab_pool_alloc(struct macnv_slab_pool *pool, size_t size,
                          struct macnv_slab_alloc_info *out)
{
	return macnv_slab_pool_alloc_owned(pool, 0, 0, size, out);
}

int macnv_slab_pool_alloc_owned(struct macnv_slab_pool *pool, uint64_t owner_id, int32_t owner_pid,
                                size_t size, struct macnv_slab_alloc_info *out)
{
	if (!out)
		return -1;
	memset(out, 0, sizeof(*out));
	out->shm_fd = -1;
	if (!pool || size == 0)
		return -1;
	if (owner_id == 0)
		owner_pid = 0;

	size_t need = 0;
	if (!align_up_checked(size, pool->page_size, &need))
		return -1;

	struct macnv_slab_alloc_info info;
	int rc = try_claim(pool, owner_id, owner_pid, need, &info);
	if (rc == CLAIM_QUOTA)
		log_quota_failure(pool, owner_id, owner_pid, need);
	if (rc < 0)
		return -1;
	if (rc == 0) {
		/* Slow path: serialize growth, re-checking for blocks freed or added meanwhile. */
		pthread_mutex_lock(&pool->grow_lock);
		for (;;) {
			rc = try_claim(pool, owner_id, owner_pid, need, &info);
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
		if (rc == CLAIM_QUOTA)
			log_quota_failure(pool, owner_id, owner_pid, need);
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
	pool->slabs[b->slab_id].used_bytes -= b->size;
	struct slab_block *prev = b->prev;
	coalesce_with_next_locked(b);
	coalesce_with_next_locked(prev);
	pthread_mutex_unlock(&pool->dma_lock);
	return 0;
}

static bool empty_active_of_locked(const struct pool_slab *s, uint64_t owner)
{
	return s->state == MACNV_SLAB_STATE_ACTIVE && s->owner_id == owner && s->active_allocs == 0;
}

/* Scrubs the SCRUBBING slabs ids[0..n) without dma_lock, then makes them UNOWNED. */
static void scrub_and_unbind(struct macnv_slab_pool *pool, const uint32_t *ids, size_t n)
{
	if (n == 0)
		return;
	for (size_t i = 0; i < n; i++)
		scrub_slab(pool, &pool->slabs[ids[i]]);
	pthread_mutex_lock(&pool->dma_lock);
	for (size_t i = 0; i < n; i++) {
		struct pool_slab *s = &pool->slabs[ids[i]];
		s->state = MACNV_SLAB_STATE_UNOWNED;
		s->owner_id = 0;
		s->owner_pid = 0;
		s->retain_pid = 0;
		s->dirty = false;
	}
	pthread_mutex_unlock(&pool->dma_lock);
}

void macnv_slab_pool_release_owner(struct macnv_slab_pool *pool, uint64_t owner_id)
{
	if (!pool || owner_id == 0)
		return;

	uint32_t ids[MACNV_SLAB_MAX_SLABS];
	size_t n = 0;
	pthread_mutex_lock(&pool->dma_lock);
	for (size_t i = 0; i < pool->slab_count; i++) {
		struct pool_slab *s = &pool->slabs[i];
		if (!empty_active_of_locked(s, owner_id))
			continue;
		if (s->dirty) {
			s->state = MACNV_SLAB_STATE_SCRUBBING;
			ids[n++] = (uint32_t)i;
		} else {
			s->state = MACNV_SLAB_STATE_UNOWNED;
			s->owner_id = 0;
			s->owner_pid = 0;
		}
	}
	pthread_mutex_unlock(&pool->dma_lock);
	scrub_and_unbind(pool, ids, n);
}

size_t macnv_slab_pool_retain_owner(struct macnv_slab_pool *pool, uint64_t owner_id, int32_t pid)
{
	if (!pool || owner_id == 0)
		return 0;
	if (pid <= 0) {
		macnv_slab_pool_release_owner(pool, owner_id);
		return 0;
	}

	size_t n = 0;
	pthread_mutex_lock(&pool->dma_lock);
	for (size_t i = 0; i < pool->slab_count; i++) {
		struct pool_slab *s = &pool->slabs[i];
		if (!empty_active_of_locked(s, owner_id))
			continue;
		s->state = MACNV_SLAB_STATE_RETAINED;
		s->owner_id = 0;
		s->owner_pid = 0;
		s->retain_pid = pid;
		n++;
	}
	pthread_mutex_unlock(&pool->dma_lock);
	return n;
}

size_t macnv_slab_pool_release_retained(struct macnv_slab_pool *pool, int32_t pid)
{
	if (!pool || pid <= 0)
		return 0;

	uint32_t ids[MACNV_SLAB_MAX_SLABS];
	size_t n = 0;
	pthread_mutex_lock(&pool->dma_lock);
	for (size_t i = 0; i < pool->slab_count; i++) {
		struct pool_slab *s = &pool->slabs[i];
		if (s->state != MACNV_SLAB_STATE_RETAINED || s->retain_pid != pid)
			continue;
		/* The process could write through its mapping at any time: always scrub. */
		s->state = MACNV_SLAB_STATE_SCRUBBING;
		ids[n++] = (uint32_t)i;
	}
	pthread_mutex_unlock(&pool->dma_lock);
	scrub_and_unbind(pool, ids, n);
	return n;
}

int macnv_slab_pool_slab_state(struct macnv_slab_pool *pool, uint32_t slab_id,
                               struct macnv_slab_state_info *out)
{
	if (!pool || !out)
		return -1;
	pthread_mutex_lock(&pool->dma_lock);
	if (slab_id >= pool->slab_count) {
		pthread_mutex_unlock(&pool->dma_lock);
		return -1;
	}
	const struct pool_slab *s = &pool->slabs[slab_id];
	out->state = s->state;
	out->owner_id = s->owner_id;
	out->owner_pid = s->owner_pid;
	out->retain_pid = s->retain_pid;
	out->active_allocs = s->active_allocs;
	pthread_mutex_unlock(&pool->dma_lock);
	return 0;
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

void macnv_slab_pool_get_stats_for_pid(struct macnv_slab_pool *pool, int32_t pid,
                                       struct macnv_slab_pool_stats *out,
                                       struct macnv_slab_pid_usage *pid_out)
{
	if (out)
		memset(out, 0, sizeof(*out));
	if (pid_out)
		memset(pid_out, 0, sizeof(*pid_out));
	if (!pool)
		return;

	pthread_mutex_lock(&pool->dma_lock);
	if (out) {
		out->pool_bytes = pool->pool_bytes;
		out->used_bytes = pool->used_bytes;
		out->peak_bytes = pool->peak_bytes;
		out->alloc_count = pool->alloc_count;
		out->free_count = pool->free_count;
		out->slab_count = pool->slab_count;
		out->max_slab_count = pool->max_slab_count;
		out->max_slabs_per_owner = pool->max_per_owner;
		out->max_iova_end = pool->max_iova_end;
	}
	for (size_t i = 0; i < pool->slab_count; i++) {
		const struct pool_slab *s = &pool->slabs[i];
		enum macnv_slab_state state = s->state;
		if (out) {
			out->bound_slab_count += state != MACNV_SLAB_STATE_UNOWNED;
			out->retained_slab_count += state == MACNV_SLAB_STATE_RETAINED;
		}
		if (pid_out && pid > 0) {
			if (s->owner_id != 0 && s->owner_pid == pid &&
			    (state == MACNV_SLAB_STATE_ACTIVE ||
			     state == MACNV_SLAB_STATE_SCRUBBING)) {
				pid_out->quota_slabs++;
				if (state == MACNV_SLAB_STATE_ACTIVE &&
				    s->usable_bytes > s->used_bytes) {
					uint64_t avail = s->usable_bytes - s->used_bytes;
					if (avail > UINT64_MAX - pid_out->active_free_bytes)
						pid_out->active_free_bytes = UINT64_MAX;
					else
						pid_out->active_free_bytes += avail;
				}
			} else if (state == MACNV_SLAB_STATE_RETAINED && s->retain_pid == pid) {
				pid_out->quota_slabs++;
			}
		}
	}
	pthread_mutex_unlock(&pool->dma_lock);
}

void macnv_slab_pool_get_stats(struct macnv_slab_pool *pool, struct macnv_slab_pool_stats *out)
{
	macnv_slab_pool_get_stats_for_pid(pool, 0, out, NULL);
}

void macnv_slab_pool_dump_diagnostics(struct macnv_slab_pool *pool)
{
	if (!pool)
		return;

	struct slab_diag_entry entries[MACNV_SLAB_MAX_SLABS];
	size_t nentries = 0;
	uint64_t pool_used = 0, pool_total = 0, peak_bytes = 0, max_iova_end = 0;
	uint64_t alloc_count = 0, free_count = 0;
	size_t slab_count = 0, max_slab_count = 0, max_per_owner = 0;
	size_t bound_count = 0, retained_count = 0;

	pthread_mutex_lock(&pool->dma_lock);
	pool_used = pool->used_bytes;
	pool_total = pool->pool_bytes;
	peak_bytes = pool->peak_bytes;
	max_iova_end = pool->max_iova_end;
	alloc_count = pool->alloc_count;
	free_count = pool->free_count;
	slab_count = pool->slab_count;
	max_slab_count = pool->max_slab_count;
	max_per_owner = pool->max_per_owner;

	uint64_t largest_free_by_slab[MACNV_SLAB_MAX_SLABS] = {0};
	size_t free_blocks_by_slab[MACNV_SLAB_MAX_SLABS] = {0};
	for (const struct slab_block *b = pool->blocks; b; b = b->next) {
		if (!b->used && b->slab_id < pool->slab_count) {
			free_blocks_by_slab[b->slab_id]++;
			if ((uint64_t)b->size > largest_free_by_slab[b->slab_id])
				largest_free_by_slab[b->slab_id] = (uint64_t)b->size;
		}
	}

	for (size_t i = 0; i < pool->slab_count && nentries < MACNV_SLAB_MAX_SLABS; i++) {
		const struct pool_slab *s = &pool->slabs[i];
		if (s->state != MACNV_SLAB_STATE_UNOWNED)
			bound_count++;
		if (s->state == MACNV_SLAB_STATE_RETAINED)
			retained_count++;
		entries[nentries++] = (struct slab_diag_entry){
			.slab_id = (uint32_t)i,
			.state = s->state,
			.owner_id = s->owner_id,
			.owner_pid = s->owner_pid,
			.retain_pid = s->retain_pid,
			.used_bytes = s->used_bytes,
			.usable_bytes = s->usable_bytes,
			.largest_free = largest_free_by_slab[i],
			.active_allocs = s->active_allocs,
			.free_blocks = free_blocks_by_slab[i],
		};
	}
	pthread_mutex_unlock(&pool->dma_lock);

	fprintf(stderr,
	        "[macnv] DART slab pool diagnostics: used=%llu/%llu MiB peak=%llu MiB "
	        "slabs=%zu/%zu bound=%zu retained=%zu max_per_owner=%zu max_iova_end=0x%llx "
	        "allocs=%llu frees=%llu\n",
	        (unsigned long long)(pool_used >> 20), (unsigned long long)(pool_total >> 20),
	        (unsigned long long)(peak_bytes >> 20), slab_count, max_slab_count, bound_count,
	        retained_count, max_per_owner, (unsigned long long)max_iova_end,
	        (unsigned long long)alloc_count, (unsigned long long)free_count);
	for (size_t i = 0; i < nentries; i++) {
		const struct slab_diag_entry *e = &entries[i];
		fprintf(stderr,
		        "[macnv]   slab #%u (%s owner=%llu pid=%d retain_pid=%d): "
		        "used=%llu/%llu KiB allocs=%zu largest_free=%llu KiB free_blocks=%zu\n",
		        e->slab_id, slab_state_name(e->state), (unsigned long long)e->owner_id,
		        (int)e->owner_pid, (int)e->retain_pid,
		        (unsigned long long)(e->used_bytes >> 10),
		        (unsigned long long)(e->usable_bytes >> 10), e->active_allocs,
		        (unsigned long long)(e->largest_free >> 10), e->free_blocks);
	}
	fflush(stderr);
}
