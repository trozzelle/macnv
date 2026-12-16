/*
 * macnv: macnv_slab_pool.h
 *
 * DART slab pool: a best-fit suballocator over shared-memory slabs whose pages are mapped into
 * the GPU's DMA (DART) address space in one or more IOVA segments. Each slab is handed out as a
 * single CPU-VA contiguous extent, so one allocation may span DART segment boundaries while
 * staying usable as one Metal no-copy buffer. expand_4k_pages() turns a slab range into the exact
 * 4 KiB IOVAs the NVIDIA MMU page tables need.
 *
 * Slab backing comes from an injected adapter, so the allocator is testable offline.
 *
 * Slab lifecycle (one state per slab):
 *   UNOWNED   - bound to no owner; serves owner-0 allocations, or binds to a new owner.
 *   ACTIVE    - bound to one non-zero owner; only that owner's allocations land in it.
 *   RETAINED  - its owner is gone, but the process that may still map the slab (its pid) is
 *               alive: no owner can claim it until macnv_slab_pool_release_retained(pid).
 *   SCRUBBING - being zeroed without any pool lock held; nobody can claim it meanwhile.
 */
#ifndef MACNV_SLAB_POOL_H
#define MACNV_SLAB_POOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MACNV_SLAB_PAGE_SIZE 16384ULL
#define MACNV_SLAB_MAX_SLABS 24u
#define MACNV_SLAB_MAX_SEGMENTS 32u
#define MACNV_SLAB_MMU_PAGE_SIZE 4096ULL

enum macnv_slab_state {
	MACNV_SLAB_STATE_UNOWNED = 0,
	MACNV_SLAB_STATE_ACTIVE = 1,
	MACNV_SLAB_STATE_RETAINED = 2,
	MACNV_SLAB_STATE_SCRUBBING = 3,
};

struct macnv_slab_segment {
	uint64_t iova;
	uint64_t len;
};

struct macnv_slab_backing {
	uint8_t *cpu_base;
	size_t size;
	int shm_fd;
	size_t nsegments;
	struct macnv_slab_segment segments[MACNV_SLAB_MAX_SEGMENTS];
};

/*
 * Slab-backing adapter seam.
 *
 * alloc_slab: allocate a slab of at least requested_bytes. On success return 0 and fill *out with
 * a mapped cpu_base (4 KiB aligned), its mapped size, shm_fd, and 1..MACNV_SLAB_MAX_SEGMENTS DART
 * segments laid out back to back in CPU VA starting at cpu_base. The pool uses the longest prefix
 * of segments whose len is a non-zero multiple of MACNV_SLAB_MMU_PAGE_SIZE, whose iova is
 * MACNV_SLAB_MMU_PAGE_SIZE aligned and does not overflow, and which fits inside size; the usable
 * length is that prefix rounded down to the pool page size. Ownership transfers to the pool, even
 * when the slab is rejected. Calls are serialized by the pool and made without the pool's
 * allocation lock held.
 *
 * release_slab: optional. If NULL the pool calls munmap(cpu_base, size) and close(shm_fd >= 0).
 *
 * scrub_slab: optional. Zeroes [base, base + len) of a whole slab whose previous owner is gone. If
 * NULL the pool uses memset(). Called without any pool lock held while the slab is SCRUBBING.
 */
struct macnv_slab_allocator_ops {
	void *ctx;
	int (*alloc_slab)(void *ctx, size_t requested_bytes, struct macnv_slab_backing *out);
	void (*release_slab)(void *ctx, const struct macnv_slab_backing *slab);
	void (*scrub_slab)(void *ctx, void *base, size_t len);
};

struct macnv_slab_pool_config {
	size_t initial_slabs; /* slabs to pre-allocate on create (0 => 4) */
	size_t max_slabs; /* growth ceiling (0 => initial_slabs; clamped to MACNV_SLAB_MAX_SLABS) */
	size_t slab_size_bytes; /* default slab size (0 => 64 MiB) */
	size_t page_size;       /* power of two >= MACNV_SLAB_MMU_PAGE_SIZE (0 => 16 KiB) */
	/*
	 * Slabs one non-zero owner may hold at once: bound to it (ACTIVE, or being scrubbed for it)
	 * or, when its process is known, bound to any owner of that process or RETAINED for it. No
	 * single owner or process can take every slab by default. 0 => max(1, max_slabs / 2);
	 * clamped to [1, max_slabs].
	 */
	size_t max_slabs_per_owner;
	bool verbose; /* stderr diagnostics on slab add / OOM */
};

struct macnv_slab_pool_stats {
	uint64_t pool_bytes;
	uint64_t used_bytes;
	uint64_t peak_bytes;
	uint64_t alloc_count;
	uint64_t free_count;
	size_t slab_count;
	size_t max_slab_count;
	size_t max_slabs_per_owner;
	size_t bound_slab_count;    /* ACTIVE, RETAINED or SCRUBBING */
	size_t retained_slab_count; /* RETAINED slabs */
	uint64_t max_iova_end;
};

struct macnv_slab_pid_usage {
	size_t quota_slabs;         /* ACTIVE/SCRUBBING slabs of pid + RETAINED(pid) slabs */
	uint64_t active_free_bytes; /* free bytes inside pid's own ACTIVE slabs */
};

struct macnv_slab_state_info {
	enum macnv_slab_state state;
	uint64_t owner_id;  /* ACTIVE / SCRUBBING: the owner it is (or will be) bound to, else 0 */
	int32_t owner_pid;  /* ACTIVE / SCRUBBING: that owner's process (0 when unknown), else 0 */
	int32_t retain_pid; /* RETAINED: the process that may still map it, else 0 */
	size_t active_allocs; /* live allocations in the slab */
};

struct macnv_slab_alloc_info {
	void *cpu_addr;         /* start of the allocation (page_size aligned within the slab) */
	uint64_t first_iova;    /* IOVA of the first byte of the allocation */
	uint32_t slab_id;       /* slab that holds the allocation */
	uint64_t slab_offset;   /* cpu_addr - slab cpu_base */
	size_t alloc_size;      /* requested size rounded up to page_size */
	size_t slab_total_size; /* mapped size of the slab (as passed to munmap / the shm fd) */
	int shm_fd;             /* slab shared-memory fd, still owned by the pool */
};

struct macnv_slab_pool;

/* All int-returning functions return 0 on success and -1 on failure, except slab_fd. */
int macnv_slab_pool_create(const struct macnv_slab_pool_config *cfg,
                           const struct macnv_slab_allocator_ops *ops,
                           struct macnv_slab_pool **out);
void macnv_slab_pool_destroy(struct macnv_slab_pool *pool);

/* Allocates zeroed memory from slabs not bound to any owner (owner_id 0). */
int macnv_slab_pool_alloc(struct macnv_slab_pool *pool, size_t size,
                          struct macnv_slab_alloc_info *out);
/*
 * Allocates zeroed memory for owner_id, whose process is owner_pid (> 0, or 0 when unknown). A
 * non-zero owner is served only from slabs already bound to it (ACTIVE), or else from an empty
 * UNOWNED slab (zeroed first, without the pool lock, if it ever held data) that becomes bound to
 * it, or else from a newly grown slab. A slab therefore never holds allocations of two different
 * owners. An owner needing another slab fails without growing the pool once max_slabs_per_owner
 * slabs are held against its quota: its own, and with a known owner_pid also those of the other
 * owners of that process and those RETAINED(owner_pid). owner_id 0 behaves like
 * macnv_slab_pool_alloc() and ignores owner_pid.
 */
int macnv_slab_pool_alloc_owned(struct macnv_slab_pool *pool, uint64_t owner_id, int32_t owner_pid,
                                size_t size, struct macnv_slab_alloc_info *out);
/*
 * Unbinds every ACTIVE slab of owner_id that holds no live allocation: it is zeroed (SCRUBBING,
 * without the pool lock) and becomes UNOWNED. Slabs that still hold allocations of owner_id stay
 * bound to it. Freeing an owner's last allocation does not unbind its slabs, because the owner may
 * still map them; call this once nothing can reach them any more.
 */
void macnv_slab_pool_release_owner(struct macnv_slab_pool *pool, uint64_t owner_id);
/*
 * Like release_owner(), for an owner that is gone while process pid may still map its slabs (it
 * received their fds): every empty ACTIVE slab of owner_id becomes RETAINED(pid) without being
 * zeroed, and stays unclaimable until macnv_slab_pool_release_retained(pid). pid <= 0 behaves
 * like release_owner(). Returns the number of slabs retained.
 */
size_t macnv_slab_pool_retain_owner(struct macnv_slab_pool *pool, uint64_t owner_id, int32_t pid);
/*
 * Process pid has exited: every slab RETAINED(pid) is zeroed (SCRUBBING, without the pool lock)
 * and becomes UNOWNED. Returns the number of slabs released.
 */
size_t macnv_slab_pool_release_retained(struct macnv_slab_pool *pool, int32_t pid);
/* Reports one slab's lifecycle state. */
int macnv_slab_pool_slab_state(struct macnv_slab_pool *pool, uint32_t slab_id,
                               struct macnv_slab_state_info *out);
/* cpu_addr must be exactly a cpu_addr returned by alloc and not yet freed. */
int macnv_slab_pool_free(struct macnv_slab_pool *pool, void *cpu_addr);

/* Maps any pointer inside a slab mapping to (slab, offset, bytes remaining in the mapping). */
int macnv_slab_pool_va_to_slab(struct macnv_slab_pool *pool, const void *va, uint32_t *slab_id,
                               uint64_t *slab_off, uint64_t *slab_rem);
/* Returns the slab's shm fd (owned by the pool) or -1 for an unknown slab. */
int macnv_slab_pool_slab_fd(struct macnv_slab_pool *pool, uint32_t slab_id, size_t *slab_size_out);
/*
 * Writes the IOVA of every 4 KiB page of [slab_off, slab_off + len) of a slab's usable range.
 * slab_off and len must be non-zero multiples of MACNV_SLAB_MMU_PAGE_SIZE (slab_off may be 0) and
 * max_pages must be at least len / MACNV_SLAB_MMU_PAGE_SIZE.
 */
int macnv_slab_pool_expand_4k_pages(struct macnv_slab_pool *pool, uint32_t slab_id,
                                    uint64_t slab_off, size_t len, uint64_t *pages_out,
                                    size_t max_pages, size_t *npages_out);
void macnv_slab_pool_get_stats(struct macnv_slab_pool *pool, struct macnv_slab_pool_stats *out);
void macnv_slab_pool_get_stats_for_pid(struct macnv_slab_pool *pool, int32_t pid,
                                       struct macnv_slab_pool_stats *out,
                                       struct macnv_slab_pid_usage *pid_out);
/* Logs pool summary and per-slab occupancy/fragmentation to stderr. */
void macnv_slab_pool_dump_diagnostics(struct macnv_slab_pool *pool);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_SLAB_POOL_H */
