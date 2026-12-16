/*
 * macnv: macnvd_gaming.h
 *
 * SPDX-License-Identifier: MIT
 *
 * Pure-C11 helpers for the --gaming DART slab preset and truthful DART-backed
 * GTT memory budget calculation reported through Wire v3 VK_INFO.
 */
#ifndef MACNV_MACNVD_GAMING_H
#define MACNV_MACNVD_GAMING_H

#include "macnv_slab_pool.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Reported GTT cap and recommended client budget (1,856 MiB), not a mapping limit.
 * Client and private slabs share Apple Silicon's ~2,047 MiB DART IOVA window per
 * TinyGPU session. With live gsp->staging skipped and gaming TINYNV_DESC_MB=4, active
 * private slabs take 128 MiB, leaving room for 14 x 130 MiB (1,820 MiB) client slabs. */
#define MACNV_DART_SAFE_CEILING_BYTES (1856ULL << 20)

/* Default non-gaming client slab pool settings. */
#define MACNV_DEFAULT_SLAB_COUNT 2u
#define MACNV_DEFAULT_MAX_SLAB_COUNT 8u
#define MACNV_DEFAULT_SLAB_MIB 64u

/* --gaming preset: 4..14 x 130 MiB client slabs (1,820 MiB raw, 1,792 MiB of
 * 2 MiB-aligned 16 MiB chunks), full budget available to one game. */
#define MACNV_GAMING_SLAB_COUNT 4u
#define MACNV_GAMING_MAX_SLAB_COUNT 14u
#define MACNV_GAMING_SLAB_MIB 130u
#define MACNV_GAMING_MAX_SLABS_PER_CLIENT 14u

struct macnv_gaming_slab_opts {
	bool gaming;
	bool slabs_explicit;
	bool max_slabs_explicit;
	bool max_per_client_explicit;
	bool slab_mib_explicit;
	uint32_t slabs;
	uint32_t max_slabs;
	uint32_t max_per_client; /* 0 => slab pool default max(1, max_slabs / 2) */
	uint32_t slab_mib;
};

/*
 * Resolve effective slab pool parameters for macnvd startup.
 *
 * When opts->gaming is true, any field not explicitly set by the caller takes
 * the gaming preset (4 / 14 / 130 MiB / 14 per client). Explicit flags always
 * win. Ensures max_slabs >= slabs and clamps max_slabs / slabs / max_per_client
 * to MACNV_SLAB_MAX_SLABS.
 */
void macnvd_gaming_resolve_slab_opts(struct macnv_gaming_slab_opts *opts);

/*
 * Compute the DART-backed host-visible GTT budget (total and live free bytes)
 * from client slab pool statistics and optional requesting-process usage.
 *
 * Total is bounded by min(per-client slab capacity, dart_ceiling_bytes).
 * When pid_usage is non-NULL, free counts claimable whole slabs remaining under
 * both the pool limit and the caller's per-process quota, plus the free bytes
 * inside the caller's own ACTIVE slabs, clamped to total. When pid_usage is
 * NULL (snapshot / unknown caller), free falls back to pool-wide claimable
 * whole slabs capped by the per-client quota and total.
 * If stats is NULL or yields zero capacity, both outputs are set to zero.
 */
void macnvd_gaming_compute_gart_budget(const struct macnv_slab_pool_stats *stats,
                                       const struct macnv_slab_pid_usage *pid_usage,
                                       uint64_t slab_size_bytes, uint64_t dart_ceiling_bytes,
                                       uint64_t *gart_total_out, uint64_t *gart_free_out);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_MACNVD_GAMING_H */
