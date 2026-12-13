/*
 * macnv: macnvd_gaming.c
 *
 * SPDX-License-Identifier: MIT
 *
 * Pure-C11 helpers for --gaming DART slab preset resolution and live GTT
 * budget reporting.
 */
#include "macnvd_gaming.h"

void macnvd_gaming_resolve_slab_opts(struct macnv_gaming_slab_opts *opts)
{
	if (!opts)
		return;

	if (opts->gaming) {
		if (!opts->slabs_explicit)
			opts->slabs = MACNV_GAMING_SLAB_COUNT;
		if (!opts->max_slabs_explicit)
			opts->max_slabs = MACNV_GAMING_MAX_SLAB_COUNT;
		if (!opts->slab_mib_explicit)
			opts->slab_mib = MACNV_GAMING_SLAB_MIB;
		if (!opts->max_per_client_explicit)
			opts->max_per_client = MACNV_GAMING_MAX_SLABS_PER_CLIENT;
	} else {
		if (!opts->slabs_explicit)
			opts->slabs = MACNV_DEFAULT_SLAB_COUNT;
		if (!opts->max_slabs_explicit)
			opts->max_slabs = MACNV_DEFAULT_MAX_SLAB_COUNT;
		if (!opts->slab_mib_explicit)
			opts->slab_mib = MACNV_DEFAULT_SLAB_MIB;
		if (!opts->max_per_client_explicit)
			opts->max_per_client = 0u;
	}

	if (opts->slabs == 0u)
		opts->slabs = 1u;
	if (opts->slabs > MACNV_SLAB_MAX_SLABS)
		opts->slabs = MACNV_SLAB_MAX_SLABS;
	if (opts->max_slabs > MACNV_SLAB_MAX_SLABS)
		opts->max_slabs = MACNV_SLAB_MAX_SLABS;
	if (opts->max_slabs < opts->slabs)
		opts->max_slabs = opts->slabs;
	if (opts->max_per_client > opts->max_slabs)
		opts->max_per_client = opts->max_slabs;
}

static uint64_t slab_bytes(size_t count, uint64_t slab_size)
{
	return slab_size && count > UINT64_MAX / slab_size ? UINT64_MAX : count * slab_size;
}

void macnvd_gaming_compute_gart_budget(const struct macnv_slab_pool_stats *stats,
                                       const struct macnv_slab_pid_usage *pid_usage,
                                       uint64_t slab_size_bytes, uint64_t dart_ceiling_bytes,
                                       uint64_t *gart_total_out, uint64_t *gart_free_out)
{
	uint64_t total = 0;
	uint64_t free_bytes = 0;

	if (stats) {
		uint64_t slab_sz = slab_size_bytes;
		if (slab_sz == 0 && stats->slab_count > 0)
			slab_sz = stats->pool_bytes / stats->slab_count;

		size_t cap_slabs = stats->max_slab_count;
		if (stats->max_slabs_per_owner > 0 &&
		    (cap_slabs == 0 || stats->max_slabs_per_owner < cap_slabs)) {
			cap_slabs = stats->max_slabs_per_owner;
		}
		if (cap_slabs == 0)
			cap_slabs = stats->slab_count;

		total = slab_bytes(cap_slabs, slab_sz);
		if (dart_ceiling_bytes > 0 && total > dart_ceiling_bytes)
			total = dart_ceiling_bytes;

		size_t limit = stats->max_slab_count ? stats->max_slab_count : stats->slab_count;
		size_t unclaimed =
			limit > stats->bound_slab_count ? limit - stats->bound_slab_count : 0;
		size_t quota_held = pid_usage ? pid_usage->quota_slabs : 0;
		size_t rem_quota = cap_slabs > quota_held ? cap_slabs - quota_held : 0;
		size_t claimable_slabs = unclaimed < rem_quota ? unclaimed : rem_quota;

		free_bytes = slab_bytes(claimable_slabs, slab_sz);
		if (pid_usage && pid_usage->active_free_bytes > 0) {
			if (pid_usage->active_free_bytes > UINT64_MAX - free_bytes)
				free_bytes = UINT64_MAX;
			else
				free_bytes += pid_usage->active_free_bytes;
		}
		if (free_bytes > total)
			free_bytes = total;
	}

	if (gart_total_out)
		*gart_total_out = total;
	if (gart_free_out)
		*gart_free_out = free_bytes;
}
