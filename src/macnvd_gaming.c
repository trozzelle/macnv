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

void macnvd_gaming_compute_gart_budget(const struct macnv_slab_pool_stats *stats,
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

		if (slab_sz > 0 && cap_slabs > 0) {
			if ((uint64_t)cap_slabs > UINT64_MAX / slab_sz)
				total = UINT64_MAX;
			else
				total = (uint64_t)cap_slabs * slab_sz;
		}
		if (dart_ceiling_bytes > 0 && total > dart_ceiling_bytes)
			total = dart_ceiling_bytes;

		uint64_t retained_bytes = 0;
		if (slab_sz > 0 && stats->retained_slab_count > 0) {
			if ((uint64_t)stats->retained_slab_count > UINT64_MAX / slab_sz)
				retained_bytes = UINT64_MAX;
			else
				retained_bytes = (uint64_t)stats->retained_slab_count * slab_sz;
		}
		uint64_t consumed = stats->used_bytes;
		if (retained_bytes > UINT64_MAX - consumed)
			consumed = UINT64_MAX;
		else
			consumed += retained_bytes;

		free_bytes = (total > consumed) ? (total - consumed) : 0;
	}

	if (gart_total_out)
		*gart_total_out = total;
	if (gart_free_out)
		*gart_free_out = free_bytes;
}
