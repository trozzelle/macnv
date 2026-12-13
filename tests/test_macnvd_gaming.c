/*
 * test_macnvd_gaming.c — Unit tests for --gaming DART slab presets and GTT budget clamping.
 *
 * SPDX-License-Identifier: MIT
 */
#include "macnv/wire.h"
#include "macnvd_gaming.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void test_slab_limits(void)
{
	assert(MACNV_SLAB_MAX_SLABS == 24u);
	assert(MACNV_MAX_WIRE_SLABS == 24u);
	printf("[PASS] slab_limits\n");
}

static void test_default_preset(void)
{
	struct macnv_gaming_slab_opts o;
	memset(&o, 0, sizeof(o));
	macnvd_gaming_resolve_slab_opts(&o);
	assert(o.slabs == 2u);
	assert(o.max_slabs == 8u);
	assert(o.slab_mib == 64u);
	assert(o.max_per_client == 0u);
	printf("[PASS] default_preset\n");
}

static void test_gaming_preset_and_overrides(void)
{
	struct macnv_gaming_slab_opts o;
	memset(&o, 0, sizeof(o));
	o.gaming = true;
	macnvd_gaming_resolve_slab_opts(&o);
	assert(o.slabs == 4u);
	assert(o.max_slabs == 12u);
	assert(o.slab_mib == 128u);
	assert(o.max_per_client == 12u);

	/* Explicit flags override gaming defaults; max_per_client clamps to max_slabs. */
	memset(&o, 0, sizeof(o));
	o.gaming = true;
	o.max_slabs_explicit = true;
	o.max_slabs = 10u;
	o.slab_mib_explicit = true;
	o.slab_mib = 64u;
	macnvd_gaming_resolve_slab_opts(&o);
	assert(o.slabs == 4u);
	assert(o.max_slabs == 10u);
	assert(o.slab_mib == 64u);
	assert(o.max_per_client == 10u);

	/* Slabs > max_slabs raises max_slabs up to slabs, clamped to MACNV_SLAB_MAX_SLABS. */
	memset(&o, 0, sizeof(o));
	o.gaming = true;
	o.slabs_explicit = true;
	o.slabs = 20u;
	o.max_slabs_explicit = true;
	o.max_slabs = 8u;
	o.max_per_client_explicit = true;
	o.max_per_client = 24u;
	macnvd_gaming_resolve_slab_opts(&o);
	assert(o.slabs == 20u);
	assert(o.max_slabs == 20u);
	assert(o.max_per_client == 20u);

	printf("[PASS] gaming_preset_and_overrides\n");
}

static void test_gart_budget_computation(void)
{
	uint64_t total = 99, free_b = 99;
	macnvd_gaming_compute_gart_budget(NULL, 0, MACNV_DART_SAFE_CEILING_BYTES, &total, &free_b);
	assert(total == 0 && free_b == 0);

	/* Twelve 65 MiB allocations each bind a separate 128 MiB slab. */
	struct macnv_slab_pool_stats st = {.slab_count = 12,
	                                   .max_slab_count = 12,
	                                   .max_slabs_per_owner = 12,
	                                   .bound_slab_count = 12,
	                                   .used_bytes = 780ULL << 20};
	macnvd_gaming_compute_gart_budget(&st, 128ULL << 20, MACNV_DART_SAFE_CEILING_BYTES, &total,
	                                  &free_b);
	assert(total == (1536ULL << 20));
	assert(free_b == 0);

	/* Three active slabs and one retained leave room to grow by eight. */
	st.slab_count = 4;
	st.bound_slab_count = 4;
	st.retained_slab_count = 1;
	st.used_bytes = 200ULL << 20;
	macnvd_gaming_compute_gart_budget(&st, 128ULL << 20, MACNV_DART_SAFE_CEILING_BYTES, &total,
	                                  &free_b);
	assert(total == (1536ULL << 20));
	assert(free_b == (1024ULL << 20));

	/* Other clients occupy half the default pool, leaving a full process quota. */
	st = (struct macnv_slab_pool_stats){.slab_count = 4,
	                                    .max_slab_count = 8,
	                                    .max_slabs_per_owner = 4,
	                                    .bound_slab_count = 4,
	                                    .pool_bytes = 256ULL << 20,
	                                    .used_bytes = 256ULL << 20};
	macnvd_gaming_compute_gart_budget(&st, 0, MACNV_DART_SAFE_CEILING_BYTES, &total, &free_b);
	assert(total == (256ULL << 20));
	assert(free_b == (256ULL << 20));

	/* Clamp both figures, but don't subtract bound slabs from the reporting cap. */
	st = (struct macnv_slab_pool_stats){.slab_count = 24,
	                                    .max_slab_count = 24,
	                                    .max_slabs_per_owner = 24,
	                                    .bound_slab_count = 4};
	macnvd_gaming_compute_gart_budget(&st, 128ULL << 20, MACNV_DART_SAFE_CEILING_BYTES, &total,
	                                  &free_b);
	assert(total == (1792ULL << 20) && free_b == total);
	st.bound_slab_count = 16;
	macnvd_gaming_compute_gart_budget(&st, 128ULL << 20, MACNV_DART_SAFE_CEILING_BYTES, &total,
	                                  &free_b);
	assert(total == (1792ULL << 20) && free_b == (1024ULL << 20));

	/* With no configured limits, use the current pool and saturate both products. */
	st = (struct macnv_slab_pool_stats){.slab_count = 3, .bound_slab_count = 1};
	macnvd_gaming_compute_gart_budget(&st, 1ULL << 63, 0, &total, &free_b);
	assert(total == UINT64_MAX && free_b == UINT64_MAX);

	printf("[PASS] gart_budget_computation\n");
}

int main(void)
{
	test_slab_limits();
	test_default_preset();
	test_gaming_preset_and_overrides();
	test_gart_budget_computation();
	printf("test_macnvd_gaming: PASS\n");
	return 0;
}
