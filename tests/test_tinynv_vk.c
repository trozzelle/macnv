/*
 * Offline unit tests for libtinynv Vulkan primitives (Milestone 1).
 * Runs 100% offline under ASan/UBSan using a synthetic PCI/MMIO/VRAM mock.
 */
#include "dev.h"
#include "mmu.h"
#include "nv_regs.h"
#include "nv_structs.h"
#include "submit.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
	uint32_t time_hi_seq[4];
	uint32_t time_lo_seq[4];
	unsigned hi_idx;
	unsigned lo_idx;
} mock_timer_state_t;

static uint32_t mock_mmio_rd32(tinynv_mmio_t *m, uint64_t off)
{
	mock_timer_state_t *st = (mock_timer_state_t *)m->ctx;
	if (off == NV_VIRTUAL_FUNCTION_TIME_1) {
		uint32_t idx = st->hi_idx < 4 ? st->hi_idx++ : 3;
		return st->time_hi_seq[idx];
	}
	if (off == NV_VIRTUAL_FUNCTION_TIME_0) {
		uint32_t idx = st->lo_idx < 4 ? st->lo_idx++ : 3;
		return st->time_lo_seq[idx];
	}
	return 0;
}

static void mock_mmio_wr32(tinynv_mmio_t *m, uint64_t off, uint32_t v)
{
	(void)m;
	(void)off;
	(void)v;
}

static void test_class_constants_and_rm_free_layout(void)
{
	assert(TINYNV_CLASS_3D_AMPERE == 0xc797u);
	assert(TINYNV_CLASS_3D_ADA == 0xc997u);
	assert(TINYNV_CLASS_3D_BLACKWELL == 0xce97u);
	assert(TINYNV_CLASS_2D_FERMI == 0x902du);
	assert(TINYNV_CLASS_I2M_KEPLER == 0xa140u);
	assert(TINYNV_MSG_FUNCTION_FREE == 10u);
	assert(sizeof(tinynv_rm_free_t) == 16u);
	assert(NV_VIRTUAL_FUNCTION_TIME_0 == 0xbb0080ull);
	assert(NV_VIRTUAL_FUNCTION_TIME_1 == 0xbb0084ull);

	tinynv_dev_t d;
	memset(&d, 0, sizeof(d));
	d.architecture = 0x17;
	tinynv_dev_select_classes(&d);
	assert(d.class_gpfifo == TINYNV_CLASS_GPFIFO_AMPERE);
	assert(d.class_3d == TINYNV_CLASS_3D_AMPERE);
	assert(d.class_compute == TINYNV_CLASS_COMPUTE_AMPERE);
	assert(d.class_dma_copy == TINYNV_CLASS_DMA_COPY_AMPERE);
	assert(d.class_2d == TINYNV_CLASS_2D_FERMI);
	assert(d.class_i2m == TINYNV_CLASS_I2M_KEPLER);

	d.architecture = 0x19;
	tinynv_dev_select_classes(&d);
	assert(d.class_gpfifo == TINYNV_CLASS_GPFIFO_AMPERE);
	assert(d.class_3d == TINYNV_CLASS_3D_ADA);
	assert(d.class_compute == TINYNV_CLASS_COMPUTE_ADA);
	assert(d.class_dma_copy == TINYNV_CLASS_DMA_COPY_AMPERE);

	d.architecture = 0x1b;
	tinynv_dev_select_classes(&d);
	assert(d.class_gpfifo == TINYNV_CLASS_GPFIFO_BLACKWELL);
	assert(d.class_3d == TINYNV_CLASS_3D_BLACKWELL);
	assert(d.class_compute == TINYNV_CLASS_COMPUTE_BLACKWELL);
	assert(d.class_dma_copy == TINYNV_CLASS_DMA_COPY_BLACKWELL);
}

static void test_ptimer_rollover_retry(void)
{
	mock_timer_state_t st = {
	    .time_hi_seq = {0x10u, 0x11u, 0x11u, 0x11u},
	    .time_lo_seq = {0xffffffe0u, 0x00000020u, 0x00000020u, 0x00000020u},
	    .hi_idx = 0,
	    .lo_idx = 0,
	};
	tinynv_dev_t d;
	memset(&d, 0, sizeof(d));
	d.mmio.ctx = &st;
	d.mmio.size = 0x1000000ull;
	d.mmio.rd32 = mock_mmio_rd32;
	d.mmio.wr32 = mock_mmio_wr32;

	uint64_t ns = tinynv_dev_ptimer_ns(&d);
	assert(ns == ((0x11ull << 32) | 0x00000020ull));
}

int main(void)
{
	test_class_constants_and_rm_free_layout();
	test_ptimer_rollover_retry();
	printf("test_tinynv_vk: PASS\n");
	return 0;
}
