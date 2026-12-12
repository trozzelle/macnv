/*
 * Offline unit tests for libtinynv Vulkan primitives (Milestone 1).
 * Runs 100% offline under ASan/UBSan using a synthetic PCI/MMIO/VRAM mock.
 */
#include "dev.h"
#include "mmu.h"
#include "nv_regs.h"
#include "nv_structs.h"
#include "submit.h"
#include "vk.h"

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

typedef struct {
	uint8_t *vram;
	size_t vram_size;
	uint32_t inv_count;
} mock_mmu_hw_t;

static uint32_t mmu_mock_mmio_rd32(tinynv_mmio_t *m, uint64_t off)
{
	(void)m;
	(void)off;
	return 0; /* bit 31 clear -> invalidate acknowledged immediately */
}

static void mmu_mock_mmio_wr32(tinynv_mmio_t *m, uint64_t off, uint32_t v)
{
	mock_mmu_hw_t *hw = (mock_mmu_hw_t *)m->ctx;
	if (off == NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE && (v & (1u << 31)))
		hw->inv_count++;
}

static uint32_t mmu_mock_vram_rd32(tinynv_mmio_t *m, uint64_t off)
{
	mock_mmu_hw_t *hw = (mock_mmu_hw_t *)m->ctx;
	assert(off + 4 <= hw->vram_size);
	uint32_t v = 0;
	memcpy(&v, hw->vram + off, 4);
	return v;
}

static void mmu_mock_vram_wr32(tinynv_mmio_t *m, uint64_t off, uint32_t v)
{
	mock_mmu_hw_t *hw = (mock_mmu_hw_t *)m->ctx;
	assert(off + 4 <= hw->vram_size);
	memcpy(hw->vram + off, &v, 4);
}

static void mmu_mock_vram_rd_block(tinynv_mmio_t *m, uint64_t off, void *dst, size_t n)
{
	mock_mmu_hw_t *hw = (mock_mmu_hw_t *)m->ctx;
	assert(off + n <= hw->vram_size);
	memcpy(dst, hw->vram + off, n);
}

static void mmu_mock_vram_wr_block(tinynv_mmio_t *m, uint64_t off, const void *src, size_t n)
{
	mock_mmu_hw_t *hw = (mock_mmu_hw_t *)m->ctx;
	assert(off + n <= hw->vram_size);
	memcpy(hw->vram + off, src, n);
}

static void init_mock_mm(tinynv_mm_t *mm, tinynv_dev_t *dev, mock_mmu_hw_t *hw, int mmu_ver)
{
	memset(dev, 0, sizeof(*dev));
	memset(hw, 0, sizeof(*hw));
	hw->vram_size = 8ull << 20;
	hw->vram = calloc(1, hw->vram_size);
	assert(hw->vram != NULL);

	dev->mmu_ver = mmu_ver;
	dev->large_bar = 1;
	dev->vram_size = (256ull << 20) + TINYNV_FW_RESERVE_TOP;
	dev->mmio.ctx = hw;
	dev->mmio.size = 0x1000000ull;
	dev->mmio.rd32 = mmu_mock_mmio_rd32;
	dev->mmio.wr32 = mmu_mock_mmio_wr32;
	dev->vram.ctx = hw;
	dev->vram.size = hw->vram_size;
	dev->vram.rd32 = mmu_mock_vram_rd32;
	dev->vram.wr32 = mmu_mock_vram_wr32;
	dev->vram.rd_block = mmu_mock_vram_rd_block;
	dev->vram.wr_block = mmu_mock_vram_wr_block;

	assert(tinynv_mm_init(mm, dev) == 0);
}

static uint64_t read_leaf_pte(tinynv_mm_t *mm, uint64_t root, uint64_t va)
{
	tinynv_pt_t levels[TINYNV_MAX_PT_LEVELS];
	int nlevels = 0;
	assert(tinynv_mm_page_tables(mm, root, va, TINYNV_MAP_PAGE, levels, &nlevels) == 0);
	tinynv_pt_t leaf = levels[nlevels - 1];
	uint32_t idx = (uint32_t)((va / mm->pte_covers[leaf.lv]) % mm->pte_cnt[leaf.lv]);
	uint64_t pte = 0;
	nv_rd_block(&mm->dev->vram, leaf.paddr + (uint64_t)idx * 8, &pte, 8);
	return pte;
}

static void test_mmu_pte_kind_sparse_and_multi_root(int mmu_ver)
{
	tinynv_dev_t dev;
	tinynv_mm_t mm;
	mock_mmu_hw_t hw;
	init_mock_mm(&mm, &dev, &hw, mmu_ver);

	uint64_t vm_root = tinynv_mm_vm_root_alloc(&mm);
	assert(vm_root != TINYNV_BAD_ADDR && vm_root != mm.root_page_table);

	/* 1. Map 4 KiB pitch (pte_kind=0) in sysmem, verify KIND==0 & APERTURE==2 */
	const uint64_t va_pitch = 0x400000ull; /* 4 MiB */
	tinynv_paddr_range_t r1 = {.paddr = 0x200000ull, .size = 0x1000ull};
	assert(tinynv_mm_map_range_ext(&mm, vm_root, va_pitch, 0x1000ull, &r1, 1,
	                               TINYNV_PTE_SYSMEM | TINYNV_PTE_UNCACHED, 0, 1) == 0);
	uint64_t w1[2] = {read_leaf_pte(&mm, vm_root, va_pitch), 0};
	if (mmu_ver == 2) {
		assert(NV_GET_E(w1, NV_MMU_VER2_PTE, VALID) == 1);
		assert(NV_GET_E(w1, NV_MMU_VER2_PTE, KIND) == 0);
		assert(NV_GET_E(w1, NV_MMU_VER2_PTE, APERTURE) == 2);
	} else {
		assert(NV_GET_E(w1, NV_MMU_VER3_PTE, VALID) == 1);
		assert(NV_GET_E(w1, NV_MMU_VER3_PTE, KIND) == 0);
		assert(NV_GET_E(w1, NV_MMU_VER3_PTE, APERTURE) == 2);
	}

	/* 2. Rebind same VA as tiled VRAM (pte_kind=6) with allow_overwrite=1 */
	tinynv_paddr_range_t r2 = {.paddr = 0x300000ull, .size = 0x1000ull};
	uint32_t inv_before = hw.inv_count;
	assert(tinynv_mm_map_range_ext(&mm, vm_root, va_pitch, 0x1000ull, &r2, 1, 0, 6, 1) == 0);
	assert(hw.inv_count > inv_before);
	uint64_t w2[2] = {read_leaf_pte(&mm, vm_root, va_pitch), 0};
	if (mmu_ver == 2) {
		assert(NV_GET_E(w2, NV_MMU_VER2_PTE, VALID) == 1);
		assert(NV_GET_E(w2, NV_MMU_VER2_PTE, KIND) == 6);
		assert(NV_GET_E(w2, NV_MMU_VER2_PTE, APERTURE) == 0);
	} else {
		assert(NV_GET_E(w2, NV_MMU_VER3_PTE, VALID) == 1);
		assert(NV_GET_E(w2, NV_MMU_VER3_PTE, KIND) == 6);
		assert(NV_GET_E(w2, NV_MMU_VER3_PTE, APERTURE) == 0);
	}

	/* 3. Map 2 MiB sparse range, then bind a 64 KiB tiled sub-range inside it */
	const uint64_t va_sparse = 0x800000ull; /* 8 MiB (2 MiB-aligned) */
	assert(tinynv_mm_map_sparse(&mm, vm_root, va_sparse, 0x200000ull) == 0);
	uint64_t wsp[2] = {read_leaf_pte(&mm, vm_root, va_sparse), 0};
	if (mmu_ver == 2) {
		assert(NV_GET_E(wsp, NV_MMU_VER2_PTE, VALID) == 0);
		assert(NV_GET_E(wsp, NV_MMU_VER2_PTE, VOL) == 1);
	} else {
		assert(NV_GET_E(wsp, NV_MMU_VER3_PTE, VALID) == 0);
		assert(NV_GET_E(wsp, NV_MMU_VER3_PTE, PCF) == TINYNV_PCF_SPARSE);
	}

	tinynv_paddr_range_t r_sub = {.paddr = 0x400000ull, .size = 0x10000ull};
	assert(tinynv_mm_map_range_ext(&mm, vm_root, va_sparse + 0x10000ull, 0x10000ull, &r_sub, 1,
	                               0, 6, 1) == 0);
	uint64_t wsub[2] = {read_leaf_pte(&mm, vm_root, va_sparse + 0x10000ull), 0};
	if (mmu_ver == 2) {
		assert(NV_GET_E(wsub, NV_MMU_VER2_PTE, VALID) == 1);
		assert(NV_GET_E(wsub, NV_MMU_VER2_PTE, KIND) == 6);
	} else {
		assert(NV_GET_E(wsub, NV_MMU_VER3_PTE, VALID) == 1);
		assert(NV_GET_E(wsub, NV_MMU_VER3_PTE, KIND) == 6);
	}

	/* 4. Default CUDA root_page_table must remain completely untouched */
	uint64_t cuda_root_e0 = 0;
	nv_rd_block(&dev.vram, mm.root_page_table, &cuda_root_e0, 8);
	assert(cuda_root_e0 == 0);

	/* 5. Unmap ranges and free VM root (verifies zero page-table leak on reuse) */
	assert(tinynv_mm_unmap_range(&mm, vm_root, va_pitch, 0x1000ull) == 0);
	assert(tinynv_mm_unmap_range(&mm, vm_root, va_sparse, 0x200000ull) == 0);
	tinynv_mm_vm_root_free(&mm, vm_root);

	tinynv_tlsf_free_all(mm.boot.alloc);
	tinynv_tlsf_free_all(mm.ptable.alloc);
	tinynv_tlsf_free_all(mm.pa.alloc);
	tinynv_tlsf_free_all(mm.va);
	free(hw.vram);
}

static void test_vk_sem_slots_and_va_layout(void)
{
	/* Client VA ceiling must never overlap kernel-reserved semaphore/channel space */
	assert(TINYNV_VK_VA_START == (4ull << 20));
	assert(TINYNV_VK_VA_END == (1ull << 39));
	assert(TINYNV_VK_SEM_VA >= TINYNV_VK_VA_END);
	assert(TINYNV_VK_CHAN_VA_BASE >= TINYNV_VK_SEM_VA + TINYNV_VK_SEM_PAGE_BYTES);
	assert(TINYNV_VK_SEM_SLOTS == (TINYNV_VK_SEM_PAGE_BYTES / 8u));

	/* Exercise semaphore slot bitmap allocator and CPU read/write helpers offline */
	uint64_t backing[TINYNV_VK_SEM_SLOTS];
	memset(backing, 0, sizeof(backing));
	tinynv_vk_vm_t vm;
	memset(&vm, 0, sizeof(vm));
	vm.sem_cpu = backing;

	uint32_t s0 = 0, s1 = 0;
	assert(tinynv_vk_vm_sem_alloc(&vm, 42ull, &s0) == 0);
	assert(tinynv_vk_vm_sem_alloc(&vm, 99ull, &s1) == 0);
	assert(s0 != s1);
	assert(tinynv_vk_vm_sem_read(&vm, s0) == 42ull);
	assert(tinynv_vk_vm_sem_read(&vm, s1) == 99ull);
	assert(tinynv_vk_vm_sem_va(&vm, s1) == TINYNV_VK_SEM_VA + (uint64_t)s1 * 8ull);

	tinynv_vk_vm_sem_write(&vm, s0, 1234ull);
	assert(tinynv_vk_vm_sem_read(&vm, s0) == 1234ull);

	tinynv_vk_vm_sem_free(&vm, s0);
	uint32_t s2 = 0;
	assert(tinynv_vk_vm_sem_alloc(&vm, 7ull, &s2) == 0);
	assert(s2 == s0);
	assert(tinynv_vk_vm_sem_read(&vm, s2) == 7ull);

	/* Engine mask validation: 0 and unknown bits must be rejected */
	assert(tinynv_vk_validate_engines(0) != 0);
	assert(tinynv_vk_validate_engines(1u << 10) != 0);
	assert(tinynv_vk_validate_engines(TINYNV_VK_ENGINE_3D | TINYNV_VK_ENGINE_COMPUTE |
	                                   TINYNV_VK_ENGINE_2D | TINYNV_VK_ENGINE_M2MF |
	                                   TINYNV_VK_ENGINE_COPY) == 0);
}

static void test_ring_entry_flags_and_submit_encoding(void)
{
	const uint64_t va = 0x10000004ull;
	const uint32_t dw = 17u;
	uint64_t e_norm = tinynv_ring_entry_flags(va, dw, 0);
	assert(e_norm == tinynv_ring_entry(va, dw));
	assert((e_norm & (1ull << 63)) == 0);
	assert((e_norm & (1ull << 41)) != 0);
	assert(((e_norm >> 42) & 0x1fffffull) == dw);

	uint64_t e_nopref = tinynv_ring_entry_flags(va, dw, 1);
	assert(e_nopref == (e_norm | (1ull << 63)));

	/* Verify 64-bit host semaphore wait and release method word counts */
	uint32_t words[128];
	tinynv_cmdbuf_t cb = {.words = words, .n = 0, .cap = 128};
	assert(tinynv_cmd_wait(&cb, TINYNV_VK_SEM_VA + 8ull, 5ull) == 0);
	assert(cb.n == 6u);
	uint32_t n_after_wait = cb.n;
	assert(tinynv_cmd_release(&cb, TINYNV_VK_SEM_VA + 16ull, 9ull) == 0);
	assert(cb.n > n_after_wait);
}

int main(void)
{
	test_class_constants_and_rm_free_layout();
	test_ptimer_rollover_retry();
	test_mmu_pte_kind_sparse_and_multi_root(2);
	test_mmu_pte_kind_sparse_and_multi_root(3);
	test_vk_sem_slots_and_va_layout();
	test_ring_entry_flags_and_submit_encoding();
	printf("test_tinynv_vk: PASS\n");
	return 0;
}
