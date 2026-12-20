/*
 * Offline unit tests for libtinynv Vulkan primitives (Milestone 1).
 * Runs 100% offline under ASan/UBSan using a synthetic PCI/MMIO/VRAM mock.
 */
#include "dev.h"
#include "gsp.h"
#include "internal.h"
#include "mmu.h"
#include "nv_regs.h"
#include "nv_structs.h"
#include "submit.h"
#include "tinynv.h"
#include "vk.h"

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* Evaluated in every build, unlike assert: most checks here call the code under test. */
#define CHECK(x)                                                                                   \
	do {                                                                                       \
		if (!(x)) {                                                                        \
			fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x);      \
			abort();                                                                   \
		}                                                                                  \
	} while (0)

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

/* --- A GPU with nothing behind it: video memory is a host buffer, the MMU acknowledges every invalidate unless told to
 * stall, the doorbell is counted, and host DMA is plain host memory with made-up bus addresses. --- */

/* Large enough that a reserved page-table region (managed / 512, rounded up to 1 MiB) is 2 MiB, so video memory starts
 * on a 2 MiB boundary with large_bar 0 as on a real card and 2 MiB chunks can be 2 MiB pages. The buffer is calloc'd,
 * so only the pages a test touches are ever backed. */
#define MOCK_VRAM_BYTES (1ull << 30)

typedef struct {
	uint8_t *vram;
	size_t vram_size;
	uint32_t inv_count;
	int stall; /* invalidates never complete: every waiting call times out after a second */
	uint32_t doorbells, last_token;
	uint32_t dma_allocs, dma_frees;
	uint32_t vram_rd32_count, vram_wr_block_count, vram_rd_block_count;
	uint64_t wr_off[64]; /* where the first 64 block writes since the last reset went */
	uint32_t wr_off_n;
	uint32_t vram_rd32_send_count, vram_rd32_recv_count;
	uint32_t pending_val;
	int pending_read;
	uint8_t op_log[32]; /* 1=wr_block, 2=wr32_vram, 3=rd32_send, 4=rd32_recv, 5=doorbell */
	uint32_t op_log_n;
	/* When set, every write to video memory is followed by a walk of probe_va, as the MMU could make at that moment,
	 * counting the walks that did not find probe_want. */
	tinynv_mm_t *probe_mm;
	uint64_t probe_root, probe_va;
	int probe_want;
	uint32_t probe_n, probe_bad;
} mock_hw_t;

static uint32_t mmu_mock_mmio_rd32(tinynv_mmio_t *m, uint64_t off)
{
	mock_hw_t *hw = (mock_hw_t *)m->ctx;
	if (off == NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE && hw->stall)
		return 1u << 31; /* TRIGGER still set: not acknowledged */
	return 0;
}

static void mmu_mock_mmio_wr32(tinynv_mmio_t *m, uint64_t off, uint32_t v)
{
	mock_hw_t *hw = (mock_hw_t *)m->ctx;
	if (off == NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE && (v & (1u << 31)))
		hw->inv_count++;
	if (off == TINYNV_DOORBELL) {
		hw->doorbells++;
		hw->last_token = v;
		if (hw->op_log_n < sizeof(hw->op_log))
			hw->op_log[hw->op_log_n++] = 5u;
	}
}

static uint32_t mmu_mock_vram_rd32(tinynv_mmio_t *m, uint64_t off)
{
	mock_hw_t *hw = (mock_hw_t *)m->ctx;
	assert(off + 4 <= hw->vram_size);
	hw->vram_rd32_count++;
	uint32_t v = 0;
	memcpy(&v, hw->vram + off, 4);
	return v;
}

static void mmu_mock_vram_wr32(tinynv_mmio_t *m, uint64_t off, uint32_t v)
{
	mock_hw_t *hw = (mock_hw_t *)m->ctx;
	assert(off + 4 <= hw->vram_size);
	memcpy(hw->vram + off, &v, 4);
	if (hw->op_log_n < sizeof(hw->op_log))
		hw->op_log[hw->op_log_n++] = 2u;
}

static int mmu_mock_vram_rd32_send(tinynv_mmio_t *m, uint64_t off)
{
	mock_hw_t *hw = (mock_hw_t *)m->ctx;
	assert(off + 4 <= hw->vram_size);
	hw->vram_rd32_send_count++;
	memcpy(&hw->pending_val, hw->vram + off, 4);
	hw->pending_read = 1;
	if (hw->op_log_n < sizeof(hw->op_log))
		hw->op_log[hw->op_log_n++] = 3u;
	return 0;
}

static uint32_t mmu_mock_vram_rd32_recv(tinynv_mmio_t *m)
{
	mock_hw_t *hw = (mock_hw_t *)m->ctx;
	hw->vram_rd32_recv_count++;
	hw->pending_read = 0;
	if (hw->op_log_n < sizeof(hw->op_log))
		hw->op_log[hw->op_log_n++] = 4u;
	return hw->pending_val;
}

static void mmu_mock_vram_rd_block(tinynv_mmio_t *m, uint64_t off, void *dst, size_t n)
{
	mock_hw_t *hw = (mock_hw_t *)m->ctx;
	assert(off + n <= hw->vram_size);
	hw->vram_rd_block_count++;
	memcpy(dst, hw->vram + off, n);
}

static void mmu_mock_vram_wr_block(tinynv_mmio_t *m, uint64_t off, const void *src, size_t n)
{
	mock_hw_t *hw = (mock_hw_t *)m->ctx;
	assert(off + n <= hw->vram_size);
	hw->vram_wr_block_count++;
	if (hw->wr_off_n < sizeof(hw->wr_off) / sizeof(*hw->wr_off))
		hw->wr_off[hw->wr_off_n++] = off;
	memcpy(hw->vram + off, src, n);
	if (hw->op_log_n < sizeof(hw->op_log))
		hw->op_log[hw->op_log_n++] = 1u;
	if (hw->probe_mm) {
		hw->probe_n++;
		if (tinynv_pt_lookup(hw->probe_mm, hw->probe_root, hw->probe_va, NULL, NULL) !=
		    hw->probe_want)
			hw->probe_bad++;
	}
}

static int mock_dma_alloc(tinynv_pci_t *p, size_t size, tinynv_dma_t *out)
{
	mock_hw_t *hw = (mock_hw_t *)p->ctx;
	size_t sz = (size + 0xfffu) & ~(size_t)0xfffu;
	memset(out, 0, sizeof(*out));
	out->va = calloc(1, sz);
	out->size = sz;
	out->npages = sz / 0x1000u;
	out->pages = calloc(out->npages, sizeof(*out->pages));
	if (!out->va || !out->pages)
		return -1;
	for (size_t i = 0; i < out->npages; i++)
		out->pages[i] =
			0x40000000000ull + (uint64_t)hw->dma_allocs * 0x1000000ull + i * 0x1000u;
	hw->dma_allocs++;
	return 0;
}

static void mock_dma_free(tinynv_pci_t *p, tinynv_dma_t *dma)
{
	mock_hw_t *hw = (mock_hw_t *)p->ctx;
	hw->dma_frees++;
	free(dma->va);
	free(dma->pages);
	memset(dma, 0, sizeof(*dma));
}

typedef struct {
	tinynv_gpu_t *g;
	tinynv_pci_t pci;
	mock_hw_t hw;
} mock_gpu_t;

/* large_bar 0 puts page tables in their own reserved region, as on a card behind Thunderbolt. */
static void mock_gpu_init(mock_gpu_t *m, int mmu_ver, int large_bar)
{
	memset(m, 0, sizeof(*m));
	m->hw.vram_size = MOCK_VRAM_BYTES;
	m->hw.vram = calloc(1, m->hw.vram_size);
	CHECK(m->hw.vram != NULL);
	m->pci.ctx = &m->hw;
	m->pci.dma_alloc = mock_dma_alloc;
	m->pci.dma_free = mock_dma_free;

	m->g = calloc(1, sizeof(*m->g));
	CHECK(m->g != NULL);
	tinynv_dev_t *dev = &m->g->dev;
	dev->pci = &m->pci;
	dev->mmu_ver = mmu_ver;
	dev->large_bar = large_bar;
	dev->vram_size = MOCK_VRAM_BYTES + TINYNV_FW_RESERVE_TOP;
	dev->mmio.ctx = &m->hw;
	dev->mmio.size = 0x1000000ull;
	dev->mmio.rd32 = mmu_mock_mmio_rd32;
	dev->mmio.wr32 = mmu_mock_mmio_wr32;
	dev->vram.ctx = &m->hw;
	dev->vram.size = m->hw.vram_size;
	dev->vram.rd32 = mmu_mock_vram_rd32;
	dev->vram.wr32 = mmu_mock_vram_wr32;
	dev->vram.rd_block = mmu_mock_vram_rd_block;
	dev->vram.wr_block = mmu_mock_vram_wr_block;
	CHECK(tinynv_mm_init(&m->g->mm, dev) == 0);
}

static void mock_gpu_fini(mock_gpu_t *m)
{
	tinynv_tlsf_free_all(m->g->mm.boot.alloc);
	tinynv_tlsf_free_all(m->g->mm.ptable.alloc);
	tinynv_tlsf_free_all(m->g->mm.pa.alloc);
	tinynv_tlsf_free_all(m->g->mm.va);
	free(m->g);
	free(m->hw.vram);
}

/* Page-table memory in use, wherever page tables come from on this configuration. */
static uint64_t pt_bytes_used(const tinynv_mm_t *mm)
{
	return tinynv_tlsf_used(mm->ptable.alloc) + tinynv_tlsf_used(mm->pa.alloc);
}

static int lookup(tinynv_mm_t *mm, uint64_t root, uint64_t va, int *lv, uint64_t w[2])
{
	return tinynv_pt_lookup(mm, root, va, lv, w);
}

static uint64_t pte_addr(tinynv_mm_t *mm, const uint64_t w[2])
{
	return (mm->dev->mmu_ver == 2 ? NV_GET_E(w, NV_MMU_VER2_PTE, ADDRESS_SYS)
	                              : NV_GET_E(w, NV_MMU_VER3_PTE, ADDRESS_SYS))
	       << 12;
}

static uint64_t pte_kind(tinynv_mm_t *mm, const uint64_t w[2])
{
	return mm->dev->mmu_ver == 2 ? NV_GET_E(w, NV_MMU_VER2_PTE, KIND)
	                             : NV_GET_E(w, NV_MMU_VER3_PTE, KIND);
}

static uint64_t pte_aperture(tinynv_mm_t *mm, const uint64_t w[2])
{
	return mm->dev->mmu_ver == 2 ? NV_GET_E(w, NV_MMU_VER2_PTE, APERTURE)
	                             : NV_GET_E(w, NV_MMU_VER3_PTE, APERTURE);
}

static int pte_is_uncached(tinynv_mm_t *mm, const uint64_t w[2])
{
	if (mm->dev->mmu_ver == 2)
		return NV_GET_E(w, NV_MMU_VER2_PTE, VOL) != 0;
	return NV_GET_E(w, NV_MMU_VER3_PTE, PCF) == TINYNV_PCF_RW_UNCACHED;
}

/* A page at `va` backed by physical `pa`, at the given level. */
static void expect_page(tinynv_mm_t *mm, uint64_t root, uint64_t va, uint64_t pa, int want_lv)
{
	int lv = -1;
	uint64_t w[2];
	int kind = lookup(mm, root, va, &lv, w);
	if (kind != TINYNV_PT_PAGE || pte_addr(mm, w) != pa || (want_lv >= 0 && lv != want_lv))
		fprintf(stderr,
		        "v%d va %#llx: kind %d at level %d -> %#llx, want a page at level %d -> "
		        "%#llx\n",
		        mm->dev->mmu_ver, (unsigned long long)va, kind, lv,
		        (unsigned long long)pte_addr(mm, w), want_lv, (unsigned long long)pa);
	CHECK(kind == TINYNV_PT_PAGE);
	CHECK(pte_addr(mm, w) == pa);
	if (want_lv >= 0)
		CHECK(lv == want_lv);
}

static void expect_kind(tinynv_mm_t *mm, uint64_t root, uint64_t va, int kind, int want_lv)
{
	int lv = -1;
	CHECK(lookup(mm, root, va, &lv, NULL) == kind);
	if (want_lv >= 0)
		CHECK(lv == want_lv);
}

static int leaf_lv(const tinynv_mm_t *mm)
{
	return mm->levels - 1;
}

static int dual_lv(const tinynv_mm_t *mm)
{
	return mm->levels - 2;
}

static void map4k(tinynv_mm_t *mm, uint64_t root, uint64_t va, uint64_t pa, tinynv_pt_budget_t *b)
{
	tinynv_paddr_range_t r = {.paddr = pa, .size = 0x1000ull};
	CHECK(tinynv_mm_map_range_ext(mm, root, va, 0x1000ull, &r, 1, 0, TINYNV_PTE_KIND_GENERIC, 1,
	                              b) == 0);
}

/* page kinds, sysmem vs vram, sparse, multi-root isolation and zero page-table leakage. */
static void test_mmu_pte_kind_sparse_and_multi_root(int mmu_ver, int large_bar)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, large_bar);
	tinynv_mm_t *mm = &m.g->mm;

	uint8_t cuda_root_before[4096], cuda_root_after[4096];
	nv_rd_block(&mm->dev->vram, mm->root_page_table, cuda_root_before,
	            sizeof(cuda_root_before));
	const uint64_t used_before = pt_bytes_used(mm);

	uint64_t vm_root = tinynv_mm_vm_root_alloc(mm);
	CHECK(vm_root != TINYNV_BAD_ADDR && vm_root != mm->root_page_table);
	tinynv_pt_budget_t budget = {.limit = 64};

	/* 1. Map 4 KiB pitch (pte_kind=0) in sysmem, verify KIND==0 & APERTURE==2 */
	const uint64_t va_pitch = 0x400000ull; /* 4 MiB */
	tinynv_paddr_range_t r1 = {.paddr = 0x200000ull, .size = 0x1000ull};
	CHECK(tinynv_mm_map_range_ext(mm, vm_root, va_pitch, 0x1000ull, &r1, 1,
	                              TINYNV_PTE_SYSMEM | TINYNV_PTE_UNCACHED,
	                              TINYNV_PTE_KIND_PITCH, 1, &budget) == 0);
	uint64_t w1[2];
	CHECK(lookup(mm, vm_root, va_pitch, NULL, w1) == TINYNV_PT_PAGE);
	CHECK(pte_kind(mm, w1) == 0 && pte_aperture(mm, w1) == 2 &&
	      pte_addr(mm, w1) == 0x200000ull);

	/* 2. Rebind same VA as generic VRAM (pte_kind=6) with allow_overwrite=1 */
	tinynv_paddr_range_t r2 = {.paddr = 0x300000ull, .size = 0x1000ull};
	uint32_t inv_before = m.hw.inv_count;
	CHECK(tinynv_mm_map_range_ext(mm, vm_root, va_pitch, 0x1000ull, &r2, 1, 0,
	                              TINYNV_PTE_KIND_GENERIC, 1, &budget) == 0);
	CHECK(m.hw.inv_count > inv_before);
	uint64_t w2[2];
	CHECK(lookup(mm, vm_root, va_pitch, NULL, w2) == TINYNV_PT_PAGE);
	CHECK(pte_kind(mm, w2) == 6 && pte_aperture(mm, w2) == 0 &&
	      pte_addr(mm, w2) == 0x300000ull);

	/* Turing through Ada have five uncompressed depth/stencil kinds. */
	for (uint8_t kind = 1; kind <= 5; kind++) {
		int rc = tinynv_mm_map_range_ext(mm, vm_root, va_pitch, 0x1000ull, &r2, 1, 0, kind,
		                                 1, &budget);
		CHECK(rc == (mmu_ver == 2 ? 0 : TINYNV_MM_EINVAL));
		CHECK(lookup(mm, vm_root, va_pitch, NULL, w2) == TINYNV_PT_PAGE);
		CHECK(pte_kind(mm, w2) == (mmu_ver == 2 ? kind : 6));
	}
	const uint8_t bad_kinds[] = {0x07, 0x0b, 0x10, 0x16, 0xdb, 0xff};
	for (size_t i = 0; i < sizeof(bad_kinds); i++)
		CHECK(tinynv_mm_map_range_ext(mm, vm_root, va_pitch, 0x1000ull, &r2, 1, 0,
		                              bad_kinds[i], 1, &budget) == TINYNV_MM_EINVAL);
	CHECK(lookup(mm, vm_root, va_pitch, NULL, w2) == TINYNV_PT_PAGE);
	CHECK(pte_kind(mm, w2) == (mmu_ver == 2 ? 5 : 6));

	/* 3. Map 2 MiB sparse range: one dual-level entry, not 512 leaves */
	const uint64_t va_sparse = 0x800000ull; /* 8 MiB (2 MiB-aligned) */
	CHECK(tinynv_mm_map_sparse(mm, vm_root, va_sparse, 0x200000ull, &budget) == 0);
	uint64_t wsp[2];
	int lv = -1;
	CHECK(lookup(mm, vm_root, va_sparse, &lv, wsp) == TINYNV_PT_SPARSE);
	CHECK(lv == dual_lv(mm));
	if (mmu_ver == 2) {
		CHECK(NV_GET_E(wsp, NV_MMU_VER2_DUAL_PDE, IS_PTE) == 0);
		CHECK(NV_GET_E(wsp, NV_MMU_VER2_DUAL_PDE, APERTURE_BIG) == 0);
		CHECK(NV_GET_E(wsp, NV_MMU_VER2_DUAL_PDE, APERTURE_SMALL) == 0);
		CHECK(NV_GET_E(wsp, NV_MMU_VER2_DUAL_PDE, VOL_BIG) == 1);
		CHECK(NV_GET_E(wsp, NV_MMU_VER2_DUAL_PDE, VOL_SMALL) == 1);
	} else {
		CHECK(NV_GET_E(wsp, NV_MMU_VER3_DUAL_PDE, IS_PTE) == 0);
		CHECK(NV_GET_E(wsp, NV_MMU_VER3_DUAL_PDE, APERTURE_BIG) == 0);
		CHECK(NV_GET_E(wsp, NV_MMU_VER3_DUAL_PDE, APERTURE_SMALL) == 0);
		CHECK(NV_GET_E(wsp, NV_MMU_VER3_DUAL_PDE, PCF_BIG) == TINYNV_PDE_PCF_SPARSE);
		CHECK(NV_GET_E(wsp, NV_MMU_VER3_DUAL_PDE, PCF_SMALL) == TINYNV_PDE_PCF_SPARSE);
	}

	/* 4. Bind 64 KiB inside it: the sparse entry becomes a table of sparse leaves around the binding */
	tinynv_paddr_range_t r_sub = {.paddr = 0x400000ull, .size = 0x10000ull};
	CHECK(tinynv_mm_map_range_ext(mm, vm_root, va_sparse + 0x10000ull, 0x10000ull, &r_sub, 1, 0,
	                              TINYNV_PTE_KIND_GENERIC, 1, &budget) == 0);
	expect_page(mm, vm_root, va_sparse + 0x10000ull, 0x400000ull, leaf_lv(mm));
	expect_page(mm, vm_root, va_sparse + 0x1f000ull, 0x40f000ull, leaf_lv(mm));
	uint64_t wl[2];
	CHECK(lookup(mm, vm_root, va_sparse, &lv, wl) == TINYNV_PT_SPARSE && lv == leaf_lv(mm));
	if (mmu_ver == 2)
		CHECK(NV_GET_E(wl, NV_MMU_VER2_PTE, VALID) == 0 &&
		      NV_GET_E(wl, NV_MMU_VER2_PTE, VOL) == 1);
	else
		CHECK(NV_GET_E(wl, NV_MMU_VER3_PTE, VALID) == 0 &&
		      NV_GET_E(wl, NV_MMU_VER3_PTE, PCF) == TINYNV_PCF_SPARSE);
	expect_kind(mm, vm_root, va_sparse + 0x20000ull, TINYNV_PT_SPARSE, leaf_lv(mm));
	expect_kind(mm, vm_root, va_sparse + 0x1ff000ull, TINYNV_PT_SPARSE, leaf_lv(mm));

	/* 5. Unmap everything and free the VM root: every page table goes back, and the CUDA root
	 * page was never written. */
	CHECK(tinynv_mm_unmap_range(mm, vm_root, va_pitch, 0x1000ull, &budget) == 0);
	CHECK(tinynv_mm_unmap_range(mm, vm_root, va_sparse, 0x200000ull, &budget) == 0);
	expect_kind(mm, vm_root, va_sparse + 0x10000ull, TINYNV_PT_EMPTY, -1);
	CHECK(tinynv_mm_unmap_all(mm, vm_root, &budget) == 0);
	CHECK(budget.tables == 0);
	tinynv_mm_vm_root_free(mm, vm_root);
	CHECK(pt_bytes_used(mm) == used_before);
	nv_rd_block(&mm->dev->vram, mm->root_page_table, cuda_root_after, sizeof(cuda_root_after));
	CHECK(memcmp(cuda_root_before, cuda_root_after, sizeof(cuda_root_before)) == 0);

	mock_gpu_fini(&m);
}

/* an unmap starting in an empty 2 MiB entry must still reach a live table beside it, and must
 * not orphan the tables it empties. */
static void test_unmap_exact_stale_and_orphan(int mmu_ver)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 0);
	tinynv_mm_t *mm = &m.g->mm;
	const uint64_t used_before = pt_bytes_used(mm);
	uint64_t root = tinynv_mm_vm_root_alloc(mm);
	tinynv_pt_budget_t b = {.limit = 64};

	map4k(mm, root, 6ull << 20, 0x500000ull, &b);
	map4k(mm, root, 8ull << 20, 0x501000ull, &b);
	map4k(mm, root, 10ull << 20, 0x502000ull, &b); /* outside the unmap: must survive */
	const uint64_t tables_mapped = b.tables;

	CHECK(tinynv_mm_unmap_range(mm, root, 5ull << 20, 4ull << 20, &b) == 0);
	expect_kind(mm, root, 6ull << 20, TINYNV_PT_EMPTY, -1);
	expect_kind(mm, root, 8ull << 20, TINYNV_PT_EMPTY, -1);
	expect_page(mm, root, 10ull << 20, 0x502000ull, leaf_lv(mm));
	/* [6 MiB, 8 MiB) was covered whole, so its leaf table is gone; the one at 8 MiB was only
	 * partly covered and stays. */
	CHECK(b.tables == tables_mapped - 1);

	CHECK(tinynv_mm_unmap_all(mm, root, &b) == 0);
	CHECK(b.tables == 0);
	tinynv_mm_vm_root_free(mm, root);
	CHECK(pt_bytes_used(mm) == used_before);
	mock_gpu_fini(&m);
}

/* unmapping part of a 2 MiB page keeps the rest of it, with its kind and aperture. */
static void test_unmap_partial_huge(int mmu_ver)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 1);
	tinynv_mm_t *mm = &m.g->mm;
	uint64_t root = tinynv_mm_vm_root_alloc(mm);
	tinynv_pt_budget_t b = {.limit = 64};

	const uint64_t va = 8ull << 20, pa = 4ull << 20;
	tinynv_paddr_range_t r = {.paddr = pa, .size = 2ull << 20};
	CHECK(tinynv_mm_map_range_ext(mm, root, va, 2ull << 20, &r, 1, 0, TINYNV_PTE_KIND_GENERIC,
	                              1, &b) == 0);
	expect_page(mm, root, va, pa, dual_lv(mm));

	CHECK(tinynv_mm_unmap_range(mm, root, va, 0x10000ull, &b) == 0);
	expect_kind(mm, root, va, TINYNV_PT_EMPTY, leaf_lv(mm));
	expect_kind(mm, root, va + 0xf000ull, TINYNV_PT_EMPTY, leaf_lv(mm));
	expect_page(mm, root, va + 0x10000ull, pa + 0x10000ull, leaf_lv(mm));
	expect_page(mm, root, va + 0x1ff000ull, pa + 0x1ff000ull, leaf_lv(mm));
	uint64_t w[2];
	CHECK(lookup(mm, root, va + 0x80000ull, NULL, w) == TINYNV_PT_PAGE);
	CHECK(pte_kind(mm, w) == TINYNV_PTE_KIND_GENERIC && pte_aperture(mm, w) == 0);

	CHECK(tinynv_mm_unmap_all(mm, root, &b) == 0);
	tinynv_mm_vm_root_free(mm, root);
	mock_gpu_fini(&m);
}

/* rebinding and sparse-binding inside a 2 MiB page split it instead of failing. */
static void test_rebind_and_sparse_inside_huge(int mmu_ver)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 1);
	tinynv_mm_t *mm = &m.g->mm;
	uint64_t root = tinynv_mm_vm_root_alloc(mm);
	tinynv_pt_budget_t b = {.limit = 64};

	const uint64_t va = 16ull << 20, pa = 6ull << 20;
	tinynv_paddr_range_t r = {.paddr = pa, .size = 2ull << 20};
	CHECK(tinynv_mm_map_range_ext(mm, root, va, 2ull << 20, &r, 1, 0, TINYNV_PTE_KIND_GENERIC,
	                              1, &b) == 0);

	tinynv_paddr_range_t rb = {.paddr = 10ull << 20, .size = 0x10000ull};
	CHECK(tinynv_mm_map_range_ext(mm, root, va + 0x20000ull, 0x10000ull, &rb, 1, 0,
	                              TINYNV_PTE_KIND_PITCH, 1, &b) == 0);
	expect_page(mm, root, va + 0x20000ull, 10ull << 20, leaf_lv(mm));
	expect_page(mm, root, va + 0x2f000ull, (10ull << 20) + 0xf000ull, leaf_lv(mm));
	expect_page(mm, root, va + 0x1f000ull, pa + 0x1f000ull, leaf_lv(mm));
	expect_page(mm, root, va + 0x30000ull, pa + 0x30000ull, leaf_lv(mm));

	CHECK(tinynv_mm_map_sparse(mm, root, va + 0x80000ull, 0x10000ull, &b) == 0);
	expect_kind(mm, root, va + 0x80000ull, TINYNV_PT_SPARSE, leaf_lv(mm));
	expect_kind(mm, root, va + 0x8f000ull, TINYNV_PT_SPARSE, leaf_lv(mm));
	expect_page(mm, root, va + 0x90000ull, pa + 0x90000ull, leaf_lv(mm));
	expect_page(mm, root, va + 0x7f000ull, pa + 0x7f000ull, leaf_lv(mm));

	/* Mapping the whole 2 MiB again collapses it back to one page and retires the leaf table. */
	uint64_t tables = b.tables;
	CHECK(tinynv_mm_map_range_ext(mm, root, va, 2ull << 20, &r, 1, 0, TINYNV_PTE_KIND_GENERIC,
	                              1, &b) == 0);
	expect_page(mm, root, va + 0x80000ull, pa,
	            dual_lv(mm)); /* one 2 MiB entry, naming its base */
	CHECK(b.tables == tables - 1);

	CHECK(tinynv_mm_unmap_all(mm, root, &b) == 0);
	tinynv_mm_vm_root_free(mm, root);
	mock_gpu_fini(&m);
}

/* sparse is written at the highest aligned level, so a gigabyte costs O(1) tables, and the
 * per-tree budget is enforced. */
static void test_sparse_high_level_and_budget(int mmu_ver)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 0);
	tinynv_mm_t *mm = &m.g->mm;
	const uint64_t used_before = pt_bytes_used(mm);
	uint64_t root = tinynv_mm_vm_root_alloc(mm);
	tinynv_pt_budget_t b = {.limit = 64};

	CHECK(tinynv_mm_map_sparse(mm, root, 1ull << 30, 1ull << 30, &b) == 0);
	CHECK(b.tables <= 3); /* was 514 with 4 KiB leaves */
	uint64_t w[2];
	int lv = -1;
	CHECK(lookup(mm, root, (1ull << 30) + 0x12345000ull, &lv, w) == TINYNV_PT_SPARSE);
	CHECK(lv == mm->levels - 3);
	if (mmu_ver == 2)
		CHECK(NV_GET_E(w, NV_MMU_VER2_PDE, IS_PTE) == 0 &&
		      NV_GET_E(w, NV_MMU_VER2_PDE, APERTURE) == 0 &&
		      NV_GET_E(w, NV_MMU_VER2_PDE, VOL) == 1);
	else
		CHECK(NV_GET_E(w, NV_MMU_VER3_PDE, IS_PTE) == 0 &&
		      NV_GET_E(w, NV_MMU_VER3_PDE, APERTURE) == 0 &&
		      NV_GET_E(w, NV_MMU_VER3_PDE, PCF) == TINYNV_PDE_PCF_SPARSE);

	/* The whole client range, with ragged 4 KiB ends, still costs a handful of tables. */
	CHECK(tinynv_mm_map_sparse(mm, root, TINYNV_VK_VA_START + 0x1000ull,
	                           TINYNV_VK_VA_END - TINYNV_VK_VA_START - 0x2000ull, &b) == 0);
	CHECK(b.tables <= 12);
	expect_kind(mm, root, TINYNV_VK_VA_START, TINYNV_PT_EMPTY, leaf_lv(mm));
	expect_kind(mm, root, TINYNV_VK_VA_START + 0x1000ull, TINYNV_PT_SPARSE, leaf_lv(mm));
	expect_kind(mm, root, 300ull << 30, TINYNV_PT_SPARSE, -1);
	expect_kind(mm, root, TINYNV_VK_VA_END - 0x1000ull, TINYNV_PT_EMPTY, leaf_lv(mm));

	/* Budget: a tree at its limit cannot grow another table. */
	b.limit = b.tables;
	CHECK(tinynv_mm_map_sparse(mm, root, (600ull << 30) + 0x1000ull, 0x1000ull, &b) ==
	      TINYNV_MM_ENOMEM);
	b.limit = 64;

	CHECK(tinynv_mm_unmap_all(mm, root, &b) == 0);
	CHECK(b.tables == 0);
	tinynv_mm_vm_root_free(mm, root);
	CHECK(pt_bytes_used(mm) == used_before);
	mock_gpu_fini(&m);
}

/* A VM the way tinynv_vk_vm_create leaves one, without the GSP-RM objects (rm_root 0): its semaphore page is its own
 * (sem_cpu NULL) or the caller's. */
static tinynv_vk_vm_t *fake_vm_with(mock_gpu_t *m, void *sem_cpu, const uint64_t *sem_iova)
{
	tinynv_vk_vm_t *vm = calloc(1, sizeof(*vm));
	CHECK(vm != NULL);
	vm->gpu = m->g;
	vm->pt_budget.limit = TINYNV_VK_PT_BUDGET_TABLES;
	tinynv_vk_vm_init_policy(vm);
	vm->root_page_table = tinynv_mm_vm_root_alloc(&m->g->mm);
	CHECK(vm->root_page_table != TINYNV_BAD_ADDR);
	CHECK(tinynv_vk_vm_map_sem_pages(vm, sem_cpu, sem_iova,
	                                 sem_cpu ? TINYNV_VK_SEM_PAGE_BYTES / 0x1000u : 0) ==
	      TINYNV_OK);
	return vm;
}

static tinynv_vk_vm_t *fake_vm(mock_gpu_t *m)
{
	return fake_vm_with(m, NULL, NULL);
}

/* A channel the way tinynv_vk_chan_create leaves one, without the GSP-RM objects. */
static tinynv_vk_chan_t *fake_chan(mock_gpu_t *m, tinynv_vk_vm_t *vm, uint32_t slot)
{
	tinynv_mm_t *mm = &m->g->mm;
	tinynv_vk_chan_t *ch = calloc(1, sizeof(*ch));
	CHECK(ch != NULL);
	ch->vm = vm;
	ch->slot = slot;
	ch->entries = TINYNV_VK_RING_ENTRIES;
	ch->notifier_paddr = tinynv_mm_palloc(mm, 0x1000ull, 0x1000ull, 1, TINYNV_REGION_PTABLE);
	CHECK(ch->notifier_paddr != TINYNV_BAD_ADDR);
	ch->ramfc_paddr = ch->mthdbuf_paddr = TINYNV_BAD_ADDR;
	ch->grctx_paddr[0] = ch->grctx_paddr[1] = ch->grctx_paddr[2] = TINYNV_BAD_ADDR;
	ch->fence_slot = slot;
	ch->work_done_slot = slot + TINYNV_VK_MAX_CHANS;
	ch->token = 0x40001234u;
	vm->chan_slots |= 1ull << slot;
	vm->chans[slot] = ch;

	const uint64_t slot_va = TINYNV_VK_CHAN_VA_BASE + (uint64_t)slot * TINYNV_VK_CHAN_VA_STRIDE;
	ch->fifo_paddr = tinynv_mm_palloc(mm, 0x4000ull, 0x1000ull, 1, TINYNV_REGION_PTABLE);
	CHECK(ch->fifo_paddr != TINYNV_BAD_ADDR);
	ch->fifo_va = slot_va;
	tinynv_paddr_range_t fr = {.paddr = ch->fifo_paddr, .size = 0x4000ull};
	CHECK(tinynv_mm_map_range_ext(mm, vm->root_page_table, ch->fifo_va, 0x4000ull, &fr, 1, 0, 0,
	                              1, &vm->pt_budget) == 0);
	ch->gpput_paddr = ch->fifo_paddr + TINYNV_VK_RING_ENTRIES * 8ull + TINYNV_GPFIFO_GPPUT_OFF;
	ch->gpget_paddr = ch->fifo_paddr + TINYNV_VK_RING_ENTRIES * 8ull + TINYNV_GPFIFO_GPGET_OFF;

	CHECK(m->pci.dma_alloc(&m->pci, TINYNV_VK_SCRATCH_BYTES, &ch->scratch_dma) == 0);
	ch->scratch_va = slot_va + 0x10000ull;
	tinynv_paddr_range_t *r = calloc(ch->scratch_dma.npages, sizeof(*r));
	CHECK(r != NULL);
	for (size_t i = 0; i < ch->scratch_dma.npages; i++)
		r[i] = (tinynv_paddr_range_t){.paddr = ch->scratch_dma.pages[i], .size = 0x1000ull};
	CHECK(tinynv_mm_map_range_ext(mm, vm->root_page_table, ch->scratch_va, ch->scratch_dma.size,
	                              r, (int)ch->scratch_dma.npages,
	                              TINYNV_PTE_SYSMEM | TINYNV_PTE_UNCACHED, 0, 1,
	                              &vm->pt_budget) == 0);
	free(r);
	return ch;
}

/* a VM refuses to close under an open channel, and a BO refuses to be freed while mapped -
 * across overwrite, split and partial unmap. */
static void test_lifetimes(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);

	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 3);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_ERR_INVALID);
	CHECK(vm->chan_slots == (1ull << 3)); /* still alive */
	ch->busy = 1;
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_ERR_INVALID);
	ch->busy = 0;
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(vm->chan_slots == 0);

	tinynv_vk_bo_t *bo = NULL, *bo2 = NULL;
	CHECK(tinynv_vk_bo_alloc(m.g, 0x20000ull, 0, &bo) == TINYNV_OK);
	CHECK(tinynv_vk_bo_alloc(m.g, 0x20000ull, 0, &bo2) == TINYNV_OK);
	const uint64_t va = 16ull << 20;
	CHECK(tinynv_vk_vm_map_bo_internal(vm, va, 0x20000ull, bo, 0, 6) == TINYNV_OK);
	CHECK(bo->map_count == 1);
	CHECK(tinynv_vk_bo_free(bo) == TINYNV_ERR_INVALID);

	/* sparse in the middle splits the binding: two ranges still map the BO */
	CHECK(tinynv_vk_vm_map_sparse_internal(vm, va + 0x8000ull, 0x8000ull) == TINYNV_OK);
	CHECK(bo->map_count == 2 && vm->nbinds == 2);
	/* unmapping one piece leaves the other */
	CHECK(tinynv_vk_vm_unmap_internal(vm, va, 0x8000ull) == TINYNV_OK);
	CHECK(bo->map_count == 1);
	CHECK(tinynv_vk_bo_free(bo) == TINYNV_ERR_INVALID);
	/* overwriting the last piece with another BO releases it */
	CHECK(tinynv_vk_vm_map_bo_internal(vm, va + 0x10000ull, 0x10000ull, bo2, 0, 0) ==
	      TINYNV_OK);
	CHECK(bo->map_count == 0 && bo2->map_count == 1);
	CHECK(tinynv_vk_bo_free(bo) == TINYNV_OK);

	/* closing the VM drops what it still maps */
	CHECK(tinynv_vk_bo_free(bo2) == TINYNV_ERR_INVALID);
	uint32_t frees = m.hw.dma_frees;
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	CHECK(m.hw.dma_frees == frees + 2); /* the semaphore page and the fence page */
	CHECK(bo2->map_count == 0);
	CHECK(tinynv_vk_bo_free(bo2) == TINYNV_OK);
	CHECK(!m.g->mm.wedged);
	mock_gpu_fini(&m);
}

/* when the MMU does not acknowledge, teardown leaks what the GPU may still reach and wedges
 * the device instead of handing it back. */
static void test_teardown_wedges_on_unmap_failure(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 3, 1);
	tinynv_mm_t *mm = &m.g->mm;
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);
	tinynv_dma_t scratch = ch->scratch_dma, sem = vm->sem_dma, fence = vm->fence_dma;
	const uint64_t fifo = ch->fifo_paddr;
	const uint32_t frees = m.hw.dma_frees;

	m.hw.stall = 1;
	const uint64_t used = pt_bytes_used(mm);
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(mm->wedged == 1);
	CHECK(mm->leaked_n >= 2 && mm->leaked_bytes >= TINYNV_VK_SCRATCH_BYTES + 0x4000ull);
	CHECK(m.hw.dma_frees == frees);               /* the scratch buffer was not freed */
	CHECK(pt_bytes_used(mm) == used - 0x1000ull); /* only the unmapped notifier was freed */
	CHECK(tinynv_tlsf_block_size(mm->ptable.alloc, fifo) ||
	      tinynv_tlsf_block_size(mm->pa.alloc, fifo));

	const uint64_t leaked_n = mm->leaked_n;
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_ERR_DRIVER);
	CHECK(mm->leaked_n > leaked_n);
	CHECK(m.hw.dma_frees == frees); /* nor the semaphore page, nor the fence page */
	CHECK(tinynv_mm_palloc(mm, 0x1000ull, 0x1000ull, 0, TINYNV_REGION_VRAM) == TINYNV_BAD_ADDR);

	m.hw.stall = 0;
	mock_dma_free(&m.pci, &scratch);
	mock_dma_free(&m.pci, &sem);
	mock_dma_free(&m.pci, &fence);
	mock_gpu_fini(&m);
}

/* the channels' fences are on a page of their own, so every slot of the semaphore page is a client slot, and
 * unallocated slots are refused everywhere a client names one. */
static void test_sem_slot_isolation(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 5);
	CHECK(ch->fence_slot == 5u);
	CHECK(TINYNV_VK_SEM_SLOTS == 2048u);

	uint32_t s = 0, n = 0;
	while (tinynv_vk_vm_sem_alloc(vm, 7, &s) == TINYNV_OK) {
		CHECK(s < TINYNV_VK_SEM_SLOTS);
		n++;
	}
	CHECK(n == TINYNV_VK_SEM_SLOTS);
	CHECK(tinynv_vk_vm_sem_alloc(vm, 0, &s) == TINYNV_ERR_OOM);
	CHECK(tinynv_vk_vm_fence_read(vm, ch->fence_slot) == 0); /* no client slot is a fence */
	CHECK(tinynv_vk_vm_sem_free(vm, 17) == TINYNV_OK);
	CHECK(tinynv_vk_vm_sem_free(vm, 17) == TINYNV_ERR_INVALID); /* twice */

	uint64_t v = 0;
	const uint32_t bad[] = {17u, TINYNV_VK_SEM_SLOTS, TINYNV_VK_SEM_SLOTS + 5u, 0xffffffffu};
	for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); i++) {
		CHECK(tinynv_vk_sem_read(vm, bad[i], &v) == TINYNV_ERR_INVALID);
		CHECK(tinynv_vk_sem_write(vm, bad[i], 99) == TINYNV_ERR_INVALID);
		CHECK(tinynv_vk_sem_destroy(vm, bad[i]) == TINYNV_ERR_INVALID);
		tinynv_vk_sem_op_t op = {.sem_slot = bad[i], .value = 1};
		CHECK(tinynv_vk_submit(ch, &op, 1, NULL, 0, NULL, 0) == TINYNV_ERR_INVALID);
		CHECK(tinynv_vk_submit(ch, NULL, 0, NULL, 0, &op, 1) == TINYNV_ERR_INVALID);
	}
	CHECK(tinynv_vk_vm_fence_read(vm, ch->fence_slot) == 0); /* untouched */
	CHECK(m.hw.doorbells == 0);
	CHECK(tinynv_vk_sem_write(vm, 2047, 1234) ==
	      TINYNV_OK); /* the last slot is a client's too */
	CHECK(tinynv_vk_sem_read(vm, 2047, &v) == TINYNV_OK && v == 1234);
	CHECK(tinynv_vk_vm_fence_read(vm, ch->fence_slot) == 0);

	/* a submit's fence release goes to the fence page, never to the semaphore page */
	const tinynv_vk_push_t push = {.va = 0x10000000ull, .size_bytes = 4, .flags = 0};
	CHECK(tinynv_vk_submit(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
	const uint32_t *sw = (const uint32_t *)ch->scratch_dma.va;
	CHECK(sw[1] == (uint32_t)tinynv_vk_vm_fence_va(5) &&
	      sw[2] == (uint32_t)(tinynv_vk_vm_fence_va(5) >> 32));
	CHECK(tinynv_vk_vm_fence_va(5) == TINYNV_VK_FENCE_VA + 40u);
	tinynv_vk_vm_fence_write(vm, ch->fence_slot, ch->fence_seq);

	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);
}

/* A semaphore page the caller owns: mapped where its own would be, cleared, every slot handed out, never freed by the
 * VM - and reported as still reachable (TINYNV_ERR_DRIVER) when the VM's tear-down is not confirmed. */
static void test_external_sem_page(int mmu_ver)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 1);
	tinynv_mm_t *mm = &m.g->mm;
	enum { NP = TINYNV_VK_SEM_PAGE_BYTES / 0x1000u };
	uint64_t *page = aligned_alloc(0x4000u, TINYNV_VK_SEM_PAGE_BYTES);
	CHECK(page != NULL);
	memset(page, 0xa5, TINYNV_VK_SEM_PAGE_BYTES);
	const uint64_t iova[NP] = {0x7000000ull, 0x7003000ull, 0x7001000ull, 0x7009000ull};

	/* the shape of the page is checked before anything is asked of GSP-RM */
	tinynv_vk_vm_t *bad = NULL;
	const uint64_t odd[NP] = {0x7000000ull, 0x7000800ull, 0x7001000ull, 0x7002000ull};
	CHECK(tinynv_vk_vm_create(m.g, page, iova, NP - 1, &bad, NULL) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_vm_create(m.g, page, odd, NP, &bad, NULL) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_vm_create(m.g, (uint8_t *)page + 4, iova, NP, &bad, NULL) ==
	      TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_vm_create(m.g, page, NULL, NP, &bad, NULL) == TINYNV_ERR_INVALID);
	CHECK(bad == NULL);

	const uint32_t allocs = m.hw.dma_allocs, frees = m.hw.dma_frees;
	tinynv_vk_vm_t *vm = fake_vm_with(&m, page, iova);
	CHECK(m.hw.dma_allocs == allocs + 1); /* only the fence page */
	CHECK(vm->sem_external && vm->sem_cpu == page && !vm->sem_dma.va);
	for (uint32_t i = 0; i < TINYNV_VK_SEM_SLOTS; i++)
		CHECK(page[i] == 0);
	for (uint32_t i = 0; i < NP; i++)
		expect_page(mm, vm->root_page_table, TINYNV_VK_SEM_VA + i * 0x1000ull, iova[i],
		            leaf_lv(mm));
	expect_page(mm, vm->root_page_table, TINYNV_VK_FENCE_VA, vm->fence_dma.pages[0],
	            leaf_lv(mm));
	CHECK(vm->fence_dma.npages * 0x1000ull <= TINYNV_VK_FENCE_VA_BYTES);

	uint32_t s = 0, n = 0;
	while (tinynv_vk_vm_sem_alloc(vm, 3, &s) == TINYNV_OK)
		n++;
	CHECK(n == TINYNV_VK_SEM_SLOTS && page[TINYNV_VK_SEM_SLOTS - 1u] == 3);
	CHECK(tinynv_vk_sem_write(vm, 9, 77) == TINYNV_OK && page[9] == 77);
	void *cpu = NULL;
	size_t bytes = 0;
	uint32_t slots = 0;
	CHECK(tinynv_vk_vm_sem_info(vm, &cpu, &bytes, &slots) == TINYNV_OK);
	CHECK(cpu == page && bytes == TINYNV_VK_SEM_PAGE_BYTES && slots == TINYNV_VK_SEM_SLOTS);

	/* tear-down frees the fence page and leaves the caller's page alone */
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	CHECK(m.hw.dma_frees == frees + 1);
	CHECK(page[9] == 77);
	CHECK(!mm->wedged);

	/* a tear-down the MMU does not confirm: the page may still be reached, and the caller is told */
	vm = fake_vm_with(&m, page, iova);
	tinynv_dma_t fence = vm->fence_dma;
	const uint64_t leaked = mm->leaked_bytes;
	m.hw.stall = 1;
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_ERR_DRIVER);
	m.hw.stall = 0;
	CHECK(mm->wedged == 1);
	CHECK(mm->leaked_bytes >= leaked + TINYNV_VK_SEM_PAGE_BYTES + fence.size);
	CHECK(m.hw.dma_frees == frees + 1); /* the fence page is kept too */
	mock_dma_free(&m.pci, &fence);
	free(page);
	mock_gpu_fini(&m);
}

/* argument errors are TINYNV_ERR_INVALID, exhaustion TINYNV_ERR_OOM. */
static void test_error_codes(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 3, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_bo_t *bo = NULL;
	CHECK(tinynv_vk_bo_alloc(m.g, 0x10000ull, 3, &bo) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_bo_alloc(m.g, 0x10000ull, 0, &bo) == TINYNV_OK);
	const uint64_t va = 32ull << 20;

	CHECK(tinynv_vk_vm_map_bo(vm, va + 1, 0x1000ull, bo, 0, 0) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_vm_map_bo(vm, 0x1000ull, 0x1000ull, bo, 0, 0) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_vm_map_bo(vm, va, 0x20000ull, bo, 0, 0) == TINYNV_ERR_INVALID);
	const uint8_t bad_kinds[] = {0x07, 0x08, 0x0d, 0x10, 0x16, 0xff};
	for (size_t i = 0; i < sizeof(bad_kinds); i++)
		CHECK(tinynv_vk_vm_map_bo(vm, va, 0x1000ull, bo, 0, bad_kinds[i]) ==
		      TINYNV_ERR_INVALID);
	uint64_t page = 0x1001ull;
	CHECK(tinynv_vk_vm_map_sysmem(vm, va, 0x1000ull, &page, 1, 0) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_vm_map_sparse(vm, TINYNV_VK_VA_END, 0x1000ull) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_vm_unmap(vm, TINYNV_VK_SEM_VA, 0x1000ull) == TINYNV_ERR_INVALID);
	tinynv_vk_chan_handle_t ch = NULL;
	CHECK(tinynv_vk_chan_open(vm, 0, &ch) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_chan_open(vm, 1u << 9, &ch) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_vram_alloc(NULL, 0x1000ull, 0, NULL) == TINYNV_ERR_INVALID);

	/* nothing changed the semaphore page's mapping */
	expect_kind(&m.g->mm, vm->root_page_table, TINYNV_VK_SEM_VA, TINYNV_PT_PAGE, -1);

	/* a VM at its page-table budget gets OOM, and nothing is recorded as mapped */
	vm->pt_budget.limit = vm->pt_budget.tables;
	CHECK(tinynv_vk_vm_map_bo(vm, 200ull << 30, 0x1000ull, bo, 0, 0) == TINYNV_ERR_OOM);
	CHECK(bo->map_count == 0);
	vm->pt_budget.limit = TINYNV_VK_PT_BUDGET_TABLES;

	/* promotion entry counts are bounded before anything is sent */
	uint16_t ids[1] = {0};
	uint64_t z[1] = {0};
	CHECK(tinynv_gsp_promote_grctx(m.g, 1, 2, 3, ids, z, z, z, 0, 0) != 0);
	CHECK(tinynv_gsp_promote_grctx(m.g, 1, 2, 3, ids, z, z, z, TINYNV_MAX_PROMOTE_ENTRIES + 1,
	                               0) != 0);

	CHECK(tinynv_vk_vm_close(vm) == TINYNV_OK);
	CHECK(tinynv_vk_vram_free(bo) == TINYNV_OK);
	mock_gpu_fini(&m);
}

/* client waits are strict unsigned 64-bit >=, not circular. */
static void test_strict_geq_encoding(void)
{
	uint32_t words[16];
	tinynv_cmdbuf_t cb = {.words = words, .n = 0, .cap = 16};
	CHECK(tinynv_cmd_wait_strict(&cb, 0x123456789000ull, 0xfedcba9876543210ull) == 0);
	CHECK(cb.n == 6u);
	CHECK(words[1] == 0x56789000u && words[2] == 0x1234u);
	CHECK(words[3] == 0x76543210u && words[4] == 0xfedcba98u);
	uint64_t flags[2] = {words[5], 0};
	CHECK(NV_GET_E(flags, NVC56F_SEM_EXECUTE, OPERATION) ==
	      NVC56F_SEM_EXECUTE_OPERATION_ACQ_STRICT_GEQ);
	CHECK(NVC56F_SEM_EXECUTE_OPERATION_ACQ_STRICT_GEQ == 2);
	CHECK(NV_GET_E(flags, NVC56F_SEM_EXECUTE, PAYLOAD_SIZE) ==
	      NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT);
	cb.n = 0;
	CHECK(tinynv_cmd_wait(&cb, 0x1000ull, 1) == 0);
	flags[0] = words[5];
	CHECK(NV_GET_E(flags, NVC56F_SEM_EXECUTE, OPERATION) ==
	      NVC56F_SEM_EXECUTE_OPERATION_ACQ_CIRC_GEQ);
}

/* What a finished GPU leaves behind: every fence released, every entry consumed. */
static void gpu_retire(mock_gpu_t *m, tinynv_vk_chan_t *ch, int advance_get)
{
	tinynv_vk_vm_fence_write(ch->vm, ch->fence_slot, ch->fence_seq);
	if (advance_get)
		nv_wr32(&m->g->dev.vram, ch->gpget_paddr, (uint32_t)(ch->put % ch->entries));
}

/* GPFIFO ring and scratch wrap: entries land at put % entries, the scratch buffer starts over only
 * after everything retired, and a ring whose read pointer lags is drained by the fence. */
static void test_gpfifo_ring_and_scratch_wrap(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 1);
	uint32_t sa = 0, sb = 0, sc = 0;
	CHECK(tinynv_vk_vm_sem_alloc(vm, 0, &sa) == TINYNV_OK);
	CHECK(tinynv_vk_vm_sem_alloc(vm, 0, &sb) == TINYNV_OK);
	CHECK(tinynv_vk_vm_sem_alloc(vm, 0, &sc) == TINYNV_OK);

	tinynv_vk_sem_op_t wait = {.sem_slot = sa, .value = 1};
	tinynv_vk_sem_op_t sig[2] = {{.sem_slot = sb, .value = 2}, {.sem_slot = sc, .value = 3}};
	tinynv_vk_push_t push[3] = {
		{.va = 0x10000000ull, .size_bytes = 64, .flags = 0},
		{.va = 0x10001000ull, .size_bytes = 128, .flags = TINYNV_VK_PUSH_NO_PREFETCH},
		{.va = 0x10002000ull, .size_bytes = 4, .flags = 0},
	};
	const uint32_t per_submit = 1 + 3 + 1, dw = 6 + 6 + 3 * 8;
	int wrapped = 0;
	for (uint32_t i = 0; i < 1500; i++) {
		const int lagging =
			i >= 1000; /* the read pointer stops moving; the fence still retires */
		uint32_t pos = ch->scratch_pos;
		uint64_t put = ch->put;
		CHECK(tinynv_vk_chan_submit_internal(ch, &wait, 1, push, 3, sig, 2, 0, NULL,
		                                     NULL) == TINYNV_OK);
		CHECK(ch->put == put + per_submit);
		if (ch->scratch_pos != pos + dw) {
			CHECK(ch->scratch_pos == dw); /* started over */
			wrapped++;
		}
		for (uint32_t k = 0; k < 3; k++) {
			uint64_t e = 0;
			nv_rd_block(&m.g->dev.vram,
			            ch->fifo_paddr + ((put + 1 + k) % ch->entries) * 8, &e, 8);
			CHECK(e ==
			      tinynv_ring_entry_flags(push[k].va, push[k].size_bytes / 4, k == 1));
		}
		CHECK(nv_rd32(&m.g->dev.vram, ch->gpput_paddr) == ch->put % ch->entries);
		gpu_retire(&m, ch, !lagging);
	}
	CHECK(ch->put > 4u * ch->entries);
	CHECK(wrapped >= 2);
	CHECK(m.hw.doorbells == 1500 && m.hw.last_token == ch->token);
	CHECK(ch->fence_seq == 1500);

	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);
}

static void test_vk_sem_slots_and_va_layout(void)
{
	/* Client VA ceiling must never overlap kernel-reserved semaphore/channel space */
	assert(TINYNV_VK_VA_START == (4ull << 20));
	assert(TINYNV_VK_VA_END == (1ull << 39));
	assert(TINYNV_VK_SEM_VA >= TINYNV_VK_VA_END);
	assert(TINYNV_VK_FENCE_VA == TINYNV_VK_SEM_VA + TINYNV_VK_SEM_PAGE_BYTES);
	assert(TINYNV_VK_CHAN_VA_BASE >= TINYNV_VK_FENCE_VA + TINYNV_VK_FENCE_VA_BYTES);
	assert(TINYNV_VK_GLOBAL_CTX_VA >=
	       TINYNV_VK_CHAN_VA_BASE + TINYNV_VK_MAX_CHANS * TINYNV_VK_CHAN_VA_STRIDE);
	assert(TINYNV_VK_GLOBAL_CTX_VA % (2ull << 20) == 0);
	assert(TINYNV_VK_SEM_SLOTS == (TINYNV_VK_SEM_PAGE_BYTES / 8u));

	/* Exercise semaphore slot bitmap allocator and CPU read/write helpers offline */
	uint64_t backing[TINYNV_VK_SEM_SLOTS];
	memset(backing, 0, sizeof(backing));
	tinynv_vk_vm_t vm;
	memset(&vm, 0, sizeof(vm));
	vm.sem_cpu = backing;

	uint32_t s0 = 0, s1 = 0;
	CHECK(tinynv_vk_vm_sem_alloc(&vm, 42ull, &s0) == 0);
	CHECK(tinynv_vk_vm_sem_alloc(&vm, 99ull, &s1) == 0);
	assert(s0 != s1);
	assert(tinynv_vk_vm_sem_read(&vm, s0) == 42ull);
	assert(tinynv_vk_vm_sem_read(&vm, s1) == 99ull);
	assert(tinynv_vk_vm_sem_va(&vm, s1) == TINYNV_VK_SEM_VA + (uint64_t)s1 * 8ull);

	tinynv_vk_vm_sem_write(&vm, s0, 1234ull);
	assert(tinynv_vk_vm_sem_read(&vm, s0) == 1234ull);

	CHECK(tinynv_vk_vm_sem_free(&vm, s0) == 0);
	uint32_t s2 = 0;
	CHECK(tinynv_vk_vm_sem_alloc(&vm, 7ull, &s2) == 0);
	assert(s2 == s0);
	assert(tinynv_vk_vm_sem_read(&vm, s2) == 7ull);

	/* Engine mask validation: 0 and unknown bits must be rejected */
	assert(tinynv_vk_validate_engines(0) == TINYNV_ERR_INVALID);
	assert(tinynv_vk_validate_engines(1u << 10) == TINYNV_ERR_INVALID);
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
	CHECK(tinynv_cmd_wait(&cb, TINYNV_VK_SEM_VA + 8ull, 5ull) == 0);
	assert(cb.n == 6u);
	uint32_t n_after_wait = cb.n;
	CHECK(tinynv_cmd_release(&cb, TINYNV_VK_SEM_VA + 16ull, 9ull) == 0);
	assert(cb.n == n_after_wait + 8u);
}

/* The scratch mapping a new BO is cleared through, as small and 2 MiB BOs alternate at one address of the driver's own
 * tree, which keeps its tables when a range is unmapped: a 2 MiB mapping descends into the table a small one left
 * instead of writing a page over it, so no cycle costs a page table. */
static void test_driver_tree_small_and_huge_cycles(int mmu_ver)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 0);
	tinynv_mm_t *mm = &m.g->mm;
	const uint64_t two_mib = 2ull << 20;
	CHECK(mm->pa.base % two_mib == 0);

	tinynv_vk_bo_t *small = NULL, *big = NULL;
	CHECK(tinynv_vk_bo_alloc(m.g, 0x1000ull, 0, &small) == TINYNV_OK);
	CHECK(tinynv_vk_bo_alloc(m.g, two_mib, 0, &big) == TINYNV_OK);
	CHECK(big->nranges == 1 && big->ranges[0].paddr % two_mib == 0);

	uint64_t va0 = 0, used = 0;
	for (int i = 0; i < 64; i++) {
		tinynv_vk_bo_t *bo = (i & 1) ? big : small;
		const uint64_t va = tinynv_mm_alloc_va(mm, bo->size, two_mib);
		CHECK(va != TINYNV_BAD_ADDR);
		if (!i)
			va0 = va;
		CHECK(va == va0); /* the same address every time, as a new BO's clear gets it */
		CHECK(tinynv_mm_map_range(mm, mm->root_page_table, va, bo->size, bo->ranges,
		                          bo->nranges, 0) == 0);
		expect_page(mm, mm->root_page_table, va + bo->size - 0x1000ull,
		            bo->ranges[0].paddr + bo->size - 0x1000ull, leaf_lv(mm));
		CHECK(tinynv_mm_unmap_range(mm, mm->root_page_table, va, bo->size, NULL) == 0);
		tinynv_va_ledger_free(va, bo->size);
		tinynv_tlsf_release(mm->va, va);
		if (!i)
			used = pt_bytes_used(mm);
		CHECK(pt_bytes_used(mm) == used);
	}
	CHECK(tinynv_vk_bo_free(small) == TINYNV_OK);
	CHECK(tinynv_vk_bo_free(big) == TINYNV_OK);
	mock_gpu_fini(&m);
}

static void probe(mock_gpu_t *m, uint64_t root, uint64_t va, int want)
{
	m->hw.probe_mm = &m->g->mm;
	m->hw.probe_root = root;
	m->hw.probe_va = va;
	m->hw.probe_want = want;
	m->hw.probe_n = m->hw.probe_bad = 0;
}

/* Turning a 2 MiB page or sparse entry into a table never lets the rest of it read as empty, not even between the two
 * halves of the dual entry; and the second generation's sparse table entries carry NO_ATS, as its table pointers do. */
static void test_dual_demote_is_hitless(int mmu_ver)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 0);
	tinynv_mm_t *mm = &m.g->mm;
	uint64_t root = tinynv_mm_vm_root_alloc(mm);
	tinynv_pt_budget_t b = {.limit = 64};
	const uint64_t two_mib = 2ull << 20, one_mib = 1ull << 20;

	/* a 2 MiB page losing its first 64 KiB */
	const uint64_t va = 8ull << 20, pa = 6ull << 20;
	tinynv_paddr_range_t r = {.paddr = pa, .size = two_mib};
	CHECK(tinynv_mm_map_range_ext(mm, root, va, two_mib, &r, 1, 0, TINYNV_PTE_KIND_GENERIC, 1,
	                              &b) == 0);
	expect_page(mm, root, va, pa, dual_lv(mm));
	probe(&m, root, va + one_mib, TINYNV_PT_PAGE);
	CHECK(tinynv_mm_unmap_range(mm, root, va, 0x10000ull, &b) == 0);
	m.hw.probe_mm = NULL;
	CHECK(m.hw.probe_n >= 3 && m.hw.probe_bad == 0);
	expect_kind(mm, root, va, TINYNV_PT_EMPTY, leaf_lv(mm));
	expect_page(mm, root, va + one_mib, pa + one_mib, leaf_lv(mm));

	/* a 2 MiB sparse entry gaining a 64 KiB binding */
	const uint64_t sva = 16ull << 20;
	CHECK(tinynv_mm_map_sparse(mm, root, sva, two_mib, &b) == 0);
	uint64_t w[2];
	int lv = -1;
	CHECK(lookup(mm, root, sva, &lv, w) == TINYNV_PT_SPARSE && lv == dual_lv(mm));
	if (mmu_ver == 2)
		CHECK(NV_GET_E(w, NV_MMU_VER2_DUAL_PDE, NO_ATS) == 1);
	probe(&m, root, sva + one_mib, TINYNV_PT_SPARSE);
	tinynv_paddr_range_t rb = {.paddr = 10ull << 20, .size = 0x10000ull};
	CHECK(tinynv_mm_map_range_ext(mm, root, sva, 0x10000ull, &rb, 1, 0, TINYNV_PTE_KIND_GENERIC,
	                              1, &b) == 0);
	m.hw.probe_mm = NULL;
	CHECK(m.hw.probe_n >= 3 && m.hw.probe_bad == 0);
	expect_page(mm, root, sva, 10ull << 20, leaf_lv(mm));
	expect_kind(mm, root, sva + one_mib, TINYNV_PT_SPARSE, leaf_lv(mm));

	/* a sparse entry a level up */
	CHECK(tinynv_mm_map_sparse(mm, root, 1ull << 30, 1ull << 30, &b) == 0);
	CHECK(lookup(mm, root, 1ull << 30, &lv, w) == TINYNV_PT_SPARSE && lv == mm->levels - 3);
	if (mmu_ver == 2)
		CHECK(NV_GET_E(w, NV_MMU_VER2_PDE, NO_ATS) == 1);

	CHECK(tinynv_mm_unmap_all(mm, root, &b) == 0);
	CHECK(b.tables == 0);
	tinynv_mm_vm_root_free(mm, root);
	mock_gpu_fini(&m);
}

/* An invalidate the MMU never acknowledges wedges the device even when no table was retired, and a BO a failed map was
 * writing in is leaked when taking the range back out cannot be confirmed either: counted, never released, and its
 * handle consumed once no range maps it. */
static void test_unacknowledged_change_wedges_and_pins(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_mm_t *mm = &m.g->mm;

	/* a change to leaves only: nothing retired, nothing leaked, and still wedged */
	uint64_t root = tinynv_mm_vm_root_alloc(mm);
	tinynv_pt_budget_t b = {.limit = 64};
	map4k(mm, root, 8ull << 20, 0x500000ull, &b);
	const uint64_t leaked = mm->leaked_bytes;
	m.hw.stall = 1;
	CHECK(tinynv_mm_unmap_range(mm, root, 8ull << 20, 0x1000ull, &b) != 0);
	m.hw.stall = 0;
	CHECK(mm->wedged == 1 && mm->leaked_bytes == leaked);
	CHECK(tinynv_mm_unmap_all(mm, root, &b) == 0);
	tinynv_mm_vm_root_free(mm, root);
	mm->wedged = 0;

	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_bo_t *bo = NULL;
	CHECK(tinynv_vk_bo_alloc(m.g, 0x10000ull, 0, &bo) == TINYNV_OK);
	const uint64_t paddr = bo->ranges[0].paddr;
	CHECK(tinynv_vk_vm_map_bo(vm, 32ull << 20, 0x10000ull, bo, 0, 6) == TINYNV_OK);
	const uint64_t leaked_bytes = mm->leaked_bytes, leaked_n = mm->leaked_n;
	m.hw.stall = 1;
	CHECK(tinynv_vk_vm_map_bo(vm, 16ull << 20, 0x10000ull, bo, 0, 6) == TINYNV_ERR_DRIVER);
	m.hw.stall = 0;
	CHECK(mm->wedged == 1);
	CHECK(bo->map_count == 1 && vm->nbinds == 1); /* only the range that did map it */
	CHECK(mm->leaked_bytes == leaked_bytes + 0x10000ull && mm->leaked_n == leaked_n + 1);
	CHECK(tinynv_vk_vram_free(bo) == TINYNV_ERR_INVALID); /* still mapped: unmap it first */
	CHECK(tinynv_vk_vm_close(vm) == TINYNV_OK);
	CHECK(bo->map_count == 0);
	/* leaked: the handle goes, the memory stays where the failed map may have left it reachable */
	CHECK(tinynv_vk_vram_free(bo) == TINYNV_ERR_DRIVER);
	CHECK(tinynv_tlsf_block_size(mm->pa.alloc, paddr) != 0);
	CHECK(mm->leaked_bytes == leaked_bytes + 0x10000ull && mm->leaked_n == leaked_n + 1);
	mock_gpu_fini(&m);
}

typedef struct {
	tinynv_vk_chan_t *ch;
	int timeout_ms;
	int rc;
} chan_call_t;

static void *sync_thread(void *p)
{
	chan_call_t *c = (chan_call_t *)p;
	c->rc = tinynv_vk_chan_sync(c->ch, c->timeout_ms);
	return NULL;
}

static void *close_thread(void *p)
{
	chan_call_t *c = (chan_call_t *)p;
	c->rc = tinynv_vk_chan_close(c->ch);
	return NULL;
}

static void sleep_us(long us)
{
	struct timespec ts = {.tv_sec = 0, .tv_nsec = us * 1000};
	nanosleep(&ts, NULL);
}

/* Closing a channel is refused while another thread waits on it, and once a close has begun the channel takes no new
 * submit, sync or close while that close drains with the lock let go. */
static void test_chan_close_latch(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 4);
	const tinynv_vk_push_t push = {.va = 0x10000000ull, .size_bytes = 4, .flags = 0};
	pthread_t t;

	/* already closing: everything is refused, and the refusal does not consume the channel */
	ch->closing = 1;
	CHECK(tinynv_vk_chan_close(ch) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_chan_sync(ch, 10) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_submit(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_ERR_INVALID);
	CHECK(m.hw.doorbells == 0 && ch->fence_seq == 0 && vm->chan_slots == (1ull << 4));
	ch->closing = 0;

	/* a thread waiting inside sync: close is refused rather than joining the wait, and latches nothing */
	CHECK(tinynv_vk_submit(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
	chan_call_t waiter = {.ch = ch, .timeout_ms = 10000, .rc = -1};
	CHECK(pthread_create(&t, NULL, sync_thread, &waiter) == 0);
	while (!__atomic_load_n(&ch->busy, __ATOMIC_ACQUIRE))
		sleep_us(100);
	CHECK(tinynv_vk_chan_close(ch) == TINYNV_ERR_INVALID);
	CHECK(!__atomic_load_n(&ch->closing, __ATOMIC_ACQUIRE));
	CHECK(vm->chan_slots == (1ull << 4));
	gpu_retire(&m, ch, 1);
	CHECK(pthread_join(t, NULL) == 0);
	CHECK(waiter.rc == TINYNV_OK);

	/* a close draining with the lock let go: submit, sync and close arriving meanwhile are refused */
	CHECK(tinynv_vk_submit(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
	const uint32_t doorbells = m.hw.doorbells, fence_slot = ch->fence_slot;
	const uint64_t seq = ch->fence_seq;
	chan_call_t closer = {.ch = ch, .timeout_ms = 0, .rc = -1};
	CHECK(pthread_create(&t, NULL, close_thread, &closer) == 0);
	while (!__atomic_load_n(&ch->closing, __ATOMIC_ACQUIRE))
		sleep_us(100);
	CHECK(tinynv_vk_chan_sync(ch, 10) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_submit(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_chan_close(ch) == TINYNV_ERR_INVALID);
	CHECK(m.hw.doorbells == doorbells && ch->fence_seq == seq);
	tinynv_vk_vm_fence_write(vm, fence_slot,
	                         seq); /* the work retires: the drain ends, the channel goes */
	CHECK(pthread_join(t, NULL) == 0);
	CHECK(closer.rc == TINYNV_OK && vm->chan_slots == 0);

	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);
}

/* A GSP-RM that refuses every call: the status queue's pointers are outside a ring of no slots, and a reply is owed, so
 * each call fails while draining before anything is sent. */
static void gsp_refuse_all(tinynv_gpu_t *g, int on)
{
	static uint32_t queue[16];
	queue[0] = 1; /* read pointer 1; the write pointer, at 16, stays 0 */
	g->gsp.queues.view.ptr = on ? queue : NULL;
	g->gsp.rpc_desync = on;
}

/* A channel GSP-RM would not free may still be scheduled: its scratch buffer, context buffers and ring stay mapped and
 * allocated, are counted as leaked, and its slot moves to the VM's leaked slots for good - so the VM is never
 * released: closing it gives it up, counting its page tables, semaphore page and fence page as leaked. */
static void test_chan_destroy_keeps_unfreed_channel(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 3, 1);
	tinynv_mm_t *mm = &m.g->mm;
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 2);
	ch->grctx_size[0] = 0x10000ull;
	ch->grctx_paddr[0] =
		tinynv_mm_palloc(mm, ch->grctx_size[0], 0x1000ull, 1, TINYNV_REGION_VRAM);
	CHECK(ch->grctx_paddr[0] != TINYNV_BAD_ADDR);
	ch->grctx_va[0] = ch->fifo_va + (2ull << 20);
	tinynv_paddr_range_t gr = {.paddr = ch->grctx_paddr[0], .size = ch->grctx_size[0]};
	CHECK(tinynv_mm_map_range_ext(mm, vm->root_page_table, ch->grctx_va[0], ch->grctx_size[0],
	                              &gr, 1, 0, 0, 1, &vm->pt_budget) == 0);
	ch->rm_channel = 0xcafe0001u;

	tinynv_dma_t scratch = ch->scratch_dma;
	const uint64_t fifo = ch->fifo_paddr, fifo_va = ch->fifo_va, scratch_va = ch->scratch_va;
	const uint64_t grctx = ch->grctx_paddr[0], grctx_va = ch->grctx_va[0];
	const uint64_t leaked = mm->leaked_bytes;
	const uint32_t frees = m.hw.dma_frees;

	gsp_refuse_all(m.g, 1);
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_ERR_DRIVER);
	gsp_refuse_all(m.g, 0);
	CHECK(vm->chan_slots == 0 && vm->leaked_chan_slots == (1ull << 2));
	CHECK(m.hw.dma_frees == frees);
	CHECK(mm->leaked_bytes >= leaked + scratch.size + 0x10000ull + 0x4000ull);
	expect_page(mm, vm->root_page_table, scratch_va, scratch.pages[0], leaf_lv(mm));
	expect_page(mm, vm->root_page_table, grctx_va, grctx, -1);
	expect_page(mm, vm->root_page_table, fifo_va, fifo, -1);
	CHECK(tinynv_tlsf_block_size(mm->pa.alloc, grctx) != 0);
	CHECK(tinynv_tlsf_block_size(mm->ptable.alloc, fifo) ||
	      tinynv_tlsf_block_size(mm->pa.alloc, fifo));

	/* the VM goes, its memory does not: nothing is freed, all of it is counted, and the caller is told to keep the
	 * semaphore page (TINYNV_ERR_DRIVER) */
	tinynv_dma_t sem = vm->sem_dma, fence = vm->fence_dma;
	const uint64_t tables = vm->pt_budget.tables;
	const uint64_t leaked_vm = mm->leaked_bytes, leaked_n = mm->leaked_n;
	CHECK(tables > 0);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_ERR_DRIVER);
	CHECK(mm->leaked_n == leaked_n + 1);
	CHECK(mm->leaked_bytes ==
	      leaked_vm + 0x1000ull * (1 + tables) + TINYNV_VK_SEM_PAGE_BYTES + fence.size);
	CHECK(m.hw.dma_frees == frees); /* neither page went back */
	CHECK(!mm->wedged);

	/* the test's own cleanup */
	mock_dma_free(&m.pci, &scratch);
	mock_dma_free(&m.pci, &sem);
	mock_dma_free(&m.pci, &fence);
	mock_gpu_fini(&m);
}

/* The failed invalidate already charged one leaf table. Abandoning the rest of this VM
 * under a leaked channel must account for that table exactly once. */
static void test_leaked_vm_after_failed_invalidate(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_mm_t *mm = &m.g->mm;
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_dma_t sem = vm->sem_dma, fence = vm->fence_dma;
	vm->leaked_chan_slots = 1;
	map4k(mm, vm->root_page_table, 8ull << 20, 0x500000ull, &vm->pt_budget);
	const uint64_t before = mm->leaked_bytes;
	const uint64_t tables = 0x1000ull * (1 + vm->pt_budget.tables);
	m.hw.stall = 1;
	CHECK(tinynv_mm_unmap_range(mm, vm->root_page_table, 8ull << 20, 2ull << 20,
	                            &vm->pt_budget) != 0);
	CHECK(mm->wedged && mm->leaked_bytes == before + 0x1000ull);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_ERR_DRIVER);
	CHECK(mm->leaked_bytes == before + tables + TINYNV_VK_SEM_PAGE_BYTES + fence.size);
	mock_dma_free(&m.pci, &sem);
	mock_dma_free(&m.pci, &fence);
	mock_gpu_fini(&m);
}

typedef struct {
	tinynv_vk_vm_t *vm;
	uint32_t slot;
	int stop;
	uint64_t reads, bad;
} sem_race_t;

static void *sem_reader(void *p)
{
	sem_race_t *r = (sem_race_t *)p;
	while (!__atomic_load_n(&r->stop, __ATOMIC_ACQUIRE)) {
		uint64_t v = 0;
		if (tinynv_vk_sem_read(r->vm, r->slot, &v) == TINYNV_OK) {
			r->reads++;
			if (v != 0xa)
				r->bad++;
		}
	}
	return NULL;
}

/* A read is answered from a slot that is allocated when it is read, not only when it was checked: whatever a slot
 * holds while it is free never reaches a reader. Several readers, so that one is nearly always between its check and
 * its read when the slot is freed. */
static void test_sem_read_under_lock(void)
{
	enum { READERS = 4 };
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	uint32_t s = 0;
	CHECK(tinynv_vk_sem_create(vm, 0xa, &s) == TINYNV_OK);
	sem_race_t r[READERS];
	pthread_t t[READERS];
	for (int k = 0; k < READERS; k++) {
		r[k] = (sem_race_t){.vm = vm, .slot = s};
		CHECK(pthread_create(&t[k], NULL, sem_reader, &r[k]) == 0);
	}
	for (int i = 0; i < 200000; i++) {
		uint32_t again = 0;
		CHECK(tinynv_vk_sem_destroy(vm, s) == TINYNV_OK);
		tinynv_vk_vm_sem_write(vm, s, 0xdead); /* a free slot may hold anything */
		CHECK(tinynv_vk_sem_create(vm, 0xa, &again) == TINYNV_OK && again == s);
	}
	uint64_t reads = 0, bad = 0;
	for (int k = 0; k < READERS; k++) {
		__atomic_store_n(&r[k].stop, 1, __ATOMIC_RELEASE);
		CHECK(pthread_join(t[k], NULL) == 0);
		reads += r[k].reads;
		bad += r[k].bad;
	}
	CHECK(reads > 0 && bad == 0);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);
}

static double now_s(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

typedef struct {
	tinynv_vk_vm_t *vm;
	uint32_t slot;
	int stop;
	uint64_t reads;
	double worst; /* the longest one read waited, in seconds */
} lock_probe_t;

static void *lock_prober(void *p)
{
	lock_probe_t *r = (lock_probe_t *)p;
	while (!__atomic_load_n(&r->stop, __ATOMIC_ACQUIRE)) {
		uint64_t v = 0;
		const double t0 = now_s();
		CHECK(tinynv_vk_sem_read(r->vm, r->slot, &v) == TINYNV_OK && v == 7);
		const double dt = now_s() - t0;
		if (dt > r->worst)
			r->worst = dt;
		r->reads++;
		sleep_us(1000);
	}
	return NULL;
}

/* A channel whose work never retires and which GSP-RM will not free: its close drains once, for 2 s, with the lock let
 * go between polls, and gives up - another thread's calls are never held up behind it for longer than a poll. */
static void test_hung_chan_close_keeps_lock_free(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 5);
	ch->rm_channel = 0xcafe0005u;
	tinynv_dma_t scratch = ch->scratch_dma;
	uint32_t s = 0;
	CHECK(tinynv_vk_sem_create(vm, 7, &s) == TINYNV_OK);
	const tinynv_vk_push_t push = {.va = 0x10000000ull, .size_bytes = 4, .flags = 0};
	CHECK(tinynv_vk_submit(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK); /* never retires */

	lock_probe_t r = {.vm = vm, .slot = s};
	pthread_t t;
	CHECK(pthread_create(&t, NULL, lock_prober, &r) == 0);
	gsp_refuse_all(m.g, 1);
	const double t0 = now_s();
	CHECK(tinynv_vk_chan_close(ch) == TINYNV_ERR_DRIVER);
	const double took = now_s() - t0;
	gsp_refuse_all(m.g, 0);
	__atomic_store_n(&r.stop, 1, __ATOMIC_RELEASE);
	CHECK(pthread_join(t, NULL) == 0);
	if (r.worst >= 0.5 || took >= 3.5)
		fprintf(stderr, "hung close took %.2f s; a read waited up to %.2f s\n", took,
		        r.worst);
	CHECK(r.reads > 100 && r.worst < 0.5);
	CHECK(took >= 1.9 && took < 3.5);            /* one drain, not two */
	CHECK(vm->leaked_chan_slots == (1ull << 5)); /* not freed by GSP-RM: kept */

	/* the test's own cleanup */
	vm->leaked_chan_slots = 0;
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_dma_free(&m.pci, &scratch);
	mock_gpu_fini(&m);
}

typedef struct {
	int zero_rc, idle_rc;
	uint32_t zeros, idles;
	uint64_t va, bytes; /* where the last clear was asked for */
} mock_clear_t;

static int mock_clear_zero(void *p, uint64_t va, uint64_t bytes)
{
	mock_clear_t *c = (mock_clear_t *)p;
	c->zeros++;
	c->va = va;
	c->bytes = bytes;
	return c->zero_rc;
}

static int mock_clear_idle(void *p)
{
	mock_clear_t *c = (mock_clear_t *)p;
	c->idles++;
	return c->idle_rc;
}

/* Run fn once with faithful mode as asked and put the mode back as it was. */
#define WITH_FAITHFUL(on, ...)                                                                     \
	do {                                                                                       \
		const int was_faithful_ = tinynv_is_faithful();                                    \
		tinynv_set_faithful(on);                                                           \
		__VA_ARGS__;                                                                       \
		tinynv_set_faithful(was_faithful_);                                                \
	} while (0)

/* The private page-table tree the clear window lives in: a root of its own, which is not the driver's tree. */
static tinynv_vk_clear_win_t clear_win_new(tinynv_mm_t *mm)
{
	tinynv_vk_clear_win_t w = {.root_pt = tinynv_mm_vm_root_alloc(mm)};
	CHECK(w.root_pt != TINYNV_BAD_ADDR && w.root_pt != mm->root_page_table);
	return w;
}

static void clear_win_free(tinynv_mm_t *mm, tinynv_vk_clear_win_t *w)
{
	CHECK(tinynv_mm_unmap_all(mm, w->root_pt, NULL) == 0);
	tinynv_mm_vm_root_free(mm, w->root_pt);
}

/* Where the window is - and, just as much, where it is not: no CUDA kernel runs in a tree that has it. */
static void expect_window_private(tinynv_mm_t *mm, const tinynv_vk_clear_win_t *w, uint64_t va)
{
	expect_kind(mm, w->root_pt, va, TINYNV_PT_PAGE, -1);
	expect_kind(mm, mm->root_page_table, va, TINYNV_PT_EMPTY, -1);
}

/* A new BO's clear that fails: when the copy engine is then confirmed idle, the scratch address and the BO go back and
 * nothing leaks; when it is not, the copy engine may still be writing through that address into that memory, so both
 * are leaked, counted, and the device wedged. */
static void test_bo_clear_failure_mode(int idle_confirmed, int faithful)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 0);
	tinynv_mm_t *mm = &m.g->mm;
	const uint64_t size = 0x10000ull;
	mock_clear_t mc = {.zero_rc = -1, .idle_rc = idle_confirmed ? 0 : -1};
	tinynv_vk_clear_win_t win = clear_win_new(mm);
	const tinynv_vk_clear_t clear = {
		.zero = mock_clear_zero, .idle = mock_clear_idle, .arg = &mc, .win = &win};
	const uint64_t pa_used = tinynv_tlsf_used(mm->pa.alloc), va_used = tinynv_tlsf_used(mm->va);
	const uint64_t leaked_bytes = mm->leaked_bytes, leaked_n = mm->leaked_n;

	WITH_FAITHFUL(faithful, {
		tinynv_vk_bo_t *bo = NULL;
		CHECK(tinynv_vk_bo_alloc_cleared(m.g, size, 0, &clear, &bo) == TINYNV_ERR_DRIVER);
		CHECK(bo == NULL && mc.zeros == 1 && mc.idles == 1 && mc.bytes == size);
		if (idle_confirmed) {
			CHECK(!mm->wedged);
			CHECK(mm->leaked_bytes == leaked_bytes && mm->leaked_n == leaked_n);
			if (faithful) {
				expect_kind(mm, mm->root_page_table, mc.va, TINYNV_PT_EMPTY, -1);
				CHECK(tinynv_tlsf_block_size(mm->va, mc.va) == 0);
				CHECK(tinynv_tlsf_used(mm->va) == va_used);
			} else {
				CHECK(win.size == mm->pa.size);
				expect_window_private(mm, &win, mc.va);
			}
			CHECK(tinynv_tlsf_used(mm->pa.alloc) == pa_used);
			/* and the next clear that works hands its BO out */
			mc.zero_rc = 0;
			CHECK(tinynv_vk_bo_alloc_cleared(m.g, size, 0, &clear, &bo) == TINYNV_OK &&
			      bo != NULL);
			CHECK(tinynv_vk_bo_free(bo) == TINYNV_OK);
		} else {
			CHECK(mm->wedged == 1);
			CHECK(mm->leaked_bytes == leaked_bytes + size &&
			      mm->leaked_n == leaked_n + 1);
			if (faithful)
				expect_kind(mm, mm->root_page_table, mc.va, TINYNV_PT_PAGE, -1);
			else
				expect_window_private(mm, &win, mc.va);
			if (faithful)
				CHECK(tinynv_tlsf_block_size(mm->va, mc.va) != 0);
			CHECK(tinynv_tlsf_used(mm->pa.alloc) == pa_used + size);
			CHECK(tinynv_vk_bo_alloc_cleared(m.g, size, 0, &clear, &bo) != TINYNV_OK);
			CHECK(mc.zeros == 1);
		}
	});
	if (!mm->wedged)
		clear_win_free(mm, &win);
	mock_gpu_fini(&m);
}

/* A window that cannot be mapped, and then cannot be taken back out either, is fatal: the device is wedged, the whole
 * of video memory counted as leaked, and the allocation refused - not carried on over a half-built tree. A failed map
 * that is cleanly undone just sends the clear down the scratch path. */
static void test_clear_window_map_failure(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 0);
	tinynv_mm_t *mm = &m.g->mm;
	mock_clear_t mc = {0};
	tinynv_vk_clear_win_t win = clear_win_new(mm);
	const tinynv_vk_clear_t clear = {
		.zero = mock_clear_zero, .idle = mock_clear_idle, .arg = &mc, .win = &win};

	/* no page-table memory left for the window's tables, and no invalidate ever acknowledged */
	while (tinynv_mm_vm_root_alloc(mm) != TINYNV_BAD_ADDR)
		;
	const uint64_t leaked_bytes = mm->leaked_bytes, leaked_n = mm->leaked_n;
	m.hw.stall = 1;
	tinynv_vk_bo_t *bo = NULL;
	CHECK(tinynv_vk_bo_alloc_cleared(m.g, 0x10000ull, 0, &clear, &bo) == TINYNV_ERR_DRIVER);
	m.hw.stall = 0;
	CHECK(bo == NULL);
	CHECK(mc.zeros == 0); /* nothing was cleared over the half-built tree */
	CHECK(win.failed == 1 && win.size == 0);
	CHECK(mm->wedged == 1);
	CHECK(mm->leaked_bytes >= leaked_bytes + mm->pa.size && mm->leaked_n >= leaked_n + 1);
	/* and the window is never retried */
	CHECK(tinynv_vk_clear_win_map(mm, &win) == TINYNV_ERR_NOT_READY);
	mock_gpu_fini(&m);

	/* the same map failure with an invalidate that does complete is undone and the clear uses the scratch path */
	mock_gpu_init(&m, 2, 0);
	mm = &m.g->mm;
	mc = (mock_clear_t){0};
	win = clear_win_new(mm);
	while (tinynv_mm_vm_root_alloc(mm) != TINYNV_BAD_ADDR)
		;
	const uint64_t leaked_bytes2 = mm->leaked_bytes, leaked_n2 = mm->leaked_n;
	CHECK(tinynv_vk_clear_win_map(mm, &win) == TINYNV_ERR_NOT_READY);
	CHECK(win.failed == 1 && win.size == 0);
	CHECK(!mm->wedged && mm->leaked_bytes == leaked_bytes2 && mm->leaked_n == leaked_n2);
	mock_gpu_fini(&m);
}

/* A window can only be a window of a tree that is not the driver's: that tree is the one CUDA kernels run in. */
static void test_clear_window_refuses_driver_tree(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 0);
	tinynv_mm_t *mm = &m.g->mm;
	tinynv_vk_clear_win_t none = {.root_pt = 0};
	tinynv_vk_clear_win_t driver = {.root_pt = mm->root_page_table};
	CHECK(tinynv_vk_clear_win_map(mm, &none) == TINYNV_ERR_NOT_READY && none.failed);
	CHECK(tinynv_vk_clear_win_map(mm, &driver) == TINYNV_ERR_NOT_READY && driver.failed);
	CHECK(driver.size == 0);
	expect_kind(mm, mm->root_page_table,
	            (512ull << 20) + (mm->pa.base & ((512ull << 20) - 1ull)), TINYNV_PT_EMPTY, -1);
	mock_gpu_fini(&m);
}

static void test_bo_clear_failure(int idle_confirmed)
{
	test_bo_clear_failure_mode(idle_confirmed, 1);
	test_bo_clear_failure_mode(idle_confirmed, 0);
}

/* The forms that never wait: a submit with no room is refused at once with nothing submitted, the idle check answers
 * from the fence alone, and a close takes a busy channel apart at once - safely, since nothing it may still reach is
 * released unless GSP-RM confirms the channel freed, and its slot is kept when it does not. */
static void test_nowait_submit_idle_and_close(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 6);
	const tinynv_vk_push_t push = {.va = 0x10000000ull, .size_bytes = 4, .flags = 0};

	CHECK(tinynv_vk_chan_is_idle(ch) == TINYNV_OK); /* nothing submitted */
	uint32_t n = 0;
	tinynv_status_t st;
	while ((st = tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0)) == TINYNV_OK)
		n++;
	CHECK(st == TINYNV_ERR_NOT_READY);
	CHECK(n > 0 && n < TINYNV_VK_RING_ENTRIES);
	CHECK(tinynv_vk_chan_is_idle(ch) == TINYNV_ERR_NOT_READY);
	const uint64_t seq = ch->fence_seq, put = ch->put;
	const uint32_t doorbells = m.hw.doorbells, pos = ch->scratch_pos;
	const double t0 = now_s();
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_ERR_NOT_READY);
	CHECK(now_s() - t0 < 0.5); /* refused at once, not after a drain */
	CHECK(ch->fence_seq == seq && ch->put == put && ch->scratch_pos == pos &&
	      m.hw.doorbells == doorbells);
	/* arguments are still checked first */
	tinynv_vk_sem_op_t unknown = {.sem_slot = 7, .value = 1};
	CHECK(tinynv_vk_submit_nowait(ch, &unknown, 1, &push, 1, NULL, 0) == TINYNV_ERR_INVALID);

	/* the work retires, the read pointer lagging: idle, and room again from the start of the scratch buffer */
	gpu_retire(&m, ch, 0);
	CHECK(tinynv_vk_chan_is_idle(ch) == TINYNV_OK);
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
	CHECK(ch->scratch_pos == 8u && ch->fence_seq == seq + 1);
	CHECK(tinynv_vk_chan_is_idle(ch) == TINYNV_ERR_NOT_READY);

	/* a busy channel closes at once; not while another thread waits inside it */
	ch->busy = 1;
	CHECK(tinynv_vk_chan_close_nowait(ch) == TINYNV_ERR_INVALID);
	ch->busy = 0;
	double t1 = now_s();
	CHECK(tinynv_vk_chan_close_nowait(ch) == TINYNV_OK);
	CHECK(now_s() - t1 < 0.5);
	CHECK(vm->chan_slots == 0 && vm->leaked_chan_slots == 0);

	/* one whose work never retires and which GSP-RM will not free: given up at once, its slot kept */
	tinynv_vk_chan_t *hung = fake_chan(&m, vm, 7);
	hung->rm_channel = 0xcafe0007u;
	tinynv_dma_t scratch = hung->scratch_dma;
	CHECK(tinynv_vk_submit_nowait(hung, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
	gsp_refuse_all(m.g, 1);
	t1 = now_s();
	CHECK(tinynv_vk_chan_close_nowait(hung) == TINYNV_ERR_DRIVER);
	CHECK(now_s() - t1 < 0.5);
	gsp_refuse_all(m.g, 0);
	CHECK(vm->chan_slots == 0 && vm->leaked_chan_slots == (1ull << 7));

	/* the test's own cleanup */
	vm->leaked_chan_slots = 0;
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_dma_free(&m.pci, &scratch);
	mock_gpu_fini(&m);
}

/* The fault poll reads only channels with unretired work: a channel whose fence caught up is
 * not read (its notifier is video memory, a device round trip), a faulted one with work in
 * flight is detected, and a reported fault keeps counting. */
static void test_check_fault_skips_idle_channels(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);

	/* nothing submitted and a stale fault word in the notifier: idle, so not read */
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 12, 0xffff0003u);
	CHECK(tinynv_vk_vm_check_fault(vm) == 0);
	CHECK(ch->fault_reported == 0);

	/* work in flight: the same word is read and reported */
	ch->fence_seq = 1;
	CHECK(tinynv_vk_vm_check_fault(vm) == 1);
	CHECK(ch->fault_reported == 1);

	/* retired work does not hide a reported fault */
	gpu_retire(&m, ch, 1);
	CHECK(tinynv_vk_vm_check_fault(vm) == 1);

	CHECK(tinynv_vk_chan_close_nowait(ch) == TINYNV_OK);
	CHECK(tinynv_vk_vm_check_fault(vm) == 0);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);
}

/* Fill gsp.grctx the way tinynv_gsp_init_gr_context's WANT table does (nine buffers) and map them
 * into a VM: the seven global buffers land in the VM's reserved region, in promotion order, on
 * the physical memory they were allocated, and a VM destroys cleanly with them mapped. */
static void test_vm_maps_global_ctx(void)
{
	static const uint16_t vm_ids[7] = {3, 4, 5, 6, 9, 10, 11};
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_paddr_range_t ranges[9];

	/* no graphics context: nothing mapped */
	tinynv_vk_vm_t *none = fake_vm(&m);
	CHECK(tinynv_vk_vm_map_global_ctx(none) == TINYNV_OK);
	CHECK(none->ngctx == 0);
	CHECK(tinynv_vk_vm_destroy(none) == TINYNV_OK);

	for (int i = 0; i < 9; i++) {
		ranges[i].paddr = 0x10000000ull + (uint64_t)i * 0x400000ull;
		ranges[i].size = 0x10000ull + (uint64_t)i * 0x1000ull;
		m.g->gsp.grctx[i].size = ranges[i].size;
		m.g->gsp.grctx[i].nranges = 1;
		m.g->gsp.grctx[i].ranges = &ranges[i];
	}
	m.g->gsp.ngrctx = 9;

	tinynv_vk_vm_t *vm = fake_vm(&m);
	CHECK(tinynv_vk_vm_map_global_ctx(vm) == TINYNV_OK);
	CHECK(vm->ngctx == 7);
	uint64_t prev_va = 0;
	for (uint32_t i = 0; i < 7; i++) {
		CHECK(vm->gctx_id[i] == vm_ids[i]);
		CHECK(vm->gctx_va[i] >= TINYNV_VK_GLOBAL_CTX_VA);
		CHECK(vm->gctx_va[i] < TINYNV_VK_GLOBAL_CTX_VA + TINYNV_VK_GLOBAL_CTX_BYTES);
		CHECK(vm->gctx_va[i] > prev_va);
		prev_va = vm->gctx_va[i];
		expect_page(&m.g->mm, vm->root_page_table, vm->gctx_va[i], ranges[2 + i].paddr, -1);
	}
	/* the restricted priv access map (bufferId 10) is the sixth, backed by grctx[7] */
	CHECK(vm->gctx_id[5] == 10);
	expect_page(&m.g->mm, vm->root_page_table, vm->gctx_va[5],
	            m.g->gsp.grctx[7].ranges[0].paddr, -1);

	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);
}

/* An RC error on a full channel is terminal even though its fence has not advanced.
 * Other notifier slots and the engine ID in the low half of the final word are not errors. */
static void test_nowait_faulted_channel(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);
	const tinynv_vk_push_t push = {.va = 0x10000000ull, .size_bytes = 4};
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 28, 0xffff0000u);
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 12, 3);
	CHECK(tinynv_vk_vm_check_fault(vm) == 0);
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
	ch->scratch_pos = TINYNV_VK_SCRATCH_BYTES / 4;
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_ERR_NOT_READY);
	CHECK(tinynv_vk_vm_check_fault(vm) == 0);
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 12, 0xffff0003u);
	CHECK(tinynv_vk_vm_check_fault(vm) == 1);
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_ERR_DRIVER);
	gpu_retire(&m, ch, 1);
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_ERR_DRIVER);
	CHECK(m.hw.doorbells == 1);
	CHECK(tinynv_vk_chan_close_nowait(ch) == TINYNV_OK);
	CHECK(tinynv_vk_vm_check_fault(vm) == 0);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);
}

/* A VM create that fails before the caller's semaphore page was mapped never gave the GPU the page - even when the
 * half-made VM's tear-down is not confirmed - so the caller may have it back; only a page that was mapped is kept. */
static void test_vm_create_failure_quarantine(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	enum { NP = TINYNV_VK_SEM_PAGE_BYTES / 0x1000u };
	uint64_t *page = aligned_alloc(0x4000u, TINYNV_VK_SEM_PAGE_BYTES);
	CHECK(page != NULL);
	memset(page, 0xa5, TINYNV_VK_SEM_PAGE_BYTES);
	const uint64_t iova[NP] = {0x7000000ull, 0x7003000ull, 0x7001000ull, 0x7009000ull};
	tinynv_vk_vm_t *vm = NULL;
	int quarantined = -1;

	CHECK(tinynv_vk_vm_create(m.g, page, iova, NP - 1, &vm, &quarantined) ==
	      TINYNV_ERR_INVALID);
	CHECK(vm == NULL && quarantined == 0);

	/* GSP-RM refuses the VM's objects */
	gsp_refuse_all(m.g, 1);
	quarantined = -1;
	CHECK(tinynv_vk_vm_create(m.g, page, iova, NP, &vm, &quarantined) == TINYNV_ERR_DRIVER);
	CHECK(vm == NULL && quarantined == 0);
	/* and the MMU does not confirm the half-made VM's tear-down either: still never mapped */
	m.hw.stall = 1;
	quarantined = -1;
	CHECK(tinynv_vk_vm_create(m.g, page, iova, NP, &vm, &quarantined) == TINYNV_ERR_DRIVER);
	CHECK(vm == NULL && quarantined == 0);
	m.hw.stall = 0;
	gsp_refuse_all(m.g, 0);
	CHECK(page[0] == 0xa5a5a5a5a5a5a5a5ull); /* never even cleared */

	free(page);
	mock_gpu_fini(&m);
}

/* The record of which BO backs which range, kept as a tree: random maps, sparse maps and unmaps over a small window, each
 * checked against a page-by-page model of the records (a split makes the tail a record of its own), so every BO's
 * mapping count and the number of records stay exact. */
static void test_binds_record_matches_model(void)
{
	enum { PAGES = 64, NBO = 3, OPS = 3000 };
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_bo_t *bo[NBO];
	for (int i = 0; i < NBO; i++)
		CHECK(tinynv_vk_bo_alloc(m.g, PAGES * 0x1000ull, 0, &bo[i]) == TINYNV_OK);
	const uint64_t base = 64ull << 20;
	uint32_t rec[PAGES] = {0}, next = 1;
	int owner[PAGES];
	uint32_t seed = 12345;

	for (int op = 0; op < OPS; op++) {
		seed = seed * 1103515245u + 12345u;
		const uint32_t a = (seed >> 8) % PAGES;
		const uint32_t len = 1u + (seed >> 16) % (PAGES - a);
		const uint32_t kind = (seed >> 24) % 4u; /* 0, 1: map; 2: sparse; 3: unmap */
		const int which = (int)((seed >> 4) % NBO);
		const uint64_t va = base + a * 0x1000ull, size = len * 0x1000ull;
		if (kind < 2)
			CHECK(tinynv_vk_vm_map_bo_internal(vm, va, size, bo[which], 0, 0) ==
			      TINYNV_OK);
		else if (kind == 2)
			CHECK(tinynv_vk_vm_map_sparse_internal(vm, va, size) == TINYNV_OK);
		else
			CHECK(tinynv_vk_vm_unmap_internal(vm, va, size) == TINYNV_OK);

		/* the model: a record across both ends of the range splits, its tail a new record */
		if (a > 0 && a + len < PAGES && rec[a - 1] && rec[a - 1] == rec[a + len]) {
			const uint32_t tail = next++;
			for (uint32_t p = a + len; p < PAGES && rec[p] == rec[a - 1]; p++)
				rec[p] = tail;
		}
		const uint32_t id = kind < 2 ? next++ : 0;
		for (uint32_t p = a; p < a + len; p++) {
			rec[p] = id;
			owner[p] = which;
		}

		uint32_t records = 0, count[NBO] = {0};
		for (uint32_t p = 0; p < PAGES; p++) {
			if (rec[p] && (p == 0 || rec[p - 1] != rec[p])) {
				records++;
				count[owner[p]]++;
			}
		}
		CHECK(vm->nbinds == records);
		for (int i = 0; i < NBO; i++)
			CHECK(bo[i]->map_count == count[i]);
	}
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	for (int i = 0; i < NBO; i++) {
		CHECK(bo[i]->map_count == 0);
		CHECK(tinynv_vk_bo_free(bo[i]) == TINYNV_OK);
	}
	mock_gpu_fini(&m);
}

/* Shared VRAM BO refcounting and leak-safe forget across two VMs. */
static void test_vram_bo_ref_and_forget(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 3, 1);
	tinynv_mm_t *mm = &m.g->mm;

	tinynv_vk_vm_t *vm1 = fake_vm(&m);
	tinynv_vk_vm_t *vm2 = fake_vm(&m);
	tinynv_vk_bo_t *bo = NULL;
	CHECK(tinynv_vk_bo_alloc(m.g, 0x10000ull, 0, &bo) == TINYNV_OK);
	const uint64_t paddr = bo->ranges[0].paddr;
	CHECK(bo->refs == 1);
	CHECK(tinynv_vk_vram_ref(bo) == TINYNV_OK);
	CHECK(bo->refs == 2);
	CHECK(tinynv_vk_vm_map_bo(vm1, 32ull << 20, 0x10000ull, bo, 0, 6) == TINYNV_OK);
	CHECK(tinynv_vk_vm_map_bo(vm2, 48ull << 20, 0x10000ull, bo, 0, 6) == TINYNV_OK);
	CHECK(bo->map_count == 2);

	/* Dropping one ref while mapped keeps BO and backing memory alive. */
	CHECK(tinynv_vk_vram_free(bo) == TINYNV_OK);
	CHECK(bo->refs == 1 && bo->map_count == 2);
	CHECK(tinynv_tlsf_block_size(mm->pa.alloc, paddr) != 0);
	/* Last ref still cannot be freed while mapped. */
	CHECK(tinynv_vk_vram_free(bo) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_vm_close(vm1) == TINYNV_OK);
	CHECK(bo->map_count == 1);
	CHECK(tinynv_vk_vram_free(bo) == TINYNV_ERR_INVALID);
	CHECK(tinynv_vk_vm_close(vm2) == TINYNV_OK);
	CHECK(bo->map_count == 0);
	CHECK(tinynv_vk_vram_free(bo) == TINYNV_OK);
	CHECK(tinynv_tlsf_block_size(mm->pa.alloc, paddr) == 0);

	/* Wedged VM1 abandons a shared BO while VM2 still holds a mapping and ref. */
	vm1 = fake_vm(&m);
	vm2 = fake_vm(&m);
	bo = NULL;
	CHECK(tinynv_vk_bo_alloc(m.g, 0x10000ull, 0, &bo) == TINYNV_OK);
	const uint64_t leaked_paddr = bo->ranges[0].paddr;
	CHECK(tinynv_vk_vram_ref(bo) == TINYNV_OK);
	CHECK(tinynv_vk_vm_map_bo(vm1, 32ull << 20, 0x10000ull, bo, 0, 6) == TINYNV_OK);
	CHECK(tinynv_vk_vm_map_bo(vm2, 48ull << 20, 0x10000ull, bo, 0, 6) == TINYNV_OK);
	const uint64_t before_leaked = mm->leaked_bytes;
	tinynv_dma_t sem1 = vm1->sem_dma, fence1 = vm1->fence_dma;
	m.hw.stall = 1;
	CHECK(tinynv_vk_vm_destroy(vm1) == TINYNV_ERR_DRIVER);
	m.hw.stall = 0;
	CHECK(bo->leaked == 1 && bo->map_count == 1 && bo->refs == 2);
	CHECK(mm->leaked_bytes >= before_leaked + 0x10000ull);
	CHECK(tinynv_vk_vram_ref(bo) == TINYNV_ERR_DRIVER);
	tinynv_vk_vram_forget(bo);
	CHECK(bo->refs == 1 && bo->map_count == 1);
	/* VM2 closes cleanly and frees the last handle; physical VRAM stays leaked. */
	CHECK(tinynv_vk_vm_destroy(vm2) == TINYNV_OK);
	CHECK(bo->map_count == 0);
	CHECK(tinynv_vk_vram_free(bo) == TINYNV_ERR_DRIVER);
	CHECK(tinynv_tlsf_block_size(mm->pa.alloc, leaked_paddr) != 0);
	mock_dma_free(&m.pci, &sem1);
	mock_dma_free(&m.pci, &fence1);
	mock_gpu_fini(&m);

	/* Forget while still mapped in a live VM: unmap / VM destroy frees the BO handle. */
	mock_gpu_init(&m, 3, 1);
	mm = &m.g->mm;
	tinynv_vk_vm_t *vm3 = fake_vm(&m);
	tinynv_vk_bo_t *bo_unmap = NULL, *bo_close = NULL;
	CHECK(tinynv_vk_bo_alloc(m.g, 0x10000ull, 0, &bo_unmap) == TINYNV_OK);
	CHECK(tinynv_vk_bo_alloc(m.g, 0x10000ull, 0, &bo_close) == TINYNV_OK);
	const uint64_t paddr_unmap = bo_unmap->ranges[0].paddr;
	const uint64_t paddr_close = bo_close->ranges[0].paddr;
	CHECK(tinynv_vk_vm_map_bo(vm3, 32ull << 20, 0x10000ull, bo_unmap, 0, 6) == TINYNV_OK);
	CHECK(tinynv_vk_vm_map_bo(vm3, 48ull << 20, 0x10000ull, bo_close, 0, 6) == TINYNV_OK);
	tinynv_vk_vram_forget(bo_unmap);
	tinynv_vk_vram_forget(bo_close);
	CHECK(tinynv_vk_vm_unmap(vm3, 32ull << 20, 0x10000ull) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm3) == TINYNV_OK);
	CHECK(tinynv_tlsf_block_size(mm->pa.alloc, paddr_unmap) != 0);
	CHECK(tinynv_tlsf_block_size(mm->pa.alloc, paddr_close) != 0);
	mock_gpu_fini(&m);
}

/* Healthy submits batch contiguous GPFIFO writes into 1-2 nv_wr_block calls and avoid per-submit
 * notifier/GPGET BAR1 reads, refreshing GPGET from BAR1 only when the cached view looks full. */
static void test_submit_bar1_batching_and_gpget_cache(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);

	tinynv_vk_push_t pushes[10];
	for (uint32_t i = 0; i < 10; i++)
		pushes[i] = (tinynv_vk_push_t){
			.va = 0x10000000ull + (uint64_t)i * 0x1000ull,
			.size_bytes = 64u,
			.flags = (i & 1u) ? TINYNV_VK_PUSH_NO_PREFETCH : 0u,
		};

	/* Healthy non-wrapping 10-push submit: 1 BAR1 read (gpput fence), 1 contiguous wr_block. */
	m.hw.vram_rd32_count = 0;
	m.hw.vram_wr_block_count = 0;
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, pushes, 10, NULL, 0) == TINYNV_OK);
	CHECK(m.hw.vram_rd32_count == 1u);
	CHECK(m.hw.vram_wr_block_count == 1u);

	/* Second submit while first is still in flight also takes 1 BAR1 read and 1 wr_block. */
	m.hw.vram_rd32_count = 0;
	m.hw.vram_wr_block_count = 0;
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, pushes, 10, NULL, 0) == TINYNV_OK);
	CHECK(m.hw.vram_rd32_count == 1u);
	CHECK(m.hw.vram_wr_block_count == 1u);

	/* Wrapping across ring end: 2 contiguous wr_block calls, all entries placed accurately. */
	gpu_retire(&m, ch, 1);
	ch->put = ch->entries - 3u;
	ch->gpget_cached = (uint32_t)ch->put;
	nv_wr32(&m.g->dev.vram, ch->gpget_paddr, (uint32_t)ch->put);
	m.hw.vram_rd32_count = 0;
	m.hw.vram_wr_block_count = 0;
	const uint64_t wrap_put = ch->put;
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, pushes, 5, NULL, 0) == TINYNV_OK);
	CHECK(m.hw.vram_rd32_count == 1u);
	CHECK(m.hw.vram_wr_block_count == 2u);
	for (uint32_t i = 0; i < 5; i++) {
		uint64_t e = 0;
		nv_rd_block(&m.g->dev.vram, ch->fifo_paddr + ((wrap_put + i) % ch->entries) * 8u,
		            &e, 8u);
		CHECK(e == tinynv_ring_entry_flags(pushes[i].va, pushes[i].size_bytes / 4u,
		                                   (i & 1u) != 0));
	}

	/* Cached GPGET looks full while hardware GPGET advanced (fence not yet retired):
	 * refreshes GPGET from BAR1 once and submits without stalling. */
	ch->gpget_cached = (uint32_t)((ch->put + 2u) % ch->entries);
	nv_wr32(&m.g->dev.vram, ch->gpget_paddr, (uint32_t)(ch->put % ch->entries));
	m.hw.vram_rd32_count = 0;
	m.hw.vram_wr_block_count = 0;
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, pushes, 4, NULL, 0) == TINYNV_OK);
	CHECK(m.hw.vram_rd32_count == 2u); /* 1 GPGET refresh + 1 gpput readback */
	CHECK(m.hw.vram_wr_block_count == 1u);

	/* Ring genuinely full and faulted: slow path reads notifier and returns TINYNV_ERR_DRIVER. */
	ch->gpget_cached = (uint32_t)((ch->put + 1u) % ch->entries);
	nv_wr32(&m.g->dev.vram, ch->gpget_paddr, ch->gpget_cached);
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 12, 0xffff0003u);
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, pushes, 4, NULL, 0) == TINYNV_ERR_DRIVER);
	CHECK(ch->fault_reported == 1);

	CHECK(tinynv_vk_chan_close_nowait(ch) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);
}

/* L2-cached GART maps regular sysmem with VOL=0 on Ampere/Ada (0xc56f), keeps explicit uncached
 * sysmem at VOL=1, emits L2_SYSMEM_INVALIDATE + SYNC_WAIT on pushes[0] + SET_REFERENCE on
 * non-empty submits, and respects TINYNV_VK_GART_UNCACHED=1 and Blackwell (0xc96f) fallback. */
static void test_gart_l2_cache_and_uncached(void)
{
	unsetenv("TINYNV_VK_GART_UNCACHED");

	/* 1. Ampere/Ada (MMU v2, 0xc56f): cached sysmem vs explicit uncached sysmem + L2 sync. */
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	m.g->dev.class_gpfifo = TINYNV_CLASS_GPFIFO_AMPERE;
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);

	const uint64_t page_a = 0x100000ull;
	const uint64_t page_b = 0x101000ull;
	const uint64_t va_cached = TINYNV_VK_VA_START + 0x100000ull;
	const uint64_t va_uncached = TINYNV_VK_VA_START + 0x101000ull;
	CHECK(tinynv_vk_vm_map_sysmem(vm, va_cached, 0x1000ull, &page_a, 1, 0) == TINYNV_OK);
	CHECK(tinynv_vk_vm_map_sysmem_uncached(vm, va_uncached, 0x1000ull, &page_b, 1, 0) ==
	      TINYNV_OK);
	uint64_t w[2];
	CHECK(lookup(&m.g->mm, vm->root_page_table, va_cached, NULL, w) == TINYNV_PT_PAGE);
	CHECK(pte_aperture(&m.g->mm, w) == 2 && !pte_is_uncached(&m.g->mm, w));
	CHECK(lookup(&m.g->mm, vm->root_page_table, va_uncached, NULL, w) == TINYNV_PT_PAGE);
	CHECK(pte_aperture(&m.g->mm, w) == 2 && pte_is_uncached(&m.g->mm, w));

	/* Submit with 2 pushes and 0 waits: preamble (5 dw), pushes[0] (forced SYNC_WAIT),
	 * pushes[1] (no SYNC_WAIT), postamble (2 dw SET_REFERENCE + 8 dw fence release). */
	const uint64_t p0 = ch->put;
	tinynv_vk_push_t pushes[2] = {
		{.va = 0x10000000ull, .size_bytes = 64u, .flags = 0u},
		{.va = 0x10001000ull, .size_bytes = 32u, .flags = 0u},
	};
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, pushes, 2, NULL, 0) == TINYNV_OK);
	CHECK(ch->put == p0 + 4u);

	uint64_t e[4] = {0};
	nv_rd_block(&m.g->dev.vram, ch->fifo_paddr + (p0 % ch->entries) * 8u, e, sizeof(e));
	CHECK(e[0] == tinynv_ring_entry_flags(ch->scratch_va, 5u, 0));
	CHECK(e[1] == tinynv_ring_entry_flags(pushes[0].va, pushes[0].size_bytes / 4u, 1));
	CHECK(e[2] == tinynv_ring_entry_flags(pushes[1].va, pushes[1].size_bytes / 4u, 0));
	CHECK(e[3] == tinynv_ring_entry_flags(ch->scratch_va + 5u * 4u, 10u, 0));

	const uint32_t *scpu = (const uint32_t *)ch->scratch_dma.va;
	CHECK(scpu[0] == (0x20000000u | (4u << 16) | (NVC56F_MEM_OP_A >> 2)));
	CHECK(scpu[1] == 0u && scpu[2] == 0u && scpu[3] == 0u);
	CHECK(scpu[4] ==
	      (NVC56F_MEM_OP_D_OPERATION_L2_SYSMEM_INVALIDATE << NVC56F_MEM_OP_D_OPERATION_LO));
	CHECK(scpu[5] == (0x20000000u | (1u << 16) | (NVC56F_SET_REFERENCE >> 2)));
	CHECK(scpu[6] == 0u);

	/* Empty submit (npushes == 0) skips L2 sync preamble/postamble (only 1 ring entry). */
	const uint64_t p1 = ch->put;
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, NULL, 0, NULL, 0) == TINYNV_OK);
	CHECK(ch->put == p1 + 1u);

	/* The opt-out env var is read when a VM is made: a VM made with it set maps uncached sysmem and skips the L2
	 * sync, and a VM made before it was set keeps its behaviour. */
	CHECK(setenv("TINYNV_VK_GART_UNCACHED", "1", 1) == 0);
	tinynv_vk_vm_t *vm_out = fake_vm(&m);
	tinynv_vk_chan_t *ch_out = fake_chan(&m, vm_out, 0);
	unsetenv("TINYNV_VK_GART_UNCACHED");
	CHECK(vm_out->gart_uncached == 1 && vm->gart_uncached == 0);
	const uint64_t va_optout = TINYNV_VK_VA_START + 0x102000ull;
	CHECK(tinynv_vk_vm_map_sysmem(vm_out, va_optout, 0x1000ull, &page_a, 1, 0) == TINYNV_OK);
	CHECK(lookup(&m.g->mm, vm_out->root_page_table, va_optout, NULL, w) == TINYNV_PT_PAGE);
	CHECK(pte_aperture(&m.g->mm, w) == 2 && pte_is_uncached(&m.g->mm, w));
	const uint64_t p2 = ch_out->put;
	CHECK(tinynv_vk_submit_nowait(ch_out, NULL, 0, pushes, 1, NULL, 0) == TINYNV_OK);
	CHECK(ch_out->put == p2 + 2u); /* push + fence only, no preamble */
	const uint64_t va_still_cached = TINYNV_VK_VA_START + 0x103000ull;
	CHECK(tinynv_vk_vm_map_sysmem(vm, va_still_cached, 0x1000ull, &page_a, 1, 0) == TINYNV_OK);
	CHECK(lookup(&m.g->mm, vm->root_page_table, va_still_cached, NULL, w) == TINYNV_PT_PAGE);
	CHECK(!pte_is_uncached(&m.g->mm, w));
	const uint64_t p3 = ch->put;
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, pushes, 1, NULL, 0) == TINYNV_OK);
	CHECK(ch->put == p3 + 3u); /* preamble + push + fence */

	CHECK(tinynv_vk_chan_close_nowait(ch_out) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm_out) == TINYNV_OK);
	CHECK(tinynv_vk_chan_close_nowait(ch) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);

	/* 2. Contiguous 2 MiB-aligned sysmem coalesces into 2 MiB huge pages (0 leaf tables);
	 * non-contiguous pages still map at leaf level. */
	mock_gpu_t mh;
	mock_gpu_init(&mh, 2, 1);
	mh.g->dev.class_gpfifo = TINYNV_CLASS_GPFIFO_AMPERE;
	tinynv_vk_vm_t *vmh = fake_vm(&mh);
	const uint64_t huge_va = TINYNV_VK_VA_START + 0x200000ull; /* 2 MiB aligned */
	const size_t huge_npages = (4u << 20) / 4096u;             /* 4 MiB = 1024 x 4 KiB */
	uint64_t *huge_pages = (uint64_t *)calloc(huge_npages, sizeof(*huge_pages));
	CHECK(huge_pages != NULL);
	for (size_t i = 0; i < huge_npages; i++)
		huge_pages[i] = 0x20000000ull + (uint64_t)i * 4096ull;
	CHECK(tinynv_vk_vm_map_sysmem(vmh, huge_va, 4ull << 20, huge_pages, huge_npages, 0) ==
	      TINYNV_OK);
	int lv = -1;
	CHECK(lookup(&mh.g->mm, vmh->root_page_table, huge_va, &lv, w) == TINYNV_PT_PAGE);
	CHECK(lv == dual_lv(&mh.g->mm));
	CHECK(pte_aperture(&mh.g->mm, w) == 2 && !pte_is_uncached(&mh.g->mm, w) &&
	      pte_addr(&mh.g->mm, w) == 0x20000000ull);
	CHECK(lookup(&mh.g->mm, vmh->root_page_table, huge_va + (2ull << 20), &lv, w) ==
	      TINYNV_PT_PAGE);
	CHECK(lv == dual_lv(&mh.g->mm) && pte_addr(&mh.g->mm, w) == 0x20200000ull);
	free(huge_pages);

	/* Non-contiguous 2 MiB-aligned sysmem (two disjoint 1 MiB runs) must fall back to leaf
	 * PTEs rather than a PDE1 huge page. */
	const uint64_t noncontig_va = huge_va + (4ull << 20);
	const size_t noncontig_npages = (2u << 20) / 4096u;
	uint64_t *noncontig_pages = (uint64_t *)calloc(noncontig_npages, sizeof(*noncontig_pages));
	CHECK(noncontig_pages != NULL);
	for (size_t i = 0; i < noncontig_npages; i++) {
		if (i < noncontig_npages / 2u)
			noncontig_pages[i] = 0x21000000ull + (uint64_t)i * 4096ull;
		else
			noncontig_pages[i] =
				0x22000000ull + (uint64_t)(i - noncontig_npages / 2u) * 4096ull;
	}
	CHECK(tinynv_vk_vm_map_sysmem(vmh, noncontig_va, 2ull << 20, noncontig_pages,
	                              noncontig_npages, 0) == TINYNV_OK);
	lv = -1;
	CHECK(lookup(&mh.g->mm, vmh->root_page_table, noncontig_va, &lv, w) == TINYNV_PT_PAGE);
	CHECK(lv == leaf_lv(&mh.g->mm) && pte_aperture(&mh.g->mm, w) == 2 &&
	      !pte_is_uncached(&mh.g->mm, w) && pte_addr(&mh.g->mm, w) == 0x21000000ull);
	lv = -1;
	CHECK(lookup(&mh.g->mm, vmh->root_page_table, noncontig_va + (1ull << 20), &lv, w) ==
	      TINYNV_PT_PAGE);
	CHECK(lv == leaf_lv(&mh.g->mm) && pte_aperture(&mh.g->mm, w) == 2 &&
	      !pte_is_uncached(&mh.g->mm, w) && pte_addr(&mh.g->mm, w) == 0x22000000ull);
	free(noncontig_pages);

	CHECK(tinynv_vk_vm_destroy(vmh) == TINYNV_OK);
	mock_gpu_fini(&mh);

	/* 3. Blackwell (MMU v3, 0xc96f): stays uncached until verified on hardware. */
	mock_gpu_t m3;
	mock_gpu_init(&m3, 3, 1);
	m3.g->dev.class_gpfifo = TINYNV_CLASS_GPFIFO_BLACKWELL;
	tinynv_vk_vm_t *vm3 = fake_vm(&m3);
	CHECK(tinynv_vk_vm_map_sysmem(vm3, va_cached, 0x1000ull, &page_a, 1, 0) == TINYNV_OK);
	CHECK(lookup(&m3.g->mm, vm3->root_page_table, va_cached, NULL, w) == TINYNV_PT_PAGE);
	CHECK(pte_aperture(&m3.g->mm, w) == 2 && pte_is_uncached(&m3.g->mm, w));
	CHECK(tinynv_vk_vm_destroy(vm3) == TINYNV_OK);
	mock_gpu_fini(&m3);
}

/* vk_emit_mirror_copies must drain the final NV90B5 DMA with SET_REFERENCE (pre-Hopper) or
 * NVC86F_WFI (Hopper+/Blackwell) before issuing NO_WFI cache invalidations on compute/3D. */
static void test_mirror_copies_wfi_tail(void)
{
	const tinynv_vk_mirror_copy_t copy = {
		.src_va = (128ull << 30),
		.dst_va = (192ull << 30),
		.size_bytes = 4096u,
	};

	/* 1. Pre-Hopper (Ampere/Ada 0xc56f): uses NVC56F_SET_REFERENCE (0x50) on subc 4. */
	mock_gpu_t ma;
	mock_gpu_init(&ma, 2, 1);
	ma.g->dev.class_gpfifo = TINYNV_CLASS_GPFIFO_AMPERE;
	tinynv_vk_vm_t *vma = fake_vm(&ma);
	tinynv_vk_chan_t *cha = fake_chan(&ma, vma, 0);
	cha->engines = TINYNV_VK_ENGINE_3D | TINYNV_VK_ENGINE_COMPUTE | TINYNV_VK_ENGINE_COPY;
	CHECK(tinynv_vk_submit_mirrors_nowait(cha, NULL, 0, &copy, 1, NULL, 0, NULL, 0) ==
	      TINYNV_OK);
	CHECK(cha->mirror_pos == 21u);
	const uint32_t *mwa = (const uint32_t *)cha->mirror_dma.va;
	CHECK(mwa[11] == ((2u << 28) | (1u << 16) | (4u << 13) | (NVC56F_SET_REFERENCE >> 2)));
	CHECK(mwa[12] == 0u);
	/* Compute + 3D shader cache invalidations must target GLOBAL_DATA|CONSTANT (0x1010) only. */
	CHECK(mwa[14] == 0x1010u);
	CHECK(mwa[18] == 0x1010u);
	CHECK(tinynv_vk_chan_close_nowait(cha) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vma) == TINYNV_OK);
	mock_gpu_fini(&ma);

	/* 2. Blackwell (0xc96f >= 0xc86f): uses NVC86F_WFI (0x78) on subc 4. */
	mock_gpu_t mb;
	mock_gpu_init(&mb, 3, 1);
	mb.g->dev.class_gpfifo = TINYNV_CLASS_GPFIFO_BLACKWELL;
	tinynv_vk_vm_t *vmb = fake_vm(&mb);
	tinynv_vk_chan_t *chb = fake_chan(&mb, vmb, 0);
	chb->engines = TINYNV_VK_ENGINE_3D | TINYNV_VK_ENGINE_COMPUTE | TINYNV_VK_ENGINE_COPY;
	CHECK(tinynv_vk_submit_mirrors_nowait(chb, NULL, 0, &copy, 1, NULL, 0, NULL, 0) ==
	      TINYNV_OK);
	CHECK(chb->mirror_pos == 21u);
	const uint32_t *mwb = (const uint32_t *)chb->mirror_dma.va;
	CHECK(mwb[11] == ((2u << 28) | (1u << 16) | (4u << 13) | (NVC86F_WFI >> 2)));
	CHECK(mwb[12] == 0u);
	CHECK(mwb[14] == 0x1010u);
	CHECK(mwb[18] == 0x1010u);
	CHECK(tinynv_vk_chan_close_nowait(chb) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vmb) == TINYNV_OK);
	mock_gpu_fini(&mb);
}

/* Fix 3: failed lazy vk_map_dma_at() for ch->mirror_dma must unmap partial PTEs before freeing
 * DMA, and must never call dma_free() if the MMU invalidate cannot be confirmed. */
static void test_mirror_dma_map_failure_cleanup(void)
{
	const tinynv_vk_mirror_copy_t copy = {
		.src_va = (128ull << 30),
		.dst_va = (192ull << 30),
		.size_bytes = 4096u,
	};

	/* 1. Partial map failure (pt_budget exhausted crossing a 2 MiB boundary): unmaps the
	 * partial PTEs cleanly, frees mirror_dma, leaves device unwedged and mirror_va unmapped. */
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);
	ch->engines = TINYNV_VK_ENGINE_3D | TINYNV_VK_ENGINE_COMPUTE | TINYNV_VK_ENGINE_COPY;
	const uint64_t slot_va = ch->fifo_va;
	/* slot_va is 1 MiB past a 2 MiB boundary; place mirror_va = fifo_va + 0x40000 so it
	 * straddles slot_va + 1 MiB (the next 2 MiB boundary). */
	ch->fifo_va = slot_va + (1ull << 20) - 0x60000ull;
	vm->pt_budget.limit = vm->pt_budget.tables;
	const uint32_t frees_before = m.hw.dma_frees;
	CHECK(tinynv_vk_submit_mirrors_nowait(ch, NULL, 0, &copy, 1, NULL, 0, NULL, 0) ==
	      TINYNV_ERR_OOM);
	CHECK(m.hw.dma_frees == frees_before + 1);
	CHECK(m.g->mm.wedged == 0);
	CHECK(ch->mirror_dma.va == NULL && ch->mirror_va == 0);
	expect_kind(&m.g->mm, vm->root_page_table, slot_va + (1ull << 20) - 0x20000ull,
	            TINYNV_PT_EMPTY, leaf_lv(&m.g->mm));
	ch->fifo_va = slot_va;
	vm->pt_budget.limit = TINYNV_VK_PT_BUDGET_TABLES;
	CHECK(tinynv_vk_chan_close_nowait(ch) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);

	/* 2. Unconfirmed MMU invalidate (stall = 1): leaves GPU-reachable DMA leaked instead of
	 * calling dma_free(), wedges device, accounts leaked_bytes, and does not double-free. */
	mock_gpu_t m2;
	mock_gpu_init(&m2, 2, 1);
	tinynv_vk_vm_t *vm2 = fake_vm(&m2);
	tinynv_vk_chan_t *ch2 = fake_chan(&m2, vm2, 0);
	ch2->engines = TINYNV_VK_ENGINE_3D | TINYNV_VK_ENGINE_COMPUTE | TINYNV_VK_ENGINE_COPY;
	const uint64_t leaked_before = m2.g->mm.leaked_bytes;
	const uint64_t leaked_n_before = m2.g->mm.leaked_n;
	const uint32_t frees_before2 = m2.hw.dma_frees;
	m2.hw.stall = 1;
	CHECK(tinynv_vk_submit_mirrors_nowait(ch2, NULL, 0, &copy, 1, NULL, 0, NULL, 0) ==
	      TINYNV_ERR_DRIVER);
	m2.hw.stall = 0;
	CHECK(m2.hw.dma_frees == frees_before2);
	CHECK(m2.g->mm.wedged == 1);
	CHECK(m2.g->mm.leaked_bytes >= leaked_before + (256ull << 10));
	CHECK(m2.g->mm.leaked_n == leaked_n_before + 1);
	CHECK(ch2->mirror_dma.va == NULL && ch2->mirror_va == 0);

	CHECK(tinynv_vk_chan_close_nowait(ch2) == TINYNV_OK);
	CHECK(m2.hw.dma_frees == frees_before2 + 1); /* scratch_dma only, not leaked mirror */
	CHECK(tinynv_vk_vm_destroy(vm2) == TINYNV_OK);
	mock_gpu_fini(&m2);
}

/* --- Page-table round trips. Every read or write of video memory is one message to a card behind Thunderbolt, so the
 * block counts the mock sees are the cost. The batched paths must produce the tree the faithful (oracle-mirroring)
 * paths do, in fewer of them. --- */

typedef struct {
	uint32_t rd, wr;
} blocks_t;

static blocks_t blocks_since(const mock_gpu_t *m, blocks_t from)
{
	return (blocks_t){m->hw.vram_rd_block_count - from.rd, m->hw.vram_wr_block_count - from.wr};
}

static blocks_t blocks_now(const mock_gpu_t *m)
{
	return (blocks_t){m->hw.vram_rd_block_count, m->hw.vram_wr_block_count};
}

/* Clearing new BOs, as every Vulkan allocation does: a scratch address in the driver's tree, a map, a clear, an
 * unmap. The scratch address is the same each time, so after the first cycle the tables are all there already and a
 * cycle should cost no look at what is mapped and no read per entry. Alternating 64 KiB (sixteen leaf entries under a
 * table) and 2 MiB (a whole table's worth when it descends into the one the small BO left) covers both shapes. */
static blocks_t bo_clear_cycles(int mmu_ver, int faithful, int cycles)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 0);
	tinynv_mm_t *mm = &m.g->mm;
	mock_clear_t mc = {0};
	tinynv_vk_clear_win_t win = clear_win_new(mm);
	const tinynv_vk_clear_t clear = {
		.zero = mock_clear_zero, .idle = mock_clear_idle, .arg = &mc, .win = &win};
	const uint64_t sizes[2] = {0x10000ull, 2ull << 20};
	blocks_t cost = {0, 0};
	WITH_FAITHFUL(faithful, {
		for (int i = 0; i < cycles + 2; i++) {
			const blocks_t before = blocks_now(&m);
			tinynv_vk_bo_t *bo = NULL;
			CHECK(tinynv_vk_bo_alloc_cleared(m.g, sizes[i & 1], 0, &clear, &bo) ==
			      TINYNV_OK);
			CHECK(mc.bytes == sizes[i & 1]);
			CHECK(tinynv_vk_bo_free(bo) == TINYNV_OK);
			if (i >= 2) { /* the first two cycles build the tables / window */
				const blocks_t d = blocks_since(&m, before);
				cost.rd += d.rd;
				cost.wr += d.wr;
			}
			/* Faithful mode maps and unmaps a temporary scratch VA; normal mode uses
			 * the persistent identity VRAM window in the private tree (zero page-table
			 * RPCs per clear), which the driver's own tree never holds. */
			if (faithful)
				expect_kind(mm, mm->root_page_table, mc.va, TINYNV_PT_EMPTY, -1);
			else
				expect_window_private(mm, &win, mc.va);
		}
	});
	clear_win_free(mm, &win);
	mock_gpu_fini(&m);
	return cost;
}

static void test_bo_clear_round_trips(int mmu_ver)
{
	const int cycles = 8;
	const blocks_t faithful = bo_clear_cycles(mmu_ver, 1, cycles);
	const blocks_t batched = bo_clear_cycles(mmu_ver, 0, cycles);
	fprintf(stderr,
	        "bo_clear v%d, %d cycles: faithful %u reads %u writes, identity %u reads %u "
	        "writes\n",
	        mmu_ver, cycles, faithful.rd, faithful.wr, batched.rd, batched.wr);
	/* Persistent identity VRAM window eliminates all steady-state page-table RPCs. */
	CHECK(batched.rd == 0u);
	CHECK(batched.wr == 0u);
	CHECK(faithful.rd > 100u && faithful.wr > 10u);
}

typedef struct {
	int calls;
	uint32_t last_nranges;
	uint64_t total_bytes;
} mock_zero_ranges_t;

static int mock_clear_zero_ranges(void *arg, const uint64_t *vas, const uint64_t *sizes,
                                  uint32_t nranges)
{
	mock_zero_ranges_t *mr = (mock_zero_ranges_t *)arg;
	mr->calls++;
	mr->last_nranges = nranges;
	mr->total_bytes = 0;
	for (uint32_t i = 0; i < nranges; i++) {
		CHECK(vas[i] != 0);
		mr->total_bytes += sizes[i];
	}
	return 0;
}

static int mock_clear_idle_ok(void *arg)
{
	(void)arg;
	return 0;
}

static void test_cmd_zero_and_window_multi_range(void)
{
	/* 1. Verify NV90B5/NVC6B5 hardware constant-zero fill command encoding. */
	uint32_t buf[64];
	tinynv_cmdbuf_t cb = {.words = buf, .n = 0, .cap = 64};
	CHECK(tinynv_cmd_zero_setup(&cb) == 0);
	CHECK(cb.n == 7u);
	CHECK(buf[1] == 0u);
	CHECK(buf[3] == NVC6B5_REMAP_COMPONENTS_CONST_A_U32);
	CHECK(buf[5] == (1u << 15) * 4u && buf[6] == (1u << 15) * 4u);

	/* 64 KiB -> 1D single chunk (width=16384, height=1, NON_PIPELINED|FLUSH|REMAP). */
	CHECK(tinynv_cmd_zero_range(&cb, 0x1234560000ull, 65536u, 1) == 0);
	CHECK(cb.n == 15u);
	CHECK(buf[8] == 0x12u && buf[9] == 0x34560000u);
	CHECK(buf[11] == 16384u && buf[12] == 1u);
	CHECK((buf[14] & (1u << NVC6B5_LAUNCH_DMA_REMAP_ENABLE_LO)) != 0);
	CHECK((buf[14] & (1u << NVC6B5_LAUNCH_DMA_MULTI_LINE_ENABLE_LO)) == 0);
	CHECK((buf[14] & (1u << NVC6B5_LAUNCH_DMA_FLUSH_ENABLE_LO)) != 0);

	/* 2 MiB -> 2D single chunk (width=32768, height=16, MULTI_LINE|PIPELINED|REMAP). */
	cb.n = 0;
	CHECK(tinynv_cmd_zero_range(&cb, 0x20000000ull, 2ull << 20, 0) == 0);
	CHECK(cb.n == 8u);
	CHECK(buf[4] == 32768u && buf[5] == 16u);
	CHECK((buf[7] & (1u << NVC6B5_LAUNCH_DMA_MULTI_LINE_ENABLE_LO)) != 0);
	CHECK((buf[7] & (1u << NVC6B5_LAUNCH_DMA_FLUSH_ENABLE_LO)) == 0);

	/* 200 KiB -> 2 chunks: 128 KiB (height=1, PIPELINED) + 72 KiB (height=1, FLUSH). */
	cb.n = 0;
	CHECK(tinynv_cmd_zero_range(&cb, 0x30000000ull, 200u * 1024u, 1) == 0);
	CHECK(cb.n == 16u);
	CHECK(buf[4] == 32768u && buf[5] == 1u);
	CHECK(buf[12] == 18432u && buf[13] == 1u);
	CHECK((buf[7] & (1u << NVC6B5_LAUNCH_DMA_FLUSH_ENABLE_LO)) == 0);
	CHECK((buf[15] & (1u << NVC6B5_LAUNCH_DMA_FLUSH_ENABLE_LO)) != 0);

	/* Zero and non-4B-aligned sizes or destinations rejected. */
	CHECK(tinynv_cmd_zero_range(&cb, 0x30000000ull, 0u, 1) != 0);
	CHECK(tinynv_cmd_zero_range(&cb, 0x30000000ull, 6u, 1) != 0);
	CHECK(tinynv_cmd_zero_range(&cb, 0x30000002ull, 8u, 1) != 0);
	CHECK(tinynv_cmd_zero_range(&cb, 0x30000004ull, 8u, 1) == 0);

	/* 2. Fragmented multi-range BO clears in a single zero_ranges call with 0 BAR1 RPCs. */
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	mock_zero_ranges_t mr = {0};
	tinynv_vk_clear_win_t win = clear_win_new(&m.g->mm);
	const tinynv_vk_clear_t clear = {.zero = NULL,
	                                 .zero_ranges = mock_clear_zero_ranges,
	                                 .idle = mock_clear_idle_ok,
	                                 .arg = &mr,
	                                 .win = &win};
	/* Warm the identity window once, then fragment VRAM into disjoint 2 MiB chunks. */
	tinynv_vk_bo_t *warm = NULL;
	CHECK(tinynv_vk_bo_alloc_cleared(m.g, 0x10000ull, 0, &clear, &warm) == TINYNV_OK);
	CHECK(tinynv_vk_bo_free(warm) == TINYNV_OK);
	/* The window is in the private tree and nowhere in the driver's. */
	CHECK(win.size == m.g->mm.pa.size);
	expect_window_private(&m.g->mm, &win, win.va);
	expect_window_private(&m.g->mm, &win, win.va + win.size - 0x1000ull);

	tinynv_vk_bo_t *a = NULL, *b = NULL, *c = NULL, *d = NULL;
	CHECK(tinynv_vk_bo_alloc_cleared(m.g, 2ull << 20, 0, &clear, &a) == TINYNV_OK);
	CHECK(tinynv_vk_bo_alloc_cleared(m.g, 2ull << 20, 0, &clear, &b) == TINYNV_OK);
	CHECK(tinynv_vk_bo_alloc_cleared(m.g, 2ull << 20, 0, &clear, &c) == TINYNV_OK);
	CHECK(tinynv_vk_bo_free(a) == TINYNV_OK);
	CHECK(tinynv_vk_bo_free(c) == TINYNV_OK);

	mr.calls = 0;
	const blocks_t before = blocks_now(&m);
	CHECK(tinynv_vk_bo_alloc_cleared(m.g, 4ull << 20, 0, &clear, &d) == TINYNV_OK);
	const blocks_t delta = blocks_since(&m, before);
	CHECK(delta.rd == 0u && delta.wr == 0u);
	CHECK(mr.calls == 1);
	CHECK(mr.last_nranges == (uint32_t)d->nranges);
	CHECK(mr.total_bytes == (4ull << 20));
	CHECK(tinynv_vk_bo_free(b) == TINYNV_OK);
	CHECK(tinynv_vk_bo_free(d) == TINYNV_OK);
	CHECK(tinynv_vk_clear_win_unmap(&m.g->mm, &win) == TINYNV_OK);
	CHECK(win.size == 0);
	expect_kind(&m.g->mm, win.root_pt,
	            (512ull << 20) + (m.g->mm.pa.base & ((512ull << 20) - 1ull)), TINYNV_PT_EMPTY,
	            -1);
	clear_win_free(&m.g->mm, &win);
	mock_gpu_fini(&m);
}

/* Changing a range that spans several entries of a table reads them together. Four 2 MiB pages under one parent,
 * unmapped, remapped and made sparse: the dual level costs one read for the four, not two each. */
static blocks_t apply_cycles(int mmu_ver, int faithful)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 1);
	tinynv_mm_t *mm = &m.g->mm;
	uint64_t root = tinynv_mm_vm_root_alloc(mm);
	tinynv_pt_budget_t b = {.limit = 64};
	const uint64_t two_mib = 2ull << 20, va = 8ull << 20, pa = 16ull << 20, size = 4 * two_mib;
	tinynv_paddr_range_t r = {.paddr = pa, .size = size};
	blocks_t cost = {0, 0};
	WITH_FAITHFUL(faithful, {
		/* the tables exist first, so what follows is only the entries */
		CHECK(tinynv_mm_map_range_ext(mm, root, va, size, &r, 1, 0, TINYNV_PTE_KIND_GENERIC,
		                              1, &b) == 0);
		blocks_t before = blocks_now(&m), d;

		CHECK(tinynv_mm_unmap_range(mm, root, va, size, &b) == 0);
		d = blocks_since(&m, before);
		cost.rd += d.rd, cost.wr += d.wr;
		for (int i = 0; i < 4; i++)
			expect_kind(mm, root, va + (uint64_t)i * two_mib, TINYNV_PT_EMPTY, -1);

		before = blocks_now(&m);
		CHECK(tinynv_mm_map_range_ext(mm, root, va, size, &r, 1, 0, TINYNV_PTE_KIND_GENERIC,
		                              1, &b) == 0);
		d = blocks_since(&m, before);
		cost.rd += d.rd, cost.wr += d.wr;
		for (int i = 0; i < 4; i++)
			expect_page(mm, root, va + (uint64_t)i * two_mib,
			            pa + (uint64_t)i * two_mib, dual_lv(mm));

		before = blocks_now(&m);
		CHECK(tinynv_mm_map_sparse(mm, root, va, size, &b) == 0);
		d = blocks_since(&m, before);
		cost.rd += d.rd, cost.wr += d.wr;
		for (int i = 0; i < 4; i++)
			expect_kind(mm, root, va + (uint64_t)i * two_mib, TINYNV_PT_SPARSE, -1);
	});
	CHECK(tinynv_mm_unmap_all(mm, root, &b) == 0);
	tinynv_mm_vm_root_free(mm, root);
	mock_gpu_fini(&m);
	return cost;
}

static void test_apply_round_trips(int mmu_ver)
{
	const blocks_t faithful = apply_cycles(mmu_ver, 1);
	const blocks_t batched = apply_cycles(mmu_ver, 0);
	fprintf(stderr, "apply v%d: faithful %u reads %u writes, batched %u reads %u writes\n",
	        mmu_ver, faithful.rd, faithful.wr, batched.rd, batched.wr);
	CHECK(batched.rd < faithful.rd);
	CHECK(batched.wr == faithful.wr); /* writes of 128 bit entries stay two ordered ones each */
}

/* What map_range says when it meets something, in a tree prepared one way or another. */
typedef struct {
	int rc;
	char msg[256];
	uint64_t va;
	int lv;
	int idx;
	uint64_t entry;
} clash_t;

enum {
	CLASH_LEAF,
	CLASH_HUGE_ALIGNED,
	CLASH_HUGE_UNALIGNED,
	CLASH_UNDER_TABLE,
	CLASH_TOP_PAGE,
	CLASH_STALE_TABLE
};

static const uint64_t CLASH_BASE = 0x40000000ull;

/* The mapping that should collide, and where the thing it collides with is. */
static clash_t run_clash(int mmu_ver, int faithful, int sc)
{
	clash_t out = {0};
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 1);
	tinynv_mm_t *mm = &m.g->mm;
	const uint64_t two_mib = 2ull << 20, huge = mm->pte_covers[mm->levels - 3];
	uint64_t root = tinynv_mm_vm_root_alloc(mm);
	uint64_t at = CLASH_BASE, size = 0x10000ull, hit = 0, pa = 0x4000000ull;
	tinynv_paddr_range_t held = {.paddr = 0x2000000ull, .size = 0x1000ull}, r;
	WITH_FAITHFUL(faithful, {
		switch (sc) {
		case CLASH_LEAF:
			hit = CLASH_BASE + 0x5000ull;
			CHECK(tinynv_mm_map_range(mm, root, hit, 0x1000ull, &held, 1, 0) == 0);
			break;
		case CLASH_HUGE_ALIGNED:
		case CLASH_HUGE_UNALIGNED:
			hit = CLASH_BASE + two_mib;
			held = (tinynv_paddr_range_t){.paddr = 8ull << 20, .size = two_mib};
			CHECK(tinynv_mm_map_range(mm, root, hit, two_mib, &held, 1, 0) == 0);
			at = sc == CLASH_HUGE_ALIGNED ? CLASH_BASE : CLASH_BASE + 0x1000ull;
			size = 3 * two_mib - (at - CLASH_BASE);
			break;
		case CLASH_UNDER_TABLE:
			hit = CLASH_BASE + 0x1f000ull;
			CHECK(tinynv_mm_map_range(mm, root, hit, 0x1000ull, &held, 1, 0) == 0);
			size = two_mib;
			pa = 8ull << 20;
			break;
		case CLASH_TOP_PAGE:
			hit = CLASH_BASE + 0x123000ull;
			held = (tinynv_paddr_range_t){.paddr = huge, .size = huge};
			CHECK(tinynv_mm_map_range(mm, root, CLASH_BASE, huge, &held, 1, 0) == 0);
			at = hit;
			size = 0x1000ull;
			break;
		case CLASH_STALE_TABLE: {
			/* a table an earlier mapping left behind describes nothing: the driver's tree keeps them */
			uint64_t va = tinynv_mm_alloc_va(mm, two_mib, two_mib);
			CHECK(va != TINYNV_BAD_ADDR);
			CHECK(tinynv_mm_map_range(mm, mm->root_page_table, va + 0x1000ull,
			                          0x1000ull, &held, 1, 0) == 0);
			CHECK(tinynv_mm_unmap_range(mm, mm->root_page_table, va + 0x1000ull,
			                            0x1000ull, NULL) == 0);
			root = mm->root_page_table;
			at = va;
			size = two_mib;
			pa = 8ull << 20;
			break;
		}
		}
		r = (tinynv_paddr_range_t){.paddr = pa, .size = size};
		out.rc = tinynv_mm_map_range(mm, root, at, size, &r, 1, 0);
		snprintf(out.msg, sizeof(out.msg), "%s", tinynv_last_error());
		if (sc != CLASH_STALE_TABLE) {
			out.va = hit;
			uint64_t w[2];
			CHECK(lookup(mm, root, hit, &out.lv, w) == TINYNV_PT_PAGE);
			out.entry = w[0];
			out.idx = (int)(((hit - mm->va_base) / mm->pte_covers[out.lv]) %
			                mm->pte_cnt[out.lv]);
		} else {
			/* the driver's tree keeps its tables, so a mapping lands in the one left there - except in a replay,
			 * which writes the page over it as the recording does */
			if (faithful)
				expect_page(mm, root, at + size - 0x1000ull, pa, dual_lv(mm));
			else
				expect_page(mm, root, at + size - 0x1000ull, pa + size - 0x1000ull,
				            leaf_lv(mm));
		}
	});
	mock_gpu_fini(&m);
	return out;
}

static void expect_clash(const clash_t *c, const char *what)
{
	char want[160];
	snprintf(want, sizeof(want), "%#llx is already mapped by level %d entry %d = %#llx",
	         (unsigned long long)c->va, c->lv, c->idx, (unsigned long long)c->entry);
	if (c->rc == 0 || !strstr(c->msg, want))
		fprintf(stderr, "%s: rc %d, said \"%s\", wanted \"%s\"\n", what, c->rc, c->msg,
		        want);
	CHECK(c->rc != 0);
	CHECK(strstr(c->msg, want) != NULL);
}

/* The look that decides whether a range is free names the exact address, level, index and entry it met - a leaf page,
 * a 2 MiB page next to empty entries, a page under a table, a page at a level above the 2 MiB one - and a table that
 * describes nothing is not a collision. Where the range starts on an entry boundary the answer is the one the faithful
 * walk gives, word for word. */
static void test_range_collision_reporting(int mmu_ver)
{
	for (int sc = CLASH_LEAF; sc <= CLASH_TOP_PAGE; sc++) {
		const clash_t fast = run_clash(mmu_ver, 0, sc);
		expect_clash(&fast, "batched");
		if (sc != CLASH_HUGE_UNALIGNED) {
			const clash_t slow = run_clash(mmu_ver, 1, sc);
			expect_clash(&slow, "faithful");
			CHECK(strcmp(fast.msg, slow.msg) == 0);
		}
	}
	/* The faithful walk's address for an entry past the first is shifted by where the range started, naming an address
	 * that is not the entry's; the batched look names the first address the entry holds inside the range. */
	const clash_t unaligned = run_clash(mmu_ver, 0, CLASH_HUGE_UNALIGNED);
	CHECK(unaligned.va == CLASH_BASE + (2ull << 20));
	CHECK(unaligned.lv == (mmu_ver == 2 ? 3 : 4));
	const clash_t stale_fast = run_clash(mmu_ver, 0, CLASH_STALE_TABLE);
	const clash_t stale_slow = run_clash(mmu_ver, 1, CLASH_STALE_TABLE);
	CHECK(stale_fast.rc == 0 && stale_slow.rc == 0);
}

/* A run of entries at one level: what is written, and how many messages it takes. */
typedef struct {
	blocks_t cost;
	uint64_t w0[16], w1[16];
	uint32_t wr_n;
	uint64_t wr_off[64];
} run_t;

static run_t map_run(int mmu_ver, int faithful, uint64_t va, const tinynv_paddr_range_t *r, int nr,
                     uint32_t flags, int level_back, uint64_t probe_pages)
{
	run_t out = {0};
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 1);
	tinynv_mm_t *mm = &m.g->mm;
	uint64_t root = tinynv_mm_vm_root_alloc(mm), size = 0;
	for (int i = 0; i < nr; i++)
		size += r[i].size;
	WITH_FAITHFUL(faithful, {
		/* the tables first, so that what is counted is the entries */
		tinynv_paddr_range_t one = {.paddr = 0x1000000ull, .size = 0x1000ull};
		CHECK(tinynv_mm_map_range(mm, root, va + size, 0x1000ull, &one, 1, 0) == 0);
		CHECK(tinynv_mm_unmap_range(mm, root, va + size, 0x1000ull, NULL) == 0);
		m.hw.wr_off_n = 0;
		const blocks_t before = blocks_now(&m);
		CHECK(tinynv_mm_map_range_ext(mm, root, va, size, r, nr, flags, 0x6, 0, NULL) == 0);
		out.cost = blocks_since(&m, before);
		out.wr_n = m.hw.wr_off_n;
		memcpy(out.wr_off, m.hw.wr_off, sizeof(out.wr_off));
		for (uint64_t i = 0; i < probe_pages; i++) {
			int lv;
			uint64_t w[2];
			CHECK(lookup(mm, root, va + i * mm->pte_covers[mm->levels - level_back],
			             &lv, w) == TINYNV_PT_PAGE);
			CHECK(lv == mm->levels - level_back);
			out.w0[i] = w[0];
			out.w1[i] = w[1];
		}
	});
	mock_gpu_fini(&m);
	return out;
}

/* Entries side by side at a level of single-word entries are one write for the run; the entries themselves, every
 * field of them, are the ones the entry-at-a-time path writes, and 128 bit entries keep their two ordered writes. */
static void test_run_writes_are_identical(int mmu_ver)
{
	const uint64_t va = 0x40000000ull;

	/* 16 leaf entries from two physical pieces: two runs, two writes instead of sixteen */
	const tinynv_paddr_range_t leaf[2] = {{.paddr = 0x1000000ull, .size = 0x8000ull},
	                                      {.paddr = 0x3000000ull, .size = 0x8000ull}};
	for (uint32_t flags = 0; flags <= (TINYNV_PTE_SYSMEM | TINYNV_PTE_UNCACHED); flags += 1) {
		const run_t slow = map_run(mmu_ver, 1, va, leaf, 2, flags, 1, 16);
		const run_t fast = map_run(mmu_ver, 0, va, leaf, 2, flags, 1, 16);
		CHECK(slow.cost.wr == 16 && fast.cost.wr == 2);
		CHECK(memcmp(slow.w0, fast.w0, sizeof(slow.w0)) == 0);
		CHECK(memcmp(slow.w1, fast.w1, sizeof(slow.w1)) == 0);
	}

	/* four 2 MiB pages under one parent: 128 bit entries, each its own two writes, first half then the half that
	 * carries the valid bit, in address order, in both modes */
	const tinynv_paddr_range_t dual = {.paddr = 16ull << 20, .size = 4 * (2ull << 20)};
	const run_t slow = map_run(mmu_ver, 1, va, &dual, 1, 0, 2, 4);
	const run_t fast = map_run(mmu_ver, 0, va, &dual, 1, 0, 2, 4);
	CHECK(slow.cost.wr == 8 && fast.cost.wr == 8);
	CHECK(slow.wr_n == 8 && fast.wr_n == 8);
	CHECK(memcmp(slow.wr_off, fast.wr_off, 8 * sizeof(uint64_t)) == 0);
	for (int i = 0; i < 4; i++) {
		CHECK(fast.wr_off[2 * i + 1] == fast.wr_off[2 * i] + 8);
		if (i)
			CHECK(fast.wr_off[2 * i] == fast.wr_off[2 * i - 2] + 16);
	}
	CHECK(memcmp(slow.w0, fast.w0, sizeof(slow.w0)) == 0);
	CHECK(memcmp(slow.w1, fast.w1, sizeof(slow.w1)) == 0);

	/* two pages one level above the 2 MiB one: single-word entries again, so one write instead of two */
	const tinynv_paddr_range_t top = {.paddr = 1ull << 30, .size = 2ull << 29};
	const run_t top_slow = map_run(mmu_ver, 1, va, &top, 1, 0, 3, 2);
	const run_t top_fast = map_run(mmu_ver, 0, va, &top, 1, 0, 3, 2);
	CHECK(top_slow.cost.wr == 2 && top_fast.cost.wr == 1);
	CHECK(memcmp(top_slow.w0, top_fast.w0, sizeof(top_slow.w0)) == 0);
	CHECK(memcmp(top_slow.w1, top_fast.w1, sizeof(top_slow.w1)) == 0);
	fprintf(stderr, "run writes v%d: leaf %u -> %u, dual %u -> %u, top %u -> %u block writes\n",
	        mmu_ver, 16u, 2u, slow.cost.wr, fast.cost.wr, top_slow.cost.wr, top_fast.cost.wr);
}

/* --- Mock GSP command/status ring responder for Vulkan 0x83de fault decoding tests --- */

typedef struct {
	uint8_t *qmem;
	size_t qmem_size;
	tinynv_gsp_t *gsp;
	uint32_t want_client;
	uint32_t want_device;
	uint32_t want_3d_obj;
	uint32_t want_channel;
	uint32_t alloc_count;
	uint32_t alloc_dbg_handle;
	uint32_t sm_ctrl_count;
	uint32_t mmu_ctrl_count;
	uint32_t free_dbg_count;
	uint32_t free_other_count;
	uint32_t fault_type0;
	int empty_debugger_reply;
	int truncate_free_reply;
	uint32_t fail_free_handle; /* a FREE of this handle is refused */
	uint32_t last_num_sms;
	uint32_t q_rd_block_count;
	/* Optional delayed event injection on stat_q writePtr polling (for live retry-loop test). */
	uint32_t delayed_wp_reads;
	uint32_t delayed_trigger_at;
	int delayed_armed;
	tinynv_rc_triggered_t delayed_rce;
} mock_gsp_fault_t;

static void mock_gsp_stat_push(mock_gsp_fault_t *mg, uint32_t func, const void *payload,
                               size_t len);

static uint32_t mock_gsp_q_rd32(tinynv_mmio_t *m, uint64_t off)
{
	mock_gsp_fault_t *mg = (mock_gsp_fault_t *)m->ctx;
	CHECK(off + 4 <= mg->qmem_size);
	if (mg->delayed_armed &&
	    off == mg->gsp->stat_q.base + offsetof(tinynv_msgq_tx_header_t, writePtr)) {
		mg->delayed_wp_reads++;
		if (mg->delayed_wp_reads >= mg->delayed_trigger_at) {
			mg->delayed_armed = 0;
			mock_gsp_stat_push(mg, TINYNV_MSG_EVENT_RC_TRIGGERED, &mg->delayed_rce,
			                   sizeof(mg->delayed_rce));
		}
	}
	uint32_t v = 0;
	memcpy(&v, mg->qmem + off, 4);
	return v;
}

static void mock_gsp_q_wr32(tinynv_mmio_t *m, uint64_t off, uint32_t v)
{
	mock_gsp_fault_t *mg = (mock_gsp_fault_t *)m->ctx;
	CHECK(off + 4 <= mg->qmem_size);
	memcpy(mg->qmem + off, &v, 4);
}

static void mock_gsp_q_rd_block(tinynv_mmio_t *m, uint64_t off, void *dst, size_t n)
{
	mock_gsp_fault_t *mg = (mock_gsp_fault_t *)m->ctx;
	CHECK(off + n <= mg->qmem_size);
	mg->q_rd_block_count++;
	memcpy(dst, mg->qmem + off, n);
}

static void mock_gsp_q_wr_block(tinynv_mmio_t *m, uint64_t off, const void *src, size_t n)
{
	mock_gsp_fault_t *mg = (mock_gsp_fault_t *)m->ctx;
	CHECK(off + n <= mg->qmem_size);
	memcpy(mg->qmem + off, src, n);
}

static void mock_gsp_stat_push(mock_gsp_fault_t *mg, uint32_t func, const void *payload, size_t len)
{
	tinynv_rpcq_t *sq = &mg->gsp->stat_q;
	const uint32_t msg_sz = sq->tx.msgSize;
	const uint32_t msg_cnt = sq->tx.msgCount;
	const uint64_t ring_len = (uint64_t)msg_sz * msg_cnt;
	const size_t hdrs = sizeof(tinynv_msg_element_t) + sizeof(tinynv_msg_header_t);
	const uint32_t elems = (uint32_t)((len + hdrs + msg_sz - 1u) / msg_sz);
	const size_t total = (size_t)elems * msg_sz;

	uint8_t *rec = calloc(1, total);
	CHECK(rec != NULL);
	tinynv_msg_element_t *eh = (tinynv_msg_element_t *)rec;
	eh->elemCount = elems;
	tinynv_msg_header_t *mh = (tinynv_msg_header_t *)(rec + sizeof(tinynv_msg_element_t));
	mh->header_version = TINYNV_MSG_HEADER_VERSION;
	mh->signature = TINYNV_MSG_SIGNATURE_VALID;
	mh->function = func;
	mh->length = (uint32_t)(len + sizeof(tinynv_msg_header_t));
	if (len > 0 && payload)
		memcpy(rec + hdrs, payload, len);

	uint32_t wp = 0;
	memcpy(&wp, mg->qmem + sq->base + offsetof(tinynv_msgq_tx_header_t, writePtr), 4);
	const uint64_t off = (uint64_t)wp * msg_sz;
	size_t first = (size_t)(ring_len - off);
	if (first > total)
		first = total;
	memcpy(mg->qmem + sq->entries + off, rec, first);
	if (first < total)
		memcpy(mg->qmem + sq->entries, rec + first, total - first);
	wp = (wp + elems) % msg_cnt;
	memcpy(mg->qmem + sq->base + offsetof(tinynv_msgq_tx_header_t, writePtr), &wp, 4);
	free(rec);
}

static void mock_gsp_stat_push_raw(mock_gsp_fault_t *mg, uint32_t func, uint32_t raw_mh_len,
                                   uint8_t pad_byte)
{
	tinynv_rpcq_t *sq = &mg->gsp->stat_q;
	const uint32_t msg_sz = sq->tx.msgSize;
	const uint32_t msg_cnt = sq->tx.msgCount;
	uint8_t *slot = malloc(msg_sz);
	CHECK(slot != NULL);
	memset(slot, pad_byte, msg_sz);
	tinynv_msg_element_t *eh = (tinynv_msg_element_t *)slot;
	memset(eh, 0, sizeof(*eh));
	eh->elemCount = 1u;
	tinynv_msg_header_t *mh = (tinynv_msg_header_t *)(slot + sizeof(tinynv_msg_element_t));
	memset(mh, 0, sizeof(*mh));
	mh->header_version = TINYNV_MSG_HEADER_VERSION;
	mh->signature = TINYNV_MSG_SIGNATURE_VALID;
	mh->function = func;
	mh->length = raw_mh_len;

	uint32_t wp = 0;
	memcpy(&wp, mg->qmem + sq->base + offsetof(tinynv_msgq_tx_header_t, writePtr), 4);
	memcpy(mg->qmem + sq->entries + (uint64_t)wp * msg_sz, slot, msg_sz);
	wp = (wp + 1u) % msg_cnt;
	memcpy(mg->qmem + sq->base + offsetof(tinynv_msgq_tx_header_t, writePtr), &wp, 4);
	free(slot);
}

static void mock_gsp_handle_cmd(mock_gsp_fault_t *mg)
{
	tinynv_rpcq_t *cq = &mg->gsp->cmd_q;
	const uint32_t msg_sz = cq->tx.msgSize;
	const uint32_t msg_cnt = cq->tx.msgCount;
	const uint64_t ring_len = (uint64_t)msg_sz * msg_cnt;

	uint32_t rp = 0, wp = 0;
	memcpy(&rp, mg->qmem + cq->rx_off, 4);
	memcpy(&wp, mg->qmem + cq->base + offsetof(tinynv_msgq_tx_header_t, writePtr), 4);
	while (rp != wp) {
		const uint64_t slot_off = (uint64_t)rp * msg_sz;
		tinynv_msg_header_t mh;
		memcpy(&mh, mg->qmem + cq->entries + slot_off + sizeof(tinynv_msg_element_t),
		       sizeof(mh));
		const uint32_t plen = mh.length > sizeof(tinynv_msg_header_t)
		                              ? mh.length - (uint32_t)sizeof(tinynv_msg_header_t)
		                              : 0u;
		uint8_t *buf = calloc(1, plen ? plen : 1u);
		CHECK(buf != NULL);
		if (plen > 0) {
			uint64_t doff = (slot_off + sizeof(tinynv_msg_element_t) +
			                 sizeof(tinynv_msg_header_t)) %
			                ring_len;
			size_t first = (size_t)(ring_len - doff);
			if (first > plen)
				first = plen;
			memcpy(buf, mg->qmem + cq->entries + doff, first);
			if (first < plen)
				memcpy(buf + first, mg->qmem + cq->entries, plen - first);
		}
		const uint32_t slots = (uint32_t)(((uint64_t)mh.length +
		                                   sizeof(tinynv_msg_element_t) + msg_sz - 1u) /
		                                  msg_sz);
		rp = (rp + (slots ? slots : 1u)) % msg_cnt;
		memcpy(mg->qmem + cq->rx_off, &rp, 4);

		if (mh.function == TINYNV_MSG_FUNCTION_GSP_RM_ALLOC) {
			CHECK(plen >=
			      sizeof(tinynv_rpc_rm_alloc_t) + sizeof(tinynv_debugger_alloc_t));
			tinynv_rpc_rm_alloc_t a;
			tinynv_debugger_alloc_t d;
			memcpy(&a, buf, sizeof(a));
			memcpy(&d, buf + sizeof(a), sizeof(d));
			CHECK(a.hClass == TINYNV_CLASS_DEBUGGER);
			CHECK(a.hClient == mg->want_client);
			CHECK(a.hParent == mg->want_device);
			CHECK(d.hAppClient == mg->want_client);
			CHECK(d.hClass3dObject == mg->want_3d_obj);
			a.status = 0;
			mg->alloc_count++;
			mg->alloc_dbg_handle = a.hObject;
			memcpy(buf, &a, sizeof(a));
			mock_gsp_stat_push(mg, mh.function, buf, plen);
		} else if (mh.function == TINYNV_MSG_FUNCTION_GSP_RM_CONTROL) {
			CHECK(plen >= sizeof(tinynv_rpc_rm_control_t));
			tinynv_rpc_rm_control_t c;
			memcpy(&c, buf, sizeof(c));
			CHECK(c.hClient == mg->want_client);
			CHECK(c.hObject == mg->alloc_dbg_handle);
			c.status = 0;
			if (c.cmd == TINYNV_CTRL_CMD_DEBUG_READ_ALL_SM_ERROR_STATES) {
				CHECK(plen >= sizeof(c) + sizeof(tinynv_sm_error_states_t));
				tinynv_sm_error_states_t *st = calloc(1, sizeof(*st));
				CHECK(st != NULL);
				memcpy(st, buf + sizeof(c), sizeof(*st));
				CHECK(st->hTargetChannel == mg->want_channel);
				mg->last_num_sms = st->numSMsToRead;
				if (!mg->empty_debugger_reply) {
					st->mmuFault.valid = 1;
					st->mmuFault.faultInfo = 0x1234abcdu;
					st->smErrorStateArray[5].hwwGlobalEsr = 0x400u;
					st->smErrorStateArray[5].hwwWarpEsr = 0x10u;
					st->smErrorStateArray[5].hwwWarpEsrPc64 = 0x7000123400ull;
					st->smErrorStateArray[5].hwwEsrAddr = 0x3000008000ull;
					st->smErrorStateArray[7].hwwGlobalEsr = 0x200u;
				}
				mg->sm_ctrl_count++;
				memcpy(buf, &c, sizeof(c));
				memcpy(buf + sizeof(c), st, sizeof(*st));
				free(st);
				mock_gsp_stat_push(mg, mh.function, buf, plen);
			} else if (c.cmd == TINYNV_CTRL_CMD_DEBUG_READ_MMU_FAULT_INFO) {
				CHECK(plen >= sizeof(c) + sizeof(tinynv_mmu_fault_info_t));
				tinynv_mmu_fault_info_t info;
				memset(&info, 0, sizeof(info));
				if (!mg->empty_debugger_reply) {
					info.count = 2;
					info.mmuFaultInfoList[0].faultAddress = 0x3000004000ull;
					info.mmuFaultInfoList[0].faultType = mg->fault_type0;
					info.mmuFaultInfoList[0].accessType =
						TINYNV_PFAULT_ACCESS_READ;
					info.mmuFaultInfoList[1].faultAddress = 0x0010000000ull;
					info.mmuFaultInfoList[1].faultType = TINYNV_PFAULT_TYPE_PTE;
					info.mmuFaultInfoList[1].accessType =
						TINYNV_PFAULT_ACCESS_WRITE;
				}
				mg->mmu_ctrl_count++;
				memcpy(buf, &c, sizeof(c));
				memcpy(buf + sizeof(c), &info, sizeof(info));
				mock_gsp_stat_push(mg, mh.function, buf, plen);
			} else {
				CHECK(0 && "unexpected RM control cmd");
			}
		} else if (mh.function == TINYNV_MSG_FUNCTION_FREE) {
			CHECK(plen >= sizeof(tinynv_rm_free_t));
			tinynv_rm_free_t fr;
			memcpy(&fr, buf, sizeof(fr));
			fr.status = 0;
			if (mg->fail_free_handle && fr.hObjectOld == mg->fail_free_handle)
				fr.status = 0x1fu;
			if (fr.hObjectOld == mg->alloc_dbg_handle && mg->alloc_dbg_handle != 0)
				mg->free_dbg_count++;
			else
				mg->free_other_count++;
			memcpy(buf, &fr, sizeof(fr));
			if (mg->truncate_free_reply)
				mock_gsp_stat_push_raw(mg, mh.function,
				                       (uint32_t)sizeof(tinynv_msg_header_t),
				                       0xeeu);
			else
				mock_gsp_stat_push(mg, mh.function, buf, plen);
		}
		free(buf);
	}
}

static mock_gsp_fault_t *g_active_mock_gsp;

static void mock_gsp_mmio_wr32(tinynv_mmio_t *m, uint64_t off, uint32_t v)
{
	mmu_mock_mmio_wr32(m, off, v);
	if (off == NV_PGSP_QUEUE_HEAD(0) && g_active_mock_gsp)
		mock_gsp_handle_cmd(g_active_mock_gsp);
}

static void setup_mock_gsp_queues(mock_gpu_t *m, mock_gsp_fault_t *mg, uint32_t stat_start_slot)
{
	memset(mg, 0, sizeof(*mg));
	const uint32_t msg_sz = 0x1000u;
	const uint32_t msg_cnt = 16u;
	const uint64_t q_bytes = (uint64_t)(msg_cnt + 1u) * msg_sz;
	mg->qmem_size = (size_t)(2u * q_bytes);
	mg->qmem = calloc(1, mg->qmem_size);
	CHECK(mg->qmem != NULL);
	mg->gsp = &m->g->gsp;

	tinynv_gsp_t *gsp = &m->g->gsp;
	gsp->next_handle = 0xcf000100u;
	gsp->queues.view.ctx = mg;
	gsp->queues.view.size = mg->qmem_size;
	gsp->queues.view.rd32 = mock_gsp_q_rd32;
	gsp->queues.view.wr32 = mock_gsp_q_wr32;
	gsp->queues.view.rd_block = mock_gsp_q_rd_block;
	gsp->queues.view.wr_block = mock_gsp_q_wr_block;

	gsp->cmd_q.base = 0;
	gsp->cmd_q.entries = msg_sz;
	gsp->cmd_q.tx.msgSize = msg_sz;
	gsp->cmd_q.tx.msgCount = msg_cnt;
	gsp->cmd_q.tx.entryOff = msg_sz;
	gsp->cmd_q.rx_off = q_bytes + sizeof(tinynv_msgq_tx_header_t);

	gsp->stat_q.base = q_bytes;
	gsp->stat_q.entries = q_bytes + msg_sz;
	gsp->stat_q.tx.msgSize = msg_sz;
	gsp->stat_q.tx.msgCount = msg_cnt;
	gsp->stat_q.tx.entryOff = msg_sz;
	gsp->stat_q.rx_off = sizeof(tinynv_msgq_tx_header_t);

	/* Start stat_q near the end of the ring so multi-slot replies wrap across ring_len. */
	memcpy(mg->qmem + gsp->stat_q.rx_off, &stat_start_slot, 4);
	memcpy(mg->qmem + gsp->stat_q.base + offsetof(tinynv_msgq_tx_header_t, writePtr),
	       &stat_start_slot, 4);

	m->g->dev.mmio.wr32 = mock_gsp_mmio_wr32;
	g_active_mock_gsp = mg;
}

static void test_vk_fault_debugger_decode_and_event_4101(void)
{
	/* Verify chip-aware fault type names (GA102 vs GB202) and RC notifier names. */
	tinynv_gpu_t g_amp, g_blk;
	memset(&g_amp, 0, sizeof(g_amp));
	memset(&g_blk, 0, sizeof(g_blk));
	snprintf(g_amp.dev.chip_name, sizeof(g_amp.dev.chip_name), "GA102");
	snprintf(g_blk.dev.chip_name, sizeof(g_blk.dev.chip_name), "GB202");
	CHECK(strcmp(tinynv_gsp_fault_type_name(&g_amp, 0xbu), "compression failure") == 0);
	CHECK(strcmp(tinynv_gsp_fault_type_name(&g_blk, 0xbu),
	             "confidential-computing violation") == 0);
	CHECK(strcmp(tinynv_gsp_fault_type_name(&g_amp, 0x7u), "fault type 0x7") == 0);
	CHECK(strcmp(tinynv_gsp_fault_type_name(&g_blk, 0x7u), "read from a write-only mapping") ==
	      0);
	CHECK(strcmp(tinynv_gsp_rc_name(0x1fu), "FIFO_ERROR_MMU_ERR_FLT") == 0);
	CHECK(strcmp(tinynv_gsp_rc_name(0x20u), "PBDMA_ERROR") == 0);
	CHECK(strcmp(tinynv_gsp_rc_name(0x0du), "GR_EXCEPTION") == 0);
	CHECK(strcmp(tinynv_gsp_rc_name(0x08u), "FIFO_ERROR_CHANNEL_RESET") == 0);
	CHECK(strcmp(tinynv_gsp_rc_name(0x45u), "GR_CLASS_ERROR") == 0);

	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	snprintf(m.g->dev.chip_name, sizeof(m.g->dev.chip_name), "GA102");

	mock_gsp_fault_t mg;
	/* Start stat_q at slot 14 of 16: event 4101 takes slot 14, alloc reply slot 15,
	 * READ_ALL_SM_ERROR_STATES (4824 B = 2 slots) wraps across slots 0..1 or 15..0. */
	setup_mock_gsp_queues(&m, &mg, 13u);

	tinynv_vk_vm_t *vm = fake_vm(&m);
	vm->rm_client = 0xc1d00001u;
	vm->rm_device = 0xc1d00002u;
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);
	ch->engines = TINYNV_VK_ENGINE_ALL;
	ch->rm_channel = 0xc1d00010u;
	ch->rm_obj_3d = 0xc1d00011u;
	ch->fence_seq = 5;
	tinynv_vk_vm_fence_write(vm, ch->fence_slot, 3);

	mg.want_client = vm->rm_client;
	mg.want_device = vm->rm_device;
	mg.want_3d_obj = ch->rm_obj_3d;
	mg.want_channel = ch->rm_channel;
	mg.fault_type0 = 0xbu;

	/* Queue a bare 0-byte event 4101 notification (mh.length == 32) before the fault poll. */
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);

	/* Write error notifier: info32=0x1f (MMU fault), info16=0x2, status=0xffff. */
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 12, 0xffff0002u);

	/* Capture stderr to assert clean event 4101 log and GA102 fault naming. */
	int pfd[2];
	CHECK(pipe(pfd) == 0);
	fflush(stderr);
	int saved_stderr = dup(STDERR_FILENO);
	CHECK(saved_stderr >= 0);
	CHECK(dup2(pfd[1], STDERR_FILENO) >= 0);
	close(pfd[1]);

	CHECK(tinynv_vk_vm_check_fault(vm) == 1);

	fflush(stderr);
	CHECK(dup2(saved_stderr, STDERR_FILENO) >= 0);
	close(saved_stderr);

	char logbuf[8192];
	ssize_t nread = read(pfd[0], logbuf, sizeof(logbuf) - 1u);
	close(pfd[0]);
	CHECK(nread > 0);
	logbuf[nread] = '\0';

	CHECK(strstr(logbuf, "(event 4101, 0 byte payload)") != NULL);
	CHECK(strstr(logbuf, "tinynv:   0000:") == NULL);
	CHECK(strstr(logbuf, "[3d+comp+2d+i2m+copy]") != NULL);
	CHECK(strstr(logbuf, "FIFO_ERROR_MMU_ERR_FLT") != NULL);
	CHECK(strstr(logbuf, "compression failure (type=0xb) read (access=0x0)") != NULL);
	CHECK(strstr(logbuf, "SM 5:") != NULL);

	CHECK(mg.alloc_count == 1u);
	CHECK(mg.sm_ctrl_count == 1u);
	CHECK(mg.mmu_ctrl_count == 1u);
	CHECK(mg.free_dbg_count == 1u);

	tinynv_vk_fault_info_t fi;
	memset(&fi, 0, sizeof(fi));
	CHECK(tinynv_vk_vm_fault_info(vm, &fi) == 1);
	CHECK(fi.valid == 1u);
	CHECK(fi.rm_channel == ch->rm_channel);
	CHECK(fi.engine_mask == TINYNV_VK_ENGINE_ALL);
	CHECK(fi.notifier_info32 == 0x1fu);
	CHECK(fi.notifier_info16 == 0x2u);
	CHECK(fi.fence_seq == 5u);
	CHECK(fi.retired_seq == 3u);
	CHECK(fi.mmu_fault_valid == 1u);
	CHECK(fi.mmu_fault_word == 0x1234abcdu);
	CHECK(fi.mmu_count == 2u);
	CHECK(fi.mmu_entries[0].va == 0x3000004000ull);
	CHECK(fi.mmu_entries[0].fault_type == 0xbu);
	CHECK(fi.mmu_entries[0].access_type == TINYNV_PFAULT_ACCESS_READ);
	CHECK(fi.mmu_entries[1].va == 0x0010000000ull);
	CHECK(fi.mmu_entries[1].fault_type == TINYNV_PFAULT_TYPE_PTE);
	CHECK(fi.mmu_entries[1].access_type == TINYNV_PFAULT_ACCESS_WRITE);
	CHECK(fi.sm_error_count == 2u);
	CHECK(fi.sm_id == 5u);
	CHECK(fi.sm_global_esr == 0x400u);
	CHECK(fi.sm_warp_esr == 0x10u);
	CHECK(fi.sm_warp_pc == 0x7000123400ull);
	CHECK(fi.sm_esr_addr == 0x3000008000ull);

	/* A second copy-only channel faulting attaches via sibling's 3D object, and does not
	 * overwrite the first-fault latch on vm->fault_info. */
	tinynv_vk_chan_t *ch_copy = fake_chan(&m, vm, 1);
	ch_copy->engines = TINYNV_VK_ENGINE_COPY;
	ch_copy->rm_channel = 0xc1d00020u;
	ch_copy->fence_seq = 2;
	mg.want_channel = ch_copy->rm_channel;
	nv_wr32(&m.g->dev.vram, ch_copy->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch_copy->notifier_paddr + 12, 0xffff0004u);
	ch->fault_reported = 0; /* let scan reach ch_copy */
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 12, 0u);
	CHECK(tinynv_vk_vm_check_fault(vm) == 1);
	CHECK(mg.alloc_count == 2u);
	CHECK(mg.free_dbg_count == 2u);
	tinynv_vk_fault_info_t fi2;
	CHECK(tinynv_vk_vm_fault_info(vm, &fi2) == 1);
	CHECK(fi2.rm_channel == ch->rm_channel); /* first fault stayed latched */

	ch->rm_channel = 0;
	ch->rm_obj_3d = 0;
	ch_copy->rm_channel = 0;
	CHECK(tinynv_vk_chan_destroy(ch_copy, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	g_active_mock_gsp = NULL;
	free(mg.qmem);
	mock_gpu_fini(&m);
}

static void test_vk_fault_rc_triggered_and_sm_clamp(void)
{
	CHECK(strcmp(tinynv_gsp_engine_name(0x1u), "GR0") == 0);
	CHECK(strcmp(tinynv_gsp_engine_name(0x9u), "COPY0") == 0);
	CHECK(strcmp(tinynv_gsp_fault_access_name(TINYNV_PFAULT_ACCESS_UNKNOWN), "n/a") == 0);

	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	snprintf(m.g->dev.chip_name, sizeof(m.g->dev.chip_name), "GA102");
	/* RTX 3090 topology: 41 TPCs * 2 SMs/TPC = 82 enabled SMs (< 100 ceiling). */
	m.g->gsp.tpc_count = 41u;
	m.g->gsp.max_sm_per_tpc = 2u;

	mock_gsp_fault_t mg;
	/* Start near end of 16-slot stat_q so the multi-slot event 4100 payload wraps the ring. */
	setup_mock_gsp_queues(&m, &mg, 14u);
	mg.empty_debugger_reply = 1;

	tinynv_vk_vm_t *vm = fake_vm(&m);
	vm->rm_client = 0xc1d00001u;
	vm->rm_device = 0xc1d00002u;
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);
	ch->engines = TINYNV_VK_ENGINE_ALL;
	ch->rm_channel = 0xc1d00030u;
	ch->rm_obj_3d = 0xc1d00031u;
	ch->token = (1u << 30) | (0u << 16) | 4u; /* hardware chid = 4 */
	ch->fence_seq = 9;
	tinynv_vk_vm_fence_write(vm, ch->fence_slot, 7);

	mg.want_client = vm->rm_client;
	mg.want_device = vm->rm_device;
	mg.want_3d_obj = ch->rm_obj_3d;
	mg.want_channel = ch->rm_channel;

	/* Queue an OS_ERROR_LOG (4102) with trailing binary bytes after errString[256], plus
	 * a bare event 4101 and a multi-slot event 4100 (RC_TRIGGERED) wrapping stat_q. */
	uint8_t errlog[12u + 256u + 4u];
	memset(errlog, 'X', sizeof(errlog));
	memcpy(errlog + 12u, "Xid 31 test", 12u); /* includes NUL terminator */
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_OS_ERROR_LOG, errlog, sizeof(errlog));
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);

	size_t rc_len = sizeof(tinynv_rc_triggered_t) + 9000u;
	uint8_t *rc_buf = calloc(1, rc_len);
	CHECK(rc_buf != NULL);
	tinynv_rc_triggered_t rce;
	memset(&rce, 0, sizeof(rce));
	rce.nv2080EngineType = 0x1u;
	rce.chid = 4u;
	rce.exceptLevel = 2u;
	rce.exceptType = 0x1fu;
	rce.scope = 1u;
	rce.mmuFaultAddrLo = 0x34561000u;
	rce.mmuFaultAddrHi = 0x00000012u;
	rce.mmuFaultType = TINYNV_PFAULT_TYPE_PTE;
	rce.bCallbackNeeded = 1u;
	rce.rcJournalBufferSize = 9000u;
	memcpy(rc_buf, &rce, sizeof(rce));
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_RC_TRIGGERED, rc_buf, rc_len);
	free(rc_buf);

	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 12, 0xffff0001u);

	int pfd[2];
	CHECK(pipe(pfd) == 0);
	fflush(stderr);
	int saved_stderr = dup(STDERR_FILENO);
	CHECK(saved_stderr >= 0);
	CHECK(dup2(pfd[1], STDERR_FILENO) >= 0);
	close(pfd[1]);

	CHECK(tinynv_vk_vm_check_fault(vm) == 1);

	fflush(stderr);
	CHECK(dup2(saved_stderr, STDERR_FILENO) >= 0);
	close(saved_stderr);

	char logbuf[8192];
	ssize_t nread = read(pfd[0], logbuf, sizeof(logbuf) - 1u);
	close(pfd[0]);
	CHECK(nread > 0);
	logbuf[nread] = '\0';

	CHECK(strstr(logbuf, "tinynv: gsp log: Xid 31 test\n") != NULL);
	CHECK(strstr(logbuf, "XXXX") == NULL);
	CHECK(strstr(logbuf, "gsp-rm RC event (fn=4100): chid=4 engine=0x1 [GR0]") != NULL);
	CHECK(strstr(logbuf, "fault_va=0x0000001234561000") != NULL);

	/* READ_ALL_SM_ERROR_STATES clamped numSMsToRead to 82 (enabled SMs on GA102). */
	CHECK(mg.sm_ctrl_count == 1u);
	CHECK(mg.last_num_sms == 82u);
	/* Even when 0x83de returned 0 entries, event 4100 populated fault_info. */
	tinynv_vk_fault_info_t fi;
	memset(&fi, 0, sizeof(fi));
	CHECK(tinynv_vk_vm_fault_info(vm, &fi) == 1);
	CHECK(fi.valid == 1u);
	CHECK(fi.rc_have == 1u);
	CHECK(fi.rc_chid == 4u);
	CHECK(fi.rc_engine_type == 0x1u);
	CHECK(fi.rc_scope == 1u);
	CHECK(fi.mmu_fault_valid == 1u);
	CHECK(fi.mmu_count == 1u);
	CHECK(fi.mmu_entries[0].va == 0x0000001234561000ull);
	CHECK(fi.mmu_entries[0].fault_type == TINYNV_PFAULT_TYPE_PTE);
	CHECK(fi.mmu_entries[0].access_type == TINYNV_VK_FAULT_ACCESS_UNKNOWN);

	/* Also verify a copy-only VM (no 3D/compute object at all) decodes event 4100 without 0x83de. */
	tinynv_vk_vm_t *vm2 = fake_vm(&m);
	tinynv_vk_chan_t *ce = fake_chan(&m, vm2, 0);
	ce->engines = TINYNV_VK_ENGINE_COPY;
	ce->rm_channel = 0xc1d00040u;
	ce->token = (1u << 30) | (1u << 16) | 7u; /* hardware chid = 7 */
	ce->fence_seq = 1;
	memset(&rce, 0, sizeof(rce));
	rce.nv2080EngineType = 0x9u;
	rce.chid = 7u;
	rce.exceptLevel = 2u;
	rce.exceptType = 0x1fu;
	rce.scope = 1u;
	rce.mmuFaultAddrLo = 0xdead0000u;
	rce.mmuFaultAddrHi = 0x00000042u;
	rce.mmuFaultType = TINYNV_PFAULT_TYPE_PDE;
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_RC_TRIGGERED, &rce, sizeof(rce));
	nv_wr32(&m.g->dev.vram, ce->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ce->notifier_paddr + 12, 0xffff0001u);

	const uint32_t allocs_before = mg.alloc_count;
	CHECK(tinynv_vk_vm_check_fault(vm2) == 1);
	CHECK(mg.alloc_count == allocs_before); /* no 0x83de alloc attempted */
	memset(&fi, 0, sizeof(fi));
	CHECK(tinynv_vk_vm_fault_info(vm2, &fi) == 1);
	CHECK(fi.rc_have == 1u && fi.rc_chid == 7u && fi.rc_engine_type == 0x9u);
	CHECK(fi.mmu_count == 1u && fi.mmu_entries[0].va == 0x00000042dead0000ull);
	CHECK(fi.mmu_entries[0].fault_type == TINYNV_PFAULT_TYPE_PDE);

	ch->rm_channel = 0;
	ch->rm_obj_3d = 0;
	ce->rm_channel = 0;
	CHECK(tinynv_vk_chan_destroy(ce, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm2) == TINYNV_OK);
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	g_active_mock_gsp = NULL;
	free(mg.qmem);
	mock_gpu_fini(&m);
}

static blocks_t leaf_apply_cycles(int mmu_ver, uint64_t w0_out[16])
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 1);
	tinynv_mm_t *mm = &m.g->mm;
	uint64_t root = tinynv_mm_vm_root_alloc(mm);
	tinynv_pt_budget_t b = {.limit = 64};
	const uint64_t va = 8ull << 20, pa = 16ull << 20, size = 16ull * 0x1000ull;
	tinynv_paddr_range_t r = {.paddr = pa, .size = size};
	blocks_t cost = {0, 0};

	/* Build the leaf table first so only leaf-level pt_apply() operations are counted. */
	CHECK(tinynv_mm_map_range_ext(mm, root, va, size, &r, 1, 0, TINYNV_PTE_KIND_GENERIC, 1,
	                              &b) == 0);

	blocks_t before = blocks_now(&m), d;
	CHECK(tinynv_mm_unmap_range(mm, root, va, size, &b) == 0);
	d = blocks_since(&m, before);
	cost.rd += d.rd, cost.wr += d.wr;

	before = blocks_now(&m);
	CHECK(tinynv_mm_map_range_ext(mm, root, va, size, &r, 1, 0, TINYNV_PTE_KIND_GENERIC, 1,
	                              &b) == 0);
	d = blocks_since(&m, before);
	cost.rd += d.rd, cost.wr += d.wr;

	for (uint32_t i = 0; i < 16u; i++) {
		int lv = -1;
		uint64_t w[2] = {0, 0};
		CHECK(lookup(mm, root, va + (uint64_t)i * 0x1000ull, &lv, w) == TINYNV_PT_PAGE);
		CHECK(lv == leaf_lv(mm));
		w0_out[i] = w[0];
	}

	before = blocks_now(&m);
	CHECK(tinynv_mm_map_sparse(mm, root, va, size, &b) == 0);
	d = blocks_since(&m, before);
	cost.rd += d.rd, cost.wr += d.wr;

	CHECK(tinynv_mm_unmap_all(mm, root, &b) == 0);
	tinynv_mm_vm_root_free(mm, root);
	mock_gpu_fini(&m);
	return cost;
}

static blocks_t retire_table_cost(int mmu_ver)
{
	mock_gpu_t m;
	mock_gpu_init(&m, mmu_ver, 1);
	tinynv_mm_t *mm = &m.g->mm;
	uint64_t root = tinynv_mm_vm_root_alloc(mm);
	tinynv_pt_budget_t b = {.limit = 64};
	const uint64_t huge = mm->pte_covers[mm->levels - 3];
	const uint64_t va = huge;
	tinynv_paddr_range_t small_r = {.paddr = 16ull << 20, .size = 0x1000ull};
	/* Populate a dual-level table and leaf table under [va, va + huge). */
	CHECK(tinynv_mm_map_range_ext(mm, root, va, 0x1000ull, &small_r, 1, 0,
	                              TINYNV_PTE_KIND_GENERIC, 1, &b) == 0);
	/* Unmapping the whole covering huge entry retires the dual-level table via pt_retire(). */
	const blocks_t before = blocks_now(&m);
	CHECK(tinynv_mm_unmap_range(mm, root, va, huge, &b) == 0);
	const blocks_t cost = blocks_since(&m, before);
	tinynv_mm_vm_root_free(mm, root);
	mock_gpu_fini(&m);
	return cost;
}

static void test_vk_fault_preattached_debugger_and_no_cuda_poll(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	snprintf(m.g->dev.chip_name, sizeof(m.g->dev.chip_name), "GA102");
	/* Arm CUDA compute channel + debugger so any accidental tinynv_gsp_poll() -> fault_report()
	 * during Vulkan fault handling would flip gsp.fault_reported and hit an unexpected RPC. */
	m.g->gsp.user_debugger = 0xc1d09999u;
	m.g->gsp.compute_q.channel = 0xc1d09998u;

	mock_gsp_fault_t mg;
	setup_mock_gsp_queues(&m, &mg, 12u);

	tinynv_vk_vm_t *vm = fake_vm(&m);
	vm->rm_client = 0xc1d00001u;
	vm->rm_device = 0xc1d00002u;

	const uint32_t pre_dbg = 0xc1d00099u;
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);
	ch->engines = TINYNV_VK_ENGINE_ALL;
	ch->engine_type = TINYNV_ENGINE_TYPE_GRAPHICS;
	ch->rm_channel = 0xc1d00010u;
	ch->rm_obj_3d = 0xc1d00011u;
	ch->rm_debugger = pre_dbg;
	ch->fence_seq = 3;

	mg.want_client = vm->rm_client;
	mg.want_device = vm->rm_device;
	mg.want_3d_obj = ch->rm_obj_3d;
	mg.want_channel = ch->rm_channel;
	mg.alloc_dbg_handle = pre_dbg;
	mg.fault_type0 = TINYNV_PFAULT_TYPE_PTE;

	/* Queue event 4101 so gsp.err_state becomes 1; Vulkan drain must NOT call fault_report(). */
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 12, 0xffff0001u);

	CHECK(tinynv_vk_vm_check_fault(vm) == 1);
	CHECK(m.g->gsp.err_state == 1);
	CHECK(m.g->gsp.fault_reported == 0);
	CHECK(mg.alloc_count == 0u);
	CHECK(mg.sm_ctrl_count == 1u);
	CHECK(mg.mmu_ctrl_count == 1u);
	CHECK(mg.free_dbg_count == 0u);

	tinynv_vk_fault_info_t fi;
	CHECK(tinynv_vk_vm_fault_info(vm, &fi) == 1);
	CHECK(fi.mmu_count == 2u);

	/* Sibling copy-only channel (rm_debugger == 0) reuses ch->rm_debugger via vk_pick_debugger(). */
	tinynv_vk_chan_t *ch_copy = fake_chan(&m, vm, 1);
	ch_copy->engines = TINYNV_VK_ENGINE_COPY;
	ch_copy->engine_type = 0xau;
	ch_copy->rm_channel = 0xc1d00020u;
	ch_copy->fence_seq = 2;
	mg.want_channel = ch_copy->rm_channel;

	ch->fault_reported = 0;
	nv_wr32(&m.g->dev.vram, ch->notifier_paddr + 12, 0u);
	nv_wr32(&m.g->dev.vram, ch_copy->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch_copy->notifier_paddr + 12, 0xffff0002u);

	CHECK(tinynv_vk_vm_check_fault(vm) == 1);
	CHECK(m.g->gsp.fault_reported == 0);
	CHECK(mg.alloc_count == 0u);
	CHECK(mg.sm_ctrl_count == 2u);
	CHECK(mg.mmu_ctrl_count == 2u);
	CHECK(mg.free_dbg_count == 0u);

	/* Destroying ch frees its pre-attached ch->rm_debugger via RM FREE. */
	ch->rm_channel = 0;
	ch->rm_obj_3d = 0;
	ch_copy->rm_channel = 0;
	CHECK(tinynv_vk_chan_destroy(ch_copy, 0, NULL, NULL) == TINYNV_OK);
	CHECK(mg.free_dbg_count == 0u);
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(mg.free_dbg_count == 1u);

	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	g_active_mock_gsp = NULL;
	free(mg.qmem);
	mock_gpu_fini(&m);
}

static void test_vk_fault_rc_stale_cross_runlist_and_retry(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	snprintf(m.g->dev.chip_name, sizeof(m.g->dev.chip_name), "GA102");

	mock_gsp_fault_t mg;
	setup_mock_gsp_queues(&m, &mg, 0u);
	mg.empty_debugger_reply = 1;

	/* 1. Recycled chid stale RC_TRIGGERED rejection (ev->seq <= ch->rc_seq_start). */
	tinynv_rc_triggered_t rce;
	memset(&rce, 0, sizeof(rce));
	rce.nv2080EngineType = TINYNV_ENGINE_TYPE_GRAPHICS;
	rce.chid = 4u;
	rce.exceptLevel = 2u;
	rce.exceptType = 0x1fu;
	rce.scope = 1u;
	rce.mmuFaultAddrLo = 0x11110000u;
	rce.mmuFaultAddrHi = 0x00000001u;
	rce.mmuFaultType = TINYNV_PFAULT_TYPE_PTE;
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_RC_TRIGGERED, &rce, sizeof(rce));
	CHECK(tinynv_gsp_drain_events(m.g) == 0);
	CHECK(m.g->gsp.rc_event_seq == 1u);

	tinynv_vk_vm_t *vm1 = fake_vm(&m);
	tinynv_vk_chan_t *ch1 = fake_chan(&m, vm1, 0);
	ch1->engines = TINYNV_VK_ENGINE_ALL;
	ch1->engine_type = TINYNV_ENGINE_TYPE_GRAPHICS;
	ch1->token = (1u << 30) | 4u; /* recycled chid=4 */
	ch1->rc_seq_start = m.g->gsp.rc_event_seq;
	ch1->fence_seq = 1;
	nv_wr32(&m.g->dev.vram, ch1->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch1->notifier_paddr + 12, 0xffff0001u);

	CHECK(tinynv_vk_vm_check_fault(vm1) == 1);
	tinynv_vk_fault_info_t fi;
	CHECK(tinynv_vk_vm_fault_info(vm1, &fi) == 1);
	CHECK(fi.rc_have == 0u);
	CHECK(fi.mmu_count == 0u);

	/* 2. Cross-runlist GR0 vs async COPY1 chid collision rejection. */
	tinynv_vk_vm_t *vm2 = fake_vm(&m);
	tinynv_vk_chan_t *ch_ce = fake_chan(&m, vm2, 0);
	ch_ce->engines = TINYNV_VK_ENGINE_COPY;
	ch_ce->engine_type = 0xau; /* COPY1 */
	ch_ce->token = (1u << 30) | (1u << 16) | 4u;
	ch_ce->rc_seq_start = m.g->gsp.rc_event_seq;
	ch_ce->fence_seq = 1;
	rce.nv2080EngineType = TINYNV_ENGINE_TYPE_GRAPHICS;
	rce.chid = 4u;
	rce.mmuFaultAddrLo = 0x22220000u;
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_RC_TRIGGERED, &rce, sizeof(rce));
	nv_wr32(&m.g->dev.vram, ch_ce->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch_ce->notifier_paddr + 12, 0xffff0001u);

	CHECK(tinynv_vk_vm_check_fault(vm2) == 1);
	CHECK(tinynv_vk_vm_fault_info(vm2, &fi) == 1);
	CHECK(fi.rc_have == 0u);
	CHECK(fi.mmu_count == 0u);

	/* Reverse: COPY1 event must not match a GR0 channel with the same chid. */
	tinynv_vk_vm_t *vm3 = fake_vm(&m);
	tinynv_vk_chan_t *ch_gr = fake_chan(&m, vm3, 0);
	ch_gr->engines = TINYNV_VK_ENGINE_ALL;
	ch_gr->engine_type = TINYNV_ENGINE_TYPE_GRAPHICS;
	ch_gr->token = (1u << 30) | 4u;
	ch_gr->rc_seq_start = m.g->gsp.rc_event_seq;
	ch_gr->fence_seq = 1;
	rce.nv2080EngineType = 0xau; /* COPY1 */
	rce.chid = 4u;
	rce.mmuFaultAddrLo = 0x33330000u;
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_RC_TRIGGERED, &rce, sizeof(rce));
	nv_wr32(&m.g->dev.vram, ch_gr->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch_gr->notifier_paddr + 12, 0xffff0001u);

	CHECK(tinynv_vk_vm_check_fault(vm3) == 1);
	CHECK(tinynv_vk_vm_fault_info(vm3, &fi) == 1);
	CHECK(fi.rc_have == 0u);
	CHECK(fi.mmu_count == 0u);

	/* Positive check: GRCE (COPY0 = 0x9) shares the GR0 runlist and matches a GR0 channel. */
	tinynv_vk_vm_t *vm4 = fake_vm(&m);
	tinynv_vk_chan_t *ch_grce = fake_chan(&m, vm4, 0);
	ch_grce->engines = TINYNV_VK_ENGINE_ALL;
	ch_grce->engine_type = TINYNV_ENGINE_TYPE_GRAPHICS;
	ch_grce->token = (1u << 30) | 4u;
	ch_grce->rc_seq_start = m.g->gsp.rc_event_seq;
	ch_grce->fence_seq = 1;
	rce.nv2080EngineType = 0x9u; /* COPY0 / GRCE */
	rce.chid = 4u;
	rce.mmuFaultAddrLo = 0x44440000u;
	rce.mmuFaultAddrHi = 0x00000004u;
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_RC_TRIGGERED, &rce, sizeof(rce));
	nv_wr32(&m.g->dev.vram, ch_grce->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch_grce->notifier_paddr + 12, 0xffff0001u);

	CHECK(tinynv_vk_vm_check_fault(vm4) == 1);
	CHECK(tinynv_vk_vm_fault_info(vm4, &fi) == 1);
	CHECK(fi.rc_have == 1u);
	CHECK(fi.rc_chid == 4u);
	CHECK(fi.rc_engine_type == 0x9u);
	CHECK(fi.mmu_count == 1u);
	CHECK(fi.mmu_entries[0].va == 0x0000000444440000ull);

	/* 3. Unrelated concurrent channel event (chid=9) must NOT short-circuit live retry loop
	 * before the faulting channel's own exact chid=4 event arrives on a subsequent drain. */
	tinynv_vk_vm_t *vm5 = fake_vm(&m);
	tinynv_vk_chan_t *ch_live = fake_chan(&m, vm5, 0);
	ch_live->engines = TINYNV_VK_ENGINE_ALL;
	ch_live->engine_type = TINYNV_ENGINE_TYPE_GRAPHICS;
	ch_live->token = (1u << 30) | 4u;
	ch_live->rc_seq_start = m.g->gsp.rc_event_seq;
	ch_live->fence_seq = 1;

	/* Queue unrelated chid=9 event up front. */
	rce.nv2080EngineType = TINYNV_ENGINE_TYPE_GRAPHICS;
	rce.chid = 9u;
	rce.mmuFaultAddrLo = 0x99990000u;
	rce.mmuFaultAddrHi = 0x00000009u;
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_RC_TRIGGERED, &rce, sizeof(rce));

	/* Inject exact chid=4 event on the 3rd writePtr read (during the live retry loop). */
	mg.delayed_rce = rce;
	mg.delayed_rce.chid = 4u;
	mg.delayed_rce.mmuFaultAddrLo = 0x55550000u;
	mg.delayed_rce.mmuFaultAddrHi = 0x00000005u;
	mg.delayed_wp_reads = 0;
	mg.delayed_trigger_at = 3u;
	mg.delayed_armed = 1;
	m.g->dev.pci->live = 1;

	nv_wr32(&m.g->dev.vram, ch_live->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch_live->notifier_paddr + 12, 0xffff0001u);

	CHECK(tinynv_vk_vm_check_fault(vm5) == 1);
	m.g->dev.pci->live = 0;
	CHECK(mg.delayed_armed == 0);
	CHECK(tinynv_vk_vm_fault_info(vm5, &fi) == 1);
	CHECK(fi.rc_have == 1u);
	CHECK(fi.rc_chid == 4u);
	CHECK(fi.mmu_count == 1u);
	CHECK(fi.mmu_entries[0].va == 0x0000000555550000ull);

	CHECK(tinynv_vk_chan_destroy(ch_live, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm5) == TINYNV_OK);
	CHECK(tinynv_vk_chan_destroy(ch_grce, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm4) == TINYNV_OK);
	CHECK(tinynv_vk_chan_destroy(ch_gr, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm3) == TINYNV_OK);
	CHECK(tinynv_vk_chan_destroy(ch_ce, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm2) == TINYNV_OK);
	CHECK(tinynv_vk_chan_destroy(ch1, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm1) == TINYNV_OK);
	g_active_mock_gsp = NULL;
	free(mg.qmem);
	mock_gpu_fini(&m);
}

/* --- Fault isolation between Vulkan channels and recovery of GSP-RM's device-wide fault state --- */

static void fault_push_rc(mock_gsp_fault_t *mg, uint32_t chid, uint32_t engine_type, int mmu)
{
	tinynv_rc_triggered_t rce;
	memset(&rce, 0, sizeof(rce));
	rce.nv2080EngineType = engine_type;
	rce.chid = chid;
	rce.exceptLevel = 2u;
	rce.exceptType = mmu ? 0x1fu : 0x0du; /* MMU_ERR_FLT, or a graphics exception */
	rce.scope = 1u;
	rce.mmuFaultAddrLo = mmu ? 0x12340000u : 0u;
	rce.mmuFaultType = mmu ? TINYNV_PFAULT_TYPE_PTE : 0u;
	mock_gsp_stat_push(mg, TINYNV_MSG_EVENT_RC_TRIGGERED, &rce, sizeof(rce));
}

/* An OS_ERROR_LOG (4102): exception, runlist and chid, then the text. A payload shorter than the
 * three words names no channel. */
static void fault_push_errlog_rl(mock_gsp_fault_t *mg, uint32_t runlist, uint32_t chid, size_t len)
{
	uint8_t buf[12u + 256u];
	memset(buf, 0, sizeof(buf));
	const uint32_t words[3] = {31u, runlist, chid};
	memcpy(buf, words, sizeof(words));
	memcpy(buf + 12u, "Xid 31 test", 12u);
	CHECK(len <= sizeof(buf));
	mock_gsp_stat_push(mg, TINYNV_MSG_EVENT_OS_ERROR_LOG, buf, len);
}

static void fault_push_errlog(mock_gsp_fault_t *mg, uint32_t chid, size_t len)
{
	fault_push_errlog_rl(mg, 0u, chid, len);
}

/* A channel with a submit token naming chid on runlist, created now (events already queued predate it). */
static tinynv_vk_chan_t *fault_chan(mock_gpu_t *m, tinynv_vk_vm_t *vm, uint32_t chid,
                                    uint32_t runlist, uint32_t engine_type, uint32_t engines)
{
	tinynv_vk_chan_t *ch = fake_chan(m, vm, 0);
	ch->engines = engines;
	ch->engine_type = engine_type;
	ch->runlist = runlist;
	ch->token = (1u << 30) | (runlist << 16) | chid;
	ch->rc_seq_start = m->g->gsp.rc_event_seq;
	ch->fault_event_start = m->g->gsp.fault_event_seq;
	return ch;
}

static void fault_state_reset(tinynv_gsp_t *gsp)
{
	gsp->err_state = 0;
	gsp->err_fn = 0;
	gsp->fault_event_n = 0;
	gsp->fault_event_released_n = 0;
	gsp->fault_event_overflow = 0;
}

typedef struct {
	tinynv_vk_vm_t *vm;
	uint32_t slot;
	uint64_t value;
	int calls;
	int retire_at;
} relax_retire_t;

/* Retires the fence only after the wait has looked at it, and polled, at least once. */
static void relax_retire(void *arg)
{
	relax_retire_t *r = arg;
	if (++r->calls == r->retire_at)
		tinynv_vk_vm_fence_write(r->vm, r->slot, r->value);
}

/* Client A's MMU fault (event 4101, an RC event naming A's chid and an error log naming it) fails a
 * wait on A's channel only. A wait on client B's channel that does not retire at the first look
 * completes. GSP-RM's device-wide fault state, which CUDA's waits and launches read, stays set
 * while A's channel exists and clears once it is freed. */
static void test_vk_fault_isolated_and_recovered(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	snprintf(m.g->dev.chip_name, sizeof(m.g->dev.chip_name), "GA102");
	mock_gsp_fault_t mg;
	setup_mock_gsp_queues(&m, &mg, 0u);
	mg.empty_debugger_reply = 1;
	tinynv_gsp_t *gsp = &m.g->gsp;

	tinynv_vk_vm_t *vm_a = fake_vm(&m), *vm_b = fake_vm(&m);
	tinynv_vk_chan_t *ch_a =
		fault_chan(&m, vm_a, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	tinynv_vk_chan_t *ch_b = fault_chan(&m, vm_b, 7u, 1u, 0xau, TINYNV_VK_ENGINE_COPY);
	ch_a->fence_seq = 1;
	ch_b->fence_seq = 1;

	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	fault_push_errlog(&mg, 4u, 12u + 256u);
	nv_wr32(&m.g->dev.vram, ch_a->notifier_paddr + 8, 0x1fu);
	nv_wr32(&m.g->dev.vram, ch_a->notifier_paddr + 12, 0xffff0001u);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(gsp->err_state == 1 && gsp->fault_event_n == 3u);
	CHECK(tinynv_vk_vm_check_fault(vm_a) == 1);
	CHECK(tinynv_vk_vm_check_fault(vm_b) == 0);

	relax_retire_t r = {.vm = vm_b, .slot = ch_b->fence_slot, .value = 1, .retire_at = 1};
	CHECK(tinynv_vk_chan_wait_fence(ch_b, 1, 1000, relax_retire, &r) == TINYNV_OK);
	CHECK(r.calls >= 1);
	CHECK(tinynv_vk_chan_wait_fence(ch_a, 1, 1000, NULL, NULL) == TINYNV_ERR_DRIVER);
	CHECK(strstr(tinynv_last_error(), "GSP-RM fault while waiting on Vulkan channel") != NULL);
	CHECK(tinynv_gsp_poll(m.g) == 1);

	/* B goes first: nothing of A's is accounted for, so the state stays */
	CHECK(tinynv_vk_chan_destroy(ch_b, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_event_n == 3u && gsp->fault_recoveries == 0u);
	/* A goes: its RC event and error log, and the MMU notice its RC event covers, are accounted for */
	CHECK(tinynv_vk_chan_destroy(ch_a, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 0 && gsp->err_fn == 0u && gsp->fault_event_n == 0u);
	CHECK(gsp->fault_recoveries == 1u && gsp->fault_reported == 0);
	CHECK(tinynv_gsp_poll(m.g) == 0);

	/* an RC event with no fault notice behind it is emptied from the ledger once released, and
	 * counts as no recovery */
	tinynv_vk_chan_t *ch_c =
		fault_chan(&m, vm_b, 9u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	fault_push_rc(&mg, 9u, 0x9u, 0); /* GRCE shares the GR runlist */
	CHECK(tinynv_gsp_drain_events(m.g) == 0);
	CHECK(gsp->fault_event_n == 1u);
	CHECK(tinynv_vk_chan_destroy(ch_c, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 0 && gsp->fault_event_n == 0u && gsp->fault_recoveries == 1u);

	CHECK(tinynv_vk_vm_destroy(vm_a) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm_b) == TINYNV_OK);
	g_active_mock_gsp = NULL;
	free(mg.qmem);
	mock_gpu_fini(&m);
}

enum {
	STICKY_NOTICE_ONLY,
	STICKY_CUDA_RC,
	STICKY_CLEAR_CHANNEL,
	STICKY_ERRLOG_NAMES_NOTHING,
	STICKY_ERRLOG_WITHOUT_RC, /* an error log naming a channel GSP-RM never RC'd */
	STICKY_PREDATES_CHANNEL,
	STICKY_OTHER_ENGINE,
	STICKY_NON_MMU_RC,
	STICKY_NOT_FREED,
	STICKY_OVERFLOW,
	STICKY_CONTROL, /* the same fault, attributable: it clears */
	STICKY_CASES
};

/* A fault the ledger cannot attribute to a channel that is gone keeps the device-wide state set. */
static void test_vk_fault_state_stays_sticky(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	snprintf(m.g->dev.chip_name, sizeof(m.g->dev.chip_name), "GA102");
	mock_gsp_fault_t mg;
	setup_mock_gsp_queues(&m, &mg, 0u);
	mg.empty_debugger_reply = 1;
	tinynv_gsp_t *gsp = &m.g->gsp;

	for (int c = 0; c < STICKY_CASES; c++) {
		fault_state_reset(gsp);
		const uint64_t recoveries = gsp->fault_recoveries;
		if (c == STICKY_PREDATES_CHANNEL) {
			fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
			mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
			CHECK(tinynv_gsp_drain_events(m.g) == 1);
		}
		tinynv_vk_vm_t *vm = fake_vm(&m);
		tinynv_vk_chan_t *ch = fault_chan(&m, vm, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS,
		                                  TINYNV_VK_ENGINE_ALL);
		if (c == STICKY_CLEAR_CHANNEL)
			ch->faults_sticky = 1;
		if (c == STICKY_NOT_FREED) {
			ch->rm_channel = 0xc1d0f001u;
			mg.fail_free_handle = ch->rm_channel;
		}
		if (c == STICKY_OVERFLOW) {
			for (uint32_t i = 0; i <= TINYNV_GSP_FAULT_EVENTS; i++) {
				fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
				if ((i & 7u) == 7u)
					CHECK(tinynv_gsp_drain_events(m.g) == 0);
			}
		}
		if (c != STICKY_PREDATES_CHANNEL) {
			if (c != STICKY_ERRLOG_WITHOUT_RC) /* the error log alone sets the state */
				mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
			/* chid 0 stands for CUDA's own compute channel; COPY1's chid 4 is another
			 * runlist's channel 4 */
			if (c == STICKY_CUDA_RC)
				fault_push_rc(&mg, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
			if (c == STICKY_OTHER_ENGINE)
				fault_push_rc(&mg, 4u, 0xau, 1);
			else if (c == STICKY_ERRLOG_WITHOUT_RC)
				fault_push_errlog(&mg, 4u, 12u + 256u);
			else if (c != STICKY_NOTICE_ONLY)
				fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS,
				              c != STICKY_NON_MMU_RC);
			if (c == STICKY_ERRLOG_NAMES_NOTHING)
				fault_push_errlog(&mg, 4u, 8u);
			CHECK(tinynv_gsp_drain_events(m.g) == 1);
		}
		CHECK(gsp->fault_event_overflow == (c == STICKY_OVERFLOW));

		tinynv_dma_t scratch = ch->scratch_dma, sem = vm->sem_dma, fence = vm->fence_dma;
		if (c == STICKY_NOT_FREED) {
			CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_ERR_DRIVER);
			mg.fail_free_handle = 0;
			CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_ERR_DRIVER);
			mock_dma_free(&m.pci, &scratch);
			mock_dma_free(&m.pci, &sem);
			mock_dma_free(&m.pci, &fence);
		} else {
			CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
			CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
		}
		if (c == STICKY_CONTROL) {
			CHECK(gsp->err_state == 0 && gsp->fault_recoveries == recoveries + 1u);
			CHECK(tinynv_gsp_poll(m.g) == 0);
		} else {
			if (gsp->err_state != 1)
				fprintf(stderr, "sticky case %d cleared the fault state\n", c);
			CHECK(gsp->err_state == 1 && gsp->fault_recoveries == recoveries);
			CHECK(tinynv_gsp_poll(m.g) == 1);
		}
	}

	g_active_mock_gsp = NULL;
	free(mg.qmem);
	mock_gpu_fini(&m);
}

/* Each MMU_FAULT_QUEUED (4101) notice must be attributed 1:1 to a released MMU RC_TRIGGERED entry
 * within the faulting channel's lifetime and preceding that RC event. */
static void test_vk_fault_mmu_notice_attribution(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	snprintf(m.g->dev.chip_name, sizeof(m.g->dev.chip_name), "GA102");
	mock_gsp_fault_t mg;
	setup_mock_gsp_queues(&m, &mg, 0u);
	mg.empty_debugger_reply = 1;
	tinynv_gsp_t *gsp = &m.g->gsp;

	/* (a1) Predating 4101 notice before ch->fault_event_start, then ch gets MMU RC without a new
	 * 4101: ch's RC is released and compacted, but the predating 4101 stays unreleased. */
	fault_state_reset(gsp);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch =
		fault_chan(&m, vm, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_recoveries == 0u);
	CHECK(gsp->fault_event_n == 1u &&
	      gsp->fault_events[0].fn == TINYNV_MSG_EVENT_MMU_FAULT_QUEUED);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);

	/* (a2) Predating 4101 notice before ch->fault_event_start, then ch gets its own 4101 + MMU
	 * RC: ch claims only its own 4101, leaving the predating 4101 unreleased. */
	fault_state_reset(gsp);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	const uint64_t pre_seq = gsp->fault_events[0].seq;
	vm = fake_vm(&m);
	ch = fault_chan(&m, vm, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_recoveries == 0u);
	CHECK(gsp->fault_event_n == 1u && gsp->fault_events[0].seq == pre_seq);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);

	/* (b) Concurrent 4101 notices (2 notices, 1 MMU RC): first channel claims at most 1 notice,
	 * leaving err_state == 1 until a second channel accounts for the remaining notice. */
	fault_state_reset(gsp);
	tinynv_vk_vm_t *vm_a = fake_vm(&m), *vm_b = fake_vm(&m);
	tinynv_vk_chan_t *ch_a =
		fault_chan(&m, vm_a, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	tinynv_vk_chan_t *ch_b =
		fault_chan(&m, vm_b, 5u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch_a, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_recoveries == 0u);
	CHECK(gsp->fault_event_n == 1u &&
	      gsp->fault_events[0].fn == TINYNV_MSG_EVENT_MMU_FAULT_QUEUED);
	/* Now ch_b's MMU RC arrives and ch_b closes: the 2nd notice is claimed and err_state clears. */
	fault_push_rc(&mg, 5u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch_b, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 0 && gsp->fault_event_n == 0u && gsp->fault_recoveries == 1u);
	CHECK(tinynv_vk_vm_destroy(vm_a) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm_b) == TINYNV_OK);

	/* (c1) Split-arrival 4101 arriving after ch's 4100: ch claims only the preceding 4101,
	 * leaving the trailing 4101 unreleased so err_state stays 1. */
	fault_state_reset(gsp);
	const uint64_t rec_before_c = gsp->fault_recoveries;
	vm = fake_vm(&m);
	ch = fault_chan(&m, vm, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	fault_push_errlog(&mg, 4u, 12u + 256u);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	const uint64_t trailing_seq = gsp->fault_events[3].seq;
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_recoveries == rec_before_c);
	CHECK(gsp->fault_event_n == 1u && gsp->fault_events[0].seq == trailing_seq);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);

	/* (c2) Split-arrival 4101 arriving after ch's 4100 with no preceding 4101: ch cannot claim
	 * a notice whose seq > e_rc->seq. */
	fault_state_reset(gsp);
	vm = fake_vm(&m);
	ch = fault_chan(&m, vm, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_recoveries == rec_before_c);
	CHECK(gsp->fault_event_n == 1u &&
	      gsp->fault_events[0].fn == TINYNV_MSG_EVENT_MMU_FAULT_QUEUED);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);

	/* (d) Two concurrent channels created before either faults, faulting sequentially and
	 * closing out of order (second closes first): each claims its own 4101 and err_state clears
	 * once both have closed. */
	fault_state_reset(gsp);
	vm_a = fake_vm(&m);
	vm_b = fake_vm(&m);
	ch_a = fault_chan(&m, vm_a, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	ch_b = fault_chan(&m, vm_b, 5u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	fault_push_errlog(&mg, 4u, 12u + 256u);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 5u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	fault_push_errlog(&mg, 5u, 12u + 256u);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch_b, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_event_n == 3u &&
	      gsp->fault_recoveries == rec_before_c);
	CHECK(tinynv_vk_chan_destroy(ch_a, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 0 && gsp->fault_event_n == 0u &&
	      gsp->fault_recoveries == rec_before_c + 1u);
	CHECK(tinynv_vk_vm_destroy(vm_a) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm_b) == TINYNV_OK);

	/* (e) 3-channel concurrent fault torn down in reverse order (C -> B -> A):
	 * [4101, 4100_A, 4101, 4101, 4100_B, 4100_C]. C must not steal A's notice or leave seq 4
	 * orphaned after B closes. */
	fault_state_reset(gsp);
	const uint64_t rec_before_e = gsp->fault_recoveries;
	vm_a = fake_vm(&m);
	vm_b = fake_vm(&m);
	tinynv_vk_vm_t *vm_c = fake_vm(&m);
	ch_a = fault_chan(&m, vm_a, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	ch_b = fault_chan(&m, vm_b, 5u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	tinynv_vk_chan_t *ch_c =
		fault_chan(&m, vm_c, 6u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 5u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	fault_push_rc(&mg, 6u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch_c, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_event_n == 4u &&
	      gsp->fault_recoveries == rec_before_e);
	CHECK(tinynv_vk_chan_destroy(ch_b, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_event_n == 2u &&
	      gsp->fault_recoveries == rec_before_e);
	CHECK(tinynv_vk_chan_destroy(ch_a, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 0 && gsp->fault_event_n == 0u &&
	      gsp->fault_recoveries == rec_before_e + 1u);
	CHECK(tinynv_vk_vm_destroy(vm_a) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm_b) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm_c) == TINYNV_OK);

	/* (f) Nested lifetimes: ch_b is created after ch_a's 4101 notice arrives; both fault
	 * concurrently ([4101_A, 4101_B, 4100_A, 4100_B]) and ch_b tears down first. ch_b claims
	 * 4101_B while leaving 4101_A for ch_a, so err_state clears once both close. */
	fault_state_reset(gsp);
	const uint64_t rec_before_f = gsp->fault_recoveries;
	vm_a = fake_vm(&m);
	ch_a = fault_chan(&m, vm_a, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	vm_b = fake_vm(&m);
	ch_b = fault_chan(&m, vm_b, 5u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	fault_push_rc(&mg, 5u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch_b, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_event_n == 2u &&
	      gsp->fault_recoveries == rec_before_f);
	CHECK(tinynv_vk_chan_destroy(ch_a, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 0 && gsp->fault_event_n == 0u &&
	      gsp->fault_recoveries == rec_before_f + 1u);
	CHECK(tinynv_vk_vm_destroy(vm_a) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm_b) == TINYNV_OK);

	/* (g) Multi-RC single channel interleaved with a later-created channel: ch_a faults twice
	 * with two notices, ch_b is created after ch_a's first RC and faults once; tearing down
	 * ch_a first must not steal ch_b's notice. */
	fault_state_reset(gsp);
	const uint64_t rec_before_g = gsp->fault_recoveries;
	vm_a = fake_vm(&m);
	ch_a = fault_chan(&m, vm_a, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	vm_b = fake_vm(&m);
	ch_b = fault_chan(&m, vm_b, 5u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 5u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch_a, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_event_n == 2u &&
	      gsp->fault_recoveries == rec_before_g);
	CHECK(tinynv_vk_chan_destroy(ch_b, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 0 && gsp->fault_event_n == 0u &&
	      gsp->fault_recoveries == rec_before_g + 1u);
	CHECK(tinynv_vk_vm_destroy(vm_a) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm_b) == TINYNV_OK);

	g_active_mock_gsp = NULL;
	free(mg.qmem);
	mock_gpu_fini(&m);
}

/* Cross-runlist chid collisions must not let a channel on one runlist release another runlist's
 * RC_TRIGGERED or OS_ERROR_LOG events. */
static void test_vk_fault_cross_runlist_isolation(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	snprintf(m.g->dev.chip_name, sizeof(m.g->dev.chip_name), "GA102");
	mock_gsp_fault_t mg;
	setup_mock_gsp_queues(&m, &mg, 0u);
	mg.empty_debugger_reply = 1;
	tinynv_gsp_t *gsp = &m.g->gsp;

	/* 1. COPY1 (engine 0xa, runlist 1, chid 4) must NOT release a COPY0 (0x9, runlist 0) RC
	 * event on chid 4, nor a COPY2 (0xb) RC event on chid 4. */
	const uint32_t other_ce_engines[2] = {0x9u, 0xbu};
	for (size_t k = 0; k < 2; k++) {
		fault_state_reset(gsp);
		tinynv_vk_vm_t *vm = fake_vm(&m);
		tinynv_vk_chan_t *ch_ce1 = fault_chan(&m, vm, 4u, 1u, 0xau, TINYNV_VK_ENGINE_COPY);
		mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
		fault_push_rc(&mg, 4u, other_ce_engines[k], 1);
		fault_push_errlog_rl(&mg, 0u, 4u, 12u + 256u);
		CHECK(tinynv_gsp_drain_events(m.g) == 1);
		CHECK(tinynv_vk_chan_destroy(ch_ce1, 0, NULL, NULL) == TINYNV_OK);
		CHECK(gsp->err_state == 1 && gsp->fault_recoveries == 0u);
		CHECK(gsp->fault_event_n == 3u);
		CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	}

	/* 2. Positive check: COPY1 (0xa, runlist 1, chid 4) DOES release its own COPY1 RC + 4101 +
	 * runlist-1 OS_ERROR_LOG. */
	fault_state_reset(gsp);
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch_ce1 = fault_chan(&m, vm, 4u, 1u, 0xau, TINYNV_VK_ENGINE_COPY);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, 0xau, 1);
	fault_push_errlog_rl(&mg, 1u, 4u, 12u + 256u);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch_ce1, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 0 && gsp->fault_event_n == 0u && gsp->fault_recoveries == 1u);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);

	/* 3. A channel on runlist 0 with chid 4 that was RC'd on runlist 0 must NOT release an
	 * OS_ERROR_LOG on runlist 1 with chid 4. */
	fault_state_reset(gsp);
	vm = fake_vm(&m);
	tinynv_vk_chan_t *ch_gr0 =
		fault_chan(&m, vm, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	fault_push_errlog_rl(&mg, 0u, 4u, 12u + 256u);
	fault_push_errlog_rl(&mg, 1u, 4u, 12u + 256u);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(tinynv_vk_chan_destroy(ch_gr0, 0, NULL, NULL) == TINYNV_OK);
	CHECK(gsp->err_state == 1 && gsp->fault_recoveries == 1u);
	CHECK(gsp->fault_event_n == 1u);
	CHECK(gsp->fault_events[0].fn == TINYNV_MSG_EVENT_OS_ERROR_LOG);
	CHECK(gsp->fault_events[0].runlist == 1u && gsp->fault_events[0].chid == 4u);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);

	g_active_mock_gsp = NULL;
	free(mg.qmem);
	mock_gpu_fini(&m);
}

/* Partial-release compaction keeps already-closed channel faults from overflowing the ledger while
 * another faulted channel stays open, and still recovers once the held channel closes. */
static void test_vk_fault_ledger_compaction_and_capacity(void)
{
	CHECK(TINYNV_GSP_FAULT_EVENTS >= 256u);

	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	snprintf(m.g->dev.chip_name, sizeof(m.g->dev.chip_name), "GA102");
	mock_gsp_fault_t mg;
	setup_mock_gsp_queues(&m, &mg, 0u);
	mg.empty_debugger_reply = 1;
	tinynv_gsp_t *gsp = &m.g->gsp;

	/* Hold one faulted channel open while 100 other channels fault (300 events > 256) and close. */
	tinynv_vk_vm_t *vm_held = fake_vm(&m);
	tinynv_vk_chan_t *ch_held =
		fault_chan(&m, vm_held, 4u, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
	mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
	fault_push_rc(&mg, 4u, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
	fault_push_errlog(&mg, 4u, 12u + 256u);
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(gsp->err_state == 1 && gsp->fault_event_n == 3u && gsp->fault_event_overflow == 0);

	const uint32_t churn = 100u;
	for (uint32_t i = 0; i < churn; i++) {
		tinynv_vk_vm_t *vm_tmp = fake_vm(&m);
		const uint32_t chid = 10u + (i % 32u);
		tinynv_vk_chan_t *ch_tmp = fault_chan(
			&m, vm_tmp, chid, 0u, TINYNV_ENGINE_TYPE_GRAPHICS, TINYNV_VK_ENGINE_ALL);
		mock_gsp_stat_push(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, NULL, 0);
		fault_push_rc(&mg, chid, TINYNV_ENGINE_TYPE_GRAPHICS, 1);
		fault_push_errlog(&mg, chid, 12u + 256u);
		CHECK(tinynv_gsp_drain_events(m.g) == 1);
		CHECK(tinynv_vk_chan_destroy(ch_tmp, 0, NULL, NULL) == TINYNV_OK);
		CHECK(tinynv_vk_vm_destroy(vm_tmp) == TINYNV_OK);
		CHECK(gsp->fault_event_overflow == 0);
		CHECK(gsp->fault_event_n == 3u);
		CHECK(gsp->err_state == 1 && gsp->fault_recoveries == 0u);
	}
	CHECK(gsp->fault_event_released_n == (uint64_t)churn * 3u);

	/* Closing the held channel releases its 3 events and clears err_state. */
	CHECK(tinynv_vk_chan_destroy(ch_held, 0, NULL, NULL) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm_held) == TINYNV_OK);
	CHECK(gsp->err_state == 0 && gsp->fault_event_n == 0u && gsp->fault_event_released_n == 0u);
	CHECK(gsp->fault_recoveries == 1u && tinynv_gsp_poll(m.g) == 0);

	/* err_state set with zero events ever recorded/released must still refuse to clear. */
	gsp->err_state = 1;
	CHECK(tinynv_gsp_fault_try_recover(m.g) == 0);
	CHECK(gsp->err_state == 1 && gsp->fault_recoveries == 1u);

	g_active_mock_gsp = NULL;
	free(mg.qmem);
	mock_gpu_fini(&m);
}

static void test_rpc_drain_length_edge_cases(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);

	mock_gsp_fault_t mg;
	/* Start at final slot (15 of 16) to test exact 1-slot fill without wrap-around over-read. */
	setup_mock_gsp_queues(&m, &mg, 15u);
	const uint64_t ring_len =
		(uint64_t)m.g->gsp.stat_q.tx.msgSize * m.g->gsp.stat_q.tx.msgCount;

	/* 1. Exact 1-slot payload at final ring slot: must NOT wrap-read 32 bytes from slot 0. */
	const size_t exact_1slot_plen = m.g->gsp.stat_q.tx.msgSize - sizeof(tinynv_msg_element_t) -
	                                sizeof(tinynv_msg_header_t);
	uint8_t *exact_buf = calloc(1, exact_1slot_plen);
	CHECK(exact_buf != NULL);
	mock_gsp_stat_push(&mg, 0x9999u, exact_buf, exact_1slot_plen);
	free(exact_buf);
	mg.q_rd_block_count = 0;
	CHECK(tinynv_gsp_drain_events(m.g) == 0);
	/* Exactly 2 rd_block calls: 1 for mh, 1 for payload (no wrap-around 3rd read). */
	CHECK(mg.q_rd_block_count == 2u);
	uint32_t rp = 0;
	memcpy(&rp, mg.qmem + m.g->gsp.stat_q.rx_off, 4);
	CHECK(rp == 0u);

	/* 2. mh.length == 0: advances rx_off by 1 slot cleanly, 0 payload reads. */
	mock_gsp_stat_push_raw(&mg, 0x9999u, 0u, 0xaau);
	mg.q_rd_block_count = 0;
	CHECK(tinynv_gsp_drain_events(m.g) == 0);
	CHECK(mg.q_rd_block_count == 1u);
	memcpy(&rp, mg.qmem + m.g->gsp.stat_q.rx_off, 4);
	CHECK(rp == 1u);

	/* 3. mh.length < 32 (16 bytes): no unsigned underflow, 0 payload reads, err_len == 0. */
	mock_gsp_stat_push_raw(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED, 16u, 0xbbu);
	mg.q_rd_block_count = 0;
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(mg.q_rd_block_count == 1u);
	CHECK(m.g->gsp.err_len == 0u);
	memcpy(&rp, mg.qmem + m.g->gsp.stat_q.rx_off, 4);
	CHECK(rp == 2u);
	m.g->gsp.err_state = 0;

	/* 4. mh.length == 32 (0-byte payload): 0 payload reads, advances 1 slot. */
	mock_gsp_stat_push_raw(&mg, TINYNV_MSG_EVENT_MMU_FAULT_QUEUED,
	                       (uint32_t)sizeof(tinynv_msg_header_t), 0xccu);
	mg.q_rd_block_count = 0;
	CHECK(tinynv_gsp_drain_events(m.g) == 1);
	CHECK(mg.q_rd_block_count == 1u);
	CHECK(m.g->gsp.err_len == 0u);
	memcpy(&rp, mg.qmem + m.g->gsp.stat_q.rx_off, 4);
	CHECK(rp == 3u);
	m.g->gsp.err_state = 0;

	/* 5. Truncated RPC reply (mh.length == 32, payload_len == 0) with 0xee padding:
	 * *reply_len == 0 so rpc_call() does NOT copy stale padding into head.status. */
	mg.truncate_free_reply = 1;
	CHECK(tinynv_gsp_rm_free_as(m.g, 0xc1d00001u, 0xc1d00002u, 0xc1d00055u) == 0);
	CHECK(m.g->gsp.last_free_status == 0u);
	mg.truncate_free_reply = 0;

	/* 6. mh.length > ring_len - sizeof(element) (both +1 and == ring_len) rejected. */
	const uint32_t bad_lens[2] = {
		(uint32_t)(ring_len - sizeof(tinynv_msg_element_t) + 1u),
		(uint32_t)ring_len,
	};
	for (size_t i = 0; i < 2; i++) {
		uint32_t rp_before = 0;
		memcpy(&rp_before, mg.qmem + m.g->gsp.stat_q.rx_off, 4);
		memcpy(mg.qmem + m.g->gsp.stat_q.base + offsetof(tinynv_msgq_tx_header_t, writePtr),
		       &rp_before, 4);
		mock_gsp_stat_push_raw(&mg, 0x9999u, bad_lens[i], 0u);
		CHECK(tinynv_gsp_drain_events(m.g) == 1);
		CHECK(strstr(tinynv_last_error(), "exceeds") != NULL);
		uint32_t rp_after = 0;
		memcpy(&rp_after, mg.qmem + m.g->gsp.stat_q.rx_off, 4);
		CHECK(rp_after == rp_before); /* did not advance on corrupted record */
	}

	g_active_mock_gsp = NULL;
	free(mg.qmem);
	mock_gpu_fini(&m);
}

static void test_pt_batch_kill_switch(void)
{
	const char *saved = getenv("TINYNV_PT_BATCH");
	char *saved_copy = saved ? strdup(saved) : NULL;

	for (int ver = 2; ver <= 3; ver++) {
		unsetenv("TINYNV_PT_BATCH");
		tinynv_pt_reload_batch_env();
		const blocks_t enabled_apply = apply_cycles(ver, 0);
		uint64_t enabled_leaf_w0[16] = {0}, disabled_leaf_w0[16] = {0};
		const blocks_t enabled_leaf_apply = leaf_apply_cycles(ver, enabled_leaf_w0);
		const blocks_t enabled_retire = retire_table_cost(ver);
		const tinynv_paddr_range_t leaf[2] = {{.paddr = 0x1000000ull, .size = 0x8000ull},
		                                      {.paddr = 0x3000000ull, .size = 0x8000ull}};
		const run_t enabled_run = map_run(ver, 0, 0x40000000ull, leaf, 2, 0, 1, 16);

		setenv("TINYNV_PT_BATCH", "0", 1);
		tinynv_pt_reload_batch_env();
		const blocks_t disabled_apply = apply_cycles(ver, 0);
		const blocks_t disabled_leaf_apply = leaf_apply_cycles(ver, disabled_leaf_w0);
		const blocks_t disabled_retire = retire_table_cost(ver);
		const run_t disabled_run = map_run(ver, 0, 0x40000000ull, leaf, 2, 0, 1, 16);

		CHECK(enabled_apply.rd < disabled_apply.rd);
		CHECK(enabled_leaf_apply.wr < disabled_leaf_apply.wr);
		CHECK(enabled_leaf_apply.wr == 3u);
		CHECK(disabled_leaf_apply.wr == 48u);
		CHECK(memcmp(enabled_leaf_w0, disabled_leaf_w0, sizeof(enabled_leaf_w0)) == 0);
		CHECK(enabled_retire.rd < disabled_retire.rd);
		CHECK(enabled_run.cost.wr == 2u);
		CHECK(disabled_run.cost.wr == 16u);
		CHECK(memcmp(enabled_run.w0, disabled_run.w0, sizeof(enabled_run.w0)) == 0);
		CHECK(memcmp(enabled_run.w1, disabled_run.w1, sizeof(enabled_run.w1)) == 0);
	}

	if (saved_copy) {
		setenv("TINYNV_PT_BATCH", saved_copy, 1);
		free(saved_copy);
	} else {
		unsetenv("TINYNV_PT_BATCH");
	}
	tinynv_pt_reload_batch_env();
}

static void test_chan_dual_fence_and_async_ce_flush(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	m.g->dev.class_gpfifo = TINYNV_CLASS_GPFIFO_AMPERE;
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);

	uint32_t sig_slot = 0;
	CHECK(tinynv_vk_vm_sem_alloc(vm, 0, &sig_slot) == TINYNV_OK);
	const uint64_t sig_va = tinynv_vk_vm_sem_va(vm, sig_slot);
	const uint64_t wd_va = tinynv_vk_vm_fence_va(ch->work_done_slot);
	const uint64_t ret_va = tinynv_vk_vm_fence_va(ch->fence_slot);
	CHECK(ch->work_done_slot == ch->slot + TINYNV_VK_MAX_CHANS);
	CHECK(wd_va != ret_va);

	tinynv_vk_push_t push = {.va = 0x10000000ull, .size_bytes = 64u, .flags = 0u};
	tinynv_vk_sem_op_t sig = {.sem_slot = sig_slot, .value = 42u};
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, &sig, 1) == TINYNV_OK);

	/* Preamble is 5 dw (L2_SYSMEM_INVALIDATE); postamble starts at dw 5:
	 * dw 5..6: SET_REFERENCE (2 dw)
	 * dw 7..12: work_done_slot 64-bit RELEASE_WFI (6 dw, no NON_STALL_INTERRUPT)
	 * dw 13..20: user signal release + NON_STALL_INTERRUPT (8 dw)
	 * dw 21..28: fence_slot release + NON_STALL_INTERRUPT (8 dw) */
	const uint32_t *scpu = (const uint32_t *)ch->scratch_dma.va;
	CHECK(scpu[8] == (uint32_t)wd_va && scpu[9] == (uint32_t)(wd_va >> 32));
	CHECK(scpu[14] == (uint32_t)sig_va && scpu[15] == (uint32_t)(sig_va >> 32));
	CHECK(scpu[22] == (uint32_t)ret_va && scpu[23] == (uint32_t)(ret_va >> 32));

	uint64_t sub = 99, wd = 99, ret = 99;
	CHECK(tinynv_vk_chan_fence(ch, &sub, &wd, &ret) == TINYNV_OK);
	CHECK(sub == 1 && wd == 0 && ret == 0);

	/* Simulating work_done landing before trailing fence_slot updates work_done_out independently. */
	tinynv_vk_vm_fence_write(vm, ch->work_done_slot, 1);
	CHECK(tinynv_vk_chan_fence(ch, &sub, &wd, &ret) == TINYNV_OK);
	CHECK(sub == 1 && wd == 1 && ret == 0);
	CHECK(tinynv_vk_chan_is_idle(ch) == TINYNV_ERR_NOT_READY);

	/* Signal-free submit (nsignals == 0) uses fence_slot only and advances work_done_out via max(). */
	tinynv_vk_vm_fence_write(vm, ch->fence_slot, 1);
	CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
	tinynv_vk_vm_fence_write(vm, ch->fence_slot, 2);
	CHECK(tinynv_vk_chan_fence(ch, &sub, &wd, &ret) == TINYNV_OK);
	CHECK(sub == 2 && wd == 2 && ret == 2);
	CHECK(tinynv_vk_chan_is_idle(ch) == TINYNV_OK);

	/* Copy-only channel emits a CE FLUSH_ENABLE tail before SET_REFERENCE and fence release. */
	tinynv_vk_chan_t *ce = fake_chan(&m, vm, 1);
	ce->engines = TINYNV_VK_ENGINE_COPY;
	CHECK(tinynv_vk_submit_nowait(ce, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
	const uint32_t *ce_scpu = (const uint32_t *)ce->scratch_dma.va;
	/* Preamble is 5 dw; postamble dw 5..6 is subc 4 LAUNCH_DMA FLUSH_ENABLE_TRUE,
	 * dw 7..8 is subc 4 WFI/SET_REFERENCE, dw 9..10 is subc 0 SET_REFERENCE (l2_sync). */
	CHECK(ce_scpu[5] == (0x20000000u | (1u << 16) | (4u << 13) | (0x0300u >> 2)));
	CHECK(ce_scpu[6] == 0x4u);
	CHECK(ce_scpu[7] == (0x20000000u | (1u << 16) | (4u << 13) | (NVC56F_SET_REFERENCE >> 2)));
	CHECK(ce_scpu[8] == 0u);
	CHECK(ce_scpu[9] == (0x20000000u | (1u << 16) | (NVC56F_SET_REFERENCE >> 2)));

	CHECK(tinynv_vk_chan_close_nowait(ce) == TINYNV_OK);
	CHECK(tinynv_vk_chan_close_nowait(ch) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);

	/* Hopper+ (0xc86f) copy-only channel: the flush tail is LAUNCH_DMA FLUSH_ENABLE_TRUE
	 * followed by subc 4 NVC86F_WFI instead of SET_REFERENCE. Only Ampere uses GART L2
	 * sync, so there is no preamble and the postamble starts at dw 0. */
	mock_gpu_t mh;
	mock_gpu_init(&mh, 2, 1);
	mh.g->dev.class_gpfifo = 0xc86fu;
	tinynv_vk_vm_t *vmh = fake_vm(&mh);
	tinynv_vk_chan_t *ceh = fake_chan(&mh, vmh, 0);
	ceh->engines = TINYNV_VK_ENGINE_COPY;
	CHECK(tinynv_vk_submit_nowait(ceh, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
	const uint32_t *h_scpu = (const uint32_t *)ceh->scratch_dma.va;
	CHECK(h_scpu[0] == (0x20000000u | (1u << 16) | (4u << 13) | (0x0300u >> 2)));
	CHECK(h_scpu[1] == (uint32_t)NVC6B5_LAUNCH_DMA_FLUSH_ENABLE_TRUE << NVC6B5_LAUNCH_DMA_FLUSH_ENABLE_LO);
	CHECK(h_scpu[2] == (0x20000000u | (1u << 16) | (4u << 13) | (NVC86F_WFI >> 2)));
	CHECK(h_scpu[3] == 0u);
	CHECK(tinynv_vk_chan_close_nowait(ceh) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vmh) == TINYNV_OK);
	mock_gpu_fini(&mh);
}

static void test_circular_scratch_and_mirror_dma_reclaim(void)
{
	mock_gpu_t m;
	mock_gpu_init(&m, 2, 1);
	m.g->dev.class_gpfifo = TINYNV_CLASS_GPFIFO_AMPERE;
	tinynv_vk_vm_t *vm = fake_vm(&m);
	tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);
	ch->engines = TINYNV_VK_ENGINE_ALL;

	tinynv_vk_push_t push = {.va = 0x10000000ull, .size_bytes = 64u, .flags = 0u};
	tinynv_vk_mirror_copy_t mirrors[128];
	for (uint32_t i = 0; i < 128u; i++) {
		mirrors[i] = (tinynv_vk_mirror_copy_t){
			.src_va = (128ull << 30) + (uint64_t)i * 4096ull,
			.dst_va = (192ull << 30) + (uint64_t)i * 4096ull,
			.size_bytes = 4096u,
		};
	}

	/* Phase 1: Healthy pipelined flow (always keeping 2 submits in flight, never idle):
	 * wraps scratch_dma (>2x 64 KiB), mirror_dma (>6x 256 KiB), and GPFIFO (>4x 1024 entries)
	 * with zero extra BAR1 gpget reads (exactly 1 gpput fence readback per submit). */
	for (uint32_t iter = 0; iter < 1200u; iter++) {
		if (iter == 1u)
			m.hw.vram_rd32_count = 0;
		if (ch->fence_seq >= 2u)
			tinynv_vk_vm_fence_write(vm, ch->fence_slot, ch->fence_seq - 1u);
		const int with_mirrors = (iter % 3u) == 0;
		int rc = with_mirrors
			? tinynv_vk_submit_mirrors_nowait(ch, NULL, 0, mirrors, 128u, &push, 1, NULL, 0)
			: tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0);
		CHECK(rc == TINYNV_OK);
		CHECK(tinynv_vk_chan_is_idle(ch) == TINYNV_ERR_NOT_READY);
	}
	CHECK(ch->fence_seq == 1200u);
	CHECK(m.hw.vram_rd32_count == 1199u);

	/* Phase 2: Backpressure recovery — fill until TINYNV_ERR_NOT_READY, then retire to
	 * (fence_seq - 1) (still non-idle!) and confirm retry succeeds immediately. */
	uint32_t backpressure_hits = 0;
	for (uint32_t iter = 0; iter < 200u; iter++) {
		const int with_mirrors = (iter % 2u) == 0;
		int rc = with_mirrors
			? tinynv_vk_submit_mirrors_nowait(ch, NULL, 0, mirrors, 128u, &push, 1, NULL, 0)
			: tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0);
		if (rc == TINYNV_ERR_NOT_READY) {
			backpressure_hits++;
			tinynv_vk_vm_fence_write(vm, ch->fence_slot, ch->fence_seq - 1u);
			rc = with_mirrors
				? tinynv_vk_submit_mirrors_nowait(ch, NULL, 0, mirrors, 128u, &push, 1, NULL, 0)
				: tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0);
		}
		CHECK(rc == TINYNV_OK);
		CHECK(tinynv_vk_chan_is_idle(ch) == TINYNV_ERR_NOT_READY);
	}
	CHECK(backpressure_hits > 0u);
	CHECK(ch->fence_seq == 1400u);

	tinynv_vk_vm_fence_write(vm, ch->fence_slot, ch->fence_seq);
	CHECK(tinynv_vk_chan_is_idle(ch) == TINYNV_OK);
	CHECK(tinynv_vk_chan_close_nowait(ch) == TINYNV_OK);
	CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
	mock_gpu_fini(&m);
}

int main(void)
{
	test_class_constants_and_rm_free_layout();
	test_ptimer_rollover_retry();
	for (int ver = 2; ver <= 3; ver++) {
		test_mmu_pte_kind_sparse_and_multi_root(ver, 0);
		test_mmu_pte_kind_sparse_and_multi_root(ver, 1);
		test_unmap_exact_stale_and_orphan(ver);
		test_unmap_partial_huge(ver);
		test_rebind_and_sparse_inside_huge(ver);
		test_sparse_high_level_and_budget(ver);
	}
	test_vk_sem_slots_and_va_layout();
	test_ring_entry_flags_and_submit_encoding();
	test_strict_geq_encoding();
	test_lifetimes();
	test_sem_slot_isolation();
	test_external_sem_page(2);
	test_external_sem_page(3);
	test_error_codes();
	test_gpfifo_ring_and_scratch_wrap();
	test_teardown_wedges_on_unmap_failure();
	for (int ver = 2; ver <= 3; ver++) {
		test_driver_tree_small_and_huge_cycles(ver);
		test_dual_demote_is_hitless(ver);
	}
	test_unacknowledged_change_wedges_and_pins();
	test_chan_close_latch();
	test_chan_destroy_keeps_unfreed_channel();
	test_sem_read_under_lock();
	test_hung_chan_close_keeps_lock_free();
	test_bo_clear_failure(1);
	test_bo_clear_failure(0);
	test_clear_window_map_failure();
	test_clear_window_refuses_driver_tree();
	test_nowait_submit_idle_and_close();
	test_nowait_faulted_channel();
	test_check_fault_skips_idle_channels();
	test_vm_maps_global_ctx();
	test_leaked_vm_after_failed_invalidate();
	test_vm_create_failure_quarantine();
	test_binds_record_matches_model();
	test_vram_bo_ref_and_forget();
	/* Verify pipelined BAR1 gpput fence (rd32_send -> doorbell) and CUDA ring_pending drain. */
	{
		mock_gpu_t m;
		mock_gpu_init(&m, 2, 1);
		m.g->dev.vram.rd32_send = mmu_mock_vram_rd32_send;
		m.g->dev.vram.rd32_recv = mmu_mock_vram_rd32_recv;
		tinynv_vk_vm_t *vm = fake_vm(&m);
		tinynv_vk_chan_t *ch = fake_chan(&m, vm, 0);
		tinynv_vk_push_t push = {.va = 0x10000000ull, .size_bytes = 64u, .flags = 0u};

		m.hw.vram_rd32_count = 0;
		m.hw.vram_rd32_send_count = 0;
		m.hw.op_log_n = 0;
		CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
		CHECK(m.hw.vram_rd32_count == 0u);
		CHECK(m.hw.vram_rd32_send_count == 1u);
		CHECK(m.hw.op_log_n == 4u);
		CHECK(m.hw.op_log[0] == 1u); /* wr_block(GPFIFO) */
		CHECK(m.hw.op_log[1] == 2u); /* wr32(gpput) */
		CHECK(m.hw.op_log[2] == 3u); /* rd32_send(gpput) */
		CHECK(m.hw.op_log[3] == 5u); /* wr32(TINYNV_DOORBELL) */

		/* Pending CUDA staged ring must be completed (rd32_recv + CUDA doorbell)
		 * before Vulkan issues its own rd32_send so CUDA's reply is never clobbered. */
		tinynv_queue_t cuda_q = {.token = 0xbeefu};
		m.g->ring_q[0] = &cuda_q;
		m.g->ring_n = 1;
		m.g->ring_want = 7u;
		m.g->ring_pending = 1;
		m.g->submit_checked = 1;
		m.hw.pending_val = 7u;
		m.hw.vram_rd32_recv_count = 0;
		m.hw.op_log_n = 0;
		CHECK(tinynv_vk_submit_nowait(ch, NULL, 0, &push, 1, NULL, 0) == TINYNV_OK);
		CHECK(m.g->ring_pending == 0);
		CHECK(m.hw.vram_rd32_recv_count == 1u);
		/* Order: wr_block, wr32(gpput), rd32_recv(CUDA), doorbell(CUDA), rd32_send(VK),
		 * doorbell(VK). */
		CHECK(m.hw.op_log_n == 6u);
		CHECK(m.hw.op_log[0] == 1u);
		CHECK(m.hw.op_log[1] == 2u);
		CHECK(m.hw.op_log[2] == 4u);
		CHECK(m.hw.op_log[3] == 5u);
		CHECK(m.hw.op_log[4] == 3u);
		CHECK(m.hw.op_log[5] == 5u);

		CHECK(tinynv_vk_chan_close_nowait(ch) == TINYNV_OK);
		CHECK(tinynv_vk_vm_destroy(vm) == TINYNV_OK);
		mock_gpu_fini(&m);
	}
	test_submit_bar1_batching_and_gpget_cache();
	test_gart_l2_cache_and_uncached();
	test_mirror_copies_wfi_tail();
	test_mirror_dma_map_failure_cleanup();
	for (int ver = 2; ver <= 3; ver++) {
		test_bo_clear_round_trips(ver);
		test_apply_round_trips(ver);
		test_range_collision_reporting(ver);
		test_run_writes_are_identical(ver);
	}
	test_vk_fault_debugger_decode_and_event_4101();
	test_vk_fault_rc_triggered_and_sm_clamp();
	test_vk_fault_preattached_debugger_and_no_cuda_poll();
	test_vk_fault_rc_stale_cross_runlist_and_retry();
	test_vk_fault_isolated_and_recovered();
	test_vk_fault_state_stays_sticky();
	test_vk_fault_mmu_notice_attribution();
	test_vk_fault_cross_runlist_isolation();
	test_vk_fault_ledger_compaction_and_capacity();
	test_chan_dual_fence_and_async_ce_flush();
	test_circular_scratch_and_mirror_dma_reclaim();
	test_rpc_drain_length_edge_cases();
	test_pt_batch_kill_switch();
	test_cmd_zero_and_window_multi_range();
	printf("test_tinynv_vk: PASS\n");

	return 0;
}
