// The page tables the GPU walks to turn a virtual address into a physical one.
//
// Five or six levels of table, each level covering a fixed span of the address space, and the walk stops as soon as one
// entry can cover what is being mapped. That is what makes a 512 MB mapping cost one entry rather than 131072 of them:
// at a level whose entries each span 512 MB, an aligned 512 MB range fits in one. The traversal below is the oracle's,
// which descends only as far as it must and creates tables on the way down.
//
// Two wrinkles are NVIDIA's rather than ours. One level holds a pair of entries per slot, for big and small pages, so
// its entries are 128 bits and some of its fields start past bit 63. And the levels are numbered from the root, while
// the spans are listed from the smallest page up, so the two are reversed against each other.
#include "internal.h"
#include "mmu.h"
#include "nv_regs.h"
#include "nv_structs.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PAGE 0x1000ull
_Static_assert(PAGE == TINYNV_MAP_PAGE, "this file's page size and the one guarantee 3 refuses against "
                                        "have diverged, so a mapping could be aligned for one and not the other");

// Cached kill switch for page-table batching (default enabled; TINYNV_PT_BATCH=0 disables batching
// independently of TINYNV_FAITHFUL for A/B diagnostics).
static int g_pt_batch_disabled = -1;

static int pt_batch_disabled(void) {
  int v = __atomic_load_n(&g_pt_batch_disabled, __ATOMIC_RELAXED);
  if (v < 0) {
    const char *e = getenv("TINYNV_PT_BATCH");
    v = (e && e[0] == '0' && e[1] == '\0') ? 1 : 0;
    __atomic_store_n(&g_pt_batch_disabled, v, __ATOMIC_RELAXED);
  }
  return v;
}

void tinynv_pt_reload_batch_env(void) {
  __atomic_store_n(&g_pt_batch_disabled, -1, __ATOMIC_RELAXED);
}

// how many entries a table at this level holds, and how much address space each of them covers
static uint64_t pte_covers(tinynv_mm_t *mm, int lv) { return mm->pte_covers[lv]; }
static uint32_t pte_count(tinynv_mm_t *mm, int lv) { return mm->pte_cnt[lv]; }

// the level whose entries are 128 bits, holding a big-page and a small-page half
static int is_dual(tinynv_mm_t *mm, int lv) { return lv == mm->levels - 2; }

static uint32_t pte_index(tinynv_mm_t *mm, int lv, uint64_t va) {
  return (uint32_t)((va / pte_covers(mm, lv)) % pte_count(mm, lv));
}

static uint64_t entry_addr(tinynv_mm_t *mm, const tinynv_pt_t *pt, uint32_t idx) {
  return pt->paddr + (uint64_t)idx * (is_dual(mm, pt->lv) ? 16 : 8);
}

// A 128 bit entry is two 8 byte accesses, not one 16 byte one, and the order is load bearing rather than incidental.
// The half carrying the valid bit is written last, so an entry never exists in a state where the GPU could follow it to
// an address that has not been stored yet; reads take the same two halves in the opposite order.
//
// This matters most on the path it is hardest to see. Over the socket backend each write is its own message, delivered
// in order, so two writes really do put the valid half last from the GPU's point of view. One 16 byte write would be a
// single memcpy into the window on the far side with no ordering promise inside it at all - which looks obviously
// correct and would leave a moment where a half written entry is followable. (Session A's point, and the better half of
// the reason to mirror the recording here rather than tidy it.)
static void entry_read(tinynv_mm_t *mm, const tinynv_pt_t *pt, uint32_t idx, uint64_t w[2]) {
  uint64_t at = entry_addr(mm, pt, idx);
  w[0] = w[1] = 0;
  if (!is_dual(mm, pt->lv)) { nv_rd_block(&mm->dev->vram, at, &w[0], 8); return; }
  nv_rd_block(&mm->dev->vram, at + 8, &w[1], 8);
  nv_rd_block(&mm->dev->vram, at, &w[0], 8);
}

static void entry_write(tinynv_mm_t *mm, const tinynv_pt_t *pt, uint32_t idx, const uint64_t w[2]) {
  uint64_t at = entry_addr(mm, pt, idx);
  nv_wr_block(&mm->dev->vram, at, &w[0], 8);
  if (is_dual(mm, pt->lv)) nv_wr_block(&mm->dev->vram, at + 8, &w[1], 8);
}

// the lowest level holds pages by definition; above it, an entry says whether it is a page or a table
static int words_is_page(tinynv_mm_t *mm, int lv, const uint64_t w[2]) { return lv >= mm->levels - 1 || (w[0] & 1); }

int tinynv_pt_is_page(tinynv_mm_t *mm, const tinynv_pt_t *pt, uint32_t idx) {
  if (pt->lv >= mm->levels - 1) return 1;
  uint64_t w[2];
  entry_read(mm, pt, idx, w);
  return (int)(w[0] & 1);
}

// Whether an entry is valid, decoded from words already read. `page` says how to read it: as a page, whose valid bit is
// VALID, or as a table pointer, which is valid when its aperture is set.
static int words_valid(tinynv_mm_t *mm, int lv, const uint64_t w[2], int page) {
  if (mm->dev->mmu_ver == 2) {
    if (page) return (int)NV_GET_E(w, NV_MMU_VER2_PTE, VALID);
    return is_dual(mm, lv) ? NV_GET_E(w, NV_MMU_VER2_DUAL_PDE, APERTURE_SMALL) != 0
                           : NV_GET_E(w, NV_MMU_VER2_PDE, APERTURE) != 0;
  }
  if (page) return (int)NV_GET_E(w, NV_MMU_VER3_PTE, VALID);
  return is_dual(mm, lv) ? NV_GET_E(w, NV_MMU_VER3_DUAL_PDE, APERTURE_SMALL) != 0
                         : NV_GET_E(w, NV_MMU_VER3_PDE, APERTURE) != 0;
}

int tinynv_pt_valid(tinynv_mm_t *mm, const tinynv_pt_t *pt, uint32_t idx) {
  uint64_t w[2];
  entry_read(mm, pt, idx, w);
  // The oracle reads this entry three times to answer the same question, because its accessor re-reads inside the test
  // that decides how to decode. In faithful mode so does this, so the streams match operation for operation. Not at the
  // lowest level: there the oracle's test answers "a page" without reading anything, so there is nothing to mirror.
  if (tinynv_is_faithful() || pt_batch_disabled()) {
    if (pt->lv < mm->levels - 1) entry_read(mm, pt, idx, w);
    return words_valid(mm, pt->lv, w, tinynv_pt_is_page(mm, pt, idx));
  }
  // Otherwise the words already in hand say whether it is a page; asking again would be a third round trip.
  return words_valid(mm, pt->lv, w, words_is_page(mm, pt->lv, w));
}

// The table an entry points at, from words already read. The second generation's table pointers are spelled _SYS; the
// third's are not, and only its lowest level is.
static uint64_t words_target(tinynv_mm_t *mm, int lv, const uint64_t w[2]) {
  if (mm->dev->mmu_ver == 2) {
    if (is_dual(mm, lv)) return NV_GET_E(w, NV_MMU_VER2_DUAL_PDE, ADDRESS_SMALL_SYS) << 12;
    return NV_GET_E(w, NV_MMU_VER2_PDE, ADDRESS_SYS) << 12;
  }
  if (is_dual(mm, lv)) return NV_GET_E(w, NV_MMU_VER3_DUAL_PDE, ADDRESS_SMALL) << 12;
  return NV_GET_E(w, NV_MMU_VER3_PDE, ADDRESS) << 12;
}

static uint64_t entry_target(tinynv_mm_t *mm, const tinynv_pt_t *pt, uint32_t idx) {
  uint64_t w[2];
  if (tinynv_is_faithful()) entry_read(mm, pt, idx, w); // the oracle's accessor reads once more than it needs to
  entry_read(mm, pt, idx, w);
  return words_target(mm, pt->lv, w);
}

// an entry at this level can cover a whole span only if the level is near the bottom and the physical address lines up
static int supports_huge_page(tinynv_mm_t *mm, const tinynv_pt_t *pt, uint64_t paddr) {
  return pt->lv >= mm->levels - 3 && paddr % pte_covers(mm, pt->lv) == 0;
}

// A sparse entry: absent, but reading as zero and dropping writes instead of faulting. Every level has its own spelling:
// a leaf is an invalid PTE with VOL (v2) or the SPARSE page control field (v3); a table level is an invalid PDE with the
// same marker, and the dual level carries it in both halves. An entry above the leaves can say "sparse" for its whole
// span, which is what lets a gigabyte of sparse address space cost one entry rather than a quarter of a million.
static void encode_sparse(tinynv_mm_t *mm, int lv, uint64_t w[2]) {
  w[0] = w[1] = 0;
  int leaf = lv >= mm->levels - 1;
  if (mm->dev->mmu_ver == 2) {
    if (leaf) {
      NV_PUT(w, NV_MMU_VER2_PTE, VALID, 0);
      NV_PUT(w, NV_MMU_VER2_PTE, VOL, 1);
    } else if (is_dual(mm, lv)) {
      // NO_ATS as every table pointer at these levels carries it, so demoting a sparse entry into a table never flips it
      NV_PUT(w, NV_MMU_VER2_DUAL_PDE, IS_PTE, 0);
      NV_PUT(w, NV_MMU_VER2_DUAL_PDE, APERTURE_BIG, 0);
      NV_PUT(w, NV_MMU_VER2_DUAL_PDE, APERTURE_SMALL, 0);
      NV_PUT(w, NV_MMU_VER2_DUAL_PDE, VOL_BIG, 1);
      NV_PUT(w, NV_MMU_VER2_DUAL_PDE, VOL_SMALL, 1);
      NV_PUT(w, NV_MMU_VER2_DUAL_PDE, NO_ATS, 1);
    } else {
      NV_PUT(w, NV_MMU_VER2_PDE, IS_PTE, 0);
      NV_PUT(w, NV_MMU_VER2_PDE, APERTURE, 0);
      NV_PUT(w, NV_MMU_VER2_PDE, VOL, 1);
      NV_PUT(w, NV_MMU_VER2_PDE, NO_ATS, 1);
    }
    return;
  }
  if (leaf) {
    NV_PUT(w, NV_MMU_VER3_PTE, VALID, 0);
    NV_PUT(w, NV_MMU_VER3_PTE, PCF, TINYNV_PCF_SPARSE);
  } else if (is_dual(mm, lv)) {
    NV_PUT(w, NV_MMU_VER3_DUAL_PDE, IS_PTE, 0);
    NV_PUT(w, NV_MMU_VER3_DUAL_PDE, APERTURE_BIG, 0);
    NV_PUT(w, NV_MMU_VER3_DUAL_PDE, APERTURE_SMALL, 0);
    NV_PUT(w, NV_MMU_VER3_DUAL_PDE, PCF_BIG, TINYNV_PDE_PCF_SPARSE);
    NV_PUT(w, NV_MMU_VER3_DUAL_PDE, PCF_SMALL, TINYNV_PDE_PCF_SPARSE);
  } else {
    NV_PUT(w, NV_MMU_VER3_PDE, IS_PTE, 0);
    NV_PUT(w, NV_MMU_VER3_PDE, APERTURE, 0);
    NV_PUT(w, NV_MMU_VER3_PDE, PCF, TINYNV_PDE_PCF_SPARSE);
  }
}

static void encode_entry(tinynv_mm_t *mm, int lv, uint64_t paddr, int table, uint32_t flags, uint8_t pte_kind,
                         int valid, uint64_t w[2]) {
  w[0] = w[1] = 0;
  if (!table && (flags & TINYNV_PTE_SPARSE)) {
    encode_sparse(mm, lv, w);
    return;
  }
  // The second generation, which is what an Ampere card's tree is made of. Same shape - a leaf, a plain table pointer,
  // and a dual one at the level above the leaves - but three differences that matter: cacheability is a VOL bit rather
  // than a page control field, a table pointer is spelled ADDRESS..._SYS, and a table entry carries NO_ATS where the
  // third generation carries a page control field.
  if (mm->dev->mmu_ver == 2) {
    if (!table) {
      NV_PUT(w, NV_MMU_VER2_PTE, VALID, valid);
      NV_PUT(w, NV_MMU_VER2_PTE, ADDRESS_SYS, paddr >> 12);
      NV_PUT(w, NV_MMU_VER2_PTE, APERTURE, (flags & TINYNV_PTE_SYSMEM) ? 2 : 0);
      NV_PUT(w, NV_MMU_VER2_PTE, KIND, pte_kind);
      NV_PUT(w, NV_MMU_VER2_PTE, VOL, (flags & TINYNV_PTE_UNCACHED) ? 1 : 0);
    } else if (is_dual(mm, lv)) {
      NV_PUT(w, NV_MMU_VER2_DUAL_PDE, IS_PTE, 0);
      NV_PUT(w, NV_MMU_VER2_DUAL_PDE, APERTURE_SMALL, valid ? 1 : 0);
      NV_PUT(w, NV_MMU_VER2_DUAL_PDE, ADDRESS_SMALL_SYS, paddr >> 12);
      NV_PUT(w, NV_MMU_VER2_DUAL_PDE, NO_ATS, 1);
    } else {
      NV_PUT(w, NV_MMU_VER2_PDE, IS_PTE, 0);
      NV_PUT(w, NV_MMU_VER2_PDE, APERTURE, valid ? 1 : 0);
      NV_PUT(w, NV_MMU_VER2_PDE, ADDRESS_SYS, paddr >> 12);
      NV_PUT(w, NV_MMU_VER2_PDE, NO_ATS, 1);
    }
    return;
  }
  if (!table) {
    uint32_t pcf = (flags & TINYNV_PTE_UNCACHED) ? TINYNV_PCF_RW_UNCACHED : TINYNV_PCF_RW_CACHED;
    NV_PUT(w, NV_MMU_VER3_PTE, VALID, valid);
    NV_PUT(w, NV_MMU_VER3_PTE, ADDRESS_SYS, paddr >> 12);
    NV_PUT(w, NV_MMU_VER3_PTE, APERTURE, (flags & TINYNV_PTE_SYSMEM) ? 2 : 0);
    NV_PUT(w, NV_MMU_VER3_PTE, KIND, pte_kind);
    NV_PUT(w, NV_MMU_VER3_PTE, PCF, pcf);
  } else if (is_dual(mm, lv)) {
    NV_PUT(w, NV_MMU_VER3_DUAL_PDE, IS_PTE, 0);
    NV_PUT(w, NV_MMU_VER3_DUAL_PDE, APERTURE_SMALL, valid ? 1 : 0);
    NV_PUT(w, NV_MMU_VER3_DUAL_PDE, ADDRESS_SMALL, paddr >> 12);
    NV_PUT(w, NV_MMU_VER3_DUAL_PDE, PCF_SMALL, 0b10);
  } else {
    NV_PUT(w, NV_MMU_VER3_PDE, IS_PTE, 0);
    NV_PUT(w, NV_MMU_VER3_PDE, APERTURE, valid ? 1 : 0);
    NV_PUT(w, NV_MMU_VER3_PDE, ADDRESS, paddr >> 12);
    NV_PUT(w, NV_MMU_VER3_PDE, PCF, 0b10);
  }
}

void tinynv_pt_set_entry_kind(tinynv_mm_t *mm, const tinynv_pt_t *pt, uint32_t idx, uint64_t paddr,
                              int table, uint32_t flags, uint8_t pte_kind, int valid) {
  uint64_t w[2];
  encode_entry(mm, pt->lv, paddr, table, flags, pte_kind, valid, w);
  entry_write(mm, pt, idx, w);
}

// What one entry is, decoded from words already read, so a caller deciding what to do with an entry pays one read of
// it rather than the three tinynv_pt_valid and tinynv_pt_is_page cost between them. Above the leaves bit 0 is IS_PTE,
// which a valid page also sets as VALID, so it alone separates a huge page from everything else.
static int entry_decode(tinynv_mm_t *mm, int lv, const uint64_t w[2], uint64_t *target) {
  int v2 = mm->dev->mmu_ver == 2;
  if (w[0] & 1) return TINYNV_PT_PAGE;
  if (lv >= mm->levels - 1) {
    if (v2) return NV_GET_E(w, NV_MMU_VER2_PTE, VOL) ? TINYNV_PT_SPARSE : TINYNV_PT_EMPTY;
    return NV_GET_E(w, NV_MMU_VER3_PTE, PCF) == TINYNV_PCF_SPARSE ? TINYNV_PT_SPARSE : TINYNV_PT_EMPTY;
  }
  int dual = is_dual(mm, lv);
  if (v2) {
    if (dual ? NV_GET_E(w, NV_MMU_VER2_DUAL_PDE, APERTURE_SMALL) : NV_GET_E(w, NV_MMU_VER2_PDE, APERTURE)) {
      if (target)
        *target = (dual ? NV_GET_E(w, NV_MMU_VER2_DUAL_PDE, ADDRESS_SMALL_SYS) : NV_GET_E(w, NV_MMU_VER2_PDE, ADDRESS_SYS))
                  << 12;
      return TINYNV_PT_TABLE;
    }
    // VOL_BIG sits on the same bit as a plain entry's VOL
    return NV_GET_E(w, NV_MMU_VER2_PDE, VOL) ? TINYNV_PT_SPARSE : TINYNV_PT_EMPTY;
  }
  if (dual ? NV_GET_E(w, NV_MMU_VER3_DUAL_PDE, APERTURE_SMALL) : NV_GET_E(w, NV_MMU_VER3_PDE, APERTURE)) {
    if (target)
      *target = (dual ? NV_GET_E(w, NV_MMU_VER3_DUAL_PDE, ADDRESS_SMALL) : NV_GET_E(w, NV_MMU_VER3_PDE, ADDRESS)) << 12;
    return TINYNV_PT_TABLE;
  }
  uint64_t pcf = dual ? NV_GET_E(w, NV_MMU_VER3_DUAL_PDE, PCF_BIG) : NV_GET_E(w, NV_MMU_VER3_PDE, PCF);
  return pcf == TINYNV_PDE_PCF_SPARSE ? TINYNV_PT_SPARSE : TINYNV_PT_EMPTY;
}

void tinynv_pt_set_entry(tinynv_mm_t *mm, const tinynv_pt_t *pt, uint32_t idx, uint64_t paddr, int table,
                         uint32_t flags, int valid) {
  tinynv_pt_set_entry_kind(mm, pt, idx, paddr, table, flags, 6, valid);
}

// `root` rather than mm->root_page_table, because a guest's tree is not the driver's. C4b gives a guest its own
// page-table ROOT rather than a window in ours - see docs/driver/libtinynv-design.md §4g - so that a guest VA cannot
// name our memory by construction instead of by comparison. Every caller passes mm->root_page_table today and nothing
// changes; the parameter exists so the second tree is a caller's choice rather than a second copy of this code.
void tinynv_pt_walk_begin(tinynv_pt_walk_t *c, tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, int create) {
  memset(c, 0, sizeof(*c));
  c->mm = mm;
  c->vaddr = vaddr - mm->va_base;
  c->create = create;
  c->depth = 1;
  c->stack[0].pt = (tinynv_pt_t){.paddr = root, .lv = 0};
  c->stack[0].idx = pte_index(mm, 0, c->vaddr);
  c->stack[0].covers = pte_covers(mm, 0);
}

// Step into the table this entry points at, creating and zeroing one if there is nothing there yet.
static int level_down(tinynv_pt_walk_t *c) {
  tinynv_mm_t *mm = c->mm;
  tinynv_pt_frame_t *f = &c->stack[c->depth - 1];
  if (c->depth >= (int)(sizeof(c->stack) / sizeof(*c->stack)))
    return tinynv_fail("the page table walk is deeper than %d levels", c->depth);

  // One read of the entry says whether it is valid, whether it is a page and where it points; a faithful replay keeps
  // the oracle's separate reads of each.
  const int unbatched = tinynv_is_faithful() || pt_batch_disabled();
  uint64_t w[2] = {0, 0};
  int valid;
  if (unbatched) valid = tinynv_pt_valid(mm, &f->pt, f->idx);
  else {
    entry_read(mm, &f->pt, f->idx, w);
    valid = words_valid(mm, f->pt.lv, w, words_is_page(mm, f->pt.lv, w));
  }
  uint64_t made = TINYNV_BAD_ADDR;
  if (!valid) {
    if (!c->create) return tinynv_fail("virtual address %#llx has no page table at level %d",
                                       (unsigned long long)(c->vaddr + mm->va_base), f->pt.lv);
    // Counted, because a guest can choose the shape that makes this expensive and cannot be billed for it otherwise.
    //
    // Guarantee 10 named the dext's 128 mappings as the resource a guest could exhaust. Session C measured that the
    // whole VM spends ONE of those, for the slab, and the guest subdivides it - so a guest cannot reach that budget by
    // asking. The resource it CAN exhaust is this one: every mapping programs entries, entries live in tables this
    // driver allocates, and a table appears at each level a range does not already have. 47 MiB mapped as one range
    // costs a handful; the same 47 MiB as ten thousand 4 KiB ranges far apart costs thousands - and scattered is the
    // cheap direction for the guest and the expensive one for us.
    //
    // A count before a cap, deliberately. The cap wants a number and the number should come off a measurement of real
    // mapping shapes rather than out of my arithmetic, which is how the held-list size nearly got sized against the
    // wrong field this morning.
    mm->tables_made++;
    uint64_t child = tinynv_mm_palloc(mm, PAGE, PAGE, 1, TINYNV_REGION_PTABLE);
    if (child == TINYNV_BAD_ADDR) return -1;
    tinynv_pt_set_entry(mm, &f->pt, f->idx, child, 1, 0, 1);
    made = child;   // what was just written needs no read back
  }
  const int page = unbatched ? tinynv_pt_is_page(mm, &f->pt, f->idx)
                             : made != TINYNV_BAD_ADDR ? f->pt.lv >= mm->levels - 1 : words_is_page(mm, f->pt.lv, w);
  if (page) return tinynv_fail("level %d entry %u is a page where a table was needed", f->pt.lv, f->idx);

  int lv = f->pt.lv + 1;
  tinynv_pt_frame_t *n = &c->stack[c->depth++];
  n->pt = (tinynv_pt_t){.paddr = unbatched ? entry_target(mm, &f->pt, f->idx)
                                           : made != TINYNV_BAD_ADDR ? made : words_target(mm, f->pt.lv, w),
                        .lv = lv};
  n->idx = pte_index(mm, lv, c->vaddr);
  n->covers = pte_covers(mm, lv);
  return 0;
}

// Come back up past any table whose entries this walk has used up, stepping the parent on as it goes.
static void level_up(tinynv_pt_walk_t *c) {
  while (c->depth > 1 && c->stack[c->depth - 1].idx == pte_count(c->mm, c->stack[c->depth - 1].pt.lv)) {
    c->depth--;
    c->stack[c->depth - 1].idx++;
  }
}

// Is this entry a pointer to a table? The lowest level holds none.
static int entry_is_table(tinynv_mm_t *mm, const tinynv_pt_t *pt, uint32_t idx) {
  if (pt->lv >= mm->levels - 1) return 0;
  uint64_t w[2];
  entry_read(mm, pt, idx, w);
  return entry_decode(mm, pt->lv, w, NULL) == TINYNV_PT_TABLE;
}

// The next run of entries at one level that can cover part of this mapping. Returns 1 when it produced a run, 0 when the
// mapping is fully described, and -1 on failure.
//
// A building walk never writes a page over a table that is already there. The driver's own tree keeps its tables when a
// range is unmapped, so the empty 4 KiB table a small mapping left under a 2 MiB entry is still linked when a 2 MiB
// mapping lands on the same address - and a page written over it would unlink that table, and everything under it, for
// good. So the walk descends into it instead, and a run of pages stops short of the next one. Not in a faithful replay:
// the recorded boot never meets an emptied table, and the reads this costs would not be in its stream.
int tinynv_pt_walk_next(tinynv_pt_walk_t *c, uint64_t *size, uint64_t *off, uint64_t paddr, tinynv_pt_run_t *out) {
  tinynv_mm_t *mm = c->mm;
  if (!*size) return 0;

  tinynv_pt_frame_t *f = &c->stack[c->depth - 1];
  const int reuse = c->create && !tinynv_is_faithful();
  if (c->create) {
    // descend until one entry covers no more than what is left, is allowed to be a page, lines up with the address, and
    // is not a table already
    while (f->covers > *size || !supports_huge_page(mm, &f->pt, paddr + *off) || (c->vaddr & (f->covers - 1)) != 0 ||
           (reuse && entry_is_table(mm, &f->pt, f->idx))) {
      if (level_down(c)) return -1;
      f = &c->stack[c->depth - 1];
    }
  } else {
    // looking rather than building: follow tables that already exist, and stop at the first thing that is not one
    while (!tinynv_pt_is_page(mm, &f->pt, f->idx) && tinynv_pt_valid(mm, &f->pt, f->idx)) {
      if (level_down(c)) return -1;
      f = &c->stack[c->depth - 1];
    }
  }

  uint64_t want = *size / f->covers, room = pte_count(mm, f->pt.lv) - f->idx;
  uint32_t entries = (uint32_t)(want < room ? want : room);
  // a walk that is only looking always reports at least one entry, so an unmapped range still yields somewhere to check
  if (!entries && !c->create) entries = 1;
  if (!entries) return tinynv_fail("a page table level covering %#llx cannot describe %#llx bytes",
                                   (unsigned long long)f->covers, (unsigned long long)*size);

  if (reuse && entries > 1 && f->pt.lv < mm->levels - 1) {
    if (pt_batch_disabled()) {
      for (uint32_t e = 1; e < entries; e++) {
        if (entry_is_table(mm, &f->pt, f->idx + e)) {
          entries = e;
          break;
        }
      }
    } else {
      // the entries after the first, in one read: the run ends before the first of them that is a table
      uint32_t step = is_dual(mm, f->pt.lv) ? 2 : 1;
      uint64_t img[PAGE / 8];
      nv_rd_block(&mm->dev->vram, entry_addr(mm, &f->pt, f->idx), img, (size_t)entries * step * 8);
      for (uint32_t e = 1; e < entries; e++) {
        uint64_t w[2] = {img[e * step], step == 2 ? img[e * step + 1] : 0};
        if (entry_decode(mm, f->pt.lv, w, NULL) == TINYNV_PT_TABLE) {
          entries = e;
          break;
        }
      }
    }
  }

  *out = (tinynv_pt_run_t){.pt = f->pt, .idx = f->idx, .entries = entries, .covers = f->covers, .off = *off};
  // A run can cover more than was asked for: a walk that is only looking reports one entry even when that entry spans
  // far more than the range. The oracle lets its remaining size go negative and stops; unsigned arithmetic here would
  // wrap instead and walk the rest of the address space, so it saturates at zero.
  uint64_t step = (uint64_t)entries * f->covers;
  *size = step >= *size ? 0 : *size - step;
  *off += step;
  c->vaddr += step;
  f->idx += entries;
  level_up(c);
  return 1;
}

// The chain of tables a range lives under, root first. Creating them is the point: GSP-RM is handed these addresses so
// that it and the driver agree on the tables from the start, rather than discovering each other's later.
int tinynv_mm_page_tables(tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, uint64_t size, tinynv_pt_t *out, int *n) {
  tinynv_pt_walk_t c;
  tinynv_pt_walk_begin(&c, mm, root, vaddr, 1);
  tinynv_pt_run_t run;
  uint64_t left = size, off = 0;
  int rc = tinynv_pt_walk_next(&c, &left, &off, 0, &run);
  if (rc < 0) return -1;
  if (!rc) return tinynv_fail("a zero sized range has no page tables");
  for (int i = 0; i < c.depth; i++) out[i] = c.stack[i].pt;
  *n = c.depth;
  return 0;
}


// Map physical memory at a virtual address.
//
// Two passes, as the oracle does them. The first only looks, and refuses if anything in the range is already mapped -
// silently mapping over a live range is the kind of fault that surfaces a long way from its cause. The second builds the
// tables and writes the entries.
// Is any part of this range already mapped?
//
// Asking that needs one walk per entry, not one walk per run. A walk reports a run of neighbouring entries, but it only
// descended for the first of them: the rest are at that level whatever they are, and at a level above the leaves a
// valid entry is a page table, not a page. Page tables are never freed - an allocation that is unmapped leaves its
// empty tables behind for the next one - so treating "valid" as "mapped" across a run reports a collision with a table
// that describes nothing at all.
//
// That is not theoretical: it refused thirteen allocations in a real ggml run, on non-round sizes that happened to span
// a 2 MB region whose table had outlived its pages. The address it named was genuinely free, which is what made it
// confusing - the driver was right that something was there and wrong about what.
//
// Walking per entry is not slow: an invalid entry high in the tree skips everything beneath it in one step.
// What the collision actually was, filled in beside the address so a refusal names the entry rather than only the
// address. "0x1000000000 is already mapped" is true and useless; which level, which index and what the entry holds is
// the difference between reading this code and fixing it.
static int clash_lv = -1, clash_idx = -1;
static uint64_t clash_entry;

static int range_is_mapped(tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, uint64_t size, uint64_t *where) {
  tinynv_pt_walk_t look;
  tinynv_pt_walk_begin(&look, mm, root, vaddr, 0);
  uint64_t left = size, off = 0;
  tinynv_pt_run_t run;
  int rc;
  while ((rc = tinynv_pt_walk_next(&look, &left, &off, 0, &run)) > 0)
    for (uint32_t e = 0; e < run.entries; e++) {
      if (!tinynv_pt_valid(mm, &run.pt, run.idx + e)) continue;
      uint64_t at = vaddr + run.off + (uint64_t)e * run.covers;
      if (tinynv_pt_is_page(mm, &run.pt, run.idx + e)) {
        if (where) *where = at;
        uint64_t w[2] = {0, 0};
        entry_read(mm, &run.pt, run.idx + e, w);
        clash_lv = run.pt.lv; clash_idx = (int)(run.idx + e); clash_entry = w[0];
        return 1;
      }
      // Valid and not a page: a table an earlier mapping left behind. Whether this range is free depends on what is
      // under it, so look there - and only here, which is why the reads this makes are the reads it always made
      // except in the case that used to be answered wrongly.
      uint64_t sub = run.covers < size ? run.covers : size;
      int deeper = range_is_mapped(mm, root, at, sub, where);
      if (deeper) return deeper;
    }
  return rc < 0 ? -1 : 0;
}

// The same question, asked of a table directly. The walk above restarts from the root for every table it recurses into
// and reads each entry two or three times to decide what it is; over a bus where every read is a round trip that is most
// of what a mapping costs. This one reads the span of entries a range touches in a table with ONE read, decodes them in
// memory, and recurses straight into the child's address. What it reports is what the walk reports - a page, wherever
// the range meets one, with the same level, index and entry, and a table is looked inside rather than counted - except
// that the address is the first one of the entry inside the range, which is what the walk's was whenever the range
// started on an entry boundary and a shifted guess when it did not. Not used in a faithful replay, whose recording holds
// the walk's reads.
//
// lo and hi are relative to the start of the address space, as is `base`, where this table's first entry begins.
static int range_is_mapped_fast(tinynv_mm_t *mm, uint64_t table, int lv, uint64_t base, uint64_t lo, uint64_t hi,
                                uint64_t *where) {
  uint64_t covers = pte_covers(mm, lv);
  uint32_t count = pte_count(mm, lv), step = is_dual(mm, lv) ? 2 : 1;
  uint32_t first = (uint32_t)((lo - base) / covers), last = (uint32_t)((hi - 1 - base) / covers);
  if (last >= count) last = count - 1;
  tinynv_pt_t pt = {.paddr = table, .lv = lv};
  uint64_t img[PAGE / 8];
  nv_rd_block(&mm->dev->vram, entry_addr(mm, &pt, first), img, (size_t)(last - first + 1) * step * 8);
  for (uint32_t i = first; i <= last; i++) {
    const uint64_t *e = &img[(i - first) * step];
    uint64_t w[2] = {e[0], step == 2 ? e[1] : 0}, child = 0;
    int k = entry_decode(mm, lv, w, &child);
    if (k != TINYNV_PT_PAGE && k != TINYNV_PT_TABLE) continue;
    uint64_t e_lo = base + (uint64_t)i * covers, e_hi = e_lo + covers;
    uint64_t c_lo = lo > e_lo ? lo : e_lo, c_hi = hi < e_hi ? hi : e_hi;
    if (k == TINYNV_PT_PAGE) {
      if (where) *where = c_lo + mm->va_base;
      clash_lv = lv; clash_idx = (int)i; clash_entry = w[0];
      return 1;
    }
    int deeper = range_is_mapped_fast(mm, child, lv + 1, e_lo, c_lo, c_hi, where);
    if (deeper) return deeper;
  }
  return 0;
}

// Is any part of this range mapped? One answer, whichever way it is found.
static int range_in_use(tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, uint64_t size, uint64_t *where) {
  if (tinynv_is_faithful() || pt_batch_disabled()) return range_is_mapped(mm, root, vaddr, size, where);
  uint64_t lo = vaddr - mm->va_base;
  return range_is_mapped_fast(mm, root, 0, 0, lo, lo + size, where);
}

// Tell the GPU to forget the translations it has cached, and WAIT for it to have done so.
//
// Two things were missing here and both are the same hazard this driver already found once, in tinynv_submit.
//
// The entries go to video memory and this register is in the other window. Ordering holds along a path and not between
// two of them, so without a read on the entry path first, the invalidate can execute AHEAD of the writes it is meant to
// make visible - and the GPU then re-caches exactly the stale translations this call exists to remove. Reading one of
// the entries back is the fence, and it cannot pass the writes before it.
//
// And bit 31 is TRIGGER, not a doorbell: the hardware clears it when the invalidate has completed, which is why an ACK
// field exists at 8:7. Returning without waiting means the caller is free to hand the underlying page back to the
// allocator while the GPU is still able to reach it. On a host page that is not a stale mapping, it is a DMA into
// memory that now belongs to something else - and what lands there is whatever the engine was writing, which is why
// this was found as tensor floats inside another library's hash table rather than as a fault.
static int mmu_invalidate(tinynv_mm_t *mm, uint64_t root) {
  // The fence. Any read on the video-memory path serves; the page directory's own root is one this driver always has.
  (void)nv_rd32(&mm->dev->vram, root);
  tinynv_wr32(mm->dev, NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE,
              (1u << 0) | (1u << 1) | (1u << 6) | (1u << 31));
  // Then wait for it. A generous deadline, because the cost of being wrong in the other direction is a page handed back
  // while the engine can still write to it, and this is not on the launch path - it happens when a mapping changes.
  double deadline = tinynv_now_s() + 1.0;
  for (;;) {
    if (!(tinynv_rd32(mm->dev, NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE) & (1u << 31))) return 0;
    if (tinynv_now_s() > deadline)
      return tinynv_fail("the mmu did not finish invalidating within a second; a page freed now could still be written "
                         "by the engine");
  }
}

// Which region a physical address came out of, so it goes back to the allocator that handed it out.
static tinynv_region_t *region_of(tinynv_mm_t *mm, uint64_t paddr) {
  tinynv_region_t *r[3] = {&mm->boot, &mm->ptable, &mm->pa};
  for (int i = 0; i < 3; i++)
    if (r[i]->alloc && paddr >= r[i]->base && paddr < r[i]->base + r[i]->size) return r[i];
  return NULL;
}

void tinynv_mm_pfree(tinynv_mm_t *mm, uint64_t paddr) {
  if (!mm || paddr == TINYNV_BAD_ADDR) return;
  tinynv_region_t *r = region_of(mm, paddr);
  if (r && r->alloc) tinynv_tlsf_release(r->alloc, paddr);
}

// How much address space one tree describes: the root's entries times what each covers.
static uint64_t tree_span(tinynv_mm_t *mm) { return pte_covers(mm, 0) * pte_count(mm, 0); }

// One change to a range of a tree, applied entry by entry.
//
// The look-only walk above reports a run of entries at whatever level it stopped, which is right for the driver's own
// mappings - it only ever unmaps exactly what it mapped, so the run's shape is the mapping's shape - and wrong for any
// other range. An unmap that started in an empty 2 MiB entry reported its neighbours as empty too, skipping a live
// table beside it; one that began inside a 2 MiB page cleared the whole page. This visits every entry the range
// touches at every level it reaches, and decides per entry:
//
//   - covered whole, and the change can be said at this level: say it here. A table that was there is retired (its
//     memory released once the invalidate has confirmed the walker forgot it), but only in a tree that is not the
//     driver's own; the driver's keeps its tables, which GSP-RM was told about.
//   - covered in part: descend, first turning a huge page or a sparse entry into a table that says the same thing one
//     level down (demotion), so the part outside the range keeps translating exactly as it did.
typedef enum { PT_OP_MAP, PT_OP_SPARSE, PT_OP_UNMAP } pt_op_kind_t;

typedef struct {
  tinynv_mm_t *mm;
  pt_op_kind_t kind;
  int free_tables;             // a guest tree: tables that stop describing anything are given back
  tinynv_pt_budget_t *budget;  // optional cap on the tables this tree may hold
  // PT_OP_MAP: the physical pieces, and a cursor into them. Entries are visited in address order, so the cursor only
  // moves forward.
  const tinynv_paddr_range_t *r;
  int nr, ri;
  uint64_t r_va;  // the address range ri starts at
  uint32_t flags;
  uint8_t pte_kind;
  // tables taken out of the tree, released only after the invalidate
  uint64_t *dead;
  size_t ndead, cap;
} pt_op_t;

// The physical address behind `va`, and how far the physical piece it falls in runs on from there.
static uint64_t pt_paddr_at(pt_op_t *o, uint64_t va, uint64_t *run) {
  while (o->ri < o->nr - 1 && va >= o->r_va + o->r[o->ri].size) o->r_va += o->r[o->ri++].size;
  uint64_t in = va - o->r_va;
  if (run) *run = o->r[o->ri].size - in;
  return o->r[o->ri].paddr + in;
}

// Can a whole entry at this level, starting at e_lo, carry the change by itself?
static int pt_whole(pt_op_t *o, int lv, uint64_t e_lo) {
  if (o->kind == PT_OP_UNMAP) return 1;
  if (o->kind == PT_OP_SPARSE) return lv > 0;
  if (lv < o->mm->levels - 3) return 0;
  uint64_t run, covers = pte_covers(o->mm, lv), pa = pt_paddr_at(o, e_lo, &run);
  return pa % covers == 0 && run >= covers;
}

// A new table one level down: zeroed, or written whole from `image` before anything can point at it. Counted, because a
// guest chooses the shape that makes these expensive and cannot be billed for them otherwise; capped by the budget.
static uint64_t pt_table_new(pt_op_t *o, int lv, const uint64_t *image) {
  tinynv_mm_t *mm = o->mm;
  if (o->budget && o->budget->tables >= o->budget->limit) {
    tinynv_fail("this address space already holds its budget of %llu page tables",
                (unsigned long long)o->budget->limit);
    return TINYNV_BAD_ADDR;
  }
  uint64_t t = tinynv_mm_palloc(mm, PAGE, PAGE, image == NULL, TINYNV_REGION_PTABLE);
  if (t == TINYNV_BAD_ADDR) return t;
  if (image) nv_wr_block(&mm->dev->vram, t, image, (size_t)pte_count(mm, lv) * (is_dual(mm, lv) ? 16 : 8));
  mm->tables_made++;
  if (o->budget) o->budget->tables++;
  return t;
}

// A huge page or a sparse entry, as a table of the level below saying the same thing entry by entry. The table is
// complete before the entry above is pointed at it: until that write the walker sees the old entry, after it the new
// table, and both translate every address identically - so nothing outside the range ever changes, not even briefly.
//
// At the dual level "that write" is two, and here the order is the reverse of entry_write's. The old entry is decided by
// its first half - IS_PTE for a page, the big half's sparse marker for a sparse entry - and the new table by its second,
// the small half's aperture and address. Writing the first half first would clear the old meaning before the new one
// exists, and for the moment between the two the whole 2 MiB would read as empty to everything still using it. Second
// half first: while IS_PTE is set the walker ignores it, and for a sparse entry it names a table that is already
// complete, so the second write only takes away a marker the table has replaced.
static uint64_t pt_demote(pt_op_t *o, const tinynv_pt_t *pt, uint32_t idx, const uint64_t w[2], int kind) {
  tinynv_mm_t *mm = o->mm;
  int clv = pt->lv + 1, v2 = mm->dev->mmu_ver == 2;
  uint32_t n = pte_count(mm, clv), step = is_dual(mm, clv) ? 2 : 1;
  uint64_t image[PAGE / 8], e[2] = {0, 0};
  uint64_t base = v2 ? NV_GET_E(w, NV_MMU_VER2_PTE, ADDRESS_SYS) << 12 : NV_GET_E(w, NV_MMU_VER3_PTE, ADDRESS_SYS) << 12;
  if (kind == TINYNV_PT_SPARSE) encode_sparse(mm, clv, e);
  for (uint32_t i = 0; i < n; i++) {
    if (kind == TINYNV_PT_PAGE) {
      // the same page, aperture, cacheability and kind; only the address moves on by what one child covers
      e[0] = w[0];
      e[1] = 0;
      uint64_t a = (base + (uint64_t)i * pte_covers(mm, clv)) >> 12;
      if (v2) NV_PUT(e, NV_MMU_VER2_PTE, ADDRESS_SYS, a);
      else NV_PUT(e, NV_MMU_VER3_PTE, ADDRESS_SYS, a);
    }
    image[i * step] = e[0];
    if (step == 2) image[i * step + 1] = e[1];
  }
  uint64_t t = pt_table_new(o, clv, image);
  if (t == TINYNV_BAD_ADDR) return t;
  uint64_t p[2], at = entry_addr(mm, pt, idx);
  encode_entry(mm, pt->lv, t, 1, 0, TINYNV_PTE_KIND_GENERIC, 1, p);
  if (is_dual(mm, pt->lv)) nv_wr_block(&mm->dev->vram, at + 8, &p[1], 8);
  nv_wr_block(&mm->dev->vram, at, &p[0], 8);
  return t;
}

// Take a table and every table under it out of service. Nothing is released here: the tables are still linked until
// the caller overwrites the entry above, and still cached by the walker until the invalidate after that.
static int pt_retire(pt_op_t *o, uint64_t table, int lv) {
  tinynv_mm_t *mm = o->mm;
  if (lv < mm->levels - 1) {
    uint32_t n = pte_count(mm, lv), step = is_dual(mm, lv) ? 2 : 1;
    if (!tinynv_is_faithful() && pt_batch_disabled()) {
      tinynv_pt_t pt = {.paddr = table, .lv = lv};
      for (uint32_t i = 0; i < n; i++) {
        uint64_t w[2], child = 0;
        entry_read(mm, &pt, i, w);
        if (entry_decode(mm, lv, w, &child) == TINYNV_PT_TABLE && pt_retire(o, child, lv + 1)) return -1;
      }
    } else {
      uint64_t img[PAGE / 8];
      nv_rd_block(&mm->dev->vram, table, img, (size_t)n * step * 8);   // one read for the table, not one per entry
      for (uint32_t i = 0; i < n; i++) {
        uint64_t w[2] = {img[i * step], step == 2 ? img[i * step + 1] : 0}, child = 0;
        if (entry_decode(mm, lv, w, &child) == TINYNV_PT_TABLE && pt_retire(o, child, lv + 1)) return -1;
      }
    }
  }
  if (o->ndead == o->cap) {
    size_t cap = o->cap ? o->cap * 2 : 16;
    uint64_t *bigger = realloc(o->dead, cap * sizeof(*bigger));
    if (!bigger) return tinynv_fail("out of memory listing the page tables a range no longer needs");
    o->dead = bigger;
    o->cap = cap;
  }
  o->dead[o->ndead++] = table;
  return 0;
}

// Apply the change to [lo, hi) inside one table at level lv whose first entry starts at `base`. All three addresses
// are relative to the start of the address space.
static int pt_apply(pt_op_t *o, uint64_t table, int lv, uint64_t base, uint64_t lo, uint64_t hi) {
  tinynv_mm_t *mm = o->mm;
  uint64_t covers = pte_covers(mm, lv);
  uint32_t first = (uint32_t)((lo - base) / covers), last = (uint32_t)((hi - 1 - base) / covers);
  tinynv_pt_t pt = {.paddr = table, .lv = lv};

  if (lv == mm->levels - 1) {
    // the leaves: nothing below to keep, so no reads - every entry in the range is written, as one block unless
    // batching is disabled via TINYNV_PT_BATCH=0 (faithful mode keeps its existing behavior unchanged).
    const int unbatched_leaf = !tinynv_is_faithful() && pt_batch_disabled();
    uint64_t img[PAGE / 8], e[2];
    for (uint32_t i = first; i <= last; i++) {
      e[0] = e[1] = 0;
      if (o->kind == PT_OP_SPARSE) encode_sparse(mm, lv, e);
      else if (o->kind == PT_OP_MAP)
        encode_entry(mm, lv, pt_paddr_at(o, base + (uint64_t)i * covers, NULL), 0, o->flags, o->pte_kind, 1, e);
      if (unbatched_leaf) entry_write(mm, &pt, i, e);
      else img[i - first] = e[0];
    }
    if (!unbatched_leaf)
      nv_wr_block(&mm->dev->vram, entry_addr(mm, &pt, first), img, (size_t)(last - first + 1) * 8);
    return 0;
  }

  // The entries this range touches, in one read when it touches several. Entry i's words are only ever changed by
  // iteration i, so words read ahead are as current as ones read in turn. Not in a faithful replay, which reads each.
  const uint32_t step = is_dual(mm, lv) ? 2 : 1;
  uint64_t span[PAGE / 8];
  const int batched = !(tinynv_is_faithful() || pt_batch_disabled()) && last > first;
  if (batched) nv_rd_block(&mm->dev->vram, entry_addr(mm, &pt, first), span, (size_t)(last - first + 1) * step * 8);

  for (uint32_t i = first; i <= last; i++) {
    uint64_t e_lo = base + (uint64_t)i * covers, e_hi = e_lo + covers;
    uint64_t c_lo = lo > e_lo ? lo : e_lo, c_hi = hi < e_hi ? hi : e_hi;
    uint64_t w[2], child = 0;
    if (batched) {
      w[0] = span[(i - first) * step];
      w[1] = step == 2 ? span[(i - first) * step + 1] : 0;
    } else {
      entry_read(mm, &pt, i, w);
    }
    int k = entry_decode(mm, lv, w, &child), rc;

    if (c_lo == e_lo && c_hi == e_hi && pt_whole(o, lv, e_lo)) {
      if (k == TINYNV_PT_TABLE) {
        if (!o->free_tables) {
          if ((rc = pt_apply(o, child, lv + 1, e_lo, c_lo, c_hi))) return rc;
          continue;
        }
        size_t mark = o->ndead;
        if (pt_retire(o, child, lv + 1)) { o->ndead = mark; return TINYNV_MM_ENOMEM; }
      } else if ((k == TINYNV_PT_EMPTY && o->kind == PT_OP_UNMAP) || (k == TINYNV_PT_SPARSE && o->kind == PT_OP_SPARSE)) {
        continue;   // already says what it should
      }
      uint64_t e[2] = {0, 0};
      if (o->kind == PT_OP_SPARSE) encode_sparse(mm, lv, e);
      else if (o->kind == PT_OP_MAP) encode_entry(mm, lv, pt_paddr_at(o, e_lo, NULL), 0, o->flags, o->pte_kind, 1, e);
      entry_write(mm, &pt, i, e);
      continue;
    }

    if (k == TINYNV_PT_EMPTY) {
      if (o->kind == PT_OP_UNMAP) continue;   // nothing under it to take out
      if ((child = pt_table_new(o, lv + 1, NULL)) == TINYNV_BAD_ADDR) return TINYNV_MM_ENOMEM;
      tinynv_pt_set_entry(mm, &pt, i, child, 1, 0, 1);
    } else if (k == TINYNV_PT_SPARSE && o->kind == PT_OP_SPARSE) {
      continue;   // part of a range that is sparse already is sparse
    } else if (k != TINYNV_PT_TABLE) {
      if ((child = pt_demote(o, &pt, i, w, k)) == TINYNV_BAD_ADDR) return TINYNV_MM_ENOMEM;
    }
    if ((rc = pt_apply(o, child, lv + 1, e_lo, c_lo, c_hi))) return rc;
  }
  return 0;
}

// The invalidate, whether or not the change completed - entries written before a failure are as live as any - and then
// the retired tables. If the MMU never acknowledged, the walker may still hold them, so they are leaked; and the device
// is marked wedged whether or not there were any, for the reason tinynv_vmap_free gives: entries were written that the
// walker may not have seen, so what they pointed at before may still be reachable, and memory something may still
// reach is never handed out again.
static int pt_finish(pt_op_t *o, uint64_t root, int rc) {
  tinynv_mm_t *mm = o->mm;
  int inv = mmu_invalidate(mm, root);
  if (inv) {
    mm->wedged = 1;
    if (o->ndead) {
      mm->leaked_bytes += (uint64_t)o->ndead * PAGE;
      mm->leaked_n++;
    }
  } else {
    for (size_t i = 0; i < o->ndead; i++) tinynv_mm_pfree(mm, o->dead[i]);
  }
  // Retired tables have left the tree either way. Leaked ones were counted above, not again at VM teardown.
  if (o->budget) o->budget->tables -= o->ndead < o->budget->tables ? o->ndead : o->budget->tables;
  free(o->dead);
  return rc ? rc : inv ? -1 : 0;
}

static int check_range(tinynv_mm_t *mm, uint64_t vaddr, uint64_t size, const char *what) {
  if (!size || (vaddr & (PAGE - 1)) || (size & (PAGE - 1)) || vaddr < mm->va_base ||
      vaddr - mm->va_base > tree_span(mm) || size > tree_span(mm) - (vaddr - mm->va_base))
    return tinynv_fail("%s %#llx+%#llx must be non-zero, 4 KiB aligned and inside the address space", what,
                       (unsigned long long)vaddr, (unsigned long long)size), TINYNV_MM_EINVAL;
  return 0;
}

static int map_range(tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, uint64_t size, const tinynv_paddr_range_t *paddrs,
                     int npaddrs, uint32_t flags, uint8_t pte_kind, int allow_overwrite, int fresh,
                     tinynv_pt_budget_t *budget) {
  int rc = check_range(mm, vaddr, size, "mapping");
  if (rc) return rc;
  if (!tinynv_pte_kind_valid(mm->dev->mmu_ver, pte_kind))
    return tinynv_fail("unsupported page kind %#x for MMU v%d", pte_kind, mm->dev->mmu_ver), TINYNV_MM_EINVAL;
  uint64_t total = 0;
  for (int i = 0; i < npaddrs; i++) {
    if (!paddrs[i].size || (paddrs[i].paddr & (PAGE - 1)) || (paddrs[i].size & (PAGE - 1)))
      return tinynv_fail("mapping physical range %#llx+%#llx must be non-zero and 4 KiB aligned",
                         (unsigned long long)paddrs[i].paddr, (unsigned long long)paddrs[i].size), TINYNV_MM_EINVAL;
    total += paddrs[i].size;
  }
  if (total != size)
    return tinynv_fail("mapping %#llx bytes from ranges totalling %#llx", (unsigned long long)size,
                       (unsigned long long)total), TINYNV_MM_EINVAL;

  if (allow_overwrite) {
    pt_op_t o = {.mm = mm, .kind = PT_OP_MAP, .free_tables = root != mm->root_page_table, .budget = budget,
                 .r = paddrs, .nr = npaddrs, .r_va = vaddr - mm->va_base, .flags = flags, .pte_kind = pte_kind};
    rc = pt_apply(&o, root, 0, 0, vaddr - mm->va_base, vaddr - mm->va_base + size);
    return pt_finish(&o, root, rc);
  }

  // A range just handed out by the address allocator holds no page - everything that ever had one unmapped it first -
  // so there is nothing to find, and looking costs reads. It may still sit under tables an earlier mapping left behind;
  // the walk below descends into those rather than replacing them. A faithful replay looks regardless.
  uint64_t clash = 0;
  int busy = fresh && !(tinynv_is_faithful() || pt_batch_disabled()) ? 0 : range_in_use(mm, root, vaddr, size, &clash);
  if (busy < 0) return -1;
  if (busy)
    return tinynv_fail("mapping %#llx+%#llx: %#llx is already mapped by level %d entry %d = %#llx (of %d levels)",
                       (unsigned long long)vaddr, (unsigned long long)size, (unsigned long long)clash,
                       clash_lv, clash_idx, (unsigned long long)clash_entry, mm->levels);

  tinynv_pt_run_t run;
  uint64_t left, off;
  tinynv_pt_walk_t build;
  tinynv_pt_walk_begin(&build, mm, root, vaddr, 1);
  for (int i = 0; i < npaddrs; i++) {
    left = paddrs[i].size;
    off = 0;
    while ((rc = tinynv_pt_walk_next(&build, &left, &off, paddrs[i].paddr, &run)) > 0) {
      const uint64_t pa = paddrs[i].paddr + run.off;
      if (!(tinynv_is_faithful() || pt_batch_disabled()) && run.entries > 1 && !is_dual(mm, run.pt.lv)) {
        // single-word entries side by side: one write for the run. A 128 bit entry keeps its two ordered writes.
        uint64_t img[PAGE / 8], w[2];
        for (uint32_t e = 0; e < run.entries; e++) {
          encode_entry(mm, run.pt.lv, pa + (uint64_t)e * run.covers, 0, flags, pte_kind, 1, w);
          img[e] = w[0];
        }
        nv_wr_block(&mm->dev->vram, entry_addr(mm, &run.pt, run.idx), img, (size_t)run.entries * 8);
        continue;
      }
      for (uint32_t e = 0; e < run.entries; e++)
        tinynv_pt_set_entry_kind(mm, &run.pt, run.idx + e, pa + (uint64_t)e * run.covers, 0, flags, pte_kind, 1);
    }
    if (rc < 0) return -1;
  }

  // Mapping stays fire-and-forget on purpose, and the asymmetry is the point. If this invalidate runs ahead of the
  // entries it publishes, the gpu re-caches an absent translation and the next access FAULTS - loud, attributable, and
  // something this driver reports. Unmapping has the opposite failure and it is silent, so that is where the cost of
  // fencing and waiting is worth paying. Keeping this one as it was also keeps the recorded boot valid as an oracle:
  // the boot maps constantly and unmaps nothing, so a read added here would diverge from a recording of a driver that
  // never took it. (A mapping that may replace live translations - allow_overwrite above - waits, because what it
  // replaces is exactly the silent case.)
  tinynv_wr32(mm->dev, NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE, (1u << 0) | (1u << 1) | (1u << 6) | (1u << 31));
  return 0;
}

int tinynv_mm_map_range_ext(tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, uint64_t size,
                            const tinynv_paddr_range_t *paddrs, int npaddrs, uint32_t flags,
                            uint8_t pte_kind, int allow_overwrite, tinynv_pt_budget_t *budget) {
  return map_range(mm, root, vaddr, size, paddrs, npaddrs, flags, pte_kind, allow_overwrite, 0, budget);
}

int tinynv_mm_map_range(tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, uint64_t size,
                        const tinynv_paddr_range_t *paddrs, int npaddrs, uint32_t flags) {
  return map_range(mm, root, vaddr, size, paddrs, npaddrs, flags, TINYNV_PTE_KIND_GENERIC, 0, 0, NULL);
}

int tinynv_mm_map_range_fresh(tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, uint64_t size,
                              const tinynv_paddr_range_t *paddrs, int npaddrs, uint32_t flags) {
  return map_range(mm, root, vaddr, size, paddrs, npaddrs, flags, TINYNV_PTE_KIND_GENERIC, 0, 1, NULL);
}

// Sparse at the highest level each part of the range lines up with: a gigabyte on a gigabyte boundary is a couple of
// entries in tables that mostly exist already, where 4 KiB leaves for it were 514 tables and 262144 entry writes.
int tinynv_mm_map_sparse(tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, uint64_t size, tinynv_pt_budget_t *budget) {
  int rc = check_range(mm, vaddr, size, "sparse range");
  if (rc) return rc;
  pt_op_t o = {.mm = mm, .kind = PT_OP_SPARSE, .free_tables = root != mm->root_page_table, .budget = budget};
  rc = pt_apply(&o, root, 0, 0, vaddr - mm->va_base, vaddr - mm->va_base + size);
  return pt_finish(&o, root, rc);
}

// Take a range out of the page tables - exactly that range, whatever shape the mappings under it have. The entries are
// cleared before the memory behind them is handed back, in that order and not the other way round: an entry left
// pointing at memory that now belongs to something else turns a kernel reading past the end of its buffer into
// corruption of live data instead of a fault.
int tinynv_mm_unmap_range(tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, uint64_t size, tinynv_pt_budget_t *budget) {
  int rc = check_range(mm, vaddr, size, "unmapping");
  if (rc) return rc;
  pt_op_t o = {.mm = mm, .kind = PT_OP_UNMAP, .free_tables = root != mm->root_page_table, .budget = budget};
  rc = pt_apply(&o, root, 0, 0, vaddr - mm->va_base, vaddr - mm->va_base + size);
  return pt_finish(&o, root, rc);
}

int tinynv_mm_unmap_all(tinynv_mm_t *mm, uint64_t root, tinynv_pt_budget_t *budget) {
  return tinynv_mm_unmap_range(mm, root, mm->va_base, tree_span(mm), budget);
}

int tinynv_pt_lookup(tinynv_mm_t *mm, uint64_t root, uint64_t vaddr, int *lv_out, uint64_t w_out[2]) {
  uint64_t table = root, va = vaddr - mm->va_base;
  for (int lv = 0;; lv++) {
    tinynv_pt_t pt = {.paddr = table, .lv = lv};
    uint64_t w[2], child = 0;
    entry_read(mm, &pt, pte_index(mm, lv, va), w);
    int k = entry_decode(mm, lv, w, &child);
    if (k != TINYNV_PT_TABLE) {
      if (lv_out) *lv_out = lv;
      if (w_out) w_out[0] = w[0], w_out[1] = w[1];
      return k;
    }
    table = child;
  }
}

uint64_t tinynv_mm_vm_root_alloc(tinynv_mm_t *mm) {
  return tinynv_mm_palloc(mm, PAGE, PAGE, 1, TINYNV_REGION_PTABLE);
}

// The caller has already emptied the tree and invalidated (tinynv_mm_unmap_all), so nothing can be walking it.
void tinynv_mm_vm_root_free(tinynv_mm_t *mm, uint64_t root) {
  if (!mm || root == TINYNV_BAD_ADDR || root == mm->root_page_table) return;
  pt_op_t o = {.mm = mm};
  (void)pt_retire(&o, root, 0);   // on failure the tables it did not reach are leaked, never freed while linked
  for (size_t i = 0; i < o.ndead; i++) tinynv_mm_pfree(mm, o.dead[i]);
  free(o.dead);
}

// Give a buffer back: the mapping, the addresses, and the memory itself.
//
// Until the driver started serving a caller that allocates and frees, nothing was ever freed - the boot allocates once
// and keeps everything - and this released nothing at all. That is survivable in a boot and not in a driver under
// llama.cpp, which allocates and frees continuously: it would run for a while and then stop, out of address space
// rather than out of memory, which is a confusing way to fail.
void tinynv_vmap_free(tinynv_mm_t *mm, tinynv_vmap_t *m) {
  if (!m->size) { free(m->ranges); memset(m, 0, sizeof(*m)); return; }
  // The one failure this call can report is the one that matters here, and it used to be discarded. mmu_invalidate
  // waits a second for the MMU to acknowledge and, on timeout, says "a page freed now could still be written by the
  // engine" - and then this function released the VA and handed the physical pages back to the allocator anyway.
  //
  // The page tables are correct in that case: the entries ARE cleared before the invalidate. What is stale is a TLB,
  // over memory that has been recycled. Session C demonstrated it rather than arguing it - stall the modelled MMU,
  // free 2 MiB, un-stall, allocate the same size, and the same physical address comes straight back out. Today the
  // blast radius is internal because this driver only frees its own allocations; under a guest it is guarantee 5
  // exactly, pages handed to one tenant while another's GPU can still reach them.
  //
  // So the pages are NOT returned. Leaking them is the safe direction: a leak is visible, bounded and recoverable,
  // and the alternative is memory that something may still write. The device is also marked wedged, because an MMU
  // that has not answered in a second is not going to be fine for the next allocation, and pretending otherwise turns
  // one loud failure into a quiet series of them.
  //
  // Not fatal, deliberately. This is a library inside somebody's process, and aborting it is a decision for the
  // program that owns the work, not for a free path. Refusing everything afterwards says the same thing without
  // taking the choice away.
  if (tinynv_mm_unmap_range(mm, mm->root_page_table, m->va, m->size, NULL)) {
    mm->wedged = 1;
    mm->leaked_bytes += m->size;
    mm->leaked_n++;
    tinynv_fail("the mapping at %#llx could not be torn down, so its %#llx bytes are being LEAKED rather than reused - "
                "returning them would hand out memory the gpu may still reach through a translation nobody confirmed "
                "was gone. every allocation after this is refused (%llu bytes leaked in %llu mappings so far)",
                (unsigned long long)m->va, (unsigned long long)m->size, (unsigned long long)mm->leaked_bytes,
                (unsigned long long)mm->leaked_n);
    free(m->ranges);
    memset(m, 0, sizeof(*m));
    return;
  }
  tinynv_va_ledger_free(m->va, m->size);
  tinynv_tlsf_release(mm->va, m->va);

  if (m->in_sysmem) mm->dev->pci->dma_free(mm->dev->pci, &m->dma);
  else if (!m->in_bar_pool)
    // The processor-visible reserve is the exception: it is handed out by a bump pointer with nowhere to put anything
    // back, so memory from it is kept for the life of the device by design.
    for (int i = 0; i < m->nranges; i++) {
      tinynv_region_t *r = region_of(mm, m->ranges[i].paddr);
      if (r) tinynv_tlsf_release(r->alloc, m->ranges[i].paddr);
    }

  free(m->ranges);
  memset(m, 0, sizeof(*m));
}

// The chunk sizes a non-contiguous allocation is built from, largest first. Taking the biggest piece that fits keeps the
// page tables shallow: a 2 MB chunk on a 2 MB boundary is one entry rather than five hundred and twelve.
static const uint64_t PALLOC_RANGES[] = {512ull << 20, 2ull << 20, 4ull << 10};
#define NPALLOC_RANGES (sizeof(PALLOC_RANGES) / sizeof(*PALLOC_RANGES))

// Undoes a valloc that failed before anything was mapped: the physical pieces taken so far, the address range, the list.
static void valloc_unwind(tinynv_mm_t *mm, tinynv_vmap_t *out) {
  for (int i = 0; i < out->nranges; i++) {
    tinynv_region_t *r = region_of(mm, out->ranges[i].paddr);
    if (r) tinynv_tlsf_release(r->alloc, out->ranges[i].paddr);
  }
  if (out->size) tinynv_tlsf_release(mm->va, out->va);
  free(out->ranges);
  memset(out, 0, sizeof(*out));
}

// Physical memory, a virtual address for it, and the mapping between them.
int tinynv_mm_valloc(tinynv_mm_t *mm, uint64_t size, uint64_t align, int contiguous, int uncached, tinynv_vmap_t *out) {
  memset(out, 0, sizeof(*out));
  size = (size + PAGE - 1) / PAGE * PAGE;
  uint64_t va = tinynv_mm_alloc_va(mm, size, align);
  if (va == TINYNV_BAD_ADDR) return -1;
  out->va = va;
  out->size = size;

  if (contiguous) {
    uint64_t paddr = tinynv_mm_palloc(mm, size, PAGE, 1, TINYNV_REGION_VRAM);
    if (paddr == TINYNV_BAD_ADDR) return valloc_unwind(mm, out), -1;
    if (!(out->ranges = calloc(1, sizeof(*out->ranges)))) {
      tinynv_region_t *r = region_of(mm, paddr);
      if (r) tinynv_tlsf_release(r->alloc, paddr);
      valloc_unwind(mm, out);
      return tinynv_fail("out of memory for an allocation's ranges");
    }
    out->nranges = 1;
    out->ranges[0] = (tinynv_paddr_range_t){.paddr = paddr, .size = size};
    return tinynv_mm_map_range(mm, mm->root_page_table, va, size, out->ranges, 1, uncached ? TINYNV_PTE_UNCACHED : 0);
  }

  size_t cap = 16;
  if (!(out->ranges = calloc(cap, sizeof(*out->ranges)))) return valloc_unwind(mm, out), tinynv_fail("out of memory for an allocation's ranges");
  uint64_t left = size;
  size_t which = 0;
  while (left) {
    while (which < NPALLOC_RANGES && PALLOC_RANGES[which] > left) which++;
    if (which == NPALLOC_RANGES) {
      // Video memory is full, not fragmented: the last size tried is one page. Everything taken so far goes back, or a
      // refused allocation keeps what it had built - all of the card, for a model's weights that did not fit.
      unsigned long long got = (unsigned long long)(size - left);
      valloc_unwind(mm, out);
      return tinynv_fail("out of video memory: %#llx of the %#llx bytes asked for were found, %#llx short (all of it "
                         "given back)", got, (unsigned long long)size, (unsigned long long)left);
    }
    uint64_t chunk = PALLOC_RANGES[which];
    uint64_t paddr = tinynv_mm_palloc(mm, chunk, chunk, 0, TINYNV_REGION_VRAM);
    if (paddr == TINYNV_BAD_ADDR) { which++; continue; } // no room at this size; fall back to a smaller piece
    if ((size_t)out->nranges == cap) {
      tinynv_paddr_range_t *bigger = realloc(out->ranges, (cap * 2) * sizeof(*out->ranges));
      if (!bigger) {
        tinynv_region_t *r = region_of(mm, paddr);
        if (r) tinynv_tlsf_release(r->alloc, paddr);
        valloc_unwind(mm, out);
        return tinynv_fail("out of memory for an allocation's ranges");
      }
      out->ranges = bigger;
      cap *= 2;
    }
    out->ranges[out->nranges++] = (tinynv_paddr_range_t){.paddr = paddr, .size = chunk};
    left -= chunk;
  }
  return tinynv_mm_map_range(mm, mm->root_page_table, va, size, out->ranges, out->nranges, uncached ? TINYNV_PTE_UNCACHED : 0);
}

static uint64_t round_up_u(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

int tinynv_mm_alloc_buffer(tinynv_mm_t *mm, uint64_t size, int host, int cpu_access, int uncached, int force_devmem,
                           int zero, tinynv_vmap_t *out) {
  memset(out, 0, sizeof(*out));

  // Whether the window is small decides where this goes, and asking is an operation at the boundary like any other. The
  // question is skipped entirely when the caller has already said it wants host memory, which is what the oracle's
  // short-circuit does and therefore what the recording contains.
  int small_window = 0;
  if (!host) {
    uint64_t bar_size = 0;
    if (mm->dev->pci->bar_info(mm->dev->pci, 1, NULL, &bar_size)) return -1;
    small_window = bar_size < mm->dev->vram_size;
  }
  if (!host && !force_devmem && (small_window ? cpu_access : (uncached && cpu_access))) host = 1;

  // Host memory the GPU reads across the bus. Everything the processor must fill and the GPU must read goes here on a
  // small bar card, because the window onto video memory is too small to be the meeting point.
  if (host) {
    size = round_up_u(size, PAGE);
    // The backend decides the real size, and it is not always the one asked for: the dext allocates in the host's page
    // size, which on Apple silicon is 16 KB, and describes it as four 4 KB pages. So the memory is taken first and the
    // address range sized from what came back - asking for 4 KB and mapping 4 KB over a 16 KB allocation fails the
    // arithmetic in map_range, which is where this was found. Every host allocation in the recorded boot is megabytes
    // and a whole number of granules, so nothing before now could have noticed.
    if (mm->dev->pci->dma_alloc(mm->dev->pci, size, &out->dma)) return -1;
    if (out->dma.npages * PAGE > size) size = out->dma.npages * PAGE;
    uint64_t va = tinynv_mm_alloc_va(mm, size, PAGE);
    if (va == TINYNV_BAD_ADDR) return -1;
    out->in_sysmem = 1;
    out->va = va;
    out->size = size;
    out->nranges = (int)out->dma.npages;
    if (!(out->ranges = calloc(out->dma.npages ? out->dma.npages : 1, sizeof(*out->ranges))))
      return tinynv_fail("out of memory for an allocation's ranges");
    // described a page at a time, which is what the oracle passes and what the page tables then have to write out
    for (size_t i = 0; i < out->dma.npages; i++)
      out->ranges[i] = (tinynv_paddr_range_t){.paddr = out->dma.pages[i], .size = PAGE};
    return tinynv_mm_map_range(mm, mm->root_page_table, va, size, out->ranges, out->nranges, TINYNV_PTE_SYSMEM | TINYNV_PTE_UNCACHED);
  }

  // a large allocation is rounded to a big-page boundary, or its unaligned tail falls back to 4 KB pages and costs a
  // page table walk on every access to it
  size = round_up_u(size, size >= (8ull << 20) ? (2ull << 20) : PAGE);

  // memory that must be both video memory and writable from here can only come from a reserved window. There are two:
  // the one the boot makes, whose size is fixed by the recording it is reproduced against, and the one taken afterwards
  // for this driver's own use. The later one is tried first so that a large allocation does not eat the boot's reserve
  // and leave a channel with nowhere to put a ring.
  if (cpu_access && force_devmem && (mm->exec_pool_size || mm->bar_pool_size)) {
    size = round_up_u(size, PAGE);
    uint64_t *next = NULL;
    if (mm->exec_pool_size && round_up_u(mm->exec_pool_next, PAGE) + size <= mm->exec_pool_base + mm->exec_pool_size)
      next = &mm->exec_pool_next;
    else if (mm->bar_pool_size && round_up_u(mm->bar_pool_next, PAGE) + size <= mm->bar_pool_base + mm->bar_pool_size)
      next = &mm->bar_pool_next;
    if (!next)
      return tinynv_fail("neither processor visible reserve has room for %#llx bytes (boot reserve %#llx, later "
                         "reserve %#llx)", (unsigned long long)size, (unsigned long long)mm->bar_pool_size,
                         (unsigned long long)mm->exec_pool_size);
    uint64_t paddr = round_up_u(*next, PAGE);
    *next = paddr + size;

    uint64_t va = tinynv_mm_alloc_va(mm, size, PAGE);
    if (va == TINYNV_BAD_ADDR) return -1;
    if (!(out->ranges = calloc(1, sizeof(*out->ranges)))) return tinynv_fail("out of memory for an allocation's ranges");
    out->va = va;
    out->size = size;
    out->nranges = 1;
    out->in_bar_pool = 1;
    out->ranges[0] = (tinynv_paddr_range_t){.paddr = paddr, .size = size};
    return tinynv_mm_map_range(mm, mm->root_page_table, va, size, out->ranges, 1, uncached ? TINYNV_PTE_UNCACHED : 0);
  }
  return tinynv_mm_valloc(mm, round_up_u(size, PAGE), PAGE, cpu_access, uncached, out);
}
