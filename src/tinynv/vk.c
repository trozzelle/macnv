/*
 * Vulkan hardware primitives for libtinynv: per-client isolated VMs, shared 64-bit
 * semaphore page, VRAM BOs, multi-engine GSP-RM channels, and raw GPFIFO submission.
 */
#include "vk.h"
#include "dev.h"
#include "gsp.h"
#include "internal.h"
#include "nv_structs.h"
#include "submit.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VK_PAGE 0x1000ull
#define VK_FIFO_BYTES (16ull * 1024ull)
#define VK_USERD_OFF ((uint64_t)TINYNV_VK_RING_ENTRIES * 8ull)
#define VK_MTHDBUF_BYTES 0x5000ull
#define VK_GR0_MASK                                                                                \
  (TINYNV_VK_ENGINE_3D | TINYNV_VK_ENGINE_COMPUTE | TINYNV_VK_ENGINE_2D | TINYNV_VK_ENGINE_M2MF)

static inline void vk_barrier_oshst(void) {
#if defined(__aarch64__)
  __asm__ volatile("dmb oshst" ::: "memory");
#else
  __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

static inline void vk_barrier_oshld(void) {
#if defined(__aarch64__)
  __asm__ volatile("dmb oshld" ::: "memory");
#else
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
}

static uint64_t vk_round_up(uint64_t v, uint64_t a) {
  return a ? ((v + a - 1) / a) * a : v;
}

static void vk_sleep_us(unsigned us) {
  struct timespec ts = {.tv_sec = 0, .tv_nsec = (long)us * 1000L};
  nanosleep(&ts, NULL);
}

int tinynv_vk_validate_engines(uint32_t engine_mask) {
  if (!engine_mask || (engine_mask & ~TINYNV_VK_ENGINE_ALL) != 0)
    return tinynv_fail("invalid Vulkan engine mask %#x", engine_mask);
  return 0;
}

/* --- Semaphore slot management ------------------------------------------------------------------ */

int tinynv_vk_vm_sem_alloc(tinynv_vk_vm_t *vm, uint64_t initial_val, uint32_t *slot_out) {
  if (!vm || !vm->sem_cpu || !slot_out) return tinynv_fail("invalid VM semaphore alloc arguments");
  for (uint32_t w = 0; w < (uint32_t)(TINYNV_VK_SEM_SLOTS / 64u); w++) {
    uint64_t free_bits = ~vm->sem_used[w];
    if (!free_bits) continue;
    uint32_t bit = (uint32_t)__builtin_ctzll(free_bits);
    uint32_t slot = w * 64u + bit;
    vm->sem_used[w] |= (1ull << bit);
    tinynv_vk_vm_sem_write(vm, slot, initial_val);
    *slot_out = slot;
    return 0;
  }
  return tinynv_fail("Vulkan VM semaphore page exhausted (%u slots)", TINYNV_VK_SEM_SLOTS);
}

void tinynv_vk_vm_sem_free(tinynv_vk_vm_t *vm, uint32_t slot) {
  if (!vm || slot >= TINYNV_VK_SEM_SLOTS) return;
  vm->sem_used[slot / 64u] &= ~(1ull << (slot % 64u));
}

uint64_t tinynv_vk_vm_sem_va(const tinynv_vk_vm_t *vm, uint32_t slot) {
  (void)vm;
  return TINYNV_VK_SEM_VA + (uint64_t)slot * 8ull;
}

uint64_t tinynv_vk_vm_sem_read(const tinynv_vk_vm_t *vm, uint32_t slot) {
  if (!vm || !vm->sem_cpu || slot >= TINYNV_VK_SEM_SLOTS) return 0;
  vk_barrier_oshld();
  return __atomic_load_n(&vm->sem_cpu[slot], __ATOMIC_ACQUIRE);
}

void tinynv_vk_vm_sem_write(const tinynv_vk_vm_t *vm, uint32_t slot, uint64_t val) {
  if (!vm || !vm->sem_cpu || slot >= TINYNV_VK_SEM_SLOTS) return;
  __atomic_store_n(&vm->sem_cpu[slot], val, __ATOMIC_RELEASE);
  vk_barrier_oshst();
}

/* --- Per-client isolated VM --------------------------------------------------------------------- */

static int vk_map_dma_at(tinynv_gpu_t *g, uint64_t root, uint64_t va, const tinynv_dma_t *dma,
                         uint8_t pte_kind) {
  if (!dma || !dma->npages) return tinynv_fail("empty host DMA allocation");
  tinynv_paddr_range_t *ranges = calloc(dma->npages, sizeof(*ranges));
  if (!ranges) return tinynv_fail("out of memory for DMA page ranges");
  for (size_t i = 0; i < dma->npages; i++)
    ranges[i] = (tinynv_paddr_range_t){.paddr = dma->pages[i], .size = VK_PAGE};
  int rc = tinynv_mm_map_range_ext(&g->mm, root, va, (uint64_t)dma->npages * VK_PAGE, ranges,
                                   (int)dma->npages, TINYNV_PTE_SYSMEM | TINYNV_PTE_UNCACHED,
                                   pte_kind, 1);
  free(ranges);
  return rc;
}

int tinynv_vk_vm_create(tinynv_gpu_t *g, tinynv_vk_vm_t **out) {
  if (!g || !out) return tinynv_fail("invalid arguments to tinynv_vk_vm_create");
  tinynv_vk_vm_t *vm = calloc(1, sizeof(*vm));
  if (!vm) return tinynv_fail("out of memory for tinynv_vk_vm_t");
  vm->gpu = g;
  vm->root_page_table = TINYNV_BAD_ADDR;

  vm->root_page_table = tinynv_mm_vm_root_alloc(&g->mm);
  if (vm->root_page_table == TINYNV_BAD_ADDR) goto fail;

  vm->rm_client = tinynv_gsp_next_handle(g);

  tinynv_nv0000_alloc_t root;
  memset(&root, 0, sizeof(root));
  if (tinynv_gsp_rm_alloc_as(g, vm->rm_client, 0, 0, TINYNV_CLASS_ROOT, &root, sizeof(root),
                             &vm->rm_root) ||
      g->gsp.last_alloc_status) {
    tinynv_fail("GSP-RM failed to allocate Vulkan client root %#x (status %#x)", vm->rm_client,
                g->gsp.last_alloc_status);
    goto fail;
  }

  tinynv_nv0080_alloc_t dev;
  memset(&dev, 0, sizeof(dev));
  dev.hClientShare = vm->rm_client;
  dev.vaMode = 0;
  if (tinynv_gsp_rm_alloc_as(g, vm->rm_client, vm->rm_client, 0, TINYNV_CLASS_DEVICE, &dev,
                             sizeof(dev), &vm->rm_device) ||
      g->gsp.last_alloc_status) {
    tinynv_fail("GSP-RM failed to allocate Vulkan device (status %#x)", g->gsp.last_alloc_status);
    goto fail;
  }

  tinynv_nv2080_alloc_t sub;
  memset(&sub, 0, sizeof(sub));
  if (tinynv_gsp_rm_alloc_as(g, vm->rm_client, vm->rm_device, 0, TINYNV_CLASS_SUBDEVICE, &sub,
                             sizeof(sub), &vm->rm_subdevice) ||
      g->gsp.last_alloc_status) {
    tinynv_fail("GSP-RM failed to allocate Vulkan subdevice (status %#x)",
                g->gsp.last_alloc_status);
    goto fail;
  }

  tinynv_memory_virtual_alloc_t vmem;
  memset(&vmem, 0, sizeof(vmem));
  vmem.limit = 0x1ffffffffffffull;
  if (tinynv_gsp_rm_alloc_as(g, vm->rm_client, vm->rm_device, 0, TINYNV_CLASS_MEMORY_VIRTUAL, &vmem,
                             sizeof(vmem), &vm->rm_virtmem) ||
      g->gsp.last_alloc_status) {
    tinynv_fail("GSP-RM failed to allocate Vulkan virtual memory object (status %#x)",
                g->gsp.last_alloc_status);
    goto fail;
  }

  tinynv_vaspace_alloc_t va;
  memset(&va, 0, sizeof(va));
  va.vaBase = 0x1000ull;
  va.vaSize = 0x1fffffb000000ull;
  va.flags = TINYNV_VASPACE_FLAGS_ENABLE_PAGE_FAULTING | TINYNV_VASPACE_FLAGS_IS_EXTERNALLY_OWNED;
  if (tinynv_gsp_rm_alloc_as(g, vm->rm_client, vm->rm_device, 0, TINYNV_CLASS_VASPACE, &va,
                             sizeof(va), &vm->rm_vaspace) ||
      g->gsp.last_alloc_status) {
    tinynv_fail("GSP-RM failed to allocate Vulkan VASpace (status %#x)", g->gsp.last_alloc_status);
    goto fail;
  }

  if (tinynv_gsp_set_page_directory(g, vm->rm_client, vm->rm_device, vm->rm_vaspace,
                                    vm->root_page_table))
    goto fail;

  if (g->dev.pci->dma_alloc(g->dev.pci, TINYNV_VK_SEM_PAGE_BYTES, &vm->sem_dma)) goto fail;
  memset(vm->sem_dma.va, 0, vm->sem_dma.size);
  vk_barrier_oshst();
  vm->sem_cpu = (uint64_t *)vm->sem_dma.va;

  if (vk_map_dma_at(g, vm->root_page_table, TINYNV_VK_SEM_VA, &vm->sem_dma, 0)) goto fail;

  *out = vm;
  return 0;

fail:
  tinynv_vk_vm_destroy(vm);
  return -1;
}

void tinynv_vk_vm_destroy(tinynv_vk_vm_t *vm) {
  if (!vm) return;
  tinynv_gpu_t *g = vm->gpu;
  if (vm->sem_dma.va) {
    if (vm->root_page_table != TINYNV_BAD_ADDR)
      (void)tinynv_mm_unmap_range(&g->mm, vm->root_page_table, TINYNV_VK_SEM_VA,
                                  (uint64_t)vm->sem_dma.npages * VK_PAGE);
    g->dev.pci->dma_free(g->dev.pci, &vm->sem_dma);
  }
  if (vm->rm_root) (void)tinynv_gsp_rm_free_as(g, vm->rm_client, 0, vm->rm_root);
  if (vm->root_page_table != TINYNV_BAD_ADDR) tinynv_mm_vm_root_free(&g->mm, vm->root_page_table);
  free(vm);
}

/* --- VRAM BO allocation & VM mapping ------------------------------------------------------------ */

static const uint64_t VK_PALLOC_CHUNKS[] = {64ull << 20, 16ull << 20, 2ull << 20, 64ull << 10,
                                            4ull << 10};

int tinynv_vk_bo_alloc(tinynv_gpu_t *g, uint64_t size, uint64_t align, tinynv_vk_bo_t **out) {
  if (!g || !size || !out) return tinynv_fail("invalid Vulkan VRAM BO alloc arguments");
  if (align && (align & (align - 1)) != 0)
    return tinynv_fail("Vulkan BO align %#llx must be a power of two", (unsigned long long)align);
  uint64_t eff_align = align > VK_PAGE ? align : VK_PAGE;
  if (size > UINT64_MAX - (eff_align - 1))
    return tinynv_fail("Vulkan BO size %#llx overflows alignment %#llx", (unsigned long long)size,
                       (unsigned long long)eff_align);
  uint64_t sz = vk_round_up(size, eff_align);
  tinynv_vk_bo_t *bo = calloc(1, sizeof(*bo));
  if (!bo) return tinynv_fail("out of memory for tinynv_vk_bo_t");
  bo->gpu = g;
  bo->size = sz;

  size_t cap = 16;
  bo->ranges = calloc(cap, sizeof(*bo->ranges));
  if (!bo->ranges) {
    free(bo);
    return tinynv_fail("out of memory for Vulkan BO ranges");
  }

  uint64_t left = sz;
  size_t which = 0;
  const size_t nchunks = sizeof(VK_PALLOC_CHUNKS) / sizeof(VK_PALLOC_CHUNKS[0]);
  while (left) {
    while (which < nchunks && VK_PALLOC_CHUNKS[which] > left) which++;
    if (which == nchunks) {
      tinynv_vk_bo_free(bo);
      return tinynv_fail("out of video memory for %llu-byte Vulkan BO (%llu short)",
                         (unsigned long long)sz, (unsigned long long)left);
    }
    uint64_t chunk = VK_PALLOC_CHUNKS[which];
    uint64_t c_align = align > chunk ? align : chunk;
    uint64_t paddr = tinynv_mm_palloc(&g->mm, chunk, c_align, 0, TINYNV_REGION_VRAM);
    if (paddr == TINYNV_BAD_ADDR) {
      which++;
      continue;
    }
    if ((size_t)bo->nranges == cap) {
      tinynv_paddr_range_t *bigger = realloc(bo->ranges, cap * 2 * sizeof(*bo->ranges));
      if (!bigger) {
        tinynv_mm_pfree(&g->mm, paddr);
        tinynv_vk_bo_free(bo);
        return tinynv_fail("out of memory growing Vulkan BO ranges");
      }
      bo->ranges = bigger;
      cap *= 2;
    }
    bo->ranges[bo->nranges++] = (tinynv_paddr_range_t){.paddr = paddr, .size = chunk};
    left -= chunk;
  }

  *out = bo;
  return 0;
}

void tinynv_vk_bo_free(tinynv_vk_bo_t *bo) {
  if (!bo) return;
  for (int i = 0; i < bo->nranges; i++) tinynv_mm_pfree(&bo->gpu->mm, bo->ranges[i].paddr);
  free(bo->ranges);
  free(bo);
}

static int vk_validate_client_va(uint64_t va, uint64_t size) {
  if (!size || (va & (VK_PAGE - 1)) || (size & (VK_PAGE - 1)))
    return tinynv_fail("Vulkan VA %#llx+%#llx must be non-zero and 4 KiB aligned",
                       (unsigned long long)va, (unsigned long long)size);
  if (va < TINYNV_VK_VA_START || va > TINYNV_VK_VA_END || size > TINYNV_VK_VA_END - va)
    return tinynv_fail("Vulkan VA %#llx+%#llx outside client range [%#llx, %#llx)",
                       (unsigned long long)va, (unsigned long long)size,
                       (unsigned long long)TINYNV_VK_VA_START,
                       (unsigned long long)TINYNV_VK_VA_END);
  return 0;
}

int tinynv_vk_vm_map_bo_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size,
                                 const tinynv_vk_bo_t *bo, uint64_t bo_offset, uint8_t pte_kind) {
  if (!vm || !bo) return tinynv_fail("invalid arguments to map BO");
  if (vk_validate_client_va(va, size)) return -1;
  if ((bo_offset & (VK_PAGE - 1)) || bo_offset > bo->size || size > bo->size - bo_offset)
    return tinynv_fail("Vulkan BO slice %#llx+%#llx out of bounds (%#llx)",
                       (unsigned long long)bo_offset, (unsigned long long)size,
                       (unsigned long long)bo->size);

  tinynv_paddr_range_t *slice = calloc((size_t)bo->nranges + 1, sizeof(*slice));
  if (!slice) return tinynv_fail("out of memory for BO slice ranges");

  int nslice = 0;
  uint64_t cur_off = 0, need_off = bo_offset, left = size;
  for (int i = 0; i < bo->nranges && left > 0; i++) {
    uint64_t rsz = bo->ranges[i].size;
    if (cur_off + rsz <= need_off) {
      cur_off += rsz;
      continue;
    }
    uint64_t in_r = need_off > cur_off ? need_off - cur_off : 0;
    uint64_t take = rsz - in_r;
    if (take > left) take = left;
    slice[nslice++] = (tinynv_paddr_range_t){.paddr = bo->ranges[i].paddr + in_r, .size = take};
    need_off += take;
    left -= take;
    cur_off += rsz;
  }

  int rc = tinynv_mm_map_range_ext(&vm->gpu->mm, vm->root_page_table, va, size, slice, nslice, 0,
                                   pte_kind, 1);
  free(slice);
  return rc;
}

int tinynv_vk_vm_map_sysmem_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size,
                                     const uint64_t *iova_pages_4k, size_t npages,
                                     uint8_t pte_kind) {
  if (!vm || !iova_pages_4k) return tinynv_fail("invalid arguments to map sysmem");
  if (vk_validate_client_va(va, size)) return -1;
  if (npages > UINT64_MAX / VK_PAGE || (uint64_t)npages * VK_PAGE != size)
    return tinynv_fail("sysmem page count %zu does not match size %#llx", npages,
                       (unsigned long long)size);
  tinynv_paddr_range_t *ranges = calloc(npages, sizeof(*ranges));
  if (!ranges) return tinynv_fail("out of memory for sysmem page ranges");
  for (size_t i = 0; i < npages; i++)
    ranges[i] = (tinynv_paddr_range_t){.paddr = iova_pages_4k[i], .size = VK_PAGE};

  int rc = tinynv_mm_map_range_ext(&vm->gpu->mm, vm->root_page_table, va, size, ranges, (int)npages,
                                   TINYNV_PTE_SYSMEM | TINYNV_PTE_UNCACHED, pte_kind, 1);
  free(ranges);
  return rc;
}

int tinynv_vk_vm_map_sparse_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size) {
  if (!vm) return tinynv_fail("invalid VM for sparse map");
  if (vk_validate_client_va(va, size)) return -1;
  return tinynv_mm_map_sparse(&vm->gpu->mm, vm->root_page_table, va, size);
}

int tinynv_vk_vm_unmap_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size) {
  if (!vm) return tinynv_fail("invalid VM for unmap");
  if (vk_validate_client_va(va, size)) return -1;
  return tinynv_mm_unmap_range(&vm->gpu->mm, vm->root_page_table, va, size);
}

/* --- Multi-engine Vulkan GPFIFO channels -------------------------------------------------------- */

int tinynv_vk_chan_create(tinynv_vk_vm_t *vm, uint32_t engine_mask, tinynv_vk_chan_t **out) {
  if (!vm || !out) return tinynv_fail("invalid arguments to tinynv_vk_chan_create");
  if (tinynv_vk_validate_engines(engine_mask)) return -1;

  uint64_t free_slots = ~vm->chan_slots;
  if (!free_slots) return tinynv_fail("Vulkan VM channel limit reached (%u)", TINYNV_VK_MAX_CHANS);
  uint32_t slot = (uint32_t)__builtin_ctzll(free_slots);

  tinynv_vk_chan_t *ch = calloc(1, sizeof(*ch));
  if (!ch) return tinynv_fail("out of memory for tinynv_vk_chan_t");
  ch->vm = vm;
  ch->slot = slot;
  ch->engines = engine_mask;
  ch->entries = TINYNV_VK_RING_ENTRIES;
  ch->notifier_paddr = TINYNV_BAD_ADDR;
  ch->ramfc_paddr = TINYNV_BAD_ADDR;
  ch->mthdbuf_paddr = TINYNV_BAD_ADDR;
  ch->fifo_paddr = TINYNV_BAD_ADDR;
  ch->grctx_paddr[0] = ch->grctx_paddr[1] = ch->grctx_paddr[2] = TINYNV_BAD_ADDR;
  ch->fence_slot = TINYNV_VK_SEM_SLOTS;
  vm->chan_slots |= (1ull << slot);

  tinynv_gpu_t *g = vm->gpu;
  tinynv_gsp_t *gsp = &g->gsp;
  const uint32_t cl = vm->rm_client;
  const int need_gr0 = (engine_mask & VK_GR0_MASK) != 0;
  const int use_async_ce = (!need_gr0 && gsp->ce_engine != 0);

  ch->engine_type = use_async_ce ? gsp->ce_engine : TINYNV_ENGINE_TYPE_GRAPHICS;
  ch->runlist = use_async_ce ? gsp->ce_runlist : gsp->channel_runlist;

  if (tinynv_vk_vm_sem_alloc(vm, 0, &ch->fence_slot)) goto fail;

  /* 1. Allocate TSG and CONTEXT_SHARE bound to this VM's VASpace. */
  tinynv_channel_group_alloc_t grp;
  memset(&grp, 0, sizeof(grp));
  grp.engineType = ch->engine_type;
  if (tinynv_gsp_rm_alloc_as(g, cl, vm->rm_device, 0, TINYNV_CLASS_CHANNEL_GROUP, &grp, sizeof(grp),
                             &ch->rm_tsg) ||
      gsp->last_alloc_status) {
    tinynv_fail("GSP-RM failed to allocate Vulkan TSG (engine %#x, status %#x)", ch->engine_type,
                gsp->last_alloc_status);
    goto fail;
  }

  tinynv_ctxshare_alloc_t share;
  memset(&share, 0, sizeof(share));
  share.hVASpace = vm->rm_vaspace;
  /* Graphics (3D/2D/I2M) requires SUBCONTEXT_SYNC (0); ASYNC (1) is compute/copy only. */
  share.flags = (engine_mask & (TINYNV_VK_ENGINE_3D | TINYNV_VK_ENGINE_2D | TINYNV_VK_ENGINE_M2MF))
                    ? 0u
                    : TINYNV_CTXSHARE_FLAGS_SUBCONTEXT_ASYNC;
  if (tinynv_gsp_rm_alloc_as(g, cl, ch->rm_tsg, 0, TINYNV_CLASS_CONTEXT_SHARE, &share,
                             sizeof(share), &ch->rm_ctxshare) ||
      gsp->last_alloc_status) {
    tinynv_fail("GSP-RM failed to allocate Vulkan ctxshare (status %#x)", gsp->last_alloc_status);
    goto fail;
  }

  /* 2. Allocate BAR1-visible notifier, ramfc, GPFIFO+USERD, and VRAM mthdbuf. */
  ch->notifier_paddr = tinynv_mm_palloc(&g->mm, VK_PAGE, VK_PAGE, 1, TINYNV_REGION_PTABLE);
  ch->ramfc_paddr = tinynv_mm_palloc(&g->mm, VK_PAGE, VK_PAGE, 1, TINYNV_REGION_PTABLE);
  ch->fifo_paddr = tinynv_mm_palloc(&g->mm, VK_FIFO_BYTES, VK_PAGE, 1, TINYNV_REGION_PTABLE);
  ch->mthdbuf_paddr = tinynv_mm_palloc(&g->mm, VK_MTHDBUF_BYTES, VK_PAGE, 1, TINYNV_REGION_VRAM);
  if (ch->notifier_paddr == TINYNV_BAD_ADDR || ch->ramfc_paddr == TINYNV_BAD_ADDR ||
      ch->fifo_paddr == TINYNV_BAD_ADDR || ch->mthdbuf_paddr == TINYNV_BAD_ADDR)
    goto fail;
  if (ch->notifier_paddr > 0xffffffffull || ch->fifo_paddr > 0xffffffffull) {
    tinynv_fail("Vulkan channel BAR1 state above 32-bit handle limit (%#llx / %#llx)",
                (unsigned long long)ch->notifier_paddr, (unsigned long long)ch->fifo_paddr);
    goto fail;
  }

  uint64_t slot_va = TINYNV_VK_CHAN_VA_BASE + (uint64_t)slot * TINYNV_VK_CHAN_VA_STRIDE;
  ch->fifo_va = slot_va;
  tinynv_paddr_range_t fifo_r = {.paddr = ch->fifo_paddr, .size = VK_FIFO_BYTES};
  if (tinynv_mm_map_range_ext(&g->mm, vm->root_page_table, ch->fifo_va, VK_FIFO_BYTES, &fifo_r, 1,
                              0, 0, 1))
    goto fail;

  ch->gpput_paddr = ch->fifo_paddr + VK_USERD_OFF + TINYNV_GPFIFO_GPPUT_OFF;
  ch->gpget_paddr = ch->fifo_paddr + VK_USERD_OFF + TINYNV_GPFIFO_GPGET_OFF;

  /* 3. Allocate host-DMA scratch pushbuffer for wait/signal/fence host methods. */
  if (g->dev.pci->dma_alloc(g->dev.pci, TINYNV_VK_SCRATCH_BYTES, &ch->scratch_dma)) goto fail;
  memset(ch->scratch_dma.va, 0, ch->scratch_dma.size);
  ch->scratch_va = slot_va + 0x10000ull;
  if (vk_map_dma_at(g, vm->root_page_table, ch->scratch_va, &ch->scratch_dma, 0)) goto fail;

  /* 4. Allocate GPFIFO channel object in TSG. */
  tinynv_gpfifo_alloc_t p;
  memset(&p, 0, sizeof(p));
  p.gpFifoOffset = ch->fifo_va;
  p.gpFifoEntries = ch->entries;
  p.flags = (1u << 27); /* NVOS04_FLAGS_CHANNEL_PBDMA_ACQUIRE_TIMEOUT = TRUE */
  p.hObjectError = (uint32_t)ch->notifier_paddr;
  p.hObjectBuffer = (uint32_t)ch->fifo_paddr;
  p.hUserdMemory[0] = (uint32_t)ch->fifo_paddr;
  p.userdOffset[0] = VK_USERD_OFF;
  if (use_async_ce) p.engineType = ch->engine_type;
  p.hContextShare = ch->rm_ctxshare;
  /* TSG channels inherit hVASpace from hContextShare; setting both returns NV_ERR_INVALID_ARGUMENT. */
  p.ramfcMem = (tinynv_memory_desc_t){.base = ch->ramfc_paddr, .size = 0x200, .addressSpace = 2};
  p.instanceMem =
      (tinynv_memory_desc_t){.base = ch->ramfc_paddr, .size = VK_PAGE, .addressSpace = 2};
  p.mthdbufMem = (tinynv_memory_desc_t){.base = ch->mthdbuf_paddr,
                                        .size = VK_MTHDBUF_BYTES,
                                        .addressSpace = 2};
  p.errorNotifierMem =
      (tinynv_memory_desc_t){.base = ch->notifier_paddr, .size = 48, .addressSpace = 2};
  p.internalFlags = (3u << 2); /* ERROR_NOTIFIER_TYPE = MEMORY */
  p.userdMem = (tinynv_memory_desc_t){.base = ch->fifo_paddr + VK_USERD_OFF,
                                      .size = 0x400,
                                      .addressSpace = 2};

  if (tinynv_gsp_rm_alloc_as(g, cl, ch->rm_tsg, 0, g->dev.class_gpfifo, &p, sizeof(p),
                             &ch->rm_channel))
    goto fail;
  if (gsp->last_alloc_status) {
    tinynv_fail("GSP-RM failed to allocate Vulkan GPFIFO channel (status %#x)",
                gsp->last_alloc_status);
    goto fail;
  }

  /* 5. Allocate requested engine classes on this channel. */
  if (engine_mask & TINYNV_VK_ENGINE_3D) {
    if (tinynv_gsp_rm_alloc_as(g, cl, ch->rm_channel, 0, g->dev.class_3d, NULL, 0, &ch->rm_obj_3d))
      goto fail;
    if (gsp->last_alloc_status) {
      tinynv_fail("GSP-RM refused 3D class %#x on channel %#x (status %#x)", g->dev.class_3d,
                  ch->rm_channel, gsp->last_alloc_status);
      goto fail;
    }
  }
  if (engine_mask & TINYNV_VK_ENGINE_COMPUTE) {
    if (tinynv_gsp_rm_alloc_as(g, cl, ch->rm_channel, 0, g->dev.class_compute, NULL, 0,
                               &ch->rm_obj_compute))
      goto fail;
    if (gsp->last_alloc_status) {
      tinynv_fail("GSP-RM refused compute class %#x on channel %#x (status %#x)",
                  g->dev.class_compute, ch->rm_channel, gsp->last_alloc_status);
      goto fail;
    }
  }
  if (engine_mask & TINYNV_VK_ENGINE_2D) {
    if (tinynv_gsp_rm_alloc_as(g, cl, ch->rm_channel, 0, g->dev.class_2d, NULL, 0, &ch->rm_obj_2d))
      goto fail;
    if (gsp->last_alloc_status) {
      tinynv_fail("GSP-RM refused 2D class %#x on channel %#x (status %#x)", g->dev.class_2d,
                  ch->rm_channel, gsp->last_alloc_status);
      goto fail;
    }
  }
  if (engine_mask & TINYNV_VK_ENGINE_M2MF) {
    if (tinynv_gsp_rm_alloc_as(g, cl, ch->rm_channel, 0, g->dev.class_i2m, NULL, 0,
                               &ch->rm_obj_i2m))
      goto fail;
    if (gsp->last_alloc_status) {
      tinynv_fail("GSP-RM refused I2M class %#x on channel %#x (status %#x)", g->dev.class_i2m,
                  ch->rm_channel, gsp->last_alloc_status);
      goto fail;
    }
  }
  if (engine_mask & TINYNV_VK_ENGINE_COPY) {
    tinynv_dma_copy_alloc_t ce;
    memset(&ce, 0, sizeof(ce));
    ce.version = TINYNV_DMA_COPY_PARAMS_VERSION_1;
    ce.engineType = use_async_ce ? ch->engine_type : 0;
    if (tinynv_gsp_rm_alloc_as(g, cl, ch->rm_channel, 0, g->dev.class_dma_copy,
                               use_async_ce ? &ce : NULL, use_async_ce ? sizeof(ce) : 0,
                               &ch->rm_obj_copy))
      goto fail;
    if (gsp->last_alloc_status) {
      tinynv_fail("GSP-RM refused copy class %#x on channel %#x (status %#x)",
                  g->dev.class_dma_copy, ch->rm_channel, gsp->last_alloc_status);
      goto fail;
    }
  }

  /* 6. Promote per-channel GR0 context buffers when any GR0 engine was allocated. */
  if (need_gr0) {
    const uint64_t sizes[3] = {gsp->gr_size, gsp->patch_size, gsp->patch_size};
    uint64_t next_va = slot_va + 0x100000ull; /* +1 MiB inside channel's 64 MiB VA slice */
    const uint64_t slice_end = slot_va + TINYNV_VK_CHAN_VA_STRIDE;
    for (int i = 0; i < 3; i++) {
      uint64_t sz = vk_round_up(sizes[i], VK_PAGE);
      if (sz > slice_end - next_va) {
        tinynv_fail("Vulkan channel GR0 context buffer %d (%#llx B) exceeds channel VA slice", i,
                    (unsigned long long)sz);
        goto fail;
      }
      ch->grctx_size[i] = sz;
      ch->grctx_paddr[i] = tinynv_mm_palloc(&g->mm, sz, VK_PAGE, 1, TINYNV_REGION_VRAM);
      if (ch->grctx_paddr[i] == TINYNV_BAD_ADDR) goto fail;
      tinynv_paddr_range_t gr = {.paddr = ch->grctx_paddr[i], .size = sz};
      if (tinynv_mm_map_range_ext(&g->mm, vm->root_page_table, next_va, sz, &gr, 1, 0, 6, 1))
        goto fail;
      ch->grctx_va[i] = next_va;
      next_va = vk_round_up(next_va + sz, 0x100000ull);
    }
    ch->has_grctx = 1;
    if (tinynv_gsp_promote_grctx(g, cl, vm->rm_subdevice, ch->rm_channel, ch->grctx_va,
                                 ch->grctx_paddr, sizes, 3, 1))
      goto fail;
    if (tinynv_gsp_promote_grctx(g, cl, vm->rm_subdevice, ch->rm_channel, ch->grctx_va,
                                 ch->grctx_paddr, sizes, 3, 0))
      goto fail;
  }

  /* 7. Query work submit token and schedule the TSG. */
  tinynv_work_submit_token_t tok;
  memset(&tok, 0, sizeof(tok));
  tok.workSubmitToken = 0xffffffffu;
  if (tinynv_gsp_rm_control_as(g, cl, ch->rm_channel, TINYNV_CTRL_CMD_GET_WORK_SUBMIT_TOKEN, &tok,
                               sizeof(tok)))
    goto fail;
  if (tok.workSubmitToken == 0xffffffffu) {
    tinynv_fail("GSP-RM returned no work submit token for Vulkan channel %#x (status %#x)",
                ch->rm_channel, gsp->last_ctrl_status);
    goto fail;
  }
  ch->token = (tok.workSubmitToken & 0xfffu) | (ch->runlist << 16) | (1u << 30);

  tinynv_gpfifo_schedule_t sched;
  memset(&sched, 0, sizeof(sched));
  sched.bEnable = 1;
  if (tinynv_gsp_rm_control_as(g, cl, ch->rm_tsg, TINYNV_CTRL_CMD_GPFIFO_SCHEDULE, &sched,
                               sizeof(sched)))
    goto fail;
  if (gsp->last_ctrl_status) {
    tinynv_fail("GSP-RM GPFIFO_SCHEDULE failed for Vulkan TSG %#x (status %#x)", ch->rm_tsg,
                gsp->last_ctrl_status);
    goto fail;
  }

  *out = ch;
  return 0;

fail:
  tinynv_vk_chan_destroy(ch);
  return -1;
}

void tinynv_vk_chan_destroy(tinynv_vk_chan_t *ch) {
  if (!ch) return;
  tinynv_vk_vm_t *vm = ch->vm;
  tinynv_gpu_t *g = vm->gpu;
  const uint32_t cl = vm->rm_client;

  if (ch->rm_channel && ch->fence_seq > 0) (void)tinynv_vk_chan_sync_internal(ch, 2000);

  if (ch->rm_obj_copy) (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_channel, ch->rm_obj_copy);
  if (ch->rm_obj_i2m) (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_channel, ch->rm_obj_i2m);
  if (ch->rm_obj_2d) (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_channel, ch->rm_obj_2d);
  if (ch->rm_obj_compute) (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_channel, ch->rm_obj_compute);
  if (ch->rm_obj_3d) (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_channel, ch->rm_obj_3d);
  if (ch->rm_channel) (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_tsg, ch->rm_channel);
  if (ch->rm_ctxshare) (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_tsg, ch->rm_ctxshare);
  if (ch->rm_tsg) (void)tinynv_gsp_rm_free_as(g, cl, vm->rm_device, ch->rm_tsg);

  for (int i = 0; i < 3; i++) {
    if (ch->grctx_va[i] && ch->grctx_size[i])
      (void)tinynv_mm_unmap_range(&g->mm, vm->root_page_table, ch->grctx_va[i], ch->grctx_size[i]);
    if (ch->grctx_paddr[i] != TINYNV_BAD_ADDR) tinynv_mm_pfree(&g->mm, ch->grctx_paddr[i]);
  }
  if (ch->scratch_dma.va) {
    if (ch->scratch_va)
      (void)tinynv_mm_unmap_range(&g->mm, vm->root_page_table, ch->scratch_va,
                                  (uint64_t)ch->scratch_dma.npages * VK_PAGE);
    g->dev.pci->dma_free(g->dev.pci, &ch->scratch_dma);
  }
  if (ch->fifo_va)
    (void)tinynv_mm_unmap_range(&g->mm, vm->root_page_table, ch->fifo_va, VK_FIFO_BYTES);

  if (ch->mthdbuf_paddr != TINYNV_BAD_ADDR) tinynv_mm_pfree(&g->mm, ch->mthdbuf_paddr);
  if (ch->fifo_paddr != TINYNV_BAD_ADDR) tinynv_mm_pfree(&g->mm, ch->fifo_paddr);
  if (ch->ramfc_paddr != TINYNV_BAD_ADDR) tinynv_mm_pfree(&g->mm, ch->ramfc_paddr);
  if (ch->notifier_paddr != TINYNV_BAD_ADDR) tinynv_mm_pfree(&g->mm, ch->notifier_paddr);
  if (ch->fence_slot < TINYNV_VK_SEM_SLOTS) tinynv_vk_vm_sem_free(vm, ch->fence_slot);

  vm->chan_slots &= ~(1ull << ch->slot);
  free(ch);
}

/* --- Raw GPFIFO submission & channel sync ------------------------------------------------------- */

static int vk_scratch_alloc(tinynv_vk_chan_t *ch, uint32_t dwords, uint32_t **cpu_out,
                            uint64_t *va_out) {
  const uint32_t cap_dw = TINYNV_VK_SCRATCH_BYTES / 4u;
  if (dwords == 0 || dwords > cap_dw)
    return tinynv_fail("internal semaphore batch %u dwords exceeds scratch buffer (%u)", dwords,
                       cap_dw);
  if (ch->scratch_pos + dwords > cap_dw) {
    /* Wrap cleanly: ensure prior scratch batches have retired before reusing from 0. */
    if (ch->fence_seq > 0 && tinynv_vk_chan_sync_internal(ch, 2000)) return -1;
    ch->scratch_pos = 0;
  }
  *cpu_out = ((uint32_t *)ch->scratch_dma.va) + ch->scratch_pos;
  *va_out = ch->scratch_va + (uint64_t)ch->scratch_pos * 4ull;
  ch->scratch_pos += dwords;
  return 0;
}

int tinynv_vk_chan_sync_internal(tinynv_vk_chan_t *ch, int timeout_ms) {
  if (!ch) return tinynv_fail("invalid channel for sync");
  if (ch->fence_seq == 0) return 0;
  double deadline = tinynv_now_s() + (double)(timeout_ms > 0 ? timeout_ms : 2000) / 1000.0;
  unsigned poll_iters = 0;
  for (;;) {
    if (tinynv_vk_vm_sem_read(ch->vm, ch->fence_slot) >= ch->fence_seq) return 0;
    if ((poll_iters++ & 0xffu) == 0) {
      if (tinynv_gsp_poll(ch->vm->gpu))
        return tinynv_fail("GSP-RM fault while waiting on Vulkan channel %#x", ch->rm_channel);
    }
    if (tinynv_now_s() > deadline) {
      uint32_t gpget = nv_rd32(&ch->vm->gpu->dev.vram, ch->gpget_paddr);
      uint32_t gpput = nv_rd32(&ch->vm->gpu->dev.vram, ch->gpput_paddr);
      return tinynv_fail("Vulkan channel %#x sync timed out (fence %llu/%llu, gpget=%u gpput=%u)",
                         ch->rm_channel,
                         (unsigned long long)tinynv_vk_vm_sem_read(ch->vm, ch->fence_slot),
                         (unsigned long long)ch->fence_seq, gpget, gpput);
    }
    vk_sleep_us(50);
  }
}

int tinynv_vk_chan_submit_internal(tinynv_vk_chan_t *ch, const tinynv_vk_sem_op_t *waits,
                                   uint32_t nwaits, const tinynv_vk_push_t *pushes,
                                   uint32_t npushes, const tinynv_vk_sem_op_t *signals,
                                   uint32_t nsignals) {
  if (!ch) return tinynv_fail("invalid channel for Vulkan submit");
  if ((nwaits && !waits) || (npushes && !pushes) || (nsignals && !signals))
    return tinynv_fail("NULL array passed with non-zero count to Vulkan submit");

  for (uint32_t i = 0; i < nwaits; i++)
    if (waits[i].sem_slot >= TINYNV_VK_SEM_SLOTS)
      return tinynv_fail("Vulkan wait sem_slot %u out of range", waits[i].sem_slot);
  for (uint32_t i = 0; i < nsignals; i++)
    if (signals[i].sem_slot >= TINYNV_VK_SEM_SLOTS)
      return tinynv_fail("Vulkan signal sem_slot %u out of range", signals[i].sem_slot);
  for (uint32_t i = 0; i < npushes; i++) {
    uint64_t va = pushes[i].va;
    uint32_t sz = pushes[i].size_bytes;
    if (!sz || (va & 3u) || (sz & 3u) || (sz / 4u) > 0x1fffffu)
      return tinynv_fail("invalid Vulkan pushbuf %u: va=%#llx size=%u", i, (unsigned long long)va,
                         sz);
    if (va < TINYNV_VK_VA_START || va > TINYNV_VK_VA_END || (uint64_t)sz > TINYNV_VK_VA_END - va)
      return tinynv_fail("Vulkan pushbuf %u (%#llx+%u) outside client VA space", i,
                         (unsigned long long)va, sz);
  }

  if (npushes >= ch->entries)
    return tinynv_fail("Vulkan submit push count %u exceeds ring capacity %u", npushes,
                       ch->entries);
  uint32_t need_entries = (nwaits > 0 ? 1u : 0u) + npushes + 1u;
  if (need_entries >= ch->entries)
    return tinynv_fail("Vulkan submit needs %u GPFIFO entries (ring holds %u)", need_entries,
                       ch->entries);

  /* Reserve wait + signal scratch dwords atomically so a single submit never wraps mid-way. */
  const uint32_t cap_dw = TINYNV_VK_SCRATCH_BYTES / 4u;
  if (nwaits > cap_dw / 6u || nsignals >= cap_dw / 8u)
    return tinynv_fail("Vulkan submit semaphore ops (%u waits, %u signals) exceed scratch buffer",
                       nwaits, nsignals);
  uint32_t wait_dw = nwaits * 6u;
  uint32_t sig_dw = (nsignals + 1u) * 8u;
  if (wait_dw > cap_dw - sig_dw)
    return tinynv_fail("Vulkan submit semaphore ops (%u waits, %u signals) exceed scratch buffer",
                       nwaits, nsignals);

  /* Ensure ring headroom before writing entries. */
  uint32_t gpget = nv_rd32(&ch->vm->gpu->dev.vram, ch->gpget_paddr);
  uint32_t gpput = (uint32_t)(ch->put % ch->entries);
  uint32_t used = (gpput >= gpget) ? (gpput - gpget) : (ch->entries - gpget + gpput);
  if (used + need_entries >= ch->entries) {
    if (tinynv_vk_chan_sync_internal(ch, 2000)) return -1;
  }

  uint32_t *scratch_cpu = NULL;
  uint64_t scratch_va = 0;
  if (vk_scratch_alloc(ch, wait_dw + sig_dw, &scratch_cpu, &scratch_va)) return -1;

  uint64_t entries_buf[TINYNV_VK_RING_ENTRIES];
  uint32_t nent = 0;

  /* 1. Wait batch (64-bit host semaphore acquires). */
  if (nwaits > 0) {
    tinynv_cmdbuf_t cb = {.words = scratch_cpu, .n = 0, .cap = wait_dw};
    for (uint32_t i = 0; i < nwaits; i++) {
      if (tinynv_cmd_wait(&cb, tinynv_vk_vm_sem_va(ch->vm, waits[i].sem_slot), waits[i].value))
        return -1;
    }
    entries_buf[nent++] = tinynv_ring_entry_flags(scratch_va, cb.n, 0);
  }

  /* 2. Client pushbuffers directly as GPFIFO entries. */
  for (uint32_t i = 0; i < npushes; i++) {
    int no_prefetch = (pushes[i].flags & TINYNV_VK_PUSH_NO_PREFETCH) != 0;
    entries_buf[nent++] =
        tinynv_ring_entry_flags(pushes[i].va, pushes[i].size_bytes / 4u, no_prefetch);
  }

  /* 3. Signal + internal channel-fence release batch. */
  uint32_t *scpu = scratch_cpu + wait_dw;
  uint64_t sva = scratch_va + (uint64_t)wait_dw * 4ull;
  tinynv_cmdbuf_t scb = {.words = scpu, .n = 0, .cap = sig_dw};
  for (uint32_t i = 0; i < nsignals; i++) {
    if (tinynv_cmd_release(&scb, tinynv_vk_vm_sem_va(ch->vm, signals[i].sem_slot),
                           signals[i].value))
      return -1;
  }
  uint64_t next_seq = ch->fence_seq + 1ull;
  if (tinynv_cmd_release(&scb, tinynv_vk_vm_sem_va(ch->vm, ch->fence_slot), next_seq)) return -1;
  entries_buf[nent++] = tinynv_ring_entry_flags(sva, scb.n, 0);
  /* Ensure host-DMA scratch pushbuffer writes land before GPFIFO/doorbell. */
  vk_barrier_oshst();

  tinynv_gpu_t *g = ch->vm->gpu;
  for (uint32_t i = 0; i < nent; i++) {
    uint32_t slot = (uint32_t)(ch->put % ch->entries);
    nv_wr_block(&g->dev.vram, ch->fifo_paddr + (uint64_t)slot * 8ull, &entries_buf[i], 8);
    ch->put++;
  }
  uint32_t new_put = (uint32_t)(ch->put % ch->entries);
  nv_wr32(&g->dev.vram, ch->gpput_paddr, new_put);

  /* Mandatory BAR1 readback fence before ringing BAR0 doorbell (see submit.c). */
  (void)nv_rd32(&g->dev.vram, ch->gpput_paddr);
  tinynv_wr32(&g->dev, TINYNV_DOORBELL, ch->token);
  ch->fence_seq = next_seq;
  return 0;
}
