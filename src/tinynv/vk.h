/*
 * Internal Vulkan primitives for libtinynv: per-client isolated VMs, shared 64-bit
 * semaphore page, multi-engine GSP-RM GPFIFO channels, VRAM BOs, and raw pushbuf submission.
 */
#ifndef TINYNV_VK_H
#define TINYNV_VK_H

#include "gpu.h"
#include "mmu.h"
#include "tinynv.h"

#include <stddef.h>
#include <stdint.h>
/* Engine mask and push flag constants live in public tinynv.h. */

/* Per-VM GPU virtual address layout (512 GiB client space below kernel-reserved space). */
#define TINYNV_VK_VA_START       (4ull << 20)
#define TINYNV_VK_VA_END         (1ull << 39)
#define TINYNV_VK_SEM_PAGE_BYTES (16u * 1024u)
#define TINYNV_VK_SEM_SLOTS      (TINYNV_VK_SEM_PAGE_BYTES / 8u)
#define TINYNV_VK_SEM_VA         (1ull << 39)
#define TINYNV_VK_CHAN_VA_BASE   ((1ull << 39) + (1ull << 20))
#define TINYNV_VK_CHAN_VA_STRIDE (64ull << 20)
#define TINYNV_VK_MAX_CHANS      64u
#define TINYNV_VK_RING_ENTRIES   1024u
#define TINYNV_VK_SCRATCH_BYTES  (64u * 1024u)

typedef struct tinynv_vk_vm {
  tinynv_gpu_t *gpu;
  uint64_t root_page_table;

  /* Per-VM GSP-RM client object tree. */
  uint32_t rm_client;
  uint32_t rm_root;
  uint32_t rm_device;
  uint32_t rm_subdevice;
  uint32_t rm_virtmem;
  uint32_t rm_vaspace;

  /* 16 KiB host-DMA shared semaphore page mapped at TINYNV_VK_SEM_VA. */
  tinynv_dma_t sem_dma;
  uint64_t *sem_cpu;
  uint64_t sem_used[TINYNV_VK_SEM_SLOTS / 64u];

  /* Active channel VA slots (bitmask over TINYNV_VK_MAX_CHANS). */
  uint64_t chan_slots;
} tinynv_vk_vm_t;

typedef struct tinynv_vk_bo {
  tinynv_gpu_t *gpu;
  uint64_t size;
  int nranges;
  tinynv_paddr_range_t *ranges;
} tinynv_vk_bo_t;

typedef struct tinynv_vk_chan {
  tinynv_vk_vm_t *vm;
  uint32_t slot;
  uint32_t engines;
  uint32_t runlist;
  uint32_t engine_type;

  /* GSP-RM channel hierarchy. */
  uint32_t rm_tsg;
  uint32_t rm_ctxshare;
  uint32_t rm_channel;
  uint32_t rm_obj_3d;
  uint32_t rm_obj_compute;
  uint32_t rm_obj_2d;
  uint32_t rm_obj_i2m;
  uint32_t rm_obj_copy;

  /* BAR1-visible channel state (from TINYNV_REGION_PTABLE) and VRAM method buffer. */
  uint64_t notifier_paddr;
  uint64_t ramfc_paddr;
  uint64_t mthdbuf_paddr;
  uint64_t fifo_paddr; /* 16 KiB: 1024-entry GPFIFO ring (+0) + USERD (+8192) */
  uint64_t fifo_va;
  uint64_t gpput_paddr;
  uint64_t gpget_paddr;

  /* Per-channel GR0 context buffers (allocated when any GR0 engine bit is set). */
  uint64_t grctx_paddr[3];
  uint64_t grctx_va[3];
  uint64_t grctx_size[3];
  int has_grctx;

  /* Host-DMA scratch pushbuffer for internal semaphore waits/signals/fences. */
  tinynv_dma_t scratch_dma;
  uint64_t scratch_va;
  uint32_t scratch_pos; /* dword offset inside scratch_dma */

  /* Doorbell & timeline tracking. */
  uint32_t token;
  uint32_t entries;
  uint64_t put;
  uint32_t fence_slot;
  uint64_t fence_seq;
} tinynv_vk_chan_t;

int tinynv_vk_validate_engines(uint32_t engine_mask);

int tinynv_vk_vm_create(tinynv_gpu_t *g, tinynv_vk_vm_t **out);
void tinynv_vk_vm_destroy(tinynv_vk_vm_t *vm);

int tinynv_vk_vm_sem_alloc(tinynv_vk_vm_t *vm, uint64_t initial_val, uint32_t *slot_out);
void tinynv_vk_vm_sem_free(tinynv_vk_vm_t *vm, uint32_t slot);
uint64_t tinynv_vk_vm_sem_va(const tinynv_vk_vm_t *vm, uint32_t slot);
uint64_t tinynv_vk_vm_sem_read(const tinynv_vk_vm_t *vm, uint32_t slot);
void tinynv_vk_vm_sem_write(const tinynv_vk_vm_t *vm, uint32_t slot, uint64_t val);

int tinynv_vk_bo_alloc(tinynv_gpu_t *g, uint64_t size, uint64_t align, tinynv_vk_bo_t **out);
void tinynv_vk_bo_free(tinynv_vk_bo_t *bo);
int tinynv_vk_vm_map_bo_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size,
                                 const tinynv_vk_bo_t *bo, uint64_t bo_offset, uint8_t pte_kind);
int tinynv_vk_vm_map_sysmem_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size,
                                     const uint64_t *iova_pages_4k, size_t npages,
                                     uint8_t pte_kind);
int tinynv_vk_vm_map_sparse_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size);
int tinynv_vk_vm_unmap_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size);

int tinynv_vk_chan_create(tinynv_vk_vm_t *vm, uint32_t engine_mask, tinynv_vk_chan_t **out);
void tinynv_vk_chan_destroy(tinynv_vk_chan_t *chan);
int tinynv_vk_chan_submit_internal(tinynv_vk_chan_t *chan, const tinynv_vk_sem_op_t *waits,
                                   uint32_t nwaits, const tinynv_vk_push_t *pushes,
                                   uint32_t npushes, const tinynv_vk_sem_op_t *signals,
                                   uint32_t nsignals);
int tinynv_vk_chan_sync_internal(tinynv_vk_chan_t *chan, int timeout_ms);

#endif
