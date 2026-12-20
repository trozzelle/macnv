/*
 * Internal Vulkan primitives for libtinynv: per-client isolated VMs, shared 64-bit
 * semaphore page, multi-engine GSP-RM GPFIFO channels, VRAM BOs, and raw pushbuf submission.
 *
 * Every function returning int here returns a tinynv_status_t value: TINYNV_OK, TINYNV_ERR_INVALID for an argument
 * or handle state the call refuses, TINYNV_ERR_OOM when memory, page tables, slots or channels ran out, and
 * TINYNV_ERR_DRIVER when GSP-RM, the MMU or the engine did not do what was asked. tinynv_last_error() says which.
 */
#ifndef TINYNV_VK_H
#define TINYNV_VK_H

#include "gpu.h"
#include "mmu.h"
#include "tinynv.h"

#include <stddef.h>
#include <stdint.h>
/* Engine mask and push flag constants live in public tinynv.h. */

/* Per-VM GPU virtual address layout: the client owns [VA_START, VA_END); everything from VA_END up is the driver's. */
#define TINYNV_VK_VA_START       (4ull << 20)
#define TINYNV_VK_VA_END         (1ull << 39)
/* The client semaphore page: every one of its 64-bit slots is the client's. */
#define TINYNV_VK_SEM_PAGE_BYTES (16u * 1024u)
#define TINYNV_VK_SEM_SLOTS      (TINYNV_VK_SEM_PAGE_BYTES / 8u)
#define TINYNV_VK_SEM_VA         (1ull << 39)
/* The channels' own fences, one 64-bit slot per channel slot, on a page of their own the driver allocates and never
 * shares. A client can neither read, write, wait on nor signal them: a fence the client could move would let a sync
 * return while the engine is still fetching the scratch batches it guards. The page is mapped at FENCE_VA, inside a
 * reserved FENCE_VA_BYTES window (the host page it comes from may be larger than the fences need). */
#define TINYNV_VK_FENCE_PAGE_BYTES 4096u
#define TINYNV_VK_FENCE_VA         (TINYNV_VK_SEM_VA + TINYNV_VK_SEM_PAGE_BYTES)
#define TINYNV_VK_FENCE_VA_BYTES   (64ull << 10)
#define TINYNV_VK_CHAN_VA_BASE     ((1ull << 39) + (1ull << 20))
#define TINYNV_VK_CHAN_VA_STRIDE   (64ull << 20)
#define TINYNV_VK_MAX_CHANS        64u
/* Two 64-bit fence slots per channel: [0..63] trailing retire fence, [64..127] pre-signal work_done fence. */
#define TINYNV_VK_FENCE_SLOTS      (TINYNV_VK_MAX_CHANS * 2u)
/* The graphics engine's global context buffers, mapped into every VM above the channel slices (see vk.c). */
#define TINYNV_VK_GLOBAL_CTX_VA    ((1ull << 39) + (8ull << 30))
#define TINYNV_VK_GLOBAL_CTX_BYTES (4ull << 30)
#define TINYNV_VK_GLOBAL_CTX_MAX   7u
#define TINYNV_VK_RING_ENTRIES     1024u
#define TINYNV_VK_SCRATCH_BYTES    (64u * 1024u)
/* The page tables one VM may hold (16 MiB). They come out of the region CUDA's own tables and every channel's ring
 * live in, so a client that maps or sparsifies in a costly shape runs out of its own budget, not everyone's. */
#define TINYNV_VK_PT_BUDGET_TABLES 4096u

_Static_assert(TINYNV_VK_SEM_VA >= TINYNV_VK_VA_END, "the semaphore page must sit outside the client range");
_Static_assert(TINYNV_VK_CHAN_VA_BASE + (uint64_t)TINYNV_VK_MAX_CHANS * TINYNV_VK_CHAN_VA_STRIDE <=
                   TINYNV_VK_GLOBAL_CTX_VA,
               "the global context buffers must sit above every channel slice");
_Static_assert(TINYNV_VK_SEM_SLOTS % 64u == 0, "client semaphore slots are allocated a 64-bit word at a time");
_Static_assert(TINYNV_VK_FENCE_SLOTS * 8u <= TINYNV_VK_FENCE_PAGE_BYTES,
               "every channel's retire and work_done fences fit the fence page");
_Static_assert(TINYNV_VK_FENCE_VA + TINYNV_VK_FENCE_VA_BYTES <= TINYNV_VK_CHAN_VA_BASE,
               "the fence page window must sit below the channel slices");

/* One client range backed by a BO, so the BO cannot be freed while any VM can still reach it: a node of the VM's AVL
 * tree of such ranges, ordered by va (they never overlap), so recording a change costs O(log n) whatever the VM holds. */
typedef struct tinynv_vk_bind {
  uint64_t va, size;
  struct tinynv_vk_bo *bo;
  struct tinynv_vk_bind *kid[2];
  int height;
} tinynv_vk_bind_t;

typedef struct tinynv_vk_vm {
  tinynv_gpu_t *gpu;
  uint64_t root_page_table;
  tinynv_pt_budget_t pt_budget;
  /* TINYNV_VK_GART_UNCACHED=1 was set when the VM was made: its client GART maps stay uncached and its submits skip the
   * L2 sync. Read once, by tinynv_vk_vm_init_policy, because every submit asks. */
  int gart_uncached;

  /* Per-VM GSP-RM client object tree. */
  uint32_t rm_client;
  uint32_t rm_root;
  uint32_t rm_device;
  uint32_t rm_subdevice;
  uint32_t rm_virtmem;
  uint32_t rm_vaspace;

  /* The 16 KiB client semaphore page mapped at TINYNV_VK_SEM_VA: the VM's own host-DMA page (sem_dma), or one the
   * caller owns (sem_external), which the VM maps but never frees. sem_mapped is set once mapping it has begun, so a
   * VM whose creation failed before that can say the GPU never had the page. */
  tinynv_dma_t sem_dma;
  int sem_external;
  int sem_mapped;
  uint64_t *sem_cpu;
  uint64_t sem_used[TINYNV_VK_SEM_SLOTS / 64u];

  /* The channels' fence page, mapped at TINYNV_VK_FENCE_VA; always the VM's own, never handed to a client. */
  tinynv_dma_t fence_dma;
  uint64_t *fence_cpu;

  /* The boot's global GR context buffers, mapped (not owned) at TINYNV_VK_GLOBAL_CTX_VA and up. */
  uint16_t gctx_id[TINYNV_VK_GLOBAL_CTX_MAX];
  uint64_t gctx_va[TINYNV_VK_GLOBAL_CTX_MAX];
  uint32_t ngctx;

  /* Client ranges backed by BOs (the tree's root, nbinds nodes), and nodes reserved for the change being made (linked
   * through kid[0]). */
  tinynv_vk_bind_t *binds, *spare;
  uint32_t nbinds, nspare;

  /* Open channels' VA/fence slots (bitmask over TINYNV_VK_MAX_CHANS); the VM refuses to close while any is set. A
   * channel GSP-RM would not free moves to leaked_chan_slots for good: it may still be scheduled on this VM, so the slot
   * is never reused and the VM can only be given up (tinynv_vk_vm_destroy), never released. */
  uint64_t chan_slots;
  uint64_t leaked_chan_slots;
  struct tinynv_vk_chan *chans[TINYNV_VK_MAX_CHANS];

  /* First hardware fault captured on any channel of this VM (latched once). */
  tinynv_vk_fault_info_t fault_info;
} tinynv_vk_vm_t;

typedef struct tinynv_vk_bo {
  tinynv_gpu_t *gpu;
  uint64_t size;
  int nranges;
  tinynv_paddr_range_t *ranges;
  /* Owner/export reference count (>= 1 while live). Physical VRAM is freed only when the last ref drops. */
  uint32_t refs;
  /* How many VM ranges map this BO now; the last ref refuses to be freed while it is not zero. */
  uint32_t map_count;
  /* Set when a failed map or torn-down VM may have left the BO's pages where the MMU can still reach them: its memory
   * is counted as leaked once, and dropping the last ref takes the handle without releasing the physical memory. */
  int leaked;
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
  uint32_t rm_debugger;

  /* BAR1-visible channel state (from TINYNV_REGION_PTABLE) and VRAM method buffer. */
  uint64_t notifier_paddr;
  int fault_reported;
  uint64_t rc_seq_start; /* gsp.rc_event_seq snapshot when this channel was created */
  uint64_t fault_event_start; /* gsp.fault_event_seq snapshot when this channel was created */
  /* A fault on this channel keeps GSP-RM's device-wide fault state set even after the channel is freed (the daemon's
   * own clear channel); see tinynv_gsp_fault_try_recover. */
  int faults_sticky;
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
  uint32_t scratch_pos;     /* next dword offset inside scratch_dma */
  uint32_t scratch_tail_dw; /* oldest unretired dword offset inside scratch_dma */

  /* Lazily-allocated host-DMA pushbuffer for daemon-emitted GART->VRAM mirror copies. */
  tinynv_dma_t mirror_dma;
  uint64_t mirror_va;
  uint32_t mirror_pos;     /* next dword offset inside mirror_dma */
  uint32_t mirror_tail_dw; /* oldest unretired dword offset inside mirror_dma */

  /* Per-submit inflight ring for circular fence-driven reclamation of GPFIFO, scratch, and mirror DMA. */
  struct {
    uint64_t fence_seq;
    uint32_t gpfifo_put_end;
    uint32_t scratch_off;
    uint32_t scratch_dw;
    uint32_t mirror_off;
    uint32_t mirror_dw; /* 0 when submit had nmirrors == 0 */
  } inflight[TINYNV_VK_RING_ENTRIES];
  uint32_t inflight_head;
  uint32_t inflight_tail;
  uint32_t inflight_count;
  uint32_t mirror_inflight_count;

  /* Doorbell & timeline tracking. */
  uint32_t token;
  uint32_t entries;
  uint64_t put;
  uint32_t gpget_cached;   /* conservative cached GPGET slot; reclaimed from retired fences */
  uint32_t fence_slot;     /* == slot: trailing 64-bit retire fence on the VM's fence page */
  uint32_t work_done_slot; /* == slot + TINYNV_VK_MAX_CHANS: pre-signal 64-bit work_done fence */
  uint64_t fence_seq;
  /* Waiters that may have dropped the caller's lock (see tinynv_vk_chan_wait_fence); the channel refuses to close
   * while any is inside. */
  uint32_t busy;
  /* Set by tinynv_vk_chan_close before it lets the lock go to drain: from then on the public submit, sync and close
   * calls refuse the channel, so nothing new can start on it or wait on it while it is being taken apart. */
  int closing;
} tinynv_vk_chan_t;

int tinynv_vk_validate_engines(uint32_t engine_mask);
/* Whether any open channel with work not yet retired has a GSP-RM fault. Idle channels are not read, so this is cheap
 * to poll. */
int tinynv_vk_vm_check_fault(tinynv_vk_vm_t *vm);
int tinynv_vk_vm_get_fault_info(const tinynv_vk_vm_t *vm, tinynv_vk_fault_info_t *out);

/* A VM whose client semaphore page is its own (sem_cpu NULL) or the caller's: sem_cpu and n_4k_pages 4 KiB pages at
 * sem_iova_4k, TINYNV_VK_SEM_PAGE_BYTES in all. The caller keeps such a page allocated - and where the GPU can reach
 * it - until tinynv_vk_vm_destroy returns TINYNV_OK. When this call fails, *sem_quarantined_out (may be NULL) is set
 * only if the caller's page was mapped and the tear-down of the half-made VM was not confirmed: the GPU may then still
 * reach the page, which must never be reused. Otherwise the page is the caller's again. */
int tinynv_vk_vm_create(tinynv_gpu_t *g, void *sem_cpu, const uint64_t *sem_iova_4k, size_t n_4k_pages,
                        tinynv_vk_vm_t **out, int *sem_quarantined_out);
/* Read the settings from the environment that a VM keeps for its lifetime (gart_uncached). tinynv_vk_vm_create does it. */
void tinynv_vk_vm_init_policy(tinynv_vk_vm_t *vm);
/* Refuses (TINYNV_ERR_INVALID) while a channel is open. TINYNV_ERR_DRIVER means the VM is gone but what it mapped was
 * leaked rather than released: the MMU did not confirm its tear-down, or a channel GSP-RM would not free may still be
 * scheduled on it (leaked_chan_slots). Either way the semaphore page may still be reached and is never reused. */
int tinynv_vk_vm_destroy(tinynv_vk_vm_t *vm);
/* The part of tinynv_vk_vm_create after the GSP-RM objects: give the VM its semaphore page (as there) and its fence
 * page, and map both. On failure tinynv_vk_vm_destroy takes back whatever was set up. */
int tinynv_vk_vm_map_sem_pages(tinynv_vk_vm_t *vm, void *sem_cpu, const uint64_t *sem_iova_4k, size_t n_4k_pages);
/* Map the graphics engine's global context buffers (gsp.grctx) into the VM's reserved region and record their
 * promotion ids and addresses in vm->gctx_id/gctx_va/ngctx. A no-op while no graphics context was set up. */
int tinynv_vk_vm_map_global_ctx(tinynv_vk_vm_t *vm);

/* Client semaphore slots, [0, TINYNV_VK_SEM_SLOTS). */
int tinynv_vk_vm_sem_alloc(tinynv_vk_vm_t *vm, uint64_t initial_val, uint32_t *slot_out);
int tinynv_vk_vm_sem_free(tinynv_vk_vm_t *vm, uint32_t slot);
/* Is `slot` a client slot that is currently allocated? */
int tinynv_vk_vm_sem_check(const tinynv_vk_vm_t *vm, uint32_t slot);
uint64_t tinynv_vk_vm_sem_va(const tinynv_vk_vm_t *vm, uint32_t slot);
/* Raw access to any slot of the page; the public API checks with tinynv_vk_vm_sem_check first. */
uint64_t tinynv_vk_vm_sem_read(const tinynv_vk_vm_t *vm, uint32_t slot);
void tinynv_vk_vm_sem_write(const tinynv_vk_vm_t *vm, uint32_t slot, uint64_t val);
/* A channel slot's fence on the fence page. */
uint64_t tinynv_vk_vm_fence_va(uint32_t chan_slot);
uint64_t tinynv_vk_vm_fence_read(const tinynv_vk_vm_t *vm, uint32_t chan_slot);
void tinynv_vk_vm_fence_write(const tinynv_vk_vm_t *vm, uint32_t chan_slot, uint64_t val);

int tinynv_vk_bo_alloc(tinynv_gpu_t *g, uint64_t size, uint64_t align, tinynv_vk_bo_t **out);
/* Take an additional reference on a live, non-leaked VRAM BO so it can be shared across VMs or exports. */
int tinynv_vk_bo_ref(tinynv_vk_bo_t *bo);
/* Drop one reference on the BO. Refuses (TINYNV_ERR_INVALID) on the last ref while any VM still maps the BO.
 * TINYNV_ERR_DRIVER on the last ref means the BO was leaked: the struct is freed, its memory is not. */
int tinynv_vk_bo_free(tinynv_vk_bo_t *bo);
/* Give up one reference on a BO whose memory a wedged VM may still reach: marks it leaked once and frees the struct
 * only when the last reference drops. */
void tinynv_vk_bo_forget(tinynv_vk_bo_t *bo);
/* Give up on a newly allocated BO whose memory something may still reach: the struct goes, the memory is counted as leaked. */
void tinynv_vk_bo_leak(tinynv_vk_bo_t *bo);
/* A persistent identity window over all of mm->pa, held in a page-table tree that belongs to the driver's own private
 * copy-only clear VM (root_pt) and to nothing else: never the driver tree CUDA kernels run in, and never a client VM.
 * Zeroing through it needs no page-table RPC per BO. root_pt is set by the owner of the tree before first use; va, base
 * and size describe the window once it is mapped (size 0 until then); failed latches a window that could not be
 * established, after which it is never retried. */
typedef struct {
  uint64_t root_pt, va, base, size;
  int failed;
} tinynv_vk_clear_win_t;

/* What clearing a new BO needs from the copy engine: zero writes zeros over [va, va+bytes) of the tree the engine
 * runs in and waits for them, idle confirms nothing queued on the engine is still running. Both return 0 on success.
 * With `win` set, BOs are zeroed through that window - the callbacks then take window addresses - and only when it
 * is not available (faithful mode, or it could not be mapped) does the clear go through a temporary scratch address in
 * the driver's own tree as the callbacks of a `win == NULL` clear do. */
typedef struct {
  int (*zero)(void *arg, uint64_t va, uint64_t bytes);
  int (*zero_ranges)(void *arg, const uint64_t *vas, const uint64_t *sizes, uint32_t nranges);
  int (*idle)(void *arg);
  void *arg;
  tinynv_vk_clear_win_t *win;
} tinynv_vk_clear_t;
/* Map `win` if it is not mapped yet. TINYNV_OK: it is mapped and usable. TINYNV_ERR_NOT_READY: it is unavailable (faithful
 * mode, no tree, no room in the address space, or the map failed and was cleanly undone) and `win->failed` says so;
 * the clear must take the scratch path. TINYNV_ERR_DRIVER: the map failed and could not be undone, so the tree may
 * still reach memory: the device is wedged and the whole of mm->pa counted as leaked. */
int tinynv_vk_clear_win_map(tinynv_mm_t *mm, tinynv_vk_clear_win_t *win);
/* Take a mapped window out of its tree. TINYNV_ERR_DRIVER when the MMU did not confirm: the device is wedged and the
 * window's memory is counted as leaked. Does nothing for a window that is not mapped. */
int tinynv_vk_clear_win_unmap(tinynv_mm_t *mm, tinynv_vk_clear_win_t *win);
/* A new BO that reads as zero, cleared through `clear`. When the clear cannot be confirmed finished - it failed and the
 * engine was not confirmed idle, or its scratch mapping could not be taken down - the BO and its scratch address are
 * leaked (tinynv_vk_bo_leak) rather than released, and TINYNV_ERR_DRIVER is returned. */
int tinynv_vk_bo_alloc_cleared(tinynv_gpu_t *g, uint64_t size, uint64_t align, const tinynv_vk_clear_t *clear,
                               tinynv_vk_bo_t **out);
int tinynv_vk_vm_map_bo_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size, tinynv_vk_bo_t *bo,
                                 uint64_t bo_offset, uint8_t pte_kind);
int tinynv_vk_vm_map_sysmem_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size,
                                     const uint64_t *iova_pages_4k, size_t npages,
                                     uint8_t pte_kind, int uncached);

int tinynv_vk_vm_map_sparse_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size);
int tinynv_vk_vm_unmap_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size);

/* Called between polls of a fence instead of sleeping, so a caller can drop its lock for the wait: it must sleep
 * briefly and return with the lock held again. NULL sleeps with the lock held. */
typedef void (*tinynv_vk_relax_fn)(void *arg);

int tinynv_vk_chan_create(tinynv_vk_vm_t *vm, uint32_t engine_mask, tinynv_vk_chan_t **out);
/* Refuses (TINYNV_ERR_INVALID) while another thread is waiting on the channel. Otherwise it drains submitted work for up
 * to drain_ms (0: not at all), calling `relax` between polls, and the channel is gone when this returns. The drain is
 * a courtesy, not what makes the release safe: TINYNV_ERR_DRIVER means GSP-RM would not free the channel, so
 * everything it may still use - its memory, its mappings and its slot in the VM - was kept and leaked rather than
 * released, and its VM can no longer be released either. */
int tinynv_vk_chan_destroy(tinynv_vk_chan_t *chan, int drain_ms, tinynv_vk_relax_fn relax, void *arg);
/* Whether everything submitted to the channel has retired. Never waits. */
int tinynv_vk_chan_idle(const tinynv_vk_chan_t *ch);
void tinynv_vk_chan_fence_internal(const tinynv_vk_chan_t *ch, uint64_t *submitted_out,
                                    uint64_t *work_done_out, uint64_t *retired_out);

/* Wait until the channel's fence reaches `target` (0: nothing to wait for). */
int tinynv_vk_chan_wait_fence(tinynv_vk_chan_t *chan, uint64_t target, int timeout_ms,
                              tinynv_vk_relax_fn relax, void *arg);
int tinynv_vk_chan_sync_internal(tinynv_vk_chan_t *chan, int timeout_ms, tinynv_vk_relax_fn relax,
                                 void *arg);
/* When the ring or the scratch buffer has no room until earlier work retires, waits for it (up to 2 s, through `relax`)
 * or, with nowait, submits nothing and returns TINYNV_ERR_NOT_READY at once. */
int tinynv_vk_chan_submit_internal(tinynv_vk_chan_t *chan, const tinynv_vk_sem_op_t *waits,
                                   uint32_t nwaits, const tinynv_vk_push_t *pushes,
                                   uint32_t npushes, const tinynv_vk_sem_op_t *signals,
                                   uint32_t nsignals, int nowait, tinynv_vk_relax_fn relax, void *arg);
int tinynv_vk_chan_submit_mirrors_internal(tinynv_vk_chan_t *chan, const tinynv_vk_sem_op_t *waits,
                                           uint32_t nwaits, const tinynv_vk_mirror_copy_t *mirrors,
                                           uint32_t nmirrors, const tinynv_vk_push_t *pushes,
                                           uint32_t npushes, const tinynv_vk_sem_op_t *signals,
                                           uint32_t nsignals, int nowait, tinynv_vk_relax_fn relax,
                                           void *arg);

#endif
