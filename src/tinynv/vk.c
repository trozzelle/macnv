/*
 * Vulkan hardware primitives for libtinynv: per-client isolated VMs, shared 64-bit
 * semaphore page, VRAM BOs, multi-engine GSP-RM channels, and raw GPFIFO submission.
 */
#include "vk.h"
#include "dev.h"
#include "gsp.h"
#include "internal.h"
#include "nv_regs.h"
#include "nv_structs.h"
#include "submit.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VK_PAGE 0x1000ull
#define VK_FIFO_BYTES (16ull * 1024ull)
#define VK_USERD_OFF ((uint64_t)TINYNV_VK_RING_ENTRIES * 8ull)
#define VK_MTHDBUF_BYTES 0x5000ull
#define VK_GR0_MASK                                                                                \
  (TINYNV_VK_ENGINE_3D | TINYNV_VK_ENGINE_COMPUTE | TINYNV_VK_ENGINE_2D | TINYNV_VK_ENGINE_M2MF)
/* Scratch dwords per 64-bit semaphore acquire, per release + interrupt, and per L2 sysmem sync. */
#define VK_WAIT_DW 6u
#define VK_SIGNAL_DW 8u
#define VK_WORK_DONE_DW 6u
#define VK_CE_FLUSH_DW 4u
#define VK_L2_INVAL_DW 5u
#define VK_L2_FLUSH_DW 2u

/* Client GART BOs are mapped L2-cached (VOL=0 on Ampere/Ada) when the channel class supports
 * NVC56F L2_SYSMEM_INVALIDATE + SET_REFERENCE. Semaphore, fence, scratch DMA, and explicit
 * uncached GART (e.g. PBDMA event heap) pages stay uncached. Set TINYNV_VK_GART_UNCACHED=1 before a VM is created to
 * force uncached GART on it. */
void tinynv_vk_vm_init_policy(tinynv_vk_vm_t *vm) {
  const char *e = getenv("TINYNV_VK_GART_UNCACHED");
  vm->gart_uncached = e && e[0] == '1' && e[1] == '\0';
}

static int vk_gart_l2_cached(const tinynv_vk_vm_t *vm) {
  return vm->gpu && vm->gpu->dev.class_gpfifo == TINYNV_CLASS_GPFIFO_AMPERE && !vm->gart_uncached;
}

/* Record why, and answer with a status. */
#define VK_ERR(code, ...) (tinynv_fail(__VA_ARGS__), (int)(code))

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

/* What a page-table call's failure means to a caller: a refused argument, no room for a table, or the MMU. */
static int vk_mm_status(int rc) {
  if (!rc) return TINYNV_OK;
  if (rc == TINYNV_MM_EINVAL) return TINYNV_ERR_INVALID;
  if (rc == TINYNV_MM_ENOMEM) return TINYNV_ERR_OOM;
  return TINYNV_ERR_DRIVER;
}

/* Allocate one RM object and hand back its handle only if GSP-RM actually made it. A refused allocation still echoes
 * a handle, and keeping it meant teardown later sent FREE for an object that never existed. */
static int vk_rm_alloc(tinynv_gpu_t *g, uint32_t client, uint32_t parent, uint32_t cls, void *params,
                       size_t len, uint32_t *out, const char *what) {
  uint32_t h = 0;
  if (tinynv_gsp_rm_alloc_as(g, client, parent, 0, cls, params, len, &h)) return TINYNV_ERR_DRIVER;
  if (g->gsp.last_alloc_status)
    return VK_ERR(TINYNV_ERR_DRIVER, "GSP-RM refused the Vulkan %s (class %#x, status %#x)", what, cls,
                  g->gsp.last_alloc_status);
  *out = h;
  return TINYNV_OK;
}

int tinynv_vk_validate_engines(uint32_t engine_mask) {
  if (!engine_mask || (engine_mask & ~TINYNV_VK_ENGINE_ALL) != 0)
    return VK_ERR(TINYNV_ERR_INVALID, "invalid Vulkan engine mask %#x", engine_mask);
  return TINYNV_OK;
}

static int vk_validate_kind(tinynv_vk_vm_t *vm, uint8_t pte_kind) {
  if (!tinynv_pte_kind_valid(vm->gpu->mm.dev->mmu_ver, pte_kind))
    return VK_ERR(TINYNV_ERR_INVALID, "unsupported Vulkan page kind %#x", pte_kind);
  return TINYNV_OK;
}

/* --- Semaphore slot management ------------------------------------------------------------------ */

int tinynv_vk_vm_sem_alloc(tinynv_vk_vm_t *vm, uint64_t initial_val, uint32_t *slot_out) {
  if (!vm || !vm->sem_cpu || !slot_out)
    return VK_ERR(TINYNV_ERR_INVALID, "invalid VM semaphore alloc arguments");
  for (uint32_t w = 0; w < TINYNV_VK_SEM_SLOTS / 64u; w++) {
    uint64_t free_bits = ~vm->sem_used[w];
    if (!free_bits) continue;
    uint32_t bit = (uint32_t)__builtin_ctzll(free_bits);
    uint32_t slot = w * 64u + bit;
    vm->sem_used[w] |= (1ull << bit);
    tinynv_vk_vm_sem_write(vm, slot, initial_val);
    *slot_out = slot;
    return TINYNV_OK;
  }
  return VK_ERR(TINYNV_ERR_OOM, "Vulkan VM semaphore page exhausted (%u client slots)", TINYNV_VK_SEM_SLOTS);
}

static int vk_fence_retired(const tinynv_vk_chan_t *ch, uint64_t target);

static void vk_format_engines(uint32_t mask, char *buf, size_t cap) {
  static const struct {
    uint32_t bit;
    const char *name;
  } bits[] = {
      {TINYNV_VK_ENGINE_3D, "3d"},
      {TINYNV_VK_ENGINE_COMPUTE, "comp"},
      {TINYNV_VK_ENGINE_2D, "2d"},
      {TINYNV_VK_ENGINE_M2MF, "i2m"},
      {TINYNV_VK_ENGINE_COPY, "copy"},
  };
  size_t pos = 0;
  for (size_t i = 0; i < sizeof(bits) / sizeof(bits[0]); i++) {
    if (!(mask & bits[i].bit)) continue;
    int n = snprintf(buf + pos, cap - pos, "%s%s", pos ? "+" : "", bits[i].name);
    if (n < 0) break;
    if ((size_t)n >= cap - pos) {
      pos = cap - 1;
      break;
    }
    pos += (size_t)n;
  }
  if (!pos) snprintf(buf, cap, "none");
}

static uint32_t vk_pick_debugger(const tinynv_vk_chan_t *ch) {
  if (ch->rm_debugger) return ch->rm_debugger;
  uint64_t mask = ch->vm->chan_slots;
  while (mask) {
    uint32_t s = (uint32_t)__builtin_ctzll(mask);
    mask &= mask - 1;
    const tinynv_vk_chan_t *och = ch->vm->chans[s];
    if (och && och->rm_debugger) return och->rm_debugger;
  }
  return 0;
}

static uint32_t vk_pick_debugger_obj(const tinynv_vk_chan_t *ch) {
  if (ch->rm_obj_3d) return ch->rm_obj_3d;
  if (ch->rm_obj_compute) return ch->rm_obj_compute;
  uint32_t comp_fallback = 0;
  uint64_t mask = ch->vm->chan_slots;
  while (mask) {
    uint32_t s = (uint32_t)__builtin_ctzll(mask);
    mask &= mask - 1;
    const tinynv_vk_chan_t *och = ch->vm->chans[s];
    if (!och) continue;
    if (och->rm_obj_3d) return och->rm_obj_3d;
    if (och->rm_obj_compute && !comp_fallback) comp_fallback = och->rm_obj_compute;
  }
  return comp_fallback;
}

static int vk_rc_engine_matches(const tinynv_vk_chan_t *ch, uint32_t ev_engine_type) {
  const int is_ce = ev_engine_type >= 0x9u && ev_engine_type <= 0x12u;
  int is_gr_chan;
  if (ch->engine_type != 0u) {
    is_gr_chan = (ch->engine_type == TINYNV_ENGINE_TYPE_GRAPHICS);
  } else {
    is_gr_chan = (ch->engines & ~TINYNV_VK_ENGINE_COPY) != 0u;
  }
  if (is_gr_chan) {
    /* GR0 shares its runlist with GRCE (COPY0 = 0x9). */
    return ev_engine_type == TINYNV_ENGINE_TYPE_GRAPHICS || ev_engine_type == 0x9u;
  }
  if (ch->engine_type != 0u) return ev_engine_type == ch->engine_type;
  return is_ce;
}

static const tinynv_gsp_rc_event_t *vk_find_rc_event(const tinynv_vk_chan_t *ch, uint64_t seq_after,
                                                     int allow_fallback) {
  const tinynv_gpu_t *g = ch->vm->gpu;
  const uint32_t chid = ch->token & 0xfffu;
  const uint64_t total = g->gsp.rc_event_seq;
  const uint64_t avail = total < TINYNV_GSP_RC_EVENTS ? total : TINYNV_GSP_RC_EVENTS;
  const tinynv_gsp_rc_event_t *fallback = NULL;
  for (uint64_t k = 0; k < avail; k++) {
    const uint64_t seq = total - k;
    if (seq <= ch->rc_seq_start) break; /* never attribute events predating this channel */
    const tinynv_gsp_rc_event_t *ev = &g->gsp.rc_events[(seq - 1u) % TINYNV_GSP_RC_EVENTS];
    if (ev->seq != seq) continue;
    if (!vk_rc_engine_matches(ch, ev->engine_type)) continue;
    if (ev->chid == chid) return ev;
    if (allow_fallback && !fallback && seq > seq_after) fallback = ev;
  }
  return allow_fallback ? fallback : NULL;
}

static void vk_decode_fault_via_debugger(tinynv_vk_chan_t *ch, uint32_t n0, tinynv_vk_fault_info_t *fi) {
  tinynv_gpu_t *g = ch->vm->gpu;
  if (tinynv_is_faithful() || !g->gsp.stat_q.base) return;

  const uint64_t rc_seq_before = g->gsp.rc_event_seq;

  /* Drain any queued RC_TRIGGERED (4100) / MMU_FAULT_QUEUED (4101) / OS_ERROR_LOG (4102) immediately
   * without invoking CUDA's compute-channel fault_report(). */
  (void)tinynv_gsp_drain_events(g);

  uint32_t dbg_handle = vk_pick_debugger(ch);
  int temp_dbg = 0;
  if (!dbg_handle) {
    const uint32_t dbg_obj = vk_pick_debugger_obj(ch);
    if (dbg_obj) {
      tinynv_debugger_alloc_t dbg;
      memset(&dbg, 0, sizeof(dbg));
      dbg.hAppClient = ch->vm->rm_client;
      dbg.hClass3dObject = dbg_obj;

      int rc = tinynv_gsp_rm_alloc_as(g, ch->vm->rm_client, ch->vm->rm_device, 0, TINYNV_CLASS_DEBUGGER, &dbg,
                                      sizeof(dbg), &dbg_handle);
      if (rc != 0 || g->gsp.last_alloc_status != 0) {
        fprintf(stderr,
                "tinynv: Vulkan fault debugger alloc (class %#x on obj %#x) failed (rc=%d rm_status=%#x%s%s)\n",
                TINYNV_CLASS_DEBUGGER, dbg_obj, rc, g->gsp.last_alloc_status, rc ? ": " : "",
                rc ? tinynv_last_error() : "");
        dbg_handle = 0;
      } else {
        temp_dbg = 1;
      }
    }
  }

  if (dbg_handle) {
    tinynv_sm_error_states_t *st = calloc(1, sizeof(*st));
    int sm_ok = 0;
    if (st) {
      uint64_t enabled_sms = (uint64_t)g->gsp.tpc_count * (uint64_t)g->gsp.max_sm_per_tpc;
      uint32_t sms_to_read = (enabled_sms > 0u && enabled_sms < TINYNV_DEBUG_MAX_SMS_PER_CALL)
                                 ? (uint32_t)enabled_sms
                                 : TINYNV_DEBUG_MAX_SMS_PER_CALL;
      st->hTargetChannel = ch->rm_channel;
      st->numSMsToRead = sms_to_read;
      int crc = tinynv_gsp_rm_control_as(g, ch->vm->rm_client, dbg_handle,
                                         TINYNV_CTRL_CMD_DEBUG_READ_ALL_SM_ERROR_STATES, st, sizeof(*st));
      if (crc != 0 || g->gsp.last_ctrl_status != 0) {
        fprintf(stderr, "tinynv: Vulkan fault READ_ALL_SM_ERROR_STATES (numSMs=%u) failed (rc=%d rm_status=%#x%s%s)\n",
                sms_to_read, crc, g->gsp.last_ctrl_status, crc ? ": " : "", crc ? tinynv_last_error() : "");
      } else {
        sm_ok = 1;
        fi->mmu_fault_valid = st->mmuFault.valid;
        fi->mmu_fault_word = st->mmuFault.faultInfo;

        uint32_t nsm =
            st->numSMsToRead < TINYNV_DEBUG_MAX_SMS_PER_CALL ? st->numSMsToRead : TINYNV_DEBUG_MAX_SMS_PER_CALL;
        uint32_t shown = 0;
        for (uint32_t i = 0; i < nsm; i++) {
          const tinynv_sm_error_state_t *e = &st->smErrorStateArray[i];
          if (!e->hwwGlobalEsr && !e->hwwWarpEsr && !e->hwwCgaEsr) continue;
          if (fi->sm_error_count == 0) {
            fi->sm_id = i;
            fi->sm_global_esr = e->hwwGlobalEsr;
            fi->sm_warp_esr = e->hwwWarpEsr;
            fi->sm_warp_pc = e->hwwWarpEsrPc64;
            fi->sm_esr_addr = e->hwwEsrAddr;
          }
          fi->sm_error_count++;
          if (shown < 8u) {
            fprintf(stderr, "tinynv:   SM %u: global esr %#x, warp esr %#x, cga esr %#x, warp pc %#llx, address %#llx\n",
                    i, e->hwwGlobalEsr, e->hwwWarpEsr, e->hwwCgaEsr, (unsigned long long)e->hwwWarpEsrPc64,
                    (unsigned long long)e->hwwEsrAddr);
            shown++;
          } else if (shown == 8u) {
            fprintf(stderr, "tinynv:   (more SMs report errors; showing first 8)\n");
            shown++;
          }
        }
      }
      free(st);
    }

    /* Query MMU fault records even if READ_ALL_SM_ERROR_STATES was refused or mmuFault.valid was 0 on an MMU fault. */
    if (fi->mmu_fault_valid || n0 == 0x1fu || !sm_ok) {
      tinynv_mmu_fault_info_t info;
      memset(&info, 0, sizeof(info));
      int mrc = tinynv_gsp_rm_control_as(g, ch->vm->rm_client, dbg_handle,
                                         TINYNV_CTRL_CMD_DEBUG_READ_MMU_FAULT_INFO, &info, sizeof(info));
      if (mrc != 0 || g->gsp.last_ctrl_status != 0) {
        fprintf(stderr,
                "tinynv: Vulkan fault READ_MMU_FAULT_INFO failed (rc=%d rm_status=%#x mmu_word=%#x%s%s)\n", mrc,
                g->gsp.last_ctrl_status, fi->mmu_fault_word, mrc ? ": " : "", mrc ? tinynv_last_error() : "");
      } else {
        uint32_t n = info.count;
        if (n > TINYNV_MMU_FAULT_ENTRIES) n = TINYNV_MMU_FAULT_ENTRIES;
        if (n > TINYNV_VK_FAULT_MAX_ENTRIES) n = TINYNV_VK_FAULT_MAX_ENTRIES;
        fi->mmu_count = n;
        if (n > 0) {
          fprintf(stderr, "tinynv: Vulkan channel %#x MMU fault via debugger (%u entr%s, mmu_valid=%u word=%#x):\n",
                  ch->rm_channel, n, n == 1u ? "y" : "ies", fi->mmu_fault_valid, fi->mmu_fault_word);
          for (uint32_t i = 0; i < n; i++) {
            fi->mmu_entries[i].va = info.mmuFaultInfoList[i].faultAddress;
            fi->mmu_entries[i].fault_type = info.mmuFaultInfoList[i].faultType;
            fi->mmu_entries[i].access_type = info.mmuFaultInfoList[i].accessType;
            fprintf(stderr, "tinynv:   %#018llx  %s (type=0x%x) %s (access=0x%x)\n",
                    (unsigned long long)fi->mmu_entries[i].va,
                    tinynv_gsp_fault_type_name(g, fi->mmu_entries[i].fault_type), fi->mmu_entries[i].fault_type,
                    tinynv_gsp_fault_access_name(fi->mmu_entries[i].access_type), fi->mmu_entries[i].access_type);
          }
        }
      }
    }
    if (temp_dbg)
      (void)tinynv_gsp_rm_free_as(g, ch->vm->rm_client, ch->vm->rm_device, dbg_handle);
  }

  /* Correlate with GSP-RM RC_TRIGGERED (event 4100), which carries the exact faulting VA and fault type for all
   * engines (GR, Compute, Copy, PBDMA) even when 0x83de reports 0 entries. If the VRAM error notifier became visible
   * slightly before GSP-RM enqueued event 4100 on live hardware, wait briefly for an exact chid+engine match on this
   * one-shot fault path; only fall back to an engine-compatible post-drain event after retries exhaust. */
  const tinynv_gsp_rc_event_t *rce = vk_find_rc_event(ch, rc_seq_before, 0);
  if (!rce && fi->mmu_count == 0 && g->dev.pci && g->dev.pci->live) {
    for (int tries = 0; tries < 20 && !rce; tries++) {
      vk_sleep_us(1000u);
      (void)tinynv_gsp_drain_events(g);
      rce = vk_find_rc_event(ch, rc_seq_before, 0);
    }
  }
  if (!rce) rce = vk_find_rc_event(ch, rc_seq_before, 1);
  if (rce) {
    fi->rc_have = 1;
    fi->rc_chid = rce->chid;
    fi->rc_engine_type = rce->engine_type;
    fi->rc_scope = rce->scope;
    if (rce->except_type == 0x1fu || rce->mmu_fault_addr != 0) {
      int dup = 0;
      for (uint32_t i = 0; i < fi->mmu_count; i++) {
        if (fi->mmu_entries[i].va == rce->mmu_fault_addr) {
          dup = 1;
          break;
        }
      }
      if (!dup && fi->mmu_count < TINYNV_VK_FAULT_MAX_ENTRIES) {
        uint32_t idx = fi->mmu_count++;
        fi->mmu_entries[idx].va = rce->mmu_fault_addr;
        fi->mmu_entries[idx].fault_type = rce->mmu_fault_type;
        fi->mmu_entries[idx].access_type = TINYNV_VK_FAULT_ACCESS_UNKNOWN;
      }
      if (!fi->mmu_fault_valid) fi->mmu_fault_valid = 1;
    }
  }
}

/* skip_idle: a channel whose submitted work has all retired is not read. A faulted channel's trailing fence never
 * completes, so an idle one has nothing a fault could be stopping, and skipping it keeps a poll to host memory: the
 * notifier lives in video memory, one TinyGPU round trip per read. A fault already reported always counts. */
static int vk_chan_faulted(tinynv_vk_chan_t *ch, int skip_idle) {
  if (!ch || ch->notifier_paddr == TINYNV_BAD_ADDR) return 0;
  if (ch->fault_reported) return 1;
  if (skip_idle && vk_fence_retired(ch, ch->fence_seq)) return 0;
  tinynv_gpu_t *g = ch->vm->gpu;
  uint32_t n1 = nv_rd32(&g->dev.vram, ch->notifier_paddr + 12);
  if ((n1 >> 16) != 0xffffu) return 0;
  ch->fault_reported = 1;
  uint32_t n0 = nv_rd32(&g->dev.vram, ch->notifier_paddr + 8);
  uint64_t retired = tinynv_vk_vm_fence_read(ch->vm, ch->fence_slot);
  char eng_buf[32];
  vk_format_engines(ch->engines, eng_buf, sizeof(eng_buf));
  fprintf(stderr,
          "tinynv: Vulkan channel %#x [%s] faulted (notifier info32=%#x [%s] info16=%#x status=0xffff "
          "fence=%llu retired=%llu)\n",
          ch->rm_channel, eng_buf, n0, tinynv_gsp_rc_name(n0), n1 & 0xffffu, (unsigned long long)ch->fence_seq,
          (unsigned long long)retired);

  tinynv_vk_fault_info_t fi;
  memset(&fi, 0, sizeof(fi));
  fi.valid = 1;
  fi.rm_channel = ch->rm_channel;
  fi.engine_mask = ch->engines;
  fi.notifier_info32 = n0;
  fi.notifier_info16 = n1 & 0xffffu;
  fi.fence_seq = ch->fence_seq;
  fi.retired_seq = retired;

  vk_decode_fault_via_debugger(ch, n0, &fi);
  if (!ch->vm->fault_info.valid) ch->vm->fault_info = fi;
  return 1;
}

/* Claim at most one unreleased MMU_FAULT_QUEUED (4101) notice belonging to an MMU RC_TRIGGERED entry at rc_idx.
 * Walk unreleased entries in [0, rc_idx) tracking the surplus `bal` of notices over earlier MMU RC events (clamped at
 * zero since an RC cannot claim a later notice). Claiming a notice at index `j` leaves every earlier unreleased MMU RC
 * matchable iff `bal` stays >= 1 across [j, rc_idx), i.e. `j >= first_safe`. Picking the earliest such notice strictly
 * within (ch->fault_event_start, rc_seq) handles arbitrary multi-channel teardown permutations and nested lifetimes
 * without stealing another channel's notice or orphaning a later one. */
static void vk_claim_mmu_notice(tinynv_gsp_t *gsp, const tinynv_vk_chan_t *ch, uint32_t rc_idx) {
  const uint64_t rc_seq = gsp->fault_events[rc_idx].seq;
  uint32_t bal = 0;
  uint32_t first_safe = 0;
  for (uint32_t j = 0; j < rc_idx; j++) {
    const tinynv_gsp_fault_event_t *e = &gsp->fault_events[j];
    if (e->released) continue;
    if (e->fn == TINYNV_MSG_EVENT_MMU_FAULT_QUEUED) {
      bal++;
    } else if (e->fn == TINYNV_MSG_EVENT_RC_TRIGGERED && e->mmu) {
      if (bal > 0) bal--;
    }
    if (bal == 0) first_safe = j + 1u;
  }
  for (uint32_t j = first_safe; j < rc_idx; j++) {
    tinynv_gsp_fault_event_t *en = &gsp->fault_events[j];
    if (!en->released && en->fn == TINYNV_MSG_EVENT_MMU_FAULT_QUEUED && en->seq > ch->fault_event_start &&
        en->seq < rc_seq) {
      en->released = 1;
      return;
    }
  }
}

/* The channel is freed: hand GSP-RM's fault events that were about it back, so the device-wide fault state can clear
 * once nothing else is outstanding (tinynv_gsp_fault_try_recover has the rule). An RC event is this channel's when it
 * names its chid on an engine it runs and arrived after it was made; each such MMU RC event claims at most one
 * preceding unreleased MMU fault notice within the channel's lifetime; and an error log is this channel's when it names
 * its chid on its runlist and the channel was RC'd. A channel that never got a submit token was never scheduled and so
 * never faulted. */
static void vk_chan_release_faults(tinynv_vk_chan_t *ch) {
  tinynv_gpu_t *g = ch->vm->gpu;
  tinynv_gsp_t *gsp = &g->gsp;
  if (ch->faults_sticky || !ch->token) return;
  (void)tinynv_gsp_drain_events(g); /* an event still queued about this channel is collected before it is judged */
  const uint32_t chid = ch->token & 0xfffu;
  int rc_hit = 0;
  for (uint32_t i = 0; i < gsp->fault_event_n; i++) {
    tinynv_gsp_fault_event_t *e = &gsp->fault_events[i];
    if (e->released || e->seq <= ch->fault_event_start || e->fn != TINYNV_MSG_EVENT_RC_TRIGGERED || e->chid != chid)
      continue;
    if (!vk_rc_engine_matches(ch, e->engine_type)) continue;
    e->released = 1;
    rc_hit = 1;
    if (e->mmu) vk_claim_mmu_notice(gsp, ch, i);
  }
  if (rc_hit) {
    for (uint32_t i = 0; i < gsp->fault_event_n; i++) {
      tinynv_gsp_fault_event_t *e = &gsp->fault_events[i];
      if (!e->released && e->seq > ch->fault_event_start && e->fn == TINYNV_MSG_EVENT_OS_ERROR_LOG &&
          e->chid == chid && e->runlist == ch->runlist)
        e->released = 1;
    }
  }
  (void)tinynv_gsp_fault_try_recover(g);
}

int tinynv_vk_vm_check_fault(tinynv_vk_vm_t *vm) {
  if (!vm) return 0;
  uint64_t mask = vm->chan_slots;
  while (mask) {
    uint32_t s = (uint32_t)__builtin_ctzll(mask);
    mask &= mask - 1;
    if (vk_chan_faulted(vm->chans[s], 1)) return 1;
  }
  return 0;
}

int tinynv_vk_vm_get_fault_info(const tinynv_vk_vm_t *vm, tinynv_vk_fault_info_t *out) {
  if (!out) return 0;
  if (!vm || !vm->fault_info.valid) {
    memset(out, 0, sizeof(*out));
    return 0;
  }
  *out = vm->fault_info;
  return 1;
}

int tinynv_vk_vm_sem_check(const tinynv_vk_vm_t *vm, uint32_t slot) {
  if (!vm || !vm->sem_cpu) return VK_ERR(TINYNV_ERR_INVALID, "invalid VM for a semaphore");
  if (slot >= TINYNV_VK_SEM_SLOTS)
    return VK_ERR(TINYNV_ERR_INVALID, "semaphore slot %u is not a client slot (0..%u)", slot,
                  TINYNV_VK_SEM_SLOTS - 1u);
  if (!(vm->sem_used[slot / 64u] & (1ull << (slot % 64u))))
    return VK_ERR(TINYNV_ERR_INVALID, "semaphore slot %u is not allocated", slot);
  return TINYNV_OK;
}

int tinynv_vk_vm_sem_free(tinynv_vk_vm_t *vm, uint32_t slot) {
  int rc = tinynv_vk_vm_sem_check(vm, slot);
  if (rc) return rc;
  vm->sem_used[slot / 64u] &= ~(1ull << (slot % 64u));
  return TINYNV_OK;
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

uint64_t tinynv_vk_vm_fence_va(uint32_t chan_slot) {
  return TINYNV_VK_FENCE_VA + (uint64_t)chan_slot * 8ull;
}

uint64_t tinynv_vk_vm_fence_read(const tinynv_vk_vm_t *vm, uint32_t chan_slot) {
  if (!vm || !vm->fence_cpu || chan_slot >= TINYNV_VK_FENCE_SLOTS) return 0;
  vk_barrier_oshld();
  return __atomic_load_n(&vm->fence_cpu[chan_slot], __ATOMIC_ACQUIRE);
}

void tinynv_vk_vm_fence_write(const tinynv_vk_vm_t *vm, uint32_t chan_slot, uint64_t val) {
  if (!vm || !vm->fence_cpu || chan_slot >= TINYNV_VK_FENCE_SLOTS) return;
  __atomic_store_n(&vm->fence_cpu[chan_slot], val, __ATOMIC_RELEASE);
  vk_barrier_oshst();
}

/* --- Per-client isolated VM --------------------------------------------------------------------- */

static int vk_map_pages_at(tinynv_vk_vm_t *vm, uint64_t va, const uint64_t *pages, size_t npages) {
  if (!pages || !npages) return VK_ERR(TINYNV_ERR_INVALID, "empty host DMA allocation");
  tinynv_paddr_range_t *ranges = calloc(npages, sizeof(*ranges));
  if (!ranges) return VK_ERR(TINYNV_ERR_OOM, "out of memory for DMA page ranges");
  for (size_t i = 0; i < npages; i++) ranges[i] = (tinynv_paddr_range_t){.paddr = pages[i], .size = VK_PAGE};
  int rc = tinynv_mm_map_range_ext(&vm->gpu->mm, vm->root_page_table, va, (uint64_t)npages * VK_PAGE, ranges,
                                   (int)npages, TINYNV_PTE_SYSMEM | TINYNV_PTE_UNCACHED, TINYNV_PTE_KIND_PITCH, 1,
                                   &vm->pt_budget);
  free(ranges);
  return vk_mm_status(rc);
}

static int vk_map_dma_at(tinynv_vk_vm_t *vm, uint64_t va, const tinynv_dma_t *dma) {
  if (!dma) return VK_ERR(TINYNV_ERR_INVALID, "empty host DMA allocation");
  return vk_map_pages_at(vm, va, dma->pages, dma->npages);
}

/* A caller-owned semaphore page: exactly TINYNV_VK_SEM_PAGE_BYTES of 4 KiB pages, 8-byte aligned in the CPU's view. */
static int vk_check_sem_pages(const void *sem_cpu, const uint64_t *sem_iova_4k, size_t n_4k_pages) {
  if (!sem_cpu) return TINYNV_OK;
  if (((uintptr_t)sem_cpu & 7u) || !sem_iova_4k || n_4k_pages != TINYNV_VK_SEM_PAGE_BYTES / VK_PAGE)
    return VK_ERR(TINYNV_ERR_INVALID, "a Vulkan semaphore page is %u bytes of 4 KiB pages (got %zu pages)",
                  TINYNV_VK_SEM_PAGE_BYTES, n_4k_pages);
  for (size_t i = 0; i < n_4k_pages; i++)
    if (sem_iova_4k[i] & (VK_PAGE - 1))
      return VK_ERR(TINYNV_ERR_INVALID, "semaphore page %zu address %#llx is not 4 KiB aligned", i,
                    (unsigned long long)sem_iova_4k[i]);
  return TINYNV_OK;
}

int tinynv_vk_vm_map_sem_pages(tinynv_vk_vm_t *vm, void *sem_cpu, const uint64_t *sem_iova_4k, size_t n_4k_pages) {
  if (!vm || vm->sem_cpu || vm->fence_cpu) return VK_ERR(TINYNV_ERR_INVALID, "invalid VM for its semaphore pages");
  int rc = vk_check_sem_pages(sem_cpu, sem_iova_4k, n_4k_pages);
  if (rc) return rc;
  tinynv_pci_t *pci = vm->gpu->dev.pci;

  /* Each page is recorded before it is mapped, so a mapping that fails part way is still torn down by destroy. */
  if (pci->dma_alloc(pci, TINYNV_VK_FENCE_PAGE_BYTES, &vm->fence_dma)) return TINYNV_ERR_OOM;
  if ((uint64_t)vm->fence_dma.npages * VK_PAGE > TINYNV_VK_FENCE_VA_BYTES)
    return VK_ERR(TINYNV_ERR_OOM, "the Vulkan fence page came as %zu host pages, more than its window holds",
                  vm->fence_dma.npages);
  memset(vm->fence_dma.va, 0, vm->fence_dma.size);
  vm->fence_cpu = (uint64_t *)vm->fence_dma.va;

  if (sem_cpu) {
    vm->sem_external = 1;
    vm->sem_cpu = (uint64_t *)sem_cpu;
  } else {
    if (pci->dma_alloc(pci, TINYNV_VK_SEM_PAGE_BYTES, &vm->sem_dma)) return TINYNV_ERR_OOM;
    vm->sem_cpu = (uint64_t *)vm->sem_dma.va;
  }
  memset(vm->sem_cpu, 0, TINYNV_VK_SEM_PAGE_BYTES);
  vk_barrier_oshst();

  vm->sem_mapped = 1;
  if (sem_cpu) rc = vk_map_pages_at(vm, TINYNV_VK_SEM_VA, sem_iova_4k, n_4k_pages);
  else rc = vk_map_dma_at(vm, TINYNV_VK_SEM_VA, &vm->sem_dma);
  if (!rc) rc = vk_map_dma_at(vm, TINYNV_VK_FENCE_VA, &vm->fence_dma);
  return rc;
}

/* The graphics engine's global context buffers - bundle CB, pagepool, attribute CB, RTV CB, the FECS event buffer, the
 * restricted priv access map (id 10, used by FECS SET_FALCON04 on unprivileged user channels), and the unrestricted
 * priv access map (id 11), by promotion bufferId - are allocated once at boot and promoted for the driver's own channel
 * at addresses in the driver's own tree. A channel in a VM walks the VM's tree instead, where those addresses mean
 * nothing (or, worse, whatever the client mapped there: they sit inside the client range). So each VM maps the same
 * physical buffers at addresses of its own reserved region, and every GR channel in it is promoted at those
 * (tinynv_vk_chan_create). The VM maps them; it never owns or frees them. `idx` is the buffer's place in gsp->grctx,
 * which follows tinynv_gsp_init_gr_context's WANT table. */
static const struct {
  int idx;
  uint16_t id;
} VK_GLOBAL_CTX[TINYNV_VK_GLOBAL_CTX_MAX] = {{2, 3}, {3, 4}, {4, 5}, {5, 6}, {6, 9}, {7, 10}, {8, 11}};

int tinynv_vk_vm_map_global_ctx(tinynv_vk_vm_t *vm) {
  tinynv_gpu_t *g = vm->gpu;
  if (g->gsp.ngrctx < 9) return TINYNV_OK; /* no graphics context was set up: nothing a channel could promote */
  uint64_t va = TINYNV_VK_GLOBAL_CTX_VA;
  const uint64_t end = TINYNV_VK_GLOBAL_CTX_VA + TINYNV_VK_GLOBAL_CTX_BYTES;
  for (uint32_t i = 0; i < TINYNV_VK_GLOBAL_CTX_MAX; i++) {
    const tinynv_vmap_t *m = &g->gsp.grctx[VK_GLOBAL_CTX[i].idx];
    if (m->nranges != 1 || !m->size)
      return VK_ERR(TINYNV_ERR_DRIVER, "global GR context buffer %u is not one contiguous allocation",
                    VK_GLOBAL_CTX[i].id);
    if (m->size > end - va)
      return VK_ERR(TINYNV_ERR_OOM, "global GR context buffers do not fit the VM's reserved %#llx bytes",
                    (unsigned long long)TINYNV_VK_GLOBAL_CTX_BYTES);
    tinynv_paddr_range_t r = {.paddr = m->ranges[0].paddr, .size = m->size};
    int rc = vk_mm_status(tinynv_mm_map_range_ext(&g->mm, vm->root_page_table, va, m->size, &r, 1, 0,
                                                  TINYNV_PTE_KIND_GENERIC, 1, &vm->pt_budget));
    if (rc) return rc;
    vm->gctx_id[i] = VK_GLOBAL_CTX[i].id;
    vm->gctx_va[i] = va;
    vm->ngctx = i + 1;
    va = vk_round_up(va + m->size, 2ull << 20); /* 2 MiB: the attribute CB (id 5) requires it, the rest are cheaper */
  }
  return TINYNV_OK;
}

int tinynv_vk_vm_create(tinynv_gpu_t *g, void *sem_cpu, const uint64_t *sem_iova_4k, size_t n_4k_pages,
                        tinynv_vk_vm_t **out, int *sem_quarantined_out) {
  if (sem_quarantined_out) *sem_quarantined_out = 0;
  if (!g || !out) return VK_ERR(TINYNV_ERR_INVALID, "invalid arguments to tinynv_vk_vm_create");
  int rc = vk_check_sem_pages(sem_cpu, sem_iova_4k, n_4k_pages);
  if (rc) return rc;
  tinynv_vk_vm_t *vm = calloc(1, sizeof(*vm));
  if (!vm) return VK_ERR(TINYNV_ERR_OOM, "out of memory for tinynv_vk_vm_t");
  vm->gpu = g;
  vm->pt_budget.limit = TINYNV_VK_PT_BUDGET_TABLES;
  tinynv_vk_vm_init_policy(vm);

  vm->root_page_table = tinynv_mm_vm_root_alloc(&g->mm);
  if (vm->root_page_table == TINYNV_BAD_ADDR) {
    rc = TINYNV_ERR_OOM;
    goto fail;
  }

  vm->rm_client = tinynv_gsp_next_handle(g);

  tinynv_nv0000_alloc_t root;
  memset(&root, 0, sizeof(root));
  if ((rc = vk_rm_alloc(g, vm->rm_client, 0, TINYNV_CLASS_ROOT, &root, sizeof(root), &vm->rm_root,
                        "client root")))
    goto fail;

  tinynv_nv0080_alloc_t dev;
  memset(&dev, 0, sizeof(dev));
  dev.hClientShare = vm->rm_client;
  dev.vaMode = 0;
  if ((rc = vk_rm_alloc(g, vm->rm_client, vm->rm_client, TINYNV_CLASS_DEVICE, &dev, sizeof(dev),
                        &vm->rm_device, "device")))
    goto fail;

  tinynv_nv2080_alloc_t sub;
  memset(&sub, 0, sizeof(sub));
  if ((rc = vk_rm_alloc(g, vm->rm_client, vm->rm_device, TINYNV_CLASS_SUBDEVICE, &sub, sizeof(sub),
                        &vm->rm_subdevice, "subdevice")))
    goto fail;

  tinynv_memory_virtual_alloc_t vmem;
  memset(&vmem, 0, sizeof(vmem));
  vmem.limit = 0x1ffffffffffffull;
  if ((rc = vk_rm_alloc(g, vm->rm_client, vm->rm_device, TINYNV_CLASS_MEMORY_VIRTUAL, &vmem,
                        sizeof(vmem), &vm->rm_virtmem, "virtual memory object")))
    goto fail;

  tinynv_vaspace_alloc_t va;
  memset(&va, 0, sizeof(va));
  va.vaBase = 0x1000ull;
  va.vaSize = 0x1fffffb000000ull;
  va.flags = TINYNV_VASPACE_FLAGS_ENABLE_PAGE_FAULTING | TINYNV_VASPACE_FLAGS_IS_EXTERNALLY_OWNED;
  if ((rc = vk_rm_alloc(g, vm->rm_client, vm->rm_device, TINYNV_CLASS_VASPACE, &va, sizeof(va),
                        &vm->rm_vaspace, "VASpace")))
    goto fail;

  if (tinynv_gsp_set_page_directory(g, vm->rm_client, vm->rm_device, vm->rm_vaspace,
                                    vm->root_page_table)) {
    rc = TINYNV_ERR_DRIVER;
    goto fail;
  }

  if ((rc = tinynv_vk_vm_map_sem_pages(vm, sem_cpu, sem_iova_4k, n_4k_pages))) goto fail;
  if ((rc = tinynv_vk_vm_map_global_ctx(vm))) goto fail;

  *out = vm;
  return TINYNV_OK;

fail: {
  /* A tear-down the MMU did not confirm leaves what the VM mapped reachable: the caller's semaphore page too, once
   * mapping it had begun. A failure before that - a GSP-RM refusal, a page directory it would not take - never gave
   * the GPU the page, whatever else the tear-down leaked. */
  const int sem_reachable = sem_cpu && vm->sem_mapped;
  if (tinynv_vk_vm_destroy(vm) == TINYNV_ERR_DRIVER) {
    rc = TINYNV_ERR_DRIVER;
    if (sem_quarantined_out) *sem_quarantined_out = sem_reachable;
  }
  return rc;
}
}

static void vk_vm_free_binds(tinynv_vk_vm_t *vm, int release);

int tinynv_vk_vm_destroy(tinynv_vk_vm_t *vm) {
  if (!vm) return VK_ERR(TINYNV_ERR_INVALID, "invalid VM");
  if (vm->chan_slots)
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan VM still holds %d open channel(s); it cannot be closed under them",
                  __builtin_popcountll(vm->chan_slots));
  tinynv_gpu_t *g = vm->gpu;
  tinynv_mm_t *mm = &g->mm;

  /* A channel GSP-RM would not free may still be scheduled on this VM and reach anything through it: its page tables,
   * the semaphore and fence pages, the BOs it maps. None of it can be released or reused, so the VM is given up: all
   * of it is counted as leaked, its GSP-RM objects are left alone, its BOs keep their mapping counts (so they can never
   * be freed), and only the host struct goes. TINYNV_ERR_DRIVER tells the owner of the semaphore page to keep it. */
  if (vm->leaked_chan_slots) {
    mm->leaked_bytes += VK_PAGE * (1u + vm->pt_budget.tables) + (vm->sem_cpu ? TINYNV_VK_SEM_PAGE_BYTES : 0) +
                        (vm->fence_dma.va ? vm->fence_dma.size : 0);
    mm->leaked_n++;
    tinynv_fail("Vulkan VM is held by %d channel(s) GSP-RM would not free, so its page tables, semaphore page and fence "
                "page are LEAKED (%llu bytes leaked in %llu mappings so far)",
                __builtin_popcountll(vm->leaked_chan_slots), (unsigned long long)mm->leaked_bytes,
                (unsigned long long)mm->leaked_n);
    vk_vm_free_binds(vm, 0);
    free(vm);
    return TINYNV_ERR_DRIVER;
  }

  /* Everything this VM maps - client BOs and host pages, the semaphore and fence pages, the global context buffers -
   * leaves the tree in one pass, and only once the MMU has confirmed that may anything behind it be released. If it
   * does not confirm, the GPU may still reach all of it: the semaphore and fence pages and the tables are leaked (a
   * caller-owned semaphore page included: the caller learns it from TINYNV_ERR_DRIVER), the BOs keep their mapping
   * counts (so they can never be freed), and the device is wedged, as tinynv_vmap_free does. */
  int torn_down = 1;
  if (vm->root_page_table != TINYNV_BAD_ADDR && tinynv_mm_unmap_all(mm, vm->root_page_table, &vm->pt_budget)) {
    torn_down = 0;
    mm->wedged = 1;
    /* the tables under the root were counted by the unmap itself; the root and both pages are added here */
    mm->leaked_bytes += VK_PAGE + (vm->sem_cpu ? TINYNV_VK_SEM_PAGE_BYTES : 0) + (vm->fence_dma.va ? vm->fence_dma.size : 0);
    mm->leaked_n++;
    tinynv_fail("the Vulkan VM's mappings could not be torn down, so its page tables, semaphore page and fence page are "
                "LEAKED and every allocation after this is refused (%llu bytes leaked in %llu mappings so far)",
                (unsigned long long)mm->leaked_bytes, (unsigned long long)mm->leaked_n);
  }
  /* Freeing the client frees every RM object under it. */
  if (vm->rm_root) (void)tinynv_gsp_rm_free_as(g, vm->rm_client, 0, vm->rm_root);
  if (torn_down) {
    if (vm->sem_dma.va) g->dev.pci->dma_free(g->dev.pci, &vm->sem_dma);
    if (vm->fence_dma.va) g->dev.pci->dma_free(g->dev.pci, &vm->fence_dma);
    if (vm->root_page_table != TINYNV_BAD_ADDR) tinynv_mm_vm_root_free(mm, vm->root_page_table);
  }
  vk_vm_free_binds(vm, torn_down);
  free(vm);
  return torn_down ? TINYNV_OK : TINYNV_ERR_DRIVER;
}

/* --- VRAM BO allocation & VM mapping ------------------------------------------------------------ */

static const uint64_t VK_PALLOC_CHUNKS[] = {64ull << 20, 16ull << 20, 2ull << 20, 64ull << 10,
                                            4ull << 10};

static void vk_bo_release(tinynv_vk_bo_t *bo) {
  for (int i = 0; i < bo->nranges; i++) tinynv_mm_pfree(&bo->gpu->mm, bo->ranges[i].paddr);
  free(bo->ranges);
  free(bo);
}

int tinynv_vk_bo_alloc(tinynv_gpu_t *g, uint64_t size, uint64_t align, tinynv_vk_bo_t **out) {
  if (!g || !size || !out) return VK_ERR(TINYNV_ERR_INVALID, "invalid Vulkan VRAM BO alloc arguments");
  if (align && (align & (align - 1)) != 0)
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan BO align %#llx must be a power of two", (unsigned long long)align);
  uint64_t eff_align = align > VK_PAGE ? align : VK_PAGE;
  if (size > UINT64_MAX - (eff_align - 1))
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan BO size %#llx overflows alignment %#llx", (unsigned long long)size,
                  (unsigned long long)eff_align);
  uint64_t sz = vk_round_up(size, eff_align);
  tinynv_vk_bo_t *bo = calloc(1, sizeof(*bo));
  if (!bo) return VK_ERR(TINYNV_ERR_OOM, "out of memory for tinynv_vk_bo_t");
  bo->gpu = g;
  bo->size = sz;
  bo->refs = 1;

  size_t cap = 16;
  bo->ranges = calloc(cap, sizeof(*bo->ranges));
  if (!bo->ranges) {
    free(bo);
    return VK_ERR(TINYNV_ERR_OOM, "out of memory for Vulkan BO ranges");
  }

  uint64_t left = sz;
  size_t which = 0;
  const size_t nchunks = sizeof(VK_PALLOC_CHUNKS) / sizeof(VK_PALLOC_CHUNKS[0]);
  while (left) {
    while (which < nchunks && VK_PALLOC_CHUNKS[which] > left) which++;
    if (which == nchunks) {
      vk_bo_release(bo);
      return VK_ERR(TINYNV_ERR_OOM, "out of video memory for %llu-byte Vulkan BO (%llu short)",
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
        vk_bo_release(bo);
        return VK_ERR(TINYNV_ERR_OOM, "out of memory growing Vulkan BO ranges");
      }
      bo->ranges = bigger;
      cap *= 2;
    }
    bo->ranges[bo->nranges++] = (tinynv_paddr_range_t){.paddr = paddr, .size = chunk};
    left -= chunk;
  }

  *out = bo;
  return TINYNV_OK;
}

/* The BO's memory is given up for good: counted as leaked, and the device wedged. */
static void vk_bo_count_leak(tinynv_vk_bo_t *bo) {
  tinynv_mm_t *mm = &bo->gpu->mm;
  mm->wedged = 1;
  mm->leaked_bytes += bo->size;
  mm->leaked_n++;
}

int tinynv_vk_bo_ref(tinynv_vk_bo_t *bo) {
  if (!bo || !bo->refs) return VK_ERR(TINYNV_ERR_INVALID, "invalid Vulkan BO");
  if (bo->leaked) return VK_ERR(TINYNV_ERR_DRIVER, "cannot reference a leaked Vulkan BO");
  if (bo->refs == UINT32_MAX) return VK_ERR(TINYNV_ERR_OOM, "Vulkan BO reference count overflow");
  bo->refs++;
  return TINYNV_OK;
}

int tinynv_vk_bo_free(tinynv_vk_bo_t *bo) {
  if (!bo || !bo->refs) return VK_ERR(TINYNV_ERR_INVALID, "invalid Vulkan BO");
  if (bo->refs > 1) {
    bo->refs--;
    return TINYNV_OK;
  }
  if (bo->map_count)
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan BO is still mapped by %u VM range(s); unmap it first",
                  bo->map_count);
  if (bo->leaked) {
    const uint64_t size = bo->size;
    free(bo->ranges);
    free(bo);
    return VK_ERR(TINYNV_ERR_DRIVER, "Vulkan BO of %#llx bytes was LEAKED by a map that could not be undone: its handle "
                  "is gone, its memory is never released", (unsigned long long)size);
  }
  vk_bo_release(bo);
  return TINYNV_OK;
}

void tinynv_vk_bo_forget(tinynv_vk_bo_t *bo) {
  if (!bo || !bo->refs) return;
  if (!bo->leaked) {
    bo->leaked = 1;
    bo->gpu->mm.leaked_bytes += bo->size;
    bo->gpu->mm.leaked_n++;
  }
  if (--bo->refs == 0 && bo->map_count == 0) {
    free(bo->ranges);
    free(bo);
  }
}

void tinynv_vk_bo_leak(tinynv_vk_bo_t *bo) {
  if (!bo) return;
  if (!bo->leaked) {
    bo->leaked = 1;
    vk_bo_count_leak(bo);
  }
  free(bo->ranges);
  free(bo);
}

/* Lazily identity-map mm->pa once into the clear window's private tree, at a fixed address aligned so that nearly the
 * whole managed VRAM range uses 512 MiB huge-page entries. Outside faithful mode this removes the per-BO scratch map,
 * unmap and MMU invalidate round trips from every Vulkan VRAM allocation.
 *
 * The window lives ONLY in win->root_pt, the page tables of the driver's private copy-only clear VM. It is never put
 * in mm->root_page_table - the tree CUDA kernels run in - so no kernel can address it, and it takes no address from
 * mm->va, so nothing in that tree is displaced. */
static int vk_ensure_vram_window(tinynv_mm_t *mm, tinynv_vk_clear_win_t *win) {
  if (win->size) return TINYNV_OK;
  if (win->failed || tinynv_is_faithful() || !mm->pa.size) return TINYNV_ERR_NOT_READY;
  const uint64_t huge512 = 512ull << 20;
  const uint64_t win_va = huge512 + (mm->pa.base & (huge512 - 1ull));
  if (win->root_pt == 0 || win->root_pt == TINYNV_BAD_ADDR || win->root_pt == mm->root_page_table ||
      mm->pa.size > TINYNV_VK_VA_END - win_va) {
    win->failed = 1;
    return TINYNV_ERR_NOT_READY;
  }
  tinynv_paddr_range_t full = {.paddr = mm->pa.base, .size = mm->pa.size};
  if (tinynv_mm_map_range_fresh(mm, win->root_pt, win_va, mm->pa.size, &full, 1u, 0)) {
    win->failed = 1;
    if (tinynv_mm_unmap_range(mm, win->root_pt, win_va, mm->pa.size, NULL) == 0) return TINYNV_ERR_NOT_READY;
    /* Some of it may be mapped and the MMU did not confirm taking it out: the copy engine could still reach VRAM
     * through the half-built tree. Counted whole, since which part is reachable is not known. */
    mm->wedged = 1;
    mm->leaked_bytes += mm->pa.size;
    mm->leaked_n++;
    return VK_ERR(TINYNV_ERR_DRIVER,
                  "the Vulkan clear window %#llx+%#llx could not be mapped or taken back out, so its %#llx bytes are "
                  "LEAKED and every allocation after this is refused (%llu bytes leaked in %llu mappings so far)",
                  (unsigned long long)win_va, (unsigned long long)mm->pa.size, (unsigned long long)mm->pa.size,
                  (unsigned long long)mm->leaked_bytes, (unsigned long long)mm->leaked_n);
  }
  win->va = win_va;
  win->base = mm->pa.base;
  win->size = mm->pa.size;
  return TINYNV_OK;
}

int tinynv_vk_clear_win_map(tinynv_mm_t *mm, tinynv_vk_clear_win_t *win) {
  if (!mm || !win) return VK_ERR(TINYNV_ERR_INVALID, "invalid Vulkan clear window");
  return vk_ensure_vram_window(mm, win);
}

int tinynv_vk_clear_win_unmap(tinynv_mm_t *mm, tinynv_vk_clear_win_t *win) {
  if (!mm || !win) return VK_ERR(TINYNV_ERR_INVALID, "invalid Vulkan clear window");
  if (!win->size) return TINYNV_OK;
  if (tinynv_mm_unmap_range(mm, win->root_pt, win->va, win->size, NULL)) {
    mm->wedged = 1;
    mm->leaked_bytes += win->size;
    mm->leaked_n++;
    return VK_ERR(TINYNV_ERR_DRIVER,
                  "the Vulkan clear window %#llx+%#llx could not be taken down, so its %#llx bytes are LEAKED and every "
                  "allocation after this is refused (%llu bytes leaked in %llu mappings so far)",
                  (unsigned long long)win->va, (unsigned long long)win->size, (unsigned long long)win->size,
                  (unsigned long long)mm->leaked_bytes, (unsigned long long)mm->leaked_n);
  }
  win->size = 0;
  return TINYNV_OK;
}

static int vk_bo_clear_via_window(tinynv_vk_bo_t *bo, const tinynv_vk_clear_t *clear, int *leak, int *used) {
  const tinynv_vk_clear_win_t *win = clear->win;
  const uint64_t win_end = win->base + win->size;
  *used = 0;
  for (int i = 0; i < bo->nranges; i++) {
    if (bo->ranges[i].paddr < win->base || bo->ranges[i].size > win_end - bo->ranges[i].paddr) return TINYNV_OK;
  }
  *used = 1;
  uint64_t stack_vas[64], stack_sizes[64];
  uint64_t *vas = stack_vas, *sizes = stack_sizes;
  if (bo->nranges > 64) {
    vas = calloc((size_t)bo->nranges, sizeof(*vas));
    sizes = calloc((size_t)bo->nranges, sizeof(*sizes));
    if (!vas || !sizes) {
      free(vas);
      free(sizes);
      return TINYNV_ERR_OOM;
    }
  }
  for (int i = 0; i < bo->nranges; i++) {
    vas[i] = win->va + (bo->ranges[i].paddr - win->base);
    sizes[i] = bo->ranges[i].size;
  }
  int zrc = 0;
  if (clear->zero_ranges) {
    zrc = clear->zero_ranges(clear->arg, vas, sizes, (uint32_t)bo->nranges);
  } else {
    for (int i = 0; i < bo->nranges; i++) {
      if ((zrc = clear->zero(clear->arg, vas[i], sizes[i])) != 0) break;
    }
  }
  if (vas != stack_vas) {
    free(vas);
    free(sizes);
  }
  if (zrc) {
    if (clear->idle(clear->arg)) {
      *leak = 1;
      return VK_ERR(TINYNV_ERR_DRIVER,
                    "clearing a new %#llx byte Vulkan BO via identity window failed and the copy engine did not go "
                    "idle, so the BO is LEAKED",
                    (unsigned long long)bo->size);
    }
    return TINYNV_ERR_DRIVER;
  }
  return TINYNV_OK;
}

/* Clear a newly allocated BO. Outside faithful mode, with a clear window, clears directly through the persistent
 * identity VRAM window with zero page-table RPCs; in faithful mode (or if the window is unavailable), maps at a
 * temporary scratch VA, clears, and unmaps again. *leak is set when the BO may still be reached - the clear failed and
 * the copy engine was not confirmed idle, or the scratch unmap was not confirmed - in which case the BO is never
 * reused. A window that fails to map and cannot be taken back out is fatal: the allocation is refused rather than
 * carried on over a tree the MMU may still read. The BO itself is not leaked then - nothing but that tree's own
 * clear channel could reach it, and a window that failed is never used. */
static int vk_bo_clear(tinynv_vk_bo_t *bo, const tinynv_vk_clear_t *clear, int *leak) {
  tinynv_mm_t *mm = &bo->gpu->mm;
  *leak = 0;
  if (clear->win) {
    const int src = vk_ensure_vram_window(mm, clear->win);
    if (src == TINYNV_ERR_DRIVER) return src;
    if (src == TINYNV_OK) {
      int used = 0;
      int wrc = vk_bo_clear_via_window(bo, clear, leak, &used);
      if (used) return wrc;
    }
  }
  uint64_t va = tinynv_mm_alloc_va(mm, bo->size, 2ull << 20);
  if (va == TINYNV_BAD_ADDR) return TINYNV_ERR_OOM;
  int rc = tinynv_mm_map_range_fresh(mm, mm->root_page_table, va, bo->size, bo->ranges, bo->nranges, 0)
               ? TINYNV_ERR_OOM
               : TINYNV_OK;
  /* A clear that failed part way may have left copies queued or running into the BO through va. Until the copy engine
   * says it is idle neither may be given back - the rule tinynv_free and tinynv_unmap_host_dma keep. */
  if (!rc && clear->zero(clear->arg, va, bo->size)) {
    rc = TINYNV_ERR_DRIVER;
    if (clear->idle(clear->arg)) {
      *leak = 1;
      return VK_ERR(TINYNV_ERR_DRIVER,
                    "clearing a new %#llx byte Vulkan BO failed and the copy engine did not go idle, so the BO and its "
                    "scratch address %#llx are LEAKED",
                    (unsigned long long)bo->size, (unsigned long long)va);
    }
  }
  if (tinynv_mm_unmap_range(mm, mm->root_page_table, va, bo->size, NULL)) {
    *leak = 1;
    return TINYNV_ERR_DRIVER;
  }
  tinynv_va_ledger_free(va, bo->size);
  tinynv_tlsf_release(mm->va, va);
  return rc;
}

int tinynv_vk_bo_alloc_cleared(tinynv_gpu_t *g, uint64_t size, uint64_t align, const tinynv_vk_clear_t *clear,
                               tinynv_vk_bo_t **out) {
  tinynv_vk_bo_t *bo = NULL;
  int rc = tinynv_vk_bo_alloc(g, size, align, &bo);
  if (rc) return rc;
  int leak = 0;
  if ((rc = vk_bo_clear(bo, clear, &leak))) {
    if (leak) tinynv_vk_bo_leak(bo);
    else (void)tinynv_vk_bo_free(bo);
    return rc;
  }
  *out = bo;
  return TINYNV_OK;
}

static int vk_validate_client_va(uint64_t va, uint64_t size) {
  if (!size || (va & (VK_PAGE - 1)) || (size & (VK_PAGE - 1)))
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan VA %#llx+%#llx must be non-zero and 4 KiB aligned",
                  (unsigned long long)va, (unsigned long long)size);
  if (va < TINYNV_VK_VA_START || va > TINYNV_VK_VA_END || size > TINYNV_VK_VA_END - va)
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan VA %#llx+%#llx outside client range [%#llx, %#llx)",
                  (unsigned long long)va, (unsigned long long)size, (unsigned long long)TINYNV_VK_VA_START,
                  (unsigned long long)TINYNV_VK_VA_END);
  return TINYNV_OK;
}

/* --- The record of which BO backs which client range: an AVL tree by va (ranges never overlap), so a change costs
 * O(log n) in the ranges the VM holds plus the ranges it touches. --- */

static int vk_bind_height(const tinynv_vk_bind_t *n) {
  return n ? n->height : 0;
}

static void vk_bind_fix(tinynv_vk_bind_t *n) {
  const int hl = vk_bind_height(n->kid[0]), hr = vk_bind_height(n->kid[1]);
  n->height = 1 + (hl > hr ? hl : hr);
}

/* dir 0 rotates left (the right child comes up), 1 rotates right. */
static tinynv_vk_bind_t *vk_bind_rotate(tinynv_vk_bind_t *n, int dir) {
  tinynv_vk_bind_t *k = n->kid[!dir];
  n->kid[!dir] = k->kid[dir];
  k->kid[dir] = n;
  vk_bind_fix(n);
  vk_bind_fix(k);
  return k;
}

static tinynv_vk_bind_t *vk_bind_balance(tinynv_vk_bind_t *n) {
  vk_bind_fix(n);
  const int bf = vk_bind_height(n->kid[0]) - vk_bind_height(n->kid[1]);
  if (bf > 1) {
    if (vk_bind_height(n->kid[0]->kid[0]) < vk_bind_height(n->kid[0]->kid[1])) n->kid[0] = vk_bind_rotate(n->kid[0], 0);
    return vk_bind_rotate(n, 1);
  }
  if (bf < -1) {
    if (vk_bind_height(n->kid[1]->kid[1]) < vk_bind_height(n->kid[1]->kid[0])) n->kid[1] = vk_bind_rotate(n->kid[1], 1);
    return vk_bind_rotate(n, 0);
  }
  return n;
}

static tinynv_vk_bind_t *vk_bind_insert(tinynv_vk_bind_t *root, tinynv_vk_bind_t *n) {
  if (!root) {
    n->kid[0] = n->kid[1] = NULL;
    n->height = 1;
    return n;
  }
  const int d = root->va < n->va;
  root->kid[d] = vk_bind_insert(root->kid[d], n);
  return vk_bind_balance(root);
}

static tinynv_vk_bind_t *vk_bind_pop_min(tinynv_vk_bind_t *root, tinynv_vk_bind_t **min) {
  if (!root->kid[0]) {
    *min = root;
    return root->kid[1];
  }
  root->kid[0] = vk_bind_pop_min(root->kid[0], min);
  return vk_bind_balance(root);
}

/* Unlink n, which is in the tree under root. */
static tinynv_vk_bind_t *vk_bind_unlink(tinynv_vk_bind_t *root, tinynv_vk_bind_t *n) {
  if (root == n) {
    if (!n->kid[0] || !n->kid[1]) return n->kid[0] ? n->kid[0] : n->kid[1];
    tinynv_vk_bind_t *m;
    tinynv_vk_bind_t *right = vk_bind_pop_min(n->kid[1], &m);
    m->kid[0] = n->kid[0];
    m->kid[1] = right;
    return vk_bind_balance(m);
  }
  const int d = root->va < n->va;
  root->kid[d] = vk_bind_unlink(root->kid[d], n);
  return vk_bind_balance(root);
}

/* The first binding (by va) overlapping [va, end): the last one starting below va if it reaches past it, else the first
 * one starting at or above va if it starts below end. */
static tinynv_vk_bind_t *vk_bind_first(tinynv_vk_bind_t *n, uint64_t va, uint64_t end) {
  tinynv_vk_bind_t *pred = NULL, *succ = NULL;
  while (n) {
    if (n->va < va) {
      pred = n;
      n = n->kid[1];
    } else {
      succ = n;
      n = n->kid[0];
    }
  }
  if (pred && pred->va + pred->size > va) return pred;
  return succ && succ->va < end ? succ : NULL;
}

static void vk_bo_unmap_drop(tinynv_vk_bo_t *bo) {
  if (--bo->map_count == 0 && bo->refs == 0) {
    free(bo->ranges);
    free(bo);
  }
}

/* Free a whole tree; when release is 0 the VM's page tables could not be torn down, so each mapped BO is permanently
 * marked leaked (its physical pages are never returned) before dropping this dead VM's binding count. */
static void vk_binds_free(tinynv_vk_bind_t *n, int release) {
  while (n) {
    tinynv_vk_bind_t *right = n->kid[1];
    vk_binds_free(n->kid[0], release);
    if (!release && !n->bo->leaked) {
      n->bo->leaked = 1;
      n->bo->gpu->mm.leaked_bytes += n->bo->size;
      n->bo->gpu->mm.leaked_n++;
    }
    vk_bo_unmap_drop(n->bo);
    free(n);
    n = right;
  }
}

static void vk_vm_free_binds(tinynv_vk_vm_t *vm, int release) {
  vk_binds_free(vm->binds, release);
  while (vm->spare) {
    tinynv_vk_bind_t *n = vm->spare;
    vm->spare = n->kid[0];
    free(n);
  }
}

/* Room for `extra` more bindings, taken before a page table is touched so recording the result cannot fail. */
static int vk_binds_reserve(tinynv_vk_vm_t *vm, uint32_t extra) {
  while (vm->nspare < extra) {
    tinynv_vk_bind_t *n = malloc(sizeof(*n));
    if (!n) return VK_ERR(TINYNV_ERR_OOM, "out of memory recording Vulkan VM bindings");
    n->kid[0] = vm->spare;
    vm->spare = n;
    vm->nspare++;
  }
  return TINYNV_OK;
}

/* Record that [va, va+size), free in the record, maps bo, in a node reserved beforehand. */
static void vk_binds_add(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size, tinynv_vk_bo_t *bo) {
  tinynv_vk_bind_t *n = vm->spare;
  vm->spare = n->kid[0];
  vm->nspare--;
  n->va = va;
  n->size = size;
  n->bo = bo;
  vm->binds = vk_bind_insert(vm->binds, n);
  vm->nbinds++;
  bo->map_count++;
}

/* Forget [va, va+size) in the record of which BO backs what, keeping each BO's mapping count right: a binding wholly
 * inside goes, one across an edge is trimmed, and one the range falls inside is split in two. Bindings never overlap,
 * so at most one split happens, and its node was reserved beforehand. */
static void vk_binds_remove(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size) {
  const uint64_t end = va + size;
  tinynv_vk_bind_t *b;
  while ((b = vk_bind_first(vm->binds, va, end)) != NULL) {
    const uint64_t b_end = b->va + b->size;
    vm->binds = vk_bind_unlink(vm->binds, b);
    if (b->va >= va && b_end <= end) {
      vk_bo_unmap_drop(b->bo);
      vm->nbinds--;
      free(b);
      continue;
    }
    if (b->va < va && b_end > end) {
      vk_binds_add(vm, end, b_end - end, b->bo); /* the tail; b keeps the head */
      b->size = va - b->va;
    } else if (b->va < va) {
      b->size = va - b->va;
    } else {
      b->size = b_end - end;
      b->va = end;
    }
    vm->binds = vk_bind_insert(vm->binds, b);
  }
}

/* A change to a client range that failed part way may already have replaced some of it, so what backs the range is no
 * longer known. Take all of it out; once the MMU confirms that, nothing that was mapped there is reachable through it.
 * If it cannot be confirmed either, the record stays as it was, which keeps those BOs from being freed - and `bo`, the
 * one the failed change was writing in and which the record does not name, is leaked for the same reason: its pages
 * may be in the tree, and the walker may hold them. No unmap can release it, so it is counted as leaked now, and once
 * no range maps it tinynv_vk_bo_free takes the handle without releasing the memory. */
static int vk_change_failed(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size, int rc, tinynv_vk_bo_t *bo) {
  if (rc == TINYNV_ERR_INVALID) return rc;
  if (!tinynv_mm_unmap_range(&vm->gpu->mm, vm->root_page_table, va, size, &vm->pt_budget)) {
    vk_binds_remove(vm, va, size);
  } else if (bo && !bo->leaked) {
    bo->leaked = 1;
    vk_bo_count_leak(bo);
    tinynv_fail("a failed map of Vulkan BO into %#llx+%#llx could not be undone, so its %#llx bytes are LEAKED (%llu "
                "bytes leaked in %llu mappings so far)",
                (unsigned long long)va, (unsigned long long)size, (unsigned long long)bo->size,
                (unsigned long long)vm->gpu->mm.leaked_bytes, (unsigned long long)vm->gpu->mm.leaked_n);
  }
  return rc;
}

int tinynv_vk_vm_map_bo_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size, tinynv_vk_bo_t *bo,
                                 uint64_t bo_offset, uint8_t pte_kind) {
  if (!vm || !bo) return VK_ERR(TINYNV_ERR_INVALID, "invalid arguments to map BO");
  int rc;
  if ((rc = vk_validate_client_va(va, size)) || (rc = vk_validate_kind(vm, pte_kind))) return rc;
  if (bo->gpu != vm->gpu) return VK_ERR(TINYNV_ERR_INVALID, "Vulkan BO belongs to another device");
  if ((bo_offset & (VK_PAGE - 1)) || bo_offset > bo->size || size > bo->size - bo_offset)
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan BO slice %#llx+%#llx out of bounds (%#llx)",
                  (unsigned long long)bo_offset, (unsigned long long)size, (unsigned long long)bo->size);
  if ((rc = vk_binds_reserve(vm, 2))) return rc;

  tinynv_paddr_range_t *slice = calloc((size_t)bo->nranges + 1, sizeof(*slice));
  if (!slice) return VK_ERR(TINYNV_ERR_OOM, "out of memory for BO slice ranges");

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

  rc = vk_mm_status(tinynv_mm_map_range_ext(&vm->gpu->mm, vm->root_page_table, va, size, slice, nslice, 0,
                                            pte_kind, 1, &vm->pt_budget));
  free(slice);
  if (rc) return vk_change_failed(vm, va, size, rc, bo);
  vk_binds_remove(vm, va, size);
  vk_binds_add(vm, va, size, bo);
  return TINYNV_OK;
}

int tinynv_vk_vm_map_sysmem_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size,
                                     const uint64_t *iova_pages_4k, size_t npages, uint8_t pte_kind,
                                     int uncached) {
  if (!vm || !iova_pages_4k) return VK_ERR(TINYNV_ERR_INVALID, "invalid arguments to map sysmem");
  int rc;
  if ((rc = vk_validate_client_va(va, size)) || (rc = vk_validate_kind(vm, pte_kind))) return rc;
  if (npages > UINT64_MAX / VK_PAGE || (uint64_t)npages * VK_PAGE != size)
    return VK_ERR(TINYNV_ERR_INVALID, "sysmem page count %zu does not match size %#llx", npages,
                  (unsigned long long)size);
  for (size_t i = 0; i < npages; i++)
    if (iova_pages_4k[i] & (VK_PAGE - 1))
      return VK_ERR(TINYNV_ERR_INVALID, "sysmem page %zu address %#llx is not 4 KiB aligned", i,
                    (unsigned long long)iova_pages_4k[i]);
  if ((rc = vk_binds_reserve(vm, 1))) return rc;
  tinynv_paddr_range_t *ranges = calloc(npages, sizeof(*ranges));
  if (!ranges) return VK_ERR(TINYNV_ERR_OOM, "out of memory for sysmem page ranges");
  /* Coalesce contiguous 4 KiB IOVA runs so 2 MiB-aligned extents map as 2 MiB huge pages. */
  size_t nranges = 0;
  for (size_t i = 0; i < npages; i++) {
    if (nranges > 0 && ranges[nranges - 1].size <= UINT64_MAX - ranges[nranges - 1].paddr &&
        ranges[nranges - 1].paddr + ranges[nranges - 1].size == iova_pages_4k[i]) {
      ranges[nranges - 1].size += VK_PAGE;
    } else {
      ranges[nranges++] = (tinynv_paddr_range_t){.paddr = iova_pages_4k[i], .size = VK_PAGE};
    }
  }

  const uint32_t pte_flags =
      TINYNV_PTE_SYSMEM | ((!uncached && vk_gart_l2_cached(vm)) ? 0u : TINYNV_PTE_UNCACHED);
  rc = vk_mm_status(tinynv_mm_map_range_ext(&vm->gpu->mm, vm->root_page_table, va, size, ranges, (int)nranges,
                                            pte_flags, pte_kind, 1, &vm->pt_budget));
  free(ranges);
  if (rc) return vk_change_failed(vm, va, size, rc, NULL);
  vk_binds_remove(vm, va, size);
  return TINYNV_OK;
}

int tinynv_vk_vm_map_sparse_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size) {
  if (!vm) return VK_ERR(TINYNV_ERR_INVALID, "invalid VM for sparse map");
  int rc;
  if ((rc = vk_validate_client_va(va, size)) || (rc = vk_binds_reserve(vm, 1))) return rc;
  /* No separate cap on the request's size: sparse is written at the highest level each aligned piece allows, so even
   * the whole client range costs a handful of tables, and the VM's table budget bounds the rest. */
  rc = vk_mm_status(tinynv_mm_map_sparse(&vm->gpu->mm, vm->root_page_table, va, size, &vm->pt_budget));
  if (rc) return vk_change_failed(vm, va, size, rc, NULL);
  vk_binds_remove(vm, va, size);
  return TINYNV_OK;
}

int tinynv_vk_vm_unmap_internal(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size) {
  if (!vm) return VK_ERR(TINYNV_ERR_INVALID, "invalid VM for unmap");
  int rc;
  if ((rc = vk_validate_client_va(va, size)) || (rc = vk_binds_reserve(vm, 1))) return rc;
  /* On failure the record is left alone: whatever was mapped there may still be, so its BOs stay unfreeable. */
  rc = vk_mm_status(tinynv_mm_unmap_range(&vm->gpu->mm, vm->root_page_table, va, size, &vm->pt_budget));
  if (rc) return rc;
  vk_binds_remove(vm, va, size);
  return TINYNV_OK;
}

/* --- Multi-engine Vulkan GPFIFO channels -------------------------------------------------------- */

/* Take a range the driver mapped into a VM back out, and say whether what backs it may now be released. When the MMU
 * does not confirm the invalidate the GPU may still reach that memory, so it is leaked - counted in leaked_bytes - and
 * the device marked wedged: the same call tinynv_vmap_free makes, for the same reason. */
static int vk_unmap_or_leak(tinynv_vk_vm_t *vm, uint64_t va, uint64_t size, uint64_t backing) {
  tinynv_mm_t *mm = &vm->gpu->mm;
  if (!tinynv_mm_unmap_range(mm, vm->root_page_table, va, size, &vm->pt_budget)) return 1;
  mm->wedged = 1;
  mm->leaked_bytes += backing;
  mm->leaked_n++;
  tinynv_fail("Vulkan mapping %#llx+%#llx could not be torn down, so its %#llx bytes are LEAKED and every allocation "
              "after this is refused (%llu bytes leaked in %llu mappings so far)",
              (unsigned long long)va, (unsigned long long)size, (unsigned long long)backing,
              (unsigned long long)mm->leaked_bytes, (unsigned long long)mm->leaked_n);
  return 0;
}

static int vk_alloc_class(tinynv_vk_chan_t *ch, uint32_t cls, void *params, size_t len, uint32_t *out,
                          const char *what) {
  return vk_rm_alloc(ch->vm->gpu, ch->vm->rm_client, ch->rm_channel, cls, params, len, out, what);
}

int tinynv_vk_chan_create(tinynv_vk_vm_t *vm, uint32_t engine_mask, tinynv_vk_chan_t **out) {
  if (!vm || !out) return VK_ERR(TINYNV_ERR_INVALID, "invalid arguments to tinynv_vk_chan_create");
  int rc = tinynv_vk_validate_engines(engine_mask);
  if (rc) return rc;

  uint64_t free_slots = ~(vm->chan_slots | vm->leaked_chan_slots);
  if (!free_slots) return VK_ERR(TINYNV_ERR_OOM, "Vulkan VM channel limit reached (%u)", TINYNV_VK_MAX_CHANS);
  uint32_t slot = (uint32_t)__builtin_ctzll(free_slots);

  tinynv_vk_chan_t *ch = calloc(1, sizeof(*ch));
  if (!ch) return VK_ERR(TINYNV_ERR_OOM, "out of memory for tinynv_vk_chan_t");
  ch->vm = vm;
  ch->slot = slot;
  ch->engines = engine_mask;
  ch->entries = TINYNV_VK_RING_ENTRIES;
  ch->notifier_paddr = TINYNV_BAD_ADDR;
  ch->ramfc_paddr = TINYNV_BAD_ADDR;
  ch->mthdbuf_paddr = TINYNV_BAD_ADDR;
  ch->fifo_paddr = TINYNV_BAD_ADDR;
  ch->grctx_paddr[0] = ch->grctx_paddr[1] = ch->grctx_paddr[2] = TINYNV_BAD_ADDR;
  ch->fence_slot = slot;
  ch->work_done_slot = slot + TINYNV_VK_MAX_CHANS;
  vm->chan_slots |= (1ull << slot);
  tinynv_vk_vm_fence_write(vm, ch->fence_slot, 0);
  tinynv_vk_vm_fence_write(vm, ch->work_done_slot, 0);

  tinynv_gpu_t *g = vm->gpu;
  tinynv_gsp_t *gsp = &g->gsp;
  const uint32_t cl = vm->rm_client;
  const int need_gr0 = (engine_mask & VK_GR0_MASK) != 0;
  const int use_async_ce = (!need_gr0 && gsp->ce_engine != 0);

  ch->engine_type = use_async_ce ? gsp->ce_engine : TINYNV_ENGINE_TYPE_GRAPHICS;
  ch->runlist = use_async_ce ? gsp->ce_runlist : gsp->channel_runlist;

  /* 1. Allocate TSG and CONTEXT_SHARE bound to this VM's VASpace. */
  tinynv_channel_group_alloc_t grp;
  memset(&grp, 0, sizeof(grp));
  grp.engineType = ch->engine_type;
  if ((rc = vk_rm_alloc(g, cl, vm->rm_device, TINYNV_CLASS_CHANNEL_GROUP, &grp, sizeof(grp), &ch->rm_tsg,
                        "TSG")))
    goto fail;

  tinynv_ctxshare_alloc_t share;
  memset(&share, 0, sizeof(share));
  share.hVASpace = vm->rm_vaspace;
  /* SYNC for every channel. Graphics (3D/2D/I2M) requires it, and an async copy engine on a runlist of its own is not
   * a GRCE, so GSP-RM refuses ASYNC there too (see the CE group in gsp.c); compute alone gains nothing from ASYNC
   * here, since each Vulkan channel is the only one in its TSG. */
  share.flags = TINYNV_CTXSHARE_FLAGS_SUBCONTEXT_SYNC;
  if ((rc = vk_rm_alloc(g, cl, ch->rm_tsg, TINYNV_CLASS_CONTEXT_SHARE, &share, sizeof(share), &ch->rm_ctxshare,
                        "context share")))
    goto fail;

  /* 2. Allocate BAR1-visible notifier, ramfc, GPFIFO+USERD, and VRAM mthdbuf. */
  ch->notifier_paddr = tinynv_mm_palloc(&g->mm, VK_PAGE, VK_PAGE, 1, TINYNV_REGION_PTABLE);
  ch->ramfc_paddr = tinynv_mm_palloc(&g->mm, VK_PAGE, VK_PAGE, 1, TINYNV_REGION_PTABLE);
  ch->fifo_paddr = tinynv_mm_palloc(&g->mm, VK_FIFO_BYTES, VK_PAGE, 1, TINYNV_REGION_PTABLE);
  ch->mthdbuf_paddr = tinynv_mm_palloc(&g->mm, VK_MTHDBUF_BYTES, VK_PAGE, 1, TINYNV_REGION_VRAM);
  if (ch->notifier_paddr == TINYNV_BAD_ADDR || ch->ramfc_paddr == TINYNV_BAD_ADDR ||
      ch->fifo_paddr == TINYNV_BAD_ADDR || ch->mthdbuf_paddr == TINYNV_BAD_ADDR) {
    rc = TINYNV_ERR_OOM;
    goto fail;
  }
  if (ch->notifier_paddr > 0xffffffffull || ch->fifo_paddr > 0xffffffffull) {
    rc = VK_ERR(TINYNV_ERR_OOM, "Vulkan channel BAR1 state above 32-bit handle limit (%#llx / %#llx)",
                (unsigned long long)ch->notifier_paddr, (unsigned long long)ch->fifo_paddr);
    goto fail;
  }

  /* Each VA is recorded before it is mapped, so a mapping that fails part way is still torn down by destroy. */
  uint64_t slot_va = TINYNV_VK_CHAN_VA_BASE + (uint64_t)slot * TINYNV_VK_CHAN_VA_STRIDE;
  ch->fifo_va = slot_va;
  tinynv_paddr_range_t fifo_r = {.paddr = ch->fifo_paddr, .size = VK_FIFO_BYTES};
  if ((rc = vk_mm_status(tinynv_mm_map_range_ext(&g->mm, vm->root_page_table, ch->fifo_va, VK_FIFO_BYTES, &fifo_r,
                                                 1, 0, TINYNV_PTE_KIND_PITCH, 1, &vm->pt_budget))))
    goto fail;

  ch->gpput_paddr = ch->fifo_paddr + VK_USERD_OFF + TINYNV_GPFIFO_GPPUT_OFF;
  ch->gpget_paddr = ch->fifo_paddr + VK_USERD_OFF + TINYNV_GPFIFO_GPGET_OFF;

  /* 3. Allocate host-DMA scratch pushbuffer for wait/signal/fence host methods. */
  if (g->dev.pci->dma_alloc(g->dev.pci, TINYNV_VK_SCRATCH_BYTES, &ch->scratch_dma)) {
    rc = TINYNV_ERR_OOM;
    goto fail;
  }
  memset(ch->scratch_dma.va, 0, ch->scratch_dma.size);
  ch->scratch_va = slot_va + 0x10000ull;
  if ((rc = vk_map_dma_at(vm, ch->scratch_va, &ch->scratch_dma))) goto fail;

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
  p.instanceMem = (tinynv_memory_desc_t){.base = ch->ramfc_paddr, .size = VK_PAGE, .addressSpace = 2};
  p.mthdbufMem =
      (tinynv_memory_desc_t){.base = ch->mthdbuf_paddr, .size = VK_MTHDBUF_BYTES, .addressSpace = 2};
  p.errorNotifierMem = (tinynv_memory_desc_t){.base = ch->notifier_paddr, .size = 48, .addressSpace = 2};
  p.internalFlags = (3u << 2); /* ERROR_NOTIFIER_TYPE = MEMORY */
  p.userdMem =
      (tinynv_memory_desc_t){.base = ch->fifo_paddr + VK_USERD_OFF, .size = 0x400, .addressSpace = 2};

  if ((rc = vk_rm_alloc(g, cl, ch->rm_tsg, g->dev.class_gpfifo, &p, sizeof(p), &ch->rm_channel,
                        "GPFIFO channel")))
    goto fail;

  /* 5. Allocate requested engine classes on this channel. */
  if ((engine_mask & TINYNV_VK_ENGINE_3D) &&
      (rc = vk_alloc_class(ch, g->dev.class_3d, NULL, 0, &ch->rm_obj_3d, "3D class")))
    goto fail;
  if ((engine_mask & TINYNV_VK_ENGINE_COMPUTE) &&
      (rc = vk_alloc_class(ch, g->dev.class_compute, NULL, 0, &ch->rm_obj_compute, "compute class")))
    goto fail;
  if ((engine_mask & TINYNV_VK_ENGINE_2D) &&
      (rc = vk_alloc_class(ch, g->dev.class_2d, NULL, 0, &ch->rm_obj_2d, "2D class")))
    goto fail;
  if ((engine_mask & TINYNV_VK_ENGINE_M2MF) &&
      (rc = vk_alloc_class(ch, g->dev.class_i2m, NULL, 0, &ch->rm_obj_i2m, "I2M class")))
    goto fail;
  if (engine_mask & TINYNV_VK_ENGINE_COPY) {
    tinynv_dma_copy_alloc_t ce;
    memset(&ce, 0, sizeof(ce));
    ce.version = TINYNV_DMA_COPY_PARAMS_VERSION_1;
    ce.engineType = use_async_ce ? ch->engine_type : 0;
    if ((rc = vk_alloc_class(ch, g->dev.class_dma_copy, use_async_ce ? &ce : NULL, use_async_ce ? sizeof(ce) : 0,
                             &ch->rm_obj_copy, "copy class")))
      goto fail;
  }

  /* 6. GR0 context: the channel's own main/PM/patch buffers, promoted by physical address so the engine initialises
   * them, then everything - those three and the VM's mappings of the global buffers - by virtual address. */
  if (need_gr0) {
    const uint64_t sizes[3] = {gsp->gr_size, gsp->patch_size, gsp->patch_size};
    uint64_t next_va = slot_va + 0x100000ull; /* +1 MiB inside channel's 64 MiB VA slice */
    const uint64_t slice_end = slot_va + TINYNV_VK_CHAN_VA_STRIDE;
    for (int i = 0; i < 3; i++) {
      uint64_t sz = vk_round_up(sizes[i], VK_PAGE);
      if (sz > slice_end - next_va) {
        rc = VK_ERR(TINYNV_ERR_OOM, "Vulkan channel GR0 context buffer %d (%#llx B) exceeds channel VA slice", i,
                    (unsigned long long)sz);
        goto fail;
      }
      ch->grctx_paddr[i] = tinynv_mm_palloc(&g->mm, sz, VK_PAGE, 1, TINYNV_REGION_VRAM);
      if (ch->grctx_paddr[i] == TINYNV_BAD_ADDR) {
        rc = TINYNV_ERR_OOM;
        goto fail;
      }
      ch->grctx_size[i] = sz;
      ch->grctx_va[i] = next_va;
      tinynv_paddr_range_t gr = {.paddr = ch->grctx_paddr[i], .size = sz};
      if ((rc = vk_mm_status(tinynv_mm_map_range_ext(&g->mm, vm->root_page_table, next_va, sz, &gr, 1, 0,
                                                     TINYNV_PTE_KIND_GENERIC, 1, &vm->pt_budget))))
        goto fail;
      next_va = vk_round_up(next_va + sz, 0x100000ull);
    }
    ch->has_grctx = 1;

    uint16_t ids[3 + TINYNV_VK_GLOBAL_CTX_MAX] = {0, 1, 2};
    uint64_t vas[3 + TINYNV_VK_GLOBAL_CTX_MAX] = {ch->grctx_va[0], ch->grctx_va[1], ch->grctx_va[2]};
    uint64_t pas[3 + TINYNV_VK_GLOBAL_CTX_MAX] = {ch->grctx_paddr[0], ch->grctx_paddr[1], ch->grctx_paddr[2]};
    uint64_t szs[3 + TINYNV_VK_GLOBAL_CTX_MAX] = {sizes[0], sizes[1], sizes[2]};
    if (tinynv_gsp_promote_grctx(g, cl, vm->rm_subdevice, ch->rm_channel, ids, vas, pas, szs, 3, 1)) {
      rc = TINYNV_ERR_DRIVER;
      goto fail;
    }
    int n = 3;
    for (uint32_t i = 0; i < vm->ngctx; i++, n++) {
      ids[n] = vm->gctx_id[i];
      vas[n] = vm->gctx_va[i];
    }
    if (tinynv_gsp_promote_grctx(g, cl, vm->rm_subdevice, ch->rm_channel, ids, vas, pas, szs, n, 0)) {
      rc = TINYNV_ERR_DRIVER;
      goto fail;
    }

    /* Attach a 0x83de debugger object up front so GSP-RM retains MMU fault entries on this channel.
     * Best-effort: failure does not abort channel creation. */
    uint32_t dbg_obj = ch->rm_obj_3d ? ch->rm_obj_3d : ch->rm_obj_compute;
    if (dbg_obj && !tinynv_is_faithful() && g->gsp.stat_q.base) {
      tinynv_debugger_alloc_t dbg;
      memset(&dbg, 0, sizeof(dbg));
      dbg.hAppClient = cl;
      dbg.hClass3dObject = dbg_obj;
      uint32_t dh = 0;
      if (tinynv_gsp_rm_alloc_as(g, cl, vm->rm_device, 0, TINYNV_CLASS_DEBUGGER, &dbg, sizeof(dbg), &dh) == 0 &&
          g->gsp.last_alloc_status == 0) {
        ch->rm_debugger = dh;
      }
    }
  }

  /* 7. Query work submit token and schedule the TSG. */
  tinynv_work_submit_token_t tok;
  memset(&tok, 0, sizeof(tok));
  tok.workSubmitToken = 0xffffffffu;
  if (tinynv_gsp_rm_control_as(g, cl, ch->rm_channel, TINYNV_CTRL_CMD_GET_WORK_SUBMIT_TOKEN, &tok, sizeof(tok))) {
    rc = TINYNV_ERR_DRIVER;
    goto fail;
  }
  if (tok.workSubmitToken == 0xffffffffu) {
    rc = VK_ERR(TINYNV_ERR_DRIVER, "GSP-RM returned no work submit token for Vulkan channel %#x (status %#x)",
                ch->rm_channel, gsp->last_ctrl_status);
    goto fail;
  }
  ch->token = (tok.workSubmitToken & 0xfffu) | (ch->runlist << 16) | (1u << 30);
  ch->rc_seq_start = gsp->rc_event_seq;
  ch->fault_event_start = gsp->fault_event_seq;

  tinynv_gpfifo_schedule_t sched;
  memset(&sched, 0, sizeof(sched));
  sched.bEnable = 1;
  if (tinynv_gsp_rm_control_as(g, cl, ch->rm_tsg, TINYNV_CTRL_CMD_GPFIFO_SCHEDULE, &sched, sizeof(sched))) {
    rc = TINYNV_ERR_DRIVER;
    goto fail;
  }
  if (gsp->last_ctrl_status) {
    rc = VK_ERR(TINYNV_ERR_DRIVER, "GSP-RM GPFIFO_SCHEDULE failed for Vulkan TSG %#x (status %#x)", ch->rm_tsg,
                gsp->last_ctrl_status);
    goto fail;
  }

  vm->chans[slot] = ch;
  *out = ch;
  return TINYNV_OK;

fail:
  (void)tinynv_vk_chan_destroy(ch, 0, NULL, NULL);
  return rc;
}

int tinynv_vk_chan_destroy(tinynv_vk_chan_t *ch, int drain_ms, tinynv_vk_relax_fn relax, void *arg) {
  if (!ch) return VK_ERR(TINYNV_ERR_INVALID, "invalid Vulkan channel");
  if (ch->busy)
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan channel %#x is being waited on by another thread", ch->rm_channel);
  tinynv_vk_vm_t *vm = ch->vm;
  tinynv_gpu_t *g = vm->gpu;
  const uint32_t cl = vm->rm_client;

  /* Let submitted work finish first, through the caller's relax, when asked to. A drain that times out - or none at
   * all - goes on regardless: what follows releases nothing the engine might still reach unless GSP-RM confirms the
   * channel freed. */
  if (drain_ms > 0) (void)tinynv_vk_chan_sync_internal(ch, drain_ms, relax, arg);

  if (ch->rm_debugger) (void)tinynv_gsp_rm_free_as(g, cl, vm->rm_device, ch->rm_debugger);
  (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_channel, ch->rm_obj_copy);
  (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_channel, ch->rm_obj_i2m);
  (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_channel, ch->rm_obj_2d);
  (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_channel, ch->rm_obj_compute);
  (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_channel, ch->rm_obj_3d);
  /* A channel GSP-RM would not free may still be scheduled. Everything it was described with or reaches - ramfc,
   * notifier, method buffer, ring, its context buffers, the scratch buffer its fences come from - is still the
   * engine's to read and write, and so are the VM mappings it reaches them through and the fence slot its number
   * names. None of it is unmapped or released: all of it is counted as leaked, and the VM moves the slot to
   * leaked_chan_slots, so neither the slot nor the VM - its semaphore page and page tables - is ever reused under the
   * channel: the VM can only be given up (tinynv_vk_vm_destroy). */
  int channel_gone = !tinynv_gsp_rm_free_as(g, cl, ch->rm_tsg, ch->rm_channel);
  (void)tinynv_gsp_rm_free_as(g, cl, ch->rm_tsg, ch->rm_ctxshare);
  (void)tinynv_gsp_rm_free_as(g, cl, vm->rm_device, ch->rm_tsg);
  if (ch->rm_channel && !channel_gone) {
    uint64_t kept = VK_FIFO_BYTES + VK_MTHDBUF_BYTES + 2u * VK_PAGE + (ch->scratch_dma.va ? ch->scratch_dma.size : 0) +
                    (ch->mirror_dma.va ? ch->mirror_dma.size : 0);
    for (int i = 0; i < 3; i++)
      if (ch->grctx_paddr[i] != TINYNV_BAD_ADDR) kept += ch->grctx_size[i];
    g->mm.leaked_bytes += kept;
    g->mm.leaked_n++;
    tinynv_fail("GSP-RM would not free Vulkan channel %#x, so its %#llx bytes and VM slot %u are LEAKED (%llu bytes "
                "leaked in %llu mappings so far)",
                ch->rm_channel, (unsigned long long)kept, ch->slot, (unsigned long long)g->mm.leaked_bytes,
                (unsigned long long)g->mm.leaked_n);
    vm->chans[ch->slot] = NULL;
    vm->chan_slots &= ~(1ull << ch->slot);
    vm->leaked_chan_slots |= 1ull << ch->slot;
    free(ch);
    return TINYNV_ERR_DRIVER;
  }
  vk_chan_release_faults(ch);

  /* Each VM mapping is torn down before what backs it is released, and what backs it is leaked instead when the MMU
   * does not confirm (vk_unmap_or_leak). */
  for (int i = 0; i < 3; i++) {
    if (ch->grctx_paddr[i] == TINYNV_BAD_ADDR) continue;
    if (ch->grctx_va[i] && !vk_unmap_or_leak(vm, ch->grctx_va[i], ch->grctx_size[i], ch->grctx_size[i])) continue;
    tinynv_mm_pfree(&g->mm, ch->grctx_paddr[i]);
  }
  if (ch->mirror_dma.va &&
      (!ch->mirror_va || vk_unmap_or_leak(vm, ch->mirror_va, (uint64_t)ch->mirror_dma.npages * VK_PAGE,
                                          ch->mirror_dma.size)))
    g->dev.pci->dma_free(g->dev.pci, &ch->mirror_dma);
  if (ch->scratch_dma.va &&
      (!ch->scratch_va || vk_unmap_or_leak(vm, ch->scratch_va, (uint64_t)ch->scratch_dma.npages * VK_PAGE,
                                           ch->scratch_dma.size)))
    g->dev.pci->dma_free(g->dev.pci, &ch->scratch_dma);
  if (ch->fifo_paddr != TINYNV_BAD_ADDR && (!ch->fifo_va || vk_unmap_or_leak(vm, ch->fifo_va, VK_FIFO_BYTES, VK_FIFO_BYTES)))
    tinynv_mm_pfree(&g->mm, ch->fifo_paddr);
  tinynv_mm_pfree(&g->mm, ch->mthdbuf_paddr);
  tinynv_mm_pfree(&g->mm, ch->ramfc_paddr);
  tinynv_mm_pfree(&g->mm, ch->notifier_paddr);

  vm->chans[ch->slot] = NULL;
  vm->chan_slots &= ~(1ull << ch->slot);
  free(ch);
  return TINYNV_OK;
}

/* --- Raw GPFIFO submission & channel sync ------------------------------------------------------- */

static int vk_fence_retired(const tinynv_vk_chan_t *ch, uint64_t target) {
  return tinynv_vk_vm_fence_read(ch->vm, ch->fence_slot) >= target;
}

int tinynv_vk_chan_idle(const tinynv_vk_chan_t *ch) {
  return ch && vk_fence_retired(ch, ch->fence_seq);
}

void tinynv_vk_chan_fence_internal(const tinynv_vk_chan_t *ch, uint64_t *submitted_out,
                                    uint64_t *work_done_out, uint64_t *retired_out) {
  const uint64_t sub = ch ? ch->fence_seq : 0;
  const uint64_t ret = ch ? tinynv_vk_vm_fence_read(ch->vm, ch->fence_slot) : 0;
  uint64_t wd = ch ? tinynv_vk_vm_fence_read(ch->vm, ch->work_done_slot) : 0;
  if (ret > wd) wd = ret;
  if (submitted_out) *submitted_out = sub;
  if (work_done_out) *work_done_out = wd;
  if (retired_out) *retired_out = ret;
}

int tinynv_vk_chan_wait_fence(tinynv_vk_chan_t *ch, uint64_t target, int timeout_ms, tinynv_vk_relax_fn relax,
                              void *arg) {
  if (!ch) return VK_ERR(TINYNV_ERR_INVALID, "invalid channel for sync");
  if (!target || vk_fence_retired(ch, target)) return TINYNV_OK;
  double deadline = tinynv_now_s() + (double)(timeout_ms > 0 ? timeout_ms : 2000) / 1000.0;
  int rc = TINYNV_OK;
  ch->busy++; /* relax may drop the caller's lock: keep the channel from being closed under this wait */
  for (unsigned it = 0;; it++) {
    if (vk_fence_retired(ch, target)) break;
    /* The status queue is still drained, so an RC event a fault decode needs is collected here, but the verdict is this
     * channel's own error notifier: GSP-RM's fault state is device-wide, and a fault on another client's channel must
     * not fail a wait on this one. A wedged channel that reports nothing is the timeout's to catch. */
    if ((it & 0xffu) == 0) {
      (void)tinynv_gsp_drain_events(ch->vm->gpu);
      if (vk_chan_faulted(ch, 0)) {
        rc = VK_ERR(TINYNV_ERR_DRIVER, "GSP-RM fault while waiting on Vulkan channel %#x", ch->rm_channel);
        break;
      }
    }
    if (tinynv_now_s() > deadline) {
      uint32_t gpget = nv_rd32(&ch->vm->gpu->dev.vram, ch->gpget_paddr);
      uint32_t gpput = nv_rd32(&ch->vm->gpu->dev.vram, ch->gpput_paddr);
      rc = VK_ERR(TINYNV_ERR_DRIVER, "Vulkan channel %#x sync timed out (fence %llu/%llu, gpget=%u gpput=%u)",
                  ch->rm_channel, (unsigned long long)tinynv_vk_vm_fence_read(ch->vm, ch->fence_slot),
                  (unsigned long long)target, gpget, gpput);
      break;
    }
    if (relax) relax(arg);
    else vk_sleep_us(50);
  }
  ch->busy--;
  return rc;
}

int tinynv_vk_chan_sync_internal(tinynv_vk_chan_t *ch, int timeout_ms, tinynv_vk_relax_fn relax, void *arg) {
  if (!ch) return VK_ERR(TINYNV_ERR_INVALID, "invalid channel for sync");
  return tinynv_vk_chan_wait_fence(ch, ch->fence_seq, timeout_ms, relax, arg);
}

/* Conservative count of ring entries in flight using the cached read pointer (no BAR1 read). */
static uint32_t vk_ring_used_cached(const tinynv_vk_chan_t *ch) {
  uint32_t gpget = ch->gpget_cached % ch->entries;
  uint32_t gpput = (uint32_t)(ch->put % ch->entries);
  return gpput >= gpget ? gpput - gpget : ch->entries - gpget + gpput;
}

/* Reclaim retired submits from the channel's inflight ring (zero BAR1 reads), advancing
 * gpget_cached and freeing scratch/mirror DMA tail space without requiring full channel idle. */
static void vk_chan_reclaim_retired(tinynv_vk_chan_t *ch) {
  if (ch->inflight_count == 0) return;
  const uint64_t retired = tinynv_vk_vm_fence_read(ch->vm, ch->fence_slot);
  uint32_t popped = 0;
  uint32_t last_put_end = ch->gpget_cached;
  while (ch->inflight_count > 0) {
    if (ch->inflight[ch->inflight_head].fence_seq > retired) break;
    last_put_end = ch->inflight[ch->inflight_head].gpfifo_put_end;
    if (ch->inflight[ch->inflight_head].mirror_dw > 0) ch->mirror_inflight_count--;
    ch->inflight_head = (ch->inflight_head + 1u) % TINYNV_VK_RING_ENTRIES;
    ch->inflight_count--;
    popped++;
  }
  if (!popped) return;
  if (ch->inflight_count == 0) {
    ch->gpget_cached = (uint32_t)(ch->put % ch->entries);
    ch->scratch_pos = 0;
    ch->scratch_tail_dw = 0;
    ch->mirror_pos = 0;
    ch->mirror_tail_dw = 0;
    ch->mirror_inflight_count = 0;
    return;
  }
  ch->gpget_cached = last_put_end;
  ch->scratch_tail_dw = ch->inflight[ch->inflight_head].scratch_off;
  if (ch->mirror_inflight_count == 0) {
    ch->mirror_pos = 0;
    ch->mirror_tail_dw = 0;
  } else {
    uint32_t idx = ch->inflight_head;
    for (uint32_t n = 0; n < ch->inflight_count; n++) {
      if (ch->inflight[idx].mirror_dw > 0) {
        ch->mirror_tail_dw = ch->inflight[idx].mirror_off;
        break;
      }
      idx = (idx + 1u) % TINYNV_VK_RING_ENTRIES;
    }
  }
}

/* Contiguous circular allocation inside a dword DMA ring. Never splits one batch across the end;
 * leaves at least 1 dword between pos and tail when non-empty so pos == tail never aliases. */
static int vk_ring_try_alloc_dw(uint32_t pos, uint32_t tail, uint32_t used_count, uint32_t cap,
                                uint32_t need, uint32_t *off_out) {
  if (need == 0) {
    *off_out = pos;
    return 1;
  }
  if (used_count == 0) {
    if (need > cap) return 0;
    *off_out = 0;
    return 1;
  }
  if (pos > tail) {
    if (cap - pos >= need) {
      *off_out = pos;
      return 1;
    }
    if (tail > need) {
      *off_out = 0;
      return 1;
    }
    return 0;
  }
  if (tail - pos > need) {
    *off_out = pos;
    return 1;
  }
  return 0;
}

#define VK_MIRROR_DMA_BYTES (256u * 1024u)
#define VK_MIRROR_COPY_DW   11u
#define VK_MIRROR_TAIL_DW   10u

static int vk_emit_mirror_copies(tinynv_vk_chan_t *ch, uint32_t *words, uint32_t cap_dw,
                                 const tinynv_vk_mirror_copy_t *mirrors, uint32_t nmirrors,
                                 uint32_t *out_dw) {
  tinynv_cmdbuf_t cb = {.words = words, .n = 0, .cap = cap_dw};

  for (uint32_t i = 0; i < nmirrors; i++) {
    const uint64_t src = mirrors[i].src_va;
    const uint64_t dst = mirrors[i].dst_va;
    const uint32_t sz = mirrors[i].size_bytes;
    const uint32_t params[8] = {
        (uint32_t)(src >> 32), (uint32_t)src, (uint32_t)(dst >> 32), (uint32_t)dst, sz, sz, sz, 1u,
    };
    if (tinynv_cmd_method(&cb, 4, 0x0400u, params, 8)) return TINYNV_ERR_DRIVER;
    /* NV90B5_LAUNCH_DMA: PITCH src/dst; PIPELINED for intermediate copies, NON_PIPELINED + FLUSH_ENABLE on last. */
    const uint32_t launch = (i + 1u == nmirrors) ? 0x186u : 0x181u;
    if (tinynv_cmd_method(&cb, 4, 0x0300u, &launch, 1)) return TINYNV_ERR_DRIVER;
  }

  /* Drain the final NV90B5 DMA before issuing NO_WFI engine cache invalidations.
   * Pre-Hopper GPFIFO channels do not implement NVC86F_WFI and use SET_REFERENCE;
   * Hopper+ (0xc86f+) requires an explicit WFI before NO_WFI cache invalidations. */
  const uint32_t zero = 0u;
  /* Mirrored Upload GART only holds user buffer data (UBOs, SSBOs, texel/vertex/index data),
   * never NVK's VRAM-resident shader binaries or TIC/TSC descriptor tables, nor its non-mirrored
   * command-pool QMD allocations: invalidate GLOBAL_DATA | CONSTANT (0x1010) and texture data
   * caches only, preserving I$/SKED/TIC/TSC. */
  const uint32_t sh_inval = 0x1010u; /* GLOBAL_DATA | CONSTANT */
  const uint32_t wfi_mthd =
      ch->vm->gpu->dev.class_gpfifo >= 0xc86fu ? NVC86F_WFI : NVC56F_SET_REFERENCE;
  if (tinynv_cmd_method(&cb, 4, wfi_mthd, &zero, 1)) return TINYNV_ERR_DRIVER;

  if (ch->engines & TINYNV_VK_ENGINE_COMPUTE) {
    if (tinynv_cmd_method(&cb, 1, 0x1698u, &sh_inval, 1)) return TINYNV_ERR_DRIVER; /* NVA0C0_INVALIDATE_SHADER_CACHES_NO_WFI */
    if (tinynv_cmd_method(&cb, 1, 0x1288u, &zero, 1)) return TINYNV_ERR_DRIVER;     /* NVA0C0_INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI */
  }
  if (ch->engines & TINYNV_VK_ENGINE_3D) {
    if (tinynv_cmd_method(&cb, 0, 0x0da4u, &sh_inval, 1)) return TINYNV_ERR_DRIVER; /* NVA097_INVALIDATE_SHADER_CACHES_NO_WFI */
    if (tinynv_cmd_method(&cb, 0, 0x1288u, &zero, 1)) return TINYNV_ERR_DRIVER;     /* NVA097_INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI */
  }
  *out_dw = cb.n;
  return TINYNV_OK;
}

int tinynv_vk_chan_submit_mirrors_internal(tinynv_vk_chan_t *ch, const tinynv_vk_sem_op_t *waits, uint32_t nwaits,
                                           const tinynv_vk_mirror_copy_t *mirrors, uint32_t nmirrors,
                                           const tinynv_vk_push_t *pushes, uint32_t npushes,
                                           const tinynv_vk_sem_op_t *signals, uint32_t nsignals, int nowait,
                                           tinynv_vk_relax_fn relax, void *arg) {
  if (!ch) return VK_ERR(TINYNV_ERR_INVALID, "invalid channel for Vulkan submit");
  if ((nwaits && !waits) || (nmirrors && !mirrors) || (npushes && !pushes) || (nsignals && !signals))
    return VK_ERR(TINYNV_ERR_INVALID, "NULL array passed with non-zero count to Vulkan submit");
  if (nmirrors && !(ch->engines & TINYNV_VK_ENGINE_COPY))
    return VK_ERR(TINYNV_ERR_INVALID, "mirror copies requested on channel without copy engine");

  int rc;
  for (uint32_t i = 0; i < nwaits; i++)
    if ((rc = tinynv_vk_vm_sem_check(ch->vm, waits[i].sem_slot))) return rc;
  for (uint32_t i = 0; i < nsignals; i++)
    if ((rc = tinynv_vk_vm_sem_check(ch->vm, signals[i].sem_slot))) return rc;
  for (uint32_t i = 0; i < nmirrors; i++) {
    if (!mirrors[i].size_bytes || mirrors[i].src_va < TINYNV_VK_VA_START || mirrors[i].dst_va < TINYNV_VK_VA_START ||
        mirrors[i].src_va > TINYNV_VK_VA_END || mirrors[i].dst_va > TINYNV_VK_VA_END ||
        mirrors[i].size_bytes > TINYNV_VK_VA_END - mirrors[i].src_va ||
        mirrors[i].size_bytes > TINYNV_VK_VA_END - mirrors[i].dst_va)
      return VK_ERR(TINYNV_ERR_INVALID, "invalid mirror copy %u", i);
  }
  for (uint32_t i = 0; i < npushes; i++) {
    uint64_t va = pushes[i].va;
    uint32_t sz = pushes[i].size_bytes;
    if (!sz || (va & 3u) || (sz & 3u) || (sz / 4u) > 0x1fffffu)
      return VK_ERR(TINYNV_ERR_INVALID, "invalid Vulkan pushbuf %u: va=%#llx size=%u", i, (unsigned long long)va,
                    sz);
    if (va < TINYNV_VK_VA_START || va > TINYNV_VK_VA_END || (uint64_t)sz > TINYNV_VK_VA_END - va)
      return VK_ERR(TINYNV_ERR_INVALID, "Vulkan pushbuf %u (%#llx+%u) outside client VA space", i,
                    (unsigned long long)va, sz);
  }

  const int l2_sync = vk_gart_l2_cached(ch->vm) && (npushes > 0 || nmirrors > 0);
  const int has_preamble = (nwaits > 0) || l2_sync;
  const int has_mirrors = nmirrors > 0;

  if (npushes >= ch->entries)
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan submit push count %u exceeds ring capacity %u", npushes,
                  ch->entries);
  uint32_t need_entries = (has_preamble ? 1u : 0u) + (has_mirrors ? 1u : 0u) + npushes + 1u;
  if (need_entries >= ch->entries)
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan submit needs %u GPFIFO entries (ring holds %u)", need_entries,
                  ch->entries);

  const uint32_t mirror_cap_dw = VK_MIRROR_DMA_BYTES / 4u;
  uint32_t mirror_dw = 0;
  if (has_mirrors) {
    if (nmirrors > (mirror_cap_dw - VK_MIRROR_TAIL_DW) / VK_MIRROR_COPY_DW)
      return VK_ERR(TINYNV_ERR_INVALID, "Vulkan submit mirror copy count %u exceeds mirror DMA buffer", nmirrors);
    mirror_dw = nmirrors * VK_MIRROR_COPY_DW + VK_MIRROR_TAIL_DW;
  }

  /* Wait + signal scratch dwords are reserved together so a single submit never wraps mid-way. */
  const int ce_flush = (ch->engines == TINYNV_VK_ENGINE_COPY) && (npushes > 0 || nmirrors > 0);
  const int emit_work_done = (nsignals > 0);
  const uint32_t cap_dw = TINYNV_VK_SCRATCH_BYTES / 4u;
  const uint32_t pre_extra = l2_sync ? VK_L2_INVAL_DW : 0u;
  const uint32_t post_extra = (ce_flush ? VK_CE_FLUSH_DW : 0u) + (l2_sync ? VK_L2_FLUSH_DW : 0u) +
                              (emit_work_done ? VK_WORK_DONE_DW : 0u);
  if (nwaits > (cap_dw - pre_extra) / VK_WAIT_DW || nsignals >= (cap_dw - post_extra) / VK_SIGNAL_DW)
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan submit semaphore ops (%u waits, %u signals) exceed scratch buffer",
                  nwaits, nsignals);
  uint32_t wait_dw = nwaits * VK_WAIT_DW + pre_extra;
  uint32_t sig_dw = post_extra + (nsignals + 1u) * VK_SIGNAL_DW;
  if (wait_dw > cap_dw - sig_dw)
    return VK_ERR(TINYNV_ERR_INVALID, "Vulkan submit semaphore ops (%u waits, %u signals) exceed scratch buffer",
                  nwaits, nsignals);

  /* A channel already known to have faulted accepts no further work (zero BAR1 reads on the healthy path). */
  if (ch->fault_reported)
    return VK_ERR(TINYNV_ERR_DRIVER, "GSP-RM reported a fault on Vulkan channel %#x", ch->rm_channel);

  tinynv_gpu_t *g = ch->vm->gpu;

  /* Lazily allocate and map the channel's mirror DMA pushbuffer on first mirror sync. */
  if (has_mirrors && !ch->mirror_dma.va) {
    if (g->dev.pci->dma_alloc(g->dev.pci, VK_MIRROR_DMA_BYTES, &ch->mirror_dma))
      return TINYNV_ERR_OOM;
    memset(ch->mirror_dma.va, 0, ch->mirror_dma.size);
    ch->mirror_va = ch->fifo_va + 0x40000ull;
    if ((rc = vk_map_dma_at(ch->vm, ch->mirror_va, &ch->mirror_dma))) {
      /* Tear down partial page-table entries before freeing DMA; if MMU invalidate
       * is not confirmed, leak the DMA backing so GPU-reachable pages are never freed. */
      if (vk_unmap_or_leak(ch->vm, ch->mirror_va, (uint64_t)ch->mirror_dma.npages * VK_PAGE,
                           ch->mirror_dma.size))
        g->dev.pci->dma_free(g->dev.pci, &ch->mirror_dma);
      ch->mirror_va = 0;
      memset(&ch->mirror_dma, 0, sizeof(ch->mirror_dma));
      return rc;
    }
    ch->mirror_pos = 0;
    ch->mirror_tail_dw = 0;
  }

  /* Room in the ring, inflight tracker, scratch buffer, and mirror DMA buffer. */
  const uint32_t scratch_need_dw = wait_dw + sig_dw;
  uint32_t scratch_off = 0;
  uint32_t mirror_off = 0;
  for (;;) {
    vk_chan_reclaim_retired(ch);
    const int ring_ok = ch->inflight_count < TINYNV_VK_RING_ENTRIES &&
                        vk_ring_used_cached(ch) + need_entries < ch->entries;
    const int scratch_ok = vk_ring_try_alloc_dw(ch->scratch_pos, ch->scratch_tail_dw,
                                                ch->inflight_count, cap_dw, scratch_need_dw,
                                                &scratch_off);
    const int mirror_ok = !has_mirrors ||
                          vk_ring_try_alloc_dw(ch->mirror_pos, ch->mirror_tail_dw,
                                               ch->mirror_inflight_count, mirror_cap_dw, mirror_dw,
                                               &mirror_off);
    if (ring_ok && scratch_ok && mirror_ok) break;
    if (!ring_ok && ch->inflight_count < TINYNV_VK_RING_ENTRIES && scratch_ok && mirror_ok) {
      ch->gpget_cached = nv_rd32(&g->dev.vram, ch->gpget_paddr) % ch->entries;
      if (vk_ring_used_cached(ch) + need_entries < ch->entries) break;
    }
    if (vk_chan_faulted(ch, 0))
      return VK_ERR(TINYNV_ERR_DRIVER, "GSP-RM reported a fault on Vulkan channel %#x", ch->rm_channel);
    if (nowait) return TINYNV_ERR_NOT_READY;
    const uint64_t wait_target =
        ch->inflight_count > 0 ? ch->inflight[ch->inflight_head].fence_seq : ch->fence_seq;
    if ((rc = tinynv_vk_chan_wait_fence(ch, wait_target, 2000, relax, arg))) return rc;
  }

  uint32_t *scratch_cpu = ((uint32_t *)ch->scratch_dma.va) + scratch_off;
  uint64_t scratch_va = ch->scratch_va + (uint64_t)scratch_off * 4ull;

  uint64_t entries_buf[TINYNV_VK_RING_ENTRIES];
  uint32_t nent = 0;

  /* 1. Preamble batch: strict 64-bit acquires followed by L2 clean-sysmem invalidate (when cached GART is active). */
  if (has_preamble) {
    tinynv_cmdbuf_t cb = {.words = scratch_cpu, .n = 0, .cap = wait_dw};
    for (uint32_t i = 0; i < nwaits; i++)
      if (tinynv_cmd_wait_strict(&cb, tinynv_vk_vm_sem_va(ch->vm, waits[i].sem_slot), waits[i].value))
        return TINYNV_ERR_DRIVER;
    if (l2_sync && tinynv_cmd_l2_sysmem_invalidate(&cb)) return TINYNV_ERR_DRIVER;
    entries_buf[nent++] = tinynv_ring_entry_flags(scratch_va, cb.n, 0);
  }

  /* 1b. Daemon-emitted GART->VRAM mirror sync DMAs + SM cache invalidations. Set no_prefetch when l2_sync is active
   * so PBDMA waits for L2_SYSMEM_INVALIDATE before NV90B5 reads cached GART pages. */
  uint32_t actual_mirror_dw = 0;
  if (has_mirrors) {
    uint32_t *mcpu = ((uint32_t *)ch->mirror_dma.va) + mirror_off;
    uint64_t mva = ch->mirror_va + (uint64_t)mirror_off * 4ull;
    if ((rc = vk_emit_mirror_copies(ch, mcpu, mirror_dw, mirrors, nmirrors, &actual_mirror_dw))) return rc;
    entries_buf[nent++] = tinynv_ring_entry_flags(mva, actual_mirror_dw, l2_sync ? 1 : 0);
  }

  /* 2. Client pushbuffers directly as GPFIFO entries. Force SYNC_WAIT on pushes[0] when l2_sync is active so
   * PBDMA does not prefetch cached pushbuffer bytes before L2_SYSMEM_INVALIDATE retires. */
  for (uint32_t i = 0; i < npushes; i++) {
    int no_prefetch = ((pushes[i].flags & TINYNV_VK_PUSH_NO_PREFETCH) != 0) || (l2_sync && !has_mirrors && i == 0);
    entries_buf[nent++] = tinynv_ring_entry_flags(pushes[i].va, pushes[i].size_bytes / 4u, no_prefetch);
  }

  /* 3. Postamble batch: optional CE flush, L2 flush, pre-signal work_done fence, user signals, trailing retire fence. */
  uint32_t *scpu = scratch_cpu + wait_dw;
  uint64_t sva = scratch_va + (uint64_t)wait_dw * 4ull;
  tinynv_cmdbuf_t scb = {.words = scpu, .n = 0, .cap = sig_dw};
  if (ce_flush) {
    if (tinynv_cmd_copy_flush(&scb)) return TINYNV_ERR_DRIVER;
    const uint32_t zero = 0u;
    const uint32_t wfi_mthd =
        ch->vm->gpu->dev.class_gpfifo >= 0xc86fu ? NVC86F_WFI : NVC56F_SET_REFERENCE;
    if (tinynv_cmd_method(&scb, 4, wfi_mthd, &zero, 1)) return TINYNV_ERR_DRIVER;
  }
  if (l2_sync && tinynv_cmd_l2_flush_sysmem(&scb)) return TINYNV_ERR_DRIVER;
  uint64_t next_seq = ch->fence_seq + 1ull;
  if (emit_work_done && tinynv_cmd_release_no_intr(&scb, tinynv_vk_vm_fence_va(ch->work_done_slot), next_seq))
    return TINYNV_ERR_DRIVER;
  for (uint32_t i = 0; i < nsignals; i++)
    if (tinynv_cmd_release(&scb, tinynv_vk_vm_sem_va(ch->vm, signals[i].sem_slot), signals[i].value))
      return TINYNV_ERR_DRIVER;
  if (tinynv_cmd_release(&scb, tinynv_vk_vm_fence_va(ch->fence_slot), next_seq)) return TINYNV_ERR_DRIVER;
  entries_buf[nent++] = tinynv_ring_entry_flags(sva, scb.n, 0);
  /* Ensure host-DMA scratch pushbuffer writes land before GPFIFO/doorbell. */
  vk_barrier_oshst();

  uint32_t start_slot = (uint32_t)(ch->put % ch->entries);
  uint32_t first = ch->entries - start_slot;
  if (first > nent) first = nent;
  nv_wr_block(&g->dev.vram, ch->fifo_paddr + (uint64_t)start_slot * 8ull, entries_buf, (size_t)first * 8u);
  if (first < nent) {
    nv_wr_block(&g->dev.vram, ch->fifo_paddr, entries_buf + first, (size_t)(nent - first) * 8u);
  }
  ch->put += nent;
  uint32_t new_put = (uint32_t)(ch->put % ch->entries);
  nv_wr32(&g->dev.vram, ch->gpput_paddr, new_put);

  /* Mandatory BAR1 readback fence before ringing BAR0 doorbell (see submit.c).
   * Pipeline the read via nv_rd32_send(): direct-MMIO BARs still execute a synchronous read
   * before the doorbell, while the in-order TinyGPU RPC stream executes BAR1 write -> BAR1 read
   * -> BAR0 doorbell strictly in order without blocking the daemon on each submit's RTT. Drain
   * any pending CUDA ring first so its split read reply is never overwritten. */
  if (g->ring_pending) (void)tinynv_submit_ring_complete(g);
  nv_rd32_send(&g->dev.vram, ch->gpput_paddr);
  tinynv_wr32(&g->dev, TINYNV_DOORBELL, ch->token);
  ch->fence_seq = next_seq;
  ch->scratch_pos = scratch_off + scratch_need_dw;
  if (ch->inflight_count == 0) ch->scratch_tail_dw = scratch_off;
  if (has_mirrors) {
    if (ch->mirror_inflight_count == 0) ch->mirror_tail_dw = mirror_off;
    ch->mirror_pos = mirror_off + actual_mirror_dw;
    ch->mirror_inflight_count++;
  }
  ch->inflight[ch->inflight_tail].fence_seq = next_seq;
  ch->inflight[ch->inflight_tail].gpfifo_put_end = new_put;
  ch->inflight[ch->inflight_tail].scratch_off = scratch_off;
  ch->inflight[ch->inflight_tail].scratch_dw = scratch_need_dw;
  ch->inflight[ch->inflight_tail].mirror_off = mirror_off;
  ch->inflight[ch->inflight_tail].mirror_dw = actual_mirror_dw;
  ch->inflight_tail = (ch->inflight_tail + 1u) % TINYNV_VK_RING_ENTRIES;
  ch->inflight_count++;
  return TINYNV_OK;
}

int tinynv_vk_chan_submit_internal(tinynv_vk_chan_t *ch, const tinynv_vk_sem_op_t *waits, uint32_t nwaits,
                                   const tinynv_vk_push_t *pushes, uint32_t npushes,
                                   const tinynv_vk_sem_op_t *signals, uint32_t nsignals, int nowait,
                                   tinynv_vk_relax_fn relax, void *arg) {
  return tinynv_vk_chan_submit_mirrors_internal(ch, waits, nwaits, NULL, 0, pushes, npushes, signals, nsignals,
                                               nowait, relax, arg);
}
