/*
 * macnv: macnvd_vk.h
 *
 * Daemon backend for the Wire v3 Vulkan opcodes (0x001..0x00F, 0x013..0x014): per-connection
 * VMs, BOs, channels and sync objects, and NOREPLY error latching for VK_EXEC.
 *
 * Nothing here waits on the GPU, so one client never stalls the daemon's poll loop for another:
 * work that cannot be done at once is deferred and finished by macnvd_vk_tick(), and its reply
 * (when one is owed) goes out then.
 *   - VK_VM_BIND with waits, or behind a queued bind of the same VM: queued, run once its waits
 *     are reached (in order per VM). One without waits is answered only after its ops ran.
 *   - VK_EXEC the channel's ring has no room for (or behind a queued one): queued on its channel,
 *     submitted in order once earlier work retires; its reply, if owed, says how that went.
 *   - VK_SYNC_WAIT not yet satisfied: answered once it is, or when its deadline passes.
 *   - VK_CHAN_DESTROY of a channel with work in flight, and every such channel of a client that
 *     disconnects: retired once the work retires or a bounded drain time passes, and only then
 *     closed and answered. A disconnected client's VMs, BOs, syncs and CUDA client are released
 *     after its last channel, so many stuck channels drain side by side.
 * Deferred replies make replies on one connection arrive out of request order: a client with
 * more than one request in flight must match them by req_id.
 *
 * The backend reaches the GPU only through struct macnvd_vk_ops, so the whole protocol layer
 * runs offline against a mock (tests/test_macnvd_vk.c); the production adapter is
 * macnvd_tinynv_vk_ops() in macnvd_tinynv.h.
 *
 * A Vulkan client is one connection, the same connection as its macnvd_cuda client: host memory
 * it may map (a VM's semaphore page, GART BOs) is allocated under that client's owner id and
 * peer process, a slab's fd goes out at most once per connection whichever backend sends it,
 * and the slabs are retained after disconnect until the peer process exits, exactly as for
 * MACNV_OP_SLAB_ALLOC. A connection with a Vulkan client is torn down through
 * macnvd_vk_client_destroy(), which destroys its CUDA client too.
 *
 * Not thread-safe: every call is made from the daemon's single poll loop.
 */
#ifndef MACNVD_VK_H
#define MACNVD_VK_H

#include "macnv/wire.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct macnvd_vk_device;
struct macnvd_vk_client;
struct macnvd_cuda_device;
struct macnv_client;

/* Host memory exported to one client: a slice of a slab whose fd the client may map. */
struct macnvd_vk_mem {
	void *drv;                /* driver handle, consumed by gart_free / gart_forget */
	void *cpu; /* daemon CPU pointer to the slice (optional; required for mirrored GART) */
	uint32_t slab_id;         /* < MACNV_MAX_WIRE_SLABS */
	int shm_fd;               /* the slab's fd, owned by the driver */
	uint64_t slab_total_size; /* bytes */
	uint64_t slab_offset;     /* the slice's offset in the slab */
	uint64_t size;            /* the slice's bytes */
};

/* One dirty-page GART->VRAM copy emitted before a channel's client pushbuffers. */
struct macnvd_vk_mirror_copy {
	uint64_t src_va;
	uint64_t dst_va;
	uint32_t size_bytes;
	uint32_t reserved;
};

/* A semaphore wait or signal on one slot of a VM's semaphore page. */
struct macnvd_vk_sem_op {
	uint32_t slot;
	uint32_t reserved;
	uint64_t value;
};

#define MACNVD_VK_FAULT_MAX_ENTRIES 4u
#define MACNVD_VK_FAULT_ACCESS_UNKNOWN 0xffffffffu

struct macnvd_vk_fault_entry {
	uint64_t va;
	uint32_t fault_type;
	uint32_t access_type;
};

/* First-fault hardware diagnostics decoded by the driver for a faulted VM. */
struct macnvd_vk_fault_info {
	uint32_t valid;
	uint32_t rm_channel;
	uint32_t engine_mask;
	uint32_t notifier_info32;
	uint32_t notifier_info16;
	uint64_t fence_seq;
	uint64_t retired_seq;
	uint32_t rc_have;
	uint32_t rc_chid;
	uint32_t rc_engine_type;
	uint32_t rc_scope;
	uint32_t mmu_fault_valid;
	uint32_t mmu_fault_word;
	uint32_t mmu_count;
	struct macnvd_vk_fault_entry mmu_entries[MACNVD_VK_FAULT_MAX_ENTRIES];
	uint32_t sm_error_count;
	uint32_t sm_id;
	uint32_t sm_global_esr;
	uint32_t sm_warp_esr;
	uint64_t sm_warp_pc;
	uint64_t sm_esr_addr;
};

/*
 * Driver operations. Every callback returns 0 or a negated Linux errno (-MACNV_LX_*); every one
 * except the optional vm_faulted check is required. Driver handles (void *) never leave the
 * daemon. -MACNV_LX_EINVAL from a map, unmap or sparse call means nothing was changed; any other
 * failure may have changed part of the range.
 */
struct macnvd_vk_ops {
	void *ctx;
	int (*get_info)(void *ctx, int32_t peer_pid, struct macnv_vk_info_resp *out);
	int (*timestamp)(void *ctx, uint64_t *ns_out);

	/*
	 * A VM whose semaphore page (MACNV_VK_SEM_PAGE_BYTES, cleared) is host memory of owner_id /
	 * peer_pid, described in *sem_out. vm_destroy always consumes the VM: 0 means everything it
	 * mapped is unreachable by the GPU and its page is released; otherwise the driver keeps the
	 * page (never reused) and whatever the VM mapped may still be reached.
	 */
	int (*vm_create)(void *ctx, uint64_t owner_id, int32_t peer_pid, void **vm_out,
	                 struct macnvd_vk_mem *sem_out);
	int (*vm_destroy)(void *ctx, void *vm);
	int (*sem_alloc)(void *ctx, void *vm, uint64_t initial, uint32_t *slot_out);
	int (*sem_free)(void *ctx, void *vm, uint32_t slot);
	int (*sem_read)(void *ctx, void *vm, uint32_t slot, uint64_t *value_out);
	int (*sem_write)(void *ctx, void *vm, uint32_t slot, uint64_t value);

	/* Video memory, cleared. vram_ref takes an extra reference for shared export/import;
	 * vram_free drops one reference (consuming the caller's ref even on failure). vram_forget
	 * drops one reference on a BO a VM that could not be torn down may still map: its physical
	 * memory is never reused. */
	int (*vram_alloc)(void *ctx, uint64_t size, uint64_t align, void **bo_out,
	                  uint64_t *size_out);
	int (*vram_ref)(void *ctx, void *bo);
	int (*vram_free)(void *ctx, void *bo);
	void (*vram_forget)(void *ctx, void *bo);

	/* Host memory of owner_id / peer_pid, cleared. gart_free consumes out->drv and returns the
	 * memory to its pool; gart_forget consumes it and never reuses the memory. */
	int (*gart_alloc)(void *ctx, uint64_t owner_id, int32_t peer_pid, uint64_t size,
	                  struct macnvd_vk_mem *out);
	int (*gart_free)(void *ctx, void *drv);
	void (*gart_forget)(void *ctx, void *drv);

	int (*map_vram)(void *ctx, void *vm, uint64_t va, uint64_t size, void *bo,
	                uint64_t bo_offset, uint8_t pte_kind);
	int (*map_gart)(void *ctx, void *vm, uint64_t va, uint64_t size, void *drv, uint64_t offset,
	                uint8_t pte_kind, bool uncached);

	int (*map_sparse)(void *ctx, void *vm, uint64_t va, uint64_t size);
	int (*unmap)(void *ctx, void *vm, uint64_t va, uint64_t size);

	/* chan_destroy never waits for the channel's work and always consumes it; non-zero means
	 * it was not freed and keeps its VM from being torn down. chan_idle: whether everything
	 * submitted to the channel has retired. */
	int (*chan_create)(void *ctx, void *vm, uint32_t engine_mask, void **chan_out);
	int (*chan_destroy)(void *ctx, void *chan);
	bool (*chan_idle)(void *ctx, void *chan);
	/* Optional: zero-BAR1 snapshot of a channel's monotonic fence sequence numbers.
	 * work_done_out advances before user signals; retired_out advances after user signals.
	 * Returns true if the snapshot succeeded (NULL or false falls back to chan_idle). */
	bool (*chan_fence)(void *ctx, void *chan, uint64_t *submitted_out, uint64_t *work_done_out,
	                   uint64_t *retired_out);
	/* Never waits: -MACNV_LX_EAGAIN, with nothing submitted, while the channel's ring or scratch
	 * buffer has no room until earlier work retires. */
	int (*submit)(void *ctx, void *chan, const struct macnvd_vk_sem_op *waits, uint32_t nwaits,
	              const struct macnv_vk_push *pushes, uint32_t npushes,
	              const struct macnvd_vk_sem_op *signals, uint32_t nsignals);
	/* Optional: like submit, prepending nmirrors GART->VRAM copies and SM cache invalidations
	 * before pushes in the same channel submission. Presence advertises MACNV_VK_CAP_MIRROR_SYNC. */
	int (*submit_mirrors)(void *ctx, void *chan, const struct macnvd_vk_sem_op *waits,
	                      uint32_t nwaits, const struct macnvd_vk_mirror_copy *mirrors,
	                      uint32_t nmirrors, const struct macnv_vk_push *pushes,
	                      uint32_t npushes, const struct macnvd_vk_sem_op *signals,
	                      uint32_t nsignals);
	/* Optional: returns true if any channel in vm with unretired work, or one already reported
	 * faulted, has entered a hardware fault state so unsatisfied waits on that VM fail
	 * immediately with -MACNV_LX_EIO instead of hanging. Idle channels without a previously
	 * reported fault may be skipped. The daemon asks at most once per VM per 10 ms, as the
	 * check may cost a device round trip. */
	bool (*vm_faulted)(void *ctx, void *vm);
	/* Optional: returns true and fills *out when the driver captured hardware fault details
	 * for vm (channel, notifier, MMU fault entries, SM error state). */
	bool (*vm_fault_info)(void *ctx, void *vm, struct macnvd_vk_fault_info *out);
};

/*
 * Create the backend over a running CUDA device (whose clients the Vulkan clients share). ops
 * and cuda must outlive it. Returns 0 or a negated Linux errno.
 */
int macnvd_vk_create(const struct macnvd_vk_ops *ops, struct macnvd_cuda_device *cuda,
                     struct macnvd_vk_device **out);

/*
 * Every client must already have been destroyed. Channels still retiring after a disconnect are
 * closed at once, without waiting for their work, and the rest of their clients released.
 */
void macnvd_vk_destroy(struct macnvd_vk_device *vk);

/* Sample on the poll thread before handing the driver to CUDA. The snapshot
 * remains valid until the next sample, even if a refresh fails. */
const struct macnv_vk_info_resp *macnvd_vk_snapshot(struct macnvd_vk_device *vk);

struct macnvd_vk_mirror_stats {
	uint64_t diff_scans;
	uint64_t whole_scans;
	uint64_t drain_execs;
	uint64_t drain_whole_scans;
	uint64_t drain_ranged_scans;
	uint64_t drain_blocked_self;
	uint64_t drain_blocked_sibling;
	uint64_t drain_blocked_waits;
	uint64_t write_range_execs; /* execs carrying MACNV_VK_PUSH_MIRROR_WRITE_RANGE */
	uint64_t ep_live_skips;     /* 4 KiB pages skipped via EP_COPIED_LIVE while W is live */
	uint64_t
		epoch_foreign_blocks; /* execs deferred on foreign-channel live write or ring cap */
	uint64_t other_busy_whole_scans;
	uint64_t overflow_whole_scans;
	uint64_t copied_bytes;
	/* Dirty-page diff scans (MIRROR_SYNC without drain or busy sibling channels). */
	uint64_t diff_pages_scanned;    /* 4 KiB pages hashed by every scan */
	uint64_t diff_dirty_pages;      /* 4 KiB pages emitted into copy runs */
	uint64_t diff_zero_dirty_scans; /* diff scans that emitted no runs */
	uint64_t diff_ranged_scans;     /* diff scans narrowed to client-requested ranges */
	uint64_t diff_full_vm_scans;    /* diff scans over every mirrored mapping of the VM */
	uint64_t range_overflow_scans;  /* full-VM diff scans forced by too many requested ranges */
	uint64_t scans;                 /* timed scans (diff and forced whole) */
	uint64_t scan_ns;               /* total monotonic time spent scanning */
	uint64_t max_scan_ns;           /* longest single scan */
	/* Mirror worker pool and VK_EXEC socket-backlog diagnostics. */
	uint64_t pool_jobs;        /* parallel scans run through the mirror pool */
	uint64_t pool_wakes;       /* individual helper semaphore/cond wakes issued */
	uint64_t pool_wake_ns;     /* sum of publish-to-first-helper-claim latency on woken jobs */
	uint64_t pool_wake_jobs;   /* woken jobs that recorded a helper claim timestamp */
	uint64_t pool_gap_ns;      /* sum of active inter-job gaps (< 50 ms) */
	uint64_t pool_gap_samples; /* count of active inter-job gaps */
	uint64_t exec_rxq_total;   /* VK_EXEC requests checked with FIONREAD */
	uint64_t exec_rxq_queued;  /* VK_EXEC requests with bytes already buffered in peer->fd */
	uint64_t exec_rxq_max_bytes; /* peak FIONREAD byte depth observed at VK_EXEC */
	/* Zero-delay same-channel VK_EXEC socket-drain coalescing diagnostics. */
	uint64_t coalesce_batches;     /* multi-sync coalesced VK_EXEC batches executed */
	uint64_t coalesce_execs;       /* total VK_EXECs executed inside coalesced batches */
	uint64_t coalesce_scans_saved; /* redundant mirror scans avoided via coalescing */
};

void macnvd_vk_get_mirror_stats(const struct macnvd_vk_device *vk,
                                struct macnvd_vk_mirror_stats *out);

/* The 128-bit fingerprint the mirror dirty scan keeps per 4 KiB page, of the MACNV_VK_PAGE_BYTES
 * bytes at page. out[0] and out[1] are its low and high halves. */
void macnvd_vk_hash_page(const void *page, uint64_t out[2]);

/* Overflow-safe proximity test: whether [range_va, range_va + range_size) overlaps [va - 64 KiB,
 * va + 64 KiB] (saturated at [0, UINT64_MAX]). */
bool macnvd_vk_va_range_near(uint64_t range_va, uint64_t range_size, uint64_t va);

/* Log Vulkan device and per-client GART/VRAM BO diagnostics to stderr. */
void macnvd_vk_dump_diagnostics(const struct macnvd_vk_device *vk);

/*
 * Serve one Vulkan request (0x001..0x00F, 0x013..0x014) from the connection peer_fd. *cuda_slot
 * is the connection's CUDA client, created (peer process unknown) when NULL; *slot is its Vulkan
 * client, created on first use. Replies go to peer_fd with macnv_wire_send(), except those of
 * deferred requests (see above), which macnvd_vk_tick() sends later.
 */
void macnvd_vk_handle(struct macnvd_vk_device *vk, int peer_fd, struct macnv_client **cuda_slot,
                      struct macnvd_vk_client **slot, const struct macnv_msg_hdr *hdr,
                      const uint8_t *payload);

/* Like macnvd_vk_handle(), with an optional incoming SCM_RIGHTS fd (in_fd >= 0 for
 * MACNV_OP_VK_BO_IMPORT). Always takes ownership of in_fd and closes it before returning. */
void macnvd_vk_handle_fd(struct macnvd_vk_device *vk, int peer_fd, struct macnv_client **cuda_slot,
                         struct macnvd_vk_client **slot, const struct macnv_msg_hdr *hdr,
                         const uint8_t *payload, int in_fd);

/* Serve a burst of consecutive MACNV_OP_VK_EXEC requests already received in order from peer_fd
 * (hdrs[0..count-1], payloads[0..count-1], none carrying SCM_RIGHTS fds). Coalesces compatible
 * same-channel read-only MIRROR_SYNC execs into a single mirror scan and preamble copy without
 * delaying or reordering any request; incompatible requests fall back cleanly to single-exec
 * dispatch in exact arrival order. */
void macnvd_vk_handle_exec_batch(struct macnvd_vk_device *vk, int peer_fd,
                                 struct macnv_client **cuda_slot, struct macnvd_vk_client **slot,
                                 const struct macnv_msg_hdr *hdrs, const uint8_t *const *payloads,
                                 uint32_t count);

/* Pollable kqueue fd that fires POLLIN when any exported OPAQUE_FD has been closed by all
 * holders (or -1 if unavailable). */
int macnvd_vk_export_watch_fd(const struct macnvd_vk_device *vk);

/* Non-blocking reap of exported OPAQUE_FD handles whose peer fds have all closed. */
void macnvd_vk_reap_exports(struct macnvd_vk_device *vk);

/*
 * Finish deferred work that is due: run queued VK_VM_BINDs whose waits are reached (in order,
 * per VM), submit queued VK_EXECs the rings have room for (in order, per channel), retire
 * destroyed channels that went idle or ran out of drain time, answer every pending
 * VK_SYNC_WAIT that is satisfied (0), cannot complete because a channel on the VM of an unmet
 * entry faulted (-MACNV_LX_EIO; an ANY wait only when every unmet entry's VM faulted) or is
 * past its deadline (-MACNV_LX_ETIME), and release disconnected clients whose last channel is
 * gone. now_ns is macnvd_vk_now_ns() time. A client
 * whose deferred reply could not be sent is marked broken.
 */
void macnvd_vk_tick(struct macnvd_vk_device *vk, uint64_t now_ns);

/* The poll() timeout the daemon may sleep for: -1 with nothing deferred, 0 when a wait or a
 * queued bind is already due, else 1 ms (semaphores the GPU releases, rings and channels
 * draining are polled). */
int macnvd_vk_poll_timeout_ms(struct macnvd_vk_device *vk);

uint64_t macnvd_vk_now_ns(void);

/* Whether a deferred reply to this client failed to send: drop the connection. */
bool macnvd_vk_client_broken(const struct macnvd_vk_client *c);

/*
 * Release everything a client owns (crash-safe disconnect cleanup), then the connection's CUDA
 * client, which the caller must not destroy itself. Never waits on the GPU. Pending waits and
 * queued binds and execs are cancelled, and idle channels closed. Channels with work in flight
 * are retired by macnvd_vk_tick() once it retires or the drain time passes; the client's syncs,
 * VMs, BOs and CUDA client go after its last channel, in that order. Memory a VM that could not
 * be torn down may still reach is never reused.
 */
void macnvd_vk_client_destroy(struct macnvd_vk_client *c);

#ifdef __cplusplus
}
#endif

#endif /* MACNVD_VK_H */
