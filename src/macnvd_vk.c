/*
 * macnv: macnvd_vk.c
 *
 * Wire v3 Vulkan opcodes (0x001..0x00F, 0x013..0x014) over an injectable driver
 * (struct macnvd_vk_ops).
 *
 * Every object a client names is a non-zero 32-bit id resolved only in that client's own tables,
 * so one connection can never reach another's. Lifetimes are enforced here, before the driver is
 * asked: a VM outlives its channels, syncs, BOs and queued binds; a BO outlives every range of
 * its VM recorded as mapping it and every queued bind naming it; a sync outlives every pending
 * wait, queued bind and queued exec naming it. The record of which ranges map which BO is
 * conservative: a map that failed part way leaves the BO recorded as mapped there, so its memory
 * is never released while the GPU might still reach it.
 *
 * Nothing here waits on the GPU. A VK_VM_BIND with waits (or behind a queued one of the same
 * VM) is validated and queued, then run by macnvd_vk_tick() once its waits are reached; one
 * without waits is answered once its ops ran. A VK_EXEC the channel's ring has no room for is
 * queued on its channel and submitted by macnvd_vk_tick() once there is. A VK_SYNC_WAIT that is
 * not yet satisfied is answered by macnvd_vk_tick() when it is, or when its deadline passes. A
 * channel destroyed with work in flight - by VK_CHAN_DESTROY or a disconnect - is closed by
 * macnvd_vk_tick() once that work retires or VK_CHAN_DRAIN_NS passes.
 */

#include "macnvd_vk.h"

#include "macnvd_cuda.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/event.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif

#ifndef MACNV_VERSION
#define MACNV_VERSION "0.1.0-dev"
#endif

/* Ranges one VM may record as mapping BOs; a client splitting ranges past it gets ENOSPC. */
#define VK_MAX_RANGES_PER_VM (1u << 18)
/* How long a destroyed channel's work may take to retire before the channel is closed anyway. */
#define VK_CHAN_DRAIN_NS 2000000000ull
#define VK_EXPORT_TOKEN_MAGIC 0x4D434E5645585031ull /* "MCNVEXP1" */
/* Daemon-managed 1:1 VRAM twin VA window for mirrored Upload GART ([192, 224) GiB). */
#define VK_MIRROR_VRAM_START (MACNV_VK_MIRROR_VA_START + MACNV_VK_MIRROR_VA_OFFSET)
#define VK_MIRROR_VRAM_END (MACNV_VK_MIRROR_VA_END + MACNV_VK_MIRROR_VA_OFFSET)
#define VK_MIRROR_MAX_RUNS 4096u
#define VK_MIRROR_MAX_COPY_BYTES (16u << 20)
#define VK_VA_JOURNAL_CAP 256u
#define VK_EXEC_JOURNAL_CAP 64u

/* ------------------------------------------------------------------------- */
/* Types                                                                     */
/* ------------------------------------------------------------------------- */

/* Open-addressing map from a non-zero id to an object. */
struct idmap {
	uint32_t *keys; /* 0 = empty */
	void **vals;
	uint32_t cap; /* power of two, or 0 */
	uint32_t n;
};

struct vk_vm;

/* 128-bit page fingerprint for single-read dirty-page detection on mirrored Upload GART. */
struct vk_page_hash {
	uint64_t lo;
	uint64_t hi;
};

struct vk_bo {
	uint32_t id;
	bool gart;
	bool uncached;
	bool mirrored;
	struct vk_vm *vm;
	void *drv;                        /* VRAM BO, or the GART slice's driver handle */
	void *cpu;                        /* daemon CPU pointer for mirrored GART BOs */
	void *mirror_drv;                 /* twin VRAM BO for mirrored GART BOs */
	struct vk_page_hash *page_hashes; /* last committed 128-bit hash per 4 KiB page */
	uint64_t *hash_valid;             /* 1 bit per 4 KiB page: 1 = page_hashes[p] is valid */
	uint32_t *page_epochs;            /* 1 u32/page: (epoch_id << 1) | VK_EP_COPIED_LIVE_BIT */
	uint64_t hash_valid_gen;          /* VM mirror_drain_gen when hash_valid was last synced */
	uint64_t size;
	uint32_t map_count;   /* ranges of its VM recorded as mapping it */
	uint32_t bind_refs;   /* queued binds naming it */
	uint32_t mirror_refs; /* channels holding in-flight or queued mirror DMA refs */
	bool reachable;       /* its VM could not be torn down while mapping it: never reuse it */
};

struct vk_sync {
	uint32_t id;
	uint32_t slot;
	struct vk_vm *vm;
	uint32_t refs; /* pending waits, queued binds and queued execs naming it */
};

enum vk_drain_block_kind {
	VK_DRAIN_BLK_NONE = 0,
	VK_DRAIN_BLK_SELF = 1,
	VK_DRAIN_BLK_SIBLING = 2,
	VK_DRAIN_BLK_WAITS = 3,
	VK_DRAIN_BLK_EPOCH = 4,
	VK_DRAIN_BLK_WRITER_WAIT = 5,
};

#define VK_DRAIN_FAST_POLL_NS 250000ull /* bounded sub-ms poll window for GPU-blocked drains */
#define VK_EPOCH_RING_CAP 2048u         /* power of two */
#define VK_EPOCH_RING_MASK (VK_EPOCH_RING_CAP - 1u)
#define VK_EPOCH_MAX_ID 0x7fffffffu /* 31-bit non-wrapping epoch IDs */
#define VK_EP_COPIED_LIVE_BIT 1u    /* bit 0 of page_epochs[p]: provisional live copy done */

enum vk_epoch_status {
	VK_EP_RETIRED = 0,
	VK_EP_SAME_LIVE = 1,
	VK_EP_SAME_PENDING = 2,
	VK_EP_FOREIGN_LIVE = 3,
};

struct vk_write_epoch {
	uint32_t epoch_id;      /* monotonic > 0 */
	uint32_t chan_id;       /* logical ch->id, never recycled tinynv slot or raw pointer */
	uint64_t work_done_seq; /* valid once !pending */
	bool pending;           /* queued in ch->head or multi-batch not yet finished */
	bool retired;           /* known retired or cancelled */
};

/* A VK_EXEC the channel's ring had no room for: resolved, copied, holding its syncs. */
struct vk_xjob {
	struct vk_xjob *next;
	uint32_t req_id;
	bool reply; /* the client waits for its status */
	uint8_t drain_blk;
	bool has_defer_retired;
	uint64_t defer_retired_seq;
	uint64_t queued_ns;
	uint32_t arrival_epoch;  /* vm->next_epoch - 1 when queued (before own write_epoch_id) */
	uint32_t write_epoch_id; /* PENDING epoch allocated for queued writer (0 if none) */
	uint32_t wait_epoch_id;  /* blocking epoch when drain_blk == VK_DRAIN_BLK_EPOCH (0=ring) */
	uint32_t nwaits, npushes, nsignals;
	struct macnvd_vk_sem_op *waits;
	struct macnvd_vk_sem_op *signals;
	struct macnv_vk_push *pushes;
	struct vk_sync **syncs; /* the waits', then the signals' */
};

struct vk_chan {
	uint32_t id;
	uint32_t engines;
	struct vk_vm *vm;
	void *drv;
	struct vk_xjob *head, *tail; /* queued execs, in arrival order */
	/* Persistent multi-batch mirror progress owned by the active/head submission. */
	struct macnvd_vk_mirror_copy *mb_runs;
	struct vk_mirror_commit *mb_commits;
	struct vk_page_hash *mb_hashes;
	uint32_t mb_nruns;
	uint32_t mb_off;
	uint64_t mb_stash_gen;
	uint64_t mb_copied_bytes;
	uint8_t mb_exec_flags;
	bool mb_waits_sent;
	bool mb_deferred;
	uint32_t mb_write_epoch_id;
	uint32_t mb_scan_min_live;
	uint32_t mb_scan_next_epoch;
	uint32_t mb_scan_self_pending;
	uint64_t mb_scan_retired_bits[VK_EPOCH_RING_CAP / 64u];
	bool mirror_inflight;         /* channel has emitted mirror copies not yet retired */
	uint64_t mirror_inflight_seq; /* highest submitted_seq carrying mirror copies on ch */
	struct vk_bo **mirror_pin_bos;
	uint64_t *mirror_pin_seqs; /* per-BO max submitted_seq (UINT64_MAX = staged/unsubmitted) */
	uint32_t nmirror_pin_bos;
	uint32_t cap_mirror_pin_bos;
	bool closing;            /* destroyed: closed by macnvd_vk_tick() once it may be */
	uint32_t destroy_req_id; /* the VK_CHAN_DESTROY to answer then */
	uint64_t deadline_ns;    /* closed then even if its work has not retired */
};

/* One mapped mirrored Upload GART range in [128, 160) GiB, paired with VRAM at +64 GiB. */
struct vk_mirror_map {
	uint64_t va;
	uint64_t size;
	struct vk_bo *bo;
	uint64_t bo_offset;
};

/* Pending page-hash update committed only after submit_mirrors succeeds. */
struct vk_mirror_commit {
	uint32_t bo_id;
	struct vk_bo *bo;
	uint64_t bo_offset;
	uint32_t size_bytes;
	size_t pending_page_base; /* offset into vk->mirror_pending_hashes or ch->mb_hashes */
};

/*
 * One recorded range of a VM mapping a BO: a node of an AVL tree ordered by va (ties by
 * address), augmented with the furthest end in each subtree, so the records overlapping a range
 * are found in O(log n) each. Records only overlap after a map failed part way.
 */
struct vk_range {
	uint64_t va, size;
	uint64_t max_end;
	struct vk_bo *bo;
	struct vk_range *kid[2];
	int height;
};

/* A queued VK_VM_BIND: the validated request, copied. */
struct vk_job {
	struct vk_job *next;
	uint32_t req_id;
	bool reply; /* it had no waits: the client waits for its status */
	uint32_t nops, nwaits, nsignals;
	struct macnv_vk_bind_op *ops;
	struct macnv_vk_sync_op *waits;
	struct macnv_vk_sync_op *signals;
};

enum vk_gart_kind {
	VK_GART_CACHED = 0,
	VK_GART_MIRRORED = 1,
	VK_GART_UNCACHED = 2,
};

enum vk_va_op {
	VK_VA_OP_MAP_VRAM = 1,
	VK_VA_OP_MAP_GART = 2,
	VK_VA_OP_MAP_SPARSE = 3,
	VK_VA_OP_UNMAP = 4,
	VK_VA_OP_BO_FREE = 5,
};

#define VK_VA_JFLAG_UNCACHED (1u << 0)
#define VK_VA_JFLAG_MIRRORED (1u << 1)
#define VK_VA_JFLAG_DEFERRED (1u << 2)
#define VK_VA_JFLAG_GART (1u << 3)

struct vk_va_journal_entry {
	uint64_t ts_ns;
	uint64_t seq;
	uint64_t va;
	uint64_t size;
	uint64_t bo_offset;
	uint32_t bo_id;
	uint8_t op;        /* enum vk_va_op */
	uint8_t gart_kind; /* enum vk_gart_kind */
	uint8_t pte_kind;
	uint8_t flags; /* VK_VA_JFLAG_* */
};

#define VK_EXEC_JFLAG_MIRROR_SYNC (1u << 0)
#define VK_EXEC_JFLAG_MIRROR_DRAIN (1u << 1)
#define VK_EXEC_JFLAG_FULL_VM (1u << 2)
#define VK_EXEC_JFLAG_OTHER_BUSY (1u << 3)

struct vk_exec_journal_entry {
	uint64_t ts_ns;
	uint64_t seq;
	uint64_t first_push_va;
	uint64_t mirror_copied_bytes;
	uint32_t chan_id;
	uint32_t engine_mask;
	uint32_t npushes;
	uint32_t nreq_ranges;
	uint32_t nmirror_runs;
	uint32_t first_push_bytes;
	uint8_t flags; /* VK_EXEC_JFLAG_* */
};

struct vk_vm {
	uint32_t id;
	uint64_t owner_id;
	pid_t owner_pid;
	void *drv;
	struct macnvd_vk_mem sem;
	uint32_t nchans, nsyncs, nbos;
	struct vk_range *ranges; /* the tree's root */
	struct vk_range *spare;  /* nodes reserved for the op being run, linked through kid[0] */
	uint32_t nranges, nspare;
	struct vk_mirror_map *mirrors;
	uint32_t nmirrors, cap_mirrors;
	uint64_t mirror_drain_gen;
	uint32_t next_epoch;       /* monotonic 31-bit epoch counter, starts at 1 */
	uint32_t min_live_epoch;   /* oldest possibly-live epoch; < min_live_epoch is retired */
	bool leaked_write_barrier; /* set if non-idle channel destroy failed */
	struct vk_write_epoch epoch_ring[VK_EPOCH_RING_CAP];
	struct macnvd_vk_mirror_stats mirror_stats;
	struct vk_job *head, *tail; /* queued binds, in arrival order */
	/* Per-VM VA lifetime and recent-exec rings for first-fault correlation diagnostics. */
	uint64_t va_journal_seq;
	struct vk_va_journal_entry va_journal[VK_VA_JOURNAL_CAP];
	uint64_t exec_journal_seq;
	struct vk_exec_journal_entry exec_journal[VK_EXEC_JOURNAL_CAP];
	/* vm_faulted answers, cached: asking the driver can cost a device round trip */
	bool faulted;
	bool fault_checked;
	bool fault_dumped;
	uint64_t last_fault_check_ns;
};

struct vk_wait_entry {
	struct vk_sync *sync;
	uint64_t value;
};

/* A VK_SYNC_WAIT not yet answered. */
struct vk_wait {
	struct vk_wait *next;
	uint32_t req_id;
	uint32_t flags;
	uint64_t deadline_ns; /* UINT64_MAX: never */
	uint32_t count;
	struct vk_wait_entry e[];
};

struct macnvd_vk_client {
	struct macnvd_vk_device *vk;
	struct macnvd_vk_client *prev, *next;
	struct macnv_client *cc; /* the connection's CUDA client: owner id, peer, slab fds */
	int fd;                  /* -1 once disconnected */
	bool dead;               /* disconnected: on the device's retiring list */
	int32_t latched_err;     /* first unreported failure of work sent without a reply */
	bool broken;             /* a deferred reply could not be sent */
	uint32_t next_id;
	struct vk_vm *vms[MACNV_VK_MAX_VMS];
	uint32_t nvms;
	struct vk_chan *chans[MACNV_VK_MAX_CHANS];
	uint32_t nchans;
	struct idmap bos;
	struct idmap syncs;
	struct vk_wait *waits, **wait_tail; /* pending waits, in arrival order */
	uint32_t nwaits;
	uint32_t njobs;
	uint32_t nxjobs;
	/* Live and peak GART accounting for SIGUSR1 / disconnect diagnostics. */
	uint64_t live_gart_bytes;
	uint64_t live_mir_bytes;
	uint64_t live_cached_bytes;
	uint64_t live_unc_bytes;
	uint64_t peak_gart_bytes;
	uint64_t peak_mir_bytes;
	uint64_t peak_cached_bytes;
	uint64_t peak_unc_bytes;
	uint64_t max_gart_bo_size;
	enum vk_gart_kind max_gart_bo_kind;
};

/* Sealed token stored in the socketpair buffer of an exported OPAQUE_FD (read via MSG_PEEK). */
struct vk_export_token {
	uint64_t magic;
	uint64_t nonce[2];
	uint64_t export_id;
	uint64_t secret[2];
};

/* One live exported VRAM BO handle; guard_fd is watched via kqueue for EV_EOF when all peer fds
 * close. Owns one driver-level VRAM BO reference (released via ops->vram_free on reap/destroy). */
struct vk_export {
	struct vk_export *next;
	uint64_t id;
	uint64_t secret[2];
	int guard_fd;
	void *drv;
	uint64_t size;
};

struct vk_mirror_pool;

struct macnvd_vk_device {
	const struct macnvd_vk_ops *ops;
	struct macnvd_cuda_device *cuda;
	struct macnv_vk_info_resp snapshot;
	uint64_t va_start, va_end, sem_va;
	bool depth_kinds;
	struct macnvd_vk_client *clients;  /* connected */
	struct macnvd_vk_client *retiring; /* disconnected, with channels still retiring */
	/* pending waits, queued binds and execs, and closing channels, over every client */
	uint32_t npending;
	/* exported OPAQUE_FD handles watched via kqueue */
	int export_kq;
	uint64_t export_nonce[2];
	uint64_t next_export_id;
	struct vk_export *exports;
	uint32_t nexports;
	struct macnvd_vk_sem_op sem_waits[MACNV_VK_MAX_SYNC_OPS];
	struct macnvd_vk_sem_op sem_signals[MACNV_VK_MAX_SYNC_OPS];
	struct vk_sync *exec_syncs[2u * MACNV_VK_MAX_SYNC_OPS];
	struct vk_sync *failed_syncs[MACNV_VK_MAX_SYNC_OPS];
	struct macnvd_vk_mirror_copy *mirror_runs;
	struct vk_mirror_commit *mirror_commits;
	uint32_t mirror_runs_cap;
	uint64_t *mirror_dirty_bits;
	size_t mirror_dirty_words_cap;
	struct vk_page_hash *mirror_pending_hashes;
	size_t mirror_pending_pages_cap;
	struct vk_mirror_pool *mirror_pool; /* created by the first parallel scan */
	uint64_t mirror_commit_gen;
	struct macnvd_vk_mirror_stats mirror_stats;
	uint64_t gart_oom_log_ns;
	uint64_t gart_oom_suppressed;
};

/* One request being served. */
struct vk_req {
	struct macnvd_vk_device *vk;
	struct macnvd_vk_client *c;
	const struct macnvd_vk_ops *ops;
	const struct macnv_msg_hdr *hdr;
	const uint8_t *in;
	uint32_t in_len;
	int in_fd;
	union {
		struct macnv_vk_info_resp info;
		struct macnv_vk_dev_create_resp dev;
		struct macnv_vk_id_resp id;
		struct macnv_vk_bo_alloc_resp bo;
		struct macnv_vk_sync_create_resp sync;
		struct macnv_vk_sync_query_resp query;
		struct macnv_vk_timestamp_resp ts;
	} out;
	uint32_t out_len;
	int out_fd;
	/* A reply that may carry a slab's fd or an exported BO fd, and what to undo on send failure. */
	const struct macnvd_vk_mem *slab;
	struct macnvd_vk_mem gart;
	struct vk_vm *new_vm;
	struct vk_bo *new_bo;
	struct vk_export *new_export;
	bool deferred; /* answered later by macnvd_vk_tick(): no reply now */
	bool schedule; /* queued work may now be due */
};

/* ------------------------------------------------------------------------- */
/* Id maps                                                                   */
/* ------------------------------------------------------------------------- */

static uint32_t idmap_slot(const struct idmap *m, uint32_t key)
{
	return (key * 0x9e3779b1u) & (m->cap - 1u);
}

static void *idmap_get(const struct idmap *m, uint32_t key)
{
	if (!m->cap || key == 0)
		return NULL;
	for (uint32_t i = idmap_slot(m, key);; i = (i + 1u) & (m->cap - 1u)) {
		if (m->keys[i] == key)
			return m->vals[i];
		if (m->keys[i] == 0)
			return NULL;
	}
}

static void idmap_insert(struct idmap *m, uint32_t key, void *val)
{
	uint32_t i = idmap_slot(m, key);

	while (m->keys[i] != 0)
		i = (i + 1u) & (m->cap - 1u);
	m->keys[i] = key;
	m->vals[i] = val;
	m->n++;
}

/* Room for one more entry, taken before the object is created so adding it cannot fail. */
static int idmap_reserve(struct idmap *m)
{
	if ((m->n + 1u) * 2u <= m->cap)
		return 0;
	struct idmap bigger = {.cap = m->cap ? m->cap * 2u : 16u};
	bigger.keys = calloc(bigger.cap, sizeof(*bigger.keys));
	bigger.vals = calloc(bigger.cap, sizeof(*bigger.vals));
	if (!bigger.keys || !bigger.vals) {
		free(bigger.keys);
		free(bigger.vals);
		return -MACNV_LX_ENOMEM;
	}
	for (uint32_t i = 0; i < m->cap; i++) {
		if (m->keys[i])
			idmap_insert(&bigger, m->keys[i], m->vals[i]);
	}
	free(m->keys);
	free(m->vals);
	*m = bigger;
	return 0;
}

/* Linear-probing delete with backward shift: no tombstones. */
static void idmap_del(struct idmap *m, uint32_t key)
{
	const uint32_t mask = m->cap - 1u;
	uint32_t i = idmap_slot(m, key);

	while (m->keys[i] != key) {
		if (m->keys[i] == 0)
			return;
		i = (i + 1u) & mask;
	}
	for (uint32_t j = (i + 1u) & mask; m->keys[j] != 0; j = (j + 1u) & mask) {
		uint32_t home = idmap_slot(m, m->keys[j]);

		/* move j back into the hole at i unless its home lies cyclically in (i, j] */
		if (((j - home) & mask) >= ((j - i) & mask)) {
			m->keys[i] = m->keys[j];
			m->vals[i] = m->vals[j];
			i = j;
		}
	}
	m->keys[i] = 0;
	m->vals[i] = NULL;
	m->n--;
}

static void idmap_free(struct idmap *m)
{
	free(m->keys);
	free(m->vals);
	memset(m, 0, sizeof(*m));
}

/* ------------------------------------------------------------------------- */
/* Helpers                                                                   */
/* ------------------------------------------------------------------------- */

uint64_t macnvd_vk_now_ns(void)
{
	struct timespec ts;

	if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
		return 0;
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int send_reply(int fd, const struct macnv_msg_hdr *req, uint32_t flags, int32_t status,
                      const void *payload, uint32_t len, const int *fds, uint32_t nfds)
{
	struct macnv_msg_hdr rep;

	memset(&rep, 0, sizeof(rep));
	rep.magic = MACNV_WIRE_MAGIC;
	rep.version = MACNV_WIRE_VERSION;
	rep.op = req->op;
	rep.flags = flags;
	rep.req_id = req->req_id;
	rep.status = status;
	if (status == 0 && len > 0 && payload) {
		rep.payload_len = len;
	} else {
		payload = NULL;
	}
	return macnv_wire_send(fd, &rep, payload, fds, nfds);
}

/* The reply to a request that was deferred; nothing once the connection is gone. */
static void deferred_reply(struct macnvd_vk_client *c, uint16_t op, uint32_t req_id, int32_t status)
{
	const struct macnv_msg_hdr req = {.op = op, .req_id = req_id};

	if (c->broken || c->fd < 0)
		return;
	if (send_reply(c->fd, &req, 0, status, NULL, 0, NULL, 0) != 0)
		c->broken = true;
}

static void latch(struct macnvd_vk_client *c, int32_t err)
{
	if (err != 0 && c->latched_err == 0)
		c->latched_err = err;
}

static int new_id(struct macnvd_vk_client *c, uint32_t *out)
{
	if (c->next_id == 0)
		return -MACNV_LX_ENOSPC; /* every id of this connection has been used */
	*out = c->next_id++;
	return 0;
}

static int load_exact(const struct vk_req *r, void *dst, size_t sz)
{
	if (r->in_len != sz || (sz && !r->in))
		return -MACNV_LX_EINVAL;
	memcpy(dst, r->in, sz);
	return 0;
}

static struct vk_vm *find_vm(const struct macnvd_vk_client *c, uint32_t id)
{
	for (uint32_t i = 0; i < c->nvms; i++) {
		if (c->vms[i]->id == id)
			return c->vms[i];
	}
	return NULL;
}

/* A channel the client may still name: not one it has destroyed. */
static uint32_t find_chan(const struct macnvd_vk_client *c, uint32_t id)
{
	for (uint32_t i = 0; i < c->nchans; i++) {
		if (c->chans[i]->id == id && !c->chans[i]->closing)
			return i;
	}
	return UINT32_MAX;
}

static struct vk_sync *find_sync(const struct macnvd_vk_client *c, uint32_t id, struct vk_vm *vm)
{
	struct vk_sync *s = idmap_get(&c->syncs, id);

	return (s && (!vm || s->vm == vm)) ? s : NULL;
}

static struct vk_bo *find_bo(const struct macnvd_vk_client *c, uint32_t id, struct vk_vm *vm)
{
	struct vk_bo *bo = idmap_get(&c->bos, id);

	return (bo && (!vm || bo->vm == vm)) ? bo : NULL;
}

/* Whether a sync's slot has reached value; a slot that cannot be read never has. */
static bool sync_reached(const struct macnvd_vk_device *vk, const struct vk_sync *s, uint64_t value)
{
	uint64_t cur = 0;

	return vk->ops->sem_read(vk->ops->ctx, s->vm->drv, s->slot, &cur) == 0 && cur >= value;
}

/* A daemon-side signal never lowers the slot. */
static void sync_raise(const struct macnvd_vk_device *vk, const struct vk_sync *s, uint64_t value)
{
	uint64_t cur = 0;

	if (vk->ops->sem_read(vk->ops->ctx, s->vm->drv, s->slot, &cur) == 0 && value > cur)
		(void)vk->ops->sem_write(vk->ops->ctx, s->vm->drv, s->slot, value);
}

/* ------------------------------------------------------------------------- */
/* Recorded BO mappings: an augmented AVL tree                               */
/* ------------------------------------------------------------------------- */

static int rt_height(const struct vk_range *n)
{
	return n ? n->height : 0;
}

static uint64_t rt_end(const struct vk_range *n)
{
	return n->va + n->size;
}

static bool rt_less(const struct vk_range *a, const struct vk_range *b)
{
	return a->va != b->va ? a->va < b->va : (uintptr_t)a < (uintptr_t)b;
}

static void rt_fix(struct vk_range *n)
{
	const int hl = rt_height(n->kid[0]), hr = rt_height(n->kid[1]);

	n->height = 1 + (hl > hr ? hl : hr);
	n->max_end = rt_end(n);
	for (int i = 0; i < 2; i++) {
		if (n->kid[i] && n->kid[i]->max_end > n->max_end)
			n->max_end = n->kid[i]->max_end;
	}
}

/* dir 0 rotates left (the right child comes up), 1 rotates right. */
static struct vk_range *rt_rotate(struct vk_range *n, int dir)
{
	struct vk_range *k = n->kid[!dir];

	n->kid[!dir] = k->kid[dir];
	k->kid[dir] = n;
	rt_fix(n);
	rt_fix(k);
	return k;
}

static struct vk_range *rt_balance(struct vk_range *n)
{
	rt_fix(n);
	const int bf = rt_height(n->kid[0]) - rt_height(n->kid[1]);
	if (bf > 1) {
		if (rt_height(n->kid[0]->kid[0]) < rt_height(n->kid[0]->kid[1]))
			n->kid[0] = rt_rotate(n->kid[0], 0);
		return rt_rotate(n, 1);
	}
	if (bf < -1) {
		if (rt_height(n->kid[1]->kid[1]) < rt_height(n->kid[1]->kid[0]))
			n->kid[1] = rt_rotate(n->kid[1], 1);
		return rt_rotate(n, 0);
	}
	return n;
}

static struct vk_range *rt_insert(struct vk_range *root, struct vk_range *n)
{
	if (!root) {
		n->kid[0] = n->kid[1] = NULL;
		rt_fix(n);
		return n;
	}
	const int d = rt_less(root, n);
	root->kid[d] = rt_insert(root->kid[d], n);
	return rt_balance(root);
}

static struct vk_range *rt_pop_min(struct vk_range *root, struct vk_range **min)
{
	if (!root->kid[0]) {
		*min = root;
		return root->kid[1];
	}
	root->kid[0] = rt_pop_min(root->kid[0], min);
	return rt_balance(root);
}

/* Unlink n, which is in the tree under root. */
static struct vk_range *rt_remove(struct vk_range *root, struct vk_range *n)
{
	if (root == n) {
		struct vk_range *m;

		if (!n->kid[0] || !n->kid[1])
			return n->kid[0] ? n->kid[0] : n->kid[1];
		struct vk_range *right = rt_pop_min(n->kid[1], &m);
		m->kid[0] = n->kid[0];
		m->kid[1] = right;
		return rt_balance(m);
	}
	const int d = rt_less(root, n);
	root->kid[d] = rt_remove(root->kid[d], n);
	return rt_balance(root);
}

/* The first record (in va order) overlapping [va, end), or NULL. */
static struct vk_range *rt_first(struct vk_range *n, uint64_t va, uint64_t end)
{
	if (!n || n->max_end <= va)
		return NULL;
	struct vk_range *f = rt_first(n->kid[0], va, end);
	if (f)
		return f;
	if (n->va >= end)
		return NULL;
	if (rt_end(n) > va)
		return n;
	return rt_first(n->kid[1], va, end);
}

/* Records that would be split in two by taking [va, end) out of them. */
static uint32_t rt_count_containing(const struct vk_range *n, uint64_t va, uint64_t end)
{
	if (!n || n->max_end <= end)
		return 0;
	uint32_t k = rt_count_containing(n->kid[0], va, end);
	if (n->va < va) {
		k += rt_end(n) > end;
		k += rt_count_containing(n->kid[1], va, end);
	}
	return k;
}

/* Free a whole tree; with reachable, every BO it records is marked as one the GPU may reach. */
static void rt_free(struct vk_range *n, bool reachable)
{
	while (n) {
		struct vk_range *right = n->kid[1];

		rt_free(n->kid[0], reachable);
		if (reachable)
			n->bo->reachable = true;
		free(n);
		n = right;
	}
}

/* Room for `extra` more records, taken before the driver is asked so recording its result
 * cannot fail. Only a map, or an unmap or sparse that splits a record, adds any. */
static int ranges_reserve(struct vk_vm *v, uint32_t extra)
{
	if (extra > VK_MAX_RANGES_PER_VM - v->nranges)
		return -MACNV_LX_ENOSPC;
	while (v->nspare < extra) {
		struct vk_range *n = malloc(sizeof(*n));

		if (!n)
			return -MACNV_LX_ENOMEM;
		n->kid[0] = v->spare;
		v->spare = n;
		v->nspare++;
	}
	return 0;
}

static struct vk_range *range_take(struct vk_vm *v)
{
	struct vk_range *n = v->spare;

	v->spare = n->kid[0];
	v->nspare--;
	v->nranges++;
	return n;
}

static void ranges_add(struct vk_vm *v, uint64_t va, uint64_t size, struct vk_bo *bo)
{
	struct vk_range *n = range_take(v);

	n->va = va;
	n->size = size;
	n->bo = bo;
	v->ranges = rt_insert(v->ranges, n);
	bo->map_count++;
}

/* Forget [va, va + size) in the record, trimming or splitting what overlaps it, so that each
 * BO's map_count stays the number of records naming it. Room for the splits was reserved. */
static void ranges_remove(struct vk_vm *v, uint64_t va, uint64_t size)
{
	const uint64_t end = va + size;
	struct vk_range *r;

	while ((r = rt_first(v->ranges, va, end)) != NULL) {
		const uint64_t r_end = rt_end(r);

		v->ranges = rt_remove(v->ranges, r);
		if (r->va >= va && r_end <= end) {
			r->bo->map_count--;
			v->nranges--;
			free(r);
			continue;
		}
		if (r->va < va && r_end > end) {
			/* r keeps its head and goes back in below; its tail is a new record */
			ranges_add(v, end, r_end - end, r->bo);
			r->size = va - r->va;
		} else if (r->va < va) {
			r->size = va - r->va;
		} else {
			r->size = r_end - end;
			r->va = end;
		}
		v->ranges = rt_insert(v->ranges, r);
	}
}

/* Concise product summary of dirty-page scan cost, shared by the VM-destroy stats line and the
 * device diagnostics dump. */
static void mirror_scan_summary(const struct macnvd_vk_mirror_stats *ms, char *buf, size_t cap)
{
	const unsigned long long avg_us = ms->scans ? ms->scan_ns / ms->scans / 1000ull : 0ull;

	snprintf(buf, cap,
	         "scan(scanned_mib=%llu dirty_mib=%llu zero_dirty=%llu ranged=%llu full_vm=%llu "
	         "range_ovf=%llu scan_ms=%llu avg_us=%llu max_us=%llu drain_ranged=%llu "
	         "drain_whole=%llu dblk(self=%llu sib=%llu wait=%llu) "
	         "wr(execs=%llu ep_skip=%llu fblk=%llu))",
	         (unsigned long long)(ms->diff_pages_scanned * MACNV_VK_PAGE_BYTES >> 20),
	         (unsigned long long)(ms->diff_dirty_pages * MACNV_VK_PAGE_BYTES >> 20),
	         (unsigned long long)ms->diff_zero_dirty_scans,
	         (unsigned long long)ms->diff_ranged_scans,
	         (unsigned long long)ms->diff_full_vm_scans,
	         (unsigned long long)ms->range_overflow_scans,
	         (unsigned long long)(ms->scan_ns / 1000000ull), avg_us,
	         (unsigned long long)(ms->max_scan_ns / 1000ull),
	         (unsigned long long)ms->drain_ranged_scans,
	         (unsigned long long)ms->drain_whole_scans,
	         (unsigned long long)ms->drain_blocked_self,
	         (unsigned long long)ms->drain_blocked_sibling,
	         (unsigned long long)ms->drain_blocked_waits,
	         (unsigned long long)ms->write_range_execs, (unsigned long long)ms->ep_live_skips,
	         (unsigned long long)ms->epoch_foreign_blocks);
}

static void vm_free(struct vk_vm *v, bool reachable)
{
	const struct macnvd_vk_mirror_stats *ms = &v->mirror_stats;
	if (ms->diff_scans || ms->whole_scans || ms->drain_execs || ms->copied_bytes) {
		const char *env = getenv("MACNV_VK_MIRROR_STATS");
		if (env && strcmp(env, "1") == 0) {
			char scan[384];
			mirror_scan_summary(ms, scan, sizeof(scan));
			fprintf(stderr,
			        "macnvd_vk mirror stats (vm=%u): diff_scans=%llu "
			        "whole_scans=%llu drain_execs=%llu drain_ranged=%llu "
			        "drain_whole=%llu other_busy_whole=%llu overflow_whole=%llu "
			        "copied_bytes=%llu %s\n",
			        v->id, (unsigned long long)ms->diff_scans,
			        (unsigned long long)ms->whole_scans,
			        (unsigned long long)ms->drain_execs,
			        (unsigned long long)ms->drain_ranged_scans,
			        (unsigned long long)ms->drain_whole_scans,
			        (unsigned long long)ms->other_busy_whole_scans,
			        (unsigned long long)ms->overflow_whole_scans,
			        (unsigned long long)ms->copied_bytes, scan);
		}
	}
	rt_free(v->ranges, reachable);
	while (v->spare) {
		struct vk_range *n = v->spare;

		v->spare = n->kid[0];
		free(n);
	}
	free(v->mirrors);
	free(v);
}

/* ------------------------------------------------------------------------- */
/* Mirrored Upload GART tracking & native arm64 NEON dirty-page diff         */
/* ------------------------------------------------------------------------- */

static bool range_overlaps(uint64_t va, uint64_t len, uint64_t lo, uint64_t hi)
{
	return len > 0 && va < hi && va + len > lo;
}

static bool range_inside(uint64_t va, uint64_t len, uint64_t lo, uint64_t hi)
{
	return va >= lo && va <= hi && len <= hi - va;
}

static int mirrors_reserve(struct vk_vm *v, uint32_t extra)
{
	if (extra <= v->cap_mirrors - v->nmirrors)
		return 0;
	uint32_t ncap = v->cap_mirrors ? v->cap_mirrors * 2u : 8u;
	while (ncap < v->nmirrors + extra) {
		if (ncap > UINT32_MAX / 2u)
			return -MACNV_LX_ENOMEM;
		ncap *= 2u;
	}
	struct vk_mirror_map *p = realloc(v->mirrors, (size_t)ncap * sizeof(*p));
	if (!p)
		return -MACNV_LX_ENOMEM;
	v->mirrors = p;
	v->cap_mirrors = ncap;
	return 0;
}

/* Remove [va, va + size) from v->mirrors, trimming or splitting any overlapping mapping.
 * Caller must have reserved at least 1 spare slot before calling. */
static void mirrors_remove(struct vk_vm *v, uint64_t va, uint64_t size)
{
	const uint64_t end = va + size;

	for (uint32_t i = 0; i < v->nmirrors;) {
		struct vk_mirror_map *m = &v->mirrors[i];
		const uint64_t m_end = m->va + m->size;

		if (m_end <= va || m->va >= end) {
			i++;
			continue;
		}
		if (m->va >= va && m_end <= end) {
			v->mirrors[i] = v->mirrors[--v->nmirrors];
			continue;
		}
		if (m->va < va && m_end > end) {
			const uint64_t tail_delta = end - m->va;
			struct vk_mirror_map tail = {
				.va = end,
				.size = m_end - end,
				.bo = m->bo,
				.bo_offset = m->bo_offset + tail_delta,
			};
			m->size = va - m->va;
			v->mirrors[v->nmirrors++] = tail;
			i++;
		} else if (m->va < va) {
			m->size = va - m->va;
			i++;
		} else {
			const uint64_t trim = end - m->va;
			m->va = end;
			m->size = m_end - end;
			m->bo_offset += trim;
			i++;
		}
	}
}

static size_t bo_hash_valid_words(uint64_t bo_size)
{
	const size_t npages = (size_t)(bo_size / MACNV_VK_PAGE_BYTES);
	return (npages + 63u) / 64u;
}

static bool bo_page_hash_valid(const uint64_t *hash_valid, size_t bo_page)
{
	return hash_valid && (hash_valid[bo_page >> 6] & (1ull << (bo_page & 63u))) != 0;
}

static void bo_hash_valid_set_bit(uint64_t *hash_valid, size_t bo_page)
{
	if (hash_valid)
		hash_valid[bo_page >> 6] |= 1ull << (bo_page & 63u);
}

static void bo_hash_valid_set_range(uint64_t *hash_valid, size_t start_page, size_t npages)
{
	if (!hash_valid || npages == 0)
		return;
	const size_t end_page = start_page + npages;
	const size_t first_word = start_page >> 6;
	const size_t last_word = (end_page - 1u) >> 6;
	const unsigned first_bit = (unsigned)(start_page & 63u);
	const unsigned last_bit = (unsigned)((end_page - 1u) & 63u);
	const uint64_t first_mask = ~0ull << first_bit;
	const uint64_t last_mask = ~0ull >> (63u - last_bit);

	if (first_word == last_word) {
		hash_valid[first_word] |= first_mask & last_mask;
		return;
	}
	hash_valid[first_word] |= first_mask;
	if (last_word > first_word + 1u)
		memset(&hash_valid[first_word + 1u], 0xff,
		       (last_word - first_word - 1u) * sizeof(*hash_valid));
	hash_valid[last_word] |= last_mask;
}

static void bo_hash_valid_clear_range(uint64_t *hash_valid, size_t start_page, size_t npages)
{
	if (!hash_valid || npages == 0)
		return;
	const size_t end_page = start_page + npages;
	const size_t first_word = start_page >> 6;
	const size_t last_word = (end_page - 1u) >> 6;
	const unsigned first_bit = (unsigned)(start_page & 63u);
	const unsigned last_bit = (unsigned)((end_page - 1u) & 63u);
	const uint64_t first_mask = ~0ull << first_bit;
	const uint64_t last_mask = ~0ull >> (63u - last_bit);

	if (first_word == last_word) {
		hash_valid[first_word] &= ~(first_mask & last_mask);
		return;
	}
	hash_valid[first_word] &= ~first_mask;
	if (last_word > first_word + 1u)
		memset(&hash_valid[first_word + 1u], 0,
		       (last_word - first_word - 1u) * sizeof(*hash_valid));
	hash_valid[last_word] &= ~last_mask;
}

static enum vk_epoch_status vm_epoch_status(const struct vk_vm *vm, uint32_t raw_ep,
                                            uint32_t cur_chan_id, uint32_t self_pending_id)
{
	const uint32_t ep_id = raw_ep >> 1;
	if (!vm || ep_id == 0 || ep_id == self_pending_id || ep_id < vm->min_live_epoch)
		return VK_EP_RETIRED;
	const struct vk_write_epoch *slot = &vm->epoch_ring[ep_id & VK_EPOCH_RING_MASK];
	if (slot->epoch_id != ep_id || slot->retired)
		return VK_EP_RETIRED;
	if (slot->chan_id == cur_chan_id)
		return slot->pending ? VK_EP_SAME_PENDING : VK_EP_SAME_LIVE;
	return VK_EP_FOREIGN_LIVE;
}

static void vm_refresh_write_epochs(const struct macnvd_vk_device *vk,
                                    const struct macnvd_vk_client *c, struct vk_vm *vm)
{
	if (!vm || vm->min_live_epoch >= vm->next_epoch)
		return;
	const struct macnvd_vk_ops *ops = vk->ops;
	uint32_t ch_ids[MACNV_VK_MAX_CHANS];
	uint64_t ch_wd[MACNV_VK_MAX_CHANS];
	uint32_t nch = 0;

	for (uint32_t i = 0; i < c->nchans; i++) {
		const struct vk_chan *ch = c->chans[i];
		if (ch->vm != vm)
			continue;
		uint64_t wd = 0;
		if (ops->chan_fence) {
			if (!ops->chan_fence(ops->ctx, ch->drv, NULL, &wd, NULL))
				wd = ops->chan_idle(ops->ctx, ch->drv) ? UINT64_MAX : 0;
		} else {
			wd = ops->chan_idle(ops->ctx, ch->drv) ? UINT64_MAX : 0;
		}
		ch_ids[nch] = ch->id;
		ch_wd[nch] = wd;
		nch++;
	}

	for (uint32_t ep = vm->min_live_epoch; ep < vm->next_epoch; ep++) {
		struct vk_write_epoch *slot = &vm->epoch_ring[ep & VK_EPOCH_RING_MASK];
		if (slot->epoch_id != ep || slot->retired || slot->pending)
			continue;
		bool found = false;
		for (uint32_t i = 0; i < nch; i++) {
			if (ch_ids[i] != slot->chan_id)
				continue;
			found = true;
			if (ch_wd[i] >= slot->work_done_seq)
				slot->retired = true;
			break;
		}
		if (!found)
			slot->retired = true;
	}

	while (vm->min_live_epoch < vm->next_epoch) {
		const struct vk_write_epoch *slot =
			&vm->epoch_ring[vm->min_live_epoch & VK_EPOCH_RING_MASK];
		if (slot->epoch_id == vm->min_live_epoch && !slot->retired)
			break;
		vm->min_live_epoch++;
	}
}

static bool vm_epoch_alloc_ready(const struct macnvd_vk_device *vk,
                                 const struct macnvd_vk_client *c, struct vk_vm *vm)
{
	vm_refresh_write_epochs(vk, c, vm);
	if (vm->next_epoch >= VK_EPOCH_MAX_ID) {
		if (vm->min_live_epoch < vm->next_epoch)
			return false;
		const struct macnvd_vk_ops *ops = vk->ops;
		for (uint32_t i = 0; i < c->nchans; i++) {
			const struct vk_chan *och = c->chans[i];
			if (och->vm == vm &&
			    (och->mb_nruns > 0 || !ops->chan_idle(ops->ctx, och->drv)))
				return false;
		}
		for (uint32_t i = 0; i < c->bos.cap; i++) {
			if (c->bos.keys[i] == 0)
				continue;
			struct vk_bo *bo = c->bos.vals[i];
			if (bo->vm == vm && bo->page_epochs)
				memset(bo->page_epochs, 0,
				       (size_t)(bo->size / MACNV_VK_PAGE_BYTES) *
				               sizeof(*bo->page_epochs));
		}
		for (uint32_t i = 0; i < c->nchans; i++) {
			const struct vk_chan *och = c->chans[i];
			if (och->vm != vm)
				continue;
			for (struct vk_xjob *oj = och->head; oj; oj = oj->next) {
				oj->arrival_epoch = 0u;
				oj->wait_epoch_id = 0u;
			}
		}
		memset(vm->epoch_ring, 0, sizeof(vm->epoch_ring));
		vm->next_epoch = 1u;
		vm->min_live_epoch = 1u;
		return true;
	}
	return (vm->next_epoch - vm->min_live_epoch) < VK_EPOCH_RING_CAP;
}

static uint32_t vm_epoch_alloc(struct vk_vm *vm, uint32_t chan_id, uint64_t work_done_seq,
                               bool pending)
{
	const uint32_t ep = vm->next_epoch++;
	vm->epoch_ring[ep & VK_EPOCH_RING_MASK] = (struct vk_write_epoch){
		.epoch_id = ep,
		.chan_id = chan_id,
		.work_done_seq = work_done_seq,
		.pending = pending,
		.retired = false,
	};
	return ep;
}

static void vm_epoch_retire_id(struct vk_vm *vm, uint32_t ep_id)
{
	if (!vm || ep_id == 0)
		return;
	struct vk_write_epoch *slot = &vm->epoch_ring[ep_id & VK_EPOCH_RING_MASK];
	if (slot->epoch_id == ep_id) {
		slot->pending = false;
		slot->retired = true;
	}
	while (vm->min_live_epoch < vm->next_epoch) {
		const struct vk_write_epoch *s =
			&vm->epoch_ring[vm->min_live_epoch & VK_EPOCH_RING_MASK];
		if (s->epoch_id == vm->min_live_epoch && !s->retired)
			break;
		vm->min_live_epoch++;
	}
}

static void vm_epoch_stamp_maps(const struct vk_vm *vm, const struct vk_mirror_map *maps,
                                uint32_t nmaps, uint32_t ep_id, uint32_t cur_chan_id,
                                bool preserve_foreign)
{
	const uint32_t raw_val = ep_id << 1;
	for (uint32_t i = 0; i < nmaps; i++) {
		struct vk_bo *bo = maps[i].bo;
		if (!bo || !bo->mirrored)
			continue;
		if (maps[i].bo_offset > bo->size || maps[i].size > bo->size - maps[i].bo_offset)
			continue;
		const size_t start_pg = (size_t)(maps[i].bo_offset / MACNV_VK_PAGE_BYTES);
		const size_t npages = (size_t)(maps[i].size / MACNV_VK_PAGE_BYTES);
		bo_hash_valid_clear_range(bo->hash_valid, start_pg, npages);
		if (!bo->page_epochs)
			continue;
		for (size_t p = 0; p < npages; p++) {
			const size_t bpg = start_pg + p;
			if (preserve_foreign &&
			    vm_epoch_status(vm, bo->page_epochs[bpg], cur_chan_id, 0u) ==
			            VK_EP_FOREIGN_LIVE)
				continue;
			bo->page_epochs[bpg] = raw_val;
		}
	}
}

static uint32_t vm_maps_find_foreign_epoch(const struct vk_vm *vm, const struct vk_mirror_map *maps,
                                           uint32_t nmaps, uint32_t cur_chan_id,
                                           uint32_t arrival_epoch, uint32_t self_pending_id)
{
	if (!vm || vm->min_live_epoch >= vm->next_epoch)
		return 0u;
	for (uint32_t i = 0; i < nmaps; i++) {
		const struct vk_bo *bo = maps[i].bo;
		if (!bo || !bo->mirrored || !bo->page_epochs)
			continue;
		if (maps[i].bo_offset > bo->size || maps[i].size > bo->size - maps[i].bo_offset)
			continue;
		const size_t start_pg = (size_t)(maps[i].bo_offset / MACNV_VK_PAGE_BYTES);
		const size_t npages = (size_t)(maps[i].size / MACNV_VK_PAGE_BYTES);
		for (size_t p = 0; p < npages; p++) {
			const uint32_t raw_ep = bo->page_epochs[start_pg + p];
			const uint32_t ep_id = raw_ep >> 1;
			if (ep_id == 0 || ep_id < vm->min_live_epoch)
				continue;
			if (vm_epoch_status(vm, raw_ep, cur_chan_id, self_pending_id) !=
			    VK_EP_FOREIGN_LIVE)
				continue;
			if (ep_id <= arrival_epoch)
				return ep_id;
			/* A newer live write from the same foreign channel may have overwritten an
			 * older still-live write <= arrival_epoch; block on the older epoch if any. */
			const uint32_t wchan_id =
				vm->epoch_ring[ep_id & VK_EPOCH_RING_MASK].chan_id;
			const uint32_t hi = arrival_epoch < vm->next_epoch ? arrival_epoch
			                                                   : vm->next_epoch - 1u;
			for (uint32_t ep = vm->min_live_epoch; ep <= hi; ep++) {
				const struct vk_write_epoch *s =
					&vm->epoch_ring[ep & VK_EPOCH_RING_MASK];
				if (s->epoch_id == ep && !s->retired && s->chan_id == wchan_id)
					return ep;
			}
			/* Foreign epochs allocated after arrival_epoch are ignored when that channel
			 * has no older live epoch: blocking on them could deadlock cyclically if a
			 * later writer GPU-waits on this queued reader's signal. */
		}
	}
	return 0u;
}

static uint32_t vm_has_pending_foreign_writer(const struct macnvd_vk_client *c,
                                              const struct vk_chan *ch, uint32_t arrival_epoch)
{
	for (uint32_t i = 0; i < c->nchans; i++) {
		const struct vk_chan *och = c->chans[i];
		if (och->vm != ch->vm || och == ch)
			continue;
		if (och->mb_write_epoch_id != 0 && och->mb_write_epoch_id <= arrival_epoch)
			return och->mb_write_epoch_id;
		for (const struct vk_xjob *oj = och->head; oj; oj = oj->next) {
			if (oj->write_epoch_id != 0 && oj->write_epoch_id <= arrival_epoch)
				return oj->write_epoch_id;
		}
	}
	return 0u;
}

static void bo_invalidate_hash_valid(struct vk_bo *bo, uint64_t gen)
{
	if (!bo || !bo->hash_valid || bo->hash_valid_gen == gen)
		return;
	memset(bo->hash_valid, 0, bo_hash_valid_words(bo->size) * sizeof(*bo->hash_valid));
	bo->hash_valid_gen = gen;
}

static void vm_invalidate_mirror_hashes(struct vk_vm *vm)
{
	vm->mirror_drain_gen++;
	for (uint32_t i = 0; i < vm->nmirrors; i++)
		bo_invalidate_hash_valid(vm->mirrors[i].bo, vm->mirror_drain_gen);
}

static void mirrors_add(struct vk_vm *v, uint64_t va, uint64_t size, struct vk_bo *bo,
                        uint64_t bo_offset)
{
	bo_invalidate_hash_valid(bo, v->mirror_drain_gen);
	uint32_t merge_prev = UINT32_MAX;
	uint32_t merge_next = UINT32_MAX;
	const uint64_t end = va + size;
	const uint64_t bo_end = bo_offset + size;

	for (uint32_t i = 0; i < v->nmirrors; i++) {
		const struct vk_mirror_map *m = &v->mirrors[i];
		if (m->bo != bo)
			continue;
		if (m->va + m->size == va && m->bo_offset + m->size == bo_offset)
			merge_prev = i;
		else if (m->va == end && m->bo_offset == bo_end)
			merge_next = i;
	}
	if (merge_prev != UINT32_MAX && merge_next != UINT32_MAX) {
		struct vk_mirror_map *prev = &v->mirrors[merge_prev];
		const struct vk_mirror_map *next = &v->mirrors[merge_next];
		prev->size += size + next->size;
		v->mirrors[merge_next] = v->mirrors[--v->nmirrors];
		return;
	}
	if (merge_prev != UINT32_MAX) {
		v->mirrors[merge_prev].size += size;
		return;
	}
	if (merge_next != UINT32_MAX) {
		struct vk_mirror_map *next = &v->mirrors[merge_next];
		next->va = va;
		next->bo_offset = bo_offset;
		next->size += size;
		return;
	}
	v->mirrors[v->nmirrors++] = (struct vk_mirror_map){
		.va = va,
		.size = size,
		.bo = bo,
		.bo_offset = bo_offset,
	};
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
/* One AES encryption round, AESE then AESMC, as a single asm block so the two instructions stay
 * adjacent: the core fuses an adjacent AESE/AESMC pair on the same register into one op, and the
 * intrinsics let the compiler copy the AESE result to a fresh register in between, which
 * breaks the fusion. */
static inline __attribute__((always_inline)) uint8x16_t vk_aes_round(uint8x16_t h, uint8x16_t k)
{
	__asm__("aese %0.16b, %1.16b\n\taesmc %0.16b, %0.16b" : "+w"(h) : "w"(k));
	return h;
}

/* Final round of the reduction: AESE only, no MixColumns. */
static inline __attribute__((always_inline)) uint8x16_t vk_aes_last_round(uint8x16_t h,
                                                                          uint8x16_t k)
{
	__asm__("aese %0.16b, %1.16b" : "+w"(h) : "w"(k));
	return h;
}
#endif

/* Compute a 128-bit fingerprint of one 4 KiB page using a single sequential read (no shadow
 * buffer DRAM reads). Uses ARMv8-Crypto AES rounds with distinct domain-separated round keys
 * per lane on Apple Silicon arm64 and a portable 128-bit mixer elsewhere. Each 16-byte lane
 * absorbs its data with one AES round and then a second, keyed round, so the single-round
 * difference that would cancel a changed block in a plain one-round lane does not cancel here. */
static struct vk_page_hash hash_page_4k(const uint8_t *p)
{
	struct vk_page_hash out;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
	static const uint64_t k_init[4][2] = {
		{0x243f6a8885a308d3ull, 0x13198a2e03707344ull},
		{0xa4093822299f31d0ull, 0x082efa98ec4e6c89ull},
		{0x452821e638d01377ull, 0xbe5466cf34e90c6cull},
		{0xc0ac29b7c97c50ddull, 0x3f84d5b5b5470917ull},
	};
	static const uint64_t k_lane[4][2] = {
		{0x9216d5d98979fb1bull, 0xd1310ba698dfb5acull},
		{0x2ffd72dbd01adfb7ull, 0xb8e1afed6a267e96ull},
		{0xba7c9045f12c7f99ull, 0x24a19947b3916cf7ull},
		{0x0801f2e2858efc16ull, 0x636920d871574e69ull},
	};
	static const uint64_t k_red[4][2] = {
		{0xa458fea3f4933d7eull, 0x0d95748f728eb658ull},
		{0x718bcd5882154aeeull, 0x7b54a41dc25a59b5ull},
		{0x9c30d5392af26013ull, 0xc5d1b023286085f0ull},
		{0xca417918b8db38efull, 0x8e79dcb0603a180eull},
	};
	uint8x16_t h0 = vreinterpretq_u8_u64(vld1q_u64(k_init[0]));
	uint8x16_t h1 = vreinterpretq_u8_u64(vld1q_u64(k_init[1]));
	uint8x16_t h2 = vreinterpretq_u8_u64(vld1q_u64(k_init[2]));
	uint8x16_t h3 = vreinterpretq_u8_u64(vld1q_u64(k_init[3]));
	const uint8x16_t k0 = vreinterpretq_u8_u64(vld1q_u64(k_lane[0]));
	const uint8x16_t k1 = vreinterpretq_u8_u64(vld1q_u64(k_lane[1]));
	const uint8x16_t k2 = vreinterpretq_u8_u64(vld1q_u64(k_lane[2]));
	const uint8x16_t k3 = vreinterpretq_u8_u64(vld1q_u64(k_lane[3]));

	for (size_t i = 0; i < MACNV_VK_PAGE_BYTES; i += 64u) {
		h0 = vk_aes_round(h0, vld1q_u8(p + i));
		h1 = vk_aes_round(h1, vld1q_u8(p + i + 16u));
		h2 = vk_aes_round(h2, vld1q_u8(p + i + 32u));
		h3 = vk_aes_round(h3, vld1q_u8(p + i + 48u));
		h0 = vk_aes_round(h0, k0);
		h1 = vk_aes_round(h1, k1);
		h2 = vk_aes_round(h2, k2);
		h3 = vk_aes_round(h3, k3);
	}

	const uint8x16_t r0 = vreinterpretq_u8_u64(vld1q_u64(k_red[0]));
	const uint8x16_t r1 = vreinterpretq_u8_u64(vld1q_u64(k_red[1]));
	const uint8x16_t r2 = vreinterpretq_u8_u64(vld1q_u64(k_red[2]));
	const uint8x16_t r3 = vreinterpretq_u8_u64(vld1q_u64(k_red[3]));
	h0 = vk_aes_round(h0, r0);
	h1 = vk_aes_round(h1, r1);
	h2 = vk_aes_round(h2, r2);
	h3 = vk_aes_round(h3, r3);

	uint8x16_t acc = vk_aes_round(h0, r1);
	acc = vk_aes_round(veorq_u8(acc, h1), r2);
	acc = vk_aes_round(acc, r0);
	acc = vk_aes_round(veorq_u8(acc, h2), r3);
	acc = vk_aes_round(acc, r1);
	acc = vk_aes_round(veorq_u8(acc, h3), r0);
	acc = vk_aes_round(acc, r2);
	acc = vk_aes_last_round(acc, r3);

	uint64x2_t u = vreinterpretq_u64_u8(acc);
	out.lo = vgetq_lane_u64(u, 0);
	out.hi = vgetq_lane_u64(u, 1);
#else
	uint64_t a = 0x243f6a8885a308d3ull;
	uint64_t b = 0x13198a2e03707344ull;
	for (size_t i = 0; i < MACNV_VK_PAGE_BYTES; i += 16u) {
		uint64_t w0, w1;
		memcpy(&w0, p + i, 8u);
		memcpy(&w1, p + i + 8u, 8u);
		a ^= w0;
		a = (a ^ (a >> 30)) * 0xbf58476d1ce4e5b9ull;
		b ^= w1 + a;
		b = (b ^ (b >> 27)) * 0x94d049bb133111ebull;
		a ^= b ^ (b >> 31);
	}
	a = (a ^ (a >> 30)) * 0xbf58476d1ce4e5b9ull;
	a = (a ^ (a >> 27)) * 0x94d049bb133111ebull;
	b = (b ^ (b >> 30)) * 0xbf58476d1ce4e5b9ull;
	b = (b ^ (b >> 27)) * 0x94d049bb133111ebull;
	out.lo = a ^ (b >> 31);
	out.hi = b ^ (a >> 31);
#endif
	return out;
}

void macnvd_vk_hash_page(const void *page, uint64_t out[2])
{
	const struct vk_page_hash h = hash_page_4k(page);

	out[0] = h.lo;
	out[1] = h.hi;
}

static bool page_hash_eq(struct vk_page_hash a, struct vk_page_hash b)
{
	return a.lo == b.lo && a.hi == b.hi;
}

static int mirror_pending_ensure(struct macnvd_vk_device *vk, size_t need_pages)
{
	if (need_pages <= vk->mirror_pending_pages_cap)
		return 0;
	struct vk_page_hash *np = realloc(vk->mirror_pending_hashes, need_pages * sizeof(*np));
	if (!np)
		return -MACNV_LX_ENOMEM;
	vk->mirror_pending_hashes = np;
	vk->mirror_pending_pages_cap = need_pages;
	return 0;
}

static int mirror_runs_ensure(struct macnvd_vk_device *vk, uint32_t need)
{
	if (need <= vk->mirror_runs_cap)
		return 0;
	uint32_t ncap = vk->mirror_runs_cap ? vk->mirror_runs_cap : 64u;
	while (ncap < need) {
		if (ncap > UINT32_MAX / 2u) {
			ncap = need;
			break;
		}
		ncap *= 2u;
	}
	struct macnvd_vk_mirror_copy *runs = realloc(vk->mirror_runs, (size_t)ncap * sizeof(*runs));
	if (!runs)
		return -MACNV_LX_ENOMEM;
	vk->mirror_runs = runs;
	struct vk_mirror_commit *commits =
		realloc(vk->mirror_commits, (size_t)ncap * sizeof(*commits));
	if (!commits)
		return -MACNV_LX_ENOMEM;
	vk->mirror_commits = commits;
	vk->mirror_runs_cap = ncap;
	return 0;
}

static int mirror_runs_push(struct macnvd_vk_device *vk, uint32_t *nruns, struct vk_bo *bo,
                            uint64_t bo_offset, uint64_t va, uint32_t size_bytes,
                            size_t pending_page_base, uint32_t max_runs)
{
	if (max_runs != 0 && *nruns >= max_runs)
		return -MACNV_LX_ENOSPC;
	if (*nruns == UINT32_MAX)
		return -MACNV_LX_ENOMEM;
	int rc = mirror_runs_ensure(vk, *nruns + 1u);
	if (rc != 0)
		return rc;
	vk->mirror_runs[*nruns] = (struct macnvd_vk_mirror_copy){
		.src_va = va,
		.dst_va = va + MACNV_VK_MIRROR_VA_OFFSET,
		.size_bytes = size_bytes,
		.reserved = 0,
	};
	vk->mirror_commits[*nruns] = (struct vk_mirror_commit){
		.bo_id = bo->id,
		.bo = bo,
		.bo_offset = bo_offset,
		.size_bytes = size_bytes,
		.pending_page_base = pending_page_base,
	};
	(*nruns)++;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Mirror hashing worker pool                                                */
/* ------------------------------------------------------------------------- */

/*
 * Mirror scans of VK_MIRROR_PARALLEL_MIN_PAGES or more pages are hashed by a device-owned pool of
 * persistent helper threads plus the calling thread. The pool is created by the first such scan
 * (so no thread exists before the daemon forks and small scans never start any), and joined by
 * macnvd_vk_destroy().
 *
 * A scan publishes one job - its slices and output arrays - and every participant claims
 * fixed-size units of it from a shared atomic cursor until none is left, so a slow participant
 * just takes fewer units; each unit owns a disjoint slice of dirty_bits[] words and pending[]
 * entries, so participants never race on the same element. The caller then waits until every
 * helper has finished the job. Helpers spin briefly for the next job when scans arrive back to
 * back and park otherwise, so an idle daemon spends no CPU here.
 *
 * Happens-before: the job fields are plain writes ordered before the release store of gen that a
 * helper acquires, and each helper's results are ordered before its release increment of
 * done_helpers that the caller acquires, so scan inputs and outputs need no further locking.
 */
#define VK_MIRROR_PARALLEL_MIN_PAGES 1024u
#define VK_MIRROR_POOL_MAX_PARTICIPANTS 16u
#define VK_MIRROR_POOL_DEFAULT_PARTICIPANTS 6u
/* A dirty-scan unit is 8 words (64 bytes) of the dirty bitmask = 512 pages. */
#define VK_MIRROR_DIRTY_UNIT_WORDS 8u
/* A whole-scan unit is a multiple of 8 pages, so it never splits a 128-byte line of hashes. */
#define VK_MIRROR_WHOLE_UNIT_PAGES 64u
/* Scans closer together than this are a burst: helpers spin for the next one instead of parking. */
#define VK_MIRROR_BURST_GAP_NS 2000000ull
#define VK_MIRROR_HELPER_SPIN_NS 40000ull
#define VK_MIRROR_MAIN_SPIN_NS 25000ull
/* Active inter-job gap ceiling for pool_gap_ns telemetry (ignores idle pauses). */
#define VK_MIRROR_GAP_SAMPLE_MAX_NS 50000000ull

/* Fast interval clock for mirror-pool spin/gap/scan-duration accounting only.
 * macnvd_vk_now_ns() stays on CLOCK_MONOTONIC for wait deadlines, faults, and timeouts. */
static inline uint64_t mirror_pool_now_ns(void)
{
#if defined(__APPLE__)
	return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
	return macnvd_vk_now_ns();
#endif
}

#if defined(__aarch64__)
#define vk_cpu_relax() __asm__ volatile("yield")
#elif defined(__x86_64__)
#define vk_cpu_relax() __asm__ volatile("pause")
#else
#define vk_cpu_relax() ((void)0)
#endif

/* One mirrored mapping of a scan. */
struct vk_scan_slice {
	const uint8_t *cpu;
	const struct vk_page_hash *hashes; /* committed hashes; dirty scans only */
	const uint64_t *hash_valid;        /* per-BO 1-bit-per-page validity; dirty scans only */
	const uint32_t *page_epochs;       /* per-BO 32-bit page epochs; dirty scans only */
	size_t bo_page_base;               /* first BO page of this slice; dirty scans only */
	size_t npages;
	size_t page_base;     /* first entry in vk->mirror_pending_hashes */
	size_t word_base;     /* first word in vk->mirror_dirty_bits; dirty scans only */
	size_t nwords_padded; /* words reserved there, a multiple of VK_MIRROR_DIRTY_UNIT_WORDS */
};

enum vk_pool_job {
	VK_POOL_JOB_DIRTY, /* hash pages, record the changed ones in the dirty bitmask */
	VK_POOL_JOB_WHOLE  /* hash every page */
};

#ifndef MACNV_BUILD_ID
#define MACNV_BUILD_ID "unknown"
#endif

#if defined(__APPLE__) && (defined(__SANITIZE_ADDRESS__) ||                                        \
                           (defined(__has_feature) && __has_feature(address_sanitizer)))
#define VK_MIRROR_POOL_TEST_HOOK 1
static void (*g_vk_pool_after_gen_hook)(uint32_t helper_idx, void *ctx);
static void *g_vk_pool_after_gen_ctx;

void macnvd_vk_test_set_pool_after_gen_hook(void (*fn)(uint32_t helper_idx, void *ctx), void *ctx);
void macnvd_vk_test_set_pool_after_gen_hook(void (*fn)(uint32_t helper_idx, void *ctx), void *ctx)
{
	g_vk_pool_after_gen_hook = fn;
	g_vk_pool_after_gen_ctx = ctx;
}
#endif

struct vk_mirror_pool;

struct vk_pool_helper {
	struct vk_mirror_pool *pool;
	uint32_t idx;
#if defined(__APPLE__)
	/* Per-helper wakeup state: avoids a shared condvar mutex convoy across woken helpers. */
	dispatch_semaphore_t wake_sem;
	atomic_uint gen;
	atomic_bool parked;
	/* Keep neighbouring helpers' hot fields (gen/parked) on separate 128-byte Apple Silicon
	 * cache lines. The pool is calloc()ed, so pad by size rather than by alignment. */
	uint8_t pad[96];
#endif
};
#if defined(__APPLE__)
_Static_assert(sizeof(struct vk_pool_helper) >= 128,
               "vk_pool_helper must span a 128-byte Apple Silicon cache line");
#endif

struct vk_mirror_pool {
#if defined(__APPLE__)
	dispatch_semaphore_t done_sem; /* caller parks here once main spin expires */
#else
	pthread_mutex_t mtx;
	pthread_cond_t work_cond; /* helpers park here */
	pthread_cond_t done_cond; /* the caller waits here for the helpers */
	atomic_uint gen;          /* job generation, bumped to publish a job */
	atomic_uint parked;       /* helpers parked or about to park on work_cond */
#endif
	pthread_t threads[VK_MIRROR_POOL_MAX_PARTICIPANTS - 1u];
	struct vk_pool_helper helpers[VK_MIRROR_POOL_MAX_PARTICIPANTS - 1u];
	uint32_t nhelpers;       /* threads actually started; fixed before the first job */
	uint32_t active_helpers; /* helpers woken for the current job */
	uint32_t job_gen;        /* monotonic non-zero id of the current multi-unit job */

	atomic_uint done_helpers; /* helpers finished with the current job */
	/* 0 = caller is not waiting; job_gen = caller is parked or about to park on
	 * done_sem/done_cond for exactly that job. A helper only wakes a caller waiting for the
	 * job it finished, so a late wakeup can never leak into a later job. */
	atomic_uint main_waiting_gen;
	atomic_bool stop;
	atomic_bool burst_hot; /* the current job followed the previous one closely */
	atomic_size_t next_unit;
	atomic_uint_fast64_t first_helper_claim_ns;
	uint64_t last_job_end_ns; /* caller only (mirror_pool_now_ns domain) */

	/* the current job */
	enum vk_pool_job job;
	size_t total_units;
	size_t total_pages;
	const struct vk_scan_slice *slices;
	size_t nslices;
	uint64_t *dirty_bits;
	struct vk_page_hash *pending;
	const struct vk_vm *epoch_vm;
	uint32_t epoch_chan_id;
	uint32_t epoch_self_pending;
	atomic_uint_fast64_t ep_live_skips;

	/* reused by every scan, grown on demand */
	struct vk_scan_slice *slice_buf;
	size_t slice_cap;
};

/* First slice whose [base, base + len) ends after pos, for slices ordered by base. */
static const struct vk_scan_slice *scan_slice_find(const struct vk_scan_slice *s, size_t n,
                                                   size_t pos, bool by_word)
{
	size_t lo = 0, hi = n;

	while (lo < hi) {
		const size_t mid = lo + (hi - lo) / 2u;
		const size_t end = by_word ? s[mid].word_base + s[mid].nwords_padded
		                           : s[mid].page_base + s[mid].npages;

		if (end > pos)
			hi = mid;
		else
			lo = mid + 1u;
	}
	return &s[lo];
}

static void mirror_dirty_unit(struct vk_mirror_pool *p, size_t unit)
{
	const size_t w0 = unit * VK_MIRROR_DIRTY_UNIT_WORDS;
	const struct vk_scan_slice *sl = scan_slice_find(p->slices, p->nslices, w0, true);

	/* Every slice starts and ends on a unit boundary, so the whole unit is inside this one. */
	for (size_t w = w0; w < w0 + VK_MIRROR_DIRTY_UNIT_WORDS; w++) {
		const size_t pbase = (w - sl->word_base) * 64u;

		if (pbase >= sl->npages) {
			p->dirty_bits[w] = 0;
			continue;
		}
		size_t pend = pbase + 64u;
		if (pend > sl->npages)
			pend = sl->npages;
		uint64_t bits = 0;
		uint64_t local_skips = 0;
		for (size_t pg = pbase; pg < pend; pg++) {
			const struct vk_page_hash h =
				hash_page_4k(sl->cpu + pg * MACNV_VK_PAGE_BYTES);
			const size_t bpg = sl->bo_page_base + pg;
			bool dirty = false;
			if (bo_page_hash_valid(sl->hash_valid, bpg)) {
				dirty = !page_hash_eq(h, sl->hashes[pg]);
			} else {
				const uint32_t raw_ep = sl->page_epochs ? sl->page_epochs[bpg] : 0u;
				const enum vk_epoch_status st =
					vm_epoch_status(p->epoch_vm, raw_ep, p->epoch_chan_id,
				                        p->epoch_self_pending);
				if (st == VK_EP_SAME_LIVE &&
				    (raw_ep & VK_EP_COPIED_LIVE_BIT) != 0) {
					if (page_hash_eq(h, sl->hashes[pg]))
						local_skips++;
					else
						dirty = true;
				} else {
					dirty = true;
				}
			}
			if (dirty) {
				bits |= 1ull << (pg - pbase);
				p->pending[sl->page_base + pg] = h;
			}
		}
		if (local_skips)
			atomic_fetch_add_explicit(&p->ep_live_skips, local_skips,
			                          memory_order_relaxed);
		p->dirty_bits[w] = bits;
	}
}

static void mirror_whole_unit(const struct vk_mirror_pool *p, size_t unit)
{
	const size_t p0 = unit * VK_MIRROR_WHOLE_UNIT_PAGES;
	size_t p1 = p0 + VK_MIRROR_WHOLE_UNIT_PAGES;

	if (p1 > p->total_pages)
		p1 = p->total_pages;
	const struct vk_scan_slice *end = p->slices + p->nslices;
	for (const struct vk_scan_slice *sl = scan_slice_find(p->slices, p->nslices, p0, false);
	     sl < end && sl->page_base < p1; sl++) {
		const size_t s1 = sl->page_base + sl->npages;
		const size_t lo = (p0 > sl->page_base ? p0 : sl->page_base) - sl->page_base;
		const size_t hi = (p1 < s1 ? p1 : s1) - sl->page_base;

		for (size_t pg = lo; pg < hi; pg++)
			p->pending[sl->page_base + pg] =
				hash_page_4k(sl->cpu + pg * MACNV_VK_PAGE_BYTES);
	}
}

/* Claims and processes units of the current job until none is left. */
static void mirror_pool_work(struct vk_mirror_pool *p, bool woke_from_sem)
{
	/* Only a helper that really slept and was woken for this job measures the wake latency;
	 * one already spinning for the next job would report a bogus near-zero claim time. */
	if (woke_from_sem &&
	    atomic_load_explicit(&p->first_helper_claim_ns, memory_order_relaxed) == 0) {
		uint64_t expected = 0;
		(void)atomic_compare_exchange_strong_explicit(
			&p->first_helper_claim_ns, &expected, mirror_pool_now_ns(),
			memory_order_relaxed, memory_order_relaxed);
	}
	for (;;) {
		const size_t unit =
			atomic_fetch_add_explicit(&p->next_unit, 1, memory_order_relaxed);

		if (unit >= p->total_units)
			return;
		if (p->job == VK_POOL_JOB_DIRTY)
			mirror_dirty_unit(p, unit);
		else
			mirror_whole_unit(p, unit);
	}
}

/* Returns the generation of the next job after seen, or seen once the pool is stopping.
 * *woke_from_sem is set when the helper slept and was woken, not when it caught the job spinning. */
static unsigned mirror_pool_next_job(struct vk_pool_helper *h, unsigned seen, bool spin,
                                     bool *woke_from_sem)
{
	struct vk_mirror_pool *p = h->pool;
	unsigned g;

	*woke_from_sem = false;
#if defined(__APPLE__)
	if (spin) {
		const uint64_t deadline = mirror_pool_now_ns() + VK_MIRROR_HELPER_SPIN_NS;

		do {
			for (unsigned i = 0; i < 32u; i++) {
				g = atomic_load_explicit(&h->gen, memory_order_acquire);
				if (g != seen)
					return g;
				if (atomic_load_explicit(&p->stop, memory_order_acquire))
					return seen;
				vk_cpu_relax();
			}
		} while (mirror_pool_now_ns() < deadline);
	}

	/* Per-helper 1-to-1 Dekker + counting semaphore protocol:
	 * Helper publishes parked=true (seq_cst) before checking gen/stop; publisher bumps gen or
	 * sets stop (seq_cst) before exchanging parked->false and signalling wake_sem. If helper
	 * observes gen!=seen or stop after publishing parked=true, it attempts to reclaim parked:
	 * if publisher already claimed it, helper waits once to consume the exact signal token so
	 * wake_sem returns cleanly to count 0 before reuse or dispatch_release().
	 * If the publisher was preempted between bumping gen and exchanging parked->false, this
	 * helper may have already completed generation `seen` via the spin path and parked for the
	 * next job; after consuming that delayed token, g == seen and !stop, so loop to re-park
	 * rather than executing generation `seen` twice. */
	for (;;) {
		atomic_store_explicit(&h->parked, true, memory_order_seq_cst);
		g = atomic_load_explicit(&h->gen, memory_order_seq_cst);
		if (g == seen && !atomic_load_explicit(&p->stop, memory_order_seq_cst)) {
			dispatch_semaphore_wait(h->wake_sem, DISPATCH_TIME_FOREVER);
			*woke_from_sem = true;
			g = atomic_load_explicit(&h->gen, memory_order_acquire);
			if (g != seen || atomic_load_explicit(&p->stop, memory_order_acquire))
				return g;
			continue;
		}
		if (!atomic_exchange_explicit(&h->parked, false, memory_order_seq_cst)) {
			dispatch_semaphore_wait(h->wake_sem, DISPATCH_TIME_FOREVER);
			*woke_from_sem = true;
			g = atomic_load_explicit(&h->gen, memory_order_acquire);
		}
		return g;
	}
#else
	if (spin) {
		const uint64_t deadline = mirror_pool_now_ns() + VK_MIRROR_HELPER_SPIN_NS;

		do {
			for (unsigned i = 0; i < 32u; i++) {
				g = atomic_load_explicit(&p->gen, memory_order_acquire);
				if (g != seen)
					return g;
				if (atomic_load_explicit(&p->stop, memory_order_acquire))
					return seen;
				vk_cpu_relax();
			}
		} while (mirror_pool_now_ns() < deadline);
	}

	atomic_fetch_add_explicit(&p->parked, 1u, memory_order_seq_cst);
	pthread_mutex_lock(&p->mtx);
	while ((g = atomic_load_explicit(&p->gen, memory_order_seq_cst)) == seen &&
	       !atomic_load_explicit(&p->stop, memory_order_seq_cst)) {
		pthread_cond_wait(&p->work_cond, &p->mtx);
		*woke_from_sem = true;
	}
	pthread_mutex_unlock(&p->mtx);
	atomic_fetch_sub_explicit(&p->parked, 1u, memory_order_seq_cst);
	return g;
#endif
}

static void *mirror_helper_main(void *arg)
{
	struct vk_pool_helper *h = arg;
	struct vk_mirror_pool *p = h->pool;
	unsigned seen = 0;
	bool spin = false;

#if defined(__APPLE__)
	(void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
	for (;;) {
		bool woke_from_sem;
		const unsigned g = mirror_pool_next_job(h, seen, spin, &woke_from_sem);

		if (atomic_load_explicit(&p->stop, memory_order_acquire))
			return NULL;
		seen = g;
		spin = atomic_load_explicit(&p->burst_hot, memory_order_relaxed);
		/* Snapshot the job identity now: it is ordered after the gen acquire and before this
		 * helper's done_helpers increment, after which the caller may finish the job and
		 * rewrite these fields for the next one. */
		const uint32_t active = p->active_helpers;
		const uint32_t jgen = p->job_gen;

		mirror_pool_work(p, woke_from_sem);
		/* The last helper to finish wakes the caller if it gave up spinning, but only if the
		 * caller is waiting for this very job. */
		if (atomic_fetch_add_explicit(&p->done_helpers, 1u, memory_order_seq_cst) + 1u ==
		    active) {
#if defined(__APPLE__)
			uint32_t expected = jgen;

			if (atomic_compare_exchange_strong_explicit(&p->main_waiting_gen, &expected,
			                                            0u, memory_order_seq_cst,
			                                            memory_order_relaxed))
				dispatch_semaphore_signal(p->done_sem);
#else
			if (atomic_load_explicit(&p->main_waiting_gen, memory_order_seq_cst) ==
			    jgen) {
				pthread_mutex_lock(&p->mtx);
				pthread_mutex_unlock(&p->mtx);
				pthread_cond_broadcast(&p->done_cond);
			}
#endif
		}
	}
}

/* Participants (the calling thread plus helpers): MACNV_VK_MIRROR_WORKERS=1..16 when set (capped
 * to non-efficiency cores), else the top performance level up to
 * VK_MIRROR_POOL_DEFAULT_PARTICIPANTS so efficiency cores are never handed a slice that would
 * stall the scan. */
static uint32_t mirror_pool_participants(void)
{
	long cap = (long)VK_MIRROR_POOL_MAX_PARTICIPANTS;
	long default_n = 0;
	const long onln = sysconf(_SC_NPROCESSORS_ONLN);

	if (onln > 0 && onln < cap)
		cap = onln;
#if defined(__APPLE__)
	int pcores = 0;
	size_t len = sizeof(pcores);

	if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &len, NULL, 0) == 0 && pcores > 0) {
		default_n = pcores;
		/* On hybrid chips whose second cluster is Efficiency cores, refuse to spill
		 * explicit overrides onto E-cores; on Super+Performance chips, allow up to
		 * physical online cores (capped at VK_MIRROR_POOL_MAX_PARTICIPANTS). */
		char l1_name[32];
		size_t nlen = sizeof(l1_name);

		if (sysctlbyname("hw.perflevel1.name", l1_name, &nlen, NULL, 0) == 0 &&
		    strncmp(l1_name, "Efficiency", 10) == 0 && pcores < cap)
			cap = pcores;
	}
#endif
	const char *env = getenv("MACNV_VK_MIRROR_WORKERS");

	if (env && *env) {
		char *end = NULL;
		const long v = strtol(env, &end, 10);

		if (*end == '\0' && v >= 1 && v <= (long)VK_MIRROR_POOL_MAX_PARTICIPANTS)
			return (uint32_t)(v > cap ? cap : v);
	}
	if (default_n <= 0)
		default_n = onln;
	if (default_n > (long)VK_MIRROR_POOL_DEFAULT_PARTICIPANTS)
		default_n = (long)VK_MIRROR_POOL_DEFAULT_PARTICIPANTS;
	if (default_n > cap)
		default_n = cap;
	return default_n < 1 ? 1u : (uint32_t)default_n;
}

static void mirror_pool_destroy(struct vk_mirror_pool *p)
{
	if (!p)
		return;
#if defined(__APPLE__)
	atomic_store_explicit(&p->stop, true, memory_order_seq_cst);
	for (uint32_t i = 0; i < p->nhelpers; i++) {
		if (atomic_exchange_explicit(&p->helpers[i].parked, false, memory_order_seq_cst))
			dispatch_semaphore_signal(p->helpers[i].wake_sem);
	}
	for (uint32_t i = 0; i < p->nhelpers; i++)
		pthread_join(p->threads[i], NULL);
	for (uint32_t i = 0; i < p->nhelpers; i++) {
		if (p->helpers[i].wake_sem)
			dispatch_release(p->helpers[i].wake_sem);
	}
	if (p->done_sem)
		dispatch_release(p->done_sem);
#else
	pthread_mutex_lock(&p->mtx);
	atomic_store_explicit(&p->stop, true, memory_order_seq_cst);
	pthread_mutex_unlock(&p->mtx);
	pthread_cond_broadcast(&p->work_cond);
	for (uint32_t i = 0; i < p->nhelpers; i++)
		pthread_join(p->threads[i], NULL);
	pthread_cond_destroy(&p->done_cond);
	pthread_cond_destroy(&p->work_cond);
	pthread_mutex_destroy(&p->mtx);
#endif
	free(p->slice_buf);
	free(p);
}

static struct vk_mirror_pool *mirror_pool_create(void)
{
	struct vk_mirror_pool *p = calloc(1, sizeof(*p));

	if (!p)
		return NULL;
#if defined(__APPLE__)
	p->done_sem = dispatch_semaphore_create(0);
	if (!p->done_sem) {
		free(p);
		return NULL;
	}
#else
	if (pthread_mutex_init(&p->mtx, NULL) != 0) {
		free(p);
		return NULL;
	}
	if (pthread_cond_init(&p->work_cond, NULL) != 0) {
		pthread_mutex_destroy(&p->mtx);
		free(p);
		return NULL;
	}
	if (pthread_cond_init(&p->done_cond, NULL) != 0) {
		pthread_cond_destroy(&p->work_cond);
		pthread_mutex_destroy(&p->mtx);
		free(p);
		return NULL;
	}
#endif
	const uint32_t want = mirror_pool_participants() - 1u;

	/* A thread that cannot be started just leaves the pool smaller; the caller always works. */
	while (p->nhelpers < want) {
		struct vk_pool_helper *h = &p->helpers[p->nhelpers];

		h->pool = p;
		h->idx = p->nhelpers;
#if defined(__APPLE__)
		h->wake_sem = dispatch_semaphore_create(0);
		if (!h->wake_sem)
			break;
#endif
		if (pthread_create(&p->threads[p->nhelpers], NULL, mirror_helper_main, h) != 0) {
#if defined(__APPLE__)
			dispatch_release(h->wake_sem);
			h->wake_sem = NULL;
#endif
			break;
		}
		p->nhelpers++;
	}
	return p;
}

/* The pool, created on first use, with room for nslices slices. */
static struct vk_mirror_pool *mirror_pool_prepare(struct macnvd_vk_device *vk, size_t nslices)
{
	if (!vk->mirror_pool) {
		vk->mirror_pool = mirror_pool_create();
		if (!vk->mirror_pool)
			return NULL;
	}
	struct vk_mirror_pool *p = vk->mirror_pool;

	if (nslices > p->slice_cap) {
		struct vk_scan_slice *s = realloc(p->slice_buf, nslices * sizeof(*s));

		if (!s)
			return NULL;
		p->slice_buf = s;
		p->slice_cap = nslices;
	}
	return p;
}

/* Runs the job described by the fields the caller set on p, and returns once every unit is done. */
static void mirror_pool_run(struct vk_mirror_pool *p, enum vk_pool_job job, size_t total_units,
                            struct macnvd_vk_mirror_stats *stats)
{
	p->job = job;
	p->total_units = total_units;
	atomic_store_explicit(&p->next_unit, 0, memory_order_relaxed);

	if (p->nhelpers == 0 || total_units <= 1u) {
		mirror_pool_work(p, false);
		return;
	}

	if (++p->job_gen == 0u)
		p->job_gen = 1u;
	const uint32_t jgen = p->job_gen;
	const uint64_t t0 = mirror_pool_now_ns();
	const uint64_t gap_ns =
		p->last_job_end_ns != 0 && t0 > p->last_job_end_ns ? t0 - p->last_job_end_ns : 0;

	atomic_store_explicit(&p->burst_hot,
	                      p->last_job_end_ns != 0 && gap_ns < VK_MIRROR_BURST_GAP_NS,
	                      memory_order_relaxed);
	atomic_store_explicit(&p->done_helpers, 0, memory_order_relaxed);
	atomic_store_explicit(&p->first_helper_claim_ns, 0, memory_order_relaxed);

	uint32_t woke = 0;
#if defined(__APPLE__)
	const uint32_t want =
		total_units - 1u < p->nhelpers ? (uint32_t)(total_units - 1u) : p->nhelpers;
	p->active_helpers = want;
	for (uint32_t i = 0; i < want; i++) {
		atomic_fetch_add_explicit(&p->helpers[i].gen, 1u, memory_order_seq_cst);
#ifdef VK_MIRROR_POOL_TEST_HOOK
		if (g_vk_pool_after_gen_hook)
			g_vk_pool_after_gen_hook(i, g_vk_pool_after_gen_ctx);
#endif
		if (atomic_exchange_explicit(&p->helpers[i].parked, false, memory_order_seq_cst)) {
			dispatch_semaphore_signal(p->helpers[i].wake_sem);
			woke++;
		}
	}
#else
	p->active_helpers = p->nhelpers;
	atomic_store_explicit(&p->gen, atomic_load_explicit(&p->gen, memory_order_relaxed) + 1u,
	                      memory_order_seq_cst);
	if (atomic_load_explicit(&p->parked, memory_order_seq_cst) > 0) {
		pthread_mutex_lock(&p->mtx);
		pthread_mutex_unlock(&p->mtx);
		pthread_cond_broadcast(&p->work_cond);
		woke = p->nhelpers;
	}
#endif

	const uint32_t active = p->active_helpers;

	mirror_pool_work(p, false);

	/* Spin briefly for helpers still finishing their last unit, then sleep so a helper the
	 * kernel has descheduled never leaves this thread burning a core. */
	const uint64_t deadline = mirror_pool_now_ns() + VK_MIRROR_MAIN_SPIN_NS;
	bool done = false;

	do {
		for (unsigned i = 0; i < 16u; i++) {
			if (atomic_load_explicit(&p->done_helpers, memory_order_acquire) ==
			    active) {
				done = true;
				break;
			}
			vk_cpu_relax();
		}
	} while (!done && mirror_pool_now_ns() < deadline);
	if (!done) {
#if defined(__APPLE__)
		/* Dekker handshake with the last helper: publish "waiting for jgen" (seq_cst), then
		 * re-check done_helpers. Whichever side claims main_waiting_gen (jgen -> 0) owns the
		 * single done_sem token: the helper signals it, or this thread reclaims it and
		 * never sleeps. If the helper claimed it, consume that token so done_sem returns
		 * to 0 and the next job cannot see a stale wakeup. */
		while (atomic_load_explicit(&p->done_helpers, memory_order_acquire) != active) {
			atomic_store_explicit(&p->main_waiting_gen, jgen, memory_order_seq_cst);
			if (atomic_load_explicit(&p->done_helpers, memory_order_seq_cst) !=
			    active) {
				dispatch_semaphore_wait(p->done_sem, DISPATCH_TIME_FOREVER);
			} else {
				uint32_t expected = jgen;

				if (!atomic_compare_exchange_strong_explicit(
					    &p->main_waiting_gen, &expected, 0u,
					    memory_order_seq_cst, memory_order_relaxed))
					dispatch_semaphore_wait(p->done_sem, DISPATCH_TIME_FOREVER);
			}
		}
#else
		pthread_mutex_lock(&p->mtx);
		atomic_store_explicit(&p->main_waiting_gen, jgen, memory_order_seq_cst);
		while (atomic_load_explicit(&p->done_helpers, memory_order_seq_cst) != active)
			pthread_cond_wait(&p->done_cond, &p->mtx);
		atomic_store_explicit(&p->main_waiting_gen, 0u, memory_order_relaxed);
		pthread_mutex_unlock(&p->mtx);
#endif
	}
	const uint64_t t_end = mirror_pool_now_ns();
	p->last_job_end_ns = t_end;

	if (stats) {
		stats->pool_jobs++;
		stats->pool_wakes += woke;
		if (gap_ns > 0 && gap_ns < VK_MIRROR_GAP_SAMPLE_MAX_NS) {
			stats->pool_gap_ns += gap_ns;
			stats->pool_gap_samples++;
		}
		if (woke > 0) {
			const uint64_t claim_ns = atomic_load_explicit(&p->first_helper_claim_ns,
			                                               memory_order_relaxed);
			if (claim_ns > t0) {
				stats->pool_wake_ns += claim_ns - t0;
				stats->pool_wake_jobs++;
			}
		}
	}
}

static int collect_whole_mirrors(struct macnvd_vk_device *vk, struct vk_vm *vm,
                                 const struct vk_mirror_map *maps, uint32_t nmirrors,
                                 uint32_t *nruns_out)
{
	uint32_t nruns = 0;
	size_t total_pages = 0;

	vk->mirror_stats.whole_scans++;
	if (vm)
		vm->mirror_stats.whole_scans++;

	for (uint32_t i = 0; i < nmirrors; i++)
		total_pages += (size_t)(maps[i].size / MACNV_VK_PAGE_BYTES);
	int rc = mirror_pending_ensure(vk, total_pages);
	if (rc != 0)
		return rc;

	bool hashed_parallel = false;
	if (total_pages >= VK_MIRROR_PARALLEL_MIN_PAGES) {
		struct vk_mirror_pool *pool = mirror_pool_prepare(vk, nmirrors);
		if (!pool)
			return -MACNV_LX_ENOMEM;

		size_t pcursor = 0;
		for (uint32_t i = 0; i < nmirrors; i++) {
			const struct vk_mirror_map *m = &maps[i];
			const size_t npages = (size_t)(m->size / MACNV_VK_PAGE_BYTES);
			pool->slice_buf[i] = (struct vk_scan_slice){
				.cpu = (const uint8_t *)m->bo->cpu + m->bo_offset,
				.npages = npages,
				.page_base = pcursor,
			};
			pcursor += npages;
		}
		pool->slices = pool->slice_buf;
		pool->nslices = nmirrors;
		pool->total_pages = total_pages;
		pool->pending = vk->mirror_pending_hashes;
		mirror_pool_run(pool, VK_POOL_JOB_WHOLE,
		                (total_pages + VK_MIRROR_WHOLE_UNIT_PAGES - 1u) /
		                        VK_MIRROR_WHOLE_UNIT_PAGES,
		                &vk->mirror_stats);
		hashed_parallel = true;
	}

	size_t page_base = 0;
	for (uint32_t i = 0; i < nmirrors; i++) {
		const struct vk_mirror_map *m = &maps[i];
		const size_t npages = (size_t)(m->size / MACNV_VK_PAGE_BYTES);
		if (!hashed_parallel) {
			const uint8_t *cpu = (const uint8_t *)m->bo->cpu + m->bo_offset;
			struct vk_page_hash *dst = vk->mirror_pending_hashes + page_base;
			for (size_t p = 0; p < npages; p++)
				dst[p] = hash_page_4k(cpu + p * MACNV_VK_PAGE_BYTES);
		}
		for (uint64_t off = 0; off < m->size;) {
			uint64_t rem = m->size - off;
			uint32_t chunk = rem > VK_MIRROR_MAX_COPY_BYTES ? VK_MIRROR_MAX_COPY_BYTES
			                                                : (uint32_t)rem;
			rc = mirror_runs_push(vk, &nruns, m->bo, m->bo_offset + off, m->va + off,
			                      chunk,
			                      page_base + (size_t)(off / MACNV_VK_PAGE_BYTES), 0u);
			if (rc != 0)
				return rc;
			off += chunk;
		}
		page_base += npages;
	}
	*nruns_out = nruns;
	return 0;
}

/* Turns the dirty bitmask of a parallel scan into copy runs, one or more per run of consecutive
 * dirty pages (at most VK_MIRROR_MAX_COPY_BYTES each). Returns -ENOSPC once the runs exceed
 * VK_MIRROR_MAX_RUNS. */
static int mirror_emit_dirty_runs(struct macnvd_vk_device *vk, const struct vk_mirror_map *maps,
                                  uint32_t nmirrors, const struct vk_scan_slice *slices,
                                  const uint64_t *dirty_bits, uint32_t *nruns)
{
	for (uint32_t i = 0; i < nmirrors; i++) {
		const struct vk_mirror_map *m = &maps[i];
		const struct vk_scan_slice *sl = &slices[i];
		const size_t nwords = (sl->npages + 63u) / 64u;
		uint64_t run_off = 0;
		uint32_t run_len = 0;

		for (size_t w = 0; w < nwords; w++) {
			uint64_t bits = dirty_bits[sl->word_base + w];

			while (bits) {
				const unsigned bit = (unsigned)__builtin_ctzll(bits);
				bits &= bits - 1ull;
				const uint64_t off =
					((uint64_t)(w * 64u + bit)) * MACNV_VK_PAGE_BYTES;

				if (run_len > 0 && run_off + run_len == off &&
				    run_len + MACNV_VK_PAGE_BYTES <= VK_MIRROR_MAX_COPY_BYTES) {
					run_len += MACNV_VK_PAGE_BYTES;
					continue;
				}
				if (run_len > 0) {
					int rc = mirror_runs_push(
						vk, nruns, m->bo, m->bo_offset + run_off,
						m->va + run_off, run_len,
						sl->page_base +
							(size_t)(run_off / MACNV_VK_PAGE_BYTES),
						VK_MIRROR_MAX_RUNS);
					if (rc != 0)
						return rc;
				}
				run_off = off;
				run_len = MACNV_VK_PAGE_BYTES;
			}
		}
		if (run_len > 0) {
			int rc = mirror_runs_push(
				vk, nruns, m->bo, m->bo_offset + run_off, m->va + run_off, run_len,
				sl->page_base + (size_t)(run_off / MACNV_VK_PAGE_BYTES),
				VK_MIRROR_MAX_RUNS);
			if (rc != 0)
				return rc;
		}
	}
	return 0;
}

/* Read-only dirty-page scan over the supplied mirrored Upload GART mappings.
 * Never mutates bo->page_hashes so -EAGAIN deferral cannot lose dirty pages. */
static int scan_mirror_runs(struct macnvd_vk_device *vk, struct vk_vm *vm, uint32_t cur_chan_id,
                            uint32_t self_pending_id, const struct vk_mirror_map *maps,
                            uint32_t nmirrors, bool force_all, uint32_t *nruns_out,
                            uint64_t *ep_live_skips_out)
{
	if (ep_live_skips_out)
		*ep_live_skips_out = 0;
	if (nmirrors == 0) {
		*nruns_out = 0;
		return 0;
	}
	if (force_all)
		return collect_whole_mirrors(vk, vm, maps, nmirrors, nruns_out);

	vk->mirror_stats.diff_scans++;
	if (vm)
		vm->mirror_stats.diff_scans++;

	uint32_t nruns = 0;
	size_t total_pages = 0;
	for (uint32_t i = 0; i < nmirrors; i++)
		total_pages += (size_t)(maps[i].size / MACNV_VK_PAGE_BYTES);
	int rc = mirror_pending_ensure(vk, total_pages);
	if (rc != 0)
		return rc;

	if (total_pages >= VK_MIRROR_PARALLEL_MIN_PAGES) {
		/* Flat dirty bitmask in which every mapping owns a whole number of 8-word units
		 * (512 pages = 2 MiB), so workers claiming one unit at a time write disjoint words. */
		size_t total_words = 0;
		for (uint32_t i = 0; i < nmirrors; i++) {
			const size_t npages = (size_t)(maps[i].size / MACNV_VK_PAGE_BYTES);
			const size_t nwords = (npages + 63u) / 64u;
			total_words += (nwords + 7u) & ~(size_t)7u;
		}
		if (total_words > vk->mirror_dirty_words_cap) {
			uint64_t *nb = realloc(vk->mirror_dirty_bits, total_words * sizeof(*nb));
			if (!nb)
				return -MACNV_LX_ENOMEM;
			vk->mirror_dirty_bits = nb;
			vk->mirror_dirty_words_cap = total_words;
		}

		struct vk_mirror_pool *pool = mirror_pool_prepare(vk, nmirrors);
		if (!pool)
			return -MACNV_LX_ENOMEM;
		size_t wcursor = 0;
		size_t pcursor = 0;
		for (uint32_t i = 0; i < nmirrors; i++) {
			const struct vk_mirror_map *m = &maps[i];
			const size_t npages = (size_t)(m->size / MACNV_VK_PAGE_BYTES);
			const size_t padded = (((npages + 63u) / 64u) + 7u) & ~(size_t)7u;
			const size_t bo_page_base = (size_t)(m->bo_offset / MACNV_VK_PAGE_BYTES);
			pool->slice_buf[i] = (struct vk_scan_slice){
				.cpu = (const uint8_t *)m->bo->cpu + m->bo_offset,
				.hashes = m->bo->page_hashes + bo_page_base,
				.hash_valid = m->bo->hash_valid,
				.page_epochs = m->bo->page_epochs,
				.bo_page_base = bo_page_base,
				.npages = npages,
				.page_base = pcursor,
				.word_base = wcursor,
				.nwords_padded = padded,
			};
			pcursor += npages;
			wcursor += padded;
		}
		pool->slices = pool->slice_buf;
		pool->nslices = nmirrors;
		pool->dirty_bits = vk->mirror_dirty_bits;
		pool->pending = vk->mirror_pending_hashes;
		pool->epoch_vm = vm;
		pool->epoch_chan_id = cur_chan_id;
		pool->epoch_self_pending = self_pending_id;
		atomic_store_explicit(&pool->ep_live_skips, 0, memory_order_relaxed);
		mirror_pool_run(pool, VK_POOL_JOB_DIRTY, total_words / VK_MIRROR_DIRTY_UNIT_WORDS,
		                &vk->mirror_stats);

		rc = mirror_emit_dirty_runs(vk, maps, nmirrors, pool->slice_buf,
		                            vk->mirror_dirty_bits, &nruns);
		if (rc == -MACNV_LX_ENOSPC) {
			vk->mirror_stats.overflow_whole_scans++;
			if (vm)
				vm->mirror_stats.overflow_whole_scans++;
			if (ep_live_skips_out)
				*ep_live_skips_out = 0;
			return collect_whole_mirrors(vk, vm, maps, nmirrors, nruns_out);
		}
		if (rc != 0)
			return rc;
		if (ep_live_skips_out)
			*ep_live_skips_out =
				atomic_load_explicit(&pool->ep_live_skips, memory_order_relaxed);
		*nruns_out = nruns;
		return 0;
	}

	uint64_t serial_skips = 0;
	size_t page_base = 0;
	for (uint32_t i = 0; i < nmirrors; i++) {
		const struct vk_mirror_map *m = &maps[i];
		const uint8_t *cpu = (const uint8_t *)m->bo->cpu + m->bo_offset;
		const size_t bo_page_base = (size_t)(m->bo_offset / MACNV_VK_PAGE_BYTES);
		const struct vk_page_hash *hashes = m->bo->page_hashes + bo_page_base;
		const uint64_t *hash_valid = m->bo->hash_valid;
		const uint32_t *page_epochs = m->bo->page_epochs;
		const size_t npages = (size_t)(m->size / MACNV_VK_PAGE_BYTES);
		uint64_t run_off = 0;
		uint32_t run_len = 0;

		for (size_t p = 0; p < npages; p++) {
			const uint64_t off = (uint64_t)p * MACNV_VK_PAGE_BYTES;
			const struct vk_page_hash h = hash_page_4k(cpu + off);
			const size_t bpg = bo_page_base + p;
			bool dirty = false;
			if (bo_page_hash_valid(hash_valid, bpg)) {
				dirty = !page_hash_eq(h, hashes[p]);
			} else {
				const uint32_t raw_ep = page_epochs ? page_epochs[bpg] : 0u;
				const enum vk_epoch_status st =
					vm_epoch_status(vm, raw_ep, cur_chan_id, self_pending_id);
				if (st == VK_EP_SAME_LIVE &&
				    (raw_ep & VK_EP_COPIED_LIVE_BIT) != 0) {
					if (page_hash_eq(h, hashes[p]))
						serial_skips++;
					else
						dirty = true;
				} else {
					dirty = true;
				}
			}
			if (dirty) {
				vk->mirror_pending_hashes[page_base + p] = h;
				if (run_len > 0 && run_off + run_len == off &&
				    run_len + MACNV_VK_PAGE_BYTES <= VK_MIRROR_MAX_COPY_BYTES) {
					run_len += MACNV_VK_PAGE_BYTES;
				} else {
					if (run_len > 0) {
						rc = mirror_runs_push(
							vk, &nruns, m->bo, m->bo_offset + run_off,
							m->va + run_off, run_len,
							page_base + (size_t)(run_off /
						                             MACNV_VK_PAGE_BYTES),
							VK_MIRROR_MAX_RUNS);
						if (rc == -MACNV_LX_ENOSPC) {
							vk->mirror_stats.overflow_whole_scans++;
							if (vm)
								vm->mirror_stats
									.overflow_whole_scans++;
							return collect_whole_mirrors(
								vk, vm, maps, nmirrors, nruns_out);
						}
						if (rc != 0)
							return rc;
					}
					run_off = off;
					run_len = MACNV_VK_PAGE_BYTES;
				}
			} else if (run_len > 0) {
				rc = mirror_runs_push(
					vk, &nruns, m->bo, m->bo_offset + run_off, m->va + run_off,
					run_len,
					page_base + (size_t)(run_off / MACNV_VK_PAGE_BYTES),
					VK_MIRROR_MAX_RUNS);
				if (rc == -MACNV_LX_ENOSPC) {
					vk->mirror_stats.overflow_whole_scans++;
					if (vm)
						vm->mirror_stats.overflow_whole_scans++;
					return collect_whole_mirrors(vk, vm, maps, nmirrors,
					                             nruns_out);
				}
				if (rc != 0)
					return rc;
				run_len = 0;
			}
		}
		if (run_len > 0) {
			rc = mirror_runs_push(vk, &nruns, m->bo, m->bo_offset + run_off,
			                      m->va + run_off, run_len,
			                      page_base + (size_t)(run_off / MACNV_VK_PAGE_BYTES),
			                      VK_MIRROR_MAX_RUNS);
			if (rc == -MACNV_LX_ENOSPC) {
				vk->mirror_stats.overflow_whole_scans++;
				if (vm)
					vm->mirror_stats.overflow_whole_scans++;
				return collect_whole_mirrors(vk, vm, maps, nmirrors, nruns_out);
			}
			if (rc != 0)
				return rc;
		}
		page_base += npages;
	}
	if (ep_live_skips_out)
		*ep_live_skips_out = serial_skips;
	*nruns_out = nruns;
	return 0;
}

/* How the set of mappings handed to a scan was chosen. */
enum mirror_scan_scope {
	MIRROR_SCOPE_FULL_VM,       /* no client ranges: every mirrored mapping of the VM */
	MIRROR_SCOPE_RANGED,        /* narrowed to client-requested ranges */
	MIRROR_SCOPE_RANGE_OVERFLOW /* too many ranges to narrow: every mirrored mapping */
};

static void mirror_stats_add_scan(struct macnvd_vk_mirror_stats *s, bool diff, bool ok,
                                  enum mirror_scan_scope scope, uint64_t pages, uint64_t dirty,
                                  uint32_t nruns, uint64_t ns)
{
	s->diff_pages_scanned += pages;
	s->scans++;
	s->scan_ns += ns;
	if (ns > s->max_scan_ns)
		s->max_scan_ns = ns;
	if (!diff || !ok)
		return;
	s->diff_dirty_pages += dirty;
	if (nruns == 0)
		s->diff_zero_dirty_scans++;
	if (scope == MIRROR_SCOPE_RANGED) {
		s->diff_ranged_scans++;
	} else {
		s->diff_full_vm_scans++;
		if (scope == MIRROR_SCOPE_RANGE_OVERFLOW)
			s->range_overflow_scans++;
	}
}

/* Times one scan and folds its page counts into the device and VM stats once, so the per-page
 * hashing loops carry no accounting. */
static int collect_mirror_runs(struct macnvd_vk_device *vk, struct vk_vm *vm, uint32_t cur_chan_id,
                               uint32_t self_pending_id, const struct vk_mirror_map *maps,
                               uint32_t nmirrors, bool force_all, enum mirror_scan_scope scope,
                               uint32_t *nruns_out)
{
	if (nmirrors == 0) {
		*nruns_out = 0;
		return 0;
	}

	uint64_t pages = 0;
	for (uint32_t i = 0; i < nmirrors; i++)
		pages += maps[i].size / MACNV_VK_PAGE_BYTES;

	uint64_t ep_skips = 0;
	const uint64_t t0 = mirror_pool_now_ns();
	int rc = scan_mirror_runs(vk, vm, cur_chan_id, self_pending_id, maps, nmirrors, force_all,
	                          nruns_out, &ep_skips);
	const uint64_t t1 = mirror_pool_now_ns();
	const uint64_t ns = t1 > t0 ? t1 - t0 : 0;

	uint64_t dirty = 0;
	if (rc == 0) {
		for (uint32_t i = 0; i < *nruns_out; i++)
			dirty += vk->mirror_commits[i].size_bytes / MACNV_VK_PAGE_BYTES;
		if (ep_skips) {
			vk->mirror_stats.ep_live_skips += ep_skips;
			if (vm)
				vm->mirror_stats.ep_live_skips += ep_skips;
		}
	}
	mirror_stats_add_scan(&vk->mirror_stats, !force_all, rc == 0, scope, pages, dirty,
	                      rc == 0 ? *nruns_out : 0u, ns);
	if (vm)
		mirror_stats_add_scan(&vm->mirror_stats, !force_all, rc == 0, scope, pages, dirty,
		                      rc == 0 ? *nruns_out : 0u, ns);
	return rc;
}

static void commit_page_epochs_live(struct vk_bo *bo, const struct vk_vm *vm, uint32_t cur_chan_id,
                                    uint32_t self_pending_id, size_t dst_page, size_t npages)
{
	if (!bo->hash_valid)
		return;
	if (!bo->page_epochs || !vm) {
		if (!vm || !vm->leaked_write_barrier)
			bo_hash_valid_set_range(bo->hash_valid, dst_page, npages);
		return;
	}
	for (size_t p = 0; p < npages; p++) {
		const size_t bpg = dst_page + p;
		const uint32_t raw_ep = bo->page_epochs[bpg];
		const enum vk_epoch_status st =
			vm_epoch_status(vm, raw_ep, cur_chan_id, self_pending_id);
		if (st == VK_EP_SAME_LIVE) {
			bo->page_epochs[bpg] = raw_ep | VK_EP_COPIED_LIVE_BIT;
		} else if (st == VK_EP_RETIRED && !vm->leaked_write_barrier) {
			bo->page_epochs[bpg] = 0u;
			bo_hash_valid_set_bit(bo->hash_valid, bpg);
		}
	}
}

static void commit_mirror_runs(struct macnvd_vk_device *vk, const struct vk_chan *ch,
                               uint32_t self_pending_id, uint32_t start, uint32_t count)
{
	if (count == 0)
		return;
	struct vk_vm *vm = ch ? ch->vm : NULL;
	const uint32_t cur_chan_id = ch ? ch->id : 0u;
	for (uint32_t i = 0; i < count; i++) {
		const struct vk_mirror_commit *cm = &vk->mirror_commits[start + i];
		if (!cm->bo || !cm->bo->mirrored || !cm->bo->page_hashes)
			continue;
		if (cm->bo_offset > cm->bo->size || cm->size_bytes > cm->bo->size - cm->bo_offset)
			continue;
		const size_t dst_page = (size_t)(cm->bo_offset / MACNV_VK_PAGE_BYTES);
		const size_t npages = (size_t)(cm->size_bytes / MACNV_VK_PAGE_BYTES);
		memcpy(cm->bo->page_hashes + dst_page,
		       vk->mirror_pending_hashes + cm->pending_page_base,
		       npages * sizeof(*cm->bo->page_hashes));
		commit_page_epochs_live(cm->bo, vm, cur_chan_id, self_pending_id, dst_page, npages);
		vk->mirror_stats.copied_bytes += cm->size_bytes;
		if (vm)
			vm->mirror_stats.copied_bytes += cm->size_bytes;
	}
	vk->mirror_commit_gen++;
}

static void chan_unpin_mirror_bos_from(struct vk_chan *ch, uint32_t start, bool mark_reachable)
{
	for (uint32_t i = start; i < ch->nmirror_pin_bos; i++) {
		struct vk_bo *bo = ch->mirror_pin_bos[i];
		if (mark_reachable)
			bo->reachable = true;
		bo->mirror_refs--;
	}
	ch->nmirror_pin_bos = start;
}

static int chan_pin_mirror_commits(struct vk_chan *ch, const struct vk_mirror_commit *commits,
                                   uint32_t count, uint32_t *prev_count_out)
{
	const uint32_t prev = ch->nmirror_pin_bos;
	if (prev_count_out)
		*prev_count_out = prev;

	for (uint32_t i = 0; i < count; i++) {
		struct vk_bo *bo = commits[i].bo;
		if (!bo)
			continue;
		bool seen = false;
		for (uint32_t k = 0; k < ch->nmirror_pin_bos; k++) {
			if (ch->mirror_pin_bos[k] == bo) {
				seen = true;
				break;
			}
		}
		if (seen)
			continue;
		if (ch->nmirror_pin_bos == ch->cap_mirror_pin_bos) {
			uint32_t ncap = ch->cap_mirror_pin_bos ? ch->cap_mirror_pin_bos * 2u : 8u;
			struct vk_bo **np = realloc(ch->mirror_pin_bos, (size_t)ncap * sizeof(*np));
			if (!np) {
				chan_unpin_mirror_bos_from(ch, prev, false);
				return -MACNV_LX_ENOMEM;
			}
			ch->mirror_pin_bos = np;
			uint64_t *ns = realloc(ch->mirror_pin_seqs, (size_t)ncap * sizeof(*ns));
			if (!ns) {
				chan_unpin_mirror_bos_from(ch, prev, false);
				return -MACNV_LX_ENOMEM;
			}
			ch->mirror_pin_seqs = ns;
			ch->cap_mirror_pin_bos = ncap;
		}
		const uint32_t slot = ch->nmirror_pin_bos++;
		ch->mirror_pin_bos[slot] = bo;
		ch->mirror_pin_seqs[slot] = UINT64_MAX;
		bo->mirror_refs++;
	}
	return 0;
}

/* Stamp every BO referenced by commits[0..count) with the post-submit fence sequence (taking the
 * max for deduplicated pins so a newer copy never loses its pin when an older submit retires). */
static void chan_stamp_mirror_pins(const struct macnvd_vk_client *c, struct vk_chan *ch,
                                   const struct vk_mirror_commit *commits, uint32_t count)
{
	const struct macnvd_vk_ops *ops = c->vk->ops;
	uint64_t seq = UINT64_MAX;
	if (ops->chan_fence && ops->chan_fence(ops->ctx, ch->drv, &seq, NULL, NULL) && seq > 0) {
		if (seq > ch->mirror_inflight_seq)
			ch->mirror_inflight_seq = seq;
	} else {
		seq = UINT64_MAX;
		ch->mirror_inflight_seq = UINT64_MAX;
	}
	ch->mirror_inflight = true;

	for (uint32_t i = 0; i < count; i++) {
		struct vk_bo *bo = commits[i].bo;
		if (!bo)
			bo = find_bo(c, commits[i].bo_id, ch->vm);
		if (!bo)
			continue;
		for (uint32_t k = 0; k < ch->nmirror_pin_bos; k++) {
			if (ch->mirror_pin_bos[k] != bo)
				continue;
			if (seq == UINT64_MAX) {
				ch->mirror_pin_seqs[k] = UINT64_MAX;
			} else if (ch->mirror_pin_seqs[k] == UINT64_MAX ||
			           seq > ch->mirror_pin_seqs[k]) {
				ch->mirror_pin_seqs[k] = seq;
			}
			break;
		}
	}
}

/* Returns true iff ch has no remaining unretired mirror DMAs (safe for sibling checks). */
static bool chan_refresh_mirror_pins(const struct macnvd_vk_device *vk, struct vk_chan *ch)
{
	if (ch->mb_nruns > 0)
		return false;
	if (!ch->mirror_inflight)
		return true;

	uint64_t submitted = 0, retired = 0;
	if (vk->ops->chan_fence &&
	    vk->ops->chan_fence(vk->ops->ctx, ch->drv, &submitted, NULL, &retired)) {
		if (retired >= submitted) {
			ch->mirror_inflight = false;
			ch->mirror_inflight_seq = 0;
			chan_unpin_mirror_bos_from(ch, 0u, false);
			return true;
		}
		uint32_t dst = 0;
		for (uint32_t k = 0; k < ch->nmirror_pin_bos; k++) {
			const uint64_t pseq = ch->mirror_pin_seqs[k];
			if (pseq != UINT64_MAX && pseq <= retired) {
				ch->mirror_pin_bos[k]->mirror_refs--;
				continue;
			}
			ch->mirror_pin_bos[dst] = ch->mirror_pin_bos[k];
			ch->mirror_pin_seqs[dst] = pseq;
			dst++;
		}
		ch->nmirror_pin_bos = dst;
		if (ch->nmirror_pin_bos == 0 && ch->mirror_inflight_seq != UINT64_MAX &&
		    ch->mirror_inflight_seq <= retired) {
			ch->mirror_inflight = false;
			ch->mirror_inflight_seq = 0;
			return true;
		}
		return false;
	}

	if (!vk->ops->chan_idle(vk->ops->ctx, ch->drv))
		return false;
	ch->mirror_inflight = false;
	ch->mirror_inflight_seq = 0;
	chan_unpin_mirror_bos_from(ch, 0u, false);
	return true;
}

static void vm_refresh_mirror_pins(const struct macnvd_vk_client *c, struct vk_vm *v)
{
	for (uint32_t i = 0; i < c->nchans; i++) {
		if (c->chans[i]->vm == v)
			(void)chan_refresh_mirror_pins(c->vk, c->chans[i]);
	}
}

static void chan_clear_mb(struct vk_chan *ch)
{
	if (ch->mb_write_epoch_id != 0) {
		vm_epoch_retire_id(ch->vm, ch->mb_write_epoch_id);
		ch->mb_write_epoch_id = 0;
	}
	free(ch->mb_runs);
	free(ch->mb_commits);
	free(ch->mb_hashes);
	ch->mb_runs = NULL;
	ch->mb_commits = NULL;
	ch->mb_hashes = NULL;
	ch->mb_nruns = 0;
	ch->mb_off = 0;
	ch->mb_copied_bytes = 0;
	ch->mb_exec_flags = 0;
	ch->mb_waits_sent = false;
	ch->mb_deferred = false;
	ch->mb_scan_min_live = 0;
	ch->mb_scan_next_epoch = 0;
	ch->mb_scan_self_pending = 0;
	memset(ch->mb_scan_retired_bits, 0, sizeof(ch->mb_scan_retired_bits));
	if (!ch->mirror_inflight) {
		chan_unpin_mirror_bos_from(ch, 0u, false);
		return;
	}
	/* Release pins staged only for unsubmitted multi-batch chunks (sentinel UINT64_MAX). */
	uint32_t dst = 0;
	for (uint32_t k = 0; k < ch->nmirror_pin_bos; k++) {
		if (ch->mirror_pin_seqs[k] == UINT64_MAX && ch->mirror_inflight_seq != UINT64_MAX) {
			ch->mirror_pin_bos[k]->mirror_refs--;
			continue;
		}
		ch->mirror_pin_bos[dst] = ch->mirror_pin_bos[k];
		ch->mirror_pin_seqs[dst] = ch->mirror_pin_seqs[k];
		dst++;
	}
	ch->nmirror_pin_bos = dst;
}

static int chan_stash_mb(struct vk_chan *ch, const struct macnvd_vk_device *vk, uint32_t nruns,
                         uint32_t self_pending_id)
{
	size_t total_pages = 0;
	for (uint32_t i = 0; i < nruns; i++)
		total_pages += (size_t)(vk->mirror_commits[i].size_bytes / MACNV_VK_PAGE_BYTES);

	struct macnvd_vk_mirror_copy *runs = malloc((size_t)nruns * sizeof(*runs));
	struct vk_mirror_commit *commits = malloc((size_t)nruns * sizeof(*commits));
	struct vk_page_hash *hashes = total_pages ? malloc(total_pages * sizeof(*hashes)) : NULL;
	if (!runs || !commits || (total_pages && !hashes)) {
		free(runs);
		free(commits);
		free(hashes);
		return -MACNV_LX_ENOMEM;
	}
	uint32_t prev_pins = 0;
	int rc = chan_pin_mirror_commits(ch, vk->mirror_commits, nruns, &prev_pins);
	if (rc != 0) {
		free(runs);
		free(commits);
		free(hashes);
		return rc;
	}
	memcpy(runs, vk->mirror_runs, (size_t)nruns * sizeof(*runs));
	size_t packed = 0;
	for (uint32_t i = 0; i < nruns; i++) {
		const struct vk_mirror_commit *src = &vk->mirror_commits[i];
		const size_t npages = (size_t)(src->size_bytes / MACNV_VK_PAGE_BYTES);
		commits[i] = *src;
		commits[i].bo = NULL; /* resolve via find_bo(c, cm->bo_id, ch->vm) on commit */
		commits[i].pending_page_base = packed;
		if (npages) {
			memcpy(hashes + packed, vk->mirror_pending_hashes + src->pending_page_base,
			       npages * sizeof(*hashes));
			packed += npages;
		}
	}
	ch->mb_runs = runs;
	ch->mb_commits = commits;
	ch->mb_hashes = hashes;
	ch->mb_nruns = nruns;
	ch->mb_off = 0;
	ch->mb_stash_gen = vk->mirror_commit_gen;
	ch->mb_waits_sent = false;
	ch->mb_deferred = false;
	/* Freeze pre-scan epoch retirement state for every deferred multi-batch commit. */
	ch->mb_scan_min_live = ch->vm->min_live_epoch;
	ch->mb_scan_next_epoch = ch->vm->next_epoch;
	ch->mb_scan_self_pending = self_pending_id;
	memset(ch->mb_scan_retired_bits, 0, sizeof(ch->mb_scan_retired_bits));
	for (uint32_t slot = 0; slot < VK_EPOCH_RING_CAP; slot++) {
		if (ch->vm->epoch_ring[slot].retired)
			ch->mb_scan_retired_bits[slot >> 6] |= 1ull << (slot & 63u);
	}
	return 0;
}

static void refresh_mb_chunk_hashes(const struct macnvd_vk_client *c, struct vk_chan *ch,
                                    uint32_t start, uint32_t count)
{
	for (uint32_t i = 0; i < count; i++) {
		const struct vk_mirror_commit *cm = &ch->mb_commits[start + i];
		struct vk_bo *bo = find_bo(c, cm->bo_id, ch->vm);
		if (!bo || !bo->mirrored || !bo->cpu)
			continue;
		if (cm->bo_offset > bo->size || cm->size_bytes > bo->size - cm->bo_offset)
			continue;
		const size_t npages = (size_t)(cm->size_bytes / MACNV_VK_PAGE_BYTES);
		const uint8_t *cpu = (const uint8_t *)bo->cpu + cm->bo_offset;
		for (size_t p = 0; p < npages; p++)
			ch->mb_hashes[cm->pending_page_base + p] =
				hash_page_4k(cpu + p * MACNV_VK_PAGE_BYTES);
	}
}

static void commit_mb_runs(const struct macnvd_vk_client *c, struct vk_chan *ch, uint32_t start,
                           uint32_t count)
{
	if (count == 0)
		return;
	struct macnvd_vk_device *vk = c->vk;
	const uint64_t prev_gen = vk->mirror_commit_gen;
	const bool stale = ch->mb_stash_gen != prev_gen;

	for (uint32_t i = 0; i < count; i++) {
		const struct vk_mirror_commit *cm = &ch->mb_commits[start + i];
		struct vk_bo *bo = find_bo(c, cm->bo_id, ch->vm);
		if (!bo || !bo->mirrored || !bo->page_hashes)
			continue;
		if (cm->bo_offset > bo->size || cm->size_bytes > bo->size - cm->bo_offset)
			continue;
		const size_t dst_page = (size_t)(cm->bo_offset / MACNV_VK_PAGE_BYTES);
		const size_t npages = (size_t)(cm->size_bytes / MACNV_VK_PAGE_BYTES);
		memcpy(bo->page_hashes + dst_page, ch->mb_hashes + cm->pending_page_base,
		       npages * sizeof(*bo->page_hashes));
		if (bo->hash_valid) {
			if (!bo->page_epochs) {
				if (!ch->vm->leaked_write_barrier)
					bo_hash_valid_set_range(bo->hash_valid, dst_page, npages);
			} else {
				for (size_t p = 0; p < npages; p++) {
					const size_t bpg = dst_page + p;
					const uint32_t raw_ep = bo->page_epochs[bpg];
					const uint32_t ep_id = raw_ep >> 1;
					enum vk_epoch_status st = VK_EP_RETIRED;
					if (ep_id != 0 && ep_id != ch->mb_scan_self_pending &&
					    ep_id >= ch->mb_scan_min_live) {
						if (ep_id >= ch->mb_scan_next_epoch) {
							/* Allocated after stash: keep live. */
							st = VK_EP_FOREIGN_LIVE;
						} else {
							const uint32_t ridx =
								ep_id & VK_EPOCH_RING_MASK;
							const struct vk_write_epoch *slot =
								&ch->vm->epoch_ring[ridx];
							const bool was_retired =
								(ch->mb_scan_retired_bits[ridx >>
							                                  6] &
							         (1ull << (ridx & 63u))) != 0;
							if (!was_retired) {
								if (slot->epoch_id != ep_id)
									st = VK_EP_FOREIGN_LIVE;
								else if (slot->chan_id == ch->id)
									st = slot->pending
									             ? VK_EP_SAME_PENDING
									             : VK_EP_SAME_LIVE;
								else
									st = VK_EP_FOREIGN_LIVE;
							}
						}
					}
					if (st == VK_EP_SAME_LIVE) {
						bo->page_epochs[bpg] =
							raw_ep | VK_EP_COPIED_LIVE_BIT;
					} else if (st == VK_EP_RETIRED &&
					           !ch->vm->leaked_write_barrier) {
						bo->page_epochs[bpg] = 0u;
						bo_hash_valid_set_bit(bo->hash_valid, bpg);
					}
				}
			}
		}
		vk->mirror_stats.copied_bytes += cm->size_bytes;
		ch->vm->mirror_stats.copied_bytes += cm->size_bytes;
	}
	vk->mirror_commit_gen++;
	if (!stale)
		ch->mb_stash_gen = vk->mirror_commit_gen;
}

/* ------------------------------------------------------------------------- */
/* Pending waits                                                             */
/* ------------------------------------------------------------------------- */

static bool wait_satisfied(const struct macnvd_vk_device *vk, const struct vk_wait *w)
{
	const bool any = (w->flags & MACNV_VK_WAIT_ANY) != 0;

	for (uint32_t i = 0; i < w->count; i++) {
		bool reached = sync_reached(vk, w->e[i].sync, w->e[i].value);

		if (reached && any)
			return true;
		if (!reached && !any)
			return false;
	}
	return !any;
}

/* Unlink the wait *pp points at. */
static struct vk_wait *wait_unlink(struct macnvd_vk_client *c, struct vk_wait **pp)
{
	struct vk_wait *w = *pp;

	*pp = w->next;
	if (c->wait_tail == &w->next)
		c->wait_tail = pp;
	return w;
}

static void wait_free(struct macnvd_vk_client *c, struct vk_wait *w)
{
	for (uint32_t i = 0; i < w->count; i++)
		w->e[i].sync->refs--;
	free(w);
	c->nwaits--;
	c->vk->npending--;
}

/* ------------------------------------------------------------------------- */
/* Per-VM VA lifetime journal, recent-exec ring & first-fault diagnostics    */
/* ------------------------------------------------------------------------- */

static enum vk_gart_kind bo_gart_kind(const struct vk_bo *bo)
{
	if (bo->mirrored)
		return VK_GART_MIRRORED;
	if (bo->uncached)
		return VK_GART_UNCACHED;
	return VK_GART_CACHED;
}

static const char *gart_kind_name(enum vk_gart_kind kind)
{
	switch (kind) {
	case VK_GART_MIRRORED:
		return "mirrored";
	case VK_GART_UNCACHED:
		return "uncached";
	case VK_GART_CACHED:
	default:
		return "cached";
	}
}

static const char *va_op_name(uint8_t op)
{
	switch ((enum vk_va_op)op) {
	case VK_VA_OP_MAP_VRAM:
		return "MAP_VRAM";
	case VK_VA_OP_MAP_GART:
		return "MAP_GART";
	case VK_VA_OP_MAP_SPARSE:
		return "MAP_SPARSE";
	case VK_VA_OP_UNMAP:
		return "UNMAP";
	case VK_VA_OP_BO_FREE:
		return "BO_FREE";
	default:
		return "UNKNOWN";
	}
}

static void format_va_jflags(uint8_t flags, char *buf, size_t cap)
{
	size_t pos = 0;
	static const struct {
		uint8_t bit;
		const char *name;
	} bits[] = {
		{VK_VA_JFLAG_GART, "gart"},
		{VK_VA_JFLAG_MIRRORED, "mirrored"},
		{VK_VA_JFLAG_UNCACHED, "uncached"},
		{VK_VA_JFLAG_DEFERRED, "deferred"},
	};
	for (size_t k = 0; k < sizeof(bits) / sizeof(bits[0]); k++) {
		if (!(flags & bits[k].bit))
			continue;
		int n = snprintf(buf + pos, cap - pos, "%s%s", pos ? "," : "", bits[k].name);
		if (n < 0 || (size_t)n >= cap - pos) {
			pos = cap - 1u;
			break;
		}
		pos += (size_t)n;
	}
	if (pos == 0)
		snprintf(buf, cap, "-");
}

static void format_exec_jflags(uint8_t flags, char *buf, size_t cap)
{
	size_t pos = 0;
	static const struct {
		uint8_t bit;
		const char *name;
	} bits[] = {
		{VK_EXEC_JFLAG_MIRROR_SYNC, "mirror_sync"},
		{VK_EXEC_JFLAG_MIRROR_DRAIN, "mirror_drain"},
		{VK_EXEC_JFLAG_FULL_VM, "full_vm"},
		{VK_EXEC_JFLAG_OTHER_BUSY, "other_busy"},
	};
	for (size_t k = 0; k < sizeof(bits) / sizeof(bits[0]); k++) {
		if (!(flags & bits[k].bit))
			continue;
		int n = snprintf(buf + pos, cap - pos, "%s%s", pos ? "," : "", bits[k].name);
		if (n < 0 || (size_t)n >= cap - pos) {
			pos = cap - 1u;
			break;
		}
		pos += (size_t)n;
	}
	if (pos == 0)
		snprintf(buf, cap, "-");
}

static void vm_journal_va(struct vk_vm *vm, enum vk_va_op op, uint64_t va, uint64_t size,
                          uint64_t bo_offset, uint32_t bo_id, uint8_t gart_kind, uint8_t pte_kind,
                          uint8_t flags)
{
	const uint64_t seq = ++vm->va_journal_seq;
	vm->va_journal[(seq - 1u) % VK_VA_JOURNAL_CAP] = (struct vk_va_journal_entry){
		.ts_ns = macnvd_vk_now_ns(),
		.seq = seq,
		.va = va,
		.size = size,
		.bo_offset = bo_offset,
		.bo_id = bo_id,
		.op = (uint8_t)op,
		.gart_kind = gart_kind,
		.pte_kind = pte_kind,
		.flags = flags,
	};
}

static void vm_journal_exec(struct vk_vm *vm, uint64_t now_ns, const struct vk_chan *ch,
                            uint32_t npushes, uint32_t nreq_ranges, uint32_t nmirror_runs,
                            uint64_t mirror_copied_bytes, const struct macnv_vk_push *hw_pushes,
                            uint8_t flags)
{
	const uint64_t seq = ++vm->exec_journal_seq;
	vm->exec_journal[(seq - 1u) % VK_EXEC_JOURNAL_CAP] = (struct vk_exec_journal_entry){
		.ts_ns = now_ns ? now_ns : macnvd_vk_now_ns(),
		.seq = seq,
		.first_push_va = (npushes > 0 && hw_pushes) ? hw_pushes[0].va : 0ull,
		.mirror_copied_bytes = mirror_copied_bytes,
		.chan_id = ch->id,
		.engine_mask = ch->engines,
		.npushes = npushes,
		.nreq_ranges = nreq_ranges,
		.nmirror_runs = nmirror_runs,
		.first_push_bytes = (npushes > 0 && hw_pushes) ? hw_pushes[0].size_bytes : 0u,
		.flags = flags,
	};
}

static const char *vk_va_region_name(const struct macnvd_vk_device *vk, uint64_t va)
{
	const uint64_t va_start = vk->va_start ? vk->va_start : (4ull << 20);
	const uint64_t va_end = vk->va_end ? vk->va_end : (1ull << 39);
	const uint64_t replay_start = 1ull << 38; /* 256 GiB */

	if (va < va_start)
		return "NULL/LOW";
	if (va < MACNV_VK_MIRROR_VA_START)
		return "VRAM";
	if (va < MACNV_VK_MIRROR_VA_END)
		return "MIRROR_GART";
	if (va < VK_MIRROR_VRAM_START)
		return "GART";
	if (va < VK_MIRROR_VRAM_END)
		return "MIRROR_VRAM_ALIAS";
	if (va >= replay_start && va < va_end)
		return "REPLAY";
	return "OTHER";
}

static const struct vk_range *rt_find_hit(const struct vk_range *n, uint64_t va)
{
	if (!n || n->max_end <= va)
		return NULL;
	const struct vk_range *l = rt_find_hit(n->kid[0], va);
	if (l)
		return l;
	if (n->va > va)
		return NULL;
	if (rt_end(n) > va)
		return n;
	return rt_find_hit(n->kid[1], va);
}

static void rt_nearest_below(const struct vk_range *n, uint64_t va, const struct vk_range **best,
                             uint64_t *best_end)
{
	if (!n)
		return;
	if (n->va < va) {
		if (n->kid[1] && (!*best || n->kid[1]->max_end > *best_end))
			rt_nearest_below(n->kid[1], va, best, best_end);
		const uint64_t end = rt_end(n);
		if (end <= va && (!*best || end > *best_end)) {
			*best = n;
			*best_end = end;
		}
	}
	if (n->kid[0] && (!*best || n->kid[0]->max_end > *best_end))
		rt_nearest_below(n->kid[0], va, best, best_end);
}

static const struct vk_range *rt_nearest_above(const struct vk_range *n, uint64_t va)
{
	const struct vk_range *above = NULL;
	while (n) {
		if (n->va > va) {
			above = n;
			n = n->kid[0];
		} else {
			n = n->kid[1];
		}
	}
	return above;
}

bool macnvd_vk_va_range_near(uint64_t range_va, uint64_t range_size, uint64_t va)
{
	if (range_size == 0)
		return false;
	const uint64_t lo = va > 0x10000ull ? va - 0x10000ull : 0ull;
	const uint64_t hi = va <= UINT64_MAX - 0x10000ull ? va + 0x10000ull : UINT64_MAX;
	const uint64_t e_end =
		range_size <= UINT64_MAX - range_va ? range_va + range_size : UINT64_MAX;
	return range_va <= hi && e_end >= lo;
}

static bool journal_entry_near_va(const struct vk_va_journal_entry *e, uint64_t va)
{
	if (e->op == VK_VA_OP_BO_FREE)
		return false;
	return macnvd_vk_va_range_near(e->va, e->size, va);
}

static void print_va_journal_line(const char *prefix, const struct vk_va_journal_entry *e)
{
	char fbuf[64];
	format_va_jflags(e->flags, fbuf, sizeof(fbuf));
	if (e->op == VK_VA_OP_BO_FREE) {
		const char *kind = (e->flags & VK_VA_JFLAG_GART)
		                           ? gart_kind_name((enum vk_gart_kind)e->gart_kind)
		                           : "vram";
		fprintf(stderr,
		        "[macnvd-vk] FAULT %s seq=%llu ts_ms=%llu %s bo=%u size=%#llx kind=%s "
		        "flags=%s\n",
		        prefix, (unsigned long long)e->seq,
		        (unsigned long long)(e->ts_ns / 1000000ull), va_op_name(e->op), e->bo_id,
		        (unsigned long long)e->size, kind, fbuf);
	} else {
		fprintf(stderr,
		        "[macnvd-vk] FAULT %s seq=%llu ts_ms=%llu %s va=%#llx+%#llx bo=%u "
		        "bo_off=%#llx pte_kind=%#x gart_kind=%s flags=%s\n",
		        prefix, (unsigned long long)e->seq,
		        (unsigned long long)(e->ts_ns / 1000000ull), va_op_name(e->op),
		        (unsigned long long)e->va, (unsigned long long)e->size, e->bo_id,
		        (unsigned long long)e->bo_offset, (unsigned)e->pte_kind,
		        (e->flags & VK_VA_JFLAG_GART)
		                ? gart_kind_name((enum vk_gart_kind)e->gart_kind)
		                : "-",
		        fbuf);
	}
}

static void vm_dump_fault_va(const struct macnvd_vk_device *vk, const struct vk_vm *vm,
                             const char *label, uint64_t va, bool has_type, uint32_t fault_type,
                             uint32_t access_type)
{
	const char *region = vk_va_region_name(vk, va);
	if (has_type) {
		if (access_type == MACNVD_VK_FAULT_ACCESS_UNKNOWN) {
			fprintf(stderr,
			        "[macnvd-vk] FAULT   %s va=%#018llx region=%s type=0x%x "
			        "access=n/a\n",
			        label, (unsigned long long)va, region, fault_type);
		} else {
			fprintf(stderr,
			        "[macnvd-vk] FAULT   %s va=%#018llx region=%s type=0x%x "
			        "access=0x%x\n",
			        label, (unsigned long long)va, region, fault_type, access_type);
		}
	} else {
		fprintf(stderr, "[macnvd-vk] FAULT   %s va=%#018llx region=%s\n", label,
		        (unsigned long long)va, region);
	}

	const struct vk_range *hit = rt_find_hit(vm->ranges, va);
	if (hit) {
		const struct vk_bo *bo = hit->bo;
		const char *bkind =
			bo ? (bo->gart ? gart_kind_name(bo_gart_kind(bo)) : "vram") : "unknown";
		fprintf(stderr,
		        "[macnvd-vk] FAULT     LIVE RANGE [%#llx, %#llx) bo=%u size=%llu (%#llx) "
		        "kind=%s off=%#llx\n",
		        (unsigned long long)hit->va, (unsigned long long)rt_end(hit),
		        bo ? bo->id : 0u, (unsigned long long)hit->size,
		        (unsigned long long)hit->size, bkind, (unsigned long long)(va - hit->va));
	} else {
		const struct vk_range *below = NULL;
		uint64_t below_end = 0;
		rt_nearest_below(vm->ranges, va, &below, &below_end);
		const struct vk_range *above = rt_nearest_above(vm->ranges, va);
		char bbuf[128], abuf[128];
		if (below) {
			snprintf(bbuf, sizeof(bbuf), "[%#llx,%#llx) bo=%u +%lluB",
			         (unsigned long long)below->va, (unsigned long long)below_end,
			         below->bo ? below->bo->id : 0u,
			         (unsigned long long)(va - below_end));
		} else {
			snprintf(bbuf, sizeof(bbuf), "none");
		}
		if (above) {
			snprintf(abuf, sizeof(abuf), "[%#llx,%#llx) bo=%u -%lluB",
			         (unsigned long long)above->va, (unsigned long long)rt_end(above),
			         above->bo ? above->bo->id : 0u,
			         (unsigned long long)(above->va - va));
		} else {
			snprintf(abuf, sizeof(abuf), "none");
		}
		fprintf(stderr,
		        "[macnvd-vk] FAULT     UNMAPPED in live ranges (below=%s above=%s)\n", bbuf,
		        abuf);
	}

	const bool is_mirror_alias = va >= VK_MIRROR_VRAM_START && va < VK_MIRROR_VRAM_END;
	uint64_t canon = 0;
	if (is_mirror_alias) {
		canon = va - MACNV_VK_MIRROR_VA_OFFSET;
		const struct vk_range *chit = rt_find_hit(vm->ranges, canon);
		const struct vk_mirror_map *mhit = NULL;
		for (uint32_t mi = 0; mi < vm->nmirrors; mi++) {
			const struct vk_mirror_map *mm = &vm->mirrors[mi];
			if (canon >= mm->va && canon < mm->va + mm->size) {
				mhit = mm;
				break;
			}
		}
		char rbuf[128], mbuf[128];
		if (chit) {
			snprintf(rbuf, sizeof(rbuf), "LIVE [%#llx,%#llx) bo=%u",
			         (unsigned long long)chit->va, (unsigned long long)rt_end(chit),
			         chit->bo ? chit->bo->id : 0u);
		} else {
			snprintf(rbuf, sizeof(rbuf), "UNMAPPED");
		}
		if (mhit) {
			snprintf(mbuf, sizeof(mbuf), "MIRROR [%#llx,%#llx) bo=%u bo_off=%#llx",
			         (unsigned long long)mhit->va,
			         (unsigned long long)(mhit->va + mhit->size),
			         mhit->bo ? mhit->bo->id : 0u, (unsigned long long)mhit->bo_offset);
		} else {
			snprintf(mbuf, sizeof(mbuf), "NONE");
		}
		fprintf(stderr,
		        "[macnvd-vk] FAULT     MIRROR_VRAM_ALIAS canonical=%#018llx: range=%s "
		        "mirror=%s\n",
		        (unsigned long long)canon, rbuf, mbuf);
	}

	const uint64_t jcnt =
		vm->va_journal_seq < VK_VA_JOURNAL_CAP ? vm->va_journal_seq : VK_VA_JOURNAL_CAP;
	uint32_t matched = 0;
	for (uint64_t k = 0; k < jcnt && matched < 8u; k++) {
		const uint64_t jseq = vm->va_journal_seq - k;
		const struct vk_va_journal_entry *e =
			&vm->va_journal[(jseq - 1u) % VK_VA_JOURNAL_CAP];
		if (!journal_entry_near_va(e, va) &&
		    !(is_mirror_alias && journal_entry_near_va(e, canon)))
			continue;
		char pfx[32];
		snprintf(pfx, sizeof(pfx), "    match#%u:", ++matched);
		print_va_journal_line(pfx, e);
	}
}

static void vm_dump_fault_report(const struct macnvd_vk_device *vk, struct vk_vm *vm)
{
	if (!vm || vm->fault_dumped)
		return;
	vm->fault_dumped = true;

	fprintf(stderr, "[macnvd-vk] FAULT vm=%u owner=%llu pid=%d chans=%u ranges=%u mirrors=%u\n",
	        vm->id, (unsigned long long)vm->owner_id, (int)vm->owner_pid, vm->nchans,
	        vm->nranges, vm->nmirrors);

	struct macnvd_vk_fault_info fi;
	memset(&fi, 0, sizeof(fi));
	const bool have_fi = vk->ops->vm_fault_info &&
	                     vk->ops->vm_fault_info(vk->ops->ctx, vm->drv, &fi) && fi.valid;
	if (have_fi) {
		if (fi.rc_have) {
			fprintf(stderr,
			        "[macnvd-vk] FAULT hw: chan=%#x chid=%u rc_engine=%#x rc_scope=%u "
			        "engines=%#x info32=%#x info16=%#x fence=%llu retired=%llu "
			        "mmu_valid=%u mmu_word=%#x mmu_count=%u sm_errs=%u\n",
			        fi.rm_channel, fi.rc_chid, fi.rc_engine_type, fi.rc_scope,
			        fi.engine_mask, fi.notifier_info32, fi.notifier_info16,
			        (unsigned long long)fi.fence_seq,
			        (unsigned long long)fi.retired_seq, fi.mmu_fault_valid,
			        fi.mmu_fault_word, fi.mmu_count, fi.sm_error_count);
		} else {
			fprintf(stderr,
			        "[macnvd-vk] FAULT hw: chan=%#x engines=%#x info32=%#x info16=%#x "
			        "fence=%llu retired=%llu mmu_valid=%u mmu_word=%#x mmu_count=%u "
			        "sm_errs=%u\n",
			        fi.rm_channel, fi.engine_mask, fi.notifier_info32,
			        fi.notifier_info16, (unsigned long long)fi.fence_seq,
			        (unsigned long long)fi.retired_seq, fi.mmu_fault_valid,
			        fi.mmu_fault_word, fi.mmu_count, fi.sm_error_count);
		}
		if (fi.sm_error_count > 0) {
			fprintf(stderr,
			        "[macnvd-vk] FAULT sm: count=%u sm_id=%u global_esr=%#x "
			        "warp_esr=%#x warp_pc=%#llx esr_addr=%#llx\n",
			        fi.sm_error_count, fi.sm_id, fi.sm_global_esr, fi.sm_warp_esr,
			        (unsigned long long)fi.sm_warp_pc,
			        (unsigned long long)fi.sm_esr_addr);
		}
		const uint32_t mcnt = fi.mmu_count < MACNVD_VK_FAULT_MAX_ENTRIES
		                              ? fi.mmu_count
		                              : MACNVD_VK_FAULT_MAX_ENTRIES;
		for (uint32_t mi = 0; mi < mcnt; mi++) {
			vm_dump_fault_va(vk, vm, "mmu", fi.mmu_entries[mi].va, true,
			                 fi.mmu_entries[mi].fault_type,
			                 fi.mmu_entries[mi].access_type);
		}
		if (fi.sm_error_count > 0 && fi.sm_esr_addr != 0) {
			bool dup = false;
			for (uint32_t mi = 0; mi < mcnt; mi++) {
				if (fi.mmu_entries[mi].va == fi.sm_esr_addr) {
					dup = true;
					break;
				}
			}
			if (!dup)
				vm_dump_fault_va(vk, vm, "sm_esr_addr", fi.sm_esr_addr, false, 0,
				                 0);
		}
	}

	const uint64_t va_avail =
		vm->va_journal_seq < VK_VA_JOURNAL_CAP ? vm->va_journal_seq : VK_VA_JOURNAL_CAP;
	const uint64_t va_show = va_avail < 16u ? va_avail : 16u;
	fprintf(stderr, "[macnvd-vk] FAULT   recent VA ops (%llu of %llu total, newest-first):\n",
	        (unsigned long long)va_show, (unsigned long long)vm->va_journal_seq);
	for (uint64_t k = 0; k < va_show; k++) {
		const uint64_t jseq = vm->va_journal_seq - k;
		const struct vk_va_journal_entry *e =
			&vm->va_journal[(jseq - 1u) % VK_VA_JOURNAL_CAP];
		print_va_journal_line("   va:", e);
	}

	const uint64_t ex_avail = vm->exec_journal_seq < VK_EXEC_JOURNAL_CAP ? vm->exec_journal_seq
	                                                                     : VK_EXEC_JOURNAL_CAP;
	const uint64_t ex_show = ex_avail < 16u ? ex_avail : 16u;
	fprintf(stderr, "[macnvd-vk] FAULT   recent execs (%llu of %llu total, newest-first):\n",
	        (unsigned long long)ex_show, (unsigned long long)vm->exec_journal_seq);
	for (uint64_t k = 0; k < ex_show; k++) {
		const uint64_t eseq = vm->exec_journal_seq - k;
		const struct vk_exec_journal_entry *e =
			&vm->exec_journal[(eseq - 1u) % VK_EXEC_JOURNAL_CAP];
		char eflags[64];
		format_exec_jflags(e->flags, eflags, sizeof(eflags));
		fprintf(stderr,
		        "[macnvd-vk] FAULT     exec: seq=%llu ts_ms=%llu chan=%u engines=%#x "
		        "pushes=%u req_ranges=%u mirror_runs=%u mirror_bytes=%llu "
		        "first_push=%#llx+%u flags=%s\n",
		        (unsigned long long)e->seq, (unsigned long long)(e->ts_ns / 1000000ull),
		        e->chan_id, e->engine_mask, e->npushes, e->nreq_ranges, e->nmirror_runs,
		        (unsigned long long)e->mirror_copied_bytes,
		        (unsigned long long)e->first_push_va, e->first_push_bytes, eflags);
	}
	fflush(stderr);
}

/* How long a vm_faulted answer is reused. A fault is noticed within this, and a faulted channel
 * that is closed stops failing waits within it. */
#define VK_FAULT_RECHECK_NS 10000000ull

/* Whether the driver reports vm faulted. now_ns is macnvd_vk_now_ns() time; the driver is asked
 * at most once per VK_FAULT_RECHECK_NS per VM, the cached answer serving in between. refresh
 * false never asks: it returns the cached answer (false before the first check). */
static bool vm_is_faulted(const struct macnvd_vk_device *vk, struct vk_vm *vm, uint64_t now_ns,
                          bool refresh)
{
	if (!vk->ops->vm_faulted)
		return false;
	if (refresh && (!vm->fault_checked || now_ns < vm->last_fault_check_ns ||
	                now_ns - vm->last_fault_check_ns >= VK_FAULT_RECHECK_NS)) {
		vm->faulted = vk->ops->vm_faulted(vk->ops->ctx, vm->drv);
		vm->fault_checked = true;
		vm->last_fault_check_ns = now_ns;
	}
	if (vm->faulted && !vm->fault_dumped)
		vm_dump_fault_report(vk, vm);
	return vm->faulted;
}

/* Force an unthrottled fault check (e.g. after submit returned -EIO) so the first-fault dump runs
 * immediately before the client disconnects and tears down the VM. */
static void vm_check_fault_now(const struct macnvd_vk_device *vk, struct vk_vm *vm, uint64_t now_ns)
{
	if (!vm)
		return;
	vm->fault_checked = false;
	(void)vm_is_faulted(vk, vm, now_ns, true);
}

/*
 * Whether w can no longer complete because of a VM fault. Only entries not yet reached count: an
 * ALL wait fails once any of them sits on a faulted VM, an ANY wait only when every one does.
 */
static bool wait_faulted(const struct macnvd_vk_device *vk, const struct vk_wait *w,
                         uint64_t now_ns, bool refresh)
{
	const bool any = (w->flags & MACNV_VK_WAIT_ANY) != 0;
	bool unmet = false;

	if (!vk->ops->vm_faulted)
		return false;
	for (uint32_t i = 0; i < w->count; i++) {
		if (sync_reached(vk, w->e[i].sync, w->e[i].value))
			continue;
		unmet = true;
		const bool faulted = vm_is_faulted(vk, w->e[i].sync->vm, now_ns, refresh);

		if (faulted && !any)
			return true;
		if (!faulted && any)
			return false;
	}
	return any && unmet;
}

/* A wait that saw a fault may still have been satisfied since: that wins. */
static int32_t wait_fault_status(const struct macnvd_vk_device *vk, const struct vk_wait *w)
{
	return wait_satisfied(vk, w) ? 0 : -MACNV_LX_EIO;
}

/* Answer every pending wait of the client that is satisfied, faulted or past its deadline,
 * oldest first. */
static void answer_waits(struct macnvd_vk_client *c, uint64_t now_ns)
{
	for (struct vk_wait **pp = &c->waits; *pp;) {
		struct vk_wait *w = *pp;
		int32_t status;

		if (wait_satisfied(c->vk, w))
			status = 0;
		else if (wait_faulted(c->vk, w, now_ns, true))
			status = wait_fault_status(c->vk, w);
		else if (now_ns >= w->deadline_ns)
			status = -MACNV_LX_ETIME;
		else {
			pp = &w->next;
			continue;
		}
		deferred_reply(c, MACNV_OP_VK_SYNC_WAIT, w->req_id, status);
		wait_free(c, wait_unlink(c, pp));
	}
}

static bool wait_names(const struct vk_wait *w, struct vk_sync *const *syncs, uint32_t n)
{
	for (uint32_t i = 0; i < w->count; i++) {
		for (uint32_t k = 0; k < n; k++) {
			if (w->e[i].sync == syncs[k])
				return true;
		}
	}
	return false;
}

/*
 * Work that was to signal syncs failed. Answer matching waits now, but a timeline may
 * already have reached the requested value. Count only waits that received the error.
 */
static uint32_t fail_waits(struct macnvd_vk_client *c, struct vk_sync *const *syncs, uint32_t n,
                           int32_t err)
{
	uint32_t failed = 0;

	for (struct vk_wait **pp = &c->waits; *pp;) {
		if (!wait_names(*pp, syncs, n)) {
			pp = &(*pp)->next;
			continue;
		}
		struct vk_wait *w = wait_unlink(c, pp);
		const int32_t status = wait_satisfied(c->vk, w) ? 0 : err;
		deferred_reply(c, MACNV_OP_VK_SYNC_WAIT, w->req_id, status);
		if (status != 0)
			failed++;
		wait_free(c, w);
	}
	return failed;
}

/* Latch an error only if neither a pending wait nor the work's own reply reports it. */
static void report_failure(struct macnvd_vk_client *c, struct vk_sync *const *signals, uint32_t n,
                           bool reply, int32_t err)
{
	if (fail_waits(c, signals, n, err) == 0 && !reply)
		latch(c, err);
}

/* ------------------------------------------------------------------------- */
/* VM_BIND                                                                   */
/* ------------------------------------------------------------------------- */

/* Everything about a bind that can be known before it runs, checked for every op before the
 * first one runs, so a queued bind fails only if the driver or a resource limit does. */
static int bind_check(const struct vk_req *r, struct vk_vm *v,
                      const struct macnv_vk_vm_bind_view *b)
{
	const struct macnvd_vk_device *vk = r->vk;

	for (uint32_t i = 0; i < b->hdr.nops; i++) {
		const struct macnv_vk_bind_op *op = &b->ops[i];

		if (op->va < vk->va_start || op->va > vk->va_end || op->range > vk->va_end - op->va)
			return -MACNV_LX_EINVAL;
		/* [192, 224) GiB is the daemon-managed twin VRAM mirror window. */
		if (range_overlaps(op->va, op->range, VK_MIRROR_VRAM_START, VK_MIRROR_VRAM_END))
			return -MACNV_LX_EINVAL;
		if (op->op == MACNV_VK_BIND_MAP) {
			const struct vk_bo *bo = idmap_get(&r->c->bos, op->bo_id);

			if (!vk->depth_kinds && op->pte_kind != MACNV_VK_PTE_KIND_PITCH &&
			    op->pte_kind != MACNV_VK_PTE_KIND_GENERIC)
				return -MACNV_LX_EINVAL;
			if (!bo || bo->vm != v || op->bo_offset > bo->size ||
			    op->range > bo->size - op->bo_offset)
				return -MACNV_LX_EINVAL;
			if (bo->mirrored) {
				if (!range_inside(op->va, op->range, MACNV_VK_MIRROR_VA_START,
				                  MACNV_VK_MIRROR_VA_END) ||
				    op->pte_kind != MACNV_VK_PTE_KIND_PITCH ||
				    op->va + MACNV_VK_MIRROR_VA_OFFSET > vk->va_end ||
				    op->range > vk->va_end - (op->va + MACNV_VK_MIRROR_VA_OFFSET))
					return -MACNV_LX_EINVAL;
			} else if (range_overlaps(op->va, op->range, MACNV_VK_MIRROR_VA_START,
			                          MACNV_VK_MIRROR_VA_END)) {
				return -MACNV_LX_EINVAL;
			}
		} else if (op->op == MACNV_VK_BIND_MAP_SPARSE &&
		           range_overlaps(op->va, op->range, MACNV_VK_MIRROR_VA_START,
		                          MACNV_VK_MIRROR_VA_END)) {
			return -MACNV_LX_EINVAL;
		}
	}
	for (uint32_t i = 0; i < b->hdr.nwaits; i++) {
		if (!find_sync(r->c, b->waits[i].sync_id, v))
			return -MACNV_LX_EINVAL;
	}
	for (uint32_t i = 0; i < b->hdr.nsignals; i++) {
		if (!find_sync(r->c, b->signals[i].sync_id, v))
			return -MACNV_LX_EINVAL;
	}
	return 0;
}

static int bind_one(struct macnvd_vk_client *c, struct vk_vm *v, const struct macnv_vk_bind_op *op,
                    bool deferred)
{
	const struct macnvd_vk_ops *ops = c->vk->ops;
	const bool map = op->op == MACNV_VK_BIND_MAP;
	struct vk_bo *bo = map ? idmap_get(&c->bos, op->bo_id) : NULL;
	const bool mirror_map = bo != NULL && bo->mirrored;
	const bool mirror_unmap =
		op->op == MACNV_VK_BIND_UNMAP &&
		range_overlaps(op->va, op->range, MACNV_VK_MIRROR_VA_START, MACNV_VK_MIRROR_VA_END);
	int rc = ranges_reserve(v, rt_count_containing(v->ranges, op->va, op->va + op->range) +
	                                   (map ? 1u : 0u));

	if (rc != 0)
		return rc;
	if ((mirror_map || mirror_unmap) && (rc = mirrors_reserve(v, 2u)) != 0)
		return rc;
	if (op->op == MACNV_VK_BIND_UNMAP) {
		rc = ops->unmap(ops->ctx, v->drv, op->va, op->range);
		if (rc == 0 && mirror_unmap) {
			const uint64_t m_lo = op->va > MACNV_VK_MIRROR_VA_START
			                              ? op->va
			                              : MACNV_VK_MIRROR_VA_START;
			const uint64_t op_end = op->va + op->range;
			const uint64_t m_hi =
				op_end < MACNV_VK_MIRROR_VA_END ? op_end : MACNV_VK_MIRROR_VA_END;
			/* Primary GART VA is unmapped now: stop scanning it even if twin unmap fails. */
			mirrors_remove(v, m_lo, m_hi - m_lo);
			rc = ops->unmap(ops->ctx, v->drv, m_lo + MACNV_VK_MIRROR_VA_OFFSET,
			                m_hi - m_lo);
		}
	} else if (op->op == MACNV_VK_BIND_MAP_SPARSE) {
		rc = ops->map_sparse(ops->ctx, v->drv, op->va, op->range);
	} else if (mirror_map) {
		rc = ops->map_gart(ops->ctx, v->drv, op->va, op->range, bo->drv, op->bo_offset,
		                   op->pte_kind, false);
		if (rc == 0) {
			rc = ops->map_vram(ops->ctx, v->drv, op->va + MACNV_VK_MIRROR_VA_OFFSET,
			                   op->range, bo->mirror_drv, op->bo_offset, op->pte_kind);
			if (rc != 0) {
				int urc = ops->unmap(ops->ctx, v->drv, op->va, op->range);
				ranges_remove(v, op->va, op->range);
				mirrors_remove(v, op->va, op->range);
				if (urc != 0)
					ranges_add(v, op->va, op->range, bo);
				return rc;
			}
		}
	} else if (bo->gart) {
		rc = ops->map_gart(ops->ctx, v->drv, op->va, op->range, bo->drv, op->bo_offset,
		                   op->pte_kind, bo->uncached);
	} else {
		rc = ops->map_vram(ops->ctx, v->drv, op->va, op->range, bo->drv, op->bo_offset,
		                   op->pte_kind);
	}

	if (rc == 0) {
		ranges_remove(v, op->va, op->range);
		if (bo)
			ranges_add(v, op->va, op->range, bo);
		if (mirror_map) {
			mirrors_remove(v, op->va, op->range);
			mirrors_add(v, op->va, op->range, bo, op->bo_offset);
		}
		const uint8_t dflag = deferred ? VK_VA_JFLAG_DEFERRED : 0u;
		if (op->op == MACNV_VK_BIND_UNMAP) {
			vm_journal_va(
				v, VK_VA_OP_UNMAP, op->va, op->range, 0, 0, 0, 0,
				(uint8_t)(dflag | (mirror_unmap ? VK_VA_JFLAG_MIRRORED : 0u)));
		} else if (op->op == MACNV_VK_BIND_MAP_SPARSE) {
			vm_journal_va(v, VK_VA_OP_MAP_SPARSE, op->va, op->range, 0, 0, 0, 0, dflag);
		} else if (bo && bo->gart) {
			const uint8_t gf = (uint8_t)(dflag | VK_VA_JFLAG_GART |
			                             (bo->uncached ? VK_VA_JFLAG_UNCACHED : 0u) |
			                             (bo->mirrored ? VK_VA_JFLAG_MIRRORED : 0u));
			vm_journal_va(v, VK_VA_OP_MAP_GART, op->va, op->range, op->bo_offset,
			              bo->id, (uint8_t)bo_gart_kind(bo), op->pte_kind, gf);
		} else if (bo) {
			vm_journal_va(v, VK_VA_OP_MAP_VRAM, op->va, op->range, op->bo_offset,
			              bo->id, 0, op->pte_kind, dflag);
		}
	} else if (rc != -MACNV_LX_EINVAL && bo) {
		/* the BO's pages may be in the tables now: it stays recorded as mapped there */
		ranges_add(v, op->va, op->range, bo);
	}
	return rc;
}

/* Run the ops in order, stopping at the first failure (the earlier ones stay applied); the
 * signals go up only if all succeed. */
static int bind_run(struct macnvd_vk_client *c, struct vk_vm *v, const struct macnv_vk_bind_op *ops,
                    uint32_t nops, const struct macnv_vk_sync_op *signals, uint32_t nsignals,
                    bool deferred)
{
	for (uint32_t i = 0; i < nops; i++) {
		int rc = bind_one(c, v, &ops[i], deferred);

		if (rc != 0)
			return rc;
	}
	for (uint32_t i = 0; i < nsignals; i++)
		sync_raise(c->vk, find_sync(c, signals[i].sync_id, v), signals[i].value);
	return 0;
}

/* Take (delta +1) or drop (-1) the references a queued bind holds. */
static void job_refs(struct macnvd_vk_client *c, const struct vk_job *j, int delta)
{
	for (uint32_t i = 0; i < j->nops; i++) {
		if (j->ops[i].op == MACNV_VK_BIND_MAP) {
			struct vk_bo *bo = idmap_get(&c->bos, j->ops[i].bo_id);

			bo->bind_refs = (uint32_t)((int64_t)bo->bind_refs + delta);
		}
	}
	for (uint32_t i = 0; i < j->nwaits; i++) {
		struct vk_sync *s = idmap_get(&c->syncs, j->waits[i].sync_id);

		s->refs = (uint32_t)((int64_t)s->refs + delta);
	}
	for (uint32_t i = 0; i < j->nsignals; i++) {
		struct vk_sync *s = idmap_get(&c->syncs, j->signals[i].sync_id);

		s->refs = (uint32_t)((int64_t)s->refs + delta);
	}
}

static int job_queue(struct macnvd_vk_client *c, struct vk_vm *v,
                     const struct macnv_vk_vm_bind_view *b, uint32_t req_id, bool reply)
{
	const size_t ops_len = (size_t)b->hdr.nops * sizeof(*b->ops);
	const size_t waits_len = (size_t)b->hdr.nwaits * sizeof(*b->waits);
	const size_t sig_len = (size_t)b->hdr.nsignals * sizeof(*b->signals);
	struct vk_job *j;

	if (c->njobs >= MACNV_VK_MAX_PENDING_BINDS)
		return -MACNV_LX_ENOSPC;
	j = malloc(sizeof(*j) + ops_len + waits_len + sig_len);
	if (!j)
		return -MACNV_LX_ENOMEM;
	j->next = NULL;
	j->req_id = req_id;
	j->reply = reply;
	j->nops = b->hdr.nops;
	j->nwaits = b->hdr.nwaits;
	j->nsignals = b->hdr.nsignals;
	j->ops = (struct macnv_vk_bind_op *)(j + 1);
	j->waits = (struct macnv_vk_sync_op *)((uint8_t *)j->ops + ops_len);
	j->signals = (struct macnv_vk_sync_op *)((uint8_t *)j->waits + waits_len);
	if (ops_len)
		memcpy(j->ops, b->ops, ops_len);
	if (waits_len)
		memcpy(j->waits, b->waits, waits_len);
	if (sig_len)
		memcpy(j->signals, b->signals, sig_len);
	job_refs(c, j, +1);
	if (v->tail)
		v->tail->next = j;
	else
		v->head = j;
	v->tail = j;
	c->njobs++;
	c->vk->npending++;
	return 0;
}

/* Unlink a queued bind from VM v and drop its references; the caller frees it. */
static struct vk_job *job_unlink(struct macnvd_vk_client *c, struct vk_vm *v, struct vk_job **pp,
                                 struct vk_job *prev)
{
	struct vk_job *j = *pp;

	job_refs(c, j, -1);
	*pp = j->next;
	if (v->tail == j)
		v->tail = prev;
	c->njobs--;
	c->vk->npending--;
	return j;
}

static struct vk_job *job_pop(struct macnvd_vk_client *c, struct vk_vm *v)
{
	return job_unlink(c, v, &v->head, NULL);
}

static bool rt_has_busy_mirror(const struct vk_range *n, uint64_t va, uint64_t end)
{
	if (!n || n->max_end <= va)
		return false;
	if (rt_has_busy_mirror(n->kid[0], va, end))
		return true;
	if (n->va >= end)
		return false;
	if (rt_end(n) > va && n->bo->mirrored && n->bo->mirror_refs > 0)
		return true;
	return rt_has_busy_mirror(n->kid[1], va, end);
}

static bool mirrors_has_busy(const struct vk_vm *v, uint64_t va, uint64_t end)
{
	for (uint32_t i = 0; i < v->nmirrors; i++) {
		const struct vk_mirror_map *m = &v->mirrors[i];
		if (m->va < end && m->va + m->size > va && m->bo->mirror_refs > 0)
			return true;
	}
	return false;
}

static bool bind_mirror_busy(const struct macnvd_vk_client *c, struct vk_vm *v,
                             const struct macnv_vk_bind_op *ops, uint32_t nops)
{
	bool any_mirror_op = false;
	for (uint32_t i = 0; i < nops; i++) {
		if (range_overlaps(ops[i].va, ops[i].range, MACNV_VK_MIRROR_VA_START,
		                   MACNV_VK_MIRROR_VA_END)) {
			any_mirror_op = true;
			break;
		}
	}
	if (!any_mirror_op)
		return false;
	vm_refresh_mirror_pins(c, v);
	for (uint32_t i = 0; i < nops; i++) {
		const struct macnv_vk_bind_op *op = &ops[i];
		if (!range_overlaps(op->va, op->range, MACNV_VK_MIRROR_VA_START,
		                    MACNV_VK_MIRROR_VA_END))
			continue;
		const uint64_t end = op->va + op->range;
		if (mirrors_has_busy(v, op->va, end) || rt_has_busy_mirror(v->ranges, op->va, end))
			return true;
	}
	return false;
}

static bool job_waits_ready(const struct macnvd_vk_client *c, const struct vk_job *j)
{
	for (uint32_t i = 0; i < j->nwaits; i++) {
		if (!sync_reached(c->vk, idmap_get(&c->syncs, j->waits[i].sync_id),
		                  j->waits[i].value))
			return false;
	}
	return true;
}

static bool sync_ops_share_id(const struct macnv_vk_sync_op *a, uint32_t na,
                              const struct macnv_vk_sync_op *b, uint32_t nb)
{
	for (uint32_t i = 0; i < na; i++) {
		for (uint32_t j = 0; j < nb; j++) {
			if (a[i].sync_id == b[j].sync_id)
				return true;
		}
	}
	return false;
}

static bool bind_jobs_conflict(const struct vk_job *a, const struct macnv_vk_bind_op *b_ops,
                               uint32_t b_nops, const struct macnv_vk_sync_op *b_waits,
                               uint32_t b_nwaits, const struct macnv_vk_sync_op *b_sigs,
                               uint32_t b_nsigs)
{
	for (uint32_t i = 0; i < a->nops; i++) {
		const struct macnv_vk_bind_op *oa = &a->ops[i];
		if (oa->range == 0)
			continue;
		for (uint32_t j = 0; j < b_nops; j++) {
			const struct macnv_vk_bind_op *ob = &b_ops[j];
			if (ob->range == 0)
				continue;
			if (range_overlaps(oa->va, oa->range, ob->va, ob->va + ob->range))
				return true;
		}
	}
	return sync_ops_share_id(a->signals, a->nsignals, b_waits, b_nwaits) ||
	       sync_ops_share_id(a->signals, a->nsignals, b_sigs, b_nsigs) ||
	       sync_ops_share_id(a->waits, a->nwaits, b_sigs, b_nsigs);
}

static bool bind_conflicts_prefix(const struct vk_job *head, const struct vk_job *stop,
                                  const struct macnv_vk_bind_op *ops, uint32_t nops,
                                  const struct macnv_vk_sync_op *waits, uint32_t nwaits,
                                  const struct macnv_vk_sync_op *sigs, uint32_t nsigs)
{
	for (const struct vk_job *p = head; p != stop; p = p->next) {
		if (bind_jobs_conflict(p, ops, nops, waits, nwaits, sigs, nsigs))
			return true;
	}
	return false;
}

static bool bind_blocked_by_queue(const struct macnvd_vk_client *c, const struct vk_vm *v,
                                  const struct macnv_vk_bind_op *ops, uint32_t nops,
                                  const struct macnv_vk_sync_op *waits, uint32_t nwaits,
                                  const struct macnv_vk_sync_op *sigs, uint32_t nsigs)
{
	for (const struct vk_job *j = v->head; j; j = j->next) {
		if (!job_waits_ready(c, j))
			return true;
		if (bind_jobs_conflict(j, ops, nops, waits, nwaits, sigs, nsigs))
			return true;
	}
	return false;
}

/* Run queued binds whose waits are reached, oldest first per VM. Jobs deferred solely because of
 * in-flight mirror DMAs do not head-of-line block independent non-conflicting binds, and fail
 * with -EIO once the VM faults. Returns whether any job completed. */
static bool run_jobs(struct macnvd_vk_client *c, uint64_t now_ns)
{
	struct macnvd_vk_device *vk = c->vk;
	bool ran = false;

	for (uint32_t i = 0; i < c->nvms; i++) {
		struct vk_vm *v = c->vms[i];
		struct vk_job **pp = &v->head;
		struct vk_job *prev = NULL;

		while (*pp) {
			struct vk_job *j = *pp;
			if (!job_waits_ready(c, j))
				break;
			bool mirror_busy = bind_mirror_busy(c, v, j->ops, j->nops);
			if (mirror_busy) {
				if (!vm_is_faulted(vk, v, now_ns, true)) {
					prev = j;
					pp = &j->next;
					continue;
				}
				mirror_busy = bind_mirror_busy(c, v, j->ops, j->nops);
			}
			if (bind_conflicts_prefix(v->head, j, j->ops, j->nops, j->waits, j->nwaits,
			                          j->signals, j->nsignals)) {
				prev = j;
				pp = &j->next;
				continue;
			}
			const int rc = mirror_busy ? -MACNV_LX_EIO
			                           : bind_run(c, v, j->ops, j->nops, j->signals,
			                                      j->nsignals, true);
			if (rc != 0) {
				for (uint32_t k = 0; k < j->nsignals; k++)
					vk->failed_syncs[k] =
						find_sync(c, j->signals[k].sync_id, v);
				report_failure(c, vk->failed_syncs, j->nsignals, j->reply, rc);
			}
			if (j->reply)
				deferred_reply(c, MACNV_OP_VK_VM_BIND, j->req_id, rc);
			free(job_unlink(c, v, pp, prev));
			ran = true;
		}
	}
	return ran;
}

/* ------------------------------------------------------------------------- */
/* Queued execs and closing channels                                         */
/* ------------------------------------------------------------------------- */

/* Resolve sync ops of one VM to its semaphore slots, and the syncs to syncs_out. */
static int to_sem_ops(const struct macnvd_vk_client *c, struct vk_vm *v,
                      const struct macnv_vk_sync_op *in, uint32_t n, struct macnvd_vk_sem_op *out,
                      struct vk_sync **syncs_out)
{
	for (uint32_t i = 0; i < n; i++) {
		struct vk_sync *s = find_sync(c, in[i].sync_id, v);

		if (!s)
			return -MACNV_LX_EINVAL;
		out[i] = (struct macnvd_vk_sem_op){.slot = s->slot, .value = in[i].value};
		syncs_out[i] = s;
	}
	return 0;
}

/* Queue the exec being served (resolved into vk->sem_waits, sem_signals and exec_syncs) on its
 * channel, holding its syncs. */
static int xjob_queue(struct vk_req *r, struct vk_chan *ch, const struct macnv_vk_exec_view *x,
                      bool reply)
{
	struct macnvd_vk_device *vk = r->vk;
	struct macnvd_vk_client *c = r->c;
	const uint32_t nw = x->hdr.nwaits, np = x->hdr.npushes, ns = x->hdr.nsignals;
	const size_t ops_len = (size_t)(nw + ns) * sizeof(struct macnvd_vk_sem_op);
	const size_t push_len = (size_t)np * sizeof(struct macnv_vk_push);
	struct vk_xjob *j;

	if (c->nxjobs >= MACNV_VK_MAX_QUEUED_EXECS)
		return -MACNV_LX_ENOSPC;
	j = malloc(sizeof(*j) + ops_len + push_len + (size_t)(nw + ns) * sizeof(struct vk_sync *));
	if (!j)
		return -MACNV_LX_ENOMEM;
	j->next = NULL;
	j->req_id = r->hdr->req_id;
	j->reply = reply;
	j->drain_blk = VK_DRAIN_BLK_NONE;
	j->has_defer_retired = false;
	j->defer_retired_seq = 0;
	j->queued_ns = 0;
	j->arrival_epoch = ch->vm->next_epoch > 0 ? ch->vm->next_epoch - 1u : 0u;
	j->write_epoch_id = 0;
	j->wait_epoch_id = 0;
	j->nwaits = nw;
	j->npushes = np;
	j->nsignals = ns;
	j->waits = (struct macnvd_vk_sem_op *)(j + 1);
	j->signals = j->waits + nw;
	j->pushes = (struct macnv_vk_push *)(j->signals + ns);
	j->syncs = (struct vk_sync **)(j->pushes + np);
	if (nw)
		memcpy(j->waits, vk->sem_waits, nw * sizeof(*j->waits));
	if (ns)
		memcpy(j->signals, vk->sem_signals, ns * sizeof(*j->signals));
	if (np)
		memcpy(j->pushes, x->pushes, push_len);
	for (uint32_t i = 0; i < nw + ns; i++) {
		j->syncs[i] = vk->exec_syncs[i];
		j->syncs[i]->refs++;
	}
	if (ch->tail)
		ch->tail->next = j;
	else
		ch->head = j;
	ch->tail = j;
	c->nxjobs++;
	vk->npending++;
	return 0;
}

/* Unlink the channel's oldest queued exec and drop its references; the caller frees it. */
static struct vk_xjob *xjob_pop(struct macnvd_vk_client *c, struct vk_chan *ch)
{
	struct vk_xjob *j = ch->head;

	for (uint32_t i = 0; i < j->nwaits + j->nsignals; i++)
		j->syncs[i]->refs--;
	ch->head = j->next;
	if (!ch->head)
		ch->tail = NULL;
	c->nxjobs--;
	c->vk->npending--;
	return j;
}

/* A queued exec failed to submit or was cancelled. */
static void xjob_fail(struct macnvd_vk_client *c, const struct vk_xjob *j, int32_t err)
{
	report_failure(c, j->syncs + j->nwaits, j->nsignals, j->reply, err);
	if (j->reply)
		deferred_reply(c, MACNV_OP_VK_EXEC, j->req_id, err);
}

struct vk_va_interval {
	uint64_t lo;
	uint64_t hi;
};

/* Insert [lo, hi) into a sorted disjoint interval array, merging overlapping/adjacent entries.
 * Returns false on capacity overflow (caller falls back to full-VM scan). */
static bool vk_va_interval_union_add(struct vk_va_interval *iv, uint32_t *niv_io, uint32_t cap,
                                     uint64_t lo, uint64_t hi)
{
	if (lo >= hi)
		return true;
	uint32_t n = *niv_io;
	/* Find first interval that could overlap or lie adjacent (iv[first].hi >= lo). */
	uint32_t first = 0;
	while (first < n && iv[first].hi < lo)
		first++;
	/* Merge with all intervals starting at or before hi. */
	uint32_t last = first;
	while (last < n && iv[last].lo <= hi) {
		if (iv[last].lo < lo)
			lo = iv[last].lo;
		if (iv[last].hi > hi)
			hi = iv[last].hi;
		last++;
	}
	if (last > first) {
		iv[first].lo = lo;
		iv[first].hi = hi;
		const uint32_t removed = last - first - 1u;
		if (removed > 0) {
			memmove(&iv[first + 1u], &iv[last], (size_t)(n - last) * sizeof(*iv));
			*niv_io = n - removed;
		}
		return true;
	}
	if (n >= cap)
		return false;
	if (first < n)
		memmove(&iv[first + 1u], &iv[first], (size_t)(n - first) * sizeof(*iv));
	iv[first].lo = lo;
	iv[first].hi = hi;
	*niv_io = n + 1u;
	return true;
}

static uint32_t intersect_mirror_intervals(const struct vk_vm *v, const struct vk_va_interval *iv,
                                           uint32_t m_iv, struct vk_mirror_map *out,
                                           uint32_t max_out)
{
	uint32_t nout = 0;
	for (uint32_t i = 0; i < v->nmirrors; i++) {
		const struct vk_mirror_map *m = &v->mirrors[i];
		const uint64_t m_hi = m->va + m->size;
		for (uint32_t k = 0; k < m_iv; k++) {
			if (iv[k].hi <= m->va)
				continue;
			if (iv[k].lo >= m_hi)
				break;
			const uint64_t lo = iv[k].lo > m->va ? iv[k].lo : m->va;
			const uint64_t hi = iv[k].hi < m_hi ? iv[k].hi : m_hi;
			if (lo >= hi)
				continue;
			if (nout >= max_out)
				return UINT32_MAX;
			out[nout++] = (struct vk_mirror_map){
				.va = lo,
				.size = hi - lo,
				.bo = m->bo,
				.bo_offset = m->bo_offset + (lo - m->va),
			};
		}
	}
	return nout;
}

/* Build the disjoint intersection of merged client-requested VA ranges with v->mirrors[]. */
static uint32_t intersect_mirror_ranges(const struct vk_vm *v,
                                        const struct macnv_vk_push *req_ranges, uint32_t nranges,
                                        struct vk_mirror_map *out, uint32_t max_out)
{
	struct vk_va_interval iv[128];
	uint32_t m_iv = 0;
	if (nranges > 128u)
		return UINT32_MAX; /* caller falls back to full v->mirrors[] scan */

	for (uint32_t i = 0; i < nranges; i++) {
		const uint64_t lo = req_ranges[i].va;
		const uint64_t hi = lo + (uint64_t)req_ranges[i].size_bytes;
		if (!vk_va_interval_union_add(iv, &m_iv, 128u, lo, hi))
			return UINT32_MAX;
	}
	return intersect_mirror_intervals(v, iv, m_iv, out, max_out);
}

/* Submit one exec on ch, running transactional 128-bit page-hash mirror sync when requested.
 * Never mutates bo->page_hashes unless the driver accepts the submit (rc == 0). */
static void xjob_record_drain_block(struct macnvd_vk_device *vk, struct vk_chan *ch,
                                    struct vk_xjob *j, uint8_t blk, uint32_t wait_epoch_id,
                                    uint64_t now_ns)
{
	if (!j)
		return;
	if (blk == VK_DRAIN_BLK_NONE) {
		j->drain_blk = VK_DRAIN_BLK_NONE;
		j->wait_epoch_id = 0;
		uint64_t retired = 0;
		if (vk->ops->chan_fence &&
		    vk->ops->chan_fence(vk->ops->ctx, ch->drv, NULL, NULL, &retired)) {
			j->defer_retired_seq = retired;
			j->has_defer_retired = true;
		}
		return;
	}
	j->has_defer_retired = false;
	j->wait_epoch_id = (blk == VK_DRAIN_BLK_EPOCH) ? wait_epoch_id : 0u;
	if (j->queued_ns == 0)
		j->queued_ns = now_ns;
	if (blk == j->drain_blk)
		return;
	j->drain_blk = blk;
	if (blk == VK_DRAIN_BLK_SELF) {
		vk->mirror_stats.drain_blocked_self++;
		ch->vm->mirror_stats.drain_blocked_self++;
	} else if (blk == VK_DRAIN_BLK_SIBLING) {
		vk->mirror_stats.drain_blocked_sibling++;
		ch->vm->mirror_stats.drain_blocked_sibling++;
	} else if (blk == VK_DRAIN_BLK_WAITS) {
		vk->mirror_stats.drain_blocked_waits++;
		ch->vm->mirror_stats.drain_blocked_waits++;
	} else if (blk == VK_DRAIN_BLK_EPOCH) {
		vk->mirror_stats.epoch_foreign_blocks++;
		ch->vm->mirror_stats.epoch_foreign_blocks++;
	}
}

/* Stamp declared GPU write ranges on ch after submit succeeded (Step B after Step A commits).
 * Re-intersects against the current ch->vm->mirrors so VK_VM_BIND remaps while queued are caught. */
static void submit_exec_stamp_writes(struct macnvd_vk_device *vk, struct vk_chan *ch,
                                     struct vk_xjob *cur_job,
                                     const struct macnv_vk_push *write_ranges,
                                     uint32_t nwrite_ranges, bool write_ranges_overflow)
{
	const struct macnvd_vk_ops *ops = vk->ops;
	struct vk_vm *vm = ch->vm;
	uint32_t ep_id = 0;

	if (cur_job && cur_job->write_epoch_id != 0) {
		ep_id = cur_job->write_epoch_id;
		cur_job->write_epoch_id = 0;
	}
	if (ch->mb_write_epoch_id != 0) {
		if (ep_id == 0)
			ep_id = ch->mb_write_epoch_id;
		else if (ch->mb_write_epoch_id != ep_id)
			vm_epoch_retire_id(vm, ch->mb_write_epoch_id);
		ch->mb_write_epoch_id = 0;
	}

	if (vm->nmirrors == 0) {
		if (ep_id != 0)
			vm_epoch_retire_id(vm, ep_id);
		return;
	}

	uint64_t sub_seq = 0;
	const bool have_fence = ops->chan_fence &&
	                        ops->chan_fence(ops->ctx, ch->drv, &sub_seq, NULL, NULL) &&
	                        sub_seq > 0;
	if (!have_fence) {
		if (ep_id != 0)
			vm_epoch_retire_id(vm, ep_id);
		vm_invalidate_mirror_hashes(vm);
		return;
	}

	if (ep_id == 0) {
		ep_id = vm_epoch_alloc(vm, ch->id, sub_seq, false);
	} else {
		vm->epoch_ring[ep_id & VK_EPOCH_RING_MASK] = (struct vk_write_epoch){
			.epoch_id = ep_id,
			.chan_id = ch->id,
			.work_done_seq = sub_seq,
			.pending = false,
			.retired = false,
		};
	}

	struct vk_mirror_map sub_wmaps[128];
	uint32_t nsub = UINT32_MAX;
	if (!write_ranges_overflow && nwrite_ranges > 0)
		nsub = intersect_mirror_ranges(vm, write_ranges, nwrite_ranges, sub_wmaps, 128u);
	if (nsub == UINT32_MAX) {
		vm_invalidate_mirror_hashes(vm);
		vm_epoch_stamp_maps(vm, vm->mirrors, vm->nmirrors, ep_id, ch->id, false);
	} else {
		vm_epoch_stamp_maps(vm, sub_wmaps, nsub, ep_id, ch->id, false);
	}

	vk->mirror_stats.write_range_execs++;
	vm->mirror_stats.write_range_execs++;
}

/* Stamp a PENDING write epoch on a newly queued writer xjob (preserving any live foreign epoch). */
static void xjob_stamp_pending_writes(const struct macnvd_vk_device *vk,
                                      const struct macnvd_vk_client *c, struct vk_chan *ch,
                                      struct vk_xjob *j)
{
	if (!j || j->write_epoch_id != 0 || (ch->mb_write_epoch_id != 0 && ch->head == j) ||
	    ch->vm->nmirrors == 0)
		return;
	struct macnv_vk_push wranges[128];
	uint32_t nw = 0;
	bool ovf = false;
	for (uint32_t i = 0; i < j->npushes; i++) {
		if ((j->pushes[i].flags & MACNV_VK_PUSH_MIRROR_WRITE_RANGE) == 0)
			continue;
		if (nw < 128u)
			wranges[nw++] = j->pushes[i];
		else
			ovf = true;
	}
	if (nw == 0 && !ovf)
		return;
	if (!vm_epoch_alloc_ready(vk, c, ch->vm))
		return;
	const uint32_t ep_id = vm_epoch_alloc(ch->vm, ch->id, 0u, true);
	j->write_epoch_id = ep_id;
	struct vk_mirror_map sub_wmaps[128];
	uint32_t nsub = UINT32_MAX;
	if (!ovf)
		nsub = intersect_mirror_ranges(ch->vm, wranges, nw, sub_wmaps, 128u);
	if (nsub == UINT32_MAX)
		vm_epoch_stamp_maps(ch->vm, ch->vm->mirrors, ch->vm->nmirrors, ep_id, ch->id, true);
	else
		vm_epoch_stamp_maps(ch->vm, sub_wmaps, nsub, ep_id, ch->id, true);
}

static int submit_exec(struct macnvd_vk_client *c, struct vk_chan *ch, uint64_t now_ns,
                       struct vk_xjob *cur_job, const struct macnvd_vk_sem_op *waits,
                       uint32_t nwaits, const struct macnv_vk_push *pushes, uint32_t npushes,
                       const struct macnvd_vk_sem_op *signals, uint32_t nsignals,
                       uint8_t *drain_blk_out, uint32_t *wait_epoch_out)
{
	struct macnvd_vk_device *vk = c->vk;
	const struct macnvd_vk_ops *ops = vk->ops;
	bool want_sync = false;
	bool want_drain = false;
	uint32_t nranges = 0;
	uint32_t nwranges = 0;
	if (drain_blk_out)
		*drain_blk_out = VK_DRAIN_BLK_NONE;
	if (wait_epoch_out)
		*wait_epoch_out = 0u;

	for (uint32_t i = 0; i < npushes; i++) {
		if (pushes[i].flags & MACNV_VK_PUSH_MIRROR_RANGE) {
			nranges++;
			continue;
		}
		if (pushes[i].flags & MACNV_VK_PUSH_MIRROR_WRITE_RANGE) {
			nwranges++;
			continue;
		}
		if (pushes[i].flags & MACNV_VK_PUSH_MIRROR_SYNC)
			want_sync = true;
		if (pushes[i].flags & MACNV_VK_PUSH_MIRROR_DRAIN)
			want_drain = true;
	}
	if (want_drain)
		want_sync = true;
	if (want_sync && (ch->engines & MACNV_VK_ENGINE_COPY) == 0)
		return -MACNV_LX_EINVAL;

	/* Strip MIRROR_RANGE and MIRROR_WRITE_RANGE pseudo-pushes before forwarding hardware pushes. */
	struct macnv_vk_push stack_hw[128];
	struct macnv_vk_push stack_ranges[128];
	struct macnv_vk_push stack_wranges[128];
	struct macnv_vk_push *hw_alloc = NULL;
	const struct macnv_vk_push *hw_pushes = pushes;
	uint32_t nhw = npushes;
	uint32_t nreq_ranges = 0;
	uint32_t nwrite_ranges = 0;
	bool ranges_overflow = false;
	bool write_ranges_overflow = false;
	const uint32_t npseudo = nranges + nwranges;

	if (npseudo > 0) {
		nhw = npushes - npseudo;
		struct macnv_vk_push *hw_buf = stack_hw;
		if (nhw > 128u) {
			hw_alloc = malloc((size_t)nhw * sizeof(*hw_alloc));
			if (!hw_alloc) {
				chan_clear_mb(ch);
				return -MACNV_LX_ENOMEM;
			}
			hw_buf = hw_alloc;
		}
		uint32_t hi = 0;
		for (uint32_t i = 0; i < npushes; i++) {
			if (pushes[i].flags & MACNV_VK_PUSH_MIRROR_RANGE) {
				if (nreq_ranges < 128u)
					stack_ranges[nreq_ranges++] = pushes[i];
				else
					ranges_overflow = true;
			} else if (pushes[i].flags & MACNV_VK_PUSH_MIRROR_WRITE_RANGE) {
				if (nwrite_ranges < 128u)
					stack_wranges[nwrite_ranges++] = pushes[i];
				else
					write_ranges_overflow = true;
			} else {
				hw_buf[hi++] = pushes[i];
			}
		}
		hw_pushes = hw_buf;
	}

	const bool has_writes = (nwrite_ranges > 0 || write_ranges_overflow);
	const uint32_t arrival_epoch =
		cur_job ? cur_job->arrival_epoch
			: (ch->vm->next_epoch > 0 ? ch->vm->next_epoch - 1u : 0u);
	const uint32_t self_pending_id = cur_job ? cur_job->write_epoch_id : 0u;

	if (ch->mb_nruns == 0) {
		if ((want_sync || has_writes) && ch->vm->nmirrors > 0)
			vm_refresh_write_epochs(vk, c, ch->vm);

		/* Writer guards: ring capacity, unsatisfied waits with sibling head, foreign epochs. */
		if (has_writes && ch->vm->nmirrors > 0 && ops->chan_fence) {
			if (self_pending_id == 0 && !vm_epoch_alloc_ready(vk, c, ch->vm)) {
				if (drain_blk_out)
					*drain_blk_out = VK_DRAIN_BLK_EPOCH;
				if (wait_epoch_out)
					*wait_epoch_out = ch->vm->next_epoch >= VK_EPOCH_MAX_ID
					                          ? 0u
					                          : ch->vm->min_live_epoch;
				free(hw_alloc);
				return vm_is_faulted(vk, ch->vm, now_ns, true) ? -MACNV_LX_EIO
				                                               : -MACNV_LX_EAGAIN;
			}
			if (nwaits > 0) {
				bool sibling_head = false;
				for (uint32_t i = 0; i < c->nchans; i++) {
					const struct vk_chan *och = c->chans[i];
					if (och->vm == ch->vm && och != ch && och->head != NULL) {
						sibling_head = true;
						break;
					}
				}
				if (sibling_head) {
					for (uint32_t i = 0; i < nwaits; i++) {
						uint64_t cur = 0;
						int src = ops->sem_read(ops->ctx, ch->vm->drv,
						                        waits[i].slot, &cur);
						if (src != 0) {
							free(hw_alloc);
							return src;
						}
						if (cur < waits[i].value) {
							if (drain_blk_out)
								*drain_blk_out =
									VK_DRAIN_BLK_WRITER_WAIT;
							free(hw_alloc);
							return vm_is_faulted(vk, ch->vm, now_ns,
							                     true)
							               ? -MACNV_LX_EIO
							               : -MACNV_LX_EAGAIN;
						}
					}
				}
			}
			if (!want_drain) {
				const struct vk_mirror_map *wmaps = ch->vm->mirrors;
				uint32_t wn = ch->vm->nmirrors;
				struct vk_mirror_map sub_wmaps[128];
				if (!write_ranges_overflow) {
					uint32_t nsub = intersect_mirror_ranges(
						ch->vm, stack_wranges, nwrite_ranges, sub_wmaps,
						128u);
					if (nsub != UINT32_MAX) {
						wmaps = sub_wmaps;
						wn = nsub;
					}
				}
				uint32_t fep = vm_maps_find_foreign_epoch(
					ch->vm, wmaps, wn, ch->id, arrival_epoch, self_pending_id);
				if (fep == 0)
					fep = vm_has_pending_foreign_writer(c, ch, arrival_epoch);
				if (fep != 0) {
					if (drain_blk_out)
						*drain_blk_out = VK_DRAIN_BLK_EPOCH;
					if (wait_epoch_out)
						*wait_epoch_out = fep;
					free(hw_alloc);
					return vm_is_faulted(vk, ch->vm, now_ns, true)
					               ? -MACNV_LX_EIO
					               : -MACNV_LX_EAGAIN;
				}
			}
		}

		if (!want_sync || !ops->submit_mirrors || ch->vm->nmirrors == 0) {
			if (want_drain && ch->vm->nmirrors == 0)
				ch->vm->mirror_drain_gen++;
			int rc0 = ops->submit(ops->ctx, ch->drv, waits, nwaits, hw_pushes, nhw,
			                      signals, nsignals);
			if (rc0 == 0) {
				if (has_writes)
					submit_exec_stamp_writes(vk, ch, cur_job, stack_wranges,
					                         nwrite_ranges,
					                         write_ranges_overflow);
				const uint8_t eflags =
					(uint8_t)((want_sync ? VK_EXEC_JFLAG_MIRROR_SYNC : 0u) |
				                  (want_drain ? VK_EXEC_JFLAG_MIRROR_DRAIN : 0u));
				vm_journal_exec(ch->vm, now_ns, ch, nhw, nreq_ranges, 0, 0,
				                hw_pushes, eflags);
			} else if (rc0 == -MACNV_LX_EIO) {
				vm_check_fault_now(vk, ch->vm, now_ns);
			}
			free(hw_alloc);
			return rc0;
		}

		if (want_drain) {
			/* Drain in-flight GPU writes on all channels of this VM and any explicit
			 * wait dependencies before scanning host GART, so GPU writes to mirrored
			 * GART are visible to CPU and cannot suffer a hash ABA mismatch. */
			bool self_busy = false;
			bool sib_busy = false;
			for (uint32_t i = 0; i < c->nchans; i++) {
				struct vk_chan *och = c->chans[i];
				if (och->vm != ch->vm)
					continue;
				if (och->mb_nruns > 0 || !ops->chan_idle(ops->ctx, och->drv)) {
					if (och == ch)
						self_busy = true;
					else
						sib_busy = true;
					continue;
				}
				if (och->mirror_inflight)
					(void)chan_refresh_mirror_pins(vk, och);
			}
			if (self_busy || sib_busy) {
				if (drain_blk_out)
					*drain_blk_out = sib_busy ? VK_DRAIN_BLK_SIBLING
					                          : VK_DRAIN_BLK_SELF;
				free(hw_alloc);
				return vm_is_faulted(vk, ch->vm, now_ns, true) ? -MACNV_LX_EIO
				                                               : -MACNV_LX_EAGAIN;
			}
			for (uint32_t i = 0; i < nwaits; i++) {
				uint64_t cur = 0;
				int src = ops->sem_read(ops->ctx, ch->vm->drv, waits[i].slot, &cur);
				if (src != 0) {
					free(hw_alloc);
					return src;
				}
				if (cur < waits[i].value) {
					if (drain_blk_out)
						*drain_blk_out = VK_DRAIN_BLK_WAITS;
					free(hw_alloc);
					return vm_is_faulted(vk, ch->vm, now_ns, true)
					               ? -MACNV_LX_EIO
					               : -MACNV_LX_EAGAIN;
				}
			}
			vm_refresh_write_epochs(vk, c, ch->vm);
			vm_invalidate_mirror_hashes(ch->vm);
		}

		/* If another channel on this VM still has unretired mirror DMAs in flight,
		 * force-copy mapped mirrored ranges onto ch too so ch cannot observe stale VRAM
		 * without deadlocking cross-channel semaphore dependencies. */
		bool other_mirror_busy = false;
		for (uint32_t i = 0; i < c->nchans; i++) {
			struct vk_chan *och = c->chans[i];
			if (och->vm != ch->vm || och == ch ||
			    (!och->mirror_inflight && och->mb_nruns == 0))
				continue;
			if (!chan_refresh_mirror_pins(vk, och))
				other_mirror_busy = true;
		}

		const struct vk_mirror_map *scan_maps = ch->vm->mirrors;
		uint32_t scan_n = ch->vm->nmirrors;
		struct vk_mirror_map sub_maps[128];

		enum mirror_scan_scope scope = MIRROR_SCOPE_FULL_VM;
		if (nreq_ranges > 0) {
			uint32_t nsub = UINT32_MAX;
			if (!ranges_overflow)
				nsub = intersect_mirror_ranges(ch->vm, stack_ranges, nreq_ranges,
				                               sub_maps, 128u);
			if (nsub != UINT32_MAX) {
				scan_maps = sub_maps;
				scan_n = nsub;
				scope = MIRROR_SCOPE_RANGED;
			} else {
				scope = MIRROR_SCOPE_RANGE_OVERFLOW;
			}
		}

		/* Block reader on live foreign-channel writes covering scan_maps (or pending
		 * foreign writers arriving before us) so unordered CE copies cannot clobber VRAM. */
		if (!want_drain && scan_n > 0) {
			uint32_t fep = vm_maps_find_foreign_epoch(ch->vm, scan_maps, scan_n, ch->id,
			                                          arrival_epoch, self_pending_id);
			if (fep == 0)
				fep = vm_has_pending_foreign_writer(c, ch, arrival_epoch);
			if (fep != 0) {
				if (drain_blk_out)
					*drain_blk_out = VK_DRAIN_BLK_EPOCH;
				if (wait_epoch_out)
					*wait_epoch_out = fep;
				free(hw_alloc);
				return vm_is_faulted(vk, ch->vm, now_ns, true) ? -MACNV_LX_EIO
				                                               : -MACNV_LX_EAGAIN;
			}
		}

		if (want_drain) {
			vk->mirror_stats.drain_execs++;
			ch->vm->mirror_stats.drain_execs++;
			if (scan_n > 0) {
				if (scope == MIRROR_SCOPE_RANGED) {
					vk->mirror_stats.drain_ranged_scans++;
					ch->vm->mirror_stats.drain_ranged_scans++;
				} else {
					vk->mirror_stats.drain_whole_scans++;
					ch->vm->mirror_stats.drain_whole_scans++;
				}
			}
		} else if (other_mirror_busy && scan_n > 0) {
			vk->mirror_stats.other_busy_whole_scans++;
			ch->vm->mirror_stats.other_busy_whole_scans++;
		}

		uint32_t nruns = 0;
		int rc = collect_mirror_runs(vk, ch->vm, ch->id, self_pending_id, scan_maps, scan_n,
		                             want_drain || other_mirror_busy, scope, &nruns);
		if (rc != 0) {
			free(hw_alloc);
			return rc;
		}

		const uint8_t exec_flags =
			(uint8_t)(VK_EXEC_JFLAG_MIRROR_SYNC |
		                  (want_drain ? VK_EXEC_JFLAG_MIRROR_DRAIN : 0u) |
		                  (scope != MIRROR_SCOPE_RANGED ? VK_EXEC_JFLAG_FULL_VM : 0u) |
		                  (other_mirror_busy ? VK_EXEC_JFLAG_OTHER_BUSY : 0u));

		if (nruns == 0) {
			rc = ops->submit(ops->ctx, ch->drv, waits, nwaits, hw_pushes, nhw, signals,
			                 nsignals);
			if (rc == 0) {
				if (has_writes)
					submit_exec_stamp_writes(vk, ch, cur_job, stack_wranges,
					                         nwrite_ranges,
					                         write_ranges_overflow);
				vm_journal_exec(ch->vm, now_ns, ch, nhw, nreq_ranges, 0, 0,
				                hw_pushes, exec_flags);
			} else if (rc == -MACNV_LX_EIO) {
				vm_check_fault_now(vk, ch->vm, now_ns);
			}
			free(hw_alloc);
			return rc;
		}

		if (nruns <= VK_MIRROR_MAX_RUNS) {
			uint32_t prev_pins = 0;
			rc = chan_pin_mirror_commits(ch, vk->mirror_commits, nruns, &prev_pins);
			if (rc != 0) {
				free(hw_alloc);
				return rc;
			}
			rc = ops->submit_mirrors(ops->ctx, ch->drv, waits, nwaits, vk->mirror_runs,
			                         nruns, hw_pushes, nhw, signals, nsignals);
			if (rc == 0) {
				uint64_t copied = 0;
				for (uint32_t ri = 0; ri < nruns; ri++)
					copied += vk->mirror_runs[ri].size_bytes;
				/* Step A: commit preamble read hashes first. */
				commit_mirror_runs(vk, ch, self_pending_id, 0, nruns);
				chan_stamp_mirror_pins(c, ch, vk->mirror_commits, nruns);
				/* Step B: stamp post-exec write epochs strictly after Step A. */
				if (has_writes)
					submit_exec_stamp_writes(vk, ch, cur_job, stack_wranges,
					                         nwrite_ranges,
					                         write_ranges_overflow);
				vm_journal_exec(ch->vm, now_ns, ch, nhw, nreq_ranges, nruns, copied,
				                hw_pushes, exec_flags);
			} else {
				chan_unpin_mirror_bos_from(ch, prev_pins, false);
				if (rc == -MACNV_LX_EIO)
					vm_check_fault_now(vk, ch->vm, now_ns);
			}
			free(hw_alloc);
			return rc;
		}

		rc = chan_stash_mb(ch, vk, nruns, self_pending_id);
		if (rc != 0) {
			free(hw_alloc);
			return rc;
		}
		if (has_writes && ops->chan_fence) {
			if (self_pending_id != 0) {
				ch->mb_write_epoch_id = self_pending_id;
			} else {
				const uint32_t ep_id = vm_epoch_alloc(ch->vm, ch->id, 0u, true);
				ch->mb_write_epoch_id = ep_id;
				struct vk_mirror_map sub_wmaps[128];
				uint32_t nsub = UINT32_MAX;
				if (!write_ranges_overflow)
					nsub = intersect_mirror_ranges(ch->vm, stack_wranges,
					                               nwrite_ranges, sub_wmaps,
					                               128u);
				if (nsub == UINT32_MAX)
					vm_epoch_stamp_maps(ch->vm, ch->vm->mirrors,
					                    ch->vm->nmirrors, ep_id, ch->id, true);
				else
					vm_epoch_stamp_maps(ch->vm, sub_wmaps, nsub, ep_id, ch->id,
					                    true);
			}
		}
		uint64_t mb_bytes = 0;
		for (uint32_t ri = 0; ri < nruns; ri++)
			mb_bytes += ch->mb_runs[ri].size_bytes;
		ch->mb_copied_bytes = mb_bytes;
		ch->mb_exec_flags = exec_flags;
	}

	while (ch->mb_off < ch->mb_nruns) {
		const uint32_t rem = ch->mb_nruns - ch->mb_off;
		const uint32_t chunk = rem > VK_MIRROR_MAX_RUNS ? VK_MIRROR_MAX_RUNS : rem;
		const bool is_first = !ch->mb_waits_sent;
		const bool is_last = ch->mb_off + chunk == ch->mb_nruns;

		if ((ch->mb_stash_gen != vk->mirror_commit_gen) || ch->mb_deferred)
			refresh_mb_chunk_hashes(c, ch, ch->mb_off, chunk);

		int rc = ops->submit_mirrors(ops->ctx, ch->drv, is_first ? waits : NULL,
		                             is_first ? nwaits : 0, ch->mb_runs + ch->mb_off, chunk,
		                             is_last ? hw_pushes : NULL, is_last ? nhw : 0,
		                             is_last ? signals : NULL, is_last ? nsignals : 0);
		if (rc == -MACNV_LX_EAGAIN) {
			if (vm_is_faulted(vk, ch->vm, now_ns, true)) {
				chan_clear_mb(ch);
				free(hw_alloc);
				return -MACNV_LX_EIO;
			}
			ch->mb_deferred = true;
			free(hw_alloc);
			return -MACNV_LX_EAGAIN;
		}
		if (rc != 0) {
			if (rc == -MACNV_LX_EIO)
				vm_check_fault_now(vk, ch->vm, now_ns);
			chan_clear_mb(ch);
			free(hw_alloc);
			return rc;
		}
		commit_mb_runs(c, ch, ch->mb_off, chunk);
		chan_stamp_mirror_pins(c, ch, ch->mb_commits + ch->mb_off, chunk);
		ch->mb_off += chunk;
		ch->mb_waits_sent = true;
	}
	/* Step B: stamp post-exec write epochs strictly after final multi-batch commit. */
	if (has_writes)
		submit_exec_stamp_writes(vk, ch, cur_job, stack_wranges, nwrite_ranges,
		                         write_ranges_overflow);
	vm_journal_exec(ch->vm, now_ns, ch, nhw, nreq_ranges, ch->mb_nruns, ch->mb_copied_bytes,
	                hw_pushes, ch->mb_exec_flags);
	chan_clear_mb(ch);
	free(hw_alloc);
	return 0;
}

/* Submit the channel's queued execs, in order, while its ring has room. */
static void chan_run_execs(struct macnvd_vk_client *c, struct vk_chan *ch, uint64_t now_ns)
{
	while (ch->head) {
		struct vk_xjob *j = ch->head;
		uint8_t drain_blk = VK_DRAIN_BLK_NONE;
		uint32_t wait_epoch = 0u;
		/* A replying exec took its latch on arrival. Later errors belong to later RPCs. */
		const int32_t rc =
			submit_exec(c, ch, now_ns, j, j->waits, j->nwaits, j->pushes, j->npushes,
		                    j->signals, j->nsignals, &drain_blk, &wait_epoch);
		if (rc == -MACNV_LX_EAGAIN) {
			xjob_record_drain_block(c->vk, ch, j, drain_blk, wait_epoch, now_ns);
			return;
		}
		j = xjob_pop(c, ch);
		if (j->write_epoch_id != 0) {
			vm_epoch_retire_id(ch->vm, j->write_epoch_id);
			j->write_epoch_id = 0;
		}
		if (rc != 0) {
			chan_clear_mb(ch);
			xjob_fail(c, j, rc);
		} else if (j->reply) {
			deferred_reply(c, MACNV_OP_VK_EXEC, j->req_id, 0);
		}
		free(j);
	}
}

/* Drop the channel's queued execs unsubmitted. */
static void chan_cancel_execs(struct macnvd_vk_client *c, struct vk_chan *ch)
{
	chan_clear_mb(ch);
	while (ch->head) {
		struct vk_xjob *j = xjob_pop(c, ch);
		if (j->write_epoch_id != 0) {
			vm_epoch_retire_id(ch->vm, j->write_epoch_id);
			j->write_epoch_id = 0;
		}
		xjob_fail(c, j, -MACNV_LX_ECANCELED);
		free(j);
	}
}

/* Mark a channel to be closed by macnvd_vk_tick() once its work retires or the drain time
 * passes (a channel already closing keeps its deadline). */
static void chan_close_later(struct macnvd_vk_device *vk, struct vk_chan *ch, uint64_t now_ns)
{
	if (ch->closing)
		return;
	ch->closing = true;
	ch->deadline_ns = now_ns + VK_CHAN_DRAIN_NS;
	vk->npending++;
}

/* Close a channel with nothing queued; never waits for its work. */
static int chan_release(struct macnvd_vk_client *c, uint32_t idx)
{
	const struct macnvd_vk_ops *ops = c->vk->ops;
	struct vk_chan *ch = c->chans[idx];
	struct vk_vm *vm = ch->vm;
	vm_refresh_write_epochs(c->vk, c, vm);
	const bool was_idle = ops->chan_idle(ops->ctx, ch->drv);
	(void)chan_refresh_mirror_pins(c->vk, ch);
	/* consumed either way; one GSP-RM would not free keeps its VM from being torn down */
	int rc = ops->chan_destroy(ops->ctx, ch->drv);

	chan_clear_mb(ch);
	for (uint32_t ep = vm->min_live_epoch; ep < vm->next_epoch; ep++) {
		struct vk_write_epoch *slot = &vm->epoch_ring[ep & VK_EPOCH_RING_MASK];
		if (slot->epoch_id == ep && slot->chan_id == ch->id) {
			slot->pending = false;
			slot->retired = true;
		}
	}
	while (vm->min_live_epoch < vm->next_epoch) {
		const struct vk_write_epoch *s =
			&vm->epoch_ring[vm->min_live_epoch & VK_EPOCH_RING_MASK];
		if (s->epoch_id == vm->min_live_epoch && !s->retired)
			break;
		vm->min_live_epoch++;
	}
	if (!was_idle || rc != 0)
		vm_invalidate_mirror_hashes(vm);
	if (!was_idle && rc != 0)
		vm->leaked_write_barrier = true;

	chan_unpin_mirror_bos_from(ch, 0u, rc != 0);
	free(ch->mirror_pin_bos);
	free(ch->mirror_pin_seqs);
	ch->mirror_pin_bos = NULL;
	ch->mirror_pin_seqs = NULL;
	ch->cap_mirror_pin_bos = 0;
	if (ch->closing)
		c->vk->npending--;
	vm->nchans--;
	c->chans[idx] = c->chans[--c->nchans];
	free(ch);
	return rc;
}

/* Submit queued execs, and close the closing channels whose work retired or whose drain time
 * ran out: their queued execs are cancelled, and the VK_CHAN_DESTROY answered. */
static void chans_tick(struct macnvd_vk_client *c, uint64_t now_ns)
{
	const struct macnvd_vk_ops *ops = c->vk->ops;

	/* backwards: releasing channel i moves the last one, already seen, into its place */
	for (uint32_t i = c->nchans; i-- > 0;) {
		struct vk_chan *ch = c->chans[i];

		if (ch->head)
			chan_run_execs(c, ch, now_ns);
		(void)chan_refresh_mirror_pins(c->vk, ch);
		if (!ch->closing)
			continue;
		if (now_ns < ch->deadline_ns && (ch->head || !ops->chan_idle(ops->ctx, ch->drv)))
			continue;
		chan_cancel_execs(c, ch);
		const uint32_t req_id = ch->destroy_req_id;
		const int rc = chan_release(c, i);
		deferred_reply(c, MACNV_OP_VK_CHAN_DESTROY, req_id, rc);
	}
}

/* ------------------------------------------------------------------------- */
/* Tick                                                                      */
/* ------------------------------------------------------------------------- */

static void client_unlink(struct macnvd_vk_client *c)
{
	struct macnvd_vk_client **head = c->dead ? &c->vk->retiring : &c->vk->clients;

	if (c->prev)
		c->prev->next = c->next;
	else
		*head = c->next;
	if (c->next)
		c->next->prev = c->prev;
	c->prev = c->next = NULL;
}

static void client_finish(struct macnvd_vk_client *c);

void macnvd_vk_tick(struct macnvd_vk_device *vk, uint64_t now_ns)
{
	if (!vk)
		return;
	if (vk->nexports > 0)
		macnvd_vk_reap_exports(vk);
	if (vk->npending == 0)
		return;
	for (struct macnvd_vk_client *c = vk->clients; c; c = c->next) {
		/* a bind's signals can make the next one due */
		while (c->njobs && run_jobs(c, now_ns))
			;
		chans_tick(c, now_ns);
		while (c->njobs && run_jobs(c, now_ns))
			;
		answer_waits(c, now_ns);
	}
	for (struct macnvd_vk_client *c = vk->retiring, *next; c; c = next) {
		next = c->next;
		chans_tick(c, now_ns);
		if (c->nchans == 0) {
			client_unlink(c);
			client_finish(c);
		}
	}
}

static bool xjob_drain_runnable(const struct macnvd_vk_device *vk, const struct macnvd_vk_client *c,
                                const struct vk_chan *ch, const struct vk_xjob *j)
{
	const struct macnvd_vk_ops *ops = vk->ops;
	for (uint32_t i = 0; i < c->nchans; i++) {
		const struct vk_chan *och = c->chans[i];
		if (och->vm != ch->vm)
			continue;
		if (och->mb_nruns > 0 || !ops->chan_idle(ops->ctx, och->drv))
			return false;
	}
	for (uint32_t i = 0; i < j->nwaits; i++) {
		uint64_t cur = 0;
		if (ops->sem_read(ops->ctx, ch->vm->drv, j->waits[i].slot, &cur) != 0)
			return true;
		if (cur < j->waits[i].value)
			return false;
	}
	return true;
}

int macnvd_vk_poll_timeout_ms(struct macnvd_vk_device *vk)
{
	if (!vk || vk->npending == 0)
		return -1;
	const uint64_t now = macnvd_vk_now_ns();
	for (const struct macnvd_vk_client *c = vk->clients; c; c = c->next) {
		for (const struct vk_wait *w = c->waits; w; w = w->next) {
			if (now >= w->deadline_ns || wait_satisfied(vk, w) ||
			    wait_faulted(vk, w, now, false))
				return 0;
		}
		for (uint32_t i = 0; i < c->nvms; i++) {
			struct vk_vm *v = c->vms[i];
			for (const struct vk_job *j = v->head; j; j = j->next) {
				if (!job_waits_ready(c, j))
					break;
				if (bind_mirror_busy(c, v, j->ops, j->nops) &&
				    !vm_is_faulted(vk, v, now, false))
					continue;
				if (!bind_conflicts_prefix(v->head, j, j->ops, j->nops, j->waits,
				                           j->nwaits, j->signals, j->nsignals))
					return 0;
			}
		}
		for (uint32_t i = 0; i < c->nchans; i++) {
			const struct vk_chan *ch = c->chans[i];
			const struct vk_xjob *j = ch->head;
			if (!j)
				continue;
			if (j->drain_blk == VK_DRAIN_BLK_NONE) {
				uint64_t retired = 0;
				if (j->has_defer_retired && vk->ops->chan_fence &&
				    vk->ops->chan_fence(vk->ops->ctx, ch->drv, NULL, NULL,
				                        &retired) &&
				    retired > j->defer_retired_seq)
					return 0;
				continue;
			}
			if (j->drain_blk == VK_DRAIN_BLK_EPOCH) {
				if (vm_is_faulted(vk, ch->vm, now, false))
					return 0;
				vm_refresh_write_epochs(vk, c, ch->vm);
				if (j->wait_epoch_id != 0) {
					if (vm_epoch_status(ch->vm, j->wait_epoch_id << 1, 0u,
					                    0u) == VK_EP_RETIRED)
						return 0;
				} else if (vm_epoch_alloc_ready(vk, c, ch->vm)) {
					return 0;
				}
				if (now >= j->queued_ns &&
				    (now - j->queued_ns) < VK_DRAIN_FAST_POLL_NS)
					return 0;
				continue;
			}
			if (j->drain_blk == VK_DRAIN_BLK_WRITER_WAIT) {
				if (vm_is_faulted(vk, ch->vm, now, false))
					return 0;
				bool sibling_head = false;
				for (uint32_t k = 0; k < c->nchans; k++) {
					const struct vk_chan *och = c->chans[k];
					if (och->vm == ch->vm && och != ch && och->head != NULL) {
						sibling_head = true;
						break;
					}
				}
				if (!sibling_head)
					return 0;
				bool waits_ready = true;
				for (uint32_t k = 0; k < j->nwaits; k++) {
					uint64_t cur = 0;
					if (vk->ops->sem_read(vk->ops->ctx, ch->vm->drv,
					                      j->waits[k].slot, &cur) != 0)
						break;
					if (cur < j->waits[k].value) {
						waits_ready = false;
						break;
					}
				}
				if (waits_ready)
					return 0;
				continue;
			}
			if (xjob_drain_runnable(vk, c, ch, j) ||
			    vm_is_faulted(vk, ch->vm, now, false))
				return 0;
			if ((j->drain_blk == VK_DRAIN_BLK_SELF ||
			     j->drain_blk == VK_DRAIN_BLK_SIBLING) &&
			    now >= j->queued_ns && (now - j->queued_ns) < VK_DRAIN_FAST_POLL_NS)
				return 0;
		}
	}
	/* waits and binds not yet due, queued execs, channels draining: polled */
	return 1;
}

/* ------------------------------------------------------------------------- */
/* Ops                                                                       */
/* ------------------------------------------------------------------------- */

/* Sync points report a latched error instead of running (and clear it). */
static int take_latch(struct vk_req *r)
{
	int32_t err = r->c->latched_err;

	if (r->hdr->flags & MACNV_FLAG_NOREPLY)
		return 0;
	r->c->latched_err = 0;
	return err;
}

static void stamp_vk_info(const struct macnvd_vk_device *vk, struct macnv_vk_info_resp *info)
{
	if (info->daemon_version[0] == '\0')
		snprintf(info->daemon_version, sizeof(info->daemon_version), "%s", MACNV_VERSION);
	info->daemon_version[sizeof(info->daemon_version) - 1] = '\0';
	if (vk && vk->ops && vk->ops->submit_mirrors)
		info->caps |= MACNV_VK_CAP_MIRROR_SYNC;
	else
		info->caps &= ~MACNV_VK_CAP_MIRROR_SYNC;
	if (vk && vk->ops && vk->ops->submit_mirrors && vk->ops->chan_fence)
		info->caps |= MACNV_VK_CAP_MIRROR_WRITE_RANGE;
	else
		info->caps &= ~MACNV_VK_CAP_MIRROR_WRITE_RANGE;
}

const struct macnv_vk_info_resp *macnvd_vk_snapshot(struct macnvd_vk_device *vk)
{
	struct macnv_vk_info_resp info = {0};
	if (vk->ops->get_info(vk->ops->ctx, 0, &info) == 0) {
		stamp_vk_info(vk, &info);
		vk->snapshot = info;
	}
	return &vk->snapshot;
}

static int op_info(struct vk_req *r)
{
	if (r->in_len != 0)
		return -MACNV_LX_EINVAL;
	int32_t peer_pid = r->c ? macnvd_cuda_client_peer_pid(r->c->cc) : 0;
	int rc = r->ops->get_info(r->ops->ctx, peer_pid, &r->out.info);
	if (rc == 0) {
		stamp_vk_info(r->vk, &r->out.info);
		r->out_len = sizeof(r->out.info);
	}
	return rc;
}

static int op_timestamp(struct vk_req *r)
{
	if (r->in_len != 0)
		return -MACNV_LX_EINVAL;
	int rc = r->ops->timestamp(r->ops->ctx, &r->out.ts.ptimer_ns);
	if (rc == 0)
		r->out_len = sizeof(r->out.ts);
	return rc;
}

static void vm_unlink(struct macnvd_vk_client *c, struct vk_vm *v)
{
	for (uint32_t i = 0; i < c->nvms; i++) {
		if (c->vms[i] == v) {
			c->vms[i] = c->vms[--c->nvms];
			break;
		}
	}
	vm_free(v, false);
}

static int op_dev_create(struct vk_req *r)
{
	struct macnv_vk_dev_create_req q;
	struct macnvd_vk_client *c = r->c;
	struct vk_vm *v;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.flags != 0 || q.reserved != 0)
		return -MACNV_LX_EINVAL;
	if (c->nvms >= MACNV_VK_MAX_VMS)
		return -MACNV_LX_ENOSPC;
	v = calloc(1, sizeof(*v));
	if (!v)
		return -MACNV_LX_ENOMEM;
	if ((rc = new_id(c, &v->id)) != 0) {
		free(v);
		return rc;
	}
	v->owner_id = macnvd_cuda_client_id(c->cc);
	v->owner_pid = (pid_t)macnvd_cuda_client_peer_pid(c->cc);
	v->next_epoch = 1u;
	v->min_live_epoch = 1u;
	/* slabs retained for processes that have exited become claimable first */
	(void)macnvd_cuda_reap_exited_peers(r->vk->cuda);
	rc = r->ops->vm_create(r->ops->ctx, macnvd_cuda_client_id(c->cc),
	                       macnvd_cuda_client_peer_pid(c->cc), &v->drv, &v->sem);
	if (rc == 0 && (v->sem.slab_id >= MACNV_MAX_WIRE_SLABS || v->sem.shm_fd < 0 ||
	                v->sem.size != MACNV_VK_SEM_PAGE_BYTES || v->sem.slab_total_size == 0)) {
		(void)r->ops->vm_destroy(r->ops->ctx, v->drv);
		rc = -MACNV_LX_EIO;
	}
	if (rc != 0) {
		free(v);
		return rc;
	}
	c->vms[c->nvms++] = v;

	struct macnv_vk_dev_create_resp *o = &r->out.dev;
	o->vm_id = v->id;
	o->sem_slot_count = MACNV_VK_SEM_PAGE_BYTES / 8u;
	o->sem_slab_id = v->sem.slab_id;
	o->va_start = r->vk->va_start;
	o->va_end = r->vk->va_end;
	o->sem_va = r->vk->sem_va;
	o->sem_slab_offset = v->sem.slab_offset;
	o->sem_size = v->sem.size;
	r->out_len = sizeof(*o);
	r->slab = &v->sem;
	r->new_vm = v;
	return 0;
}

static int op_dev_destroy(struct vk_req *r)
{
	struct macnv_vk_id_req q;
	struct vk_vm *v;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.reserved != 0 || !(v = find_vm(r->c, q.id)))
		return -MACNV_LX_EINVAL;
	if (v->nchans || v->nsyncs || v->nbos || v->head)
		return -MACNV_LX_EBUSY;
	/* consumed either way; on failure the driver keeps the semaphore page */
	rc = r->ops->vm_destroy(r->ops->ctx, v->drv);
	vm_unlink(r->c, v);
	return rc;
}

#define VK_DIAG_DISCONNECT_PEAK_MIN_BYTES (128ull << 20)
#define VK_DIAG_TOP_GART_BOS 8u

static void client_note_gart_bo_added(struct macnvd_vk_client *c, const struct vk_bo *bo)
{
	if (!bo->gart)
		return;
	const enum vk_gart_kind kind = bo_gart_kind(bo);
	c->live_gart_bytes += bo->size;
	if (kind == VK_GART_MIRRORED)
		c->live_mir_bytes += bo->size;
	else if (kind == VK_GART_UNCACHED)
		c->live_unc_bytes += bo->size;
	else
		c->live_cached_bytes += bo->size;
	if (c->live_gart_bytes > c->peak_gart_bytes) {
		c->peak_gart_bytes = c->live_gart_bytes;
		c->peak_mir_bytes = c->live_mir_bytes;
		c->peak_cached_bytes = c->live_cached_bytes;
		c->peak_unc_bytes = c->live_unc_bytes;
	}
	if (bo->size > c->max_gart_bo_size) {
		c->max_gart_bo_size = bo->size;
		c->max_gart_bo_kind = kind;
	}
}

static void client_note_gart_bo_removed(struct macnvd_vk_client *c, const struct vk_bo *bo)
{
	if (!bo->gart)
		return;
	const enum vk_gart_kind kind = bo_gart_kind(bo);
	c->live_gart_bytes = c->live_gart_bytes >= bo->size ? c->live_gart_bytes - bo->size : 0;
	if (kind == VK_GART_MIRRORED)
		c->live_mir_bytes =
			c->live_mir_bytes >= bo->size ? c->live_mir_bytes - bo->size : 0;
	else if (kind == VK_GART_UNCACHED)
		c->live_unc_bytes =
			c->live_unc_bytes >= bo->size ? c->live_unc_bytes - bo->size : 0;
	else
		c->live_cached_bytes =
			c->live_cached_bytes >= bo->size ? c->live_cached_bytes - bo->size : 0;
}

struct vk_diag_top_bo {
	uint32_t id;
	uint64_t size;
	enum vk_gart_kind kind;
	uint32_t map_count;
	uint32_t mirror_refs;
};

static void dump_client_diag(const struct macnvd_vk_client *c, bool retiring)
{
	uint32_t gart_bos = 0, mir_bos = 0, cached_bos = 0, unc_bos = 0, pinned_mir = 0;
	uint32_t vram_bos = 0;
	uint64_t gart_bytes = 0, mir_bytes = 0, cached_bytes = 0, unc_bytes = 0, vram_bytes = 0;
	uint32_t bkt_lt1m = 0, bkt_1_15m = 0, bkt_16m = 0, bkt_gt16m = 0;
	struct vk_diag_top_bo top[VK_DIAG_TOP_GART_BOS];
	uint32_t ntop = 0;

	for (uint32_t i = 0; i < c->bos.cap; i++) {
		if (c->bos.keys[i] == 0)
			continue;
		const struct vk_bo *b = (const struct vk_bo *)c->bos.vals[i];
		if (!b)
			continue;
		if (b->gart) {
			const enum vk_gart_kind kind = bo_gart_kind(b);
			gart_bos++;
			gart_bytes += b->size;
			if (kind == VK_GART_MIRRORED) {
				mir_bos++;
				mir_bytes += b->size;
				if (b->mirror_refs > 0)
					pinned_mir++;
			} else if (kind == VK_GART_UNCACHED) {
				unc_bos++;
				unc_bytes += b->size;
			} else {
				cached_bos++;
				cached_bytes += b->size;
			}
			if (b->size < (1ull << 20))
				bkt_lt1m++;
			else if (b->size < (16ull << 20))
				bkt_1_15m++;
			else if (b->size == (16ull << 20))
				bkt_16m++;
			else
				bkt_gt16m++;

			if (ntop < VK_DIAG_TOP_GART_BOS || b->size > top[ntop - 1u].size) {
				uint32_t pos = ntop < VK_DIAG_TOP_GART_BOS
				                       ? ntop++
				                       : (VK_DIAG_TOP_GART_BOS - 1u);
				while (pos > 0 && b->size > top[pos - 1u].size) {
					top[pos] = top[pos - 1u];
					pos--;
				}
				top[pos] = (struct vk_diag_top_bo){
					.id = b->id,
					.size = b->size,
					.kind = kind,
					.map_count = b->map_count,
					.mirror_refs = b->mirror_refs,
				};
			}
		} else {
			vram_bos++;
			vram_bytes += b->size;
		}
	}

	fprintf(stderr,
	        "[macnvd-vk]   client owner=%llu pid=%d%s: vms=%u chans=%u "
	        "gart=%u/%llu MiB (mirrored=%u/%llu MiB pinned=%u, cached=%u/%llu MiB, "
	        "uncached=%u/%llu MiB) vram=%u/%llu MiB "
	        "peak_gart=%llu MiB (mir=%llu cached=%llu unc=%llu) max_gart_bo=%llu KiB (%s)\n",
	        (unsigned long long)macnvd_cuda_client_id(c->cc),
	        (int)macnvd_cuda_client_peer_pid(c->cc), retiring ? " [retiring]" : "", c->nvms,
	        c->nchans, gart_bos, (unsigned long long)(gart_bytes >> 20), mir_bos,
	        (unsigned long long)(mir_bytes >> 20), pinned_mir, cached_bos,
	        (unsigned long long)(cached_bytes >> 20), unc_bos,
	        (unsigned long long)(unc_bytes >> 20), vram_bos,
	        (unsigned long long)(vram_bytes >> 20),
	        (unsigned long long)(c->peak_gart_bytes >> 20),
	        (unsigned long long)(c->peak_mir_bytes >> 20),
	        (unsigned long long)(c->peak_cached_bytes >> 20),
	        (unsigned long long)(c->peak_unc_bytes >> 20),
	        (unsigned long long)(c->max_gart_bo_size >> 10),
	        gart_kind_name(c->max_gart_bo_kind));
	if (gart_bos > 0) {
		fprintf(stderr, "[macnvd-vk]     gart_buckets: <1M=%u 1-15M=%u 16M=%u >16M=%u\n",
		        bkt_lt1m, bkt_1_15m, bkt_16m, bkt_gt16m);
		for (uint32_t i = 0; i < ntop; i++) {
			fprintf(stderr,
			        "[macnvd-vk]     top_gart_bo #%u: id=%u size=%llu KiB (%llu MiB) "
			        "kind=%s maps=%u mirror_refs=%u\n",
			        i + 1u, top[i].id, (unsigned long long)(top[i].size >> 10),
			        (unsigned long long)(top[i].size >> 20),
			        gart_kind_name(top[i].kind), top[i].map_count, top[i].mirror_refs);
		}
	}
}

void macnvd_vk_dump_diagnostics(const struct macnvd_vk_device *vk)
{
	if (!vk)
		return;
	uint32_t nconnected = 0, nretiring = 0;
	for (const struct macnvd_vk_client *c = vk->clients; c; c = c->next)
		nconnected++;
	for (const struct macnvd_vk_client *c = vk->retiring; c; c = c->next)
		nretiring++;

	char scan[384];
	mirror_scan_summary(&vk->mirror_stats, scan, sizeof(scan));
	const struct macnvd_vk_mirror_stats *ms = &vk->mirror_stats;
	const uint32_t pool_n = vk->mirror_pool ? vk->mirror_pool->nhelpers + 1u : 1u;
	const unsigned long long wake_us =
		ms->pool_wake_jobs ? ms->pool_wake_ns / ms->pool_wake_jobs / 1000ull : 0ull;
	const unsigned long long gap_us =
		ms->pool_gap_samples ? ms->pool_gap_ns / ms->pool_gap_samples / 1000ull : 0ull;
	fprintf(stderr,
	        "[macnvd-vk] diagnostics: connected=%u retiring=%u exports=%u "
	        "mirror(diff=%llu whole=%llu drain=%llu other_busy=%llu overflow=%llu "
	        "copied=%llu MiB) %s pool(n=%u jobs=%llu wakes=%llu wake_us=%llu gap_us=%llu) "
	        "rxq(execs=%llu queued=%llu max_b=%llu) coal(b=%llu ex=%llu saved=%llu) build=%s\n",
	        nconnected, nretiring, vk->nexports, (unsigned long long)ms->diff_scans,
	        (unsigned long long)ms->whole_scans, (unsigned long long)ms->drain_execs,
	        (unsigned long long)ms->other_busy_whole_scans,
	        (unsigned long long)ms->overflow_whole_scans,
	        (unsigned long long)(ms->copied_bytes >> 20), scan, pool_n,
	        (unsigned long long)ms->pool_jobs, (unsigned long long)ms->pool_wakes, wake_us,
	        gap_us, (unsigned long long)ms->exec_rxq_total,
	        (unsigned long long)ms->exec_rxq_queued, (unsigned long long)ms->exec_rxq_max_bytes,
	        (unsigned long long)ms->coalesce_batches, (unsigned long long)ms->coalesce_execs,
	        (unsigned long long)ms->coalesce_scans_saved, MACNV_BUILD_ID);
	for (const struct macnvd_vk_client *c = vk->clients; c; c = c->next)
		dump_client_diag(c, false);
	for (const struct macnvd_vk_client *c = vk->retiring; c; c = c->next)
		dump_client_diag(c, true);
	fflush(stderr);
}

static void log_gart_oom(struct macnvd_vk_device *vk, const struct macnvd_vk_client *c,
                         uint64_t req_size, uint32_t req_flags)
{
	const uint64_t now = macnvd_vk_now_ns();
	if (vk->gart_oom_log_ns != 0 && now >= vk->gart_oom_log_ns &&
	    now - vk->gart_oom_log_ns < 5000000000ULL) {
		vk->gart_oom_suppressed++;
		return;
	}
	const uint64_t suppressed = vk->gart_oom_suppressed;
	vk->gart_oom_suppressed = 0;
	vk->gart_oom_log_ns = now ? now : 1u;

	uint32_t gart_bos = 0, mir_bos = 0, cached_bos = 0, unc_bos = 0, pinned_mir = 0;
	uint32_t vram_bos = 0;
	uint64_t mir_bytes = 0, cached_bytes = 0, unc_bytes = 0, vram_bytes = 0;
	for (uint32_t i = 0; i < c->bos.cap; i++) {
		if (c->bos.keys[i] == 0)
			continue;
		const struct vk_bo *b = (const struct vk_bo *)c->bos.vals[i];
		if (!b)
			continue;
		if (b->gart) {
			gart_bos++;
			if (b->mirrored) {
				mir_bos++;
				mir_bytes += b->size;
				if (b->mirror_refs > 0)
					pinned_mir++;
			} else if (b->uncached) {
				unc_bos++;
				unc_bytes += b->size;
			} else {
				cached_bos++;
				cached_bytes += b->size;
			}
		} else {
			vram_bos++;
			vram_bytes += b->size;
		}
	}
	fprintf(stderr,
	        "[macnvd-vk] GART BO alloc ENOMEM (owner=%llu pid=%d req=%llu KiB flags=0x%x): "
	        "gart=%u (mirrored=%u/%llu MiB pinned=%u, cached=%u/%llu MiB, uncached=%u/%llu "
	        "MiB) "
	        "vram=%u/%llu MiB suppressed=%llu\n",
	        (unsigned long long)macnvd_cuda_client_id(c->cc),
	        (int)macnvd_cuda_client_peer_pid(c->cc), (unsigned long long)(req_size >> 10),
	        req_flags, gart_bos, mir_bos, (unsigned long long)(mir_bytes >> 20), pinned_mir,
	        cached_bos, (unsigned long long)(cached_bytes >> 20), unc_bos,
	        (unsigned long long)(unc_bytes >> 20), vram_bos,
	        (unsigned long long)(vram_bytes >> 20), (unsigned long long)suppressed);
}

static int op_bo_alloc(struct vk_req *r)
{
	struct macnv_vk_bo_alloc_req q;
	struct macnvd_vk_client *c = r->c;
	struct macnvd_vk_mem mem;
	struct vk_vm *v;
	struct vk_bo *bo;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	const uint32_t placement = q.flags & (MACNV_VK_BO_VRAM | MACNV_VK_BO_GART);
	const uint32_t modifiers = q.flags & ~(MACNV_VK_BO_VRAM | MACNV_VK_BO_GART);
	const uint32_t gart_mods = MACNV_VK_BO_GART_UNCACHED | MACNV_VK_BO_GART_MIRRORED;
	if (!(v = find_vm(c, q.vm_id)) || q.size == 0 ||
	    (placement != MACNV_VK_BO_VRAM && placement != MACNV_VK_BO_GART) ||
	    (modifiers & ~gart_mods) != 0 || (placement != MACNV_VK_BO_GART && modifiers != 0) ||
	    (modifiers & gart_mods) == gart_mods || (q.align & (q.align - 1u)) != 0)
		return -MACNV_LX_EINVAL;
	if ((modifiers & MACNV_VK_BO_GART_MIRRORED) && !r->ops->submit_mirrors)
		return -MACNV_LX_EOPNOTSUPP;
	if (placement == MACNV_VK_BO_GART && q.size > MACNV_SLAB_MAX_ALLOC_BYTES)
		return -MACNV_LX_ENOMEM;
	if (c->bos.n >= MACNV_VK_MAX_BOS)
		return -MACNV_LX_ENOSPC;
	if ((rc = idmap_reserve(&c->bos)) != 0)
		return rc;
	bo = calloc(1, sizeof(*bo));
	if (!bo)
		return -MACNV_LX_ENOMEM;
	if ((rc = new_id(c, &bo->id)) != 0) {
		free(bo);
		return rc;
	}
	bo->vm = v;
	bo->gart = placement == MACNV_VK_BO_GART;
	bo->uncached = (modifiers & MACNV_VK_BO_GART_UNCACHED) != 0;
	bo->mirrored = (modifiers & MACNV_VK_BO_GART_MIRRORED) != 0;

	struct macnv_vk_bo_alloc_resp *o = &r->out.bo;
	bool gart_oom = false;
	if (bo->gart) {
		(void)macnvd_cuda_reap_exited_peers(r->vk->cuda);
		memset(&mem, 0, sizeof(mem));
		rc = r->ops->gart_alloc(r->ops->ctx, macnvd_cuda_client_id(c->cc),
		                        macnvd_cuda_client_peer_pid(c->cc), q.size, &mem);
		if (rc == -MACNV_LX_ENOMEM)
			gart_oom = true;
		if (rc == 0 &&
		    (mem.slab_id >= MACNV_MAX_WIRE_SLABS || mem.shm_fd < 0 || mem.size < q.size ||
		     mem.slab_total_size == 0 ||
		     (bo->mirrored && (!mem.cpu || (mem.size % MACNV_VK_PAGE_BYTES) != 0)))) {
			(void)r->ops->gart_free(r->ops->ctx, mem.drv);
			rc = -MACNV_LX_EIO;
		}
		if (rc == 0 && bo->mirrored) {
			struct macnv_vk_info_resp vinfo = {0};
			if (r->ops->get_info(r->ops->ctx, macnvd_cuda_client_peer_pid(c->cc),
			                     &vinfo) == 0 &&
			    vinfo.vram_total_bytes > 0) {
				uint64_t headroom = vinfo.vram_total_bytes / 8u;
				if (headroom < (512ull << 20))
					headroom = 512ull << 20;
				if (headroom > vinfo.vram_total_bytes)
					headroom = vinfo.vram_total_bytes;
				if (vinfo.vram_free_bytes < headroom ||
				    mem.size > vinfo.vram_free_bytes - headroom)
					rc = -MACNV_LX_ENOMEM;
			}
			uint64_t mirror_size = 0;
			const uint64_t mirror_align =
				(mem.size >= (2ull << 20) && (mem.size & ((2ull << 20) - 1u)) == 0)
					? (2ull << 20)
					: MACNV_VK_PAGE_BYTES;
			if (rc == 0)
				rc = r->ops->vram_alloc(r->ops->ctx, mem.size, mirror_align,
				                        &bo->mirror_drv, &mirror_size);
			if (rc == 0 && mirror_size < mem.size) {
				(void)r->ops->vram_free(r->ops->ctx, bo->mirror_drv);
				bo->mirror_drv = NULL;
				rc = -MACNV_LX_EIO;
			}
			if (rc == 0) {
				const size_t npages = (size_t)(mem.size / MACNV_VK_PAGE_BYTES);
				const size_t valid_words = bo_hash_valid_words(mem.size);
				bo->page_hashes = malloc(npages * sizeof(*bo->page_hashes));
				bo->hash_valid = bo->page_hashes ? calloc(valid_words,
				                                          sizeof(*bo->hash_valid))
				                                 : NULL;
				bo->page_epochs = bo->hash_valid
				                          ? calloc(npages, sizeof(*bo->page_epochs))
				                          : NULL;
				if (!bo->page_hashes || !bo->hash_valid || !bo->page_epochs) {
					free(bo->page_epochs);
					bo->page_epochs = NULL;
					free(bo->page_hashes);
					bo->page_hashes = NULL;
					free(bo->hash_valid);
					bo->hash_valid = NULL;
					(void)r->ops->vram_free(r->ops->ctx, bo->mirror_drv);
					bo->mirror_drv = NULL;
					rc = -MACNV_LX_ENOMEM;
				} else {
					const uint8_t *cpu = (const uint8_t *)mem.cpu;
					for (size_t p = 0; p < npages; p++)
						bo->page_hashes[p] =
							hash_page_4k(cpu + p * MACNV_VK_PAGE_BYTES);
					bo_hash_valid_set_range(bo->hash_valid, 0, npages);
					bo->hash_valid_gen = v->mirror_drain_gen;
				}
			}
			if (rc != 0)
				(void)r->ops->gart_free(r->ops->ctx, mem.drv);
		}
		if (rc == 0) {
			bo->drv = mem.drv;
			bo->cpu = mem.cpu;
			bo->size = mem.size;
			o->slab_id = mem.slab_id;
			o->slab_offset = mem.slab_offset;
			o->slab_total_size = mem.slab_total_size;
		}
	} else {
		rc = r->ops->vram_alloc(r->ops->ctx, q.size, q.align, &bo->drv, &bo->size);
		o->slab_id = MACNV_VK_NO_SLAB;
	}
	if (rc != 0) {
		if (gart_oom)
			log_gart_oom(r->vk, c, q.size, q.flags);
		free(bo);
		return rc;
	}
	idmap_insert(&c->bos, bo->id, bo);
	v->nbos++;
	client_note_gart_bo_added(c, bo);
	o->bo_id = bo->id;
	o->actual_size = bo->size;
	r->out_len = sizeof(*o);
	if (bo->gart) {
		r->gart = mem; /* the BO's slab, whose fd may have to go with the reply */
		r->slab = &r->gart;
	}
	r->new_bo = bo;
	return 0;
}

/* Free a BO nothing maps or names any more. */
static int bo_release(struct macnvd_vk_client *c, struct vk_bo *bo)
{
	const struct macnvd_vk_ops *ops = c->vk->ops;
	int rc;

	idmap_del(&c->bos, bo->id);
	bo->vm->nbos--;
	client_note_gart_bo_removed(c, bo);
	if (bo->reachable) {
		if (bo->gart)
			ops->gart_forget(ops->ctx, bo->drv);
		else
			ops->vram_forget(ops->ctx, bo->drv);
		if (bo->mirror_drv)
			ops->vram_forget(ops->ctx, bo->mirror_drv);
		rc = 0;
	} else {
		rc = bo->gart ? ops->gart_free(ops->ctx, bo->drv)
		              : ops->vram_free(ops->ctx, bo->drv);
		if (bo->mirror_drv) {
			int mrc = ops->vram_free(ops->ctx, bo->mirror_drv);
			if (rc == 0)
				rc = mrc;
		}
	}
	free(bo->page_epochs);
	free(bo->hash_valid);
	free(bo->page_hashes);
	free(bo);
	return rc;
}

static int op_bo_free(struct vk_req *r)
{
	struct macnv_vk_id_req q;
	struct vk_bo *bo;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.reserved != 0 || !(bo = idmap_get(&r->c->bos, q.id)))
		return -MACNV_LX_EINVAL;
	vm_refresh_mirror_pins(r->c, bo->vm);
	if (bo->map_count || bo->bind_refs || bo->mirror_refs)
		return -MACNV_LX_EBUSY;
	const uint8_t fflags = (uint8_t)((bo->gart ? VK_VA_JFLAG_GART : 0u) |
	                                 (bo->uncached ? VK_VA_JFLAG_UNCACHED : 0u) |
	                                 (bo->mirrored ? VK_VA_JFLAG_MIRRORED : 0u));
	vm_journal_va(bo->vm, VK_VA_OP_BO_FREE, 0, bo->size, 0, bo->id,
	              bo->gart ? (uint8_t)bo_gart_kind(bo) : 0u, 0, fflags);
	return bo_release(r->c, bo);
}

/* ------------------------------------------------------------------------- */
/* External memory OPAQUE_FD export / import                                 */
/* ------------------------------------------------------------------------- */

static bool consttime_eq_u64x2(const uint64_t a[2], const uint64_t b[2])
{
	return ((a[0] ^ b[0]) | (a[1] ^ b[1])) == 0;
}

static void export_unlink_and_free(struct macnvd_vk_device *vk, struct vk_export *target)
{
	for (struct vk_export **pp = &vk->exports; *pp; pp = &(*pp)->next) {
		if (*pp != target)
			continue;
		*pp = target->next;
		vk->nexports--;
		if (target->guard_fd >= 0)
			close(target->guard_fd);
		(void)vk->ops->vram_free(vk->ops->ctx, target->drv);
		free(target);
		return;
	}
}

int macnvd_vk_export_watch_fd(const struct macnvd_vk_device *vk)
{
	return vk ? vk->export_kq : -1;
}

void macnvd_vk_reap_exports(struct macnvd_vk_device *vk)
{
	if (!vk || vk->export_kq < 0 || vk->nexports == 0)
		return;
	struct kevent evs[64];
	const struct timespec zero = {.tv_sec = 0, .tv_nsec = 0};
	for (;;) {
		int n = kevent(vk->export_kq, NULL, 0, evs, (int)(sizeof(evs) / sizeof(evs[0])),
		               &zero);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return;
		}
		if (n == 0)
			return;
		for (int i = 0; i < n; i++) {
			struct vk_export *exp = (struct vk_export *)evs[i].udata;
			/* Confirm exp is still in the live list (guard against duplicate events). */
			bool found = false;
			for (struct vk_export *it = vk->exports; it; it = it->next) {
				if (it == exp) {
					found = true;
					break;
				}
			}
			if (!found)
				continue;
			bool dead = (evs[i].flags & EV_EOF) != 0;
			if (!dead) {
				/* Drain any unexpected bytes written by the peer to re-arm EV_CLEAR. */
				uint8_t junk[256];
				for (int iter = 0; iter < 16; iter++) {
					ssize_t rn = recv(exp->guard_fd, junk, sizeof(junk),
					                  MSG_DONTWAIT);
					if (rn == 0) {
						dead = true;
						break;
					}
					if (rn < 0) {
						if (errno == EINTR)
							continue;
						if (errno != EAGAIN && errno != EWOULDBLOCK)
							dead = true;
						break;
					}
				}
			}
			if (dead)
				export_unlink_and_free(vk, exp);
		}
	}
}

static uint32_t vk_max_exports(void)
{
	enum { VK_NOFILE_HEADROOM = 128 };
	struct rlimit rl;
	if (getrlimit(RLIMIT_NOFILE, &rl) != 0 || rl.rlim_cur == RLIM_INFINITY)
		return MACNV_VK_MAX_EXPORTS;
	if (rl.rlim_cur <= VK_NOFILE_HEADROOM)
		return 0;
	rlim_t avail = rl.rlim_cur - VK_NOFILE_HEADROOM;
	return (avail < MACNV_VK_MAX_EXPORTS) ? (uint32_t)avail : MACNV_VK_MAX_EXPORTS;
}

static int set_fd_cloexec_nonblock(int fd)
{
	int fl = fcntl(fd, F_GETFL);
	if (fl < 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) < 0)
		return -MACNV_LX_EIO;
	return 0;
}

static int op_bo_export(struct vk_req *r)
{
	struct macnv_vk_id_req q;
	struct vk_bo *bo;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.reserved != 0 || !(bo = idmap_get(&r->c->bos, q.id)))
		return -MACNV_LX_EINVAL;
	if (bo->gart)
		return -MACNV_LX_EOPNOTSUPP;
	if (bo->reachable)
		return -MACNV_LX_EIO;
	const uint32_t max_exports = vk_max_exports();
	if (r->vk->nexports >= max_exports)
		macnvd_vk_reap_exports(r->vk);
	if (r->vk->nexports >= max_exports)
		return -MACNV_LX_ENOSPC;
	if (r->vk->next_export_id == 0)
		return -MACNV_LX_ENOSPC;

	rc = r->ops->vram_ref(r->ops->ctx, bo->drv);
	if (rc != 0)
		return rc;

	int sv[2] = {-1, -1};
	if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
		int err = errno;
		if (err == EMFILE || err == ENFILE) {
			macnvd_vk_reap_exports(r->vk);
			if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0)
				goto got_pair;
			err = errno;
		}
		(void)r->ops->vram_free(r->ops->ctx, bo->drv);
		return (err == EMFILE || err == ENFILE) ? -MACNV_LX_EMFILE : -MACNV_LX_ENOMEM;
	}
got_pair:
	if (set_fd_cloexec_nonblock(sv[0]) != 0 || set_fd_cloexec_nonblock(sv[1]) != 0) {
		close(sv[0]);
		close(sv[1]);
		(void)r->ops->vram_free(r->ops->ctx, bo->drv);
		return -MACNV_LX_EIO;
	}

	struct vk_export *exp = calloc(1, sizeof(*exp));
	if (!exp) {
		close(sv[0]);
		close(sv[1]);
		(void)r->ops->vram_free(r->ops->ctx, bo->drv);
		return -MACNV_LX_ENOMEM;
	}
	exp->id = r->vk->next_export_id++;
	arc4random_buf(exp->secret, sizeof(exp->secret));
	exp->guard_fd = sv[0];
	exp->drv = bo->drv;
	exp->size = bo->size;

	struct vk_export_token tok;
	memset(&tok, 0, sizeof(tok));
	tok.magic = VK_EXPORT_TOKEN_MAGIC;
	memcpy(tok.nonce, r->vk->export_nonce, sizeof(tok.nonce));
	tok.export_id = exp->id;
	memcpy(tok.secret, exp->secret, sizeof(tok.secret));

	ssize_t wn;
	do {
		wn = send(sv[0], &tok, sizeof(tok), 0);
	} while (wn < 0 && errno == EINTR);
	if (wn != (ssize_t)sizeof(tok)) {
		close(sv[0]);
		close(sv[1]);
		free(exp);
		(void)r->ops->vram_free(r->ops->ctx, bo->drv);
		return -MACNV_LX_EIO;
	}

	struct kevent kev;
	EV_SET(&kev, sv[0], EVFILT_READ, EV_ADD | EV_CLEAR, 0, 0, exp);
	if (kevent(r->vk->export_kq, &kev, 1, NULL, 0, NULL) != 0) {
		close(sv[0]);
		close(sv[1]);
		free(exp);
		(void)r->ops->vram_free(r->ops->ctx, bo->drv);
		return -MACNV_LX_EIO;
	}

	exp->next = r->vk->exports;
	r->vk->exports = exp;
	r->vk->nexports++;
	r->out_fd = sv[1];
	r->out_len = 0;
	r->new_export = exp;
	return 0;
}

static int op_bo_import(struct vk_req *r)
{
	struct macnv_vk_bo_import_req q;
	struct macnvd_vk_client *c = r->c;
	struct vk_vm *v;
	int rc;

	if (r->in_fd < 0)
		return -MACNV_LX_EINVAL;
	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.flags != 0 || !(v = find_vm(c, q.vm_id)))
		return -MACNV_LX_EINVAL;

	macnvd_vk_reap_exports(r->vk);

	struct vk_export_token tok;
	ssize_t rn;
	do {
		rn = recv(r->in_fd, &tok, sizeof(tok), MSG_PEEK | MSG_DONTWAIT);
	} while (rn < 0 && errno == EINTR);
	if (rn != (ssize_t)sizeof(tok) || tok.magic != VK_EXPORT_TOKEN_MAGIC ||
	    !consttime_eq_u64x2(tok.nonce, r->vk->export_nonce))
		return -MACNV_LX_EINVAL;

	struct vk_export *exp = NULL;
	for (struct vk_export *it = r->vk->exports; it; it = it->next) {
		if (it->id == tok.export_id) {
			if (consttime_eq_u64x2(it->secret, tok.secret))
				exp = it;
			break;
		}
	}
	if (!exp)
		return -MACNV_LX_EINVAL;

	if (c->bos.n >= MACNV_VK_MAX_BOS)
		return -MACNV_LX_ENOSPC;
	if ((rc = idmap_reserve(&c->bos)) != 0)
		return rc;
	struct vk_bo *bo = calloc(1, sizeof(*bo));
	if (!bo)
		return -MACNV_LX_ENOMEM;
	if ((rc = new_id(c, &bo->id)) != 0) {
		free(bo);
		return rc;
	}
	if ((rc = r->ops->vram_ref(r->ops->ctx, exp->drv)) != 0) {
		free(bo);
		return rc;
	}
	bo->vm = v;
	bo->gart = false;
	bo->drv = exp->drv;
	bo->size = exp->size;
	idmap_insert(&c->bos, bo->id, bo);
	v->nbos++;

	struct macnv_vk_bo_alloc_resp *o = &r->out.bo;
	o->bo_id = bo->id;
	o->slab_id = MACNV_VK_NO_SLAB;
	o->actual_size = bo->size;
	o->slab_offset = 0;
	o->slab_total_size = 0;
	r->out_len = sizeof(*o);
	r->new_bo = bo;
	return 0;
}

static int op_vm_bind(struct vk_req *r)
{
	struct macnv_vk_vm_bind_view b;
	struct vk_vm *v;
	int rc;

	if ((rc = macnv_wire_vk_parse_vm_bind(r->in, r->in_len, &b)) != 0)
		return rc;
	if (!(v = find_vm(r->c, b.hdr.vm_id)))
		return -MACNV_LX_EINVAL;
	if ((rc = bind_check(r, v, &b)) != 0)
		return rc;
	if (b.hdr.nwaits == 0 && !bind_blocked_by_queue(r->c, v, b.ops, b.hdr.nops, b.waits,
	                                                b.hdr.nwaits, b.signals, b.hdr.nsignals)) {
		if (!bind_mirror_busy(r->c, v, b.ops, b.hdr.nops))
			return bind_run(r->c, v, b.ops, b.hdr.nops, b.signals, b.hdr.nsignals,
			                false);
		if (vm_is_faulted(r->vk, v, macnvd_vk_now_ns(), true) &&
		    bind_mirror_busy(r->c, v, b.ops, b.hdr.nops)) {
			for (uint32_t k = 0; k < b.hdr.nsignals; k++)
				r->vk->failed_syncs[k] = find_sync(r->c, b.signals[k].sync_id, v);
			report_failure(r->c, r->vk->failed_syncs, b.hdr.nsignals, true,
			               -MACNV_LX_EIO);
			return -MACNV_LX_EIO;
		}
	}
	/* one without waits queued behind another is answered once its ops ran */
	const bool reply = b.hdr.nwaits == 0;
	if ((rc = job_queue(r->c, v, &b, r->hdr->req_id, reply)) != 0)
		return rc;
	r->deferred = reply;
	r->schedule = true;
	return 0;
}

static int op_chan_create(struct vk_req *r)
{
	struct macnv_vk_chan_create_req q;
	struct macnvd_vk_client *c = r->c;
	struct vk_chan *ch;
	struct vk_vm *v;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (!(v = find_vm(c, q.vm_id)) || q.engine_mask == 0 ||
	    (q.engine_mask & ~MACNV_VK_ENGINE_ALL) != 0)
		return -MACNV_LX_EINVAL;
	if (c->nchans >= MACNV_VK_MAX_CHANS)
		return -MACNV_LX_ENOSPC;
	ch = calloc(1, sizeof(*ch));
	if (!ch)
		return -MACNV_LX_ENOMEM;
	if ((rc = new_id(c, &ch->id)) == 0)
		rc = r->ops->chan_create(r->ops->ctx, v->drv, q.engine_mask, &ch->drv);
	if (rc != 0) {
		free(ch);
		return rc;
	}
	ch->vm = v;
	ch->engines = q.engine_mask;
	v->nchans++;
	c->chans[c->nchans++] = ch;
	r->out.id.id = ch->id;
	r->out_len = sizeof(r->out.id);
	return 0;
}

static int op_chan_destroy(struct vk_req *r)
{
	struct macnv_vk_id_req q;
	struct vk_chan *ch;
	uint32_t idx;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.reserved != 0 || (idx = find_chan(r->c, q.id)) == UINT32_MAX)
		return -MACNV_LX_EINVAL;
	ch = r->c->chans[idx];
	if (!ch->head && r->ops->chan_idle(r->ops->ctx, ch->drv))
		return chan_release(r->c, idx);
	/* work in flight: closed, and answered, by macnvd_vk_tick() */
	chan_close_later(r->vk, ch, macnvd_vk_now_ns());
	ch->destroy_req_id = r->hdr->req_id;
	r->deferred = true;
	return 0;
}

static int op_exec(struct vk_req *r)
{
	struct macnvd_vk_device *vk = r->vk;
	struct macnvd_vk_client *c = r->c;
	const bool reply = !(r->hdr->flags & MACNV_FLAG_NOREPLY);
	struct macnv_vk_exec_view x;
	struct vk_chan *ch;
	uint32_t idx;
	int rc;

	if ((rc = take_latch(r)) != 0)
		return rc;
	if ((rc = macnv_wire_vk_parse_exec(r->in, r->in_len, &x)) != 0)
		return rc;
	if ((idx = find_chan(c, x.hdr.chan_id)) == UINT32_MAX)
		return -MACNV_LX_EINVAL;
	/* Sample the client's socket backlog only for an exec that is going to be processed. */
	if (c->fd >= 0) {
		int avail = 0;

		if (ioctl(c->fd, FIONREAD, &avail) == 0) {
			vk->mirror_stats.exec_rxq_total++;
			if (avail > 0) {
				vk->mirror_stats.exec_rxq_queued++;
				if ((uint64_t)avail > vk->mirror_stats.exec_rxq_max_bytes)
					vk->mirror_stats.exec_rxq_max_bytes = (uint64_t)avail;
			}
		}
	}
	ch = c->chans[idx];
	const uint32_t nw = x.hdr.nwaits;
	if ((rc = to_sem_ops(c, ch->vm, x.waits, nw, vk->sem_waits, vk->exec_syncs)) != 0 ||
	    (rc = to_sem_ops(c, ch->vm, x.signals, x.hdr.nsignals, vk->sem_signals,
	                     vk->exec_syncs + nw)) != 0)
		return rc;
	/* behind execs already queued on the channel, or when its ring has no room: queued */
	const uint64_t now_ns = macnvd_vk_now_ns();
	uint8_t drain_blk = VK_DRAIN_BLK_NONE;
	uint32_t wait_epoch = 0u;
	rc = -MACNV_LX_EAGAIN;
	if (!ch->head)
		rc = submit_exec(c, ch, now_ns, NULL, vk->sem_waits, nw, x.pushes, x.hdr.npushes,
		                 vk->sem_signals, x.hdr.nsignals, &drain_blk, &wait_epoch);
	if (rc == -MACNV_LX_EAGAIN) {
		rc = xjob_queue(r, ch, &x, reply);
		if (rc == 0) {
			xjob_stamp_pending_writes(vk, c, ch, ch->tail);
			xjob_record_drain_block(vk, ch, ch->tail, drain_blk, wait_epoch, now_ns);
		}
		if (rc != 0 && !ch->head)
			chan_clear_mb(ch);
		r->deferred = reply && rc == 0;
	}
	if (rc != 0)
		report_failure(c, vk->exec_syncs + nw, x.hdr.nsignals, reply, rc);
	return reply ? rc : 0;
}

static int op_sync_create(struct vk_req *r)
{
	struct macnv_vk_sync_create_req q;
	struct macnvd_vk_client *c = r->c;
	struct vk_sync *s;
	struct vk_vm *v;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.flags != 0 || !(v = find_vm(c, q.vm_id)))
		return -MACNV_LX_EINVAL;
	if (c->syncs.n >= MACNV_VK_MAX_SYNCS)
		return -MACNV_LX_ENOSPC;
	if ((rc = idmap_reserve(&c->syncs)) != 0)
		return rc;
	s = calloc(1, sizeof(*s));
	if (!s)
		return -MACNV_LX_ENOMEM;
	if ((rc = new_id(c, &s->id)) == 0)
		rc = r->ops->sem_alloc(r->ops->ctx, v->drv, q.initial_value, &s->slot);
	if (rc != 0) {
		free(s);
		return rc;
	}
	s->vm = v;
	v->nsyncs++;
	idmap_insert(&c->syncs, s->id, s);
	r->out.sync.sync_id = s->id;
	r->out.sync.sem_slot = s->slot;
	r->out.sync.sem_offset = (uint64_t)s->slot * 8u;
	r->out_len = sizeof(r->out.sync);
	return 0;
}

static int sync_release(struct macnvd_vk_client *c, struct vk_sync *s)
{
	const struct macnvd_vk_ops *ops = c->vk->ops;
	int rc = ops->sem_free(ops->ctx, s->vm->drv, s->slot);

	idmap_del(&c->syncs, s->id);
	s->vm->nsyncs--;
	free(s);
	return rc;
}

static int op_sync_destroy(struct vk_req *r)
{
	struct macnv_vk_id_req q;
	struct vk_sync *s;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.reserved != 0 || !(s = find_sync(r->c, q.id, NULL)))
		return -MACNV_LX_EINVAL;
	if (s->refs)
		return -MACNV_LX_EBUSY;
	return sync_release(r->c, s);
}

static int op_sync_wait(struct vk_req *r)
{
	struct macnvd_vk_client *c = r->c;
	struct macnv_vk_sync_wait_view wv;
	struct vk_wait *w;
	int rc;

	if ((rc = take_latch(r)) != 0)
		return rc;
	if ((rc = macnv_wire_vk_parse_sync_wait(r->in, r->in_len, &wv)) != 0)
		return rc;
	w = malloc(sizeof(*w) + (size_t)wv.hdr.count * sizeof(w->e[0]));
	if (!w)
		return -MACNV_LX_ENOMEM;
	w->next = NULL;
	w->req_id = r->hdr->req_id;
	w->flags = wv.hdr.flags;
	w->count = wv.hdr.count;
	for (uint32_t i = 0; i < w->count; i++) {
		w->e[i].sync = find_sync(c, wv.entries[i].sync_id, NULL);
		w->e[i].value = wv.entries[i].value;
		if (!w->e[i].sync) {
			free(w);
			return -MACNV_LX_EINVAL;
		}
	}
	if (wait_satisfied(r->vk, w)) {
		free(w);
		return 0;
	}
	const uint64_t now = macnvd_vk_now_ns();
	if (wait_faulted(r->vk, w, now, true)) {
		rc = wait_fault_status(r->vk, w);
		free(w);
		return rc;
	}
	if (wv.hdr.timeout_ns == 0) {
		free(w);
		return -MACNV_LX_ETIME;
	}
	if (c->nwaits >= MACNV_VK_MAX_PENDING_WAITS) {
		free(w);
		return -MACNV_LX_ENOSPC;
	}
	w->deadline_ns =
		wv.hdr.timeout_ns > UINT64_MAX - now ? UINT64_MAX : now + wv.hdr.timeout_ns;
	for (uint32_t i = 0; i < w->count; i++)
		w->e[i].sync->refs++;
	*c->wait_tail = w;
	c->wait_tail = &w->next;
	c->nwaits++;
	r->vk->npending++;
	r->deferred = true;
	return 0;
}

static int op_sync_signal(struct vk_req *r)
{
	struct macnv_vk_sync_signal_req q;
	struct vk_sync *s;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.reserved != 0 || !(s = find_sync(r->c, q.sync_id, NULL)))
		return -MACNV_LX_EINVAL;
	sync_raise(r->vk, s, q.value);
	r->schedule = r->vk->npending != 0;
	return 0;
}

static int op_sync_query(struct vk_req *r)
{
	struct macnv_vk_id_req q;
	struct vk_sync *s;
	int rc;

	if ((rc = take_latch(r)) != 0)
		return rc;
	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.reserved != 0 || !(s = find_sync(r->c, q.id, NULL)))
		return -MACNV_LX_EINVAL;
	rc = r->ops->sem_read(r->ops->ctx, s->vm->drv, s->slot, &r->out.query.value);
	if (rc == 0)
		r->out_len = sizeof(r->out.query);
	return rc;
}

static int dispatch(struct vk_req *r)
{
	switch (r->hdr->op) {
	case MACNV_OP_VK_INFO:
		return op_info(r);
	case MACNV_OP_VK_DEV_CREATE:
		return op_dev_create(r);
	case MACNV_OP_VK_DEV_DESTROY:
		return op_dev_destroy(r);
	case MACNV_OP_VK_BO_ALLOC:
		return op_bo_alloc(r);
	case MACNV_OP_VK_BO_FREE:
		return op_bo_free(r);
	case MACNV_OP_VK_BO_EXPORT:
		return op_bo_export(r);
	case MACNV_OP_VK_BO_IMPORT:
		return op_bo_import(r);
	case MACNV_OP_VK_VM_BIND:
		return op_vm_bind(r);
	case MACNV_OP_VK_CHAN_CREATE:
		return op_chan_create(r);
	case MACNV_OP_VK_CHAN_DESTROY:
		return op_chan_destroy(r);
	case MACNV_OP_VK_EXEC:
		return op_exec(r);
	case MACNV_OP_VK_SYNC_CREATE:
		return op_sync_create(r);
	case MACNV_OP_VK_SYNC_DESTROY:
		return op_sync_destroy(r);
	case MACNV_OP_VK_SYNC_WAIT:
		return op_sync_wait(r);
	case MACNV_OP_VK_SYNC_SIGNAL:
		return op_sync_signal(r);
	case MACNV_OP_VK_SYNC_QUERY:
		return op_sync_query(r);
	case MACNV_OP_VK_TIMESTAMP:
		return op_timestamp(r);
	default:
		return -MACNV_LX_ENOTTY;
	}
}

/* ------------------------------------------------------------------------- */
/* Device, clients and the request entry point                               */
/* ------------------------------------------------------------------------- */

int macnvd_vk_create(const struct macnvd_vk_ops *ops, struct macnvd_cuda_device *cuda,
                     struct macnvd_vk_device **out)
{
	struct macnv_vk_info_resp info;
	struct macnvd_vk_device *vk;
	int rc;

	if (!out)
		return -MACNV_LX_EINVAL;
	*out = NULL;
	if (!ops || !cuda || !ops->get_info || !ops->timestamp || !ops->vm_create ||
	    !ops->vm_destroy || !ops->sem_alloc || !ops->sem_free || !ops->sem_read ||
	    !ops->sem_write || !ops->vram_alloc || !ops->vram_ref || !ops->vram_free ||
	    !ops->vram_forget || !ops->gart_alloc || !ops->gart_free || !ops->gart_forget ||
	    !ops->map_vram || !ops->map_gart || !ops->map_sparse || !ops->unmap ||
	    !ops->chan_create || !ops->chan_destroy || !ops->chan_idle || !ops->submit)
		return -MACNV_LX_EINVAL;
	memset(&info, 0, sizeof(info));
	if ((rc = ops->get_info(ops->ctx, 0, &info)) != 0)
		return rc;
	if (info.va_start >= info.va_end)
		return -MACNV_LX_EIO;
	int kq = kqueue();
	if (kq < 0)
		return (errno == EMFILE || errno == ENFILE) ? -MACNV_LX_EMFILE : -MACNV_LX_ENOMEM;
	(void)fcntl(kq, F_SETFD, FD_CLOEXEC);
	vk = calloc(1, sizeof(*vk));
	if (!vk) {
		close(kq);
		return -MACNV_LX_ENOMEM;
	}
	vk->ops = ops;
	vk->cuda = cuda;
	stamp_vk_info(vk, &info);
	vk->snapshot = info;
	vk->va_start = info.va_start;
	vk->va_end = info.va_end;
	vk->sem_va = info.sem_va;
	/* Blackwell (0xce97) switched to generic depth/stencil mappings. */
	vk->depth_kinds = info.class_3d >= 0xc597 && info.class_3d < 0xce97;
	vk->export_kq = kq;
	arc4random_buf(vk->export_nonce, sizeof(vk->export_nonce));
	vk->next_export_id = 1;
	*out = vk;
	return 0;
}

void macnvd_vk_destroy(struct macnvd_vk_device *vk)
{
	if (!vk)
		return;
	while (vk->clients)
		macnvd_vk_client_destroy(vk->clients);
	/* shutting down: channels still retiring are closed now, without waiting for their work */
	while (vk->retiring) {
		struct macnvd_vk_client *c = vk->retiring;

		while (c->nchans)
			(void)chan_release(c, c->nchans - 1u);
		client_unlink(c);
		client_finish(c);
	}
	while (vk->exports)
		export_unlink_and_free(vk, vk->exports);
	if (vk->export_kq >= 0) {
		close(vk->export_kq);
		vk->export_kq = -1;
	}
	free(vk->mirror_runs);
	free(vk->mirror_commits);
	mirror_pool_destroy(vk->mirror_pool);
	free(vk->mirror_dirty_bits);
	free(vk->mirror_pending_hashes);
	free(vk);
}

void macnvd_vk_get_mirror_stats(const struct macnvd_vk_device *vk,
                                struct macnvd_vk_mirror_stats *out)
{
	if (!out)
		return;
	if (!vk) {
		memset(out, 0, sizeof(*out));
		return;
	}
	*out = vk->mirror_stats;
}

static int client_new(struct macnvd_vk_device *vk, struct macnv_client **cuda_slot, int fd,
                      struct macnvd_vk_client **out)
{
	struct macnvd_vk_client *c;

	if (!*cuda_slot) {
		int rc = macnvd_cuda_client_create(vk->cuda, 0, cuda_slot);

		if (rc != 0)
			return rc;
	}
	c = calloc(1, sizeof(*c));
	if (!c)
		return -MACNV_LX_ENOMEM;
	c->vk = vk;
	c->cc = *cuda_slot;
	c->fd = fd;
	c->next_id = 1;
	c->wait_tail = &c->waits;
	c->next = vk->clients;
	if (vk->clients)
		vk->clients->prev = c;
	vk->clients = c;
	*out = c;
	return 0;
}

bool macnvd_vk_client_broken(const struct macnvd_vk_client *c)
{
	return c && c->broken;
}

/*
 * Send a reply whose payload names a slab: with the slab's fd the first time this connection is
 * sent it (recorded as offered before the send, as sent after it). Returns the send's result.
 */
static int send_with_slab(struct vk_req *r, int fd)
{
	struct macnvd_vk_client *c = r->c;
	const struct macnvd_vk_mem *slab = r->slab;
	uint8_t *wire = NULL;
	uint32_t wlen = 0;
	int rc;

	if (macnvd_cuda_client_slab_fd_known(c->cc, slab->slab_id))
		return send_reply(fd, r->hdr, 0, 0, &r->out, r->out_len, NULL, 0);
	const struct macnv_slab_desc desc = {
		.slab_id = slab->slab_id,
		.reserved = 0,
		.slab_size = slab->slab_total_size,
	};
	rc = macnv_wire_pack_slab_bundle(&desc, 1u, &r->out, r->out_len, &wire, &wlen);
	if (rc != 0) {
		(void)send_reply(fd, r->hdr, 0, rc, NULL, 0, NULL, 0);
		return rc;
	}
	/* a send that fails part way may still have passed the fd: the slab stays retained */
	macnvd_cuda_client_note_slab_fd_offered(c->cc, slab->slab_id);
	int shm_fd = slab->shm_fd;
	rc = send_reply(fd, r->hdr, MACNV_FLAG_HAS_SLAB_FDS, 0, wire, wlen, &shm_fd, 1u);
	free(wire);
	if (rc == 0)
		macnvd_cuda_client_note_slab_fd_sent(c->cc, slab->slab_id);
	return rc;
}

void macnvd_vk_handle(struct macnvd_vk_device *vk, int peer_fd, struct macnv_client **cuda_slot,
                      struct macnvd_vk_client **slot, const struct macnv_msg_hdr *hdr,
                      const uint8_t *payload)
{
	macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, hdr, payload, -1);
}

void macnvd_vk_handle_fd(struct macnvd_vk_device *vk, int peer_fd, struct macnv_client **cuda_slot,
                         struct macnvd_vk_client **slot, const struct macnv_msg_hdr *hdr,
                         const uint8_t *payload, int in_fd)
{
	struct vk_req r;
	int32_t status;

	if (!vk || !cuda_slot || !slot || !hdr) {
		if (in_fd >= 0)
			close(in_fd);
		return;
	}
	const bool noreply = (hdr->flags & MACNV_FLAG_NOREPLY) != 0;
	if (!*slot) {
		int rc = client_new(vk, cuda_slot, peer_fd, slot);

		if (rc != 0) {
			if (in_fd >= 0)
				close(in_fd);
			if (!noreply)
				(void)send_reply(peer_fd, hdr, 0, rc, NULL, 0, NULL, 0);
			return;
		}
	}
	/* Only VK_EXEC is fire-and-forget: anything else would lose the state its reply carries. */
	if (noreply && (hdr->op != MACNV_OP_VK_EXEC || in_fd >= 0)) {
		if (in_fd >= 0)
			close(in_fd);
		latch(*slot, -MACNV_LX_EINVAL);
		return;
	}
	if (in_fd >= 0 && hdr->op != MACNV_OP_VK_BO_IMPORT) {
		close(in_fd);
		(void)send_reply(peer_fd, hdr, 0, -MACNV_LX_EINVAL, NULL, 0, NULL, 0);
		return;
	}

	memset(&r, 0, sizeof(r));
	r.vk = vk;
	r.c = *slot;
	r.ops = vk->ops;
	r.hdr = hdr;
	r.in = payload;
	r.in_len = hdr->payload_len;
	r.in_fd = in_fd;
	r.out_fd = -1;
	status = dispatch(&r);
	if (r.in_fd >= 0) {
		close(r.in_fd);
		r.in_fd = -1;
	}

	if (noreply) {
		if (r.out_fd >= 0)
			close(r.out_fd);
		latch(r.c, status);
	} else if (!r.deferred) {
		if (status == 0 && r.out_fd >= 0) {
			int sfd = r.out_fd;
			int src =
				send_reply(peer_fd, hdr, MACNV_FLAG_HAS_FDS, 0, NULL, 0, &sfd, 1u);
			close(sfd);
			if (src != 0 && r.new_export)
				export_unlink_and_free(vk, r.new_export);
		} else if (status != 0 || !r.slab) {
			if (r.out_fd >= 0)
				close(r.out_fd);
			(void)send_reply(peer_fd, hdr, 0, status, &r.out, r.out_len, NULL, 0);
		} else if (send_with_slab(&r, peer_fd) != 0) {
			/* the client never learnt the new object: take it back */
			if (r.new_vm) {
				(void)vk->ops->vm_destroy(vk->ops->ctx, r.new_vm->drv);
				vm_unlink(r.c, r.new_vm);
			} else if (r.new_bo) {
				(void)bo_release(r.c, r.new_bo);
			}
		}
	}
	if (r.schedule)
		macnvd_vk_tick(vk, macnvd_vk_now_ns());
}

static bool exec_waits_all_satisfied(const struct macnvd_vk_ops *ops, const struct vk_vm *vm,
                                     const struct macnvd_vk_sem_op *waits, uint32_t nwaits)
{
	for (uint32_t i = 0; i < nwaits; i++) {
		uint64_t cur = 0;
		if (ops->sem_read(ops->ctx, vm->drv, waits[i].slot, &cur) != 0)
			return false;
		if (cur < waits[i].value)
			return false;
	}
	return true;
}

static const struct macnv_vk_push *strip_pseudo_pushes(const struct macnv_vk_push *pushes,
                                                       uint32_t npushes,
                                                       struct macnv_vk_push stack_hw[128],
                                                       struct macnv_vk_push **hw_alloc_out,
                                                       uint32_t *nhw_out)
{
	uint32_t npseudo = 0;
	for (uint32_t i = 0; i < npushes; i++) {
		if (pushes[i].flags &
		    (MACNV_VK_PUSH_MIRROR_RANGE | MACNV_VK_PUSH_MIRROR_WRITE_RANGE))
			npseudo++;
	}
	*hw_alloc_out = NULL;
	if (npseudo == 0) {
		*nhw_out = npushes;
		return pushes;
	}
	const uint32_t nhw = npushes - npseudo;
	*nhw_out = nhw;
	if (nhw == 0)
		return NULL;
	struct macnv_vk_push *buf = stack_hw;
	if (nhw > 128u) {
		buf = malloc((size_t)nhw * sizeof(*buf));
		if (!buf)
			return NULL;
		*hw_alloc_out = buf;
	}
	uint32_t hi = 0;
	for (uint32_t i = 0; i < npushes; i++) {
		if (pushes[i].flags &
		    (MACNV_VK_PUSH_MIRROR_RANGE | MACNV_VK_PUSH_MIRROR_WRITE_RANGE))
			continue;
		buf[hi++] = pushes[i];
	}
	return buf;
}

void macnvd_vk_handle_exec_batch(struct macnvd_vk_device *vk, int peer_fd,
                                 struct macnv_client **cuda_slot, struct macnvd_vk_client **slot,
                                 const struct macnv_msg_hdr *hdrs, const uint8_t *const *payloads,
                                 uint32_t count)
{
	if (!vk || !cuda_slot || !slot || !hdrs || !payloads || count == 0)
		return;
	if (count == 1u) {
		macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, &hdrs[0], payloads[0], -1);
		return;
	}

	const struct macnvd_vk_ops *ops = vk->ops;
	uint32_t idx = 0;
	while (idx < count) {
		struct macnvd_vk_client *c = *slot;
		if (!c || c->latched_err != 0 || !ops->submit_mirrors || count - idx < 2u ||
		    hdrs[idx].op != MACNV_OP_VK_EXEC) {
			macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, &hdrs[idx], payloads[idx],
			                    -1);
			idx++;
			continue;
		}

		struct macnv_vk_exec_view x0;
		if (macnv_wire_vk_parse_exec(payloads[idx], hdrs[idx].payload_len, &x0) != 0) {
			macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, &hdrs[idx], payloads[idx],
			                    -1);
			idx++;
			continue;
		}
		const uint32_t cidx = find_chan(c, x0.hdr.chan_id);
		if (cidx == UINT32_MAX) {
			macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, &hdrs[idx], payloads[idx],
			                    -1);
			idx++;
			continue;
		}
		struct vk_chan *ch = c->chans[cidx];
		if (ch->head != NULL || ch->mb_nruns > 0 || ch->vm->nmirrors == 0 ||
		    (ch->engines & MACNV_VK_ENGINE_COPY) == 0) {
			macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, &hdrs[idx], payloads[idx],
			                    -1);
			idx++;
			continue;
		}

		/* Check M_0 eligibility: must be a plain MIRROR_SYNC reader with satisfied waits. */
		bool m0_sync = false, m0_drain = false, m0_writes = false;
		uint32_t m0_nranges = 0;
		for (uint32_t i = 0; i < x0.hdr.npushes; i++) {
			const uint32_t fl = x0.pushes[i].flags;
			if (fl & MACNV_VK_PUSH_MIRROR_RANGE)
				m0_nranges++;
			else if (fl & MACNV_VK_PUSH_MIRROR_WRITE_RANGE)
				m0_writes = true;
			else {
				if (fl & MACNV_VK_PUSH_MIRROR_SYNC)
					m0_sync = true;
				if (fl & MACNV_VK_PUSH_MIRROR_DRAIN)
					m0_drain = true;
			}
		}
		const uint32_t nw0 = x0.hdr.nwaits;
		if (!m0_sync || m0_drain || m0_writes ||
		    to_sem_ops(c, ch->vm, x0.waits, nw0, vk->sem_waits, vk->exec_syncs) != 0 ||
		    to_sem_ops(c, ch->vm, x0.signals, x0.hdr.nsignals, vk->sem_signals,
		               vk->exec_syncs + nw0) != 0 ||
		    !exec_waits_all_satisfied(ops, ch->vm, vk->sem_waits, nw0)) {
			macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, &hdrs[idx], payloads[idx],
			                    -1);
			idx++;
			continue;
		}

		/* Build union of requested VA ranges and extend through compatible NOREPLY
		 * same-channel followers (no drains, no mirror writes, no unsatisfied waits). */
		struct vk_va_interval union_iv[128];
		uint32_t n_union = 0;
		bool union_full_vm = (m0_nranges == 0);
		bool union_had_overflow = false;
		if (!union_full_vm) {
			for (uint32_t i = 0; i < x0.hdr.npushes; i++) {
				if ((x0.pushes[i].flags & MACNV_VK_PUSH_MIRROR_RANGE) == 0)
					continue;
				const uint64_t lo = x0.pushes[i].va;
				const uint64_t hi = lo + (uint64_t)x0.pushes[i].size_bytes;
				if (!vk_va_interval_union_add(union_iv, &n_union, 128u, lo, hi)) {
					union_full_vm = true;
					union_had_overflow = true;
					break;
				}
			}
		}

		enum { VK_COALESCE_MAX = 32 };
		struct macnv_vk_exec_view views[VK_COALESCE_MAX];
		bool view_sync[VK_COALESCE_MAX];
		views[0] = x0;
		view_sync[0] = true;
		uint32_t run_len = 1u;
		uint32_t nsync_execs = 1u;
		const uint32_t max_run =
			(count - idx) < VK_COALESCE_MAX ? (count - idx) : VK_COALESCE_MAX;

		for (uint32_t k = 1u; k < max_run; k++) {
			const uint32_t pos = idx + k;
			if (hdrs[pos].op != MACNV_OP_VK_EXEC ||
			    (hdrs[pos].flags & MACNV_FLAG_NOREPLY) == 0)
				break;
			struct macnv_vk_exec_view xk;
			if (macnv_wire_vk_parse_exec(payloads[pos], hdrs[pos].payload_len, &xk) !=
			            0 ||
			    xk.hdr.chan_id != ch->id)
				break;
			bool ks = false, kd = false, kw = false;
			uint32_t knr = 0;
			for (uint32_t i = 0; i < xk.hdr.npushes; i++) {
				const uint32_t fl = xk.pushes[i].flags;
				if (fl & MACNV_VK_PUSH_MIRROR_RANGE)
					knr++;
				else if (fl & MACNV_VK_PUSH_MIRROR_WRITE_RANGE)
					kw = true;
				else {
					if (fl & MACNV_VK_PUSH_MIRROR_SYNC)
						ks = true;
					if (fl & MACNV_VK_PUSH_MIRROR_DRAIN)
						kd = true;
				}
			}
			if (kd || kw)
				break;
			const uint32_t nwk = xk.hdr.nwaits;
			if (to_sem_ops(c, ch->vm, xk.waits, nwk, vk->sem_waits, vk->exec_syncs) !=
			            0 ||
			    to_sem_ops(c, ch->vm, xk.signals, xk.hdr.nsignals, vk->sem_signals,
			               vk->exec_syncs + nwk) != 0 ||
			    !exec_waits_all_satisfied(ops, ch->vm, vk->sem_waits, nwk))
				break;

			if (ks) {
				if (knr == 0) {
					union_full_vm = true;
				} else if (!union_full_vm) {
					for (uint32_t i = 0; i < xk.hdr.npushes; i++) {
						if ((xk.pushes[i].flags &
						     MACNV_VK_PUSH_MIRROR_RANGE) == 0)
							continue;
						const uint64_t lo = xk.pushes[i].va;
						const uint64_t hi =
							lo + (uint64_t)xk.pushes[i].size_bytes;
						if (!vk_va_interval_union_add(union_iv, &n_union,
						                              128u, lo, hi)) {
							union_full_vm = true;
							union_had_overflow = true;
							break;
						}
					}
				}
				nsync_execs++;
			}
			views[run_len] = xk;
			view_sync[run_len] = ks;
			run_len++;
		}

		/* Only coalesce when at least two MIRROR_SYNC execs share the scan. */
		if (nsync_execs < 2u) {
			macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, &hdrs[idx], payloads[idx],
			                    -1);
			idx++;
			continue;
		}

		/* Refresh epochs & check foreign writers/sibling mirror pins for the union. */
		const uint64_t now_ns = macnvd_vk_now_ns();
		const uint32_t arrival_epoch =
			ch->vm->next_epoch > 0 ? ch->vm->next_epoch - 1u : 0u;
		vm_refresh_write_epochs(vk, c, ch->vm);

		bool other_mirror_busy = false;
		for (uint32_t i = 0; i < c->nchans; i++) {
			struct vk_chan *och = c->chans[i];
			if (och->vm != ch->vm || och == ch ||
			    (!och->mirror_inflight && och->mb_nruns == 0))
				continue;
			if (!chan_refresh_mirror_pins(vk, och))
				other_mirror_busy = true;
		}

		const struct vk_mirror_map *scan_maps = ch->vm->mirrors;
		uint32_t scan_n = ch->vm->nmirrors;
		struct vk_mirror_map sub_maps[128];
		enum mirror_scan_scope scope = MIRROR_SCOPE_FULL_VM;
		if (!union_full_vm) {
			uint32_t nsub =
				n_union > 0 ? intersect_mirror_intervals(ch->vm, union_iv, n_union,
			                                                 sub_maps, 128u)
					    : 0u;
			if (nsub != UINT32_MAX) {
				scan_maps = sub_maps;
				scan_n = nsub;
				scope = MIRROR_SCOPE_RANGED;
			} else {
				scope = MIRROR_SCOPE_RANGE_OVERFLOW;
			}
		} else if (union_had_overflow) {
			scope = MIRROR_SCOPE_RANGE_OVERFLOW;
		}

		/* If a foreign-channel live write overlaps the union, fall back to individual
		 * execution so exact per-exec epoch blocking/queuing runs cleanly. */
		if (scan_n > 0) {
			uint32_t fep = vm_maps_find_foreign_epoch(ch->vm, scan_maps, scan_n, ch->id,
			                                          arrival_epoch, 0u);
			if (fep == 0)
				fep = vm_has_pending_foreign_writer(c, ch, arrival_epoch);
			if (fep != 0) {
				for (uint32_t k = 0; k < run_len; k++)
					macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot,
					                    &hdrs[idx + k], payloads[idx + k], -1);
				idx += run_len;
				continue;
			}
		}

		if (other_mirror_busy && scan_n > 0) {
			vk->mirror_stats.other_busy_whole_scans++;
			ch->vm->mirror_stats.other_busy_whole_scans++;
		}

		uint32_t nruns = 0;
		int scan_rc = collect_mirror_runs(vk, ch->vm, ch->id, 0u, scan_maps, scan_n,
		                                  other_mirror_busy, scope, &nruns);
		if (scan_rc != 0 || nruns > VK_MIRROR_MAX_RUNS) {
			for (uint32_t k = 0; k < run_len; k++)
				macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, &hdrs[idx + k],
				                    payloads[idx + k], -1);
			idx += run_len;
			continue;
		}

		/* Submit M_0 with the coalesced mirror copies. */
		struct macnv_vk_push stack_hw[128];
		struct macnv_vk_push *hw_alloc = NULL;
		uint32_t nhw0 = 0;
		const struct macnv_vk_push *hw0 =
			strip_pseudo_pushes(x0.pushes, x0.hdr.npushes, stack_hw, &hw_alloc, &nhw0);
		if (nhw0 > 0 && !hw0) {
			for (uint32_t k = 0; k < run_len; k++)
				macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, &hdrs[idx + k],
				                    payloads[idx + k], -1);
			idx += run_len;
			continue;
		}
		(void)to_sem_ops(c, ch->vm, x0.waits, nw0, vk->sem_waits, vk->exec_syncs);
		(void)to_sem_ops(c, ch->vm, x0.signals, x0.hdr.nsignals, vk->sem_signals,
		                 vk->exec_syncs + nw0);

		uint32_t prev_pins = 0;
		int rc = 0;
		if (nruns > 0)
			rc = chan_pin_mirror_commits(ch, vk->mirror_commits, nruns, &prev_pins);
		if (rc == 0) {
			if (nruns > 0)
				rc = ops->submit_mirrors(ops->ctx, ch->drv, vk->sem_waits, nw0,
				                         vk->mirror_runs, nruns, hw0, nhw0,
				                         vk->sem_signals, x0.hdr.nsignals);
			else
				rc = ops->submit(ops->ctx, ch->drv, vk->sem_waits, nw0, hw0, nhw0,
				                 vk->sem_signals, x0.hdr.nsignals);
			if (rc != 0 && nruns > 0)
				chan_unpin_mirror_bos_from(ch, prev_pins, false);
		}

		if (rc != 0) {
			free(hw_alloc);
			if (rc == -MACNV_LX_EAGAIN || rc == -MACNV_LX_ENOMEM) {
				/* M_0 was not accepted due to backpressure/OOM: fall back to
				 * normal single-exec handling so M_0 and all followers queue
				 * cleanly with unstripped pseudo-pushes and exact reply/latch
				 * semantics. */
				for (uint32_t k = 0; k < run_len; k++)
					macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot,
					                    &hdrs[idx + k], payloads[idx + k], -1);
			} else {
				/* Hard submit error on M_0: report/latch directly without retrying
				 * M_0 on hardware (replying M_0 delivers rc directly without
				 * latching; NOREPLY followers ignore c->latched_err by design). */
				const bool reply0 = !(hdrs[idx].flags & MACNV_FLAG_NOREPLY);
				if (rc == -MACNV_LX_EIO)
					vm_check_fault_now(vk, ch->vm, now_ns);
				report_failure(c, vk->exec_syncs + nw0, x0.hdr.nsignals, reply0,
				               rc);
				if (reply0)
					(void)send_reply(peer_fd, &hdrs[idx], 0, rc, NULL, 0, NULL,
					                 0);
				for (uint32_t k = 1u; k < run_len; k++)
					macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot,
					                    &hdrs[idx + k], payloads[idx + k], -1);
			}
			idx += run_len;
			continue;
		}

		/* Stamp BO mirror pins against M_0's own hardware fence right after M_0 submits:
		 * only M_0 executes the daemon's CE mirror DMAs, while followers M_1..M_{last}
		 * execute zero daemon DMAs and must not over-pin M_0's BOs across unrelated
		 * followers (e.g. a follower waiting in-band on a host vkSetEvent). */
		uint64_t copied = 0;
		if (nruns > 0) {
			for (uint32_t ri = 0; ri < nruns; ri++)
				copied += vk->mirror_commits[ri].size_bytes;
			commit_mirror_runs(vk, ch, 0u, 0, nruns);
			chan_stamp_mirror_pins(c, ch, vk->mirror_commits, nruns);
		}
		const uint8_t eflags0 =
			(uint8_t)(VK_EXEC_JFLAG_MIRROR_SYNC |
		                  (scope != MIRROR_SCOPE_RANGED ? VK_EXEC_JFLAG_FULL_VM : 0u) |
		                  (other_mirror_busy ? VK_EXEC_JFLAG_OTHER_BUSY : 0u));
		vm_journal_exec(ch->vm, now_ns, ch, nhw0, n_union, nruns, copied, hw0, eflags0);
		free(hw_alloc);
		if (!(hdrs[idx].flags & MACNV_FLAG_NOREPLY))
			(void)send_reply(peer_fd, &hdrs[idx], 0, 0, NULL, 0, NULL, 0);

		/* Submit NOREPLY followers M_1..M_{run_len-1} with 0 mirror copies. */
		uint32_t coalesced_execs = 1u;
		uint32_t saved_scans = 0u;
		uint32_t fallback_from = run_len;
		for (uint32_t k = 1u; k < run_len; k++) {
			const struct macnv_vk_exec_view *xk = &views[k];
			const uint32_t nwk = xk->hdr.nwaits;
			struct macnv_vk_push *hwk_alloc = NULL;
			uint32_t nhwk = 0;
			const struct macnv_vk_push *hwk = strip_pseudo_pushes(
				xk->pushes, xk->hdr.npushes, stack_hw, &hwk_alloc, &nhwk);
			if (nhwk > 0 && !hwk) {
				fallback_from = k;
				break;
			}
			(void)to_sem_ops(c, ch->vm, xk->waits, nwk, vk->sem_waits, vk->exec_syncs);
			(void)to_sem_ops(c, ch->vm, xk->signals, xk->hdr.nsignals, vk->sem_signals,
			                 vk->exec_syncs + nwk);
			int fk_rc = ops->submit(ops->ctx, ch->drv, vk->sem_waits, nwk, hwk, nhwk,
			                        vk->sem_signals, xk->hdr.nsignals);
			if (fk_rc == 0) {
				vm_journal_exec(ch->vm, now_ns, ch, nhwk, 0, 0, 0, hwk,
				                view_sync[k] ? VK_EXEC_JFLAG_MIRROR_SYNC : 0u);
				free(hwk_alloc);
				coalesced_execs++;
				if (view_sync[k])
					saved_scans++;
				continue;
			}
			free(hwk_alloc);
			if (fk_rc == -MACNV_LX_EAGAIN) {
				/* Ring filled mid-batch: hand M_k..M_{run_len-1} with unstripped
				 * pseudo-pushes to normal op_exec so they queue safely onto
				 * ch->tail. */
				fallback_from = k;
				break;
			}
			/* Hard submission error on follower M_k. */
			if (fk_rc == -MACNV_LX_EIO)
				vm_check_fault_now(vk, ch->vm, now_ns);
			report_failure(c, vk->exec_syncs + nwk, xk->hdr.nsignals, false, fk_rc);
			fallback_from = k + 1u;
			break;
		}

		vk->mirror_stats.exec_rxq_total += coalesced_execs;
		if (coalesced_execs > 1u)
			vk->mirror_stats.exec_rxq_queued += coalesced_execs - 1u;
		if (saved_scans > 0) {
			vk->mirror_stats.coalesce_batches++;
			vk->mirror_stats.coalesce_execs += coalesced_execs;
			vk->mirror_stats.coalesce_scans_saved += saved_scans;
			ch->vm->mirror_stats.coalesce_batches++;
			ch->vm->mirror_stats.coalesce_execs += coalesced_execs;
			ch->vm->mirror_stats.coalesce_scans_saved += saved_scans;
		}

		for (uint32_t k = fallback_from; k < run_len; k++)
			macnvd_vk_handle_fd(vk, peer_fd, cuda_slot, slot, &hdrs[idx + k],
			                    payloads[idx + k], -1);
		idx += run_len;
	}
}

/* The rest of a disconnected client, once it has no channel left: syncs, then the VMs (what a
 * VM that could not be torn down mapped may still be reached by the GPU, so its BOs are given
 * up rather than freed), then BOs, then the connection's CUDA client. */
static void client_finish(struct macnvd_vk_client *c)
{
	const struct macnvd_vk_ops *ops = c->vk->ops;

	for (uint32_t i = 0; i < c->syncs.cap; i++) {
		if (c->syncs.keys[i]) {
			struct vk_sync *s = c->syncs.vals[i];

			(void)ops->sem_free(ops->ctx, s->vm->drv, s->slot);
			free(s);
		}
	}
	idmap_free(&c->syncs);
	while (c->nvms) {
		struct vk_vm *v = c->vms[--c->nvms];

		vm_free(v, ops->vm_destroy(ops->ctx, v->drv) != 0);
	}

	/* BOs: their VMs are gone, only bo->drv is used */
	for (uint32_t i = 0; i < c->bos.cap; i++) {
		if (!c->bos.keys[i])
			continue;
		struct vk_bo *bo = c->bos.vals[i];

		if (bo->reachable && bo->gart)
			ops->gart_forget(ops->ctx, bo->drv);
		else if (bo->reachable)
			ops->vram_forget(ops->ctx, bo->drv);
		else
			(void)(bo->gart ? ops->gart_free(ops->ctx, bo->drv)
			                : ops->vram_free(ops->ctx, bo->drv));
		if (bo->mirror_drv) {
			if (bo->reachable)
				ops->vram_forget(ops->ctx, bo->mirror_drv);
			else
				(void)ops->vram_free(ops->ctx, bo->mirror_drv);
		}
		free(bo->page_epochs);
		free(bo->hash_valid);
		free(bo->page_hashes);
		free(bo);
	}
	idmap_free(&c->bos);

	/* only now, with its slab slices given back, may the connection's slabs be retained or
	 * released */
	macnvd_cuda_client_destroy(c->cc);
	free(c);
}

void macnvd_vk_client_destroy(struct macnvd_vk_client *c)
{
	if (!c)
		return;
	struct macnvd_vk_device *vk = c->vk;
	const struct macnvd_vk_ops *ops = vk->ops;
	const uint64_t now = macnvd_vk_now_ns();

	if (c->peak_gart_bytes >= VK_DIAG_DISCONNECT_PEAK_MIN_BYTES) {
		fprintf(stderr,
		        "[macnvd-vk] client disconnect peak (owner=%llu pid=%d): "
		        "peak_gart=%llu MiB (mirrored=%llu MiB, cached=%llu MiB, "
		        "uncached=%llu MiB) max_gart_bo=%llu KiB (%s)\n",
		        (unsigned long long)macnvd_cuda_client_id(c->cc),
		        (int)macnvd_cuda_client_peer_pid(c->cc),
		        (unsigned long long)(c->peak_gart_bytes >> 20),
		        (unsigned long long)(c->peak_mir_bytes >> 20),
		        (unsigned long long)(c->peak_cached_bytes >> 20),
		        (unsigned long long)(c->peak_unc_bytes >> 20),
		        (unsigned long long)(c->max_gart_bo_size >> 10),
		        gart_kind_name(c->max_gart_bo_kind));
		fflush(stderr);
	}

	/* 1. The connection is gone: nothing is sent, and nothing pending is answered or run. */
	c->fd = -1;
	while (c->waits)
		wait_free(c, wait_unlink(c, &c->waits));
	for (uint32_t i = 0; i < c->nvms; i++) {
		while (c->vms[i]->head)
			free(job_pop(c, c->vms[i]));
	}

	/* 2. Idle channels close now; those with work in flight are retired by macnvd_vk_tick(). */
	for (uint32_t i = c->nchans; i-- > 0;) {
		struct vk_chan *ch = c->chans[i];

		chan_cancel_execs(c, ch);
		if (!ch->closing && ops->chan_idle(ops->ctx, ch->drv))
			(void)chan_release(c, i);
		else
			chan_close_later(vk, ch, now);
	}

	/* 3. The rest goes once the last channel has. */
	client_unlink(c);
	if (c->nchans == 0) {
		client_finish(c);
		return;
	}
	c->dead = true;
	c->next = vk->retiring;
	if (vk->retiring)
		vk->retiring->prev = c;
	vk->retiring = c;
}
