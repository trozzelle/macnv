/*
 * Offline mock drivers for the macnvd Vulkan backend tests: a struct macnvd_vk_ops whose
 * semaphore pages and GART BOs live in real shared-memory slab files (so a client can map the fd
 * it is sent and read the semaphores), and the smallest struct macnvd_ops a macnvd_cuda_device
 * needs, recording slab retention (left out with MVK_NO_CUDA_MOCK). Every live object is
 * counted so a test can demand zero leaks; a log of driver calls lets it check ordering. Work
 * submitted to a channel retires, in order per channel, once its waits are reached and the test
 * runs the GPU (mvk_gpu_retire(), or on every driver call with gpu_auto); a ring of ring_cap
 * entries refuses more (-EAGAIN) until earlier work retires.
 * Header-only: include it from one test file per binary.
 */
#ifndef MACNVD_VK_MOCK_H
#define MACNVD_VK_MOCK_H

#include "macnvd_cuda.h"
#include "macnvd_vk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define MVK_SLABS 8u
#ifndef MVK_SLAB_BYTES
#define MVK_SLAB_BYTES (1u << 20)
#endif
#define MVK_SEM_SLOTS (MACNV_VK_SEM_PAGE_BYTES / 8u)
#define MVK_LOG 512

struct mvk_slab {
	int fd;
	uint8_t *base;
	uint64_t next; /* bump allocator */
};

struct mvk_chan;

struct mvk_vm {
	uint64_t *sem;
	uint8_t used[MVK_SEM_SLOTS];
	int nsems, nchans;
	struct mvk_chan *chans;
};

struct mvk_gart {
	uint32_t slab;
	uint64_t off, size;
};

struct mvk_call {
	char op[16];
	uint64_t va;
};

/* One submit, not yet retired. */
struct mvk_sub {
	struct mvk_chan *ch;
	uint64_t seq;
	uint32_t nwaits, nsignals;
	struct macnvd_vk_sem_op waits[4], signals[4];
};

#define MVK_SUBS 1024

struct mvk {
	struct mvk_slab slabs[MVK_SLABS];
	int live_vms, live_vram, live_gart, live_chans, live_sems;
	int kept_sem_pages, forgotten_vram, forgotten_gart;
	int order_violations;
	/* failure injection: the next call of that kind fails with this status */
	int fail_vm_destroy, fail_chan_destroy, fail_map, fail_submit;
	int fail_map_after; /* map, sparse and unmap calls fail_map lets through first */
	int submits;
	uint8_t last_vram_kind;
	bool last_gart_uncached;
	int map_gart_uncached_count;
	uint32_t last_nwaits, last_npushes, last_nsignals;
	struct macnvd_vk_sem_op last_waits[4], last_signals[4];
	struct macnv_vk_push last_pushes[4];
	uint32_t last_nmirrors;
	uint32_t total_mirror_submits;
	uint32_t total_mirror_copies;
	uint64_t total_mirror_bytes;
	struct macnvd_vk_mirror_copy last_mirrors[64];
	/* the GPU: work submitted and not yet retired, in submission order */
	struct mvk_sub subs[MVK_SUBS];
	int nsubs;
	int ring_cap; /* submits one channel may have in flight; 0: unbounded */
	int gpu_auto; /* the GPU runs on every submit and idle check, as a real one runs alone */
	struct mvk_call log[MVK_LOG];
	int nlog;
	/* vm_faulted calls so far, and a hook run once (then cleared) inside the next one, before it
	 * answers: the GPU making progress while the driver is asked */
	int vm_faulted_calls;
	void (*vm_faulted_hook)(struct mvk_vm *vm);
	uint64_t vram_total_override;
	uint64_t vram_free_override;
	bool has_vram_free_override;
	bool has_fault_info;
	struct macnvd_vk_fault_info fault_info;
	bool disable_chan_fence;
};

static struct mvk g_mvk;

static void mvk_log(const char *op, uint64_t va)
{
	if (g_mvk.nlog < MVK_LOG) {
		snprintf(g_mvk.log[g_mvk.nlog].op, sizeof(g_mvk.log[0].op), "%s", op);
		g_mvk.log[g_mvk.nlog].va = va;
		g_mvk.nlog++;
	}
}

/* Index in the log of the first call op at va (any va when va is UINT64_MAX), or -1. */
static inline int mvk_find(const char *op, uint64_t va)
{
	for (int i = 0; i < g_mvk.nlog; i++) {
		if (strcmp(g_mvk.log[i].op, op) == 0 && (va == UINT64_MAX || g_mvk.log[i].va == va))
			return i;
	}
	return -1;
}

static inline int mvk_count(const char *op)
{
	int n = 0;

	for (int i = 0; i < g_mvk.nlog; i++)
		n += strcmp(g_mvk.log[i].op, op) == 0;
	return n;
}

static inline void mvk_init(void)
{
	memset(&g_mvk, 0, sizeof(g_mvk));
	for (uint32_t i = 0; i < MVK_SLABS; i++) {
		char path[] = "/tmp/macnvd-vk-slab-XXXXXX";
		int fd = mkstemp(path);

		if (fd < 0 || unlink(path) != 0 || ftruncate(fd, MVK_SLAB_BYTES) != 0)
			abort();
		g_mvk.slabs[i].fd = fd;
		g_mvk.slabs[i].base =
			mmap(NULL, MVK_SLAB_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
		if (g_mvk.slabs[i].base == MAP_FAILED)
			abort();
		g_mvk.slabs[i].next = 0x4000; /* offset 0 is never handed out */
	}
}

static inline void mvk_fini(void)
{
	for (uint32_t i = 0; i < MVK_SLABS; i++) {
		munmap(g_mvk.slabs[i].base, MVK_SLAB_BYTES);
		close(g_mvk.slabs[i].fd);
	}
}

static inline int mvk_live_total(void)
{
	return g_mvk.live_vms + g_mvk.live_vram + g_mvk.live_gart + g_mvk.live_chans +
	       g_mvk.live_sems;
}

/* Semaphore pages come from slab owner % 4, GART BOs from 4 + owner % 4. */
static int mvk_carve(uint32_t slab, uint64_t size, struct macnvd_vk_mem *out)
{
	struct mvk_slab *s = &g_mvk.slabs[slab];
	uint64_t sz = (size + 0x3fffu) & ~0x3fffull;

	if (sz > MVK_SLAB_BYTES - s->next)
		return -MACNV_LX_ENOMEM;
	memset(out, 0, sizeof(*out));
	out->cpu = s->base + s->next;
	out->slab_id = slab;
	out->shm_fd = s->fd;
	out->slab_total_size = MVK_SLAB_BYTES;
	out->slab_offset = s->next;
	out->size = sz;
	memset(s->base + s->next, 0, sz);
	s->next += sz;
	return 0;
}

static int mvk_get_info(void *ctx, int32_t peer_pid, struct macnv_vk_info_resp *out)
{
	(void)ctx;
	(void)peer_pid;
	memset(out, 0, sizeof(*out));
	out->pci_vendor_id = 0x10de;
	out->pci_device_id = 0x2204;
	out->class_gpfifo = 0xc56f;
	out->class_3d = 0xc797;
	out->class_compute = 0xc7c0;
	out->class_copy = 0xc7b5;
	out->class_2d = 0x902d;
	out->class_i2m = 0xa140;
	out->gpc_count = 7;
	out->tpc_count = 41;
	out->mp_per_tpc = 2;
	out->sm_version = 0x806;
	out->max_push = 1020;
	out->sem_slots = MVK_SEM_SLOTS;
	out->vram_total_bytes =
		g_mvk.vram_total_override ? g_mvk.vram_total_override : (24ull << 30);
	out->vram_free_bytes =
		g_mvk.has_vram_free_override ? g_mvk.vram_free_override : out->vram_total_bytes;
	out->va_start = 4ull << 20;
	out->va_end = 1ull << 39;
	out->sem_va = 1ull << 39;
	out->gart_total_bytes = 1536ull << 20;
	out->gart_free_bytes = 1024ull << 20;
	snprintf(out->chip_name, sizeof(out->chip_name), "GA102");
	snprintf(out->device_name, sizeof(out->device_name), "Mock RTX 3090");
	return 0;
}

static int mvk_timestamp(void *ctx, uint64_t *ns)
{
	(void)ctx;
	*ns = 123456789ull;
	return 0;
}

static int mvk_vm_create(void *ctx, uint64_t owner, int32_t pid, void **vm_out,
                         struct macnvd_vk_mem *sem)
{
	(void)ctx;
	(void)pid;
	struct mvk_vm *vm = calloc(1, sizeof(*vm));
	int rc = mvk_carve((uint32_t)(owner % 4u), MACNV_VK_SEM_PAGE_BYTES, sem);

	if (!vm || rc != 0) {
		free(vm);
		return rc ? rc : -MACNV_LX_ENOMEM;
	}
	vm->sem = (uint64_t *)(g_mvk.slabs[sem->slab_id].base + sem->slab_offset);
	*vm_out = vm;
	g_mvk.live_vms++;
	mvk_log("vm_create", 0);
	return 0;
}

static int mvk_vm_destroy(void *ctx, void *p)
{
	struct mvk_vm *vm = p;
	int rc = g_mvk.fail_vm_destroy;

	(void)ctx;
	if (vm->nsems)
		g_mvk.order_violations++; /* syncs go before their VM */
	g_mvk.fail_vm_destroy = 0;
	if (vm->nchans && !rc)
		rc = -MACNV_LX_EIO; /* a channel that was not freed holds its VM, as in libtinynv */
	if (rc)
		g_mvk.kept_sem_pages++;
	g_mvk.live_vms--;
	mvk_log("vm_destroy", 0);
	free(vm);
	return rc;
}

static int mvk_sem_alloc(void *ctx, void *p, uint64_t initial, uint32_t *slot)
{
	struct mvk_vm *vm = p;

	(void)ctx;
	for (uint32_t i = 0; i < MVK_SEM_SLOTS; i++) {
		if (!vm->used[i]) {
			vm->used[i] = 1;
			vm->sem[i] = initial;
			*slot = i;
			vm->nsems++;
			g_mvk.live_sems++;
			return 0;
		}
	}
	return -MACNV_LX_ENOMEM;
}

static int mvk_sem_free(void *ctx, void *p, uint32_t slot)
{
	struct mvk_vm *vm = p;

	(void)ctx;
	if (slot >= MVK_SEM_SLOTS || !vm->used[slot])
		return -MACNV_LX_EINVAL;
	vm->used[slot] = 0;
	vm->nsems--;
	g_mvk.live_sems--;
	mvk_log("sem_free", slot);
	return 0;
}

static int mvk_sem_read(void *ctx, void *p, uint32_t slot, uint64_t *v)
{
	struct mvk_vm *vm = p;

	(void)ctx;
	if (slot >= MVK_SEM_SLOTS || !vm->used[slot])
		return -MACNV_LX_EINVAL;
	*v = __atomic_load_n(&vm->sem[slot], __ATOMIC_ACQUIRE);
	return 0;
}

static int mvk_sem_write(void *ctx, void *p, uint32_t slot, uint64_t v)
{
	struct mvk_vm *vm = p;

	(void)ctx;
	if (slot >= MVK_SEM_SLOTS || !vm->used[slot])
		return -MACNV_LX_EINVAL;
	__atomic_store_n(&vm->sem[slot], v, __ATOMIC_RELEASE);
	return 0;
}

struct mvk_vram {
	uint64_t size;
	uint32_t refs;
	bool leaked;
};

static int mvk_vram_alloc(void *ctx, uint64_t size, uint64_t align, void **bo, uint64_t *sz)
{
	const uint64_t a = align > 4096u ? align : 4096u;
	struct mvk_vram *rec = calloc(1, sizeof(*rec));

	(void)ctx;
	if (!rec)
		return -MACNV_LX_ENOMEM;
	rec->size = (size + a - 1u) & ~(a - 1u);
	rec->refs = 1;
	*sz = rec->size;
	*bo = rec;
	g_mvk.live_vram++;
	return 0;
}

static int mvk_vram_ref(void *ctx, void *bo)
{
	struct mvk_vram *rec = bo;

	(void)ctx;
	if (!rec || !rec->refs || rec->leaked)
		return -MACNV_LX_EINVAL;
	rec->refs++;
	return 0;
}

static int mvk_vram_free(void *ctx, void *bo)
{
	struct mvk_vram *rec = bo;

	(void)ctx;
	if (!rec || !rec->refs)
		return -MACNV_LX_EINVAL;
	if (--rec->refs == 0) {
		if (!rec->leaked)
			g_mvk.live_vram--;
		free(rec);
		mvk_log("vram_free", 0);
	}
	return 0;
}

static void mvk_vram_forget(void *ctx, void *bo)
{
	struct mvk_vram *rec = bo;

	(void)ctx;
	if (!rec || !rec->refs)
		return;
	if (!rec->leaked) {
		rec->leaked = true;
		g_mvk.live_vram--;
		g_mvk.forgotten_vram++;
	}
	if (--rec->refs == 0)
		free(rec);
}

static int mvk_gart_alloc(void *ctx, uint64_t owner, int32_t pid, uint64_t size,
                          struct macnvd_vk_mem *out)
{
	struct mvk_gart *g = malloc(sizeof(*g));
	int rc;

	(void)ctx;
	(void)pid;
	if (!g)
		return -MACNV_LX_ENOMEM;
	if ((rc = mvk_carve(4u + (uint32_t)(owner % 4u), size, out)) != 0) {
		free(g);
		return rc;
	}
	g->slab = out->slab_id;
	g->off = out->slab_offset;
	g->size = out->size;
	out->drv = g;
	g_mvk.live_gart++;
	return 0;
}

static int mvk_gart_free(void *ctx, void *drv)
{
	(void)ctx;
	free(drv);
	g_mvk.live_gart--;
	mvk_log("gart_free", 0);
	return 0;
}

static void mvk_gart_forget(void *ctx, void *drv)
{
	(void)ctx;
	free(drv);
	g_mvk.live_gart--;
	g_mvk.forgotten_gart++;
}

static int mvk_take_fail_map(void)
{
	int rc = g_mvk.fail_map;

	if (rc && g_mvk.fail_map_after > 0) {
		g_mvk.fail_map_after--;
		return 0;
	}
	g_mvk.fail_map = 0;
	return rc;
}

static int mvk_map_vram(void *ctx, void *vm, uint64_t va, uint64_t size, void *bo, uint64_t off,
                        uint8_t kind)
{
	(void)ctx;
	(void)vm;
	(void)size;
	(void)bo;
	(void)off;
	g_mvk.last_vram_kind = kind;
	mvk_log("map_vram", va);
	return mvk_take_fail_map();
}

static int mvk_map_gart(void *ctx, void *vm, uint64_t va, uint64_t size, void *drv, uint64_t off,
                        uint8_t kind, bool uncached)
{
	const struct mvk_gart *g = drv;

	(void)ctx;
	(void)vm;
	(void)kind;
	if (off > g->size || size > g->size - off)
		return -MACNV_LX_EINVAL;
	g_mvk.last_gart_uncached = uncached;
	if (uncached)
		g_mvk.map_gart_uncached_count++;
	mvk_log("map_gart", va);
	return mvk_take_fail_map();
}

static int mvk_map_sparse(void *ctx, void *vm, uint64_t va, uint64_t size)
{
	(void)ctx;
	(void)vm;
	(void)size;
	mvk_log("map_sparse", va);
	return mvk_take_fail_map();
}

static int mvk_unmap(void *ctx, void *vm, uint64_t va, uint64_t size)
{
	(void)ctx;
	(void)vm;
	(void)size;
	mvk_log("unmap", va);
	return mvk_take_fail_map();
}

struct mvk_chan {
	struct mvk_vm *vm;
	struct mvk_chan *next;
	int inflight; /* its submits not yet retired */
	uint64_t submitted_seq;
	uint64_t work_done_seq;
	uint64_t retired_seq;
	bool faulted;
};

static int mvk_chan_create(void *ctx, void *vm, uint32_t mask, void **out)
{
	struct mvk_chan *ch = malloc(sizeof(*ch));

	(void)ctx;
	(void)mask;
	if (!ch)
		return -MACNV_LX_ENOMEM;
	ch->vm = vm;
	ch->next = ch->vm->chans;
	ch->vm->chans = ch;
	ch->inflight = 0;
	ch->submitted_seq = 0;
	ch->work_done_seq = 0;
	ch->retired_seq = 0;
	ch->faulted = false;
	ch->vm->nchans++;
	*out = ch;
	g_mvk.live_chans++;
	return 0;
}

/* Whether a submit's waits are all reached. */
static int mvk_sub_ready(const struct mvk_sub *s)
{
	for (uint32_t i = 0; i < s->nwaits; i++) {
		if (__atomic_load_n(&s->ch->vm->sem[s->waits[i].slot], __ATOMIC_ACQUIRE) <
		    s->waits[i].value)
			return 0;
	}
	return 1;
}

/* The GPU runs: each channel's oldest submits whose waits are reached retire, in order, their
 * signals landing in the semaphore pages, until nothing more can. */
static inline void mvk_gpu_retire(void)
{
	for (int progress = 1; progress;) {
		progress = 0;
		for (int i = 0; i < g_mvk.nsubs; i++) {
			struct mvk_sub *s = &g_mvk.subs[i];
			int first = 1;

			for (int j = 0; j < i && first; j++)
				first = g_mvk.subs[j].ch != s->ch;
			if (!first || !mvk_sub_ready(s))
				continue;
			if (s->seq > s->ch->work_done_seq)
				s->ch->work_done_seq = s->seq;
			for (uint32_t k = 0; k < s->nsignals; k++)
				__atomic_store_n(&s->ch->vm->sem[s->signals[k].slot],
				                 s->signals[k].value, __ATOMIC_RELEASE);
			if (s->seq > s->ch->retired_seq)
				s->ch->retired_seq = s->seq;
			s->ch->inflight--;
			memmove(s, s + 1, (size_t)(g_mvk.nsubs - i - 1) * sizeof(*s));
			g_mvk.nsubs--;
			i--;
			progress = 1;
		}
	}
}

/* Retire at most one oldest ready submit (across all channels, or only on `only_ch`). */
static inline bool mvk_gpu_retire_one(struct mvk_chan *only_ch)
{
	for (int i = 0; i < g_mvk.nsubs; i++) {
		struct mvk_sub *s = &g_mvk.subs[i];
		if (only_ch && s->ch != only_ch)
			continue;
		int first = 1;
		for (int j = 0; j < i && first; j++)
			first = g_mvk.subs[j].ch != s->ch;
		if (!first || !mvk_sub_ready(s))
			continue;
		if (s->seq > s->ch->work_done_seq)
			s->ch->work_done_seq = s->seq;
		for (uint32_t k = 0; k < s->nsignals; k++)
			__atomic_store_n(&s->ch->vm->sem[s->signals[k].slot], s->signals[k].value,
			                 __ATOMIC_RELEASE);
		if (s->seq > s->ch->retired_seq)
			s->ch->retired_seq = s->seq;
		s->ch->inflight--;
		memmove(s, s + 1, (size_t)(g_mvk.nsubs - i - 1) * sizeof(*s));
		g_mvk.nsubs--;
		return true;
	}
	return false;
}

static int mvk_chan_destroy(void *ctx, void *p)
{
	struct mvk_chan *ch = p;
	int rc = g_mvk.fail_chan_destroy;
	int n = 0;

	(void)ctx;
	g_mvk.fail_chan_destroy = 0;
	/* one GSP-RM would not free keeps its VM, as libtinynv does */
	if (!rc)
		ch->vm->nchans--;
	for (struct mvk_chan **pp = &ch->vm->chans; *pp; pp = &(*pp)->next) {
		if (*pp == ch) {
			*pp = ch->next;
			break;
		}
	}
	/* work it never retired goes with it */
	for (int i = 0; i < g_mvk.nsubs; i++) {
		if (g_mvk.subs[i].ch != ch)
			g_mvk.subs[n++] = g_mvk.subs[i];
	}
	g_mvk.nsubs = n;
	free(ch);
	g_mvk.live_chans--;
	mvk_log("chan_destroy", 0);
	return rc;
}

static bool mvk_chan_idle(void *ctx, void *p)
{
	struct mvk_chan *ch = p;

	(void)ctx;
	if (g_mvk.gpu_auto)
		mvk_gpu_retire();
	return ch->inflight == 0;
}

static bool mvk_chan_fence(void *ctx, void *p, uint64_t *submitted_out, uint64_t *work_done_out,
                           uint64_t *retired_out)
{
	struct mvk_chan *ch = p;

	(void)ctx;
	if (g_mvk.disable_chan_fence)
		return false;
	if (g_mvk.gpu_auto)
		mvk_gpu_retire();
	if (submitted_out)
		*submitted_out = ch->submitted_seq;
	if (work_done_out)
		*work_done_out = ch->work_done_seq;
	if (retired_out)
		*retired_out = ch->retired_seq;
	return true;
}

static bool mvk_vm_faulted(void *ctx, void *p)
{
	const struct mvk_vm *vm = p;

	(void)ctx;
	g_mvk.vm_faulted_calls++;
	if (g_mvk.vm_faulted_hook) {
		void (*hook)(struct mvk_vm *) = g_mvk.vm_faulted_hook;

		g_mvk.vm_faulted_hook = NULL;
		hook((struct mvk_vm *)vm);
	}
	for (const struct mvk_chan *ch = vm->chans; ch; ch = ch->next) {
		if (ch->faulted)
			return true;
	}
	return false;
}

static bool mvk_vm_fault_info(void *ctx, void *p, struct macnvd_vk_fault_info *out)
{
	(void)ctx;
	(void)p;
	if (!g_mvk.has_fault_info || !out)
		return false;
	*out = g_mvk.fault_info;
	return true;
}

static int mvk_submit(void *ctx, void *p, const struct macnvd_vk_sem_op *waits, uint32_t nwaits,
                      const struct macnv_vk_push *pushes, uint32_t npushes,
                      const struct macnvd_vk_sem_op *signals, uint32_t nsignals)
{
	struct mvk_chan *ch = p;
	int rc = g_mvk.fail_submit;

	(void)ctx;
	g_mvk.fail_submit = 0;
	if (rc)
		return rc;
	if (ch->faulted)
		return -MACNV_LX_EIO;
	if (g_mvk.gpu_auto)
		mvk_gpu_retire();
	if (g_mvk.ring_cap && ch->inflight >= g_mvk.ring_cap)
		return -MACNV_LX_EAGAIN;
	if (g_mvk.nsubs == MVK_SUBS)
		abort();
	g_mvk.submits++;
	g_mvk.last_nwaits = nwaits;
	g_mvk.last_npushes = npushes;
	g_mvk.last_nsignals = nsignals;
	for (uint32_t i = 0; i < nwaits && i < 4u; i++)
		g_mvk.last_waits[i] = waits[i];
	for (uint32_t i = 0; i < npushes && i < 4u; i++)
		g_mvk.last_pushes[i] = pushes[i];
	for (uint32_t i = 0; i < nsignals && i < 4u; i++)
		g_mvk.last_signals[i] = signals[i];
	struct mvk_sub *s = &g_mvk.subs[g_mvk.nsubs++];
	s->ch = ch;
	s->seq = ++ch->submitted_seq;
	s->nwaits = nwaits < 4u ? nwaits : 4u;
	s->nsignals = nsignals < 4u ? nsignals : 4u;
	memcpy(s->waits, waits, s->nwaits * sizeof(*waits));
	memcpy(s->signals, signals, s->nsignals * sizeof(*signals));
	ch->inflight++;
	return 0;
}

static int mvk_submit_mirrors(void *ctx, void *p, const struct macnvd_vk_sem_op *waits,
                              uint32_t nwaits, const struct macnvd_vk_mirror_copy *mirrors,
                              uint32_t nmirrors, const struct macnv_vk_push *pushes,
                              uint32_t npushes, const struct macnvd_vk_sem_op *signals,
                              uint32_t nsignals)
{
	int rc = mvk_submit(ctx, p, waits, nwaits, pushes, npushes, signals, nsignals);
	if (rc != 0)
		return rc;
	g_mvk.last_nmirrors = nmirrors;
	if (nmirrors > 0) {
		g_mvk.total_mirror_submits++;
		g_mvk.total_mirror_copies += nmirrors;
		for (uint32_t i = 0; i < nmirrors; i++) {
			g_mvk.total_mirror_bytes += mirrors[i].size_bytes;
			if (i < 64u)
				g_mvk.last_mirrors[i] = mirrors[i];
		}
	}
	return 0;
}

static const struct macnvd_vk_ops g_mvk_ops = {
	.ctx = &g_mvk,
	.get_info = mvk_get_info,
	.timestamp = mvk_timestamp,
	.vm_create = mvk_vm_create,
	.vm_destroy = mvk_vm_destroy,
	.sem_alloc = mvk_sem_alloc,
	.sem_free = mvk_sem_free,
	.sem_read = mvk_sem_read,
	.sem_write = mvk_sem_write,
	.vram_alloc = mvk_vram_alloc,
	.vram_ref = mvk_vram_ref,
	.vram_free = mvk_vram_free,
	.vram_forget = mvk_vram_forget,
	.gart_alloc = mvk_gart_alloc,
	.gart_free = mvk_gart_free,
	.gart_forget = mvk_gart_forget,
	.map_vram = mvk_map_vram,
	.map_gart = mvk_map_gart,
	.map_sparse = mvk_map_sparse,
	.unmap = mvk_unmap,
	.chan_create = mvk_chan_create,
	.chan_destroy = mvk_chan_destroy,
	.chan_idle = mvk_chan_idle,
	.chan_fence = mvk_chan_fence,
	.submit = mvk_submit,
	.submit_mirrors = mvk_submit_mirrors,
	.vm_faulted = mvk_vm_faulted,
	.vm_fault_info = mvk_vm_fault_info,
};

/* ------------------------------------------------------------------------- */
/* The smallest CUDA driver a macnvd_cuda_device runs on                     */
/* ------------------------------------------------------------------------- */

/* A test with a CUDA mock of its own defines MVK_NO_CUDA_MOCK. */
#ifndef MVK_NO_CUDA_MOCK

static struct {
	int retained, released, released_retained;
	int32_t last_retain_pid;
} g_mcu;

static int mcu_init(void *ctx, const struct macnvd_cuda_config *cfg,
                    struct macnv_cuda_info_resp *info, char *chip, size_t chip_sz)
{
	(void)ctx;
	(void)cfg;
	info->vendor_id = 0x10de;
	info->device_id = 0x2204;
	snprintf(chip, chip_sz, "GA102");
	return 0;
}

static int mcu_get_props(void *ctx, struct macnv_cuda_info_resp *out)
{
	(void)ctx;
	out->cc_major = 8;
	out->cc_minor = 6;
	out->sm_count = 82;
	snprintf(out->name, sizeof(out->name), "Mock RTX 3090");
	return 0;
}

static int mcu_mem_info(void *ctx, uint64_t *f, uint64_t *t)
{
	(void)ctx;
	*f = *t = 24ull << 30;
	return 0;
}

static int mcu_malloc(void *ctx, size_t n, uint64_t *out)
{
	(void)ctx;
	(void)n;
	*out = 0x100000000ull;
	return 0;
}

static int mcu_free(void *ctx, uint64_t p)
{
	(void)ctx;
	(void)p;
	return 0;
}

static int mcu_htod(void *ctx, void *s, uint64_t d, const void *src, size_t n)
{
	(void)ctx, (void)s, (void)d, (void)src, (void)n;
	return 0;
}

static int mcu_dtoh(void *ctx, void *s, void *dst, uint64_t src, size_t n)
{
	(void)ctx, (void)s, (void)dst, (void)src, (void)n;
	return 0;
}

static int mcu_dtod(void *ctx, void *s, uint64_t d, uint64_t src, size_t n)
{
	(void)ctx, (void)s, (void)d, (void)src, (void)n;
	return 0;
}

static int mcu_memset(void *ctx, void *s, uint64_t d, uint32_t v, size_t n)
{
	(void)ctx, (void)s, (void)d, (void)v, (void)n;
	return 0;
}

static int mcu_mod_load(void *ctx, const void *img, size_t len, void **out)
{
	(void)ctx, (void)img, (void)len;
	*out = &g_mcu;
	return 0;
}

static int mcu_mod_unload(void *ctx, void *m)
{
	(void)ctx, (void)m;
	return 0;
}

static int mcu_get_kernel(void *ctx, void *m, const char *name, void **k,
                          struct macnv_cuda_get_kernel_resp *info)
{
	(void)ctx, (void)m, (void)name, (void)info;
	*k = &g_mcu;
	return 0;
}

static int mcu_launch(void *ctx, void *s, void *k, uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t bx, uint32_t by, uint32_t bz, uint32_t sm, const void *p,
                      size_t plen)
{
	(void)ctx, (void)s, (void)k, (void)gx, (void)gy, (void)gz, (void)bx, (void)by, (void)bz;
	(void)sm, (void)p, (void)plen;
	return 0;
}

static int mcu_create(void *ctx, uint32_t fl, void **out)
{
	(void)ctx, (void)fl;
	*out = &g_mcu;
	return 0;
}

static int mcu_handle(void *ctx, void *h)
{
	(void)ctx, (void)h;
	return 0;
}

static int mcu_record(void *ctx, void *e, void *s)
{
	(void)ctx, (void)e, (void)s;
	return 0;
}

static void mcu_release_owner(void *ctx, uint64_t owner)
{
	(void)ctx, (void)owner;
	g_mcu.released++;
}

static void mcu_retain_owner(void *ctx, uint64_t owner, int32_t pid)
{
	(void)ctx, (void)owner;
	g_mcu.retained++;
	g_mcu.last_retain_pid = pid;
}

static void mcu_release_retained(void *ctx, int32_t pid)
{
	(void)ctx, (void)pid;
	g_mcu.released_retained++;
}

static const struct macnvd_ops g_mcu_ops = {
	.init = mcu_init,
	.get_props = mcu_get_props,
	.mem_info = mcu_mem_info,
	.malloc_dev = mcu_malloc,
	.free_dev = mcu_free,
	.memcpy_htod = mcu_htod,
	.memcpy_dtoh = mcu_dtoh,
	.memcpy_dtod = mcu_dtod,
	.memset_dev = mcu_memset,
	.module_load = mcu_mod_load,
	.module_unload = mcu_mod_unload,
	.get_kernel = mcu_get_kernel,
	.launch = mcu_launch,
	.stream_create = mcu_create,
	.stream_destroy = mcu_handle,
	.stream_sync = mcu_handle,
	.event_create = mcu_create,
	.event_destroy = mcu_handle,
	.event_record = mcu_record,
	.event_sync = mcu_handle,
	.slab_release_owner = mcu_release_owner,
	.slab_retain_owner = mcu_retain_owner,
	.slab_release_retained = mcu_release_retained,
};
#endif /* MVK_NO_CUDA_MOCK */

#endif /* MACNVD_VK_MOCK_H */
