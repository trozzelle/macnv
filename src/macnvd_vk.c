/*
 * macnv: macnvd_vk.c
 *
 * Wire v3 Vulkan opcodes (0x001..0x00F) over an injectable driver (struct macnvd_vk_ops).
 *
 * Every object a client names is a non-zero 32-bit id resolved only in that client's own tables,
 * so one connection can never reach another's. Lifetimes are enforced here, before the driver is
 * asked: a VM outlives its channels, syncs, BOs and queued binds; a BO outlives every range of
 * its VM recorded as mapping it and every queued bind naming it; a sync outlives every pending
 * wait and queued bind naming it. The record of which ranges map which BO is conservative: a map
 * that failed part way leaves the BO recorded as mapped there, so its memory is never released
 * while the GPU might still reach it.
 *
 * Nothing here blocks on the GPU. A VK_VM_BIND with waits (or behind a queued one of the same
 * VM) is validated, queued and answered at once, then run by macnvd_vk_tick() once its waits are
 * reached; a VK_SYNC_WAIT that is not yet satisfied is answered by macnvd_vk_tick() when it is,
 * or when its deadline passes.
 */

#include "macnvd_vk.h"

#include "macnvd_cuda.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Ranges one VM may record as mapping BOs; a client splitting ranges past it gets ENOSPC. */
#define VK_MAX_RANGES_PER_VM (1u << 18)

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

struct vk_bo {
	uint32_t id;
	bool gart;
	struct vk_vm *vm;
	void *drv; /* VRAM BO, or the GART slice's driver handle */
	uint64_t size;
	uint32_t map_count; /* ranges of its VM recorded as mapping it */
	uint32_t bind_refs; /* queued binds naming it */
	bool reachable;     /* its VM could not be torn down while mapping it: never reuse it */
};

struct vk_sync {
	uint32_t id;
	uint32_t slot;
	struct vk_vm *vm;
	uint32_t refs; /* pending waits and queued binds naming it */
};

struct vk_chan {
	uint32_t id;
	struct vk_vm *vm;
	void *drv;
};

struct vk_range {
	uint64_t va;
	uint64_t size;
	struct vk_bo *bo;
};

/* A queued VK_VM_BIND: the validated request, copied. */
struct vk_job {
	struct vk_job *next;
	uint32_t nops, nwaits, nsignals;
	struct macnv_vk_bind_op *ops;
	struct macnv_vk_sync_op *waits;
	struct macnv_vk_sync_op *signals;
};

struct vk_vm {
	uint32_t id;
	void *drv;
	struct macnvd_vk_mem sem;
	uint32_t nchans, nsyncs, nbos;
	struct vk_range *ranges;
	uint32_t nranges, capranges;
	struct vk_job *head, *tail; /* queued binds, in arrival order */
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
	int fd;
	int32_t latched_err; /* first failed NOREPLY exec or queued bind, until a sync point */
	bool broken;         /* a deferred reply could not be sent */
	uint32_t next_id;
	struct vk_vm *vms[MACNV_VK_MAX_VMS];
	uint32_t nvms;
	struct vk_chan *chans[MACNV_VK_MAX_CHANS];
	uint32_t nchans;
	struct idmap bos;
	struct idmap syncs;
	struct vk_wait *waits;
	uint32_t nwaits;
	uint32_t njobs;
};

struct macnvd_vk_device {
	const struct macnvd_vk_ops *ops;
	struct macnvd_cuda_device *cuda;
	uint64_t va_start, va_end, sem_va;
	struct macnvd_vk_client *clients;
	uint32_t npending; /* pending waits and queued binds, over every client */
	struct macnvd_vk_sem_op sem_waits[MACNV_VK_MAX_SYNC_OPS];
	struct macnvd_vk_sem_op sem_signals[MACNV_VK_MAX_SYNC_OPS];
};

/* One request being served. */
struct vk_req {
	struct macnvd_vk_device *vk;
	struct macnvd_vk_client *c;
	const struct macnvd_vk_ops *ops;
	const struct macnv_msg_hdr *hdr;
	const uint8_t *in;
	uint32_t in_len;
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
	/* A reply that may carry a slab's fd, and what to undo if that reply cannot be sent. */
	const struct macnvd_vk_mem *slab;
	struct macnvd_vk_mem gart;
	struct vk_vm *new_vm;
	struct vk_bo *new_bo;
	bool deferred; /* a VK_SYNC_WAIT left pending: no reply now */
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

static uint32_t find_chan(const struct macnvd_vk_client *c, uint32_t id)
{
	for (uint32_t i = 0; i < c->nchans; i++) {
		if (c->chans[i]->id == id)
			return i;
	}
	return UINT32_MAX;
}

static struct vk_sync *find_sync(const struct macnvd_vk_client *c, uint32_t id, struct vk_vm *vm)
{
	struct vk_sync *s = idmap_get(&c->syncs, id);

	return (s && (!vm || s->vm == vm)) ? s : NULL;
}

/* Whether a sync's slot has reached value; a slot that cannot be read never has. */
static bool sync_reached(const struct macnvd_vk_device *vk, const struct vk_sync *s, uint64_t value)
{
	uint64_t cur = 0;

	return vk->ops->sem_read(vk->ops->ctx, s->vm->drv, s->slot, &cur) == 0 && cur >= value;
}

/* A CPU signal never lowers the slot. */
static void sync_raise(const struct macnvd_vk_device *vk, const struct vk_sync *s, uint64_t value)
{
	uint64_t cur = 0;

	if (vk->ops->sem_read(vk->ops->ctx, s->vm->drv, s->slot, &cur) == 0 && value > cur)
		(void)vk->ops->sem_write(vk->ops->ctx, s->vm->drv, s->slot, value);
}

/* ------------------------------------------------------------------------- */
/* Recorded BO mappings                                                      */
/* ------------------------------------------------------------------------- */

/* Records that would be split in two by taking [va, va + size) out of them. */
static uint32_t ranges_splits(const struct vk_vm *v, uint64_t va, uint64_t size)
{
	uint32_t n = 0;

	for (uint32_t i = 0; i < v->nranges; i++) {
		if (v->ranges[i].va < va && v->ranges[i].va + v->ranges[i].size > va + size)
			n++;
	}
	return n;
}

static int ranges_reserve(struct vk_vm *v, uint32_t extra)
{
	if (v->nranges + extra <= v->capranges)
		return 0;
	if (v->nranges + extra > VK_MAX_RANGES_PER_VM)
		return -MACNV_LX_ENOSPC;
	uint32_t cap = v->capranges ? v->capranges * 2u : 16u;
	while (cap < v->nranges + extra)
		cap *= 2u;
	struct vk_range *bigger = realloc(v->ranges, (size_t)cap * sizeof(*bigger));
	if (!bigger)
		return -MACNV_LX_ENOMEM;
	v->ranges = bigger;
	v->capranges = cap;
	return 0;
}

/* Forget [va, va + size) in the record, trimming or splitting what overlaps it, so that each
 * BO's map_count stays the number of records naming it. Room for the splits was reserved. */
static void ranges_remove(struct vk_vm *v, uint64_t va, uint64_t size)
{
	const uint64_t end = va + size;

	for (uint32_t i = 0; i < v->nranges;) {
		struct vk_range *r = &v->ranges[i];
		const uint64_t r_end = r->va + r->size;

		if (r_end <= va || r->va >= end) {
			i++;
		} else if (r->va >= va && r_end <= end) {
			r->bo->map_count--;
			v->ranges[i] = v->ranges[--v->nranges];
		} else if (r->va < va && r_end > end) {
			v->ranges[v->nranges++] =
				(struct vk_range){.va = end, .size = r_end - end, .bo = r->bo};
			r->bo->map_count++;
			r->size = va - r->va;
			i++;
		} else if (r->va < va) {
			r->size = va - r->va;
			i++;
		} else {
			r->size = r_end - end;
			r->va = end;
			i++;
		}
	}
}

static void ranges_add(struct vk_vm *v, uint64_t va, uint64_t size, struct vk_bo *bo)
{
	v->ranges[v->nranges++] = (struct vk_range){.va = va, .size = size, .bo = bo};
	bo->map_count++;
}

/* ------------------------------------------------------------------------- */
/* VM_BIND                                                                   */
/* ------------------------------------------------------------------------- */

/* Everything about a bind that can be known before it runs, so a queued one fails only if the
 * driver does. */
static int bind_check(const struct vk_req *r, struct vk_vm *v,
                      const struct macnv_vk_vm_bind_view *b)
{
	const struct macnvd_vk_device *vk = r->vk;

	for (uint32_t i = 0; i < b->hdr.nops; i++) {
		const struct macnv_vk_bind_op *op = &b->ops[i];

		if (op->va < vk->va_start || op->va > vk->va_end || op->range > vk->va_end - op->va)
			return -MACNV_LX_EINVAL;
		if (op->op == MACNV_VK_BIND_MAP) {
			const struct vk_bo *bo = idmap_get(&r->c->bos, op->bo_id);

			if (!bo || bo->vm != v || op->bo_offset > bo->size ||
			    op->range > bo->size - op->bo_offset)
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

static int bind_one(struct macnvd_vk_client *c, struct vk_vm *v, const struct macnv_vk_bind_op *op)
{
	const struct macnvd_vk_ops *ops = c->vk->ops;
	struct vk_bo *bo = op->op == MACNV_VK_BIND_MAP ? idmap_get(&c->bos, op->bo_id) : NULL;
	int rc = ranges_reserve(v, ranges_splits(v, op->va, op->range) + 1u);

	if (rc != 0)
		return rc;
	if (op->op == MACNV_VK_BIND_UNMAP)
		rc = ops->unmap(ops->ctx, v->drv, op->va, op->range);
	else if (op->op == MACNV_VK_BIND_MAP_SPARSE)
		rc = ops->map_sparse(ops->ctx, v->drv, op->va, op->range);
	else if (bo->gart)
		rc = ops->map_gart(ops->ctx, v->drv, op->va, op->range, bo->drv, op->bo_offset,
		                   op->pte_kind);
	else
		rc = ops->map_vram(ops->ctx, v->drv, op->va, op->range, bo->drv, op->bo_offset,
		                   op->pte_kind);

	if (rc == 0) {
		ranges_remove(v, op->va, op->range);
		if (bo)
			ranges_add(v, op->va, op->range, bo);
	} else if (rc != -MACNV_LX_EINVAL && bo) {
		/* the BO's pages may be in the tables now: it stays recorded as mapped there */
		ranges_add(v, op->va, op->range, bo);
	}
	return rc;
}

/* Run the ops in order, stopping at the first failure; the signals go up only if all succeed. */
static int bind_run(struct macnvd_vk_client *c, struct vk_vm *v, const struct macnv_vk_bind_op *ops,
                    uint32_t nops, const struct macnv_vk_sync_op *signals, uint32_t nsignals)
{
	for (uint32_t i = 0; i < nops; i++) {
		int rc = bind_one(c, v, &ops[i]);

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
                     const struct macnv_vk_vm_bind_view *b)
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

/* Unlink and free the VM's oldest queued bind. */
static void job_pop(struct macnvd_vk_client *c, struct vk_vm *v)
{
	struct vk_job *j = v->head;

	job_refs(c, j, -1);
	v->head = j->next;
	if (!v->head)
		v->tail = NULL;
	free(j);
	c->njobs--;
	c->vk->npending--;
}

static bool job_ready(const struct macnvd_vk_client *c, const struct vk_job *j)
{
	for (uint32_t i = 0; i < j->nwaits; i++) {
		if (!sync_reached(c->vk, idmap_get(&c->syncs, j->waits[i].sync_id),
		                  j->waits[i].value))
			return false;
	}
	return true;
}

/* Run every queued bind whose waits are reached, oldest first per VM. Returns whether any ran. */
static bool run_jobs(struct macnvd_vk_client *c)
{
	bool ran = false;

	for (uint32_t i = 0; i < c->nvms; i++) {
		struct vk_vm *v = c->vms[i];

		while (v->head && job_ready(c, v->head)) {
			const struct vk_job *j = v->head;

			latch(c, bind_run(c, v, j->ops, j->nops, j->signals, j->nsignals));
			job_pop(c, v);
			ran = true;
		}
	}
	return ran;
}

/* ------------------------------------------------------------------------- */
/* SYNC_WAIT                                                                 */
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

static void wait_free(struct macnvd_vk_client *c, struct vk_wait *w)
{
	for (uint32_t i = 0; i < w->count; i++)
		w->e[i].sync->refs--;
	free(w);
	c->nwaits--;
	c->vk->npending--;
}

/* Answer every pending wait of the client that is satisfied or past its deadline. */
static void answer_waits(struct macnvd_vk_client *c, uint64_t now_ns)
{
	for (struct vk_wait **pp = &c->waits; *pp;) {
		struct vk_wait *w = *pp;
		int32_t status;

		if (wait_satisfied(c->vk, w))
			status = 0;
		else if (now_ns >= w->deadline_ns)
			status = -MACNV_LX_ETIME;
		else {
			pp = &w->next;
			continue;
		}
		if (!c->broken) {
			const struct macnv_msg_hdr req = {.op = MACNV_OP_VK_SYNC_WAIT,
			                                  .req_id = w->req_id};

			if (send_reply(c->fd, &req, 0, status, NULL, 0, NULL, 0) != 0)
				c->broken = true;
		}
		*pp = w->next;
		wait_free(c, w);
	}
}

void macnvd_vk_tick(struct macnvd_vk_device *vk, uint64_t now_ns)
{
	if (!vk || vk->npending == 0)
		return;
	for (struct macnvd_vk_client *c = vk->clients; c; c = c->next) {
		/* a bind's signals can make the next one due */
		while (c->njobs && run_jobs(c))
			;
		answer_waits(c, now_ns);
	}
}

int macnvd_vk_poll_timeout_ms(struct macnvd_vk_device *vk)
{
	if (!vk || vk->npending == 0)
		return -1;
	const uint64_t now = macnvd_vk_now_ns();
	for (const struct macnvd_vk_client *c = vk->clients; c; c = c->next) {
		for (const struct vk_wait *w = c->waits; w; w = w->next) {
			if (now >= w->deadline_ns || wait_satisfied(vk, w))
				return 0;
		}
		for (uint32_t i = 0; i < c->nvms; i++) {
			if (c->vms[i]->head && job_ready(c, c->vms[i]->head))
				return 0;
		}
	}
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

static int op_info(struct vk_req *r)
{
	if (r->in_len != 0)
		return -MACNV_LX_EINVAL;
	int rc = r->ops->get_info(r->ops->ctx, &r->out.info);
	if (rc == 0)
		r->out_len = sizeof(r->out.info);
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
	free(v->ranges);
	free(v);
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
	if (!(v = find_vm(c, q.vm_id)) || q.size == 0 ||
	    (q.flags != MACNV_VK_BO_VRAM && q.flags != MACNV_VK_BO_GART) ||
	    (q.align & (q.align - 1u)) != 0)
		return -MACNV_LX_EINVAL;
	if (q.flags == MACNV_VK_BO_GART && q.size > MACNV_SLAB_MAX_ALLOC_BYTES)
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
	bo->gart = q.flags == MACNV_VK_BO_GART;
	struct macnv_vk_bo_alloc_resp *o = &r->out.bo;
	if (bo->gart) {
		(void)macnvd_cuda_reap_exited_peers(r->vk->cuda);
		memset(&mem, 0, sizeof(mem));
		rc = r->ops->gart_alloc(r->ops->ctx, macnvd_cuda_client_id(c->cc),
		                        macnvd_cuda_client_peer_pid(c->cc), q.size, &mem);
		if (rc == 0 && (mem.slab_id >= MACNV_MAX_WIRE_SLABS || mem.shm_fd < 0 ||
		                mem.size < q.size || mem.slab_total_size == 0)) {
			(void)r->ops->gart_free(r->ops->ctx, mem.drv);
			rc = -MACNV_LX_EIO;
		}
		if (rc == 0) {
			bo->drv = mem.drv;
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
		free(bo);
		return rc;
	}
	idmap_insert(&c->bos, bo->id, bo);
	v->nbos++;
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
	rc = bo->gart ? ops->gart_free(ops->ctx, bo->drv) : ops->vram_free(ops->ctx, bo->drv);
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
	if (bo->map_count || bo->bind_refs)
		return -MACNV_LX_EBUSY;
	return bo_release(r->c, bo);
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
	if (b.hdr.nwaits == 0 && !v->head)
		return bind_run(r->c, v, b.ops, b.hdr.nops, b.signals, b.hdr.nsignals);
	if ((rc = job_queue(r->c, v, &b)) != 0)
		return rc;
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
	v->nchans++;
	c->chans[c->nchans++] = ch;
	r->out.id.id = ch->id;
	r->out_len = sizeof(r->out.id);
	return 0;
}

static int chan_release(struct macnvd_vk_client *c, uint32_t idx)
{
	const struct macnvd_vk_ops *ops = c->vk->ops;
	struct vk_chan *ch = c->chans[idx];
	/* consumed either way; one GSP-RM would not free keeps its VM from being torn down */
	int rc = ops->chan_destroy(ops->ctx, ch->drv);

	ch->vm->nchans--;
	c->chans[idx] = c->chans[--c->nchans];
	free(ch);
	return rc;
}

static int op_chan_destroy(struct vk_req *r)
{
	struct macnv_vk_id_req q;
	uint32_t idx;
	int rc;

	if ((rc = load_exact(r, &q, sizeof(q))) != 0)
		return rc;
	if (q.reserved != 0 || (idx = find_chan(r->c, q.id)) == UINT32_MAX)
		return -MACNV_LX_EINVAL;
	return chan_release(r->c, idx);
}

/* Resolve sync ops of one VM to its semaphore slots. */
static int to_sem_ops(const struct macnvd_vk_client *c, struct vk_vm *v,
                      const struct macnv_vk_sync_op *in, uint32_t n, struct macnvd_vk_sem_op *out)
{
	for (uint32_t i = 0; i < n; i++) {
		const struct vk_sync *s = find_sync(c, in[i].sync_id, v);

		if (!s)
			return -MACNV_LX_EINVAL;
		out[i] = (struct macnvd_vk_sem_op){.slot = s->slot, .value = in[i].value};
	}
	return 0;
}

static int op_exec(struct vk_req *r)
{
	struct macnvd_vk_device *vk = r->vk;
	struct macnv_vk_exec_view x;
	uint32_t idx;
	int rc;

	if ((rc = take_latch(r)) != 0)
		return rc;
	if ((rc = macnv_wire_vk_parse_exec(r->in, r->in_len, &x)) != 0)
		return rc;
	if ((idx = find_chan(r->c, x.hdr.chan_id)) == UINT32_MAX)
		return -MACNV_LX_EINVAL;
	const struct vk_chan *ch = r->c->chans[idx];
	if ((rc = to_sem_ops(r->c, ch->vm, x.waits, x.hdr.nwaits, vk->sem_waits)) != 0 ||
	    (rc = to_sem_ops(r->c, ch->vm, x.signals, x.hdr.nsignals, vk->sem_signals)) != 0)
		return rc;
	return r->ops->submit(r->ops->ctx, ch->drv, vk->sem_waits, x.hdr.nwaits, x.pushes,
	                      x.hdr.npushes, vk->sem_signals, x.hdr.nsignals);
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
	if (wv.hdr.timeout_ns == 0) {
		free(w);
		return -MACNV_LX_ETIME;
	}
	if (c->nwaits >= MACNV_VK_MAX_PENDING_WAITS) {
		free(w);
		return -MACNV_LX_ENOSPC;
	}
	const uint64_t now = macnvd_vk_now_ns();
	w->deadline_ns =
		wv.hdr.timeout_ns > UINT64_MAX - now ? UINT64_MAX : now + wv.hdr.timeout_ns;
	for (uint32_t i = 0; i < w->count; i++)
		w->e[i].sync->refs++;
	w->next = c->waits;
	c->waits = w;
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
	    !ops->sem_write || !ops->vram_alloc || !ops->vram_free || !ops->vram_forget ||
	    !ops->gart_alloc || !ops->gart_free || !ops->gart_forget || !ops->map_vram ||
	    !ops->map_gart || !ops->map_sparse || !ops->unmap || !ops->chan_create ||
	    !ops->chan_destroy || !ops->submit)
		return -MACNV_LX_EINVAL;
	memset(&info, 0, sizeof(info));
	if ((rc = ops->get_info(ops->ctx, &info)) != 0)
		return rc;
	if (info.va_start >= info.va_end)
		return -MACNV_LX_EIO;
	vk = calloc(1, sizeof(*vk));
	if (!vk)
		return -MACNV_LX_ENOMEM;
	vk->ops = ops;
	vk->cuda = cuda;
	vk->va_start = info.va_start;
	vk->va_end = info.va_end;
	vk->sem_va = info.sem_va;
	*out = vk;
	return 0;
}

void macnvd_vk_destroy(struct macnvd_vk_device *vk)
{
	if (!vk)
		return;
	while (vk->clients)
		macnvd_vk_client_destroy(vk->clients);
	free(vk);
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
	struct vk_req r;
	int32_t status;

	if (!vk || !cuda_slot || !slot || !hdr)
		return;
	const bool noreply = (hdr->flags & MACNV_FLAG_NOREPLY) != 0;
	if (!*slot) {
		int rc = client_new(vk, cuda_slot, peer_fd, slot);

		if (rc != 0) {
			if (!noreply)
				(void)send_reply(peer_fd, hdr, 0, rc, NULL, 0, NULL, 0);
			return;
		}
	}
	/* Only VK_EXEC is fire-and-forget: anything else would lose the state its reply carries. */
	if (noreply && hdr->op != MACNV_OP_VK_EXEC) {
		latch(*slot, -MACNV_LX_EINVAL);
		return;
	}

	memset(&r, 0, sizeof(r));
	r.vk = vk;
	r.c = *slot;
	r.ops = vk->ops;
	r.hdr = hdr;
	r.in = payload;
	r.in_len = hdr->payload_len;
	status = dispatch(&r);

	if (noreply) {
		latch(r.c, status);
	} else if (!r.deferred) {
		if (status != 0 || !r.slab) {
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

void macnvd_vk_client_destroy(struct macnvd_vk_client *c)
{
	if (!c)
		return;
	struct macnvd_vk_device *vk = c->vk;
	const struct macnvd_vk_ops *ops = vk->ops;

	/* 1. Nothing pending will be answered or run. */
	while (c->waits) {
		struct vk_wait *w = c->waits;

		c->waits = w->next;
		wait_free(c, w);
	}
	for (uint32_t i = 0; i < c->nvms; i++) {
		while (c->vms[i]->head)
			job_pop(c, c->vms[i]);
	}

	/* 2. Channels drain (bounded) and go. */
	while (c->nchans)
		(void)chan_release(c, c->nchans - 1u);

	/* 3. Syncs, then the VMs: what a VM that could not be torn down mapped may still be reached
	 * by the GPU, so its BOs are given up rather than freed. */
	for (uint32_t i = 0; i < c->syncs.cap; i++) {
		if (c->syncs.keys[i]) {
			struct vk_sync *s = c->syncs.vals[i];

			(void)ops->sem_free(ops->ctx, s->vm->drv, s->slot);
			free(s);
		}
	}
	idmap_free(&c->syncs);
	while (c->nvms) {
		struct vk_vm *v = c->vms[c->nvms - 1u];

		if (ops->vm_destroy(ops->ctx, v->drv) != 0) {
			for (uint32_t i = 0; i < v->nranges; i++)
				v->ranges[i].bo->reachable = true;
		}
		c->nvms--;
		free(v->ranges);
		free(v);
	}

	/* 4. BOs (their VMs are gone: only bo->drv is used). */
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
		free(bo);
	}
	idmap_free(&c->bos);

	if (c->prev)
		c->prev->next = c->next;
	else
		vk->clients = c->next;
	if (c->next)
		c->next->prev = c->prev;
	free(c);
}
