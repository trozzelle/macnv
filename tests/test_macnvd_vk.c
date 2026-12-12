/*
 * macnvd Vulkan backend tests (offline): every Wire v3 Vulkan opcode (0x001..0x00F) served by
 * macnvd_vk over a mock driver whose semaphore pages and GART BOs live in real shared-memory
 * slabs, with replies travelling over AF_UNIX socketpairs through macnv_wire_send/recv.
 *
 * Covered: the semaphore page delivered once per connection and readable through a PROT_READ
 * mapping, VRAM and GART BOs (slab fds sent once), synchronous and queued VM binds (FIFO per VM,
 * signals, failures latched), channels and exec with NOREPLY latching, sync create / destroy /
 * signal / query, deferred waits (any / all, GPU and CPU signals, timeouts, poll timeouts),
 * BUSY refusals while a resource is referenced, per-connection limits, cross-client isolation,
 * malformed requests, rollback when a reply carrying an fd cannot be sent, connections whose
 * deferred reply cannot be sent marked for dropping, and crash-safe
 * disconnect cleanup in reverse order with zero leaks and slabs retained for the peer process.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnvd_vk_mock.h"

#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <sys/socket.h>

static int g_fail;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);   \
			g_fail++;                                                                  \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(got, want)                                                                        \
	do {                                                                                       \
		long long g_ = (long long)(got), w_ = (long long)(want);                           \
		if (g_ != w_) {                                                                    \
			fprintf(stderr, "%s:%d: %s == %lld, want %s == %lld\n", __FILE__,          \
			        __LINE__, #got, g_, #want, w_);                                    \
			g_fail++;                                                                  \
		}                                                                                  \
	} while (0)

#define EINVAL_ (-MACNV_LX_EINVAL)
#define EBUSY_ (-MACNV_LX_EBUSY)
#define ENOSPC_ (-MACNV_LX_ENOSPC)
#define VA(mb) ((uint64_t)(mb) << 20)

static struct macnvd_cuda_device *g_cuda;
static struct macnvd_vk_device *g_vk;
static bool g_peer_alive = true;

static bool peer_alive(void *ctx, int32_t pid)
{
	(void)ctx;
	(void)pid;
	return g_peer_alive;
}

/* ------------------------------------------------------------------------- */
/* A client: one connection, served by calling macnvd_vk_handle() directly   */
/* ------------------------------------------------------------------------- */

struct cl {
	int sv[2]; /* [0] the client's end, [1] the daemon's */
	struct macnv_client *cc;
	struct macnvd_vk_client *vc;
	uint32_t req;
};

static void cl_open(struct cl *c)
{
	memset(c, 0, sizeof(*c));
	if (socketpair(AF_UNIX, SOCK_STREAM, 0, c->sv) != 0)
		abort();
	CHECK_EQ(macnvd_cuda_client_create(g_cuda, getpid(), &c->cc), 0);
}

/* What the server does when a connection goes: Vulkan first, then CUDA. */
static void cl_close(struct cl *c)
{
	macnvd_vk_client_destroy(c->vc);
	macnvd_cuda_client_destroy(c->cc);
	close(c->sv[0]);
	close(c->sv[1]);
	memset(c, 0, sizeof(*c));
}

static bool readable(const struct cl *c)
{
	struct pollfd p = {.fd = c->sv[0], .events = POLLIN};

	return poll(&p, 1, 0) == 1 && (p.revents & POLLIN);
}

/* Hand one request to the backend as the server would, in an 8-byte aligned buffer. */
static uint32_t cl_send(struct cl *c, uint16_t op, uint32_t flags, const void *p, uint32_t len)
{
	struct macnv_msg_hdr h = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = op,
		.flags = flags,
		.req_id = ++c->req,
		.payload_len = len,
	};
	uint8_t *copy = malloc(len ? len : 1u);

	if (!copy)
		abort();
	if (len)
		memcpy(copy, p, len);
	macnvd_vk_handle(g_vk, c->sv[1], &c->cc, &c->vc, &h, len ? copy : NULL);
	free(copy);
	return h.req_id;
}

/* Receive the reply to req_id: its status, its payload (exactly resp_len bytes when status is 0)
 * and the slab fd it carried, if any (closed when fd_out is NULL). */
static int32_t cl_recv(struct cl *c, uint32_t req_id, uint16_t op, void *resp, uint32_t resp_len,
                       int *fd_out, struct macnv_slab_desc *desc_out)
{
	struct macnv_msg_hdr h;
	uint8_t *p = NULL;
	int fd = -1;
	uint32_t nfds = 0;

	if (fd_out)
		*fd_out = -1;
	if (!readable(c)) {
		fprintf(stderr, "no reply to op %#x req %u\n", op, req_id);
		g_fail++;
		return INT32_MIN;
	}
	CHECK_EQ(macnv_wire_recv(c->sv[0], &h, &p, &fd, &nfds, 1u), 0);
	CHECK_EQ(h.op, op);
	CHECK_EQ(h.req_id, req_id);
	const uint8_t *body = p;
	uint32_t blen = h.payload_len;
	struct macnv_slab_desc d;
	memset(&d, 0, sizeof(d));
	if (h.flags & MACNV_FLAG_HAS_SLAB_FDS) {
		CHECK_EQ(nfds, 1u);
		CHECK_EQ(
			macnv_wire_unpack_slab_bundle(p, h.payload_len, nfds, &d, 1u, &body, &blen),
			0);
	}
	if (h.status == 0 && resp_len) {
		CHECK_EQ(blen, resp_len);
		if (blen == resp_len)
			memcpy(resp, body, resp_len);
	} else if (h.status == 0) {
		CHECK_EQ(blen, 0u);
	}
	if (desc_out)
		*desc_out = d;
	if (fd_out)
		*fd_out = nfds ? fd : -1;
	else if (nfds)
		close(fd);
	free(p);
	return h.status;
}

static int32_t rpc(struct cl *c, uint16_t op, const void *p, uint32_t len, void *resp,
                   uint32_t resp_len)
{
	uint32_t id = cl_send(c, op, 0, p, len);

	return cl_recv(c, id, op, resp, resp_len, NULL, NULL);
}

static int32_t id_op(struct cl *c, uint16_t op, uint32_t id)
{
	struct macnv_vk_id_req q = {.id = id};

	return rpc(c, op, &q, sizeof(q), NULL, 0);
}

static uint32_t dev_create(struct cl *c, struct macnv_vk_dev_create_resp *out, int *fd)
{
	struct macnv_vk_dev_create_req q = {0};
	struct macnv_vk_dev_create_resp r;
	uint32_t id = cl_send(c, MACNV_OP_VK_DEV_CREATE, 0, &q, sizeof(q));

	memset(&r, 0, sizeof(r));
	CHECK_EQ(cl_recv(c, id, MACNV_OP_VK_DEV_CREATE, &r, sizeof(r), fd, NULL), 0);
	if (out)
		*out = r;
	return r.vm_id;
}

static int32_t bo_alloc(struct cl *c, uint32_t vm, uint32_t flags, uint64_t size,
                        struct macnv_vk_bo_alloc_resp *out, int *fd)
{
	struct macnv_vk_bo_alloc_req q = {.vm_id = vm, .flags = flags, .size = size};
	uint32_t id = cl_send(c, MACNV_OP_VK_BO_ALLOC, 0, &q, sizeof(q));

	memset(out, 0, sizeof(*out));
	return cl_recv(c, id, MACNV_OP_VK_BO_ALLOC, out, sizeof(*out), fd, NULL);
}

static uint32_t bo_new(struct cl *c, uint32_t vm, uint32_t flags, uint64_t size)
{
	struct macnv_vk_bo_alloc_resp r;

	CHECK_EQ(bo_alloc(c, vm, flags, size, &r, NULL), 0);
	return r.bo_id;
}

static uint32_t sync_new(struct cl *c, uint32_t vm, uint64_t initial)
{
	struct macnv_vk_sync_create_req q = {.vm_id = vm, .initial_value = initial};
	struct macnv_vk_sync_create_resp r;

	memset(&r, 0, sizeof(r));
	CHECK_EQ(rpc(c, MACNV_OP_VK_SYNC_CREATE, &q, sizeof(q), &r, sizeof(r)), 0);
	CHECK_EQ(r.sem_offset, (uint64_t)r.sem_slot * 8u);
	return r.sync_id;
}

static int32_t sync_signal(struct cl *c, uint32_t sync, uint64_t value)
{
	struct macnv_vk_sync_signal_req q = {.sync_id = sync, .value = value};

	return rpc(c, MACNV_OP_VK_SYNC_SIGNAL, &q, sizeof(q), NULL, 0);
}

static uint64_t sync_query(struct cl *c, uint32_t sync)
{
	struct macnv_vk_id_req q = {.id = sync};
	struct macnv_vk_sync_query_resp r = {0};

	CHECK_EQ(rpc(c, MACNV_OP_VK_SYNC_QUERY, &q, sizeof(q), &r, sizeof(r)), 0);
	return r.value;
}

static uint32_t chan_new(struct cl *c, uint32_t vm, uint32_t mask)
{
	struct macnv_vk_chan_create_req q = {.vm_id = vm, .engine_mask = mask};
	struct macnv_vk_id_resp r = {0};

	CHECK_EQ(rpc(c, MACNV_OP_VK_CHAN_CREATE, &q, sizeof(q), &r, sizeof(r)), 0);
	return r.id;
}

static struct macnv_vk_bind_op op_map(uint32_t bo, uint64_t va, uint64_t range, uint64_t off,
                                      uint8_t kind)
{
	return (struct macnv_vk_bind_op){.op = MACNV_VK_BIND_MAP,
	                                 .bo_id = bo,
	                                 .va = va,
	                                 .range = range,
	                                 .bo_offset = off,
	                                 .pte_kind = kind};
}

static struct macnv_vk_bind_op op_plain(uint32_t kind, uint64_t va, uint64_t range)
{
	return (struct macnv_vk_bind_op){.op = kind, .va = va, .range = range};
}

/* Send a VM_BIND; returns its request id (the reply is the caller's to receive). */
static uint32_t bind_send(struct cl *c, uint32_t vm, const struct macnv_vk_bind_op *ops,
                          uint32_t nops, const struct macnv_vk_sync_op *waits, uint32_t nwaits,
                          const struct macnv_vk_sync_op *sigs, uint32_t nsigs)
{
	struct macnv_vk_vm_bind_req h = {
		.vm_id = vm, .nops = nops, .nwaits = nwaits, .nsignals = nsigs};
	uint8_t *buf = NULL;
	uint32_t len = 0;

	CHECK_EQ(macnv_wire_vk_pack_vm_bind(&h, ops, waits, sigs, &buf, &len), 0);
	uint32_t id = cl_send(c, MACNV_OP_VK_VM_BIND, 0, buf, len);
	free(buf);
	return id;
}

static int32_t vm_bind(struct cl *c, uint32_t vm, const struct macnv_vk_bind_op *ops, uint32_t nops,
                       const struct macnv_vk_sync_op *waits, uint32_t nwaits,
                       const struct macnv_vk_sync_op *sigs, uint32_t nsigs)
{
	uint32_t id = bind_send(c, vm, ops, nops, waits, nwaits, sigs, nsigs);

	return cl_recv(c, id, MACNV_OP_VK_VM_BIND, NULL, 0, NULL, NULL);
}

static uint32_t exec_send(struct cl *c, uint32_t flags, uint32_t chan,
                          const struct macnv_vk_push *pushes, uint32_t npushes,
                          const struct macnv_vk_sync_op *waits, uint32_t nwaits,
                          const struct macnv_vk_sync_op *sigs, uint32_t nsigs)
{
	struct macnv_vk_exec_req h = {
		.chan_id = chan, .npushes = npushes, .nwaits = nwaits, .nsignals = nsigs};
	uint8_t *buf = NULL;
	uint32_t len = 0;

	CHECK_EQ(macnv_wire_vk_pack_exec(&h, pushes, waits, sigs, &buf, &len), 0);
	uint32_t id = cl_send(c, MACNV_OP_VK_EXEC, flags, buf, len);
	free(buf);
	return id;
}

static int32_t vk_exec(struct cl *c, uint32_t chan, const struct macnv_vk_push *pushes,
                       uint32_t npushes, const struct macnv_vk_sync_op *waits, uint32_t nwaits,
                       const struct macnv_vk_sync_op *sigs, uint32_t nsigs)
{
	uint32_t id = exec_send(c, 0, chan, pushes, npushes, waits, nwaits, sigs, nsigs);

	return cl_recv(c, id, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL);
}

static uint32_t wait_send(struct cl *c, uint32_t flags, uint64_t timeout_ns,
                          const struct macnv_vk_sync_op *e, uint32_t n)
{
	struct macnv_vk_sync_wait_req h = {.count = n, .flags = flags, .timeout_ns = timeout_ns};
	uint8_t *buf = NULL;
	uint32_t len = 0;

	CHECK_EQ(macnv_wire_vk_pack_sync_wait(&h, e, &buf, &len), 0);
	uint32_t id = cl_send(c, MACNV_OP_VK_SYNC_WAIT, 0, buf, len);
	free(buf);
	return id;
}

static int32_t wait_reply(struct cl *c, uint32_t id)
{
	return cl_recv(c, id, MACNV_OP_VK_SYNC_WAIT, NULL, 0, NULL, NULL);
}

/* ------------------------------------------------------------------------- */
/* Tests                                                                     */
/* ------------------------------------------------------------------------- */

static void test_info_and_timestamp(void)
{
	struct cl a;
	struct macnv_vk_info_resp info;
	struct macnv_vk_timestamp_resp ts = {0};

	cl_open(&a);
	memset(&info, 0, sizeof(info));
	CHECK_EQ(rpc(&a, MACNV_OP_VK_INFO, NULL, 0, &info, sizeof(info)), 0);
	CHECK_EQ(info.tpc_count, 41u);
	CHECK_EQ(info.sem_slots, 2048u);
	CHECK_EQ(info.class_3d, 0xc797u);
	CHECK(strcmp(info.chip_name, "GA102") == 0);
	CHECK_EQ(rpc(&a, MACNV_OP_VK_TIMESTAMP, NULL, 0, &ts, sizeof(ts)), 0);
	CHECK_EQ(ts.ptimer_ns, 123456789ull);
	uint32_t junk = 0;
	CHECK_EQ(rpc(&a, MACNV_OP_VK_INFO, &junk, sizeof(junk), NULL, 0), EINVAL_);
	CHECK_EQ(rpc(&a, MACNV_OP_VK_TIMESTAMP, &junk, sizeof(junk), NULL, 0), EINVAL_);
	cl_close(&a);
}

/* The semaphore page comes with the first VM, mapped read-only by the client, and shows every
 * value the daemon or the GPU writes without another request. */
static void test_dev_create_and_sem_page(void)
{
	struct cl a;
	struct macnv_vk_dev_create_resp d;
	int fd = -1;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, &d, &fd);
	CHECK(vm != 0 && fd >= 0);
	CHECK_EQ(d.sem_slot_count, 2048u);
	CHECK_EQ(d.sem_size, MACNV_VK_SEM_PAGE_BYTES);
	CHECK_EQ(d.va_start, VA(4));
	CHECK_EQ(d.va_end, 1ull << 39);
	CHECK_EQ(d.sem_va, 1ull << 39);
	const uint8_t *map = mmap(NULL, MVK_SLAB_BYTES, PROT_READ, MAP_SHARED, fd, 0);
	CHECK(map != MAP_FAILED);
	const volatile uint64_t *sem = (const volatile uint64_t *)(map + d.sem_slab_offset);

	struct macnv_vk_sync_create_req q = {.vm_id = vm, .initial_value = 5};
	struct macnv_vk_sync_create_resp s;
	CHECK_EQ(rpc(&a, MACNV_OP_VK_SYNC_CREATE, &q, sizeof(q), &s, sizeof(s)), 0);
	CHECK_EQ(sem[s.sem_slot], 5u);
	CHECK_EQ(sync_signal(&a, s.sync_id, 9), 0);
	CHECK_EQ(sem[s.sem_slot], 9u);
	CHECK_EQ(sync_signal(&a, s.sync_id, 3), 0); /* never lowered */
	CHECK_EQ(sem[s.sem_slot], 9u);
	CHECK_EQ(sync_query(&a, s.sync_id), 9u);

	/* a second VM of the same connection: its page is in a slab it already has */
	int fd2 = -1;
	struct macnv_vk_dev_create_resp d2;
	const uint32_t vm2 = dev_create(&a, &d2, &fd2);
	CHECK(vm2 != vm && fd2 == -1 && d2.sem_slab_id == d.sem_slab_id);
	CHECK(d2.sem_slab_offset != d.sem_slab_offset);

	struct macnv_vk_dev_create_req bad = {.flags = 1};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_DEV_CREATE, &bad, sizeof(bad), NULL, 0), EINVAL_);
	CHECK_EQ(rpc(&a, MACNV_OP_VK_DEV_CREATE, NULL, 0, NULL, 0), EINVAL_);
	/* VM limit */
	for (uint32_t i = 2; i < MACNV_VK_MAX_VMS; i++)
		(void)dev_create(&a, NULL, NULL);
	struct macnv_vk_dev_create_req ok = {0};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_DEV_CREATE, &ok, sizeof(ok), NULL, 0), ENOSPC_);
	CHECK_EQ(g_mvk.live_vms, (int)MACNV_VK_MAX_VMS);

	munmap((void *)map, MVK_SLAB_BYTES);
	close(fd);
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_bo_alloc_free(void)
{
	struct cl a;
	struct macnv_vk_bo_alloc_resp r;
	int fd = -1;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_VRAM, 5000, &r, &fd), 0);
	CHECK(r.bo_id != 0 && fd == -1 && r.slab_id == MACNV_VK_NO_SLAB && r.actual_size == 8192u);
	const uint32_t vram = r.bo_id;

	/* GART: the first BO in a new slab carries its fd, the next one does not */
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART, 0x5000, &r, &fd), 0);
	CHECK(fd >= 0 && r.slab_id < MACNV_MAX_WIRE_SLABS && r.actual_size == 0x8000u);
	CHECK_EQ(r.slab_total_size, MVK_SLAB_BYTES);
	const uint32_t gart = r.bo_id;
	struct macnv_vk_bo_alloc_resp r2;
	int fd2 = -1;
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART, 0x4000, &r2, &fd2), 0);
	CHECK(fd2 == -1 && r2.slab_id == r.slab_id && r2.slab_offset != r.slab_offset);
	if (fd >= 0) {
		/* the BO's bytes are where the reply says: the daemon side wrote them through its map */
		uint8_t *m = mmap(NULL, MVK_SLAB_BYTES, PROT_READ, MAP_SHARED, fd, 0);
		CHECK(m != MAP_FAILED && m[r.slab_offset] == 0);
		g_mvk.slabs[r.slab_id].base[r.slab_offset] = 0x5a;
		CHECK(m[r.slab_offset] == 0x5a);
		munmap(m, MVK_SLAB_BYTES);
		close(fd);
	}
	CHECK_EQ(g_mvk.live_vram, 1);
	CHECK_EQ(g_mvk.live_gart, 2);

	CHECK_EQ(bo_alloc(&a, vm, 0, 4096, &r, NULL), EINVAL_);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_VRAM | MACNV_VK_BO_GART, 4096, &r, NULL), EINVAL_);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_VRAM, 0, &r, NULL), EINVAL_);
	CHECK_EQ(bo_alloc(&a, vm + 100, MACNV_VK_BO_VRAM, 4096, &r, NULL), EINVAL_);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART, MACNV_SLAB_MAX_ALLOC_BYTES + 1u, &r, NULL),
	         -MACNV_LX_ENOMEM);
	struct macnv_vk_bo_alloc_req badalign = {
		.vm_id = vm, .flags = MACNV_VK_BO_VRAM, .size = 4096, .align = 3};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_BO_ALLOC, &badalign, sizeof(badalign), NULL, 0), EINVAL_);

	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, vram), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, vram), EINVAL_); /* twice */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, gart), 0);
	CHECK_EQ(g_mvk.live_vram, 0);
	CHECK_EQ(g_mvk.live_gart, 1);
	/* the VM is busy while it holds a BO */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm), EBUSY_);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, r2.bo_id), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm), EINVAL_);
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Synchronous binds of every kind, BOs held while any range maps them, and the record kept
 * conservative when a map fails part way. */
static void test_vm_bind_sync(void)
{
	struct cl a;

	cl_open(&a);
	g_mvk.nlog = 0;
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t vm2 = dev_create(&a, NULL, NULL);
	const uint32_t vram = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x20000);
	const uint32_t gart = bo_new(&a, vm, MACNV_VK_BO_GART, 0x8000);
	const uint32_t other = bo_new(&a, vm2, MACNV_VK_BO_VRAM, 0x10000);
	const uint32_t sig = sync_new(&a, vm, 0);

	struct macnv_vk_bind_op ops[4] = {
		op_map(vram, VA(16), 0x10000, 0x10000, MACNV_VK_PTE_KIND_GENERIC),
		op_map(gart, VA(32), 0x8000, 0, MACNV_VK_PTE_KIND_PITCH),
		op_plain(MACNV_VK_BIND_MAP_SPARSE, VA(64), VA(2)),
		op_plain(MACNV_VK_BIND_UNMAP, VA(128), 0x1000),
	};
	struct macnv_vk_sync_op s = {.sync_id = sig, .value = 7};
	CHECK_EQ(vm_bind(&a, vm, ops, 4, NULL, 0, &s, 1), 0);
	CHECK(mvk_find("map_vram", VA(16)) >= 0 && mvk_find("map_gart", VA(32)) >= 0);
	CHECK(mvk_find("map_sparse", VA(64)) > mvk_find("map_gart", VA(32)));
	CHECK(mvk_find("unmap", VA(128)) > mvk_find("map_sparse", VA(64)));
	CHECK_EQ(sync_query(&a, sig), 7u);

	/* mapped BOs cannot be freed; a partial unmap keeps the rest mapped */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, vram), EBUSY_);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, gart), EBUSY_);
	struct macnv_vk_bind_op mid = op_plain(MACNV_VK_BIND_UNMAP, VA(16) + 0x4000, 0x4000);
	CHECK_EQ(vm_bind(&a, vm, &mid, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, vram), EBUSY_);
	struct macnv_vk_bind_op rest = op_plain(MACNV_VK_BIND_MAP_SPARSE, VA(16), 0x10000);
	CHECK_EQ(vm_bind(&a, vm, &rest, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, vram), 0);
	/* overwritten by another map: released */
	const uint32_t vram2 = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x8000);
	struct macnv_vk_bind_op over = op_map(vram2, VA(32), 0x8000, 0, 0);
	CHECK_EQ(vm_bind(&a, vm, &over, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, gart), 0);

	/* refused before the driver is asked */
	const int calls = g_mvk.nlog;
	struct macnv_vk_bind_op bad[] = {
		op_map(other, VA(16), 0x1000, 0, 0),          /* a BO of another VM */
		op_map(vram2, VA(16), 0x1000, 0x8000, 0),     /* past the BO's end */
		op_map(vram2, VA(16), 0x10000, 0, 0),         /* longer than the BO */
		op_map(9999, VA(16), 0x1000, 0, 0),           /* no such BO */
		op_plain(MACNV_VK_BIND_UNMAP, VA(2), 0x1000), /* below va_start */
		op_plain(MACNV_VK_BIND_MAP_SPARSE, (1ull << 39) - 0x1000, 0x2000), /* past va_end */
	};
	for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
		CHECK_EQ(vm_bind(&a, vm, &bad[i], 1, NULL, 0, NULL, 0), EINVAL_);
	struct macnv_vk_sync_op nosync = {.sync_id = 4242, .value = 1};
	CHECK_EQ(vm_bind(&a, vm, ops + 2, 1, NULL, 0, &nosync, 1), EINVAL_);
	const uint32_t sig2 = sync_new(&a, vm2, 0); /* a sync of another VM */
	struct macnv_vk_sync_op wrongvm = {.sync_id = sig2, .value = 1};
	CHECK_EQ(vm_bind(&a, vm, ops + 2, 1, NULL, 0, &wrongvm, 1), EINVAL_);
	CHECK_EQ(vm_bind(&a, 777, ops + 2, 1, NULL, 0, NULL, 0), EINVAL_);
	CHECK_EQ(g_mvk.nlog, calls);

	/* a map that fails part way leaves the BO recorded as mapped there: it stays busy until
	 * the range is unmapped */
	g_mvk.fail_map = -MACNV_LX_EIO;
	struct macnv_vk_bind_op m = op_map(vram2, VA(48), 0x8000, 0, 0);
	CHECK_EQ(vm_bind(&a, vm, &m, 1, NULL, 0, &s, 1), -MACNV_LX_EIO);
	struct macnv_vk_bind_op un32 = op_plain(MACNV_VK_BIND_UNMAP, VA(32), 0x8000);
	CHECK_EQ(vm_bind(&a, vm, &un32, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, vram2), EBUSY_);
	/* a refused change (EINVAL) changes nothing */
	g_mvk.fail_map = EINVAL_;
	struct macnv_vk_bind_op m2 = op_map(vram2, VA(80), 0x8000, 0, 0);
	CHECK_EQ(vm_bind(&a, vm, &m2, 1, NULL, 0, NULL, 0), EINVAL_);
	struct macnv_vk_bind_op un48 = op_plain(MACNV_VK_BIND_UNMAP, VA(48), 0x8000);
	CHECK_EQ(vm_bind(&a, vm, &un48, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, vram2), 0);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
	CHECK_EQ(g_mvk.order_violations, 0);
}

/* A bind with waits is answered at once and runs once its waits are reached; a later bind of the
 * same VM queues behind it even without waits; failures are latched. */
static void test_vm_bind_async(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t bo = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x10000);
	const uint32_t s1 = sync_new(&a, vm, 0);
	const uint32_t s2 = sync_new(&a, vm, 0);
	g_mvk.nlog = 0;

	struct macnv_vk_bind_op map = op_map(bo, VA(16), 0x10000, 0, 0);
	struct macnv_vk_sync_op w = {.sync_id = s1, .value = 1};
	struct macnv_vk_sync_op sig = {.sync_id = s2, .value = 1};
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);
	CHECK_EQ(vm_bind(&a, vm, &map, 1, &w, 1, &sig, 1), 0); /* queued: answered at once */
	struct macnv_vk_bind_op un = op_plain(MACNV_VK_BIND_UNMAP, VA(16), 0x8000);
	CHECK_EQ(vm_bind(&a, vm, &un, 1, NULL, 0, NULL, 0),
	         0); /* behind it, though it waits for nothing */
	CHECK_EQ(g_mvk.nlog, 0);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(g_mvk.nlog, 0);

	/* everything a queued bind names stays */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, bo), EBUSY_);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_SYNC_DESTROY, s1), EBUSY_);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_SYNC_DESTROY, s2), EBUSY_);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm), EBUSY_);

	/* the GPU reaches the wait: both run in order, and the signal goes up */
	const uint32_t chan = chan_new(&a, vm, MACNV_VK_ENGINE_COPY);
	struct macnv_vk_push push = {.va = VA(8), .size_bytes = 16};
	struct macnv_vk_sync_op gsig = {.sync_id = s1, .value = 1};
	CHECK_EQ(vk_exec(&a, chan, &push, 1, NULL, 0, &gsig, 1), 0);
	mvk_gpu_retire();
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(mvk_find("map_vram", VA(16)) >= 0);
	CHECK(mvk_find("unmap", VA(16)) > mvk_find("map_vram", VA(16)));
	CHECK_EQ(sync_query(&a, s2), 1u);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);
	/* half the BO is still mapped */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, bo), EBUSY_);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_SYNC_DESTROY, s1), 0);

	/* a queued bind woken by a CPU signal, whose map then fails: the failure is latched and
	 * reported by the next sync point instead of running it */
	const uint32_t s3 = sync_new(&a, vm, 0);
	struct macnv_vk_sync_op w3 = {.sync_id = s3, .value = 5};
	struct macnv_vk_bind_op remap = op_map(bo, VA(16), 0x8000, 0, 0);
	CHECK_EQ(vm_bind(&a, vm, &remap, 1, &w3, 1, NULL, 0), 0);
	g_mvk.fail_map = -MACNV_LX_EIO;
	CHECK_EQ(sync_signal(&a, s3, 5), 0); /* runs it right away */
	CHECK(!readable(&a));
	const int submits = g_mvk.submits;
	CHECK_EQ(vk_exec(&a, chan, &push, 1, NULL, 0, NULL, 0), -MACNV_LX_EIO);
	CHECK_EQ(g_mvk.submits, submits);                           /* not run */
	CHECK_EQ(vk_exec(&a, chan, &push, 1, NULL, 0, NULL, 0), 0); /* latch cleared */

	/* per-connection limit on queued binds */
	const uint32_t never = sync_new(&a, vm, 0);
	struct macnv_vk_sync_op wn = {.sync_id = never, .value = 1};
	struct macnv_vk_bind_op sp = op_plain(MACNV_VK_BIND_MAP_SPARSE, VA(256), 0x1000);
	for (uint32_t i = 0; i < MACNV_VK_MAX_PENDING_BINDS; i++)
		CHECK_EQ(vm_bind(&a, vm, &sp, 1, &wn, 1, NULL, 0), 0);
	CHECK_EQ(vm_bind(&a, vm, &sp, 1, &wn, 1, NULL, 0), ENOSPC_);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);
}

static void test_chan_and_exec(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t vm2 = dev_create(&a, NULL, NULL);
	const uint32_t w = sync_new(&a, vm, 0), s = sync_new(&a, vm, 0),
		       foreign = sync_new(&a, vm2, 0);

	struct macnv_vk_chan_create_req bad = {.vm_id = vm, .engine_mask = 0};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_CHAN_CREATE, &bad, sizeof(bad), NULL, 0), EINVAL_);
	bad.engine_mask = 1u << 5;
	CHECK_EQ(rpc(&a, MACNV_OP_VK_CHAN_CREATE, &bad, sizeof(bad), NULL, 0), EINVAL_);
	bad = (struct macnv_vk_chan_create_req){.vm_id = 99, .engine_mask = MACNV_VK_ENGINE_3D};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_CHAN_CREATE, &bad, sizeof(bad), NULL, 0), EINVAL_);
	const uint32_t gr = chan_new(&a, vm, MACNV_VK_ENGINE_3D | MACNV_VK_ENGINE_COMPUTE);
	const uint32_t ce = chan_new(&a, vm, MACNV_VK_ENGINE_COPY);
	CHECK(gr != ce);

	struct macnv_vk_push pushes[2] = {{.va = VA(8), .size_bytes = 64},
	                                  {.va = VA(9), .size_bytes = 4, .flags = 1}};
	struct macnv_vk_sync_op wait = {.sync_id = w, .value = 3};
	struct macnv_vk_sync_op sig = {.sync_id = s, .value = 4};
	CHECK_EQ(vk_exec(&a, gr, pushes, 2, &wait, 1, &sig, 1), 0);
	CHECK_EQ(g_mvk.last_npushes, 2u);
	CHECK_EQ(g_mvk.last_pushes[1].flags, 1u);
	CHECK_EQ(g_mvk.last_nwaits, 1u);
	CHECK_EQ(g_mvk.last_waits[0].value, 3u);
	CHECK_EQ(g_mvk.last_signals[0].value, 4u);
	/* syncs travel as their semaphore slots */
	struct macnv_vk_sync_create_req q = {.vm_id = vm};
	struct macnv_vk_sync_create_resp sr;
	CHECK_EQ(rpc(&a, MACNV_OP_VK_SYNC_CREATE, &q, sizeof(q), &sr, sizeof(sr)), 0);
	struct macnv_vk_sync_op sig2 = {.sync_id = sr.sync_id, .value = 1};
	CHECK_EQ(vk_exec(&a, ce, NULL, 0, NULL, 0, &sig2, 1), 0);
	CHECK_EQ(g_mvk.last_signals[0].slot, sr.sem_slot);

	/* a sync of another VM, an unknown sync or channel */
	struct macnv_vk_sync_op fw = {.sync_id = foreign, .value = 1};
	CHECK_EQ(vk_exec(&a, gr, pushes, 1, &fw, 1, NULL, 0), EINVAL_);
	CHECK_EQ(vk_exec(&a, gr, pushes, 1, NULL, 0, &fw, 1), EINVAL_);
	CHECK_EQ(vk_exec(&a, 4242, pushes, 1, NULL, 0, NULL, 0), EINVAL_);
	uint8_t junk[20] = {0};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_EXEC, junk, sizeof(junk), NULL, 0), EINVAL_);

	/* NOREPLY: no reply; a failure is latched and reported by the next sync point, which then
	 * does not run */
	int submits = g_mvk.submits;
	(void)exec_send(&a, MACNV_FLAG_NOREPLY, gr, pushes, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(g_mvk.submits, submits + 1);
	g_mvk.fail_submit = -MACNV_LX_EIO;
	(void)exec_send(&a, MACNV_FLAG_NOREPLY, gr, pushes, 1, NULL, 0, NULL, 0);
	g_mvk.fail_submit = -MACNV_LX_ENOMEM; /* first error wins */
	(void)exec_send(&a, MACNV_FLAG_NOREPLY, gr, pushes, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	submits = g_mvk.submits;
	CHECK_EQ(vk_exec(&a, gr, pushes, 1, NULL, 0, NULL, 0), -MACNV_LX_EIO);
	CHECK_EQ(g_mvk.submits, submits);
	CHECK_EQ(vk_exec(&a, gr, pushes, 1, NULL, 0, NULL, 0), 0);
	/* a NOREPLY op other than exec is not run, and latches EINVAL for the next sync point */
	struct macnv_vk_sync_create_req nq = {.vm_id = vm};
	const int sems = g_mvk.live_sems;
	(void)cl_send(&a, MACNV_OP_VK_SYNC_CREATE, MACNV_FLAG_NOREPLY, &nq, sizeof(nq));
	CHECK(!readable(&a));
	CHECK_EQ(g_mvk.live_sems, sems);
	struct macnv_vk_id_req qq = {.id = s};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_SYNC_QUERY, &qq, sizeof(qq), NULL, 0), EINVAL_);
	CHECK_EQ(sync_query(&a, s), 0u);

	/* the VM is busy while it has a channel */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm2), EBUSY_); /* its sync */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_SYNC_DESTROY, foreign), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm2), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_CHAN_DESTROY, ce), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_CHAN_DESTROY, ce), EINVAL_);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_SYNC_DESTROY, w), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_SYNC_DESTROY, s), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_SYNC_DESTROY, sr.sync_id), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm), EBUSY_);
	/* a channel GSP-RM would not free is gone from the client, but keeps its VM from being torn
	 * down: the VM's destroy reports it, and its semaphore page is kept */
	g_mvk.fail_chan_destroy = -MACNV_LX_EIO;
	CHECK_EQ(id_op(&a, MACNV_OP_VK_CHAN_DESTROY, gr), -MACNV_LX_EIO);
	const int kept = g_mvk.kept_sem_pages;
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm), EINVAL_);
	CHECK_EQ(g_mvk.kept_sem_pages, kept + 1);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm), EINVAL_); /* gone either way */

	/* channel limit */
	const uint32_t vm3 = dev_create(&a, NULL, NULL);
	for (uint32_t i = 0; i < MACNV_VK_MAX_CHANS; i++)
		(void)chan_new(&a, vm3, MACNV_VK_ENGINE_COPY);
	struct macnv_vk_chan_create_req more = {.vm_id = vm3, .engine_mask = MACNV_VK_ENGINE_COPY};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_CHAN_CREATE, &more, sizeof(more), NULL, 0), ENOSPC_);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
	CHECK_EQ(g_mvk.order_violations, 0);
}

static void test_sync_wait(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t vm2 = dev_create(&a, NULL, NULL);
	const uint32_t x = sync_new(&a, vm, 2), y = sync_new(&a, vm2, 0);
	struct macnv_vk_sync_op both[2] = {{.sync_id = x, .value = 2}, {.sync_id = y, .value = 1}};

	/* reached already: answered at once; ANY needs one, ALL needs every one */
	CHECK_EQ(wait_reply(&a, wait_send(&a, MACNV_VK_WAIT_ANY, 0, both, 2)), 0);
	CHECK_EQ(wait_reply(&a, wait_send(&a, 0, 0, both, 2)), -MACNV_LX_ETIME); /* polled */
	CHECK_EQ(wait_reply(&a, wait_send(&a, 0, 0, both, 1)), 0);

	/* deferred: no reply until both are reached, through a CPU and a GPU signal */
	const uint32_t id = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, both, 2);
	CHECK(!readable(&a));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_SYNC_DESTROY, y), EBUSY_);
	const uint32_t chan = chan_new(&a, vm2, MACNV_VK_ENGINE_COMPUTE);
	struct macnv_vk_sync_op gy = {.sync_id = y, .value = 1};
	CHECK_EQ(vk_exec(&a, chan, NULL, 0, NULL, 0, &gy, 1), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(!readable(&a)); /* not yet retired */
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(wait_reply(&a, id), 0);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);

	/* ANY wakes on the first; a CPU signal answers the wait right after its own reply */
	struct macnv_vk_sync_op any[2] = {{.sync_id = x, .value = 10}, {.sync_id = y, .value = 10}};
	const uint32_t id2 = wait_send(&a, MACNV_VK_WAIT_ANY, MACNV_VK_TIMEOUT_INFINITE, any, 2);
	CHECK(!readable(&a));
	struct macnv_vk_sync_signal_req sq = {.sync_id = y, .value = 10};
	const uint32_t sid = cl_send(&a, MACNV_OP_VK_SYNC_SIGNAL, 0, &sq, sizeof(sq));
	CHECK_EQ(cl_recv(&a, sid, MACNV_OP_VK_SYNC_SIGNAL, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(wait_reply(&a, id2), 0);

	/* timeouts: ETIME once the deadline passes, and a due deadline makes poll not sleep */
	const uint32_t id3 = wait_send(&a, 0, 1000000000ull, any, 1);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(!readable(&a));
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 2000000000ull);
	CHECK_EQ(wait_reply(&a, id3), -MACNV_LX_ETIME);
	const uint32_t id4 = wait_send(&a, 0, 1000, any, 1);
	usleep(1000);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(wait_reply(&a, id4), -MACNV_LX_ETIME);

	/* malformed and unknown */
	struct macnv_vk_sync_op nosuch = {.sync_id = 777, .value = 1};
	CHECK_EQ(wait_reply(&a, wait_send(&a, 0, 1, &nosuch, 1)), EINVAL_);
	uint8_t junk[24] = {1};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_SYNC_WAIT, junk, sizeof(junk), NULL, 0), EINVAL_);

	/* the per-connection limit on pending waits */
	for (uint32_t i = 0; i < MACNV_VK_MAX_PENDING_WAITS; i++)
		(void)wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, any, 1);
	CHECK(!readable(&a));
	CHECK_EQ(wait_reply(&a, wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, any, 1)), ENOSPC_);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);
}

/* One connection waiting never holds up another: its pending wait only answers when due. */
static void test_two_clients_isolated(void)
{
	struct cl a, b;

	cl_open(&a);
	cl_open(&b);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t bo = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x4000);
	const uint32_t s = sync_new(&a, vm, 0);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_COPY);
	struct macnv_vk_sync_op w = {.sync_id = s, .value = 1};
	const uint32_t wid = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &w, 1);

	/* b knows none of a's ids, and is served while a waits */
	struct macnv_vk_info_resp info;
	CHECK_EQ(rpc(&b, MACNV_OP_VK_INFO, NULL, 0, &info, sizeof(info)), 0);
	CHECK_EQ(id_op(&b, MACNV_OP_VK_BO_FREE, bo), EINVAL_);
	CHECK_EQ(id_op(&b, MACNV_OP_VK_SYNC_DESTROY, s), EINVAL_);
	CHECK_EQ(id_op(&b, MACNV_OP_VK_CHAN_DESTROY, ch), EINVAL_);
	CHECK_EQ(id_op(&b, MACNV_OP_VK_DEV_DESTROY, vm), EINVAL_);
	struct macnv_vk_id_req q = {.id = s};
	CHECK_EQ(rpc(&b, MACNV_OP_VK_SYNC_QUERY, &q, sizeof(q), NULL, 0), EINVAL_);
	CHECK_EQ(sync_signal(&b, s, 1), EINVAL_);
	CHECK_EQ(wait_reply(&b, wait_send(&b, 0, 0, &w, 1)), EINVAL_);
	struct macnv_vk_bo_alloc_resp r;
	CHECK_EQ(bo_alloc(&b, vm, MACNV_VK_BO_VRAM, 4096, &r, NULL), EINVAL_);
	CHECK(!readable(&a));

	/* b's own objects may reuse a's numbers yet stay its own */
	int fd = -1;
	struct macnv_vk_dev_create_resp d;
	const uint32_t bvm = dev_create(&b, &d, &fd);
	CHECK(fd >= 0); /* its own slab, sent on its own connection */
	if (fd >= 0)
		close(fd);
	const uint32_t bs = sync_new(&b, bvm, 0);
	CHECK_EQ(sync_signal(&b, bs, 1), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(!readable(&a));
	CHECK_EQ(sync_signal(&a, s, 1), 0);
	CHECK_EQ(wait_reply(&a, wid), 0);

	cl_close(&b);
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* A connection whose deferred reply cannot be sent is marked broken for the server to drop. */
static void test_broken_peer(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t s = sync_new(&a, vm, 0);
	struct macnv_vk_sync_op w = {.sync_id = s, .value = 1};
	(void)wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &w, 1);
	CHECK(!macnvd_vk_client_broken(a.vc));
	close(a.sv[0]);
	a.sv[0] = -1;
	struct macnv_vk_sync_signal_req sq = {.sync_id = s, .value = 1};
	(void)cl_send(&a, MACNV_OP_VK_SYNC_SIGNAL, 0, &sq, sizeof(sq));
	CHECK(macnvd_vk_client_broken(a.vc));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1); /* the wait is gone with its answer */
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_malformed(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint8_t junk[64] = {0};
	const uint16_t fixed[] = {
		MACNV_OP_VK_DEV_DESTROY,  MACNV_OP_VK_BO_ALLOC,     MACNV_OP_VK_BO_FREE,
		MACNV_OP_VK_CHAN_CREATE,  MACNV_OP_VK_CHAN_DESTROY, MACNV_OP_VK_SYNC_CREATE,
		MACNV_OP_VK_SYNC_DESTROY, MACNV_OP_VK_SYNC_SIGNAL,  MACNV_OP_VK_SYNC_QUERY,
	};
	for (size_t i = 0; i < sizeof(fixed) / sizeof(fixed[0]); i++) {
		CHECK_EQ(rpc(&a, fixed[i], junk, 3, NULL, 0), EINVAL_);
		CHECK_EQ(rpc(&a, fixed[i], junk, 64, NULL, 0), EINVAL_);
		CHECK_EQ(rpc(&a, fixed[i], NULL, 0, NULL, 0), EINVAL_);
	}
	/* reserved fields */
	struct macnv_vk_id_req r = {.id = vm, .reserved = 1};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_DEV_DESTROY, &r, sizeof(r), NULL, 0), EINVAL_);
	struct macnv_vk_sync_create_req sq = {.vm_id = vm, .flags = 1};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_SYNC_CREATE, &sq, sizeof(sq), NULL, 0), EINVAL_);
	/* a VM_BIND whose counts do not match its length, or over the limits */
	struct macnv_vk_vm_bind_req bh = {.vm_id = vm, .nops = 2};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_VM_BIND, &bh, sizeof(bh), NULL, 0), EINVAL_);
	bh.nops = 0xffffffffu;
	CHECK_EQ(rpc(&a, MACNV_OP_VK_VM_BIND, &bh, sizeof(bh), NULL, 0), EINVAL_);
	/* a bad page kind */
	uint8_t buf[16 + 40];
	struct macnv_vk_vm_bind_req one = {.vm_id = vm, .nops = 1};
	struct macnv_vk_bind_op op = op_map(1, VA(16), 0x1000, 0, 0x16);
	memcpy(buf, &one, sizeof(one));
	memcpy(buf + 16, &op, sizeof(op));
	CHECK_EQ(rpc(&a, MACNV_OP_VK_VM_BIND, buf, sizeof(buf), NULL, 0), EINVAL_);
	CHECK_EQ(g_mvk.live_vram + g_mvk.live_gart, 0);
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* A reply carrying a slab fd that cannot be sent: the new VM or BO is taken back, and the slab
 * counts as offered (retained after disconnect). */
static void test_reply_send_failure(void)
{
	struct cl a;

	cl_open(&a);
	const int live = g_mvk.live_vms;
	close(a.sv[0]);
	a.sv[0] = -1;
	struct macnv_vk_dev_create_req q = {0};
	(void)cl_send(&a, MACNV_OP_VK_DEV_CREATE, 0, &q, sizeof(q));
	CHECK_EQ(g_mvk.live_vms, live);
	const int retained = g_mcu.retained;
	macnvd_vk_client_destroy(a.vc);
	macnvd_cuda_client_destroy(a.cc);
	CHECK_EQ(g_mcu.retained, retained + 1);
	close(a.sv[1]);
	CHECK_EQ(mvk_live_total(), 0);
}

/* A crashed client with everything still open: all of it goes, in reverse order, with nothing
 * leaked, and its slabs are retained for its process. */
static void test_disconnect_cleanup(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t vram = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x10000);
	const uint32_t gart = bo_new(&a, vm, MACNV_VK_BO_GART, 0x8000);
	(void)bo_new(&a, vm, MACNV_VK_BO_GART, 0x4000); /* never mapped */
	const uint32_t s = sync_new(&a, vm, 0);
	(void)chan_new(&a, vm, MACNV_VK_ENGINE_3D);
	(void)chan_new(&a, vm, MACNV_VK_ENGINE_COPY);
	struct macnv_vk_bind_op ops[2] = {op_map(vram, VA(16), 0x10000, 0, 6),
	                                  op_map(gart, VA(32), 0x8000, 0, 0)};
	CHECK_EQ(vm_bind(&a, vm, ops, 2, NULL, 0, NULL, 0), 0);
	struct macnv_vk_sync_op w = {.sync_id = s, .value = 1};
	struct macnv_vk_bind_op sp = op_plain(MACNV_VK_BIND_MAP_SPARSE, VA(64), 0x10000);
	CHECK_EQ(vm_bind(&a, vm, &sp, 1, &w, 1, NULL, 0), 0);
	(void)wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &w, 1);
	CHECK(mvk_live_total() > 0);

	g_mvk.nlog = 0;
	const int retained = g_mcu.retained, released = g_mcu.released;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
	CHECK_EQ(g_mvk.order_violations, 0);
	CHECK_EQ(mvk_count("chan_destroy"), 2);
	CHECK(mvk_find("chan_destroy", UINT64_MAX) < mvk_find("sem_free", UINT64_MAX));
	CHECK(mvk_find("sem_free", UINT64_MAX) < mvk_find("vm_destroy", UINT64_MAX));
	CHECK(mvk_find("vm_destroy", UINT64_MAX) < mvk_find("vram_free", UINT64_MAX));
	CHECK(mvk_find("vm_destroy", UINT64_MAX) < mvk_find("gart_free", UINT64_MAX));
	CHECK_EQ(mvk_find("map_sparse", UINT64_MAX), -1); /* the queued bind never ran */
	CHECK_EQ(g_mcu.retained, retained + 1);           /* the slabs whose fds it received */
	CHECK_EQ(g_mcu.released, released);
	CHECK_EQ(g_mcu.last_retain_pid, (int32_t)getpid());
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);

	/* a VM that cannot be torn down: what it maps is given up, what it does not map is freed */
	cl_open(&a);
	const uint32_t vm2 = dev_create(&a, NULL, NULL);
	const uint32_t mv = bo_new(&a, vm2, MACNV_VK_BO_VRAM, 0x4000);
	const uint32_t mg = bo_new(&a, vm2, MACNV_VK_BO_GART, 0x4000);
	(void)bo_new(&a, vm2, MACNV_VK_BO_GART, 0x4000);
	(void)bo_new(&a, vm2, MACNV_VK_BO_VRAM, 0x4000);
	struct macnv_vk_bind_op m2[2] = {op_map(mv, VA(16), 0x4000, 0, 0),
	                                 op_map(mg, VA(32), 0x4000, 0, 0)};
	CHECK_EQ(vm_bind(&a, vm2, m2, 2, NULL, 0, NULL, 0), 0);
	g_mvk.fail_vm_destroy = -MACNV_LX_EIO;
	const int fv = g_mvk.forgotten_vram, fg = g_mvk.forgotten_gart, kept = g_mvk.kept_sem_pages;
	cl_close(&a);
	CHECK_EQ(g_mvk.forgotten_vram, fv + 1);
	CHECK_EQ(g_mvk.forgotten_gart, fg + 1);
	CHECK_EQ(g_mvk.kept_sem_pages, kept + 1);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_limits(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	for (uint32_t i = 0; i < MACNV_VK_MAX_SYNCS; i++) {
		struct macnv_vk_sync_create_req q = {.vm_id = vm};
		struct macnv_vk_sync_create_resp r;
		int32_t st = rpc(&a, MACNV_OP_VK_SYNC_CREATE, &q, sizeof(q), &r, sizeof(r));

		/* the mock page has 2048 slots: the rest of the 4096 go to a second VM */
		if (st == -MACNV_LX_ENOMEM) {
			const uint32_t vm2 = dev_create(&a, NULL, NULL);
			q.vm_id = vm2;
			st = rpc(&a, MACNV_OP_VK_SYNC_CREATE, &q, sizeof(q), &r, sizeof(r));
			for (i++; st == 0 && i < MACNV_VK_MAX_SYNCS; i++)
				st = rpc(&a, MACNV_OP_VK_SYNC_CREATE, &q, sizeof(q), &r, sizeof(r));
			CHECK_EQ(st, 0);
			break;
		}
		CHECK_EQ(st, 0);
	}
	struct macnv_vk_sync_create_req q = {.vm_id = vm};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_SYNC_CREATE, &q, sizeof(q), NULL, 0), ENOSPC_);
	for (uint32_t i = 0; i < MACNV_VK_MAX_BOS; i++) {
		struct macnv_vk_bo_alloc_resp r;

		if (bo_alloc(&a, vm, MACNV_VK_BO_VRAM, 4096, &r, NULL) != 0) {
			CHECK(0);
			break;
		}
	}
	struct macnv_vk_bo_alloc_resp r;
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_VRAM, 4096, &r, NULL), ENOSPC_);
	CHECK_EQ(g_mvk.live_vram, (int)MACNV_VK_MAX_BOS);
	/* freeing every other BO, then every one left, finds each exactly once: the id map's
	 * deletes never lose or duplicate an entry */
	int freed = 0;
	for (uint32_t id = 1; id < 70000; id += 2)
		freed += id_op(&a, MACNV_OP_VK_BO_FREE, id) == 0;
	CHECK_EQ(g_mvk.live_vram, (int)MACNV_VK_MAX_BOS - freed);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_VRAM, 4096, &r, NULL), 0);
	for (uint32_t id = 2; id < r.bo_id; id += 2) /* ids only grow: r.bo_id is the newest */
		freed += id_op(&a, MACNV_OP_VK_BO_FREE, id) == 0;
	CHECK_EQ(freed, (int)MACNV_VK_MAX_BOS);
	CHECK_EQ(g_mvk.live_vram, 1);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, r.bo_id), 0);
	CHECK_EQ(g_mvk.live_vram, 0);
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

int main(void)
{
	mvk_init();
	struct macnvd_cuda_config cfg = {.peer_alive = peer_alive};
	CHECK_EQ(macnvd_cuda_create(&g_mcu_ops, &cfg, &g_cuda), 0);
	struct macnvd_vk_ops broken = g_mvk_ops;
	broken.submit = NULL;
	CHECK_EQ(macnvd_vk_create(&broken, g_cuda, &g_vk), EINVAL_);
	CHECK(g_vk == NULL);
	CHECK_EQ(macnvd_vk_create(&g_mvk_ops, g_cuda, &g_vk), 0);

	test_info_and_timestamp();
	test_dev_create_and_sem_page();
	test_bo_alloc_free();
	test_vm_bind_sync();
	test_vm_bind_async();
	test_chan_and_exec();
	test_sync_wait();
	test_two_clients_isolated();
	test_broken_peer();
	test_malformed();
	test_reply_send_failure();
	test_disconnect_cleanup();
	test_limits();

	macnvd_vk_destroy(g_vk);
	g_peer_alive = false;
	(void)macnvd_cuda_reap_exited_peers(g_cuda);
	macnvd_cuda_destroy(g_cuda);
	mvk_fini();
	if (g_fail) {
		fprintf(stderr, "test_macnvd_vk: FAIL (%d check(s))\n", g_fail);
		return 1;
	}
	printf("test_macnvd_vk: PASS\n");
	return 0;
}
