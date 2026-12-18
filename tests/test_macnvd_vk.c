/*
 * macnvd Vulkan backend tests (offline): every Wire v3 Vulkan opcode (0x001..0x00F) served by
 * macnvd_vk over a mock driver whose semaphore pages and GART BOs live in real shared-memory
 * slabs, with replies travelling over AF_UNIX socketpairs through macnv_wire_send/recv.
 *
 * Covered: the semaphore page delivered once per connection and readable through a PROT_READ
 * mapping, VRAM and GART BOs (slab fds sent once), synchronous and queued VM binds (FIFO per VM,
 * signals, failures latched or handed to the waits they strand, a bind behind a queued one
 * answered only once it ran, every op checked before the first runs), the range record at
 * scale and at its cap, channels and exec with NOREPLY latching, execs queued for ring room and
 * released by a host signal, channels destroyed with work in flight retired later, sync create /
 * destroy / signal / query, deferred waits (any / all, GPU and CPU signals, timeouts, poll
 * timeouts, arrival order), BUSY refusals while a resource is referenced, per-connection limits,
 * cross-client isolation, malformed requests, rollback when a reply carrying an fd cannot be
 * sent, connections whose deferred reply cannot be sent marked for dropping, and crash-safe
 * disconnect cleanup in reverse order with zero leaks, busy channels retired side by side
 * without blocking, and slabs retained for the peer process only once everything is released.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#define MVK_SLAB_BYTES (256u << 20)
#include "macnvd_vk_mock.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <time.h>
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
#include <arm_neon.h>
#endif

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

/* What the server does when a connection goes: the Vulkan client, which takes the CUDA client
 * with it, or the CUDA client alone. Channels it left draining are then retired as if their
 * work had finished and their drain time had passed, so the test sees everything released. */
static void cl_close(struct cl *c)
{
	if (c->vc)
		macnvd_vk_client_destroy(c->vc);
	else
		macnvd_cuda_client_destroy(c->cc);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 10ull * 1000000000ull);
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
static uint32_t cl_send_fd(struct cl *c, uint16_t op, uint32_t flags, const void *p, uint32_t len,
                           int in_fd)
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
	int pass_fd = -1;

	if (!copy)
		abort();
	if (len)
		memcpy(copy, p, len);
	if (in_fd >= 0) {
		pass_fd = dup(in_fd);
		if (pass_fd < 0)
			abort();
	}
	macnvd_vk_handle_fd(g_vk, c->sv[1], &c->cc, &c->vc, &h, len ? copy : NULL, pass_fd);
	free(copy);
	return h.req_id;
}

static uint32_t cl_send(struct cl *c, uint16_t op, uint32_t flags, const void *p, uint32_t len)
{
	return cl_send_fd(c, op, flags, p, len, -1);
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
	CHECK_EQ(info.gart_total_bytes, 1536ull << 20);
	CHECK_EQ(info.gart_free_bytes, 1024ull << 20);
	CHECK(info.daemon_version[0] != '\0');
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
	for (uint8_t kind = 1; kind <= 5; kind++) {
		ops[0].pte_kind = kind;
		CHECK_EQ(vm_bind(&a, vm, ops, 1, NULL, 0, NULL, 0), 0);
		CHECK_EQ(g_mvk.last_vram_kind, kind);
	}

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
	/* behind it, though it waits for nothing: queued, and answered only once its ops ran */
	struct macnv_vk_bind_op un = op_plain(MACNV_VK_BIND_UNMAP, VA(16), 0x8000);
	const uint32_t un_id = bind_send(&a, vm, &un, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(g_mvk.nlog, 0);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(g_mvk.nlog, 0);
	CHECK(!readable(&a));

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
	CHECK_EQ(cl_recv(&a, un_id, MACNV_OP_VK_VM_BIND, NULL, 0, NULL, NULL), 0); /* it ran */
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

	/* the GPU reaches the wait and runs everything submitted: both channels go idle */
	CHECK_EQ(sync_signal(&a, w, 3), 0);
	mvk_gpu_retire();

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
	 * down: the VM's destroy reports it (-EIO) and the VM is gone, its semaphore page kept */
	g_mvk.fail_chan_destroy = -MACNV_LX_EIO;
	CHECK_EQ(id_op(&a, MACNV_OP_VK_CHAN_DESTROY, gr), -MACNV_LX_EIO);
	const int kept = g_mvk.kept_sem_pages;
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm), -MACNV_LX_EIO);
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
	/* Compressible ZF32/X24S8 is invalid even with an otherwise valid BO range. */
	uint8_t buf[16 + 40];
	struct macnv_vk_vm_bind_req one = {.vm_id = vm, .nops = 1};
	uint32_t depth_bo = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x10000);
	struct macnv_vk_bind_op op = op_map(depth_bo, VA(16), 0x1000, 0, 0x0d);
	memcpy(buf, &one, sizeof(one));
	memcpy(buf + 16, &op, sizeof(op));
	CHECK_EQ(rpc(&a, MACNV_OP_VK_VM_BIND, buf, sizeof(buf), NULL, 0), EINVAL_);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, depth_bo), 0);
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
	macnvd_vk_client_destroy(a.vc); /* and the CUDA client with it */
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

#define SEC_NS 1000000000ull

static uint64_t elapsed_ns(uint64_t since)
{
	return macnvd_vk_now_ns() - since;
}

/* A VK_EXEC the ring has no room for is queued, not waited for: the daemon keeps serving the
 * connection - the host signal the work ahead of it waits on included - and submits it, in
 * order, once there is room. Its reply, owed or not, reports how that submit went. */
static void test_exec_queued_for_ring_room(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t t = sync_new(&a, vm, 0), done = sync_new(&a, vm, 0),
		       late = sync_new(&a, vm, 0);
	const uint32_t chan = chan_new(&a, vm, MACNV_VK_ENGINE_COMPUTE);
	struct macnv_vk_push push = {.va = VA(8), .size_bytes = 16};
	struct macnv_vk_sync_op tw[5];
	for (uint32_t i = 0; i < 5; i++)
		tw[i] = (struct macnv_vk_sync_op){.sync_id = t, .value = i};
	struct macnv_vk_sync_op sig_done = {.sync_id = done, .value = 7};

	g_mvk.ring_cap = 2;
	/* two execs waiting on a timeline only the host signals fill the ring */
	CHECK_EQ(vk_exec(&a, chan, &push, 1, &tw[1], 1, NULL, 0), 0);
	CHECK_EQ(vk_exec(&a, chan, &push, 1, &tw[2], 1, NULL, 0), 0);
	const int submits = g_mvk.submits;
	/* the next is queued with its reply deferred, and a NOREPLY one queues behind it */
	const uint32_t x3 = exec_send(&a, 0, chan, &push, 1, NULL, 0, &sig_done, 1);
	(void)exec_send(&a, MACNV_FLAG_NOREPLY, chan, &push, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(g_mvk.submits, submits);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(!readable(&a));
	/* what a queued exec names stays, and the connection is still served */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_SYNC_DESTROY, done), EBUSY_);
	CHECK_EQ(sync_query(&a, t), 0u);

	/* the host signal the first exec waits on: the GPU moves on, and the queued exec goes in */
	CHECK_EQ(sync_signal(&a, t, 1), 0);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, x3, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.submits, submits + 1);
	CHECK_EQ(g_mvk.last_signals[0].value, 7u); /* in order: x3 before the NOREPLY one */
	CHECK_EQ(sync_signal(&a, t, 2), 0);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(g_mvk.submits, submits + 2);
	CHECK_EQ(g_mvk.last_nsignals, 0u);
	mvk_gpu_retire();
	CHECK_EQ(sync_query(&a, done), 7u);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);
	CHECK(!readable(&a));

	/* a queued NOREPLY exec whose submit fails: the wait on its signal hears of it, and the
	 * error, taken by that wait, is not latched for an unrelated sync point */
	CHECK_EQ(vk_exec(&a, chan, &push, 1, &tw[3], 1, NULL, 0), 0);
	CHECK_EQ(vk_exec(&a, chan, &push, 1, &tw[3], 1, NULL, 0), 0);
	struct macnv_vk_sync_op sig_late = {.sync_id = late, .value = 1};
	(void)exec_send(&a, MACNV_FLAG_NOREPLY, chan, &push, 1, NULL, 0, &sig_late, 1);
	const uint32_t wid = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &sig_late, 1);
	CHECK(!readable(&a));
	g_mvk.fail_submit = -MACNV_LX_EIO;
	CHECK_EQ(sync_signal(&a, t, 3), 0); /* runs the queue: the submit fails */
	CHECK_EQ(wait_reply(&a, wid), -MACNV_LX_EIO);
	CHECK_EQ(sync_query(&a, t), 3u);
	mvk_gpu_retire();

	/* the per-connection limit on queued execs */
	CHECK_EQ(vk_exec(&a, chan, &push, 1, &tw[4], 1, NULL, 0), 0);
	CHECK_EQ(vk_exec(&a, chan, &push, 1, &tw[4], 1, NULL, 0), 0);
	for (uint32_t i = 0; i < MACNV_VK_MAX_QUEUED_EXECS; i++)
		(void)exec_send(&a, MACNV_FLAG_NOREPLY, chan, &push, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(vk_exec(&a, chan, &push, 1, NULL, 0, NULL, 0), ENOSPC_);

	/* A queue rejection strands the same waits as a failed submit, with or without a reply. */
	const uint32_t wr = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &sig_late, 1);
	const uint32_t xr = exec_send(&a, 0, chan, &push, 1, NULL, 0, &sig_late, 1);
	CHECK_EQ(wait_reply(&a, wr), ENOSPC_);
	CHECK_EQ(cl_recv(&a, xr, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), ENOSPC_);
	const uint32_t wn = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &sig_late, 1);
	(void)exec_send(&a, MACNV_FLAG_NOREPLY, chan, &push, 1, NULL, 0, &sig_late, 1);
	CHECK_EQ(wait_reply(&a, wn), ENOSPC_);
	CHECK_EQ(sync_query(&a, late), 0u); /* the wait took the error, not the latch */

	/* a disconnect drops the queued execs unsubmitted */
	const int before = g_mvk.submits;
	g_mvk.ring_cap = 0;
	cl_close(&a);
	CHECK_EQ(g_mvk.submits, before);
	CHECK_EQ(mvk_live_total(), 0);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);
}

/* A submit failure reaches every outstanding wait on its signals as well as the requester.
 * A full ring alone, however long the host takes to signal it, is not a channel fault. */
static void test_failed_exec_wakes_waits(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_COMPUTE);
	struct macnv_vk_push push = {.va = VA(8), .size_bytes = 16};
	struct macnv_vk_sync_op gate = {.sync_id = sync_new(&a, vm, 0), .value = 1};
	struct macnv_vk_sync_op sig[] = {
		{.sync_id = sync_new(&a, vm, 0), .value = 1},
		{.sync_id = sync_new(&a, vm, 0), .value = 2},
	};
	const uint32_t w1 = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, sig, 1);
	const uint32_t w2 = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, sig + 1, 1);
	g_mvk.fail_submit = -MACNV_LX_EIO;
	const uint32_t x = exec_send(&a, 0, ch, &push, 1, &gate, 1, sig, 2);
	CHECK_EQ(wait_reply(&a, w1), -MACNV_LX_EIO);
	CHECK_EQ(wait_reply(&a, w2), -MACNV_LX_EIO);
	CHECK_EQ(cl_recv(&a, x, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), -MACNV_LX_EIO);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);

	g_mvk.ring_cap = 1;
	CHECK_EQ(vk_exec(&a, ch, &push, 1, &gate, 1, NULL, 0), 0);
	const uint32_t queued = exec_send(&a, 0, ch, &push, 1, NULL, 0, sig, 1);
	(void)exec_send(&a, MACNV_FLAG_NOREPLY, ch, &push, 1, NULL, 0, sig + 1, 1);
	const uint32_t w3 = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, sig, 1);
	const uint32_t w4 = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, sig + 1, 1);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 10 * SEC_NS);
	CHECK(!readable(&a));
	g_mvk.subs[0].ch->faulted = true;
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 11 * SEC_NS);
	CHECK_EQ(wait_reply(&a, w3), -MACNV_LX_EIO);
	CHECK_EQ(cl_recv(&a, queued, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), -MACNV_LX_EIO);
	CHECK_EQ(wait_reply(&a, w4), -MACNV_LX_EIO);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);
	CHECK_EQ(sync_query(&a, sig[1].sync_id), 0u);
	g_mvk.ring_cap = 0;
	cl_close(&a);
}

/* A later NOREPLY failure on another channel belongs to the next request, not the queue. */
static void test_queued_exec_precedes_latch(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t first = chan_new(&a, vm, MACNV_VK_ENGINE_COMPUTE);
	const uint32_t other = chan_new(&a, vm, MACNV_VK_ENGINE_COPY);
	struct macnv_vk_push push = {.va = VA(8), .size_bytes = 16};
	struct macnv_vk_sync_op done = {.sync_id = sync_new(&a, vm, 0), .value = 7};
	g_mvk.ring_cap = 1;
	CHECK_EQ(vk_exec(&a, first, &push, 1, NULL, 0, NULL, 0), 0);
	const uint32_t x = exec_send(&a, 0, first, &push, 1, NULL, 0, &done, 1);
	g_mvk.fail_submit = -MACNV_LX_EIO;
	(void)exec_send(&a, MACNV_FLAG_NOREPLY, other, &push, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, x, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	mvk_gpu_retire();
	struct macnv_vk_id_req q = {.id = done.sync_id};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_SYNC_QUERY, &q, sizeof(q), NULL, 0), -MACNV_LX_EIO);
	CHECK_EQ(sync_query(&a, done.sync_id), 7u);
	g_mvk.ring_cap = 0;
	cl_close(&a);
}

/* VK_CHAN_DESTROY of a channel with work in flight takes the id at once but closes the channel,
 * and answers, only once that work retired - submitting execs still queued on it first - or the
 * drain time ran out, cancelling what is still queued then. */
static void test_chan_destroy_with_work_in_flight(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t never = sync_new(&a, vm, 0), s = sync_new(&a, vm, 0);
	struct macnv_vk_push push = {.va = VA(8), .size_bytes = 16};
	struct macnv_vk_sync_op wn = {.sync_id = never, .value = 1};
	const int live = g_mvk.live_chans;

	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_COPY);
	CHECK_EQ(vk_exec(&a, ch, &push, 1, &wn, 1, NULL, 0), 0);
	struct macnv_vk_id_req q = {.id = ch};
	const uint32_t d = cl_send(&a, MACNV_OP_VK_CHAN_DESTROY, 0, &q, sizeof(q));
	CHECK(!readable(&a));
	CHECK_EQ(g_mvk.live_chans, live + 1);
	/* the id is gone at once; the channel still holds its VM */
	CHECK_EQ(vk_exec(&a, ch, &push, 1, NULL, 0, NULL, 0), EINVAL_);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_CHAN_DESTROY, ch), EINVAL_);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_DEV_DESTROY, vm), EBUSY_);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + SEC_NS);
	CHECK(!readable(&a));
	/* its work retires: closed, and answered */
	CHECK_EQ(sync_signal(&a, never, 1), 0);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, d, MACNV_OP_VK_CHAN_DESTROY, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.live_chans, live);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);

	/* work that never retires: closed once the drain time has passed */
	const uint32_t ch2 = chan_new(&a, vm, MACNV_VK_ENGINE_COPY);
	struct macnv_vk_sync_op wn5 = {.sync_id = never, .value = 5};
	CHECK_EQ(vk_exec(&a, ch2, &push, 1, &wn5, 1, NULL, 0), 0);
	const uint64_t t0 = macnvd_vk_now_ns();
	q.id = ch2;
	const uint32_t d2 = cl_send(&a, MACNV_OP_VK_CHAN_DESTROY, 0, &q, sizeof(q));
	macnvd_vk_tick(g_vk, t0 + SEC_NS);
	CHECK(!readable(&a));
	macnvd_vk_tick(g_vk, t0 + 3u * SEC_NS);
	CHECK_EQ(cl_recv(&a, d2, MACNV_OP_VK_CHAN_DESTROY, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.live_chans, live);

	/* execs still queued on it are submitted before it closes */
	g_mvk.ring_cap = 1;
	const uint32_t ch3 = chan_new(&a, vm, MACNV_VK_ENGINE_COPY);
	CHECK_EQ(vk_exec(&a, ch3, &push, 1, NULL, 0, NULL, 0), 0);
	struct macnv_vk_sync_op ss = {.sync_id = s, .value = 1};
	const uint32_t x = exec_send(&a, 0, ch3, &push, 1, NULL, 0, &ss, 1);
	q.id = ch3;
	const uint32_t d3 = cl_send(&a, MACNV_OP_VK_CHAN_DESTROY, 0, &q, sizeof(q));
	CHECK(!readable(&a));
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, x, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	CHECK(!readable(&a)); /* that exec is now in flight */
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, d3, MACNV_OP_VK_CHAN_DESTROY, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(sync_query(&a, s), 1u);

	/* ... and cancelled when the drain time runs out first: an owed reply says so, a NOREPLY
	 * exec's error is latched */
	const uint32_t ch4 = chan_new(&a, vm, MACNV_VK_ENGINE_COPY);
	CHECK_EQ(vk_exec(&a, ch4, &push, 1, &wn5, 1, NULL, 0), 0);
	const uint32_t x4 = exec_send(&a, 0, ch4, &push, 1, NULL, 0, NULL, 0);
	(void)exec_send(&a, MACNV_FLAG_NOREPLY, ch4, &push, 1, NULL, 0, NULL, 0);
	q.id = ch4;
	const uint64_t t1 = macnvd_vk_now_ns();
	const uint32_t d4 = cl_send(&a, MACNV_OP_VK_CHAN_DESTROY, 0, &q, sizeof(q));
	macnvd_vk_tick(g_vk, t1 + 3u * SEC_NS);
	CHECK_EQ(cl_recv(&a, x4, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), -MACNV_LX_ECANCELED);
	CHECK_EQ(cl_recv(&a, d4, MACNV_OP_VK_CHAN_DESTROY, NULL, 0, NULL, NULL), 0);
	struct macnv_vk_id_req qs = {.id = s};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_SYNC_QUERY, &qs, sizeof(qs), NULL, 0), -MACNV_LX_ECANCELED);
	CHECK_EQ(sync_query(&a, s), 1u);
	CHECK_EQ(g_mvk.live_chans, live);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);

	g_mvk.ring_cap = 0;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* A client that disconnects with work stuck on its channels: nothing waits for it. Idle channels
 * close at once, the busy ones all drain side by side and close in the same tick when the drain
 * time runs out, and only then go its syncs, VM, BOs and CUDA client (whose slabs are retained
 * for its process). Shutting the device down closes a channel still draining at once. */
static void test_disconnect_retires_busy_channels(void)
{
	enum { BUSY = 8 };
	struct cl a, b;

	cl_open(&a);
	cl_open(&b);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t gart = bo_new(&a, vm, MACNV_VK_BO_GART, 0x4000);
	const uint32_t never = sync_new(&a, vm, 0);
	struct macnv_vk_push push = {.va = VA(8), .size_bytes = 16};
	struct macnv_vk_sync_op wn = {.sync_id = never, .value = 1};
	struct macnv_vk_bind_op map = op_map(gart, VA(16), 0x4000, 0, 0);
	CHECK_EQ(vm_bind(&a, vm, &map, 1, NULL, 0, NULL, 0), 0);
	for (int i = 0; i < BUSY; i++) {
		const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_COPY);
		CHECK_EQ(vk_exec(&a, ch, &push, 1, &wn, 1, NULL, 0), 0);
	}
	(void)chan_new(&a, vm, MACNV_VK_ENGINE_COPY); /* idle */
	(void)wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &wn, 1);
	struct macnv_vk_bind_op sp = op_plain(MACNV_VK_BIND_MAP_SPARSE, VA(64), 0x1000);
	CHECK_EQ(vm_bind(&a, vm, &sp, 1, &wn, 1, NULL, 0), 0);

	g_mvk.nlog = 0;
	const int retained = g_mcu.retained, chans = g_mvk.live_chans;
	const uint64_t t0 = macnvd_vk_now_ns();
	macnvd_vk_client_destroy(a.vc);
	CHECK(elapsed_ns(t0) < SEC_NS / 10u);
	CHECK_EQ(g_mvk.live_chans, chans - 1); /* the idle one closed at once */
	CHECK_EQ(g_mvk.live_vms, 1);
	CHECK_EQ(g_mcu.retained, retained); /* the CUDA client waits for the channels */
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	/* another connection is served meanwhile */
	struct macnv_vk_info_resp info;
	CHECK_EQ(rpc(&b, MACNV_OP_VK_INFO, NULL, 0, &info, sizeof(info)), 0);
	macnvd_vk_tick(g_vk, t0 + SEC_NS);
	CHECK_EQ(g_mvk.live_chans, chans - 1);
	/* the drain time runs out for all of them together */
	macnvd_vk_tick(g_vk, t0 + 3u * SEC_NS);
	CHECK_EQ(g_mvk.live_chans, chans - 1 - BUSY);
	CHECK_EQ(mvk_count("chan_destroy"), BUSY + 1);
	CHECK_EQ(mvk_find("map_sparse", UINT64_MAX), -1); /* the queued bind never ran */
	CHECK(mvk_find("chan_destroy", UINT64_MAX) < mvk_find("sem_free", UINT64_MAX));
	CHECK(mvk_find("sem_free", UINT64_MAX) < mvk_find("vm_destroy", UINT64_MAX));
	CHECK(mvk_find("vm_destroy", UINT64_MAX) < mvk_find("gart_free", UINT64_MAX));
	CHECK_EQ(g_mcu.retained, retained + 1);
	CHECK_EQ(g_mvk.order_violations, 0);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);
	close(a.sv[0]);
	close(a.sv[1]);
	cl_close(&b);
	CHECK_EQ(mvk_live_total(), 0);

	/* work that retires before the drain time is up: released as soon as it has */
	cl_open(&a);
	const uint32_t vm2 = dev_create(&a, NULL, NULL);
	const uint32_t ch2 = chan_new(&a, vm2, MACNV_VK_ENGINE_COPY);
	CHECK_EQ(vk_exec(&a, ch2, &push, 1, NULL, 0, NULL, 0), 0);
	macnvd_vk_client_destroy(a.vc);
	CHECK_EQ(g_mvk.live_chans, 1);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(g_mvk.live_chans, 1);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(mvk_live_total(), 0);
	close(a.sv[0]);
	close(a.sv[1]);

	/* shutdown: a device destroyed while a channel is still draining closes it at once */
	struct macnvd_vk_device *saved = g_vk;
	CHECK_EQ(macnvd_vk_create(&g_mvk_ops, g_cuda, &g_vk), 0);
	cl_open(&a);
	const uint32_t vm3 = dev_create(&a, NULL, NULL);
	const uint32_t s3 = sync_new(&a, vm3, 0);
	const uint32_t ch3 = chan_new(&a, vm3, MACNV_VK_ENGINE_COPY);
	struct macnv_vk_sync_op w3 = {.sync_id = s3, .value = 1};
	CHECK_EQ(vk_exec(&a, ch3, &push, 1, &w3, 1, NULL, 0), 0);
	macnvd_vk_client_destroy(a.vc);
	CHECK_EQ(g_mvk.live_chans, 1);
	const uint64_t t1 = macnvd_vk_now_ns();
	macnvd_vk_destroy(g_vk);
	CHECK(elapsed_ns(t1) < SEC_NS / 10u);
	g_vk = saved;
	CHECK_EQ(mvk_live_total(), 0);
	close(a.sv[0]);
	close(a.sv[1]);
}

/* A queued bind that fails when it runs answers, with its error, every wait it was to satisfy
 * - even one that would wait forever - and leaves the latch to failures nothing else reported. */
static void test_failed_bind_wakes_waits(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t bo = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x10000);
	const uint32_t sa = sync_new(&a, vm, 0), sb = sync_new(&a, vm, 0),
		       other = sync_new(&a, vm, 0);
	struct macnv_vk_bind_op map = op_map(bo, VA(16), 0x10000, 0, 0);
	struct macnv_vk_sync_op wa = {.sync_id = sa, .value = 1};
	struct macnv_vk_sync_op wb = {.sync_id = sb, .value = 1};
	struct macnv_vk_sync_op wo = {.sync_id = other, .value = 1};
	CHECK_EQ(vm_bind(&a, vm, &map, 1, &wa, 1, &wb, 1), 0);
	const uint32_t w1 = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &wb, 1);
	const uint32_t w2 = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &wo, 1);
	CHECK(!readable(&a));
	g_mvk.fail_map = -MACNV_LX_EIO;
	CHECK_EQ(sync_signal(&a, sa, 1), 0); /* runs the bind, which fails */
	CHECK_EQ(wait_reply(&a, w1), -MACNV_LX_EIO);
	CHECK(!readable(&a)); /* the unrelated wait is still pending */
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	CHECK_EQ(sync_query(&a, other), 0u); /* and is not handed the error either */
	CHECK_EQ(sync_signal(&a, other, 1), 0);
	CHECK_EQ(wait_reply(&a, w2), 0);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);

	/* Reaching 2 releases the bind and satisfies the wait in the same tick. Failure to
	 * signal 5 cannot undo that success, and the error still needs to be reported. */
	wa.value = 2;
	struct macnv_vk_sync_op later = {.sync_id = sa, .value = 5};
	CHECK_EQ(vm_bind(&a, vm, &map, 1, &wa, 1, &later, 1), 0);
	const uint32_t reached = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &wa, 1);
	g_mvk.fail_map = -MACNV_LX_EIO;
	CHECK_EQ(sync_signal(&a, sa, 2), 0);
	CHECK_EQ(wait_reply(&a, reached), 0);
	struct macnv_vk_id_req q = {.id = sa};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_SYNC_QUERY, &q, sizeof(q), NULL, 0), -MACNV_LX_EIO);
	CHECK_EQ(sync_query(&a, sa), 2u);
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Waits that become due together are answered in the order they arrived. */
static void test_waits_answered_in_arrival_order(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t s = sync_new(&a, vm, 0), u = sync_new(&a, vm, 0);
	struct macnv_vk_sync_op e[2] = {{.sync_id = s, .value = 1}, {.sync_id = u, .value = 9}};
	uint32_t ids[5];
	ids[0] = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &e[0], 1);
	ids[1] = wait_send(&a, MACNV_VK_WAIT_ANY, MACNV_VK_TIMEOUT_INFINITE, e, 2);
	ids[2] = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &e[0], 1);
	ids[3] = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &e[1], 1); /* not this one */
	ids[4] = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &e[0], 1);
	CHECK(!readable(&a));
	CHECK_EQ(sync_signal(&a, s, 1), 0);
	CHECK_EQ(wait_reply(&a, ids[0]), 0);
	CHECK_EQ(wait_reply(&a, ids[1]), 0);
	CHECK_EQ(wait_reply(&a, ids[2]), 0);
	CHECK_EQ(wait_reply(&a, ids[4]), 0);
	CHECK(!readable(&a));
	CHECK_EQ(sync_signal(&a, u, 9), 0);
	CHECK_EQ(wait_reply(&a, ids[3]), 0);
	/* and the queue keeps its order once its last entry has gone */
	ids[0] =
		wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &(struct macnv_vk_sync_op){s, 0, 2}, 1);
	ids[1] =
		wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &(struct macnv_vk_sync_op){s, 0, 2}, 1);
	CHECK_EQ(sync_signal(&a, s, 2), 0);
	CHECK_EQ(wait_reply(&a, ids[0]), 0);
	CHECK_EQ(wait_reply(&a, ids[1]), 0);
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Every op of a VK_VM_BIND is checked before the first one runs: a bad op k changes nothing. A
 * failure while they run stops there, and the ops before it stay applied. */
static void test_bind_checked_before_running(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL), vm2 = dev_create(&a, NULL, NULL);
	const uint32_t bo = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x4000);
	const uint32_t other = bo_new(&a, vm2, MACNV_VK_BO_VRAM, 0x4000);
	const uint32_t s = sync_new(&a, vm, 0);
	struct macnv_vk_sync_op ws = {.sync_id = s, .value = 1};
	struct macnv_vk_bind_op ops[3] = {
		op_map(bo, VA(16), 0x4000, 0, 0),              /* valid map */
		op_plain(MACNV_VK_BIND_UNMAP, VA(32), 0x1000), /* valid unmap */
		op_map(other, VA(48), 0x1000, 0, 0),           /* a BO of another VM */
	};

	g_mvk.nlog = 0;
	CHECK_EQ(vm_bind(&a, vm, ops, 3, NULL, 0, NULL, 0), EINVAL_);
	CHECK_EQ(vm_bind(&a, vm, ops, 3, &ws, 1, NULL, 0), EINVAL_); /* nor queued */
	CHECK_EQ(g_mvk.nlog, 0);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), -1);

	/* op 1 fails in the driver: op 0 stays applied, and the failed map keeps its BO busy */
	struct macnv_vk_bind_op two[2] = {op_map(bo, VA(16), 0x4000, 0, 0),
	                                  op_map(bo, VA(32), 0x4000, 0, 0)};
	g_mvk.fail_map = -MACNV_LX_EIO;
	g_mvk.fail_map_after = 1;
	CHECK_EQ(vm_bind(&a, vm, two, 2, NULL, 0, NULL, 0), -MACNV_LX_EIO);
	CHECK(mvk_find("map_vram", VA(16)) >= 0 && mvk_find("map_vram", VA(32)) >= 0);
	struct macnv_vk_bind_op un16 = op_plain(MACNV_VK_BIND_UNMAP, VA(16), 0x4000);
	CHECK_EQ(vm_bind(&a, vm, &un16, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, bo), EBUSY_);
	struct macnv_vk_bind_op un32 = op_plain(MACNV_VK_BIND_UNMAP, VA(32), 0x4000);
	CHECK_EQ(vm_bind(&a, vm, &un32, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, bo), 0);
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* The range record at its full size: a 4096-op request costs milliseconds, not a scan of every
 * record per op; at the cap a map is refused while an exact unmap or sparse still runs; one
 * unmap over everything releases every record; and records that overlap after a failed map
 * keep both BOs busy until their ranges are unmapped. */
static void test_ranges_at_scale(void)
{
	enum { OPS = 4096, BATCHES = 64 }; /* 2^18 records: the per-VM cap */
	struct cl a;
	struct macnv_vk_bind_op *ops = calloc(OPS, sizeof(*ops));
	const uint64_t base = VA(64), page = 0x1000;
	uint64_t last_ns = 0;

	CHECK(ops != NULL);
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t bo = bo_new(&a, vm, MACNV_VK_BO_VRAM, page);
	for (uint32_t batch = 0; batch < BATCHES; batch++) {
		for (uint32_t i = 0; i < OPS; i++)
			ops[i] = op_map(bo, base + ((uint64_t)batch * OPS + i) * page, page, 0, 0);
		const uint64_t t0 = macnvd_vk_now_ns();
		CHECK_EQ(vm_bind(&a, vm, ops, OPS, NULL, 0, NULL, 0), 0);
		last_ns = elapsed_ns(t0);
	}
	fprintf(stderr, "test_macnvd_vk: 4096 maps at 258048 records took %.2f ms\n",
	        (double)last_ns / 1e6);
	CHECK(last_ns < SEC_NS / 4u);

	/* at the cap */
	const uint64_t past = base + (uint64_t)BATCHES * OPS * page;
	struct macnv_vk_bind_op more = op_map(bo, past, page, 0, 0);
	CHECK_EQ(vm_bind(&a, vm, &more, 1, NULL, 0, NULL, 0), ENOSPC_);
	struct macnv_vk_bind_op un = op_plain(MACNV_VK_BIND_UNMAP, base, page);
	CHECK_EQ(vm_bind(&a, vm, &un, 1, NULL, 0, NULL, 0), 0);
	struct macnv_vk_bind_op sp = op_plain(MACNV_VK_BIND_MAP_SPARSE, base + page, page);
	CHECK_EQ(vm_bind(&a, vm, &sp, 1, NULL, 0, NULL, 0), 0);
	for (uint32_t i = 0; i < OPS; i++)
		ops[i] =
			op_plain(MACNV_VK_BIND_UNMAP, base + (2u + (uint64_t)i * 64u) * page, page);
	const uint64_t t1 = macnvd_vk_now_ns();
	CHECK_EQ(vm_bind(&a, vm, ops, OPS, NULL, 0, NULL, 0), 0);
	last_ns = elapsed_ns(t1);
	fprintf(stderr, "test_macnvd_vk: 4096 unmaps at 262142 records took %.2f ms\n",
	        (double)last_ns / 1e6);
	CHECK(last_ns < SEC_NS / 4u);
	CHECK_EQ(vm_bind(&a, vm, &more, 1, NULL, 0, NULL, 0), 0); /* room again */

	/* one unmap over everything */
	struct macnv_vk_bind_op all =
		op_plain(MACNV_VK_BIND_UNMAP, base, (uint64_t)BATCHES * OPS * page + page);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, bo), EBUSY_);
	CHECK_EQ(vm_bind(&a, vm, &all, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, bo), 0);

	/* overlapping records after a failed map */
	const uint32_t ba = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x10000);
	const uint32_t bb = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x4000);
	struct macnv_vk_bind_op ma = op_map(ba, VA(16), 0x10000, 0, 0);
	CHECK_EQ(vm_bind(&a, vm, &ma, 1, NULL, 0, NULL, 0), 0);
	g_mvk.fail_map = -MACNV_LX_EIO;
	struct macnv_vk_bind_op mb = op_map(bb, VA(16) + 0x4000, 0x4000, 0, 0);
	CHECK_EQ(vm_bind(&a, vm, &mb, 1, NULL, 0, NULL, 0), -MACNV_LX_EIO);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, bb), EBUSY_);
	struct macnv_vk_bind_op mid = op_plain(MACNV_VK_BIND_UNMAP, VA(16) + 0x4000, 0x4000);
	CHECK_EQ(vm_bind(&a, vm, &mid, 1, NULL, 0, NULL, 0), 0); /* splits ba, drops bb */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, bb), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, ba), EBUSY_);
	struct macnv_vk_bind_op tail = op_plain(MACNV_VK_BIND_UNMAP, VA(16) + 0x8000, 0x8000);
	CHECK_EQ(vm_bind(&a, vm, &tail, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, ba), EBUSY_); /* its head is still mapped */
	struct macnv_vk_bind_op head = op_plain(MACNV_VK_BIND_UNMAP, VA(16), 0x4000);
	CHECK_EQ(vm_bind(&a, vm, &head, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, ba), 0);

	free(ops);
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* A hardware channel fault reported via vm_faulted wakes unsatisfied pending waits on that VM
 * with -EIO instead of hanging until deadline, fails new unsatisfied waits immediately, leaves
 * already-satisfied waits succeeding, and does not disturb waits on other VMs. */
static void test_vm_faulted_wakes_waits(void)
{
	struct cl a;

	cl_open(&a);
	const uint32_t vm_a = dev_create(&a, NULL, NULL);
	const uint32_t vm_b = dev_create(&a, NULL, NULL);
	const uint32_t ch_a = chan_new(&a, vm_a, MACNV_VK_ENGINE_3D);
	const uint32_t ch_b = chan_new(&a, vm_b, MACNV_VK_ENGINE_3D);
	struct macnv_vk_push push = {.va = VA(8), .size_bytes = 16};
	struct macnv_vk_sync_op gate = {.sync_id = sync_new(&a, vm_a, 0), .value = 1};
	struct macnv_vk_sync_op done_a = {.sync_id = sync_new(&a, vm_a, 0), .value = 1};
	struct macnv_vk_sync_op ready_a = {.sync_id = sync_new(&a, vm_a, 5), .value = 5};
	struct macnv_vk_sync_op done_b = {.sync_id = sync_new(&a, vm_b, 0), .value = 1};

	/* Single in-flight exec on ch_a (ring not full) plus an infinite wait on each VM. */
	CHECK_EQ(vk_exec(&a, ch_a, &push, 1, &gate, 1, &done_a, 1), 0);
	CHECK_EQ(vk_exec(&a, ch_b, &push, 1, NULL, 0, NULL, 0), 0);
	const uint32_t wa = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &done_a, 1);
	const uint32_t wb = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &done_b, 1);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + SEC_NS);
	CHECK(!readable(&a));

	/* Fault ch_a: the poll timeout never asks the driver, and tick wakes only wa with -EIO. */
	g_mvk.subs[0].ch->faulted = true;
	const int asked = g_mvk.vm_faulted_calls;
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	CHECK_EQ(g_mvk.vm_faulted_calls, asked);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 2 * SEC_NS);
	CHECK_EQ(wait_reply(&a, wa), -MACNV_LX_EIO);
	CHECK(!readable(&a)); /* wb on vm_b is unaffected */

	/* Immediate waits on the faulted VM: unsatisfied returns -EIO, satisfied still returns 0. */
	const uint32_t wa2 = wait_send(&a, 0, 0, &done_a, 1);
	CHECK_EQ(wait_reply(&a, wa2), -MACNV_LX_EIO);
	const uint32_t wa_ok = wait_send(&a, 0, 0, &ready_a, 1);
	CHECK_EQ(wait_reply(&a, wa_ok), 0);

	/* Satisfy wb on vm_b to confirm healthy VMs keep working. */
	sync_signal(&a, done_b.sync_id, 1);
	CHECK_EQ(wait_reply(&a, wb), 0);

	mvk_gpu_retire();
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void mvk_hook_reach_all(struct mvk_vm *vm)
{
	for (uint32_t i = 0; i < MVK_SEM_SLOTS; i++) {
		if (vm->used[i])
			__atomic_store_n(&vm->sem[i], UINT64_MAX, __ATOMIC_RELEASE);
	}
}

/* Queue an exec on chan that waits on a sync nobody signals, and return the mock channel it
 * stays in flight on, to fault it. */
static struct mvk_chan *exec_stuck(struct cl *a, uint32_t chan, uint32_t stuck_sync)
{
	struct macnv_vk_push push = {.va = VA(8), .size_bytes = 16};
	struct macnv_vk_sync_op gate = {.sync_id = stuck_sync, .value = 1};

	CHECK_EQ(vk_exec(a, chan, &push, 1, &gate, 1, NULL, 0), 0);
	CHECK(g_mvk.nsubs > 0);
	return g_mvk.subs[g_mvk.nsubs - 1].ch;
}

/* A VM with one stuck channel and a sync on it. */
struct fvm {
	uint32_t vm;
	struct mvk_chan *ch;
	struct macnv_vk_sync_op done, ready; /* done: never signalled; ready: already reached */
};

static struct fvm fvm_new(struct cl *a)
{
	struct fvm f;

	f.vm = dev_create(a, NULL, NULL);
	f.ch = exec_stuck(a, chan_new(a, f.vm, MACNV_VK_ENGINE_3D), sync_new(a, f.vm, 0));
	f.done = (struct macnv_vk_sync_op){.sync_id = sync_new(a, f.vm, 0), .value = 1};
	f.ready = (struct macnv_vk_sync_op){.sync_id = sync_new(a, f.vm, 1), .value = 1};
	return f;
}

/* A wait for any entry fails only once every unmet entry is on a faulted VM, a wait for all
 * entries ignores entries already reached, and neither fails while a healthy VM can finish. */
static void test_vm_faulted_wait_any_and_all(void)
{
	struct cl a;

	cl_open(&a);
	struct fvm fa = fvm_new(&a), fb = fvm_new(&a), fc = fvm_new(&a);
	struct macnv_vk_sync_op any1[] = {fa.done, fb.done}, any2[] = {fa.done, fc.done};
	struct macnv_vk_sync_op all[] = {fa.ready, fb.done};

	const uint32_t w1 = wait_send(&a, MACNV_VK_WAIT_ANY, MACNV_VK_TIMEOUT_INFINITE, any1, 2);
	const uint32_t w2 = wait_send(&a, MACNV_VK_WAIT_ANY, MACNV_VK_TIMEOUT_INFINITE, any2, 2);
	const uint32_t w3 = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, all, 2);
	uint64_t t = macnvd_vk_now_ns() + SEC_NS;

	macnvd_vk_tick(g_vk, t);
	CHECK(!readable(&a));

	/* fa faults: every wait still has a healthy VM to wait for (w3's fa entry is reached) */
	fa.ch->faulted = true;
	macnvd_vk_tick(g_vk, t += SEC_NS);
	CHECK(!readable(&a));

	/* the healthy side signals: w1 and w3 are satisfied, w2 is not */
	CHECK_EQ(sync_signal(&a, fb.done.sync_id, 1), 0);
	macnvd_vk_tick(g_vk, t += SEC_NS);
	CHECK_EQ(wait_reply(&a, w1), 0);
	CHECK_EQ(wait_reply(&a, w3), 0);
	CHECK(!readable(&a));

	/* fc faults too: nothing can satisfy w2 any more */
	fc.ch->faulted = true;
	macnvd_vk_tick(g_vk, t += SEC_NS);
	CHECK_EQ(wait_reply(&a, w2), -MACNV_LX_EIO);

	/* the same decisions for waits that arrive after the fault */
	struct macnv_vk_sync_op any3[] = {fa.done, fb.ready};
	CHECK_EQ(wait_reply(&a, wait_send(&a, MACNV_VK_WAIT_ANY, 0, any3, 2)), 0);
	struct macnv_vk_sync_op all2[] = {fa.ready, fb.ready};
	CHECK_EQ(wait_reply(&a, wait_send(&a, 0, 0, all2, 2)), 0);
	struct macnv_vk_sync_op any4[] = {fa.done, fc.done};
	CHECK_EQ(wait_reply(&a, wait_send(&a, MACNV_VK_WAIT_ANY, 0, any4, 2)), -MACNV_LX_EIO);

	mvk_gpu_retire();
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* A fault seen while the target is reached by the GPU at the same moment does not fail the wait,
 * whether it is pending or arrives as a new request. */
static void test_vm_faulted_rechecks_satisfied(void)
{
	struct cl a;

	cl_open(&a);
	struct fvm fa = fvm_new(&a), fb = fvm_new(&a);

	const uint32_t w = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &fa.done, 1);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(!readable(&a));
	fa.ch->faulted = true;
	g_mvk.vm_faulted_hook = mvk_hook_reach_all;
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + SEC_NS);
	CHECK(g_mvk.vm_faulted_hook == NULL);
	CHECK_EQ(wait_reply(&a, w), 0);

	fb.ch->faulted = true;
	g_mvk.vm_faulted_hook = mvk_hook_reach_all;
	CHECK_EQ(wait_reply(&a, wait_send(&a, 0, 0, &fb.done, 1)), 0);
	CHECK(g_mvk.vm_faulted_hook == NULL);

	mvk_gpu_retire();
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* The driver is asked about a VM at most once per 10 ms, and never by the poll timeout; a
 * cleared fault is seen again after that. */
static void test_vm_faulted_check_is_throttled(void)
{
	struct cl a;

	cl_open(&a);
	struct fvm fa = fvm_new(&a);

	const uint32_t w = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &fa.done, 1);
	uint64_t t = macnvd_vk_now_ns() + SEC_NS;
	const int base = g_mvk.vm_faulted_calls;

	macnvd_vk_tick(g_vk, t);
	CHECK_EQ(g_mvk.vm_faulted_calls, base + 1);
	for (int i = 1; i < 10; i++) {
		macnvd_vk_tick(g_vk, t + (uint64_t)i * 1000000ull);
		CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	}
	CHECK_EQ(g_mvk.vm_faulted_calls, base + 1);
	macnvd_vk_tick(g_vk, t + 10000000ull);
	CHECK_EQ(g_mvk.vm_faulted_calls, base + 2);
	CHECK(!readable(&a));

	/* a fault between checks waits for the next one */
	fa.ch->faulted = true;
	macnvd_vk_tick(g_vk, t + 15000000ull);
	CHECK(!readable(&a));
	CHECK_EQ(g_mvk.vm_faulted_calls, base + 2);
	macnvd_vk_tick(g_vk, t + 20000000ull);
	CHECK_EQ(wait_reply(&a, w), -MACNV_LX_EIO);

	/* a fault that went away is dropped at the next check */
	fa.ch->faulted = false;
	macnvd_vk_tick(g_vk, t + 30000000ull);
	const uint32_t w2 = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &fa.done, 1);
	macnvd_vk_tick(g_vk, t + 40000000ull);
	CHECK(!readable(&a));
	CHECK_EQ(sync_signal(&a, fa.done.sync_id, 1), 0);
	macnvd_vk_tick(g_vk, t + 50000000ull);
	CHECK_EQ(wait_reply(&a, w2), 0);

	mvk_gpu_retire();
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_bo_export_import(void)
{
	struct cl a, b;
	cl_open(&a);
	cl_open(&b);
	const uint32_t vma = dev_create(&a, NULL, NULL);
	const uint32_t vmb = dev_create(&b, NULL, NULL);
	const uint32_t ba = bo_new(&a, vma, MACNV_VK_BO_VRAM, 65536);
	const uint32_t ga = bo_new(&a, vma, MACNV_VK_BO_GART, 65536);
	CHECK_EQ(g_mvk.live_vram, 1);

	/* GART export is refused; unknown id / nonzero reserved is EINVAL. */
	struct macnv_vk_id_req exq = {.id = ga};
	int efd = -1;
	uint32_t id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &efd, NULL), -MACNV_LX_EOPNOTSUPP);
	CHECK_EQ(efd, -1);
	exq = (struct macnv_vk_id_req){.id = 99999};
	id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &efd, NULL), EINVAL_);
	exq = (struct macnv_vk_id_req){.id = ba, .reserved = 1};
	id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &efd, NULL), EINVAL_);

	/* Export VRAM BO from client A. */
	exq = (struct macnv_vk_id_req){.id = ba};
	id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &efd, NULL), 0);
	CHECK(efd >= 0);

	/* Import twice into client B (MSG_PEEK keeps token reusable). */
	struct macnv_vk_bo_import_req imq = {.vm_id = vmb};
	struct macnv_vk_bo_alloc_resp imr1 = {0}, imr2 = {0};
	id = cl_send_fd(&b, MACNV_OP_VK_BO_IMPORT, MACNV_FLAG_HAS_FDS, &imq, sizeof(imq), efd);
	CHECK_EQ(cl_recv(&b, id, MACNV_OP_VK_BO_IMPORT, &imr1, sizeof(imr1), NULL, NULL), 0);
	CHECK(imr1.bo_id != 0);
	CHECK_EQ(imr1.slab_id, MACNV_VK_NO_SLAB);
	CHECK_EQ(imr1.actual_size, 65536u);

	id = cl_send_fd(&b, MACNV_OP_VK_BO_IMPORT, MACNV_FLAG_HAS_FDS, &imq, sizeof(imq), efd);
	CHECK_EQ(cl_recv(&b, id, MACNV_OP_VK_BO_IMPORT, &imr2, sizeof(imr2), NULL, NULL), 0);
	CHECK(imr2.bo_id != 0 && imr2.bo_id != imr1.bo_id);
	CHECK_EQ(g_mvk.live_vram, 1);

	/* Map in both A and B, then tear down exporter A completely; B keeps VRAM alive. */
	struct macnv_vk_bind_op bind_a = op_map(ba, VA(32), 65536, 0, 0);
	struct macnv_vk_bind_op bind_b = op_map(imr1.bo_id, VA(48), 65536, 0, 0);
	CHECK_EQ(vm_bind(&a, vma, &bind_a, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(vm_bind(&b, vmb, &bind_b, 1, NULL, 0, NULL, 0), 0);
	cl_close(&a);
	CHECK_EQ(g_mvk.live_vram, 1);

	/* Re-export from imported BO in B. */
	int efd2 = -1;
	exq = (struct macnv_vk_id_req){.id = imr1.bo_id};
	id = cl_send(&b, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&b, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &efd2, NULL), 0);
	CHECK(efd2 >= 0);

	/* Close efd -> export watch kqueue fires EV_EOF and reaps the export entry. */
	close(efd);
	struct pollfd kqp = {.fd = macnvd_vk_export_watch_fd(g_vk), .events = POLLIN};
	CHECK(kqp.fd >= 0);
	CHECK_EQ(poll(&kqp, 1, 1000), 1);
	macnvd_vk_reap_exports(g_vk);

	/* Invalid / bogus fd imports fail cleanly without killing B. */
	id = cl_send_fd(&b, MACNV_OP_VK_BO_IMPORT, 0, &imq, sizeof(imq), -1);
	CHECK_EQ(cl_recv(&b, id, MACNV_OP_VK_BO_IMPORT, NULL, 0, NULL, NULL), EINVAL_);
	int bogus[2];
	CHECK_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, bogus), 0);
	CHECK(send(bogus[0], "NOTATOKEN", 9, 0) == 9);
	id = cl_send_fd(&b, MACNV_OP_VK_BO_IMPORT, MACNV_FLAG_HAS_FDS, &imq, sizeof(imq), bogus[1]);
	CHECK_EQ(cl_recv(&b, id, MACNV_OP_VK_BO_IMPORT, NULL, 0, NULL, NULL), EINVAL_);
	/* Unexpected fd on non-import op is rejected cleanly. */
	id = cl_send_fd(&b, MACNV_OP_VK_TIMESTAMP, MACNV_FLAG_HAS_FDS, NULL, 0, bogus[1]);
	CHECK_EQ(cl_recv(&b, id, MACNV_OP_VK_TIMESTAMP, NULL, 0, NULL, NULL), EINVAL_);
	close(bogus[0]);
	close(bogus[1]);

	/* Close B while efd2 is still open: efd2 keeps VRAM alive until closed and reaped. */
	cl_close(&b);
	CHECK_EQ(g_mvk.live_vram, 1);
	close(efd2);
	CHECK_EQ(poll(&kqp, 1, 1000), 1);
	macnvd_vk_reap_exports(g_vk);
	CHECK_EQ(g_mvk.live_vram, 0);

	/* Export reply send failure rolls back export and drops refcount cleanly. */
	struct cl c;
	cl_open(&c);
	const uint32_t vmc = dev_create(&c, NULL, NULL);
	const uint32_t bc = bo_new(&c, vmc, MACNV_VK_BO_VRAM, 65536);
	shutdown(c.sv[0], SHUT_RDWR);
	exq = (struct macnv_vk_id_req){.id = bc};
	(void)cl_send(&c, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	cl_close(&c);
	macnvd_vk_reap_exports(g_vk);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_export_limits(void)
{
	struct rlimit orig_rl;
	CHECK_EQ(getrlimit(RLIMIT_NOFILE, &orig_rl), 0);

	/* Find highest open fd so a temporary soft limit stays above existing descriptors. */
	int max_open = -1;
	for (int fd = 0; fd < 256; fd++) {
		if (fcntl(fd, F_GETFD) >= 0)
			max_open = fd;
	}
	rlim_t target_lim = (rlim_t)(max_open + 36);
	if (target_lim < 144)
		target_lim = 144;
	if (orig_rl.rlim_max != RLIM_INFINITY && target_lim > orig_rl.rlim_max)
		return;

	struct rlimit low_rl = orig_rl;
	low_rl.rlim_cur = target_lim;
	CHECK_EQ(setrlimit(RLIMIT_NOFILE, &low_rl), 0);

	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t bo = bo_new(&a, vm, MACNV_VK_BO_VRAM, 65536);

	/* Dynamic cap = target_lim - 128. */
	const uint32_t cap = (uint32_t)(target_lim - 128u);
	int *efds = calloc(cap, sizeof(*efds));
	CHECK(efds != NULL);
	for (uint32_t i = 0; i < cap; i++)
		efds[i] = -1;

	struct macnv_vk_id_req exq = {.id = bo};
	for (uint32_t i = 0; i < cap; i++) {
		uint32_t id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
		CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &efds[i], NULL), 0);
		CHECK(efds[i] >= 0);
	}

	/* Cap reached with all exports still held -> -MACNV_LX_ENOSPC. */
	int extra_fd = -1;
	uint32_t id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &extra_fd, NULL),
	         -MACNV_LX_ENOSPC);
	CHECK_EQ(extra_fd, -1);

	/* Closing one exported fd lets the next export reap automatically and succeed. */
	close(efds[0]);
	efds[0] = -1;
	id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &efds[0], NULL), 0);
	CHECK(efds[0] >= 0);

	for (uint32_t i = 0; i < cap; i++) {
		close(efds[i]);
		efds[i] = -1;
	}
	free(efds);
	macnvd_vk_reap_exports(g_vk);

	/* Exhaust remaining fd headroom and verify EMFILE triggers reap + retry. */
	int e0 = -1, e1 = -1;
	id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &e0, NULL), 0);
	id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &e1, NULL), 0);
	/* Close peer fds without reaping so guard_fds remain open until EMFILE reap. */
	close(e0);
	close(e1);

	int *fill = calloc((size_t)target_lim + 16u, sizeof(*fill));
	CHECK(fill != NULL);
	uint32_t nfill = 0;
	while (nfill < (uint32_t)target_lim + 16u) {
		int fd = open("/dev/null", O_RDONLY);
		if (fd < 0)
			break;
		fill[nfill++] = fd;
	}
	CHECK(errno == EMFILE);

	int retry_fd = -1;
	id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &retry_fd, NULL), 0);
	CHECK(retry_fd >= 0);

	/* With no stale exports left to reap, EMFILE returns -MACNV_LX_EMFILE cleanly. */
	int fd_hold = open("/dev/null", O_RDONLY);
	int emfile_fd = -1;
	id = cl_send(&a, MACNV_OP_VK_BO_EXPORT, 0, &exq, sizeof(exq));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_EXPORT, NULL, 0, &emfile_fd, NULL),
	         -MACNV_LX_EMFILE);
	CHECK_EQ(emfile_fd, -1);
	if (fd_hold >= 0)
		close(fd_hold);

	for (uint32_t i = 0; i < nfill; i++)
		close(fill[i]);
	free(fill);
	close(retry_fd);
	cl_close(&a);
	macnvd_vk_reap_exports(g_vk);
	CHECK_EQ(setrlimit(RLIMIT_NOFILE, &orig_rl), 0);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_gart_uncached_flag(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);

	/* Invalid combinations involving MACNV_VK_BO_GART_UNCACHED are rejected. */
	struct macnv_vk_bo_alloc_req bad = {.vm_id = vm, .size = 4096};
	bad.flags = MACNV_VK_BO_VRAM | MACNV_VK_BO_GART_UNCACHED;
	uint32_t id = cl_send(&a, MACNV_OP_VK_BO_ALLOC, 0, &bad, sizeof(bad));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_ALLOC, NULL, 0, NULL, NULL), EINVAL_);

	bad.flags = MACNV_VK_BO_GART_UNCACHED;
	id = cl_send(&a, MACNV_OP_VK_BO_ALLOC, 0, &bad, sizeof(bad));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_ALLOC, NULL, 0, NULL, NULL), EINVAL_);

	bad.flags = MACNV_VK_BO_GART | (1u << 4);
	id = cl_send(&a, MACNV_OP_VK_BO_ALLOC, 0, &bad, sizeof(bad));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_ALLOC, NULL, 0, NULL, NULL), EINVAL_);

	bad.flags = MACNV_VK_BO_GART | MACNV_VK_BO_GART_UNCACHED | MACNV_VK_BO_GART_MIRRORED;
	id = cl_send(&a, MACNV_OP_VK_BO_ALLOC, 0, &bad, sizeof(bad));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_ALLOC, NULL, 0, NULL, NULL), EINVAL_);

	bad.flags = MACNV_VK_BO_VRAM | MACNV_VK_BO_GART_MIRRORED;
	id = cl_send(&a, MACNV_OP_VK_BO_ALLOC, 0, &bad, sizeof(bad));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_ALLOC, NULL, 0, NULL, NULL), EINVAL_);

	bad.flags = MACNV_VK_BO_GART | MACNV_VK_BO_GART_UNCACHED;
	bad.size = MACNV_SLAB_MAX_ALLOC_BYTES + 4096ull;
	id = cl_send(&a, MACNV_OP_VK_BO_ALLOC, 0, &bad, sizeof(bad));
	CHECK_EQ(cl_recv(&a, id, MACNV_OP_VK_BO_ALLOC, NULL, 0, NULL, NULL), -MACNV_LX_ENOMEM);

	/* Cached vs uncached GART BOs propagate bo->uncached to ops->map_gart. */
	const uint32_t b_cached = bo_new(&a, vm, MACNV_VK_BO_GART, 4096);
	const uint32_t b_uncached =
		bo_new(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_UNCACHED, 4096);

	struct macnv_vk_bind_op op_c = {
		.op = MACNV_VK_BIND_MAP, .bo_id = b_cached, .va = VA(16), .range = 4096};
	struct macnv_vk_bind_op op_u = {
		.op = MACNV_VK_BIND_MAP, .bo_id = b_uncached, .va = VA(32), .range = 4096};

	const int uncached_before = g_mvk.map_gart_uncached_count;
	CHECK_EQ(vm_bind(&a, vm, &op_c, 1, NULL, 0, NULL, 0), 0);
	CHECK(!g_mvk.last_gart_uncached);
	CHECK_EQ(g_mvk.map_gart_uncached_count, uncached_before);

	CHECK_EQ(vm_bind(&a, vm, &op_u, 1, NULL, 0, NULL, 0), 0);
	CHECK(g_mvk.last_gart_uncached);
	CHECK_EQ(g_mvk.map_gart_uncached_count, uncached_before + 1);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_gart_mirrored_and_neon_diff(void)
{
	struct cl a;
	cl_open(&a);

	/* VK_INFO advertises MACNV_VK_CAP_MIRROR_SYNC when submit_mirrors is present. */
	struct macnv_vk_info_resp info = {0};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_INFO, NULL, 0, &info, sizeof(info)), 0);
	CHECK((info.caps & MACNV_VK_CAP_MIRROR_SYNC) != 0);

	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch1 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t ch2 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	/* Allocate a 64 KiB mirrored Upload GART BO: allocates 1 GART + 1 twin VRAM BO. */
	struct macnv_vk_bo_alloc_resp br = {0};
	int fd = -1;
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br, &fd),
	         0);
	CHECK_EQ(g_mvk.live_gart, 1);
	CHECK_EQ(g_mvk.live_vram, 1);
	uint8_t *host = g_mvk.slabs[br.slab_id].base + br.slab_offset;
	if (fd >= 0)
		close(fd);

	/* Normal BO cannot map inside [128, 160) GiB or [192, 224) GiB. */
	const uint32_t plain = bo_new(&a, vm, MACNV_VK_BO_VRAM, 4096);
	struct macnv_vk_bind_op bad_op = op_map(plain, MACNV_VK_MIRROR_VA_START, 4096, 0, 0);
	CHECK_EQ(vm_bind(&a, vm, &bad_op, 1, NULL, 0, NULL, 0), EINVAL_);
	bad_op = op_map(plain, MACNV_VK_MIRROR_VA_START + MACNV_VK_MIRROR_VA_OFFSET, 4096, 0, 0);
	CHECK_EQ(vm_bind(&a, vm, &bad_op, 1, NULL, 0, NULL, 0), EINVAL_);
	bad_op = op_plain(MACNV_VK_BIND_MAP_SPARSE, MACNV_VK_MIRROR_VA_START, 4096);
	CHECK_EQ(vm_bind(&a, vm, &bad_op, 1, NULL, 0, NULL, 0), EINVAL_);

	/* Mirrored BO must map inside [128, 160) GiB with PITCH kind. */
	bad_op = op_map(br.bo_id, VA(32), 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &bad_op, 1, NULL, 0, NULL, 0), EINVAL_);
	bad_op = op_map(br.bo_id, MACNV_VK_MIRROR_VA_START, 65536, 0, MACNV_VK_PTE_KIND_GENERIC);
	CHECK_EQ(vm_bind(&a, vm, &bad_op, 1, NULL, 0, NULL, 0), EINVAL_);

	/* Valid twin map: maps GART at va and twin VRAM at va + 64 GiB. */
	const uint64_t mva = MACNV_VK_MIRROR_VA_START + (2ull << 20);
	g_mvk.nlog = 0;
	struct macnv_vk_bind_op mop = op_map(br.bo_id, mva, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);
	CHECK(mvk_find("map_gart", mva) >= 0);
	CHECK(mvk_find("map_vram", mva + MACNV_VK_MIRROR_VA_OFFSET) >= 0);

	/* Clean submit with MIRROR_SYNC emits 0 mirror copies. */
	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	const uint32_t msub0 = g_mvk.total_mirror_submits;
	CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.total_mirror_submits, msub0);
	mvk_gpu_retire();

	/* Dirty pages 1..2 (contiguous 8 KiB) and page 10 (4 KiB): coalesced into 2 runs. */
	host[4096 + 17] = 0x42;
	host[8192 + 4095] = 0x99;
	host[10 * 4096 + 0] = 0x77;
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.total_mirror_submits, msub0 + 1u);
	CHECK_EQ(g_mvk.last_nmirrors, 2u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva + 4096);
	CHECK_EQ(g_mvk.last_mirrors[0].dst_va, mva + 4096 + MACNV_VK_MIRROR_VA_OFFSET);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 8192u);
	CHECK_EQ(g_mvk.last_mirrors[1].src_va, mva + 10 * 4096);
	CHECK_EQ(g_mvk.last_mirrors[1].size_bytes, 4096u);

	/* Cross-channel safety: ch1 is still busy with mirror copies; ch2 submits with MIRROR_SYNC
	 * without new writes -> does NOT deadlock and receives force_all mirror copy of full 64 KiB. */
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch2, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 65536u);
	mvk_gpu_retire();

	/* Second clean submit on ch1 emits 0 mirror copies. */
	const uint32_t msub1 = g_mvk.total_mirror_submits;
	CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.total_mirror_submits, msub1);
	mvk_gpu_retire();

	/* Transactional -EAGAIN: fill ring (cap=1), dirty page 5, queue submit, retire -> page 5
	 * MUST still be synced when the queued exec runs! */
	g_mvk.ring_cap = 1;
	struct macnv_vk_push p_plain = {.va = VA(16), .size_bytes = 64, .flags = 0};
	CHECK_EQ(vk_exec(&a, ch1, &p_plain, 1, NULL, 0, NULL, 0), 0);
	host[5 * 4096 + 123] = 0xab;
	uint32_t qreq = exec_send(&a, 0, ch1, &p_sync, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a)); /* queued via -EAGAIN */
	g_mvk.last_nmirrors = 0;
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, qreq, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva + 5 * 4096);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 4096u);
	g_mvk.ring_cap = 0;
	mvk_gpu_retire();

	/* MIRROR_DRAIN: defers while ch1 is busy, then force-copies full 64 KiB even with no diff
	 * against shadow (closing the GPU-write -> CPU-write-old-value ABA gap). */
	CHECK_EQ(vk_exec(&a, ch1, &p_plain, 1, NULL, 0, NULL, 0), 0);
	struct macnv_vk_push p_drain = {
		.va = VA(16),
		.size_bytes = 64,
		.flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN,
	};
	qreq = exec_send(&a, 0, ch1, &p_drain, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a)); /* deferred until ch1 idles */
	g_mvk.last_nmirrors = 0;
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, qreq, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 65536u);
	mvk_gpu_retire();

	/* Selective MACNV_VK_PUSH_MIRROR_RANGE scanning: dirty page 0 and page 12, scan only
	 * [mva, mva + 8192) -> only page 0 synced and page 12 stays dirty until later range. */
	host[0] ^= 0x55u;
	host[12 * 4096 + 7] ^= 0xaau;
	struct macnv_vk_push p_range0[2] = {
		{.va = mva, .size_bytes = 8192, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch1, p_range0, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 4096u);
	mvk_gpu_retire();

	struct macnv_vk_push p_range1[2] = {
		{.va = mva + 8 * 4096, .size_bytes = 32768, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch1, p_range1, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva + 12 * 4096);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 4096u);
	mvk_gpu_retire();

	/* Unmap mirrored range unmaps BOTH primary GART and twin VRAM. */
	g_mvk.nlog = 0;
	struct macnv_vk_bind_op uop = op_plain(MACNV_VK_BIND_UNMAP, mva, 65536);
	CHECK_EQ(vm_bind(&a, vm, &uop, 1, NULL, 0, NULL, 0), 0);
	CHECK(mvk_find("unmap", mva) >= 0);
	CHECK(mvk_find("unmap", mva + MACNV_VK_MIRROR_VA_OFFSET) >= 0);

	/* >1,024 disjoint 4 KiB dirty runs (1,500 runs) AND >4,096 overflow collapse (4,200 runs). */
	const uint64_t big_sz = 36ull << 20; /* 9216 pages */
	struct macnv_vk_bo_alloc_resp big = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, big_sz, &big, NULL),
	         0);
	uint8_t *bhost = g_mvk.slabs[big.slab_id].base + big.slab_offset;
	const uint64_t bva = MACNV_VK_MIRROR_VA_START + (64ull << 20);
	struct macnv_vk_bind_op bmop = op_map(big.bo_id, bva, big_sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &bmop, 1, NULL, 0, NULL, 0), 0);

	for (uint32_t i = 0; i < 1500u; i++)
		bhost[(size_t)(i * 2u) * 4096u] = (uint8_t)(i & 0xffu) | 1u;
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1500u);
	mvk_gpu_retire();

	/* Now dirty 4,200 disjoint odd pages -> exceeds VK_MIRROR_MAX_RUNS (4096) -> collapses
	 * cleanly to whole-mapping copies (36 MiB = 16 + 16 + 4 MiB = 3 copies) with zero drops. */
	for (uint32_t i = 0; i < 4200u; i++)
		bhost[(size_t)(i * 2u + 1u) * 4096u] = 0x55;
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 3u);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 16u << 20);
	CHECK_EQ(g_mvk.last_mirrors[1].size_bytes, 16u << 20);
	CHECK_EQ(g_mvk.last_mirrors[2].size_bytes, 4u << 20);
	mvk_gpu_retire();

	/* MIRROR_SYNC on a channel created without MACNV_VK_ENGINE_COPY returns -EINVAL. */
	const uint32_t ch_nocopy = chan_new(&a, vm, MACNV_VK_ENGINE_3D);
	CHECK_EQ(vk_exec(&a, ch_nocopy, &p_sync, 1, NULL, 0, NULL, 0), EINVAL_);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_mirror_overmap_rollback_and_fault_drain(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	/* 1. Overmap rollback: bo1 mapped at mva, then overmap with bo2 fails in map_vram after
	 * map_gart succeeds -> ranges/mirrors are cleaned and both BOs free with zero leaks. */
	struct macnv_vk_bo_alloc_resp br1 = {0}, br2 = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br1, NULL),
	         0);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br2, NULL),
	         0);
	const uint64_t mva = MACNV_VK_MIRROR_VA_START + (4ull << 20);
	struct macnv_vk_bind_op mop1 = op_map(br1.bo_id, mva, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop1, 1, NULL, 0, NULL, 0), 0);

	g_mvk.nlog = 0;
	g_mvk.fail_map_after = 1; /* allow map_gart, fail map_vram */
	g_mvk.fail_map = -MACNV_LX_EIO;
	struct macnv_vk_bind_op mop2 = op_map(br2.bo_id, mva, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop2, 1, NULL, 0, NULL, 0), -MACNV_LX_EIO);
	CHECK(mvk_find("unmap", mva) >= 0);
	/* Neither BO remains recorded in v->ranges or v->mirrors. */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br1.bo_id), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br2.bo_id), 0);
	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	const uint32_t msub0 = g_mvk.total_mirror_submits;
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.total_mirror_submits, msub0);
	mvk_gpu_retire();

	/* 2. Faulted VM under MIRROR_DRAIN fails immediately with -EIO instead of spinning EAGAIN. */
	const uint32_t gate = sync_new(&a, vm, 0);
	struct mvk_chan *mch = exec_stuck(&a, ch, gate);
	struct macnv_vk_bo_alloc_resp br3 = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br3, NULL),
	         0);
	struct macnv_vk_bind_op mop3 = op_map(br3.bo_id, mva, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop3, 1, NULL, 0, NULL, 0), 0);
	struct macnv_vk_push p_drain = {
		.va = VA(16),
		.size_bytes = 64,
		.flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN,
	};
	const uint32_t drain_req = exec_send(&a, 0, ch, &p_drain, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a)); /* queued while ch is busy */
	mch->faulted = true;
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 1000000000ull);
	CHECK_EQ(cl_recv(&a, drain_req, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), -MACNV_LX_EIO);
	mch->faulted = false;
	CHECK_EQ(sync_signal(&a, gate, 1), 0);
	mvk_gpu_retire();

	/* 3. Contiguous mirrors_add coalescing + >4096 whole-mapping runs chunk cleanly. */
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br3.bo_id), -MACNV_LX_EBUSY);
	struct macnv_vk_bind_op uop3 = op_plain(MACNV_VK_BIND_UNMAP, mva, 65536);
	CHECK_EQ(vm_bind(&a, vm, &uop3, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br3.bo_id), 0);

	/* Map 64 contiguous 4 KiB slices of a 256 KiB mirrored BO -> coalesces into 1 run. */
	struct macnv_vk_bo_alloc_resp coal = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 256 * 1024, &coal,
	                  NULL),
	         0);
	struct macnv_vk_bind_op cops[64];
	for (uint32_t i = 0; i < 64u; i++)
		cops[i] = op_map(coal.bo_id, mva + (uint64_t)i * 4096u, 4096u, (uint64_t)i * 4096u,
		                 MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, cops, 64, NULL, 0, NULL, 0), 0);
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, &p_drain, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 256u * 1024u);
	mvk_gpu_retire();
	struct macnv_vk_bind_op ucoal = op_plain(MACNV_VK_BIND_UNMAP, mva, 256 * 1024);
	CHECK_EQ(vm_bind(&a, vm, &ucoal, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, coal.bo_id), 0);

	/* Map 4,200 non-adjacent 4 KiB slices (stride 8 KiB) -> MIRROR_DRAIN submits in 2 chunks
	 * (4096 + 104) with zero dropped slices and zero ENOSPC. */
	const uint32_t nfrag = 4200u;
	struct macnv_vk_bo_alloc_resp frag = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED,
	                  (uint64_t)nfrag * 8192u, &frag, NULL),
	         0);
	struct macnv_vk_bind_op fops[256];
	for (uint32_t base_i = 0; base_i < nfrag; base_i += 256u) {
		const uint32_t batch = nfrag - base_i > 256u ? 256u : nfrag - base_i;
		for (uint32_t j = 0; j < batch; j++) {
			const uint64_t off = (uint64_t)(base_i + j) * 8192u;
			fops[j] =
				op_map(frag.bo_id, mva + off, 4096u, off, MACNV_VK_PTE_KIND_PITCH);
		}
		CHECK_EQ(vm_bind(&a, vm, fops, batch, NULL, 0, NULL, 0), 0);
	}
	const uint32_t sub_before = g_mvk.total_mirror_submits;
	const uint64_t copies_before = g_mvk.total_mirror_copies;
	const uint64_t bytes_before = g_mvk.total_mirror_bytes;
	CHECK_EQ(vk_exec(&a, ch, &p_drain, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.total_mirror_submits, sub_before + 2u);
	CHECK_EQ(g_mvk.total_mirror_copies, copies_before + nfrag);
	CHECK_EQ(g_mvk.total_mirror_bytes, bytes_before + (uint64_t)nfrag * 4096u);
	mvk_gpu_retire();

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_mirror_multibatch_eagain_no_livelock(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t wait_sync = sync_new(&a, vm, 1);
	const uint32_t sig_sync = sync_new(&a, vm, 0);

	/* Map 6,500 non-adjacent 4 KiB slices (BO offset stride 4 KiB, VA stride 8 KiB) so
	 * mirrors_add cannot coalesce them -> 6,500 runs (> 5,955 tinynv mirror DMA capacity). */
	const uint32_t nfrag = 6500u;
	struct macnv_vk_bo_alloc_resp frag = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED,
	                  (uint64_t)nfrag * 4096u, &frag, NULL),
	         0);
	const uint64_t mva = MACNV_VK_MIRROR_VA_START + (8ull << 20);
	struct macnv_vk_bind_op fops[256];
	for (uint32_t base_i = 0; base_i < nfrag; base_i += 256u) {
		const uint32_t batch = nfrag - base_i > 256u ? 256u : nfrag - base_i;
		for (uint32_t j = 0; j < batch; j++) {
			const uint32_t idx = base_i + j;
			fops[j] = op_map(frag.bo_id, mva + (uint64_t)idx * 8192u, 4096u,
			                 (uint64_t)idx * 4096u, MACNV_VK_PTE_KIND_PITCH);
		}
		CHECK_EQ(vm_bind(&a, vm, fops, batch, NULL, 0, NULL, 0), 0);
	}

	/* Cap the channel ring to 1 in-flight submission so chunk 1 hits -EAGAIN after chunk 0. */
	g_mvk.ring_cap = 1;
	struct macnv_vk_push p_drain = {
		.va = VA(16),
		.size_bytes = 64,
		.flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN,
	};
	struct macnv_vk_sync_op w = {.sync_id = wait_sync, .value = 1};
	struct macnv_vk_sync_op s = {.sync_id = sig_sync, .value = 1};
	const uint32_t sub_before = g_mvk.total_mirror_submits;
	const uint64_t copies_before = g_mvk.total_mirror_copies;
	const uint64_t bytes_before = g_mvk.total_mirror_bytes;

	const uint32_t req = exec_send(&a, 0, ch, &p_drain, 1, &w, 1, &s, 1);
	/* Chunk 0 (4,096 runs) landed with waits only; chunk 1 deferred on -EAGAIN. */
	CHECK(!readable(&a));
	CHECK_EQ(g_mvk.total_mirror_submits, sub_before + 1u);
	CHECK_EQ(g_mvk.last_nmirrors, 4096u);
	CHECK_EQ(g_mvk.last_nwaits, 1u);
	CHECK_EQ(g_mvk.last_npushes, 0u);
	CHECK_EQ(g_mvk.last_nsignals, 0u);

	/* Ticking before chunk 0 retires must NOT re-submit chunk 0 or livelock. */
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(!readable(&a));
	CHECK_EQ(g_mvk.total_mirror_submits, sub_before + 1u);

	/* Retiring chunk 0 lets chunk 1 (2,404 runs) complete with pushes + signals only. */
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.total_mirror_submits, sub_before + 2u);
	CHECK_EQ(g_mvk.total_mirror_copies, copies_before + nfrag);
	CHECK_EQ(g_mvk.total_mirror_bytes, bytes_before + (uint64_t)nfrag * 4096u);
	CHECK_EQ(g_mvk.last_nmirrors, nfrag - 4096u);
	CHECK_EQ(g_mvk.last_nwaits, 0u);
	CHECK_EQ(g_mvk.last_npushes, 1u);
	CHECK_EQ(g_mvk.last_nsignals, 1u);
	mvk_gpu_retire();
	CHECK_EQ(sync_query(&a, sig_sync), 1u);

	/* Follow-up clean MIRROR_SYNC sees committed hashes and emits 0 copies. */
	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	const uint32_t sub_clean = g_mvk.total_mirror_submits;
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.total_mirror_submits, sub_clean);
	mvk_gpu_retire();

	/* Fault mid-multi-batch aborts cleanly with -EIO and frees stashed mb_* state. */
	const uint32_t fault_req = exec_send(&a, 0, ch, &p_drain, 1, &w, 1, &s, 1);
	CHECK(!readable(&a));
	CHECK(g_mvk.nsubs > 0);
	struct mvk_chan *mch = g_mvk.subs[g_mvk.nsubs - 1].ch;
	mch->faulted = true;
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 1000000000ull);
	CHECK_EQ(cl_recv(&a, fault_req, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), -MACNV_LX_EIO);
	mch->faulted = false;
	g_mvk.ring_cap = 0;
	mvk_gpu_retire();

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Regression test for Fix 1: the exact colliding page pair that cancelled in the old 1-round
 * unkeyed AES reduction (bytes 0..15 = 0, 16..31 = 0x01, identical subsequent updates in lanes 0
 * and 1) MUST produce distinct hashes and trigger a mirror copy. */
static void test_hash_page_4k_collision_regression(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	struct macnv_vk_bo_alloc_resp br = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br, NULL),
	         0);
	uint8_t *host = g_mvk.slabs[br.slab_id].base + br.slab_offset;
	const uint64_t mva = MACNV_VK_MIRROR_VA_START + (8ull << 20);
	struct macnv_vk_bind_op mop = op_map(br.bo_id, mva, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	/* Page A: lane 0 (0..15) = 0x00, lane 1 (16..31) = 0x01, lanes 0 & 1 at 64..95 = 0x00. */
	memset(host, 0, 4096);
	memset(host + 16, 0x01, 16);
	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	mvk_gpu_retire();

	/* Page B: identical change (0x42) in both lane 0 (64..79) and lane 1 (80..95). */
	memset(host + 64, 0x42, 32);
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 4096u);
	mvk_gpu_retire();

	/* Second identical-lane mutation (0xa5) also produces a distinct fingerprint. */
	memset(host + 64, 0xa5, 32);
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	mvk_gpu_retire();

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Fix 6: (a) MIRROR_DRAIN must wait until ALL channels on the same VM are idle before
 * scanning/resyncing; (b) unmap/free of a mirror BO defers while mirror DMA is in flight or
 * queued in ch->mb_runs; (c) parallel collect_whole_mirrors handles >= 1024 pages cleanly. */
static void test_mirror_multichannel_drain_and_bo_lifetime(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch1 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t ch2 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	struct macnv_vk_bo_alloc_resp br = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br, NULL),
	         0);
	uint8_t *host = g_mvk.slabs[br.slab_id].base + br.slab_offset;
	const uint64_t mva = MACNV_VK_MIRROR_VA_START + (12ull << 20);
	struct macnv_vk_bind_op mop = op_map(br.bo_id, mva, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	/* (a) ch1 is busy (stuck on gate), ch2 is idle. MIRROR_DRAIN on ch2 MUST defer until
	 * sibling ch1 on the same VM goes idle! */
	const uint32_t gate = sync_new(&a, vm, 0);
	(void)exec_stuck(&a, ch1, gate);
	struct macnv_vk_push p_drain = {
		.va = VA(16),
		.size_bytes = 64,
		.flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN,
	};
	const uint32_t drain_req = exec_send(&a, 0, ch2, &p_drain, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a)); /* ch2 itself is idle, but sibling ch1 on vm is busy */
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(!readable(&a));

	CHECK_EQ(sync_signal(&a, gate, 1), 0);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, drain_req, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 65536u);
	mvk_gpu_retire();

	/* (b1) Unmap/free while single-batch mirror DMA is in flight: BO_FREE refuses -EBUSY,
	 * VM_BIND(UNMAP) defers until mirror DMA retires, then unmaps and BO_FREE succeeds. */
	host[0] = 0x77;
	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	const uint32_t sync_gate = sync_new(&a, vm, 0);
	struct macnv_vk_sync_op gw = {.sync_id = sync_gate, .value = 1};
	CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, &gw, 1, NULL, 0), 0);

	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br.bo_id), EBUSY_);
	g_mvk.nlog = 0;
	struct macnv_vk_bind_op uop = op_plain(MACNV_VK_BIND_UNMAP, mva, 65536);
	const uint32_t unmap_req = bind_send(&a, vm, &uop, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a)); /* deferred while ch1's mirror DMA is in flight */
	CHECK_EQ(mvk_find("unmap", mva), -1);

	CHECK_EQ(sync_signal(&a, sync_gate, 1), 0);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, unmap_req, MACNV_OP_VK_VM_BIND, NULL, 0, NULL, NULL), 0);
	CHECK(mvk_find("unmap", mva) >= 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br.bo_id), 0);

	/* (b2) Unmap/free while multi-batch mirror DMA (>4,096 runs) is queued in ch->mb_runs
	 * across -EAGAIN, plus parallel collect_whole_mirrors (>= 1024 pages). */
	const uint32_t nfrag = 4500u; /* > VK_MIRROR_MAX_RUNS (4096) and >= 1024 pages */
	struct macnv_vk_bo_alloc_resp frag = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED,
	                  (uint64_t)nfrag * 4096u, &frag, NULL),
	         0);
	const uint64_t fva = MACNV_VK_MIRROR_VA_START + (64ull << 20);
	struct macnv_vk_bind_op fops[256];
	for (uint32_t base_i = 0; base_i < nfrag; base_i += 256u) {
		const uint32_t batch = nfrag - base_i > 256u ? 256u : nfrag - base_i;
		for (uint32_t j = 0; j < batch; j++) {
			const uint32_t idx = base_i + j;
			fops[j] = op_map(frag.bo_id, fva + (uint64_t)idx * 8192u, 4096u,
			                 (uint64_t)idx * 4096u, MACNV_VK_PTE_KIND_PITCH);
		}
		CHECK_EQ(vm_bind(&a, vm, fops, batch, NULL, 0, NULL, 0), 0);
	}

	g_mvk.ring_cap = 1;
	const uint32_t mb_req = exec_send(&a, 0, ch1, &p_drain, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a)); /* batch 0 in flight, batch 1 queued in ch1->mb_runs */

	struct macnv_vk_bind_op fuop = op_plain(MACNV_VK_BIND_UNMAP, fva, (uint64_t)nfrag * 8192u);
	const uint32_t funmap_req = bind_send(&a, vm, &fuop, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, frag.bo_id), EBUSY_);

	/* Retire batch 0 -> batch 1 submits, still pinned until batch 1 retires. */
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, mb_req, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	CHECK(!readable(&a)); /* batch 1 is still in flight on GPU */

	/* Retire batch 1 -> unpins mirror BO -> deferred UNMAP completes -> BO_FREE succeeds. */
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, funmap_req, MACNV_OP_VK_VM_BIND, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, frag.bo_id), 0);
	g_mvk.ring_cap = 0;

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Fix 7b: mirrored GART twin allocation enforces max(512 MiB, vram_total / 8) headroom. */
static void test_mirror_vram_headroom_floor(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	struct macnv_vk_bo_alloc_resp br = {0};

	/* Case 1: 16 GiB VRAM -> headroom = 2 GiB (16/8). Free = 2 GiB + 4 KiB -> 64 KiB twin
	 * leaves < 2 GiB headroom, so mirrored BO_ALLOC returns -ENOMEM with zero leaks. */
	g_mvk.vram_total_override = 16ull << 30;
	g_mvk.vram_free_override = (2ull << 30) + 4096ull;
	g_mvk.has_vram_free_override = true;
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br, NULL),
	         -MACNV_LX_ENOMEM);
	CHECK_EQ(g_mvk.live_gart, 0);
	CHECK_EQ(g_mvk.live_vram, 0);

	/* Just enough free VRAM (2 GiB + 64 KiB) succeeds. */
	g_mvk.vram_free_override = (2ull << 30) + 65536ull;
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br, NULL),
	         0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br.bo_id), 0);

	/* Case 2: 2 GiB VRAM -> 2 GiB / 8 = 256 MiB < 512 MiB, so 512 MiB floor applies. */
	g_mvk.vram_total_override = 2ull << 30;
	g_mvk.vram_free_override = (512ull << 20) + 4096ull;
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br, NULL),
	         -MACNV_LX_ENOMEM);
	CHECK_EQ(g_mvk.live_gart, 0);
	CHECK_EQ(g_mvk.live_vram, 0);

	g_mvk.vram_total_override = 0;
	g_mvk.vram_free_override = 0;
	g_mvk.has_vram_free_override = false;

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* High 2a: A faulted channel holding mirror BO pins must not hang VK_VM_BIND(UNMAP)
 * indefinitely (both already-queued unmaps and newly-arriving unmaps fail with -EIO). */
static void test_mirror_faulted_vm_bind_does_not_hang(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_3D | MACNV_VK_ENGINE_COPY);
	const uint32_t gate = sync_new(&a, vm, 0);

	struct macnv_vk_bo_alloc_resp br1 = {0}, br2 = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br1, NULL),
	         0);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br2, NULL),
	         0);
	uint8_t *h1 = g_mvk.slabs[br1.slab_id].base + br1.slab_offset;
	uint8_t *h2 = g_mvk.slabs[br2.slab_id].base + br2.slab_offset;
	h1[0] = 0x11;
	h2[0] = 0x22;

	const uint64_t mva1 = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	const uint64_t mva2 = MACNV_VK_MIRROR_VA_START + (32ull << 20);
	struct macnv_vk_bind_op mop1 = op_map(br1.bo_id, mva1, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	struct macnv_vk_bind_op mop2 = op_map(br2.bo_id, mva2, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop1, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(vm_bind(&a, vm, &mop2, 1, NULL, 0, NULL, 0), 0);

	/* Submit a MIRROR_SYNC exec gated on an unsignaled sync, pinning both mirrored BOs. */
	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	struct macnv_vk_sync_op gw = {.sync_id = gate, .value = 1};
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, &gw, 1, NULL, 0), 0);
	struct mvk_chan *mch = g_mvk.subs[g_mvk.nsubs - 1].ch;

	/* Queue an UNMAP on mva1 before the fault: deferred while ch has mirror DMAs in flight. */
	g_mvk.nlog = 0;
	struct macnv_vk_bind_op uop1 = op_plain(MACNV_VK_BIND_UNMAP, mva1, 65536);
	const uint32_t unmap1_req = bind_send(&a, vm, &uop1, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));

	/* Fault ch and tick past VK_FAULT_RECHECK_NS: queued UNMAP fails cleanly with -EIO
	 * without unmapping the faulted channel's pages. */
	mch->faulted = true;
	const int asked = g_mvk.vm_faulted_calls;
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	CHECK_EQ(g_mvk.vm_faulted_calls, asked);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + SEC_NS);
	CHECK_EQ(cl_recv(&a, unmap1_req, MACNV_OP_VK_VM_BIND, NULL, 0, NULL, NULL), -MACNV_LX_EIO);
	CHECK_EQ(mvk_find("unmap", mva1), -1);

	/* A newly-arriving UNMAP on mva2 on the already-faulted VM fails immediately with -EIO. */
	struct macnv_vk_bind_op uop2 = op_plain(MACNV_VK_BIND_UNMAP, mva2, 65536);
	CHECK_EQ(vm_bind(&a, vm, &uop2, 1, NULL, 0, NULL, 0), -MACNV_LX_EIO);
	CHECK_EQ(mvk_find("unmap", mva2), -1);

	/* Channel destroy succeeds and clean teardown reclaims everything without leaks. */
	const int fg = g_mvk.forgotten_gart, fv = g_mvk.forgotten_vram;
	struct macnv_vk_id_req dq = {.id = ch};
	const uint32_t dreq = cl_send(&a, MACNV_OP_VK_CHAN_DESTROY, 0, &dq, sizeof(dq));
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 4u * SEC_NS);
	CHECK_EQ(cl_recv(&a, dreq, MACNV_OP_VK_CHAN_DESTROY, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(vm_bind(&a, vm, &uop1, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(vm_bind(&a, vm, &uop2, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br1.bo_id), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br2.bo_id), 0);
	CHECK_EQ(g_mvk.forgotten_gart, fg);
	CHECK_EQ(g_mvk.forgotten_vram, fv);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* High 2b: A mirror-busy VK_VM_BIND(UNMAP) queued at v->head must NOT head-of-line block
 * independent non-mirror VK_VM_BIND operations (including sparse binds that signal a sync
 * needed to unblock the channel holding the mirror pin). */
static void test_mirror_bind_no_head_of_line_blocking(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_3D | MACNV_VK_ENGINE_COPY);
	const uint32_t gate = sync_new(&a, vm, 0);
	const uint32_t s2 = sync_new(&a, vm, 0);

	struct macnv_vk_bo_alloc_resp br = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br, NULL),
	         0);
	uint8_t *host = g_mvk.slabs[br.slab_id].base + br.slab_offset;
	host[0] = 0x55;
	const uint64_t mva = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	struct macnv_vk_bind_op mop = op_map(br.bo_id, mva, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	/* ch pins br while blocked on gate. */
	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	struct macnv_vk_sync_op gw = {.sync_id = gate, .value = 1};
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, &gw, 1, NULL, 0), 0);

	/* Queue mirror-busy UNMAP at v->head. */
	g_mvk.nlog = 0;
	struct macnv_vk_bind_op uop = op_plain(MACNV_VK_BIND_UNMAP, mva, 65536);
	const uint32_t unmap_req = bind_send(&a, vm, &uop, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));

	/* Queue a wait-gated non-mirror sparse bind behind v->head, then satisfy its wait
	 * while v->head is STILL mirror-busy: run_jobs() must skip v->head and execute it. */
	struct macnv_vk_bind_op sp_queued = op_plain(MACNV_VK_BIND_MAP_SPARSE, VA(64), 0x1000);
	struct macnv_vk_sync_op w2 = {.sync_id = s2, .value = 1};
	CHECK_EQ(vm_bind(&a, vm, &sp_queued, 1, &w2, 1, NULL, 0), 0);
	CHECK_EQ(sync_signal(&a, s2, 1), 0);
	CHECK(mvk_find("map_sparse", VA(64)) >= 0);

	/* An immediate non-mirror sparse bind signaling gate must ALSO run without blocking
	 * behind the mirror-busy UNMAP, unblocking ch so the mirror UNMAP can retire. */
	struct macnv_vk_bind_op sp_sig = op_plain(MACNV_VK_BIND_MAP_SPARSE, VA(32), 0x1000);
	struct macnv_vk_sync_op sig_gate = {.sync_id = gate, .value = 1};
	CHECK_EQ(vm_bind(&a, vm, &sp_sig, 1, NULL, 0, &sig_gate, 1), 0);
	CHECK(mvk_find("map_sparse", VA(32)) >= 0);
	CHECK_EQ(sync_query(&a, gate), 1u);

	/* Now retire ch -> unpins br -> deferred UNMAP completes -> BO_FREE succeeds. */
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, unmap_req, MACNV_OP_VK_VM_BIND, NULL, 0, NULL, NULL), 0);
	CHECK(mvk_find("unmap", mva) >= 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br.bo_id), 0);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Medium 1: Destroying a still-busy channel whose ops->chan_destroy succeeds (rc == 0) must
 * unpin its mirrored BOs with reachable=false so DART slab slices and twin VRAM are reclaimed
 * rather than leaked via gart_forget/vram_forget. */
static void test_mirror_chan_destroy_busy_no_leak(void)
{
	/* Case A: chan_destroy returns 0 while channel still has mirror work in flight. */
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_3D | MACNV_VK_ENGINE_COPY);
	const uint32_t never = sync_new(&a, vm, 0);

	struct macnv_vk_bo_alloc_resp br = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br, NULL),
	         0);
	uint8_t *host = g_mvk.slabs[br.slab_id].base + br.slab_offset;
	host[0] = 0x33;
	const uint64_t mva = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	struct macnv_vk_bind_op mop = op_map(br.bo_id, mva, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	struct macnv_vk_sync_op wn = {.sync_id = never, .value = 1};
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, &wn, 1, NULL, 0), 0);

	const int fg_before = g_mvk.forgotten_gart;
	const int fv_before = g_mvk.forgotten_vram;
	struct macnv_vk_id_req dq = {.id = ch};
	const uint64_t t0 = macnvd_vk_now_ns();
	const uint32_t dreq = cl_send(&a, MACNV_OP_VK_CHAN_DESTROY, 0, &dq, sizeof(dq));
	macnvd_vk_tick(g_vk, t0 + 3u * SEC_NS);
	CHECK_EQ(cl_recv(&a, dreq, MACNV_OP_VK_CHAN_DESTROY, NULL, 0, NULL, NULL), 0);

	struct macnv_vk_bind_op uop = op_plain(MACNV_VK_BIND_UNMAP, mva, 65536);
	CHECK_EQ(vm_bind(&a, vm, &uop, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br.bo_id), 0);
	CHECK_EQ(g_mvk.live_gart, 0);
	CHECK_EQ(g_mvk.live_vram, 0);
	CHECK_EQ(g_mvk.forgotten_gart, fg_before);
	CHECK_EQ(g_mvk.forgotten_vram, fv_before);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);

	/* Case B: chan_destroy fails (rc != 0) -> mirrored BO is safely forgotten, not freed. */
	cl_open(&a);
	const uint32_t vm2 = dev_create(&a, NULL, NULL);
	const uint32_t ch2 = chan_new(&a, vm2, MACNV_VK_ENGINE_3D | MACNV_VK_ENGINE_COPY);
	const uint32_t never2 = sync_new(&a, vm2, 0);
	struct macnv_vk_bo_alloc_resp br2 = {0};
	CHECK_EQ(bo_alloc(&a, vm2, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 65536, &br2, NULL),
	         0);
	(g_mvk.slabs[br2.slab_id].base + br2.slab_offset)[0] = 0x44;
	struct macnv_vk_bind_op mop2 = op_map(br2.bo_id, mva, 65536, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm2, &mop2, 1, NULL, 0, NULL, 0), 0);
	struct macnv_vk_sync_op wn2 = {.sync_id = never2, .value = 1};
	CHECK_EQ(vk_exec(&a, ch2, &p_sync, 1, &wn2, 1, NULL, 0), 0);

	struct macnv_vk_id_req dq2 = {.id = ch2};
	const uint32_t dreq2 = cl_send(&a, MACNV_OP_VK_CHAN_DESTROY, 0, &dq2, sizeof(dq2));
	g_mvk.fail_chan_destroy = -MACNV_LX_EIO;
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 3u * SEC_NS);
	CHECK_EQ(cl_recv(&a, dreq2, MACNV_OP_VK_CHAN_DESTROY, NULL, 0, NULL, NULL), -MACNV_LX_EIO);
	CHECK_EQ(vm_bind(&a, vm2, &uop, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br2.bo_id), 0);
	CHECK_EQ(g_mvk.forgotten_gart, fg_before + 1);
	CHECK_EQ(g_mvk.forgotten_vram, fv_before + 1);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_mirror_stats_and_mb_stale_hash_aba(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch1 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t ch2 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	/* 1. 100 incremental dirty submits -> 0 whole_scans and exact copied_bytes. */
	const uint64_t inc_sz = 1ull << 20;
	struct macnv_vk_bo_alloc_resp inc = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, inc_sz, &inc, NULL),
	         0);
	uint8_t *ihost = g_mvk.slabs[inc.slab_id].base + inc.slab_offset;
	const uint64_t mva0 = MACNV_VK_MIRROR_VA_START + (20ull << 20);
	struct macnv_vk_bind_op imop = op_map(inc.bo_id, mva0, inc_sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &imop, 1, NULL, 0, NULL, 0), 0);

	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	struct macnv_vk_push p_drain = {
		.va = VA(16),
		.size_bytes = 64,
		.flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN,
	};

	struct macnvd_vk_mirror_stats s0 = {0}, s1 = {0}, s2 = {0};
	macnvd_vk_get_mirror_stats(g_vk, &s0);
	for (uint32_t i = 0; i < 100u; i++) {
		ihost[(size_t)(i % 256u) * 4096u] ^= (uint8_t)((i & 0xfeu) | 1u);
		CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
	}
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.diff_scans, s0.diff_scans + 100u);
	CHECK_EQ(s1.whole_scans, s0.whole_scans);
	CHECK_EQ(s1.drain_execs, s0.drain_execs);
	CHECK_EQ(s1.drain_whole_scans, s0.drain_whole_scans);
	CHECK_EQ(s1.other_busy_whole_scans, s0.other_busy_whole_scans);
	CHECK_EQ(s1.overflow_whole_scans, s0.overflow_whole_scans);
	CHECK_EQ(s1.copied_bytes, s0.copied_bytes + 100ull * 4096ull);

	/* Explicit MIRROR_DRAIN increments drain_execs and drain_whole_scans. */
	CHECK_EQ(vk_exec(&a, ch1, &p_drain, 1, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();
	macnvd_vk_get_mirror_stats(g_vk, &s2);
	CHECK_EQ(s2.drain_execs, s1.drain_execs + 1u);
	CHECK_EQ(s2.drain_whole_scans, s1.drain_whole_scans + 1u);
	CHECK_EQ(s2.whole_scans, s1.whole_scans + 1u);
	CHECK_EQ(s2.copied_bytes, s1.copied_bytes + inc_sz);

	struct macnv_vk_bind_op iuop = op_plain(MACNV_VK_BIND_UNMAP, mva0, inc_sz);
	CHECK_EQ(vm_bind(&a, vm, &iuop, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, inc.bo_id), 0);

	/* 2. Stale mb_hashes overwrite ABA: 4,500 stashed runs on -EAGAIN + interleaved commit on
	 * ch2 + host restore back to stashed value must still emit the copy. */
	const uint32_t nfrag = 4500u;
	struct macnv_vk_bo_alloc_resp frag = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED,
	                  (uint64_t)nfrag * 4096u, &frag, NULL),
	         0);
	uint8_t *fhost = g_mvk.slabs[frag.slab_id].base + frag.slab_offset;
	const uint64_t mva1 = MACNV_VK_MIRROR_VA_START + (24ull << 20);
	struct macnv_vk_bind_op fops[256];
	for (uint32_t base_i = 0; base_i < nfrag; base_i += 256u) {
		const uint32_t batch = nfrag - base_i > 256u ? 256u : nfrag - base_i;
		for (uint32_t j = 0; j < batch; j++) {
			const uint32_t idx = base_i + j;
			fops[j] = op_map(frag.bo_id, mva1 + (uint64_t)idx * 8192u, 4096u,
			                 (uint64_t)idx * 4096u, MACNV_VK_PTE_KIND_PITCH);
		}
		CHECK_EQ(vm_bind(&a, vm, fops, batch, NULL, 0, NULL, 0), 0);
	}
	for (uint32_t idx = 0; idx < nfrag; idx++)
		fhost[(size_t)idx * 4096u] = 0x11u;

	g_mvk.ring_cap = 1;
	const uint32_t req = exec_send(&a, 0, ch1, &p_sync, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));

	/* Host writes 0x22 to slice 4499 and ch2 commits it while ch1 is still stashed at 0x11. */
	fhost[(size_t)(nfrag - 1u) * 4096u] = 0x22u;
	g_mvk.ring_cap = 0;
	CHECK_EQ(vk_exec(&a, ch2, &p_sync, 1, NULL, 0, NULL, 0), 0);

	/* Retire ch1 Chunk 0 and complete Chunk 1 (must re-hash 0x22, not copy stale 0x11). */
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	mvk_gpu_retire();

	/* Restore slice 4499 back to 0x11: next MIRROR_SYNC MUST detect the change and copy it! */
	fhost[(size_t)(nfrag - 1u) * 4096u] = 0x11u;
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva1 + (uint64_t)(nfrag - 1u) * 8192u);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 4096u);
	mvk_gpu_retire();

	struct macnvd_vk_mirror_stats s3 = {0};
	macnvd_vk_get_mirror_stats(g_vk, &s3);
	CHECK(s3.overflow_whole_scans > s2.overflow_whole_scans);
	CHECK(s3.other_busy_whole_scans > s2.other_busy_whole_scans);

	/* 3. Single-channel multi-batch -EAGAIN deferral stale-hash ABA: dirty all 4,500 slices to
	 * 0x22 -> Chunk 0 commits, Chunk 1 hits -EAGAIN, host mutates Chunk 1 page (0x22 -> 0x33)
	 * during deferral, Chunk 1 retries & commits live hash(0x33), then host restores
	 * 0x33 -> 0x22 -> next sync MUST emit the 4 KiB copy. */
	for (uint32_t idx = 0; idx < nfrag; idx++)
		fhost[(size_t)idx * 4096u] = 0x22u;
	g_mvk.ring_cap = 1;
	const uint32_t sc_req = exec_send(&a, 0, ch1, &p_sync, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));

	fhost[(size_t)(nfrag - 1u) * 4096u] = 0x33u;
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, sc_req, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	g_mvk.ring_cap = 0;
	mvk_gpu_retire();

	fhost[(size_t)(nfrag - 1u) * 4096u] = 0x22u;
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva1 + (uint64_t)(nfrag - 1u) * 8192u);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 4096u);
	mvk_gpu_retire();

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Runs macnvd_vk_dump_diagnostics() with stderr redirected into buf. */
static void capture_vk_diagnostics(char *buf, size_t cap)
{
	int pfd[2];
	CHECK_EQ(pipe(pfd), 0);
	int saved_err = dup(STDERR_FILENO);
	CHECK(saved_err >= 0);
	fflush(stderr);
	CHECK(dup2(pfd[1], STDERR_FILENO) >= 0);
	close(pfd[1]);

	macnvd_vk_dump_diagnostics(g_vk);

	fflush(stderr);
	CHECK(dup2(saved_err, STDERR_FILENO) >= 0);
	close(saved_err);
	ssize_t n = read(pfd[0], buf, cap - 1u);
	close(pfd[0]);
	buf[n > 0 ? n : 0] = '\0';
}

static void test_mirror_scan_diagnostics(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	/* 4 MiB = 1,024 pages: large enough for the parallel hashing path on macOS. */
	const uint64_t sz = 4ull << 20;
	const uint32_t npages = (uint32_t)(sz / 4096u);
	struct macnv_vk_bo_alloc_resp br = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &br, NULL), 0);
	uint8_t *host = g_mvk.slabs[br.slab_id].base + br.slab_offset;
	const uint64_t mva = MACNV_VK_MIRROR_VA_START + (40ull << 20);
	struct macnv_vk_bind_op mop = op_map(br.bo_id, mva, sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};

	/* Settle the initial shadow hashes, then measure deltas. */
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();

	struct macnvd_vk_mirror_stats base = {0}, cur = {0}, prev = {0};
	macnvd_vk_get_mirror_stats(g_vk, &base);
	prev = base;

	/* 1. Clean full-VM scan: every page hashed, nothing dirty. */
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();
	macnvd_vk_get_mirror_stats(g_vk, &cur);
	CHECK_EQ(cur.diff_scans, prev.diff_scans + 1u);
	CHECK_EQ(cur.diff_pages_scanned, prev.diff_pages_scanned + npages);
	CHECK_EQ(cur.diff_dirty_pages, prev.diff_dirty_pages);
	CHECK_EQ(cur.diff_zero_dirty_scans, prev.diff_zero_dirty_scans + 1u);
	CHECK_EQ(cur.diff_full_vm_scans, prev.diff_full_vm_scans + 1u);
	CHECK_EQ(cur.diff_ranged_scans, prev.diff_ranged_scans);
	CHECK_EQ(cur.range_overflow_scans, prev.range_overflow_scans);
	CHECK_EQ(cur.scans, prev.scans + 1u);
	prev = cur;

	/* 2. Ranged scan over the first 4 pages sees dirty pages 1..2 but not page 700. */
	host[1 * 4096 + 5] = 0x11;
	host[2 * 4096 + 5] = 0x22;
	host[700 * 4096 + 5] = 0x33;
	struct macnv_vk_push p_range[2] = {
		{.va = mva, .size_bytes = 4 * 4096, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, p_range, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 8192u);
	mvk_gpu_retire();
	macnvd_vk_get_mirror_stats(g_vk, &cur);
	CHECK_EQ(cur.diff_scans, prev.diff_scans + 1u);
	CHECK_EQ(cur.diff_pages_scanned, prev.diff_pages_scanned + 4u);
	CHECK_EQ(cur.diff_dirty_pages, prev.diff_dirty_pages + 2u);
	CHECK_EQ(cur.diff_zero_dirty_scans, prev.diff_zero_dirty_scans);
	CHECK_EQ(cur.diff_ranged_scans, prev.diff_ranged_scans + 1u);
	CHECK_EQ(cur.diff_full_vm_scans, prev.diff_full_vm_scans);
	CHECK_EQ(cur.range_overflow_scans, prev.range_overflow_scans);
	prev = cur;

	/* 3. Full-VM scan picks up the page left dirty by the ranged scan. */
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva + 700u * 4096u);
	mvk_gpu_retire();
	macnvd_vk_get_mirror_stats(g_vk, &cur);
	CHECK_EQ(cur.diff_pages_scanned, prev.diff_pages_scanned + npages);
	CHECK_EQ(cur.diff_dirty_pages, prev.diff_dirty_pages + 1u);
	CHECK_EQ(cur.diff_full_vm_scans, prev.diff_full_vm_scans + 1u);
	CHECK_EQ(cur.diff_ranged_scans, prev.diff_ranged_scans);
	CHECK_EQ(cur.diff_zero_dirty_scans, prev.diff_zero_dirty_scans);
	prev = cur;

	/* 4. Ranged scan over clean pages: zero-dirty and ranged. */
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, p_range, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 0u);
	mvk_gpu_retire();
	macnvd_vk_get_mirror_stats(g_vk, &cur);
	CHECK_EQ(cur.diff_pages_scanned, prev.diff_pages_scanned + 4u);
	CHECK_EQ(cur.diff_dirty_pages, prev.diff_dirty_pages);
	CHECK_EQ(cur.diff_zero_dirty_scans, prev.diff_zero_dirty_scans + 1u);
	CHECK_EQ(cur.diff_ranged_scans, prev.diff_ranged_scans + 1u);
	CHECK_EQ(cur.diff_full_vm_scans, prev.diff_full_vm_scans);
	prev = cur;

	/* 5. More requested ranges than can be narrowed: falls back to the full VM and is
	 * counted as a range overflow in addition to a full-VM scan. */
	enum { OVF_RANGES = 129 };
	struct macnv_vk_push p_ovf[OVF_RANGES + 1];
	for (uint32_t i = 0; i < OVF_RANGES; i++)
		p_ovf[i] = (struct macnv_vk_push){
			.va = mva, .size_bytes = 4096, .flags = MACNV_VK_PUSH_MIRROR_RANGE};
	p_ovf[OVF_RANGES] = p_sync;
	host[3 * 4096 + 9] = 0x44;
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, p_ovf, OVF_RANGES + 1u, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, mva + 3u * 4096u);
	mvk_gpu_retire();
	macnvd_vk_get_mirror_stats(g_vk, &cur);
	CHECK_EQ(cur.diff_pages_scanned, prev.diff_pages_scanned + npages);
	CHECK_EQ(cur.diff_dirty_pages, prev.diff_dirty_pages + 1u);
	CHECK_EQ(cur.diff_full_vm_scans, prev.diff_full_vm_scans + 1u);
	CHECK_EQ(cur.range_overflow_scans, prev.range_overflow_scans + 1u);
	CHECK_EQ(cur.diff_ranged_scans, prev.diff_ranged_scans);
	CHECK_EQ(cur.diff_zero_dirty_scans, prev.diff_zero_dirty_scans);

	/* Timing covers exactly the five measured scans. */
	CHECK_EQ(cur.scans, base.scans + 5u);
	CHECK(cur.scan_ns > base.scan_ns);
	CHECK(cur.max_scan_ns > 0u);
	CHECK(cur.max_scan_ns <= cur.scan_ns);

	/* The diagnostics dump reports the same device-level numbers. */
	char want[256];
	snprintf(want, sizeof(want),
	         "scan(scanned_mib=%llu dirty_mib=%llu zero_dirty=%llu ranged=%llu full_vm=%llu "
	         "range_ovf=%llu scan_ms=",
	         (unsigned long long)(cur.diff_pages_scanned * 4096u >> 20),
	         (unsigned long long)(cur.diff_dirty_pages * 4096u >> 20),
	         (unsigned long long)cur.diff_zero_dirty_scans,
	         (unsigned long long)cur.diff_ranged_scans,
	         (unsigned long long)cur.diff_full_vm_scans,
	         (unsigned long long)cur.range_overflow_scans);
	char buf[4096];
	capture_vk_diagnostics(buf, sizeof(buf));
	CHECK(strstr(buf, want) != NULL);
	CHECK(strstr(buf, " avg_us=") != NULL);
	CHECK(strstr(buf, " max_us=") != NULL);

	struct macnv_vk_bind_op uop = op_plain(MACNV_VK_BIND_UNMAP, mva, sz);
	CHECK_EQ(vm_bind(&a, vm, &uop, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, br.bo_id), 0);
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static int diag_big_gart_alloc(void *ctx, uint64_t owner, int32_t pid, uint64_t size,
                               struct macnvd_vk_mem *out)
{
	(void)ctx;
	(void)owner;
	(void)pid;
	out->drv = (void *)0xdeadbeefULL;
	out->cpu = NULL;
	out->slab_id = 4u;
	out->shm_fd = g_mvk.slabs[4].fd;
	out->slab_total_size = MVK_SLAB_BYTES;
	out->slab_offset = 0;
	out->size = size;
	return 0;
}

static int diag_big_gart_free(void *ctx, void *drv)
{
	(void)ctx;
	(void)drv;
	return 0;
}

static void diag_big_gart_forget(void *ctx, void *drv)
{
	(void)ctx;
	(void)drv;
}

static void test_gart_diagnostics_and_disconnect_peak(void)
{
	macnvd_vk_dump_diagnostics(NULL);

	struct cl c;
	cl_open(&c);
	uint32_t vm = dev_create(&c, NULL, NULL);

	/* Allocate 11 GART BOs out of size order (so top-8 insertion and eviction run), then
	 * free the 16 MiB mirrored BO so 10 remain live while peak preserves the 16 MiB BO. */
	uint32_t bo_mir = bo_new(&c, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 16ull << 20);
	(void)bo_new(&c, vm, MACNV_VK_BO_GART, 64ull << 10);
	(void)bo_new(&c, vm, MACNV_VK_BO_GART, 128ull << 10);
	(void)bo_new(&c, vm, MACNV_VK_BO_GART, 4ull << 20);
	(void)bo_new(&c, vm, MACNV_VK_BO_GART, 256ull << 10);
	(void)bo_new(&c, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_UNCACHED, 2ull << 20);
	(void)bo_new(&c, vm, MACNV_VK_BO_GART, 8ull << 20);
	(void)bo_new(&c, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_UNCACHED, 512ull << 10);
	(void)bo_new(&c, vm, MACNV_VK_BO_GART, 3ull << 20);
	(void)bo_new(&c, vm, MACNV_VK_BO_GART, 6ull << 20);
	(void)bo_new(&c, vm, MACNV_VK_BO_GART, 1ull << 20);
	(void)bo_new(&c, vm, MACNV_VK_BO_VRAM, 8ull << 20);

	CHECK_EQ(id_op(&c, MACNV_OP_VK_BO_FREE, bo_mir), 0);

	int pfd[2];
	CHECK_EQ(pipe(pfd), 0);
	int saved_err = dup(STDERR_FILENO);
	CHECK(saved_err >= 0);
	fflush(stderr);
	CHECK(dup2(pfd[1], STDERR_FILENO) >= 0);
	close(pfd[1]);

	macnvd_vk_dump_diagnostics(g_vk);

	fflush(stderr);
	CHECK(dup2(saved_err, STDERR_FILENO) >= 0);
	close(saved_err);

	char buf[4096];
	ssize_t n = read(pfd[0], buf, sizeof(buf) - 1u);
	close(pfd[0]);
	CHECK(n > 0);
	if (n > 0) {
		buf[n] = '\0';
		CHECK(strstr(buf, "[macnvd-vk] diagnostics: connected=1 retiring=0") != NULL);
		CHECK(strstr(buf, "gart=10/24 MiB (mirrored=0/0 MiB pinned=0, cached=8/22 MiB, "
		                  "uncached=2/2 MiB) vram=1/8 MiB") != NULL);
		CHECK(strstr(buf, "peak_gart=40 MiB (mir=16 cached=22 unc=2) max_gart_bo=16384 "
		                  "KiB (mirrored)") != NULL);
		CHECK(strstr(buf, "gart_buckets: <1M=4 1-15M=6 16M=0 >16M=0") != NULL);
		const char *t1 = strstr(buf, "top_gart_bo #1:");
		const char *t2 = strstr(buf, "top_gart_bo #2:");
		const char *t3 = strstr(buf, "top_gart_bo #3:");
		const char *t4 = strstr(buf, "top_gart_bo #4:");
		const char *t5 = strstr(buf, "top_gart_bo #5:");
		const char *t6 = strstr(buf, "top_gart_bo #6:");
		const char *t7 = strstr(buf, "top_gart_bo #7:");
		const char *t8 = strstr(buf, "top_gart_bo #8:");
		CHECK(t1 && t2 && t3 && t4 && t5 && t6 && t7 && t8);
		CHECK(strstr(buf, "top_gart_bo #9:") == NULL);
		if (t1 && t2 && t3 && t4 && t5 && t6 && t7 && t8) {
			CHECK(t1 < t2 && t2 < t3 && t3 < t4 && t4 < t5 && t5 < t6 && t6 < t7 &&
			      t7 < t8);
			const char *s1 = strstr(t1, "size=8192 KiB (8 MiB) kind=cached");
			const char *s2 = strstr(t2, "size=6144 KiB (6 MiB) kind=cached");
			const char *s3 = strstr(t3, "size=4096 KiB (4 MiB) kind=cached");
			const char *s4 = strstr(t4, "size=3072 KiB (3 MiB) kind=cached");
			const char *s5 = strstr(t5, "size=2048 KiB (2 MiB) kind=uncached");
			const char *s6 = strstr(t6, "size=1024 KiB (1 MiB) kind=cached");
			const char *s7 = strstr(t7, "size=512 KiB (0 MiB) kind=uncached");
			const char *s8 = strstr(t8, "size=256 KiB (0 MiB) kind=cached");
			CHECK(s1 && s1 < t2);
			CHECK(s2 && s2 < t3);
			CHECK(s3 && s3 < t4);
			CHECK(s4 && s4 < t5);
			CHECK(s5 && s5 < t6);
			CHECK(s6 && s6 < t7);
			CHECK(s7 && s7 < t8);
			CHECK(s8 != NULL);
			/* 128 KiB and 64 KiB were evicted from the top-8 list. */
			CHECK(strstr(t1, "size=128 KiB") == NULL);
			CHECK(strstr(t1, "size=64 KiB") == NULL);
		}
	}

	cl_close(&c);
	CHECK_EQ(mvk_live_total(), 0);

	/* Disconnect peak log stays silent below 128 MiB and fires at >= 128 MiB. */
	struct macnvd_vk_ops big_ops = g_mvk_ops;
	big_ops.gart_alloc = diag_big_gart_alloc;
	big_ops.gart_free = diag_big_gart_free;
	big_ops.gart_forget = diag_big_gart_forget;
	struct macnvd_vk_device *big_vk = NULL;
	CHECK_EQ(macnvd_vk_create(&big_ops, g_cuda, &big_vk), 0);

	struct macnvd_vk_device *saved_vk = g_vk;
	g_vk = big_vk;

	struct cl under;
	cl_open(&under);
	uint32_t uvm = dev_create(&under, NULL, NULL);
	(void)bo_new(&under, uvm, MACNV_VK_BO_GART, (128ull << 20) - 4096ull);

	CHECK_EQ(pipe(pfd), 0);
	saved_err = dup(STDERR_FILENO);
	CHECK(saved_err >= 0);
	fflush(stderr);
	CHECK(dup2(pfd[1], STDERR_FILENO) >= 0);
	close(pfd[1]);

	cl_close(&under);

	fflush(stderr);
	CHECK(dup2(saved_err, STDERR_FILENO) >= 0);
	close(saved_err);

	n = read(pfd[0], buf, sizeof(buf) - 1u);
	close(pfd[0]);
	CHECK_EQ(n, 0);

	struct cl bc;
	cl_open(&bc);
	uint32_t bvm = dev_create(&bc, NULL, NULL);
	(void)bo_new(&bc, bvm, MACNV_VK_BO_GART, 132ull << 20);

	CHECK_EQ(pipe(pfd), 0);
	saved_err = dup(STDERR_FILENO);
	CHECK(saved_err >= 0);
	fflush(stderr);
	CHECK(dup2(pfd[1], STDERR_FILENO) >= 0);
	close(pfd[1]);

	cl_close(&bc);

	fflush(stderr);
	CHECK(dup2(saved_err, STDERR_FILENO) >= 0);
	close(saved_err);

	n = read(pfd[0], buf, sizeof(buf) - 1u);
	close(pfd[0]);
	CHECK(n > 0);
	if (n > 0) {
		buf[n] = '\0';
		CHECK(strstr(buf, "[macnvd-vk] client disconnect peak") != NULL);
		CHECK(strstr(buf, "peak_gart=132 MiB (mirrored=0 MiB, cached=132 MiB, "
		                  "uncached=0 MiB) max_gart_bo=135168 KiB (cached)") != NULL);
	}

	g_vk = saved_vk;
	macnvd_vk_destroy(big_vk);
	CHECK_EQ(mvk_live_total(), 0);
}

/* ------------------------------------------------------------------------- */
/* Page fingerprint and parallel mirror scans                                */
/* ------------------------------------------------------------------------- */

static uint64_t xorshift64(uint64_t *s)
{
	uint64_t x = *s;

	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	return *s = x;
}

static int hash_cmp(const void *pa, const void *pb)
{
	const uint64_t *a = pa, *b = pb;

	if (a[0] != b[0])
		return a[0] < b[0] ? -1 : 1;
	if (a[1] != b[1])
		return a[1] < b[1] ? -1 : 1;
	return 0;
}

/* Every single-bit change anywhere in a page changes its fingerprint, and no two of those 32,768
 * changed pages share one. */
static void test_hash_page_single_bit_flips(void)
{
	typedef uint64_t page_hash_t[2];
	enum { PAGE = 4096, BITS = PAGE * 8 };
	uint8_t *page = malloc(PAGE);
	page_hash_t *hashes = malloc((size_t)BITS * sizeof(*hashes));
	uint64_t seed = 0x9e3779b97f4a7c15ull;

	CHECK(page && hashes);
	if (!page || !hashes) {
		free(page);
		free(hashes);
		return;
	}
	for (size_t i = 0; i < PAGE; i++)
		page[i] = (uint8_t)xorshift64(&seed);
	uint64_t base[2];
	macnvd_vk_hash_page(page, base);

	for (size_t bit = 0; bit < BITS; bit++) {
		page[bit / 8u] ^= (uint8_t)(1u << (bit % 8u));
		macnvd_vk_hash_page(page, hashes[bit]);
		page[bit / 8u] ^= (uint8_t)(1u << (bit % 8u));
		CHECK(hashes[bit][0] != base[0] || hashes[bit][1] != base[1]);
	}
	uint64_t again[2];
	macnvd_vk_hash_page(page, again);
	CHECK(again[0] == base[0] && again[1] == base[1]);

	qsort(hashes, BITS, sizeof(*hashes), hash_cmp);
	size_t dups = 0;
	for (size_t i = 1; i < BITS; i++)
		dups += hash_cmp(hashes[i - 1], hashes[i]) == 0;
	CHECK_EQ(dups, 0);
	free(page);
	free(hashes);
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
/* One unfolded AES round, the whole of a hash lane that absorbs a block with a single round. */
static uint8x16_t one_round_lane(uint8x16_t h, uint8x16_t block)
{
	return vaesmcq_u8(vaeseq_u8(h, block));
}
#endif

/* A hash lane that absorbs each block with one AES round collides on a two-block same-lane
 * differential: change the block at offset 0, then give the block at offset 64 the difference
 * between the two single-round states, and the lane's state is identical afterwards. The shipped
 * fingerprint must tell such a page pair apart. */
static void test_hash_page_rejects_one_round_differential(void)
{
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
	static const uint64_t k_init0[2] = {0x243f6a8885a308d3ull, 0x13198a2e03707344ull};
	const uint8x16_t h0 = vreinterpretq_u8_u64(vld1q_u64(k_init0));
	uint8_t pa[4096], pb[4096];
	uint64_t seed = 0x2545f4914f6cdd1dull;

	for (unsigned trial = 0; trial < 256; trial++) {
		uint8_t d0[16], d0b[16], d4[16];
		for (unsigned i = 0; i < 16; i++) {
			d0[i] = (uint8_t)xorshift64(&seed);
			d0b[i] = (uint8_t)xorshift64(&seed);
			d4[i] = (uint8_t)xorshift64(&seed);
		}
		if (trial == 0) { /* the structured case: all-zero base, one changed lane block */
			memset(d0, 0, sizeof(d0));
			memset(d4, 0, sizeof(d4));
			memset(d0b, 0x42, sizeof(d0b));
		}
		const uint8x16_t s_a = one_round_lane(h0, vld1q_u8(d0));
		const uint8x16_t s_b = one_round_lane(h0, vld1q_u8(d0b));
		const uint8x16_t delta = veorq_u8(s_a, s_b);
		uint8_t d4b[16];
		vst1q_u8(d4b, veorq_u8(vld1q_u8(d4), delta));

		memset(pa, 0, sizeof(pa));
		memset(pb, 0, sizeof(pb));
		memcpy(pa, d0, 16);
		memcpy(pa + 64, d4, 16);
		memcpy(pb, d0b, 16);
		memcpy(pb + 64, d4b, 16);

		/* The construction really is a one-round collision... */
		const uint8x16_t end_a = one_round_lane(s_a, vld1q_u8(d4));
		const uint8x16_t end_b = one_round_lane(s_b, vld1q_u8(d4b));
		CHECK_EQ(memcmp(&end_a, &end_b, 16), 0);
		CHECK(memcmp(pa, pb, sizeof(pa)) != 0);
		/* ...which the shipped fingerprint rejects. */
		uint64_t ha[2], hb[2];
		macnvd_vk_hash_page(pa, ha);
		macnvd_vk_hash_page(pb, hb);
		CHECK(ha[0] != hb[0] || ha[1] != hb[1]);
	}
#endif
}

struct pscan_result {
	uint64_t sig;         /* every submitted copy run of every scan, folded */
	uint64_t dirty_pages; /* pages the scenario changed, from its own model */
	uint64_t copied_bytes;
};

static uint64_t pscan_fold(uint64_t h, uint64_t v)
{
	return (h ^ v) * 0x100000001b3ull;
}

/* One MIRROR_SYNC exec (plus MIRROR_DRAIN for a whole scan); returns the bytes it copied. */
static uint64_t pscan_exec(struct cl *a, uint32_t ch, uint32_t flags, uint64_t *sig)
{
	struct macnv_vk_push p = {.va = VA(16), .size_bytes = 64, .flags = flags};
	const uint64_t before = g_mvk.total_mirror_bytes;

	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(a, ch, &p, 1, NULL, 0, NULL, 0), 0);
	const uint32_t n = g_mvk.last_nmirrors;
	*sig = pscan_fold(*sig, n);
	for (uint32_t i = 0; i < n && i < 64u; i++) {
		*sig = pscan_fold(*sig, g_mvk.last_mirrors[i].src_va);
		*sig = pscan_fold(*sig, g_mvk.last_mirrors[i].size_bytes);
	}
	mvk_gpu_retire();
	return g_mvk.total_mirror_bytes - before;
}

static void pscan_sleep_ms(long ms)
{
	struct timespec ts = {.tv_sec = 0, .tv_nsec = ms * 1000000L};

	nanosleep(&ts, NULL);
}

/* Four mirrored BOs mapped as 1 + 1 + 2 + 300 mappings (a contiguous one, a short one whose
 * length is not a multiple of 64 pages, one split with a non-zero BO offset, and 300 two-page
 * slices) are scanned on vk: bursts of diff scans, gaps long enough for helpers to park, whole
 * scans and reverts. Every scan's copied bytes are checked against the scenario's own model. */
static void pscan_scenario(struct macnvd_vk_device *vk, struct pscan_result *res)
{
	enum { NBO = 4, NFRAG = 300 };
	static const uint32_t bo_pages[NBO] = {1024u, 265u, 768u, 600u};
	struct macnvd_vk_device *const saved = g_vk;
	uint64_t seed = 0x1234567887654321ull;

	memset(res, 0, sizeof(*res));
	g_vk = vk;
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	struct macnv_vk_bo_alloc_resp br[NBO];
	uint8_t *pages[1024u + 265u + 768u + 600u];
	size_t npages = 0;
	for (unsigned i = 0; i < NBO; i++) {
		memset(&br[i], 0, sizeof(br[i]));
		CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED,
		                  (uint64_t)bo_pages[i] * 4096u, &br[i], NULL),
		         0);
		uint8_t *host = g_mvk.slabs[br[i].slab_id].base + br[i].slab_offset;
		for (uint32_t p = 0; p < bo_pages[i]; p++)
			pages[npages++] = host + (size_t)p * 4096u;
	}
	const uint64_t va0 = MACNV_VK_MIRROR_VA_START + (64ull << 20);
	struct macnv_vk_bind_op ops[4];
	ops[0] = op_map(br[0].bo_id, va0, 1024ull * 4096u, 0, MACNV_VK_PTE_KIND_PITCH);
	ops[1] = op_map(br[1].bo_id, va0 + (64ull << 20), 265ull * 4096u, 0,
	                MACNV_VK_PTE_KIND_PITCH);
	ops[2] = op_map(br[2].bo_id, va0 + (128ull << 20), 400ull * 4096u, 0,
	                MACNV_VK_PTE_KIND_PITCH);
	ops[3] = op_map(br[2].bo_id, va0 + (192ull << 20), 368ull * 4096u, 400ull * 4096u,
	                MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, ops, 4, NULL, 0, NULL, 0), 0);
	struct macnv_vk_bind_op frag[NFRAG];
	for (uint32_t i = 0; i < NFRAG; i++)
		frag[i] = op_map(br[3].bo_id, va0 + (256ull << 20) + (uint64_t)i * 16384u, 8192u,
		                 (uint64_t)i * 8192u, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, frag, 256, NULL, 0, NULL, 0), 0);
	CHECK_EQ(vm_bind(&a, vm, frag + 256, NFRAG - 256, NULL, 0, NULL, 0), 0);

	const uint32_t f_sync = MACNV_VK_PUSH_MIRROR_SYNC;
	const uint32_t f_whole = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN;
	uint64_t bytes;

	/* Freshly allocated BOs are zero and already hashed: nothing to copy. */
	bytes = pscan_exec(&a, ch, f_sync, &res->sig);
	CHECK_EQ(bytes, 0);

	/* Runs that cross a 64-page word and a 512-page cache-line boundary stay whole. */
	static const uint32_t det_pages[] = {5, 6, 7, 63, 64, 511, 512, 1023};
	for (size_t i = 0; i < sizeof(det_pages) / sizeof(det_pages[0]); i++)
		pages[det_pages[i]][17] ^= 0x5a;
	g_mvk.last_nmirrors = 0;
	bytes = pscan_exec(&a, ch, f_sync, &res->sig);
	CHECK_EQ(bytes, 8u * 4096u);
	CHECK_EQ(g_mvk.last_nmirrors, 4u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va0 + 5u * 4096u);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 3u * 4096u);
	CHECK_EQ(g_mvk.last_mirrors[1].src_va, va0 + 63u * 4096u);
	CHECK_EQ(g_mvk.last_mirrors[1].size_bytes, 2u * 4096u);
	CHECK_EQ(g_mvk.last_mirrors[2].src_va, va0 + 511u * 4096u);
	CHECK_EQ(g_mvk.last_mirrors[2].size_bytes, 2u * 4096u);
	CHECK_EQ(g_mvk.last_mirrors[3].src_va, va0 + 1023u * 4096u);
	CHECK_EQ(g_mvk.last_mirrors[3].size_bytes, 4096u);
	res->dirty_pages += 8;
	res->copied_bytes += bytes;

	/* Bursts of random changes, with idle gaps, whole scans and reverts between them. */
	static uint8_t touched[1024u + 265u + 768u + 600u];
	uint32_t last_pg = 0, last_off = 0;
	uint8_t last_val = 0;
	bool have_last = false;
	for (unsigned round = 0; round < 40; round++) {
		if (round % 8u == 7u) {
			bytes = pscan_exec(&a, ch, f_whole, &res->sig);
			CHECK_EQ(bytes, (uint64_t)npages * 4096u);
			res->copied_bytes += bytes;
			CHECK_EQ(pscan_exec(&a, ch, f_sync, &res->sig), 0);
			have_last = false;
			continue;
		}
		if (round % 5u == 4u)
			pscan_sleep_ms(3);

		memset(touched, 0, npages);
		uint64_t nd = 0;
		const unsigned want =
			round % 9u == 0 ? 0u : 1u + (unsigned)(xorshift64(&seed) % 48u);
		if (have_last) { /* put back what the previous round changed */
			pages[last_pg][last_off] ^= last_val;
			touched[last_pg] = 1;
			nd++;
			have_last = false;
		}
		for (unsigned i = 0; i < want; i++) {
			const uint32_t pg = (uint32_t)(xorshift64(&seed) % npages);
			if (touched[pg])
				continue;
			const uint32_t off = i % 7u == 0 ? (i % 2u ? 0u : 4095u)
			                                 : (uint32_t)(xorshift64(&seed) % 4096u);
			const uint8_t val = (uint8_t)(1u + xorshift64(&seed) % 255u);
			pages[pg][off] ^= val;
			touched[pg] = 1;
			nd++;
			last_pg = pg;
			last_off = off;
			last_val = val;
			have_last = true;
		}
		bytes = pscan_exec(&a, ch, f_sync, &res->sig);
		CHECK_EQ(bytes, nd * 4096u);
		res->dirty_pages += nd;
		res->copied_bytes += bytes;
	}
	CHECK_EQ(pscan_exec(&a, ch, f_sync, &res->sig), 0);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
	g_vk = saved;
}

/* The same scenario on a serial pool, a four-participant pool and the default pool must copy
 * exactly the same runs, and each must tear down cleanly. */
static void test_mirror_parallel_scan_worker_parity(void)
{
	struct pscan_result serial, multi, dflt;
	struct macnvd_vk_device *vk;
	const char *saved = getenv("MACNV_VK_MIRROR_WORKERS");
	char *saved_copy = saved ? strdup(saved) : NULL;

	CHECK_EQ(macnvd_vk_create(&g_mvk_ops, g_cuda, &vk), 0);
	setenv("MACNV_VK_MIRROR_WORKERS", "1", 1);
	pscan_scenario(vk, &serial);
	macnvd_vk_destroy(vk);

	CHECK_EQ(macnvd_vk_create(&g_mvk_ops, g_cuda, &vk), 0);
	setenv("MACNV_VK_MIRROR_WORKERS", "4", 1);
	pscan_scenario(vk, &multi);
	macnvd_vk_destroy(vk);

	CHECK_EQ(macnvd_vk_create(&g_mvk_ops, g_cuda, &vk), 0);
	unsetenv("MACNV_VK_MIRROR_WORKERS");
	pscan_scenario(vk, &dflt);
	macnvd_vk_destroy(vk);

	if (saved_copy) {
		setenv("MACNV_VK_MIRROR_WORKERS", saved_copy, 1);
		free(saved_copy);
	}
	CHECK(serial.dirty_pages > 100);
	CHECK_EQ(multi.sig, serial.sig);
	CHECK_EQ(dflt.sig, serial.sig);
	CHECK_EQ(multi.dirty_pages, serial.dirty_pages);
	CHECK_EQ(dflt.dirty_pages, serial.dirty_pages);
	CHECK_EQ(multi.copied_bytes, serial.copied_bytes);
	CHECK_EQ(dflt.copied_bytes, serial.copied_bytes);
}

/* Exercise selective helper wakeup (2-unit 4 MiB scans on an 8-participant pool must wake at most
 * 1 helper per scan), repeated burst+park cycles without deadlock or semaphore token drift on
 * teardown, and FIONREAD socket-backlog telemetry on VK_EXEC. */
static void test_mirror_pool_selective_wake_and_rxq_telemetry(void)
{
	struct macnvd_vk_device *const saved_vk = g_vk;
	const char *saved = getenv("MACNV_VK_MIRROR_WORKERS");
	char *saved_copy = saved ? strdup(saved) : NULL;
	setenv("MACNV_VK_MIRROR_WORKERS", "8", 1);

	struct macnvd_vk_device *vk = NULL;
	CHECK_EQ(macnvd_vk_create(&g_mvk_ops, g_cuda, &vk), 0);
	g_vk = vk;

	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	/* 4 MiB = 1,024 pages = exactly 2 dirty-scan units (512 pages/unit). */
	const uint64_t bo_sz = 4ull << 20;
	const uint64_t va = MACNV_VK_MIRROR_VA_START;
	struct macnv_vk_bo_alloc_resp br;
	memset(&br, 0, sizeof(br));
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, bo_sz, &br, NULL),
	         0);
	uint8_t *cpu = g_mvk.slabs[br.slab_id].base + br.slab_offset;
	struct macnv_vk_bind_op mop = op_map(br.bo_id, va, bo_sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	/* Run 12 scans (alternating immediate bursts and brief sleeps so helpers park and wake). */
	const uint32_t nscans = 12u;
	uint64_t sig = 0;
	for (uint32_t it = 0; it < nscans; it++) {
		cpu[(size_t)(it * 7u) * MACNV_VK_PAGE_BYTES] = (uint8_t)(0x10u + it);
		if (it % 3u == 0u)
			pscan_sleep_ms(1);
		CHECK_EQ(pscan_exec(&a, ch, MACNV_VK_PUSH_MIRROR_SYNC, &sig), 4096u);
	}

	struct macnvd_vk_mirror_stats st;
	macnvd_vk_get_mirror_stats(vk, &st);
	/* The pool needs at least one helper thread, i.e. two online CPUs; on a single-CPU host
	 * every scan runs serially on the calling thread and never reaches the pool. */
	CHECK_EQ(st.pool_jobs, sysconf(_SC_NPROCESSORS_ONLN) > 1 ? (uint64_t)nscans : 0u);
	/* Each 2-unit job wakes at most 1 helper (total_units - 1 == 1), never all 7 helpers. */
	CHECK(st.pool_wakes <= (uint64_t)nscans);
	CHECK_EQ(st.exec_rxq_total, (uint64_t)nscans);
	CHECK_EQ(st.exec_rxq_queued, 0u);

	/* Pre-buffer bytes on the client->daemon socket before delivering one VK_EXEC so
	 * FIONREAD observes queued backlog. */
	const uint8_t dummy[128] = {0};
	CHECK_EQ(write(a.sv[0], dummy, sizeof(dummy)), (ssize_t)sizeof(dummy));
	CHECK_EQ(pscan_exec(&a, ch, 0u, &sig), 0u);
	/* Drain the dummy bytes from the daemon side of the socketpair before teardown. */
	uint8_t drain[128];
	CHECK_EQ(read(a.sv[1], drain, sizeof(drain)), (ssize_t)sizeof(drain));

	macnvd_vk_get_mirror_stats(vk, &st);
	CHECK_EQ(st.exec_rxq_total, (uint64_t)nscans + 1u);
	CHECK_EQ(st.exec_rxq_queued, 1u);
	CHECK(st.exec_rxq_max_bytes >= sizeof(dummy));

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
	g_vk = saved_vk;
	macnvd_vk_destroy(vk);

	if (saved_copy) {
		setenv("MACNV_VK_MIRROR_WORKERS", saved_copy, 1);
		free(saved_copy);
	} else {
		unsetenv("MACNV_VK_MIRROR_WORKERS");
	}
}

/* Back-to-back multi-unit pool jobs, with and without brief pauses, must each copy exactly the
 * page dirtied before the scan: a job that finished early or a stale completion wakeup leaking
 * into the next job would lose or duplicate copied bytes, or hang the caller. */
static void mirror_pool_back_to_back_stress(const char *workers, uint32_t nscans)
{
	struct macnvd_vk_device *const saved_vk = g_vk;
	const char *saved = getenv("MACNV_VK_MIRROR_WORKERS");
	char *saved_copy = saved ? strdup(saved) : NULL;
	setenv("MACNV_VK_MIRROR_WORKERS", workers, 1);

	struct macnvd_vk_device *vk = NULL;
	CHECK_EQ(macnvd_vk_create(&g_mvk_ops, g_cuda, &vk), 0);
	g_vk = vk;

	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	/* 16 MiB = 4,096 pages = 8 dirty-scan units, enough for every helper count in play. */
	const uint64_t bo_sz = 16ull << 20;
	const size_t npages = (size_t)(bo_sz / MACNV_VK_PAGE_BYTES);
	struct macnv_vk_bo_alloc_resp br;
	memset(&br, 0, sizeof(br));
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, bo_sz, &br, NULL),
	         0);
	uint8_t *cpu = g_mvk.slabs[br.slab_id].base + br.slab_offset;
	struct macnv_vk_bind_op mop =
		op_map(br.bo_id, MACNV_VK_MIRROR_VA_START, bo_sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	uint64_t sig = 0;
	/* The first scan of a mapping hashes everything; settle it before counting. */
	(void)pscan_exec(&a, ch, MACNV_VK_PUSH_MIRROR_SYNC, &sig);
	uint64_t seed = 0x9e3779b97f4a7c15ull;
	for (uint32_t it = 0; it < nscans; it++) {
		const size_t pg = (size_t)(xorshift64(&seed) % npages);

		cpu[pg * MACNV_VK_PAGE_BYTES + (it % 4096u)] ^= (uint8_t)(1u + it % 255u);
		/* Mostly immediate back-to-back jobs (helpers spin), sometimes a pause long enough
		 * for helpers and the caller to park. */
		if (it % 211u == 210u)
			pscan_sleep_ms(3);
		CHECK_EQ(pscan_exec(&a, ch, MACNV_VK_PUSH_MIRROR_SYNC, &sig), 4096u);
	}

	struct macnvd_vk_mirror_stats st;
	macnvd_vk_get_mirror_stats(vk, &st);
	if (sysconf(_SC_NPROCESSORS_ONLN) > 1 && strcmp(workers, "1") != 0)
		CHECK(st.pool_jobs >= (uint64_t)nscans);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
	g_vk = saved_vk;
	macnvd_vk_destroy(vk);

	if (saved_copy) {
		setenv("MACNV_VK_MIRROR_WORKERS", saved_copy, 1);
		free(saved_copy);
	} else {
		unsetenv("MACNV_VK_MIRROR_WORKERS");
	}
}

#if defined(__APPLE__) && (defined(__SANITIZE_ADDRESS__) ||                                        \
                           (defined(__has_feature) && __has_feature(address_sanitizer)))
extern void macnvd_vk_test_set_pool_after_gen_hook(void (*fn)(uint32_t helper_idx, void *ctx),
                                                   void *ctx);

static void pool_stale_wake_delay_hook(uint32_t helper_idx, void *ctx)
{
	uint32_t *calls = (uint32_t *)ctx;

	if (helper_idx == 0u) {
		(*calls)++;
		/* Pause long enough for a spinning helper to pick up the new generation, finish
		 * the entire job, expire its spin window, and park (parked=true) waiting for the
		 * next job before the publisher executes exchange(&h->parked, false). */
		pscan_sleep_ms(3);
	}
}
#endif

/* Deterministic interleaving test for publisher preemption between h->gen++ and
 * exchange(&h->parked, false): helper must consume the delayed wake_sem token and re-park
 * instead of executing generation `seen` twice and double-counting done_helpers. */
static void test_mirror_pool_stale_wake_interleaving(void)
{
#if defined(__APPLE__) && (defined(__SANITIZE_ADDRESS__) ||                                        \
                           (defined(__has_feature) && __has_feature(address_sanitizer)))
	if (sysconf(_SC_NPROCESSORS_ONLN) <= 1)
		return;
	struct macnvd_vk_device *const saved_vk = g_vk;
	const char *saved = getenv("MACNV_VK_MIRROR_WORKERS");
	char *saved_copy = saved ? strdup(saved) : NULL;
	const char *const worker_modes[] = {"2", "4"};

	for (size_t m = 0; m < sizeof(worker_modes) / sizeof(worker_modes[0]); m++) {
		setenv("MACNV_VK_MIRROR_WORKERS", worker_modes[m], 1);
		struct macnvd_vk_device *vk = NULL;
		CHECK_EQ(macnvd_vk_create(&g_mvk_ops, g_cuda, &vk), 0);
		g_vk = vk;

		struct cl a;
		cl_open(&a);
		const uint32_t vm = dev_create(&a, NULL, NULL);
		const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

		const uint64_t bo_sz = 4ull << 20; /* 1,024 pages = 2+ units */
		struct macnv_vk_bo_alloc_resp br = {0};
		CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, bo_sz, &br,
		                  NULL),
		         0);
		uint8_t *cpu = g_mvk.slabs[br.slab_id].base + br.slab_offset;
		struct macnv_vk_bind_op mop = op_map(br.bo_id, MACNV_VK_MIRROR_VA_START, bo_sz, 0,
		                                     MACNV_VK_PTE_KIND_PITCH);
		CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

		uint64_t sig = 0;
		/* Prime burst_hot=true so helper 0 spins immediately after the warm-up job. */
		(void)pscan_exec(&a, ch, MACNV_VK_PUSH_MIRROR_SYNC, &sig);
		cpu[0] = 0x55;
		CHECK_EQ(pscan_exec(&a, ch, MACNV_VK_PUSH_MIRROR_SYNC, &sig), 4096u);

		uint32_t hook_calls = 0;
		macnvd_vk_test_set_pool_after_gen_hook(pool_stale_wake_delay_hook, &hook_calls);
		for (uint32_t it = 0; it < 8u; it++) {
			cpu[(size_t)(it + 1u) * MACNV_VK_PAGE_BYTES] = (uint8_t)(0x70u + it);
			CHECK_EQ(pscan_exec(&a, ch, MACNV_VK_PUSH_MIRROR_SYNC, &sig), 4096u);
		}
		macnvd_vk_test_set_pool_after_gen_hook(NULL, NULL);
		CHECK_EQ(hook_calls, 8u);

		/* Verify helper wakes normally for a post-hook job and tears down cleanly. */
		cpu[16u * MACNV_VK_PAGE_BYTES] = 0x99;
		CHECK_EQ(pscan_exec(&a, ch, MACNV_VK_PUSH_MIRROR_SYNC, &sig), 4096u);

		cl_close(&a);
		CHECK_EQ(mvk_live_total(), 0);
		g_vk = saved_vk;
		macnvd_vk_destroy(vk);
	}

	if (saved_copy) {
		setenv("MACNV_VK_MIRROR_WORKERS", saved_copy, 1);
		free(saved_copy);
	} else {
		unsetenv("MACNV_VK_MIRROR_WORKERS");
	}
#endif
}

static void test_mirror_pool_back_to_back_jobs_stress(void)
{
	mirror_pool_back_to_back_stress("2", 1500u);
	mirror_pool_back_to_back_stress("4", 1500u);
	mirror_pool_back_to_back_stress("8", 1500u);
}

/* A parallel diff scan with more dirty runs than one submit may carry falls back to a whole scan
 * and still commits every hash. */
static void test_mirror_parallel_dirty_overflow_falls_back_to_whole(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	/* 4,200 single-page mappings with a gap between them cannot coalesce: one run each. */
	const uint32_t nfrag = 4200u;
	struct macnv_vk_bo_alloc_resp br = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED,
	                  (uint64_t)nfrag * 4096u, &br, NULL),
	         0);
	uint8_t *host = g_mvk.slabs[br.slab_id].base + br.slab_offset;
	const uint64_t mva = MACNV_VK_MIRROR_VA_START + (8ull << 20);
	struct macnv_vk_bind_op fops[256];
	for (uint32_t base_i = 0; base_i < nfrag; base_i += 256u) {
		const uint32_t batch = nfrag - base_i > 256u ? 256u : nfrag - base_i;
		for (uint32_t j = 0; j < batch; j++) {
			const uint32_t idx = base_i + j;
			fops[j] = op_map(br.bo_id, mva + (uint64_t)idx * 8192u, 4096u,
			                 (uint64_t)idx * 4096u, MACNV_VK_PTE_KIND_PITCH);
		}
		CHECK_EQ(vm_bind(&a, vm, fops, batch, NULL, 0, NULL, 0), 0);
	}
	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};

	/* Change every page: 4,200 dirty runs, over the cap, so the diff scan becomes a whole one. */
	for (uint32_t i = 0; i < nfrag; i++)
		host[(size_t)i * 4096u + 9u] ^= 0x3c;
	struct macnvd_vk_mirror_stats s0 = {0}, s1 = {0};
	macnvd_vk_get_mirror_stats(g_vk, &s0);
	g_mvk.ring_cap = 1;
	const uint64_t bytes1 = g_mvk.total_mirror_bytes;
	const uint32_t req = exec_send(&a, 0, ch, &p_sync, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(g_mvk.last_nmirrors, 4096u);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.last_nmirrors, nfrag - 4096u);
	CHECK_EQ(g_mvk.total_mirror_bytes - bytes1, (uint64_t)nfrag * 4096u);
	mvk_gpu_retire();
	g_mvk.ring_cap = 0;
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.overflow_whole_scans, s0.overflow_whole_scans + 1u);

	/* Hashes were committed: the next scan is clean. */
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 0u);
	mvk_gpu_retire();

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static uint32_t count_substr(const char *haystack, const char *needle)
{
	uint32_t cnt = 0;
	const size_t nlen = strlen(needle);
	if (nlen == 0)
		return 0;
	for (const char *p = haystack; (p = strstr(p, needle)) != NULL; p += nlen)
		cnt++;
	return cnt;
}

static void test_vk_fault_diagnostics_journal(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t sync = sync_new(&a, vm, 0);

	/* 1. Map live VRAM, mirrored GART, temporary VRAM (unmapped + freed), and sparse. */
	const uint32_t vram_bo = bo_new(&a, vm, MACNV_VK_BO_VRAM, 2ull << 20);
	const uint64_t vram_va = VA(32);
	struct macnv_vk_bind_op b_vram =
		op_map(vram_bo, vram_va, 2ull << 20, 0, MACNV_VK_PTE_KIND_GENERIC);
	CHECK_EQ(vm_bind(&a, vm, &b_vram, 1, NULL, 0, NULL, 0), 0);

	struct macnv_vk_bo_alloc_resp mir_resp = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, 64ull << 10,
	                  &mir_resp, NULL),
	         0);
	uint8_t *mir_host = g_mvk.slabs[mir_resp.slab_id].base + mir_resp.slab_offset;
	const uint64_t canon_va = MACNV_VK_MIRROR_VA_START + (4ull << 20);
	struct macnv_vk_bind_op b_mir =
		op_map(mir_resp.bo_id, canon_va, 64ull << 10, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &b_mir, 1, NULL, 0, NULL, 0), 0);

	const uint32_t freed_bo = bo_new(&a, vm, MACNV_VK_BO_VRAM, 64ull << 10);
	const uint64_t freed_va = VA(48);
	struct macnv_vk_bind_op b_tmp =
		op_map(freed_bo, freed_va, 64ull << 10, 0, MACNV_VK_PTE_KIND_GENERIC);
	CHECK_EQ(vm_bind(&a, vm, &b_tmp, 1, NULL, 0, NULL, 0), 0);
	struct macnv_vk_bind_op u_tmp = op_plain(MACNV_VK_BIND_UNMAP, freed_va, 64ull << 10);
	CHECK_EQ(vm_bind(&a, vm, &u_tmp, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(id_op(&a, MACNV_OP_VK_BO_FREE, freed_bo), 0);

	struct macnv_vk_bind_op b_sp = op_plain(MACNV_VK_BIND_MAP_SPARSE, VA(64), 64ull << 10);
	CHECK_EQ(vm_bind(&a, vm, &b_sp, 1, NULL, 0, NULL, 0), 0);

	/* 2. Submit a mirror-sync exec and retire it so it is in the recent-exec ring. */
	mir_host[0] = 0x5a;
	struct macnv_vk_push p_mir = {
		.va = vram_va, .size_bytes = 128, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	CHECK_EQ(vk_exec(&a, ch, &p_mir, 1, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();

	/* 3. Unmap the mirrored GART range so a subsequent MIRROR_VRAM_ALIAS fault hits UNMAP. */
	struct macnv_vk_bind_op u_mir = op_plain(MACNV_VK_BIND_UNMAP, canon_va, 64ull << 10);
	CHECK_EQ(vm_bind(&a, vm, &u_mir, 1, NULL, 0, NULL, 0), 0);

	/* 4. Submit an exec signaling sync=1, leave it in flight, and inject a hardware fault. */
	struct macnv_vk_push p2 = {.va = vram_va + 256u, .size_bytes = 64, .flags = 0};
	struct macnv_vk_sync_op sig1 = {.sync_id = sync, .value = 1};
	CHECK_EQ(vk_exec(&a, ch, &p2, 1, NULL, 0, &sig1, 1), 0);
	CHECK(g_mvk.nsubs == 1);

	const uint64_t alias_fault_va = canon_va + MACNV_VK_MIRROR_VA_OFFSET + 0x1234ull;
	const uint64_t live_vram_fault_va = vram_va + 0x5678ull;
	memset(&g_mvk.fault_info, 0, sizeof(g_mvk.fault_info));
	g_mvk.has_fault_info = true;
	g_mvk.fault_info.valid = 1;
	g_mvk.fault_info.rm_channel = 0xcf000010u;
	g_mvk.fault_info.engine_mask = MACNV_VK_ENGINE_ALL;
	g_mvk.fault_info.notifier_info32 = 0x1fu;
	g_mvk.fault_info.notifier_info16 = 0x2u;
	g_mvk.fault_info.fence_seq = 2;
	g_mvk.fault_info.retired_seq = 1;
	g_mvk.fault_info.rc_have = 1;
	g_mvk.fault_info.rc_chid = 4;
	g_mvk.fault_info.rc_engine_type = 0x1u;
	g_mvk.fault_info.rc_scope = 1;
	g_mvk.fault_info.mmu_fault_valid = 1;
	g_mvk.fault_info.mmu_fault_word = 0xdeadbeefu;
	g_mvk.fault_info.mmu_count = 2;
	g_mvk.fault_info.mmu_entries[0] =
		(struct macnvd_vk_fault_entry){.va = alias_fault_va,
	                                       .fault_type = 0x2u,
	                                       .access_type = MACNVD_VK_FAULT_ACCESS_UNKNOWN};
	g_mvk.fault_info.mmu_entries[1] = (struct macnvd_vk_fault_entry){
		.va = live_vram_fault_va, .fault_type = 0xbu, .access_type = 0x1u};
	g_mvk.fault_info.sm_error_count = 1;
	g_mvk.fault_info.sm_id = 3;
	g_mvk.fault_info.sm_global_esr = 0x400u;
	g_mvk.fault_info.sm_warp_esr = 0x10u;
	g_mvk.fault_info.sm_warp_pc = 0x10004000ull;
	g_mvk.fault_info.sm_esr_addr = freed_va + 0x100ull;

	g_mvk.subs[0].ch->faulted = true;

	/* Redirect stderr into a pipe and trigger two vm_is_faulted() evaluations. */
	int pfd[2];
	CHECK_EQ(pipe(pfd), 0);
	fflush(stderr);
	int saved_stderr = dup(STDERR_FILENO);
	CHECK(saved_stderr >= 0);
	CHECK(dup2(pfd[1], STDERR_FILENO) >= 0);
	close(pfd[1]);

	const uint32_t wreq1 = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &sig1, 1);
	CHECK_EQ(cl_recv(&a, wreq1, MACNV_OP_VK_SYNC_WAIT, NULL, 0, NULL, NULL), -MACNV_LX_EIO);

	/* Second faulted wait + tick past throttle must NOT duplicate the dump. */
	const uint32_t wreq2 = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &sig1, 1);
	CHECK_EQ(cl_recv(&a, wreq2, MACNV_OP_VK_SYNC_WAIT, NULL, 0, NULL, NULL), -MACNV_LX_EIO);

	/* Also submit on the faulted channel (-EIO path): still no duplicate dump. */
	CHECK_EQ(vk_exec(&a, ch, &p2, 1, NULL, 0, NULL, 0), -MACNV_LX_EIO);

	fflush(stderr);
	CHECK(dup2(saved_stderr, STDERR_FILENO) >= 0);
	close(saved_stderr);

	char outbuf[16384];
	ssize_t nread = read(pfd[0], outbuf, sizeof(outbuf) - 1u);
	close(pfd[0]);
	CHECK(nread > 0);
	outbuf[nread] = '\0';

	CHECK(strstr(outbuf, "[macnvd-vk] FAULT") != NULL);
	CHECK(strstr(outbuf, "chid=4 rc_engine=0x1 rc_scope=1") != NULL);
	CHECK(strstr(outbuf, "access=n/a") != NULL);
	CHECK(strstr(outbuf, "MIRROR_VRAM_ALIAS") != NULL);
	CHECK(strstr(outbuf, "canonical=") != NULL);
	CHECK(strstr(outbuf, "UNMAP") != NULL);
	CHECK(strstr(outbuf, "LIVE RANGE") != NULL);
	CHECK(strstr(outbuf, "MAP_SPARSE") != NULL);
	CHECK(strstr(outbuf, "BO_FREE") != NULL);
	CHECK(strstr(outbuf, "exec:") != NULL);
	CHECK(strstr(outbuf, "sm_esr_addr") != NULL);
	CHECK_EQ(count_substr(outbuf, "[macnvd-vk] FAULT vm="), 1u);

	g_mvk.has_fault_info = false;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);

	/* 5. Verify submit_exec() returning -EIO triggers immediate fault dump before disconnect. */
	struct cl b;
	cl_open(&b);
	const uint32_t vm2 = dev_create(&b, NULL, NULL);
	const uint32_t ch2 = chan_new(&b, vm2, MACNV_VK_ENGINE_ALL);
	struct macnv_vk_push p_b = {.va = VA(16), .size_bytes = 64, .flags = 0};
	CHECK_EQ(vk_exec(&b, ch2, &p_b, 1, NULL, 0, NULL, 0), 0);
	CHECK(g_mvk.nsubs == 1);
	g_mvk.subs[0].ch->faulted = true;

	int pfd2[2];
	CHECK_EQ(pipe(pfd2), 0);
	fflush(stderr);
	int saved2 = dup(STDERR_FILENO);
	CHECK(saved2 >= 0);
	CHECK(dup2(pfd2[1], STDERR_FILENO) >= 0);
	close(pfd2[1]);

	CHECK_EQ(vk_exec(&b, ch2, &p_b, 1, NULL, 0, NULL, 0), -MACNV_LX_EIO);

	fflush(stderr);
	CHECK(dup2(saved2, STDERR_FILENO) >= 0);
	close(saved2);

	char outbuf2[4096];
	ssize_t nread2 = read(pfd2[0], outbuf2, sizeof(outbuf2) - 1u);
	close(pfd2[0]);
	CHECK(nread2 > 0);
	outbuf2[nread2] = '\0';
	CHECK_EQ(count_substr(outbuf2, "[macnvd-vk] FAULT vm="), 1u);

	cl_close(&b);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_vk_fault_journal_boundaries_and_wraparound(void)
{
	/* 1. journal_entry_near_va() / macnvd_vk_va_range_near() boundary and overflow checks. */
	CHECK(!macnvd_vk_va_range_near(0ull, 0ull, 0ull));
	CHECK(!macnvd_vk_va_range_near(UINT64_MAX, 0ull, UINT64_MAX));
	CHECK(!macnvd_vk_va_range_near(0x100000ull, 0ull, 0x100000ull));

	/* va == 0: window is [0, 0x10000]. */
	CHECK(macnvd_vk_va_range_near(0ull, 0x1000ull, 0ull));
	CHECK(macnvd_vk_va_range_near(0x10000ull, 0x1000ull, 0ull));
	CHECK(!macnvd_vk_va_range_near(0x10001ull, 0x1000ull, 0ull));

	/* va == UINT64_MAX: window is [UINT64_MAX - 0x10000, UINT64_MAX]. */
	CHECK(macnvd_vk_va_range_near(UINT64_MAX - 0x10000ull, 0x1000ull, UINT64_MAX));
	CHECK(macnvd_vk_va_range_near(UINT64_MAX - 0x20000ull, 0x10000ull, UINT64_MAX));
	CHECK(!macnvd_vk_va_range_near(UINT64_MAX - 0x20000ull, 0xffffull, UINT64_MAX));
	CHECK(!macnvd_vk_va_range_near(0ull, 0x1000ull, UINT64_MAX));

	/* va + size near/at UINT64_MAX overflow must saturate, never wrap to 0. */
	CHECK(macnvd_vk_va_range_near(UINT64_MAX - 0x1000ull, 0x4000ull, UINT64_MAX));
	CHECK(macnvd_vk_va_range_near(UINT64_MAX - 0x1000ull, 0x4000ull, UINT64_MAX - 0x11000ull));
	CHECK(!macnvd_vk_va_range_near(UINT64_MAX - 0x1000ull, 0x4000ull, 0ull));
	CHECK(!macnvd_vk_va_range_near(UINT64_MAX - 0x1000ull, 0x4000ull, 0x1000ull));

	/* Mid-range exact +/- 64 KiB boundary. */
	CHECK(macnvd_vk_va_range_near(0x100000ull, 0x1000ull, 0x0f0000ull));
	CHECK(!macnvd_vk_va_range_near(0x100000ull, 0x1000ull, 0x0effffull));
	CHECK(macnvd_vk_va_range_near(0x100000ull, 0x1000ull, 0x111000ull));
	CHECK(!macnvd_vk_va_range_near(0x100000ull, 0x1000ull, 0x111001ull));

	/* 2. End-to-end VA journal (>256 entries) and exec journal (>64 entries) wraparound
	 * plus boundary fault VAs (0 and UINT64_MAX). */
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t sync = sync_new(&a, vm, 0);
	const uint32_t bo = bo_new(&a, vm, MACNV_VK_BO_VRAM, 0x1000ull);

	/* Record 270 VA ops (> 256 cap): op #1 at early_va is evicted, op #270 at late_va stays. */
	const uint64_t early_va = VA(32);
	const uint64_t mid_va = VA(64);
	const uint64_t late_va = VA(96);
	struct macnv_vk_bind_op b_early =
		op_map(bo, early_va, 0x1000ull, 0, MACNV_VK_PTE_KIND_GENERIC);
	CHECK_EQ(vm_bind(&a, vm, &b_early, 1, NULL, 0, NULL, 0), 0); /* seq 1 */

	struct macnv_vk_bind_op b_mid = op_map(bo, mid_va, 0x1000ull, 0, MACNV_VK_PTE_KIND_GENERIC);
	struct macnv_vk_bind_op u_mid = op_plain(MACNV_VK_BIND_UNMAP, mid_va, 0x1000ull);
	for (uint32_t i = 0; i < 134u; i++) {
		CHECK_EQ(vm_bind(&a, vm, &b_mid, 1, NULL, 0, NULL, 0), 0);
		CHECK_EQ(vm_bind(&a, vm, &u_mid, 1, NULL, 0, NULL, 0), 0);
	} /* seq 2..269 */

	struct macnv_vk_bind_op b_late =
		op_map(bo, late_va, 0x1000ull, 0, MACNV_VK_PTE_KIND_GENERIC);
	CHECK_EQ(vm_bind(&a, vm, &b_late, 1, NULL, 0, NULL, 0), 0); /* seq 270 */

	/* Record 72 execs (> 64 cap): exec #1..8 are evicted, exec #9..72 stay. */
	struct macnv_vk_push p = {.va = late_va, .size_bytes = 64, .flags = 0};
	for (uint32_t i = 0; i < 71u; i++) {
		CHECK_EQ(vk_exec(&a, ch, &p, 1, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
	}
	struct macnv_vk_sync_op sig1 = {.sync_id = sync, .value = 1};
	CHECK_EQ(vk_exec(&a, ch, &p, 1, NULL, 0, &sig1, 1), 0); /* exec seq 72 */
	CHECK_EQ(g_mvk.nsubs, 1);

	memset(&g_mvk.fault_info, 0, sizeof(g_mvk.fault_info));
	g_mvk.has_fault_info = true;
	g_mvk.fault_info.valid = 1;
	g_mvk.fault_info.rm_channel = 0xcf000020u;
	g_mvk.fault_info.engine_mask = MACNV_VK_ENGINE_ALL;
	g_mvk.fault_info.notifier_info32 = 0x1fu;
	g_mvk.fault_info.mmu_fault_valid = 1;
	g_mvk.fault_info.mmu_count = 4;
	g_mvk.fault_info.mmu_entries[0] =
		(struct macnvd_vk_fault_entry){.va = 0ull, .fault_type = 0x2u, .access_type = 0x0u};
	g_mvk.fault_info.mmu_entries[1] = (struct macnvd_vk_fault_entry){
		.va = UINT64_MAX, .fault_type = 0x2u, .access_type = 0x0u};
	g_mvk.fault_info.mmu_entries[2] = (struct macnvd_vk_fault_entry){
		.va = early_va + 0x100ull, .fault_type = 0x2u, .access_type = 0x0u};
	g_mvk.fault_info.mmu_entries[3] = (struct macnvd_vk_fault_entry){
		.va = late_va + 0x100ull, .fault_type = 0x2u, .access_type = 0x0u};
	g_mvk.subs[0].ch->faulted = true;

	int pfd[2];
	CHECK_EQ(pipe(pfd), 0);
	fflush(stderr);
	int saved_stderr = dup(STDERR_FILENO);
	CHECK(saved_stderr >= 0);
	CHECK(dup2(pfd[1], STDERR_FILENO) >= 0);
	close(pfd[1]);

	const uint32_t wreq = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &sig1, 1);
	CHECK_EQ(cl_recv(&a, wreq, MACNV_OP_VK_SYNC_WAIT, NULL, 0, NULL, NULL), -MACNV_LX_EIO);

	fflush(stderr);
	CHECK(dup2(saved_stderr, STDERR_FILENO) >= 0);
	close(saved_stderr);

	char outbuf[32768];
	size_t total_read = 0;
	for (;;) {
		ssize_t n = read(pfd[0], outbuf + total_read, sizeof(outbuf) - 1u - total_read);
		if (n <= 0)
			break;
		total_read += (size_t)n;
		if (total_read >= sizeof(outbuf) - 1u)
			break;
	}
	close(pfd[0]);
	CHECK(total_read > 0);
	outbuf[total_read] = '\0';

	/* %#018llx omits the 0x prefix for zero, printing 18 zeros. */
	CHECK(strstr(outbuf, "va=000000000000000000") != NULL);
	CHECK(strstr(outbuf, "va=0xffffffffffffffff") != NULL);
	CHECK(strstr(outbuf, "recent VA ops (16 of 270 total, newest-first):") != NULL);
	CHECK(strstr(outbuf, "va: seq=270 ") != NULL);
	CHECK(strstr(outbuf, "va: seq=255 ") != NULL);
	CHECK(strstr(outbuf, "va: seq=254 ") == NULL);
	/* seq=1 (early_va) was evicted by >256 wraparound; seq=270 (late_va) matched. */
	CHECK(strstr(outbuf, "match#1: seq=1 ") == NULL);
	CHECK(strstr(outbuf, "match#1: seq=270 ") != NULL);
	CHECK(strstr(outbuf, "recent execs (16 of 72 total, newest-first):") != NULL);
	CHECK(strstr(outbuf, "exec: seq=72 ") != NULL);
	CHECK(strstr(outbuf, "exec: seq=57 ") != NULL);
	CHECK(strstr(outbuf, "exec: seq=56 ") == NULL);
	CHECK(strstr(outbuf, "exec: seq=1 ") == NULL);

	g_mvk.has_fault_info = false;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void ranged_drain_aba_case(uint32_t npages_a, uint32_t npages_b)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

	const uint64_t sz_a = (uint64_t)npages_a * 4096u;
	const uint64_t sz_b = (uint64_t)npages_b * 4096u;
	struct macnv_vk_bo_alloc_resp ba = {0}, bb = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz_a, &ba, NULL),
	         0);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz_b, &bb, NULL),
	         0);

	const uint64_t va_a = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	const uint64_t va_b = MACNV_VK_MIRROR_VA_START + (64ull << 20);
	struct macnv_vk_bind_op mops[2] = {
		op_map(ba.bo_id, va_a, sz_a, 0, MACNV_VK_PTE_KIND_PITCH),
		op_map(bb.bo_id, va_b, sz_b, 0, MACNV_VK_PTE_KIND_PITCH),
	};
	CHECK_EQ(vm_bind(&a, vm, mops, 2, NULL, 0, NULL, 0), 0);

	const struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	const struct macnv_vk_push p_drain = {
		.va = VA(16),
		.size_bytes = 64,
		.flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN,
	};

	struct macnvd_vk_mirror_stats s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0};
	macnvd_vk_get_mirror_stats(g_vk, &s0);

	/* Ranged drain covering only BO A copies only BO A, leaving BO B invalidated. */
	struct macnv_vk_push drain_a[2] = {
		{.va = va_a, .size_bytes = (uint32_t)sz_a, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_drain,
	};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, drain_a, 2, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.drain_execs, s0.drain_execs + 1u);
	CHECK_EQ(s1.drain_ranged_scans, s0.drain_ranged_scans + 1u);
	CHECK_EQ(s1.drain_whole_scans, s0.drain_whole_scans);
	CHECK_EQ(s1.copied_bytes, s0.copied_bytes + sz_a);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_a);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)sz_a);

	/* Non-drain diff scan on BO A with unchanged bytes copies nothing (hash_valid == 1). */
	struct macnv_vk_push sync_a[2] = {
		{.va = va_a, .size_bytes = (uint32_t)sz_a, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, sync_a, 2, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();
	CHECK_EQ(g_mvk.last_nmirrors, 0u);

	/* Non-drain diff scan touching BO B with UNCHANGED host bytes (hash-ABA) MUST still
	 * force-copy all of BO B because the ranged drain invalidated its hash_valid bits. */
	struct macnv_vk_push sync_b[2] = {
		{.va = va_b, .size_bytes = (uint32_t)sz_b, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, sync_b, 2, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();
	macnvd_vk_get_mirror_stats(g_vk, &s2);
	CHECK_EQ(s2.copied_bytes, s1.copied_bytes + sz_b);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_b);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)sz_b);

	/* Second non-drain diff scan on BO B with no changes copies 0 bytes (hash_valid == 1). */
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, sync_b, 2, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();
	macnvd_vk_get_mirror_stats(g_vk, &s3);
	CHECK_EQ(s3.copied_bytes, s2.copied_bytes);
	CHECK_EQ(g_mvk.last_nmirrors, 0u);

	/* Partial-BO ranged drain: draining only the first 4 pages of BO A leaves the remaining
	 * pages of BO A invalidated so a subsequent ABA diff scan force-copies only the tail. */
	const uint64_t head_sz = 4u * 4096u;
	const uint64_t tail_sz = sz_a - head_sz;
	struct macnv_vk_push drain_head[2] = {
		{.va = va_a, .size_bytes = (uint32_t)head_sz, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_drain,
	};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, drain_head, 2, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_a);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)head_sz);

	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, sync_a, 2, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_a + head_sz);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)tail_sz);

	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch, sync_a, 2, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();
	CHECK_EQ(g_mvk.last_nmirrors, 0u);

	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_mirror_ranged_drain_and_lazy_hash_valid(void)
{
	/* (a) Small BOs (< 1024 pages, serial path) and large BOs (>= 1024 pages, parallel pool,
	 * including a non-64-page-multiple size to exercise tail bitmask words). */
	ranged_drain_aba_case(16u, 16u);
	ranged_drain_aba_case(1030u, 1030u);

	/* (b) Unmap BO B -> ranged drain on BO A -> remap BO B -> ABA diff scan on BO B must
	 * still force-copy BO B via mirror_drain_gen invalidation in mirrors_add(). */
	{
		struct cl a;
		cl_open(&a);
		const uint32_t vm = dev_create(&a, NULL, NULL);
		const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

		const uint64_t sz = 16u * 4096u;
		struct macnv_vk_bo_alloc_resp ba = {0}, bb = {0};
		CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &ba,
		                  NULL),
		         0);
		CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &bb,
		                  NULL),
		         0);

		const uint64_t va_a = MACNV_VK_MIRROR_VA_START + (16ull << 20);
		const uint64_t va_b = MACNV_VK_MIRROR_VA_START + (32ull << 20);
		struct macnv_vk_bind_op mops[2] = {
			op_map(ba.bo_id, va_a, sz, 0, MACNV_VK_PTE_KIND_PITCH),
			op_map(bb.bo_id, va_b, sz, 0, MACNV_VK_PTE_KIND_PITCH),
		};
		CHECK_EQ(vm_bind(&a, vm, mops, 2, NULL, 0, NULL, 0), 0);

		struct macnv_vk_bind_op unmap_b = op_plain(MACNV_VK_BIND_UNMAP, va_b, sz);
		CHECK_EQ(vm_bind(&a, vm, &unmap_b, 1, NULL, 0, NULL, 0), 0);

		struct macnv_vk_push drain_a[2] = {
			{.va = va_a,
		         .size_bytes = (uint32_t)sz,
		         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
			{.va = VA(16),
		         .size_bytes = 64,
		         .flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN},
		};
		g_mvk.last_nmirrors = 0;
		CHECK_EQ(vk_exec(&a, ch, drain_a, 2, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
		CHECK_EQ(g_mvk.last_nmirrors, 1u);
		CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_a);

		/* Remap BO B at a new VA after the drain; its stale hash_valid must be cleared. */
		const uint64_t va_b2 = MACNV_VK_MIRROR_VA_START + (48ull << 20);
		struct macnv_vk_bind_op remap_b =
			op_map(bb.bo_id, va_b2, sz, 0, MACNV_VK_PTE_KIND_PITCH);
		CHECK_EQ(vm_bind(&a, vm, &remap_b, 1, NULL, 0, NULL, 0), 0);

		struct macnv_vk_push sync_b[2] = {
			{.va = va_b2,
		         .size_bytes = (uint32_t)sz,
		         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
			{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
		};
		g_mvk.last_nmirrors = 0;
		CHECK_EQ(vk_exec(&a, ch, sync_b, 2, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
		CHECK_EQ(g_mvk.last_nmirrors, 1u);
		CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_b2);
		CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)sz);

		g_mvk.last_nmirrors = 0;
		CHECK_EQ(vk_exec(&a, ch, sync_b, 2, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
		CHECK_EQ(g_mvk.last_nmirrors, 0u);

		cl_close(&a);
		CHECK_EQ(mvk_live_total(), 0);
	}

	/* (c) Ranged drain -EAGAIN retries: first chan_idle busy, then submit_mirrors ring full
	 * (-EAGAIN). Retry succeeds cleanly and preserves ABA protection on untouched BO B. */
	{
		struct cl a;
		cl_open(&a);
		const uint32_t vm = dev_create(&a, NULL, NULL);
		const uint32_t ch1 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
		const uint32_t ch2 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

		const uint64_t sz = 16u * 4096u;
		struct macnv_vk_bo_alloc_resp ba = {0}, bb = {0};
		CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &ba,
		                  NULL),
		         0);
		CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &bb,
		                  NULL),
		         0);
		const uint64_t va_a = MACNV_VK_MIRROR_VA_START + (16ull << 20);
		const uint64_t va_b = MACNV_VK_MIRROR_VA_START + (32ull << 20);
		struct macnv_vk_bind_op mops[2] = {
			op_map(ba.bo_id, va_a, sz, 0, MACNV_VK_PTE_KIND_PITCH),
			op_map(bb.bo_id, va_b, sz, 0, MACNV_VK_PTE_KIND_PITCH),
		};
		CHECK_EQ(vm_bind(&a, vm, mops, 2, NULL, 0, NULL, 0), 0);

		/* Make sibling ch1 busy on a gate so ranged drain on ch2 defers at chan_idle. */
		const uint32_t gate = sync_new(&a, vm, 0);
		(void)exec_stuck(&a, ch1, gate);

		struct macnv_vk_push drain_a[2] = {
			{.va = va_a,
		         .size_bytes = (uint32_t)sz,
		         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
			{.va = VA(16),
		         .size_bytes = 64,
		         .flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN},
		};
		const uint32_t dreq = exec_send(&a, 0, ch2, drain_a, 2, NULL, 0, NULL, 0);
		CHECK(!readable(&a));

		/* Retire ch1, but inject one -EAGAIN on submit_mirrors. */
		CHECK_EQ(sync_signal(&a, gate, 1), 0);
		mvk_gpu_retire();
		g_mvk.fail_submit = -MACNV_LX_EAGAIN;
		macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
		CHECK(!readable(&a)); /* still queued after submit_mirrors -EAGAIN */

		/* Next tick succeeds, copying only BO A. */
		g_mvk.last_nmirrors = 0;
		macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
		CHECK_EQ(cl_recv(&a, dreq, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
		mvk_gpu_retire();
		CHECK_EQ(g_mvk.last_nmirrors, 1u);
		CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_a);
		CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)sz);

		/* Untouched BO B still has hash_valid == 0 -> ABA diff scan force-copies BO B. */
		struct macnv_vk_push sync_b[2] = {
			{.va = va_b,
		         .size_bytes = (uint32_t)sz,
		         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
			{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
		};
		g_mvk.last_nmirrors = 0;
		CHECK_EQ(vk_exec(&a, ch2, sync_b, 2, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
		CHECK_EQ(g_mvk.last_nmirrors, 1u);
		CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_b);
		CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)sz);

		cl_close(&a);
		CHECK_EQ(mvk_live_total(), 0);
	}

	/* (d) Ranged drain whose requested range intersects NO mirrored mapping (scan_n == 0)
	 * copies 0 bytes yet still invalidates hash_valid on BO A and BO B. */
	{
		struct cl a;
		cl_open(&a);
		const uint32_t vm = dev_create(&a, NULL, NULL);
		const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

		const uint64_t sz = 16u * 4096u;
		struct macnv_vk_bo_alloc_resp ba = {0}, bb = {0};
		CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &ba,
		                  NULL),
		         0);
		CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &bb,
		                  NULL),
		         0);
		const uint64_t va_a = MACNV_VK_MIRROR_VA_START + (16ull << 20);
		const uint64_t va_b = MACNV_VK_MIRROR_VA_START + (32ull << 20);
		const uint64_t va_unmapped = MACNV_VK_MIRROR_VA_START + (96ull << 20);
		struct macnv_vk_bind_op mops[2] = {
			op_map(ba.bo_id, va_a, sz, 0, MACNV_VK_PTE_KIND_PITCH),
			op_map(bb.bo_id, va_b, sz, 0, MACNV_VK_PTE_KIND_PITCH),
		};
		CHECK_EQ(vm_bind(&a, vm, mops, 2, NULL, 0, NULL, 0), 0);

		struct macnvd_vk_mirror_stats s0 = {0}, s1 = {0};
		macnvd_vk_get_mirror_stats(g_vk, &s0);

		struct macnv_vk_push drain_miss[2] = {
			{.va = va_unmapped,
		         .size_bytes = (uint32_t)sz,
		         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
			{.va = VA(16),
		         .size_bytes = 64,
		         .flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN},
		};
		g_mvk.last_nmirrors = 0;
		CHECK_EQ(vk_exec(&a, ch, drain_miss, 2, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
		macnvd_vk_get_mirror_stats(g_vk, &s1);
		CHECK_EQ(g_mvk.last_nmirrors, 0u);
		CHECK_EQ(s1.drain_execs, s0.drain_execs + 1u);
		CHECK_EQ(s1.drain_ranged_scans, s0.drain_ranged_scans);
		CHECK_EQ(s1.drain_whole_scans, s0.drain_whole_scans);
		CHECK_EQ(s1.copied_bytes, s0.copied_bytes);

		/* Subsequent ABA diff scans on BO A and BO B must both force-copy. */
		struct macnv_vk_push sync_a[2] = {
			{.va = va_a,
		         .size_bytes = (uint32_t)sz,
		         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
			{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
		};
		g_mvk.last_nmirrors = 0;
		CHECK_EQ(vk_exec(&a, ch, sync_a, 2, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
		CHECK_EQ(g_mvk.last_nmirrors, 1u);
		CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_a);
		CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)sz);

		struct macnv_vk_push sync_b[2] = {
			{.va = va_b,
		         .size_bytes = (uint32_t)sz,
		         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
			{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
		};
		g_mvk.last_nmirrors = 0;
		CHECK_EQ(vk_exec(&a, ch, sync_b, 2, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
		CHECK_EQ(g_mvk.last_nmirrors, 1u);
		CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_b);
		CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)sz);

		cl_close(&a);
		CHECK_EQ(mvk_live_total(), 0);
	}

	/* (e) Unmap the ONLY mirrored BO on a VM (vm->nmirrors == 0) -> MIRROR_DRAIN submit ->
	 * remap BO B -> non-drain ABA diff scan on BO B must still force-copy BO B via
	 * mirror_drain_gen bump on the nmirrors == 0 early return. */
	{
		struct cl a;
		cl_open(&a);
		const uint32_t vm = dev_create(&a, NULL, NULL);
		const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);

		const uint64_t sz = 16u * 4096u;
		struct macnv_vk_bo_alloc_resp bb = {0};
		CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &bb,
		                  NULL),
		         0);

		const uint64_t va_b = MACNV_VK_MIRROR_VA_START + (16ull << 20);
		struct macnv_vk_bind_op map_b =
			op_map(bb.bo_id, va_b, sz, 0, MACNV_VK_PTE_KIND_PITCH);
		CHECK_EQ(vm_bind(&a, vm, &map_b, 1, NULL, 0, NULL, 0), 0);

		struct macnv_vk_bind_op unmap_b = op_plain(MACNV_VK_BIND_UNMAP, va_b, sz);
		CHECK_EQ(vm_bind(&a, vm, &unmap_b, 1, NULL, 0, NULL, 0), 0);

		struct macnv_vk_push drain_empty = {
			.va = VA(16),
			.size_bytes = 64,
			.flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN,
		};
		g_mvk.last_nmirrors = 0;
		CHECK_EQ(vk_exec(&a, ch, &drain_empty, 1, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
		CHECK_EQ(g_mvk.last_nmirrors, 0u);

		const uint64_t va_b2 = MACNV_VK_MIRROR_VA_START + (32ull << 20);
		struct macnv_vk_bind_op remap_b =
			op_map(bb.bo_id, va_b2, sz, 0, MACNV_VK_PTE_KIND_PITCH);
		CHECK_EQ(vm_bind(&a, vm, &remap_b, 1, NULL, 0, NULL, 0), 0);

		struct macnv_vk_push sync_b[2] = {
			{.va = va_b2,
		         .size_bytes = (uint32_t)sz,
		         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
			{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
		};
		g_mvk.last_nmirrors = 0;
		CHECK_EQ(vk_exec(&a, ch, sync_b, 2, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
		CHECK_EQ(g_mvk.last_nmirrors, 1u);
		CHECK_EQ(g_mvk.last_mirrors[0].src_va, va_b2);
		CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)sz);

		g_mvk.last_nmirrors = 0;
		CHECK_EQ(vk_exec(&a, ch, sync_b, 2, NULL, 0, NULL, 0), 0);
		mvk_gpu_retire();
		CHECK_EQ(g_mvk.last_nmirrors, 0u);

		cl_close(&a);
		CHECK_EQ(mvk_live_total(), 0);
	}
}

static void test_mirror_pin_max_fence_and_partial_retire(void)
{
	struct cl a;
	cl_open(&a);
	g_mvk.gpu_auto = 0;

	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint64_t sz = 16u * 4096u;
	struct macnv_vk_bo_alloc_resp b1 = {0}, b2 = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &b1, NULL), 0);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &b2, NULL), 0);
	uint8_t *h1 = g_mvk.slabs[b1.slab_id].base + b1.slab_offset;
	uint8_t *h2 = g_mvk.slabs[b2.slab_id].base + b2.slab_offset;

	const uint64_t va1 = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	const uint64_t va2 = MACNV_VK_MIRROR_VA_START + (32ull << 20);
	struct macnv_vk_bind_op mops[2] = {
		op_map(b1.bo_id, va1, sz, 0, MACNV_VK_PTE_KIND_PITCH),
		op_map(b2.bo_id, va2, sz, 0, MACNV_VK_PTE_KIND_PITCH),
	};
	CHECK_EQ(vm_bind(&a, vm, mops, 2, NULL, 0, NULL, 0), 0);

	const struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64u, .flags = MACNV_VK_PUSH_MIRROR_SYNC};

	/* Exec 1 (seq=1): dirty bo1 only -> bo1 pinned at seq=1. */
	h1[0] = 0x11;
	struct macnv_vk_push e1[2] = {
		{.va = va1, .size_bytes = (uint32_t)sz, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	CHECK_EQ(vk_exec(&a, ch, e1, 2, NULL, 0, NULL, 0), 0);

	/* Exec 2 (seq=2): dirty bo1 + bo2 -> deduplicated bo1 pin MUST advance to seq=2! */
	h1[0] = 0x22;
	h2[0] = 0x33;
	struct macnv_vk_push e2[3] = {
		{.va = va1, .size_bytes = (uint32_t)sz, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = va2, .size_bytes = (uint32_t)sz, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	CHECK_EQ(vk_exec(&a, ch, e2, 3, NULL, 0, NULL, 0), 0);

	/* Exec 3 (seq=3): dirty bo2 only -> bo2 pin advances to seq=3; bo1 remains at seq=2. */
	h2[0] = 0x44;
	struct macnv_vk_push e3[2] = {
		{.va = va2, .size_bytes = (uint32_t)sz, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	CHECK_EQ(vk_exec(&a, ch, e3, 2, NULL, 0, NULL, 0), 0);

	/* Queue unmap of bo1: must defer while bo1's seq=2 copy is still in flight. */
	struct macnv_vk_bind_op unmap1 = op_plain(MACNV_VK_BIND_UNMAP, va1, sz);
	const uint32_t bid = bind_send(&a, vm, &unmap1, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));

	/* Retire ONLY exec 1 (seq=1): bo1 must STAY pinned because exec 2 (seq=2) still uses it! */
	CHECK(mvk_gpu_retire_one(NULL));
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(!readable(&a));

	/* Retire ONLY exec 2 (seq=2): channel is STILL busy (exec 3 seq=3 in flight!), yet bo1's
	 * pin must release and allow unmap1 + BO_FREE(bo1) to complete without chan_idle()! */
	CHECK(mvk_gpu_retire_one(NULL));
	CHECK_EQ(g_mvk.nsubs, 1); /* exec 3 still in flight */
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(readable(&a));
	CHECK_EQ(cl_recv(&a, bid, MACNV_OP_VK_VM_BIND, NULL, 0, NULL, NULL), 0);
	struct macnv_vk_id_req fq = {.id = b1.bo_id};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_BO_FREE, &fq, sizeof(fq), NULL, 0), 0);

	/* Retire exec 3 and confirm clean teardown. */
	CHECK(mvk_gpu_retire_one(NULL));
	CHECK_EQ(g_mvk.nsubs, 0);
	g_mvk.gpu_auto = 1;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_other_mirror_busy_preserves_ranged_scope(void)
{
	struct cl a;
	cl_open(&a);
	g_mvk.gpu_auto = 0;

	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch1 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t ch2 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint64_t sz = 16u * 4096u;
	struct macnv_vk_bo_alloc_resp b1 = {0}, b2 = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &b1, NULL), 0);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &b2, NULL), 0);
	uint8_t *h1 = g_mvk.slabs[b1.slab_id].base + b1.slab_offset;

	const uint64_t va1 = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	const uint64_t va2 = MACNV_VK_MIRROR_VA_START + (32ull << 20);
	struct macnv_vk_bind_op mops[2] = {
		op_map(b1.bo_id, va1, sz, 0, MACNV_VK_PTE_KIND_PITCH),
		op_map(b2.bo_id, va2, sz, 0, MACNV_VK_PTE_KIND_PITCH),
	};
	CHECK_EQ(vm_bind(&a, vm, mops, 2, NULL, 0, NULL, 0), 0);

	const struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64u, .flags = MACNV_VK_PUSH_MIRROR_SYNC};

	/* ch1 submits mirror copy on bo1 and stays unretired (ch1->mirror_inflight == true). */
	h1[0] = 0x77;
	struct macnv_vk_push e1[2] = {
		{.va = va1, .size_bytes = (uint32_t)sz, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	CHECK_EQ(vk_exec(&a, ch1, e1, 2, NULL, 0, NULL, 0), 0);

	/* ch2 submits MIRROR_SYNC with MIRROR_RANGE(bo2) while ch1 is busy: must force-copy ONLY
	 * bo2 (requested scope preserved), never bo1! */
	struct macnvd_vk_mirror_stats s0 = {0}, s1 = {0};
	macnvd_vk_get_mirror_stats(g_vk, &s0);
	struct macnv_vk_push e2[2] = {
		{.va = va2, .size_bytes = (uint32_t)sz, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch2, e2, 2, NULL, 0, NULL, 0), 0);
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.other_busy_whole_scans, s0.other_busy_whole_scans + 1u);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va2);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, (uint32_t)sz);

	mvk_gpu_retire();
	g_mvk.gpu_auto = 1;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_drain_block_telemetry_and_bounded_poll_timeout(void)
{
	struct cl a;
	cl_open(&a);
	g_mvk.gpu_auto = 0;

	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch1 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t ch2 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t sync = sync_new(&a, vm, 0);
	const uint64_t sz = 4096u;
	struct macnv_vk_bo_alloc_resp b = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &b, NULL), 0);
	const uint64_t va = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	struct macnv_vk_bind_op mop = op_map(b.bo_id, va, sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	struct macnvd_vk_mirror_stats s0 = {0}, s1 = {0};
	macnvd_vk_get_mirror_stats(g_vk, &s0);

	struct macnv_vk_push p_plain = {.va = VA(16), .size_bytes = 64u, .flags = 0u};
	struct macnv_vk_push p_drain = {.va = VA(16),
	                                .size_bytes = 64u,
	                                .flags = MACNV_VK_PUSH_MIRROR_SYNC |
	                                         MACNV_VK_PUSH_MIRROR_DRAIN};

	/* 1. Self-busy drain: counted once in drain_blocked_self, returns 0 ms within 250 us,
	 *    decays to 1 ms after 250 us, then returns 0 ms once ch1 retires. */
	CHECK_EQ(vk_exec(&a, ch1, &p_plain, 1, NULL, 0, NULL, 0), 0);
	const uint32_t req_self = exec_send(&a, 0, ch1, &p_drain, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.drain_blocked_self - s0.drain_blocked_self, 1u);

	struct timespec ts = {.tv_sec = 0, .tv_nsec = 400000L};
	nanosleep(&ts, NULL);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);

	mvk_gpu_retire();
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_self, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	mvk_gpu_retire();

	/* 2. Sibling-busy drain on ch2 while ch1 is busy -> drain_blocked_sibling == +1. */
	CHECK_EQ(vk_exec(&a, ch1, &p_plain, 1, NULL, 0, NULL, 0), 0);
	const uint32_t req_sib = exec_send(&a, 0, ch2, &p_drain, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.drain_blocked_sibling - s0.drain_blocked_sibling, 1u);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_sib, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	mvk_gpu_retire();

	/* 3. Unsatisfied explicit wait -> drain_blocked_waits == +1 and poll_timeout_ms() == 1
	 *    (never fast-polls 0 ms on unsatisfied waits). Host sync_signal triggers tick and
	 *    completes req_wait immediately. */
	struct macnv_vk_sync_op w = {.sync_id = sync, .value = 5u};
	const uint32_t req_wait = exec_send(&a, 0, ch1, &p_drain, 1, &w, 1, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.drain_blocked_waits - s0.drain_blocked_waits, 1u);

	CHECK_EQ(sync_signal(&a, sync, 5u), 0);
	CHECK(readable(&a));
	CHECK_EQ(cl_recv(&a, req_wait, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);

	/* 4. GPU-signaled wait becoming ready makes poll_timeout_ms() return 0 before tick(). */
	mvk_gpu_retire();
	const uint32_t sync3 = sync_new(&a, vm, 0);
	struct macnv_vk_sync_op w3 = {.sync_id = sync3, .value = 9u};
	const uint32_t req_wait2 = exec_send(&a, 0, ch1, &p_drain, 1, &w3, 1, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	/* Simulate external GPU write reaching sync3 without calling op_sync_signal: */
	CHECK_EQ(vk_exec(&a, ch2, &p_plain, 1, NULL, 0, &w3, 1), 0);
	mvk_gpu_retire();
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_wait2, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);

	/* 5. SELF -> WAITS transition on the same xjob increments both counters once. */
	mvk_gpu_retire();
	const uint32_t sync4 = sync_new(&a, vm, 0);
	struct macnv_vk_sync_op w4 = {.sync_id = sync4, .value = 3u};
	macnvd_vk_get_mirror_stats(g_vk, &s0);
	CHECK_EQ(vk_exec(&a, ch1, &p_plain, 1, NULL, 0, NULL, 0), 0);
	const uint32_t req_trans = exec_send(&a, 0, ch1, &p_drain, 1, &w4, 1, NULL, 0);
	CHECK(!readable(&a));
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.drain_blocked_self - s0.drain_blocked_self, 1u);
	CHECK_EQ(s1.drain_blocked_waits - s0.drain_blocked_waits, 0u);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(!readable(&a));
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.drain_blocked_waits - s0.drain_blocked_waits, 1u);
	CHECK_EQ(sync_signal(&a, sync4, 3u), 0);
	CHECK_EQ(cl_recv(&a, req_trans, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);

	/* 6. Ring-full non-drain head: poll_timeout_ms() stays 1 while stuck, returns 0 once
	 *    an earlier fence retires. */
	mvk_gpu_retire();
	g_mvk.ring_cap = 1;
	CHECK_EQ(vk_exec(&a, ch1, &p_plain, 1, NULL, 0, NULL, 0), 0);
	const uint32_t req_ring = exec_send(&a, 0, ch1, &p_plain, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	CHECK(mvk_gpu_retire_one(NULL));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_ring, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);

	/* 7. A sibling channel faulting the VM must not make a ring-full non-drain exec spin the
	 *    poll loop at 0 ms: nothing about it can progress until an earlier fence retires. */
	mvk_gpu_retire();
	CHECK_EQ(vk_exec(&a, ch2, &p_plain, 1, NULL, 0, NULL, 0), 0);
	struct mvk_chan *mch2 = g_mvk.subs[g_mvk.nsubs - 1].ch;
	CHECK_EQ(vk_exec(&a, ch1, &p_plain, 1, NULL, 0, NULL, 0), 0);
	const uint32_t req_fault = exec_send(&a, 0, ch1, &p_plain, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	mch2->faulted = true;
	/* A pending wait on the VM makes the daemon observe the fault on the next tick (past the
	 * fault-recheck throttle) and fail with -EIO, while the queued exec stays queued. */
	struct macnv_vk_sync_op never = {.sync_id = sync_new(&a, vm, 0), .value = 1u};
	const uint32_t req_fwait = wait_send(&a, 0, MACNV_VK_TIMEOUT_INFINITE, &never, 1);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + SEC_NS);
	CHECK_EQ(wait_reply(&a, req_fwait), -MACNV_LX_EIO);
	CHECK(!readable(&a));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	mch2->faulted = false;
	mvk_gpu_retire();
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_fault, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	g_mvk.ring_cap = 0;

	mvk_gpu_retire();
	g_mvk.gpu_auto = 1;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Writer-declared MIRROR_WRITE_RANGE: capability bit, non-COPY engine acceptance, exact 4 KiB
 * scoping, EP_COPIED_LIVE skip on R2, live CPU mutation re-copy, post-retirement Hash-ABA seal,
 * and parallel worker pool (VK_POOL_JOB_DIRTY) parity. */
static void test_writer_declared_ep_copied_live_and_parallel(void)
{
	struct cl a;
	cl_open(&a);

	/* 1. VK_INFO advertises MACNV_VK_CAP_MIRROR_WRITE_RANGE when submit_mirrors & chan_fence exist. */
	struct macnv_vk_info_resp info = {0};
	const uint32_t req_info = cl_send(&a, MACNV_OP_VK_INFO, 0, NULL, 0);
	CHECK_EQ(cl_recv(&a, req_info, MACNV_OP_VK_INFO, &info, sizeof(info), NULL, NULL), 0);
	CHECK((info.caps & MACNV_VK_CAP_MIRROR_SYNC) != 0);
	CHECK((info.caps & MACNV_VK_CAP_MIRROR_WRITE_RANGE) != 0);

	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch_copy = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t ch_comp = chan_new(&a, vm, MACNV_VK_ENGINE_COMPUTE);
	const uint64_t bo_sz = 2u * MACNV_VK_PAGE_BYTES;
	struct macnv_vk_bo_alloc_resp b = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, bo_sz, &b, NULL),
	         0);
	uint8_t *cpu = g_mvk.slabs[b.slab_id].base + b.slab_offset;
	const uint64_t va = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	struct macnv_vk_bind_op mop = op_map(b.bo_id, va, bo_sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	g_mvk.gpu_auto = 0;

	/* 2. Pure compute channel (no ENGINE_COPY) accepts MIRROR_WRITE_RANGE without -EINVAL or CE copies. */
	struct macnv_vk_push p_comp_w[2] = {
		{.va = va,
	         .size_bytes = MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = 0},
	};
	g_mvk.last_nmirrors = 99;
	CHECK_EQ(vk_exec(&a, ch_comp, p_comp_w, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 99u); /* ops->submit_mirrors was not called */
	mvk_gpu_retire();

	/* Establish clean baseline (hash_valid=1 on both pages). */
	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	CHECK_EQ(vk_exec(&a, ch_copy, &p_sync, 1, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();

	/* 3. W on ch_copy declares write to page 0 only while staying live (not retired). */
	struct macnvd_vk_mirror_stats s0 = {0}, s1 = {0};
	macnvd_vk_get_mirror_stats(g_vk, &s0);
	struct macnv_vk_push p_w0[2] = {
		{.va = va,
	         .size_bytes = MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = 0},
	};
	CHECK_EQ(vk_exec(&a, ch_copy, p_w0, 2, NULL, 0, NULL, 0), 0);
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.write_range_execs - s0.write_range_execs, 1u);

	/* R1 on ch_copy while W is live: runs immediately (no block!), copies ONLY page 0 (4 KiB),
	 * sets EP_COPIED_LIVE_BIT while keeping hash_valid[0] = 0. */
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch_copy, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, MACNV_VK_PAGE_BYTES);

	/* R2 on ch_copy while W is STILL live and CPU untouched: EP_COPIED_LIVE skips copying! */
	g_mvk.last_nmirrors = 0;
	macnvd_vk_get_mirror_stats(g_vk, &s0);
	CHECK_EQ(vk_exec(&a, ch_copy, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 0u);
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.ep_live_skips - s0.ep_live_skips, 1u);

	/* Live CPU mutation on page 0 while W is still live: R2b must copy page 0! */
	cpu[0] ^= 0x5au;
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch_copy, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va);

	/* Retire W -> R3 on ch_copy MUST force ONE final 4 KiB post-retirement seal copy even
	 * though CPU bytes did not change (defeating post-W Hash-ABA), and seal hash_valid=1. */
	mvk_gpu_retire();
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch_copy, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va);

	/* R4 after seal: 0 B copied, ep_live_skips unchanged (now normal hash_valid=1 hit). */
	g_mvk.last_nmirrors = 0;
	macnvd_vk_get_mirror_stats(g_vk, &s0);
	CHECK_EQ(vk_exec(&a, ch_copy, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 0u);
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.ep_live_skips, s0.ep_live_skips);
	mvk_gpu_retire();

	/* 4. Parallel worker pool (VK_POOL_JOB_DIRTY, >= 1024 pages = 4 MiB) EP_COPIED_LIVE parity. */
	const uint64_t big_sz = 1024u * MACNV_VK_PAGE_BYTES;
	struct macnv_vk_bo_alloc_resp big_b = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, big_sz, &big_b,
	                  NULL),
	         0);
	const uint64_t big_va = MACNV_VK_MIRROR_VA_START + (32ull << 20);
	struct macnv_vk_bind_op bmop =
		op_map(big_b.bo_id, big_va, big_sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &bmop, 1, NULL, 0, NULL, 0), 0);

	/* Declare 4 written pages inside the 4 MiB BO while live. */
	struct macnv_vk_push p_big_w[2] = {
		{.va = big_va + 8u * MACNV_VK_PAGE_BYTES,
	         .size_bytes = 4u * MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = 0},
	};
	CHECK_EQ(vk_exec(&a, ch_copy, p_big_w, 2, NULL, 0, NULL, 0), 0);
	struct macnv_vk_push p_big_sync[2] = {
		{.va = big_va, .size_bytes = (uint32_t)big_sz, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
	};
	/* R1 (parallel pool): copies the 4 written pages. */
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch_copy, p_big_sync, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 4u * MACNV_VK_PAGE_BYTES);

	/* R2 (parallel pool while W still live): skips all 4 pages via EP_COPIED_LIVE! */
	g_mvk.last_nmirrors = 0;
	macnvd_vk_get_mirror_stats(g_vk, &s0);
	CHECK_EQ(vk_exec(&a, ch_copy, p_big_sync, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 0u);
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.ep_live_skips - s0.ep_live_skips, 4u);

	/* Retire -> R3 seals all 4 pages once, then R4 copies 0 B. */
	mvk_gpu_retire();
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch_copy, p_big_sync, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, 4u * MACNV_VK_PAGE_BYTES);
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch_copy, p_big_sync, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 0u);

	mvk_gpu_retire();
	g_mvk.gpu_auto = 1;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Same-exec Read+Write (Step A -> Step B), foreign-channel live-epoch blocking with disjoint
 * sibling concurrency, bounded poll wakeup, arrival_epoch deadlock avoidance, and writer wait guard. */
static void test_writer_same_exec_rw_and_foreign_epoch_blocking(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch1 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t ch2 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t ch3 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint64_t bo_sz = 2u * MACNV_VK_PAGE_BYTES;
	struct macnv_vk_bo_alloc_resp b = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, bo_sz, &b, NULL),
	         0);
	uint8_t *cpu = g_mvk.slabs[b.slab_id].base + b.slab_offset;
	const uint64_t va = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	struct macnv_vk_bind_op mop = op_map(b.bo_id, va, bo_sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	g_mvk.gpu_auto = 0;

	/* 1. Same-exec Read + Write (Step A commits preamble, Step B stamps epoch & clears hash_valid). */
	cpu[0] = 0x11;
	struct macnv_vk_push p_rw[3] = {
		{.va = va, .size_bytes = MACNV_VK_PAGE_BYTES, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = va,
	         .size_bytes = MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
	};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch1, p_rw, 3, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);

	/* Immediately after W_rw (still live), R1 on ch1 MUST force-copy page 0 (proving Step B ran
	 * strictly after Step A's commit_mirror_runs). */
	struct macnv_vk_push p_r0[2] = {
		{.va = va, .size_bytes = MACNV_VK_PAGE_BYTES, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
	};
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch1, p_r0, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	mvk_gpu_retire();
	CHECK_EQ(vk_exec(&a, ch1, p_r0, 2, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();

	/* 2. Foreign-channel live-epoch blocking: W on ch1 writes page 0. */
	struct macnv_vk_push p_w0[2] = {
		{.va = va,
	         .size_bytes = MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = 0},
	};
	CHECK_EQ(vk_exec(&a, ch1, p_w0, 2, NULL, 0, NULL, 0), 0);

	/* Disjoint reader on ch3 scanning ONLY page 1 runs immediately without blocking! */
	struct macnv_vk_push p_r1[2] = {
		{.va = va + MACNV_VK_PAGE_BYTES,
	         .size_bytes = MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
	};
	CHECK_EQ(vk_exec(&a, ch3, p_r1, 2, NULL, 0, NULL, 0), 0);

	/* Overlapping reader on ch2 scanning page 0 blocks on EP_FOREIGN_LIVE. */
	struct macnvd_vk_mirror_stats s0 = {0}, s1 = {0};
	macnvd_vk_get_mirror_stats(g_vk, &s0);
	const uint32_t req_f = exec_send(&a, 0, ch2, p_r0, 2, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.epoch_foreign_blocks - s0.epoch_foreign_blocks, 1u);

	/* Bounded 250 us fast-poll wakeup: 0 immediately, decays to 1 after 350 us, returns 0 on retire. */
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	struct timespec ts = {.tv_sec = 0, .tv_nsec = 350000L};
	nanosleep(&ts, NULL);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);

	/* Retire ch1's write -> poll wakes immediately (0), tick submits ch2 reader! */
	mvk_gpu_retire();
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	g_mvk.last_nmirrors = 0;
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_f, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	mvk_gpu_retire();

	/* 3. arrival_epoch deadlock avoidance: R_early queued on ch2 (ring_cap=1) BEFORE W_late on ch1.
	 *    When ch2's blocking dummy retires, R_early (arrival_epoch < W_late.ep) must NOT block on W_late! */
	g_mvk.ring_cap = 1;
	struct macnv_vk_push p_plain = {.va = VA(16), .size_bytes = 64};
	CHECK_EQ(vk_exec(&a, ch2, &p_plain, 1, NULL, 0, NULL, 0), 0);
	struct mvk_chan *mch2 = g_mvk.subs[g_mvk.nsubs - 1].ch;
	const uint32_t req_early = exec_send(&a, 0, ch2, p_r0, 2, NULL, 0, NULL, 0);
	CHECK(!readable(&a));

	/* Now W_late arrives on ch1 (higher epoch_id > R_early->arrival_epoch) and stays in flight. */
	CHECK_EQ(vk_exec(&a, ch1, p_w0, 2, NULL, 0, NULL, 0), 0);
	g_mvk.ring_cap = 0;

	/* Retire ONLY ch2's dummy submit (ch1's W_late stays live!). R_early must proceed immediately! */
	CHECK(mvk_gpu_retire_one(mch2));
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_early, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	mvk_gpu_retire();

	/* 4. H1 regression: W1 on ch1 stamps e1 -> R on ch2 blocks (arrival_epoch = e1) -> W2 on
	 *    ch1 restamps e2 > arrival_epoch while W1 is still live -> R MUST stay blocked until
	 *    W1 retires (not slip past e1 because e2 > arrival_epoch!). */
	CHECK_EQ(vk_exec(&a, ch1, p_w0, 2, NULL, 0, NULL, 0), 0);
	struct mvk_chan *mch1 = g_mvk.subs[g_mvk.nsubs - 1].ch;
	const uint32_t req_h1 = exec_send(&a, 0, ch2, p_r0, 2, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	/* W2 on ch1 overwrites page 0's epoch with e2 > R->arrival_epoch while W1 is still live. */
	CHECK_EQ(vk_exec(&a, ch1, p_w0, 2, NULL, 0, NULL, 0), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(!readable(&a)); /* MUST still be blocked on W1! */
	/* Retire ONLY W1 (first submit on mch1); W2 stays live but > R->arrival_epoch -> R runs! */
	CHECK(mvk_gpu_retire_one(mch1));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_h1, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	mvk_gpu_retire();

	/* 5. Writer unsatisfied-waits sibling-head guard (M3): uses VK_DRAIN_BLK_WRITER_WAIT
	 *    (does not inflate drain_blocked_waits) and wakes poll_timeout_ms() == 0 as soon as
	 *    the GPU wait is satisfied even while ch2 is still busy. */
	g_mvk.ring_cap = 1;
	CHECK_EQ(vk_exec(&a, ch2, &p_plain, 1, NULL, 0, NULL, 0), 0);
	const uint32_t req_ch2_q = exec_send(&a, 0, ch2, &p_plain, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	const uint32_t sync_w = sync_new(&a, vm, 0);
	struct macnv_vk_sync_op w_unsat = {.sync_id = sync_w, .value = 5u};
	macnvd_vk_get_mirror_stats(g_vk, &s0);
	const uint32_t req_w_wait = exec_send(&a, 0, ch1, p_w0, 2, &w_unsat, 1, NULL, 0);
	CHECK(!readable(&a));
	macnvd_vk_get_mirror_stats(g_vk, &s1);
	CHECK_EQ(s1.drain_blocked_waits - s0.drain_blocked_waits, 0u);
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 1);
	/* Satisfy sync_w via ch3 GPU signal while ch2 stays busy -> poll wakes immediately (0)! */
	CHECK_EQ(vk_exec(&a, ch3, &p_plain, 1, NULL, 0, &w_unsat, 1), 0);
	struct mvk_chan *mch3 = g_mvk.subs[g_mvk.nsubs - 1].ch;
	CHECK(mvk_gpu_retire_one(mch3));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_w_wait, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	g_mvk.ring_cap = 0;
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_ch2_q, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);

	mvk_gpu_retire();
	g_mvk.gpu_auto = 1;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* PENDING writer + VK_VM_BIND remap (bo_A -> bo_B) while queued, chan_cancel_execs PENDING
 * retirement, and non-idle chan_release invalidation + failed chan_destroy quarantine. */
static void test_writer_pending_remap_cancel_and_chan_release(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch1 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t ch2 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	struct macnv_vk_bo_alloc_resp ba = {0}, bb = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, MACNV_VK_PAGE_BYTES,
	                  &ba, NULL),
	         0);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, MACNV_VK_PAGE_BYTES,
	                  &bb, NULL),
	         0);
	const uint64_t va = MACNV_VK_MIRROR_VA_START + (16ull << 20);

	struct macnv_vk_bind_op map_a =
		op_map(ba.bo_id, va, MACNV_VK_PAGE_BYTES, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &map_a, 1, NULL, 0, NULL, 0), 0);

	g_mvk.gpu_auto = 0;

	/* 1. Queue W on ch1 (ring_cap=1) while va maps bo_A -> allocates PENDING epoch on bo_A. */
	g_mvk.ring_cap = 1;
	struct macnv_vk_push p_plain = {.va = VA(16), .size_bytes = 64};
	CHECK_EQ(vk_exec(&a, ch1, &p_plain, 1, NULL, 0, NULL, 0), 0);
	struct mvk_chan *mch1 = g_mvk.subs[g_mvk.nsubs - 1].ch;
	struct macnv_vk_push p_w[2] = {
		{.va = va,
	         .size_bytes = MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = 0},
	};
	const uint32_t req_w = exec_send(&a, 0, ch1, p_w, 2, NULL, 0, NULL, 0);
	CHECK(!readable(&a));

	/* Sibling reader ch2 scanning va blocks on W's PENDING foreign epoch. */
	struct macnv_vk_push p_r[2] = {
		{.va = va, .size_bytes = MACNV_VK_PAGE_BYTES, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
	};
	const uint32_t req_sib = exec_send(&a, 0, ch2, p_r, 2, NULL, 0, NULL, 0);
	CHECK(!readable(&a));

	/* Remap va from bo_A to bo_B while W is STILL queued! */
	struct macnv_vk_bind_op remap_b[2] = {
		{.op = MACNV_VK_BIND_UNMAP, .va = va, .range = MACNV_VK_PAGE_BYTES},
		op_map(bb.bo_id, va, MACNV_VK_PAGE_BYTES, 0, MACNV_VK_PTE_KIND_PITCH),
	};
	CHECK_EQ(vm_bind(&a, vm, remap_b, 2, NULL, 0, NULL, 0), 0);

	/* Retire ch1's first dummy submit -> W submits and Step B re-intersects va -> stamps bo_B! */
	g_mvk.ring_cap = 0;
	CHECK(mvk_gpu_retire_one(mch1));
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_w, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	/* ch2 reader MUST still stay blocked until W itself retires on ch1! */
	CHECK(!readable(&a));
	g_mvk.last_nmirrors = 0;
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	/* ch2 reader runs and force-copies bo_B (proving Step B caught the remap to bo_B!). */
	CHECK_EQ(cl_recv(&a, req_sib, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va);
	mvk_gpu_retire();

	/* 2. chan_cancel_execs retires a queued PENDING writer when its busy channel times out on
	 *    destroy, unblocking any sibling reader waiting on that PENDING epoch. */
	const uint32_t ch_cancel = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	g_mvk.ring_cap = 1;
	CHECK_EQ(vk_exec(&a, ch_cancel, &p_plain, 1, NULL, 0, NULL, 0), 0);
	const uint32_t req_w_cancel = exec_send(&a, 0, ch_cancel, p_w, 2, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	const uint32_t req_r_wait_cancel = exec_send(&a, 0, ch2, p_r, 2, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	struct macnv_vk_id_req dcq = {.id = ch_cancel};
	const uint32_t req_dc = cl_send(&a, MACNV_OP_VK_CHAN_DESTROY, 0, &dcq, sizeof(dcq));
	CHECK(!readable(&a));
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 3u * SEC_NS);
	g_mvk.ring_cap = 0;
	CHECK_EQ(cl_recv(&a, req_w_cancel, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL),
	         -MACNV_LX_ECANCELED);
	CHECK_EQ(cl_recv(&a, req_dc, MACNV_OP_VK_CHAN_DESTROY, NULL, 0, NULL, NULL), 0);
	/* Pending epoch was retired on cancel -> sibling reader ch2 proceeds on next tick! */
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 3u * SEC_NS);
	CHECK_EQ(cl_recv(&a, req_r_wait_cancel, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);
	mvk_gpu_retire();

	/* 3. Non-idle chan_release with failed chan_destroy sets leaked_write_barrier quarantine:
	 *    subsequent reads on ch2 never seal hash_valid=1 (continue copying even after retire). */
	const uint32_t ch_bad = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	CHECK_EQ(vk_exec(&a, ch_bad, p_w, 2, NULL, 0, NULL, 0), 0);
	g_mvk.fail_chan_destroy = -MACNV_LX_EIO;
	struct macnv_vk_id_req dq = {.id = ch_bad};
	const uint32_t req_d = cl_send(&a, MACNV_OP_VK_CHAN_DESTROY, 0, &dq, sizeof(dq));
	CHECK(!readable(&a));
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns() + 3u * SEC_NS);
	CHECK_EQ(cl_recv(&a, req_d, MACNV_OP_VK_CHAN_DESTROY, NULL, 0, NULL, NULL), -MACNV_LX_EIO);
	g_mvk.fail_chan_destroy = 0;

	/* Even after retiring ch2, leaked_write_barrier forces conservative copies on every read. */
	mvk_gpu_retire();
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch2, p_r, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	mvk_gpu_retire();
	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch2, p_r, 2, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);

	mvk_gpu_retire();
	g_mvk.gpu_auto = 1;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static uint32_t build_exec_msg(struct cl *c, uint32_t hdr_flags, uint32_t ch_id,
                               const struct macnv_vk_push *pushes, uint32_t npushes,
                               const struct macnv_vk_sync_op *waits, uint32_t nwaits,
                               const struct macnv_vk_sync_op *sigs, uint32_t nsigs,
                               struct macnv_msg_hdr *hdr_out, uint8_t **payload_out)
{
	struct macnv_vk_exec_req req = {
		.chan_id = ch_id,
		.npushes = npushes,
		.nwaits = nwaits,
		.nsignals = nsigs,
	};
	uint8_t *buf = NULL;
	uint32_t len = 0;
	CHECK_EQ(macnv_wire_vk_pack_exec(&req, pushes, waits, sigs, &buf, &len), 0);
	memset(hdr_out, 0, sizeof(*hdr_out));
	hdr_out->magic = MACNV_WIRE_MAGIC;
	hdr_out->version = MACNV_WIRE_VERSION;
	hdr_out->op = MACNV_OP_VK_EXEC;
	hdr_out->flags = hdr_flags;
	hdr_out->req_id = ++c->req;
	hdr_out->payload_len = len;
	*payload_out = buf;
	return hdr_out->req_id;
}

/* Verify that consecutive same-channel MIRROR_SYNC execs (including an interleaved non-sync exec)
 * coalesce into a single mirror scan and single preamble copy, unioning ranges and stamping BO
 * mirror pins to the final follower's fence (not M_0's fence). */
static void test_exec_batch_coalescing_and_pin_lifetime(void)
{
	struct cl a;
	cl_open(&a);
	g_mvk.gpu_auto = 0;

	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint64_t sz = 16u * 4096u;
	struct macnv_vk_bo_alloc_resp b1 = {0}, b2 = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &b1, NULL), 0);
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &b2, NULL), 0);
	uint8_t *h1 = g_mvk.slabs[b1.slab_id].base + b1.slab_offset;
	uint8_t *h2 = g_mvk.slabs[b2.slab_id].base + b2.slab_offset;

	const uint64_t va1 = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	const uint64_t va2 = MACNV_VK_MIRROR_VA_START + (32ull << 20);
	struct macnv_vk_bind_op mops[2] = {
		op_map(b1.bo_id, va1, sz, 0, MACNV_VK_PTE_KIND_PITCH),
		op_map(b2.bo_id, va2, sz, 0, MACNV_VK_PTE_KIND_PITCH),
	};
	CHECK_EQ(vm_bind(&a, vm, mops, 2, NULL, 0, NULL, 0), 0);

	/* Dirty page 0 of b1 (covered by M_0) and page 2 of b2 (covered by M_2 and M_3). */
	h1[0] = 0x51;
	h2[2u * 4096u] = 0x73;

	const struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64u, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	const struct macnv_vk_push p_plain = {.va = VA(20), .size_bytes = 64u, .flags = 0u};

	struct macnv_vk_push p0[2] = {
		{.va = va1, .size_bytes = 4096u, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	struct macnv_vk_push p1[1] = {p_plain};
	struct macnv_vk_push p2[2] = {
		{.va = va2 + 2u * 4096u, .size_bytes = 4096u, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	struct macnv_vk_push p3[2] = {
		{.va = va1, .size_bytes = 8192u, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};

	struct macnv_msg_hdr hdrs[4];
	uint8_t *payloads[4];
	const uint32_t req0 =
		build_exec_msg(&a, 0u, ch, p0, 2, NULL, 0, NULL, 0, &hdrs[0], &payloads[0]);
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p1, 1, NULL, 0, NULL, 0, &hdrs[1],
	                     &payloads[1]);
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p2, 2, NULL, 0, NULL, 0, &hdrs[2],
	                     &payloads[2]);
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p3, 2, NULL, 0, NULL, 0, &hdrs[3],
	                     &payloads[3]);

	struct macnvd_vk_mirror_stats before, after;
	macnvd_vk_get_mirror_stats(g_vk, &before);
	g_mvk.last_nmirrors = 0;

	macnvd_vk_handle_exec_batch(g_vk, a.sv[1], &a.cc, &a.vc, hdrs,
	                            (const uint8_t *const *)payloads, 4u);
	for (int i = 0; i < 4; i++)
		free(payloads[i]);

	/* M_0 owed a reply and must have received status 0. */
	CHECK_EQ(cl_recv(&a, req0, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);

	/* Exactly 1 diff scan ran for the 3 MIRROR_SYNC execs (2 scans saved), and both dirty
	 * pages (va1+0 and va2+8192) were copied in M_0's preamble while all 4 execs submitted. */
	macnvd_vk_get_mirror_stats(g_vk, &after);
	CHECK_EQ(after.diff_scans - before.diff_scans, 1u);
	CHECK_EQ(after.coalesce_batches - before.coalesce_batches, 1u);
	CHECK_EQ(after.coalesce_execs - before.coalesce_execs, 4u);
	CHECK_EQ(after.coalesce_scans_saved - before.coalesce_scans_saved, 2u);
	CHECK_EQ(g_mvk.nsubs, 4);
	CHECK_EQ(g_mvk.last_nmirrors, 2u);
	CHECK_EQ(g_mvk.last_mirrors[0].src_va, va1);
	CHECK_EQ(g_mvk.last_mirrors[1].src_va, va2 + 2u * 4096u);

	/* Pin lifetime: b1 stays pinned while M_0 (the only submit running daemon CE mirror DMAs)
	 * is in flight, and releases immediately once M_0 retires even while trailing followers
	 * M_1..M_3 are still in flight (prevents over-pinning deadlocks across unrelated
	 * followers waiting in-band on a host vkSetEvent). */
	struct macnv_vk_bind_op unmap1 = op_plain(MACNV_VK_BIND_UNMAP, va1, sz);
	const uint32_t bid = bind_send(&a, vm, &unmap1, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK(mvk_gpu_retire_one(NULL)); /* retires M_0 -> CE mirror DMA complete */
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(readable(&a));
	CHECK_EQ(cl_recv(&a, bid, MACNV_OP_VK_VM_BIND, NULL, 0, NULL, NULL), 0);
	struct macnv_vk_id_req fq = {.id = b1.bo_id};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_BO_FREE, &fq, sizeof(fq), NULL, 0), 0);
	mvk_gpu_retire();

	g_mvk.gpu_auto = 1;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

/* Verify hard coalescing boundaries (drain, write range, unsatisfied wait) and mid-batch -EAGAIN
 * fallback (stamping pins to M_{k-1} and queuing M_k with unstripped pseudo-pushes). */
static void test_exec_batch_boundaries_and_midbatch_eagain(void)
{
	struct cl a;
	cl_open(&a);
	g_mvk.gpu_auto = 0;

	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t gate = sync_new(&a, vm, 0);
	const uint64_t sz = 16u * 4096u;
	struct macnv_vk_bo_alloc_resp b1 = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &b1, NULL), 0);
	uint8_t *h1 = g_mvk.slabs[b1.slab_id].base + b1.slab_offset;
	const uint64_t va1 = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	struct macnv_vk_bind_op mop = op_map(b1.bo_id, va1, sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	const struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64u, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	const struct macnv_vk_push p_rng = {
		.va = va1, .size_bytes = 4096u, .flags = MACNV_VK_PUSH_MIRROR_RANGE};

	/* 1. Unsatisfied wait on M_1 must STOP coalescing so M_1 is NOT hoisted ahead of gate. */
	h1[0] = 0x11;
	struct macnv_vk_push p_m0[2] = {p_rng, p_sync};
	struct macnv_vk_sync_op w_gate = {.sync_id = gate, .value = 1};
	struct macnv_msg_hdr hdrs[2];
	uint8_t *payloads[2];
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p_m0, 2, NULL, 0, NULL, 0, &hdrs[0],
	                     &payloads[0]);
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p_m0, 2, &w_gate, 1, NULL, 0, &hdrs[1],
	                     &payloads[1]);

	struct macnvd_vk_mirror_stats before, after;
	macnvd_vk_get_mirror_stats(g_vk, &before);
	macnvd_vk_handle_exec_batch(g_vk, a.sv[1], &a.cc, &a.vc, hdrs,
	                            (const uint8_t *const *)payloads, 2u);
	free(payloads[0]);
	free(payloads[1]);
	macnvd_vk_get_mirror_stats(g_vk, &after);
	/* Must NOT coalesce across unsatisfied wait on M_1 -> 2 separate diff scans, 0 saved. */
	CHECK_EQ(after.coalesce_batches - before.coalesce_batches, 0u);
	CHECK_EQ(after.diff_scans - before.diff_scans, 2u);
	CHECK_EQ(sync_signal(&a, gate, 1), 0);
	mvk_gpu_retire();

	/* 1b. MIRROR_DRAIN on M_1 must STOP coalescing (drain runs separately). */
	h1[0] = 0x12;
	struct macnv_vk_push p_drain[2] = {
		p_rng,
		{.va = VA(16),
	         .size_bytes = 64u,
	         .flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN},
	};
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p_m0, 2, NULL, 0, NULL, 0, &hdrs[0],
	                     &payloads[0]);
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p_drain, 2, NULL, 0, NULL, 0, &hdrs[1],
	                     &payloads[1]);
	macnvd_vk_get_mirror_stats(g_vk, &before);
	macnvd_vk_handle_exec_batch(g_vk, a.sv[1], &a.cc, &a.vc, hdrs,
	                            (const uint8_t *const *)payloads, 2u);
	free(payloads[0]);
	free(payloads[1]);
	macnvd_vk_get_mirror_stats(g_vk, &after);
	CHECK_EQ(after.coalesce_batches - before.coalesce_batches, 0u);
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	mvk_gpu_retire();

	/* 1c. MIRROR_WRITE_RANGE on M_1 must STOP coalescing (writer runs separately). */
	h1[0] = 0x13;
	struct macnv_vk_push p_wr[2] = {
		{.va = va1, .size_bytes = 4096u, .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		p_sync,
	};
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p_m0, 2, NULL, 0, NULL, 0, &hdrs[0],
	                     &payloads[0]);
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p_wr, 2, NULL, 0, NULL, 0, &hdrs[1],
	                     &payloads[1]);
	macnvd_vk_get_mirror_stats(g_vk, &before);
	macnvd_vk_handle_exec_batch(g_vk, a.sv[1], &a.cc, &a.vc, hdrs,
	                            (const uint8_t *const *)payloads, 2u);
	free(payloads[0]);
	free(payloads[1]);
	macnvd_vk_get_mirror_stats(g_vk, &after);
	CHECK_EQ(after.coalesce_batches - before.coalesce_batches, 0u);
	CHECK_EQ(after.write_range_execs - before.write_range_execs, 1u);
	mvk_gpu_retire();

	/* 2. Mid-batch -EAGAIN: ring_cap = 2 lets M_0 and M_1 submit coalesced, while M_2 hits
	 * -EAGAIN and must queue onto ch->tail with unstripped MIRROR_SYNC + MIRROR_RANGE. */
	g_mvk.ring_cap = 2;
	h1[0] = 0x22;
	h1[4096u] = 0x33;
	struct macnv_vk_push p_m2[2] = {
		{.va = va1 + 4096u, .size_bytes = 4096u, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	struct macnv_msg_hdr bh[3];
	uint8_t *bp[3];
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p_m0, 2, NULL, 0, NULL, 0, &bh[0], &bp[0]);
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p_m0, 2, NULL, 0, NULL, 0, &bh[1], &bp[1]);
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p_m2, 2, NULL, 0, NULL, 0, &bh[2], &bp[2]);

	macnvd_vk_get_mirror_stats(g_vk, &before);
	macnvd_vk_handle_exec_batch(g_vk, a.sv[1], &a.cc, &a.vc, bh, (const uint8_t *const *)bp,
	                            3u);
	for (int i = 0; i < 3; i++)
		free(bp[i]);

	macnvd_vk_get_mirror_stats(g_vk, &after);
	/* M_0 + M_1 coalesced (1 scan saved); M_2 queued on ch->tail. */
	CHECK_EQ(after.coalesce_batches - before.coalesce_batches, 1u);
	CHECK_EQ(after.coalesce_execs - before.coalesce_execs, 2u);
	CHECK_EQ(after.coalesce_scans_saved - before.coalesce_scans_saved, 1u);
	CHECK_EQ(g_mvk.nsubs, 2);

	/* Pin lifetime on mid-batch -EAGAIN: b1 stays pinned while M_0 is in flight, releases as
	 * soon as M_0 retires, and queued M_2 drains cleanly seeing page 1 already synced. */
	struct macnv_vk_bind_op unmap1 = op_plain(MACNV_VK_BIND_UNMAP, va1, sz);
	const uint32_t bid = bind_send(&a, vm, &unmap1, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));

	g_mvk.ring_cap = 0;
	g_mvk.last_nmirrors = 0;
	CHECK(mvk_gpu_retire_one(NULL)); /* retires M_0 -> pin clears & M_2 drains */
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK(readable(&a));
	CHECK_EQ(cl_recv(&a, bid, MACNV_OP_VK_VM_BIND, NULL, 0, NULL, NULL), 0);
	CHECK_EQ(g_mvk.nsubs, 2);          /* M_1 + drained M_2 in flight */
	CHECK_EQ(g_mvk.last_nmirrors, 0u); /* M_2 saw page 1 already synced */
	mvk_gpu_retire();

	/* 3. Hard submit failure (-EIO) on a replying M_0 head: must reply with exact status
	 * -MACNV_LX_EIO (and flags=0, not swapped) without retrying on hardware or hanging, and
	 * wake any waiter blocked on M_0's signal semaphore. */
	struct macnv_vk_bo_alloc_resp b2 = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, sz, &b2, NULL), 0);
	uint8_t *h2 = g_mvk.slabs[b2.slab_id].base + b2.slab_offset;
	const uint64_t va2 = MACNV_VK_MIRROR_VA_START + (32ull << 20);
	struct macnv_vk_bind_op mop2 = op_map(b2.bo_id, va2, sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop2, 1, NULL, 0, NULL, 0), 0);
	h2[0] = 0x77;

	const uint32_t sig_id = sync_new(&a, vm, 0);
	struct macnv_vk_sync_op s_op = {.sync_id = sig_id, .value = 1};
	struct macnv_vk_push p_fail[2] = {
		{.va = va2, .size_bytes = 4096u, .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		p_sync,
	};
	struct macnv_msg_hdr fh[2];
	uint8_t *fp[2];
	const uint32_t req_fail =
		build_exec_msg(&a, 0u, ch, p_fail, 2, NULL, 0, &s_op, 1, &fh[0], &fp[0]);
	(void)build_exec_msg(&a, MACNV_FLAG_NOREPLY, ch, p_fail, 2, NULL, 0, NULL, 0, &fh[1],
	                     &fp[1]);

	g_mvk.fail_submit = -MACNV_LX_EIO;
	const int subs_before = g_mvk.submits;
	macnvd_vk_handle_exec_batch(g_vk, a.sv[1], &a.cc, &a.vc, fh, (const uint8_t *const *)fp,
	                            2u);
	free(fp[0]);
	free(fp[1]);
	g_mvk.fail_submit = 0;

	/* Replying M_0 MUST receive exact -MACNV_LX_EIO reply immediately (no hang, no status=0)
	 * and M_0's pin must be unwound cleanly so b2 can unmap/free. */
	CHECK(readable(&a));
	CHECK_EQ(cl_recv(&a, req_fail, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), -MACNV_LX_EIO);
	/* M_0 must not have been retried (only M_1 could submit after M_0 failed). */
	CHECK_EQ(g_mvk.submits - subs_before, 1);
	mvk_gpu_retire();
	struct macnv_vk_bind_op unmap2 = op_plain(MACNV_VK_BIND_UNMAP, va2, sz);
	CHECK_EQ(vm_bind(&a, vm, &unmap2, 1, NULL, 0, NULL, 0), 0);
	struct macnv_vk_id_req fq2 = {.id = b2.bo_id};
	CHECK_EQ(rpc(&a, MACNV_OP_VK_BO_FREE, &fq2, sizeof(fq2), NULL, 0), 0);

	g_mvk.gpu_auto = 1;
	cl_close(&a);
	CHECK_EQ(mvk_live_total(), 0);
}

static void test_writer_range_overflow_and_epoch_ring_cap(void)
{
	struct cl a;
	cl_open(&a);
	const uint32_t vm = dev_create(&a, NULL, NULL);
	const uint32_t ch1 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint32_t ch2 = chan_new(&a, vm, MACNV_VK_ENGINE_ALL);
	const uint64_t bo_sz = 2u * MACNV_VK_PAGE_BYTES;
	struct macnv_vk_bo_alloc_resp b = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, bo_sz, &b, NULL),
	         0);
	const uint64_t va = MACNV_VK_MIRROR_VA_START + (16ull << 20);
	struct macnv_vk_bind_op mop = op_map(b.bo_id, va, bo_sz, 0, MACNV_VK_PTE_KIND_PITCH);
	CHECK_EQ(vm_bind(&a, vm, &mop, 1, NULL, 0, NULL, 0), 0);

	g_mvk.gpu_auto = 0;

	/* 1. 129 MIRROR_WRITE_RANGE pushes (overflow > 128) targeting only page 0 must fall back to
	 *    full-VM invalidation so page 1 is also invalidated and copied on the next read! */
	struct macnv_vk_push p_sync = {
		.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC};
	CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();

	struct macnv_vk_push ovf_pushes[130];
	for (uint32_t i = 0; i < 129u; i++) {
		ovf_pushes[i] = (struct macnv_vk_push){
			.va = va,
			.size_bytes = MACNV_VK_PAGE_BYTES,
			.flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE,
		};
	}
	ovf_pushes[129] = (struct macnv_vk_push){.va = VA(16), .size_bytes = 64, .flags = 0};
	CHECK_EQ(vk_exec(&a, ch1, ovf_pushes, 130u, NULL, 0, NULL, 0), 0);
	mvk_gpu_retire();

	g_mvk.last_nmirrors = 0;
	CHECK_EQ(vk_exec(&a, ch1, &p_sync, 1, NULL, 0, NULL, 0), 0);
	CHECK_EQ(g_mvk.last_nmirrors, 1u);
	CHECK_EQ(g_mvk.last_mirrors[0].size_bytes, bo_sz); /* both pages copied! */
	mvk_gpu_retire();

	/* 2. Pin epoch #1 on ch1 (page 0), then submit & retire 2047 writes on ch2 (page 1) so
	 *    next_epoch - min_live_epoch == 2048 (ring saturated!). Submit #2049 must defer
	 *    (-EAGAIN) and proceed cleanly as soon as ch1's pinned epoch #1 retires. */
	struct macnv_vk_push p_w0[2] = {
		{.va = va,
	         .size_bytes = MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = 0},
	};
	struct macnv_vk_push p_w1[2] = {
		{.va = va + MACNV_VK_PAGE_BYTES,
	         .size_bytes = MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = 0},
	};
	CHECK_EQ(vk_exec(&a, ch1, p_w0, 2, NULL, 0, NULL, 0), 0);
	struct mvk_chan *mch1 = g_mvk.subs[g_mvk.nsubs - 1].ch;
	struct mvk_chan *mch2 = NULL;
	for (uint32_t i = 0; i < 2047u; i++) {
		CHECK_EQ(vk_exec(&a, ch2, p_w1, 2, NULL, 0, NULL, 0), 0);
		if (!mch2)
			mch2 = g_mvk.subs[g_mvk.nsubs - 1].ch;
		CHECK(mvk_gpu_retire_one(mch2));
	}
	const uint32_t req_2049 = exec_send(&a, 0, ch2, p_w1, 2, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	CHECK(mvk_gpu_retire_one(mch1));
	CHECK_EQ(macnvd_vk_poll_timeout_ms(g_vk), 0);
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_2049, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);

	/* 3. H2 regression: multi-batch reader (> 4096 disjoint VA mappings) stashed after ring
	 *    wrap (>= 2048 epochs) must NOT erase a post-stash live epoch written by ch2 during
	 *    chunk-1 deferral! */
	mvk_gpu_retire();
	const uint32_t mb_runs_need = 4100u; /* > VK_MIRROR_MAX_RUNS (4096) -> 2 chunks */
	const uint64_t mb_bo_sz = (uint64_t)mb_runs_need * MACNV_VK_PAGE_BYTES;
	struct macnv_vk_bo_alloc_resp mb_b = {0};
	CHECK_EQ(bo_alloc(&a, vm, MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED, mb_bo_sz, &mb_b,
	                  NULL),
	         0);
	uint8_t *mb_cpu = g_mvk.slabs[mb_b.slab_id].base + mb_b.slab_offset;
	const uint64_t mb_va = MACNV_VK_MIRROR_VA_START + (64ull << 20);
	/* Map 4100 separate 4 KiB pages with 4 KiB VA gaps so whole-mirror overflow still produces
	 * 4100 non-coalescable mirror runs (2 multi-batch chunks: 4096 + 4). */
	struct macnv_vk_bind_op mb_ops[64];
	for (uint32_t i = 0; i < mb_runs_need;) {
		uint32_t batch = mb_runs_need - i;
		if (batch > 64u)
			batch = 64u;
		for (uint32_t k = 0; k < batch; k++) {
			const uint32_t idx = i + k;
			mb_ops[k] =
				op_map(mb_b.bo_id, mb_va + (uint64_t)idx * 2u * MACNV_VK_PAGE_BYTES,
			               MACNV_VK_PAGE_BYTES, (uint64_t)idx * MACNV_VK_PAGE_BYTES,
			               MACNV_VK_PTE_KIND_PITCH);
			mb_cpu[(size_t)idx * MACNV_VK_PAGE_BYTES] = 0x55;
		}
		CHECK_EQ(vm_bind(&a, vm, mb_ops, batch, NULL, 0, NULL, 0), 0);
		i += batch;
	}
	/* ring_cap = 1 lets chunk 0 (4096 runs) submit and defers chunk 1 (last 4 runs). */
	g_mvk.ring_cap = 1;
	const uint32_t req_mb = exec_send(&a, 0, ch1, &p_sync, 1, NULL, 0, NULL, 0);
	CHECK(!readable(&a));

	/* While ch1's chunk 1 is deferred (post-ring-wrap! epoch_ring already wrapped past 2048),
	 * ch2 submits a live write to the last mapped page (inside chunk 1!). */
	const uint64_t last_pg_va =
		mb_va + (uint64_t)(mb_runs_need - 1u) * 2u * MACNV_VK_PAGE_BYTES;
	struct macnv_vk_push p_w_last[2] = {
		{.va = last_pg_va,
	         .size_bytes = MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = 0},
	};
	g_mvk.ring_cap = 0;
	CHECK_EQ(vk_exec(&a, ch2, p_w_last, 2, NULL, 0, NULL, 0), 0);

	/* Retire ONLY ch1's chunk 0 so ch1 finishes chunk 1 while ch2's write stays live! */
	CHECK(mvk_gpu_retire_one(mch1));
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_mb, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);

	/* Now a reader on ch1 scanning last_pg_va MUST block on ch2's still-live write epoch
	 * (proving chunk 1's commit_mb_runs did NOT erase ch2's post-stash epoch!). */
	struct macnv_vk_push p_r_last[2] = {
		{.va = last_pg_va,
	         .size_bytes = MACNV_VK_PAGE_BYTES,
	         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = VA(16), .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
	};
	const uint32_t req_h2_blk = exec_send(&a, 0, ch1, p_r_last, 2, NULL, 0, NULL, 0);
	CHECK(!readable(&a));
	mvk_gpu_retire();
	macnvd_vk_tick(g_vk, macnvd_vk_now_ns());
	CHECK_EQ(cl_recv(&a, req_h2_blk, MACNV_OP_VK_EXEC, NULL, 0, NULL, NULL), 0);

	mvk_gpu_retire();
	g_mvk.gpu_auto = 1;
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
	broken = g_mvk_ops;
	broken.chan_idle = NULL;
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
	test_exec_queued_for_ring_room();
	test_failed_exec_wakes_waits();
	test_queued_exec_precedes_latch();
	test_chan_destroy_with_work_in_flight();
	test_disconnect_retires_busy_channels();
	test_failed_bind_wakes_waits();
	test_waits_answered_in_arrival_order();
	test_bind_checked_before_running();
	test_ranges_at_scale();
	test_vm_faulted_wakes_waits();
	test_vm_faulted_wait_any_and_all();
	test_vm_faulted_rechecks_satisfied();
	test_vm_faulted_check_is_throttled();
	test_bo_export_import();
	test_export_limits();
	test_gart_uncached_flag();
	test_gart_mirrored_and_neon_diff();
	test_mirror_overmap_rollback_and_fault_drain();
	test_mirror_multibatch_eagain_no_livelock();
	test_hash_page_4k_collision_regression();
	test_mirror_multichannel_drain_and_bo_lifetime();
	test_mirror_vram_headroom_floor();
	test_mirror_faulted_vm_bind_does_not_hang();
	test_mirror_bind_no_head_of_line_blocking();
	test_mirror_chan_destroy_busy_no_leak();
	test_mirror_stats_and_mb_stale_hash_aba();
	test_mirror_scan_diagnostics();
	test_gart_diagnostics_and_disconnect_peak();
	test_hash_page_single_bit_flips();
	test_hash_page_rejects_one_round_differential();
	test_mirror_parallel_scan_worker_parity();
	test_mirror_pool_selective_wake_and_rxq_telemetry();
	test_mirror_pool_stale_wake_interleaving();
	test_mirror_pool_back_to_back_jobs_stress();
	test_mirror_parallel_dirty_overflow_falls_back_to_whole();
	test_vk_fault_diagnostics_journal();
	test_vk_fault_journal_boundaries_and_wraparound();
	test_mirror_ranged_drain_and_lazy_hash_valid();
	test_mirror_pin_max_fence_and_partial_retire();
	test_other_mirror_busy_preserves_ranged_scope();
	test_drain_block_telemetry_and_bounded_poll_timeout();
	test_writer_declared_ep_copied_live_and_parallel();
	test_writer_same_exec_rw_and_foreign_epoch_blocking();
	test_writer_pending_remap_cancel_and_chan_release();
	test_writer_range_overflow_and_epoch_ring_cap();
	test_exec_batch_coalescing_and_pin_lifetime();
	test_exec_batch_boundaries_and_midbatch_eagain();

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
