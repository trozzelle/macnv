/*
 * macnvd CUDA backend tests (offline): the whole Wire v3 CUDA handler runs against a mock driver
 * that counts every live allocation, module, kernel, stream, event and graph.
 *
 * Covered: per-client handle isolation across two concurrent clients, the full resource
 * lifecycle, sticky NOREPLY error latching, crash-disconnect cleanup with exactly zero leaks and
 * the teardown order, telemetry and read-only power, and pinned slabs (per-client slab owners,
 * NOREPLY refusal, fd delivery rollback, failing frees that never double-free, slabs retained
 * until the peer process exits, released outside the device lock, through a liveness hook and
 * through the real kqueue process watch).
 *
 * Replies travel over a real AF_UNIX socketpair through macnv_wire_send()/macnv_wire_recv().
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnvd_cuda.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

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

/* ------------------------------------------------------------------------- */
/* Mock driver                                                               */
/* ------------------------------------------------------------------------- */

enum kind {
	K_ALLOC,
	K_MODULE,
	K_KERNEL,
	K_STREAM,
	K_EVENT,
	K_GRAPH,
	K_COUNT,
};

/* Teardown log entries, in the order the daemon is required to release things. */
enum logop {
	L_SYNC = 1,
	L_GRAPH_DESTROY,
	L_EVENT_DESTROY,
	L_STREAM_DESTROY,
	L_KERNEL_RELEASE,
	L_MODULE_UNLOAD,
	L_FREE,
};

struct obj {
	int kind;
	int module_has_global;
	uint64_t global_addr;
	int captured_launches;
};

struct mem {
	uint64_t addr;
	size_t n;
	uint8_t *data;
	int is_global;
};

#define MAX_MEM 64
#define MAX_LOG 256

struct mock {
	struct mem mem[MAX_MEM];
	int nmem;
	uint64_t next_addr;
	int live[K_COUNT];

	int log[MAX_LOG];
	int nlog;

	int init_calls, shutdown_calls;
	int init_fail, props_fail;

	int launch_status;
	int launches;
	void *last_launch_stream;
	void *last_launch_kernel;
	uint32_t last_grid[3], last_block[3], last_dyn_smem;
	uint8_t last_params[64];
	size_t last_params_len;

	int syncs, waits, event_ready, graph_launches;
	struct obj *capturing; /* stream being captured, or NULL */
	int captured_launches;

	struct macnv_driver_sensors sensors;
	uint64_t free_bytes, total_bytes;
	uint64_t elapsed_ns;
};

static struct mock g_m;

static struct obj *new_obj(int kind)
{
	struct obj *o = calloc(1, sizeof(*o));

	o->kind = kind;
	g_m.live[kind]++;
	return o;
}

/* Frees a live object of `kind`; a stale or foreign handle trips ASan and the CHECK. */
static int del_obj(void *p, int kind)
{
	struct obj *o = p;

	if (!p || o->kind != kind) {
		CHECK(!"driver handle has the wrong kind");
		return -MACNV_LX_EINVAL;
	}
	o->kind = -1;
	free(o);
	g_m.live[kind]--;
	return 0;
}

static int is_live(void *p, int kind)
{
	return p && ((struct obj *)p)->kind == kind;
}

static void mock_log(int op)
{
	if (g_m.nlog < MAX_LOG)
		g_m.log[g_m.nlog++] = op;
}

static struct mem *mem_new(size_t n, int is_global)
{
	struct mem *m;

	if (g_m.nmem == MAX_MEM)
		return NULL;
	m = &g_m.mem[g_m.nmem++];
	m->addr = g_m.next_addr;
	g_m.next_addr += (((uint64_t)n + 0xffffu) & ~0xffffull) + 0x10000u;
	m->n = n;
	m->data = calloc(1, n);
	m->is_global = is_global;
	return m;
}

/* The region containing [addr, addr + n); NULL when any part is unmapped. */
static struct mem *mem_find(uint64_t addr, size_t n)
{
	for (int i = 0; i < g_m.nmem; i++) {
		struct mem *m = &g_m.mem[i];

		if (m->data && addr >= m->addr && addr - m->addr <= m->n &&
		    n <= m->n - (addr - m->addr))
			return m;
	}
	return NULL;
}

static int mock_init(void *ctx, const struct macnvd_cuda_config *cfg,
                     struct macnv_cuda_info_resp *info, char *chip, size_t chip_sz)
{
	(void)ctx;
	(void)cfg;
	g_m.init_calls++;
	if (g_m.init_fail)
		return -MACNV_LX_ENODEV;
	info->vendor_id = 0x10de;
	info->device_id = 0x2504;
	info->revision_id = 0xa1;
	snprintf(chip, chip_sz, "GA106");
	return 0;
}

static void mock_shutdown(void *ctx)
{
	(void)ctx;
	g_m.shutdown_calls++;
}

static int mock_get_props(void *ctx, struct macnv_cuda_info_resp *out)
{
	(void)ctx;
	if (g_m.props_fail)
		return -MACNV_LX_EIO;
	memset(out, 0, sizeof(*out));
	out->cc_major = 8;
	out->cc_minor = 6;
	out->sm_count = 28;
	out->warp_size = 32;
	out->max_threads_per_block = 1024;
	out->max_shared_per_block = 49152;
	out->max_shared_per_sm = 102400;
	out->total_mem = 12ull << 30;
	snprintf(out->name, sizeof(out->name), "NVIDIA GeForce RTX 3060");
	return 0;
}

static int mock_mem_info(void *ctx, uint64_t *free_bytes, uint64_t *total_bytes)
{
	(void)ctx;
	*free_bytes = g_m.free_bytes;
	*total_bytes = g_m.total_bytes;
	return 0;
}

static int mock_malloc(void *ctx, size_t nbytes, uint64_t *out)
{
	struct mem *m;

	(void)ctx;
	if (nbytes > (1u << 20))
		return -MACNV_LX_ENOMEM;
	m = mem_new(nbytes, 0);
	if (!m)
		return -MACNV_LX_ENOMEM;
	g_m.live[K_ALLOC]++;
	*out = m->addr;
	return 0;
}

static int mock_free(void *ctx, uint64_t devptr)
{
	(void)ctx;
	for (int i = 0; i < g_m.nmem; i++) {
		struct mem *m = &g_m.mem[i];

		if (m->data && !m->is_global && m->addr == devptr) {
			free(m->data);
			m->data = NULL;
			g_m.live[K_ALLOC]--;
			mock_log(L_FREE);
			return 0;
		}
	}
	CHECK(!"free of an address the driver does not hold");
	return -MACNV_LX_EINVAL;
}

static int mock_htod(void *ctx, void *stream, uint64_t dst, const void *src, size_t n)
{
	struct mem *m = mem_find(dst, n);

	(void)ctx;
	CHECK(is_live(stream, K_STREAM));
	if (!m)
		return -MACNV_LX_EFAULT;
	memcpy(m->data + (dst - m->addr), src, n);
	return 0;
}

static int mock_dtoh(void *ctx, void *stream, void *dst, uint64_t src, size_t n)
{
	struct mem *m = mem_find(src, n);

	(void)ctx;
	CHECK(is_live(stream, K_STREAM));
	if (!m)
		return -MACNV_LX_EFAULT;
	memcpy(dst, m->data + (src - m->addr), n);
	return 0;
}

static int mock_dtod(void *ctx, void *stream, uint64_t dst, uint64_t src, size_t n)
{
	struct mem *d = mem_find(dst, n), *s = mem_find(src, n);

	(void)ctx;
	CHECK(is_live(stream, K_STREAM));
	if (!d || !s)
		return -MACNV_LX_EFAULT;
	memmove(d->data + (dst - d->addr), s->data + (src - s->addr), n);
	return 0;
}

static int mock_memset(void *ctx, void *stream, uint64_t dst, uint32_t value, size_t n)
{
	struct mem *m = mem_find(dst, n);

	(void)ctx;
	CHECK(is_live(stream, K_STREAM));
	if (!m)
		return -MACNV_LX_EFAULT;
	memset(m->data + (dst - m->addr), (int)(value & 0xffu), n);
	return 0;
}

static size_t g_last_mod_len;
static uint8_t g_last_mod_tail[4];

static int mock_module_load(void *ctx, const void *image, size_t len, void **out)
{
	(void)ctx;
	if (len < 4 || memcmp(image,
	                      "\x7f"
	                      "ELF",
	                      4) != 0)
		return -MACNV_LX_EINVAL;
	g_last_mod_len = len;
	memcpy(g_last_mod_tail, (const uint8_t *)image + len - 4u, 4u);
	*out = new_obj(K_MODULE);
	return 0;
}

static int mock_module_unload(void *ctx, void *mod)
{
	(void)ctx;
	mock_log(L_MODULE_UNLOAD);
	return del_obj(mod, K_MODULE);
}

static int mock_get_kernel(void *ctx, void *mod, const char *name, void **out,
                           struct macnv_cuda_get_kernel_resp *info)
{
	(void)ctx;
	CHECK(is_live(mod, K_MODULE));
	if (strcmp(name, "vecadd") != 0)
		return -MACNV_LX_ENOENT;
	info->num_params = 3;
	info->param_base = 0x160;
	info->regs = 32;
	info->static_smem = 0;
	info->max_threads = 1024;
	for (uint32_t i = 0; i < 3; i++) {
		info->params[i].offset = (uint16_t)(i * 8u);
		info->params[i].size = 8;
	}
	*out = new_obj(K_KERNEL);
	return 0;
}

static int mock_get_global(void *ctx, void *mod, const char *name, uint64_t *devptr,
                           uint64_t *nbytes)
{
	struct obj *o = mod;

	(void)ctx;
	CHECK(is_live(mod, K_MODULE));
	if (strcmp(name, "g_const") != 0)
		return -MACNV_LX_ENOENT;
	if (!o->module_has_global) {
		struct mem *m = mem_new(16, 1);

		o->module_has_global = 1;
		o->global_addr = m->addr;
	}
	*devptr = o->global_addr;
	*nbytes = 16;
	return 0;
}

static void mock_kernel_release(void *ctx, void *kernel)
{
	(void)ctx;
	mock_log(L_KERNEL_RELEASE);
	(void)del_obj(kernel, K_KERNEL);
}

static int mock_launch(void *ctx, void *stream, void *kernel, uint32_t gx, uint32_t gy, uint32_t gz,
                       uint32_t bx, uint32_t by, uint32_t bz, uint32_t dyn_smem, const void *params,
                       size_t params_len)
{
	(void)ctx;
	CHECK(is_live(stream, K_STREAM));
	CHECK(is_live(kernel, K_KERNEL));
	g_m.launches++;
	g_m.last_launch_stream = stream;
	g_m.last_launch_kernel = kernel;
	g_m.last_grid[0] = gx;
	g_m.last_grid[1] = gy;
	g_m.last_grid[2] = gz;
	g_m.last_block[0] = bx;
	g_m.last_block[1] = by;
	g_m.last_block[2] = bz;
	g_m.last_dyn_smem = dyn_smem;
	g_m.last_params_len = params_len;
	if (params_len <= sizeof(g_m.last_params) && params)
		memcpy(g_m.last_params, params, params_len);
	if (g_m.capturing == stream)
		g_m.captured_launches++;
	return g_m.launch_status;
}

static int mock_stream_create(void *ctx, uint32_t flags, void **out)
{
	(void)ctx;
	(void)flags;
	*out = new_obj(K_STREAM);
	return 0;
}

static int mock_stream_destroy(void *ctx, void *stream)
{
	(void)ctx;
	mock_log(L_STREAM_DESTROY);
	return del_obj(stream, K_STREAM);
}

static int mock_stream_sync(void *ctx, void *stream)
{
	(void)ctx;
	CHECK(is_live(stream, K_STREAM));
	g_m.syncs++;
	mock_log(L_SYNC);
	return 0;
}

static int mock_stream_wait_event(void *ctx, void *stream, void *event)
{
	(void)ctx;
	CHECK(is_live(stream, K_STREAM));
	CHECK(is_live(event, K_EVENT));
	g_m.waits++;
	return 0;
}

static int mock_event_create(void *ctx, uint32_t flags, void **out)
{
	(void)ctx;
	(void)flags;
	*out = new_obj(K_EVENT);
	return 0;
}

static int mock_event_destroy(void *ctx, void *event)
{
	(void)ctx;
	mock_log(L_EVENT_DESTROY);
	return del_obj(event, K_EVENT);
}

static int mock_event_record(void *ctx, void *event, void *stream)
{
	(void)ctx;
	CHECK(is_live(event, K_EVENT));
	CHECK(is_live(stream, K_STREAM));
	return 0;
}

static int mock_event_sync(void *ctx, void *event)
{
	(void)ctx;
	CHECK(is_live(event, K_EVENT));
	return 0;
}

static int mock_event_query(void *ctx, void *event, int *complete)
{
	(void)ctx;
	CHECK(is_live(event, K_EVENT));
	*complete = g_m.event_ready;
	return 0;
}

static int mock_event_elapsed(void *ctx, void *start, void *end, uint64_t *ns)
{
	(void)ctx;
	CHECK(is_live(start, K_EVENT));
	CHECK(is_live(end, K_EVENT));
	*ns = g_m.elapsed_ns;
	return 0;
}

static int mock_graph_begin(void *ctx, void *stream, uint32_t mode)
{
	(void)ctx;
	(void)mode;
	CHECK(is_live(stream, K_STREAM));
	g_m.capturing = stream;
	g_m.captured_launches = 0;
	return 0;
}

static int mock_graph_end(void *ctx, void *stream, void **out)
{
	struct obj *g;

	(void)ctx;
	CHECK(g_m.capturing == stream);
	g_m.capturing = NULL;
	g = new_obj(K_GRAPH);
	g->captured_launches = g_m.captured_launches;
	*out = g;
	return 0;
}

static int mock_graph_launch(void *ctx, void *stream, void *graph)
{
	(void)ctx;
	CHECK(is_live(stream, K_STREAM));
	CHECK(is_live(graph, K_GRAPH));
	g_m.graph_launches += ((struct obj *)graph)->captured_launches;
	return 0;
}

static int mock_graph_destroy(void *ctx, void *stream, void *graph)
{
	(void)ctx;
	/* The stream a graph is torn down on must still exist. */
	CHECK(is_live(stream, K_STREAM));
	mock_log(L_GRAPH_DESTROY);
	return del_obj(graph, K_GRAPH);
}

static int mock_sensors(void *ctx, struct macnv_driver_sensors *out)
{
	(void)ctx;
	*out = g_m.sensors;
	return 0;
}

static struct macnvd_ops g_ops = {
	.init = mock_init,
	.shutdown = mock_shutdown,
	.get_props = mock_get_props,
	.mem_info = mock_mem_info,
	.malloc_dev = mock_malloc,
	.free_dev = mock_free,
	.memcpy_htod = mock_htod,
	.memcpy_dtoh = mock_dtoh,
	.memcpy_dtod = mock_dtod,
	.memset_dev = mock_memset,
	.module_load = mock_module_load,
	.module_unload = mock_module_unload,
	.get_kernel = mock_get_kernel,
	.get_global = mock_get_global,
	.kernel_release = mock_kernel_release,
	.launch = mock_launch,
	.stream_create = mock_stream_create,
	.stream_destroy = mock_stream_destroy,
	.stream_sync = mock_stream_sync,
	.stream_wait_event = mock_stream_wait_event,
	.event_create = mock_event_create,
	.event_destroy = mock_event_destroy,
	.event_record = mock_event_record,
	.event_sync = mock_event_sync,
	.event_query = mock_event_query,
	.event_elapsed = NULL,
	.graph_begin = mock_graph_begin,
	.graph_end = mock_graph_end,
	.graph_launch = mock_graph_launch,
	.graph_destroy = mock_graph_destroy,
	.sensors = mock_sensors,
};

static void mock_reset(void)
{
	for (int i = 0; i < g_m.nmem; i++)
		free(g_m.mem[i].data);
	memset(&g_m, 0, sizeof(g_m));
	g_m.next_addr = 0x7000000000ull;
	g_m.event_ready = 1;
	g_m.free_bytes = 10ull << 30;
	g_m.total_bytes = 12ull << 30;
}

static int live_total(void)
{
	int n = 0;

	for (int i = 0; i < K_COUNT; i++)
		n += g_m.live[i];
	return n;
}

/* ------------------------------------------------------------------------- */
/* RPC plumbing                                                              */
/* ------------------------------------------------------------------------- */

static int g_sv[2];
static uint32_t g_req_id;
static struct macnvd_cuda_device *g_dev;

static int socket_readable(void)
{
	struct pollfd p = {.fd = g_sv[1], .events = POLLIN};

	return poll(&p, 1, 0) > 0 && (p.revents & POLLIN);
}

/*
 * One request/reply exchange for a client slot. `a` and `b` are concatenated into the payload.
 * NOREPLY requests return 0 and must leave the socket empty.
 */
static int32_t rpc_op(struct macnv_client **slot, uint16_t op, uint32_t flags, const void *a,
                      size_t alen, const void *b, size_t blen, void *resp, size_t resp_cap,
                      uint32_t *resp_len)
{
	struct macnv_msg_hdr hdr, rh;
	uint8_t *payload = NULL, *rp = NULL;
	uint32_t nfds = 0;
	int fds[4];
	int rc;

	if (alen + blen > 0) {
		payload = malloc(alen + blen);
		if (alen)
			memcpy(payload, a, alen);
		if (blen)
			memcpy(payload + alen, b, blen);
	}
	memset(&hdr, 0, sizeof(hdr));
	hdr.magic = MACNV_WIRE_MAGIC;
	hdr.version = MACNV_WIRE_VERSION;
	hdr.op = op;
	hdr.flags = flags;
	hdr.req_id = ++g_req_id;
	hdr.payload_len = (uint32_t)(alen + blen);

	macnvd_cuda_handle(g_dev, g_sv[0], slot, &hdr, payload);
	free(payload);

	if (flags & MACNV_FLAG_NOREPLY) {
		CHECK(!socket_readable());
		return 0;
	}
	rc = macnv_wire_recv(g_sv[1], &rh, &rp, fds, &nfds, 4);
	CHECK_EQ(rc, 0);
	if (rc != 0)
		return rc;
	CHECK_EQ(rh.op, op);
	CHECK_EQ(rh.req_id, hdr.req_id);
	CHECK_EQ(rh.flags, 0);
	CHECK_EQ(nfds, 0);
	if (rh.status != 0)
		CHECK_EQ(rh.payload_len, 0);
	if (resp_len)
		*resp_len = rh.payload_len;
	if (resp && rp)
		memcpy(resp, rp, rh.payload_len < resp_cap ? rh.payload_len : resp_cap);
	free(rp);
	return rh.status;
}

static int32_t rpc_fd(struct macnv_client **slot, uint16_t op, uint32_t flags, const void *a,
                      size_t alen, int in_fd, void *resp, size_t resp_cap, uint32_t *resp_len)
{
	struct macnv_msg_hdr hdr, rh;
	uint8_t *rp = NULL;
	uint32_t nfds = 0;
	int fds[4];
	int rc;

	memset(&hdr, 0, sizeof(hdr));
	hdr.magic = MACNV_WIRE_MAGIC;
	hdr.version = MACNV_WIRE_VERSION;
	hdr.op = op;
	hdr.flags = flags;
	hdr.req_id = ++g_req_id;
	hdr.payload_len = (uint32_t)alen;

	macnvd_cuda_handle_fd(g_dev, g_sv[0], slot, &hdr, (const uint8_t *)a, in_fd);

	if (flags & MACNV_FLAG_NOREPLY) {
		CHECK(!socket_readable());
		return 0;
	}
	rc = macnv_wire_recv(g_sv[1], &rh, &rp, fds, &nfds, 4);
	CHECK_EQ(rc, 0);
	if (rc != 0)
		return rc;
	CHECK_EQ(rh.op, op);
	CHECK_EQ(rh.req_id, hdr.req_id);
	CHECK_EQ(rh.flags, 0);
	CHECK_EQ(nfds, 0);
	if (rh.status != 0)
		CHECK_EQ(rh.payload_len, 0);
	if (resp_len)
		*resp_len = rh.payload_len;
	if (resp && rp)
		memcpy(resp, rp, rh.payload_len < resp_cap ? rh.payload_len : resp_cap);
	free(rp);
	return rh.status;
}

static int32_t rpc(struct macnv_client **slot, uint16_t op, const void *a, size_t alen,
                   const void *b, size_t blen, void *resp, size_t resp_cap, uint32_t *resp_len)
{
	return rpc_op(slot, op, 0, a, alen, b, blen, resp, resp_cap, resp_len);
}

#define CLIENT struct macnv_client **c

static int32_t c_malloc(CLIENT, uint64_t nbytes, uint64_t *dp)
{
	struct macnv_cuda_malloc_req q = {.nbytes = nbytes};
	struct macnv_cuda_malloc_resp r = {0};
	int32_t st = rpc(c, MACNV_OP_CUDA_MALLOC, &q, sizeof(q), NULL, 0, &r, sizeof(r), NULL);

	if (dp)
		*dp = r.devptr;
	return st;
}

static int32_t c_free(CLIENT, uint64_t dp)
{
	struct macnv_cuda_free_req q = {.devptr = dp};

	return rpc(c, MACNV_OP_CUDA_FREE, &q, sizeof(q), NULL, 0, NULL, 0, NULL);
}

static int32_t c_htod(CLIENT, uint64_t stream, uint64_t dst, const void *data, uint64_t n)
{
	struct macnv_cuda_memcpy_htod_req q = {.stream_id = stream, .dst_devptr = dst, .nbytes = n};

	return rpc(c, MACNV_OP_CUDA_MEMCPY_HTOD, &q, sizeof(q), data, (size_t)n, NULL, 0, NULL);
}

static int32_t c_dtoh(CLIENT, uint64_t stream, uint64_t src, uint64_t n, void *out)
{
	struct macnv_cuda_memcpy_dtoh_req q = {.stream_id = stream, .src_devptr = src, .nbytes = n};
	uint32_t got = 0;
	int32_t st =
		rpc(c, MACNV_OP_CUDA_MEMCPY_DTOH, &q, sizeof(q), NULL, 0, out, (size_t)n, &got);

	if (st == 0)
		CHECK_EQ(got, n);
	return st;
}

static int32_t c_dtod(CLIENT, uint64_t stream, uint64_t dst, uint64_t src, uint64_t n)
{
	struct macnv_cuda_memcpy_dtod_req q = {
		.stream_id = stream, .dst_devptr = dst, .src_devptr = src, .nbytes = n};

	return rpc(c, MACNV_OP_CUDA_MEMCPY_DTOD, &q, sizeof(q), NULL, 0, NULL, 0, NULL);
}

static int32_t c_memset(CLIENT, uint64_t stream, uint64_t dst, uint32_t value, uint64_t n)
{
	struct macnv_cuda_memset_req q = {
		.stream_id = stream, .dst_devptr = dst, .nbytes = n, .value = value};

	return rpc(c, MACNV_OP_CUDA_MEMSET, &q, sizeof(q), NULL, 0, NULL, 0, NULL);
}

static int32_t c_mod_load(CLIENT, const void *image, uint64_t n, uint64_t *id)
{
	struct macnv_cuda_module_load_req q = {.nbytes = n};
	struct macnv_cuda_handle_resp r = {0};
	int32_t st = rpc(c, MACNV_OP_CUDA_MODULE_LOAD, &q, sizeof(q), image, (size_t)n, &r,
	                 sizeof(r), NULL);

	if (id)
		*id = r.handle;
	return st;
}

static int32_t c_handle_op(CLIENT, uint16_t op, uint64_t handle)
{
	struct macnv_cuda_handle_req q = {.handle = handle};

	return rpc(c, op, &q, sizeof(q), NULL, 0, NULL, 0, NULL);
}

static int32_t c_get_kernel(CLIENT, uint64_t mod, const char *name,
                            struct macnv_cuda_get_kernel_resp *r)
{
	struct macnv_cuda_get_kernel_req q = {.module_id = mod, .name_len = (uint32_t)strlen(name)};

	memset(r, 0, sizeof(*r));
	return rpc(c, MACNV_OP_CUDA_GET_KERNEL, &q, sizeof(q), name, strlen(name), r, sizeof(*r),
	           NULL);
}

static int32_t c_get_global(CLIENT, uint64_t mod, const char *name,
                            struct macnv_cuda_get_global_resp *r)
{
	struct macnv_cuda_get_global_req q = {.module_id = mod, .name_len = (uint32_t)strlen(name)};

	memset(r, 0, sizeof(*r));
	return rpc(c, MACNV_OP_CUDA_GET_GLOBAL, &q, sizeof(q), name, strlen(name), r, sizeof(*r),
	           NULL);
}

static int32_t c_launch_flags(CLIENT, uint32_t flags, uint64_t stream, uint64_t kernel, uint32_t gx,
                              uint32_t bx, const void *params, uint32_t plen)
{
	struct macnv_cuda_launch_req q = {
		.stream_id = stream,
		.kernel_id = kernel,
		.gx = gx,
		.gy = 1,
		.gz = 1,
		.bx = bx,
		.by = 1,
		.bz = 1,
		.dyn_smem = 128,
		.params_len = plen,
	};

	return rpc_op(c, MACNV_OP_CUDA_LAUNCH, flags, &q, sizeof(q), params, plen, NULL, 0, NULL);
}

static int32_t c_launch(CLIENT, uint64_t stream, uint64_t kernel, const void *params, uint32_t plen)
{
	return c_launch_flags(c, 0, stream, kernel, 4, 64, params, plen);
}

static int32_t c_create(CLIENT, uint16_t op, uint64_t *id)
{
	struct macnv_cuda_create_req q = {0};
	struct macnv_cuda_handle_resp r = {0};
	int32_t st = rpc(c, op, &q, sizeof(q), NULL, 0, &r, sizeof(r), NULL);

	if (id)
		*id = r.handle;
	return st;
}

static int32_t c_record(CLIENT, uint64_t event, uint64_t stream)
{
	struct macnv_cuda_event_record_req q = {.event_id = event, .stream_id = stream};

	return rpc(c, MACNV_OP_CUDA_EVENT_RECORD, &q, sizeof(q), NULL, 0, NULL, 0, NULL);
}

static int32_t c_wait_event(CLIENT, uint64_t stream, uint64_t event)
{
	struct macnv_cuda_stream_wait_event_req q = {.stream_id = stream, .event_id = event};

	return rpc(c, MACNV_OP_CUDA_STREAM_WAIT_EVENT, &q, sizeof(q), NULL, 0, NULL, 0, NULL);
}

static int32_t c_query(CLIENT, uint64_t event, uint32_t *ready)
{
	struct macnv_cuda_handle_req q = {.handle = event};
	struct macnv_cuda_event_query_resp r = {0};
	int32_t st = rpc(c, MACNV_OP_CUDA_EVENT_QUERY, &q, sizeof(q), NULL, 0, &r, sizeof(r), NULL);

	*ready = r.ready;
	return st;
}

static int32_t c_elapsed(CLIENT, uint64_t a, uint64_t b, uint64_t *ns)
{
	struct macnv_cuda_event_elapsed_req q = {.start_event_id = a, .end_event_id = b};
	struct macnv_cuda_event_elapsed_resp r = {0};
	int32_t st =
		rpc(c, MACNV_OP_CUDA_EVENT_ELAPSED, &q, sizeof(q), NULL, 0, &r, sizeof(r), NULL);

	*ns = r.elapsed_ns;
	return st;
}

static int32_t c_graph_begin(CLIENT, uint64_t stream)
{
	struct macnv_cuda_graph_begin_req q = {.stream_id = stream};

	return rpc(c, MACNV_OP_CUDA_GRAPH_BEGIN, &q, sizeof(q), NULL, 0, NULL, 0, NULL);
}

static int32_t c_graph_launch(CLIENT, uint64_t graph, uint64_t stream)
{
	struct macnv_cuda_graph_launch_req q = {.graph_id = graph, .stream_id = stream};

	return rpc(c, MACNV_OP_CUDA_GRAPH_LAUNCH, &q, sizeof(q), NULL, 0, NULL, 0, NULL);
}

static const uint8_t k_cubin[16] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};

/* ------------------------------------------------------------------------- */
/* Tests                                                                     */
/* ------------------------------------------------------------------------- */

static void test_create_failures(void)
{
	struct macnvd_cuda_device *dev = NULL;
	struct macnvd_ops bad = g_ops;

	mock_reset();
	bad.launch = NULL;
	CHECK_EQ(macnvd_cuda_create(&bad, NULL, &dev), -MACNV_LX_EINVAL);
	CHECK(dev == NULL);
	CHECK_EQ(g_m.init_calls, 0);
	CHECK_EQ(macnvd_cuda_create(NULL, NULL, &dev), -MACNV_LX_EINVAL);

	g_m.init_fail = 1;
	CHECK_EQ(macnvd_cuda_create(&g_ops, NULL, &dev), -MACNV_LX_ENODEV);
	CHECK(dev == NULL);
	CHECK_EQ(g_m.shutdown_calls, 0);
	CHECK_EQ(live_total(), 0);

	g_m.init_fail = 0;
	g_m.props_fail = 1;
	CHECK_EQ(macnvd_cuda_create(&g_ops, NULL, &dev), -MACNV_LX_EIO);
	CHECK(dev == NULL);
	CHECK_EQ(g_m.shutdown_calls, 1);
	CHECK_EQ(live_total(), 0);
	mock_reset();
}

static void test_info_and_ping(void)
{
	struct macnv_client *c = NULL;
	struct macnv_cuda_info_resp info, wire_info;
	uint32_t len = 0;

	CHECK_EQ(macnvd_cuda_get_info(g_dev, &info), 0);
	CHECK_EQ(info.vendor_id, 0x10de);
	CHECK_EQ(info.device_id, 0x2504);
	CHECK_EQ(info.revision_id, 0xa1);
	CHECK_EQ(info.cc_major, 8);
	CHECK_EQ(info.cc_minor, 6);
	CHECK_EQ(info.sm_count, 28);
	CHECK(strcmp(info.name, "NVIDIA GeForce RTX 3060") == 0);

	CHECK_EQ(rpc(&c, MACNV_OP_PING, NULL, 0, NULL, 0, NULL, 0, &len), 0);
	CHECK_EQ(len, 0);
	CHECK(c == NULL); /* PING never creates CUDA client state */

	CHECK_EQ(rpc(&c, MACNV_OP_CUDA_INFO, NULL, 0, NULL, 0, &wire_info, sizeof(wire_info), &len),
	         0);
	CHECK_EQ(len, sizeof(wire_info));
	CHECK(memcmp(&info, &wire_info, sizeof(info)) == 0);
	CHECK(c != NULL);
	CHECK_EQ(rpc(&c, MACNV_OP_CUDA_INFO, &info, 8, NULL, 0, NULL, 0, NULL), EINVAL_);

	struct macnv_cuda_mem_info_resp mi;

	CHECK_EQ(rpc(&c, MACNV_OP_CUDA_MEM_INFO, NULL, 0, NULL, 0, &mi, sizeof(mi), NULL), 0);
	CHECK_EQ(mi.free_bytes, 10ull << 30);
	CHECK_EQ(mi.total_bytes, 12ull << 30);

	CHECK_EQ(rpc(&c, 0x7ff, NULL, 0, NULL, 0, NULL, 0, NULL), -MACNV_LX_ENOTTY);
	macnvd_cuda_client_destroy(c);
	CHECK_EQ(live_total(), 1); /* only the device's internal stream */
}

static void test_isolation(void)
{
	struct macnv_client *a = NULL, *b = NULL;
	uint64_t pa = 0, pb = 0, ma = 0, sa = 0, ea = 0, ga = 0;
	struct macnv_cuda_get_kernel_resp ka;
	uint8_t buf[64];
	uint64_t id_b;

	g_m.launches = 0;
	CHECK_EQ(c_malloc(&a, 256, &pa), 0);
	CHECK_EQ(c_malloc(&b, 256, &pb), 0);
	CHECK(pa != 0 && pb != 0 && pa != pb);

	/* memory: B cannot free, read, write or copy from/to A's allocation */
	memset(buf, 0x11, sizeof(buf));
	CHECK_EQ(c_free(&b, pa), EINVAL_);
	CHECK_EQ(c_htod(&b, 0, pa, buf, sizeof(buf)), EINVAL_);
	CHECK_EQ(c_dtoh(&b, 0, pa, sizeof(buf), buf), EINVAL_);
	CHECK_EQ(c_memset(&b, 0, pa, 0, 16), EINVAL_);
	CHECK_EQ(c_dtod(&b, 0, pb, pa, 16), EINVAL_);
	CHECK_EQ(c_dtod(&b, 0, pa, pb, 16), EINVAL_);
	CHECK_EQ(c_dtod(&a, 0, pa, pb, 16), EINVAL_);
	CHECK_EQ(c_htod(&a, 0, pa, buf, sizeof(buf)), 0); /* A still works */
	CHECK_EQ(g_m.live[K_ALLOC], 2);

	/* modules / kernels */
	CHECK_EQ(c_mod_load(&a, k_cubin, sizeof(k_cubin), &ma), 0);
	CHECK_EQ(c_get_kernel(&a, ma, "vecadd", &ka), 0);
	CHECK(ka.kernel_id != 0 && ka.kernel_id != ma);
	CHECK_EQ(c_get_kernel(&b, ma, "vecadd", &ka), EINVAL_);
	{
		struct macnv_cuda_get_global_resp gr;

		CHECK_EQ(c_get_global(&b, ma, "g_const", &gr), EINVAL_);
	}
	CHECK_EQ(c_handle_op(&b, MACNV_OP_CUDA_MODULE_UNLOAD, ma), EINVAL_);
	CHECK_EQ(c_get_kernel(&a, ma, "vecadd", &ka), 0);
	CHECK_EQ(c_launch(&b, 0, ka.kernel_id, NULL, 0), EINVAL_);
	CHECK_EQ(g_m.launches, 0);
	CHECK_EQ(g_m.live[K_MODULE], 1);

	/* streams / events / graphs: ids are device-wide unique, so a foreign id never resolves */
	CHECK_EQ(c_create(&a, MACNV_OP_CUDA_STREAM_CREATE, &sa), 0);
	CHECK_EQ(c_create(&a, MACNV_OP_CUDA_EVENT_CREATE, &ea), 0);
	CHECK_EQ(c_create(&b, MACNV_OP_CUDA_EVENT_CREATE, &id_b), 0);
	CHECK(id_b != ea && id_b != sa);
	CHECK_EQ(c_htod(&b, sa, pb, buf, 16), EINVAL_);
	CHECK_EQ(c_handle_op(&b, MACNV_OP_CUDA_STREAM_SYNC, sa), EINVAL_);
	CHECK_EQ(c_handle_op(&b, MACNV_OP_CUDA_STREAM_DESTROY, sa), EINVAL_);
	CHECK_EQ(c_record(&b, ea, 0), EINVAL_);
	CHECK_EQ(c_record(&b, id_b, sa), EINVAL_);
	CHECK_EQ(c_wait_event(&b, 0, ea), EINVAL_);
	CHECK_EQ(c_handle_op(&b, MACNV_OP_CUDA_EVENT_SYNC, ea), EINVAL_);
	CHECK_EQ(c_handle_op(&b, MACNV_OP_CUDA_EVENT_DESTROY, ea), EINVAL_);
	{
		uint32_t ready;
		uint64_t ns;

		CHECK_EQ(c_query(&b, ea, &ready), EINVAL_);
		CHECK_EQ(c_elapsed(&b, ea, id_b, &ns), EINVAL_);
	}
	CHECK_EQ(c_graph_begin(&b, sa), EINVAL_);
	CHECK_EQ(c_graph_begin(&a, sa), 0);
	CHECK_EQ(c_launch(&a, sa, ka.kernel_id, NULL, 0), 0);
	{
		struct macnv_cuda_handle_req q = {.handle = sa};
		struct macnv_cuda_handle_resp r = {0};

		CHECK_EQ(rpc(&b, MACNV_OP_CUDA_GRAPH_END, &q, sizeof(q), NULL, 0, &r, sizeof(r),
		             NULL),
		         EINVAL_);
		CHECK_EQ(rpc(&a, MACNV_OP_CUDA_GRAPH_END, &q, sizeof(q), NULL, 0, &r, sizeof(r),
		             NULL),
		         0);
		ga = r.handle;
	}
	CHECK(ga != 0);
	CHECK_EQ(c_graph_launch(&b, ga, 0), EINVAL_);
	CHECK_EQ(c_handle_op(&b, MACNV_OP_CUDA_GRAPH_DESTROY, ga), EINVAL_);
	CHECK_EQ(g_m.live[K_GRAPH], 1);

	/* made-up ids */
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_STREAM_SYNC, 0xdeadbeefull), EINVAL_);
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_EVENT_DESTROY, 0), EINVAL_);
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_MODULE_UNLOAD, 0), EINVAL_);
	CHECK_EQ(c_free(&a, 0x1234), EINVAL_);
	CHECK_EQ(c_free(&a, pa + 8), EINVAL_); /* interior pointer is not a base */

	/* clean up both clients; each gives back only what it owns */
	macnvd_cuda_client_destroy(b);
	CHECK_EQ(g_m.live[K_ALLOC], 1);
	CHECK_EQ(g_m.live[K_MODULE], 1);
	CHECK_EQ(g_m.live[K_EVENT], 1);
	CHECK_EQ(g_m.live[K_GRAPH], 1);
	macnvd_cuda_client_destroy(a);
	CHECK_EQ(live_total(), 1);
}

static int make_temp_module_fd(size_t nbytes, const uint8_t *tail4)
{
	char tmpl[] = "/tmp/macnv_test_mod_XXXXXX";
	int fd = mkstemp(tmpl);
	if (fd < 0)
		return -1;
	(void)unlink(tmpl);
	if (nbytes > 0) {
		CHECK_EQ(ftruncate(fd, (off_t)nbytes), 0);
		if (nbytes >= 4) {
			uint8_t elf[4] = {0x7fu, 'E', 'L', 'F'};
			CHECK_EQ(pwrite(fd, elf, 4, 0), 4);
			if (tail4)
				CHECK_EQ(pwrite(fd, tail4, 4, (off_t)(nbytes - 4u)), 4);
		}
	}
	return fd;
}

static void test_large_module_load(void)
{
	struct macnv_client *c = NULL;
	const size_t large_sz = 18u * 1024u * 1024u;
	const uint8_t tail_pat[4] = {0xdeu, 0xadu, 0xbeu, 0xefu};
	struct macnv_cuda_module_load_req q;
	struct macnv_cuda_handle_resp r = {0};

	/* 1. Valid 18 MiB (> 16 MiB) FD-backed module load succeeds and closes in_fd. */
	int fd = make_temp_module_fd(large_sz, tail_pat);
	CHECK(fd >= 0);
	g_last_mod_len = 0;
	memset(g_last_mod_tail, 0, sizeof(g_last_mod_tail));
	q.nbytes = large_sz;
	CHECK_EQ(rpc_fd(&c, MACNV_OP_CUDA_MODULE_LOAD, MACNV_FLAG_HAS_FDS, &q, sizeof(q), fd, &r,
	                sizeof(r), NULL),
	         0);
	CHECK(r.handle != 0);
	CHECK_EQ(g_last_mod_len, large_sz);
	CHECK(memcmp(g_last_mod_tail, tail_pat, 4) == 0);
	CHECK(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_MODULE_UNLOAD, r.handle), 0);

	/* 2. Exceeding MACNV_CUDA_MAX_MODULE_BYTES is rejected and closes in_fd. */
	fd = make_temp_module_fd(64, tail_pat);
	CHECK(fd >= 0);
	q.nbytes = MACNV_CUDA_MAX_MODULE_BYTES + 1u;
	CHECK_EQ(rpc_fd(&c, MACNV_OP_CUDA_MODULE_LOAD, MACNV_FLAG_HAS_FDS, &q, sizeof(q), fd, &r,
	                sizeof(r), NULL),
	         EINVAL_);
	CHECK(fcntl(fd, F_GETFD) == -1 && errno == EBADF);

	/* 3. Inline mode still rejects > MACNV_CUDA_MAX_CHUNK_BYTES. */
	q.nbytes = MACNV_CUDA_MAX_CHUNK_BYTES + 1u;
	CHECK_EQ(rpc(&c, MACNV_OP_CUDA_MODULE_LOAD, &q, sizeof(q), NULL, 0, &r, sizeof(r), NULL),
	         EINVAL_);

	/* 4. FD-backed mode rejects nbytes == 0, short backing file, trailing bytes, missing fd. */
	fd = make_temp_module_fd(64, tail_pat);
	CHECK(fd >= 0);
	q.nbytes = 0;
	CHECK_EQ(rpc_fd(&c, MACNV_OP_CUDA_MODULE_LOAD, MACNV_FLAG_HAS_FDS, &q, sizeof(q), fd, &r,
	                sizeof(r), NULL),
	         EINVAL_);
	CHECK(fcntl(fd, F_GETFD) == -1 && errno == EBADF);

	fd = make_temp_module_fd(64, tail_pat);
	CHECK(fd >= 0);
	q.nbytes = 128;
	CHECK_EQ(rpc_fd(&c, MACNV_OP_CUDA_MODULE_LOAD, MACNV_FLAG_HAS_FDS, &q, sizeof(q), fd, &r,
	                sizeof(r), NULL),
	         EINVAL_);
	CHECK(fcntl(fd, F_GETFD) == -1 && errno == EBADF);

	fd = make_temp_module_fd(64, tail_pat);
	CHECK(fd >= 0);
	struct {
		struct macnv_cuda_module_load_req hdr;
		uint8_t extra[4];
	} bad_trailing = {.hdr = {.nbytes = 64}, .extra = {1, 2, 3, 4}};
	CHECK_EQ(rpc_fd(&c, MACNV_OP_CUDA_MODULE_LOAD, MACNV_FLAG_HAS_FDS, &bad_trailing,
	                sizeof(bad_trailing), fd, &r, sizeof(r), NULL),
	         EINVAL_);
	CHECK(fcntl(fd, F_GETFD) == -1 && errno == EBADF);

	q.nbytes = 64;
	CHECK_EQ(rpc_fd(&c, MACNV_OP_CUDA_MODULE_LOAD, MACNV_FLAG_HAS_FDS, &q, sizeof(q), -1, &r,
	                sizeof(r), NULL),
	         EINVAL_);

	/* 5. Non-regular fd (pipe) is rejected without blocking and closed. */
	int pfd[2];
	CHECK_EQ(pipe(pfd), 0);
	q.nbytes = 16;
	CHECK_EQ(rpc_fd(&c, MACNV_OP_CUDA_MODULE_LOAD, MACNV_FLAG_HAS_FDS, &q, sizeof(q), pfd[0],
	                &r, sizeof(r), NULL),
	         EINVAL_);
	CHECK(fcntl(pfd[0], F_GETFD) == -1 && errno == EBADF);
	close(pfd[1]);

	/* 6. Unexpected fd on another CUDA op is rejected and closed. */
	fd = make_temp_module_fd(64, tail_pat);
	CHECK(fd >= 0);
	CHECK_EQ(rpc_fd(&c, MACNV_OP_CUDA_INFO, MACNV_FLAG_HAS_FDS, NULL, 0, fd, NULL, 0, NULL),
	         EINVAL_);
	CHECK(fcntl(fd, F_GETFD) == -1 && errno == EBADF);

	/* 7. MODULE_LOAD with HAS_FDS | NOREPLY closes fd, sends no reply, and latches EINVAL. */
	fd = make_temp_module_fd(64, tail_pat);
	CHECK(fd >= 0);
	q.nbytes = 64;
	CHECK_EQ(rpc_fd(&c, MACNV_OP_CUDA_MODULE_LOAD, MACNV_FLAG_HAS_FDS | MACNV_FLAG_NOREPLY, &q,
	                sizeof(q), fd, NULL, 0, NULL),
	         0);
	CHECK(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_STREAM_SYNC, 0), EINVAL_);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_STREAM_SYNC, 0), 0);

	/* 8. Unexpected fd on a non-CUDA op (PING) is rejected and closed. */
	fd = make_temp_module_fd(64, tail_pat);
	CHECK(fd >= 0);
	CHECK_EQ(rpc_fd(&c, MACNV_OP_PING, MACNV_FLAG_HAS_FDS, NULL, 0, fd, NULL, 0, NULL),
	         EINVAL_);
	CHECK(fcntl(fd, F_GETFD) == -1 && errno == EBADF);

	macnvd_cuda_client_destroy(c);
}

static void test_lifecycle(void)
{
	struct macnv_client *c = NULL;
	uint64_t p1 = 0, p2 = 0, mod = 0, stream = 0, ev0 = 0, ev1 = 0, graph = 0;
	uint8_t pat[64], out[256], zeros[16] = {0};
	struct macnv_cuda_get_kernel_resp k;
	struct macnv_cuda_get_global_resp gl;
	uint32_t ready = 9;
	uint64_t ns = 0;

	g_m.launches = 0;
	g_m.waits = 0;
	g_m.graph_launches = 0;

	for (unsigned i = 0; i < sizeof(pat); i++)
		pat[i] = (uint8_t)(i * 3u + 1u);

	/* default stream (id 0) is created on first use only */
	CHECK_EQ(g_m.live[K_STREAM], 1);
	CHECK_EQ(c_malloc(&c, 256, &p1), 0);
	CHECK_EQ(g_m.live[K_STREAM], 1);
	CHECK_EQ(c_malloc(&c, 0, &p2), 0); /* zero-byte alloc still yields an owned 1-byte block */
	CHECK_EQ(c_free(&c, p2), 0);
	CHECK_EQ(c_malloc(&c, 256, &p2), 0);
	CHECK_EQ(c_htod(&c, 0, p1, pat, sizeof(pat)), 0);
	CHECK_EQ(g_m.live[K_STREAM], 2);
	CHECK_EQ(c_htod(&c, 0, p1 + 64, pat, sizeof(pat)), 0);
	CHECK_EQ(g_m.live[K_STREAM], 2);

	memset(out, 0, sizeof(out));
	CHECK_EQ(c_dtoh(&c, 0, p1, sizeof(pat), out), 0);
	CHECK(memcmp(out, pat, sizeof(pat)) == 0);
	CHECK_EQ(c_dtoh(&c, 0, p1 + 64, 0, out), 0); /* empty copy: ok, empty reply */

	CHECK_EQ(c_dtod(&c, 0, p2, p1, 128), 0);
	memset(out, 0, sizeof(out));
	CHECK_EQ(c_dtoh(&c, 0, p2 + 64, 64, out), 0);
	CHECK(memcmp(out, pat, 64) == 0);

	CHECK_EQ(c_memset(&c, 0, p2 + 16, 0xab, 32), 0);
	CHECK_EQ(c_dtoh(&c, 0, p2 + 8, 56, out), 0);
	CHECK(memcmp(out, pat + 8, 8) == 0);
	for (int i = 8; i < 40; i++)
		CHECK_EQ(out[i], 0xab);
	CHECK(memcmp(out + 40, pat + 48, 8) == 0);

	/* bounds: exactly the allocation is fine, one byte more is not */
	CHECK_EQ(c_dtoh(&c, 0, p2 + 16, 240, out), 0);
	CHECK_EQ(c_dtoh(&c, 0, p2 + 16, 241, out), EINVAL_);
	CHECK_EQ(c_htod(&c, 0, p2 + 255, pat, 2), EINVAL_);
	CHECK_EQ(c_memset(&c, 0, p2 + 256, 0, 1), EINVAL_);
	CHECK_EQ(c_dtod(&c, 0, p2, p1 + 200, 100), EINVAL_);
	CHECK_EQ(c_dtoh(&c, 0, p1, MACNV_CUDA_MAX_CHUNK_BYTES + 1u, out), EINVAL_);
	/* payload length must equal the declared nbytes */
	{
		struct macnv_cuda_memcpy_htod_req q = {
			.stream_id = 0, .dst_devptr = p1, .nbytes = 32};

		CHECK_EQ(rpc(&c, MACNV_OP_CUDA_MEMCPY_HTOD, &q, sizeof(q), pat, 16, NULL, 0, NULL),
		         EINVAL_);
	}
	CHECK_EQ(c_htod(&c, 0xbeef, p1, pat, 8), EINVAL_); /* unknown stream */

	/* modules, kernels, globals */
	CHECK_EQ(c_mod_load(&c, "nope", 4, &mod), -MACNV_LX_EINVAL); /* driver rejects non-ELF */
	CHECK_EQ(c_mod_load(&c, k_cubin, 0, &mod), EINVAL_);
	CHECK_EQ(c_mod_load(&c, k_cubin, sizeof(k_cubin), &mod), 0);
	CHECK(mod != 0);
	CHECK_EQ(c_get_kernel(&c, mod, "vecadd", &k), 0);
	CHECK_EQ(k.num_params, 3);
	CHECK_EQ(k.param_base, 0x160);
	CHECK_EQ(k.regs, 32);
	CHECK_EQ(k.max_threads, 1024);
	CHECK_EQ(k.params[2].offset, 16);
	CHECK_EQ(k.params[2].size, 8);
	CHECK(k.kernel_id != 0);
	{
		struct macnv_cuda_get_kernel_resp missing;

		CHECK_EQ(c_get_kernel(&c, mod, "missing", &missing), -MACNV_LX_ENOENT);
	}
	CHECK_EQ(g_m.live[K_KERNEL], 1);
	{
		struct macnv_cuda_get_kernel_req q = {.module_id = mod, .name_len = 4};
		struct macnv_cuda_get_kernel_resp rr;

		/* declared name length must match the bytes sent; names have no NUL */
		CHECK_EQ(rpc(&c, MACNV_OP_CUDA_GET_KERNEL, &q, sizeof(q), "vecadd", 6, &rr,
		             sizeof(rr), NULL),
		         EINVAL_);
		q.name_len = 3;
		CHECK_EQ(rpc(&c, MACNV_OP_CUDA_GET_KERNEL, &q, sizeof(q), "v\0d", 3, &rr,
		             sizeof(rr), NULL),
		         EINVAL_);
		q.name_len = 0;
		CHECK_EQ(rpc(&c, MACNV_OP_CUDA_GET_KERNEL, &q, sizeof(q), NULL, 0, &rr, sizeof(rr),
		             NULL),
		         EINVAL_);
	}

	CHECK_EQ(c_get_global(&c, mod, "g_const", &gl), 0);
	CHECK_EQ(gl.nbytes, 16);
	CHECK(gl.devptr != 0);
	CHECK_EQ(c_get_global(&c, mod, "g_missing", &gl), -MACNV_LX_ENOENT);
	CHECK_EQ(c_get_global(&c, mod, "g_const", &gl), 0); /* repeatable */
	/* a resolved global is addressable by this client, bounds included */
	CHECK_EQ(c_htod(&c, 0, gl.devptr, pat, 16), 0);
	CHECK_EQ(c_dtoh(&c, 0, gl.devptr, 16, out), 0);
	CHECK(memcmp(out, pat, 16) == 0);
	CHECK_EQ(c_htod(&c, 0, gl.devptr, pat, 17), EINVAL_);
	CHECK_EQ(c_dtoh(&c, 0, gl.devptr + 0x1000, 4, out), EINVAL_);
	CHECK_EQ(c_free(&c, gl.devptr), EINVAL_); /* a global is not freeable */

	/* launch */
	{
		uint64_t params[3] = {p1, p2, 64};
		struct macnv_cuda_get_kernel_resp k2;

		CHECK_EQ(c_get_kernel(&c, mod, "vecadd", &k2), 0);
		CHECK(k2.kernel_id != k.kernel_id);
		CHECK_EQ(c_launch(&c, 0, k.kernel_id, params, sizeof(params)), 0);
		CHECK_EQ(g_m.launches, 1);
		CHECK_EQ(g_m.last_grid[0], 4);
		CHECK_EQ(g_m.last_grid[1], 1);
		CHECK_EQ(g_m.last_block[0], 64);
		CHECK_EQ(g_m.last_dyn_smem, 128);
		CHECK_EQ(g_m.last_params_len, sizeof(params));
		CHECK(memcmp(g_m.last_params, params, sizeof(params)) == 0);
		CHECK_EQ(c_launch_flags(&c, 0, 0, k.kernel_id, 0, 64, NULL, 0),
		         EINVAL_); /* gx == 0 */
		CHECK_EQ(c_launch_flags(&c, 0, 0, k.kernel_id, 4, 0, NULL, 0),
		         EINVAL_); /* bx == 0 */
		CHECK_EQ(c_launch(&c, 0, 0x4242, NULL, 0), EINVAL_);
		CHECK_EQ(c_launch_flags(&c, 0, 0, k.kernel_id, 4, 64, params, 0),
		         0); /* no params */
		CHECK_EQ(g_m.launches, 2);
		{
			struct macnv_cuda_launch_req q = {
				.kernel_id = k.kernel_id,
				.gx = 1,
				.gy = 1,
				.gz = 1,
				.bx = 1,
				.by = 1,
				.bz = 1,
				.params_len = 24,
			};

			CHECK_EQ(rpc(&c, MACNV_OP_CUDA_LAUNCH, &q, sizeof(q), params, 8, NULL, 0,
			             NULL),
			         EINVAL_); /* params_len disagrees with the payload */
		}
		CHECK_EQ(g_m.launches, 2);
	}

	/* streams, events */
	CHECK_EQ(c_create(&c, MACNV_OP_CUDA_STREAM_CREATE, &stream), 0);
	CHECK_EQ(g_m.live[K_STREAM], 3);
	CHECK_EQ(c_create(&c, MACNV_OP_CUDA_EVENT_CREATE, &ev0), 0);
	CHECK_EQ(c_create(&c, MACNV_OP_CUDA_EVENT_CREATE, &ev1), 0);
	CHECK_EQ(c_record(&c, ev0, stream), 0);
	CHECK_EQ(c_launch(&c, stream, k.kernel_id, NULL, 0), 0);
	CHECK(g_m.last_launch_stream != NULL);
	CHECK_EQ(c_record(&c, ev1, stream), 0);
	CHECK_EQ(c_wait_event(&c, 0, ev1), 0);
	CHECK_EQ(g_m.waits, 1);
	CHECK_EQ(c_wait_event(&c, 0, 0x99), EINVAL_);
	g_m.event_ready = 0;
	CHECK_EQ(c_query(&c, ev1, &ready), 0);
	CHECK_EQ(ready, 0);
	g_m.event_ready = 1;
	CHECK_EQ(c_query(&c, ev1, &ready), 0);
	CHECK_EQ(ready, 1);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_EVENT_SYNC, ev1), 0);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_STREAM_SYNC, stream), 0);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_STREAM_SYNC, 0), 0);

	/* elapsed is optional in the driver: refused by name when absent */
	CHECK_EQ(c_elapsed(&c, ev0, ev1, &ns), -MACNV_LX_EOPNOTSUPP);
	CHECK_EQ(c_elapsed(&c, ev0, 0x77, &ns), EINVAL_);
	g_ops.event_elapsed = mock_event_elapsed;
	g_m.elapsed_ns = 123456789ull;
	CHECK_EQ(c_elapsed(&c, ev0, ev1, &ns), 0);
	CHECK_EQ(ns, 123456789ull);
	g_ops.event_elapsed = NULL;

	/* graph capture and replay */
	CHECK_EQ(c_graph_begin(&c, stream), 0);
	CHECK_EQ(c_launch(&c, stream, k.kernel_id, NULL, 0), 0);
	CHECK_EQ(c_launch(&c, stream, k.kernel_id, NULL, 0), 0);
	{
		struct macnv_cuda_handle_req q = {.handle = stream};
		struct macnv_cuda_handle_resp r = {0};

		CHECK_EQ(rpc(&c, MACNV_OP_CUDA_GRAPH_END, &q, sizeof(q), NULL, 0, &r, sizeof(r),
		             NULL),
		         0);
		graph = r.handle;
	}
	CHECK(graph != 0);
	CHECK_EQ(g_m.live[K_GRAPH], 1);
	CHECK_EQ(c_graph_launch(&c, graph, stream), 0);
	CHECK_EQ(c_graph_launch(&c, graph, 0), 0);
	CHECK_EQ(g_m.graph_launches, 4); /* two captured launches, replayed twice */
	CHECK_EQ(c_graph_launch(&c, 0x31, stream), EINVAL_);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_GRAPH_DESTROY, graph), 0);
	CHECK_EQ(g_m.live[K_GRAPH], 0);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_GRAPH_DESTROY, graph), EINVAL_);
	CHECK_EQ(c_graph_launch(&c, graph, stream), EINVAL_);
	{
		/* graphs not supported by the driver: refused by name */
		struct macnvd_ops saved = g_ops;

		g_ops.graph_begin = NULL;
		CHECK_EQ(c_graph_begin(&c, stream), -MACNV_LX_EOPNOTSUPP);
		g_ops = saved;
	}

	/* destroy everything explicitly */
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_EVENT_DESTROY, ev0), 0);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_EVENT_DESTROY, ev1), 0);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_EVENT_DESTROY, ev1), EINVAL_);
	CHECK_EQ(g_m.live[K_EVENT], 0);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_STREAM_DESTROY, stream), 0);
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_STREAM_DESTROY, 0),
	         EINVAL_); /* default stream stays */
	CHECK_EQ(g_m.live[K_STREAM], 2);

	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_MODULE_UNLOAD, mod), 0);
	CHECK_EQ(g_m.live[K_MODULE], 0);
	CHECK_EQ(g_m.live[K_KERNEL], 0); /* the module's kernels went with it */
	CHECK_EQ(c_launch(&c, 0, k.kernel_id, NULL, 0), EINVAL_);
	CHECK_EQ(c_htod(&c, 0, gl.devptr, zeros, 16), EINVAL_); /* globals went with it too */
	CHECK_EQ(c_handle_op(&c, MACNV_OP_CUDA_MODULE_UNLOAD, mod), EINVAL_);

	CHECK_EQ(c_free(&c, p1), 0);
	CHECK_EQ(c_free(&c, p1), EINVAL_); /* double free */
	CHECK_EQ(c_free(&c, p2), 0);
	CHECK_EQ(c_free(&c, 0), 0);                   /* free(NULL) is a no-op */
	CHECK_EQ(c_htod(&c, 0, p1, pat, 8), EINVAL_); /* use after free */
	CHECK_EQ(g_m.live[K_ALLOC], 0);

	macnvd_cuda_client_destroy(c);
	CHECK_EQ(live_total(), 1);
}

static void test_noreply_latch(void)
{
	struct macnv_client *a = NULL, *b = NULL;
	uint64_t mod = 0, pa = 0, sid = 0;
	struct macnv_cuda_get_kernel_resp k;
	uint8_t out[8];

	g_m.launches = 0;

	CHECK_EQ(c_mod_load(&a, k_cubin, sizeof(k_cubin), &mod), 0);
	CHECK_EQ(c_get_kernel(&a, mod, "vecadd", &k), 0);
	CHECK_EQ(c_malloc(&a, 64, &pa), 0);
	CHECK_EQ(c_create(&a, MACNV_OP_CUDA_STREAM_CREATE, &sid), 0);
	CHECK_EQ(c_malloc(&b, 64, NULL), 0);

	/* successful NOREPLY ops leave nothing latched */
	CHECK_EQ(c_launch_flags(&a, MACNV_FLAG_NOREPLY, sid, k.kernel_id, 1, 32, NULL, 0), 0);
	CHECK_EQ(g_m.launches, 1);
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_STREAM_SYNC, sid), 0);

	/* driver failure: nothing comes back until the next sync point, which reports it once */
	g_m.launch_status = -MACNV_LX_EIO;
	CHECK_EQ(c_launch_flags(&a, MACNV_FLAG_NOREPLY, sid, k.kernel_id, 1, 32, NULL, 0), 0);
	g_m.launch_status = -MACNV_LX_ETIMEDOUT;
	CHECK_EQ(c_launch_flags(&a, MACNV_FLAG_NOREPLY, sid, k.kernel_id, 1, 32, NULL, 0), 0);
	CHECK_EQ(g_m.launches, 3);
	/* a malformed NOREPLY op fails validation and latches too, but the first error wins */
	CHECK_EQ(c_launch_flags(&a, MACNV_FLAG_NOREPLY, sid, 0x5555, 1, 32, NULL, 0), 0);

	/* the other client is unaffected */
	CHECK_EQ(c_handle_op(&b, MACNV_OP_CUDA_STREAM_SYNC, 0), 0);

	/* non-sync replying ops do not consume the latch */
	CHECK_EQ(c_htod(&a, sid, pa, out, sizeof(out)), 0);
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_STREAM_SYNC, sid), -MACNV_LX_EIO);
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_STREAM_SYNC, sid), 0); /* cleared */

	/* latched error ahead of an unrelated failing sync: still the latched (older) one */
	g_m.launch_status = -MACNV_LX_EFAULT;
	CHECK_EQ(c_launch_flags(&a, MACNV_FLAG_NOREPLY, sid, k.kernel_id, 1, 32, NULL, 0), 0);
	g_m.launch_status = 0;
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_STREAM_SYNC, 0xabcdef), -MACNV_LX_EFAULT);
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_STREAM_SYNC, 0xabcdef), EINVAL_); /* now its own */

	/* delivered on a DTOH readback (no payload on failure), then cleared */
	g_m.launch_status = -MACNV_LX_ECANCELED;
	CHECK_EQ(c_launch_flags(&a, MACNV_FLAG_NOREPLY, sid, k.kernel_id, 1, 32, NULL, 0), 0);
	g_m.launch_status = 0;
	CHECK_EQ(c_dtoh(&a, sid, pa, sizeof(out), out), -MACNV_LX_ECANCELED);
	CHECK_EQ(c_dtoh(&a, sid, pa, sizeof(out), out), 0);

	/* delivered on EVENT_SYNC */
	{
		uint64_t ev = 0;

		CHECK_EQ(c_create(&a, MACNV_OP_CUDA_EVENT_CREATE, &ev), 0);
		g_m.launch_status = -MACNV_LX_EBUSY;
		CHECK_EQ(c_launch_flags(&a, MACNV_FLAG_NOREPLY, sid, k.kernel_id, 1, 32, NULL, 0),
		         0);
		g_m.launch_status = 0;
		CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_EVENT_SYNC, ev), -MACNV_LX_EBUSY);
		CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_EVENT_SYNC, ev), 0);
	}

	/* a NOREPLY sync does not consume the latch (there is nobody to tell) */
	g_m.launch_status = -MACNV_LX_EIO;
	CHECK_EQ(c_launch_flags(&a, MACNV_FLAG_NOREPLY, sid, k.kernel_id, 1, 32, NULL, 0), 0);
	g_m.launch_status = 0;
	{
		struct macnv_cuda_handle_req q = {.handle = sid};

		CHECK_EQ(rpc_op(&a, MACNV_OP_CUDA_STREAM_SYNC, MACNV_FLAG_NOREPLY, &q, sizeof(q),
		                NULL, 0, NULL, 0, NULL),
		         0);
	}
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_STREAM_SYNC, sid), -MACNV_LX_EIO);

	/* a pending latch invalidates a graph capture: reported and nothing is kept */
	CHECK_EQ(c_graph_begin(&a, sid), 0);
	g_m.launch_status = -MACNV_LX_EIO;
	CHECK_EQ(c_launch_flags(&a, MACNV_FLAG_NOREPLY, sid, k.kernel_id, 1, 32, NULL, 0), 0);
	g_m.launch_status = 0;
	{
		struct macnv_cuda_handle_req q = {.handle = sid};
		struct macnv_cuda_handle_resp r = {0};

		CHECK_EQ(rpc(&a, MACNV_OP_CUDA_GRAPH_END, &q, sizeof(q), NULL, 0, &r, sizeof(r),
		             NULL),
		         -MACNV_LX_EIO);
	}
	CHECK_EQ(g_m.live[K_GRAPH], 0);

	macnvd_cuda_client_destroy(a);
	macnvd_cuda_client_destroy(b);
	CHECK_EQ(live_total(), 1);
}

/* Disconnect with every kind of resource still live: exact zero leaks, in dependency order. */
static void test_crash_cleanup(void)
{
	struct macnv_client *a = NULL, *b = NULL;
	uint64_t pa[3], mod = 0, mod2 = 0, s1 = 0, s2 = 0, e1 = 0, e2 = 0, graph = 0, pb = 0;
	struct macnv_cuda_get_kernel_resp k;
	struct macnv_cuda_get_global_resp gl;
	uint8_t data[32] = {1};

	/* B holds one of everything small so it must survive A's disconnect untouched */
	CHECK_EQ(c_malloc(&b, 128, &pb), 0);
	CHECK_EQ(c_htod(&b, 0, pb, data, sizeof(data)), 0);
	CHECK_EQ(g_m.live[K_ALLOC], 1);

	for (int i = 0; i < 3; i++)
		CHECK_EQ(c_malloc(&a, 512, &pa[i]), 0);
	CHECK_EQ(c_htod(&a, 0, pa[0], data, sizeof(data)), 0); /* default stream materialised */
	CHECK_EQ(c_mod_load(&a, k_cubin, sizeof(k_cubin), &mod), 0);
	CHECK_EQ(c_mod_load(&a, k_cubin, sizeof(k_cubin), &mod2), 0);
	CHECK_EQ(c_get_kernel(&a, mod, "vecadd", &k), 0);
	CHECK_EQ(c_get_kernel(&a, mod, "vecadd", &k), 0);
	CHECK_EQ(c_get_kernel(&a, mod2, "vecadd", &k), 0);
	CHECK_EQ(c_get_global(&a, mod, "g_const", &gl), 0);
	CHECK_EQ(c_create(&a, MACNV_OP_CUDA_STREAM_CREATE, &s1), 0);
	CHECK_EQ(c_create(&a, MACNV_OP_CUDA_STREAM_CREATE, &s2), 0);
	CHECK_EQ(c_create(&a, MACNV_OP_CUDA_EVENT_CREATE, &e1), 0);
	CHECK_EQ(c_create(&a, MACNV_OP_CUDA_EVENT_CREATE, &e2), 0);
	CHECK_EQ(c_record(&a, e1, s1), 0);
	CHECK_EQ(c_graph_begin(&a, s1), 0);
	CHECK_EQ(c_launch(&a, s1, k.kernel_id, NULL, 0), 0);
	{
		struct macnv_cuda_handle_req q = {.handle = s1};
		struct macnv_cuda_handle_resp r = {0};

		CHECK_EQ(rpc(&a, MACNV_OP_CUDA_GRAPH_END, &q, sizeof(q), NULL, 0, &r, sizeof(r),
		             NULL),
		         0);
		graph = r.handle;
	}
	CHECK(graph != 0);
	/* a second graph captured on the default stream */
	CHECK_EQ(c_graph_begin(&a, 0), 0);
	{
		struct macnv_cuda_handle_req q = {.handle = 0};
		struct macnv_cuda_handle_resp r = {0};

		CHECK_EQ(rpc(&a, MACNV_OP_CUDA_GRAPH_END, &q, sizeof(q), NULL, 0, &r, sizeof(r),
		             NULL),
		         0);
	}
	/* destroy a stream while a graph captured on it is still alive */
	CHECK_EQ(c_graph_begin(&a, s2), 0);
	{
		struct macnv_cuda_handle_req q = {.handle = s2};
		struct macnv_cuda_handle_resp r = {0};

		CHECK_EQ(rpc(&a, MACNV_OP_CUDA_GRAPH_END, &q, sizeof(q), NULL, 0, &r, sizeof(r),
		             NULL),
		         0);
	}
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_STREAM_DESTROY, s2), 0);
	/* a pending async failure at disconnect time must not matter */
	g_m.launch_status = -MACNV_LX_EIO;
	CHECK_EQ(c_launch_flags(&a, MACNV_FLAG_NOREPLY, s1, k.kernel_id, 1, 32, NULL, 0), 0);
	g_m.launch_status = 0;

	CHECK_EQ(g_m.live[K_ALLOC], 4);
	CHECK_EQ(g_m.live[K_MODULE], 2);
	CHECK_EQ(g_m.live[K_KERNEL], 3);
	CHECK_EQ(g_m.live[K_STREAM], 1 + 1 + 1 + 1); /* internal + b's default + a's default + s1 */
	CHECK_EQ(g_m.live[K_EVENT], 2);
	CHECK_EQ(g_m.live[K_GRAPH], 3);

	g_m.nlog = 0;
	int syncs_before = g_m.syncs;

	macnvd_cuda_client_destroy(a); /* the peer vanished: no goodbye, no pending reply */
	a = NULL;

	CHECK(g_m.syncs > syncs_before); /* drained before releasing anything */
	CHECK_EQ(g_m.live[K_ALLOC], 1);  /* B's allocation only */
	CHECK_EQ(g_m.live[K_MODULE], 0);
	CHECK_EQ(g_m.live[K_KERNEL], 0);
	CHECK_EQ(g_m.live[K_STREAM], 2); /* internal + b's default */
	CHECK_EQ(g_m.live[K_EVENT], 0);
	CHECK_EQ(g_m.live[K_GRAPH], 0);

	/* order: all syncs first, then graphs, events, streams, kernels, modules, memory */
	int rank_of[] = {[L_SYNC] = 0,
	                 [L_GRAPH_DESTROY] = 1,
	                 [L_EVENT_DESTROY] = 2,
	                 [L_STREAM_DESTROY] = 3,
	                 [L_KERNEL_RELEASE] = 4,
	                 [L_MODULE_UNLOAD] = 5,
	                 [L_FREE] = 6};
	int prev = 0, counts[7] = {0};

	for (int i = 0; i < g_m.nlog; i++) {
		int r = rank_of[g_m.log[i]];

		CHECK(r >= prev);
		prev = r;
		counts[r]++;
	}
	CHECK(counts[0] >= 2);
	CHECK_EQ(counts[1], 3);
	CHECK_EQ(counts[2], 2);
	CHECK_EQ(counts[3], 2); /* s1 and the default stream (s2 was destroyed explicitly) */
	CHECK_EQ(counts[4], 3);
	CHECK_EQ(counts[5], 2);
	CHECK_EQ(counts[6], 3);

	/* B is intact and still correct */
	{
		uint8_t out[32];

		CHECK_EQ(c_dtoh(&b, 0, pb, sizeof(out), out), 0);
		CHECK(memcmp(out, data, sizeof(out)) == 0);
	}
	macnvd_cuda_client_destroy(b);
	CHECK_EQ(live_total(), 1);
	CHECK_EQ(g_m.live[K_ALLOC], 0);

	/* a client that connected, did one cheap op and vanished leaks nothing either */
	{
		struct macnv_client *d = NULL;
		uint32_t len = 0;

		CHECK_EQ(rpc(&d, MACNV_OP_CUDA_INFO, NULL, 0, NULL, 0, NULL, 0, &len), 0);
		macnvd_cuda_client_destroy(d);
		macnvd_cuda_client_destroy(NULL); /* tolerated */
		CHECK_EQ(live_total(), 1);
	}
}

static void test_telemetry_and_power(void)
{
	struct macnv_client *a = NULL, *b = NULL, *probe = NULL;
	struct macnv_telemetry_resp t;
	struct macnv_power_state_resp p;
	uint32_t len = 0;
	uint32_t want;

	/* sensors: temperature, core power, limit, clocks, busy, pstate; no memory temp/throttle */
	memset(&g_m.sensors, 0, sizeof(g_m.sensors));
	g_m.sensors.gpu_temp_ok = true;
	g_m.sensors.gpu_temp_c = 42.0;
	g_m.sensors.power_ok = true;
	g_m.sensors.gpu_power_mw = 123456;
	g_m.sensors.limit_ok = true;
	g_m.sensors.power_limit_mw = 170000;
	g_m.sensors.clock_ok = true;
	g_m.sensors.graphics_mhz = 1777;
	g_m.sensors.memory_mhz = 7500;
	g_m.sensors.sm_mhz = 1770;
	g_m.sensors.util_ok = true;
	g_m.sensors.gpu_busy_pct = 87;
	g_m.sensors.mem_busy_pct = 33;
	g_m.sensors.pstate_ok = true;
	g_m.sensors.pstate = 2;

	CHECK_EQ(c_malloc(&a, 16, NULL), 0);
	CHECK_EQ(c_malloc(&b, 16, NULL), 0);

	memset(&t, 0xee, sizeof(t));
	CHECK_EQ(rpc(&probe, MACNV_OP_TELEMETRY, NULL, 0, NULL, 0, &t, sizeof(t), &len), 0);
	CHECK_EQ(len, sizeof(t));
	CHECK(probe == NULL); /* the query does not become a CUDA client */
	CHECK_EQ(t.version, 1);
	CHECK_EQ(t.pci_vendor_id, 0x10de);
	CHECK_EQ(t.pci_device_id, 0x2504);
	CHECK_EQ(t.pci_revision_id, 0xa1);
	CHECK_EQ(t.cc_major, 8);
	CHECK_EQ(t.cc_minor, 6);
	CHECK_EQ(t.sm_count, 28);
	CHECK(strcmp(t.sm_arch, "sm_86") == 0);
	CHECK(strcmp(t.chip_name, "GA106") == 0);
	CHECK(strcmp(t.gpu_name, "NVIDIA GeForce RTX 3060") == 0);
	want = MACNV_SENSOR_TEMP_VALID | MACNV_SENSOR_POWER_VALID | MACNV_SENSOR_POWER_LIMIT_VALID |
	       MACNV_SENSOR_CLOCKS_VALID | MACNV_SENSOR_BUSY_VALID | MACNV_SENSOR_PSTATE_VALID |
	       MACNV_SENSOR_VRAM_VALID;
	CHECK_EQ(t.sensor_valid_mask, want);
	CHECK_EQ(t.gpu_temp_mc, 42000);
	CHECK_EQ(t.mem_temp_mc, 0);
	CHECK_EQ(t.gpu_power_mw, 123456);
	CHECK_EQ(t.mem_power_mw, 0);
	CHECK_EQ(t.power_limit_mw, 170000);
	CHECK_EQ(t.graphics_mhz, 1777);
	CHECK_EQ(t.memory_mhz, 7500);
	CHECK_EQ(t.sm_mhz, 1770);
	CHECK_EQ(t.gpu_busy_pct, 87);
	CHECK_EQ(t.mem_busy_pct, 33);
	CHECK_EQ(t.pstate, 2);
	CHECK_EQ(t.throttle_mask, 0);
	CHECK_EQ(t.vram_total_bytes, 12ull << 30);
	CHECK_EQ(t.vram_free_bytes, 10ull << 30);
	CHECK_EQ(t.active_clients, 2);
	CHECK_EQ(t.slab_pool_bytes, 0);
	CHECK(t.daemon_version[0] != '\0');
	CHECK_EQ(t.reserved0[1], 0);

	/* live VRAM follows the driver */
	g_m.free_bytes = 4ull << 30;
	CHECK_EQ(rpc(&probe, MACNV_OP_TELEMETRY, NULL, 0, NULL, 0, &t, sizeof(t), &len), 0);
	CHECK_EQ(t.vram_free_bytes, 4ull << 30);
	CHECK_EQ(t.vram_total_bytes, 12ull << 30);

	/* a connected CUDA client asking is not counted against itself */
	CHECK_EQ(rpc(&a, MACNV_OP_TELEMETRY, NULL, 0, NULL, 0, &t, sizeof(t), &len), 0);
	CHECK_EQ(t.active_clients, 1);
	CHECK_EQ(rpc(&probe, MACNV_OP_TELEMETRY, &t, 4, NULL, 0, NULL, 0, NULL), EINVAL_);

	/* every sensor reported */
	g_m.sensors.mem_temp_ok = true;
	g_m.sensors.mem_temp_c = 55.5;
	g_m.sensors.mem_power_mw = 9000;
	g_m.sensors.throttle_ok = true;
	g_m.sensors.throttle = 0x40;
	memset(&t, 0, sizeof(t));
	macnvd_cuda_fill_telemetry(g_dev, 7, 12345, &t);
	CHECK_EQ(t.sensor_valid_mask, (1u << 10) - 1u);
	CHECK_EQ(t.mem_temp_mc, 55500);
	CHECK_EQ(t.mem_power_mw, 9000);
	CHECK_EQ(t.throttle_mask, 0x40);
	CHECK_EQ(t.active_clients, 7);
	CHECK_EQ(t.uptime_ms, 12345);
	g_m.sensors.gpu_temp_c = -3.25;
	macnvd_cuda_fill_telemetry(g_dev, 0, 0, &t);
	CHECK_EQ(t.gpu_temp_mc, -3250);

	/* nothing reported at all: only VRAM (from the allocator, not the sensor block) is valid */
	memset(&g_m.sensors, 0, sizeof(g_m.sensors));
	macnvd_cuda_fill_telemetry(g_dev, 0, 0, &t);
	CHECK_EQ(t.sensor_valid_mask, MACNV_SENSOR_VRAM_VALID);
	CHECK_EQ(t.gpu_temp_mc, 0);
	CHECK_EQ(t.gpu_power_mw, 0);
	g_m.total_bytes = 0; /* allocator has nothing to report */
	macnvd_cuda_fill_telemetry(g_dev, 0, 0, &t);
	CHECK_EQ(t.sensor_valid_mask, 0);
	CHECK_EQ(t.vram_total_bytes, 0);
	g_m.total_bytes = 12ull << 30;

	/* POWER_GET: read-only snapshot */
	memset(&g_m.sensors, 0, sizeof(g_m.sensors));
	g_m.sensors.power_ok = true;
	g_m.sensors.gpu_power_mw = 98765;
	g_m.sensors.limit_ok = true;
	g_m.sensors.power_limit_mw = 170000;
	memset(&p, 0xee, sizeof(p));
	CHECK_EQ(rpc(&probe, MACNV_OP_POWER_GET, NULL, 0, NULL, 0, &p, sizeof(p), &len), 0);
	CHECK_EQ(len, sizeof(p));
	CHECK_EQ(p.caps_mask, MACNV_POWER_CAP_POWER_NOW | MACNV_POWER_CAP_POWER_LIMIT);
	CHECK_EQ(p.power_now_mw, 98765);
	CHECK_EQ(p.power_limit_current_mw, 170000);
	/* Only the enforced limit is known: the bounds report 0 (unknown). */
	CHECK_EQ(p.power_limit_default_mw, 0);
	CHECK_EQ(p.power_limit_min_mw, 0);
	CHECK_EQ(p.power_limit_max_mw, 0);
	CHECK_EQ(p.source_mask, MACNV_POWER_SRC_BOOT_DEFAULT);
	CHECK_EQ(p.persisted_mask, 0);
	CHECK_EQ(p.persist_err, 0);
	CHECK_EQ(p.fan_rpm, 0);
	CHECK_EQ(p.config_path[0], 0);
	CHECK_EQ(macnvd_cuda_power_get(g_dev, &p), 0);
	CHECK_EQ(p.power_now_mw, 98765);
	CHECK_EQ(macnvd_cuda_power_get(NULL, &p), EINVAL_);
	g_m.sensors.limit_ok = false;
	CHECK_EQ(macnvd_cuda_power_get(g_dev, &p), 0);
	CHECK_EQ(p.caps_mask, MACNV_POWER_CAP_POWER_NOW);
	CHECK_EQ(p.power_limit_current_mw, 0);
	CHECK_EQ(p.source_mask, 0);
	CHECK_EQ(rpc(&probe, MACNV_OP_POWER_GET, &p, 4, NULL, 0, NULL, 0, NULL), EINVAL_);

	/* power control and slabs are not part of Phase 1 */
	{
		struct macnv_power_set_req ps = {.set_mask = MACNV_POWER_FIELD_POWER_LIMIT,
		                                 .power_limit_mw = 100000};
		struct macnv_slab_alloc_req sa = {.nbytes = 4096};
		struct macnv_slab_free_req sf = {.handle = 0};
		int before = g_m.live[K_ALLOC];

		CHECK_EQ(rpc(&probe, MACNV_OP_POWER_SET, &ps, sizeof(ps), NULL, 0, NULL, 0, NULL),
		         -MACNV_LX_EOPNOTSUPP);
		CHECK_EQ(rpc(&probe, MACNV_OP_SLAB_ALLOC, &sa, sizeof(sa), NULL, 0, NULL, 0, NULL),
		         -MACNV_LX_EOPNOTSUPP);
		CHECK_EQ(rpc(&probe, MACNV_OP_SLAB_FREE, &sf, sizeof(sf), NULL, 0, NULL, 0, NULL),
		         -MACNV_LX_EOPNOTSUPP);
		CHECK_EQ(rpc(&probe, MACNV_OP_SLAB_INFO, NULL, 0, NULL, 0, NULL, 0, NULL),
		         -MACNV_LX_EOPNOTSUPP);
		CHECK_EQ(g_m.live[K_ALLOC], before);
		CHECK(probe == NULL);
	}

	macnvd_cuda_client_destroy(a);
	macnvd_cuda_client_destroy(b);
	CHECK_EQ(live_total(), 1);
}

/* ------------------------------------------------------------------------- */
/* Pinned slabs                                                              */
/* ------------------------------------------------------------------------- */

#define MOCK_SLABS 3

struct mock_slab_alloc {
	uint32_t slab;
};

/* A driver with MOCK_SLABS slabs that each serve exactly one owner at a time. */
static struct {
	int fd[MOCK_SLABS];
	uint64_t owner[MOCK_SLABS];
	int32_t retained[MOCK_SLABS]; /* pid the slab is retained for, or 0 */
	int nallocs[MOCK_SLABS];
	int live;      /* driver handles not yet consumed by slab_free */
	int frees;     /* slab_free calls */
	int fail_free; /* the next slab_free fails (and quarantines its memory) */
	uint64_t next_devptr;
	int retains;        /* slab_retain_owner calls */
	int releases;       /* slab_release_retained calls */
	int probe_lock;     /* release callbacks check the device lock is free */
	int lock_busy;      /* ... and found it held */
	int32_t exited_pid; /* the liveness hook reports this pid as gone */
	bool all_exited;    /* ... or every pid */
	int32_t last_pid;   /* peer process passed to the last slab_alloc */
} g_sm;

static int mock_slab_alloc(void *ctx, uint64_t owner, int32_t pid, size_t nbytes, uint32_t flags,
                           struct macnv_driver_slab_alloc *out)
{
	int pick = -1;

	(void)ctx;
	(void)flags;
	CHECK(owner != 0);
	g_sm.last_pid = pid;
	for (int i = 0; i < MOCK_SLABS && pick < 0; i++) {
		if (g_sm.owner[i] == owner)
			pick = i;
	}
	for (int i = 0; i < MOCK_SLABS && pick < 0; i++) {
		if (g_sm.owner[i] == 0 && g_sm.nallocs[i] == 0 && g_sm.retained[i] == 0)
			pick = i;
	}
	if (pick < 0)
		return -MACNV_LX_ENOMEM;

	struct mock_slab_alloc *h = calloc(1, sizeof(*h));
	size_t sz = (nbytes + 16383u) & ~(size_t)16383u;

	h->slab = (uint32_t)pick;
	g_sm.owner[pick] = owner;
	g_sm.nallocs[pick]++;
	g_sm.live++;
	out->drv_handle = h;
	out->slab_id = (uint32_t)pick;
	out->shm_fd = g_sm.fd[pick];
	out->slab_total_size = 1u << 20;
	out->slab_offset = 0;
	out->alloc_size = sz;
	out->devptr = g_sm.next_devptr;
	g_sm.next_devptr += sz;
	return 0;
}

/* Consumes the handle even on failure; a stale or repeated handle trips ASan. */
static int mock_slab_free(void *ctx, void *drv_handle)
{
	struct mock_slab_alloc *h = drv_handle;
	int rc = 0;

	(void)ctx;
	g_sm.frees++;
	g_sm.live--;
	if (g_sm.fail_free) {
		g_sm.fail_free = 0;
		rc = -MACNV_LX_EIO; /* quarantined: the slab keeps the allocation */
	} else {
		g_sm.nallocs[h->slab]--;
	}
	free(h);
	return rc;
}

static void mock_slab_release_owner(void *ctx, uint64_t owner)
{
	(void)ctx;
	for (int i = 0; i < MOCK_SLABS; i++) {
		if (g_sm.owner[i] == owner && g_sm.nallocs[i] == 0)
			g_sm.owner[i] = 0;
	}
}

static atomic_int g_probe_done;

static void *lock_probe_thread(void *arg)
{
	struct macnv_cuda_info_resp info;

	(void)arg;
	(void)macnvd_cuda_get_info(g_dev, &info);
	atomic_store(&g_probe_done, 1);
	return NULL;
}

/* Whether another thread can take the device lock within two seconds. */
static bool dev_lock_free(void)
{
	pthread_t t;
	bool ok;

	atomic_store(&g_probe_done, 0);
	if (pthread_create(&t, NULL, lock_probe_thread, NULL) != 0)
		return false;
	for (int i = 0; i < 2000 && !atomic_load(&g_probe_done); i++)
		usleep(1000);
	ok = atomic_load(&g_probe_done) != 0;
	if (ok)
		pthread_join(t, NULL);
	else
		pthread_detach(t);
	return ok;
}

static void mock_slab_retain_owner(void *ctx, uint64_t owner, int32_t pid)
{
	(void)ctx;
	g_sm.retains++;
	if (g_sm.probe_lock && !dev_lock_free())
		g_sm.lock_busy++;
	for (int i = 0; i < MOCK_SLABS; i++) {
		if (g_sm.owner[i] == owner && g_sm.nallocs[i] == 0) {
			g_sm.owner[i] = 0;
			g_sm.retained[i] = pid;
		}
	}
}

static void mock_slab_release_retained(void *ctx, int32_t pid)
{
	(void)ctx;
	g_sm.releases++;
	if (g_sm.probe_lock && !dev_lock_free())
		g_sm.lock_busy++;
	for (int i = 0; i < MOCK_SLABS; i++) {
		if (g_sm.retained[i] == pid)
			g_sm.retained[i] = 0;
	}
}

static bool mock_peer_alive(void *ctx, int32_t pid)
{
	(void)ctx;
	return !g_sm.all_exited && pid != g_sm.exited_pid;
}

static int mock_slab_info(void *ctx, uint64_t *pool_bytes, uint64_t *used_bytes, uint32_t *nslabs)
{
	(void)ctx;
	*pool_bytes = (uint64_t)MOCK_SLABS << 20;
	*used_bytes = (uint64_t)g_sm.live << 14;
	*nslabs = MOCK_SLABS;
	return 0;
}

static void slab_alloc_hdr(struct macnv_msg_hdr *hdr, uint32_t flags,
                           const struct macnv_slab_alloc_req *q)
{
	memset(hdr, 0, sizeof(*hdr));
	hdr->magic = MACNV_WIRE_MAGIC;
	hdr->version = MACNV_WIRE_VERSION;
	hdr->op = MACNV_OP_SLAB_ALLOC;
	hdr->flags = flags;
	hdr->req_id = ++g_req_id;
	hdr->payload_len = (uint32_t)sizeof(*q);
}

/* SLAB_ALLOC for a client slot; *fd_out receives the slab fd when the reply carried one. */
static int32_t slab_alloc_rpc(struct macnv_client **slot, uint32_t flags, uint64_t nbytes,
                              struct macnv_slab_alloc_resp *resp, int *fd_out)
{
	struct macnv_slab_alloc_req q = {.nbytes = nbytes};
	struct macnv_msg_hdr hdr, rh;
	uint8_t *rp = NULL;
	uint32_t nfds = 0;
	int fds[4];
	int rc;

	memset(resp, 0, sizeof(*resp));
	*fd_out = -1;
	slab_alloc_hdr(&hdr, flags, &q);
	macnvd_cuda_handle(g_dev, g_sv[0], slot, &hdr, (const uint8_t *)&q);
	if (flags & MACNV_FLAG_NOREPLY) {
		CHECK(!socket_readable());
		return 0;
	}
	rc = macnv_wire_recv(g_sv[1], &rh, &rp, fds, &nfds, 4);
	CHECK_EQ(rc, 0);
	if (rc != 0)
		return rc;
	CHECK_EQ(rh.req_id, hdr.req_id);
	if (rh.flags & MACNV_FLAG_HAS_SLAB_FDS) {
		struct macnv_slab_desc d;
		const uint8_t *op = NULL;
		uint32_t op_len = 0;

		CHECK_EQ(nfds, 1);
		CHECK_EQ(macnv_wire_unpack_slab_bundle(rp, rh.payload_len, nfds, &d, 1, &op,
		                                       &op_len),
		         0);
		CHECK_EQ(op_len, sizeof(*resp));
		if (op && op_len == sizeof(*resp))
			memcpy(resp, op, sizeof(*resp));
		CHECK_EQ(d.slab_id, resp->slab_id);
		*fd_out = fds[0];
	} else {
		CHECK_EQ(nfds, 0);
		if (rh.status == 0 && rp && rh.payload_len == sizeof(*resp))
			memcpy(resp, rp, sizeof(*resp));
	}
	free(rp);
	return rh.status;
}

static int32_t c_slab_free(CLIENT, uint64_t handle)
{
	struct macnv_slab_free_req q = {.handle = handle};

	return rpc(c, MACNV_OP_SLAB_FREE, &q, sizeof(q), NULL, 0, NULL, 0, NULL);
}

static void test_slabs(void)
{
	struct macnvd_ops ops = g_ops;
	struct macnv_client *a = NULL, *b = NULL, *c = NULL, *d = NULL, *probe = NULL;
	struct macnv_slab_alloc_resp ra, ra2, rb, r;
	struct macnv_slab_free_req fq;
	int fd = -1, live;

	ops.slab_alloc = mock_slab_alloc;
	ops.slab_free = mock_slab_free;
	ops.slab_release_owner = mock_slab_release_owner;
	ops.slab_info = mock_slab_info;
	memset(&g_sm, 0, sizeof(g_sm));
	g_sm.next_devptr = 0x9000000000ull;
	for (int i = 0; i < MOCK_SLABS; i++) {
		g_sm.fd[i] = open("/dev/null", O_RDONLY | O_CLOEXEC);
		CHECK(g_sm.fd[i] >= 0);
	}
	mock_reset();
	CHECK_EQ(macnvd_cuda_create(&ops, NULL, &g_dev), 0);
	if (!g_dev)
		return;

	/* NOREPLY is refused: nothing is allocated and, without a client, nothing latches. */
	CHECK_EQ(slab_alloc_rpc(&probe, MACNV_FLAG_NOREPLY, 4096, &r, &fd), 0);
	CHECK(probe == NULL && g_sm.live == 0 && fd == -1);

	/* Two clients are served from distinct slabs and each receives its own slab fd. */
	CHECK_EQ(slab_alloc_rpc(&a, 0, 4096, &ra, &fd), 0);
	CHECK(fd >= 0);
	if (fd >= 0)
		close(fd);
	CHECK_EQ(slab_alloc_rpc(&b, 0, 4096, &rb, &fd), 0);
	CHECK(fd >= 0);
	if (fd >= 0)
		close(fd);
	CHECK(ra.slab_id != rb.slab_id);
	CHECK(g_sm.owner[ra.slab_id] != 0 && g_sm.owner[rb.slab_id] != 0);
	CHECK(g_sm.owner[ra.slab_id] != g_sm.owner[rb.slab_id]);
	/* A slab whose fd was delivered is not sent again. */
	CHECK_EQ(slab_alloc_rpc(&a, 0, 4096, &ra2, &fd), 0);
	CHECK(fd == -1 && ra2.slab_id == ra.slab_id && ra2.handle != ra.handle);

	/* NOREPLY slab ops on a live client latch -EINVAL and change nothing. */
	live = g_sm.live;
	CHECK_EQ(slab_alloc_rpc(&a, MACNV_FLAG_NOREPLY, 4096, &r, &fd), 0);
	fq.handle = ra2.handle;
	CHECK_EQ(rpc_op(&a, MACNV_OP_SLAB_FREE, MACNV_FLAG_NOREPLY, &fq, sizeof(fq), NULL, 0, NULL,
	                0, NULL),
	         0);
	CHECK_EQ(
		rpc_op(&a, MACNV_OP_SLAB_INFO, MACNV_FLAG_NOREPLY, NULL, 0, NULL, 0, NULL, 0, NULL),
		0);
	CHECK_EQ(g_sm.live, live);
	CHECK_EQ(g_sm.frees, 0);
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_STREAM_SYNC, 0), EINVAL_);
	CHECK_EQ(c_handle_op(&a, MACNV_OP_CUDA_STREAM_SYNC, 0), 0);

	/* Handles resolve only in the owning client. */
	CHECK_EQ(c_slab_free(&b, ra.handle), EINVAL_);

	/* A failing free still consumes the handle: a retry is refused, never a double free. */
	g_sm.fail_free = 1;
	CHECK_EQ(c_slab_free(&a, ra2.handle), -MACNV_LX_EIO);
	CHECK_EQ(c_slab_free(&a, ra2.handle), EINVAL_);
	CHECK_EQ(g_sm.frees, 1);
	CHECK_EQ(g_sm.live, live - 1);

	/* A reply lost to a dead peer is rolled back, so the next allocation re-sends the fd. */
	{
		struct macnv_slab_alloc_req q = {.nbytes = 4096};
		struct macnv_msg_hdr hdr;
		int dead[2];

		CHECK_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, dead), 0);
		close(dead[1]);
		live = g_sm.live;
		slab_alloc_hdr(&hdr, 0, &q);
		macnvd_cuda_handle(g_dev, dead[0], &c, &hdr, (const uint8_t *)&q);
		close(dead[0]);
		CHECK(c != NULL);
		CHECK_EQ(g_sm.live, live);
		CHECK_EQ(slab_alloc_rpc(&c, 0, 4096, &r, &fd), 0);
		CHECK(fd >= 0 && r.slab_id != ra.slab_id && r.slab_id != rb.slab_id);
		if (fd >= 0)
			close(fd);
	}
	const uint32_t c_slab = r.slab_id;

	/* Oversized requests and an exhausted pool both answer -ENOMEM. */
	CHECK_EQ(slab_alloc_rpc(&c, 0, MACNV_SLAB_MAX_ALLOC_BYTES + 1u, &r, &fd), -MACNV_LX_ENOMEM);
	CHECK_EQ(slab_alloc_rpc(&d, 0, 4096, &r, &fd), -MACNV_LX_ENOMEM);
	CHECK(fd == -1);

	/* Disconnect frees every remaining allocation exactly once and unbinds emptied slabs; the
	 * quarantined allocation keeps its slab bound. */
	macnvd_cuda_client_destroy(a);
	macnvd_cuda_client_destroy(b);
	macnvd_cuda_client_destroy(c);
	macnvd_cuda_client_destroy(d);
	CHECK_EQ(g_sm.live, 0);
	CHECK(g_sm.owner[ra.slab_id] != 0);
	CHECK_EQ(g_sm.owner[rb.slab_id], 0);
	CHECK_EQ(g_sm.owner[c_slab], 0);
	CHECK(!socket_readable());

	macnvd_cuda_destroy(g_dev);
	g_dev = NULL;
	CHECK_EQ(live_total(), 0);
	for (int i = 0; i < MOCK_SLABS; i++)
		close(g_sm.fd[i]);
}

static int slab_of_pid(int32_t pid)
{
	for (int i = 0; i < MOCK_SLABS; i++) {
		if (g_sm.retained[i] == pid)
			return i;
	}
	return -1;
}

/* Allocates one slab for a client with a known peer process; returns the slab, fd closed. */
static uint32_t alloc_one(struct macnv_client **slot)
{
	struct macnv_slab_alloc_resp r;
	int fd = -1;

	CHECK_EQ(slab_alloc_rpc(slot, 0, 4096, &r, &fd), 0);
	CHECK(fd >= 0);
	if (fd >= 0)
		close(fd);
	return r.slab_id;
}

/*
 * SLAB_ALLOC whose fd-carrying reply fails to send: to a closed peer (nothing goes out), or into
 * a full socket buffer until the send timeout expires. The allocation is rolled back.
 */
static void slab_alloc_send_fails(struct macnv_client **slot, bool full_buffer)
{
	struct macnv_slab_alloc_req q = {.nbytes = 4096};
	struct macnv_msg_hdr hdr;
	int sv[2];
	int live = g_sm.live;

	CHECK_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
	if (full_buffer) {
		struct timeval tv = {.tv_sec = 0, .tv_usec = 50000};
		char junk[4096];
		int fl = fcntl(sv[0], F_GETFL, 0);

		memset(junk, 0, sizeof(junk));
		CHECK_EQ(fcntl(sv[0], F_SETFL, fl | O_NONBLOCK), 0);
		while (send(sv[0], junk, sizeof(junk), 0) > 0)
			;
		CHECK(errno == EAGAIN || errno == EWOULDBLOCK);
		CHECK_EQ(fcntl(sv[0], F_SETFL, fl), 0);
		CHECK_EQ(setsockopt(sv[0], SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)), 0);
	} else {
		close(sv[1]);
		sv[1] = -1;
	}
	slab_alloc_hdr(&hdr, 0, &q);
	macnvd_cuda_handle(g_dev, sv[0], slot, &hdr, (const uint8_t *)&q);
	CHECK(*slot != NULL);
	CHECK_EQ(g_sm.live, live);
	close(sv[0]);
	if (sv[1] >= 0)
		close(sv[1]);
}

static void slab_retention_setup(struct macnvd_ops *ops)
{
	*ops = g_ops;
	ops->slab_alloc = mock_slab_alloc;
	ops->slab_free = mock_slab_free;
	ops->slab_release_owner = mock_slab_release_owner;
	ops->slab_retain_owner = mock_slab_retain_owner;
	ops->slab_release_retained = mock_slab_release_retained;
	ops->slab_info = mock_slab_info;
	memset(&g_sm, 0, sizeof(g_sm));
	g_sm.next_devptr = 0xa000000000ull;
	for (int i = 0; i < MOCK_SLABS; i++) {
		g_sm.fd[i] = open("/dev/null", O_RDONLY | O_CLOEXEC);
		CHECK(g_sm.fd[i] >= 0);
	}
	mock_reset();
}

static void slab_retention_teardown(void)
{
	macnvd_cuda_destroy(g_dev);
	g_dev = NULL;
	CHECK_EQ(live_total(), 0);
	for (int i = 0; i < MOCK_SLABS; i++)
		close(g_sm.fd[i]);
}

/*
 * A client whose process received a slab fd may keep the slab mapped after disconnecting: its
 * slab must never reach another client until that process exits (liveness hook).
 */
static void test_slab_retention(void)
{
	struct macnvd_cuda_config cfg;
	struct macnvd_ops ops;
	struct macnv_client *a = NULL, *b = NULL, *c = NULL, *d = NULL, *r = NULL;
	struct macnv_slab_alloc_resp resp;
	int fd = -1;

	slab_retention_setup(&ops);
	memset(&cfg, 0, sizeof(cfg));
	cfg.peer_alive = mock_peer_alive;
	CHECK_EQ(macnvd_cuda_create(&ops, &cfg, &g_dev), 0);
	if (!g_dev)
		return;
	CHECK_EQ(macnvd_cuda_peer_watch_fd(g_dev), -1); /* the hook replaces the kqueue watch */

	/* retain/release_retained come only as a pair */
	{
		struct macnvd_ops half = ops;
		struct macnvd_cuda_device *bad = NULL;

		half.slab_release_retained = NULL;
		CHECK_EQ(macnvd_cuda_create(&half, NULL, &bad), EINVAL_);
		CHECK(bad == NULL);
	}

	/*
	 * A reply carrying a slab fd that fails to send may still have passed the fd: the slab stays
	 * retained for the process after it disconnects, whether nothing went out (closed peer) or
	 * the send timed out on a full socket, until the process exits.
	 */
	for (int full = 0; full < 2; full++) {
		const int32_t pid = 1111 + full;
		const int retains = g_sm.retains;

		r = NULL;
		CHECK_EQ(macnvd_cuda_client_create(g_dev, pid, &r), 0);
		slab_alloc_send_fails(&r, full != 0);
		CHECK_EQ(g_sm.last_pid, pid); /* the quota key is the peer process */
		macnvd_cuda_client_destroy(r);
		CHECK_EQ(g_sm.retains, retains + 1);
		CHECK(slab_of_pid(pid) >= 0);
	}
	CHECK_EQ(macnvd_cuda_reap_exited_peers(g_dev), 0);
	CHECK(slab_of_pid(1111) >= 0 && slab_of_pid(1112) >= 0);
	g_sm.all_exited = true;
	CHECK_EQ(macnvd_cuda_reap_exited_peers(g_dev), 2);
	g_sm.all_exited = false;
	CHECK(slab_of_pid(1111) == -1 && slab_of_pid(1112) == -1);
	CHECK_EQ(g_sm.releases, 2);
	g_sm.retains = 0;
	g_sm.releases = 0;

	/* Connection A maps a slab and disconnects while its process still runs. */
	CHECK_EQ(macnvd_cuda_client_create(g_dev, 4242, &a), 0);
	const uint32_t sa = alloc_one(&a);
	g_sm.probe_lock = 1;
	macnvd_cuda_client_destroy(a);
	CHECK_EQ(g_sm.retains, 1);
	CHECK_EQ(slab_of_pid(4242), (int)sa);
	CHECK_EQ(g_sm.lock_busy, 0); /* retained outside the device lock */

	/* Nobody else gets A's slab: the other two serve B and C, then the pool is exhausted. */
	CHECK_EQ(macnvd_cuda_client_create(g_dev, 5353, &b), 0);
	CHECK_EQ(macnvd_cuda_client_create(g_dev, 6464, &c), 0);
	CHECK_EQ(macnvd_cuda_client_create(g_dev, 7575, &d), 0);
	const uint32_t sb = alloc_one(&b);
	const uint32_t sc = alloc_one(&c);
	CHECK(sb != sa && sc != sa && sb != sc);
	CHECK_EQ(slab_alloc_rpc(&d, 0, 4096, &resp, &fd), -MACNV_LX_ENOMEM);
	CHECK(fd == -1);
	CHECK_EQ(macnvd_cuda_reap_exited_peers(g_dev), 0);

	/* A's process exits: the next SLAB_ALLOC reaps it and D gets the slab back. */
	g_sm.exited_pid = 4242;
	CHECK_EQ(slab_alloc_rpc(&d, 0, 4096, &resp, &fd), 0);
	CHECK(fd >= 0);
	if (fd >= 0)
		close(fd);
	CHECK_EQ(resp.slab_id, sa);
	CHECK_EQ(g_sm.releases, 1);
	CHECK_EQ(g_sm.lock_busy, 0); /* zeroed outside the device lock */

	/* A process already gone when its connection closes is released immediately. */
	g_sm.exited_pid = 5353;
	macnvd_cuda_client_destroy(b);
	CHECK_EQ(slab_of_pid(5353), -1);
	CHECK_EQ(g_sm.owner[sb], 0);
	CHECK_EQ(g_sm.releases, 2);

	/* Live processes keep their slabs until an explicit reap observes their exit. */
	macnvd_cuda_client_destroy(c);
	macnvd_cuda_client_destroy(d);
	CHECK_EQ(slab_of_pid(6464), (int)sc);
	CHECK_EQ(slab_of_pid(7575), (int)sa);
	g_sm.all_exited = true;
	CHECK_EQ(macnvd_cuda_reap_exited_peers(g_dev), 2);
	CHECK_EQ(macnvd_cuda_reap_exited_peers(g_dev), 0);
	for (int i = 0; i < MOCK_SLABS; i++)
		CHECK(g_sm.owner[i] == 0 && g_sm.retained[i] == 0 && g_sm.nallocs[i] == 0);
	CHECK_EQ(g_sm.lock_busy, 0);
	CHECK_EQ(g_sm.live, 0);
	g_sm.probe_lock = 0;

	slab_retention_teardown();
}

/* The production watch: kqueue EVFILT_PROC on Darwin, kill(pid, 0) polling elsewhere. */
static void test_slab_retention_process_watch(void)
{
	struct macnvd_ops ops;
	struct macnv_client *a = NULL, *z = NULL;
	int go[2];

	slab_retention_setup(&ops);
	CHECK_EQ(macnvd_cuda_create(&ops, NULL, &g_dev), 0);
	if (!g_dev)
		return;
#ifdef __APPLE__
	CHECK(macnvd_cuda_peer_watch_fd(g_dev) >= 0);
#endif

	CHECK_EQ(pipe(go), 0);
	pid_t child = fork();
	CHECK(child >= 0);
	if (child == 0) {
		char ch;

		close(go[1]);
		_exit(read(go[0], &ch, 1) == 1 ? 0 : 1);
	}
	close(go[0]);

	CHECK_EQ(macnvd_cuda_client_create(g_dev, (int32_t)child, &a), 0);
	const uint32_t sa = alloc_one(&a);
	macnvd_cuda_client_destroy(a);
	CHECK_EQ(slab_of_pid((int32_t)child), (int)sa);
	CHECK_EQ(macnvd_cuda_reap_exited_peers(g_dev), 0);

	CHECK_EQ(write(go[1], "x", 1), 1);
	close(go[1]);
	int st = 0;
	CHECK_EQ(waitpid(child, &st, 0), child);
	CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);

	size_t reaped = 0;
	int wfd = macnvd_cuda_peer_watch_fd(g_dev);
	for (int i = 0; i < 200 && reaped == 0; i++) {
		if (wfd >= 0) {
			struct pollfd pfd = {.fd = wfd, .events = POLLIN};

			(void)poll(&pfd, 1, 10);
		} else {
			usleep(10000);
		}
		reaped = macnvd_cuda_reap_exited_peers(g_dev);
	}
	CHECK_EQ(reaped, 1);
	CHECK_EQ(slab_of_pid((int32_t)child), -1);
	CHECK_EQ(g_sm.releases, 1);

	/* The child is gone for good now: its next connection's slab is never retained. */
	CHECK_EQ(macnvd_cuda_client_create(g_dev, (int32_t)child, &z), 0);
	const uint32_t sz = alloc_one(&z);
	macnvd_cuda_client_destroy(z);
	CHECK_EQ(slab_of_pid((int32_t)child), -1);
	CHECK_EQ(g_sm.owner[sz], 0);
	CHECK_EQ(g_sm.releases, 2);

	slab_retention_teardown();
}

/*
 * A peer the kqueue cannot watch is polled instead. Here the watch descriptor stops being a
 * kqueue, so EVFILT_PROC registration fails with an error other than ESRCH: the slab must stay
 * retained while the process runs, and still be released once it exits.
 */
static void test_slab_retention_unwatchable_peer(void)
{
	struct macnvd_ops ops;
	struct macnv_client *a = NULL;
	int go[2];

	slab_retention_setup(&ops);
	CHECK_EQ(macnvd_cuda_create(&ops, NULL, &g_dev), 0);
	if (!g_dev)
		return;
	int wfd = macnvd_cuda_peer_watch_fd(g_dev);
	if (wfd >= 0) {
		int nul = open("/dev/null", O_RDONLY | O_CLOEXEC);

		CHECK(nul >= 0);
		CHECK_EQ(dup2(nul, wfd), wfd);
		close(nul);
	}

	CHECK_EQ(pipe(go), 0);
	pid_t child = fork();
	CHECK(child >= 0);
	if (child == 0) {
		char ch;

		close(go[1]);
		_exit(read(go[0], &ch, 1) == 1 ? 0 : 1);
	}
	close(go[0]);

	CHECK_EQ(macnvd_cuda_client_create(g_dev, (int32_t)child, &a), 0);
	const uint32_t sa = alloc_one(&a);
	macnvd_cuda_client_destroy(a);
	CHECK_EQ(g_sm.retains, 1);
	CHECK_EQ(g_sm.releases, 0);
	CHECK_EQ(slab_of_pid((int32_t)child), (int)sa);
	for (int i = 0; i < 3; i++)
		CHECK_EQ(macnvd_cuda_reap_exited_peers(g_dev), 0);
	CHECK_EQ(slab_of_pid((int32_t)child), (int)sa);

	CHECK_EQ(write(go[1], "x", 1), 1);
	close(go[1]);
	int st = 0;
	CHECK_EQ(waitpid(child, &st, 0), child);
	CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
	CHECK_EQ(macnvd_cuda_reap_exited_peers(g_dev), 1);
	CHECK_EQ(slab_of_pid((int32_t)child), -1);
	CHECK_EQ(g_sm.releases, 1);

	slab_retention_teardown();
}

int main(void)
{
	CHECK_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, g_sv), 0);
	test_create_failures();

	mock_reset();
	CHECK_EQ(macnvd_cuda_create(&g_ops, NULL, &g_dev), 0);
	CHECK(g_dev != NULL);
	CHECK_EQ(g_m.init_calls, 1);
	CHECK_EQ(g_m.live[K_STREAM], 1);

	test_info_and_ping();
	test_isolation();
	test_large_module_load();
	test_lifecycle();
	test_noreply_latch();
	test_crash_cleanup();
	test_telemetry_and_power();

	CHECK_EQ(live_total(), 1);
	macnvd_cuda_destroy(g_dev);
	CHECK_EQ(live_total(), 0);
	CHECK_EQ(g_m.shutdown_calls, 1);
	macnvd_cuda_destroy(NULL);
	CHECK(!socket_readable());

	test_slabs();
	test_slab_retention();
	test_slab_retention_process_watch();
	test_slab_retention_unwatchable_peer();

	close(g_sv[0]);
	close(g_sv[1]);
	mock_reset();
	if (g_fail) {
		fprintf(stderr, "test_macnvd_cuda: %d check(s) failed\n", g_fail);
		return 1;
	}
	puts("test_macnvd_cuda: ok");
	return 0;
}
