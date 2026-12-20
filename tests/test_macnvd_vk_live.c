/*
 * Live Vulkan daemon gate (RTX 3090, sm_86): a Wire v3 client of a running macnvd.
 *
 *   test_macnvd_vk_live [--socket PATH]   (default $MACNV_SOCKET, else /tmp/macnvd.sock)
 *
 * Verifies over the daemon's socket, against real hardware:
 *   1. VK_INFO (classes, enabled TPCs - 41 on an RTX 3090 - VRAM, 2048 semaphore slots) and a
 *      monotonic VK_TIMESTAMP.
 *   2. VK_DEV_CREATE delivers the VM's semaphore page fd, mapped PROT_READ.
 *   3. VK_BO_ALLOC of GART (slab fd delivered) and VRAM BOs; VK_VM_BIND of pitch GART, generic
 *      (kind 6) VRAM and a sparse range; a mapped BO refuses VK_BO_FREE.
 *   4. VK_CHAN_CREATE of a GR channel (3D, compute, 2D, I2M, copy) and a copy channel; VK_EXEC
 *      waiting on a CPU-signalled sync and releasing another, read straight from the mapped page
 *      and through VK_SYNC_WAIT; a compute inline upload into the VRAM BO copied back by the copy
 *      channel (gated on the GR channel's release) matches; the sparse range reads as zero.
 *   5. A VK_VM_BIND queued on a sync the GPU releases runs on its own and signals its own sync;
 *      the BO it maps is then readable through the new mapping.
 *   6. A CUDA client on another connection allocates, copies and frees while this client is
 *      blocked in VK_SYNC_WAIT.
 *   7. A child process holding a VM, BOs, a channel and a pending wait exits abruptly: its video
 *      memory comes back.
 *   8. Work that cannot finish now never holds the daemon: more execs than the ring holds, all
 *      waiting on a timeline only this client signals, are queued rather than waited for (another
 *      connection is served meanwhile) and drain once the client signals; a channel destroyed
 *      with work stuck behind a semaphore nobody signals is closed, and answered, after the drain
 *      time, while another connection is served.
 *   9. Orderly teardown, with VK_DEV_DESTROY refused while the VM still holds objects, returns
 *      every byte of video memory taken.
 *  10. A client's MMU fault is its own: a child writes through its GR channel to a VA it has just
 *      unmapped, sees its wait fail with EIO, and exits. Afterwards another client allocates a
 *      16 MiB VRAM BO (cleared on the daemon's own channel) that reads back as zero, runs work on
 *      new GR and copy channels, and a CUDA client allocates, fills, copies, launches and
 *      synchronizes a compute kernel, verifies its output, and frees.
 * The daemon's clean SIGTERM shutdown is the caller's to check afterwards.
 */
#include "macnv/wire.h"
#include "submit.h"

#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define PB_VA 0x10000000ull
#define RB_VA 0x20000000ull
#define VRAM_VA 0x30000000ull
#define SPARSE_VA 0x40000000ull
#define VRAM2_VA 0x50000000ull
#define BUF_BYTES (64u * 1024u)
#define PATTERN_BYTES 4096u

#define FAIL(...)                                                                                  \
	do {                                                                                       \
		fprintf(stderr, "FAIL: " __VA_ARGS__);                                             \
		fputc('\n', stderr);                                                               \
		exit(1);                                                                           \
	} while (0)

static const char *g_sock;
static const char *g_argv0;
static uint32_t g_req;
static void *g_slab[MACNV_MAX_WIRE_SLABS]; /* every slab fd received, mapped read-write */
static uint64_t g_slab_size[MACNV_MAX_WIRE_SLABS];

static inline void dmb_oshst(void)
{
#if defined(__aarch64__)
	__asm__ volatile("dmb oshst" ::: "memory");
#else
	__atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

static inline void dmb_oshld(void)
{
#if defined(__aarch64__)
	__asm__ volatile("dmb oshld" ::: "memory");
#else
	__atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
}

static void sleep_ms(unsigned ms)
{
	struct timespec ts = {.tv_sec = (time_t)(ms / 1000u),
	                      .tv_nsec = (long)(ms % 1000u) * 1000000L};
	nanosleep(&ts, NULL);
}

static int connect_daemon(void)
{
	int fd = -1;

	if (macnv_wire_connect(g_sock, &fd) != 0)
		FAIL("cannot connect to %s", g_sock);
	return fd;
}

static int try_read_file(const char *path, uint8_t **out_buf, size_t *out_len)
{
	FILE *f = fopen(path, "rb");
	if (!f)
		return 0;
	if (fseek(f, 0, SEEK_END) != 0) {
		fclose(f);
		return 0;
	}
	long sz = ftell(f);
	if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
		fclose(f);
		return 0;
	}
	uint8_t *buf = malloc((size_t)sz);
	if (!buf) {
		fclose(f);
		FAIL("out of memory reading %s", path);
	}
	if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
		free(buf);
		fclose(f);
		return 0;
	}
	fclose(f);
	*out_buf = buf;
	*out_len = (size_t)sz;
	return 1;
}

static void load_copy2d_cubin(uint32_t cc_major, uint32_t cc_minor, uint8_t **out_buf,
                              size_t *out_len)
{
	char filename[64];
	char path[1024];
	snprintf(filename, sizeof(filename), "copy2d.sm_%u%u.cubin", cc_major, cc_minor);

	const char *env_kdir = getenv("MACNV_KERNEL_DIR");
	if (env_kdir && env_kdir[0]) {
		int n = snprintf(path, sizeof(path), "%s/%s", env_kdir, filename);
		if (n > 0 && (size_t)n < sizeof(path) && try_read_file(path, out_buf, out_len))
			return;
	}

	{
		int n = snprintf(path, sizeof(path), "share/macnv/kernels/%s", filename);
		if (n > 0 && (size_t)n < sizeof(path) && try_read_file(path, out_buf, out_len))
			return;
	}

	if (g_argv0 && g_argv0[0]) {
		const char *slash = strrchr(g_argv0, '/');
		if (slash) {
			size_t dir_len = (size_t)(slash - g_argv0);
			int n = snprintf(path, sizeof(path), "%.*s/../share/macnv/kernels/%s",
			                 (int)dir_len, g_argv0, filename);
			if (n > 0 && (size_t)n < sizeof(path) &&
			    try_read_file(path, out_buf, out_len))
				return;
		}
	}

	const char *env_home = getenv("MACNV_HOME");
	if (env_home && env_home[0]) {
		int n = snprintf(path, sizeof(path), "%s/share/macnv/kernels/%s", env_home,
		                 filename);
		if (n > 0 && (size_t)n < sizeof(path) && try_read_file(path, out_buf, out_len))
			return;
	}

	const char *home = getenv("HOME");
	if (home && home[0]) {
		int n = snprintf(path, sizeof(path), "%s/.local/macnv/share/macnv/kernels/%s", home,
		                 filename);
		if (n > 0 && (size_t)n < sizeof(path) && try_read_file(path, out_buf, out_len))
			return;
	}

	FAIL("cannot locate %s for post-fault CUDA kernel launch", filename);
}

/* A request whose reply is resp_len bytes (when it succeeds). Returns the daemon's status. */
static int32_t call(int fd, uint16_t op, const void *req, uint32_t len, void *resp,
                    uint32_t resp_len)
{
	uint8_t *p = NULL;
	uint32_t plen = 0;
	int32_t st = 0;

	if (macnv_wire_call(fd, op, 0, ++g_req, req, len, &p, &plen, &st) != 0)
		FAIL("transport error on op %#x", op);
	if (st == 0 && plen != resp_len)
		FAIL("op %#x replied %u bytes, want %u", op, plen, resp_len);
	if (st == 0 && resp_len)
		memcpy(resp, p, resp_len);
	free(p);
	return st;
}

/* A request whose reply may carry a slab fd: the slab is mapped read-write once. */
static int32_t call_slab(int fd, uint16_t op, const void *req, uint32_t len, void *resp,
                         uint32_t resp_len, int *slab_fd_out)
{
	struct macnv_slab_desc d;
	int sfd = -1;
	int32_t st = 0;

	if (macnv_wire_call_slab(fd, op, ++g_req, req, len, resp, resp_len, &sfd, &d, &st) != 0)
		FAIL("transport error on op %#x", op);
	if (sfd >= 0 && !g_slab[d.slab_id]) {
		g_slab[d.slab_id] =
			mmap(NULL, d.slab_size, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
		if (g_slab[d.slab_id] == MAP_FAILED)
			FAIL("mmap of slab %u failed", d.slab_id);
		g_slab_size[d.slab_id] = d.slab_size;
	}
	if (slab_fd_out)
		*slab_fd_out = sfd;
	else if (sfd >= 0)
		close(sfd);
	return st;
}

static void send_raw(int fd, uint16_t op, uint32_t req_id, const void *p, uint32_t len)
{
	struct macnv_msg_hdr h = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = op,
		.req_id = req_id,
		.payload_len = len,
	};
	if (macnv_wire_send(fd, &h, p, NULL, 0) != 0)
		FAIL("send of op %#x failed", op);
}

static int32_t recv_raw(int fd, uint16_t op, uint32_t req_id)
{
	struct macnv_msg_hdr h;
	uint8_t *p = NULL;

	if (macnv_wire_recv(fd, &h, &p, NULL, NULL, 0) != 0)
		FAIL("receive of op %#x failed", op);
	free(p);
	if (h.op != op || h.req_id != req_id)
		FAIL("reply op %#x req %u, want op %#x req %u", h.op, h.req_id, op, req_id);
	return h.status;
}

static struct macnv_vk_info_resp vk_info(int fd)
{
	struct macnv_vk_info_resp info;

	if (call(fd, MACNV_OP_VK_INFO, NULL, 0, &info, sizeof(info)) != 0)
		FAIL("VK_INFO");
	return info;
}

static struct macnv_vk_bo_alloc_resp bo_alloc(int fd, uint32_t vm, uint32_t flags, uint64_t size,
                                              uint64_t align)
{
	struct macnv_vk_bo_alloc_req q = {
		.vm_id = vm, .flags = flags, .size = size, .align = align};
	struct macnv_vk_bo_alloc_resp r;
	int32_t st = call_slab(fd, MACNV_OP_VK_BO_ALLOC, &q, sizeof(q), &r, sizeof(r), NULL);

	if (st != 0)
		FAIL("VK_BO_ALLOC flags %#x size %llu: %d", flags, (unsigned long long)size, st);
	return r;
}

static uint8_t *bo_cpu(const struct macnv_vk_bo_alloc_resp *r)
{
	if (r->slab_id >= MACNV_MAX_WIRE_SLABS || !g_slab[r->slab_id])
		FAIL("GART BO in slab %u whose fd never arrived", r->slab_id);
	return (uint8_t *)g_slab[r->slab_id] + r->slab_offset;
}

static struct macnv_vk_sync_create_resp sync_new(int fd, uint32_t vm, uint64_t initial)
{
	struct macnv_vk_sync_create_req q = {.vm_id = vm, .initial_value = initial};
	struct macnv_vk_sync_create_resp r;

	if (call(fd, MACNV_OP_VK_SYNC_CREATE, &q, sizeof(q), &r, sizeof(r)) != 0)
		FAIL("VK_SYNC_CREATE");
	return r;
}

static int32_t id_op(int fd, uint16_t op, uint32_t id)
{
	struct macnv_vk_id_req q = {.id = id};

	return call(fd, op, &q, sizeof(q), NULL, 0);
}

static int32_t vm_bind(int fd, uint32_t vm, const struct macnv_vk_bind_op *ops, uint32_t nops,
                       const struct macnv_vk_sync_op *waits, uint32_t nwaits,
                       const struct macnv_vk_sync_op *sigs, uint32_t nsigs)
{
	struct macnv_vk_vm_bind_req h = {
		.vm_id = vm, .nops = nops, .nwaits = nwaits, .nsignals = nsigs};
	uint8_t *buf = NULL;
	uint32_t len = 0;

	if (macnv_wire_vk_pack_vm_bind(&h, ops, waits, sigs, &buf, &len) != 0)
		FAIL("pack VK_VM_BIND");
	int32_t st = call(fd, MACNV_OP_VK_VM_BIND, buf, len, NULL, 0);
	free(buf);
	return st;
}

static int32_t vk_exec(int fd, uint32_t chan, const struct macnv_vk_push *pushes, uint32_t npushes,
                       const struct macnv_vk_sync_op *waits, uint32_t nwaits,
                       const struct macnv_vk_sync_op *sigs, uint32_t nsigs)
{
	struct macnv_vk_exec_req h = {
		.chan_id = chan, .npushes = npushes, .nwaits = nwaits, .nsignals = nsigs};
	uint8_t *buf = NULL;
	uint32_t len = 0;

	if (macnv_wire_vk_pack_exec(&h, pushes, waits, sigs, &buf, &len) != 0)
		FAIL("pack VK_EXEC");
	int32_t st = call(fd, MACNV_OP_VK_EXEC, buf, len, NULL, 0);
	free(buf);
	return st;
}

static uint8_t *pack_wait(uint32_t sync, uint64_t value, uint64_t timeout_ns, uint32_t *len)
{
	struct macnv_vk_sync_op e = {.sync_id = sync, .value = value};
	struct macnv_vk_sync_wait_req h = {.count = 1, .timeout_ns = timeout_ns};
	uint8_t *buf = NULL;

	if (macnv_wire_vk_pack_sync_wait(&h, &e, &buf, len) != 0)
		FAIL("pack VK_SYNC_WAIT");
	return buf;
}

static int32_t sync_wait(int fd, uint32_t sync, uint64_t value, uint64_t timeout_ns)
{
	uint32_t len = 0;
	uint8_t *buf = pack_wait(sync, value, timeout_ns, &len);
	int32_t st = call(fd, MACNV_OP_VK_SYNC_WAIT, buf, len, NULL, 0);

	free(buf);
	return st;
}

static int32_t sync_signal(int fd, uint32_t sync, uint64_t value)
{
	struct macnv_vk_sync_signal_req q = {.sync_id = sync, .value = value};

	return call(fd, MACNV_OP_VK_SYNC_SIGNAL, &q, sizeof(q), NULL, 0);
}

static double now_s(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

/* VK_SYNC_QUERY's status (a latched error, or 0). */
static int32_t sync_query_status(int fd, uint32_t sync)
{
	struct macnv_vk_id_req q = {.id = sync};
	struct macnv_vk_sync_query_resp r;

	return call(fd, MACNV_OP_VK_SYNC_QUERY, &q, sizeof(q), &r, sizeof(r));
}

static struct macnv_vk_bind_op map_op(uint32_t bo, uint64_t va, uint64_t range, uint8_t kind)
{
	return (struct macnv_vk_bind_op){
		.op = MACNV_VK_BIND_MAP, .bo_id = bo, .va = va, .range = range, .pte_kind = kind};
}

static struct macnv_vk_bind_op plain_op(uint32_t kind, uint64_t va, uint64_t range)
{
	return (struct macnv_vk_bind_op){.op = kind, .va = va, .range = range};
}

/* 7's child: take a VM, video memory, a channel and a pending wait, report, and vanish. */
static void crash_child(int report_fd, uint64_t vram_bytes)
{
	const int fd = connect_daemon();
	struct macnv_vk_dev_create_req dq = {0};
	struct macnv_vk_dev_create_resp d;

	if (call_slab(fd, MACNV_OP_VK_DEV_CREATE, &dq, sizeof(dq), &d, sizeof(d), NULL) != 0)
		_exit(2);
	struct macnv_vk_bo_alloc_resp v = bo_alloc(fd, d.vm_id, MACNV_VK_BO_VRAM, vram_bytes, 0);
	struct macnv_vk_bo_alloc_resp g = bo_alloc(fd, d.vm_id, MACNV_VK_BO_GART, 1u << 20, 0);
	struct macnv_vk_bind_op ops[2] = {map_op(v.bo_id, VRAM_VA, vram_bytes, 6),
	                                  map_op(g.bo_id, PB_VA, 1u << 20, 0)};
	struct macnv_vk_chan_create_req cq = {.vm_id = d.vm_id, .engine_mask = MACNV_VK_ENGINE_ALL};
	struct macnv_vk_id_resp ch;
	if (vm_bind(fd, d.vm_id, ops, 2, NULL, 0, NULL, 0) != 0 ||
	    call(fd, MACNV_OP_VK_CHAN_CREATE, &cq, sizeof(cq), &ch, sizeof(ch)) != 0)
		_exit(3);
	struct macnv_vk_sync_create_resp s = sync_new(fd, d.vm_id, 0);
	uint32_t len = 0;
	uint8_t *w = pack_wait(s.sync_id, 1, MACNV_VK_TIMEOUT_INFINITE, &len);
	send_raw(fd, MACNV_OP_VK_SYNC_WAIT, 999, w, len);
	const uint64_t during = vk_info(fd).vram_free_bytes;
	if (write(report_fd, &during, sizeof(during)) != (ssize_t)sizeof(during))
		_exit(4);
	_exit(0); /* no cleanup: the daemon must do it */
}

/* 10's child: fault its own GR channel by writing through a VA it has just unmapped (an I2M
 * inline upload, the same use-after-unmap write by GR seen from a game), report how its wait
 * ended, and vanish without cleaning up. */
static void fault_child(int report_fd, const struct macnv_vk_info_resp *info)
{
	/* the parent's slab mappings are its connection's, not this one's */
	memset(g_slab, 0, sizeof(g_slab));
	memset(g_slab_size, 0, sizeof(g_slab_size));
	const int fd = connect_daemon();
	struct macnv_vk_dev_create_req dq = {0};
	struct macnv_vk_dev_create_resp d;

	if (call_slab(fd, MACNV_OP_VK_DEV_CREATE, &dq, sizeof(dq), &d, sizeof(d), NULL) != 0)
		_exit(2);
	struct macnv_vk_bo_alloc_resp pb = bo_alloc(fd, d.vm_id, MACNV_VK_BO_GART, BUF_BYTES, 0);
	struct macnv_vk_bo_alloc_resp v =
		bo_alloc(fd, d.vm_id, MACNV_VK_BO_VRAM, BUF_BYTES, 1u << 16);
	struct macnv_vk_bind_op ops[2] = {
		map_op(pb.bo_id, PB_VA, BUF_BYTES, MACNV_VK_PTE_KIND_PITCH),
		map_op(v.bo_id, VRAM_VA, BUF_BYTES, MACNV_VK_PTE_KIND_GENERIC),
	};
	struct macnv_vk_chan_create_req gq = {.vm_id = d.vm_id, .engine_mask = MACNV_VK_ENGINE_ALL};
	struct macnv_vk_id_resp gr;
	if (vm_bind(fd, d.vm_id, ops, 2, NULL, 0, NULL, 0) != 0 ||
	    call(fd, MACNV_OP_VK_CHAN_CREATE, &gq, sizeof(gq), &gr, sizeof(gr)) != 0)
		_exit(3);
	struct macnv_vk_bind_op un = plain_op(MACNV_VK_BIND_UNMAP, VRAM_VA, BUF_BYTES);
	if (vm_bind(fd, d.vm_id, &un, 1, NULL, 0, NULL, 0) != 0)
		_exit(4);
	static uint8_t pattern[PATTERN_BYTES];
	memset(pattern, 0x5a, sizeof(pattern));
	tinynv_cmdbuf_t cb = {.words = (uint32_t *)bo_cpu(&pb), .n = 0, .cap = BUF_BYTES / 4u};
	if (tinynv_cmd_set_object(&cb, 0, info->class_3d) ||
	    tinynv_cmd_set_object(&cb, 1, info->class_compute) ||
	    tinynv_cmd_set_object(&cb, 2, info->class_i2m) ||
	    tinynv_cmd_set_object(&cb, 3, info->class_2d) ||
	    tinynv_cmd_set_object(&cb, 4, info->class_copy) ||
	    tinynv_cmd_inline_upload(&cb, VRAM_VA, pattern, PATTERN_BYTES))
		_exit(5);
	dmb_oshst();
	const struct macnv_vk_sync_create_resp s = sync_new(fd, d.vm_id, 0);
	struct macnv_vk_push push = {
		.va = PB_VA, .size_bytes = cb.n * 4u, .flags = MACNV_VK_PUSH_NO_PREFETCH};
	struct macnv_vk_sync_op sig = {.sync_id = s.sync_id, .value = 1};
	int32_t st = vk_exec(fd, gr.id, &push, 1, NULL, 0, &sig, 1);
	if (st == 0)
		st = sync_wait(fd, s.sync_id, 1, 5000000000ull);
	if (write(report_fd, &st, sizeof(st)) != (ssize_t)sizeof(st))
		_exit(6);
	_exit(0); /* no cleanup: the daemon must do it */
}

/* Free video memory once it is back to at least `want`, polled for up to five seconds. */
static uint64_t vram_back_to(int fd, uint64_t want)
{
	uint64_t now = 0;

	for (int i = 0; i < 100; i++) {
		now = vk_info(fd).vram_free_bytes;
		if (now >= want)
			break;
		sleep_ms(50);
	}
	return now;
}

/* 10. A client's MMU fault is its own. */
static void gate_fault_isolation(int fd, const struct macnv_vk_info_resp *info)
{
	const uint64_t before = vk_info(fd).vram_free_bytes;
	int pfd[2];
	if (pipe(pfd) != 0)
		FAIL("pipe");
	const pid_t pid = fork();
	if (pid < 0)
		FAIL("fork");
	if (pid == 0) {
		close(pfd[0]);
		fault_child(pfd[1], info);
	}
	close(pfd[1]);
	int32_t fault_st = 0;
	int wst = 0;
	const ssize_t got = read(pfd[0], &fault_st, sizeof(fault_st));
	close(pfd[0]);
	if (waitpid(pid, &wst, 0) != pid || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0 ||
	    got != (ssize_t)sizeof(fault_st))
		FAIL("fault child (status %#x)", wst);
	if (fault_st != -MACNV_LX_EIO)
		FAIL("the write through an unmapped VA ended its wait with %d, not -EIO", fault_st);
	const uint64_t reclaimed = vram_back_to(fd, before);
	if (reclaimed < before)
		FAIL("the faulted client's video memory never came back (%llu before, %llu after)",
		     (unsigned long long)before, (unsigned long long)reclaimed);

	/* another client: a cleared 16 MiB VRAM BO, GR and copy work */
	const uint64_t big_bytes = 16ull << 20;
	struct macnv_vk_dev_create_req dq = {0};
	struct macnv_vk_dev_create_resp d;
	if (call_slab(fd, MACNV_OP_VK_DEV_CREATE, &dq, sizeof(dq), &d, sizeof(d), NULL) != 0)
		FAIL("VK_DEV_CREATE after another client's fault");
	const uint32_t vm = d.vm_id;
	struct macnv_vk_bo_alloc_resp big = bo_alloc(fd, vm, MACNV_VK_BO_VRAM, big_bytes, 1u << 16);
	struct macnv_vk_bo_alloc_resp pb = bo_alloc(fd, vm, MACNV_VK_BO_GART, BUF_BYTES, 0);
	struct macnv_vk_bo_alloc_resp rb = bo_alloc(fd, vm, MACNV_VK_BO_GART, BUF_BYTES, 0);
	uint32_t *pbw = (uint32_t *)bo_cpu(&pb);
	uint8_t *rbp = bo_cpu(&rb);
	memset(pbw, 0, BUF_BYTES);
	memset(rbp, 0xa5, BUF_BYTES);
	dmb_oshst();
	struct macnv_vk_bind_op ops[3] = {
		map_op(pb.bo_id, PB_VA, BUF_BYTES, MACNV_VK_PTE_KIND_PITCH),
		map_op(rb.bo_id, RB_VA, BUF_BYTES, MACNV_VK_PTE_KIND_PITCH),
		map_op(big.bo_id, VRAM_VA, big_bytes, MACNV_VK_PTE_KIND_GENERIC),
	};
	if (vm_bind(fd, vm, ops, 3, NULL, 0, NULL, 0) != 0)
		FAIL("VK_VM_BIND after another client's fault");
	struct macnv_vk_chan_create_req gq = {.vm_id = vm, .engine_mask = MACNV_VK_ENGINE_ALL};
	struct macnv_vk_chan_create_req cq = {.vm_id = vm, .engine_mask = MACNV_VK_ENGINE_COPY};
	struct macnv_vk_id_resp gr, ce;
	if (call(fd, MACNV_OP_VK_CHAN_CREATE, &gq, sizeof(gq), &gr, sizeof(gr)) != 0 ||
	    call(fd, MACNV_OP_VK_CHAN_CREATE, &cq, sizeof(cq), &ce, sizeof(ce)) != 0)
		FAIL("VK_CHAN_CREATE GR / COPY after another client's fault");
	const struct macnv_vk_sync_create_resp s = sync_new(fd, vm, 0);
	const uint64_t s_va = info->sem_va + s.sem_offset;

	tinynv_cmdbuf_t g = {.words = pbw, .n = 0, .cap = 1024u};
	if (tinynv_cmd_set_object(&g, 0, info->class_3d) ||
	    tinynv_cmd_set_object(&g, 1, info->class_compute) ||
	    tinynv_cmd_set_object(&g, 2, info->class_i2m) ||
	    tinynv_cmd_set_object(&g, 3, info->class_2d) ||
	    tinynv_cmd_set_object(&g, 4, info->class_copy))
		FAIL("build SET_OBJECT pushbuffer");
	const uint32_t ce_off = 16384u;
	tinynv_cmdbuf_t c = {.words = pbw + ce_off / 4u, .n = 0, .cap = 1024u};
	if (tinynv_cmd_set_object(&c, 4, info->class_copy) ||
	    tinynv_cmd_copy(&c, RB_VA, VRAM_VA + big_bytes - BUF_BYTES, BUF_BYTES) ||
	    tinynv_cmd_copy_release(&c, s_va, 2))
		FAIL("build readback pushbuffer");
	dmb_oshst();
	struct macnv_vk_push gp = {
		.va = PB_VA, .size_bytes = g.n * 4u, .flags = MACNV_VK_PUSH_NO_PREFETCH};
	struct macnv_vk_push cp = {.va = PB_VA + ce_off, .size_bytes = c.n * 4u};
	struct macnv_vk_sync_op sig1 = {.sync_id = s.sync_id, .value = 1};
	if (vk_exec(fd, gr.id, &gp, 1, NULL, 0, &sig1, 1) != 0 ||
	    sync_wait(fd, s.sync_id, 1, 2000000000ull) != 0)
		FAIL("GR work after another client's GR fault");
	if (vk_exec(fd, ce.id, &cp, 1, NULL, 0, NULL, 0) != 0 ||
	    sync_wait(fd, s.sync_id, 2, 2000000000ull) != 0)
		FAIL("copy work after another client's fault");
	dmb_oshld();
	for (uint32_t i = 0; i < BUF_BYTES; i++) {
		if (rbp[i] != 0)
			FAIL("the tail of the new 16 MiB VRAM BO reads %#x at byte %u: it was not "
			     "cleared",
			     rbp[i], i);
	}

	/* Tear down the post-fault Vulkan client and confirm every byte of Vulkan VRAM is returned
	 * before the first-ever CUDA kernel launch (which lazily initializes the daemon's one-time
	 * CUDA compute arena on a freshly booted daemon). */
	if (id_op(fd, MACNV_OP_VK_CHAN_DESTROY, gr.id) != 0 ||
	    id_op(fd, MACNV_OP_VK_CHAN_DESTROY, ce.id) != 0 ||
	    id_op(fd, MACNV_OP_VK_SYNC_DESTROY, s.sync_id) != 0)
		FAIL("VK_CHAN_DESTROY / VK_SYNC_DESTROY after the fault gate");
	struct macnv_vk_bind_op un[3] = {
		plain_op(MACNV_VK_BIND_UNMAP, PB_VA, BUF_BYTES),
		plain_op(MACNV_VK_BIND_UNMAP, RB_VA, BUF_BYTES),
		plain_op(MACNV_VK_BIND_UNMAP, VRAM_VA, big_bytes),
	};
	if (vm_bind(fd, vm, un, 3, NULL, 0, NULL, 0) != 0 ||
	    id_op(fd, MACNV_OP_VK_BO_FREE, pb.bo_id) != 0 ||
	    id_op(fd, MACNV_OP_VK_BO_FREE, rb.bo_id) != 0 ||
	    id_op(fd, MACNV_OP_VK_BO_FREE, big.bo_id) != 0 ||
	    id_op(fd, MACNV_OP_VK_DEV_DESTROY, vm) != 0)
		FAIL("teardown after the fault gate");
	const uint64_t vk_end = vram_back_to(fd, before);
	if (vk_end < before)
		FAIL("Vulkan video memory not all returned after the fault gate (%llu before, %llu "
		     "after)",
		     (unsigned long long)before, (unsigned long long)vk_end);

	/* a CUDA client */
	const int cfd = connect_daemon();
	enum { N = 4096 };
	struct macnv_cuda_malloc_req mq = {.nbytes = 1u << 20};
	struct macnv_cuda_malloc_resp mr;
	if (call(cfd, MACNV_OP_CUDA_MALLOC, &mq, sizeof(mq), &mr, sizeof(mr)) != 0)
		FAIL("CUDA_MALLOC after a Vulkan client's fault");
	struct macnv_cuda_memset_req sq = {.dst_devptr = mr.devptr, .nbytes = 1u << 20, .value = 0};
	struct macnv_cuda_memcpy_dtoh_req dq2 = {.src_devptr = mr.devptr, .nbytes = N * 4u};
	static uint32_t down[N];
	memset(down, 0xa5, sizeof(down));
	if (call(cfd, MACNV_OP_CUDA_MEMSET, &sq, sizeof(sq), NULL, 0) != 0 ||
	    call(cfd, MACNV_OP_CUDA_MEMCPY_DTOH, &dq2, sizeof(dq2), down, sizeof(down)) != 0)
		FAIL("CUDA memset and readback after a Vulkan client's fault");
	for (uint32_t i = 0; i < N; i++) {
		if (down[i] != 0)
			FAIL("CUDA memset left word %u as %#x", i, down[i]);
	}
	static struct {
		struct macnv_cuda_memcpy_htod_req h;
		uint32_t data[N];
	} up;
	up.h = (struct macnv_cuda_memcpy_htod_req){.dst_devptr = mr.devptr,
	                                           .nbytes = sizeof(up.data)};
	for (uint32_t i = 0; i < N; i++)
		up.data[i] = 0xfa170000u ^ i;
	if (call(cfd, MACNV_OP_CUDA_MEMCPY_HTOD, &up, sizeof(up), NULL, 0) != 0 ||
	    call(cfd, MACNV_OP_CUDA_MEMCPY_DTOH, &dq2, sizeof(dq2), down, sizeof(down)) != 0 ||
	    memcmp(down, up.data, sizeof(down)) != 0)
		FAIL("CUDA round trip after a Vulkan client's fault");

	/* Launch and synchronize a real CUDA compute kernel so tinynv_exec_flush -> tinynv_gsp_poll
	 * directly exercises GSP-RM fault-state recovery on the CUDA compute path. */
	struct macnv_cuda_info_resp cinfo;
	if (call(cfd, MACNV_OP_CUDA_INFO, NULL, 0, &cinfo, sizeof(cinfo)) != 0)
		FAIL("CUDA_INFO after a Vulkan client's fault");
	uint8_t *cubin = NULL;
	size_t cubin_len = 0;
	load_copy2d_cubin(cinfo.cc_major, cinfo.cc_minor, &cubin, &cubin_len);

	const size_t mod_req_len = sizeof(struct macnv_cuda_module_load_req) + cubin_len;
	uint8_t *mod_req = malloc(mod_req_len);
	if (!mod_req)
		FAIL("out of memory for CUDA_MODULE_LOAD request");
	struct macnv_cuda_module_load_req mlq = {.nbytes = cubin_len};
	memcpy(mod_req, &mlq, sizeof(mlq));
	memcpy(mod_req + sizeof(mlq), cubin, cubin_len);
	free(cubin);
	struct macnv_cuda_handle_resp mod;
	if (call(cfd, MACNV_OP_CUDA_MODULE_LOAD, mod_req, (uint32_t)mod_req_len, &mod,
	         sizeof(mod)) != 0)
		FAIL("CUDA_MODULE_LOAD after a Vulkan client's fault");
	free(mod_req);

	static const char kname[] = "tinycudart_copy2d";
	const uint32_t kname_len = (uint32_t)(sizeof(kname) - 1u);
	uint8_t gk_buf[sizeof(struct macnv_cuda_get_kernel_req) + sizeof(kname) - 1u];
	struct macnv_cuda_get_kernel_req gkq = {.module_id = mod.handle, .name_len = kname_len};
	memcpy(gk_buf, &gkq, sizeof(gkq));
	memcpy(gk_buf + sizeof(gkq), kname, kname_len);
	struct macnv_cuda_get_kernel_resp kern;
	if (call(cfd, MACNV_OP_CUDA_GET_KERNEL, gk_buf, (uint32_t)sizeof(gk_buf), &kern,
	         sizeof(kern)) != 0)
		FAIL("CUDA_GET_KERNEL(%s) after a Vulkan client's fault", kname);
	if (kern.num_params != 7u)
		FAIL("CUDA_GET_KERNEL(%s) returned %u params, want 7", kname, kern.num_params);

	const uint64_t dst_devptr = mr.devptr + (512u << 10);
	const uint64_t p_src = mr.devptr;
	const uint64_t p_dst = dst_devptr;
	const int64_t p_spitch = 256;
	const int64_t p_dpitch = 256;
	const int64_t p_width = 256;
	const int64_t p_height = (int64_t)((N * 4u) / 256u);
	const int32_t p_vec = 16;
	const void *p_vals[7] = {&p_src, &p_dst, &p_spitch, &p_dpitch, &p_width, &p_height, &p_vec};
	const uint16_t p_sizes[7] = {8u, 8u, 8u, 8u, 8u, 8u, 4u};

	uint8_t prm[256];
	memset(prm, 0, sizeof(prm));
	uint32_t prm_len = 0;
	for (uint32_t pi = 0; pi < 7u; pi++) {
		const uint32_t off = kern.params[pi].offset;
		const uint32_t sz = kern.params[pi].size;
		if (sz != p_sizes[pi] || off + sz > sizeof(prm))
			FAIL("unexpected %s param %u layout (off=%u size=%u)", kname, pi, off, sz);
		memcpy(prm + off, p_vals[pi], sz);
		if (off + sz > prm_len)
			prm_len = off + sz;
	}

	uint8_t launch_buf[sizeof(struct macnv_cuda_launch_req) + sizeof(prm)];
	struct macnv_cuda_launch_req lq = {
		.stream_id = 0,
		.kernel_id = kern.kernel_id,
		.gx = 1u,
		.gy = (uint32_t)p_height,
		.gz = 1u,
		.bx = 256u,
		.by = 1u,
		.bz = 1u,
		.dyn_smem = 0u,
		.params_len = prm_len,
	};
	memcpy(launch_buf, &lq, sizeof(lq));
	memcpy(launch_buf + sizeof(lq), prm, prm_len);
	struct macnv_cuda_handle_req sync_q = {.handle = 0};
	struct macnv_cuda_memcpy_dtoh_req dq_k = {.src_devptr = dst_devptr, .nbytes = N * 4u};
	memset(down, 0x5a, sizeof(down));
	if (call(cfd, MACNV_OP_CUDA_LAUNCH, launch_buf, (uint32_t)(sizeof(lq) + prm_len), NULL,
	         0) != 0 ||
	    call(cfd, MACNV_OP_CUDA_STREAM_SYNC, &sync_q, sizeof(sync_q), NULL, 0) != 0 ||
	    call(cfd, MACNV_OP_CUDA_MEMCPY_DTOH, &dq_k, sizeof(dq_k), down, sizeof(down)) != 0 ||
	    memcmp(down, up.data, sizeof(down)) != 0)
		FAIL("CUDA kernel launch/sync/readback after a Vulkan client's fault");

	struct macnv_cuda_handle_req uq = {.handle = mod.handle};
	struct macnv_cuda_free_req fq = {.devptr = mr.devptr};
	if (call(cfd, MACNV_OP_CUDA_MODULE_UNLOAD, &uq, sizeof(uq), NULL, 0) != 0 ||
	    call(cfd, MACNV_OP_CUDA_FREE, &fq, sizeof(fq), NULL, 0) != 0)
		FAIL("CUDA teardown after a Vulkan client's fault");

	/* Now that the CUDA compute arena is initialized, verify a subsequent CUDA alloc+free
	 * returns every byte of VRAM cleanly. */
	const uint64_t cuda_before = vk_info(fd).vram_free_bytes;
	struct macnv_cuda_malloc_resp mr2;
	if (call(cfd, MACNV_OP_CUDA_MALLOC, &mq, sizeof(mq), &mr2, sizeof(mr2)) != 0)
		FAIL("second CUDA_MALLOC after a Vulkan client's fault");
	struct macnv_cuda_free_req fq2 = {.devptr = mr2.devptr};
	if (call(cfd, MACNV_OP_CUDA_FREE, &fq2, sizeof(fq2), NULL, 0) != 0)
		FAIL("second CUDA_FREE after a Vulkan client's fault");
	close(cfd);
	const uint64_t cuda_end = vram_back_to(fd, cuda_before);
	if (cuda_end < cuda_before)
		FAIL("CUDA video memory not all returned after the fault gate (%llu before, %llu "
		     "after)",
		     (unsigned long long)cuda_before, (unsigned long long)cuda_end);
	printf("[PASS] 10. a child's GR write through a VA it had unmapped failed only its own "
	       "wait "
	       "(EIO); after it left, a 16 MiB VRAM BO read back zero, GR and copy work ran, and a "
	       "CUDA client allocated, filled, copied, launched/synced a kernel and freed; Vulkan "
	       "VRAM back to %llu MiB, CUDA VRAM steady at %llu MiB\n",
	       (unsigned long long)(vk_end >> 20), (unsigned long long)(cuda_end >> 20));
}

int main(int argc, char **argv)
{
	g_argv0 = argc > 0 ? argv[0] : NULL;
	g_sock = getenv("MACNV_SOCKET");
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--socket") == 0 && i + 1 < argc)
			g_sock = argv[++i];
	}
	if (!g_sock || !g_sock[0])
		g_sock = MACNV_DEFAULT_SOCK_PATH;
	signal(SIGPIPE, SIG_IGN);
	const int fd = connect_daemon();

	/* 1. Device info and timestamp */
	const struct macnv_vk_info_resp info = vk_info(fd);
	if (info.pci_vendor_id != 0x10de || !info.class_3d || !info.class_compute ||
	    !info.class_copy || !info.class_2d || !info.class_i2m || !info.class_gpfifo)
		FAIL("VK_INFO vendor %#x classes 3d %#x compute %#x copy %#x 2d %#x i2m %#x",
		     info.pci_vendor_id, info.class_3d, info.class_compute, info.class_copy,
		     info.class_2d, info.class_i2m);
	if (info.tpc_count <= info.gpc_count ||
	    (info.pci_device_id == 0x2204 && info.tpc_count != 41))
		FAIL("VK_INFO tpc_count %u (gpc_count %u, device %#x)", info.tpc_count,
		     info.gpc_count, info.pci_device_id);
	if (info.sem_slots != 2048u || !info.vram_total_bytes || !info.vram_free_bytes ||
	    info.va_start >= info.va_end || info.sem_va < info.va_end)
		FAIL("VK_INFO sem_slots %u vram %llu/%llu va [%#llx, %#llx) sem_va %#llx",
		     info.sem_slots, (unsigned long long)info.vram_free_bytes,
		     (unsigned long long)info.vram_total_bytes, (unsigned long long)info.va_start,
		     (unsigned long long)info.va_end, (unsigned long long)info.sem_va);
	struct macnv_vk_timestamp_resp t0, t1;
	if (call(fd, MACNV_OP_VK_TIMESTAMP, NULL, 0, &t0, sizeof(t0)) != 0)
		FAIL("VK_TIMESTAMP");
	sleep_ms(2);
	if (call(fd, MACNV_OP_VK_TIMESTAMP, NULL, 0, &t1, sizeof(t1)) != 0 ||
	    t1.ptimer_ns <= t0.ptimer_ns)
		FAIL("VK_TIMESTAMP not monotonic (%llu then %llu)",
		     (unsigned long long)t0.ptimer_ns, (unsigned long long)t1.ptimer_ns);
	printf("[PASS] 1. VK_INFO %s \"%s\" %04x:%04x gpc=%u tpc=%u sm=%#x 3d=%#x compute=%#x "
	       "copy=%#x 2d=%#x i2m=%#x vram=%llu MiB sem_slots=%u; timestamp monotonic\n",
	       info.chip_name, info.device_name, info.pci_vendor_id, info.pci_device_id,
	       info.gpc_count, info.tpc_count, info.sm_version, info.class_3d, info.class_compute,
	       info.class_copy, info.class_2d, info.class_i2m,
	       (unsigned long long)(info.vram_total_bytes >> 20), info.sem_slots);

	/* 2. VM and its semaphore page */
	struct macnv_vk_dev_create_req dq = {0};
	struct macnv_vk_dev_create_resp dev;
	int sem_fd = -1;
	if (call_slab(fd, MACNV_OP_VK_DEV_CREATE, &dq, sizeof(dq), &dev, sizeof(dev), &sem_fd) != 0)
		FAIL("VK_DEV_CREATE");
	if (sem_fd < 0 || dev.sem_slot_count != 2048u || dev.sem_size != MACNV_VK_SEM_PAGE_BYTES ||
	    dev.sem_va != info.sem_va)
		FAIL("VK_DEV_CREATE fd %d slots %u size %llu", sem_fd, dev.sem_slot_count,
		     (unsigned long long)dev.sem_size);
	const uint8_t *sem_map =
		mmap(NULL, g_slab_size[dev.sem_slab_id], PROT_READ, MAP_SHARED, sem_fd, 0);
	if (sem_map == MAP_FAILED)
		FAIL("PROT_READ mmap of the semaphore slab");
	const volatile uint64_t *sem = (const volatile uint64_t *)(sem_map + dev.sem_slab_offset);
	const uint32_t vm = dev.vm_id;
	printf("[PASS] 2. VK_DEV_CREATE vm=%u: semaphore page (slab %u +%#llx) mapped PROT_READ\n",
	       vm, dev.sem_slab_id, (unsigned long long)dev.sem_slab_offset);

	/* 3. BOs and binds */
	struct macnv_vk_bo_alloc_resp pb = bo_alloc(fd, vm, MACNV_VK_BO_GART, BUF_BYTES, 0);
	struct macnv_vk_bo_alloc_resp rb = bo_alloc(fd, vm, MACNV_VK_BO_GART, BUF_BYTES, 0);
	struct macnv_vk_bo_alloc_resp vram =
		bo_alloc(fd, vm, MACNV_VK_BO_VRAM, BUF_BYTES, 1u << 16);
	struct macnv_vk_bo_alloc_resp vram2 =
		bo_alloc(fd, vm, MACNV_VK_BO_VRAM, BUF_BYTES, 1u << 16);
	if (vram.slab_id != MACNV_VK_NO_SLAB || vram.actual_size != BUF_BYTES)
		FAIL("VRAM BO slab %u size %llu", vram.slab_id,
		     (unsigned long long)vram.actual_size);
	uint32_t *pbw = (uint32_t *)bo_cpu(&pb);
	uint8_t *rbp = bo_cpu(&rb);
	memset(pbw, 0, BUF_BYTES);
	memset(rbp, 0xa5, BUF_BYTES);
	dmb_oshst();
	struct macnv_vk_bind_op ops[4] = {
		map_op(pb.bo_id, PB_VA, BUF_BYTES, MACNV_VK_PTE_KIND_PITCH),
		map_op(rb.bo_id, RB_VA, BUF_BYTES, MACNV_VK_PTE_KIND_PITCH),
		map_op(vram.bo_id, VRAM_VA, BUF_BYTES, MACNV_VK_PTE_KIND_GENERIC),
		plain_op(MACNV_VK_BIND_MAP_SPARSE, SPARSE_VA, BUF_BYTES),
	};
	if (vm_bind(fd, vm, ops, 4, NULL, 0, NULL, 0) != 0)
		FAIL("VK_VM_BIND pitch GART + kind 6 VRAM + sparse");
	if (id_op(fd, MACNV_OP_VK_BO_FREE, vram.bo_id) != -MACNV_LX_EBUSY)
		FAIL("VK_BO_FREE of a mapped BO was not refused");
	printf("[PASS] 3. GART (slab %u) + VRAM BOs; VK_VM_BIND pitch GART, kind-6 VRAM, sparse; "
	       "mapped BO free refused (EBUSY)\n",
	       pb.slab_id);

	/* 4. Channels, exec, semaphores */
	struct macnv_vk_chan_create_req gq = {.vm_id = vm, .engine_mask = MACNV_VK_ENGINE_ALL};
	struct macnv_vk_chan_create_req cq = {.vm_id = vm, .engine_mask = MACNV_VK_ENGINE_COPY};
	struct macnv_vk_id_resp gr, ce;
	if (call(fd, MACNV_OP_VK_CHAN_CREATE, &gq, sizeof(gq), &gr, sizeof(gr)) != 0 ||
	    call(fd, MACNV_OP_VK_CHAN_CREATE, &cq, sizeof(cq), &ce, sizeof(ce)) != 0)
		FAIL("VK_CHAN_CREATE GR / COPY");
	const struct macnv_vk_sync_create_resp sa = sync_new(fd, vm, 0), sb = sync_new(fd, vm, 0),
					       sc = sync_new(fd, vm, 0), sd = sync_new(fd, vm, 0);
	const uint64_t sd_va = info.sem_va + sd.sem_offset;

	tinynv_cmdbuf_t cb = {.words = pbw, .n = 0, .cap = 2048u};
	if (tinynv_cmd_set_object(&cb, 0, info.class_3d) ||
	    tinynv_cmd_set_object(&cb, 1, info.class_compute) ||
	    tinynv_cmd_set_object(&cb, 2, info.class_i2m) ||
	    tinynv_cmd_set_object(&cb, 3, info.class_2d) ||
	    tinynv_cmd_set_object(&cb, 4, info.class_copy))
		FAIL("build SET_OBJECT pushbuffer");
	dmb_oshst();
	struct macnv_vk_push push = {
		.va = PB_VA, .size_bytes = cb.n * 4u, .flags = MACNV_VK_PUSH_NO_PREFETCH};
	struct macnv_vk_sync_op wa = {.sync_id = sa.sync_id, .value = 1};
	struct macnv_vk_sync_op sigb = {.sync_id = sb.sync_id, .value = 42};
	if (vk_exec(fd, gr.id, &push, 1, &wa, 1, &sigb, 1) != 0)
		FAIL("VK_EXEC SET_OBJECT x5 gated on sync A");
	sleep_ms(5);
	if (sem[sb.sem_slot] != 0)
		FAIL("sync B released before sync A (%llu)", (unsigned long long)sem[sb.sem_slot]);
	if (sync_signal(fd, sa.sync_id, 1) != 0)
		FAIL("VK_SYNC_SIGNAL A");
	if (sync_wait(fd, sb.sync_id, 42, 2000000000ull) != 0)
		FAIL("VK_SYNC_WAIT B >= 42");
	if (sem[sb.sem_slot] != 42)
		FAIL("mapped page shows sync B = %llu", (unsigned long long)sem[sb.sem_slot]);

	uint8_t pattern[PATTERN_BYTES];
	for (uint32_t i = 0; i < PATTERN_BYTES; i++)
		pattern[i] = (uint8_t)((i * 131u + 7u) ^ (i >> 8));
	const uint32_t gr_off = 16384u, ce_off = 32768u, ce2_off = 40960u, ce3_off = 49152u;
	tinynv_cmdbuf_t g = {.words = pbw + gr_off / 4u, .n = 0, .cap = 4096u};
	tinynv_cmdbuf_t c = {.words = pbw + ce_off / 4u, .n = 0, .cap = 1024u};
	if (tinynv_cmd_inline_upload(&g, VRAM_VA, pattern, PATTERN_BYTES) ||
	    tinynv_cmd_set_object(&c, 4, info.class_copy) ||
	    tinynv_cmd_copy(&c, RB_VA, VRAM_VA, PATTERN_BYTES) ||
	    tinynv_cmd_copy_release(&c, sd_va, 1))
		FAIL("build upload / readback pushbuffers");
	dmb_oshst();
	struct macnv_vk_push gp = {.va = PB_VA + gr_off, .size_bytes = g.n * 4u};
	struct macnv_vk_push cp = {.va = PB_VA + ce_off, .size_bytes = c.n * 4u};
	struct macnv_vk_sync_op wc = {.sync_id = sc.sync_id, .value = 1};
	struct macnv_vk_sync_op sigc = {.sync_id = sc.sync_id, .value = 1};
	if (vk_exec(fd, ce.id, &cp, 1, &wc, 1, NULL, 0) != 0)
		FAIL("VK_EXEC gated copy");
	sleep_ms(5);
	if (sem[sd.sem_slot] != 0)
		FAIL("gated copy ran before its semaphore");
	if (vk_exec(fd, gr.id, &gp, 1, NULL, 0, &sigc, 1) != 0)
		FAIL("VK_EXEC compute inline upload");
	if (sync_wait(fd, sd.sync_id, 1, 2000000000ull) != 0)
		FAIL("VK_SYNC_WAIT on the copy's release (D = %llu)",
		     (unsigned long long)sem[sd.sem_slot]);
	dmb_oshld();
	if (memcmp(rbp, pattern, PATTERN_BYTES) != 0)
		FAIL("readback through the GART BO does not match the uploaded pattern");
	memset(rbp, 0xa5, BUF_BYTES);
	dmb_oshst();
	tinynv_cmdbuf_t c2 = {.words = pbw + ce2_off / 4u, .n = 0, .cap = 1024u};
	if (tinynv_cmd_copy(&c2, RB_VA, SPARSE_VA, BUF_BYTES) ||
	    tinynv_cmd_copy_release(&c2, sd_va, 2))
		FAIL("build sparse readback");
	dmb_oshst();
	struct macnv_vk_push cp2 = {.va = PB_VA + ce2_off, .size_bytes = c2.n * 4u};
	if (vk_exec(fd, ce.id, &cp2, 1, NULL, 0, NULL, 0) != 0 ||
	    sync_wait(fd, sd.sync_id, 2, 2000000000ull) != 0)
		FAIL("sparse readback");
	dmb_oshld();
	for (uint32_t i = 0; i < BUF_BYTES; i++) {
		if (rbp[i] != 0)
			FAIL("sparse byte %u reads %#x", i, rbp[i]);
	}
	printf("[PASS] 4. GR (all engines) + COPY channels; VK_EXEC gated on a CPU signal released "
	       "B=42, seen in the mapped page and by VK_SYNC_WAIT; compute inline upload of %u "
	       "bytes "
	       "into kind-6 VRAM copied back exactly (copy gated on GR); sparse reads zero\n",
	       PATTERN_BYTES);

	/* 5. A bind queued on a GPU release */
	const struct macnv_vk_sync_create_resp se = sync_new(fd, vm, 0), sf = sync_new(fd, vm, 0);
	struct macnv_vk_bind_op m2 = map_op(vram2.bo_id, VRAM2_VA, BUF_BYTES, 6);
	struct macnv_vk_sync_op we = {.sync_id = se.sync_id, .value = 1};
	struct macnv_vk_sync_op sigf = {.sync_id = sf.sync_id, .value = 1};
	if (vm_bind(fd, vm, &m2, 1, &we, 1, &sigf, 1) != 0)
		FAIL("queued VK_VM_BIND");
	sleep_ms(5);
	if (sem[sf.sem_slot] != 0)
		FAIL("queued bind ran before its wait");
	if (id_op(fd, MACNV_OP_VK_BO_FREE, vram2.bo_id) != -MACNV_LX_EBUSY)
		FAIL("BO named by a queued bind was freed");
	struct macnv_vk_sync_op sige = {.sync_id = se.sync_id, .value = 1};
	if (vk_exec(fd, ce.id, NULL, 0, NULL, 0, &sige, 1) != 0)
		FAIL("VK_EXEC releasing E");
	if (sync_wait(fd, sf.sync_id, 1, 2000000000ull) != 0)
		FAIL("queued bind never signalled F");
	memset(rbp, 0xa5, BUF_BYTES);
	dmb_oshst();
	tinynv_cmdbuf_t c3 = {.words = pbw + ce3_off / 4u, .n = 0, .cap = 1024u};
	if (tinynv_cmd_copy(&c3, RB_VA, VRAM2_VA, BUF_BYTES) ||
	    tinynv_cmd_copy_release(&c3, sd_va, 3))
		FAIL("build readback through the new mapping");
	dmb_oshst();
	struct macnv_vk_push cp3 = {.va = PB_VA + ce3_off, .size_bytes = c3.n * 4u};
	if (vk_exec(fd, ce.id, &cp3, 1, NULL, 0, NULL, 0) != 0 ||
	    sync_wait(fd, sd.sync_id, 3, 2000000000ull) != 0)
		FAIL("readback through the queued bind's mapping");
	dmb_oshld();
	for (uint32_t i = 0; i < BUF_BYTES; i++) {
		if (rbp[i] != 0)
			FAIL("new VRAM BO byte %u reads %#x through the queued mapping", i, rbp[i]);
	}
	printf("[PASS] 5. VK_VM_BIND queued on a GPU release ran on its own, signalled F, and its "
	       "mapping reads the new (zeroed) BO\n");

	/* 6. A CUDA client is served while this one waits */
	const struct macnv_vk_sync_create_resp sg = sync_new(fd, vm, 0);
	uint32_t wlen = 0;
	uint8_t *wbuf = pack_wait(sg.sync_id, 1, MACNV_VK_TIMEOUT_INFINITE, &wlen);
	const uint32_t wid = ++g_req;
	send_raw(fd, MACNV_OP_VK_SYNC_WAIT, wid, wbuf, wlen);
	free(wbuf);
	const int cfd = connect_daemon();
	struct macnv_cuda_malloc_req mq = {.nbytes = 1u << 20};
	struct macnv_cuda_malloc_resp mr;
	if (call(cfd, MACNV_OP_CUDA_MALLOC, &mq, sizeof(mq), &mr, sizeof(mr)) != 0)
		FAIL("CUDA_MALLOC while a Vulkan client waits");
	enum { N = 4096 };
	struct {
		struct macnv_cuda_memcpy_htod_req h;
		uint32_t data[N];
	} up;
	up.h = (struct macnv_cuda_memcpy_htod_req){.dst_devptr = mr.devptr,
	                                           .nbytes = sizeof(up.data)};
	for (uint32_t i = 0; i < N; i++)
		up.data[i] = 0xc0de0000u ^ i;
	struct macnv_cuda_memcpy_dtoh_req dq2 = {.src_devptr = mr.devptr,
	                                         .nbytes = sizeof(up.data)};
	static uint32_t down[N];
	struct macnv_cuda_free_req fq = {.devptr = mr.devptr};
	if (call(cfd, MACNV_OP_CUDA_MEMCPY_HTOD, &up, sizeof(up), NULL, 0) != 0 ||
	    call(cfd, MACNV_OP_CUDA_MEMCPY_DTOH, &dq2, sizeof(dq2), down, sizeof(down)) != 0 ||
	    memcmp(down, up.data, sizeof(down)) != 0 ||
	    call(cfd, MACNV_OP_CUDA_FREE, &fq, sizeof(fq), NULL, 0) != 0)
		FAIL("CUDA round trip while a Vulkan client waits");
	close(cfd);
	struct macnv_vk_sync_signal_req ss = {.sync_id = sg.sync_id, .value = 1};
	const uint32_t sid = ++g_req;
	send_raw(fd, MACNV_OP_VK_SYNC_SIGNAL, sid, &ss, sizeof(ss));
	if (recv_raw(fd, MACNV_OP_VK_SYNC_SIGNAL, sid) != 0 ||
	    recv_raw(fd, MACNV_OP_VK_SYNC_WAIT, wid) != 0)
		FAIL("the waiting client's signal and wait replies");
	printf("[PASS] 6. CUDA client on another connection: malloc + %zu-byte HtoD/DtoH exact + "
	       "free while this client sat in VK_SYNC_WAIT\n",
	       sizeof(down));

	/* 7. Abrupt exit of a client holding everything */
	const uint64_t before = vk_info(fd).vram_free_bytes;
	const uint64_t child_vram = 64ull << 20;
	int pfd[2];
	if (pipe(pfd) != 0)
		FAIL("pipe");
	const pid_t pid = fork();
	if (pid < 0)
		FAIL("fork");
	if (pid == 0) {
		close(pfd[0]);
		crash_child(pfd[1], child_vram);
	}
	close(pfd[1]);
	uint64_t during = 0;
	int wst = 0;
	const ssize_t got = read(pfd[0], &during, sizeof(during));
	close(pfd[0]);
	if (waitpid(pid, &wst, 0) != pid || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0 ||
	    got != (ssize_t)sizeof(during))
		FAIL("crash child (status %#x)", wst);
	if (during > before - child_vram)
		FAIL("the child's %llu MiB never showed in free video memory (%llu -> %llu)",
		     (unsigned long long)(child_vram >> 20), (unsigned long long)before,
		     (unsigned long long)during);
	uint64_t after = 0;
	for (int i = 0; i < 100; i++) {
		after = vk_info(fd).vram_free_bytes;
		if (after >= before)
			break;
		sleep_ms(50);
	}
	if (after < before)
		FAIL("video memory not reclaimed after the child's exit (%llu before, %llu after)",
		     (unsigned long long)before, (unsigned long long)after);
	printf("[PASS] 7. abrupt client exit with a VM, %llu MiB VRAM, GART, a GR channel and a "
	       "pending wait: free video memory %llu -> %llu -> %llu MiB\n",
	       (unsigned long long)(child_vram >> 20), (unsigned long long)(before >> 20),
	       (unsigned long long)(during >> 20), (unsigned long long)(after >> 20));

	/* 8. Work that cannot finish now never holds the daemon */
	const int fd2 = connect_daemon();
	int32_t pst = -1;
	struct macnv_vk_id_resp hc;
	if (call(fd, MACNV_OP_VK_CHAN_CREATE, &cq, sizeof(cq), &hc, sizeof(hc)) != 0)
		FAIL("VK_CHAN_CREATE for the deferred work");
	const struct macnv_vk_sync_create_resp tl = sync_new(fd, vm, 0), th = sync_new(fd, vm, 0),
					       tn = sync_new(fd, vm, 0);
	struct macnv_vk_sync_op wtl = {.sync_id = tl.sync_id, .value = 1};
	struct macnv_vk_exec_req xh = {.chan_id = hc.id, .nwaits = 1};
	uint8_t *xbuf = NULL;
	uint32_t xlen = 0;
	if (macnv_wire_vk_pack_exec(&xh, NULL, &wtl, NULL, &xbuf, &xlen) != 0)
		FAIL("pack VK_EXEC");
	enum { FLOOD = 700 }; /* two ring entries each: more than a 1024-entry ring holds */
	for (uint32_t i = 0; i < FLOOD; i++) {
		struct macnv_msg_hdr h = {.magic = MACNV_WIRE_MAGIC,
		                          .version = MACNV_WIRE_VERSION,
		                          .op = MACNV_OP_VK_EXEC,
		                          .flags = MACNV_FLAG_NOREPLY,
		                          .req_id = ++g_req,
		                          .payload_len = xlen};
		if (macnv_wire_send(fd, &h, xbuf, NULL, 0) != 0)
			FAIL("send of NOREPLY VK_EXEC %u", i);
	}
	free(xbuf);
	struct macnv_vk_sync_op sth = {.sync_id = th.sync_id, .value = 1};
	struct macnv_vk_exec_req lh = {.chan_id = hc.id, .nwaits = 1, .nsignals = 1};
	if (macnv_wire_vk_pack_exec(&lh, NULL, &wtl, &sth, &xbuf, &xlen) != 0)
		FAIL("pack VK_EXEC");
	const uint32_t last = ++g_req;
	send_raw(fd, MACNV_OP_VK_EXEC, last, xbuf, xlen);
	free(xbuf);
	/* the exec is queued behind a full ring, not waited for: no reply, and the loop is free */
	struct pollfd pp = {.fd = fd, .events = POLLIN};
	if (poll(&pp, 1, 100) != 0)
		FAIL("the exec behind a full ring was answered before the ring drained");
	double t8 = now_s();
	if (macnv_wire_call(fd2, MACNV_OP_PING, 0, 1, NULL, 0, NULL, NULL, &pst) != 0 || pst != 0 ||
	    now_s() - t8 > 0.2)
		FAIL("another connection waited behind the queued execs");
	/* the client's own signal releases the GPU, and that lets the queue in */
	struct macnv_vk_sync_signal_req sq8 = {.sync_id = tl.sync_id, .value = 1};
	const uint32_t sig_id = ++g_req;
	t8 = now_s();
	send_raw(fd, MACNV_OP_VK_SYNC_SIGNAL, sig_id, &sq8, sizeof(sq8));
	if (recv_raw(fd, MACNV_OP_VK_SYNC_SIGNAL, sig_id) != 0)
		FAIL("VK_SYNC_SIGNAL of the host timeline");
	if (recv_raw(fd, MACNV_OP_VK_EXEC, last) != 0)
		FAIL("the queued exec failed");
	const double drained = now_s() - t8;
	if (sync_wait(fd, th.sync_id, 1, 2000000000ull) != 0 || sem[th.sem_slot] != 1)
		FAIL("the last queued exec's signal never landed");
	if (sync_query_status(fd, tn.sync_id) != 0)
		FAIL("a NOREPLY exec of the flood failed");
	/* a channel whose work waits on a semaphore nobody signals */
	struct macnv_vk_sync_op wtn = {.sync_id = tn.sync_id, .value = 1};
	if (vk_exec(fd, hc.id, NULL, 0, &wtn, 1, NULL, 0) != 0)
		FAIL("VK_EXEC stuck on an unsignalled semaphore");
	struct macnv_vk_id_req dq8 = {.id = hc.id};
	const uint32_t destroy_id = ++g_req;
	t8 = now_s();
	send_raw(fd, MACNV_OP_VK_CHAN_DESTROY, destroy_id, &dq8, sizeof(dq8));
	if (macnv_wire_call(fd2, MACNV_OP_PING, 0, 2, NULL, 0, NULL, NULL, &pst) != 0 || pst != 0 ||
	    now_s() - t8 > 0.2)
		FAIL("another connection waited behind a channel being destroyed");
	if (recv_raw(fd, MACNV_OP_VK_CHAN_DESTROY, destroy_id) != 0)
		FAIL("VK_CHAN_DESTROY of the stuck channel");
	const double closed = now_s() - t8;
	if (closed < 1.5 || closed > 5.0)
		FAIL("the stuck channel closed after %.2f s, not after its drain time", closed);
	close(fd2);
	printf("[PASS] 8. %u execs behind a full ring queued, not waited for (another connection "
	       "served meanwhile), drained %.0f ms after the client's own signal; a channel stuck "
	       "on "
	       "an unsignalled semaphore closed after %.2f s while another connection was served\n",
	       (unsigned)FLOOD + 1u, drained * 1e3, closed);

	/* 9. Orderly teardown */
	if (id_op(fd, MACNV_OP_VK_DEV_DESTROY, vm) != -MACNV_LX_EBUSY)
		FAIL("VK_DEV_DESTROY of a VM with objects was not refused");
	if (id_op(fd, MACNV_OP_VK_CHAN_DESTROY, gr.id) != 0 ||
	    id_op(fd, MACNV_OP_VK_CHAN_DESTROY, ce.id) != 0)
		FAIL("VK_CHAN_DESTROY");
	const uint32_t syncs[] = {sa.sync_id, sb.sync_id, sc.sync_id, sd.sync_id, se.sync_id,
	                          sf.sync_id, sg.sync_id, tl.sync_id, th.sync_id, tn.sync_id};
	for (size_t i = 0; i < sizeof(syncs) / sizeof(syncs[0]); i++) {
		if (id_op(fd, MACNV_OP_VK_SYNC_DESTROY, syncs[i]) != 0)
			FAIL("VK_SYNC_DESTROY %u", syncs[i]);
	}
	struct macnv_vk_bind_op un[5] = {
		plain_op(MACNV_VK_BIND_UNMAP, PB_VA, BUF_BYTES),
		plain_op(MACNV_VK_BIND_UNMAP, RB_VA, BUF_BYTES),
		plain_op(MACNV_VK_BIND_UNMAP, VRAM_VA, BUF_BYTES),
		plain_op(MACNV_VK_BIND_UNMAP, SPARSE_VA, BUF_BYTES),
		plain_op(MACNV_VK_BIND_UNMAP, VRAM2_VA, BUF_BYTES),
	};
	if (vm_bind(fd, vm, un, 5, NULL, 0, NULL, 0) != 0)
		FAIL("VK_VM_BIND unmap");
	const uint32_t bos[] = {pb.bo_id, rb.bo_id, vram.bo_id, vram2.bo_id};
	for (size_t i = 0; i < sizeof(bos) / sizeof(bos[0]); i++) {
		if (id_op(fd, MACNV_OP_VK_BO_FREE, bos[i]) != 0)
			FAIL("VK_BO_FREE %u", bos[i]);
	}
	if (id_op(fd, MACNV_OP_VK_DEV_DESTROY, vm) != 0)
		FAIL("VK_DEV_DESTROY");
	const uint64_t end = vk_info(fd).vram_free_bytes;
	if (end < info.vram_free_bytes)
		FAIL("video memory not all returned (%llu at start, %llu at the end)",
		     (unsigned long long)info.vram_free_bytes, (unsigned long long)end);
	printf("[PASS] 9. orderly teardown (VM destroy refused while it held objects): free video "
	       "memory back to %llu MiB\n",
	       (unsigned long long)(end >> 20));

	/* 10. A client's MMU fault is its own */
	gate_fault_isolation(fd, &info);

	munmap((void *)sem_map, g_slab_size[dev.sem_slab_id]);
	close(sem_fd);
	for (uint32_t i = 0; i < MACNV_MAX_WIRE_SLABS; i++) {
		if (g_slab[i])
			munmap(g_slab[i], g_slab_size[i]);
	}
	close(fd);
	printf("test_macnvd_vk_live: ALL 10 CHECKS PASSED\n");
	return 0;
}
