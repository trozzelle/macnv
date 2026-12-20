/*
 * Offline integration test for macnvd_server + macnvd_cuda + macnv-stat + libcuda:
 *   1. Lockfile exclusivity + symlink rejection (O_NOFOLLOW)
 *   2. 0600 socket permissions + telemetry query
 *   3. macnv-stat --sm-arch / --json / offline exit code 1
 *   4. Client abrupt disconnect cleanup without leaking VRAM
 *   5. Vulkan: a client waiting in VK_SYNC_WAIT never holds up another client, deferred and
 *      timed-out waits answered by the loop, the semaphore page readable through its fd, and a
 *      waiting client's abrupt disconnect releasing everything it held
 *   6. Vulkan work that cannot finish now never holds up the loop: an exec waiting for ring room
 *      behind work on a host-signalled timeline, a channel destroyed with work stuck in flight,
 *      and a client disconnecting with 64 stuck channels, which drain side by side
 */
#define MVK_NO_CUDA_MOCK
#include "macnvd_vk_mock.h"

#include "macnvd_cuda.h"
#include "macnvd_server.h"
#include "macnv/wire.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

struct mock_gpu {
	uint64_t next_va;
	int live_allocs;
	int live_streams;
	int diag_dumps;
	pthread_mutex_t sync_mu;
	pthread_cond_t sync_cv;
	bool sync_block;
	bool sync_entered;
	uint64_t free_vram;
	uint64_t total_vram;
};

static int m_init(void *ctx, const struct macnvd_cuda_config *cfg,
                  struct macnv_cuda_info_resp *info_out, char *chip_out, size_t chip_sz)
{
	(void)cfg;
	struct mock_gpu *g = (struct mock_gpu *)ctx;
	g->next_va = 0x100000000ull;
	g->total_vram = 24ull << 30;
	g->free_vram = g->total_vram;
	info_out->vendor_id = 0x10deu;
	info_out->device_id = 0x2204u;
	info_out->revision_id = 0xa1u;
	snprintf(chip_out, chip_sz, "GA102");
	return 0;
}

static int m_get_props(void *ctx, struct macnv_cuda_info_resp *out)
{
	struct mock_gpu *g = (struct mock_gpu *)ctx;
	out->cc_major = 8;
	out->cc_minor = 6;
	out->sm_count = 82;
	out->warp_size = 32;
	out->max_threads_per_block = 1024;
	out->max_shared_per_block = 49152;
	out->max_shared_per_sm = 102400;
	out->total_mem = g->total_vram;
	snprintf(out->name, sizeof(out->name), "NVIDIA GeForce RTX 3090 (Mock)");
	return 0;
}

static int m_mem_info(void *ctx, uint64_t *f, uint64_t *t)
{
	struct mock_gpu *g = (struct mock_gpu *)ctx;
	*f = g->free_vram;
	*t = g->total_vram;
	return 0;
}

static int m_malloc(void *ctx, size_t nbytes, uint64_t *out)
{
	struct mock_gpu *g = (struct mock_gpu *)ctx;
	*out = g->next_va;
	g->next_va += ((nbytes + 4095u) & ~(size_t)4095u);
	g->live_allocs++;
	if (g->free_vram >= nbytes)
		g->free_vram -= nbytes;
	return 0;
}

static int m_free(void *ctx, uint64_t va)
{
	(void)va;
	struct mock_gpu *g = (struct mock_gpu *)ctx;
	g->live_allocs--;
	return 0;
}

static int m_htod(void *ctx, void *s, uint64_t d, const void *src, size_t n)
{
	(void)ctx;
	(void)s;
	(void)d;
	(void)src;
	(void)n;
	return 0;
}

static int m_dtoh(void *ctx, void *s, void *dst, uint64_t src, size_t n)
{
	(void)ctx;
	(void)s;
	(void)src;
	memset(dst, 0x42, n);
	return 0;
}

static int m_dtod(void *ctx, void *s, uint64_t d, uint64_t src, size_t n)
{
	(void)ctx;
	(void)s;
	(void)d;
	(void)src;
	(void)n;
	return 0;
}

static int m_memset(void *ctx, void *s, uint64_t d, uint32_t v, size_t n)
{
	(void)ctx;
	(void)s;
	(void)d;
	(void)v;
	(void)n;
	return 0;
}

static int m_mod_load(void *ctx, const void *img, size_t len, void **out)
{
	(void)ctx;
	(void)img;
	(void)len;
	*out = malloc(1);
	return *out ? 0 : -MACNV_LX_ENOMEM;
}

static int m_mod_unload(void *ctx, void *m)
{
	(void)ctx;
	free(m);
	return 0;
}

static int m_get_kernel(void *ctx, void *m, const char *name, void **kout,
                        struct macnv_cuda_get_kernel_resp *info)
{
	(void)ctx;
	(void)m;
	(void)name;
	*kout = malloc(1);
	memset(info, 0, sizeof(*info));
	info->max_threads = 1024;
	return *kout ? 0 : -MACNV_LX_ENOMEM;
}

static void m_kernel_release(void *ctx, void *k)
{
	(void)ctx;
	free(k);
}

static int m_launch(void *ctx, void *s, void *k, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
                    uint32_t by, uint32_t bz, uint32_t sm, const void *p, size_t plen)
{
	(void)ctx;
	(void)s;
	(void)k;
	(void)gx;
	(void)gy;
	(void)gz;
	(void)bx;
	(void)by;
	(void)bz;
	(void)sm;
	(void)p;
	(void)plen;
	return 0;
}

static int m_stream_create(void *ctx, uint32_t fl, void **out)
{
	(void)fl;
	struct mock_gpu *g = (struct mock_gpu *)ctx;
	*out = malloc(1);
	g->live_streams++;
	return *out ? 0 : -MACNV_LX_ENOMEM;
}

static int m_stream_destroy(void *ctx, void *s)
{
	struct mock_gpu *g = (struct mock_gpu *)ctx;
	g->live_streams--;
	free(s);
	return 0;
}

static int m_stream_sync(void *ctx, void *s)
{
	struct mock_gpu *g = (struct mock_gpu *)ctx;
	(void)s;
	pthread_mutex_lock(&g->sync_mu);
	if (g->sync_block) {
		g->sync_entered = true;
		pthread_cond_broadcast(&g->sync_cv);
		while (g->sync_block)
			pthread_cond_wait(&g->sync_cv, &g->sync_mu);
	}
	pthread_mutex_unlock(&g->sync_mu);
	return 0;
}

static int m_event_create(void *ctx, uint32_t fl, void **out)
{
	(void)ctx;
	(void)fl;
	*out = malloc(1);
	return *out ? 0 : -MACNV_LX_ENOMEM;
}

static int m_event_destroy(void *ctx, void *e)
{
	(void)ctx;
	free(e);
	return 0;
}

static int m_event_record(void *ctx, void *e, void *s)
{
	(void)ctx;
	(void)e;
	(void)s;
	return 0;
}

static int m_event_sync(void *ctx, void *e)
{
	(void)ctx;
	(void)e;
	return 0;
}

static void m_dump_diagnostics(void *ctx)
{
	struct mock_gpu *g = (struct mock_gpu *)ctx;
	__atomic_fetch_add(&g->diag_dumps, 1, __ATOMIC_RELEASE);
}

static int m_sensors(void *ctx, struct macnv_driver_sensors *s)
{
	(void)ctx;
	memset(s, 0, sizeof(*s));
	s->gpu_temp_ok = true;
	s->gpu_temp_c = 41.5;
	s->power_ok = true;
	s->gpu_power_mw = 125000;
	s->limit_ok = true;
	s->power_limit_mw = 350000;
	s->clock_ok = true;
	s->graphics_mhz = 1695;
	s->memory_mhz = 9751;
	s->sm_mhz = 1695;
	return 0;
}

static bool fd_readable(int fd)
{
	struct pollfd p = {.fd = fd, .events = POLLIN};

	return poll(&p, 1, 0) == 1 && (p.revents & POLLIN);
}

static void send_req(int fd, uint16_t op, uint32_t req_id, const void *p, uint32_t len)
{
	struct macnv_msg_hdr h = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = op,
		.req_id = req_id,
		.payload_len = len,
	};
	assert(macnv_wire_send(fd, &h, p, NULL, 0) == 0);
}

static int32_t recv_reply(int fd, uint16_t op, uint32_t req_id)
{
	struct macnv_msg_hdr h;
	uint8_t *p = NULL;

	assert(macnv_wire_recv(fd, &h, &p, NULL, NULL, 0) == 0);
	free(p);
	assert(h.op == op && h.req_id == req_id);
	return h.status;
}

static void send_wait(int fd, uint32_t req_id, uint32_t sync, uint64_t value, uint64_t timeout)
{
	struct macnv_vk_sync_op e = {.sync_id = sync, .value = value};
	struct macnv_vk_sync_wait_req w = {.count = 1, .timeout_ns = timeout};
	uint8_t *buf = NULL;
	uint32_t len = 0;

	assert(macnv_wire_vk_pack_sync_wait(&w, &e, &buf, &len) == 0);
	send_req(fd, MACNV_OP_VK_SYNC_WAIT, req_id, buf, len);
	free(buf);
}

/* A Vulkan request whose reply carries an object id first (VK_SYNC_CREATE, VK_CHAN_CREATE). */
static uint32_t call_id(int fd, uint16_t op, uint32_t req_id, const void *p, uint32_t len)
{
	uint8_t *resp = NULL;
	uint32_t rlen = 0, id = 0;
	int32_t st = -1;

	assert(macnv_wire_call(fd, op, 0, req_id, p, len, &resp, &rlen, &st) == 0);
	assert(st == 0 && rlen >= sizeof(id));
	memcpy(&id, resp, sizeof(id));
	free(resp);
	return id;
}

/* A VK_EXEC of one pushbuffer that waits for sync to reach value. */
static void send_exec(int fd, uint32_t req_id, uint32_t chan, uint32_t sync, uint64_t value)
{
	struct macnv_vk_exec_req h = {.chan_id = chan, .npushes = 1, .nwaits = 1};
	struct macnv_vk_push push = {.va = 8ull << 20, .size_bytes = 16};
	struct macnv_vk_sync_op w = {.sync_id = sync, .value = value};
	uint8_t *buf = NULL;
	uint32_t len = 0;

	assert(macnv_wire_vk_pack_exec(&h, &push, &w, NULL, &buf, &len) == 0);
	send_req(fd, MACNV_OP_VK_EXEC, req_id, buf, len);
	free(buf);
}

static void ping(int fd, uint32_t req_id)
{
	int32_t st = -1;

	assert(macnv_wire_call(fd, MACNV_OP_PING, 0, req_id, NULL, 0, NULL, NULL, &st) == 0 &&
	       st == 0);
}

/* A connection with a VM, one sync of it, and the VM's id. */
static int vk_connect(const char *sockp, uint32_t *vm_out, uint32_t *sync_out)
{
	struct macnv_vk_dev_create_req dq = {0};
	struct macnv_vk_dev_create_resp dr;
	struct macnv_slab_desc sd;
	int fd = -1, sem_fd = -1;
	int32_t st = -1;

	assert(macnv_wire_connect(sockp, &fd) == 0);
	assert(macnv_wire_call_slab(fd, MACNV_OP_VK_DEV_CREATE, 1, &dq, sizeof(dq), &dr, sizeof(dr),
	                            &sem_fd, &sd, &st) == 0 &&
	       st == 0);
	if (sem_fd >= 0)
		close(sem_fd);
	struct macnv_vk_sync_create_req sq = {.vm_id = dr.vm_id};
	*sync_out = call_id(fd, MACNV_OP_VK_SYNC_CREATE, 2, &sq, sizeof(sq));
	*vm_out = dr.vm_id;
	return fd;
}

static uint64_t mono_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

static void *srv_thread_fn(void *arg)
{
	struct macnvd_server *srv = (struct macnvd_server *)arg;
	(void)macnvd_server_run(srv);
	return NULL;
}

static void test_lock_dirs(const char *home)
{
	char cache[512], dir[512], path[512];
	assert(setenv("HOME", home, 1) == 0);
	assert(unsetenv(MACNV_LOCK_PATH_ENV) == 0);
	snprintf(cache, sizeof(cache), "%s/.cache", home);
	snprintf(dir, sizeof(dir), "%s/.cache/macnv", home);
	assert(mkdir(cache, 0700) == 0);
	assert(mkdir(dir, 0700) == 0);
	assert(macnvd_default_lock_path(path, sizeof(path)) == 0);
	int fd;
	assert(chmod(cache, 0770) == 0);
	assert(macnvd_lock_acquire(path, &fd) == -EACCES);
	assert(chmod(cache, 0700) == 0 && chmod(dir, 0702) == 0);
	assert(macnvd_lock_acquire(path, &fd) == -EACCES);
	assert(access(path, F_OK) == -1 && errno == ENOENT);
	assert(rmdir(dir) == 0 && symlink(home, dir) == 0);
	assert(macnvd_lock_acquire(path, &fd) == -EACCES);
	assert(unlink(dir) == 0);
	assert(macnvd_lock_acquire(path, &fd) == 0);
	macnvd_lock_release(fd);
	assert(unlink(path) == 0 && rmdir(dir) == 0 && rmdir(cache) == 0);
}

static void test_listener(struct macnvd_cuda_device *dev, const char *sockp, const char *lockp)
{
	int fd, other;
	assert(macnvd_lock_acquire(lockp, &fd) == 0);
	char long_path[sizeof(((struct sockaddr_un *)0)->sun_path) + 1];
	memset(long_path, 'a', sizeof(long_path) - 1);
	long_path[sizeof(long_path) - 1] = '\0';
	struct macnvd_server_config cfg = {
		.socket_path = long_path, .preacquired_lock_fd = fd, .stop_pipe_rd_fd = -1};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(dev, &cfg, &srv) == -ENAMETOOLONG);
	cfg.socket_path = lockp;
	assert(macnvd_server_create(dev, &cfg, &srv) == -EEXIST);
	assert(macnvd_lock_acquire(lockp, &other) == -EBUSY);

	/* A dead listener owned by this user can be replaced. */
	struct sockaddr_un addr = {.sun_family = AF_UNIX};
	assert(strlen(sockp) < sizeof(addr.sun_path));
	strcpy(addr.sun_path, sockp);
	int stale = socket(AF_UNIX, SOCK_STREAM, 0);
	assert(stale >= 0 && bind(stale, (struct sockaddr *)&addr, sizeof(addr)) == 0);
	close(stale);
	cfg.socket_path = sockp;
	assert(macnvd_server_create(dev, &cfg, &srv) == 0);
	macnvd_server_destroy(srv);
	assert(fcntl(fd, F_GETFD) >= 0);
	assert(macnvd_lock_acquire(lockp, &other) == -EBUSY);
	macnvd_lock_release(fd);
}

int main(void)
{
	int wake_pipe[2];
	assert(macnvd_open_stop_pipe(wake_pipe) == 0);
	assert(raise(SIGHUP) == 0);
	uint8_t byte;
	assert(read(wake_pipe[0], &byte, 1) == 1);
	macnvd_close_stop_pipe(wake_pipe);
	struct sigaction action;
	assert(sigaction(SIGHUP, NULL, &action) == 0 && action.sa_handler == SIG_DFL);
	assert(sigaction(SIGUSR1, NULL, &action) == 0 && action.sa_handler == SIG_DFL);

	char dir[] = "/tmp/macnvd_srv_XXXXXX";
	assert(mkdtemp(dir) != NULL);

	/* 1. Lockfile exclusivity & symlink rejection */
	char lockp[512], symp[512], sockp[512];
	snprintf(lockp, sizeof(lockp), "%s/daemon.lock", dir);
	snprintf(symp, sizeof(symp), "%s/sym.lock", dir);
	snprintf(sockp, sizeof(sockp), "%s/macnvd.sock", dir);

	int lfd1 = open(lockp, O_CREAT | O_RDWR, 0600), lfd2 = -1;
	assert(lfd1 >= 0 && fchmod(lfd1, 0644) == 0);
	assert(write(lfd1, "1234567890\n", 11) == 11);
	close(lfd1);
	assert(macnvd_lock_acquire(lockp, &lfd1) == 0 && lfd1 >= 0);
	assert(macnvd_lock_acquire(lockp, &lfd2) == -EBUSY);
	struct stat st;
	assert(fstat(lfd1, &st) == 0 && (st.st_mode & 0777) == 0600);
	char pid[32], got[32] = {0};
	int len = snprintf(pid, sizeof(pid), "%d\n", (int)getpid());
	assert(pread(lfd1, got, sizeof(got), 0) == len && !strcmp(pid, got));
	assert(symlink(lockp, symp) == 0);
	assert(macnvd_lock_acquire(symp, &lfd2) < 0);
	macnvd_lock_release(lfd1);

	/* 2. Start server thread over mock macnvd_ops */
	struct mock_gpu gpu;
	memset(&gpu, 0, sizeof(gpu));
	assert(pthread_mutex_init(&gpu.sync_mu, NULL) == 0);
	assert(pthread_cond_init(&gpu.sync_cv, NULL) == 0);
	struct macnvd_ops ops;
	memset(&ops, 0, sizeof(ops));
	ops.ctx = &gpu;
	ops.init = m_init;
	ops.get_props = m_get_props;
	ops.mem_info = m_mem_info;
	ops.malloc_dev = m_malloc;
	ops.free_dev = m_free;
	ops.memcpy_htod = m_htod;
	ops.memcpy_dtoh = m_dtoh;
	ops.memcpy_dtod = m_dtod;
	ops.memset_dev = m_memset;
	ops.module_load = m_mod_load;
	ops.module_unload = m_mod_unload;
	ops.get_kernel = m_get_kernel;
	ops.kernel_release = m_kernel_release;
	ops.launch = m_launch;
	ops.stream_create = m_stream_create;
	ops.stream_destroy = m_stream_destroy;
	ops.stream_sync = m_stream_sync;
	ops.event_create = m_event_create;
	ops.event_destroy = m_event_destroy;
	ops.event_record = m_event_record;
	ops.event_sync = m_event_sync;
	ops.sensors = m_sensors;
	ops.dump_diagnostics = m_dump_diagnostics;

	struct macnvd_cuda_config dcfg;
	memset(&dcfg, 0, sizeof(dcfg));
	struct macnvd_cuda_device *dev = NULL;
	assert(macnvd_cuda_create(&ops, &dcfg, &dev) == 0);
	test_listener(dev, sockp, lockp);
	mvk_init();
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&g_mvk_ops, dev, &vk) == 0);

	int stop_pipe[2];
	assert(pipe(stop_pipe) == 0);
	struct macnvd_server_config scfg = {
		.socket_path = sockp,
		.lock_path = lockp,
		.preacquired_lock_fd = -1,
		.install_signal_handlers = false,
		.stop_pipe_rd_fd = stop_pipe[0],
		.vk = vk,
	};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(dev, &scfg, &srv) == 0);
	/* install_signal_handlers == false must not install a process-wide SIGUSR1 handler. */
	assert(sigaction(SIGUSR1, NULL, &action) == 0 && action.sa_handler == SIG_DFL);

	assert(stat(sockp, &st) == 0);
	assert((st.st_mode & 0777) == 0600);

	pthread_t th;
	assert(pthread_create(&th, NULL, srv_thread_fn, srv) == 0);

	/* 3. Telemetry query */
	struct macnv_telemetry_resp t;
	assert(macnv_wire_query_telemetry(sockp, &t) == 0);
	assert(strcmp(t.sm_arch, "sm_86") == 0);
	assert(strcmp(t.chip_name, "GA102") == 0);
	assert(t.gpu_temp_mc == 41500);

	/* 3b. FD-backed >16 MiB CUDA module load through macnvd_server */
	{
		const size_t mod_sz = 18u * 1024u * 1024u;
		char mtmpl[] = "/tmp/macnv_srv_mod_XXXXXX";
		int mfd = mkstemp(mtmpl);
		assert(mfd >= 0);
		(void)unlink(mtmpl);
		assert(ftruncate(mfd, (off_t)mod_sz) == 0);
		uint8_t elf4[4] = {0x7fu, 'E', 'L', 'F'};
		assert(pwrite(mfd, elf4, 4, 0) == 4);

		int mcfd = -1;
		assert(macnv_wire_connect(sockp, &mcfd) == 0);
		struct macnv_cuda_module_load_req mreq_fd = {.nbytes = mod_sz};
		struct macnv_msg_hdr mhdr = {
			.magic = MACNV_WIRE_MAGIC,
			.version = MACNV_WIRE_VERSION,
			.op = MACNV_OP_CUDA_MODULE_LOAD,
			.flags = MACNV_FLAG_HAS_FDS,
			.req_id = 77u,
			.payload_len = (uint32_t)sizeof(mreq_fd),
		};
		assert(macnv_wire_send(mcfd, &mhdr, &mreq_fd, &mfd, 1u) == 0);
		struct macnv_msg_hdr mrh;
		uint8_t *mrp = NULL;
		assert(macnv_wire_recv(mcfd, &mrh, &mrp, NULL, NULL, 0u) == 0);
		assert(mrh.status == 0 && mrh.payload_len == sizeof(struct macnv_cuda_handle_resp));
		free(mrp);

		/* Unexpected fd on another CUDA op is rejected cleanly. */
		struct macnv_msg_hdr bhdr = {
			.magic = MACNV_WIRE_MAGIC,
			.version = MACNV_WIRE_VERSION,
			.op = MACNV_OP_CUDA_INFO,
			.flags = MACNV_FLAG_HAS_FDS,
			.req_id = 78u,
			.payload_len = 0u,
		};
		assert(macnv_wire_send(mcfd, &bhdr, NULL, &mfd, 1u) == 0);
		assert(macnv_wire_recv(mcfd, &mrh, &mrp, NULL, NULL, 0u) == 0);
		assert(mrh.status == -MACNV_LX_EINVAL);
		free(mrp);

		/* Unexpected fd with NOREPLY latches -MACNV_LX_EINVAL uniformly via server. */
		struct macnv_msg_hdr nhdr = {
			.magic = MACNV_WIRE_MAGIC,
			.version = MACNV_WIRE_VERSION,
			.op = MACNV_OP_CUDA_INFO,
			.flags = MACNV_FLAG_HAS_FDS | MACNV_FLAG_NOREPLY,
			.req_id = 79u,
			.payload_len = 0u,
		};
		assert(macnv_wire_send(mcfd, &nhdr, NULL, &mfd, 1u) == 0);
		struct macnv_cuda_handle_req sreq = {.handle = 0};
		int32_t sst = 0;
		assert(macnv_wire_call(mcfd, MACNV_OP_CUDA_STREAM_SYNC, 0, 80u, &sreq, sizeof(sreq),
		                       NULL, NULL, &sst) == 0);
		assert(sst == -MACNV_LX_EINVAL);
		close(mfd);
		close(mcfd);
	}

	/* 4. Client allocates VRAM then abruptly disconnects -> daemon reclaims */
	int cfd = -1;
	assert(macnv_wire_connect(sockp, &cfd) == 0);
	struct macnv_cuda_malloc_req mreq = {.nbytes = 4096};
	uint8_t *mresp = NULL;
	uint32_t mlen = 0;
	int32_t mstat = -1;
	assert(macnv_wire_call(cfd, MACNV_OP_CUDA_MALLOC, 0, 1, &mreq, sizeof(mreq), &mresp, &mlen,
	                       &mstat) == 0);
	assert(mstat == 0 && mlen == sizeof(struct macnv_cuda_malloc_resp));
	free(mresp);
	close(cfd);

	/* Subsequent telemetry ping ensures poll loop processed the disconnect */
	for (int i = 0; i < 20; ++i) {
		assert(macnv_wire_query_telemetry(sockp, &t) == 0);
		if (gpu.live_allocs == 0)
			break;
		usleep(10000);
	}
	assert(gpu.live_allocs == 0);

	/* 5. Vulkan: client A waits, client B is served meanwhile */
	int va = -1, vb = -1;
	assert(macnv_wire_connect(sockp, &va) == 0);
	assert(macnv_wire_connect(sockp, &vb) == 0);
	struct macnv_vk_dev_create_req dq = {0};
	struct macnv_vk_dev_create_resp dr;
	struct macnv_slab_desc sd;
	int sem_fd = -1;
	int32_t vst = -1;
	assert(macnv_wire_call_slab(va, MACNV_OP_VK_DEV_CREATE, 1, &dq, sizeof(dq), &dr, sizeof(dr),
	                            &sem_fd, &sd, &vst) == 0);
	assert(vst == 0 && sem_fd >= 0 && sd.slab_id == dr.sem_slab_id);
	struct macnv_vk_sync_create_req sq = {.vm_id = dr.vm_id};
	uint8_t *resp = NULL;
	uint32_t rlen = 0;
	assert(macnv_wire_call(va, MACNV_OP_VK_SYNC_CREATE, 0, 2, &sq, sizeof(sq), &resp, &rlen,
	                       &vst) == 0);
	assert(vst == 0 && rlen == sizeof(struct macnv_vk_sync_create_resp));
	struct macnv_vk_sync_create_resp sr;
	memcpy(&sr, resp, sizeof(sr));
	free(resp);
	send_wait(va, 3, sr.sync_id, 1, MACNV_VK_TIMEOUT_INFINITE);
	assert(macnv_wire_call(vb, MACNV_OP_PING, 0, 1, NULL, 0, NULL, NULL, &vst) == 0 &&
	       vst == 0);
	assert(macnv_wire_call(vb, MACNV_OP_CUDA_INFO, 0, 2, NULL, 0, &resp, &rlen, &vst) == 0);
	assert(vst == 0 && rlen == sizeof(struct macnv_cuda_info_resp));
	free(resp);
	assert(macnv_wire_call(vb, MACNV_OP_VK_INFO, 0, 3, NULL, 0, &resp, &rlen, &vst) == 0);
	assert(vst == 0 && rlen == sizeof(struct macnv_vk_info_resp));
	free(resp);
	assert(!fd_readable(va));
	/* A's own signal, pipelined behind its wait, answers both: the signal first */
	struct macnv_vk_sync_signal_req sg = {.sync_id = sr.sync_id, .value = 1};
	send_req(va, MACNV_OP_VK_SYNC_SIGNAL, 4, &sg, sizeof(sg));
	assert(recv_reply(va, MACNV_OP_VK_SYNC_SIGNAL, 4) == 0);
	assert(recv_reply(va, MACNV_OP_VK_SYNC_WAIT, 3) == 0);
	/* a timed wait is answered by the loop on its own */
	const uint64_t t0 = mono_ms();
	send_wait(va, 5, sr.sync_id, 100, 50ull * 1000000ull);
	assert(recv_reply(va, MACNV_OP_VK_SYNC_WAIT, 5) == -MACNV_LX_ETIME);
	const uint64_t took = mono_ms() - t0;
	assert(took >= 40 && took < 2000);
	/* the semaphore page reads without a request */
	const uint8_t *map = mmap(NULL, sd.slab_size, PROT_READ, MAP_SHARED, sem_fd, 0);
	assert(map != MAP_FAILED);
	assert(((const volatile uint64_t *)(map + dr.sem_slab_offset))[sr.sem_slot] == 1u);
	munmap((void *)map, sd.slab_size);
	close(sem_fd);
	/* A disconnects abruptly while waiting and holding a channel and BOs: all of it goes */
	struct macnv_vk_chan_create_req cq = {.vm_id = dr.vm_id,
	                                      .engine_mask = MACNV_VK_ENGINE_COPY};
	assert(macnv_wire_call(va, MACNV_OP_VK_CHAN_CREATE, 0, 6, &cq, sizeof(cq), NULL, NULL,
	                       &vst) == 0);
	assert(vst == 0);
	struct macnv_vk_bo_alloc_req bq = {
		.vm_id = dr.vm_id, .flags = MACNV_VK_BO_VRAM, .size = 4096};
	assert(macnv_wire_call(va, MACNV_OP_VK_BO_ALLOC, 0, 7, &bq, sizeof(bq), NULL, NULL, &vst) ==
	       0);
	assert(vst == 0);
	send_wait(va, 8, sr.sync_id, 50, MACNV_VK_TIMEOUT_INFINITE);
	assert(mvk_live_total() > 0);
	close(va);
	for (int i = 0; i < 200 && mvk_live_total() != 0; ++i) {
		assert(macnv_wire_query_telemetry(sockp, &t) == 0);
		usleep(10000);
	}
	assert(mvk_live_total() == 0);
	assert(macnv_wire_call(vb, MACNV_OP_PING, 0, 4, NULL, 0, NULL, NULL, &vst) == 0 &&
	       vst == 0);
	close(vb);

	/* 6. Vulkan work that cannot finish now never holds up the loop. The mock GPU runs on its
	 * own, and a channel's ring takes two submits. */
	g_mvk.ring_cap = 2;
	g_mvk.gpu_auto = 1;
	uint32_t vm_c = 0, t_c = 0;
	const int vc = vk_connect(sockp, &vm_c, &t_c);
	int vd = -1;
	assert(macnv_wire_connect(sockp, &vd) == 0);
	struct macnv_vk_chan_create_req ccq = {.vm_id = vm_c, .engine_mask = MACNV_VK_ENGINE_COPY};
	const uint32_t ch_c = call_id(vc, MACNV_OP_VK_CHAN_CREATE, 3, &ccq, sizeof(ccq));
	/* two execs waiting on a timeline only the client signals fill the ring */
	send_exec(vc, 10, ch_c, t_c, 1);
	assert(recv_reply(vc, MACNV_OP_VK_EXEC, 10) == 0);
	send_exec(vc, 11, ch_c, t_c, 1);
	assert(recv_reply(vc, MACNV_OP_VK_EXEC, 11) == 0);
	uint64_t t6 = mono_ms();
	send_exec(vc, 12, ch_c, t_c, 1); /* no room: queued, answered later */
	ping(vd, 1);                     /* the loop is free */
	assert(!fd_readable(vc));
	/* the client's own signal lets the GPU move on, and that lets the queued exec in */
	struct macnv_vk_sync_signal_req sg6 = {.sync_id = t_c, .value = 1};
	send_req(vc, MACNV_OP_VK_SYNC_SIGNAL, 13, &sg6, sizeof(sg6));
	assert(recv_reply(vc, MACNV_OP_VK_SYNC_SIGNAL, 13) == 0);
	assert(recv_reply(vc, MACNV_OP_VK_EXEC, 12) == 0);
	assert(mono_ms() - t6 < 1000);

	/* a channel destroyed with work stuck in flight: answered once its drain time runs out,
	 * and nobody else waits meanwhile */
	send_exec(vc, 14, ch_c, t_c, 100);
	assert(recv_reply(vc, MACNV_OP_VK_EXEC, 14) == 0);
	t6 = mono_ms();
	struct macnv_vk_id_req cdq = {.id = ch_c};
	send_req(vc, MACNV_OP_VK_CHAN_DESTROY, 15, &cdq, sizeof(cdq));
	ping(vd, 2);
	assert(mono_ms() - t6 < 500);
	assert(!fd_readable(vc));
	assert(recv_reply(vc, MACNV_OP_VK_CHAN_DESTROY, 15) == 0);
	const uint64_t drained = mono_ms() - t6;
	assert(drained >= 1500 && drained < 5000);

	/* a client that disconnects with 64 stuck channels: they drain side by side - one drain
	 * time, not 64 - while the loop keeps serving */
	uint32_t vm_e = 0, s_e = 0;
	const int ve = vk_connect(sockp, &vm_e, &s_e);
	struct macnv_vk_chan_create_req ecq = {.vm_id = vm_e, .engine_mask = MACNV_VK_ENGINE_COPY};
	for (uint32_t i = 0; i < MACNV_VK_MAX_CHANS; i++) {
		const uint32_t ch =
			call_id(ve, MACNV_OP_VK_CHAN_CREATE, 100 + i, &ecq, sizeof(ecq));
		send_exec(ve, 200 + i, ch, s_e, 1);
		assert(recv_reply(ve, MACNV_OP_VK_EXEC, 200 + i) == 0);
	}
	assert(__atomic_load_n(&g_mvk.live_chans, __ATOMIC_ACQUIRE) == (int)MACNV_VK_MAX_CHANS);
	close(ve);
	t6 = mono_ms();
	ping(vd, 3);
	assert(mono_ms() - t6 < 500);
	while (__atomic_load_n(&g_mvk.live_chans, __ATOMIC_ACQUIRE) != 0 &&
	       mono_ms() - t6 < 10000) {
		ping(vd, 4);
		usleep(10000);
	}
	assert(__atomic_load_n(&g_mvk.live_chans, __ATOMIC_ACQUIRE) == 0);
	const uint64_t retired = mono_ms() - t6;
	assert(retired >= 1500 && retired < 5000);
	close(vc);
	close(vd);

	/* 6b. Real Unix-socket zero-delay coalescing: burst of three consecutive same-channel
	 * NOREPLY MIRROR_SYNC VK_EXEC frames followed by a non-EXEC VK_INFO request written
	 * atomically in a single write() must coalesce into one mirror scan/submit while leaving
	 * the trailing VK_INFO untouched and answered cleanly in order. */
	{
		g_mvk.ring_cap = 0;
		g_mvk.gpu_auto = 1;
		uint32_t vm_f = 0, s_f = 0;
		const int vf = vk_connect(sockp, &vm_f, &s_f);
		struct macnv_vk_chan_create_req fcq = {
			.vm_id = vm_f,
			.engine_mask = MACNV_VK_ENGINE_ALL,
		};
		const uint32_t ch_f = call_id(vf, MACNV_OP_VK_CHAN_CREATE, 10, &fcq, sizeof(fcq));

		struct macnv_vk_bo_alloc_req fbq = {
			.vm_id = vm_f,
			.size = 3u * MACNV_VK_PAGE_BYTES,
			.align = MACNV_VK_PAGE_BYTES,
			.flags = MACNV_VK_BO_GART | MACNV_VK_BO_GART_MIRRORED,
		};
		struct macnv_vk_bo_alloc_resp bo_r;
		struct macnv_slab_desc fsd;
		int slab_fd = -1;
		int32_t bo_st = -1;
		assert(macnv_wire_call_slab(vf, MACNV_OP_VK_BO_ALLOC, 11, &fbq, sizeof(fbq), &bo_r,
		                            sizeof(bo_r), &slab_fd, &fsd, &bo_st) == 0 &&
		       bo_st == 0);
		if (slab_fd >= 0)
			close(slab_fd);

		assert(bo_r.slab_id < MVK_SLABS);
		uint8_t *bo_cpu = g_mvk.slabs[bo_r.slab_id].base + bo_r.slab_offset;

		const uint64_t va_base = MACNV_VK_MIRROR_VA_START + 0x400000ull;
		struct macnv_vk_vm_bind_req bnd = {.vm_id = vm_f, .nops = 1};
		struct macnv_vk_bind_op bop = {
			.op = MACNV_VK_BIND_MAP,
			.va = va_base,
			.range = 3u * MACNV_VK_PAGE_BYTES,
			.bo_id = bo_r.bo_id,
			.bo_offset = 0,
		};
		uint8_t *bnd_buf = NULL;
		uint32_t bnd_len = 0;
		assert(macnv_wire_vk_pack_vm_bind(&bnd, &bop, NULL, NULL, &bnd_buf, &bnd_len) == 0);
		uint8_t *bnd_resp = NULL;
		uint32_t bnd_rlen = 0;
		int32_t bnd_st = -1;
		assert(macnv_wire_call(vf, MACNV_OP_VK_VM_BIND, 0, 12, bnd_buf, bnd_len, &bnd_resp,
		                       &bnd_rlen, &bnd_st) == 0 &&
		       bnd_st == 0);
		free(bnd_buf);
		free(bnd_resp);

		/* Dirty three distinct pages, each covered by a separate NOREPLY VK_EXEC. */
		bo_cpu[0] = 0x11;
		bo_cpu[MACNV_VK_PAGE_BYTES] = 0x22;
		bo_cpu[2u * MACNV_VK_PAGE_BYTES] = 0x33;

		const uint32_t msub_before = g_mvk.total_mirror_submits;
		const uint64_t mbytes_before = g_mvk.total_mirror_bytes;

		uint8_t wire_burst[4096];
		size_t burst_len = 0;
		for (uint32_t bi = 0; bi < 3u; bi++) {
			struct macnv_vk_exec_req ex = {.chan_id = ch_f, .npushes = 2};
			struct macnv_vk_push ps[2] = {
				{.va = 0x200000ull + bi * 16u,
			         .size_bytes = 16,
			         .flags = MACNV_VK_PUSH_MIRROR_SYNC},
				{.va = va_base + (uint64_t)bi * MACNV_VK_PAGE_BYTES,
			         .size_bytes = MACNV_VK_PAGE_BYTES,
			         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
			};
			uint8_t *ebuf = NULL;
			uint32_t elen = 0;
			assert(macnv_wire_vk_pack_exec(&ex, ps, NULL, NULL, &ebuf, &elen) == 0);
			struct macnv_msg_hdr eh = {
				.magic = MACNV_WIRE_MAGIC,
				.version = MACNV_WIRE_VERSION,
				.op = MACNV_OP_VK_EXEC,
				.flags = MACNV_FLAG_NOREPLY,
				.req_id = 100u + bi,
				.payload_len = elen,
			};
			assert(burst_len + sizeof(eh) + elen <= sizeof(wire_burst));
			memcpy(wire_burst + burst_len, &eh, sizeof(eh));
			burst_len += sizeof(eh);
			memcpy(wire_burst + burst_len, ebuf, elen);
			burst_len += elen;
			free(ebuf);
		}
		/* Trailing non-EXEC replying frame in the exact same write(). */
		struct macnv_msg_hdr info_h = {
			.magic = MACNV_WIRE_MAGIC,
			.version = MACNV_WIRE_VERSION,
			.op = MACNV_OP_VK_INFO,
			.flags = 0,
			.req_id = 200u,
			.payload_len = 0,
		};
		assert(burst_len + sizeof(info_h) <= sizeof(wire_burst));
		memcpy(wire_burst + burst_len, &info_h, sizeof(info_h));
		burst_len += sizeof(info_h);

		assert(write(vf, wire_burst, burst_len) == (ssize_t)burst_len);

		struct macnv_msg_hdr irh;
		uint8_t *ir_payload = NULL;
		uint32_t ir_nfds = 0;
		assert(macnv_wire_recv(vf, &irh, &ir_payload, NULL, &ir_nfds, 0) == 0);
		assert(irh.op == MACNV_OP_VK_INFO && irh.req_id == 200u && irh.status == 0 &&
		       irh.payload_len == sizeof(struct macnv_vk_info_resp));
		free(ir_payload);

		assert(g_mvk.total_mirror_submits - msub_before == 1u);
		assert(g_mvk.total_mirror_bytes - mbytes_before == 3u * MACNV_VK_PAGE_BYTES);
		struct macnvd_vk_mirror_stats ms;
		macnvd_vk_get_mirror_stats(vk, &ms);
		assert(ms.coalesce_batches >= 1u);
		assert(ms.coalesce_execs >= 3u);
		assert(ms.coalesce_scans_saved >= 2u);

		close(vf);
		for (int i = 0; i < 200 && mvk_live_total() != 0; ++i) {
			assert(macnv_wire_query_telemetry(sockp, &t) == 0);
			usleep(10000);
		}
		assert(mvk_live_total() == 0);
	}

	/* 7. Verify build/macnv-stat if present */
	if (access("build/macnv-stat", X_OK) == 0) {
		char cmd[1024];
		snprintf(cmd, sizeof(cmd), "./build/macnv-stat --socket '%s' --sm-arch", sockp);
		FILE *fp = popen(cmd, "r");
		assert(fp != NULL);
		char out[64] = {0};
		assert(fgets(out, sizeof(out), fp) != NULL);
		assert(pclose(fp) == 0);
		assert(strncmp(out, "sm_86", 5) == 0);

		/* Offline dead socket exits non-zero */
		snprintf(cmd, sizeof(cmd),
		         "./build/macnv-stat --socket '%s/missing.sock' --sm-arch", dir);
		int rc = system(cmd);
		assert(WIFEXITED(rc) && WEXITSTATUS(rc) == 1);
	}

	uint8_t wake = 1;
	assert(write(stop_pipe[1], &wake, 1) == 1);
	pthread_join(th, NULL);
	close(stop_pipe[0]);
	close(stop_pipe[1]);

	macnvd_server_destroy(srv);

	/* 8. SIGUSR1 diagnostics: early signal before server create, idle wakeup, and deferral
	 * while the CUDA worker owns dev->lock (without stalling discovery). */
	int sig_pipe[2];
	assert(macnvd_open_stop_pipe(sig_pipe) == 0);
	assert(__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) == 0);
	assert(raise(SIGUSR1) == 0);

	struct macnvd_server_config diag_cfg = {
		.socket_path = sockp,
		.lock_path = lockp,
		.preacquired_lock_fd = -1,
		.install_signal_handlers = false,
		.stop_pipe_rd_fd = sig_pipe[0],
		.vk = vk,
	};
	struct macnvd_server *dsrv = NULL;
	assert(macnvd_server_create(dev, &diag_cfg, &dsrv) == 0);
	pthread_t dth;
	assert(pthread_create(&dth, NULL, srv_thread_fn, dsrv) == 0);

	/* Early SIGUSR1 raised before macnvd_server_create fires once on startup. */
	uint64_t t_diag = mono_ms();
	while (__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) < 1 &&
	       mono_ms() - t_diag < 2000) {
		usleep(5000);
	}
	assert(__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) == 1);

	int dc = -1, dd = -1;
	assert(macnv_wire_connect(sockp, &dc) == 0);
	assert(macnv_wire_connect(sockp, &dd) == 0);
	ping(dd, 1);
	assert(__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) == 1);

	/* Idle SIGUSR1 wakes poll() and dumps once without stopping the server. */
	assert(kill(getpid(), SIGUSR1) == 0);
	t_diag = mono_ms();
	while (__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) < 2 &&
	       mono_ms() - t_diag < 2000) {
		usleep(5000);
	}
	assert(__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) == 2);
	ping(dd, 2);
	assert(__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) == 2);

	/* SIGUSR1 while the CUDA worker is blocked in stream_sync must defer until completion
	 * without blocking VK_INFO discovery on another connection. */
	struct macnv_cuda_create_req screq = {.flags = 0};
	uint8_t *sresp = NULL;
	uint32_t slen = 0;
	int32_t sstat = -1;
	assert(macnv_wire_call(dc, MACNV_OP_CUDA_STREAM_CREATE, 0, 10, &screq, sizeof(screq),
	                       &sresp, &slen, &sstat) == 0);
	assert(sstat == 0 && slen == sizeof(struct macnv_cuda_handle_resp));
	struct macnv_cuda_handle_resp sh;
	memcpy(&sh, sresp, sizeof(sh));
	free(sresp);

	pthread_mutex_lock(&gpu.sync_mu);
	gpu.sync_block = true;
	gpu.sync_entered = false;
	pthread_mutex_unlock(&gpu.sync_mu);

	struct macnv_cuda_handle_req hreq = {.handle = sh.handle};
	send_req(dc, MACNV_OP_CUDA_STREAM_SYNC, 11, &hreq, sizeof(hreq));

	pthread_mutex_lock(&gpu.sync_mu);
	while (!gpu.sync_entered)
		pthread_cond_wait(&gpu.sync_cv, &gpu.sync_mu);
	pthread_mutex_unlock(&gpu.sync_mu);

	assert(kill(getpid(), SIGUSR1) == 0);
	/* Discovery still answers immediately while the worker holds dev->lock. */
	uint8_t *iresp = NULL;
	uint32_t ilen = 0;
	int32_t istat = -1;
	assert(macnv_wire_call(dd, MACNV_OP_VK_INFO, 0, 3, NULL, 0, &iresp, &ilen, &istat) == 0);
	assert(istat == 0 && ilen == sizeof(struct macnv_vk_info_resp));
	free(iresp);
	usleep(50000);
	assert(__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) == 2);

	pthread_mutex_lock(&gpu.sync_mu);
	gpu.sync_block = false;
	pthread_cond_broadcast(&gpu.sync_cv);
	pthread_mutex_unlock(&gpu.sync_mu);

	assert(recv_reply(dc, MACNV_OP_CUDA_STREAM_SYNC, 11) == 0);
	t_diag = mono_ms();
	while (__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) < 3 &&
	       mono_ms() - t_diag < 2000) {
		usleep(5000);
	}
	assert(__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) == 3);
	ping(dd, 4);
	assert(__atomic_load_n(&gpu.diag_dumps, __ATOMIC_ACQUIRE) == 3);

	close(dc);
	close(dd);
	assert(write(sig_pipe[1], &wake, 1) == 1);
	pthread_join(dth, NULL);
	macnvd_server_destroy(dsrv);
	macnvd_close_stop_pipe(sig_pipe);
	assert(sigaction(SIGUSR1, NULL, &action) == 0 && action.sa_handler == SIG_DFL);

	pthread_cond_destroy(&gpu.sync_cv);
	pthread_mutex_destroy(&gpu.sync_mu);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(dev);
	assert(mvk_live_total() == 0);
	mvk_fini();
	assert(gpu.live_allocs == 0 && gpu.live_streams == 0);
	assert(access(sockp, F_OK) != 0);
	test_lock_dirs(dir);
	assert(unlink(symp) == 0 && unlink(lockp) == 0 && rmdir(dir) == 0);

	puts("test_macnvd_server: PASS");
	return 0;
}
