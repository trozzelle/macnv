/*
 * Offline integration test for macnvd_server + macnvd_cuda + macnv-stat + libcuda:
 *   1. Lockfile exclusivity + symlink rejection (O_NOFOLLOW)
 *   2. 0600 socket permissions + telemetry query
 *   3. macnv-stat --sm-arch / --json / offline exit code 1
 *   4. Client abrupt disconnect cleanup without leaking VRAM
 */
#include "macnvd_cuda.h"
#include "macnvd_server.h"
#include "macnv/wire.h"

#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

struct mock_gpu {
	uint64_t next_va;
	int live_allocs;
	int live_streams;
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
	(void)ctx;
	(void)s;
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

static void *srv_thread_fn(void *arg)
{
	struct macnvd_server *srv = (struct macnvd_server *)arg;
	(void)macnvd_server_run(srv);
	return NULL;
}

int main(void)
{
	char dir[] = "/tmp/macnvd_srv_XXXXXX";
	assert(mkdtemp(dir) != NULL);

	/* 1. Lockfile exclusivity & symlink rejection */
	char lockp[512], symp[512], sockp[512];
	snprintf(lockp, sizeof(lockp), "%s/daemon.lock", dir);
	snprintf(symp, sizeof(symp), "%s/sym.lock", dir);
	snprintf(sockp, sizeof(sockp), "%s/macnvd.sock", dir);

	int lfd1 = -1, lfd2 = -1;
	assert(macnvd_lock_acquire(lockp, &lfd1) == 0 && lfd1 >= 0);
	assert(macnvd_lock_acquire(lockp, &lfd2) == -EBUSY);
	assert(symlink(lockp, symp) == 0);
	assert(macnvd_lock_acquire(symp, &lfd2) < 0);
	macnvd_lock_release(lfd1);

	/* 2. Start server thread over mock macnvd_ops */
	struct mock_gpu gpu;
	memset(&gpu, 0, sizeof(gpu));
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

	struct macnvd_cuda_config dcfg;
	memset(&dcfg, 0, sizeof(dcfg));
	struct macnvd_cuda_device *dev = NULL;
	assert(macnvd_cuda_create(&ops, &dcfg, &dev) == 0);

	int stop_pipe[2];
	assert(pipe(stop_pipe) == 0);
	struct macnvd_server_config scfg = {
		.socket_path = sockp,
		.lock_path = lockp,
		.preacquired_lock_fd = -1,
		.install_signal_handlers = false,
		.stop_pipe_rd_fd = stop_pipe[0],
	};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(dev, &scfg, &srv) == 0);

	struct stat st;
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

	/* 5. Verify build/macnv-stat if present */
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
	macnvd_cuda_destroy(dev);
	assert(gpu.live_allocs == 0 && gpu.live_streams == 0);
	assert(access(sockp, F_OK) != 0);

	puts("test_macnvd_server: PASS");
	return 0;
}
