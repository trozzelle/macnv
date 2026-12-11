/*
 * test_macnv_slabs_e2e.c — End-to-end ASan/UBSan test exercising libcuda +
 * libcudart + libmacnv_wire + macnvd_server + macnvd_cuda + macnv_slab_pool +
 * macnvd_power over a real Unix socket.
 */
#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv/cuda_driver.h"
#include "macnv/cuda_runtime.h"
#include "macnv/wire.h"
#include "macnv_power_config.h"
#include "macnv_slab_pool.h"
#include "macnvd_cuda.h"
#include "macnvd_power.h"
#include "macnvd_server.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* POSIX shm slab allocator for offline daemon                               */
/* ------------------------------------------------------------------------- */

struct shm_ctx {
	uint32_t seq;
};

static int shm_alloc_slab(void *ctx, size_t req_bytes, struct macnv_slab_backing *out)
{
	struct shm_ctx *sc = (struct shm_ctx *)ctx;
	char name[64];
	snprintf(name, sizeof(name), "/macnv_e2e_%d_%u", (int)getpid(), ++sc->seq);
	int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
	if (fd < 0)
		return -1;
	(void)shm_unlink(name);
	if (ftruncate(fd, (off_t)req_bytes) != 0) {
		close(fd);
		return -1;
	}
	void *va = mmap(NULL, req_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (va == MAP_FAILED) {
		close(fd);
		return -1;
	}
	memset(out, 0, sizeof(*out));
	out->cpu_base = (uint8_t *)va;
	out->size = req_bytes;
	out->shm_fd = fd;
	out->nsegments = 1;
	out->segments[0].iova = 0x50000000ull + (uint64_t)sc->seq * 0x10000000ull;
	out->segments[0].len = req_bytes;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Mock backend wired to real macnv_slab_pool + macnvd_power                 */
/* ------------------------------------------------------------------------- */

struct e2e_slab_rec {
	void *cpu_addr;
	uint64_t devptr;
	size_t size;
};

struct e2e_drv {
	struct shm_ctx shm;
	struct macnv_slab_pool *pool;
	uint64_t next_va;
	void *last_slab_cpu;
	uint32_t last_slab_id;
	size_t slab_alloc_calls;
	size_t slab_free_calls;
	uint32_t power_limit_mw;
};

static int drv_init(void *ctx, const struct macnvd_cuda_config *cfg,
                    struct macnv_cuda_info_resp *info_out, char *chip_out, size_t chip_sz)
{
	struct e2e_drv *d = (struct e2e_drv *)ctx;
	(void)cfg;
	struct macnv_slab_pool_config scfg;
	memset(&scfg, 0, sizeof(scfg));
	scfg.initial_slabs = 1;
	scfg.max_slabs = 2;
	scfg.slab_size_bytes = 256u * 1024u;
	scfg.page_size = MACNV_SLAB_PAGE_SIZE;
	struct macnv_slab_allocator_ops sops = {
		.ctx = &d->shm,
		.alloc_slab = shm_alloc_slab,
		.release_slab = NULL,
	};
	if (macnv_slab_pool_create(&scfg, &sops, &d->pool) != 0)
		return -MACNV_LX_ENOMEM;
	d->next_va = 0x1000000000ull;
	d->power_limit_mw = 350000u;
	memset(info_out, 0, sizeof(*info_out));
	info_out->vendor_id = 0x10deu;
	info_out->device_id = 0x2204u;
	info_out->revision_id = 0xa1u;
	snprintf(chip_out, chip_sz, "GA102");
	return 0;
}

static void drv_shutdown(void *ctx)
{
	struct e2e_drv *d = (struct e2e_drv *)ctx;
	macnv_slab_pool_destroy(d->pool);
	d->pool = NULL;
}

static int drv_get_props(void *ctx, struct macnv_cuda_info_resp *out)
{
	(void)ctx;
	memset(out, 0, sizeof(*out));
	out->cc_major = 8;
	out->cc_minor = 6;
	out->sm_count = 82;
	out->warp_size = 32;
	out->max_threads_per_block = 1024;
	out->max_shared_per_block = 49152;
	out->max_shared_per_sm = 101376;
	out->total_mem = 24ull << 30;
	snprintf(out->name, sizeof(out->name), "GA102 (sm_86)");
	return 0;
}

static int drv_mem_info(void *ctx, uint64_t *free_b, uint64_t *total_b)
{
	(void)ctx;
	*free_b = 20ull << 30;
	*total_b = 24ull << 30;
	return 0;
}

static int drv_malloc(void *ctx, size_t nbytes, uint64_t *out)
{
	struct e2e_drv *d = (struct e2e_drv *)ctx;
	*out = d->next_va;
	d->next_va += (nbytes + 0xffffu) & ~(uint64_t)0xffffu;
	return 0;
}

static int drv_free(void *ctx, uint64_t dp)
{
	(void)ctx;
	(void)dp;
	return 0;
}

static int drv_htod(void *ctx, void *st, uint64_t dst, const void *src, size_t n)
{
	(void)ctx;
	(void)st;
	(void)dst;
	(void)src;
	(void)n;
	return 0;
}

static int drv_dtoh(void *ctx, void *st, void *dst, uint64_t src, size_t n)
{
	(void)ctx;
	(void)st;
	(void)src;
	memset(dst, 0, n);
	return 0;
}

static int drv_dtod(void *ctx, void *st, uint64_t dst, uint64_t src, size_t n)
{
	(void)ctx;
	(void)st;
	(void)dst;
	(void)src;
	(void)n;
	return 0;
}

static int drv_memset(void *ctx, void *st, uint64_t dst, uint32_t v, size_t n)
{
	(void)ctx;
	(void)st;
	(void)dst;
	(void)v;
	(void)n;
	return 0;
}

static int drv_mod_load(void *ctx, const void *img, size_t len, void **out)
{
	(void)ctx;
	(void)img;
	(void)len;
	*out = malloc(1);
	return *out ? 0 : -MACNV_LX_ENOMEM;
}

static int drv_mod_unload(void *ctx, void *mod)
{
	(void)ctx;
	free(mod);
	return 0;
}

static int drv_get_kernel(void *ctx, void *mod, const char *name, void **out,
                          struct macnv_cuda_get_kernel_resp *info)
{
	(void)ctx;
	(void)mod;
	(void)name;
	memset(info, 0, sizeof(*info));
	*out = malloc(1);
	return *out ? 0 : -MACNV_LX_ENOMEM;
}

static void drv_kernel_release(void *ctx, void *k)
{
	(void)ctx;
	free(k);
}

static int drv_launch(void *ctx, void *st, void *k, uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t bx, uint32_t by, uint32_t bz, uint32_t smem, const void *p,
                      size_t plen)
{
	(void)ctx;
	(void)st;
	(void)k;
	(void)gx;
	(void)gy;
	(void)gz;
	(void)bx;
	(void)by;
	(void)bz;
	(void)smem;
	(void)p;
	(void)plen;
	return 0;
}

static int drv_stream_create(void *ctx, uint32_t flags, void **out)
{
	(void)ctx;
	(void)flags;
	*out = malloc(1);
	return *out ? 0 : -MACNV_LX_ENOMEM;
}

static int drv_stream_destroy(void *ctx, void *st)
{
	(void)ctx;
	free(st);
	return 0;
}

static int drv_stream_sync(void *ctx, void *st)
{
	(void)ctx;
	(void)st;
	return 0;
}

static int drv_event_create(void *ctx, uint32_t flags, void **out)
{
	(void)ctx;
	(void)flags;
	*out = malloc(1);
	return *out ? 0 : -MACNV_LX_ENOMEM;
}

static int drv_event_destroy(void *ctx, void *ev)
{
	(void)ctx;
	free(ev);
	return 0;
}

static int drv_event_record(void *ctx, void *ev, void *st)
{
	(void)ctx;
	(void)ev;
	(void)st;
	return 0;
}

static int drv_event_sync(void *ctx, void *ev)
{
	(void)ctx;
	(void)ev;
	return 0;
}

static int drv_slab_alloc(void *ctx, uint64_t owner_id, size_t nbytes, uint32_t flags,
                          struct macnv_driver_slab_alloc *out)
{
	struct e2e_drv *d = (struct e2e_drv *)ctx;
	(void)flags;
	struct macnv_slab_alloc_info info;
	if (macnv_slab_pool_alloc_owned(d->pool, owner_id, nbytes, &info) != 0)
		return -MACNV_LX_ENOMEM;
	struct e2e_slab_rec *rec = (struct e2e_slab_rec *)calloc(1, sizeof(*rec));
	if (!rec) {
		(void)macnv_slab_pool_free(d->pool, info.cpu_addr);
		return -MACNV_LX_ENOMEM;
	}
	rec->cpu_addr = info.cpu_addr;
	rec->size = info.alloc_size;
	rec->devptr = d->next_va;
	d->next_va += (info.alloc_size + 0xffffu) & ~(uint64_t)0xffffu;
	d->last_slab_cpu = info.cpu_addr;
	d->last_slab_id = info.slab_id;
	d->slab_alloc_calls++;

	out->drv_handle = rec;
	out->slab_id = info.slab_id;
	out->shm_fd = info.shm_fd;
	out->slab_total_size = info.slab_total_size;
	out->slab_offset = info.slab_offset;
	out->alloc_size = info.alloc_size;
	out->devptr = rec->devptr;
	return 0;
}

static int drv_slab_free(void *ctx, void *drv_handle)
{
	struct e2e_drv *d = (struct e2e_drv *)ctx;
	struct e2e_slab_rec *rec = (struct e2e_slab_rec *)drv_handle;
	d->slab_free_calls++;
	(void)macnv_slab_pool_free(d->pool, rec->cpu_addr);
	free(rec);
	return 0;
}

static void drv_slab_release_owner(void *ctx, uint64_t owner_id)
{
	struct e2e_drv *d = (struct e2e_drv *)ctx;
	macnv_slab_pool_release_owner(d->pool, owner_id);
}

static int drv_slab_info(void *ctx, uint64_t *pool_b, uint64_t *used_b, uint32_t *nslabs)
{
	struct e2e_drv *d = (struct e2e_drv *)ctx;
	struct macnv_slab_pool_stats st;
	macnv_slab_pool_get_stats(d->pool, &st);
	*pool_b = st.pool_bytes;
	*used_b = st.used_bytes;
	*nslabs = (uint32_t)st.slab_count;
	return 0;
}

static int pwr_get_now(void *ctx, uint32_t *mw_out)
{
	(void)ctx;
	*mw_out = 123456u;
	return 0;
}

static int pwr_get_limits(void *ctx, struct macnv_power_limits_hw *out)
{
	struct e2e_drv *d = (struct e2e_drv *)ctx;
	memset(out, 0, sizeof(*out));
	out->readable = true;
	out->writable = true;
	out->current_mw = d->power_limit_mw;
	out->default_mw = 350000u;
	out->min_mw = 100000u;
	out->max_mw = 420000u;
	return 0;
}

static int pwr_set_limit(void *ctx, uint32_t mw)
{
	struct e2e_drv *d = (struct e2e_drv *)ctx;
	d->power_limit_mw = mw;
	return 0;
}

static int pwr_get_fan(void *ctx, bool *rpm_ok, uint32_t *rpm, bool *pwm_ok, uint32_t *pwm_pct)
{
	(void)ctx;
	*rpm_ok = false;
	*rpm = 0;
	*pwm_ok = false;
	*pwm_pct = 0;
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
	char tmpdir[] = "/tmp/macnv_e2e_XXXXXX";
	assert(mkdtemp(tmpdir) != NULL);

	char sock_path[256];
	char lock_path[256];
	char pwr_path[256];
	snprintf(sock_path, sizeof(sock_path), "%s/macnvd.sock", tmpdir);
	snprintf(lock_path, sizeof(lock_path), "%s/macnvd.lock", tmpdir);
	snprintf(pwr_path, sizeof(pwr_path), "%s/power.json", tmpdir);

	struct e2e_drv drv;
	memset(&drv, 0, sizeof(drv));

	struct macnvd_ops ops = {
		.ctx = &drv,
		.init = drv_init,
		.shutdown = drv_shutdown,
		.get_props = drv_get_props,
		.mem_info = drv_mem_info,
		.malloc_dev = drv_malloc,
		.free_dev = drv_free,
		.memcpy_htod = drv_htod,
		.memcpy_dtoh = drv_dtoh,
		.memcpy_dtod = drv_dtod,
		.memset_dev = drv_memset,
		.module_load = drv_mod_load,
		.module_unload = drv_mod_unload,
		.get_kernel = drv_get_kernel,
		.kernel_release = drv_kernel_release,
		.launch = drv_launch,
		.stream_create = drv_stream_create,
		.stream_destroy = drv_stream_destroy,
		.stream_sync = drv_stream_sync,
		.event_create = drv_event_create,
		.event_destroy = drv_event_destroy,
		.event_record = drv_event_record,
		.event_sync = drv_event_sync,
		.slab_alloc = drv_slab_alloc,
		.slab_free = drv_slab_free,
		.slab_release_owner = drv_slab_release_owner,
		.slab_info = drv_slab_info,
	};

	struct macnvd_cuda_device *dev = NULL;
	assert(macnvd_cuda_create(&ops, NULL, &dev) == 0);

	struct macnv_power_hw_ops pops = {
		.get_power_now = pwr_get_now,
		.get_power_limits = pwr_get_limits,
		.set_power_limit = pwr_set_limit,
		.get_fan = pwr_get_fan,
		.set_fan_pwm = NULL,
	};
	struct macnvd_power *pwr = macnvd_power_create(&pops, &drv, pwr_path, false, true);
	assert(pwr != NULL);
	macnvd_cuda_set_power(dev, pwr);

	int stop_pipe[2];
	assert(pipe(stop_pipe) == 0);
	struct macnvd_server_config scfg;
	memset(&scfg, 0, sizeof(scfg));
	scfg.socket_path = sock_path;
	scfg.lock_path = lock_path;
	scfg.preacquired_lock_fd = -1;
	scfg.install_signal_handlers = false;
	scfg.stop_pipe_rd_fd = stop_pipe[0];

	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(dev, &scfg, &srv) == 0);

	pthread_t tid;
	assert(pthread_create(&tid, NULL, srv_thread_fn, srv) == 0);

	assert(setenv("MACNV_SOCKET", sock_path, 1) == 0);

	/* 1. Pinned DART slabs via libcuda + libcudart */
	assert(cuInit(0) == CUDA_SUCCESS);

	void *h1 = NULL, *h2 = NULL;
	assert(cuMemHostAlloc(&h1, 32768u, CU_MEMHOSTALLOC_DEVICEMAP) == CUDA_SUCCESS);
	assert(h1 != NULL && (((uintptr_t)h1) & 16383u) == 0);
	void *srv_h1 = drv.last_slab_cpu;
	const uint32_t h1_slab = drv.last_slab_id;

	/* Zero-copy check: client writes are immediately visible in server's slab mapping! */
	uint32_t *w1 = (uint32_t *)h1;
	w1[0] = 0xDEADBEEFu;
	w1[1024] = 0xCAFEBABEu;
	assert(((const uint32_t *)srv_h1)[0] == 0xDEADBEEFu);
	assert(((const uint32_t *)srv_h1)[1024] == 0xCAFEBABEu);

	/* Second allocation from the same backing slab (tests cached slab_id without re-sending fd) */
	assert(cudaHostAlloc(&h2, 16384u, cudaHostAllocMapped) == cudaSuccess);
	assert(h2 != NULL && (((uintptr_t)h2) & 16383u) == 0 && h2 != h1);

	CUdeviceptr dp1 = 0, dp1_off = 0;
	assert(cuMemHostGetDevicePointer_v2(&dp1, h1, 0) == CUDA_SUCCESS && dp1 != 0);
	assert(cuMemHostGetDevicePointer_v2(&dp1_off, (uint8_t *)h1 + 4096u, 0) == CUDA_SUCCESS);
	assert(dp1_off == dp1 + 4096u);

	void *rt_dp2 = NULL;
	assert(cudaHostGetDevicePointer(&rt_dp2, h2, 0) == cudaSuccess && rt_dp2 != NULL);

	/* Device ops (memset/dtod) accept client-owned pinned slab GPU VAs. */
	assert(cuMemsetD8_v2(dp1, 0x5Au, 4096u) == CUDA_SUCCESS);
	assert(cuMemcpyDtoD_v2((CUdeviceptr)(uintptr_t)rt_dp2, dp1, 4096u) == CUDA_SUCCESS);

	/* Telemetry reports live slab pool usage. */
	struct macnv_telemetry_resp tel;
	assert(macnv_wire_query_telemetry(sock_path, &tel) == 0);
	assert(tel.slab_pool_bytes == 256u * 1024u);
	assert(tel.slab_used_bytes == 49152u);

	/* Raw client tests: SLAB_INFO, foreign-handle refusal, crash-disconnect cleanup. */
	int raw_fd = -1;
	assert(macnv_wire_connect(sock_path, &raw_fd) == 0);
	struct macnv_slab_info_resp sinfo;
	int32_t st = 0;
	assert(macnv_wire_slab_info(raw_fd, 1, &sinfo, &st) == 0 && st == 0);
	assert(sinfo.pool_bytes == 256u * 1024u && sinfo.used_bytes == 49152u &&
	       sinfo.nslabs == 1u);

	/* Allocate on raw_fd and drop the connection without freeing -> daemon must reclaim it!
	 * The raw connection is a different client, so it gets its own slab and fd. */
	struct macnv_slab_alloc_resp rresp;
	int rfd = -1;
	uint64_t rtotal = 0;
	assert(macnv_wire_slab_alloc(raw_fd, 2, 65536u, 0, &rresp, &rfd, &rtotal, &st) == 0 &&
	       st == 0);
	assert(rfd >= 0 && rtotal == 256u * 1024u && rresp.alloc_size == 65536u);
	assert(rresp.slab_id != h1_slab);
	close(rfd);

	/* Second alloc on raw_fd from same slab_id must NOT attach an fd! */
	struct macnv_slab_alloc_resp rresp2;
	int rfd2 = 99;
	uint64_t rtotal2 = 99;
	assert(macnv_wire_slab_alloc(raw_fd, 3, 16384u, 0, &rresp2, &rfd2, &rtotal2, &st) == 0 &&
	       st == 0);
	assert(rfd2 == -1 && rtotal2 == 0 && rresp2.slab_id == rresp.slab_id);

	/* Drop raw_fd abruptly without freeing rresp or rresp2. */
	close(raw_fd);

	/* Free h1 and h2 cleanly via CUDA APIs. */
	assert(cuMemFreeHost(h1) == CUDA_SUCCESS);
	assert(cudaFreeHost(h2) == cudaSuccess);

	/* Wait briefly for server poll loop to process raw_fd EOF and reclaim its 2 slabs. */
	for (int tries = 0; tries < 50; ++tries) {
		assert(macnv_wire_query_telemetry(sock_path, &tel) == 0);
		if (tel.slab_used_bytes == 0)
			break;
		usleep(10000);
	}
	assert(tel.slab_used_bytes == 0);
	assert(drv.slab_alloc_calls == 4u && drv.slab_free_calls == 4u);

	/* Pool exhausted (both slabs exist, the 1 MiB request fits neither): plain host memory
	 * falls back to pageable memory, mapped host memory reports out of memory. */
	void *h3 = NULL, *h4 = NULL;
	assert(cuMemHostAlloc(&h3, 1u << 20, 0) == CUDA_SUCCESS);
	assert(h3 != NULL && (((uintptr_t)h3) & 16383u) == 0);
	memset(h3, 0x3C, 1u << 20);
	CUdeviceptr dp3 = 0;
	assert(cuMemHostGetDevicePointer_v2(&dp3, h3, 0) == CUDA_ERROR_NOT_SUPPORTED);
	assert(cuMemHostAlloc(&h4, 1u << 20, CU_MEMHOSTALLOC_DEVICEMAP) ==
	       CUDA_ERROR_OUT_OF_MEMORY);
	assert(h4 == NULL);
	assert(cuMemFreeHost(h3) == CUDA_SUCCESS);
	assert(drv.slab_alloc_calls == 4u);

	/* 2. Power GET / SET over Wire v2 */
	struct macnv_power_state_resp pstate;
	assert(macnv_wire_power_get(sock_path, &pstate, &st) == 0 && st == 0);
	assert(pstate.power_now_mw == 123456u);
	assert(pstate.power_limit_current_mw == 350000u);
	assert(pstate.power_limit_min_mw == 100000u && pstate.power_limit_max_mw == 420000u);

	/* Over-default without flag must return -MACNV_LX_EPERM. */
	struct macnv_power_set_req preq;
	memset(&preq, 0, sizeof(preq));
	preq.set_mask = MACNV_POWER_FIELD_POWER_LIMIT;
	preq.power_limit_mw = 400000u;
	assert(macnv_wire_power_set(sock_path, &preq, &pstate, &st) == 0 && st == -MACNV_LX_EPERM);

	/* In-range limit with PERSIST succeeds and saves power.json. */
	preq.power_limit_mw = 280000u;
	preq.flags = MACNV_POWER_SET_FLAG_PERSIST;
	assert(macnv_wire_power_set(sock_path, &preq, &pstate, &st) == 0 && st == 0);
	assert(pstate.power_limit_current_mw == 280000u);
	assert(pstate.persist_err == 0);
	assert((pstate.persisted_mask & MACNV_POWER_FIELD_POWER_LIMIT) != 0);

	/* Reset restores default and deletes persisted field. */
	memset(&preq, 0, sizeof(preq));
	preq.reset_mask = MACNV_POWER_FIELD_POWER_LIMIT;
	preq.flags = MACNV_POWER_SET_FLAG_PERSIST;
	assert(macnv_wire_power_set(sock_path, &preq, &pstate, &st) == 0 && st == 0);
	assert(pstate.power_limit_current_mw == 350000u);
	assert(pstate.persisted_mask == 0);

	/* Shutdown server cleanly. */
	uint8_t b = 1;
	assert(write(stop_pipe[1], &b, 1) == 1);
	assert(pthread_join(tid, NULL) == 0);
	close(stop_pipe[1]);
	close(stop_pipe[0]);

	macnvd_server_destroy(srv);
	macnvd_cuda_set_power(dev, NULL);
	macnvd_power_destroy(pwr);
	macnvd_cuda_destroy(dev);

	unlink(pwr_path);
	unlink(lock_path);
	unlink(sock_path);
	rmdir(tmpdir);
	printf("test_macnv_slabs_e2e: PASS\n");
	return 0;
}
