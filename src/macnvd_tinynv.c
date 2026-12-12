/*
 * macnv: macnvd_tinynv.c
 *
 * libtinynv adapter for struct macnvd_ops. Firmware is resolved with macnv_firmware_resolve(),
 * the GPU is reached through the NVIDIA-safe macnv_pci_open_tinygpu(), and the opened PCI
 * backend is handed to tinynv_init_with_pci() (libtinynv then owns and closes it).
 */

#include "macnvd_tinynv.h"

#include "fw.h"
#include "macnv_firmware.h"
#include "macnv_pci.h"
#include "macnv_slab_pool.h"
#include "tinynv.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* libtinynv drives one process-wide device, so adapter state is a singleton. */
static struct {
	tinynv_device_t dev;
	char fw_root
		[PATH_MAX]; /* tinynv_fw_set_root() keeps the pointer: must outlive the device */
	/* Client-exportable MACNV_OP_SLAB_* pool; libtinynv DMA uses the separate internal pool. */
	struct macnv_slab_pool *client_pool;
} g_tnv;

/* ------------------------------------------------------------------------- */
/* Error mapping                                                             */
/* ------------------------------------------------------------------------- */

static int status_to_lx(tinynv_status_t st)
{
	switch (st) {
	case TINYNV_OK:
		return 0;
	case TINYNV_ERR_NODEV:
		return -MACNV_LX_ENODEV;
	case TINYNV_ERR_OOM:
		return -MACNV_LX_ENOMEM;
	case TINYNV_ERR_INVALID:
		return -MACNV_LX_EINVAL;
	case TINYNV_ERR_UNSUPPORTED:
		return -MACNV_LX_EOPNOTSUPP;
	case TINYNV_ERR_NOT_READY:
		return -MACNV_LX_EAGAIN;
	case TINYNV_ERR_LAUNCH:
	case TINYNV_ERR_DRIVER:
		return -MACNV_LX_EIO;
	}
	return -MACNV_LX_EIO;
}

/* Host (macOS/Linux) negated errno from the macnv_* helpers to the wire's Linux errno. */
static int host_errno_to_lx(int rc)
{
	if (rc >= 0)
		return 0;
	switch (-rc) {
	case ENOENT:
		return -MACNV_LX_ENOENT;
	case EINVAL:
		return -MACNV_LX_EINVAL;
	case ENODEV:
		return -MACNV_LX_ENODEV;
	case ENOMEM:
		return -MACNV_LX_ENOMEM;
	case EACCES:
		return -MACNV_LX_EACCES;
	case EPERM:
		return -MACNV_LX_EPERM;
	case EBUSY:
		return -MACNV_LX_EBUSY;
	case ENAMETOOLONG:
		return -MACNV_LX_ENAMETOOLONG;
	case ETIMEDOUT:
		return -MACNV_LX_ETIMEDOUT;
	case ECONNREFUSED:
		return -MACNV_LX_ECONNREFUSED;
	case EPIPE:
		return -MACNV_LX_EPIPE;
	default:
		return -MACNV_LX_EIO;
	}
}

/* ------------------------------------------------------------------------- */
/* Lifecycle                                                                 */
/* ------------------------------------------------------------------------- */

static void default_tinygpu_sock(char *buf, size_t sz)
{
	const char *env = getenv("TINYNV_SOCKET");
	const char *tmp;

	if (env && env[0]) {
		snprintf(buf, sz, "%s", env);
		return;
	}
	tmp = getenv("TMPDIR");
	if (tmp && tmp[0]) {
		size_t n = strlen(tmp);

		snprintf(buf, sz, tmp[n - 1u] == '/' ? "%stinygpu.sock" : "%s/tinygpu.sock", tmp);
		return;
	}
	snprintf(buf, sz, "/tmp/tinygpu.sock");
}

static int tnv_init(void *ctx, const struct macnvd_cuda_config *cfg,
                    struct macnv_cuda_info_resp *info_out, char *chip_name_out, size_t chip_sz)
{
	struct macnv_tinygpu_selected sel;
	tinynv_device_props_t props;
	tinynv_status_t st;
	tinynv_pci_t pci;
	char sock[PATH_MAX];
	const char *sock_path;
	size_t n;
	int rc;

	(void)ctx;
	memset(&sel, 0, sizeof(sel));
	memset(&pci, 0, sizeof(pci));

	rc = macnv_firmware_resolve(cfg ? cfg->firmware_dir : NULL, cfg ? cfg->exe_path : NULL,
	                            g_tnv.fw_root, sizeof(g_tnv.fw_root));
	if (rc != 0) {
		fprintf(stderr,
		        "[macnvd] NVIDIA GSP firmware not found (%s); set MACNV_FW_DIR or "
		        "pass --firmware-dir\n",
		        strerror(-rc));
		return host_errno_to_lx(rc);
	}
	tinynv_fw_set_root(g_tnv.fw_root);
	fprintf(stderr, "[macnvd] firmware root: %s\n", g_tnv.fw_root);
	(void)setenv("TINYNV_GRAPH_RESIDENT", "1", 0);

	if (cfg && cfg->tinygpu_sock && cfg->tinygpu_sock[0])
		sock_path = cfg->tinygpu_sock;
	else {
		default_tinygpu_sock(sock, sizeof(sock));
		sock_path = sock;
	}
	/* Daemon-private libtinynv DMA (GSP queues, boot memory, sensors, copy staging). */
	struct macnv_slab_pool_config icfg;
	memset(&icfg, 0, sizeof(icfg));
	icfg.initial_slabs = 2u;
	icfg.max_slabs = 8u;
	icfg.slab_size_bytes = 64u * 1024u * 1024u;
	icfg.page_size = MACNV_SLAB_PAGE_SIZE;
	icfg.verbose = true;

	/* Client-exportable pinned host memory (--slabs / --max-slabs / --slab-mib). */
	struct macnv_slab_pool_config ccfg;
	memset(&ccfg, 0, sizeof(ccfg));
	ccfg.initial_slabs = (cfg && cfg->slab_initial_slabs) ? cfg->slab_initial_slabs : 2u;
	ccfg.max_slabs = (cfg && cfg->slab_max_slabs) ? cfg->slab_max_slabs : 8u;
	if (ccfg.max_slabs < ccfg.initial_slabs)
		ccfg.max_slabs = ccfg.initial_slabs;
	ccfg.slab_size_bytes =
		(cfg && cfg->slab_size_bytes) ? cfg->slab_size_bytes : (64u * 1024u * 1024u);
	ccfg.max_slabs_per_owner = cfg ? cfg->slab_max_per_client : 0u;
	ccfg.page_size = MACNV_SLAB_PAGE_SIZE;
	ccfg.verbose = true;

	rc = macnv_pci_open_tinygpu_with_slabs(sock_path, cfg ? cfg->device_spec : NULL, &icfg,
	                                       &ccfg, &sel, &pci);
	if (rc != 0) {
		fprintf(stderr, "[macnvd] TinyGPU open failed on %s: %s\n", sock_path,
		        tinynv_last_error());
		return host_errno_to_lx(rc);
	}
	g_tnv.client_pool = macnv_pci_get_client_slab_pool(&pci);

	st = tinynv_init_with_pci(&pci);
	if (st != TINYNV_OK) {
		fprintf(stderr, "[macnvd] tinynv_init_with_pci failed: %s\n", tinynv_last_error());
		g_tnv.client_pool = NULL;
		if (pci.close)
			pci.close(&pci);
		return status_to_lx(st);
	}

	/* Resident graph replay is what GRAPH_* needs; an explicit environment setting wins. */
	(void)setenv("TINYNV_GRAPH_RESIDENT", "1", 0);

	st = tinynv_device_get(&g_tnv.dev, 0);
	if (st == TINYNV_OK)
		st = tinynv_device_props(g_tnv.dev, &props); /* boots the GPU */
	if (st != TINYNV_OK) {
		fprintf(stderr, "[macnvd] GPU bring-up failed: %s\n", tinynv_last_error());
		tinynv_shutdown();
		g_tnv.dev = NULL;
		return status_to_lx(st);
	}

	memset(info_out, 0, sizeof(*info_out));
	info_out->vendor_id = sel.vendor_id;
	info_out->device_id = sel.device_id;
	info_out->revision_id = sel.revision_id;

	/* The props name is "<chip> (sm_NN)"; the silicon name is its first word. */
	n = strcspn(props.name, " ");
	if (chip_sz > 0) {
		if (n >= chip_sz)
			n = chip_sz - 1u;
		memcpy(chip_name_out, props.name, n);
		chip_name_out[n] = '\0';
	}
	return 0;
}

static void tnv_shutdown(void *ctx)
{
	(void)ctx;
	g_tnv.dev = NULL;
	g_tnv.client_pool = NULL;
	tinynv_shutdown();
}

static int tnv_get_props(void *ctx, struct macnv_cuda_info_resp *out)
{
	tinynv_device_props_t p;
	tinynv_status_t st = tinynv_device_props(g_tnv.dev, &p);

	(void)ctx;
	if (st != TINYNV_OK) {
		fprintf(stderr, "[macnvd] tinynv_device_props failed: %s\n", tinynv_last_error());
		return status_to_lx(st);
	}
	memset(out, 0, sizeof(*out));
	out->cc_major = (uint32_t)(p.cc_major > 0 ? p.cc_major : 0);
	out->cc_minor = (uint32_t)(p.cc_minor > 0 ? p.cc_minor : 0);
	out->sm_count = (uint32_t)(p.sm_count > 0 ? p.sm_count : 0);
	out->warp_size = (uint32_t)(p.warp_size > 0 ? p.warp_size : 32);
	out->max_threads_per_block =
		(uint32_t)(p.max_threads_per_block > 0 ? p.max_threads_per_block : 1024);
	out->max_shared_per_block =
		(uint32_t)(p.max_shared_per_block > 0 ? p.max_shared_per_block : 49152);
	out->max_shared_per_sm = (uint32_t)(p.max_shared_per_sm > 0 ? p.max_shared_per_sm : 0);
	out->total_mem = (uint64_t)p.total_mem;
	snprintf(out->name, sizeof(out->name), "%s", p.name);
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Memory                                                                    */
/* ------------------------------------------------------------------------- */

static int tnv_mem_info(void *ctx, uint64_t *free_bytes, uint64_t *total_bytes)
{
	(void)ctx;
	return status_to_lx(tinynv_mem_info(g_tnv.dev, free_bytes, total_bytes));
}

static int tnv_malloc_dev(void *ctx, size_t nbytes, uint64_t *devptr_out)
{
	tinynv_devptr_t dp = 0;
	tinynv_status_t st = tinynv_malloc(g_tnv.dev, nbytes, &dp);

	(void)ctx;
	if (st == TINYNV_OK)
		*devptr_out = (uint64_t)dp;
	return status_to_lx(st);
}

static int tnv_free_dev(void *ctx, uint64_t devptr)
{
	(void)ctx;
	return status_to_lx(tinynv_free(g_tnv.dev, (tinynv_devptr_t)devptr));
}

static int tnv_memcpy_htod(void *ctx, void *stream, uint64_t dst, const void *src, size_t nbytes)
{
	(void)ctx;
	return status_to_lx(
		tinynv_memcpy_htod((tinynv_stream_t)stream, (tinynv_devptr_t)dst, src, nbytes));
}

static int tnv_memcpy_dtoh(void *ctx, void *stream, void *dst, uint64_t src, size_t nbytes)
{
	(void)ctx;
	return status_to_lx(
		tinynv_memcpy_dtoh((tinynv_stream_t)stream, dst, (tinynv_devptr_t)src, nbytes));
}

static int tnv_memcpy_dtod(void *ctx, void *stream, uint64_t dst, uint64_t src, size_t nbytes)
{
	(void)ctx;
	return status_to_lx(tinynv_memcpy_dtod((tinynv_stream_t)stream, (tinynv_devptr_t)dst,
	                                       (tinynv_devptr_t)src, nbytes));
}

static int tnv_memset_dev(void *ctx, void *stream, uint64_t dst, uint32_t value, size_t nbytes)
{
	(void)ctx;
	return status_to_lx(
		tinynv_memset((tinynv_stream_t)stream, (tinynv_devptr_t)dst, (int)value, nbytes));
}

/* ------------------------------------------------------------------------- */
/* Modules and kernels                                                       */
/* ------------------------------------------------------------------------- */

static int tnv_module_load(void *ctx, const void *image, size_t len, void **mod_out)
{
	tinynv_module_t m = NULL;
	tinynv_status_t st = tinynv_module_load(g_tnv.dev, image, len, &m);

	(void)ctx;
	if (st == TINYNV_OK)
		*mod_out = m;
	return status_to_lx(st);
}

static int tnv_module_unload(void *ctx, void *mod)
{
	(void)ctx;
	return status_to_lx(tinynv_module_unload((tinynv_module_t)mod));
}

static int tnv_get_kernel(void *ctx, void *mod, const char *name, void **kernel_out,
                          struct macnv_cuda_get_kernel_resp *info_out)
{
	tinynv_kernel_t k = NULL;
	tinynv_kernel_info_t ki;
	tinynv_status_t st = tinynv_get_kernel((tinynv_module_t)mod, name, &k);

	(void)ctx;
	if (st != TINYNV_OK)
		return st == TINYNV_ERR_INVALID ? -MACNV_LX_ENOENT : status_to_lx(st);
	st = tinynv_kernel_info(k, &ki);
	if (st != TINYNV_OK) {
		tinynv_kernel_release(k);
		return status_to_lx(st);
	}
	if (ki.num_params < 0 || (uint32_t)ki.num_params > MACNV_CUDA_MAX_KERNEL_PARAMS) {
		tinynv_kernel_release(k);
		return -MACNV_LX_EINVAL;
	}

	memset(info_out, 0, sizeof(*info_out));
	info_out->num_params = (uint32_t)ki.num_params;
	info_out->param_base = (uint32_t)(ki.param_base > 0 ? ki.param_base : 0);
	info_out->regs = (uint32_t)(ki.regs > 0 ? ki.regs : 0);
	info_out->static_smem = (uint32_t)(ki.static_smem > 0 ? ki.static_smem : 0);
	info_out->max_threads = (uint32_t)(ki.max_threads > 0 ? ki.max_threads : 0);
	for (int i = 0; i < ki.num_params; i++) {
		if (ki.params[i].offset < 0 || ki.params[i].offset > UINT16_MAX ||
		    ki.params[i].size < 0 || ki.params[i].size > UINT16_MAX) {
			tinynv_kernel_release(k);
			return -MACNV_LX_EINVAL;
		}
		info_out->params[i].offset = (uint16_t)ki.params[i].offset;
		info_out->params[i].size = (uint16_t)ki.params[i].size;
	}
	*kernel_out = k;
	return 0;
}

static void tnv_kernel_release(void *ctx, void *kernel)
{
	(void)ctx;
	tinynv_kernel_release((tinynv_kernel_t)kernel);
}

static int tnv_get_global(void *ctx, void *mod, const char *name, uint64_t *devptr_out,
                          uint64_t *nbytes_out)
{
	tinynv_devptr_t addr = 0;
	size_t size = 0;
	tinynv_status_t st = tinynv_get_global((tinynv_module_t)mod, name, &addr, &size);

	(void)ctx;
	if (st != TINYNV_OK)
		return st == TINYNV_ERR_INVALID ? -MACNV_LX_ENOENT : status_to_lx(st);
	*devptr_out = (uint64_t)addr;
	*nbytes_out = (uint64_t)size;
	return 0;
}

static int tnv_launch(void *ctx, void *stream, void *kernel, uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t bx, uint32_t by, uint32_t bz, uint32_t dyn_smem, const void *params,
                      size_t params_len)
{
	(void)ctx;
	return status_to_lx(tinynv_launch((tinynv_stream_t)stream, (tinynv_kernel_t)kernel, gx, gy,
	                                  gz, bx, by, bz, dyn_smem, params, params_len));
}

/* ------------------------------------------------------------------------- */
/* Streams and events                                                        */
/* ------------------------------------------------------------------------- */

static int tnv_stream_create(void *ctx, uint32_t flags, void **stream_out)
{
	tinynv_stream_t s = NULL;
	tinynv_status_t st = tinynv_stream_create(g_tnv.dev, &s);

	(void)ctx;
	(void)flags;
	if (st == TINYNV_OK)
		*stream_out = s;
	return status_to_lx(st);
}

static int tnv_stream_destroy(void *ctx, void *stream)
{
	(void)ctx;
	return status_to_lx(tinynv_stream_destroy((tinynv_stream_t)stream));
}

/*
 * When only host-to-device data rides in the command stream there is nothing to wait for: hand
 * the batch over and return. Anything else (kernels, transfers, downloads) must run to completion.
 */
static int tnv_stream_sync(void *ctx, void *stream)
{
	tinynv_stream_t s = (tinynv_stream_t)stream;

	(void)ctx;
	if (!tinynv_stream_needs_wait(s))
		return status_to_lx(tinynv_stream_flush(s));
	return status_to_lx(tinynv_stream_sync(s));
}

static int tnv_stream_wait_event(void *ctx, void *stream, void *event)
{
	(void)ctx;
	return status_to_lx(
		tinynv_stream_wait_event((tinynv_stream_t)stream, (tinynv_event_t)event));
}

static int tnv_event_create(void *ctx, uint32_t flags, void **event_out)
{
	tinynv_event_t e = NULL;
	tinynv_status_t st = tinynv_event_create_flags(g_tnv.dev, flags, &e);

	(void)ctx;
	if (st == TINYNV_OK)
		*event_out = e;
	return status_to_lx(st);
}

static int tnv_event_destroy(void *ctx, void *event)
{
	(void)ctx;
	return status_to_lx(tinynv_event_destroy((tinynv_event_t)event));
}

static int tnv_event_record(void *ctx, void *event, void *stream)
{
	(void)ctx;
	return status_to_lx(tinynv_event_record((tinynv_event_t)event, (tinynv_stream_t)stream));
}

static int tnv_event_sync(void *ctx, void *event)
{
	(void)ctx;
	return status_to_lx(tinynv_event_sync((tinynv_event_t)event));
}

static int tnv_event_query(void *ctx, void *event, int *complete_out)
{
	(void)ctx;
	return status_to_lx(tinynv_event_query((tinynv_event_t)event, complete_out));
}

static int tnv_event_elapsed(void *ctx, void *start, void *end, uint64_t *ns_out)
{
	int64_t ns = 0;
	tinynv_status_t st =
		tinynv_event_elapsed_ns(&ns, (tinynv_event_t)start, (tinynv_event_t)end);

	(void)ctx;
	if (st == TINYNV_OK) {
		*ns_out = (uint64_t)ns;
		return 0;
	}
	if (st == TINYNV_ERR_INVALID)
		return -MACNV_LX_EBADF;
	return status_to_lx(st);
}

/* ------------------------------------------------------------------------- */
/* Graphs                                                                    */
/* ------------------------------------------------------------------------- */

static int tnv_graph_begin(void *ctx, void *stream, uint32_t mode)
{
	(void)ctx;
	(void)mode;
	return status_to_lx(tinynv_graph_begin((tinynv_stream_t)stream));
}

static int tnv_graph_end(void *ctx, void *stream, void **graph_out)
{
	tinynv_graph_t g = NULL;
	tinynv_status_t st = tinynv_graph_end_noreplay((tinynv_stream_t)stream, &g);

	(void)ctx;
	if (st == TINYNV_OK)
		*graph_out = g;
	return status_to_lx(st);
}

static int tnv_graph_launch(void *ctx, void *stream, void *graph)
{
	(void)ctx;
	return status_to_lx(tinynv_graph_launch((tinynv_stream_t)stream, (tinynv_graph_t)graph));
}

static int tnv_graph_destroy(void *ctx, void *stream, void *graph)
{
	(void)ctx;
	tinynv_graph_free((tinynv_stream_t)stream, (tinynv_graph_t)graph);
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Sensors                                                                   */
/* ------------------------------------------------------------------------- */

static int tnv_sensors(void *ctx, struct macnv_driver_sensors *out)
{
	tinynv_sensors_t s;
	tinynv_status_t st = tinynv_sensors(g_tnv.dev, &s);

	(void)ctx;
	if (st != TINYNV_OK)
		return status_to_lx(st);
	memset(out, 0, sizeof(*out));
	out->gpu_temp_ok = s.gpu_temp_ok != 0;
	out->mem_temp_ok = s.mem_temp_ok != 0;
	out->power_ok = s.power_ok != 0;
	out->limit_ok = s.limit_ok != 0;
	out->clock_ok = s.clock_ok != 0;
	out->util_ok = s.util_ok != 0;
	out->pstate_ok = s.pstate_ok != 0;
	out->throttle_ok = s.throttle_ok != 0;
	out->gpu_temp_c = s.gpu_temp_c;
	out->mem_temp_c = s.mem_temp_c;
	out->gpu_power_mw = s.gpu_power_mw;
	out->mem_power_mw = s.mem_power_mw;
	out->power_limit_mw = s.power_limit_mw;
	out->graphics_mhz = s.graphics_mhz;
	out->memory_mhz = s.memory_mhz;
	out->video_mhz = s.video_mhz;
	out->sm_mhz = s.sm_mhz;
	out->gpu_busy_pct = s.gpu_busy_pct;
	out->mem_busy_pct = s.mem_busy_pct;
	out->pstate = s.pstate;
	out->throttle = s.throttle;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Pinned DART slabs                                                         */
/* ------------------------------------------------------------------------- */

struct tnv_slab_rec {
	void *cpu_addr;
	uint64_t devptr;
};

static int tnv_slab_alloc(void *ctx, uint64_t owner_id, int32_t peer_pid, size_t nbytes,
                          uint32_t flags, struct macnv_driver_slab_alloc *out)
{
	struct macnv_slab_alloc_info info;
	uint64_t *pages = NULL;
	size_t npages, got = 0;
	tinynv_devptr_t gpu_va = 0;
	struct tnv_slab_rec *rec;
	tinynv_status_t st;

	(void)ctx;
	(void)flags;
	if (!g_tnv.client_pool || !g_tnv.dev || !out)
		return -MACNV_LX_ENODEV;
	if (macnv_slab_pool_alloc_owned(g_tnv.client_pool, owner_id, peer_pid, nbytes, &info) != 0)
		return -MACNV_LX_ENOMEM;

	npages = info.alloc_size / MACNV_SLAB_MMU_PAGE_SIZE;
	pages = (uint64_t *)calloc(npages, sizeof(*pages));
	if (!pages) {
		(void)macnv_slab_pool_free(g_tnv.client_pool, info.cpu_addr);
		return -MACNV_LX_ENOMEM;
	}
	if (macnv_slab_pool_expand_4k_pages(g_tnv.client_pool, info.slab_id, info.slab_offset,
	                                    info.alloc_size, pages, npages, &got) != 0 ||
	    got != npages) {
		free(pages);
		(void)macnv_slab_pool_free(g_tnv.client_pool, info.cpu_addr);
		return -MACNV_LX_EIO;
	}

	st = tinynv_map_host_dma(g_tnv.dev, pages, npages, &gpu_va);
	free(pages);
	if (st != TINYNV_OK) {
		(void)macnv_slab_pool_free(g_tnv.client_pool, info.cpu_addr);
		return status_to_lx(st);
	}

	rec = (struct tnv_slab_rec *)calloc(1, sizeof(*rec));
	if (!rec) {
		/* A failed unmap may leave the pages GPU-visible: never reuse them. */
		if (tinynv_unmap_host_dma(g_tnv.dev, gpu_va) == TINYNV_OK)
			(void)macnv_slab_pool_free(g_tnv.client_pool, info.cpu_addr);
		return -MACNV_LX_ENOMEM;
	}
	rec->cpu_addr = info.cpu_addr;
	rec->devptr = (uint64_t)gpu_va;

	out->drv_handle = rec;
	out->slab_id = info.slab_id;
	out->shm_fd = info.shm_fd;
	out->slab_total_size = (uint64_t)info.slab_total_size;
	out->slab_offset = info.slab_offset;
	out->alloc_size = (uint64_t)info.alloc_size;
	out->devptr = (uint64_t)gpu_va;
	return 0;
}

/*
 * Always consumes drv_handle. When the GPU unmap fails the pages may still be mapped in the GPU
 * MMU, so the slice is quarantined (never returned to the pool) instead of being reused.
 */
static int tnv_slab_free(void *ctx, void *drv_handle)
{
	struct tnv_slab_rec *rec = (struct tnv_slab_rec *)drv_handle;
	int rc = 0;

	(void)ctx;
	if (!rec)
		return 0;
	if (g_tnv.dev && rec->devptr != 0) {
		tinynv_status_t st = tinynv_unmap_host_dma(g_tnv.dev, (tinynv_devptr_t)rec->devptr);
		if (st != TINYNV_OK) {
			rc = status_to_lx(st);
			fprintf(stderr,
			        "[macnvd] pinned slab unmap of GPU VA 0x%llx failed (%s); "
			        "quarantining its host pages\n",
			        (unsigned long long)rec->devptr, tinynv_last_error());
		}
	}
	if (rc == 0 && g_tnv.client_pool && rec->cpu_addr)
		(void)macnv_slab_pool_free(g_tnv.client_pool, rec->cpu_addr);
	free(rec);
	return rc;
}

static void tnv_slab_release_owner(void *ctx, uint64_t owner_id)
{
	(void)ctx;
	macnv_slab_pool_release_owner(g_tnv.client_pool, owner_id);
}

static void tnv_slab_retain_owner(void *ctx, uint64_t owner_id, int32_t pid)
{
	(void)ctx;
	(void)macnv_slab_pool_retain_owner(g_tnv.client_pool, owner_id, pid);
}

static void tnv_slab_release_retained(void *ctx, int32_t pid)
{
	(void)ctx;
	(void)macnv_slab_pool_release_retained(g_tnv.client_pool, pid);
}

static int tnv_slab_info(void *ctx, uint64_t *pool_bytes, uint64_t *used_bytes, uint32_t *nslabs)
{
	struct macnv_slab_pool_stats st;

	(void)ctx;
	if (!g_tnv.client_pool)
		return -MACNV_LX_EOPNOTSUPP;
	macnv_slab_pool_get_stats(g_tnv.client_pool, &st);
	if (pool_bytes)
		*pool_bytes = st.pool_bytes;
	if (used_bytes)
		*used_bytes = st.used_bytes;
	if (nslabs)
		*nslabs = (uint32_t)st.slab_count;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Power hardware backend (RUSD read-only on GSP-RM 570.144 MIT headers)     */
/* ------------------------------------------------------------------------- */

static int tnv_pwr_get_now(void *ctx, uint32_t *mw_out)
{
	tinynv_sensors_t s;
	tinynv_status_t st;

	(void)ctx;
	if (!g_tnv.dev || !mw_out)
		return -MACNV_LX_ENODEV;
	st = tinynv_sensors(g_tnv.dev, &s);
	if (st != TINYNV_OK)
		return status_to_lx(st);
	if (!s.power_ok)
		return -MACNV_LX_EOPNOTSUPP;
	*mw_out = s.gpu_power_mw;
	return 0;
}

static int tnv_pwr_get_limits(void *ctx, struct macnv_power_limits_hw *out)
{
	tinynv_power_limits_t lim;
	tinynv_status_t st;

	(void)ctx;
	if (!g_tnv.dev || !out)
		return -MACNV_LX_ENODEV;
	memset(out, 0, sizeof(*out));
	st = tinynv_power_limits_get(g_tnv.dev, &lim);
	if (st != TINYNV_OK)
		return status_to_lx(st);
	out->readable = lim.readable != 0;
	out->writable = lim.writable != 0;
	out->current_mw = lim.current_mw;
	out->default_mw = lim.default_mw;
	out->min_mw = lim.min_mw;
	out->max_mw = lim.max_mw;
	return 0;
}

static int tnv_pwr_get_fan(void *ctx, bool *rpm_ok, uint32_t *rpm, bool *pwm_ok, uint32_t *pwm_pct)
{
	(void)ctx;
	if (rpm_ok)
		*rpm_ok = false;
	if (rpm)
		*rpm = 0;
	if (pwm_ok)
		*pwm_ok = false;
	if (pwm_pct)
		*pwm_pct = 0;
	return 0;
}

static const struct macnv_power_hw_ops g_tinynv_power_hw_ops = {
	.get_power_now = tnv_pwr_get_now,
	.get_power_limits = tnv_pwr_get_limits,
	.set_power_limit = NULL,
	.get_fan = tnv_pwr_get_fan,
	.set_fan_pwm = NULL,
};

const struct macnv_power_hw_ops *macnvd_tinynv_power_hw_ops(void)
{
	return &g_tinynv_power_hw_ops;
}

/* Event timing uses libtinynv's hardware GPU semaphore timestamp pool. */
static const struct macnvd_ops g_tinynv_ops = {
	.ctx = &g_tnv,
	.init = tnv_init,
	.shutdown = tnv_shutdown,
	.get_props = tnv_get_props,
	.mem_info = tnv_mem_info,
	.malloc_dev = tnv_malloc_dev,
	.free_dev = tnv_free_dev,
	.memcpy_htod = tnv_memcpy_htod,
	.memcpy_dtoh = tnv_memcpy_dtoh,
	.memcpy_dtod = tnv_memcpy_dtod,
	.memset_dev = tnv_memset_dev,
	.module_load = tnv_module_load,
	.module_unload = tnv_module_unload,
	.get_kernel = tnv_get_kernel,
	.get_global = tnv_get_global,
	.kernel_release = tnv_kernel_release,
	.launch = tnv_launch,
	.stream_create = tnv_stream_create,
	.stream_destroy = tnv_stream_destroy,
	.stream_sync = tnv_stream_sync,
	.stream_wait_event = tnv_stream_wait_event,
	.event_create = tnv_event_create,
	.event_destroy = tnv_event_destroy,
	.event_record = tnv_event_record,
	.event_sync = tnv_event_sync,
	.event_query = tnv_event_query,
	.event_elapsed = tnv_event_elapsed,
	.graph_begin = tnv_graph_begin,
	.graph_end = tnv_graph_end,
	.graph_launch = tnv_graph_launch,
	.graph_destroy = tnv_graph_destroy,
	.sensors = tnv_sensors,
	.slab_alloc = tnv_slab_alloc,
	.slab_free = tnv_slab_free,
	.slab_release_owner = tnv_slab_release_owner,
	.slab_retain_owner = tnv_slab_retain_owner,
	.slab_release_retained = tnv_slab_release_retained,
	.slab_info = tnv_slab_info,
};

const struct macnvd_ops *macnvd_tinynv_ops(void)
{
	return &g_tinynv_ops;
}
