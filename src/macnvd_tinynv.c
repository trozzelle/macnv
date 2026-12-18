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
#include "macnvd_gaming.h"
#include "tinynv.h"

#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* libtinynv drives one process-wide device, so adapter state is a singleton. */
static struct {
	tinynv_device_t dev;
	struct macnv_vk_info_resp vk_info;
	char fw_root
		[PATH_MAX]; /* tinynv_fw_set_root() keeps the pointer: must outlive the device */
	/* Client-exportable MACNV_OP_SLAB_* pool; libtinynv DMA uses the separate internal pool. */
	struct macnv_slab_pool *client_pool;
	uint64_t client_slab_size_bytes;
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
	case EAGAIN:
#if defined(EWOULDBLOCK) && EWOULDBLOCK != EAGAIN
	case EWOULDBLOCK:
#endif
		return -MACNV_LX_EAGAIN;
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

static int tnv_init(void *ctx, const struct macnvd_cuda_config *cfg,
                    struct macnv_cuda_info_resp *info_out, char *chip_name_out, size_t chip_sz)
{
	struct macnv_tinygpu_selected sel;
	tinynv_device_props_t props;
	tinynv_status_t st;
	tinynv_pci_t pci;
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
	else
		sock_path = getenv("TINYNV_SOCKET");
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

	rc = macnv_pci_fault_breaker_check(NULL, NULL);
	if (rc != 0) {
		fprintf(stderr, "[macnvd] %s\n", tinynv_last_error());
		return host_errno_to_lx(rc);
	}

	rc = macnv_pci_open_tinygpu_with_slabs(sock_path, cfg ? cfg->device_spec : NULL, &icfg,
	                                       &ccfg, &sel, &pci);
	if (rc != 0) {
		fprintf(stderr, "[macnvd] TinyGPU open failed on %s: %s\n",
		        sock_path && sock_path[0] ? sock_path : "private server",
		        tinynv_last_error());
		return host_errno_to_lx(rc);
	}
	g_tnv.client_pool = macnv_pci_get_client_slab_pool(&pci);
	g_tnv.client_slab_size_bytes = ccfg.slab_size_bytes;

	st = tinynv_init_with_pci(&pci);
	if (st != TINYNV_OK) {
		fprintf(stderr, "[macnvd] tinynv_init_with_pci failed: %s\n", tinynv_last_error());
		(void)macnv_pci_fault_breaker_record(NULL, "macnvd-init");
		g_tnv.client_pool = NULL;
		if (pci.close)
			pci.close(&pci);
		return status_to_lx(st);
	}

	/* Resident graph replay is what GRAPH_* needs; an explicit environment setting wins. */
	(void)setenv("TINYNV_GRAPH_RESIDENT", "1", 0);

	st = tinynv_device_get(&g_tnv.dev, 0);
	if (st == TINYNV_OK) {
		/* The first props call boots the GPU and libtinynv installs its own
		 * teardown handlers. Queue stops until the daemon's self-pipe handlers
		 * are restored; never tear down the GPU from inside a boot operation. */
		sigset_t stops, previous;
		struct sigaction on_int, on_term, on_hup;
		sigemptyset(&stops);
		sigaddset(&stops, SIGINT);
		sigaddset(&stops, SIGTERM);
		sigaddset(&stops, SIGHUP);
		sigaction(SIGINT, NULL, &on_int);
		sigaction(SIGTERM, NULL, &on_term);
		sigaction(SIGHUP, NULL, &on_hup);
		sigprocmask(SIG_BLOCK, &stops, &previous);
		st = tinynv_device_props(g_tnv.dev, &props);
		sigaction(SIGINT, &on_int, NULL);
		sigaction(SIGTERM, &on_term, NULL);
		sigaction(SIGHUP, &on_hup, NULL);
		sigprocmask(SIG_SETMASK, &previous, NULL);
	}
	if (st != TINYNV_OK) {
		struct macnv_pci_transport_state ts;
		fprintf(stderr, "[macnvd] GPU bring-up failed: %s\n", tinynv_last_error());
		if (macnv_pci_get_transport_state(&pci, &ts) && ts.failed)
			fprintf(stderr, "[macnvd] TinyGPU transport failed (%s)\n", ts.detail);
		(void)macnv_pci_fault_breaker_record(NULL, "macnvd-bringup");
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
	memset(&g_tnv.vk_info, 0, sizeof(g_tnv.vk_info));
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

static void tnv_dump_diagnostics(void *ctx)
{
	(void)ctx;
	if (g_tnv.client_pool)
		macnv_slab_pool_dump_diagnostics(g_tnv.client_pool);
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
	.dump_diagnostics = tnv_dump_diagnostics,
};

const struct macnvd_ops *macnvd_tinynv_ops(void)
{
	return &g_tinynv_ops;
}

/* ------------------------------------------------------------------------- */
/* Vulkan                                                                    */
/* ------------------------------------------------------------------------- */

MACNV_STATIC_ASSERT(MACNV_VK_ENGINE_COPY == TINYNV_VK_ENGINE_COPY &&
                            MACNV_VK_ENGINE_2D == TINYNV_VK_ENGINE_2D &&
                            MACNV_VK_ENGINE_3D == TINYNV_VK_ENGINE_3D &&
                            MACNV_VK_ENGINE_M2MF == TINYNV_VK_ENGINE_M2MF &&
                            MACNV_VK_ENGINE_COMPUTE == TINYNV_VK_ENGINE_COMPUTE &&
                            MACNV_VK_ENGINE_ALL == TINYNV_VK_ENGINE_ALL,
                    "wire and libtinynv engine bits must agree");
MACNV_STATIC_ASSERT(MACNV_VK_PUSH_NO_PREFETCH == TINYNV_VK_PUSH_NO_PREFETCH,
                    "wire and libtinynv push flags must agree");
MACNV_STATIC_ASSERT(sizeof(struct macnvd_vk_mirror_copy) == sizeof(tinynv_vk_mirror_copy_t) &&
                            offsetof(struct macnvd_vk_mirror_copy, src_va) ==
                                    offsetof(tinynv_vk_mirror_copy_t, src_va) &&
                            offsetof(struct macnvd_vk_mirror_copy, dst_va) ==
                                    offsetof(tinynv_vk_mirror_copy_t, dst_va) &&
                            offsetof(struct macnvd_vk_mirror_copy, size_bytes) ==
                                    offsetof(tinynv_vk_mirror_copy_t, size_bytes),
                    "macnvd and libtinynv mirror copy structs must match");

/* A VM and the client-pool slice its semaphore page lives in. */
struct tnv_vk_vm {
	tinynv_vk_vm_handle_t vm;
	void *sem_cpu;
};

/* A GART BO: a client-pool slice, mapped into a VM only by VK_VM_BIND. */
struct tnv_vk_gart {
	void *cpu;
	uint32_t slab_id;
	uint64_t slab_offset;
	uint64_t size;
};

/* Submit arrays in libtinynv's types; the daemon serves one request at a time. */
static struct {
	tinynv_vk_sem_op_t waits[MACNV_VK_MAX_SYNC_OPS];
	tinynv_vk_sem_op_t signals[MACNV_VK_MAX_SYNC_OPS];
	tinynv_vk_push_t pushes[MACNV_VK_MAX_PUSHES];
} g_vk_submit;

static void tnv_fill_gart_budget(int32_t peer_pid, struct macnv_vk_info_resp *out)
{
	if (!g_tnv.client_pool)
		return;
	struct macnv_slab_pool_stats pool_stats;
	struct macnv_slab_pid_usage pid_usage;
	struct macnv_slab_pid_usage *pid_ptr = peer_pid > 0 ? &pid_usage : NULL;
	macnv_slab_pool_get_stats_for_pid(g_tnv.client_pool, peer_pid, &pool_stats, pid_ptr);
	macnvd_gaming_compute_gart_budget(&pool_stats, pid_ptr, g_tnv.client_slab_size_bytes,
	                                  MACNV_DART_SAFE_CEILING_BYTES, &out->gart_total_bytes,
	                                  &out->gart_free_bytes);
}

static int tnv_vk_get_info(void *ctx, int32_t peer_pid, struct macnv_vk_info_resp *out)
{
	tinynv_vk_info_t vi;
	tinynv_device_props_t p;
	tinynv_status_t st;

	/* Only the allocator counters change. Sampling before CUDA waits must not
	 * add PCI configuration round trips to every synchronization. */
	if (g_tnv.vk_info.vram_total_bytes) {
		*out = g_tnv.vk_info;
		tnv_fill_gart_budget(peer_pid, out);
		return tnv_mem_info(ctx, &out->vram_free_bytes, &out->vram_total_bytes);
	}
	if ((st = tinynv_vk_get_info(g_tnv.dev, &vi)) != TINYNV_OK) {
		fprintf(stderr, "[macnvd] tinynv_vk_get_info failed: %s\n", tinynv_last_error());
		return status_to_lx(st);
	}
	memset(out, 0, sizeof(*out));
	out->pci_vendor_id = vi.pci_vendor_id;
	out->pci_device_id = vi.pci_device_id;
	out->pci_revision_id = vi.pci_revision_id;
	out->architecture = vi.architecture;
	out->implementation = vi.implementation;
	out->chipset = vi.chipset;
	out->class_gpfifo = vi.class_gpfifo;
	out->class_3d = vi.class_3d;
	out->class_compute = vi.class_compute;
	out->class_copy = vi.class_dma_copy;
	out->class_2d = vi.class_2d;
	out->class_i2m = vi.class_i2m;
	out->gpc_count = vi.gpc_count;
	out->tpc_count = vi.tpc_count;
	out->mp_per_tpc = vi.mp_per_tpc;
	out->max_warps_per_sm = vi.max_warps_per_sm;
	out->sm_version = vi.sm_version;
	out->max_push = vi.max_push;
	out->sem_slots = vi.sem_slots;
	out->caps = MACNV_VK_CAP_MIRROR_SYNC;
	out->vram_total_bytes = vi.vram_total_bytes;
	out->vram_free_bytes = vi.vram_free_bytes;
	out->va_start = vi.va_start;
	out->va_end = vi.va_end;
	out->sem_va = vi.sem_va;
	tnv_fill_gart_budget(peer_pid, out);
	snprintf(out->chip_name, sizeof(out->chip_name), "%s", vi.chip_name);
	if (tinynv_device_props(g_tnv.dev, &p) == TINYNV_OK)
		snprintf(out->device_name, sizeof(out->device_name), "%s", p.name);
	g_tnv.vk_info = *out;
	return 0;
}

static int tnv_vk_timestamp(void *ctx, uint64_t *ns_out)
{
	(void)ctx;
	*ns_out = tinynv_vk_ptimer_ns(g_tnv.dev);
	return *ns_out ? 0 : -MACNV_LX_EIO;
}

/* The 4 KiB DMA addresses of [off, off + len) of a client-pool slab, malloc()ed. */
static int tnv_vk_pages(uint32_t slab_id, uint64_t off, uint64_t len, uint64_t **pages_out,
                        size_t *npages_out)
{
	size_t npages = (size_t)(len / MACNV_SLAB_MMU_PAGE_SIZE), got = 0;
	uint64_t *pages = calloc(npages ? npages : 1u, sizeof(*pages));

	if (!pages)
		return -MACNV_LX_ENOMEM;
	if (macnv_slab_pool_expand_4k_pages(g_tnv.client_pool, slab_id, off, len, pages, npages,
	                                    &got) != 0 ||
	    got != npages) {
		free(pages);
		return -MACNV_LX_EIO;
	}
	*pages_out = pages;
	*npages_out = npages;
	return 0;
}

static int tnv_vk_vm_create(void *ctx, uint64_t owner_id, int32_t peer_pid, void **vm_out,
                            struct macnvd_vk_mem *sem_out)
{
	struct macnv_slab_alloc_info info;
	struct tnv_vk_vm *rec;
	uint64_t *pages = NULL;
	size_t npages = 0;
	tinynv_status_t st;
	int quarantined = 0;
	int rc;

	(void)ctx;
	if (!g_tnv.client_pool || !g_tnv.dev)
		return -MACNV_LX_ENODEV;
	rec = calloc(1, sizeof(*rec));
	if (!rec)
		return -MACNV_LX_ENOMEM;
	if (macnv_slab_pool_alloc_owned(g_tnv.client_pool, owner_id, peer_pid,
	                                MACNV_VK_SEM_PAGE_BYTES, &info) != 0) {
		free(rec);
		return -MACNV_LX_ENOMEM;
	}
	rc = tnv_vk_pages(info.slab_id, info.slab_offset, MACNV_VK_SEM_PAGE_BYTES, &pages, &npages);
	if (rc != 0) {
		(void)macnv_slab_pool_free(g_tnv.client_pool, info.cpu_addr);
		free(rec);
		return rc;
	}
	st = tinynv_vk_vm_open_with_sem_pages(g_tnv.dev, info.cpu_addr, pages, npages, &rec->vm,
	                                      &quarantined);
	free(pages);
	if (st != TINYNV_OK) {
		fprintf(stderr, "[macnvd] Vulkan VM create failed: %s\n", tinynv_last_error());
		/* only a page the GPU was given, and may still reach, is never reused */
		if (!quarantined)
			(void)macnv_slab_pool_free(g_tnv.client_pool, info.cpu_addr);
		free(rec);
		return status_to_lx(st);
	}
	rec->sem_cpu = info.cpu_addr;
	*vm_out = rec;
	memset(sem_out, 0, sizeof(*sem_out));
	sem_out->slab_id = info.slab_id;
	sem_out->shm_fd = info.shm_fd;
	sem_out->slab_total_size = (uint64_t)info.slab_total_size;
	sem_out->slab_offset = info.slab_offset;
	sem_out->size = (uint64_t)info.alloc_size;
	return 0;
}

static int tnv_vk_vm_destroy(void *ctx, void *vm)
{
	struct tnv_vk_vm *rec = (struct tnv_vk_vm *)vm;
	tinynv_status_t st;

	(void)ctx;
	st = tinynv_vk_vm_close(rec->vm);
	if (st == TINYNV_OK) {
		(void)macnv_slab_pool_free(g_tnv.client_pool, rec->sem_cpu);
	} else {
		fprintf(stderr,
		        "[macnvd] Vulkan VM could not be torn down (%s); its semaphore page is "
		        "never reused\n",
		        tinynv_last_error());
	}
	free(rec);
	return status_to_lx(st);
}

static int tnv_vk_sem_alloc(void *ctx, void *vm, uint64_t initial, uint32_t *slot_out)
{
	(void)ctx;
	return status_to_lx(tinynv_vk_sem_create(((struct tnv_vk_vm *)vm)->vm, initial, slot_out));
}

static int tnv_vk_sem_free(void *ctx, void *vm, uint32_t slot)
{
	(void)ctx;
	return status_to_lx(tinynv_vk_sem_destroy(((struct tnv_vk_vm *)vm)->vm, slot));
}

static int tnv_vk_sem_read(void *ctx, void *vm, uint32_t slot, uint64_t *value_out)
{
	(void)ctx;
	return status_to_lx(tinynv_vk_sem_read(((struct tnv_vk_vm *)vm)->vm, slot, value_out));
}

static int tnv_vk_sem_write(void *ctx, void *vm, uint32_t slot, uint64_t value)
{
	(void)ctx;
	return status_to_lx(tinynv_vk_sem_write(((struct tnv_vk_vm *)vm)->vm, slot, value));
}

static int tnv_vk_vram_alloc(void *ctx, uint64_t size, uint64_t align, void **bo_out,
                             uint64_t *size_out)
{
	/* libtinynv rounds a BO up to its alignment, and to 4 KiB at least */
	const uint64_t a = align > 4096u ? align : 4096u;
	tinynv_vk_bo_handle_t bo = NULL;
	tinynv_status_t st;

	(void)ctx;
	if (size > UINT64_MAX - (a - 1u))
		return -MACNV_LX_EINVAL;
	st = tinynv_vk_vram_alloc(g_tnv.dev, size, align, &bo);
	if (st != TINYNV_OK) {
		fprintf(stderr, "[macnvd] Vulkan VRAM alloc of %llu bytes failed: %s\n",
		        (unsigned long long)size, tinynv_last_error());
		return status_to_lx(st);
	}
	*bo_out = bo;
	*size_out = (size + a - 1u) & ~(a - 1u);
	return 0;
}

static int tnv_vk_vram_ref(void *ctx, void *bo)
{
	tinynv_status_t st;

	(void)ctx;
	st = tinynv_vk_vram_ref((tinynv_vk_bo_handle_t)bo);
	if (st != TINYNV_OK)
		fprintf(stderr, "[macnvd] Vulkan VRAM ref failed: %s\n", tinynv_last_error());
	return status_to_lx(st);
}

static int tnv_vk_vram_free(void *ctx, void *bo)
{
	tinynv_status_t st;

	(void)ctx;
	st = tinynv_vk_vram_free((tinynv_vk_bo_handle_t)bo);
	if (st != TINYNV_OK)
		fprintf(stderr, "[macnvd] Vulkan VRAM free failed (%s); the BO is leaked\n",
		        tinynv_last_error());
	return status_to_lx(st);
}

static void tnv_vk_vram_forget(void *ctx, void *bo)
{
	(void)ctx;
	tinynv_vk_vram_forget((tinynv_vk_bo_handle_t)bo);
}

static int tnv_vk_gart_alloc(void *ctx, uint64_t owner_id, int32_t peer_pid, uint64_t size,
                             struct macnvd_vk_mem *out)
{
	struct macnv_slab_alloc_info info;
	struct tnv_vk_gart *rec;

	(void)ctx;
	if (!g_tnv.client_pool)
		return -MACNV_LX_ENODEV;
	rec = calloc(1, sizeof(*rec));
	if (!rec)
		return -MACNV_LX_ENOMEM;
	if (macnv_slab_pool_alloc_owned(g_tnv.client_pool, owner_id, peer_pid, (size_t)size,
	                                &info) != 0) {
		free(rec);
		return -MACNV_LX_ENOMEM;
	}
	rec->cpu = info.cpu_addr;
	rec->slab_id = info.slab_id;
	rec->slab_offset = info.slab_offset;
	rec->size = (uint64_t)info.alloc_size;
	memset(out, 0, sizeof(*out));
	out->drv = rec;
	out->cpu = rec->cpu;
	out->slab_id = info.slab_id;
	out->shm_fd = info.shm_fd;
	out->slab_total_size = (uint64_t)info.slab_total_size;
	out->slab_offset = info.slab_offset;
	out->size = rec->size;
	return 0;
}

static int tnv_vk_gart_free(void *ctx, void *drv)
{
	struct tnv_vk_gart *rec = (struct tnv_vk_gart *)drv;

	(void)ctx;
	(void)macnv_slab_pool_free(g_tnv.client_pool, rec->cpu);
	free(rec);
	return 0;
}

static void tnv_vk_gart_forget(void *ctx, void *drv)
{
	struct tnv_vk_gart *rec = (struct tnv_vk_gart *)drv;

	(void)ctx;
	fprintf(stderr,
	        "[macnvd] a Vulkan GART BO of %llu bytes may still be reached by the GPU; its "
	        "host pages are never reused\n",
	        (unsigned long long)rec->size);
	free(rec);
}

static int tnv_vk_map_vram(void *ctx, void *vm, uint64_t va, uint64_t size, void *bo,
                           uint64_t bo_offset, uint8_t pte_kind)
{
	(void)ctx;
	return status_to_lx(tinynv_vk_vm_map_bo(((struct tnv_vk_vm *)vm)->vm, va, size,
	                                        (tinynv_vk_bo_handle_t)bo, bo_offset, pte_kind));
}

static int tnv_vk_map_gart(void *ctx, void *vm, uint64_t va, uint64_t size, void *drv,
                           uint64_t offset, uint8_t pte_kind, bool uncached)
{
	const struct tnv_vk_gart *rec = (const struct tnv_vk_gart *)drv;
	uint64_t *pages = NULL;
	size_t npages = 0;
	int rc;

	(void)ctx;
	if (offset > rec->size || size > rec->size - offset)
		return -MACNV_LX_EINVAL;
	rc = tnv_vk_pages(rec->slab_id, rec->slab_offset + offset, size, &pages, &npages);
	if (rc != 0)
		return rc;
	rc = status_to_lx(uncached ? tinynv_vk_vm_map_sysmem_uncached(((struct tnv_vk_vm *)vm)->vm,
	                                                              va, size, pages, npages,
	                                                              pte_kind)
	                           : tinynv_vk_vm_map_sysmem(((struct tnv_vk_vm *)vm)->vm, va, size,
	                                                     pages, npages, pte_kind));
	free(pages);
	return rc;
}

static int tnv_vk_map_sparse(void *ctx, void *vm, uint64_t va, uint64_t size)
{
	(void)ctx;
	return status_to_lx(tinynv_vk_vm_map_sparse(((struct tnv_vk_vm *)vm)->vm, va, size));
}

static int tnv_vk_unmap(void *ctx, void *vm, uint64_t va, uint64_t size)
{
	(void)ctx;
	return status_to_lx(tinynv_vk_vm_unmap(((struct tnv_vk_vm *)vm)->vm, va, size));
}

static int tnv_vk_chan_create(void *ctx, void *vm, uint32_t engine_mask, void **chan_out)
{
	tinynv_vk_chan_handle_t ch = NULL;
	tinynv_status_t st;

	(void)ctx;
	st = tinynv_vk_chan_open(((struct tnv_vk_vm *)vm)->vm, engine_mask, &ch);
	if (st != TINYNV_OK) {
		fprintf(stderr, "[macnvd] Vulkan channel create failed: %s\n", tinynv_last_error());
		return status_to_lx(st);
	}
	*chan_out = ch;
	return 0;
}

static int tnv_vk_chan_destroy(void *ctx, void *chan)
{
	tinynv_status_t st;

	(void)ctx;
	st = tinynv_vk_chan_close_nowait((tinynv_vk_chan_handle_t)chan);
	if (st != TINYNV_OK)
		fprintf(stderr, "[macnvd] Vulkan channel close failed: %s\n", tinynv_last_error());
	return status_to_lx(st);
}

static bool tnv_vk_chan_idle(void *ctx, void *chan)
{
	(void)ctx;
	return tinynv_vk_chan_is_idle((tinynv_vk_chan_handle_t)chan) == TINYNV_OK;
}

static bool tnv_vk_chan_fence(void *ctx, void *chan, uint64_t *submitted_out,
                              uint64_t *work_done_out, uint64_t *retired_out)
{
	(void)ctx;
	return tinynv_vk_chan_fence((tinynv_vk_chan_handle_t)chan, submitted_out, work_done_out,
	                            retired_out) == TINYNV_OK;
}

static bool tnv_vk_vm_faulted(void *ctx, void *vm)
{
	(void)ctx;
	return tinynv_vk_vm_faulted(((struct tnv_vk_vm *)vm)->vm) != 0;
}

static bool tnv_vk_vm_fault_info(void *ctx, void *vm, struct macnvd_vk_fault_info *out)
{
	tinynv_vk_fault_info_t fi;

	(void)ctx;
	if (!vm || !out)
		return false;
	memset(&fi, 0, sizeof(fi));
	if (!tinynv_vk_vm_fault_info(((struct tnv_vk_vm *)vm)->vm, &fi) || !fi.valid)
		return false;
	memset(out, 0, sizeof(*out));
	out->valid = fi.valid;
	out->rm_channel = fi.rm_channel;
	out->engine_mask = fi.engine_mask;
	out->notifier_info32 = fi.notifier_info32;
	out->notifier_info16 = fi.notifier_info16;
	out->fence_seq = fi.fence_seq;
	out->retired_seq = fi.retired_seq;
	out->rc_have = fi.rc_have;
	out->rc_chid = fi.rc_chid;
	out->rc_engine_type = fi.rc_engine_type;
	out->rc_scope = fi.rc_scope;
	out->mmu_fault_valid = fi.mmu_fault_valid;
	out->mmu_fault_word = fi.mmu_fault_word;
	out->mmu_count = fi.mmu_count < MACNVD_VK_FAULT_MAX_ENTRIES ? fi.mmu_count
	                                                            : MACNVD_VK_FAULT_MAX_ENTRIES;
	for (uint32_t i = 0; i < out->mmu_count; i++) {
		out->mmu_entries[i].va = fi.mmu_entries[i].va;
		out->mmu_entries[i].fault_type = fi.mmu_entries[i].fault_type;
		out->mmu_entries[i].access_type = fi.mmu_entries[i].access_type;
	}
	out->sm_error_count = fi.sm_error_count;
	out->sm_id = fi.sm_id;
	out->sm_global_esr = fi.sm_global_esr;
	out->sm_warp_esr = fi.sm_warp_esr;
	out->sm_warp_pc = fi.sm_warp_pc;
	out->sm_esr_addr = fi.sm_esr_addr;
	return true;
}

static int tnv_vk_submit_mirrors(void *ctx, void *chan, const struct macnvd_vk_sem_op *waits,
                                 uint32_t nwaits, const struct macnvd_vk_mirror_copy *mirrors,
                                 uint32_t nmirrors, const struct macnv_vk_push *pushes,
                                 uint32_t npushes, const struct macnvd_vk_sem_op *signals,
                                 uint32_t nsignals)
{
	tinynv_status_t st;

	(void)ctx;
	if (nwaits > MACNV_VK_MAX_SYNC_OPS || nsignals > MACNV_VK_MAX_SYNC_OPS ||
	    npushes > MACNV_VK_MAX_PUSHES)
		return -MACNV_LX_EINVAL;
	for (uint32_t i = 0; i < nwaits; i++)
		g_vk_submit.waits[i] =
			(tinynv_vk_sem_op_t){.sem_slot = waits[i].slot, .value = waits[i].value};
	for (uint32_t i = 0; i < nsignals; i++)
		g_vk_submit.signals[i] = (tinynv_vk_sem_op_t){.sem_slot = signals[i].slot,
		                                              .value = signals[i].value};
	for (uint32_t i = 0; i < npushes; i++)
		g_vk_submit.pushes[i] =
			(tinynv_vk_push_t){.va = pushes[i].va,
		                           .size_bytes = pushes[i].size_bytes,
		                           .flags = pushes[i].flags & MACNV_VK_PUSH_NO_PREFETCH};
	if (nmirrors > 0)
		st = tinynv_vk_submit_mirrors_nowait(
			(tinynv_vk_chan_handle_t)chan, g_vk_submit.waits, nwaits,
			(const tinynv_vk_mirror_copy_t *)mirrors, nmirrors, g_vk_submit.pushes,
			npushes, g_vk_submit.signals, nsignals);
	else
		st = tinynv_vk_submit_nowait((tinynv_vk_chan_handle_t)chan, g_vk_submit.waits,
		                             nwaits, g_vk_submit.pushes, npushes,
		                             g_vk_submit.signals, nsignals);
	/* no room on the ring yet is not a failure: the caller queues the exec */
	if (st != TINYNV_OK && st != TINYNV_ERR_NOT_READY)
		fprintf(stderr, "[macnvd] Vulkan submit failed: %s\n", tinynv_last_error());
	return status_to_lx(st);
}

static int tnv_vk_submit(void *ctx, void *chan, const struct macnvd_vk_sem_op *waits,
                         uint32_t nwaits, const struct macnv_vk_push *pushes, uint32_t npushes,
                         const struct macnvd_vk_sem_op *signals, uint32_t nsignals)
{
	return tnv_vk_submit_mirrors(ctx, chan, waits, nwaits, NULL, 0, pushes, npushes, signals,
	                             nsignals);
}

static const struct macnvd_vk_ops g_tinynv_vk_ops = {
	.ctx = &g_tnv,
	.get_info = tnv_vk_get_info,
	.timestamp = tnv_vk_timestamp,
	.vm_create = tnv_vk_vm_create,
	.vm_destroy = tnv_vk_vm_destroy,
	.sem_alloc = tnv_vk_sem_alloc,
	.sem_free = tnv_vk_sem_free,
	.sem_read = tnv_vk_sem_read,
	.sem_write = tnv_vk_sem_write,
	.vram_alloc = tnv_vk_vram_alloc,
	.vram_ref = tnv_vk_vram_ref,
	.vram_free = tnv_vk_vram_free,
	.vram_forget = tnv_vk_vram_forget,
	.gart_alloc = tnv_vk_gart_alloc,
	.gart_free = tnv_vk_gart_free,
	.gart_forget = tnv_vk_gart_forget,
	.map_vram = tnv_vk_map_vram,
	.map_gart = tnv_vk_map_gart,
	.map_sparse = tnv_vk_map_sparse,
	.unmap = tnv_vk_unmap,
	.chan_create = tnv_vk_chan_create,
	.chan_destroy = tnv_vk_chan_destroy,
	.chan_idle = tnv_vk_chan_idle,
	.chan_fence = tnv_vk_chan_fence,
	.submit = tnv_vk_submit,
	.submit_mirrors = tnv_vk_submit_mirrors,
	.vm_faulted = tnv_vk_vm_faulted,
	.vm_fault_info = tnv_vk_vm_fault_info,
};

const struct macnvd_vk_ops *macnvd_tinynv_vk_ops(void)
{
	return &g_tinynv_vk_ops;
}
