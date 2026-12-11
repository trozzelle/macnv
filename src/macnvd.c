/*
 * macnvd: Persistent userspace NVIDIA GPU driver daemon for macOS over TinyGPU.app.
 */
#include "macnvd_cuda.h"
#include "macnvd_server.h"
#include "macnvd_tinynv.h"
#include "macnv/wire.h"
#include "macnv_power_config.h"
#include "macnvd_power.h"
#include "macnv_slab_pool.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef MACNV_VERSION
#define MACNV_VERSION "0.1.0-dev"
#endif

static void usage(FILE *out)
{
	fprintf(out, "Usage: macnvd [--socket PATH] [--device SEL] [--firmware-dir DIR]\n"
	             "              [--tinygpu-socket PATH] [--lock-path PATH]\n"
	             "              [--slabs N] [--max-slabs N] [--slab-mib N]\n"
	             "              [--power-limit WATTS] [--allow-over-default]\n"
	             "              [--power-config PATH] [--no-power-control] [--version]\n");
}

static bool parse_u32_arg(const char *s, uint32_t *out)
{
	if (!s || !s[0] || s[0] == '-')
		return false;
	char *end = NULL;
	errno = 0;
	unsigned long v = strtoul(s, &end, 10);
	if (errno != 0 || !end || *end != '\0' || v == 0 || v > UINT32_MAX)
		return false;
	*out = (uint32_t)v;
	return true;
}

int main(int argc, char **argv)
{
	const char *sock_path = getenv("MACNV_SOCKET");
	const char *dev_spec = getenv("MACNV_DEVICE");
	const char *fw_dir = NULL;
	const char *tg_sock = getenv("TINYNV_SOCKET");
	const char *lock_path = NULL;
	const char *power_cfg_path = NULL;
	uint32_t slabs = 2u;     /* client pinned-memory slabs mapped at startup */
	uint32_t max_slabs = 8u; /* client slab growth ceiling */
	uint32_t slab_mib = 64u;
	bool has_power_limit = false;
	uint32_t power_limit_w = 0;
	bool allow_over_default = false;
	bool no_power_control = false;

	for (int i = 1; i < argc; ++i) {
		if (strcmp(argv[i], "--socket") == 0 && i + 1 < argc) {
			sock_path = argv[++i];
		} else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
			dev_spec = argv[++i];
		} else if (strcmp(argv[i], "--firmware-dir") == 0 && i + 1 < argc) {
			fw_dir = argv[++i];
		} else if (strcmp(argv[i], "--tinygpu-socket") == 0 && i + 1 < argc) {
			tg_sock = argv[++i];
		} else if (strcmp(argv[i], "--lock-path") == 0 && i + 1 < argc) {
			lock_path = argv[++i];
		} else if (strcmp(argv[i], "--slabs") == 0 && i + 1 < argc) {
			if (!parse_u32_arg(argv[++i], &slabs) || slabs > MACNV_SLAB_MAX_SLABS) {
				fprintf(stderr, "macnvd: invalid --slabs (1..%u)\n",
				        MACNV_SLAB_MAX_SLABS);
				return 2;
			}
		} else if (strcmp(argv[i], "--max-slabs") == 0 && i + 1 < argc) {
			if (!parse_u32_arg(argv[++i], &max_slabs) ||
			    max_slabs > MACNV_SLAB_MAX_SLABS) {
				fprintf(stderr, "macnvd: invalid --max-slabs (1..%u)\n",
				        MACNV_SLAB_MAX_SLABS);
				return 2;
			}
		} else if (strcmp(argv[i], "--slab-mib") == 0 && i + 1 < argc) {
			if (!parse_u32_arg(argv[++i], &slab_mib) || slab_mib > 512u) {
				fprintf(stderr, "macnvd: invalid --slab-mib (1..512)\n");
				return 2;
			}
		} else if (strcmp(argv[i], "--power-limit") == 0 && i + 1 < argc) {
			if (!parse_u32_arg(argv[++i], &power_limit_w) || power_limit_w > 2000u) {
				fprintf(stderr, "macnvd: invalid --power-limit watts\n");
				return 2;
			}
			has_power_limit = true;
		} else if (strcmp(argv[i], "--allow-over-default") == 0) {
			allow_over_default = true;
		} else if (strcmp(argv[i], "--power-config") == 0 && i + 1 < argc) {
			power_cfg_path = argv[++i];
		} else if (strcmp(argv[i], "--no-power-control") == 0) {
			no_power_control = true;
		} else if (strcmp(argv[i], "--version") == 0) {
			printf("macnvd %s\n", MACNV_VERSION);
			return 0;
		} else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
			usage(stdout);
			return 0;
		} else {
			fprintf(stderr, "macnvd: unknown option '%s'\n", argv[i]);
			usage(stderr);
			return 2;
		}
	}

	/* Acquire the single-GPU lock BEFORE touching TinyGPU.app or booting/resetting the GPU. */
	char lock_buf[1024];
	const char *effective_lock = lock_path;
	if (!effective_lock || !effective_lock[0]) {
		if (macnvd_default_lock_path(lock_buf, sizeof(lock_buf)) != 0) {
			fprintf(stderr, "macnvd: failed to resolve lockfile path\n");
			return 1;
		}
		effective_lock = lock_buf;
	}
	int lock_fd = -1;
	int rc = macnvd_lock_acquire(effective_lock, &lock_fd);
	if (rc != 0) {
		fprintf(stderr, "macnvd: failed to acquire GPU lock %s (%s)\n", effective_lock,
		        strerror(-rc));
		return 1;
	}

	struct macnvd_cuda_config dcfg;
	memset(&dcfg, 0, sizeof(dcfg));
	dcfg.tinygpu_sock = tg_sock;
	dcfg.device_spec = dev_spec;
	dcfg.firmware_dir = fw_dir;
	dcfg.exe_path = NULL;
	dcfg.slab_initial_slabs = slabs;
	dcfg.slab_max_slabs = max_slabs < slabs ? slabs : max_slabs;
	dcfg.slab_size_bytes = (size_t)slab_mib * 1024u * 1024u;

	struct macnvd_cuda_device *dev = NULL;
	rc = macnvd_cuda_create(macnvd_tinynv_ops(), &dcfg, &dev);
	if (rc != 0) {
		fprintf(stderr, "macnvd: GPU initialization failed (status %d)\n", rc);
		macnvd_lock_release(lock_fd);
		return 1;
	}

	char pwr_path_buf[1024];
	const char *effective_pwr_cfg = power_cfg_path;
	if (!effective_pwr_cfg) {
		if (macnv_power_config_default_path(pwr_path_buf, sizeof(pwr_path_buf)) == 0)
			effective_pwr_cfg = pwr_path_buf;
	}
	struct macnvd_power *pwr = macnvd_power_create(macnvd_tinynv_power_hw_ops(), NULL,
	                                               effective_pwr_cfg, true, !no_power_control);
	if (pwr) {
		macnvd_power_apply_startup(pwr, has_power_limit, power_limit_w * 1000u,
		                           allow_over_default);
		macnvd_cuda_set_power(dev, pwr);
	}

	struct macnvd_server_config scfg;
	memset(&scfg, 0, sizeof(scfg));
	scfg.socket_path = (sock_path && sock_path[0]) ? sock_path : MACNV_DEFAULT_SOCK_PATH;
	scfg.lock_path = "";
	scfg.preacquired_lock_fd = lock_fd;
	scfg.install_signal_handlers = true;
	scfg.stop_pipe_rd_fd = -1;

	struct macnvd_server *srv = NULL;
	rc = macnvd_server_create(dev, &scfg, &srv);
	if (rc != 0) {
		fprintf(stderr, "macnvd: server setup failed on %s (%s)\n", scfg.socket_path,
		        strerror(-rc));
		macnvd_lock_release(lock_fd);
		macnvd_cuda_set_power(dev, NULL);
		macnvd_power_destroy(pwr);
		macnvd_cuda_destroy(dev);
		return 1;
	}
	struct macnv_cuda_info_resp info;
	if (macnvd_cuda_get_info(dev, &info) == 0) {
		fprintf(stderr, "macnvd: serving %s (sm_%u%u, %u SMs) on %s\n", info.name,
		        info.cc_major, info.cc_minor, info.sm_count, scfg.socket_path);
	}

	int run_rc = macnvd_server_run(srv);
	fprintf(stderr, "macnvd: shutting down cleanly...\n");
	macnvd_server_destroy(srv);
	macnvd_cuda_set_power(dev, NULL);
	macnvd_power_destroy(pwr);
	macnvd_cuda_destroy(dev);
	return (run_rc == 0) ? 0 : 1;
}
