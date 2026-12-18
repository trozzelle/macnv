/*
 * macnvd: Persistent userspace NVIDIA GPU driver daemon for macOS over TinyGPU.app.
 */
#include "macnvd_cuda.h"
#include "macnvd_gaming.h"
#include "macnvd_server.h"
#include "macnvd_tinynv.h"
#include "macnvd_vk.h"
#include "macnv/wire.h"
#include "macnv_pci.h"
#include "macnv_power_config.h"
#include "macnvd_power.h"
#include "macnv_slab_pool.h"

#include <errno.h>
#include <limits.h>
#include <poll.h>
#if defined(__APPLE__)
#include <pthread.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/un.h>

#ifndef MACNV_VERSION
#define MACNV_VERSION "0.1.0-dev"
#endif
#ifndef MACNV_BUILD_ID
#define MACNV_BUILD_ID "unknown"
#endif

static void raise_nofile_limit(void)
{
	struct rlimit rl;
	if (getrlimit(RLIMIT_NOFILE, &rl) != 0)
		return;
#ifdef OPEN_MAX
	rlim_t target = (rlim_t)OPEN_MAX;
#else
	rlim_t target = 10240;
#endif
	if (rl.rlim_max != RLIM_INFINITY && rl.rlim_max < target)
		target = rl.rlim_max;
	if (rl.rlim_cur < target) {
		rl.rlim_cur = target;
		(void)setrlimit(RLIMIT_NOFILE, &rl);
	}
}

static bool stop_pending(int fd)
{
	struct pollfd p = {.fd = fd, .events = POLLIN};
	int rc;
	do {
		rc = poll(&p, 1, 0);
	} while (rc < 0 && errno == EINTR);
	return rc > 0;
}

static void usage(FILE *out)
{
	fprintf(out,
	        "Usage: macnvd [--socket PATH] [--device SEL] [--firmware-dir DIR]\n"
	        "              [--tinygpu-socket PATH] [--lock-path PATH]\n"
	        "              [--slabs N] [--max-slabs N] [--max-slabs-per-client N]\n"
	        "              [--slab-mib N] [--gaming] [--power-limit WATTS] "
	        "[--allow-over-default]\n"
	        "              [--power-config PATH] [--no-power-control] [--version]\n"
	        "\n"
	        "Starts a private TinyGPU server (MACNV_TINYGPU_APP overrides its location).\n"
	        "Use --tinygpu-socket PATH or TINYNV_SOCKET to attach to an existing server.\n"
	        "\n"
	        "Pinned host memory (cuMemHostAlloc / cudaHostAlloc) comes from shared slabs:\n"
	        "  --slabs N                 slabs mapped at startup (default 2, max %u)\n"
	        "  --max-slabs N             slab growth ceiling (default 8, max %u)\n"
	        "  --max-slabs-per-client N  slabs one client process may hold at once, over\n"
	        "                            all its connections and the slabs still reserved\n"
	        "                            for it (default max(1, max-slabs / 2); clamped to\n"
	        "                            1..max-slabs)\n"
	        "  --slab-mib N              slab size in MiB (default 64, max 512)\n"
	        "  --gaming                  gaming DART preset (4..14 x 130 MiB slabs, 1,820 MiB\n"
	        "                            ceiling, full budget per client, 4 MiB CUDA desc;\n"
	        "                            MACNV_GAMING=1)\n"
	        "A slab serves one client at a time: at most max-slabs clients hold pinned\n"
	        "memory concurrently, and one request is at most %llu MiB. A slab whose fd a\n"
	        "client received stays reserved until that client's process exits.\n",
	        MACNV_SLAB_MAX_SLABS, MACNV_SLAB_MAX_SLABS,
	        (unsigned long long)(MACNV_SLAB_MAX_ALLOC_BYTES >> 20));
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
	if (!sock_path || !sock_path[0])
		sock_path = MACNV_DEFAULT_SOCK_PATH;
	const char *dev_spec = getenv("MACNV_DEVICE");
	const char *fw_dir = NULL;
	const char *tg_sock = NULL;
	const char *lock_path = NULL;
	const char *power_cfg_path = NULL;
	struct macnv_gaming_slab_opts slab_opts;
	memset(&slab_opts, 0, sizeof(slab_opts));
	const char *env_gaming = getenv("MACNV_GAMING");
	if (env_gaming && strcmp(env_gaming, "1") == 0)
		slab_opts.gaming = true;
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
			if (!parse_u32_arg(argv[++i], &slab_opts.slabs) ||
			    slab_opts.slabs > MACNV_SLAB_MAX_SLABS) {
				fprintf(stderr, "macnvd: invalid --slabs (1..%u)\n",
				        MACNV_SLAB_MAX_SLABS);
				return 2;
			}
			slab_opts.slabs_explicit = true;
		} else if (strcmp(argv[i], "--max-slabs") == 0 && i + 1 < argc) {
			if (!parse_u32_arg(argv[++i], &slab_opts.max_slabs) ||
			    slab_opts.max_slabs > MACNV_SLAB_MAX_SLABS) {
				fprintf(stderr, "macnvd: invalid --max-slabs (1..%u)\n",
				        MACNV_SLAB_MAX_SLABS);
				return 2;
			}
			slab_opts.max_slabs_explicit = true;
		} else if (strcmp(argv[i], "--max-slabs-per-client") == 0 && i + 1 < argc) {
			if (!parse_u32_arg(argv[++i], &slab_opts.max_per_client) ||
			    slab_opts.max_per_client > MACNV_SLAB_MAX_SLABS) {
				fprintf(stderr, "macnvd: invalid --max-slabs-per-client (1..%u)\n",
				        MACNV_SLAB_MAX_SLABS);
				return 2;
			}
			slab_opts.max_per_client_explicit = true;
		} else if (strcmp(argv[i], "--slab-mib") == 0 && i + 1 < argc) {
			if (!parse_u32_arg(argv[++i], &slab_opts.slab_mib) ||
			    slab_opts.slab_mib > 512u) {
				fprintf(stderr, "macnvd: invalid --slab-mib (1..512)\n");
				return 2;
			}
			slab_opts.slab_mib_explicit = true;
		} else if (strcmp(argv[i], "--gaming") == 0) {
			slab_opts.gaming = true;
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

	if (!sock_path[0] || strlen(sock_path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
		fprintf(stderr, "[macnvd] invalid socket path: %s\n", sock_path);
		return 2;
	}
	fprintf(stderr, "[macnvd] version %s (%s)\n", MACNV_VERSION, MACNV_BUILD_ID);
	raise_nofile_limit();

	int stop_pipe[2];
	int rc = macnvd_open_stop_pipe(stop_pipe);
	if (rc != 0) {
		fprintf(stderr, "[macnvd] cannot install stop handlers: %s\n", strerror(-rc));
		return 1;
	}
	macnv_pci_install_crash_handlers(false);

	int exit_code = 1;
	int lock_fd = -1;
#if defined(__APPLE__)
	/* Match the mirror worker pool's QOS_CLASS_USER_INITIATED so woken helpers never
	 * preempt the main dispatch thread during scan publish/join. */
	(void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

	struct macnvd_cuda_device *dev = NULL;
	struct macnvd_power *pwr = NULL;
	struct macnvd_vk_device *vk = NULL;
	struct macnvd_server *srv = NULL;

	/* Acquire the single-GPU lock BEFORE touching TinyGPU.app or booting/resetting the GPU. */
	char lock_buf[1024];
	const char *effective_lock = lock_path;
	if (!effective_lock || !effective_lock[0]) {
		if (macnvd_default_lock_path(lock_buf, sizeof(lock_buf)) != 0) {
			fprintf(stderr, "macnvd: failed to resolve lockfile path\n");
			goto out;
		}
		effective_lock = lock_buf;
	}
	if (macnvd_lock_acquire(effective_lock, &lock_fd) != 0)
		goto out;
	/* Match the backend's fallback for an empty --tinygpu-socket. External
	 * transports never own or consume a private server record. */
	if (!tg_sock || !tg_sock[0])
		tg_sock = getenv("TINYNV_SOCKET");
	if (!tg_sock || !tg_sock[0]) {
		char record[PATH_MAX];
		int n = snprintf(record, sizeof(record), "%s.tinygpu", effective_lock);
		if (n < 0 || (size_t)n >= sizeof(record) ||
		    macnv_pci_set_server_record_path(record)) {
			fprintf(stderr, "macnvd: invalid private TinyGPU server record path\n");
			goto out;
		}
		macnv_pci_reap_stale_server(record);
	}
	if (stop_pending(stop_pipe[0]))
		goto stopped;

	struct macnvd_cuda_config dcfg;
	memset(&dcfg, 0, sizeof(dcfg));
	dcfg.tinygpu_sock = tg_sock;
	dcfg.device_spec = dev_spec;
	dcfg.firmware_dir = fw_dir;
	dcfg.exe_path = NULL;
	macnvd_gaming_resolve_slab_opts(&slab_opts);
	if (slab_opts.gaming) {
		/* Keep CUDA's private descriptor mirror inside the initial 2 x 64 MiB
		 * private slabs unless the caller explicitly set TINYNV_DESC_MB. */
		(void)setenv("TINYNV_DESC_MB", "4", 0);
	}
	if ((uint64_t)slab_opts.max_slabs * ((uint64_t)slab_opts.slab_mib << 20) >
	    MACNV_DART_SAFE_CEILING_BYTES) {
		fprintf(stderr,
		        "macnvd: warning: %u x %u MiB client slabs exceed the recommended "
		        "%llu MiB client DART budget. This caps reported GTT, not mappings. "
		        "The daemon's private pool (2..8 x 64 MiB) shares the same TinyGPU "
		        "DART session.\n",
		        slab_opts.max_slabs, slab_opts.slab_mib,
		        (unsigned long long)(MACNV_DART_SAFE_CEILING_BYTES >> 20));
	}
	dcfg.slab_initial_slabs = slab_opts.slabs;
	dcfg.slab_max_slabs = slab_opts.max_slabs;
	dcfg.slab_size_bytes = (size_t)slab_opts.slab_mib * 1024u * 1024u;
	dcfg.slab_max_per_client = slab_opts.max_per_client;

	rc = macnvd_cuda_create(macnvd_tinynv_ops(), &dcfg, &dev);
	if (stop_pending(stop_pipe[0]))
		goto stopped;
	if (rc != 0) {
		fprintf(stderr, "macnvd: GPU initialization failed (status %d)\n", rc);
		goto out;
	}

	char pwr_path_buf[1024];
	const char *effective_pwr_cfg = power_cfg_path;
	if (!effective_pwr_cfg) {
		if (macnv_power_config_default_path(pwr_path_buf, sizeof(pwr_path_buf)) == 0)
			effective_pwr_cfg = pwr_path_buf;
	}
	pwr = macnvd_power_create(macnvd_tinynv_power_hw_ops(), NULL, effective_pwr_cfg, true,
	                          !no_power_control);
	if (pwr) {
		macnvd_power_apply_startup(pwr, has_power_limit, power_limit_w * 1000u,
		                           allow_over_default);
		macnvd_cuda_set_power(dev, pwr);
	}

	if (stop_pending(stop_pipe[0]))
		goto stopped;
	rc = macnvd_vk_create(macnvd_tinynv_vk_ops(), dev, &vk);
	if (stop_pending(stop_pipe[0]))
		goto stopped;
	if (rc != 0)
		fprintf(stderr, "macnvd: Vulkan unavailable (status %d); serving CUDA only\n", rc);

	struct macnvd_server_config scfg;
	memset(&scfg, 0, sizeof(scfg));
	scfg.socket_path = sock_path;
	scfg.preacquired_lock_fd = lock_fd;
	scfg.stop_pipe_rd_fd = stop_pipe[0];
	scfg.vk = vk;

	rc = macnvd_server_create(dev, &scfg, &srv);
	if (rc != 0) {
		fprintf(stderr, "macnvd: server setup failed on %s (%s)\n", scfg.socket_path,
		        strerror(-rc));
		goto out;
	}
	struct macnv_cuda_info_resp info;
	if (macnvd_cuda_get_info(dev, &info) == 0) {
		fprintf(stderr, "macnvd: serving %s (sm_%u%u, %u SMs%s) on %s\n", info.name,
		        info.cc_major, info.cc_minor, info.sm_count, vk ? ", Vulkan" : "",
		        scfg.socket_path);
	}

	rc = macnvd_server_run(srv);
	if (rc != 0) {
		fprintf(stderr, "[macnvd] server failed: %s\n", strerror(-rc));
		goto out;
	}
stopped:
	exit_code = 0;
	fprintf(stderr, "macnvd: shutting down cleanly...\n");
out:
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_set_power(dev, NULL);
	macnvd_power_destroy(pwr);
	macnvd_cuda_destroy(dev);
	macnvd_lock_release(lock_fd);
	macnvd_close_stop_pipe(stop_pipe);
	return exit_code;
}
