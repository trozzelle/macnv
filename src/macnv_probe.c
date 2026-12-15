/*
 * macnv-probe: One-shot bring-up diagnostic for an attached NVIDIA GPU over TinyGPU.app.
 *
 * Resolves external GSP firmware, selects an NVIDIA (0x10de) device via read-only
 * config reads, boots GSP-RM, reads live device properties + RUSD sensors, and
 * unloads GSP cleanly before exit.
 */
#include "macnv/wire.h"
#include "macnv_firmware.h"
#include "macnv_pci.h"
#include "tinynv.h"
#include "fw.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

static void usage(FILE *out)
{
	fprintf(out, "Usage: macnv-probe [--tinygpu-socket PATH] [--device SEL] "
	             "[--firmware-dir DIR] [--force]\n"
	             "Starts a private TinyGPU server unless --tinygpu-socket or TINYNV_SOCKET "
	             "specifies a server to attach to.\n");
}

static int acquire_gpu_lock(int *fd_out)
{
	char path[PATH_MAX];
	const char *env = getenv(MACNV_LOCK_PATH_ENV);
	int n;

	*fd_out = -1;
	if (env && env[0]) {
		n = snprintf(path, sizeof(path), "%s", env);
	} else {
		const char *home = getenv("HOME");
		if (home && home[0]) {
			char dir[PATH_MAX];
			int dn = snprintf(dir, sizeof(dir), "%s/.cache", home);
			if (dn > 0 && (size_t)dn < sizeof(dir))
				(void)mkdir(dir, 0700);
			dn = snprintf(dir, sizeof(dir), "%s/.cache/macnv", home);
			if (dn > 0 && (size_t)dn < sizeof(dir))
				(void)mkdir(dir, 0700);
			n = snprintf(path, sizeof(path), "%s/.cache/macnv/macnvd.lock", home);
		} else {
			n = snprintf(path, sizeof(path), MACNV_LOCK_FALLBACK_FMT,
			             (unsigned)geteuid());
		}
	}
	if (n <= 0 || (size_t)n >= sizeof(path))
		return -ENAMETOOLONG;
	int fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (fd < 0)
		return -errno;
	struct stat st;
	if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1 ||
	    st.st_uid != geteuid()) {
		close(fd);
		return -EPERM;
	}
	if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
		int err = errno;
		close(fd);
		return (err == EWOULDBLOCK || err == EAGAIN) ? -EBUSY : -err;
	}
	*fd_out = fd;
	return 0;
}

static void report_probe_failure(tinynv_pci_t *pci, const char *stage)
{
	struct macnv_pci_transport_state ts;
	if (macnv_pci_get_transport_state(pci, &ts)) {
		if (ts.failed) {
			fprintf(stderr, "macnv-probe: TinyGPU transport failed (%s)\n", ts.detail);
		} else {
			int ping_rc = macnv_pci_ping(pci);
			fprintf(stderr, "macnv-probe: TinyGPU server ping after %s: %s\n", stage,
			        ping_rc == 0 ? "OK (server alive; hardware/GSP failure)"
			                     : "FAILED (transport dropped)");
		}
	}
	(void)macnv_pci_fault_breaker_record(NULL, stage);
}

int main(int argc, char **argv)
{
	const char *tg_sock = NULL;
	const char *dev_spec = getenv("MACNV_DEVICE");
	const char *fw_dir = NULL;
	bool force = false;

	for (int i = 1; i < argc; ++i) {
		if (strcmp(argv[i], "--tinygpu-socket") == 0 && i + 1 < argc) {
			tg_sock = argv[++i];
		} else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
			dev_spec = argv[++i];
		} else if (strcmp(argv[i], "--firmware-dir") == 0 && i + 1 < argc) {
			fw_dir = argv[++i];
		} else if (strcmp(argv[i], "--force") == 0) {
			force = true;
		} else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
			usage(stdout);
			return 0;
		} else {
			fprintf(stderr, "macnv-probe: unknown option '%s'\n", argv[i]);
			usage(stderr);
			return 2;
		}
	}

	if (!tg_sock || !tg_sock[0])
		tg_sock = getenv("TINYNV_SOCKET");

	int lock_fd = -1;
	int lock_rc = acquire_gpu_lock(&lock_fd);
	if (lock_rc == -EBUSY) {
		fprintf(stderr, "macnv-probe: GPU lock is held (macnvd is already running). "
		                "Use macnv-stat / macnv doctor, or stop macnvd before running "
		                "macnv-probe.\n");
		return 1;
	}
	if (lock_rc != 0) {
		fprintf(stderr, "macnv-probe: cannot acquire GPU lock: %s\n", strerror(-lock_rc));
		return 1;
	}

	if (!force && macnv_pci_fault_breaker_check(NULL, NULL) != 0) {
		fprintf(stderr, "macnv-probe: %s\n", tinynv_last_error());
		close(lock_fd);
		return 1;
	}

	char fw_root[PATH_MAX];
	int rc = macnv_firmware_resolve(fw_dir, NULL, fw_root, sizeof(fw_root));
	if (rc != 0) {
		fprintf(stderr,
		        "macnv-probe: NVIDIA GSP firmware not found (%s); "
		        "run scripts/fetch-firmware.sh or pass --firmware-dir\n",
		        strerror(-rc));
		close(lock_fd);
		return 1;
	}
	tinynv_fw_set_root(fw_root);

	struct macnv_tinygpu_selected sel;
	tinynv_pci_t pci;
	macnv_pci_install_crash_handlers(true);
	rc = macnv_pci_open_tinygpu(tg_sock, dev_spec, &sel, &pci);
	if (rc != 0) {
		fprintf(stderr, "macnv-probe: failed to open NVIDIA device on %s (%s): %s\n",
		        tg_sock && tg_sock[0] ? tg_sock : "private TinyGPU server", strerror(-rc),
		        tinynv_last_error());
		close(lock_fd);
		return 1;
	}

	printf("macnv-probe: selected dev_id=%u PCI %04x:%04x rev 0x%02x class 0x%06x\n",
	       sel.dev_id, sel.vendor_id, sel.device_id, sel.revision_id, sel.class_code);
	printf("macnv-probe: firmware root=%s\n", fw_root);

	if (tinynv_init_with_pci(&pci) != TINYNV_OK) {
		fprintf(stderr, "macnv-probe: tinynv_init_with_pci failed: %s\n",
		        tinynv_last_error());
		report_probe_failure(&pci, "tinynv_init_with_pci");
		if (pci.close)
			pci.close(&pci);
		close(lock_fd);
		return 1;
	}

	tinynv_device_t dev = NULL;
	if (tinynv_device_get(&dev, 0) != TINYNV_OK) {
		fprintf(stderr, "macnv-probe: tinynv_device_get failed: %s\n", tinynv_last_error());
		report_probe_failure(&pci, "tinynv_device_get");
		tinynv_shutdown();
		close(lock_fd);
		return 1;
	}

	tinynv_device_props_t props;
	if (tinynv_device_props(dev, &props) != TINYNV_OK) {
		fprintf(stderr, "macnv-probe: boot/props failed: %s\n", tinynv_last_error());
		report_probe_failure(&pci, "tinynv_device_props");
		tinynv_shutdown();
		close(lock_fd);
		return 1;
	}

	uint64_t free_b = 0, total_b = 0;
	(void)tinynv_mem_info(dev, &free_b, &total_b);

	printf("macnv-probe: GPU=%s arch=sm_%d%d SMs=%d VRAM=%llu/%llu MiB\n", props.name,
	       props.cc_major, props.cc_minor, props.sm_count, (unsigned long long)(free_b >> 20),
	       (unsigned long long)((total_b ? total_b : props.total_mem) >> 20));

	tinynv_sensors_t s;
	if (tinynv_sensors(dev, &s) == TINYNV_OK) {
		printf("macnv-probe: sensors:");
		if (s.gpu_temp_ok)
			printf(" temp=%.1fC", s.gpu_temp_c);
		if (s.power_ok)
			printf(" power=%.1fW", (double)s.gpu_power_mw / 1000.0);
		if (s.limit_ok)
			printf(" limit=%.1fW", (double)s.power_limit_mw / 1000.0);
		if (s.clock_ok)
			printf(" gfx=%uMHz mem=%uMHz", s.graphics_mhz, s.memory_mhz);
		if (s.util_ok)
			printf(" busy=%u%%", s.gpu_busy_pct);
		if (s.pstate_ok)
			printf(" P%u", s.pstate);
		printf("\n");
	}

	tinynv_shutdown();
	close(lock_fd);
	printf("macnv-probe: PASS (clean GSP unload)\n");
	return 0;
}
