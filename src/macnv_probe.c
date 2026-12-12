/*
 * macnv-probe: One-shot bring-up diagnostic for an attached NVIDIA GPU over TinyGPU.app.
 *
 * Resolves external GSP firmware, selects an NVIDIA (0x10de) device via read-only
 * config reads, boots GSP-RM, reads live device properties + RUSD sensors, and
 * unloads GSP cleanly before exit.
 */
#include "macnv_firmware.h"
#include "macnv_pci.h"
#include "tinynv.h"
#include "fw.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(FILE *out)
{
	fprintf(out, "Usage: macnv-probe [--tinygpu-socket PATH] [--device SEL] "
	             "[--firmware-dir DIR]\n");
}

static void default_tinygpu_sock(char *buf, size_t sz)
{
	const char *env = getenv("TINYNV_SOCKET");
	if (env && env[0]) {
		snprintf(buf, sz, "%s", env);
		return;
	}
	const char *tmp = getenv("TMPDIR");
	if (tmp && tmp[0]) {
		size_t n = strlen(tmp);
		if (tmp[n - 1u] == '/')
			snprintf(buf, sz, "%stinygpu.sock", tmp);
		else
			snprintf(buf, sz, "%s/tinygpu.sock", tmp);
		return;
	}
	snprintf(buf, sz, "/tmp/tinygpu.sock");
}

int main(int argc, char **argv)
{
	const char *tg_sock = NULL;
	const char *dev_spec = getenv("MACNV_DEVICE");
	const char *fw_dir = NULL;

	for (int i = 1; i < argc; ++i) {
		if (strcmp(argv[i], "--tinygpu-socket") == 0 && i + 1 < argc) {
			tg_sock = argv[++i];
		} else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
			dev_spec = argv[++i];
		} else if (strcmp(argv[i], "--firmware-dir") == 0 && i + 1 < argc) {
			fw_dir = argv[++i];
		} else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
			usage(stdout);
			return 0;
		} else {
			fprintf(stderr, "macnv-probe: unknown option '%s'\n", argv[i]);
			usage(stderr);
			return 2;
		}
	}

	char sock_buf[PATH_MAX];
	if (!tg_sock || !tg_sock[0]) {
		default_tinygpu_sock(sock_buf, sizeof(sock_buf));
		tg_sock = sock_buf;
	}

	char fw_root[PATH_MAX];
	int rc = macnv_firmware_resolve(fw_dir, NULL, fw_root, sizeof(fw_root));
	if (rc != 0) {
		fprintf(stderr,
		        "macnv-probe: NVIDIA GSP firmware not found (%s); "
		        "run scripts/fetch-firmware.sh or pass --firmware-dir\n",
		        strerror(-rc));
		return 1;
	}
	tinynv_fw_set_root(fw_root);

	struct macnv_tinygpu_selected sel;
	tinynv_pci_t pci;
	rc = macnv_pci_open_tinygpu(tg_sock, dev_spec, &sel, &pci);
	if (rc != 0) {
		fprintf(stderr, "macnv-probe: failed to open NVIDIA device on %s (%s): %s\n",
		        tg_sock, strerror(-rc), tinynv_last_error());
		return 1;
	}

	printf("macnv-probe: selected dev_id=%u PCI %04x:%04x rev 0x%02x class 0x%06x\n",
	       sel.dev_id, sel.vendor_id, sel.device_id, sel.revision_id, sel.class_code);
	printf("macnv-probe: firmware root=%s\n", fw_root);

	if (tinynv_init_with_pci(&pci) != TINYNV_OK) {
		fprintf(stderr, "macnv-probe: tinynv_init_with_pci failed: %s\n",
		        tinynv_last_error());
		if (pci.close)
			pci.close(&pci);
		return 1;
	}

	tinynv_device_t dev = NULL;
	if (tinynv_device_get(&dev, 0) != TINYNV_OK) {
		fprintf(stderr, "macnv-probe: tinynv_device_get failed: %s\n", tinynv_last_error());
		tinynv_shutdown();
		return 1;
	}

	tinynv_device_props_t props;
	if (tinynv_device_props(dev, &props) != TINYNV_OK) {
		fprintf(stderr, "macnv-probe: boot/props failed: %s\n", tinynv_last_error());
		tinynv_shutdown();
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
	printf("macnv-probe: PASS (clean GSP unload)\n");
	return 0;
}
