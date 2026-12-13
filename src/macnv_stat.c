/*
 * macnv-stat: Dependency-free Wire v3 telemetry client for macnvd.
 */
#include "macnv/wire.h"

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void usage(FILE *out)
{
	fprintf(out, "Usage: macnv-stat [--socket PATH] [--json] [--sm-arch] [--watch [SEC]]\n");
}

static size_t sanitize_daemon_version(const char *raw, char *out, size_t out_sz)
{
	if (!out || out_sz == 0)
		return 0;
	size_t n = 0;
	if (raw) {
		for (size_t i = 0; raw[i] != '\0' && n + 1u < out_sz; ++i) {
			unsigned char c = (unsigned char)raw[i];
			if (c >= 0x21u && c <= 0x7eu)
				out[n++] = (char)c;
		}
	}
	out[n] = '\0';
	return n;
}

static void print_json_escaped(const char *s)
{
	putchar('"');
	for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
		if (*p == '"' || *p == '\\') {
			putchar('\\');
			putchar((int)*p);
		} else if (*p >= 0x20u) {
			putchar((int)*p);
		}
	}
	putchar('"');
}

static void print_json(const struct macnv_telemetry_resp *t)
{
	char daemon_ver[sizeof(t->daemon_version)];
	printf("{\n");
	printf("  \"version\": %u,\n", t->version);
	printf("  \"daemon_version\": ");
	if (sanitize_daemon_version(t->daemon_version, daemon_ver, sizeof(daemon_ver)) > 0)
		print_json_escaped(daemon_ver);
	else
		printf("null");
	printf(",\n");
	printf("  \"pci_vendor_id\": \"0x%04x\",\n", t->pci_vendor_id);
	printf("  \"pci_device_id\": \"0x%04x\",\n", t->pci_device_id);
	printf("  \"pci_revision_id\": \"0x%02x\",\n", t->pci_revision_id);
	printf("  \"cc_major\": %u,\n", t->cc_major);
	printf("  \"cc_minor\": %u,\n", t->cc_minor);
	printf("  \"sm_count\": %u,\n", t->sm_count);
	printf("  \"sm_arch\": ");
	print_json_escaped(t->sm_arch);
	printf(",\n  \"chip_name\": ");
	print_json_escaped(t->chip_name);
	printf(",\n  \"gpu_name\": ");
	print_json_escaped(t->gpu_name);
	printf(",\n  \"sensor_valid_mask\": %u,\n", t->sensor_valid_mask);
	if (t->sensor_valid_mask & MACNV_SENSOR_TEMP_VALID)
		printf("  \"gpu_temp_c\": %.2f,\n", (double)t->gpu_temp_mc / 1000.0);
	else
		printf("  \"gpu_temp_c\": null,\n");
	if (t->sensor_valid_mask & MACNV_SENSOR_MEM_TEMP_VALID)
		printf("  \"mem_temp_c\": %.2f,\n", (double)t->mem_temp_mc / 1000.0);
	else
		printf("  \"mem_temp_c\": null,\n");
	if (t->sensor_valid_mask & MACNV_SENSOR_POWER_VALID)
		printf("  \"gpu_power_w\": %.2f,\n", (double)t->gpu_power_mw / 1000.0);
	else
		printf("  \"gpu_power_w\": null,\n");
	if (t->sensor_valid_mask & MACNV_SENSOR_POWER_LIMIT_VALID)
		printf("  \"power_limit_w\": %.2f,\n", (double)t->power_limit_mw / 1000.0);
	else
		printf("  \"power_limit_w\": null,\n");
	if (t->sensor_valid_mask & MACNV_SENSOR_CLOCKS_VALID) {
		printf("  \"graphics_mhz\": %u,\n", t->graphics_mhz);
		printf("  \"memory_mhz\": %u,\n", t->memory_mhz);
		printf("  \"sm_mhz\": %u,\n", t->sm_mhz);
	} else {
		printf("  \"graphics_mhz\": null,\n");
		printf("  \"memory_mhz\": null,\n");
		printf("  \"sm_mhz\": null,\n");
	}
	if (t->sensor_valid_mask & MACNV_SENSOR_BUSY_VALID) {
		printf("  \"gpu_busy_pct\": %u,\n", t->gpu_busy_pct);
		printf("  \"mem_busy_pct\": %u,\n", t->mem_busy_pct);
	} else {
		printf("  \"gpu_busy_pct\": null,\n");
		printf("  \"mem_busy_pct\": null,\n");
	}
	if (t->sensor_valid_mask & MACNV_SENSOR_VRAM_VALID) {
		printf("  \"vram_total_bytes\": %llu,\n", (unsigned long long)t->vram_total_bytes);
		printf("  \"vram_free_bytes\": %llu,\n", (unsigned long long)t->vram_free_bytes);
	} else {
		printf("  \"vram_total_bytes\": null,\n");
		printf("  \"vram_free_bytes\": null,\n");
	}
	printf("  \"active_clients\": %u,\n", t->active_clients);
	printf("  \"uptime_ms\": %llu\n", (unsigned long long)t->uptime_ms);
	printf("}\n");
}

static void print_human(const struct macnv_telemetry_resp *t)
{
	printf("GPU:      %s (PCI %04x:%04x rev 0x%02x, %s, %u SMs)\n",
	       t->gpu_name[0] ? t->gpu_name : "unknown", t->pci_vendor_id, t->pci_device_id,
	       t->pci_revision_id, t->sm_arch[0] ? t->sm_arch : "sm_00", t->sm_count);
	if (t->sensor_valid_mask & MACNV_SENSOR_VRAM_VALID) {
		printf("VRAM:     %llu / %llu MiB free\n",
		       (unsigned long long)(t->vram_free_bytes >> 20),
		       (unsigned long long)(t->vram_total_bytes >> 20));
	} else {
		printf("VRAM:     n/a\n");
	}
	printf("Temp:     ");
	if (t->sensor_valid_mask & MACNV_SENSOR_TEMP_VALID)
		printf("%.1f C", (double)t->gpu_temp_mc / 1000.0);
	else
		printf("n/a");
	if (t->sensor_valid_mask & MACNV_SENSOR_MEM_TEMP_VALID)
		printf(" (mem %.1f C)", (double)t->mem_temp_mc / 1000.0);
	printf("\n");

	printf("Power:    ");
	if (t->sensor_valid_mask & MACNV_SENSOR_POWER_VALID)
		printf("%.1f W", (double)t->gpu_power_mw / 1000.0);
	else
		printf("n/a");
	if (t->sensor_valid_mask & MACNV_SENSOR_POWER_LIMIT_VALID)
		printf(" / %.1f W cap", (double)t->power_limit_mw / 1000.0);
	printf("\n");

	printf("Clocks:   ");
	if (t->sensor_valid_mask & MACNV_SENSOR_CLOCKS_VALID)
		printf("gfx %u MHz, mem %u MHz, sm %u MHz\n", t->graphics_mhz, t->memory_mhz,
		       t->sm_mhz);
	else
		printf("n/a\n");

	printf("Util:     ");
	if (t->sensor_valid_mask & MACNV_SENSOR_BUSY_VALID)
		printf("gpu %u%%, mem %u%%", t->gpu_busy_pct, t->mem_busy_pct);
	else
		printf("n/a");
	if (t->sensor_valid_mask & MACNV_SENSOR_PSTATE_VALID)
		printf(" (P%u)", t->pstate);
	printf("\n");

	printf("Daemon:   ");
	{
		char ver[sizeof(t->daemon_version)];
		if (sanitize_daemon_version(t->daemon_version, ver, sizeof(ver)) > 0)
			printf("v%s, ", ver);
	}
	printf("%u active client(s), uptime %.1f s\n", t->active_clients,
	       (double)t->uptime_ms / 1000.0);
}

int main(int argc, char **argv)
{
	const char *sock = getenv("MACNV_SOCKET");
	if (!sock || !sock[0])
		sock = MACNV_DEFAULT_SOCK_PATH;
	bool opt_json = false;
	bool opt_sm_arch = false;
	bool opt_watch = false;
	unsigned int watch_sec = 1u;

	for (int i = 1; i < argc; ++i) {
		if (strcmp(argv[i], "--socket") == 0 && i + 1 < argc) {
			sock = argv[++i];
		} else if (strcmp(argv[i], "--json") == 0) {
			opt_json = true;
		} else if (strcmp(argv[i], "--sm-arch") == 0) {
			opt_sm_arch = true;
		} else if (strcmp(argv[i], "--watch") == 0) {
			opt_watch = true;
			if (i + 1 < argc && argv[i + 1][0] != '-') {
				char *end = NULL;
				unsigned long v = strtoul(argv[i + 1], &end, 10);
				if (end && *end == '\0' && v > 0 && v <= 3600) {
					watch_sec = (unsigned int)v;
					++i;
				}
			}
		} else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
			usage(stdout);
			return 0;
		} else {
			fprintf(stderr, "macnv-stat: unknown option '%s'\n", argv[i]);
			usage(stderr);
			return 2;
		}
	}

	for (;;) {
		struct macnv_telemetry_resp t;
		int rc = macnv_wire_query_telemetry(sock, &t);
		if (rc != 0) {
			if (opt_json) {
				printf("{\"online\":false,\"socket\":");
				print_json_escaped(sock);
				printf(",\"error\":%d}\n", rc);
			} else if (!opt_sm_arch) {
				fprintf(stderr,
				        "macnv-stat: macnvd unreachable at %s (err %d)\n"
				        "  hint: start macnvd (e.g. macnvd --socket %s) "
				        "or verify TinyGPU.app is running\n",
				        sock, rc, sock);
			}
			return 1;
		}

		if (opt_sm_arch) {
			if (!t.sm_arch[0])
				return 1;
			printf("%s\n", t.sm_arch);
			return 0;
		}
		if (opt_json)
			print_json(&t);
		else
			print_human(&t);
		fflush(stdout);

		if (!opt_watch)
			return 0;
		sleep(watch_sec);
	}
}
