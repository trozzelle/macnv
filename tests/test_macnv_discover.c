#include "macnv/discover.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

static void write_file(const char *path, const char *content)
{
	FILE *f = fopen(path, "w");
	assert(f != NULL);
	fputs(content, f);
	fclose(f);
}

static void make_fake_prefix(const char *dir, const char *ver)
{
	char buf[1024];
	assert(mkdir(dir, 0755) == 0);
	snprintf(buf, sizeof(buf), "%s/bin", dir);
	assert(mkdir(buf, 0755) == 0);
	snprintf(buf, sizeof(buf), "%s/lib", dir);
	assert(mkdir(buf, 0755) == 0);
	snprintf(buf, sizeof(buf), "%s/share", dir);
	assert(mkdir(buf, 0755) == 0);
	snprintf(buf, sizeof(buf), "%s/share/macnv", dir);
	assert(mkdir(buf, 0755) == 0);

	snprintf(buf, sizeof(buf), "%s/bin/macnv-stat", dir);
	write_file(buf, "stub\n");
	snprintf(buf, sizeof(buf), "%s/bin/macnv-nvcc", dir);
	write_file(buf, "stub\n");
#if defined(__APPLE__)
	snprintf(buf, sizeof(buf), "%s/lib/libcuda.dylib", dir);
	write_file(buf, "stub\n");
	snprintf(buf, sizeof(buf), "%s/lib/libmacnv_wire.dylib", dir);
	write_file(buf, "stub\n");
#else
	snprintf(buf, sizeof(buf), "%s/lib/libcuda.so", dir);
	write_file(buf, "stub\n");
	snprintf(buf, sizeof(buf), "%s/lib/libmacnv_wire.so", dir);
	write_file(buf, "stub\n");
#endif
	snprintf(buf, sizeof(buf), "%s/share/macnv/VERSION", dir);
	write_file(buf, ver);
}

int main(void)
{
	char root[] = "/tmp/macnv_disc_XXXXXX";
	assert(mkdtemp(root) != NULL);

	char p1[1024], p2[1024], p3[1024], ucfg[1024], scfg[1024], sockp[1024];
	snprintf(p1, sizeof(p1), "%s/p1", root);
	snprintf(p2, sizeof(p2), "%s/p2", root);
	snprintf(p3, sizeof(p3), "%s/p3", root);
	make_fake_prefix(p1, "0.1.0-p1\n");
	make_fake_prefix(p2, "0.1.0-p2\n");
	make_fake_prefix(p3, "0.1.0-p3\n");

	snprintf(ucfg, sizeof(ucfg), "%s/user_sdk.json", root);
	snprintf(scfg, sizeof(scfg), "%s/sys_sdk.json", root);
	snprintf(sockp, sizeof(sockp), "%s/t.sock", root);

	char json[2048];
	snprintf(json, sizeof(json),
	         "{\"schema_version\":1,\"version\":\"0.1.0-u\",\"prefix\":\"%s\",\"socket\":\"%"
	         "s\"}\n",
	         p2, sockp);
	write_file(ucfg, json);

	/* Reject traversal path in system sdk.json */
	write_file(scfg, "{\"prefix\":\"/tmp/../etc\",\"socket\":\"/tmp/macnvd.sock\"}\n");

	const char *search[] = {p3};
	struct macnv_discover_opts opts = {
		.user_config_path = ucfg,
		.system_config_path = scfg,
		.search_prefixes = search,
		.search_prefix_count = 1,
		.ignore_env = true,
	};

	struct macnv_discovery d;
	assert(macnv_discover_with_opts(&opts, &d) == 0);
	assert(d.source == MACNV_DISCOVER_USER_CONFIG);
	assert(strcmp(d.prefix, p2) == 0);
	assert(strcmp(d.socket_path, sockp) == 0);
	assert(strcmp(d.version, "0.1.0-u") == 0);
	assert(d.cuda_lib[0] != '\0');
	assert(d.nvcc[0] != '\0');
	assert(!d.vulkan_lib[0] && !d.vulkan_icd[0]);
	char lib[1024], icd[1024];
	snprintf(lib, sizeof(lib), "%s/custom.dylib", root);
	snprintf(icd, sizeof(icd), "%s/driver.json", root);
	write_file(lib, "nvk");
	write_file(icd, "{}");
	snprintf(json, sizeof(json),
	         "{\"prefix\":\"%s\",\"libraries\":{\"vulkan\":\"%s\"},\"vulkan_icd\":\"%s\"}", p2,
	         lib, icd);
	write_file(ucfg, json);
	assert(macnv_discover_with_opts(&opts, &d) == 0);
	assert(!strcmp(d.vulkan_lib, lib) && !strcmp(d.vulkan_icd, icd));

	/* Disable user config -> traversal system config rejected -> well-known fallback */
	opts.user_config_path = "";
	assert(macnv_discover_with_opts(&opts, &d) == 0);
	assert(d.source == MACNV_DISCOVER_WELL_KNOWN);
	assert(strcmp(d.prefix, p3) == 0);
	assert(strcmp(d.version, "0.1.0-p3") == 0);

	/* Env override wins */
	assert(setenv("MACNV_HOME", p1, 1) == 0);
	assert(setenv("MACNV_VULKAN_LIB", lib, 1) == 0);
	assert(setenv("MACNV_VULKAN_ICD", icd, 1) == 0);
	opts.ignore_env = false;
	assert(macnv_discover_with_opts(&opts, &d) == 0);
	assert(d.source == MACNV_DISCOVER_ENV);
	assert(strcmp(d.prefix, p1) == 0);
	assert(!strcmp(d.vulkan_lib, lib) && !strcmp(d.vulkan_icd, icd));
	unsetenv("MACNV_VULKAN_LIB");
	unsetenv("MACNV_VULKAN_ICD");
	unsetenv("MACNV_HOME");

	/* Liveness probe: offline then online */
	assert(!macnv_discover_daemon_online(sockp));
	int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
	assert(sfd >= 0);
	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sockp);
	assert(bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
	assert(listen(sfd, 4) == 0);
	assert(macnv_discover_daemon_online(sockp));
	close(sfd);
	unlink(sockp);

	puts("test_macnv_discover: PASS");
	return 0;
}
