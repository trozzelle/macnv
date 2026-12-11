#if defined(__APPLE__)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#else
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "macnv_firmware.h"
#include "sha256.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static void mkdir_p(const char *path)
{
	char tmp[PATH_MAX];
	size_t len;
	size_t i;

	len = strlen(path);
	assert(len > 0 && len < sizeof(tmp));
	memcpy(tmp, path, len + 1);

	for (i = 1; i < len; i++) {
		if (tmp[i] == '/') {
			tmp[i] = '\0';
			assert(mkdir(tmp, 0700) == 0 || errno == EEXIST);
			tmp[i] = '/';
		}
	}
	assert(mkdir(tmp, 0700) == 0 || errno == EEXIST);
}

static void write_bytes(const char *path, const void *data, size_t n)
{
	int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);

	assert(fd >= 0);
	if (n > 0) {
		ssize_t nw = write(fd, data, n);

		assert(nw == (ssize_t)n);
	}
	assert(close(fd) == 0);
}

static void create_fw_stub(const char *root, const char *chip, const char *name, const char *body)
{
	char dir[PATH_MAX];
	char file[PATH_MAX];
	int n;

	n = snprintf(dir, sizeof(dir), "%s/nvidia/%s/gsp", root, chip);
	assert(n > 0 && (size_t)n < sizeof(dir));
	mkdir_p(dir);

	n = snprintf(file, sizeof(file), "%s/%s", dir, name);
	assert(n > 0 && (size_t)n < sizeof(file));
	write_bytes(file, body, strlen(body));
}

static void rm_rf_best_effort(const char *path)
{
	char cmd[PATH_MAX + 32];
	int n;

	/* Only remove temporary directories we created under /tmp. */
	assert(strncmp(path, "/tmp/macnv_fw_test_", 19) == 0);
	n = snprintf(cmd, sizeof(cmd), "rm -rf '%s'", path);
	if (n > 0 && (size_t)n < sizeof(cmd)) {
		(void)system(cmd);
	}
}

static void test_manifest(void)
{
	size_t count = 0;
	const struct macnv_fw_entry *entries;
	size_t i;

	entries = macnv_firmware_manifest(&count);
	assert(entries != NULL);
	assert(count == 10);
	assert(macnv_firmware_manifest(NULL) == entries);

	for (i = 0; i < count; i++) {
		size_t j;

		assert(entries[i].chip_dir != NULL && entries[i].chip_dir[0] != '\0');
		assert(entries[i].name != NULL && entries[i].name[0] != '\0');
		assert(entries[i].sha256 != NULL && strlen(entries[i].sha256) == 64);
		for (j = 0; j < 64; j++) {
			char c = entries[i].sha256[j];

			assert((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
		}
	}
}

static void test_explicit_and_normalization(const char *base)
{
	char valid_root[PATH_MAX];
	char nvidia_dir[PATH_MAX];
	char trailing_root[PATH_MAX];
	char trailing_nvidia[PATH_MAX];
	char empty_dir[PATH_MAX];
	char symlink_dir[PATH_MAX];
	char missing_dir[PATH_MAX];
	char out[PATH_MAX];
	int n;

	n = snprintf(valid_root, sizeof(valid_root), "%s/norm_fw", base);
	assert(n > 0 && (size_t)n < sizeof(valid_root));
	create_fw_stub(valid_root, "ga102", "gsp-570.144.bin", "stub-gsp");

	n = snprintf(empty_dir, sizeof(empty_dir), "%s/empty_dir", base);
	assert(n > 0 && (size_t)n < sizeof(empty_dir));
	mkdir_p(empty_dir);

	n = snprintf(symlink_dir, sizeof(symlink_dir), "%s/symlink_fw", base);
	assert(n > 0 && (size_t)n < sizeof(symlink_dir));
	assert(symlink(valid_root, symlink_dir) == 0);

	n = snprintf(missing_dir, sizeof(missing_dir), "%s/does_not_exist", base);
	assert(n > 0 && (size_t)n < sizeof(missing_dir));

	/* Set a valid MACNV_FW_DIR to prove explicit_dir never falls through on failure. */
	assert(setenv("MACNV_FW_DIR", valid_root, 1) == 0);

	assert(macnv_firmware_resolve(missing_dir, NULL, out, sizeof(out)) == -ENOENT);
	assert(out[0] == '\0');
	assert(macnv_firmware_resolve(empty_dir, NULL, out, sizeof(out)) == -ENOENT);
	assert(macnv_firmware_resolve(symlink_dir, NULL, out, sizeof(out)) == -ENOENT);

	/* Invalid output buffer arguments. */
	assert(macnv_firmware_resolve(valid_root, NULL, NULL, sizeof(out)) == -EINVAL);
	assert(macnv_firmware_resolve(valid_root, NULL, out, 0) == -EINVAL);
	assert(macnv_firmware_resolve(valid_root, NULL, out, 4) == -ENAMETOOLONG);

	/* Normalization: <root>, <root>/, <root>/nvidia, and <root>/nvidia/ all yield <root>. */
	assert(macnv_firmware_resolve(valid_root, NULL, out, sizeof(out)) == 0);
	assert(strcmp(out, valid_root) == 0);

	n = snprintf(trailing_root, sizeof(trailing_root), "%s/", valid_root);
	assert(n > 0 && (size_t)n < sizeof(trailing_root));
	assert(macnv_firmware_resolve(trailing_root, NULL, out, sizeof(out)) == 0);
	assert(strcmp(out, valid_root) == 0);

	n = snprintf(nvidia_dir, sizeof(nvidia_dir), "%s/nvidia", valid_root);
	assert(n > 0 && (size_t)n < sizeof(nvidia_dir));
	assert(macnv_firmware_resolve(nvidia_dir, NULL, out, sizeof(out)) == 0);
	assert(strcmp(out, valid_root) == 0);

	n = snprintf(trailing_nvidia, sizeof(trailing_nvidia), "%s/nvidia/", valid_root);
	assert(n > 0 && (size_t)n < sizeof(trailing_nvidia));
	assert(macnv_firmware_resolve(trailing_nvidia, NULL, out, sizeof(out)) == 0);
	assert(strcmp(out, valid_root) == 0);
}

static void test_fallback_order(const char *base)
{
	char env_fw[PATH_MAX];
	char xdg_home[PATH_MAX];
	char xdg_fw[PATH_MAX];
	char fake_home[PATH_MAX];
	char home_fw[PATH_MAX];
	char empty_xdg[PATH_MAX];
	char exe1_prefix[PATH_MAX];
	char exe1_fw[PATH_MAX];
	char exe1_path[PATH_MAX];
	char exe2_prefix[PATH_MAX];
	char exe2_fw[PATH_MAX];
	char exe2_path[PATH_MAX];
	char missing_exe[PATH_MAX];
	char out[PATH_MAX];
	int n;

	n = snprintf(env_fw, sizeof(env_fw), "%s/fb_env", base);
	assert(n > 0 && (size_t)n < sizeof(env_fw));
	create_fw_stub(env_fw, "gb202", "fmc-570.144.bin", "env");

	n = snprintf(xdg_home, sizeof(xdg_home), "%s/fb_xdg", base);
	assert(n > 0 && (size_t)n < sizeof(xdg_home));
	n = snprintf(xdg_fw, sizeof(xdg_fw), "%s/macnv/firmware", xdg_home);
	assert(n > 0 && (size_t)n < sizeof(xdg_fw));
	create_fw_stub(xdg_fw, "ad102", "bootloader-570.144.bin", "xdg");

	n = snprintf(fake_home, sizeof(fake_home), "%s/fb_home", base);
	assert(n > 0 && (size_t)n < sizeof(fake_home));
	n = snprintf(home_fw, sizeof(home_fw), "%s/.local/share/macnv/firmware", fake_home);
	assert(n > 0 && (size_t)n < sizeof(home_fw));
	create_fw_stub(home_fw, "ga102", "bootloader-570.144.bin", "home");

	n = snprintf(empty_xdg, sizeof(empty_xdg), "%s/fb_empty_xdg", base);
	assert(n > 0 && (size_t)n < sizeof(empty_xdg));
	mkdir_p(empty_xdg);

	n = snprintf(exe1_prefix, sizeof(exe1_prefix), "%s/fb_exe1", base);
	assert(n > 0 && (size_t)n < sizeof(exe1_prefix));
	n = snprintf(exe1_fw, sizeof(exe1_fw), "%s/share/macnv/firmware", exe1_prefix);
	assert(n > 0 && (size_t)n < sizeof(exe1_fw));
	create_fw_stub(exe1_fw, "gb202", "bootloader-570.144.bin", "exe1");
	n = snprintf(exe1_path, sizeof(exe1_path), "%s/bin/macnvd", exe1_prefix);
	assert(n > 0 && (size_t)n < sizeof(exe1_path));

	n = snprintf(exe2_prefix, sizeof(exe2_prefix), "%s/fb_exe2", base);
	assert(n > 0 && (size_t)n < sizeof(exe2_prefix));
	n = snprintf(exe2_fw, sizeof(exe2_fw), "%s/share/macnv/firmware", exe2_prefix);
	assert(n > 0 && (size_t)n < sizeof(exe2_fw));
	create_fw_stub(exe2_fw, "gb202", "bootloader-570.144.bin", "exe2");
	n = snprintf(exe2_path, sizeof(exe2_path), "%s/libexec/macnv/macnvd", exe2_prefix);
	assert(n > 0 && (size_t)n < sizeof(exe2_path));

	n = snprintf(missing_exe, sizeof(missing_exe), "%s/no_prefix/bin/macnvd", base);
	assert(n > 0 && (size_t)n < sizeof(missing_exe));

	/* 1. MACNV_FW_DIR wins over XDG_DATA_HOME and exe_path. */
	assert(setenv("MACNV_FW_DIR", env_fw, 1) == 0);
	assert(setenv("XDG_DATA_HOME", xdg_home, 1) == 0);
	assert(setenv("HOME", fake_home, 1) == 0);
	assert(macnv_firmware_resolve(NULL, exe1_path, out, sizeof(out)) == 0);
	assert(strcmp(out, env_fw) == 0);

	/* Empty explicit_dir behaves as unset and uses fallback order. */
	assert(macnv_firmware_resolve("", exe1_path, out, sizeof(out)) == 0);
	assert(strcmp(out, env_fw) == 0);

	/* 2. Unset MACNV_FW_DIR -> falls back to XDG_DATA_HOME/macnv/firmware. */
	assert(unsetenv("MACNV_FW_DIR") == 0);
	assert(macnv_firmware_resolve(NULL, exe1_path, out, sizeof(out)) == 0);
	assert(strcmp(out, xdg_fw) == 0);

	/* 3. Unset XDG_DATA_HOME -> falls back to $HOME/.local/share/macnv/firmware. */
	assert(unsetenv("XDG_DATA_HOME") == 0);
	assert(macnv_firmware_resolve(NULL, exe1_path, out, sizeof(out)) == 0);
	assert(strcmp(out, home_fw) == 0);

	/* 4. Empty XDG_DATA_HOME -> falls back to exe_path (../share/macnv/firmware). */
	assert(setenv("XDG_DATA_HOME", empty_xdg, 1) == 0);
	assert(macnv_firmware_resolve(NULL, exe1_path, out, sizeof(out)) == 0);
	assert(strcmp(out, exe1_fw) == 0);

	/* 5. exe_path two levels deep (../../share/macnv/firmware). */
	assert(macnv_firmware_resolve(NULL, exe2_path, out, sizeof(out)) == 0);
	assert(strcmp(out, exe2_fw) == 0);

	/* 6. Nothing valid anywhere -> -ENOENT. */
	assert(macnv_firmware_resolve(NULL, missing_exe, out, sizeof(out)) == -ENOENT);
}

static void test_verify_chip(const char *base)
{
	char fw_root[PATH_MAX];
	char gsp_path[PATH_MAX];
	char sym_target[PATH_MAX];
	char err[512];
	uint8_t digest[32];
	char hex1[65];
	char hex2[65];
	const char payload1[] = "synthetic-firmware-bytes-v1";
	const char payload2[] = "synthetic-firmware-bytes-v2";
	int n;
	int rc;

	n = snprintf(fw_root, sizeof(fw_root), "%s/verify_fw", base);
	assert(n > 0 && (size_t)n < sizeof(fw_root));
	mkdir_p(fw_root);

	/* Invalid arguments and unknown chip. */
	assert(macnv_firmware_verify_chip(NULL, "gb202", err, sizeof(err)) == -EINVAL);
	assert(macnv_firmware_verify_chip(fw_root, NULL, err, sizeof(err)) == -EINVAL);
	assert(macnv_firmware_verify_chip(fw_root, "nv999", err, sizeof(err)) == -EINVAL);
	assert(strstr(err, "nv999") != NULL);

	/* Missing nvidia directory. */
	assert(macnv_firmware_verify_chip(fw_root, "gb202", err, sizeof(err)) == -ENOENT);

	/* Create ad102 files but omit shared ga102/gsp-570.144.bin -> missing file failure. */
	create_fw_stub(fw_root, "ad102", "booter_load-570.144.bin", "a");
	create_fw_stub(fw_root, "ad102", "booter_unload-570.144.bin", "b");
	create_fw_stub(fw_root, "ad102", "bootloader-570.144.bin", "c");
	create_fw_stub(fw_root, "ad102", "scrubber-570.144.bin", "d");

	rc = macnv_firmware_verify_chip(fw_root, "ad102", err, sizeof(err));
	assert(rc == -ENOENT);
	assert(strstr(err, "ga102") != NULL);

	/* Symlinked firmware file must be rejected via O_NOFOLLOW. */
	n = snprintf(sym_target, sizeof(sym_target), "%s/sym_target.bin", base);
	assert(n > 0 && (size_t)n < sizeof(sym_target));
	write_bytes(sym_target, payload1, sizeof(payload1) - 1);

	n = snprintf(gsp_path, sizeof(gsp_path), "%s/nvidia/ga102/gsp", fw_root);
	assert(n > 0 && (size_t)n < sizeof(gsp_path));
	mkdir_p(gsp_path);
	n = snprintf(gsp_path, sizeof(gsp_path), "%s/nvidia/ga102/gsp/gsp-570.144.bin", fw_root);
	assert(n > 0 && (size_t)n < sizeof(gsp_path));
	assert(symlink(sym_target, gsp_path) == 0);

	rc = macnv_firmware_verify_chip(fw_root, "ad102", err, sizeof(err));
	assert(rc == -ELOOP);
	assert(unlink(gsp_path) == 0);

	/* Tampered bytes fail with SHA-256 mismatch and report the actual digest. */
	write_bytes(gsp_path, payload1, sizeof(payload1) - 1);
	tinynv_sha256(payload1, sizeof(payload1) - 1, digest);
	tinynv_sha256_hex(digest, hex1);

	rc = macnv_firmware_verify_chip(fw_root, "ad102", err, sizeof(err));
	assert(rc == -EBADMSG);
	assert(strstr(err, "SHA-256 mismatch") != NULL);
	assert(strstr(err, hex1) != NULL);

	/* Flip a byte -> digest changes and still fails with -EBADMSG. */
	write_bytes(gsp_path, payload2, sizeof(payload2) - 1);
	tinynv_sha256(payload2, sizeof(payload2) - 1, digest);
	tinynv_sha256_hex(digest, hex2);
	assert(strcmp(hex1, hex2) != 0);

	rc = macnv_firmware_verify_chip(fw_root, "ad102", err, sizeof(err));
	assert(rc == -EBADMSG);
	assert(strstr(err, hex2) != NULL);

	/* Non-regular file (directory at firmware file path) must be rejected. */
	assert(unlink(gsp_path) == 0);
	mkdir_p(gsp_path);
	rc = macnv_firmware_verify_chip(fw_root, "ad102", err, sizeof(err));
	assert(rc == -EINVAL);
	assert(strstr(err, "not a regular file") != NULL);
}

int main(void)
{
	char tmp_tmpl[] = "/tmp/macnv_fw_test_XXXXXX";
	char *base;

	base = mkdtemp(tmp_tmpl);
	assert(base != NULL);

	test_manifest();
	test_explicit_and_normalization(base);
	test_fallback_order(base);
	test_verify_chip(base);

	rm_rf_best_effort(base);
	puts("test_macnv_firmware: PASS");
	return 0;
}
