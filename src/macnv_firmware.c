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

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static const struct macnv_fw_entry g_fw_manifest[] = {
	{
		.chip_dir = "gb202",
		.name = "fmc-570.144.bin",
		.sha256 = "cb59a35c1d4bd1274d7267fd10243c29f843ff41c851b9cbd59f5af2ddd7fece",
	},
	{
		.chip_dir = "gb202",
		.name = "bootloader-570.144.bin",
		.sha256 = "d40b48e431d1707dc77af3605db358ed7a32ebfc2830eb74de2eddb4d3025071",
	},
	{
		.chip_dir = "ga102",
		.name = "gsp-570.144.bin",
		.sha256 = "a8c3ebeed280323aedb51c061f321e73379cce7a9ae643a33dd03915df027f7f",
	},
	{
		.chip_dir = "ga102",
		.name = "booter_load-570.144.bin",
		.sha256 = "4497e3eff7e95c774b8a569d17b27c08c9650158d10b229d2be81cdcad9a085b",
	},
	{
		.chip_dir = "ga102",
		.name = "booter_unload-570.144.bin",
		.sha256 = "8e63db5b78d7d3e349f20a2d11099c3d7109081393cb09ffc0a28133324ae009",
	},
	{
		.chip_dir = "ga102",
		.name = "bootloader-570.144.bin",
		.sha256 = "82428f532240727e95bb3083fbaaba9b2cc7b937314323f2d546ce7245f27fad",
	},
	{
		.chip_dir = "ad102",
		.name = "booter_load-570.144.bin",
		.sha256 = "8b293e19b637c5e22c87a2428d1c71bb13e0904e8a88ac6b3c6c1f2679c6e37a",
	},
	{
		.chip_dir = "ad102",
		.name = "booter_unload-570.144.bin",
		.sha256 = "975b85a14ded8e430d30f000c3c1afdd55c15dee04f35ff9dfd876acd7e67186",
	},
	{
		.chip_dir = "ad102",
		.name = "bootloader-570.144.bin",
		.sha256 = "65ab2e6b6e0fca95365c4deac79a34582abcfeb15b6ae234138f22e7183118a8",
	},
	{
		.chip_dir = "ad102",
		.name = "scrubber-570.144.bin",
		.sha256 = "c397358e5c4258dab070966589c7b172eb00771fd15d0bb74b8e22f327c1909b",
	},
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
static void set_err(char *err_buf, size_t err_sz, const char *fmt, ...)
{
	va_list ap;

	if (err_buf == NULL || err_sz == 0) {
		return;
	}
	va_start(ap, fmt);
	(void)vsnprintf(err_buf, err_sz, fmt, ap);
	va_end(ap);
}

static int copy_path_strip_slashes(const char *src, char *dst, size_t dst_sz)
{
	size_t len;

	if (src == NULL || src[0] == '\0') {
		return -EINVAL;
	}
	len = strlen(src);
	while (len > 1 && src[len - 1] == '/') {
		len--;
	}
	if (len >= dst_sz) {
		return -ENAMETOOLONG;
	}
	memcpy(dst, src, len);
	dst[len] = '\0';
	return 0;
}

static bool has_bin_suffix(const char *name)
{
	size_t len = strlen(name);

	return len > 4 && strcmp(name + len - 4, ".bin") == 0;
}

static bool gsp_dir_has_bin(int gsp_fd)
{
	DIR *dir;
	struct dirent *de;
	bool found = false;

	dir = fdopendir(gsp_fd);
	if (dir == NULL) {
		close(gsp_fd);
		return false;
	}

	while ((de = readdir(dir)) != NULL) {
		struct stat st;

		if (de->d_name[0] == '.' &&
		    (de->d_name[1] == '\0' || (de->d_name[1] == '.' && de->d_name[2] == '\0'))) {
			continue;
		}
		if (!has_bin_suffix(de->d_name)) {
			continue;
		}
		if (fstatat(dirfd(dir), de->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0 &&
		    S_ISREG(st.st_mode)) {
			found = true;
			break;
		}
	}

	closedir(dir);
	return found;
}

static bool probe_fw_root(const char *root)
{
	const int dir_flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW;
	int root_fd;
	int nvidia_fd;
	DIR *nvidia_dir;
	struct dirent *de;
	bool found = false;

	root_fd = open(root, dir_flags);
	if (root_fd < 0) {
		return false;
	}

	nvidia_fd = openat(root_fd, "nvidia", dir_flags);
	close(root_fd);
	if (nvidia_fd < 0) {
		return false;
	}

	nvidia_dir = fdopendir(nvidia_fd);
	if (nvidia_dir == NULL) {
		close(nvidia_fd);
		return false;
	}

	while ((de = readdir(nvidia_dir)) != NULL) {
		int chip_fd;
		int gsp_fd;

		if (de->d_name[0] == '.' &&
		    (de->d_name[1] == '\0' || (de->d_name[1] == '.' && de->d_name[2] == '\0'))) {
			continue;
		}
		chip_fd = openat(dirfd(nvidia_dir), de->d_name, dir_flags);
		if (chip_fd < 0) {
			continue;
		}
		gsp_fd = openat(chip_fd, "gsp", dir_flags);
		close(chip_fd);
		if (gsp_fd < 0) {
			continue;
		}
		if (gsp_dir_has_bin(gsp_fd)) {
			found = true;
			break;
		}
	}

	closedir(nvidia_dir);
	return found;
}

static int store_root(const char *root, char *out_root, size_t out_root_sz)
{
	size_t len = strlen(root);

	if (len + 1 > out_root_sz) {
		return -ENAMETOOLONG;
	}
	memcpy(out_root, root, len + 1);
	return 0;
}

static int try_candidate(const char *cand, char *out_root, size_t out_root_sz)
{
	char norm[PATH_MAX];
	char parent[PATH_MAX];
	size_t len;
	int rc;

	rc = copy_path_strip_slashes(cand, norm, sizeof(norm));
	if (rc != 0) {
		return rc;
	}

	if (probe_fw_root(norm)) {
		return store_root(norm, out_root, out_root_sz);
	}

	len = strlen(norm);
	if (len == 6 && strcmp(norm, "nvidia") == 0) {
		parent[0] = '.';
		parent[1] = '\0';
	} else if (len == 7 && strcmp(norm, "/nvidia") == 0) {
		parent[0] = '/';
		parent[1] = '\0';
	} else if (len > 7 && strcmp(norm + len - 7, "/nvidia") == 0) {
		size_t plen = len - 7;

		while (plen > 1 && norm[plen - 1] == '/') {
			plen--;
		}
		memcpy(parent, norm, plen);
		parent[plen] = '\0';
	} else {
		return -ENOENT;
	}

	if (probe_fw_root(parent)) {
		return store_root(parent, out_root, out_root_sz);
	}
	return -ENOENT;
}

static int dirname_of(const char *path, char *out, size_t out_sz)
{
	char tmp[PATH_MAX];
	char *slash;
	size_t len;
	int rc;

	rc = copy_path_strip_slashes(path, tmp, sizeof(tmp));
	if (rc != 0) {
		return rc;
	}

	slash = strrchr(tmp, '/');
	if (slash == NULL) {
		if (out_sz < 2) {
			return -ENAMETOOLONG;
		}
		out[0] = '.';
		out[1] = '\0';
		return 0;
	}
	if (slash == tmp) {
		if (out_sz < 2) {
			return -ENAMETOOLONG;
		}
		out[0] = '/';
		out[1] = '\0';
		return 0;
	}

	len = (size_t)(slash - tmp);
	while (len > 1 && tmp[len - 1] == '/') {
		len--;
	}
	if (len >= out_sz) {
		return -ENAMETOOLONG;
	}
	memcpy(out, tmp, len);
	out[len] = '\0';
	return 0;
}

static int join_parent_share(const char *dir, int levels, char *out, size_t out_sz)
{
	char cur[PATH_MAX];
	int i;
	int n;

	if (copy_path_strip_slashes(dir, cur, sizeof(cur)) != 0) {
		return -ENAMETOOLONG;
	}

	for (i = 0; i < levels; i++) {
		char *slash;
		const char *base;

		if (strcmp(cur, "/") == 0) {
			break;
		}
		slash = strrchr(cur, '/');
		base = (slash != NULL) ? slash + 1 : cur;
		if (strcmp(base, ".") == 0) {
			if (slash == NULL) {
				strcpy(cur, "..");
			} else {
				size_t prefix_len = (size_t)(slash - cur);

				if (prefix_len + 4 >= sizeof(cur)) {
					return -ENAMETOOLONG;
				}
				memcpy(cur + prefix_len, "/..", 4);
			}
		} else if (strcmp(base, "..") == 0) {
			size_t clen = strlen(cur);

			if (clen + 4 >= sizeof(cur)) {
				return -ENAMETOOLONG;
			}
			memcpy(cur + clen, "/..", 4);
		} else if (slash == NULL) {
			strcpy(cur, ".");
		} else if (slash == cur) {
			cur[1] = '\0';
		} else {
			size_t len = (size_t)(slash - cur);

			while (len > 1 && cur[len - 1] == '/') {
				len--;
			}
			cur[len] = '\0';
		}
	}

	if (strcmp(cur, "/") == 0) {
		n = snprintf(out, out_sz, "/share/macnv/firmware");
	} else if (strcmp(cur, ".") == 0) {
		n = snprintf(out, out_sz, "share/macnv/firmware");
	} else {
		n = snprintf(out, out_sz, "%s/share/macnv/firmware", cur);
	}
	if (n < 0 || (size_t)n >= out_sz) {
		return -ENAMETOOLONG;
	}
	return 0;
}

static int try_exe_candidates(const char *exe, char *out_root, size_t out_root_sz)
{
	char exe_dir[PATH_MAX];
	char cand[PATH_MAX];
	int level;
	int rc;

	if (dirname_of(exe, exe_dir, sizeof(exe_dir)) != 0) {
		return -ENOENT;
	}

	for (level = 1; level <= 2; level++) {
		if (join_parent_share(exe_dir, level, cand, sizeof(cand)) != 0) {
			continue;
		}
		rc = try_candidate(cand, out_root, out_root_sz);
		if (rc == 0 || rc == -ENAMETOOLONG) {
			return rc;
		}
	}
	return -ENOENT;
}

static int get_self_exe_path(char *out, size_t out_sz)
{
#ifdef __APPLE__
	uint32_t sz;

	if (out_sz == 0) {
		return -EINVAL;
	}
	sz = (out_sz > UINT32_MAX) ? UINT32_MAX : (uint32_t)out_sz;
	if (_NSGetExecutablePath(out, &sz) == 0) {
		return 0;
	}
	return -ENAMETOOLONG;
#elif defined(__linux__)
	ssize_t n;

	if (out_sz < 2) {
		return -EINVAL;
	}
	n = readlink("/proc/self/exe", out, out_sz - 1);
	if (n <= 0 || (size_t)n >= out_sz - 1) {
		return -ENOENT;
	}
	out[n] = '\0';
	return 0;
#else
	(void)out;
	(void)out_sz;
	return -ENOENT;
#endif
}

int macnv_firmware_resolve(const char *explicit_dir, const char *exe_path, char *out_root,
                           size_t out_root_sz)
{
	const char *env_val;
	char cand[PATH_MAX];
	char exe_buf[PATH_MAX];
	char real_exe[PATH_MAX];
	const char *exe_src;
	int rc;

	if (out_root == NULL || out_root_sz == 0) {
		return -EINVAL;
	}
	out_root[0] = '\0';

	if (explicit_dir != NULL && explicit_dir[0] != '\0') {
		rc = try_candidate(explicit_dir, out_root, out_root_sz);
		if (rc == 0 || rc == -ENAMETOOLONG) {
			return rc;
		}
		return -ENOENT;
	}

	env_val = getenv("MACNV_FW_DIR");
	if (env_val != NULL && env_val[0] != '\0') {
		rc = try_candidate(env_val, out_root, out_root_sz);
		if (rc == 0 || rc == -ENAMETOOLONG) {
			return rc;
		}
		return -ENOENT;
	}

	env_val = getenv("XDG_DATA_HOME");
	if (env_val != NULL && env_val[0] != '\0') {
		char base[PATH_MAX];

		if (copy_path_strip_slashes(env_val, base, sizeof(base)) == 0) {
			int n = (strcmp(base, "/") == 0)
			                ? snprintf(cand, sizeof(cand), "/macnv/firmware")
			                : snprintf(cand, sizeof(cand), "%s/macnv/firmware", base);

			if (n > 0 && (size_t)n < sizeof(cand)) {
				rc = try_candidate(cand, out_root, out_root_sz);
				if (rc == 0 || rc == -ENAMETOOLONG) {
					return rc;
				}
			}
		}
	} else {
		const char *home = getenv("HOME");

		if (home != NULL && home[0] != '\0') {
			char base[PATH_MAX];

			if (copy_path_strip_slashes(home, base, sizeof(base)) == 0) {
				int n = (strcmp(base, "/") == 0)
				                ? snprintf(cand, sizeof(cand),
				                           "/.local/share/macnv/firmware")
				                : snprintf(cand, sizeof(cand),
				                           "%s/.local/share/macnv/firmware", base);

				if (n > 0 && (size_t)n < sizeof(cand)) {
					rc = try_candidate(cand, out_root, out_root_sz);
					if (rc == 0 || rc == -ENAMETOOLONG) {
						return rc;
					}
				}
			}
		}
	}

	exe_src = NULL;
	if (exe_path != NULL && exe_path[0] != '\0') {
		exe_src = exe_path;
	} else if (get_self_exe_path(exe_buf, sizeof(exe_buf)) == 0) {
		exe_src = exe_buf;
	}

	if (exe_src != NULL) {
		rc = try_exe_candidates(exe_src, out_root, out_root_sz);
		if (rc == 0 || rc == -ENAMETOOLONG) {
			return rc;
		}
		if (realpath(exe_src, real_exe) != NULL && strcmp(real_exe, exe_src) != 0) {
			rc = try_exe_candidates(real_exe, out_root, out_root_sz);
			if (rc == 0 || rc == -ENAMETOOLONG) {
				return rc;
			}
		}
	}

	return -ENOENT;
}

static bool is_known_chip(const char *chip_dir)
{
	size_t i;
	size_t count = sizeof(g_fw_manifest) / sizeof(g_fw_manifest[0]);

	for (i = 0; i < count; i++) {
		if (strcmp(g_fw_manifest[i].chip_dir, chip_dir) == 0) {
			return true;
		}
	}
	return false;
}

static int verify_one_entry(int nvidia_fd, const char *fw_root, const struct macnv_fw_entry *entry,
                            char *err_buf, size_t err_sz)
{
	const int dir_flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW;
	int chip_fd;
	int gsp_fd;
	int file_fd;
	struct stat st;
	tinynv_sha256_t sha;
	uint8_t buf[16384];
	uint8_t digest[32];
	char hex[65];

	chip_fd = openat(nvidia_fd, entry->chip_dir, dir_flags);
	if (chip_fd < 0) {
		int err = errno;

		set_err(err_buf, err_sz, "missing firmware directory %s/nvidia/%s: %s", fw_root,
		        entry->chip_dir, strerror(err));
		return -err;
	}

	gsp_fd = openat(chip_fd, "gsp", dir_flags);
	close(chip_fd);
	if (gsp_fd < 0) {
		int err = errno;

		set_err(err_buf, err_sz, "missing firmware directory %s/nvidia/%s/gsp: %s", fw_root,
		        entry->chip_dir, strerror(err));
		return -err;
	}

	file_fd = openat(gsp_fd, entry->name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
	close(gsp_fd);
	if (file_fd < 0) {
		int err = errno;

		set_err(err_buf, err_sz, "cannot open firmware %s/nvidia/%s/gsp/%s: %s", fw_root,
		        entry->chip_dir, entry->name, strerror(err));
		return -err;
	}

	if (fstat(file_fd, &st) != 0) {
		int err = errno;

		close(file_fd);
		set_err(err_buf, err_sz, "cannot stat firmware %s/nvidia/%s/gsp/%s: %s", fw_root,
		        entry->chip_dir, entry->name, strerror(err));
		return -err;
	}
	if (!S_ISREG(st.st_mode)) {
		close(file_fd);
		set_err(err_buf, err_sz, "firmware %s/nvidia/%s/gsp/%s is not a regular file",
		        fw_root, entry->chip_dir, entry->name);
		return -EINVAL;
	}

	tinynv_sha256_init(&sha);
	for (;;) {
		ssize_t nr = read(file_fd, buf, sizeof(buf));

		if (nr < 0) {
			if (errno == EINTR) {
				continue;
			}
			{
				int err = errno;

				close(file_fd);
				set_err(err_buf, err_sz, "read error on %s/nvidia/%s/gsp/%s: %s",
				        fw_root, entry->chip_dir, entry->name, strerror(err));
				return -err;
			}
		}
		if (nr == 0) {
			break;
		}
		tinynv_sha256_update(&sha, buf, (size_t)nr);
	}
	close(file_fd);

	tinynv_sha256_final(&sha, digest);
	tinynv_sha256_hex(digest, hex);
	if (strcmp(hex, entry->sha256) != 0) {
		set_err(err_buf, err_sz,
		        "SHA-256 mismatch for %s/nvidia/%s/gsp/%s: got %s, expected %s", fw_root,
		        entry->chip_dir, entry->name, hex, entry->sha256);
		return -EBADMSG;
	}

	return 0;
}

int macnv_firmware_verify_chip(const char *fw_root, const char *chip_dir, char *err_buf,
                               size_t err_sz)
{
	const int dir_flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW;
	char root_norm[PATH_MAX];
	int root_fd;
	int nvidia_fd;
	size_t i;
	size_t count = sizeof(g_fw_manifest) / sizeof(g_fw_manifest[0]);
	int rc;

	if (err_buf != NULL && err_sz > 0) {
		err_buf[0] = '\0';
	}
	if (fw_root == NULL || fw_root[0] == '\0' || chip_dir == NULL || chip_dir[0] == '\0') {
		set_err(err_buf, err_sz, "invalid firmware root or chip directory");
		return -EINVAL;
	}
	if (!is_known_chip(chip_dir)) {
		set_err(err_buf, err_sz, "unknown firmware chip directory: %s", chip_dir);
		return -EINVAL;
	}

	rc = copy_path_strip_slashes(fw_root, root_norm, sizeof(root_norm));
	if (rc != 0) {
		set_err(err_buf, err_sz, "invalid firmware root path");
		return rc;
	}

	root_fd = open(root_norm, dir_flags);
	if (root_fd < 0) {
		int err = errno;

		set_err(err_buf, err_sz, "cannot open firmware root %s: %s", root_norm,
		        strerror(err));
		return -err;
	}

	nvidia_fd = openat(root_fd, "nvidia", dir_flags);
	close(root_fd);
	if (nvidia_fd < 0) {
		int err = errno;

		set_err(err_buf, err_sz, "cannot open firmware directory %s/nvidia: %s", root_norm,
		        strerror(err));
		return -err;
	}

	for (i = 0; i < count; i++) {
		const struct macnv_fw_entry *e = &g_fw_manifest[i];
		bool is_chip = strcmp(e->chip_dir, chip_dir) == 0;
		bool is_shared_gsp = strcmp(e->chip_dir, "ga102") == 0 &&
		                     strcmp(e->name, "gsp-570.144.bin") == 0;

		if (!is_chip && !is_shared_gsp) {
			continue;
		}
		rc = verify_one_entry(nvidia_fd, root_norm, e, err_buf, err_sz);
		if (rc != 0) {
			close(nvidia_fd);
			return rc;
		}
	}

	close(nvidia_fd);
	return 0;
}

const struct macnv_fw_entry *macnv_firmware_manifest(size_t *count_out)
{
	if (count_out != NULL) {
		*count_out = sizeof(g_fw_manifest) / sizeof(g_fw_manifest[0]);
	}
	return g_fw_manifest;
}
