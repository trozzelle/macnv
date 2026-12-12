/*
 * macnv/discover.h — Zero-dependency C11/C++ discovery helper for macnv.
 *
 * SPDX-License-Identifier: MIT
 *
 * Locates an installed macnv prefix, daemon socket, nvcc driver, and runtime
 * shared libraries without shelling out or linking against macnv internals.
 *
 * Resolution order:
 *   1. Environment overrides (MACNV_HOME, MACNV_SOCKET, MACNV_CUDA_LIB,
 *      MACNV_CUDART_LIB, MACNV_CUBLAS_LIB, MACNV_WIRE_LIB, MACNV_METAL_LIB)
 *   2. User pointer:   ~/.config/macnv/sdk.json
 *   3. System pointer: /Library/Application Support/macnv/sdk.json
 *   4. Well-known prefixes:
 *        /opt/macnv
 *        /opt/homebrew/opt/macnv/libexec
 *        /usr/local/opt/macnv/libexec
 *        ~/.local/macnv
 */
#ifndef MACNV_DISCOVER_H
#define MACNV_DISCOVER_H

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MACNV_DISCOVER_PATH_MAX 1024u
#define MACNV_DISCOVER_VERSION_MAX 64u
#define MACNV_DISCOVER_MAX_CONFIG_BYTES 65536u
#define MACNV_DISCOVER_DEFAULT_SOCKET "/tmp/macnvd.sock"

enum macnv_discover_source {
	MACNV_DISCOVER_NONE = 0,
	MACNV_DISCOVER_ENV = 1,
	MACNV_DISCOVER_USER_CONFIG = 2,
	MACNV_DISCOVER_SYSTEM_CONFIG = 3,
	MACNV_DISCOVER_WELL_KNOWN = 4,
};

struct macnv_discovery {
	enum macnv_discover_source source;
	char version[MACNV_DISCOVER_VERSION_MAX];
	char prefix[MACNV_DISCOVER_PATH_MAX];
	char socket_path[MACNV_DISCOVER_PATH_MAX];
	char nvcc[MACNV_DISCOVER_PATH_MAX];
	char wire_lib[MACNV_DISCOVER_PATH_MAX];
	char cuda_lib[MACNV_DISCOVER_PATH_MAX];
	char cudart_lib[MACNV_DISCOVER_PATH_MAX];
	char cublas_lib[MACNV_DISCOVER_PATH_MAX];
	char metal_lib[MACNV_DISCOVER_PATH_MAX];
	char vulkan_lib[MACNV_DISCOVER_PATH_MAX];
	char vulkan_icd[MACNV_DISCOVER_PATH_MAX];
};

struct macnv_discover_opts {
	const char *user_config_path;
	const char *system_config_path;
	const char *const *search_prefixes;
	size_t search_prefix_count;
	bool ignore_env;
};

static inline bool macnv_discover__is_safe_abs_path(const char *p)
{
	if (!p || p[0] != '/')
		return false;
	size_t len = 0;
	const char *seg = p + 1;
	for (const char *c = p; *c != '\0'; ++c) {
		++len;
		if (len >= MACNV_DISCOVER_PATH_MAX)
			return false;
		if (*c == '/') {
			if ((size_t)(c - seg) == 2u && seg[0] == '.' && seg[1] == '.')
				return false;
			seg = c + 1;
		}
	}
	if (len == 0)
		return false;
	if ((size_t)((p + len) - seg) == 2u && seg[0] == '.' && seg[1] == '.')
		return false;
	return true;
}

static inline void macnv_discover__copy_str(char *dst, size_t dst_sz, const char *src)
{
	if (!dst || dst_sz == 0)
		return;
	if (!src) {
		dst[0] = '\0';
		return;
	}
	size_t n = strlen(src);
	if (n >= dst_sz)
		n = dst_sz - 1u;
	memcpy(dst, src, n);
	dst[n] = '\0';
}

static inline void macnv_discover__strip_slashes(char *p)
{
	if (!p)
		return;
	size_t len = strlen(p);
	while (len > 1u && p[len - 1u] == '/') {
		p[len - 1u] = '\0';
		--len;
	}
}

static inline bool macnv_discover__exists(const char *p, bool require_dir)
{
	if (!macnv_discover__is_safe_abs_path(p))
		return false;
	struct stat st;
	if (stat(p, &st) != 0)
		return false;
	return require_dir ? S_ISDIR(st.st_mode) : S_ISREG(st.st_mode);
}

static inline bool macnv_discover__join(char *out, size_t out_sz, const char *base, const char *rel)
{
	if (!out || out_sz == 0 || !base || !base[0] || !rel)
		return false;
	int n;
	if (strcmp(base, "/") == 0)
		n = snprintf(out, out_sz, "/%s", rel);
	else
		n = snprintf(out, out_sz, "%s/%s", base, rel);
	return n > 0 && (size_t)n < out_sz;
}

static inline bool macnv_discover__is_valid_prefix(const char *prefix)
{
	if (!macnv_discover__is_safe_abs_path(prefix))
		return false;
	char norm[MACNV_DISCOVER_PATH_MAX];
	macnv_discover__copy_str(norm, sizeof(norm), prefix);
	macnv_discover__strip_slashes(norm);

	char cand[MACNV_DISCOVER_PATH_MAX];
#if defined(__APPLE__)
	const char *ext = "dylib";
#else
	const char *ext = "so";
#endif
	char rel[128];
	snprintf(rel, sizeof(rel), "lib/libcuda.%s", ext);
	if (macnv_discover__join(cand, sizeof(cand), norm, rel) &&
	    macnv_discover__exists(cand, false))
		return true;
	snprintf(rel, sizeof(rel), "lib/libmacnv_wire.%s", ext);
	if (macnv_discover__join(cand, sizeof(cand), norm, rel) &&
	    macnv_discover__exists(cand, false))
		return true;
	if (macnv_discover__join(cand, sizeof(cand), norm, "bin/macnv-stat") &&
	    macnv_discover__exists(cand, false))
		return true;
	return false;
}

static inline bool macnv_discover__json_get_str(const char *json, const char *key, char *out,
                                                size_t out_sz)
{
	if (!json || !key || !out || out_sz == 0)
		return false;
	char needle[128];
	int n = snprintf(needle, sizeof(needle), "\"%s\"", key);
	if (n <= 0 || (size_t)n >= sizeof(needle))
		return false;
	const char *p = strstr(json, needle);
	if (!p)
		return false;
	p += (size_t)n;
	while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')
		++p;
	if (*p != ':')
		return false;
	++p;
	while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')
		++p;
	if (*p != '"')
		return false;
	++p;
	size_t w = 0;
	while (*p && *p != '"') {
		if (*p == '\\') {
			++p;
			if (!*p)
				return false;
		}
		if (w + 1u >= out_sz)
			return false;
		out[w++] = *p++;
	}
	if (*p != '"')
		return false;
	out[w] = '\0';
	return true;
}

static inline bool macnv_discover__read_sdk_json(const char *path, char *prefix_out,
                                                 size_t prefix_sz, char *sock_out, size_t sock_sz,
                                                 char *ver_out, size_t ver_sz,
                                                 struct macnv_discovery *out)
{
	if (!macnv_discover__is_safe_abs_path(path))
		return false;
	int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
	if (fd < 0)
		return false;
	struct stat st;
	if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
	    (size_t)st.st_size > MACNV_DISCOVER_MAX_CONFIG_BYTES) {
		close(fd);
		return false;
	}
	char *buf = (char *)malloc((size_t)st.st_size + 1u);
	if (!buf) {
		close(fd);
		return false;
	}
	size_t got = 0;
	while (got < (size_t)st.st_size) {
		ssize_t r = read(fd, buf + got, (size_t)st.st_size - got);
		if (r <= 0)
			break;
		got += (size_t)r;
	}
	close(fd);
	buf[got] = '\0';

	bool ok = macnv_discover__json_get_str(buf, "prefix", prefix_out, prefix_sz);
	if (ok) {
		macnv_discover__strip_slashes(prefix_out);
		ok = macnv_discover__is_valid_prefix(prefix_out);
	}
	if (ok && sock_out && sock_sz > 0) {
		char tmp[MACNV_DISCOVER_PATH_MAX];
		if (macnv_discover__json_get_str(buf, "socket", tmp, sizeof(tmp)) &&
		    macnv_discover__is_safe_abs_path(tmp))
			macnv_discover__copy_str(sock_out, sock_sz, tmp);
	}
	if (ok && ver_out && ver_sz > 0) {
		char tmp[MACNV_DISCOVER_VERSION_MAX];
		if (macnv_discover__json_get_str(buf, "version", tmp, sizeof(tmp)))
			macnv_discover__copy_str(ver_out, ver_sz, tmp);
	}
	if (ok) {
		char tmp[MACNV_DISCOVER_PATH_MAX];
		if (macnv_discover__json_get_str(buf, "vulkan", tmp, sizeof(tmp)) &&
		    macnv_discover__exists(tmp, false))
			macnv_discover__copy_str(out->vulkan_lib, sizeof(out->vulkan_lib), tmp);
		if (macnv_discover__json_get_str(buf, "vulkan_icd", tmp, sizeof(tmp)) &&
		    macnv_discover__exists(tmp, false))
			macnv_discover__copy_str(out->vulkan_icd, sizeof(out->vulkan_icd), tmp);
	}
	free(buf);
	return ok;
}

static inline void macnv_discover__populate_prefix(struct macnv_discovery *out)
{
#if defined(__APPLE__)
	const char *ext = "dylib";
#else
	const char *ext = "so";
#endif
	char cand[MACNV_DISCOVER_PATH_MAX];
	char rel[128];

	if (macnv_discover__join(cand, sizeof(cand), out->prefix, "bin/macnv-nvcc") &&
	    macnv_discover__exists(cand, false))
		macnv_discover__copy_str(out->nvcc, sizeof(out->nvcc), cand);

	snprintf(rel, sizeof(rel), "lib/libmacnv_wire.%s", ext);
	if (macnv_discover__join(cand, sizeof(cand), out->prefix, rel) &&
	    macnv_discover__exists(cand, false))
		macnv_discover__copy_str(out->wire_lib, sizeof(out->wire_lib), cand);

	snprintf(rel, sizeof(rel), "lib/libcuda.%s", ext);
	if (macnv_discover__join(cand, sizeof(cand), out->prefix, rel) &&
	    macnv_discover__exists(cand, false))
		macnv_discover__copy_str(out->cuda_lib, sizeof(out->cuda_lib), cand);

	snprintf(rel, sizeof(rel), "lib/libcudart.%s", ext);
	if (macnv_discover__join(cand, sizeof(cand), out->prefix, rel) &&
	    macnv_discover__exists(cand, false))
		macnv_discover__copy_str(out->cudart_lib, sizeof(out->cudart_lib), cand);

	snprintf(rel, sizeof(rel), "lib/libcublas.%s", ext);
	if (macnv_discover__join(cand, sizeof(cand), out->prefix, rel) &&
	    macnv_discover__exists(cand, false))
		macnv_discover__copy_str(out->cublas_lib, sizeof(out->cublas_lib), cand);

	snprintf(rel, sizeof(rel), "lib/libmacnv_metal.%s", ext);
	if (macnv_discover__join(cand, sizeof(cand), out->prefix, rel) &&
	    macnv_discover__exists(cand, false))
		macnv_discover__copy_str(out->metal_lib, sizeof(out->metal_lib), cand);
	if (!out->vulkan_lib[0] &&
	    macnv_discover__join(cand, sizeof(cand), out->prefix, "lib/libvulkan_nouveau.dylib") &&
	    macnv_discover__exists(cand, false))
		macnv_discover__copy_str(out->vulkan_lib, sizeof(out->vulkan_lib), cand);
	if (!out->vulkan_icd[0] &&
	    macnv_discover__join(cand, sizeof(cand), out->prefix,
	                         "share/vulkan/icd.d/nouveau_icd.json") &&
	    macnv_discover__exists(cand, false))
		macnv_discover__copy_str(out->vulkan_icd, sizeof(out->vulkan_icd), cand);

	if (out->version[0] == '\0' &&
	    macnv_discover__join(cand, sizeof(cand), out->prefix, "share/macnv/VERSION")) {
		int fd = open(cand, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
		if (fd >= 0) {
			char vbuf[MACNV_DISCOVER_VERSION_MAX];
			ssize_t r = read(fd, vbuf, sizeof(vbuf) - 1u);
			close(fd);
			if (r > 0) {
				vbuf[r] = '\0';
				for (ssize_t i = 0; i < r; ++i) {
					if (vbuf[i] == '\r' || vbuf[i] == '\n') {
						vbuf[i] = '\0';
						break;
					}
				}
				macnv_discover__copy_str(out->version, sizeof(out->version), vbuf);
			}
		}
	}
}

static inline int macnv_discover_with_opts(const struct macnv_discover_opts *opts,
                                           struct macnv_discovery *out)
{
	if (!out)
		return -EINVAL;
	memset(out, 0, sizeof(*out));
	macnv_discover__copy_str(out->socket_path, sizeof(out->socket_path),
	                         MACNV_DISCOVER_DEFAULT_SOCKET);

	bool ignore_env = opts ? opts->ignore_env : false;

	/* Tier 1: Environment override (MACNV_HOME) */
	if (!ignore_env) {
		const char *env_home = getenv("MACNV_HOME");
		if (env_home && env_home[0] && macnv_discover__is_valid_prefix(env_home)) {
			out->source = MACNV_DISCOVER_ENV;
			macnv_discover__copy_str(out->prefix, sizeof(out->prefix), env_home);
			macnv_discover__strip_slashes(out->prefix);
		}
	}

	/* Tier 2: User sdk.json */
	if (out->source == MACNV_DISCOVER_NONE) {
		char user_cfg[MACNV_DISCOVER_PATH_MAX] = {0};
		if (opts && opts->user_config_path) {
			macnv_discover__copy_str(user_cfg, sizeof(user_cfg),
			                         opts->user_config_path);
		} else {
			const char *home = getenv("HOME");
			if (home && home[0])
				snprintf(user_cfg, sizeof(user_cfg), "%s/.config/macnv/sdk.json",
				         home);
		}
		if (user_cfg[0] &&
		    macnv_discover__read_sdk_json(user_cfg, out->prefix, sizeof(out->prefix),
		                                  out->socket_path, sizeof(out->socket_path),
		                                  out->version, sizeof(out->version), out)) {
			out->source = MACNV_DISCOVER_USER_CONFIG;
		}
	}

	/* Tier 3: System sdk.json */
	if (out->source == MACNV_DISCOVER_NONE) {
		const char *sys_cfg = (opts && opts->system_config_path)
		                              ? opts->system_config_path
		                              : "/Library/Application Support/macnv/sdk.json";
		if (sys_cfg[0] &&
		    macnv_discover__read_sdk_json(sys_cfg, out->prefix, sizeof(out->prefix),
		                                  out->socket_path, sizeof(out->socket_path),
		                                  out->version, sizeof(out->version), out)) {
			out->source = MACNV_DISCOVER_SYSTEM_CONFIG;
		}
	}

	/* Tier 4: Well-known prefixes */
	if (out->source == MACNV_DISCOVER_NONE) {
		if (opts && opts->search_prefixes && opts->search_prefix_count > 0) {
			for (size_t i = 0; i < opts->search_prefix_count; ++i) {
				if (opts->search_prefixes[i] &&
				    macnv_discover__is_valid_prefix(opts->search_prefixes[i])) {
					out->source = MACNV_DISCOVER_WELL_KNOWN;
					macnv_discover__copy_str(out->prefix, sizeof(out->prefix),
					                         opts->search_prefixes[i]);
					macnv_discover__strip_slashes(out->prefix);
					break;
				}
			}
		} else {
			const char *home = getenv("HOME");
			char local_prefix[MACNV_DISCOVER_PATH_MAX] = {0};
			if (home && home[0])
				snprintf(local_prefix, sizeof(local_prefix), "%s/.local/macnv",
				         home);
			const char *defaults[4] = {
				"/opt/macnv",
				"/opt/homebrew/opt/macnv/libexec",
				"/usr/local/opt/macnv/libexec",
				local_prefix[0] ? local_prefix : NULL,
			};
			for (size_t i = 0; i < 4u; ++i) {
				if (defaults[i] && macnv_discover__is_valid_prefix(defaults[i])) {
					out->source = MACNV_DISCOVER_WELL_KNOWN;
					macnv_discover__copy_str(out->prefix, sizeof(out->prefix),
					                         defaults[i]);
					macnv_discover__strip_slashes(out->prefix);
					break;
				}
			}
		}
	}

	if (out->source != MACNV_DISCOVER_NONE)
		macnv_discover__populate_prefix(out);

	/* Per-field environment overrides always take top precedence */
	if (!ignore_env) {
		const char *v;
		if ((v = getenv("MACNV_SOCKET")) != NULL && macnv_discover__is_safe_abs_path(v))
			macnv_discover__copy_str(out->socket_path, sizeof(out->socket_path), v);
		if ((v = getenv("MACNV_WIRE_LIB")) != NULL && macnv_discover__exists(v, false)) {
			macnv_discover__copy_str(out->wire_lib, sizeof(out->wire_lib), v);
			if (out->source == MACNV_DISCOVER_NONE)
				out->source = MACNV_DISCOVER_ENV;
		}
		if ((v = getenv("MACNV_CUDA_LIB")) != NULL && macnv_discover__exists(v, false)) {
			macnv_discover__copy_str(out->cuda_lib, sizeof(out->cuda_lib), v);
			if (out->source == MACNV_DISCOVER_NONE)
				out->source = MACNV_DISCOVER_ENV;
		}
		if ((v = getenv("MACNV_CUDART_LIB")) != NULL && macnv_discover__exists(v, false)) {
			macnv_discover__copy_str(out->cudart_lib, sizeof(out->cudart_lib), v);
			if (out->source == MACNV_DISCOVER_NONE)
				out->source = MACNV_DISCOVER_ENV;
		}
		if ((v = getenv("MACNV_CUBLAS_LIB")) != NULL && macnv_discover__exists(v, false)) {
			macnv_discover__copy_str(out->cublas_lib, sizeof(out->cublas_lib), v);
			if (out->source == MACNV_DISCOVER_NONE)
				out->source = MACNV_DISCOVER_ENV;
		}
		if ((v = getenv("MACNV_METAL_LIB")) != NULL && macnv_discover__exists(v, false)) {
			macnv_discover__copy_str(out->metal_lib, sizeof(out->metal_lib), v);
			if (out->source == MACNV_DISCOVER_NONE)
				out->source = MACNV_DISCOVER_ENV;
		}
		if ((v = getenv("MACNV_VULKAN_LIB")) != NULL && macnv_discover__exists(v, false)) {
			macnv_discover__copy_str(out->vulkan_lib, sizeof(out->vulkan_lib), v);
			if (out->source == MACNV_DISCOVER_NONE)
				out->source = MACNV_DISCOVER_ENV;
		}
		if ((v = getenv("MACNV_VULKAN_ICD")) != NULL && macnv_discover__exists(v, false)) {
			macnv_discover__copy_str(out->vulkan_icd, sizeof(out->vulkan_icd), v);
			if (out->source == MACNV_DISCOVER_NONE)
				out->source = MACNV_DISCOVER_ENV;
		}
	}

	return (out->source != MACNV_DISCOVER_NONE) ? 0 : -ENOENT;
}

static inline int macnv_discover(struct macnv_discovery *out)
{
	return macnv_discover_with_opts(NULL, out);
}

static inline bool macnv_discover_daemon_online(const char *socket_path)
{
	const char *path =
		(socket_path && socket_path[0]) ? socket_path : MACNV_DISCOVER_DEFAULT_SOCKET;
	if (!macnv_discover__is_safe_abs_path(path))
		return false;

	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	if (strlen(path) >= sizeof(addr.sun_path))
		return false;
	addr.sun_family = AF_UNIX;
	memcpy(addr.sun_path, path, strlen(path) + 1u);

	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
		return false;
	int flags = fcntl(fd, F_GETFL, 0);
	if (flags >= 0)
		(void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
	(void)fcntl(fd, F_SETFD, FD_CLOEXEC);

	int rc = connect(fd, (const struct sockaddr *)&addr, sizeof(addr));
	int saved = errno;
	close(fd);
	return (rc == 0) || (saved == EINPROGRESS);
}

#ifdef __cplusplus
}
#endif

#endif /* MACNV_DISCOVER_H */
