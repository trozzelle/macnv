/*
 * macnv CLI: src/cli/macnv_sdk.cpp
 */

#include "cli/macnv_sdk.h"
#include "cli/macnv_daemon_check.h"

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

#ifndef MACNV_BUILD_ID
#define MACNV_BUILD_ID "unknown"
#endif

namespace macnv::cli
{
namespace
{

#ifdef __APPLE__
constexpr const char *kDylibExt = ".dylib";
#else
constexpr const char *kDylibExt = ".so";
#endif
constexpr const char *kUserSdkRel = "/.config/macnv/sdk.json";
constexpr const char *kSystemSdkJson = "/Library/Application Support/macnv/sdk.json";
constexpr size_t kMaxSdkJsonBytes = 65536u;
constexpr size_t kMaxPathLen = 1024u;

bool is_safe_abs_path(const std::string &p)
{
	if (p.empty() || p[0] != '/' || p.size() >= kMaxPathLen)
		return false;
	if (p.find('\0') != std::string::npos)
		return false;
	if (p == "/.." || p.find("/../") != std::string::npos)
		return false;
	return !(p.size() >= 3u && p.compare(p.size() - 3u, 3u, "/..") == 0);
}

std::string canonical_or_norm(const std::string &path)
{
	char resolved[PATH_MAX];
	if (::realpath(path.c_str(), resolved) != nullptr)
		return strip_trailing_slashes(resolved);
	return strip_trailing_slashes(path);
}

bool paths_match(const std::string &a, const std::string &b)
{
	if (a.empty() || b.empty())
		return false;
	if (strip_trailing_slashes(a) == strip_trailing_slashes(b))
		return true;
	return canonical_or_norm(a) == canonical_or_norm(b);
}

int read_small_regular_file(const std::string &path, std::string &out)
{
	out.clear();
	if (!is_safe_abs_path(path))
		return -EINVAL;
	const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0)
		return -errno;
	struct stat st = {};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
	    static_cast<uint64_t>(st.st_size) > kMaxSdkJsonBytes) {
		::close(fd);
		return -EINVAL;
	}
	char buf[4096];
	for (;;) {
		const ssize_t n = ::read(fd, buf, sizeof(buf));
		if (n < 0 && errno == EINTR)
			continue;
		if (n < 0) {
			const int e = errno;
			::close(fd);
			out.clear();
			return -e;
		}
		if (n == 0)
			break;
		if (out.size() + static_cast<size_t>(n) > kMaxSdkJsonBytes) {
			::close(fd);
			out.clear();
			return -EFBIG;
		}
		out.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return 0;
}

/* prefix of a valid sdk.json (absolute "prefix" string). */
int parse_sdk_json_prefix(const std::string &path, std::string &prefix_out,
                          bool &has_schema_version)
{
	prefix_out.clear();
	has_schema_version = false;
	std::string raw;
	const int rc = read_small_regular_file(path, raw);
	if (rc != 0)
		return rc;
	JsonValue root;
	if (json_parse(raw, root) != 0 || !root.is_object())
		return -EINVAL;
	const JsonValue *sv = root.find("schema_version");
	has_schema_version = sv && sv->is_int() && sv->as_int() >= 1;
	const JsonValue *pref = root.find("prefix");
	if (!pref || !pref->is_string() || !is_safe_abs_path(pref->as_string()))
		return -EINVAL;
	prefix_out = strip_trailing_slashes(pref->as_string());
	return 0;
}

std::string lib_path_if_present(const InstallPaths &p, const char *name)
{
	const std::string cand = p.lib_dir + "/" + name + kDylibExt;
	return is_regular_file(cand) ? cand : std::string();
}

/* Shell quoting: POSIX single quotes ('\'' for '), fish single quotes (\\ and \' escapes). */
std::string sh_quote(const std::string &s)
{
	std::string out = "'";
	for (char c : s) {
		if (c == '\'')
			out += "'\\''";
		else
			out.push_back(c);
	}
	out.push_back('\'');
	return out;
}

std::string fish_quote(const std::string &s)
{
	std::string out = "'";
	for (char c : s) {
		if (c == '\\' || c == '\'')
			out.push_back('\\');
		out.push_back(c);
	}
	out.push_back('\'');
	return out;
}

std::string layout_name(const InstallPaths &p)
{
	return p.mode == LayoutMode::Installed ? "installed" : "in-tree";
}

std::string bounded(const char *s, size_t cap)
{
	size_t n = 0u;
	while (n < cap && s[n] != '\0')
		++n;
	return std::string(s, n);
}

std::string pci_id_string(const struct macnv_telemetry_resp &t)
{
	char buf[16];
	std::snprintf(buf, sizeof(buf), "%04x:%04x", static_cast<unsigned>(t.pci_vendor_id),
	              static_cast<unsigned>(t.pci_device_id));
	return buf;
}

void print_sdk_usage(FILE *out)
{
	std::fprintf(
		out,
		"Usage: macnv sdk <prefix|env|info|register|unregister> [options]\n"
		"\n"
		"Subcommands:\n"
		"  prefix                         Print the resolved macnv prefix\n"
		"  env [--shell sh|fish]          Print shell exports: MACNV_HOME,\n"
		"                                 MACNV_SOCKET, PKG_CONFIG_PATH,\n"
		"                                 CMAKE_PREFIX_PATH, library paths\n"
		"  info [--json] [--socket PATH]  SDK assets, discovery, daemon status\n"
		"  register [--no-vulkan] [--force] [--system]  Write ~/.config/macnv/sdk.json\n"
		"  unregister [--all] [--system]  Remove this prefix's sdk.json\n"
		"\n"
		"--system uses /Library/Application Support/macnv/sdk.json instead.\n"
		"--no-vulkan skips user ICD registration. --force permits a source checkout\n"
		"or duplicate Homebrew ICD. --all removes any macnv sdk.json.\n");
}

int print_register_result(const char *verb, const SdkRegisterResult &res)
{
	if (res.exit_code != 0) {
		std::fprintf(stderr, "macnv sdk %s: %s\n", verb, res.message.c_str());
		return res.exit_code;
	}
	std::printf("macnv sdk %s: %s\n", verb, res.message.c_str());
	return 0;
}

int parse_register_flags(const std::vector<std::string> &args, const char *verb,
                         SdkRegisterOptions &opts, bool &help)
{
	const bool is_register = std::strcmp(verb, "register") == 0;
	for (size_t i = 1u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			help = true;
			std::printf("Usage: macnv sdk %s\n",
			            is_register ? "register [--no-vulkan] [--force] [--system]"
			                        : "unregister [--all] [--system]");
			return 0;
		}
		if (a == "--system") {
			opts.system = true;
		} else if (is_register && a == "--force") {
			opts.force = true;
		} else if (is_register && a == "--no-vulkan") {
			opts.no_vulkan = true;
		} else if (!is_register && a == "--all") {
			opts.all = true;
		} else {
			std::fprintf(stderr, "macnv sdk %s: unknown option '%s'\n", verb,
			             a.c_str());
			return 2;
		}
	}
	return 0;
}

void print_exec_usage(FILE *out)
{
	std::fprintf(out,
	             "Usage: macnv exec <cuda|nv|metal|vulkan> [--] <command> [args...]\n"
	             "\n"
	             "Run a command with the macnv runtime environment: MACNV_HOME, MACNV_SOCKET,\n"
	             "MACNV_CUDA_LIB, MACNV_CUDART_LIB, MACNV_CUBLAS_LIB, MACNV_WIRE_LIB,\n"
	             "MACNV_METAL_LIB (when installed), and DYLD_LIBRARY_PATH (prefixes).\n"
	             "Vulkan sets VK_DRIVER_FILES and VK_ICD_FILENAMES for the child only.\n");
}

bool read_vulkan_icd(const std::string &path, JsonValue &doc)
{
	std::string raw;
	if (read_small_regular_file(path, raw) != 0 || json_parse(raw, doc) != 0)
		return false;
	const auto *icd = doc.find("ICD");
	if (!icd)
		return false;
	const auto *api = icd->find("api_version");
	const auto *lib = icd->find("library_path");
	return api && !api->as_string().empty() && lib && !lib->as_string().empty() &&
	       lib->as_string().find('\0') == std::string::npos;
}

void sync_vulkan_paths(JsonValue &sdk, const InstallPaths &paths)
{
	const auto root = vulkan_root(paths);
	const auto lib = root + "/" + kVulkanLibrary;
	if (is_regular_file(lib)) {
		sdk["libs"]["vulkan"] = lib;
		sdk["libraries"]["vulkan"] = lib;
	} else {
		for (const char *name : {"libs", "libraries"}) {
			if (sdk.find(name))
				sdk[name].as_object().erase("vulkan");
		}
	}
	const auto icd = root + "/" + kVulkanIcd;
	if (is_regular_file(icd))
		sdk["vulkan_icd"] = icd;
	else
		sdk.as_object().erase("vulkan_icd");
}

int register_vulkan(const JsonValue &sdk, const SdkRegistrationEnv &env, bool force,
                    std::string &message)
{
	const auto *icd = sdk.find("vulkan_icd");
	const auto *libs = sdk.find("libraries");
	const auto *lib = libs ? libs->find("vulkan") : nullptr;
	if (!icd || !lib)
		return 0;
	if (!force) {
		for (const auto &brew : env.homebrew_icds) {
			if (!is_regular_file(brew))
				continue;
			// Homebrew links the keg's manifest into the loader search path.
			if (paths_match(vulkan_icd_target(canonical_or_norm(brew)),
			                lib->as_string()))
				message += "; Vulkan discovery provided by Homebrew: " + brew;
			else
				message += "; warning: Homebrew already provides " + brew +
				           "; skipping user Vulkan ICD (use --force to override)";
			return 0;
		}
	}
	JsonValue doc;
	if (!read_vulkan_icd(icd->as_string(), doc)) {
		message = "invalid Vulkan ICD: " + icd->as_string();
		return -EINVAL;
	}
	doc["ICD"]["library_path"] = lib->as_string();
	std::string err;
	const auto path = user_vulkan_icd_path(env.home_dir);
	const int rc = write_file_atomic_nofollow(path, json_stringify(doc) + "\n", err);
	if (rc != 0)
		message = err;
	else
		message += "; registered " + path;
	return rc;
}

} /* namespace */

std::string vulkan_icd_target(const std::string &path)
{
	JsonValue doc;
	if (!read_vulkan_icd(path, doc))
		return {};
	const auto &lib = doc["ICD"]["library_path"].as_string();
	return lib[0] == '/' ? lib : canonical_or_norm(parent_dir(path) + "/" + lib);
}

bool user_icd_matches_prefix(const InstallPaths &paths, const SdkRegistrationEnv &env)
{
	const auto target = vulkan_icd_target(user_vulkan_icd_path(env.home_dir));
	return paths_match(target,
	                   vulkan_root(resolve_stable_service_paths(paths)) + "/" + kVulkanLibrary);
}

int remove_user_vulkan_icd(const InstallPaths &paths, const SdkRegistrationEnv &env,
                           std::string &err)
{
	if (!user_icd_matches_prefix(paths, env))
		return 0;
	const auto path = user_vulkan_icd_path(env.home_dir);
	if (::unlink(path.c_str()) == 0)
		return 1;
	const int e = errno;
	if (e == ENOENT)
		return 0;
	err = "cannot remove " + path + ": " + std::strerror(e);
	return -e;
}

SdkRegistrationEnv make_default_sdk_registration_env()
{
	SdkRegistrationEnv env;
	if (const char *home = env_nonempty("HOME"))
		env.home_dir = strip_trailing_slashes(home);
	env.system_sdk_json = kSystemSdkJson;
	env.homebrew_icds = homebrew_vulkan_icd_paths();
	return env;
}

std::string user_sdk_json_path(const SdkRegistrationEnv &env)
{
	if (!is_safe_abs_path(env.home_dir))
		return {};
	const std::string home = strip_trailing_slashes(env.home_dir);
	return (home == "/" ? std::string() : home) + kUserSdkRel;
}

JsonValue build_sdk_json(const InstallPaths &paths)
{
	const InstallPaths p = resolve_stable_service_paths(paths);
	JsonValue root = JsonValue::make_object();
	root["schema_version"] = static_cast<int64_t>(1);
	root["version"] = read_macnv_version(p);
	root["prefix"] = strip_trailing_slashes(p.root);
	root["socket"] = default_socket_path();
	if (const std::string nvcc = find_nvcc_binary(p); !nvcc.empty())
		root["nvcc"] = nvcc;
	if (is_directory(p.lib_dir + "/pkgconfig"))
		root["pkgconfig_dir"] = p.lib_dir + "/pkgconfig";
	if (is_directory(p.lib_dir + "/cmake/macnv"))
		root["cmake_dir"] = p.lib_dir + "/cmake/macnv";
	JsonValue libs = JsonValue::make_object();
	static const char *const kLibs[][2] = {
		{"wire", "libmacnv_wire"}, {"cuda", "libcuda"},         {"cudart", "libcudart"},
		{"cublas", "libcublas"},   {"metal", "libmacnv_metal"},
	};
	for (const auto &lib : kLibs) {
		if (const std::string path = lib_path_if_present(p, lib[1]); !path.empty())
			libs[lib[0]] = path;
	}
	root["libs"] = std::move(libs);
	sync_vulkan_paths(root, p);
	return root;
}

SdkDiscoveryStatus inspect_sdk_discovery(const InstallPaths &paths, const SdkRegistrationEnv &env)
{
	SdkDiscoveryStatus st;
	const std::string pref = strip_trailing_slashes(resolve_stable_service_paths(paths).root);
	bool user_valid = false;
	if (const std::string user = user_sdk_json_path(env); !user.empty()) {
		std::string parsed;
		bool has_sv = false;
		if (parse_sdk_json_prefix(user, parsed, has_sv) == 0) {
			user_valid = true;
			st.user_sdk_json = user;
			st.user_sdk_matches_prefix = paths_match(parsed, pref);
		}
	}
	if (is_safe_abs_path(env.system_sdk_json)) {
		std::string parsed;
		bool has_sv = false;
		if (parse_sdk_json_prefix(env.system_sdk_json, parsed, has_sv) == 0) {
			st.system_sdk_json = env.system_sdk_json;
			st.system_sdk_matches_prefix = paths_match(parsed, pref);
		}
	}
	/* <macnv/discover.h> reads the user pointer first. */
	st.sdk_json_matches_prefix =
		user_valid ? st.user_sdk_matches_prefix : st.system_sdk_matches_prefix;
	return st;
}

int refresh_vulkan_registration(const InstallPaths &paths, const SdkRegistrationEnv &env,
                                std::string &err)
{
	const auto status = inspect_sdk_discovery(paths, env);
	if (!status.sdk_json_matches_prefix)
		return 0;
	JsonValue sdk = JsonValue::make_object();
	if (status.user_sdk_matches_prefix) {
		std::string raw;
		if (read_small_regular_file(status.user_sdk_json, raw) != 0 ||
		    json_parse(raw, sdk) != 0 || !sdk.find("prefix") ||
		    !paths_match(sdk.find("prefix")->as_string(), paths.root)) {
			err = "cannot refresh registration: " + status.user_sdk_json;
			return -EINVAL;
		}
	}
	sync_vulkan_paths(sdk, resolve_stable_service_paths(paths));
	if (status.user_sdk_matches_prefix) {
		JsonDumpsOptions dump;
		dump.indent = 2;
		const int rc = write_file_atomic_nofollow(status.user_sdk_json,
		                                          json_dumps_python(sdk, dump) + "\n", err);
		if (rc != 0)
			return rc;
		if (const auto *disabled = sdk.find("vulkan_icd_disabled");
		    disabled && disabled->as_bool())
			return 0;
	}
	std::string message = "Vulkan discovery";
	const int rc = register_vulkan(sdk, env, false, message);
	if (rc != 0)
		err = message;
	else if (sdk.find("vulkan_icd"))
		std::printf("%s\n", message.c_str());
	return rc;
}

SdkRegisterResult register_sdk(const InstallPaths &paths, const SdkRegisterOptions &opts,
                               const SdkRegistrationEnv &env)
{
	SdkRegisterResult res;
	if (paths.mode == LayoutMode::InTree && !opts.force) {
		res.exit_code = 1;
		res.message = "refusing to register an in-tree source checkout without --force";
		return res;
	}
	res.sdk_json_path = opts.system ? env.system_sdk_json : user_sdk_json_path(env);
	if (!is_safe_abs_path(res.sdk_json_path)) {
		res.exit_code = 1;
		res.message = opts.system ? "invalid system sdk.json path"
		                          : "HOME is unset or not an absolute path";
		return res;
	}
	JsonDumpsOptions dump;
	dump.indent = 2;
	auto sdk = build_sdk_json(paths);
	if (!opts.system && opts.no_vulkan)
		sdk["vulkan_icd_disabled"] = true;
	const std::string text = json_dumps_python(sdk, dump) + "\n";
	std::string err;
	const int rc = write_file_atomic_nofollow(res.sdk_json_path, text, err);
	if (rc != 0) {
		res.exit_code = 1;
		res.message = err;
		if (opts.system && (rc == -EACCES || rc == -EPERM))
			res.message += " (re-run with sudo for --system)";
		return res;
	}
	res.sdk_json_written = true;
	res.message = "registered " + res.sdk_json_path + " -> " +
	              strip_trailing_slashes(resolve_stable_service_paths(paths).root);
	if (!opts.system && !opts.no_vulkan &&
	    register_vulkan(sdk, env, opts.force, res.message) != 0)
		res.exit_code = 1;
	return res;
}

SdkRegisterResult unregister_sdk(const InstallPaths &paths, const SdkRegisterOptions &opts,
                                 const SdkRegistrationEnv &env)
{
	SdkRegisterResult res;
	res.sdk_json_path = opts.system ? env.system_sdk_json : user_sdk_json_path(env);
	if (!is_safe_abs_path(res.sdk_json_path)) {
		res.exit_code = 1;
		res.message = opts.system ? "invalid system sdk.json path"
		                          : "HOME is unset or not an absolute path";
		return res;
	}
	const std::string pref = strip_trailing_slashes(resolve_stable_service_paths(paths).root);
	std::string parsed;
	bool has_sv = false;
	if (parse_sdk_json_prefix(res.sdk_json_path, parsed, has_sv) == 0) {
		const bool owned = opts.all ? has_sv : paths_match(parsed, pref);
		if (owned) {
			if (::unlink(res.sdk_json_path.c_str()) == 0) {
				res.sdk_json_removed = true;
			} else if (errno != ENOENT) {
				const int e = errno;
				res.exit_code = 1;
				res.message = "cannot remove " + res.sdk_json_path + ": " +
				              std::strerror(e);
				if (opts.system && (e == EACCES || e == EPERM))
					res.message += " (re-run with sudo for --system)";
				return res;
			}
		}
	}
	if (!opts.system) {
		const int rc = remove_user_vulkan_icd(paths, env, res.message);
		if (rc < 0) {
			res.exit_code = 1;
			return res;
		}
		res.vulkan_icd_removed = rc > 0;
	}
	res.message = res.sdk_json_removed
	                      ? "removed " + res.sdk_json_path
	                      : "no sdk.json registration for " + pref + " at " + res.sdk_json_path;
	if (res.vulkan_icd_removed)
		res.message += "; removed user Vulkan ICD";
	return res;
}

std::string format_sdk_info_json(const InstallPaths &paths, const SdkRegistrationEnv &env,
                                 const struct macnv_telemetry_resp *live_telem,
                                 const std::string &socket_path)
{
	const InstallPaths stable = resolve_stable_service_paths(paths);
	JsonValue root = build_sdk_json(paths);
	root["socket"] = socket_path;
	root["layout"] = layout_name(stable);
	const std::string sysroot = find_cuda_sysroot(stable);
	root["cuda_sysroot"] = sysroot.empty() ? JsonValue(nullptr) : JsonValue(sysroot);
	const std::string fw = find_firmware_dir(stable);
	root["firmware_dir"] = fw.empty() ? JsonValue(nullptr) : JsonValue(fw);

	const SdkDiscoveryStatus ds = inspect_sdk_discovery(paths, env);
	JsonValue disc = JsonValue::make_object();
	disc["user_sdk_json"] =
		ds.user_sdk_json.empty() ? JsonValue(nullptr) : JsonValue(ds.user_sdk_json);
	disc["system_sdk_json"] =
		ds.system_sdk_json.empty() ? JsonValue(nullptr) : JsonValue(ds.system_sdk_json);
	disc["user_sdk_matches_prefix"] = ds.user_sdk_matches_prefix;
	disc["system_sdk_matches_prefix"] = ds.system_sdk_matches_prefix;
	disc["sdk_json_matches_prefix"] = ds.sdk_json_matches_prefix;
	root["discovery"] = std::move(disc);

	JsonValue daemon = JsonValue::make_object();
	daemon["online"] = live_telem != nullptr;
	daemon["socket"] = socket_path;
	if (live_telem) {
		daemon["gpu_name"] = bounded(live_telem->gpu_name, sizeof(live_telem->gpu_name));
		daemon["sm_arch"] = bounded(live_telem->sm_arch, sizeof(live_telem->sm_arch));
		daemon["pci_id"] = pci_id_string(*live_telem);
		daemon["vram_total_bytes"] = static_cast<int64_t>(live_telem->vram_total_bytes);
	}
	root["daemon"] = std::move(daemon);

	JsonDumpsOptions dump;
	dump.indent = 2;
	return json_dumps_python(root, dump) + "\n";
}

std::string format_sdk_info_human(const InstallPaths &paths, const SdkRegistrationEnv &env,
                                  const struct macnv_telemetry_resp *live_telem,
                                  const std::string &socket_path)
{
	const InstallPaths stable = resolve_stable_service_paths(paths);
	const JsonValue sdk = build_sdk_json(paths);
	std::ostringstream oss;
	oss << "macnv SDK " << sdk.find("version")->as_string() << " (" << layout_name(stable)
	    << ")\n";
	oss << "  prefix:        " << sdk.find("prefix")->as_string() << "\n";
	oss << "  socket:        " << socket_path << "\n";
	for (const char *key : {"nvcc", "pkgconfig_dir", "cmake_dir"}) {
		if (const JsonValue *v = sdk.find(key))
			oss << "  " << key << ":" << std::string(14u - std::strlen(key), ' ')
			    << v->as_string() << "\n";
	}
	const std::string sysroot = find_cuda_sysroot(stable);
	oss << "  cuda_sysroot:  "
	    << (sysroot.empty() ? "(none; run 'macnv runtime install cuda-headers')" : sysroot)
	    << "\n";
	const std::string fw = find_firmware_dir(stable);
	oss << "  firmware_dir:  "
	    << (fw.empty() ? "(none; run 'macnv runtime install firmware-all')" : fw) << "\n";
	oss << "  libs:\n";
	if (const JsonValue *libs = sdk.find("libs")) {
		for (const std::string *k : libs->ordered_keys())
			oss << "    " << *k << ": " << libs->find(*k)->as_string() << "\n";
	}
	if (const auto *icd = sdk.find("vulkan_icd"))
		oss << "  vulkan_icd: " << icd->as_string() << "\n";
	const SdkDiscoveryStatus ds = inspect_sdk_discovery(paths, env);
	auto pointer_line = [](const std::string &path, bool matches) {
		if (path.empty())
			return std::string("(none)");
		return matches ? path : path + " (other prefix)";
	};
	oss << "  discovery:\n";
	oss << "    user_sdk_json:   " << pointer_line(ds.user_sdk_json, ds.user_sdk_matches_prefix)
	    << "\n";
	oss << "    system_sdk_json: "
	    << pointer_line(ds.system_sdk_json, ds.system_sdk_matches_prefix) << "\n";
	if (!ds.sdk_json_matches_prefix)
		oss << "    note:            run 'macnv sdk register' to publish this prefix\n";
	oss << "  daemon:\n";
	if (live_telem) {
		const std::string name =
			bounded(live_telem->gpu_name, sizeof(live_telem->gpu_name));
		oss << "    status: online (" << (name.empty() ? "NVIDIA GPU" : name) << ", "
		    << bounded(live_telem->sm_arch, sizeof(live_telem->sm_arch)) << ", "
		    << pci_id_string(*live_telem) << ", "
		    << (live_telem->vram_total_bytes / (1024ull * 1024ull)) << " MiB VRAM)\n";
	} else {
		oss << "    status: offline\n";
	}
	return oss.str();
}

std::string format_sdk_env(const InstallPaths &paths, SdkShell shell)
{
	const InstallPaths p = resolve_stable_service_paths(paths);
	const bool fish = shell == SdkShell::Fish;
	auto quote = [&](const std::string &v) { return fish ? fish_quote(v) : sh_quote(v); };
	auto set_var = [&](const char *name, const std::string &v) {
		return fish ? std::string("set -gx ") + name + " " + quote(v) + "\n"
		            : std::string("export ") + name + "=" + quote(v) + "\n";
	};
	auto prepend_var = [&](const char *name, const std::string &v) {
		if (fish)
			return std::string("set -gx ") + name + " " + quote(v) + " $" + name + "\n";
		return std::string("export ") + name + "=" + quote(v) + "${" + name + ":+:$" +
		       name + "}\n";
	};

	std::string out;
	/* A source checkout is not an install prefix: never point MACNV_HOME (and with it the
	 * release installer and app installs) at it. */
	if (p.mode == LayoutMode::Installed)
		out += set_var("MACNV_HOME", p.root);
	out += set_var("MACNV_SOCKET", default_socket_path());
	const std::string pc_dir = p.lib_dir + "/pkgconfig";
	if (p.mode == LayoutMode::Installed || is_directory(pc_dir))
		out += prepend_var("PKG_CONFIG_PATH", pc_dir);
	out += prepend_var("CMAKE_PREFIX_PATH", p.root);
	const std::pair<const char *, std::string> libs[] = {
		{"MACNV_WIRE_LIB", find_wire_library(p)},
		{"MACNV_CUDA_LIB", find_cuda_library(p)},
		{"MACNV_CUDART_LIB", find_cudart_library(p)},
		{"MACNV_CUBLAS_LIB", find_cublas_library(p)},
		{"MACNV_METAL_LIB", find_metal_library(p)},
		{"MACNV_VULKAN_LIB", find_vulkan_library(p)},
		{"MACNV_VULKAN_ICD", find_vulkan_icd(p)},
	};
	for (const auto &lib : libs) {
		if (!lib.second.empty())
			out += set_var(lib.first, lib.second);
	}
	return out;
}

int build_exec_env(const InstallPaths &paths, const std::string &runtime,
                   std::vector<std::pair<std::string, std::string>> &out, std::string &err)
{
	out.clear();
	err.clear();
	const InstallPaths stable = resolve_stable_service_paths(paths);
	if (runtime == "vulkan") {
		const auto icd = find_vulkan_icd(stable);
		if (!is_regular_file(icd) || ::access(icd.c_str(), R_OK) != 0 ||
		    (!env_nonempty("MACNV_VULKAN_ICD") &&
		     !is_regular_file(vulkan_icd_target(icd)))) {
			err = "Vulkan ICD or driver not found; run 'macnv runtime install nvk' or "
			      "set "
			      "MACNV_VULKAN_ICD";
			return -ENOENT;
		}
		out.emplace_back("VK_DRIVER_FILES", icd);
		out.emplace_back("VK_ICD_FILENAMES", icd);
		out.emplace_back("MACNV_SOCKET", default_socket_path());
		/*
		 * The gaming recipe stages a universal arm64 + x86_64 Khronos loader; prefer it so
		 * native and Rosetta 2 processes (SDL, Wine) load the same library. apps_dir is the
		 * installed prefix's, or the target prefix's for a source checkout.
		 */
		const std::string gaming_lib = stable.apps_dir + "/gaming/lib";
		const std::string loader = gaming_lib + "/libvulkan.1.dylib";
		if (!stable.apps_dir.empty() && is_regular_file(loader) &&
		    ::access(loader.c_str(), R_OK) == 0) {
			if (!env_nonempty("SDL_VULKAN_LIBRARY"))
				out.emplace_back("SDL_VULKAN_LIBRARY", loader);
			const char *prev = env_nonempty("DYLD_FALLBACK_LIBRARY_PATH");
			out.emplace_back("DYLD_FALLBACK_LIBRARY_PATH",
			                 gaming_lib + ":" +
			                         (prev ? prev : "/usr/local/lib:/usr/lib"));
		}
		return 0;
	}
	const bool cuda = runtime == "cuda" || runtime == "nv";
	if (!cuda && runtime != "metal") {
		err = "unknown runtime '" + runtime + "' (expected cuda, nv, metal, or vulkan)";
		return -EINVAL;
	}
	const std::string cuda_lib = find_cuda_library(stable);
	const std::string metal_lib = find_metal_library(stable);
	if (cuda && cuda_lib.empty()) {
		err = "libcuda" + std::string(kDylibExt) + " not found in " + stable.lib_dir +
		      " (rebuild or reinstall macnv)";
		return -ENOENT;
	}
	if (!cuda && metal_lib.empty()) {
		err = "libmacnv_metal" + std::string(kDylibExt) + " not found in " +
		      stable.lib_dir + " (the Metal fabric is not installed)";
		return -ENOENT;
	}
	auto keep_or_set = [&](const char *name, const std::string &value) {
		if (!value.empty() && !env_nonempty(name))
			out.emplace_back(name, value);
	};
	if (stable.mode == LayoutMode::Installed)
		keep_or_set("MACNV_HOME", stable.root);
	keep_or_set("MACNV_SOCKET", default_socket_path());
	keep_or_set("MACNV_CUDA_LIB", cuda_lib);
	keep_or_set("MACNV_CUDART_LIB", find_cudart_library(stable));
	keep_or_set("MACNV_CUBLAS_LIB", find_cublas_library(stable));
	keep_or_set("MACNV_WIRE_LIB", find_wire_library(stable));
	keep_or_set("MACNV_METAL_LIB", metal_lib);
	if (stable.mode == LayoutMode::Installed) {
		std::string dyld = stable.lib_dir;
		if (const char *prev = env_nonempty("DYLD_LIBRARY_PATH"))
			dyld += std::string(":") + prev;
		out.emplace_back("DYLD_LIBRARY_PATH", dyld);
	}
	return 0;
}

int cmd_sdk(const InstallPaths &paths, const std::vector<std::string> &args)
{
	if (args.empty()) {
		print_sdk_usage(stderr);
		return 2;
	}
	const std::string &sub = args[0];
	if (sub == "-h" || sub == "--help" || sub == "help") {
		print_sdk_usage(stdout);
		return 0;
	}
	if (sub == "prefix") {
		if (args.size() > 1u) {
			if (args[1] == "-h" || args[1] == "--help") {
				std::printf("Usage: macnv sdk prefix\n");
				return 0;
			}
			std::fprintf(stderr, "macnv sdk prefix: unexpected argument '%s'\n",
			             args[1].c_str());
			return 2;
		}
		std::printf("%s\n", resolve_stable_service_paths(paths).root.c_str());
		return 0;
	}
	if (sub == "env") {
		SdkShell shell = SdkShell::Posix;
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			std::string val;
			if (a == "-h" || a == "--help") {
				std::printf("Usage: macnv sdk env [--shell sh|fish]\n");
				return 0;
			}
			if (a == "--shell" && i + 1u < args.size()) {
				val = args[++i];
			} else if (a.rfind("--shell=", 0u) == 0u) {
				val = a.substr(8u);
			} else {
				std::fprintf(stderr, "macnv sdk env: unknown option '%s'\n",
				             a.c_str());
				return 2;
			}
			if (val == "sh" || val == "bash" || val == "zsh") {
				shell = SdkShell::Posix;
			} else if (val == "fish") {
				shell = SdkShell::Fish;
			} else {
				std::fprintf(
					stderr,
					"macnv sdk env: unknown shell '%s' (expected sh or fish)\n",
					val.c_str());
				return 2;
			}
		}
		const std::string s = format_sdk_env(paths, shell);
		std::fwrite(s.data(), 1u, s.size(), stdout);
		return 0;
	}
	if (sub == "info") {
		bool json_out = false;
		std::string sock = default_socket_path();
		for (size_t i = 1u; i < args.size(); ++i) {
			if (args[i] == "--json") {
				json_out = true;
			} else if (args[i] == "--socket") {
				if (i + 1u >= args.size() || args[i + 1u].empty()) {
					std::fprintf(stderr,
					             "macnv sdk info: --socket requires a path\n");
					return 2;
				}
				sock = args[++i];
			} else if (args[i] == "-h" || args[i] == "--help") {
				std::printf("Usage: macnv sdk info [--json] [--socket PATH]\n");
				return 0;
			} else {
				std::fprintf(stderr, "macnv sdk info: unknown option '%s'\n",
				             args[i].c_str());
				return 2;
			}
		}
		struct macnv_telemetry_resp telem = {};
		const bool live = probe_macnvd(sock, &telem, 500) == 0;
		const SdkRegistrationEnv env = make_default_sdk_registration_env();
		const std::string out =
			json_out ? format_sdk_info_json(paths, env, live ? &telem : nullptr, sock)
				 : format_sdk_info_human(paths, env, live ? &telem : nullptr, sock);
		std::fwrite(out.data(), 1u, out.size(), stdout);
		return 0;
	}
	if (sub == "register" || sub == "unregister") {
		SdkRegisterOptions opts;
		bool help = false;
		const int prc = parse_register_flags(args, sub.c_str(), opts, help);
		if (prc != 0 || help)
			return prc;
		const SdkRegistrationEnv env = make_default_sdk_registration_env();
		const SdkRegisterResult res = (sub == "register")
		                                      ? register_sdk(paths, opts, env)
		                                      : unregister_sdk(paths, opts, env);
		return print_register_result(sub.c_str(), res);
	}
	std::fprintf(stderr, "macnv sdk: unknown subcommand '%s' (see 'macnv sdk --help')\n",
	             sub.c_str());
	return 2;
}

int cmd_exec(const InstallPaths &paths, const std::vector<std::string> &args)
{
	if (args.empty()) {
		print_exec_usage(stderr);
		return 2;
	}
	if (args[0] == "-h" || args[0] == "--help") {
		print_exec_usage(stdout);
		return 0;
	}
	const std::string &rt = args[0];
	if (rt != "cuda" && rt != "nv" && rt != "metal" && rt != "vulkan") {
		std::fprintf(
			stderr,
			"macnv exec: unknown runtime '%s' (expected cuda, nv, metal, or vulkan)\n",
			rt.c_str());
		return 2;
	}
	size_t cmd_idx = 1u;
	if (cmd_idx < args.size() && args[cmd_idx] == "--")
		++cmd_idx;
	if (cmd_idx >= args.size() || args[cmd_idx].empty()) {
		std::fprintf(stderr, "macnv exec: missing command after '%s'\n", rt.c_str());
		print_exec_usage(stderr);
		return 2;
	}
	std::vector<std::pair<std::string, std::string>> env;
	std::string err;
	const int rc = build_exec_env(paths, rt, env, err);
	if (rc != 0) {
		std::fprintf(stderr, "macnv exec %s: %s\n", rt.c_str(), err.c_str());
		return rc == -EINVAL ? 2 : 1;
	}
	for (const auto &kv : env)
		::setenv(kv.first.c_str(), kv.second.c_str(), 1);

	std::vector<char *> cargv;
	cargv.reserve(args.size() - cmd_idx + 1u);
	for (size_t i = cmd_idx; i < args.size(); ++i)
		cargv.push_back(const_cast<char *>(args[i].c_str()));
	cargv.push_back(nullptr);
	std::fflush(stdout);
	::execvp(cargv[0], cargv.data());
	std::fprintf(stderr, "macnv exec: cannot run %s: %s\n", cargv[0], std::strerror(errno));
	return 127;
}

int cmd_version(const InstallPaths &paths, const std::vector<std::string> &args)
{
	bool json_out = false;
	for (const auto &a : args) {
		if (a == "--json") {
			json_out = true;
		} else if (a == "-h" || a == "--help") {
			std::printf("Usage: macnv version [--json]\n");
			return 0;
		} else {
			std::fprintf(stderr, "macnv version: unknown option '%s'\n", a.c_str());
			return 2;
		}
	}
	const std::string ver = read_macnv_version(paths);
	if (json_out) {
		JsonValue root = JsonValue::make_object();
		root["version"] = ver;
		root["build_id"] = MACNV_BUILD_ID;
		root["prefix"] = paths.root;
		root["layout"] = layout_name(paths);
		std::printf("%s\n", json_dumps_python(root).c_str());
		return 0;
	}
	std::printf("macnv %s (build %s)\n  prefix: %s (%s)\n", ver.c_str(), MACNV_BUILD_ID,
	            paths.root.c_str(), layout_name(paths).c_str());
	return 0;
}

} /* namespace macnv::cli */
