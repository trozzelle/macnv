/*
 * macnv CLI: src/cli/macnv_paths.cpp
 */

#include "cli/macnv_paths.h"
#include "cli/json.h"

#include "macnv/wire.h"

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <pwd.h>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach-o/dyld.h>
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

std::string parent_dir(const std::string &path)
{
	if (path.empty())
		return {};
	size_t end = path.size();
	while (end > 1u && path[end - 1u] == '/')
		--end;
	size_t slash = path.rfind('/', end - 1u);
	if (slash == std::string::npos)
		return ".";
	if (slash == 0u)
		return "/";
	return path.substr(0u, slash);
}

std::string basename_of(const std::string &path)
{
	if (path.empty())
		return {};
	size_t end = path.size();
	while (end > 1u && path[end - 1u] == '/')
		--end;
	size_t slash = path.rfind('/', end - 1u);
	if (slash == std::string::npos)
		return path.substr(0u, end);
	return path.substr(slash + 1u, end - slash - 1u);
}

std::string strip_trailing_slashes(std::string p)
{
	while (p.size() > 1u && p.back() == '/')
		p.pop_back();
	return p;
}

bool path_exists_file(const std::string &p)
{
	struct stat st = {};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool path_exists_exec(const std::string &p)
{
	struct stat st = {};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
	       ::access(p.c_str(), X_OK) == 0;
}

bool path_exists_dir(const std::string &p)
{
	struct stat st = {};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

const char *env_nonempty(const char *name)
{
	const char *v = std::getenv(name);
	return (v && v[0] != '\0') ? v : nullptr;
}

std::string trim_ws(const std::string &s)
{
	size_t lo = 0u;
	while (lo < s.size() && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n'))
		++lo;
	size_t hi = s.size();
	while (hi > lo && (s[hi - 1u] == ' ' || s[hi - 1u] == '\t' || s[hi - 1u] == '\r' ||
	                   s[hi - 1u] == '\n'))
		--hi;
	return s.substr(lo, hi - lo);
}

int mkdir_p(const std::string &dir)
{
	if (dir.empty())
		return -EINVAL;
	if (path_exists_dir(dir))
		return 0;
	std::string cur;
	size_t pos = 0u;
	if (dir[0] == '/') {
		cur = "/";
		pos = 1u;
	}
	while (pos <= dir.size()) {
		size_t next = dir.find('/', pos);
		std::string part =
			(next == std::string::npos) ? dir.substr(pos) : dir.substr(pos, next - pos);
		if (!part.empty()) {
			if (!cur.empty() && cur.back() != '/')
				cur.push_back('/');
			cur += part;
			if (!path_exists_dir(cur)) {
				if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST)
					return -errno;
			}
		}
		if (next == std::string::npos)
			break;
		pos = next + 1u;
	}
	return 0;
}

/* A directory that already holds a staged macnv prefix. */
bool looks_like_prefix(const std::string &root)
{
	return path_exists_dir(root + "/share/macnv") || path_exists_dir(root + "/libexec/macnv") ||
	       path_exists_file(root + "/lib/libmacnv_wire" + kDylibExt);
}

/* Library lookup: environment override (verbatim), else <lib_dir>/<name><ext>. */
std::string find_library(const InstallPaths &p, const char *env_name, const char *lib_name)
{
	if (const char *env = env_nonempty(env_name))
		return std::string(env);
	const std::string cand = p.lib_dir + "/" + lib_name + kDylibExt;
	return path_exists_file(cand) ? cand : std::string();
}

} /* namespace */

InstallPaths resolve_install_paths_from_prefix(const std::string &prefix,
                                               const std::string &exe_path)
{
	InstallPaths p;
	p.mode = LayoutMode::Installed;
	p.exe_path = exe_path;
	p.root = strip_trailing_slashes(prefix);
	const std::string base = (p.root == "/") ? std::string() : p.root;
	p.bin_dir = base + "/bin";
	p.libexec_dir = base + "/libexec/macnv";
	p.lib_dir = base + "/lib";
	p.share_dir = base + "/share/macnv";
	p.include_dir = base + "/include";
	p.apps_dir = base + "/apps";
	p.cuda_sysroot = p.share_dir + "/cuda-sysroot";
	p.firmware_dir = p.share_dir + "/firmware";
	p.manifest_path = p.share_dir + "/install.json";
	return p;
}

InstallPaths resolve_install_paths_from_exe(const std::string &canonical_exe_path)
{
	const std::string exe_dir = parent_dir(canonical_exe_path);
	const std::string exe_dir_name = basename_of(exe_dir);
	const std::string grand_dir = parent_dir(exe_dir);

	if (exe_dir_name == "bin" && looks_like_prefix(grand_dir))
		return resolve_install_paths_from_prefix(grand_dir, canonical_exe_path);

	InstallPaths p;
	p.mode = LayoutMode::InTree;
	p.exe_path = canonical_exe_path;
	p.bin_dir = exe_dir;
	p.root = (exe_dir_name == "build") ? grand_dir : exe_dir;
	p.libexec_dir = exe_dir;
	p.lib_dir = exe_dir;
	p.share_dir = p.root + "/share/macnv";
	p.include_dir = p.root + "/include";
	p.apps_dir = default_install_prefix() + "/apps";
	p.cuda_sysroot = p.share_dir + "/cuda-sysroot";
	p.firmware_dir = p.share_dir + "/firmware";
	p.manifest_path = exe_dir + "/install.json";
	return p;
}

InstallPaths resolve_stable_service_paths(const InstallPaths &paths)
{
	if (paths.mode != LayoutMode::Installed)
		return paths;

	const std::string root = strip_trailing_slashes(paths.root);

	static const std::string kCellar = "/Cellar/";
	const size_t cellar_pos = root.find(kCellar);
	if (cellar_pos == std::string::npos || cellar_pos == 0u)
		return paths;

	const std::string prefix = root.substr(0u, cellar_pos);
	const std::string rest = root.substr(cellar_pos + kCellar.size());

	/* <formula>/<version>[/libexec] */
	std::vector<std::string> parts;
	size_t pos = 0u;
	while (pos <= rest.size()) {
		size_t next = rest.find('/', pos);
		std::string part = (next == std::string::npos) ? rest.substr(pos)
		                                               : rest.substr(pos, next - pos);
		if (part.empty())
			return paths;
		parts.push_back(std::move(part));
		if (next == std::string::npos)
			break;
		pos = next + 1u;
	}
	if (parts.size() < 2u || parts.size() > 3u || (parts.size() == 3u && parts[2] != "libexec"))
		return paths;

	std::string stable = prefix + "/opt/" + parts[0];
	if (parts.size() == 3u)
		stable += "/libexec";

	char real_stable[PATH_MAX];
	char real_root[PATH_MAX];
	if (::realpath(stable.c_str(), real_stable) == nullptr ||
	    ::realpath(root.c_str(), real_root) == nullptr)
		return paths;
	if (std::strcmp(real_stable, real_root) != 0)
		return paths;

	auto rebase = [&](std::string &field) {
		if (field.size() >= root.size() && field.compare(0u, root.size(), root) == 0 &&
		    (field.size() == root.size() || field[root.size()] == '/'))
			field = stable + field.substr(root.size());
	};
	InstallPaths out = paths;
	rebase(out.exe_path);
	rebase(out.bin_dir);
	rebase(out.libexec_dir);
	rebase(out.lib_dir);
	rebase(out.share_dir);
	rebase(out.include_dir);
	rebase(out.apps_dir);
	rebase(out.cuda_sysroot);
	rebase(out.firmware_dir);
	rebase(out.manifest_path);
	out.root = stable;
	return out;
}

InstallPaths resolve_current_install_paths()
{
	std::string exe_path;
#ifdef __APPLE__
	uint32_t sz = 0u;
	_NSGetExecutablePath(nullptr, &sz);
	if (sz > 0u) {
		std::string raw(sz, '\0');
		if (_NSGetExecutablePath(raw.data(), &sz) == 0) {
			raw.resize(std::strlen(raw.c_str()));
			char resolved[PATH_MAX];
			if (::realpath(raw.c_str(), resolved) != nullptr)
				exe_path = resolved;
			else
				exe_path = raw;
		}
	}
#else
	char resolved[PATH_MAX];
	if (::realpath("/proc/self/exe", resolved) != nullptr)
		exe_path = resolved;
#endif
	if (exe_path.empty()) {
		char cwd[PATH_MAX];
		if (::getcwd(cwd, sizeof(cwd)) != nullptr)
			exe_path = std::string(cwd) + "/build/macnv";
		else
			exe_path = "./build/macnv";
	}
	if (const char *home = env_nonempty("MACNV_HOME"); home && home[0] == '/') {
		const std::string prefix = strip_trailing_slashes(home);
		if (looks_like_prefix(prefix))
			return resolve_install_paths_from_prefix(prefix, exe_path);
	}
	return resolve_install_paths_from_exe(exe_path);
}

std::string find_libexec_binary(const InstallPaths &p, const std::string &name)
{
	std::vector<std::string> candidates;
	candidates.push_back(p.libexec_dir + "/" + name);
	if (p.bin_dir != p.libexec_dir)
		candidates.push_back(p.bin_dir + "/" + name);
	for (const auto &c : candidates) {
		if (path_exists_exec(c) || path_exists_file(c))
			return c;
	}
	return candidates.front();
}

std::string find_wire_library(const InstallPaths &p)
{
	return find_library(p, "MACNV_WIRE_LIB", "libmacnv_wire");
}

std::string find_cuda_library(const InstallPaths &p)
{
	return find_library(p, "MACNV_CUDA_LIB", "libcuda");
}

std::string find_cudart_library(const InstallPaths &p)
{
	return find_library(p, "MACNV_CUDART_LIB", "libcudart");
}

std::string find_cublas_library(const InstallPaths &p)
{
	return find_library(p, "MACNV_CUBLAS_LIB", "libcublas");
}

std::string find_metal_library(const InstallPaths &p)
{
	return find_library(p, "MACNV_METAL_LIB", "libmacnv_metal");
}

std::string find_nvcc_binary(const InstallPaths &p)
{
	const std::string cand = (p.mode == LayoutMode::Installed)
	                                 ? p.bin_dir + "/macnv-nvcc"
	                                 : p.root + "/scripts/macnv-nvcc.sh";
	return path_exists_exec(cand) ? cand : std::string();
}

std::string find_cuda_sysroot(const InstallPaths &p)
{
	if (const char *env = env_nonempty("MACNV_CUDA_SYSROOT"))
		return std::string(env);
	return path_exists_dir(p.cuda_sysroot) ? p.cuda_sysroot : std::string();
}

std::string find_firmware_dir(const InstallPaths &p)
{
	if (const char *env = env_nonempty("MACNV_FW_DIR"))
		return path_exists_dir(env) ? std::string(env) : std::string();
	std::string user_dir;
	if (const char *xdg = env_nonempty("XDG_DATA_HOME"))
		user_dir = strip_trailing_slashes(xdg) + "/macnv/firmware";
	else if (const char *home = env_nonempty("HOME"))
		user_dir = strip_trailing_slashes(home) + "/.local/share/macnv/firmware";
	if (path_exists_dir(user_dir))
		return user_dir;
	return path_exists_dir(p.firmware_dir) ? p.firmware_dir : std::string();
}

std::string read_macnv_version(const InstallPaths &p)
{
	const std::string ver_file = p.share_dir + "/VERSION";
	std::ifstream ifs(ver_file);
	if (ifs.is_open()) {
		std::ostringstream oss;
		oss << ifs.rdbuf();
		std::string v = trim_ws(oss.str());
		if (!v.empty())
			return v;
	}
	InstallManifest m;
	if (load_install_manifest(p.manifest_path, m) == 0 && !m.version.empty())
		return m.version;
#ifdef MACNV_VERSION
	return std::string(MACNV_VERSION);
#else
	return "0.1.0-dev";
#endif
}

std::string default_socket_path()
{
	if (const char *env = env_nonempty("MACNV_SOCKET"))
		return std::string(env);
	return MACNV_DEFAULT_SOCK_PATH;
}

std::string user_home_dir()
{
	if (const char *h = env_nonempty("HOME"))
		return strip_trailing_slashes(h);
	if (const struct passwd *pw = ::getpwuid(::getuid()); pw && pw->pw_dir && pw->pw_dir[0])
		return strip_trailing_slashes(pw->pw_dir);
	return "/tmp";
}

std::string default_install_prefix()
{
	if (const char *home = env_nonempty("MACNV_HOME"); home && home[0] == '/')
		return strip_trailing_slashes(home);
	return user_home_dir() + "/.local/macnv";
}

std::string user_log_dir()
{
	return user_home_dir() + "/Library/Logs/macnv";
}

std::string user_state_dir()
{
	if (const char *xdg = env_nonempty("XDG_STATE_HOME"); xdg && xdg[0] == '/')
		return strip_trailing_slashes(xdg) + "/macnv";
	return user_home_dir() + "/.local/state/macnv";
}

std::string user_launch_agents_dir()
{
	return user_home_dir() + "/Library/LaunchAgents";
}

bool is_safe_relative_path(const std::string &rel_path)
{
	if (rel_path.empty() || rel_path[0] == '/')
		return false;
	for (char c : rel_path) {
		if (c == '\0' || c == '\\')
			return false;
	}
	size_t pos = 0u;
	while (pos <= rel_path.size()) {
		size_t slash = rel_path.find('/', pos);
		std::string seg = (slash == std::string::npos) ? rel_path.substr(pos)
		                                               : rel_path.substr(pos, slash - pos);
		if (seg == ".." || seg == ".")
			return false;
		if (slash == std::string::npos)
			break;
		pos = slash + 1u;
	}
	return true;
}

int load_install_manifest(const std::string &path, InstallManifest &out, std::string *err)
{
	out = InstallManifest{};
	std::ifstream ifs(path);
	if (!ifs.is_open()) {
		if (err)
			*err = "cannot open manifest: " + path;
		return -ENOENT;
	}
	std::ostringstream oss;
	oss << ifs.rdbuf();

	JsonValue root;
	std::string perr;
	if (json_parse(oss.str(), root, &perr) != 0 || !root.is_object()) {
		if (err)
			*err = "invalid manifest JSON: " + perr;
		return -EINVAL;
	}

	if (const JsonValue *v = root.find("version"); v && v->is_string())
		out.version = v->as_string();
	if (const JsonValue *v = root.find("installed_at"); v && v->is_string())
		out.installed_at = v->as_string();
	if (const JsonValue *v = root.find("source_root"); v && v->is_string())
		out.source_root = v->as_string();

	if (const JsonValue *rts = root.find("runtimes"); rts && rts->is_object()) {
		for (const auto &kv : rts->as_object()) {
			if (kv.second.is_bool() && !kv.second.as_bool())
				continue;
			RuntimeRecord rec;
			rec.name = kv.first;
			if (kv.second.is_object()) {
				if (const JsonValue *rv = kv.second.find("version");
				    rv && rv->is_string())
					rec.version = rv->as_string();
				if (const JsonValue *rf = kv.second.find("files");
				    rf && rf->is_array()) {
					for (const auto &item : rf->as_array()) {
						if (item.is_string())
							rec.files.push_back(item.as_string());
					}
				}
			}
			out.runtimes.push_back(std::move(rec));
		}
	}
	return 0;
}

int save_install_manifest(const std::string &path, const InstallManifest &m, std::string *err)
{
	const std::string dir = parent_dir(path);
	int mkrc = mkdir_p(dir);
	if (mkrc != 0) {
		if (err)
			*err = "failed to create manifest directory: " + dir;
		return mkrc;
	}

	JsonValue root = JsonValue::make_object();
	root["version"] = m.version;
	root["installed_at"] = m.installed_at;
	if (!m.source_root.empty())
		root["source_root"] = m.source_root;

	JsonValue rts = JsonValue::make_object();
	for (const auto &rec : m.runtimes) {
		JsonValue obj = JsonValue::make_object();
		obj["version"] = rec.version;
		JsonValue files = JsonValue::make_array();
		for (const auto &f : rec.files)
			files.push_back(f);
		obj["files"] = std::move(files);
		rts[rec.name] = std::move(obj);
	}
	root["runtimes"] = std::move(rts);

	const std::string tmp =
		path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));
	{
		std::ofstream ofs(tmp, std::ios::out | std::ios::trunc);
		if (!ofs.is_open()) {
			if (err)
				*err = "cannot write manifest temp file: " + tmp;
			return -EIO;
		}
		ofs << json_stringify(root) << "\n";
		if (!ofs.good()) {
			if (err)
				*err = "failed writing manifest temp file: " + tmp;
			::unlink(tmp.c_str());
			return -EIO;
		}
	}
	if (::rename(tmp.c_str(), path.c_str()) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		if (err)
			*err = "failed replacing manifest: " + path;
		return -e;
	}
	return 0;
}

} /* namespace macnv::cli */
