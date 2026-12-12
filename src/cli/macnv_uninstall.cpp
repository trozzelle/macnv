/*
 * macnv CLI: src/cli/macnv_uninstall.cpp
 */

#include "cli/macnv_uninstall.h"
#include "cli/json.h"
#include "cli/macnv_runtime.h"
#include "cli/macnv_service.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <iostream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace macnv::cli
{
namespace
{

constexpr const char *kMacosPkgId = "com.macnv.pkg.core";
constexpr const char *kMacosPkgPrefix = "/opt/macnv";
constexpr const char *kMacosPathsFile = "/etc/paths.d/macnv";
constexpr size_t kMaxRegistrationBytes = 65536u;

void print_uninstall_usage(FILE *out)
{
	std::fprintf(out,
	             "Usage: macnv uninstall [options]\n"
	             "\n"
	             "Remove macnv for the way it was installed (.pkg, Homebrew, or prefix):\n"
	             "  - Stops and removes the com.macnv.* LaunchAgents\n"
	             "  - .pkg: removes /opt/macnv, /etc/paths.d/macnv, the system pkg-config,\n"
	             "    CMake, and sdk.json registrations, and the com.macnv.pkg.core receipt\n"
	             "  - Prefix: removes ~/.config/macnv/sdk.json (when it points here),\n"
	             "    ~/.local/bin links into the prefix, and the prefix directory\n"
	             "  - Homebrew: prints the 'brew uninstall macnv' steps\n"
	             "  - Never removes TinyGPU.app (disable it in System Settings first)\n"
	             "\n"
	             "Options:\n"
	             "  -y, --yes     Do not ask for confirmation (required without a TTY)\n"
	             "  --purge       Also delete ~/.config/macnv, ~/.cache/macnv,\n"
	             "                ~/.local/share/macnv (firmware), ~/.local/state/macnv,\n"
	             "                and ~/Library/Logs/macnv\n"
	             "  --dry-run     Print the plan without changing anything\n"
	             "  -h, --help    Show this help\n");
}

std::string strip_trailing_slashes(std::string s)
{
	while (s.size() > 1u && s.back() == '/')
		s.pop_back();
	return s;
}

std::string parent_dir(const std::string &path)
{
	const std::string p = strip_trailing_slashes(path);
	const size_t slash = p.rfind('/');
	if (slash == std::string::npos)
		return ".";
	if (slash == 0u)
		return "/";
	return p.substr(0u, slash);
}

std::vector<std::string> split_path_components(const std::string &path)
{
	std::vector<std::string> parts;
	size_t i = 0u;
	while (i < path.size()) {
		while (i < path.size() && path[i] == '/')
			++i;
		const size_t start = i;
		while (i < path.size() && path[i] != '/')
			++i;
		if (i > start)
			parts.push_back(path.substr(start, i - start));
	}
	return parts;
}

std::string normalize_lexical_absolute(const std::string &abs_path)
{
	if (abs_path.empty() || abs_path[0] != '/')
		return {};
	std::vector<std::string> stack;
	for (const auto &seg : split_path_components(abs_path)) {
		if (seg == ".")
			continue;
		if (seg == "..") {
			if (!stack.empty())
				stack.pop_back();
			continue;
		}
		stack.push_back(seg);
	}
	if (stack.empty())
		return "/";
	std::string out;
	for (const auto &seg : stack)
		out += "/" + seg;
	return out;
}

std::string resolve_symlink_target(const std::string &link_path, const std::string &target)
{
	if (target.empty())
		return {};
	if (target[0] == '/')
		return normalize_lexical_absolute(target);
	return normalize_lexical_absolute(parent_dir(link_path) + "/" + target);
}

bool path_starts_with_prefix(const std::string &path, const std::string &prefix)
{
	const std::string p = strip_trailing_slashes(path);
	const std::string pre = strip_trailing_slashes(prefix);
	if (pre.empty() || p.size() < pre.size() || p.compare(0u, pre.size(), pre) != 0)
		return false;
	return p.size() == pre.size() || p[pre.size()] == '/' || pre == "/";
}

bool default_path_exists(const std::string &path)
{
	struct stat st = {};
	return !path.empty() && ::lstat(path.c_str(), &st) == 0;
}

bool default_is_dir_writable(const std::string &path)
{
	return !path.empty() && ::access(path.c_str(), W_OK | X_OK) == 0;
}

bool default_pkg_receipt_exists(const std::string &pkg_id)
{
	std::string out;
	return run_cmd_capture({"/usr/sbin/pkgutil", "--pkg-info", pkg_id}, out) == 0;
}

int default_unlink_file(const std::string &path)
{
	if (::unlink(path.c_str()) != 0 && errno != ENOENT)
		return -errno;
	return 0;
}

std::string default_read_symlink(const std::string &path)
{
	char buf[PATH_MAX];
	const ssize_t n = ::readlink(path.c_str(), buf, sizeof(buf) - 1u);
	if (n <= 0)
		return {};
	buf[n] = '\0';
	return std::string(buf);
}

std::string default_home_dir()
{
	const char *h = std::getenv("HOME");
	return (h && h[0] == '/') ? strip_trailing_slashes(h) : std::string();
}

bool default_confirm(const std::string &prompt, bool default_yes)
{
	std::fprintf(stdout, "%s [%s]: ", prompt.c_str(), default_yes ? "Y/n" : "y/N");
	std::fflush(stdout);
	std::string line;
	if (!std::getline(std::cin, line))
		return false;
	size_t i = 0u;
	while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i])))
		++i;
	if (i >= line.size())
		return default_yes;
	return std::tolower(static_cast<unsigned char>(line[i])) == 'y';
}

void print_tinygpu_note(FILE *out)
{
	std::fprintf(out,
	             "\nTinyGPU.app is a DriverKit system extension and is not removed.\n"
	             "To remove it:\n"
	             "  1. Turn off TinyGPU in %s.\n"
	             "  2. Quit TinyGPU and move /Applications/TinyGPU.app to the Trash.\n",
	             kDriverExtSettingsPath);
}

int read_small_nofollow_file(const std::string &path, std::string &out)
{
	out.clear();
	const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	if (fd < 0)
		return -errno;
	struct stat st = {};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
	    static_cast<uint64_t>(st.st_size) > kMaxRegistrationBytes) {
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
		if (out.size() + static_cast<size_t>(n) > kMaxRegistrationBytes) {
			::close(fd);
			out.clear();
			return -EFBIG;
		}
		out.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return 0;
}

bool dir_contains_only_entry(const std::string &dir_path, const std::string &entry_name)
{
	DIR *dp = ::opendir(dir_path.c_str());
	if (!dp)
		return false;
	bool saw_target = false;
	bool saw_other = false;
	while (struct dirent *ent = ::readdir(dp)) {
		if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0)
			continue;
		if (entry_name == ent->d_name)
			saw_target = true;
		else
			saw_other = true;
	}
	::closedir(dp);
	return saw_target && !saw_other;
}

bool pc_file_matches_prefix(const std::string &content, const std::string &prefix)
{
	const std::string want = "prefix=" + strip_trailing_slashes(prefix);
	std::istringstream iss(content);
	std::string line;
	while (std::getline(iss, line)) {
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		if (line == want)
			return true;
	}
	return false;
}

const char *origin_label(InstallOrigin o)
{
	return o == InstallOrigin::MacosPkg ? "macOS .pkg" : "prefix install";
}

} /* namespace */

int parse_uninstall_args(const std::vector<std::string> &args, UninstallOptions &opts,
                         std::string &err)
{
	err.clear();
	for (const auto &a : args) {
		if (a == "-h" || a == "--help") {
			opts.show_help = true;
			return 0;
		}
		if (a == "-y" || a == "--yes") {
			opts.assume_yes = true;
		} else if (a == "--purge") {
			opts.purge = true;
		} else if (a == "--dry-run") {
			opts.dry_run = true;
		} else {
			err = "unknown option: " + a;
			return -EINVAL;
		}
	}
	return 0;
}

InstallOrigin detect_install_origin(const InstallPaths &paths, const UninstallHooks &hooks)
{
	if (paths.mode != LayoutMode::Installed)
		return InstallOrigin::InTree;
	const std::string root = strip_trailing_slashes(paths.root);
	if (root.find("/Cellar/macnv/") != std::string::npos ||
	    root.find("/opt/homebrew/opt/macnv") == 0u || root.find("/usr/local/opt/macnv") == 0u)
		return InstallOrigin::Homebrew;
	if (root == kMacosPkgPrefix && hooks.pkg_receipt_exists &&
	    hooks.pkg_receipt_exists(kMacosPkgId))
		return InstallOrigin::MacosPkg;
	return InstallOrigin::Prefix;
}

bool is_safe_uninstall_prefix(const std::string &prefix, const std::string &home)
{
	if (prefix.empty() || prefix[0] != '/')
		return false;
	const std::vector<std::string> parts = split_path_components(prefix);
	if (parts.empty())
		return false;
	for (const auto &seg : parts) {
		if (seg == "." || seg == "..")
			return false;
	}
	std::string p;
	for (const auto &seg : parts)
		p += "/" + seg;

	static const char *const kProtectedSubtrees[] = {
		"/System",   "/Library", "/Applications", "/bin",         "/sbin", "/usr/bin",
		"/usr/sbin", "/usr/lib", "/etc",          "/private/etc", "/dev",  "/Volumes",
	};
	for (const char *sub : kProtectedSubtrees) {
		if (path_starts_with_prefix(p, sub))
			return false;
	}
	static const char *const kProtectedExact[] = {
		"/opt", "/usr",     "/usr/local", "/opt/homebrew", "/Users",
		"/tmp", "/private", "/var",       "/private/tmp",  "/private/var",
	};
	for (const char *prot : kProtectedExact) {
		if (p == prot)
			return false;
	}
	static const char *const kProtectedUserDirs[] = {
		"Desktop", "Documents", "Downloads", "Library", "Applications", "Movies",
		"Music",   "Pictures",  "Public",    ".local",  ".config",      ".cache",
	};
	if (parts[0] == "Users") {
		if (parts.size() <= 2u)
			return false;
		if (parts.size() == 3u) {
			for (const char *ud : kProtectedUserDirs) {
				if (parts[2] == ud)
					return false;
			}
		}
		if (parts.size() == 4u && parts[2] == ".local" &&
		    (parts[3] == "bin" || parts[3] == "share" || parts[3] == "state"))
			return false;
	}
	const std::string norm_home = normalize_lexical_absolute(home);
	if (!norm_home.empty() && norm_home != "/") {
		if (p == norm_home || p == norm_home + "/.local" ||
		    p == norm_home + "/.local/bin" || p == norm_home + "/.local/share" ||
		    p == norm_home + "/.local/state")
			return false;
		for (const char *ud : kProtectedUserDirs) {
			if (p == norm_home + "/" + ud)
				return false;
		}
	}
	return true;
}

std::vector<std::string> collect_owned_pkg_registrations(const std::string &prefix,
                                                         const std::string &sys_root)
{
	std::vector<std::string> out;
	const std::string pref = strip_trailing_slashes(prefix);
	if (pref.empty() || pref[0] != '/')
		return out;
	const std::string base =
		sys_root.empty() ? std::string() : strip_trailing_slashes(sys_root);
	auto on_disk = [&](const std::string &logical) { return base + logical; };

	/* 1. /usr/local/lib/pkgconfig/macnv-*.pc rewritten to prefix=<prefix>. */
	{
		const std::string pc_dir = "/usr/local/lib/pkgconfig";
		std::vector<std::string> names;
		if (DIR *dp = ::opendir(on_disk(pc_dir).c_str())) {
			while (struct dirent *ent = ::readdir(dp)) {
				const std::string n = ent->d_name;
				if (n.size() > 9u && n.compare(0u, 6u, "macnv-") == 0 &&
				    n.compare(n.size() - 3u, 3u, ".pc") == 0)
					names.push_back(n);
			}
			::closedir(dp);
		}
		std::sort(names.begin(), names.end());
		for (const auto &n : names) {
			const std::string logical = pc_dir + "/" + n;
			std::string raw;
			if (read_small_nofollow_file(on_disk(logical), raw) == 0 &&
			    pc_file_matches_prefix(raw, pref))
				out.push_back(logical);
		}
	}

	/* 2. /usr/local/lib/cmake/macnv/macnvConfig.cmake symlink into the prefix. */
	{
		const std::string dir_logical = "/usr/local/lib/cmake/macnv";
		const std::string link_logical = dir_logical + "/macnvConfig.cmake";
		struct stat st = {};
		if (::lstat(on_disk(link_logical).c_str(), &st) == 0 && S_ISLNK(st.st_mode)) {
			const std::string resolved = resolve_symlink_target(
				link_logical, default_read_symlink(on_disk(link_logical)));
			if (!resolved.empty() && path_starts_with_prefix(resolved, pref)) {
				out.push_back(dir_contains_only_entry(on_disk(dir_logical),
				                                      "macnvConfig.cmake")
				                      ? dir_logical
				                      : link_logical);
			}
		}
	}

	/* 3. /Library/Application Support/macnv/sdk.json naming the prefix. */
	{
		const std::string dir_logical = "/Library/Application Support/macnv";
		const std::string sdk_logical = dir_logical + "/sdk.json";
		std::string raw;
		JsonValue root;
		if (read_small_nofollow_file(on_disk(sdk_logical), raw) == 0 &&
		    json_parse(raw, root) == 0 && root.is_object()) {
			const JsonValue *p = root.find("prefix");
			if (p && p->is_string() && strip_trailing_slashes(p->as_string()) == pref) {
				out.push_back(
					dir_contains_only_entry(on_disk(dir_logical), "sdk.json")
						? dir_logical
						: sdk_logical);
			}
		}
	}
	return out;
}

std::vector<std::string> user_purge_dirs(const std::string &home)
{
	if (home.empty() || home[0] != '/' || home == "/")
		return {};
	return {
		home + "/.config/macnv",      home + "/.cache/macnv",
		home + "/.local/share/macnv", home + "/.local/state/macnv",
		home + "/Library/Logs/macnv",
	};
}

UninstallHooks make_default_uninstall_hooks()
{
	UninstallHooks h;
	h.is_stdin_tty = []() { return ::isatty(STDIN_FILENO) != 0; };
	h.confirm = default_confirm;
	h.path_exists = default_path_exists;
	h.is_dir_writable = default_is_dir_writable;
	h.pkg_receipt_exists = default_pkg_receipt_exists;
	h.uninstall_service = [](const InstallPaths &paths) {
		return cmd_service(paths, {"uninstall"});
	};
	h.run_cmd = run_cmd_inherit;
	h.remove_path_tree = remove_path_tree_nofollow;
	h.unlink_file = default_unlink_file;
	h.read_symlink = default_read_symlink;
	h.home_dir = default_home_dir;
	h.effective_uid = []() { return static_cast<uint32_t>(::geteuid()); };
	h.is_under_sudo = []() {
		const char *suid = std::getenv("SUDO_UID");
		return suid != nullptr && suid[0] != '\0';
	};
	h.sdk_env = make_default_sdk_registration_env;
	h.collect_pkg_registrations = [](const std::string &prefix) {
		return collect_owned_pkg_registrations(prefix);
	};
	return h;
}

UninstallResult run_uninstall(const InstallPaths &paths, const UninstallOptions &opts,
                              const UninstallHooks &hooks)
{
	UninstallResult res;
	FILE *out = hooks.out ? hooks.out : stdout;
	FILE *err = hooks.err ? hooks.err : stderr;
	const std::string root = strip_trailing_slashes(paths.root);
	const std::string home = hooks.home_dir ? hooks.home_dir() : std::string();
	res.origin = detect_install_origin(paths, hooks);
	const uint32_t euid = hooks.effective_uid ? hooks.effective_uid() : 501u;
	const bool under_sudo = hooks.is_under_sudo && hooks.is_under_sudo();

	if (euid == 0u && under_sudo) {
		std::fprintf(err,
		             "macnv uninstall: do not run with sudo.\n"
		             "  Run 'macnv uninstall' as your normal user so your LaunchAgents\n"
		             "  and user files are cleaned up; macnv asks for sudo when needed.\n");
		res.exit_code = 1;
		return res;
	}
	if (res.origin == InstallOrigin::InTree) {
		std::fprintf(err,
		             "macnv uninstall: running from a source checkout (%s).\n"
		             "  Run 'make clean', or run an installed 'macnv' binary.\n",
		             root.c_str());
		res.exit_code = 1;
		return res;
	}
	if (res.origin == InstallOrigin::Homebrew) {
		std::fprintf(out,
		             "Detected a Homebrew installation (%s).\n"
		             "Uninstall macnv with Homebrew:\n"
		             "  macnv service uninstall\n"
		             "  brew uninstall macnv\n",
		             root.c_str());
		if (opts.purge)
			std::fprintf(
				out,
				"To also remove user config, cache, firmware, state, logs:\n"
				"  rm -rf ~/.config/macnv ~/.cache/macnv ~/.local/share/macnv\n"
				"  rm -rf ~/.local/state/macnv ~/Library/Logs/macnv\n");
		print_tinygpu_note(out);
		return res;
	}
	if (!is_safe_uninstall_prefix(root, home)) {
		std::fprintf(err, "macnv uninstall: refusing to remove unsafe prefix path %s\n",
		             root.c_str());
		res.exit_code = 1;
		return res;
	}
	const bool has_marker =
		hooks.path_exists && (hooks.path_exists(root + "/libexec/macnv/macnvd") ||
	                              hooks.path_exists(root + "/share/macnv/VERSION") ||
	                              hooks.path_exists(root + "/share/macnv/install.json"));
	if (!has_marker) {
		std::fprintf(err,
		             "macnv uninstall: %s is not a macnv prefix; refusing to remove it\n",
		             root.c_str());
		res.exit_code = 1;
		return res;
	}

	std::vector<std::string> symlinks;
	if (res.origin == InstallOrigin::Prefix && !home.empty() && hooks.read_symlink) {
		for (const char *name :
		     {"macnv", "macnv-stat", "macnv-nvcc", "macnv-fetch-cuda-headers"}) {
			const std::string link = home + "/.local/bin/" + name;
			const std::string resolved =
				resolve_symlink_target(link, hooks.read_symlink(link));
			if (!resolved.empty() && path_starts_with_prefix(resolved, root))
				symlinks.push_back(link);
		}
	}
	const std::vector<std::string> purge =
		opts.purge ? user_purge_dirs(home) : std::vector<std::string>{};
	SdkRegistrationEnv senv;
	if (hooks.sdk_env)
		senv = hooks.sdk_env();
	else
		senv.home_dir = home;
	const SdkDiscoveryStatus disc = inspect_sdk_discovery(paths, senv);
	const std::vector<std::string> pkg_regs =
		(res.origin == InstallOrigin::MacosPkg && hooks.collect_pkg_registrations)
			? hooks.collect_pkg_registrations(kMacosPkgPrefix)
			: std::vector<std::string>{};
	const bool needs_sudo =
		euid != 0u && (res.origin == InstallOrigin::MacosPkg ||
	                       !(hooks.is_dir_writable && hooks.is_dir_writable(parent_dir(root))));

	std::fprintf(out, "macnv uninstall (%s):\n", origin_label(res.origin));
	std::fprintf(out, "  1. Stop and remove the com.macnv.* LaunchAgents (if installed)\n");
	if (disc.user_sdk_matches_prefix)
		std::fprintf(out, "  - Remove %s (points at %s)\n", disc.user_sdk_json.c_str(),
		             root.c_str());
	if (res.origin == InstallOrigin::MacosPkg) {
		std::fprintf(out, "  2. Remove %s and %s%s\n", kMacosPkgPrefix, kMacosPathsFile,
		             needs_sudo ? " (sudo required)" : "");
		for (const auto &reg : pkg_regs)
			std::fprintf(out, "  - Remove .pkg registration %s\n", reg.c_str());
		std::fprintf(out, "  3. Forget the installer receipt %s\n", kMacosPkgId);
	} else {
		for (const auto &link : symlinks)
			std::fprintf(out, "  - Remove symlink %s\n", link.c_str());
		std::fprintf(out, "  2. Remove %s%s\n", root.c_str(),
		             needs_sudo ? " (sudo required)" : "");
	}
	if (!purge.empty()) {
		std::fprintf(out, "  - Purge user data:");
		for (const auto &d : purge)
			std::fprintf(out, " %s", d.c_str());
		std::fprintf(out, "\n");
	}

	if (opts.dry_run) {
		std::fprintf(out, "\nDry run: nothing was changed.\n");
		print_tinygpu_note(out);
		return res;
	}
	if (!opts.assume_yes) {
		if (!(hooks.is_stdin_tty && hooks.is_stdin_tty())) {
			std::fprintf(err, "macnv uninstall: no terminal to confirm; pass --yes to "
			                  "proceed or --dry-run to preview.\n");
			res.exit_code = 1;
			return res;
		}
		if (!(hooks.confirm && hooks.confirm("Proceed with uninstall?", false))) {
			std::fprintf(out, "Uninstall cancelled.\n");
			return res;
		}
	}

	if (hooks.uninstall_service) {
		const int rc = hooks.uninstall_service(paths);
		if (rc == 0)
			res.service_removed = true;
		else
			std::fprintf(err,
			             "macnv uninstall: warning: service uninstall returned %d\n",
			             rc);
	}
	if (!senv.home_dir.empty()) {
		const SdkRegisterResult ures = unregister_sdk(paths, SdkRegisterOptions{}, senv);
		res.registrations_removed = ures.sdk_json_removed;
	}

	if (res.origin == InstallOrigin::MacosPkg) {
		if (!hooks.run_cmd) {
			std::fprintf(err, "macnv uninstall: no command runner available.\n");
			res.exit_code = 1;
			return res;
		}
		std::vector<std::string> rm_argv;
		if (needs_sudo)
			rm_argv.push_back("/usr/bin/sudo");
		rm_argv.insert(rm_argv.end(),
		               {"/bin/rm", "-rf", "--", kMacosPkgPrefix, kMacosPathsFile});
		rm_argv.insert(rm_argv.end(), pkg_regs.begin(), pkg_regs.end());
		const int rm_rc = hooks.run_cmd(rm_argv);
		if (rm_rc != 0) {
			std::fprintf(err, "macnv uninstall: cannot remove %s (exit %d).\n",
			             kMacosPkgPrefix, rm_rc);
			res.exit_code = 1;
			return res;
		}
		res.prefix_removed = true;
		res.registrations_removed = res.registrations_removed || !pkg_regs.empty();
		std::vector<std::string> fg_argv;
		if (needs_sudo)
			fg_argv.push_back("/usr/bin/sudo");
		fg_argv.insert(fg_argv.end(), {"/usr/sbin/pkgutil", "--forget", kMacosPkgId});
		const int fg_rc = hooks.run_cmd(fg_argv);
		if (fg_rc == 0)
			res.pkg_forgotten = true;
		else
			std::fprintf(err,
			             "macnv uninstall: warning: pkgutil --forget %s returned %d.\n",
			             kMacosPkgId, fg_rc);
	} else {
		for (const auto &link : symlinks) {
			const int urc = hooks.unlink_file ? hooks.unlink_file(link) : -ENOSYS;
			if (urc != 0)
				std::fprintf(err,
				             "macnv uninstall: warning: cannot remove %s (%s).\n",
				             link.c_str(), std::strerror(-urc));
		}
		int rm_rc;
		if (needs_sudo)
			rm_rc = hooks.run_cmd ? hooks.run_cmd({"/usr/bin/sudo", "/bin/rm", "-rf",
			                                       "--", root})
			                      : -ENOSYS;
		else
			rm_rc = hooks.remove_path_tree ? hooks.remove_path_tree(root) : -ENOSYS;
		if (rm_rc != 0) {
			std::fprintf(err, "macnv uninstall: cannot remove %s (rc=%d).\n",
			             root.c_str(), rm_rc);
			res.exit_code = 1;
			return res;
		}
		res.prefix_removed = true;
	}

	if (!purge.empty() && hooks.remove_path_tree) {
		bool all_ok = true;
		for (const auto &d : purge) {
			const int prc = hooks.remove_path_tree(d);
			if (prc != 0) {
				std::fprintf(err,
				             "macnv uninstall: warning: cannot remove %s (%s).\n",
				             d.c_str(), std::strerror(-prc));
				all_ok = false;
			}
		}
		res.user_data_purged = all_ok;
	}
	std::fprintf(out, "\nmacnv has been uninstalled.\n");
	print_tinygpu_note(out);
	return res;
}

int cmd_uninstall(const InstallPaths &paths, const std::vector<std::string> &args)
{
	UninstallOptions opts;
	std::string err;
	if (parse_uninstall_args(args, opts, err) != 0) {
		std::fprintf(stderr, "macnv uninstall: %s\n", err.c_str());
		print_uninstall_usage(stderr);
		return 2;
	}
	if (opts.show_help) {
		print_uninstall_usage(stdout);
		return 0;
	}
	return run_uninstall(paths, opts, make_default_uninstall_hooks()).exit_code;
}

} /* namespace macnv::cli */
