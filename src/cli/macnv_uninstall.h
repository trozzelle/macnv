/*
 * macnv CLI: src/cli/macnv_uninstall.h
 *
 * Install-method-aware uninstaller (`macnv uninstall`) for the macOS .pkg
 * (/opt/macnv + /etc/paths.d/macnv + system discovery files), Homebrew
 * (guidance only), and prefix installs (install.sh / release installer).
 * Never removes TinyGPU.app (a DriverKit system extension).
 */
#ifndef MACNV_CLI_UNINSTALL_H
#define MACNV_CLI_UNINSTALL_H

#include "cli/macnv_paths.h"
#include "cli/macnv_sdk.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace macnv::cli
{

enum class InstallOrigin : uint8_t {
	InTree = 0,
	Homebrew = 1,
	MacosPkg = 2,
	Prefix = 3,
};

struct UninstallOptions {
	bool assume_yes = false;
	bool purge = false;
	bool dry_run = false;
	bool show_help = false;
};

struct UninstallHooks {
	std::function<bool()> is_stdin_tty;
	std::function<bool(const std::string &prompt, bool default_yes)> confirm;
	std::function<bool(const std::string &path)> path_exists; /* lstat */
	std::function<bool(const std::string &path)> is_dir_writable;
	std::function<bool(const std::string &pkg_id)> pkg_receipt_exists;
	std::function<int(const InstallPaths &paths)> uninstall_service;
	std::function<int(const std::vector<std::string> &argv)> run_cmd;
	std::function<int(const std::string &path)> remove_path_tree;
	std::function<int(const std::string &path)> unlink_file;
	std::function<std::string(const std::string &link_path)> read_symlink;
	std::function<std::string()> home_dir;
	std::function<uint32_t()> effective_uid;
	std::function<bool()> is_under_sudo;
	std::function<SdkRegistrationEnv()> sdk_env;
	std::function<std::vector<std::string>(const std::string &prefix)>
		collect_pkg_registrations;
	FILE *out = stdout;
	FILE *err = stderr;
};

struct UninstallResult {
	int exit_code = 0;
	InstallOrigin origin = InstallOrigin::Prefix;
	bool service_removed = false;
	bool prefix_removed = false;
	bool pkg_forgotten = false;
	bool user_data_purged = false;
	bool registrations_removed = false;
};

/* Parse `macnv uninstall` flags. Returns 0 or -EINVAL with err set. */
int parse_uninstall_args(const std::vector<std::string> &args, UninstallOptions &opts,
                         std::string &err);

/* In-tree checkout, Homebrew Cellar, the /opt/macnv .pkg (receipt present), or a prefix. */
InstallOrigin detect_install_origin(const InstallPaths &paths, const UninstallHooks &hooks);

/* False for /, system trees, $HOME and its standard folders, and paths with ./.. segments. */
bool is_safe_uninstall_prefix(const std::string &prefix, const std::string &home);

/*
 * .pkg discovery registrations owned by prefix: /usr/local/lib/pkgconfig/macnv-*.pc,
 * /usr/local/lib/cmake/macnv (or its macnvConfig.cmake symlink), and the
 * /Library/Application Support/macnv sdk.json. sys_root re-roots the lookups (tests).
 */
std::vector<std::string> collect_owned_pkg_registrations(const std::string &prefix,
                                                         const std::string &sys_root = {});

/* ~/.config/macnv, ~/.cache/macnv, ~/.local/share/macnv, ~/.local/state/macnv,
 * ~/Library/Logs/macnv (empty for an unusable home). */
std::vector<std::string> user_purge_dirs(const std::string &home);

UninstallHooks make_default_uninstall_hooks();

UninstallResult run_uninstall(const InstallPaths &paths, const UninstallOptions &opts,
                              const UninstallHooks &hooks);

int cmd_uninstall(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_UNINSTALL_H */
