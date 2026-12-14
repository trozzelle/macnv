/*
 * macnv CLI: src/cli/macnv_paths.h
 *
 * Executable-relative (or $MACNV_HOME) prefix resolution, SDK asset discovery,
 * per-user directories, and install.json manifest persistence shared across
 * all `macnv` subcommands.
 */
#ifndef MACNV_CLI_PATHS_H
#define MACNV_CLI_PATHS_H

#include <cstdint>
#include <string>
#include <sys/types.h>
#include <vector>

namespace macnv::cli
{

enum class LayoutMode : uint8_t {
	Installed = 0, /* <prefix>/bin/macnv -> <prefix>/{libexec/macnv,lib,include,share/macnv} */
	InTree = 1, /* <repo>/build/macnv -> <repo>/build/{macnvd,lib*.dylib}, <repo>/share/macnv */
};

struct InstallPaths {
	LayoutMode mode = LayoutMode::InTree;
	std::string exe_path;
	std::string root;          /* <prefix> in Installed mode; <repo> in InTree mode */
	std::string bin_dir;       /* <prefix>/bin or <repo>/build */
	std::string libexec_dir;   /* <prefix>/libexec/macnv or <repo>/build */
	std::string lib_dir;       /* <prefix>/lib or <repo>/build */
	std::string share_dir;     /* <prefix>/share/macnv or <repo>/share/macnv */
	std::string include_dir;   /* <prefix>/include or <repo>/include */
	std::string apps_dir;      /* <prefix>/apps; in-tree: <default_install_prefix()>/apps */
	std::string cuda_sysroot;  /* <share_dir>/cuda-sysroot (matches macnv-nvcc) */
	std::string firmware_dir;  /* <share_dir>/firmware (prefix-bundled GSP firmware) */
	std::string manifest_path; /* <share_dir>/install.json or <repo>/build/install.json */
};

struct RuntimeRecord {
	std::string name;
	std::string version;
	std::vector<std::string> files; /* relative paths under prefix */
};

struct InstallManifest {
	std::string version;
	std::string installed_at;
	std::string source_root;
	std::vector<RuntimeRecord> runtimes;
};

/* Pure layout detector from a canonical executable path (for unit testing). */
InstallPaths resolve_install_paths_from_exe(const std::string &canonical_exe_path);

/*
 * Installed layout rooted at an explicit prefix (as selected by $MACNV_HOME); exe_path is kept
 * as given. Trailing slashes on prefix are ignored.
 */
InstallPaths resolve_install_paths_from_prefix(const std::string &prefix,
                                               const std::string &exe_path);

/*
 * Resolve from the current process: $MACNV_HOME (when it names an installed macnv prefix, see
 * looks_like_installed_prefix) wins; otherwise the layout is detected from the running executable
 * (_NSGetExecutablePath + realpath). A source checkout is never an installed prefix.
 */
InstallPaths resolve_current_install_paths();

/* Homebrew owns the keg even when $MACNV_HOME names its opt symlink. */
bool is_homebrew_install(const InstallPaths &paths);

/*
 * Rewrite a Homebrew Cellar-rooted Installed layout onto its version-stable
 * <prefix>/opt/<formula>[/libexec] symlink so LaunchAgents survive
 * `brew upgrade`. Returns `paths` unchanged unless mode is Installed, root is
 * <prefix>/Cellar/<formula>/<ver>[/libexec], and the opt/ path exists and
 * resolves (realpath) to the same directory as root.
 */
InstallPaths resolve_stable_service_paths(const InstallPaths &paths);

/*
 * Resolve executables and SDK assets. Library finders honour the same environment overrides as
 * <macnv/discover.h> (MACNV_CUDA_LIB, MACNV_CUDART_LIB, MACNV_CUBLAS_LIB, MACNV_METAL_LIB,
 * MACNV_WIRE_LIB) and return "" when nothing exists. find_libexec_binary always returns its
 * primary candidate (<libexec_dir>/<name>) when no candidate exists, so callers can report it.
 */
std::string find_libexec_binary(const InstallPaths &p, const std::string &name);
std::string find_wire_library(const InstallPaths &p);
std::string find_cuda_library(const InstallPaths &p);
std::string find_cudart_library(const InstallPaths &p);
std::string find_cublas_library(const InstallPaths &p);
std::string find_metal_library(const InstallPaths &p);
/* Staging and removal always use prefix-relative paths, never environment overrides. */
inline constexpr const char *kVulkanLibrary = "lib/libvulkan_nouveau.dylib";
inline constexpr const char *kVulkanIcd = "share/vulkan/icd.d/nouveau_icd.json";
inline constexpr const char *kVulkanDrircMesa = "share/drirc.d/00-mesa-defaults.conf";
inline constexpr const char *kVulkanDrircNvk = "share/drirc.d/00-nvk-defaults.conf";
std::string vulkan_root(const InstallPaths &p);
std::string find_vulkan_library(const InstallPaths &p);
std::string find_vulkan_icd(const InstallPaths &p);
std::string user_vulkan_icd_path(const std::string &home);
std::vector<std::string> homebrew_vulkan_icd_paths();
/* <bin_dir>/macnv-nvcc (Installed) or <repo>/scripts/macnv-nvcc.sh (InTree); "" if absent. */
std::string find_nvcc_binary(const InstallPaths &p);
/* $MACNV_CUDA_SYSROOT, else p.cuda_sysroot when it is a directory; "" otherwise. */
std::string find_cuda_sysroot(const InstallPaths &p);
/*
 * First existing firmware directory in macnvd's own search order: $MACNV_FW_DIR,
 * $XDG_DATA_HOME/macnv/firmware (else ~/.local/share/macnv/firmware), then p.firmware_dir.
 * Returns "" when none exists.
 */
std::string find_firmware_dir(const InstallPaths &p);

/* <share_dir>/VERSION, else install.json "version", else the compiled-in MACNV_VERSION. */
std::string read_macnv_version(const InstallPaths &p);

/* $MACNV_SOCKET when set and non-empty, else /tmp/macnvd.sock. */
std::string default_socket_path();

/* Per-user directories. user_home_dir(): $HOME, else the passwd entry, else /tmp. */
std::string user_home_dir();
/*
 * $MACNV_HOME when absolute and not a source checkout, else ~/.local/macnv: the default install
 * prefix (install.sh).
 */
std::string default_install_prefix();
std::string user_log_dir();           /* ~/Library/Logs/macnv */
std::string user_state_dir();         /* $XDG_STATE_HOME/macnv (absolute) or ~/.local/state/macnv */
std::string user_launch_agents_dir(); /* ~/Library/LaunchAgents */

/* Read/write install.json. Returns 0 on success or negated errno. */
int load_install_manifest(const std::string &path, InstallManifest &out,
                          std::string *err = nullptr);
int save_install_manifest(const std::string &path, const InstallManifest &m,
                          std::string *err = nullptr);

/* Returns true iff rel_path is non-empty, relative, and contains no '..'/'.' segments or NULs. */
bool is_safe_relative_path(const std::string &rel_path);

/*
 * Shared filesystem helpers for the CLI modules.
 *
 * strip_trailing_slashes keeps a lone "/". parent_dir returns "." for a bare name and "/" for a
 * child of the root; basename_of ignores trailing slashes. is_regular_file / is_directory follow
 * symlinks (stat(2)). env_nonempty returns the value of a set, non-empty variable, else nullptr.
 */
std::string strip_trailing_slashes(std::string p);
std::string parent_dir(const std::string &path);
std::string basename_of(const std::string &path);
bool is_regular_file(const std::string &p);
bool is_directory(const std::string &p);
const char *env_nonempty(const char *name);

/*
 * mkdir -p: create every missing component of dir (absolute or relative) with mode. Returns 0,
 * -EINVAL for an empty path or one holding a NUL, -ENOTDIR when an existing component is not a
 * directory, or the negated mkdir(2) errno.
 */
int mkdir_p(const std::string &dir, mode_t mode = 0755);

/*
 * Replace dest (absolute) atomically: create missing parent directories, write content to an
 * O_CREAT|O_EXCL|O_NOFOLLOW temporary file beside it, fsync, then rename(2). Never writes
 * through or replaces a symlink or non-regular file. Returns 0 or a negated errno with err set.
 */
int write_file_atomic_nofollow(const std::string &dest, const std::string &content,
                               std::string &err, mode_t mode = 0644);

/*
 * A macnv source checkout (a git work tree, or a directory holding Makefile and src/macnvd.c).
 * Never treated as an installed prefix.
 */
bool is_source_checkout(const std::string &dir);

/*
 * An installed macnv prefix: not a source checkout, and holding share/macnv/VERSION,
 * libexec/macnv/macnvd, or lib/libmacnv_wire.<ext>.
 */
bool looks_like_installed_prefix(const std::string &root);

/*
 * path when absolute (or empty), else getcwd() joined with path (leading "./" segments dropped;
 * symlinks are not resolved). Returns "" when the working directory cannot be determined.
 */
std::string absolute_path(const std::string &path);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_PATHS_H */
