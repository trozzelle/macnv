/*
 * macnv CLI: src/cli/macnv_runtime.h
 *
 * Optional runtime component manager (`macnv runtime list|install|remove`):
 * the pinned Apple-signed TinyGPU.app, the SHA-256-pinned NVIDIA GSP 570.144
 * firmware set, staged CUDA Toolkit headers, and the prebuilt cuBLAS/cudart
 * device kernels, and Mesa NVK. Also exports the subprocess, hashing, and tree-removal
 * helpers shared by `doctor`, `setup`, `uninstall`, and `app`.
 */
#ifndef MACNV_CLI_RUNTIME_H
#define MACNV_CLI_RUNTIME_H

#include "cli/macnv_paths.h"

#include <string>
#include <vector>

namespace macnv::cli
{

inline constexpr const char *kTinyGpuBinSuffix = "/Contents/MacOS/TinyGPU";
inline constexpr const char *kTinyGpuTeamId = "9YG3G8543N";
inline constexpr const char *kTinyGpuDextId = "org.tinygrad.tinygpu.driver2";
inline constexpr const char *kTinyGpuPinnedCommit = "c0d024f9ff0e1dc8fdf217f255da7101d91e8323";
inline constexpr const char *kTinyGpuZipSha256 =
	"0c47285e2232643210555cf30ce08289b9e55da261c300e0c82e8448a359a21f";

/* Where macOS asks the user to approve the TinyGPU DriverKit extension. */
inline constexpr const char *kDriverExtSettingsPath =
	"System Settings > General > Login Items & Extensions > Driver Extensions";

struct RuntimeCatalogEntry {
	const char *name;
	const char *description;
};

/* tinygpu, firmware-all, cuda-headers, cublas, nvk. */
const std::vector<RuntimeCatalogEntry> &known_optional_runtimes();
bool is_known_runtime(const std::string &name);

/*
 * TinyGPU.app bundle: $MACNV_TINYGPU_APP (the bundle or its Contents/MacOS/TinyGPU) or
 * /Applications/TinyGPU.app. Returns "" when the override is not an absolute path or cannot
 * name a bundle ("/" or the bare executable suffix).
 */
std::string tinygpu_app_path();

/* One pinned GSP firmware file: <root>/nvidia/<chip_dir>/gsp/<name>. */
struct FirmwarePin {
	const char *chip_dir;
	const char *name;
	const char *sha256;
};

/* The pinned NVIDIA GSP 570.144 set (ga102, ad102, gb202) from upstream linux-firmware. */
const std::vector<FirmwarePin> &firmware_pins();

/* Firmware chip directories in pin order: "ga102", "ad102", "gb202". */
std::vector<std::string> firmware_chip_dirs();

/*
 * Verify every pinned file of chip_dir (plus the shared ga102 gsp-570.144.bin GSP-RM image,
 * which every family loads) under fw_root. Returns 0, -ENOENT when a file is missing,
 * -EBADMSG on a SHA-256 mismatch, or another negated errno; err describes the failure.
 */
int verify_firmware_chip(const std::string &fw_root, const std::string &chip_dir, std::string &err);

/* Per-user firmware root: $XDG_DATA_HOME/macnv/firmware, else ~/.local/share/macnv/firmware. */
std::string user_firmware_root();

/*
 * Firmware root that `macnv runtime` installs into, lists, and removes: $MACNV_FW_DEST, else
 * $MACNV_FW_DIR (macnvd's own override), else user_firmware_root().
 */
std::string runtime_firmware_root();

/* True when every pinned file exists as a regular file under fw_root (no hashing). */
bool firmware_files_present(const std::string &fw_root);

/* Lowercase hex SHA-256 of a regular file; "" when it cannot be read. */
std::string sha256_file_hex(const std::string &path);

/* Prebuilt device kernels expected in <share_dir>/kernels. */
const std::vector<std::string> &expected_device_kernels();

/* 0 when path is a non-empty CUDA ELF (.cubin: ELF magic and e_machine EM_CUDA); else -errno. */
int verify_cubin_file(const std::string &path, std::string &err);

/* Run argv (execvp) inheriting stdio. Returns exit status, 128 on signal, or -errno. */
int run_cmd_inherit(const std::vector<std::string> &argv);

/*
 * Recursively remove a file or directory without following symlinks (ENOENT is success). Each
 * directory is opened with O_NOFOLLOW|O_DIRECTORY and its entries removed relative to that
 * descriptor (unlinkat), so a component swapped for a symlink is never traversed; trees deeper
 * than 64 levels fail with -ELOOP.
 */
int remove_path_tree_nofollow(const std::string &path);

std::string format_runtime_list_json(const InstallPaths &paths);
std::string format_runtime_list_text(const InstallPaths &paths);

/* CLI handler: `macnv runtime <list|install|remove> ...` */
int cmd_runtime(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_RUNTIME_H */
