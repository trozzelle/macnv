/*
 * macnv CLI: src/cli/macnv_runtime.cpp
 */

#include "cli/macnv_runtime.h"
#include "cli/json.h"
#include "cli/macnv_service.h"
#include "cli/macnv_sdk.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <copyfile.h>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace macnv::cli
{
namespace
{

constexpr const char *kFirmwareVersion = "570.144";
constexpr const char *kNvkVersion = "26.2.4";
constexpr const char *kFirmwareBaseUrl = "https://gitlab.com/kernel-firmware/linux-firmware/-/raw/"
					 "0a6871b19abf5d6e024b5d208b101ae53e7fa0de";
constexpr const char *kTinyGpuReleasesUrl = "https://github.com/tinygrad/tinygpu_releases/raw/";
constexpr uint16_t kElfMachineCuda = 190u;
/* Bounded downloads: a stalled connection or transfer fails instead of hanging setup. */
constexpr const char *kCurlConnectTimeout = "15";
constexpr const char *kCurlMaxTime = "600";
constexpr int kDownloadTimeoutSec = 660;

/* Line of `codesign -dv` output equal to TeamIdentifier=<pinned team id>. */
bool codesign_team_matches(const std::string &app)
{
	std::string verify_out;
	if (run_cmd_capture({"/usr/bin/codesign", "--verify", "--deep", "--strict", "--", app},
	                    verify_out) != 0)
		return false;
	std::string dv_out;
	if (run_cmd_capture({"/usr/bin/codesign", "-dv", "--verbose=2", "--", app}, dv_out) != 0)
		return false;
	const std::string want = std::string("TeamIdentifier=") + kTinyGpuTeamId;
	std::istringstream iss(dv_out);
	std::string line;
	while (std::getline(iss, line)) {
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		if (line == want)
			return true;
	}
	return false;
}

bool tinygpu_binary_present(const std::string &app)
{
	return !app.empty() && is_regular_file(app + kTinyGpuBinSuffix);
}

/* Private temporary directory removed (without following symlinks) on every exit path. */
class ScopedTempDir
{
public:
	ScopedTempDir() = default;
	ScopedTempDir(const ScopedTempDir &) = delete;
	ScopedTempDir &operator=(const ScopedTempDir &) = delete;
	~ScopedTempDir()
	{
		if (!path_.empty())
			(void)remove_path_tree_nofollow(path_);
	}

	bool create(const char *name)
	{
		const char *tmp = env_nonempty("TMPDIR");
		const std::string base = tmp ? strip_trailing_slashes(tmp) : std::string("/tmp");
		std::string tmpl = base + "/" + name + ".XXXXXX";
		if (::mkdtemp(tmpl.data()) == nullptr)
			return false;
		path_ = tmpl;
		return true;
	}

	const std::string &path() const
	{
		return path_;
	}

private:
	std::string path_;
};

/* The nearest existing ancestor of dir (or dir itself) is a directory writable by this user. */
bool nearest_existing_dir_writable(std::string dir)
{
	for (;;) {
		struct stat st = {};
		if (::stat(dir.c_str(), &st) == 0)
			return S_ISDIR(st.st_mode) && ::access(dir.c_str(), W_OK) == 0;
		const std::string up = parent_dir(dir);
		if (up == dir)
			return false;
		dir = up;
	}
}

std::string with_output(const std::string &msg, const std::string &out)
{
	if (out.empty())
		return msg;
	std::string trimmed = out;
	while (!trimmed.empty() && (trimmed.back() == '\n' || trimmed.back() == '\r'))
		trimmed.pop_back();
	return msg + ": " + trimmed;
}

/*
 * Install the pinned, unmodified Apple-signed TinyGPU.app (same pins as install.sh): download,
 * SHA-256 of the archive, codesign --verify --deep --strict, TeamIdentifier, copy, then request
 * DriverKit activation. Idempotent when a verified app is already installed.
 */
int install_tinygpu_runtime(std::string &err)
{
	const std::string app = tinygpu_app_path();
	if (app.empty()) {
		const char *env = std::getenv("MACNV_TINYGPU_APP");
		err = std::string("MACNV_TINYGPU_APP=") + (env ? env : "") +
		      " does not name a TinyGPU.app bundle";
		return 1;
	}
	if (tinygpu_binary_present(app)) {
		if (!codesign_team_matches(app)) {
			err = "existing " + app +
			      " failed codesign or TeamIdentifier=" + kTinyGpuTeamId +
			      " verification; remove it and re-run 'macnv runtime install tinygpu'";
			return 1;
		}
		std::printf("TinyGPU.app verified at %s (TeamIdentifier=%s)\n", app.c_str(),
		            kTinyGpuTeamId);
		return 0;
	}
	struct stat app_st = {};
	if (::lstat(app.c_str(), &app_st) == 0) {
		err = app + " exists but has no Contents/MacOS/TinyGPU; remove it and re-run "
		            "'macnv runtime install tinygpu'";
		return 1;
	}

	ScopedTempDir tmp;
	if (!tmp.create("macnv-tinygpu")) {
		err = std::string("cannot create a temporary directory: ") + std::strerror(errno);
		return 1;
	}
	const std::string zip_path = tmp.path() + "/TinyGPU.zip";
	const std::string stage_dir = tmp.path() + "/stage";
	if (::mkdir(stage_dir.c_str(), 0700) != 0) {
		err = std::string("cannot create a staging directory: ") + std::strerror(errno);
		return 1;
	}

	const char *url_env = env_nonempty("MACNV_TINYGPU_ZIP_URL");
	const std::string url =
		url_env ? std::string(url_env)
			: std::string(kTinyGpuReleasesUrl) + kTinyGpuPinnedCommit + "/TinyGPU.zip";
	std::printf("Downloading pinned TinyGPU.zip (%s)...\n", kTinyGpuPinnedCommit);
	std::fflush(stdout);
	std::string out;
	int rc =
		run_cmd_capture({"/usr/bin/curl", "-fsSL", "--connect-timeout", kCurlConnectTimeout,
	                         "--max-time", kCurlMaxTime, "-o", zip_path, "--", url},
	                        out, kDownloadTimeoutSec);
	if (rc != 0) {
		err = with_output(
			"download of " + url + " failed (exit " + std::to_string(rc) + ")", out);
		return 1;
	}

	std::printf("Verifying TinyGPU.zip SHA-256...\n");
	const std::string actual = sha256_file_hex(zip_path);
	if (actual != kTinyGpuZipSha256) {
		err = std::string("TinyGPU.zip SHA-256 mismatch (expected ") + kTinyGpuZipSha256 +
		      ", got " + (actual.empty() ? "unreadable" : actual) +
		      "); refusing to extract";
		return 1;
	}

	rc = run_cmd_capture({"/usr/bin/ditto", "-xk", "--", zip_path, stage_dir}, out);
	if (rc != 0) {
		err = with_output(
			"cannot extract TinyGPU.zip (ditto exit " + std::to_string(rc) + ")", out);
		return 1;
	}
	const std::string staged_app = stage_dir + "/TinyGPU.app";
	if (!tinygpu_binary_present(staged_app)) {
		err = "TinyGPU.zip does not contain TinyGPU.app/Contents/MacOS/TinyGPU";
		return 1;
	}

	std::printf("Verifying Apple code signature and TeamIdentifier=%s...\n", kTinyGpuTeamId);
	if (!codesign_team_matches(staged_app)) {
		err = std::string("downloaded TinyGPU.app failed codesign or TeamIdentifier=") +
		      kTinyGpuTeamId + " verification; refusing to install";
		return 1;
	}

	const std::string app_parent = parent_dir(app);
	std::vector<std::string> copy_cmd;
	if (nearest_existing_dir_writable(app_parent)) {
		copy_cmd = {"/usr/bin/ditto", "--", staged_app, app};
	} else {
		std::printf("Copying TinyGPU.app into %s (sudo required)...\n", app_parent.c_str());
		std::fflush(stdout);
		copy_cmd = {"/usr/bin/sudo", "/usr/bin/ditto", "--", staged_app, app};
	}
	rc = run_cmd_inherit(copy_cmd);
	if (rc != 0 || !tinygpu_binary_present(app)) {
		err = "cannot copy TinyGPU.app to " + app + " (exit " + std::to_string(rc) + ")";
		return 1;
	}

	std::printf("Activating the TinyGPU DriverKit extension...\n");
	std::fflush(stdout);
	rc = run_cmd_inherit({app + kTinyGpuBinSuffix, "install"});
	if (rc == 0) {
		std::printf("TinyGPU DriverKit extension installed and activated\n");
	} else if (rc == 4) {
		std::printf("TinyGPU DriverKit extension needs approval (exit code 4).\n"
		            "  Enable TinyGPU in %s,\n"
		            "  then run 'macnv doctor' to verify.\n",
		            kDriverExtSettingsPath);
	} else {
		std::fprintf(stderr,
		             "macnv runtime install: TinyGPU install exited %d (the app is "
		             "installed; run 'macnv doctor')\n",
		             rc);
	}
	std::printf("Installed TinyGPU.app at %s\n", app.c_str());
	return 0;
}

/* Firmware fetcher shipped with the prefix or the source checkout; "" when none exists. */
std::string find_firmware_fetcher(const InstallPaths &paths)
{
	std::vector<std::string> cands;
	cands.push_back(paths.libexec_dir + "/macnv-fetch-firmware");
	if (paths.mode == LayoutMode::InTree)
		cands.push_back(paths.root + "/scripts/fetch-firmware.sh");
	InstallManifest m;
	if (load_install_manifest(paths.manifest_path, m) == 0 && !m.source_root.empty())
		cands.push_back(strip_trailing_slashes(m.source_root) +
		                "/scripts/fetch-firmware.sh");
	for (const auto &c : cands) {
		if (is_regular_file(c))
			return c;
	}
	return {};
}

/* Copy src to dst byte for byte (dst created exclusively). */
int copy_file_exclusive(const std::string &src, const std::string &dst, std::string &err)
{
	const int in = ::open(src.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
	if (in < 0) {
		err = "cannot open " + src + ": " + std::strerror(errno);
		return -errno;
	}
	const int outfd =
		::open(dst.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0644);
	if (outfd < 0) {
		const int e = errno;
		::close(in);
		err = "cannot create " + dst + ": " + std::strerror(e);
		return -e;
	}
	char buf[65536];
	int rc = 0;
	for (;;) {
		const ssize_t n = ::read(in, buf, sizeof(buf));
		if (n < 0 && errno == EINTR)
			continue;
		if (n < 0) {
			rc = -errno;
			break;
		}
		if (n == 0)
			break;
		ssize_t off = 0;
		while (off < n) {
			const ssize_t w = ::write(outfd, buf + off, static_cast<size_t>(n - off));
			if (w < 0 && errno == EINTR)
				continue;
			if (w < 0) {
				rc = -errno;
				break;
			}
			off += w;
		}
		if (rc != 0)
			break;
	}
	::close(in);
	if (::close(outfd) != 0 && rc == 0)
		rc = -errno;
	if (rc != 0)
		err = "cannot copy " + src + " to " + dst + ": " + std::strerror(-rc);
	return rc;
}

/*
 * Native fetcher (used when no fetch-firmware script ships with this install): for every pin,
 * keep a verified existing file, else copy a matching file from $MACNV_FW_CACHE_DIR or download
 * it from the pinned linux-firmware commit, verify the SHA-256, and rename it into place.
 */
int fetch_firmware_native(const std::string &dest_root, std::string &err)
{
	const char *cache = env_nonempty("MACNV_FW_CACHE_DIR");
	for (const auto &pin : firmware_pins()) {
		const std::string rel = std::string("nvidia/") + pin.chip_dir + "/gsp/" + pin.name;
		const std::string out = dest_root + "/" + rel;
		const int mk = mkdir_p(parent_dir(out), 0755);
		if (mk != 0) {
			err = "cannot create " + parent_dir(out) + ": " + std::strerror(-mk);
			return mk;
		}
		if (is_regular_file(out) && sha256_file_hex(out) == pin.sha256) {
			std::printf("have %s/%s\n", pin.chip_dir, pin.name);
			continue;
		}
		const std::string part = out + ".part";
		(void)::unlink(part.c_str());
		const std::string cached =
			cache ? strip_trailing_slashes(cache) + "/" + rel : std::string();
		if (!cached.empty() && is_regular_file(cached) &&
		    sha256_file_hex(cached) == pin.sha256) {
			std::printf("copying %s/%s from local cache\n", pin.chip_dir, pin.name);
			const int rc = copy_file_exclusive(cached, part, err);
			if (rc != 0)
				return rc;
		} else {
			std::printf("fetching %s/%s\n", pin.chip_dir, pin.name);
			std::fflush(stdout);
			const std::string url = std::string(kFirmwareBaseUrl) + "/" + rel;
			const int rc = run_cmd_inherit({"/usr/bin/curl", "-fL", "--proto", "=https",
			                                "--retry", "3", "--connect-timeout",
			                                kCurlConnectTimeout, "--max-time",
			                                kCurlMaxTime, "-o", part, "--", url});
			if (rc != 0) {
				(void)::unlink(part.c_str());
				err = "download of " + rel + " failed (curl exit " +
				      std::to_string(rc) + ")";
				return -EIO;
			}
		}
		const std::string got = sha256_file_hex(part);
		if (got != pin.sha256) {
			(void)::unlink(part.c_str());
			err = "SHA-256 mismatch for " + std::string(pin.chip_dir) + "/" + pin.name +
			      " (got " + got + ", expected " + pin.sha256 + ")";
			return -EBADMSG;
		}
		if (::rename(part.c_str(), out.c_str()) != 0) {
			const int e = errno;
			(void)::unlink(part.c_str());
			err = "cannot install " + out + ": " + std::strerror(e);
			return -e;
		}
		std::printf("verified %s/%s (%s)\n", pin.chip_dir, pin.name, got.c_str());
	}
	return 0;
}

int install_firmware_all_runtime(const InstallPaths &paths, std::string &err)
{
	const std::string dest = runtime_firmware_root();
	if (dest.empty() || dest[0] != '/') {
		err = "cannot resolve the firmware directory (set HOME or XDG_DATA_HOME, or an "
		      "absolute MACNV_FW_DEST)";
		return 1;
	}
	const std::string fetcher = find_firmware_fetcher(paths);
	if (!fetcher.empty()) {
		std::printf("Fetching pinned NVIDIA GSP %s firmware into %s (%s)\n",
		            kFirmwareVersion, dest.c_str(), fetcher.c_str());
		std::fflush(stdout);
		::setenv("MACNV_FW_DEST", dest.c_str(), 1);
		const int rc = run_cmd_inherit({"/bin/bash", fetcher});
		if (rc != 0) {
			err = fetcher + " failed (exit " + std::to_string(rc) + ")";
			return 1;
		}
	} else {
		std::printf("Fetching pinned NVIDIA GSP %s firmware into %s\n", kFirmwareVersion,
		            dest.c_str());
		if (fetch_firmware_native(dest, err) != 0)
			return 1;
	}
	for (const auto &chip : firmware_chip_dirs()) {
		std::string verr;
		if (verify_firmware_chip(dest, chip, verr) != 0) {
			err = verr;
			return 1;
		}
	}
	std::printf("macnv firmware ready at %s (ga102, ad102, gb202 verified)\n", dest.c_str());
	return 0;
}

/* Remove the pinned firmware files from the runtime firmware root and prune empty directories. */
int remove_firmware_all_runtime(std::string &err)
{
	const std::string root = runtime_firmware_root();
	if (root.empty() || root[0] != '/') {
		err = "cannot resolve the user firmware directory";
		return -EINVAL;
	}
	bool removed = false;
	for (const auto &pin : firmware_pins()) {
		const std::string path = root + "/nvidia/" + pin.chip_dir + "/gsp/" + pin.name;
		if (::unlink(path.c_str()) == 0) {
			removed = true;
		} else if (errno != ENOENT) {
			err = "cannot remove " + path + ": " + std::strerror(errno);
			return -errno;
		}
	}
	for (const auto &chip : firmware_chip_dirs()) {
		(void)::rmdir((root + "/nvidia/" + chip + "/gsp").c_str());
		(void)::rmdir((root + "/nvidia/" + chip).c_str());
	}
	(void)::rmdir((root + "/nvidia").c_str());
	if (!removed) {
		err = "firmware-all is not installed in " + root;
		return -ENOENT;
	}
	return 0;
}

std::string cuda_headers_dest(const InstallPaths &paths)
{
	if (const char *env = env_nonempty("MACNV_CUDA_SYSROOT"))
		return strip_trailing_slashes(env);
	return paths.cuda_sysroot;
}

std::string find_cuda_headers_fetcher(const InstallPaths &paths)
{
	const std::string cand = (paths.mode == LayoutMode::Installed)
	                                 ? paths.bin_dir + "/macnv-fetch-cuda-headers"
	                                 : paths.root + "/scripts/fetch-cuda-headers.sh";
	return is_regular_file(cand) ? cand : std::string();
}

/* "12.8" from `#define CUDA_VERSION 12080` in <sysroot>/include/cuda.h, else "". */
std::string cuda_headers_version(const std::string &sysroot)
{
	std::ifstream ifs(sysroot + "/include/cuda.h");
	std::string line;
	while (std::getline(ifs, line)) {
		const std::string key = "#define CUDA_VERSION ";
		if (line.rfind(key, 0u) != 0u)
			continue;
		const long v = std::strtol(line.c_str() + key.size(), nullptr, 10);
		if (v <= 0)
			return {};
		return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
	}
	return {};
}

std::string kernels_dir(const InstallPaths &paths)
{
	return paths.share_dir + "/kernels";
}

/* Number of expected kernels that verify as CUDA ELF objects in dir. */
size_t count_valid_kernels(const std::string &dir, std::string *first_err)
{
	size_t ok = 0u;
	for (const auto &k : expected_device_kernels()) {
		std::string err;
		if (verify_cubin_file(dir + "/" + k, err) == 0)
			++ok;
		else if (first_err && first_err->empty())
			*first_err = err;
	}
	return ok;
}

/* Kernel source: --source (a checkout or a kernels directory), else the recorded source root. */
std::string resolve_kernel_source(const InstallPaths &paths, const std::string &source_override)
{
	std::vector<std::string> cands;
	if (!source_override.empty()) {
		const std::string s = strip_trailing_slashes(source_override);
		cands.push_back(s + "/share/macnv/kernels");
		cands.push_back(s);
	} else {
		InstallManifest m;
		if (load_install_manifest(paths.manifest_path, m) == 0 && !m.source_root.empty())
			cands.push_back(strip_trailing_slashes(m.source_root) +
			                "/share/macnv/kernels");
	}
	for (const auto &c : cands) {
		if (is_regular_file(c + "/" + expected_device_kernels().front()))
			return c;
	}
	return {};
}

bool same_directory(const std::string &a, const std::string &b)
{
	char ra[PATH_MAX];
	char rb[PATH_MAX];
	if (::realpath(a.c_str(), ra) == nullptr || ::realpath(b.c_str(), rb) == nullptr)
		return false;
	return std::strcmp(ra, rb) == 0;
}

int install_cublas_runtime(const InstallPaths &paths, const std::string &source_override,
                           std::string &err)
{
	const std::string dest = kernels_dir(paths);
	const std::string src = resolve_kernel_source(paths, source_override);
	if (!source_override.empty() && src.empty()) {
		err = "no prebuilt kernels (" + expected_device_kernels().front() + ") under " +
		      source_override;
		return 1;
	}
	if (!src.empty() && !same_directory(src, dest)) {
		std::string verr;
		if (count_valid_kernels(src, &verr) != expected_device_kernels().size()) {
			err = "source kernels in " + src + " are incomplete or invalid: " + verr;
			return 1;
		}
		const int mk = mkdir_p(dest, 0755);
		if (mk != 0) {
			err = "cannot create " + dest + ": " + std::strerror(-mk);
			return 1;
		}
		for (const auto &k : expected_device_kernels()) {
			const std::string tmp =
				dest + "/." + k + ".tmp." + std::to_string(::getpid());
			(void)::unlink(tmp.c_str());
			if (copy_file_exclusive(src + "/" + k, tmp, err) != 0) {
				(void)::unlink(tmp.c_str());
				return 1;
			}
			if (::rename(tmp.c_str(), (dest + "/" + k).c_str()) != 0) {
				err = "cannot install " + dest + "/" + k + ": " +
				      std::strerror(errno);
				(void)::unlink(tmp.c_str());
				return 1;
			}
			std::printf("staged %s\n", k.c_str());
		}
	}
	std::string verr;
	const size_t ok = count_valid_kernels(dest, &verr);
	if (ok != expected_device_kernels().size()) {
		err = "device kernels in " + dest + " are incomplete (" + verr + ")";
		err += "; restage them with 'macnv runtime install cublas --source <checkout>'";
		return 1;
	}
	std::printf("cuBLAS/cudart device kernels verified in %s (%zu kernels)\n", dest.c_str(),
	            ok);
	return 0;
}

int install_cuda_headers_runtime(const InstallPaths &paths, bool force, std::string &err)
{
	const std::string fetcher = find_cuda_headers_fetcher(paths);
	if (fetcher.empty()) {
		err = "CUDA header fetcher not found (expected " +
		      ((paths.mode == LayoutMode::Installed)
		               ? paths.bin_dir + "/macnv-fetch-cuda-headers"
		               : paths.root + "/scripts/fetch-cuda-headers.sh") +
		      ")";
		return 1;
	}
	std::vector<std::string> argv = {"/bin/bash", fetcher, "--dest", cuda_headers_dest(paths)};
	if (force)
		argv.push_back("--force");
	const int rc = run_cmd_inherit(argv);
	if (rc != 0) {
		err = fetcher + " failed (exit " + std::to_string(rc) + ")";
		return 1;
	}
	return 0;
}

int stage_nvk_file(const std::string &from, const std::string &to, std::string &err)
{
	const int rc = mkdir_p(parent_dir(to));
	if (rc != 0) {
		err = "cannot create " + parent_dir(to) + ": " + std::strerror(-rc);
		return rc;
	}
	// Publish by rename so a mapped copy of the old driver remains usable.
	std::string tmp = to + ".XXXXXX";
	const int fd = ::mkstemp(tmp.data());
	if (fd < 0) {
		err = "cannot stage " + to + ": " + std::strerror(errno);
		return -errno;
	}
	::close(fd);
	const int copied = ::copyfile(from.c_str(), tmp.c_str(), nullptr,
	                              COPYFILE_DATA | COPYFILE_STAT | COPYFILE_NOFOLLOW);
	if (copied == 0 && ::rename(tmp.c_str(), to.c_str()) == 0)
		return 0;
	const int e = errno;
	::unlink(tmp.c_str());
	err = "cannot stage " + to + ": " + std::strerror(e);
	return -e;
}

int build_nvk(const InstallPaths &paths, const std::vector<std::string> &options, std::string &err)
{
	const bool installed = paths.mode == LayoutMode::Installed;
	const std::string tools = installed ? paths.libexec_dir + "/nvk" : paths.root;
	const std::string build =
		installed ? user_home_dir() + "/.cache/macnv/nvk" : paths.root + "/build/nvk";
	std::vector<std::string> argv = {tools + "/scripts/build-nvk.sh"};
	if (installed)
		argv.insert(argv.end(), {"--sdk-prefix", paths.root, "--build-dir", build});
	argv.insert(argv.end(), options.begin(), options.end());
	if (run_cmd_inherit(argv) != 0) {
		err = "NVK build failed: " + argv.front();
		return -EIO;
	}
	const auto src = build + "/install/";
	if (!is_regular_file(src + kVulkanLibrary) || vulkan_icd_target(src + kVulkanIcd).empty()) {
		err = "missing or invalid NVK build outputs in " + src;
		return -EINVAL;
	}
	if (installed) {
		for (const char *file : {kVulkanLibrary, kVulkanIcd}) {
			const int rc = stage_nvk_file(src + file, paths.root + "/" + file, err);
			if (rc != 0)
				return rc;
		}
		for (const char *file : {kVulkanDrircMesa, kVulkanDrircNvk}) {
			if (!is_regular_file(src + file))
				continue;
			const int rc = stage_nvk_file(src + file, paths.root + "/" + file, err);
			if (rc != 0)
				return rc;
		}
	}
	return 0;
}

int update_nvk(const InstallPaths &paths, bool install, const std::vector<std::string> &options,
               std::string &err)
{
	InstallManifest manifest;
	if (is_regular_file(paths.manifest_path)) {
		const int rc = load_install_manifest(paths.manifest_path, manifest, &err);
		if (rc != 0)
			return rc;
	} else
		manifest.version = read_macnv_version(paths);
	auto &records = manifest.runtimes;
	records.erase(std::remove_if(records.begin(), records.end(),
	                             [](const RuntimeRecord &r) { return r.name == "nvk"; }),
	              records.end());
	const auto env = make_default_sdk_registration_env();
	if (install) {
		const int rc = build_nvk(paths, options, err);
		if (rc != 0)
			return rc;
		const std::string rel =
			paths.mode == LayoutMode::Installed ? "" : "build/nvk/install/";
		std::vector<std::string> files = {rel + kVulkanLibrary, rel + kVulkanIcd};
		for (const char *file : {kVulkanDrircMesa, kVulkanDrircNvk}) {
			if (is_regular_file(vulkan_root(paths) + "/" + file))
				files.push_back(rel + file);
		}
		records.push_back({"nvk", kNvkVersion, std::move(files)});
	} else {
		for (const char *file :
		     {kVulkanIcd, kVulkanLibrary, kVulkanDrircNvk, kVulkanDrircMesa}) {
			const auto path = vulkan_root(paths) + "/" + file;
			if (::unlink(path.c_str()) != 0 && errno != ENOENT) {
				const int e = errno;
				err = "cannot remove " + path + ": " + std::strerror(e);
				return -e;
			}
		}
		const int rc = remove_user_vulkan_icd(paths, env, err);
		if (rc < 0)
			return rc;
	}
	const int saved = save_install_manifest(paths.manifest_path, manifest, &err);
	if (saved != 0)
		return saved;
	return refresh_vulkan_registration(paths, env, err);
}

const char *runtime_description(const std::string &name)
{
	for (const auto &e : known_optional_runtimes()) {
		if (name == e.name)
			return e.description;
	}
	return "";
}

struct RuntimeStatus {
	std::string name;
	bool installed = false;
	std::string version;
	std::string location;
};

std::vector<RuntimeStatus> collect_runtime_status(const InstallPaths &paths)
{
	std::vector<RuntimeStatus> out;
	{
		RuntimeStatus s;
		s.name = "tinygpu";
		s.location = tinygpu_app_path();
		s.installed = tinygpu_binary_present(s.location);
		out.push_back(std::move(s));
	}
	{
		RuntimeStatus s;
		s.name = "firmware-all";
		s.location = runtime_firmware_root();
		s.installed = !s.location.empty() && firmware_files_present(s.location);
		if (s.installed)
			s.version = kFirmwareVersion;
		out.push_back(std::move(s));
	}
	{
		RuntimeStatus s;
		s.name = "cuda-headers";
		s.location = cuda_headers_dest(paths);
		s.installed = is_regular_file(s.location + "/include/cuda_runtime.h");
		if (s.installed)
			s.version = cuda_headers_version(s.location);
		out.push_back(std::move(s));
	}
	{
		RuntimeStatus s;
		s.name = "cublas";
		s.location = kernels_dir(paths);
		s.installed = count_valid_kernels(s.location, nullptr) ==
		              expected_device_kernels().size();
		out.push_back(std::move(s));
	}
	RuntimeStatus nvk;
	nvk.name = "nvk";
	const auto root = vulkan_root(paths) + "/";
	nvk.location = root + kVulkanLibrary;
	nvk.installed = is_regular_file(nvk.location) && is_regular_file(root + kVulkanIcd);
	if (nvk.installed)
		nvk.version = kNvkVersion;
	out.push_back(std::move(nvk));
	return out;
}

void print_runtime_usage(FILE *out)
{
	std::fprintf(
		out,
		"Usage: macnv runtime <command> [options]\n"
		"\n"
		"Commands:\n"
		"  list [--json]                  Show optional runtime components\n"
		"  install <name...> [--force] [--source PATH]\n"
		"  install nvk [--source MESA_CHECKOUT] [--debug] [--reconfigure] [--universal]\n"
		"                                 Install or verify component(s)\n"
		"  remove <name...>               Remove installed component(s)\n"
		"\n"
		"Components:\n");
	for (const auto &e : known_optional_runtimes())
		std::fprintf(out, "  %-14s %s\n", e.name, e.description);
	std::fprintf(
		out,
		"\n"
		"  --force        Re-stage cuda-headers even when already present\n"
		"  --source PATH  macnv checkout (or kernels directory) for cublas\n"
		"  --universal    Build nvk as universal arm64 + x86_64 libraries so Rosetta 2,\n"
		"                 CrossOver, and Wine x86_64 processes can load it (nvk only)\n");
}

int check_removable_runtime(const std::string &name, std::string &err)
{
	if (name == "tinygpu") {
		err = "tinygpu is a system DriverKit extension and is not removed automatically.\n"
		      "To uninstall it manually:\n"
		      "  1. Turn off TinyGPU in System Settings > General > Login Items & "
		      "Extensions > Driver Extensions.\n"
		      "  2. Quit TinyGPU and move " +
		      (tinygpu_app_path().empty() ? std::string("/Applications/TinyGPU.app")
		                                  : tinygpu_app_path()) +
		      " to the Trash.";
		return -EPERM;
	}
	if (name == "cublas") {
		err = "the cuBLAS/cudart device kernels are part of the core SDK and cannot be "
		      "removed; restage them with 'macnv runtime install cublas'";
		return -EPERM;
	}
	if (!is_known_runtime(name)) {
		err = "unknown runtime component '" + name + "'";
		return -EINVAL;
	}
	return 0;
}

int remove_cuda_headers_runtime(const InstallPaths &paths, std::string &err)
{
	const std::string dir = cuda_headers_dest(paths);
	struct stat st = {};
	if (dir.empty() || ::lstat(dir.c_str(), &st) != 0) {
		err = "cuda-headers is not installed in " + dir;
		return -ENOENT;
	}
	const int rc = remove_path_tree_nofollow(dir);
	if (rc != 0) {
		err = "cannot remove " + dir + ": " + std::strerror(-rc);
		return rc;
	}
	return 0;
}

} /* namespace */

const std::vector<RuntimeCatalogEntry> &known_optional_runtimes()
{
	static const std::vector<RuntimeCatalogEntry> kCatalog = {
		{"tinygpu", "Stock Apple-signed TinyGPU.app (pinned SHA-256, codesign, Team ID)"},
		{"firmware-all", "Pinned NVIDIA GSP 570.144 firmware (Ampere, Ada, Blackwell)"},
		{"cuda-headers", "NVIDIA CUDA Toolkit headers in share/macnv/cuda-sysroot"},
		{"cublas", "Prebuilt cuBLAS/cudart device kernels in share/macnv/kernels"},
		{"nvk", "Mesa 26.2.4 NVK Vulkan ICD (libvulkan_nouveau.dylib)"},
	};
	return kCatalog;
}

bool is_known_runtime(const std::string &name)
{
	for (const auto &e : known_optional_runtimes()) {
		if (name == e.name)
			return true;
	}
	return false;
}

std::string tinygpu_app_path()
{
	const char *env = std::getenv("MACNV_TINYGPU_APP");
	if (!env || env[0] == '\0')
		return "/Applications/TinyGPU.app";
	std::string app = env;
	if (app[0] != '/')
		return {};
	app = strip_trailing_slashes(app);
	const std::string suffix = kTinyGpuBinSuffix;
	if (app == "/" || app == suffix)
		return {};
	if (app.size() > suffix.size() &&
	    app.compare(app.size() - suffix.size(), suffix.size(), suffix) == 0)
		app.resize(app.size() - suffix.size());
	return app;
}

const std::vector<FirmwarePin> &firmware_pins()
{
	static const std::vector<FirmwarePin> kPins = {
		{"gb202", "fmc-570.144.bin",
	         "cb59a35c1d4bd1274d7267fd10243c29f843ff41c851b9cbd59f5af2ddd7fece"},
		{"gb202", "bootloader-570.144.bin",
	         "d40b48e431d1707dc77af3605db358ed7a32ebfc2830eb74de2eddb4d3025071"},
		{"ga102", "gsp-570.144.bin",
	         "a8c3ebeed280323aedb51c061f321e73379cce7a9ae643a33dd03915df027f7f"},
		{"ga102", "booter_load-570.144.bin",
	         "4497e3eff7e95c774b8a569d17b27c08c9650158d10b229d2be81cdcad9a085b"},
		{"ga102", "booter_unload-570.144.bin",
	         "8e63db5b78d7d3e349f20a2d11099c3d7109081393cb09ffc0a28133324ae009"},
		{"ga102", "bootloader-570.144.bin",
	         "82428f532240727e95bb3083fbaaba9b2cc7b937314323f2d546ce7245f27fad"},
		{"ad102", "booter_load-570.144.bin",
	         "8b293e19b637c5e22c87a2428d1c71bb13e0904e8a88ac6b3c6c1f2679c6e37a"},
		{"ad102", "booter_unload-570.144.bin",
	         "975b85a14ded8e430d30f000c3c1afdd55c15dee04f35ff9dfd876acd7e67186"},
		{"ad102", "bootloader-570.144.bin",
	         "65ab2e6b6e0fca95365c4deac79a34582abcfeb15b6ae234138f22e7183118a8"},
		{"ad102", "scrubber-570.144.bin",
	         "c397358e5c4258dab070966589c7b172eb00771fd15d0bb74b8e22f327c1909b"},
	};
	return kPins;
}

std::vector<std::string> firmware_chip_dirs()
{
	return {"ga102", "ad102", "gb202"};
}

int verify_firmware_chip(const std::string &fw_root, const std::string &chip_dir, std::string &err)
{
	err.clear();
	bool known = false;
	for (const auto &c : firmware_chip_dirs())
		known = known || c == chip_dir;
	if (fw_root.empty() || !known) {
		err = "invalid firmware root or chip directory '" + chip_dir + "'";
		return -EINVAL;
	}
	const std::string root = strip_trailing_slashes(fw_root);
	for (const auto &pin : firmware_pins()) {
		const bool shared_gsp = std::strcmp(pin.chip_dir, "ga102") == 0 &&
		                        std::strcmp(pin.name, "gsp-570.144.bin") == 0;
		if (chip_dir != pin.chip_dir && !shared_gsp)
			continue;
		const std::string path = root + "/nvidia/" + pin.chip_dir + "/gsp/" + pin.name;
		struct stat st = {};
		if (::lstat(path.c_str(), &st) != 0) {
			const int e = errno;
			err = "missing firmware " + path + ": " + std::strerror(e);
			return -e;
		}
		if (!S_ISREG(st.st_mode)) {
			err = "firmware " + path + " is not a regular file";
			return -EINVAL;
		}
		const std::string got = sha256_file_hex(path);
		if (got != pin.sha256) {
			err = "SHA-256 mismatch for " + path + ": got " +
			      (got.empty() ? std::string("unreadable") : got) + ", expected " +
			      pin.sha256;
			return -EBADMSG;
		}
	}
	return 0;
}

std::string runtime_firmware_root()
{
	if (const char *dest = env_nonempty("MACNV_FW_DEST"))
		return strip_trailing_slashes(dest);
	if (const char *dir = env_nonempty("MACNV_FW_DIR"))
		return strip_trailing_slashes(dir);
	return user_firmware_root();
}

std::string user_firmware_root()
{
	if (const char *xdg = env_nonempty("XDG_DATA_HOME"); xdg && xdg[0] == '/')
		return strip_trailing_slashes(xdg) + "/macnv/firmware";
	if (const char *home = env_nonempty("HOME"); home && home[0] == '/')
		return strip_trailing_slashes(home) + "/.local/share/macnv/firmware";
	return {};
}

bool firmware_files_present(const std::string &fw_root)
{
	const std::string root = strip_trailing_slashes(fw_root);
	for (const auto &pin : firmware_pins()) {
		struct stat st = {};
		const std::string path = root + "/nvidia/" + pin.chip_dir + "/gsp/" + pin.name;
		if (::lstat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0)
			return false;
	}
	return true;
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
std::string sha256_file_hex(const std::string &path)
{
	const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
	if (fd < 0)
		return {};
	struct stat st = {};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
		::close(fd);
		return {};
	}
	CC_SHA256_CTX ctx;
	CC_SHA256_Init(&ctx);
	std::vector<unsigned char> buf(1u << 16);
	for (;;) {
		const ssize_t n = ::read(fd, buf.data(), buf.size());
		if (n < 0 && errno == EINTR)
			continue;
		if (n < 0) {
			::close(fd);
			return {};
		}
		if (n == 0)
			break;
		CC_SHA256_Update(&ctx, buf.data(), static_cast<CC_LONG>(n));
	}
	::close(fd);
	unsigned char digest[CC_SHA256_DIGEST_LENGTH];
	CC_SHA256_Final(digest, &ctx);
	static const char kHex[] = "0123456789abcdef";
	std::string hex;
	hex.reserve(sizeof(digest) * 2u);
	for (unsigned char b : digest) {
		hex.push_back(kHex[b >> 4]);
		hex.push_back(kHex[b & 0xfu]);
	}
	return hex;
}
#pragma clang diagnostic pop

const std::vector<std::string> &expected_device_kernels()
{
	static const std::vector<std::string> kKernels = {
		"copy2d.sm_86.cubin",
		"gemm.sm_86.cubin",
		"copy2d.sm_120.cubin",
		"gemm.sm_120.cubin",
	};
	return kKernels;
}

int verify_cubin_file(const std::string &path, std::string &err)
{
	const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
	if (fd < 0) {
		const int e = errno;
		err = "cannot open " + path + ": " + std::strerror(e);
		return -e;
	}
	unsigned char hdr[20] = {};
	ssize_t n;
	do {
		n = ::read(fd, hdr, sizeof(hdr));
	} while (n < 0 && errno == EINTR);
	::close(fd);
	if (n != static_cast<ssize_t>(sizeof(hdr)) || hdr[0] != 0x7fu || hdr[1] != 'E' ||
	    hdr[2] != 'L' || hdr[3] != 'F') {
		err = path + " is not an ELF object";
		return -ENOEXEC;
	}
	const uint16_t machine = static_cast<uint16_t>(hdr[18] | (hdr[19] << 8));
	if (machine != kElfMachineCuda) {
		err = path + " is not a CUDA cubin (e_machine " + std::to_string(machine) + ")";
		return -ENOEXEC;
	}
	return 0;
}

int run_cmd_inherit(const std::vector<std::string> &argv)
{
	if (argv.empty())
		return -EINVAL;
	std::vector<char *> cargv;
	cargv.reserve(argv.size() + 1u);
	for (const auto &s : argv)
		cargv.push_back(const_cast<char *>(s.c_str()));
	cargv.push_back(nullptr);
	std::fflush(stdout);
	std::fflush(stderr);
	const pid_t pid = ::fork();
	if (pid < 0)
		return -errno;
	if (pid == 0) {
		::execvp(cargv[0], cargv.data());
		_exit(127);
	}
	int status = 0;
	while (::waitpid(pid, &status, 0) < 0) {
		if (errno != EINTR)
			return -errno;
	}
	if (WIFEXITED(status))
		return WEXITSTATUS(status);
	return 128;
}

namespace
{

constexpr int kMaxRemoveDepth = 64;

/*
 * Remove the entry `name` of the directory open as parent_fd without following symlinks:
 * directories are opened with O_NOFOLLOW|O_DIRECTORY and emptied through their own descriptor.
 */
int remove_entry_at(int parent_fd, const char *name, int depth)
{
	if (depth > kMaxRemoveDepth)
		return -ELOOP;
	struct stat st = {};
	if (::fstatat(parent_fd, name, &st, AT_SYMLINK_NOFOLLOW) != 0)
		return errno == ENOENT ? 0 : -errno;
	if (S_ISDIR(st.st_mode)) {
		constexpr int kDirFlags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
		int fd = ::openat(parent_fd, name, kDirFlags);
		if (fd < 0 && errno == EACCES &&
		    ::fchmodat(parent_fd, name, (st.st_mode & 07777u) | S_IRWXU,
		               AT_SYMLINK_NOFOLLOW) == 0)
			fd = ::openat(parent_fd, name, kDirFlags);
		if (fd >= 0) {
			struct stat dst = {};
			if (::fstat(fd, &dst) == 0 && (dst.st_mode & S_IRWXU) != S_IRWXU)
				(void)::fchmod(fd, (dst.st_mode & 07777u) | S_IRWXU);
			DIR *dp = ::fdopendir(fd);
			if (!dp) {
				const int e = errno;
				::close(fd);
				return -e;
			}
			/* Snapshot the names first: unlinking while iterating can skip entries. */
			std::vector<std::string> names;
			while (const struct dirent *ent = ::readdir(dp)) {
				if (std::strcmp(ent->d_name, ".") != 0 &&
				    std::strcmp(ent->d_name, "..") != 0)
					names.emplace_back(ent->d_name);
			}
			int rc = 0;
			for (const auto &n : names) {
				rc = remove_entry_at(::dirfd(dp), n.c_str(), depth + 1);
				if (rc != 0)
					break;
			}
			::closedir(dp);
			if (rc != 0)
				return rc;
			if (::unlinkat(parent_fd, name, AT_REMOVEDIR) != 0 && errno != ENOENT)
				return -errno;
			return 0;
		}
		if (errno == ENOENT)
			return 0;
		/* Swapped for a symlink or file since fstatat: remove the entry itself. */
		if (errno != ELOOP && errno != ENOTDIR)
			return -errno;
	}
	if (::unlinkat(parent_fd, name, 0) != 0 && errno != ENOENT)
		return -errno;
	return 0;
}

} /* namespace */

int remove_path_tree_nofollow(const std::string &path)
{
	const std::string p = strip_trailing_slashes(path);
	const std::string name = basename_of(p);
	if (p.empty() || p == "/" || name == "." || name == "..")
		return -EINVAL;
	const int parent_fd = ::open(parent_dir(p).c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
	if (parent_fd < 0)
		return errno == ENOENT ? 0 : -errno;
	const int rc = remove_entry_at(parent_fd, name.c_str(), 0);
	::close(parent_fd);
	return rc;
}

std::string format_runtime_list_json(const InstallPaths &paths)
{
	JsonValue root = JsonValue::make_object();
	root["prefix"] = paths.root;
	root["mode"] = (paths.mode == LayoutMode::Installed) ? "installed" : "in-tree";
	JsonValue arr = JsonValue::make_array();
	for (const auto &s : collect_runtime_status(paths)) {
		JsonValue obj = JsonValue::make_object();
		obj["name"] = s.name;
		obj["installed"] = s.installed;
		obj["version"] = s.version;
		obj["location"] = s.location;
		obj["description"] = runtime_description(s.name);
		arr.push_back(std::move(obj));
	}
	root["runtimes"] = std::move(arr);
	return json_dumps_python(root) + "\n";
}

std::string format_runtime_list_text(const InstallPaths &paths)
{
	std::ostringstream oss;
	oss << "Prefix: " << paths.root << " ("
	    << ((paths.mode == LayoutMode::Installed) ? "installed" : "in-tree") << ")\n\n";
	for (const auto &s : collect_runtime_status(paths)) {
		std::string state = s.installed ? "installed" : "not installed";
		if (s.installed && !s.version.empty())
			state += " (" + s.version + ")";
		char row[256];
		std::snprintf(row, sizeof(row), "  %-14s %-22s %s\n", s.name.c_str(), state.c_str(),
		              runtime_description(s.name));
		oss << row;
		if (!s.location.empty())
			oss << "                 " << s.location << "\n";
	}
	return oss.str();
}

int cmd_runtime(const InstallPaths &paths, const std::vector<std::string> &args)
{
	if (args.empty()) {
		print_runtime_usage(stderr);
		return 2;
	}
	const std::string &sub = args[0];
	if (sub == "-h" || sub == "--help" || sub == "help") {
		print_runtime_usage(stdout);
		return 0;
	}

	if (sub == "list") {
		bool json_out = false;
		for (size_t i = 1u; i < args.size(); ++i) {
			if (args[i] == "--json") {
				json_out = true;
			} else if (args[i] == "-h" || args[i] == "--help") {
				std::printf("Usage: macnv runtime list [--json]\n");
				return 0;
			} else {
				std::fprintf(stderr, "macnv runtime list: unknown option '%s'\n",
				             args[i].c_str());
				return 2;
			}
		}
		const std::string out = json_out ? format_runtime_list_json(paths)
		                                 : format_runtime_list_text(paths);
		std::fwrite(out.data(), 1u, out.size(), stdout);
		return 0;
	}

	// Reject the whole request before a mixed command can change any components.
	auto refuses_homebrew_nvk = [&](const std::vector<std::string> &names) {
		if (std::find(names.begin(), names.end(), "nvk") == names.end() ||
		    !is_homebrew_install(paths))
			return false;
		std::fprintf(stderr, "macnv runtime %s: Homebrew manages NVK; run '%s' instead.\n",
		             sub.c_str(),
		             sub == "install" ? "brew reinstall macnv" : "brew uninstall macnv");
		return true;
	};

	if (sub == "install") {
		std::vector<std::string> names;
		std::string source;
		std::vector<std::string> nvk_options;
		bool force = false;
		bool universal = false;
		auto usage_error = [](const std::string &msg) {
			std::fprintf(stderr, "macnv runtime install: %s\n", msg.c_str());
			return 2;
		};
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				print_runtime_usage(stdout);
				return 0;
			} else if (a == "--force") {
				force = true;
			} else if (a == "--debug" || a == "--reconfigure" || a == "--universal") {
				nvk_options.push_back(a);
				if (a == "--universal")
					universal = true;
			} else if (a == "--source") {
				if (i + 1u >= args.size() || args[i + 1u].empty() ||
				    args[i + 1u][0] == '-')
					return usage_error("--source needs a path");
				source = args[++i];
			} else if (!a.empty() && a[0] == '-') {
				return usage_error("unknown option '" + a + "'");
			} else if (!is_known_runtime(a)) {
				return usage_error("unknown component '" + a + "'");
			} else {
				names.push_back(a);
			}
		}
		if (names.empty())
			return usage_error("name a component (see 'macnv runtime list')");
		if (!nvk_options.empty() &&
		    std::find(names.begin(), names.end(), "nvk") == names.end())
			return usage_error(
				universal ? "--universal, --debug and --reconfigure require nvk"
					  : "--debug and --reconfigure require nvk");
		if (refuses_homebrew_nvk(names))
			return 1;
		if (!source.empty())
			nvk_options.insert(nvk_options.end(), {"--source", source});
		for (const auto &name : names) {
			std::string err;
			int rc = 0;
			if (name == "tinygpu")
				rc = install_tinygpu_runtime(err);
			else if (name == "firmware-all")
				rc = install_firmware_all_runtime(paths, err);
			else if (name == "cuda-headers")
				rc = install_cuda_headers_runtime(paths, force, err);
			else if (name == "nvk")
				rc = update_nvk(paths, true, nvk_options, err);
			else
				rc = install_cublas_runtime(paths, source, err);
			if (rc != 0) {
				std::fprintf(stderr, "macnv runtime install: %s: %s\n",
				             name.c_str(), err.c_str());
				return 1;
			}
		}
		return 0;
	}

	if (sub == "remove") {
		std::vector<std::string> names;
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				std::printf("Usage: macnv runtime remove <name...>\n");
				return 0;
			}
			if (!a.empty() && a[0] == '-') {
				std::fprintf(stderr, "macnv runtime remove: unknown option '%s'\n",
				             a.c_str());
				return 2;
			}
			names.push_back(a);
		}
		if (names.empty()) {
			std::fprintf(stderr, "macnv runtime remove: name at least one component\n");
			return 2;
		}
		/* Validate every name first so a mixed invocation removes nothing on error. */
		for (const auto &name : names) {
			std::string err;
			const int rc = check_removable_runtime(name, err);
			if (rc != 0) {
				std::fprintf(stderr, "macnv runtime remove: %s\n", err.c_str());
				return rc == -EINVAL ? 2 : 1;
			}
		}
		if (refuses_homebrew_nvk(names))
			return 1;
		for (const auto &name : names) {
			std::string err;
			const int rc = name == "nvk" ? update_nvk(paths, false, {}, err)
			               : (name == "firmware-all")
			                       ? remove_firmware_all_runtime(err)
			                       : remove_cuda_headers_runtime(paths, err);
			if (rc != 0) {
				std::fprintf(stderr, "macnv runtime remove: %s\n", err.c_str());
				return 1;
			}
			std::printf("Removed runtime component '%s'\n", name.c_str());
		}
		return 0;
	}

	std::fprintf(stderr,
	             "macnv runtime: unknown subcommand '%s' (see 'macnv runtime --help')\n",
	             sub.c_str());
	return 2;
}

} /* namespace macnv::cli */
