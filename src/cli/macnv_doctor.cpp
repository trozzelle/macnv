/*
 * macnv CLI: src/cli/macnv_doctor.cpp
 */

#include "cli/macnv_doctor.h"
#include "cli/json.h"
#include "cli/macnv_daemon_check.h"
#include "cli/macnv_runtime.h"
#include "cli/macnv_service.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace macnv::cli
{
namespace
{

#ifdef __APPLE__
constexpr const char *kDylibExt = ".dylib";
#else
constexpr const char *kDylibExt = ".so";
#endif
constexpr const char *kVerifiedNvidiaDevice = "2204"; /* GA102 GeForce RTX 3090 */

void print_doctor_usage()
{
	std::printf(
		"Usage: macnv doctor [--json] [--socket PATH]\n"
		"\n"
		"Checks the host (Apple Silicon, macOS 15+, SIP), TinyGPU.app (%s),\n"
		"the NVIDIA GPU on PCIe/Thunderbolt, the SHA-256-pinned GSP firmware,\n"
		"the CUDA header sysroot, the SDK prefix, macnvd, sdk.json and Vulkan discovery.\n"
		"Exits 1 when a check fails.\n",
		kTinyGpuTeamId);
}

const char *status_tag(CheckStatus st)
{
	switch (st) {
	case CheckStatus::Pass:
		return "PASS";
	case CheckStatus::Warn:
		return "WARN";
	case CheckStatus::Fail:
		return "FAIL";
	}
	return "FAIL";
}

const char *status_json(CheckStatus st)
{
	switch (st) {
	case CheckStatus::Pass:
		return "pass";
	case CheckStatus::Warn:
		return "warn";
	case CheckStatus::Fail:
		return "fail";
	}
	return "fail";
}

bool default_file_exists(const std::string &p)
{
	struct stat st = {};
	return !p.empty() && ::stat(p.c_str(), &st) == 0;
}

bool default_is_arm64()
{
#if defined(__APPLE__) && defined(__aarch64__)
	return true;
#else
	return false;
#endif
}

std::string first_line(const std::string &s)
{
	std::string out;
	for (char c : s) {
		if (c == '\r' || c == '\n') {
			if (!out.empty())
				break;
			continue;
		}
		out.push_back(c);
	}
	return out;
}

/* Lowercase 4-digit device id of the last `pci<vendor>,<1..4 hex>` token on line, or "". */
std::string last_device_token(const std::string &line, const std::string &vendor_hex)
{
	const std::string tok = "\"pci" + vendor_hex + ",";
	std::string found;
	size_t pos = 0u;
	while ((pos = line.find(tok, pos)) != std::string::npos) {
		pos += tok.size();
		size_t n = 0u;
		while (pos + n < line.size() &&
		       std::isxdigit(static_cast<unsigned char>(line[pos + n])))
			++n;
		if (n >= 1u && n <= 4u) {
			found = std::string(4u - n, '0') + line.substr(pos, n);
			for (auto &ch : found)
				ch = static_cast<char>(
					std::tolower(static_cast<unsigned char>(ch)));
		}
	}
	return found;
}

/* True unless the line carries a pciclass token that is not a display controller (03xxxx). */
bool compatible_is_display_class(const std::string &line)
{
	static const std::string kClass = "pciclass,";
	const size_t at = line.find(kClass);
	if (at == std::string::npos)
		return true;
	const size_t v = at + kClass.size();
	return v + 1u < line.size() && line[v] == '0' && line[v + 1u] == '3';
}

std::string join(const std::vector<std::string> &items, const std::string &prefix)
{
	std::string out;
	for (size_t i = 0u; i < items.size(); ++i) {
		if (i > 0u)
			out += ", ";
		out += prefix + items[i];
	}
	return out;
}

std::string family_label(const std::string &chip)
{
	if (chip == "ga102")
		return "Ampere";
	if (chip == "ad102")
		return "Ada Lovelace";
	if (chip == "gb202")
		return "Blackwell";
	return "unknown family";
}

std::string mib(uint64_t bytes)
{
	return std::to_string(bytes / (1024ull * 1024ull));
}

DoctorCheck check_host(const DoctorProbes &probes)
{
	DoctorCheck c;
	c.name = "host";
	const bool arm64 = probes.is_arm64 ? probes.is_arm64() : default_is_arm64();
	std::string ver_out;
	const int ver_rc =
		probes.run_cmd ? probes.run_cmd({"/usr/bin/sw_vers", "-productVersion"}, ver_out)
			       : -1;
	const std::string ver = ver_rc == 0 ? first_line(ver_out) : std::string();
	std::string sip_out;
	const int sip_rc =
		probes.run_cmd ? probes.run_cmd({"/usr/bin/csrutil", "status"}, sip_out) : -1;
	const bool sip_on = sip_rc == 0 && sip_out.find("enabled") != std::string::npos &&
	                    sip_out.find("disabled") == std::string::npos;
	const std::string os = ver.empty() ? std::string("macOS version unknown") : "macOS " + ver;

	if (!arm64) {
		c.status = CheckStatus::Fail;
		c.detail = "Unsupported host architecture (Apple Silicon arm64 required)";
		c.fix = "Run macnv on an Apple Silicon Mac";
	} else if (!ver.empty() && !macos_version_supported(ver)) {
		c.status = CheckStatus::Fail;
		c.detail = "Apple Silicon arm64, " + os + " (macOS 15.0 or newer required)";
		c.fix = "Update macOS to 15.0 or newer";
	} else if (sip_on && !ver.empty()) {
		c.status = CheckStatus::Pass;
		c.detail = "Apple Silicon arm64, " + os + ", SIP enabled";
	} else {
		c.status = CheckStatus::Warn;
		c.detail =
			"Apple Silicon arm64, " + os + ", " +
			(sip_out.empty() ? std::string("SIP status unknown") : first_line(sip_out));
		c.fix = "macnv runs with SIP enabled; no SIP changes are required";
	}
	return c;
}

bool dext_activated(const DoctorProbes &probes)
{
	std::string out;
	if (!probes.run_cmd || probes.run_cmd({"/usr/bin/systemextensionsctl", "list"}, out) != 0)
		return false;
	std::istringstream iss(out);
	std::string line;
	while (std::getline(iss, line)) {
		if (line.find(kTinyGpuDextId) != std::string::npos &&
		    line.find("activated enabled") != std::string::npos)
			return true;
	}
	return false;
}

bool tinygpu_signature_ok(const DoctorProbes &probes, const std::string &app_dir)
{
	if (!probes.run_cmd)
		return false;
	std::string verify_out;
	if (probes.run_cmd({"/usr/bin/codesign", "--verify", "--deep", "--strict", "--", app_dir},
	                   verify_out) != 0)
		return false;
	std::string sig_out;
	if (probes.run_cmd({"/usr/bin/codesign", "-dv", "--verbose=2", "--", app_dir}, sig_out) !=
	    0)
		return false;
	const std::string want = std::string("TeamIdentifier=") + kTinyGpuTeamId;
	std::istringstream iss(sig_out);
	std::string line;
	while (std::getline(iss, line)) {
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		if (line == want)
			return true;
	}
	return false;
}

DoctorCheck check_tinygpu(const DoctorProbes &probes)
{
	DoctorCheck c;
	c.name = "tinygpu_app";
	const std::string app_dir = tinygpu_app_path();
	const std::string app_bin = app_dir + kTinyGpuBinSuffix;
	if (app_dir.empty()) {
		const char *env = std::getenv("MACNV_TINYGPU_APP");
		c.status = CheckStatus::Fail;
		c.detail = std::string("MACNV_TINYGPU_APP=") + (env ? env : "") +
		           " does not name a TinyGPU.app bundle";
		c.fix = "Point MACNV_TINYGPU_APP at an absolute TinyGPU.app path, or unset it";
	} else if (!probes.file_exists || !probes.file_exists(app_bin)) {
		c.status = CheckStatus::Fail;
		c.detail = app_dir + " is not installed";
		c.fix = "Run 'macnv runtime install tinygpu' or 'macnv setup'";
	} else if (!tinygpu_signature_ok(probes, app_dir)) {
		c.status = CheckStatus::Fail;
		c.detail = app_dir + " failed codesign or TeamIdentifier=" + kTinyGpuTeamId +
		           " verification";
		c.fix = "Remove " + app_dir + ", then run 'macnv runtime install tinygpu'";
	} else if (!dext_activated(probes)) {
		c.status = CheckStatus::Warn;
		c.detail = std::string("TinyGPU.app signed (") + kTinyGpuTeamId + "), " +
		           kTinyGpuDextId + " not activated";
		c.fix = "Run '" + app_bin + " install', then enable TinyGPU in " +
		        kDriverExtSettingsPath;
	} else {
		c.status = CheckStatus::Pass;
		c.detail = std::string("TinyGPU.app verified (") + kTinyGpuTeamId + "), " +
		           kTinyGpuDextId + " activated enabled";
	}
	return c;
}

DoctorCheck check_nvidia_gpu(const std::string &pci_out, bool pci_ok, std::string &chosen_dev)
{
	DoctorCheck c;
	c.name = "nvidia_gpu";
	chosen_dev.clear();
	const std::vector<std::string> nv =
		pci_ok ? find_pci_display_devices(pci_out, "10de") : std::vector<std::string>{};
	const std::vector<std::string> amd =
		pci_ok ? find_pci_display_devices(pci_out, "1002") : std::vector<std::string>{};

	if (!pci_ok) {
		c.status = CheckStatus::Warn;
		c.detail = "Could not read the PCIe topology (ioreg failed)";
		c.fix = "Run '/usr/sbin/ioreg -r -c IOPCIDevice -l' to inspect the PCIe devices";
		return c;
	}
	if (nv.empty()) {
		c.status = CheckStatus::Warn;
		c.detail = "No NVIDIA GPU (10de) on PCIe/Thunderbolt (Metal work still runs)";
		if (!amd.empty())
			c.detail += "; non-NVIDIA GPU attached: " + join(amd, "1002:") +
			            " (macnv drives NVIDIA GPUs only)";
		c.fix = "Connect and power the eGPU enclosure, then re-run 'macnv doctor'";
		return c;
	}

	std::string dev_hex;
	(void)find_nvidia_pci_device(pci_out, dev_hex);
	chosen_dev = dev_hex;
	const std::string chip = firmware_chip_for_device(dev_hex);
	std::ostringstream oss;
	if (dev_hex == kVerifiedNvidiaDevice)
		oss << "NVIDIA GeForce RTX 3090 (10de:2204, GA102, sm_86): hardware-verified";
	else
		oss << "NVIDIA GPU (10de:" << dev_hex << ", " << family_label(chip)
		    << "): experimental (not run by the maintainers)";
	if (nv.size() > 1u)
		oss << "; " << nv.size() << " NVIDIA GPUs attached (" << join(nv, "10de:") << ")";
	if (!amd.empty())
		oss << "; co-attached AMD GPU " << join(amd, "1002:");
	c.detail = oss.str();

	if (!amd.empty() || nv.size() > 1u) {
		c.status = CheckStatus::Warn;
		c.fix = "macnvd serves one GPU; pin it with 'macnvd --device pci:10de:" + dev_hex +
		        "' (or MACNV_DEVICE) so TinyGPU.app never opens the other card";
	} else if (dev_hex != kVerifiedNvidiaDevice) {
		c.status = CheckStatus::Warn;
		c.fix = "See docs/HARDWARE.md; reports, including failures, are welcome";
	} else {
		c.status = CheckStatus::Pass;
	}
	return c;
}

DoctorCheck check_firmware(const InstallPaths &paths, const DoctorProbes &probes,
                           const std::string &gpu_dev)
{
	DoctorCheck c;
	c.name = "firmware";
	const char *env = std::getenv("MACNV_FW_DIR");
	const std::string root = find_firmware_dir(paths);
	if (root.empty()) {
		c.status = CheckStatus::Warn;
		if (env && env[0] != '\0') {
			c.detail = std::string("MACNV_FW_DIR=") + env + " is not a directory";
			c.fix = "Point MACNV_FW_DIR at a directory holding nvidia/<chip>/gsp";
		} else {
			c.detail = "NVIDIA GSP 570.144 firmware not found (" +
			           user_firmware_root() + ", " + paths.firmware_dir + ")";
			c.fix = "Run 'macnv runtime install firmware-all'";
		}
		return c;
	}

	const std::string gpu_chip = firmware_chip_for_device(gpu_dev);
	const std::vector<std::string> chips =
		gpu_chip.empty() ? firmware_chip_dirs() : std::vector<std::string>{gpu_chip};
	std::vector<std::string> ok;
	std::vector<std::string> missing;
	for (const auto &chip : chips) {
		std::string err;
		const int rc = probes.verify_firmware ? probes.verify_firmware(root, chip, err)
		                                      : verify_firmware_chip(root, chip, err);
		if (rc == 0) {
			ok.push_back(chip);
		} else if (rc == -ENOENT) {
			missing.push_back(chip);
		} else {
			c.status = CheckStatus::Fail;
			c.detail = "GSP firmware in " + root + " failed verification: " + err;
			c.fix = "Run 'macnv runtime install firmware-all' to refetch it";
			return c;
		}
	}
	if (!gpu_chip.empty()) {
		if (ok.empty()) {
			c.status = CheckStatus::Fail;
			c.detail = "GSP firmware for " + gpu_chip +
			           " (the attached GPU) is missing in " + root;
			c.fix = "Run 'macnv runtime install firmware-all'";
		} else {
			c.status = CheckStatus::Pass;
			c.detail = "GSP 570.144 firmware for " + gpu_chip +
			           " SHA-256 verified in " + root;
		}
		return c;
	}
	if (missing.empty()) {
		c.status = CheckStatus::Pass;
		c.detail =
			"GSP 570.144 firmware (" + join(ok, "") + ") SHA-256 verified in " + root;
	} else {
		c.status = CheckStatus::Warn;
		c.detail =
			"GSP firmware in " + root + ": " +
			(ok.empty() ? std::string("none verified") : join(ok, "") + " verified") +
			", " + join(missing, "") + " missing";
		c.fix = "Run 'macnv runtime install firmware-all' for the full pinned set";
	}
	return c;
}

DoctorCheck check_cuda_sysroot(const InstallPaths &paths, const DoctorProbes &probes)
{
	DoctorCheck c;
	c.name = "cuda_sysroot";
	const std::string sysroot = find_cuda_sysroot(paths);
	if (!sysroot.empty() && probes.file_exists &&
	    probes.file_exists(sysroot + "/include/cuda_runtime.h")) {
		c.status = CheckStatus::Pass;
		c.detail = "CUDA Toolkit headers staged in " + sysroot;
	} else {
		c.status = CheckStatus::Warn;
		c.detail = "CUDA Toolkit headers not staged (" +
		           (sysroot.empty() ? paths.cuda_sysroot : sysroot) +
		           "); needed for 'macnv nvcc -c' split compilation";
		c.fix = "Run 'macnv runtime install cuda-headers'";
	}
	return c;
}

DoctorCheck check_prefix(const InstallPaths &paths, const DoctorProbes &probes)
{
	DoctorCheck c;
	c.name = "prefix";
	auto exists = [&](const std::string &p) {
		return probes.file_exists && probes.file_exists(p);
	};
	const std::string stat_bin = (paths.mode == LayoutMode::Installed)
	                                     ? paths.bin_dir + "/macnv-stat"
	                                     : find_libexec_binary(paths, "macnv-stat");
	const std::pair<const char *, std::string> core[] = {
		{"macnvd", find_libexec_binary(paths, "macnvd")},
		{"macnv-stat", stat_bin},
		{"libmacnv_wire", paths.lib_dir + "/libmacnv_wire" + kDylibExt},
		{"libcuda", paths.lib_dir + "/libcuda" + kDylibExt},
		{"libcudart", paths.lib_dir + "/libcudart" + kDylibExt},
		{"libcublas", paths.lib_dir + "/libcublas" + kDylibExt},
	};
	std::vector<std::string> missing;
	for (const auto &a : core) {
		if (!exists(a.second))
			missing.push_back(a.first);
	}
	const char *layout =
		(paths.mode == LayoutMode::Installed) ? "Installed prefix " : "In-tree build ";
	if (!missing.empty()) {
		c.status = CheckStatus::Fail;
		c.detail = std::string("Missing core artifacts under ") + paths.root + ": " +
		           join(missing, "");
		c.fix = (paths.mode == LayoutMode::Installed)
		                ? "Reinstall macnv (re-run the installer or reinstall the package)"
		                : "Run 'make' in the source checkout";
		return c;
	}
	std::vector<std::string> extras;
	if (exists(paths.lib_dir + "/libmacnv_metal" + kDylibExt))
		extras.push_back("Metal fabric");
	if (!find_nvcc_binary(paths).empty())
		extras.push_back("macnv-nvcc");
	size_t kernels = 0u;
	for (const auto &k : expected_device_kernels())
		kernels += exists(paths.share_dir + "/kernels/" + k) ? 1u : 0u;
	std::ostringstream oss;
	oss << layout << paths.root << " ready (macnvd, libcuda, libcudart, libcublas";
	for (const auto &e : extras)
		oss << ", " << e;
	oss << "; " << kernels << "/" << expected_device_kernels().size() << " device kernels)";
	c.detail = oss.str();
	if (kernels < expected_device_kernels().size()) {
		c.status = CheckStatus::Warn;
		c.fix = "Run 'macnv runtime install cublas' to restage the prebuilt device kernels";
	} else {
		c.status = CheckStatus::Pass;
	}
	return c;
}

DoctorCheck check_macnvd(const InstallPaths &paths, const std::string &sock_path,
                         const DoctorProbes &probes)
{
	DoctorCheck c;
	c.name = "macnvd";
	struct macnv_telemetry_resp t = {};
	const int rc = probes.query_daemon ? probes.query_daemon(sock_path, &t) : -MACNV_LX_ENOENT;
	if (rc != 0) {
		c.status = CheckStatus::Warn;
		c.detail = "Not reachable on " + sock_path + " (" + describe_wire_errno(rc) + ")";
		c.fix = "Run 'macnv daemon' or 'macnv service install'; see 'macnv logs'";
		return c;
	}
	t.gpu_name[sizeof(t.gpu_name) - 1u] = '\0';
	t.sm_arch[sizeof(t.sm_arch) - 1u] = '\0';
	t.daemon_version[sizeof(t.daemon_version) - 1u] = '\0';

	const std::string installed_ver = read_macnv_version(paths);
	std::string daemon_ver;
	std::string mismatch_detail;
	std::string mismatch_fix;
	const bool version_ok =
		daemon_version_matches(t, installed_ver, daemon_ver, mismatch_detail, mismatch_fix);

	std::ostringstream oss;
	if (!version_ok)
		oss << "Version mismatch (" << mismatch_detail << "); running";
	else
		oss << "Running v" << daemon_ver;
	oss << " on " << sock_path << " (" << (t.gpu_name[0] ? t.gpu_name : "NVIDIA GPU");
	if (t.sm_arch[0])
		oss << ", " << t.sm_arch;
	char pci[16];
	std::snprintf(pci, sizeof(pci), "%04x:%04x", static_cast<unsigned>(t.pci_vendor_id),
	              static_cast<unsigned>(t.pci_device_id));
	oss << ", " << pci << ")";
	if (t.sensor_valid_mask & MACNV_SENSOR_TEMP_VALID)
		oss << ", " << std::fixed << std::setprecision(1)
		    << (static_cast<double>(t.gpu_temp_mc) / 1000.0) << " C";
	if (t.sensor_valid_mask & MACNV_SENSOR_VRAM_VALID) {
		const uint64_t used = t.vram_total_bytes > t.vram_free_bytes
		                              ? t.vram_total_bytes - t.vram_free_bytes
		                              : 0u;
		oss << ", VRAM " << mib(used) << "/" << mib(t.vram_total_bytes) << " MiB";
	}
	oss << ", slabs " << mib(t.slab_used_bytes) << "/" << mib(t.slab_pool_bytes)
	    << " MiB, clients=" << t.active_clients;
	c.status = version_ok ? CheckStatus::Pass : CheckStatus::Warn;
	c.detail = oss.str();
	if (!version_ok)
		c.fix = mismatch_fix;
	return c;
}

DoctorCheck check_sdk_discovery(const InstallPaths &paths, const DoctorProbes &probes)
{
	DoctorCheck c;
	c.name = "sdk_discovery";
	const SdkDiscoveryStatus ds =
		probes.inspect_discovery
			? probes.inspect_discovery(paths)
			: inspect_sdk_discovery(paths, make_default_sdk_registration_env());
	const std::string active = ds.user_sdk_json.empty() ? ds.system_sdk_json : ds.user_sdk_json;
	if (ds.sdk_json_matches_prefix) {
		c.status = CheckStatus::Pass;
		c.detail = "sdk.json registered (" + active + ")";
	} else if (paths.mode == LayoutMode::InTree) {
		c.status = CheckStatus::Pass;
		c.detail = "In-tree build ('macnv sdk register --force' points sdk.json here)";
	} else {
		c.status = CheckStatus::Warn;
		c.detail = active.empty() ? std::string("No sdk.json registration for this prefix")
		                          : "sdk.json (" + active + ") points at another prefix";
		c.fix = "Run 'macnv sdk register' to update ~/.config/macnv/sdk.json";
	}
	return c;
}

/* Architecture names of a Mach-O file's slices ("arm64", "x86_64"), read from its header. */
std::vector<std::string> macho_architectures(const std::string &path)
{
	std::vector<std::string> out;
	FILE *f = std::fopen(path.c_str(), "rb");
	if (!f)
		return out;
	auto name_of = [](uint32_t cputype) -> std::string {
		switch (cputype) {
		case 0x0100000cu:
			return "arm64";
		case 0x01000007u:
			return "x86_64";
		default:
			return "cpu-" + std::to_string(cputype);
		}
	};
	auto be32 = [](const unsigned char *b) {
		return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) |
		       uint32_t(b[3]);
	};
	auto le32 = [](const unsigned char *b) {
		return (uint32_t(b[3]) << 24) | (uint32_t(b[2]) << 16) | (uint32_t(b[1]) << 8) |
		       uint32_t(b[0]);
	};
	unsigned char hdr[8];
	if (std::fread(hdr, 1u, sizeof hdr, f) == sizeof hdr) {
		const uint32_t magic = be32(hdr);
		if (magic == 0xcafebabeu || magic == 0xcafebabfu) {
			const uint32_t n = be32(hdr + 4);
			/* fat_arch: 20 bytes, fat_arch_64: 32 bytes; cputype leads each entry. */
			const size_t entry = magic == 0xcafebabeu ? 20u : 32u;
			for (uint32_t i = 0u; i < n && i < 16u; ++i) {
				unsigned char e[4];
				if (std::fseek(f, long(8u + i * entry), SEEK_SET) != 0 ||
				    std::fread(e, 1u, sizeof e, f) != sizeof e)
					break;
				out.push_back(name_of(be32(e)));
			}
		} else if (le32(hdr) == 0xfeedfacfu || le32(hdr) == 0xfeedfaceu) {
			out.push_back(name_of(le32(hdr + 4)));
		}
	}
	std::fclose(f);
	return out;
}

std::string join_archs(const std::vector<std::string> &archs)
{
	std::string s;
	for (const auto &a : archs)
		s += (s.empty() ? "" : " + ") + a;
	return s.empty() ? "unknown architecture" : s;
}

bool has_arch(const std::vector<std::string> &archs, const char *arch)
{
	return std::find(archs.begin(), archs.end(), arch) != archs.end();
}

void check_vulkan(const InstallPaths &paths, const SdkRegistrationEnv &env,
                  std::vector<DoctorCheck> &checks)
{
	const auto lib = vulkan_root(paths) + "/" + kVulkanLibrary;
	const auto icd = vulkan_root(paths) + "/" + kVulkanIcd;
	auto matches = [&](const std::string &file) {
		const auto target = vulkan_icd_target(file);
		struct stat a = {}, b = {};
		return is_regular_file(lib) && ::access(lib.c_str(), R_OK) == 0 &&
		       ::stat(lib.c_str(), &a) == 0 && ::stat(target.c_str(), &b) == 0 &&
		       a.st_dev == b.st_dev && a.st_ino == b.st_ino;
	};
	const bool staged = matches(icd);
	const char *install = !staged && is_homebrew_install(paths)
	                              ? "Run 'brew reinstall macnv'"
	                              : "Run 'macnv runtime install nvk'";
	if (staged) {
		DoctorCheck c{"vulkan_icd", CheckStatus::Pass, icd, {}};
		const auto drv = macho_architectures(lib);
		c.detail += "; libvulkan_nouveau: " + join_archs(drv);
		const auto dir = lib.substr(0u, lib.rfind('/') + 1u);
		const bool rosetta = has_arch(drv, "x86_64");
		for (const char *name : {"libmacnv_wire", "libmacnv_metal", "libmacnv_wsi_metal"}) {
			const auto path = dir + name + kDylibExt;
			const bool present = is_regular_file(path);
			const auto archs =
				present ? macho_architectures(path) : std::vector<std::string>{};
			c.detail += std::string("; ") + name + ": " +
			            (present ? join_archs(archs) : "not installed");
			if (rosetta && !has_arch(archs, "x86_64"))
				c.status = CheckStatus::Warn;
		}
		if (c.status == CheckStatus::Warn) {
			c.fix = "Rosetta 2 and CrossOver require x86_64 client libraries. ";
			if (paths.mode == LayoutMode::InTree)
				c.fix += "Run 'make nvk-universal'";
			else if (is_homebrew_install(paths))
				c.fix += "Run 'brew reinstall macnv'";
			else
				c.fix += "Reinstall or upgrade the macnv release package";
		}
		checks.push_back(std::move(c));
	} else
		checks.push_back({"vulkan_icd", CheckStatus::Warn,
		                  "Optional NVK driver or ICD missing or broken: " + icd, install});
	std::string registered;
	bool duplicate = false;
	auto inspect = [&](const std::string &path) {
		struct stat st = {};
		if (::lstat(path.c_str(), &st) != 0)
			return;
		if (!registered.empty())
			duplicate = true;
		registered = path;
	};
	inspect(user_vulkan_icd_path(env.home_dir));
	for (const auto &brew : env.homebrew_icds)
		inspect(brew);
	DoctorCheck check{"vulkan_discovery",
	                  CheckStatus::Warn,
	                  {},
	                  staged ? "Run 'macnv sdk register'" : install};
	if (duplicate) {
		check.detail = "Duplicate Vulkan ICD registrations";
		check.fix = "Keep only one macnv_nouveau_icd.json";
	} else if (registered.empty())
		check.detail = "No Vulkan loader registration";
	else {
		// Homebrew links its share directory into the loader search path.
		char resolved[PATH_MAX];
		if (::realpath(registered.c_str(), resolved) && matches(resolved)) {
			check.status = CheckStatus::Pass;
			check.detail = registered;
			check.fix.clear();
		} else
			check.detail = "Stale or broken Vulkan ICD: " + registered;
	}
	checks.push_back(std::move(check));
}

} /* namespace */

DoctorProbes make_default_doctor_probes()
{
	DoctorProbes p;
	p.sdk_env = make_default_sdk_registration_env();
	p.run_cmd = [](const std::vector<std::string> &argv, std::string &out) {
		return run_cmd_capture(argv, out);
	};
	p.query_daemon = [](const std::string &sock, struct macnv_telemetry_resp *resp) {
		return probe_macnvd(sock, resp, 1500);
	};
	p.file_exists = default_file_exists;
	p.is_arm64 = default_is_arm64;
	p.verify_firmware = [](const std::string &root, const std::string &chip, std::string &err) {
		return verify_firmware_chip(root, chip, err);
	};
	p.inspect_discovery = [](const InstallPaths &paths) {
		return inspect_sdk_discovery(paths, make_default_sdk_registration_env());
	};
	return p;
}

std::vector<std::string> find_pci_display_devices(const std::string &ioreg_out,
                                                  const std::string &vendor_hex)
{
	std::vector<std::string> out;
	std::istringstream iss(ioreg_out);
	std::string line;
	while (std::getline(iss, line)) {
		if (line.find("\"compatible\"") == std::string::npos ||
		    !compatible_is_display_class(line))
			continue;
		const std::string id = last_device_token(line, vendor_hex);
		if (!id.empty())
			out.push_back(id);
	}
	return out;
}

DoctorCheck check_tinygpu_app(const DoctorProbes &probes)
{
	return check_tinygpu(probes);
}

bool tinygpu_dext_activated(const DoctorProbes &probes)
{
	return dext_activated(probes);
}

std::string firmware_chip_for_device(const std::string &dev_hex)
{
	if (dev_hex.size() != 4u)
		return {};
	char *end = nullptr;
	const unsigned long id = std::strtoul(dev_hex.c_str(), &end, 16);
	if (end == nullptr || *end != '\0')
		return {};
	if (id >= 0x2200u && id <= 0x25ffu)
		return "ga102";
	if (id >= 0x2600u && id <= 0x28ffu)
		return "ad102";
	if (id >= 0x2900u && id <= 0x2fffu)
		return "gb202";
	return {};
}

bool macos_version_supported(const std::string &product_version)
{
	const std::string v = first_line(product_version);
	if (v.empty() || !std::isdigit(static_cast<unsigned char>(v[0])))
		return false;
	return std::strtol(v.c_str(), nullptr, 10) >= 15;
}

std::vector<DoctorCheck> run_doctor_checks(const InstallPaths &paths, const std::string &sock_path,
                                           const DoctorProbes &probes)
{
	std::vector<DoctorCheck> checks;
	checks.push_back(check_host(probes));
	checks.push_back(check_tinygpu(probes));

	std::string pci_out;
	const bool pci_ok =
		probes.run_cmd &&
		probes.run_cmd({"/usr/sbin/ioreg", "-r", "-c", "IOPCIDevice", "-l"}, pci_out) == 0;
	std::string gpu_dev;
	checks.push_back(check_nvidia_gpu(pci_out, pci_ok, gpu_dev));
	checks.push_back(check_firmware(paths, probes, gpu_dev));
	checks.push_back(check_cuda_sysroot(paths, probes));
	checks.push_back(check_prefix(paths, probes));
	checks.push_back(check_macnvd(paths, sock_path, probes));
	checks.push_back(check_sdk_discovery(paths, probes));
	check_vulkan(paths, probes.sdk_env, checks);
	return checks;
}

std::string format_doctor_human(const std::vector<DoctorCheck> &checks)
{
	std::ostringstream oss;
	for (const auto &c : checks) {
		oss << "[" << status_tag(c.status) << "] " << c.name << ": " << c.detail << "\n";
		if (!c.fix.empty())
			oss << "       -> " << c.fix << "\n";
	}
	return oss.str();
}

std::string format_doctor_json(const std::vector<DoctorCheck> &checks)
{
	bool ok = true;
	JsonValue arr = JsonValue::make_array();
	for (const auto &c : checks) {
		ok = ok && c.status != CheckStatus::Fail;
		JsonValue obj = JsonValue::make_object();
		obj["name"] = c.name;
		obj["status"] = status_json(c.status);
		obj["detail"] = c.detail;
		if (!c.fix.empty())
			obj["fix"] = c.fix;
		arr.push_back(std::move(obj));
	}
	JsonValue root = JsonValue::make_object();
	root["ok"] = ok;
	root["checks"] = std::move(arr);
	return json_dumps_python(root) + "\n";
}

const DoctorCheck *find_doctor_check(const std::vector<DoctorCheck> &checks, const char *name)
{
	for (const auto &c : checks) {
		if (c.name == name)
			return &c;
	}
	return nullptr;
}

int cmd_doctor(const InstallPaths &paths, const std::vector<std::string> &args)
{
	bool json_out = false;
	std::string sock = default_socket_path();
	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "--json") {
			json_out = true;
		} else if (a == "--socket") {
			if (i + 1u >= args.size() || args[i + 1u].empty()) {
				std::fprintf(stderr, "macnv doctor: --socket requires a path\n");
				return 2;
			}
			sock = args[++i];
		} else if (a == "-h" || a == "--help") {
			print_doctor_usage();
			return 0;
		} else {
			std::fprintf(stderr, "macnv doctor: unknown option '%s'\n", a.c_str());
			return 2;
		}
	}
	const auto checks = run_doctor_checks(paths, sock, make_default_doctor_probes());
	const std::string out = json_out ? format_doctor_json(checks) : format_doctor_human(checks);
	std::fwrite(out.data(), 1u, out.size(), stdout);
	for (const auto &c : checks) {
		if (c.status == CheckStatus::Fail)
			return 1;
	}
	return 0;
}

} /* namespace macnv::cli */
