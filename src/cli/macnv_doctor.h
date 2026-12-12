/*
 * macnv CLI: src/cli/macnv_doctor.h
 *
 * `macnv doctor`: Apple Silicon / macOS 15+ / SIP host checks, the stock
 * TinyGPU.app signature, Thunderbolt/PCIe NVIDIA topology (with co-attached AMD
 * advisories), SHA-256 verification of the external GSP firmware, the CUDA header
 * sysroot, installed SDK artifacts, live macnvd health, and sdk.json discovery.
 */
#ifndef MACNV_CLI_DOCTOR_H
#define MACNV_CLI_DOCTOR_H

#include "cli/macnv_paths.h"
#include "cli/macnv_sdk.h"
#include "macnv/wire.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace macnv::cli
{

enum class CheckStatus : uint8_t {
	Pass = 0,
	Warn = 1,
	Fail = 2,
};

struct DoctorCheck {
	std::string name;
	CheckStatus status = CheckStatus::Pass;
	std::string detail;
	std::string fix;
};

/* Injectable host probes so every check is deterministic under test. */
struct DoctorProbes {
	/* Run argv without a shell, capturing stdout+stderr; exit status or negated errno. */
	std::function<int(const std::vector<std::string> &argv, std::string &out)> run_cmd;
	std::function<int(const std::string &sock, struct macnv_telemetry_resp *resp)> query_daemon;
	std::function<bool(const std::string &path)> file_exists;
	std::function<bool()> is_arm64;
	/* Verify one firmware chip directory (see verify_firmware_chip in macnv_runtime.h). */
	std::function<int(const std::string &fw_root, const std::string &chip, std::string &err)>
		verify_firmware;
	std::function<SdkDiscoveryStatus(const InstallPaths &paths)> inspect_discovery;
	SdkRegistrationEnv sdk_env;
};

DoctorProbes make_default_doctor_probes();

/* Display-class PCI devices of a vendor ("10de", "1002") in `ioreg -r -c IOPCIDevice -l`
 * output, as lowercase 4-digit device ids in discovery order. */
std::vector<std::string> find_pci_display_devices(const std::string &ioreg_out,
                                                  const std::string &vendor_hex);

/* GSP firmware chip directory for an NVIDIA PCI device id ("ga102", "ad102", "gb202"; "" if
 * the family is unknown). */
std::string firmware_chip_for_device(const std::string &dev_hex);

/* True iff `sw_vers -productVersion` output names macOS 15.0 or newer. */
bool macos_version_supported(const std::string &product_version);

/* The `tinygpu_app` check alone (signature, TeamIdentifier, DriverKit activation). */
DoctorCheck check_tinygpu_app(const DoctorProbes &probes);

/* True when `systemextensionsctl list` reports org.tinygrad.tinygpu.driver2 activated enabled. */
bool tinygpu_dext_activated(const DoctorProbes &probes);

std::vector<DoctorCheck> run_doctor_checks(const InstallPaths &paths, const std::string &sock_path,
                                           const DoctorProbes &probes);

std::string format_doctor_human(const std::vector<DoctorCheck> &checks);
std::string format_doctor_json(const std::vector<DoctorCheck> &checks);

/* First check named `name`, or nullptr. */
const DoctorCheck *find_doctor_check(const std::vector<DoctorCheck> &checks, const char *name);

int cmd_doctor(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_DOCTOR_H */
