/*
 * macnv CLI: src/cli/macnv_daemon_check.h
 *
 * Fail-fast macnvd socket probe (Wire v3 MACNV_OP_TELEMETRY), Linux wire errno
 * descriptions, NVIDIA PCIe detection, and offline diagnostics shared by
 * `macnv status`, `macnv power`, `macnv gpu`, `macnv service`, and `macnv doctor`.
 */
#ifndef MACNV_CLI_DAEMON_CHECK_H
#define MACNV_CLI_DAEMON_CHECK_H

#include "macnv/wire.h"

#include <string>

namespace macnv::cli
{

/*
 * Probe macnvd over sock_path with one MACNV_OP_TELEMETRY round trip (the same exchange and reply
 * validation as macnv_wire_query_telemetry), bounded by timeout_ms on every send/receive so a
 * wedged daemon cannot hang the CLI. Returns 0 (populating out_resp, strings NUL-terminated, when
 * non-null) or a negated Linux wire errno (-MACNV_LX_*); an expired timeout is -MACNV_LX_ETIMEDOUT.
 */
int probe_macnvd(const std::string &sock_path, struct macnv_telemetry_resp *out_resp = nullptr,
                 int timeout_ms = 1500);

/* Host errno for a Linux wire errno magnitude or negated value (EIO when unknown, 0 for 0). */
int wire_errno_to_host(int wire_rc);

/*
 * Human description of a wire result (0 or -MACNV_LX_*): strerror() of the host errno, with
 * macnvd-specific wording for ENODEV (no NVIDIA GPU / init failed) and ETIMEDOUT.
 */
std::string describe_wire_errno(int wire_rc);

/* Actionable fail-fast message (multi-line, newline-terminated) when macnvd is unreachable. */
std::string format_daemon_unavailable_error(const std::string &sock_path, int wire_rc);

/*
 * Device id (4 lowercase hex digits) of an NVIDIA display-class PCI device in
 * `ioreg -r -c IOPCIDevice -l` output. Only `"compatible"` entries are read; on each, the last
 * `pci10de,<id>` token is the primary vendor/device pair (earlier ones are subsystem ids).
 * Bridges and HDMI audio functions are skipped by class (VGA 0300xx and 3D 0302xx are kept).
 * The GA102 GeForce RTX 3090 (10de:2204) wins over other NVIDIA display devices.
 */
bool find_nvidia_pci_device(const std::string &ioreg_out, std::string &dev_hex);

/* Run ioreg and report whether an NVIDIA display-class device is visible on PCIe. */
bool detect_nvidia_pcie_gpu_live();

/* Last informative line of a macnvd log tail (control characters stripped, banners skipped). */
std::string extract_last_daemon_log_hint(const std::string &log_tail);

/*
 * Pure offline explanation for an unreachable macnvd. service_state is the launchd state of
 * com.macnv.macnvd ("running", "spawn scheduled", "installed (stopped)", "not installed", ...).
 */
std::string format_daemon_offline_summary(const std::string &sock_path, int probe_err,
                                          const std::string &service_state,
                                          const std::string &log_hint, bool egpu_detected);

/*
 * Probe launchd, PCIe, and ~/Library/Logs/macnv/macnvd.log to build the offline diagnostic,
 * pointing at `macnv service status`, `macnv logs`, and `macnv doctor`.
 */
std::string describe_daemon_offline(const std::string &sock_path, int probe_err);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_DAEMON_CHECK_H */
