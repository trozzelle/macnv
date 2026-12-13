/*
 * macnv CLI: src/cli/macnv_service.h
 *
 * Native macOS launchd LaunchAgent manager (~/Library/LaunchAgents,
 * ~/Library/Logs/macnv) for macnvd (com.macnv.macnvd) and the optional
 * llama-server model server (com.macnv.llama-server) installed by the
 * opt-in llama recipe, plus `macnv logs`.
 */
#ifndef MACNV_CLI_SERVICE_H
#define MACNV_CLI_SERVICE_H

#include "cli/macnv_paths.h"
#include "macnv/wire.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace macnv::cli
{

inline constexpr const char *kMacnvdServiceLabel = "com.macnv.macnvd";
inline constexpr const char *kLlamaServerServiceLabel = "com.macnv.llama-server";

enum class ServiceServerKind : uint8_t {
	None = 0,
	LlamaServer = 1, /* <apps_dir>/llama/bin/llama-server via `macnv exec cuda --` */
};

struct ServiceInstallConfig {
	std::string socket_path = MACNV_DEFAULT_SOCK_PATH;
	std::string device_spec; /* macnvd --device (auto|index:N|pci:10de:XXXX); "" = default */
	uint32_t slabs = 2u;
	uint32_t max_slabs = 8u;
	uint32_t slab_mib = 64u;
	uint32_t max_slabs_per_client = 0u; /* 0 = macnvd default */
	bool gaming = false;                /* macnvd --gaming preset (4..12 x 128 MiB) */
	bool slabs_explicit = false;
	bool max_slabs_explicit = false;
	bool max_per_client_explicit = false;
	bool slab_mib_explicit = false;
	uint32_t power_limit_w = 0u; /* 0 = keep the saved/boot power limit */
	bool allow_over_default = false;
	bool no_power_control = false;
	ServiceServerKind server_kind = ServiceServerKind::None;
	std::string model_path;
	std::string listen_host = "127.0.0.1";
	uint16_t listen_port = 18080u;
	std::vector<std::string> extra_server_args;
};

/*
 * Escape XML special characters for Apple plist string values. Values are never altered
 * otherwise: check them with is_plist_safe_text() first (the render_* functions do).
 */
std::string xml_escape(std::string_view s);

/* True when s is valid UTF-8 free of the control characters XML 1.0 forbids. */
bool is_plist_safe_text(std::string_view s);

/* Returns true when a path resides under /Volumes/ (external/removable volume). */
bool path_is_external_volume(std::string_view path);

/*
 * Parse CLI flags for `macnv service install ...`. Returns 0 on success or -EINVAL. A relative
 * --model is made absolute against the current directory; values a plist cannot hold are
 * rejected. `--listen :PORT` binds 127.0.0.1.
 */
int parse_service_install_args(const std::vector<std::string> &args, ServiceInstallConfig &cfg,
                               std::string &err);

/*
 * Render launchd property list XML for each managed LaunchAgent into out. Returns 0, or -EINVAL
 * with err naming the first value (option, inherited environment variable, install or log path)
 * that holds control characters or invalid UTF-8 a plist cannot carry.
 */
int render_macnvd_plist(const InstallPaths &paths, const ServiceInstallConfig &cfg,
                        const std::string &logs_dir, std::string &out, std::string &err);
int render_llama_server_plist(const InstallPaths &paths, const ServiceInstallConfig &cfg,
                              const std::string &logs_dir, std::string &out, std::string &err);

/* CLI handlers: `macnv service <subcmd>` and top-level `macnv logs`. */
int cmd_service(const InstallPaths &paths, const std::vector<std::string> &args);
int cmd_logs(const InstallPaths &paths, const std::vector<std::string> &args);

/* Shared managed LaunchAgent helpers used by `macnv service` and `macnv gpu`. */
bool is_managed_service_loaded(const std::string &label);
std::vector<std::string> list_running_managed_servers();
int stop_managed_service(const std::string &label);
int start_managed_service(const std::string &label);

/*
 * launchd state of com.macnv.macnvd: the `state` reported by `launchctl print` ("running",
 * "spawn scheduled", ...), "installed (stopped)" when only the plist exists, or "not installed".
 */
std::string query_macnvd_service_state();

/* Default run_cmd_capture deadline (seconds). */
inline constexpr int kRunCmdCaptureTimeoutSec = 60;

/*
 * Run argv (execvp, stdin from /dev/null) capturing combined stdout+stderr. Returns the exit
 * status, 128 when killed by a signal, -ETIMEDOUT when it outlives timeout_sec (the child is
 * killed), or a negated errno when the process could not start.
 */
int run_cmd_capture(const std::vector<std::string> &argv, std::string &out,
                    int timeout_sec = kRunCmdCaptureTimeoutSec);

/* Last max_bytes of a regular file ("" when missing, empty, or unreadable). */
std::string read_log_tail(const std::string &path, size_t max_bytes);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_SERVICE_H */
