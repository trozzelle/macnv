/*
 * macnv CLI: src/cli/macnv_sdk.h
 *
 * SDK discovery for downstream C/C++/Rust/Python/CMake/pkg-config consumers
 * (`macnv sdk prefix|env|info|register|unregister`), the runtime environment of
 * `macnv exec <cuda|metal> -- <cmd...>`, and `macnv version`.
 */
#ifndef MACNV_CLI_SDK_H
#define MACNV_CLI_SDK_H

#include "cli/json.h"
#include "cli/macnv_paths.h"
#include "macnv/wire.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace macnv::cli
{

struct SdkRegistrationEnv {
	std::string home_dir;        /* user sdk.json lives at <home_dir>/.config/macnv/sdk.json */
	std::string system_sdk_json; /* /Library/Application Support/macnv/sdk.json */
};

struct SdkRegisterOptions {
	bool force = false;  /* register: allow an in-tree source checkout */
	bool all = false;    /* unregister: remove any schema_version >= 1 sdk.json */
	bool system = false; /* operate on the system sdk.json instead of the user one */
};

struct SdkRegisterResult {
	int exit_code = 0;
	bool sdk_json_written = false;
	bool sdk_json_removed = false;
	std::string sdk_json_path;
	std::string message;
};

struct SdkDiscoveryStatus {
	std::string user_sdk_json;   /* path when a valid user sdk.json exists */
	std::string system_sdk_json; /* path when a valid system sdk.json exists */
	bool user_sdk_matches_prefix = false;
	bool system_sdk_matches_prefix = false;
	/* The pointer <macnv/discover.h> follows (user overrides system) names this prefix. */
	bool sdk_json_matches_prefix = false;
};

enum class SdkShell : uint8_t {
	Posix = 0,
	Fish = 1,
};

/* $HOME and the default system sdk.json location. */
SdkRegistrationEnv make_default_sdk_registration_env();

/* <home>/.config/macnv/sdk.json, or "" when home is not an absolute path. */
std::string user_sdk_json_path(const SdkRegistrationEnv &env);

/* sdk.json (schema_version 1) describing this prefix; `libs.metal` only when installed. */
JsonValue build_sdk_json(const InstallPaths &paths);

SdkDiscoveryStatus inspect_sdk_discovery(const InstallPaths &paths, const SdkRegistrationEnv &env);

/* Atomically (temp + rename, never through a symlink) write or remove sdk.json. */
SdkRegisterResult register_sdk(const InstallPaths &paths, const SdkRegisterOptions &opts,
                               const SdkRegistrationEnv &env);
SdkRegisterResult unregister_sdk(const InstallPaths &paths, const SdkRegisterOptions &opts,
                                 const SdkRegistrationEnv &env);

/* `macnv sdk info` renderings; live_telem is nullptr when macnvd is offline. */
std::string format_sdk_info_json(const InstallPaths &paths, const SdkRegistrationEnv &env,
                                 const struct macnv_telemetry_resp *live_telem,
                                 const std::string &socket_path);
std::string format_sdk_info_human(const InstallPaths &paths, const SdkRegistrationEnv &env,
                                  const struct macnv_telemetry_resp *live_telem,
                                  const std::string &socket_path);

/* Shell exports: MACNV_HOME, MACNV_SOCKET, PKG_CONFIG_PATH, CMAKE_PREFIX_PATH, library paths. */
std::string format_sdk_env(const InstallPaths &paths, SdkShell shell = SdkShell::Posix);

/*
 * Environment `macnv exec <runtime>` applies before exec'ing the command. runtime is "cuda"
 * (alias "nv") or "metal". Variables already set in the caller's environment are kept (they are
 * left out of `out`), except DYLD_LIBRARY_PATH, which gets <prefix>/lib prepended in an
 * Installed layout. Returns 0, or -EINVAL (unknown runtime) / -ENOENT (runtime library missing)
 * with err set.
 */
int build_exec_env(const InstallPaths &paths, const std::string &runtime,
                   std::vector<std::pair<std::string, std::string>> &out, std::string &err);

/* CLI handlers. */
int cmd_sdk(const InstallPaths &paths, const std::vector<std::string> &args);
int cmd_exec(const InstallPaths &paths, const std::vector<std::string> &args);
int cmd_version(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_SDK_H */
