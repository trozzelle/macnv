/*
 * macnv CLI: src/cli/macnv_setup.h
 *
 * Guided first-run onboarding (`macnv setup`) for Apple Silicon macOS with SIP
 * enabled: verifies the host and prefix, installs and activates the stock
 * Apple-signed TinyGPU.app, checks the Thunderbolt NVIDIA GPU, fetches the
 * SHA-256-pinned GSP firmware, registers sdk.json, and optionally installs and
 * verifies the com.macnv.macnvd LaunchAgent.
 */
#ifndef MACNV_CLI_SETUP_H
#define MACNV_CLI_SETUP_H

#include "cli/macnv_doctor.h"
#include "cli/macnv_paths.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace macnv::cli
{

struct SetupOptions {
	bool assume_yes = false;      /* -y, --yes: accept every default prompt */
	bool non_interactive = false; /* --non-interactive: never prompt (as if stdin is no TTY) */
	bool dry_run = false;         /* --dry-run: inspect and print the plan, change nothing */
	bool skip_service = false;    /* --no-service, --skip-service */
	bool skip_firmware = false;   /* --skip-firmware */
	bool skip_tinygpu = false;    /* --skip-tinygpu: report TinyGPU.app state only */
	bool no_wait = false;         /* --no-wait: do not poll for DriverKit approval */
	bool no_register = false;     /* --no-register: skip `macnv sdk register` */
	uint32_t wait_secs = 120u;    /* --wait-secs N (0..3600) */
	uint32_t daemon_wait_secs = 15u;
	std::string socket_path; /* --socket PATH */
	std::string device_spec; /* --device SEL, baked into the LaunchAgent */
	bool show_help = false;
};

struct SetupHooks {
	DoctorProbes doctor_probes;
	std::function<bool()> is_stdin_tty;
	std::function<bool(const std::string &prompt, bool default_yes)> confirm;
	std::function<int(const InstallPaths &paths)> install_tinygpu;
	std::function<int(const std::string &app_bin)> activate_tinygpu_dext;
	std::function<int()> open_driver_ext_settings;
	std::function<int(const InstallPaths &paths)> install_firmware;
	std::function<int(const InstallPaths &paths)> register_sdk;
	std::function<int(const InstallPaths &paths, const std::string &socket_path,
	                  const std::string &device_spec)>
		install_service;
	std::function<void(uint32_t secs)> sleep_secs;
	FILE *out = stdout;
	FILE *err = stderr;
};

struct SetupResult {
	int exit_code = 0;
	bool tinygpu_installed = false;
	bool dext_active = false;
	bool egpu_detected = false;
	bool firmware_ready = false;
	bool sdk_registered = false;
	bool service_installed = false;
	bool daemon_running = false;
};

/* Parse `macnv setup` flags. Returns 0 or -EINVAL with err set. */
int parse_setup_args(const std::vector<std::string> &args, SetupOptions &opts, std::string &err);

SetupHooks make_default_setup_hooks();

SetupResult run_setup(const InstallPaths &paths, const SetupOptions &opts, const SetupHooks &hooks);

int cmd_setup(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_SETUP_H */
