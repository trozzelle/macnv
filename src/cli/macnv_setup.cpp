/*
 * macnv CLI: src/cli/macnv_setup.cpp
 */

#include "cli/macnv_setup.h"
#include "cli/macnv_daemon_check.h"
#include "cli/macnv_runtime.h"
#include "cli/macnv_sdk.h"
#include "cli/macnv_service.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <unistd.h>

namespace macnv::cli
{
namespace
{

constexpr const char *kDriverExtSettingsUrl =
	"x-apple.systempreferences:com.apple.LoginItems-Settings.extension";

void print_setup_usage(FILE *out)
{
	std::fprintf(out,
	             "Usage: macnv setup [options]\n"
	             "\n"
	             "Guided first-run setup for Apple Silicon macOS (SIP stays enabled):\n"
	             "  1. Verify the host (Apple Silicon, macOS 15+, SIP) and the prefix\n"
	             "  2. Install the stock TinyGPU.app and activate its DriverKit extension\n"
	             "  3. Check that the Thunderbolt NVIDIA GPU is visible on PCIe\n"
	             "  4. Fetch and SHA-256 verify the pinned NVIDIA GSP firmware\n"
	             "  5. Register the SDK and available Vulkan ICD and install the "
	             "com.macnv.macnvd LaunchAgent\n"
	             "\n"
	             "Options:\n"
	             "  -y, --yes              Accept every default prompt\n"
	             "  --non-interactive      Never prompt\n"
	             "  --dry-run              Inspect and print the plan; change nothing\n"
	             "  --no-service, --skip-service\n"
	             "                         Do not install the LaunchAgent\n"
	             "  --skip-firmware        Do not fetch the GSP firmware\n"
	             "  --skip-tinygpu         Do not install or activate TinyGPU.app\n"
	             "  --no-register          Skip SDK and Vulkan registration\n"
	             "  --no-wait              Do not wait for DriverKit approval\n"
	             "  --wait-secs N          Approval wait in seconds (default: 120, max 3600)\n"
	             "  --device SEL           LaunchAgent GPU: auto, index:N, or pci:10de:XXXX\n"
	             "  --socket PATH          macnvd socket (default: $MACNV_SOCKET or\n"
	             "                         /tmp/macnvd.sock)\n"
	             "  -h, --help             Show this help\n");
}

bool parse_u32_bounded(const std::string &s, uint32_t max_val, uint32_t &out)
{
	if (s.empty() || s.size() > 10u)
		return false;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
	}
	const unsigned long v = std::strtoul(s.c_str(), nullptr, 10);
	if (v > max_val)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool valid_device_spec(const std::string &s)
{
	if (s == "auto")
		return true;
	if (s.rfind("index:", 0u) == 0u) {
		uint32_t idx = 0u;
		return parse_u32_bounded(s.substr(6u), 255u, idx);
	}
	if (s.rfind("pci:10de:", 0u) == 0u && s.size() == 13u) {
		for (size_t i = 9u; i < s.size(); ++i) {
			if (!std::isxdigit(static_cast<unsigned char>(s[i])))
				return false;
		}
		return true;
	}
	return false;
}

bool default_confirm(const std::string &prompt, bool default_yes)
{
	std::fprintf(stdout, "%s [%s]: ", prompt.c_str(), default_yes ? "Y/n" : "y/N");
	std::fflush(stdout);
	std::string line;
	if (!std::getline(std::cin, line))
		return false;
	size_t i = 0u;
	while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i])))
		++i;
	if (i >= line.size())
		return default_yes;
	return std::tolower(static_cast<unsigned char>(line[i])) == 'y';
}

std::string format_telemetry_summary(const struct macnv_telemetry_resp &t)
{
	std::ostringstream oss;
	const size_t name_len = strnlen(t.gpu_name, sizeof(t.gpu_name));
	oss << (name_len ? std::string(t.gpu_name, name_len) : std::string("NVIDIA GPU"));
	const size_t arch_len = strnlen(t.sm_arch, sizeof(t.sm_arch));
	if (arch_len)
		oss << ", " << std::string(t.sm_arch, arch_len);
	if (t.sensor_valid_mask & MACNV_SENSOR_VRAM_VALID)
		oss << ", " << (t.vram_total_bytes / (1024ull * 1024ull)) << " MiB VRAM";
	return oss.str();
}

enum class TinyGpuState : uint8_t {
	InvalidEnv,
	Missing,
	BadSignature,
	NeedsApproval,
	Ready,
};

TinyGpuState inspect_tinygpu(const DoctorProbes &probes, std::string &app_dir)
{
	app_dir = tinygpu_app_path();
	if (app_dir.empty())
		return TinyGpuState::InvalidEnv;
	if (!probes.file_exists || !probes.file_exists(app_dir + kTinyGpuBinSuffix))
		return TinyGpuState::Missing;
	const DoctorCheck c = check_tinygpu_app(probes);
	if (c.status == CheckStatus::Fail)
		return TinyGpuState::BadSignature;
	return c.status == CheckStatus::Pass ? TinyGpuState::Ready : TinyGpuState::NeedsApproval;
}

/* Shared state threaded through the steps of one `macnv setup` run. */
struct SetupRun {
	const InstallPaths &paths;
	const SetupOptions &opts;
	const SetupHooks &hooks;
	FILE *out;
	FILE *err;
	std::string sock;
	bool can_prompt;
	SetupResult res;
	bool tinygpu_changed = false; /* TinyGPU.app was installed or activated in this run */

	bool ask(const std::string &prompt, bool default_yes) const
	{
		if (opts.assume_yes)
			return true;
		if (!can_prompt)
			return false;
		return hooks.confirm ? hooks.confirm(prompt, default_yes) : default_yes;
	}

	bool may_act() const
	{
		return opts.assume_yes || can_prompt;
	}

	std::vector<DoctorCheck> checks() const
	{
		return run_doctor_checks(paths, sock, hooks.doctor_probes);
	}

	int fail()
	{
		res.exit_code = 1;
		return 1;
	}
};

int step_host(SetupRun &r, const std::vector<DoctorCheck> &checks)
{
	std::fprintf(r.out, "\n[1/5] Checking the host and the macnv installation...\n");
	for (const char *name : {"host", "prefix"}) {
		const DoctorCheck *c = find_doctor_check(checks, name);
		if (!c)
			continue;
		std::fprintf(r.out, "  %-7s %s\n", (std::string(name) + ":").c_str(),
		             c->detail.c_str());
		if (c->status == CheckStatus::Fail) {
			if (!c->fix.empty())
				std::fprintf(r.err, "  -> %s\n", c->fix.c_str());
			return r.fail();
		}
		if (c->status == CheckStatus::Warn && !c->fix.empty())
			std::fprintf(r.out, "  note:   %s\n", c->fix.c_str());
	}
	return 0;
}

int wait_for_dext_approval(SetupRun &r)
{
	std::fprintf(r.out,
	             "  The DriverKit extension (%s) needs approval in macOS:\n"
	             "    %s > TinyGPU\n",
	             kTinyGpuDextId, kDriverExtSettingsPath);
	if (r.hooks.open_driver_ext_settings && r.may_act()) {
		std::fprintf(r.out, "  Opening System Settings (Driver Extensions)...\n");
		std::fflush(r.out);
		(void)r.hooks.open_driver_ext_settings();
	}
	if (!r.opts.no_wait && r.opts.wait_secs > 0u && r.may_act()) {
		std::fprintf(r.out, "  Waiting up to %us for TinyGPU extension approval...\n",
		             r.opts.wait_secs);
		std::fflush(r.out);
		for (uint32_t waited = 0u; waited < r.opts.wait_secs;) {
			const uint32_t step = std::min<uint32_t>(2u, r.opts.wait_secs - waited);
			if (r.hooks.sleep_secs)
				r.hooks.sleep_secs(step);
			waited += step;
			if (tinygpu_dext_activated(r.hooks.doctor_probes))
				return 0;
		}
	}
	std::fprintf(r.err,
	             "  The DriverKit extension is not active yet.\n"
	             "  -> Approve TinyGPU in %s, then re-run 'macnv setup'.\n",
	             kDriverExtSettingsPath);
	return r.fail();
}

int step_tinygpu(SetupRun &r)
{
	std::fprintf(r.out, "\n[2/5] Checking the stock Apple-signed TinyGPU.app...\n");
	std::string app_dir;
	TinyGpuState st = inspect_tinygpu(r.hooks.doctor_probes, app_dir);
	const bool was_ready = st == TinyGpuState::Ready;

	if (st == TinyGpuState::InvalidEnv) {
		const char *env = std::getenv("MACNV_TINYGPU_APP");
		std::fprintf(
			r.err,
			"  error: MACNV_TINYGPU_APP=%s does not name a TinyGPU.app bundle.\n"
			"  -> Unset MACNV_TINYGPU_APP or point it at /Applications/TinyGPU.app.\n",
			env ? env : "");
		return r.fail();
	}
	if (st == TinyGpuState::BadSignature) {
		std::fprintf(
			r.err,
			"  error: %s failed codesign or TeamIdentifier=%s verification.\n"
			"  -> Remove it, then re-run 'macnv setup' to install the stock app.\n",
			app_dir.c_str(), kTinyGpuTeamId);
		return r.fail();
	}
	if (r.opts.skip_tinygpu) {
		std::fprintf(r.out, "  Skipped (--skip-tinygpu): %s is %s.\n", app_dir.c_str(),
		             st == TinyGpuState::Ready     ? "verified and activated"
		             : st == TinyGpuState::Missing ? "not installed"
		                                           : "installed (extension not activated)");
		r.res.tinygpu_installed = st != TinyGpuState::Missing;
		r.res.dext_active = st == TinyGpuState::Ready;
		return 0;
	}
	if (r.opts.dry_run) {
		if (st == TinyGpuState::Missing)
			std::fprintf(r.out,
			             "  [dry-run] would run: macnv runtime install tinygpu\n");
		else if (st == TinyGpuState::NeedsApproval)
			std::fprintf(r.out, "  [dry-run] would run: %s%s install\n",
			             app_dir.c_str(), kTinyGpuBinSuffix);
		else
			std::fprintf(r.out, "  TinyGPU.app verified (%s) and %s activated.\n",
			             kTinyGpuTeamId, kTinyGpuDextId);
		r.res.tinygpu_installed = st != TinyGpuState::Missing;
		r.res.dext_active = st == TinyGpuState::Ready;
		return 0;
	}

	bool ran_installer = false;
	if (st == TinyGpuState::Missing) {
		std::fprintf(r.out, "  %s is not installed.\n", app_dir.c_str());
		if (!r.may_act()) {
			std::fprintf(r.err,
			             "  -> Non-interactive: re-run with 'macnv setup --yes' or "
			             "run 'macnv runtime install tinygpu'.\n");
			return r.fail();
		}
		if (!r.ask("  Install the verified stock Apple-signed TinyGPU.app now?", true)) {
			std::fprintf(r.out,
			             "  Skipped. Install it later with 'macnv runtime install "
			             "tinygpu', then re-run 'macnv setup'.\n");
			return r.fail();
		}
		const int rc = r.hooks.install_tinygpu ? r.hooks.install_tinygpu(r.paths) : -ENOSYS;
		if (rc != 0) {
			std::fprintf(r.err, "  error: TinyGPU.app installation failed (exit %d).\n",
			             rc);
			return r.fail();
		}
		ran_installer = true;
		st = inspect_tinygpu(r.hooks.doctor_probes, app_dir);
		if (st != TinyGpuState::NeedsApproval && st != TinyGpuState::Ready) {
			std::fprintf(r.err, "  error: TinyGPU.app is still not verified at %s.\n",
			             app_dir.c_str());
			return r.fail();
		}
	}
	r.res.tinygpu_installed = true;

	if (st == TinyGpuState::NeedsApproval && !ran_installer && r.hooks.activate_tinygpu_dext &&
	    r.may_act()) {
		const std::string app_bin = app_dir + kTinyGpuBinSuffix;
		std::fprintf(r.out, "  Requesting DriverKit extension activation (%s install)...\n",
		             app_bin.c_str());
		std::fflush(r.out);
		(void)r.hooks.activate_tinygpu_dext(app_bin);
		if (tinygpu_dext_activated(r.hooks.doctor_probes))
			st = TinyGpuState::Ready;
	}
	if (st == TinyGpuState::NeedsApproval && wait_for_dext_approval(r) != 0)
		return 1;

	r.res.dext_active = true;
	r.tinygpu_changed = !was_ready;
	std::fprintf(r.out, "  TinyGPU.app verified (%s) and %s activated.\n", kTinyGpuTeamId,
	             kTinyGpuDextId);
	return 0;
}

void step_gpu(SetupRun &r, const std::vector<DoctorCheck> &checks)
{
	std::fprintf(r.out, "\n[3/5] Checking the Thunderbolt NVIDIA GPU...\n");
	const DoctorCheck *c = find_doctor_check(checks, "nvidia_gpu");
	std::string pci_out;
	r.res.egpu_detected =
		r.hooks.doctor_probes.run_cmd &&
		r.hooks.doctor_probes.run_cmd({"/usr/sbin/ioreg", "-r", "-c", "IOPCIDevice", "-l"},
	                                      pci_out) == 0 &&
		!find_pci_display_devices(pci_out, "10de").empty();
	if (r.res.egpu_detected) {
		std::fprintf(r.out, "  %s\n", c ? c->detail.c_str() : "NVIDIA GPU detected");
		if (c && c->status == CheckStatus::Warn && !c->fix.empty())
			std::fprintf(r.out, "  note: %s\n", c->fix.c_str());
		return;
	}
	std::fprintf(r.out, "  warning: %s\n",
	             c ? c->detail.c_str() : "No NVIDIA GPU detected on PCIe/Thunderbolt");
	if (c && !c->fix.empty())
		std::fprintf(r.out, "  -> %s\n", c->fix.c_str());
}

int step_firmware(SetupRun &r, const std::vector<DoctorCheck> &checks)
{
	std::fprintf(r.out, "\n[4/5] Checking the NVIDIA GSP firmware...\n");
	const DoctorCheck *c = find_doctor_check(checks, "firmware");
	if (c && c->status == CheckStatus::Pass) {
		r.res.firmware_ready = true;
		std::fprintf(r.out, "  %s\n", c->detail.c_str());
		return 0;
	}
	std::fprintf(r.out, "  %s\n", c ? c->detail.c_str() : "GSP firmware not checked");
	if (r.opts.skip_firmware) {
		std::fprintf(r.out,
		             "  Skipped (--skip-firmware). Fetch it later with 'macnv runtime "
		             "install firmware-all'.\n");
		return 0;
	}
	if (r.opts.dry_run) {
		std::fprintf(r.out, "  [dry-run] would run: macnv runtime install firmware-all\n");
		return 0;
	}
	if (!r.may_act()) {
		std::fprintf(r.err, "  -> Non-interactive: re-run with 'macnv setup --yes' or run "
		                    "'macnv runtime install firmware-all'.\n");
		return r.fail();
	}
	if (!r.ask("  Fetch and SHA-256 verify the pinned NVIDIA GSP 570.144 firmware now?",
	           true)) {
		std::fprintf(r.out, "  Skipped. macnvd needs this firmware; run 'macnv runtime "
		                    "install firmware-all' later.\n");
		return r.fail();
	}
	const int rc = r.hooks.install_firmware ? r.hooks.install_firmware(r.paths) : -ENOSYS;
	if (rc != 0) {
		std::fprintf(r.err, "  error: firmware installation failed (exit %d).\n", rc);
		return r.fail();
	}
	const std::vector<DoctorCheck> after = r.checks();
	const DoctorCheck *fc = find_doctor_check(after, "firmware");
	if (!fc || fc->status != CheckStatus::Pass) {
		std::fprintf(r.err, "  error: %s\n",
		             fc ? fc->detail.c_str() : "firmware still not verified");
		return r.fail();
	}
	r.res.firmware_ready = true;
	std::fprintf(r.out, "  %s\n", fc->detail.c_str());
	return 0;
}

void step_register(SetupRun &r)
{
	if (r.opts.no_register || r.paths.mode != LayoutMode::Installed)
		return;
	if (r.opts.dry_run) {
		std::fprintf(r.out, "  [dry-run] would run: macnv sdk register\n");
		return;
	}
	const int rc = r.hooks.register_sdk ? r.hooks.register_sdk(r.paths) : -ENOSYS;
	if (rc == 0) {
		r.res.sdk_registered = true;
		std::fprintf(r.out, "  Registered SDK discovery (~/.config/macnv/sdk.json).\n");
	} else {
		std::fprintf(r.err, "  warning: SDK registration returned %d.\n", rc);
		std::fprintf(r.err, "  -> Run 'macnv sdk register' later.\n");
	}
}

int step_service(SetupRun &r)
{
	std::fprintf(r.out, "\n[5/5] Registering the SDK and configuring macnvd...\n");
	step_register(r);

	struct macnv_telemetry_resp t = {};
	auto &query = r.hooks.doctor_probes.query_daemon;
	if (query && query(r.sock, &t) == 0) {
		r.res.daemon_running = true;
		std::fprintf(r.out, "  macnvd already running on %s (%s)\n", r.sock.c_str(),
		             format_telemetry_summary(t).c_str());
		std::fprintf(r.out, "\nSetup complete. Run 'macnv status' or 'macnv doctor'.\n");
		return 0;
	}
	if (r.opts.skip_service) {
		std::fprintf(r.out, "  Skipped the background service (--no-service).\n"
		                    "  Start macnvd in the foreground with: macnv daemon\n"
		                    "\nSetup complete.\n");
		return 0;
	}
	if (r.opts.dry_run) {
		std::fprintf(r.out,
		             "  [dry-run] would run: macnv service install --socket %s%s%s\n"
		             "\nDry run complete; nothing was changed.\n",
		             r.sock.c_str(), r.opts.device_spec.empty() ? "" : " --device ",
		             r.opts.device_spec.c_str());
		return 0;
	}
	if (!r.may_act()) {
		std::fprintf(r.out, "  Non-interactive: skipped the LaunchAgent install.\n"
		                    "  Run 'macnv service install' (or 'macnv setup --yes'),\n"
		                    "  or 'macnv daemon' to run macnvd in the foreground.\n");
		return 0;
	}
	if (!r.ask("  Install and start the com.macnv.macnvd LaunchAgent (starts at login)?",
	           true)) {
		std::fprintf(r.out, "  Skipped. Run 'macnv service install' later.\n");
		return 0;
	}
	const int rc = r.hooks.install_service
	                       ? r.hooks.install_service(r.paths, r.sock, r.opts.device_spec)
	                       : -ENOSYS;
	if (rc != 0) {
		std::fprintf(
			r.err,
			"  error: cannot install the com.macnv.macnvd LaunchAgent (exit %d).\n",
			rc);
		return r.fail();
	}
	r.res.service_installed = true;

	const uint32_t max_wait = r.res.egpu_detected
	                                  ? r.opts.daemon_wait_secs
	                                  : std::min<uint32_t>(r.opts.daemon_wait_secs, 2u);
	for (uint32_t elapsed = 0u; elapsed <= max_wait; ++elapsed) {
		std::memset(&t, 0, sizeof(t));
		if (query && query(r.sock, &t) == 0) {
			r.res.daemon_running = true;
			break;
		}
		if (elapsed < max_wait && r.hooks.sleep_secs)
			r.hooks.sleep_secs(1u);
	}
	if (r.res.daemon_running) {
		std::fprintf(r.out,
		             "  macnvd live on %s (%s)\n"
		             "\nSetup complete! Try:\n"
		             "  macnv status\n"
		             "  macnv exec cuda -- <your CUDA app>\n"
		             "  macnv app install llama\n",
		             r.sock.c_str(), format_telemetry_summary(t).c_str());
		return 0;
	}
	if (!r.res.egpu_detected) {
		std::fprintf(r.out, "  com.macnv.macnvd LaunchAgent installed.\n"
		                    "  Connect the Thunderbolt NVIDIA GPU enclosure, then run\n"
		                    "  'macnv status' (or 'macnv logs -f').\n");
		return 0;
	}
	std::fprintf(r.err,
	             "  warning: com.macnv.macnvd is installed but did not answer on %s\n"
	             "  within %us.\n"
	             "  -> Inspect it with 'macnv logs -n 50' and 'macnv doctor'.\n",
	             r.sock.c_str(), max_wait);
	return r.fail();
}

} /* namespace */

int parse_setup_args(const std::vector<std::string> &args, SetupOptions &opts, std::string &err)
{
	err.clear();
	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		auto need_value = [&](std::string &dst) -> bool {
			if (i + 1u >= args.size() || args[i + 1u].empty()) {
				err = a + " requires a value";
				return false;
			}
			dst = args[++i];
			return true;
		};
		if (a == "-h" || a == "--help") {
			opts.show_help = true;
			return 0;
		} else if (a == "-y" || a == "--yes") {
			opts.assume_yes = true;
		} else if (a == "--non-interactive") {
			opts.non_interactive = true;
		} else if (a == "--dry-run") {
			opts.dry_run = true;
		} else if (a == "--no-service" || a == "--skip-service") {
			opts.skip_service = true;
		} else if (a == "--skip-firmware") {
			opts.skip_firmware = true;
		} else if (a == "--skip-tinygpu") {
			opts.skip_tinygpu = true;
		} else if (a == "--no-register") {
			opts.no_register = true;
		} else if (a == "--no-wait") {
			opts.no_wait = true;
		} else if (a == "--wait-secs") {
			std::string v;
			if (!need_value(v))
				return -EINVAL;
			if (!parse_u32_bounded(v, 3600u, opts.wait_secs)) {
				err = "invalid --wait-secs value '" + v + "' (expected 0..3600)";
				return -EINVAL;
			}
		} else if (a == "--socket") {
			if (!need_value(opts.socket_path))
				return -EINVAL;
		} else if (a == "--device") {
			if (!need_value(opts.device_spec))
				return -EINVAL;
			if (!valid_device_spec(opts.device_spec)) {
				err = "invalid --device value '" + opts.device_spec +
				      "' (expected auto, index:N, or pci:10de:XXXX)";
				return -EINVAL;
			}
		} else {
			err = "unknown option: " + a;
			return -EINVAL;
		}
	}
	return 0;
}

SetupHooks make_default_setup_hooks()
{
	SetupHooks h;
	h.doctor_probes = make_default_doctor_probes();
	h.is_stdin_tty = []() { return ::isatty(STDIN_FILENO) != 0; };
	h.confirm = default_confirm;
	h.install_tinygpu = [](const InstallPaths &paths) {
		return cmd_runtime(paths, {"install", "tinygpu"});
	};
	h.activate_tinygpu_dext = [](const std::string &app_bin) {
		return run_cmd_inherit({app_bin, "install"});
	};
	h.open_driver_ext_settings = []() {
		return run_cmd_inherit({"/usr/bin/open", kDriverExtSettingsUrl});
	};
	h.install_firmware = [](const InstallPaths &paths) {
		return cmd_runtime(paths, {"install", "firmware-all"});
	};
	h.register_sdk = [](const InstallPaths &paths) {
		const auto result = register_sdk(paths, {}, make_default_sdk_registration_env());
		std::fprintf(result.exit_code ? stderr : stdout, "  %s\n", result.message.c_str());
		return result.exit_code;
	};
	h.install_service = [](const InstallPaths &paths, const std::string &sock,
	                       const std::string &device) {
		std::vector<std::string> argv = {"install", "--socket", sock};
		if (!device.empty()) {
			argv.push_back("--device");
			argv.push_back(device);
		}
		return cmd_service(paths, argv);
	};
	h.sleep_secs = [](uint32_t secs) {
		if (secs > 0u)
			::sleep(secs);
	};
	return h;
}

SetupResult run_setup(const InstallPaths &paths, const SetupOptions &opts, const SetupHooks &hooks)
{
	SetupRun r{paths,
	           opts,
	           hooks,
	           hooks.out ? hooks.out : stdout,
	           hooks.err ? hooks.err : stderr,
	           opts.socket_path.empty() ? default_socket_path() : opts.socket_path,
	           !opts.non_interactive && !opts.dry_run && hooks.is_stdin_tty &&
	                   hooks.is_stdin_tty(),
	           SetupResult{}};

	std::fprintf(r.out, "macnv setup: NVIDIA eGPU onboarding (SIP stays enabled)%s\n",
	             opts.dry_run ? " [dry run]" : "");

	const std::vector<DoctorCheck> initial = r.checks();
	if (step_host(r, initial) != 0 || step_tinygpu(r) != 0)
		return r.res;
	/* TinyGPU activation can change what PCIe and the firmware search report. */
	const std::vector<DoctorCheck> current = r.tinygpu_changed ? r.checks() : initial;
	step_gpu(r, current);
	if (step_firmware(r, current) != 0)
		return r.res;
	(void)step_service(r);
	return r.res;
}

int cmd_setup(const InstallPaths &paths, const std::vector<std::string> &args)
{
	SetupOptions opts;
	std::string err;
	if (parse_setup_args(args, opts, err) != 0) {
		std::fprintf(stderr, "macnv setup: %s\n", err.c_str());
		print_setup_usage(stderr);
		return 2;
	}
	if (opts.show_help) {
		print_setup_usage(stdout);
		return 0;
	}
	return run_setup(paths, opts, make_default_setup_hooks()).exit_code;
}

} /* namespace macnv::cli */
