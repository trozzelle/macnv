/*
 * macnv CLI: src/cli/macnv_main.cpp
 *
 * Unified entrypoint (`macnv <command> [args...]`) for the zero-SIP NVIDIA eGPU
 * userspace driver, its CUDA SDK, and the opt-in app recipes.
 */

#include "cli/macnv_app.h"
#include "cli/macnv_daemon_check.h"
#include "cli/macnv_doctor.h"
#include "cli/macnv_gpu.h"
#include "cli/macnv_nvcc.h"
#include "cli/macnv_paths.h"
#include "cli/macnv_power.h"
#include "cli/macnv_runtime.h"
#include "cli/macnv_sdk.h"
#include "cli/macnv_service.h"
#include "cli/macnv_setup.h"
#include "cli/macnv_uninstall.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace macnv::cli
{
namespace
{

void print_usage(FILE *out)
{
	std::fprintf(out,
	             "macnv: userspace NVIDIA eGPU driver, CUDA SDK, and app recipes for macOS\n"
	             "\n"
	             "Usage: macnv <command> [args...]\n"
	             "\n"
	             "Daemon and hardware:\n"
	             "  setup     [options]               Guided first-run setup\n"
	             "  uninstall [options]               Remove macnv (.pkg, Homebrew, prefix)\n"
	             "  daemon    [macnvd options...]     Run macnvd in the foreground\n"
	             "  status    [--json] [--watch [SEC]] [--socket PATH]\n"
	             "                                    Live GPU telemetry (alias: stat)\n"
	             "  doctor    [--json] [--socket PATH]\n"
	             "                                    Check the host, GPU, firmware, SDK\n"
	             "  power     [show|set|reset] ...    Show or change power limit and fan\n"
	             "  gpu       <status|run|submit|...> Share the Apple GPU and NVIDIA GPU\n"
	             "  service   <install|status|...>    Manage the com.macnv.* LaunchAgents\n"
	             "  logs      [macnvd|llama-server|all] [-n N] [-f]\n"
	             "                                    Show or follow service logs\n"
	             "\n"
	             "Runtimes and SDK:\n"
	             "  runtime   <list|install|remove>   Optional runtime components\n"
	             "  nvcc      [args...]               Compile CUDA code with macnv-nvcc\n"
	             "  exec      <cuda|nv|metal|vulkan> -- <cmd...>\n"
	             "                                    Run a command in the runtime env\n"
	             "  sdk       <prefix|env|info|register|unregister>\n"
	             "                                    SDK paths and sdk.json discovery\n"
	             "\n"
	             "Apps:\n"
	             "  app       <list|install|run|serve|bench|bottle|remove> [llama|sd|gaming]\n"
	             "  gaming    <install|bottle|run|bench> [args...]\n"
	             "                                    Shortcut for the gaming recipe "
	             "(Wine/CrossOver\n"
	             "                                    with DXVK and vkd3d-proton on the NVIDIA "
	             "GPU)\n"
	             "\n"
	             "Info:\n"
	             "  version   [--json]                Version, build ID, and prefix\n"
	             "\n"
	             "Run 'macnv <command> --help' for command options.\n"
	             "Exit status: 0 success, 1 failure, 2 usage error.\n");
}

int exec_binary(const std::string &bin_path, const std::vector<std::string> &args)
{
	if (::access(bin_path.c_str(), X_OK) != 0) {
		std::fprintf(stderr, "macnv: executable not found or not executable: %s\n",
		             bin_path.c_str());
		return 127;
	}
	std::vector<char *> cargv;
	cargv.reserve(args.size() + 2u);
	cargv.push_back(const_cast<char *>(bin_path.c_str()));
	for (const auto &a : args)
		cargv.push_back(const_cast<char *>(a.c_str()));
	cargv.push_back(nullptr);
	std::fflush(stdout);
	::execv(bin_path.c_str(), cargv.data());
	std::fprintf(stderr, "macnv: cannot run %s: %s\n", bin_path.c_str(), std::strerror(errno));
	return 127;
}

/*
 * `macnv status`: forward to macnv-stat. A plain status request (only --socket) first probes
 * macnvd so an unreachable daemon yields the offline diagnosis and exit status 1, which the
 * com.macnv.llama-server LaunchAgent relies on while it waits for macnvd.
 */
int cmd_status(const InstallPaths &paths, const std::vector<std::string> &args)
{
	const std::string stat_bin = (paths.mode == LayoutMode::Installed)
	                                     ? paths.bin_dir + "/macnv-stat"
	                                     : find_libexec_binary(paths, "macnv-stat");
	std::string sock = default_socket_path();
	bool plain = true;
	for (size_t i = 0u; i < args.size() && plain; ++i) {
		if (args[i] == "--socket" && i + 1u < args.size())
			sock = args[++i];
		else if (args[i].rfind("--socket=", 0u) == 0u)
			sock = args[i].substr(9u);
		else
			plain = false;
	}
	if (plain) {
		const int rc = probe_macnvd(sock, nullptr);
		if (rc != 0) {
			const std::string msg = describe_daemon_offline(sock, rc);
			std::fwrite(msg.data(), 1u, msg.size(), stderr);
			return 1;
		}
	}
	return exec_binary(stat_bin, args);
}

} /* namespace */

int run_cli(int argc, char **argv)
{
	const InstallPaths paths = resolve_current_install_paths();
	if (argc < 2) {
		print_usage(stdout);
		return 0;
	}
	const std::string cmd = argv[1];
	const std::vector<std::string> args(argv + 2, argv + argc);

	if (cmd == "-h" || cmd == "--help" || cmd == "help") {
		print_usage(stdout);
		return 0;
	}
	if (cmd == "-V" || cmd == "--version" || cmd == "version")
		return cmd_version(paths, args);
	if (cmd == "setup")
		return cmd_setup(paths, args);
	if (cmd == "uninstall")
		return cmd_uninstall(paths, args);
	if (cmd == "daemon")
		return exec_binary(find_libexec_binary(paths, "macnvd"), args);
	if (cmd == "status" || cmd == "stat")
		return cmd_status(paths, args);
	if (cmd == "doctor")
		return cmd_doctor(paths, args);
	if (cmd == "power")
		return cmd_power(paths, args);
	if (cmd == "gpu")
		return cmd_gpu(paths, args);
	if (cmd == "service")
		return cmd_service(paths, args);
	if (cmd == "logs")
		return cmd_logs(paths, args);
	if (cmd == "runtime")
		return cmd_runtime(paths, args);
	if (cmd == "nvcc")
		return cmd_nvcc(paths, args);
	if (cmd == "exec")
		return cmd_exec(paths, args);
	if (cmd == "sdk")
		return cmd_sdk(paths, args);
	if (cmd == "app")
		return cmd_app(paths, args);
	if (cmd == "gaming")
		return cmd_gaming(paths, args);

	std::fprintf(stderr, "macnv: unknown command '%s' (run 'macnv --help')\n", cmd.c_str());
	return 2;
}

} /* namespace macnv::cli */

int main(int argc, char **argv)
{
	return macnv::cli::run_cli(argc, argv);
}
