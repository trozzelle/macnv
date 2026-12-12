/*
 * macnv CLI: src/cli/macnv_gpu.h
 *
 * Zero-daemon multi-device GPU scheduler CLI (`macnv gpu <subcommand>`):
 * status, run, submit, wait, logs, cancel, queue, pause, resume, clean, and
 * the internal detached worker (`__worker`).
 */
#ifndef MACNV_CLI_GPU_H
#define MACNV_CLI_GPU_H

#include "macnv/wire.h"
#include "cli/macnv_paths.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace macnv::cli
{

/* Injectable platform operations for deterministic multi-process testing. */
struct GpuPlatformOps {
	/* Liveness plus PID identity: see GpuPidAliveFn / gpu_pid_identity_alive. */
	std::function<bool(int64_t pid, int64_t start_us)> is_pid_alive;
	std::function<int(const std::string &sock_path, struct macnv_telemetry_resp *)>
		probe_daemon;
	std::function<std::vector<std::string>()> list_running_servers;
	std::function<int(const std::string &label)> stop_service;
	std::function<int(const std::string &label)> start_service;
	std::function<int64_t()> now_sec;
	std::function<void(uint32_t ms)> sleep_ms;
	/* When true, `submit` runs the detached worker loop in the double-forked
	 * child with this GpuPlatformOps instead of execv(self_exe, "__worker"). */
	bool use_in_process_worker_fork = false;
	/* When true, sync `run` re-raises SIGINT/SIGTERM after cleanup so calling
	 * shell loops abort cleanly. */
	bool reraise_on_signal = true;
};

/* Default production platform ops (PID identity checks, probe_macnvd, macOS launchctl). */
GpuPlatformOps default_gpu_platform_ops();

/* Default scheduler state directory ($MACNV_GPU_STATE_DIR, else user_state_dir() + "/gpu"). */
std::string default_gpu_state_dir();

/* Top-level `macnv gpu <subcmd> ...` CLI handlers. */
int cmd_gpu(const InstallPaths &paths, const std::vector<std::string> &args);
int cmd_gpu_with_ops(const InstallPaths &paths, const std::vector<std::string> &args,
                     const GpuPlatformOps &ops);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_GPU_H */
