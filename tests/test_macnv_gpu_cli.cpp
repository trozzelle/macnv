/*
 * macnv CLI multi-process integration tests: tests/test_macnv_gpu_cli.cpp
 *
 * GPU-free verification of `macnv gpu` through cmd_gpu_with_ops: concurrent
 * Metal + CUDA overlap, strict FIFO `both` reservation, sync `run`
 * stdin/env/exit-code/--no-wait/--timeout, SIGINT and SIGHUP process-group
 * cleanup, async `submit`/`wait`/`logs`/`cancel`/`queue`/`clean`, `pause`/`resume`
 * isolation, device aliases (cuda, nv, both, all), fake macnvd telemetry,
 * com.macnv.llama-server auto-yield and restore across bursts, crashed-worker
 * recovery, and symlinked state-directory rejection.
 */

#include "cli/json.h"
#include "cli/macnv_gpu.h"
#include "cli/macnv_gpu_state.h"
#include "cli/macnv_paths.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <util.h>
#include <vector>

using namespace macnv::cli;

/* Always evaluated (side effects included) and fatal on failure. */
#define REQUIRE(cond)                                                                              \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			std::abort();                                                              \
		}                                                                                  \
	} while (0)

namespace
{

constexpr const char *kLlamaLabel = "com.macnv.llama-server";
constexpr const char *kTmpPrefix = "/tmp/macnv_gpucli_";

std::string make_temp_dir(const char *tag)
{
	std::string tmpl = std::string(kTmpPrefix) + tag + "_XXXXXX";
	REQUIRE(::mkdtemp(tmpl.data()) != nullptr);
	return tmpl;
}

void rm_rf(const std::string &path)
{
	if (path.rfind(kTmpPrefix, 0u) != 0u)
		return;
	const std::string cmd = "rm -rf '" + path + "'";
	const int rc = std::system(cmd.c_str());
	(void)rc;
}

bool file_exists(const std::string &path)
{
	struct stat st = {};
	return ::stat(path.c_str(), &st) == 0;
}

std::string read_file_text(const std::string &path)
{
	std::ifstream ifs(path);
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

void write_file_text(const std::string &path, const std::string &content)
{
	std::ofstream ofs(path, std::ios::out | std::ios::trunc);
	REQUIRE(ofs.is_open());
	ofs << content;
}

bool wait_for_file(const std::string &path, int max_ms = 5000)
{
	for (int elapsed = 0; elapsed < max_ms; elapsed += 20) {
		if (file_exists(path))
			return true;
		::usleep(20000);
	}
	return file_exists(path);
}

bool wait_for_pid_dead(pid_t pid, int max_ms = 5000)
{
	for (int elapsed = 0; elapsed < max_ms; elapsed += 20) {
		if (::kill(pid, 0) != 0 && errno == ESRCH)
			return true;
		::usleep(20000);
	}
	return ::kill(pid, 0) != 0 && errno == ESRCH;
}

std::string trim_newlines(std::string s)
{
	while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
		s.pop_back();
	return s;
}

pid_t read_pid_file(const std::string &path)
{
	return static_cast<pid_t>(
		std::strtol(trim_newlines(read_file_text(path)).c_str(), nullptr, 10));
}

std::vector<std::string> read_lines_locked(const std::string &path)
{
	std::vector<std::string> out;
	std::ifstream ifs(path);
	std::string line;
	while (std::getline(ifs, line)) {
		if (!line.empty())
			out.push_back(line);
	}
	return out;
}

void write_lines(const std::string &path, const std::vector<std::string> &lines)
{
	std::ofstream ofs(path, std::ios::out | std::ios::trunc);
	for (const auto &l : lines)
		ofs << l << "\n";
}

/* File-backed fake LaunchAgent manager and macnvd shared across forked processes. */
struct FakeServiceFixture {
	std::string dir;
	std::string running_file;
	std::string events_file;
	std::string lock_file;

	explicit FakeServiceFixture(const std::string &root)
	    : dir(root + "/fake_svc"), running_file(dir + "/running.txt"),
	      events_file(dir + "/events.log"), lock_file(dir + "/svc.lock")
	{
		REQUIRE(::mkdir(dir.c_str(), 0700) == 0);
		write_file_text(running_file, "");
		write_file_text(events_file, "");
	}

	void set_running(const std::vector<std::string> &labels) const
	{
		write_lines(running_file, labels);
	}

	std::vector<std::string> read_events() const
	{
		return read_lines_locked(events_file);
	}

	GpuPlatformOps make_ops() const
	{
		GpuPlatformOps ops = default_gpu_platform_ops();
		ops.use_in_process_worker_fork = true;
		ops.reraise_on_signal = true;

		const std::string rf = running_file;
		const std::string ef = events_file;
		const std::string lf = lock_file;

		auto with_svc_lock = [lf](auto &&fn) {
			const int fd = ::open(lf.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
			REQUIRE(fd >= 0);
			while (::flock(fd, LOCK_EX) != 0 && errno == EINTR) {}
			fn();
			(void)::flock(fd, LOCK_UN);
			::close(fd);
		};
		auto log_event = [ef](const std::string &line) {
			std::ofstream ofs(ef, std::ios::out | std::ios::app);
			ofs << line << "\n";
		};

		ops.list_running_servers = [rf, with_svc_lock]() {
			std::vector<std::string> out;
			with_svc_lock([&]() { out = read_lines_locked(rf); });
			return out;
		};
		ops.stop_service = [rf, with_svc_lock, log_event](const std::string &label) {
			with_svc_lock([&]() {
				std::vector<std::string> next;
				for (const auto &s : read_lines_locked(rf)) {
					if (s != label)
						next.push_back(s);
				}
				write_lines(rf, next);
				log_event("STOP " + label);
			});
			return 0;
		};
		ops.start_service = [rf, with_svc_lock, log_event](const std::string &label) {
			with_svc_lock([&]() {
				std::vector<std::string> cur = read_lines_locked(rf);
				bool present = false;
				for (const auto &s : cur)
					present = present || s == label;
				if (!present)
					cur.push_back(label);
				write_lines(rf, cur);
				log_event("START " + label);
			});
			return 0;
		};
		ops.probe_daemon = [rf, with_svc_lock](const std::string &,
		                                       struct macnv_telemetry_resp *out) {
			if (out) {
				std::memset(out, 0, sizeof(*out));
				out->pci_vendor_id = 0x10de;
				out->pci_device_id = 0x2204;
				std::snprintf(out->gpu_name, sizeof(out->gpu_name),
				              "NVIDIA GeForce RTX 3090");
				std::snprintf(out->sm_arch, sizeof(out->sm_arch), "sm_86");
				out->sensor_valid_mask =
					MACNV_SENSOR_VRAM_VALID | MACNV_SENSOR_TEMP_VALID |
					MACNV_SENSOR_BUSY_VALID | MACNV_SENSOR_POWER_VALID;
				out->vram_total_bytes = 24ULL << 30;
				out->vram_free_bytes = 20ULL << 30;
				out->gpu_temp_mc = 41500;
				out->gpu_busy_pct = 12u;
				out->gpu_power_mw = 55000u;
				std::vector<std::string> cur;
				with_svc_lock([&]() { cur = read_lines_locked(rf); });
				out->active_clients = static_cast<uint32_t>(cur.size());
			}
			return 0;
		};
		return ops;
	}
};

struct CapturedCmd {
	int exit_code = -1;
	int term_sig = 0;
	std::string stdout_str;
};

/* Fork a child running cmd_gpu_with_ops, feeding stdin_data and capturing stdout. */
CapturedCmd run_gpu_captured(const std::vector<std::string> &args, const GpuPlatformOps &ops,
                             const std::string &stdin_data = "")
{
	int out_pipe[2] = {-1, -1};
	int in_pipe[2] = {-1, -1};
	REQUIRE(::pipe(out_pipe) == 0);
	REQUIRE(::pipe(in_pipe) == 0);

	std::fflush(stdout);
	std::fflush(stderr);
	const pid_t pid = ::fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		::close(out_pipe[0]);
		::close(in_pipe[1]);
		::dup2(out_pipe[1], STDOUT_FILENO);
		::dup2(in_pipe[0], STDIN_FILENO);
		::close(out_pipe[1]);
		::close(in_pipe[0]);
		const int rc = cmd_gpu_with_ops(InstallPaths{}, args, ops);
		std::fflush(stdout);
		std::fflush(stderr);
		_exit(rc);
	}

	::close(out_pipe[1]);
	::close(in_pipe[0]);
	size_t off = 0u;
	while (off < stdin_data.size()) {
		const ssize_t n =
			::write(in_pipe[1], stdin_data.data() + off, stdin_data.size() - off);
		if (n > 0)
			off += static_cast<size_t>(n);
		else if (!(n < 0 && errno == EINTR))
			break;
	}
	::close(in_pipe[1]);

	CapturedCmd res;
	char buf[4096];
	for (;;) {
		const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
		if (n > 0)
			res.stdout_str.append(buf, static_cast<size_t>(n));
		else if (!(n < 0 && errno == EINTR))
			break;
	}
	::close(out_pipe[0]);

	int ws = 0;
	while (::waitpid(pid, &ws, 0) < 0 && errno == EINTR) {}
	if (WIFEXITED(ws))
		res.exit_code = WEXITSTATUS(ws);
	else if (WIFSIGNALED(ws))
		res.term_sig = WTERMSIG(ws);
	return res;
}

JsonValue parse_json_or_die(const std::string &text)
{
	JsonValue v;
	std::string err;
	if (json_parse(text, v, &err) != 0) {
		std::fprintf(stderr, "JSON parse failed (%s): %s\n", err.c_str(), text.c_str());
		std::abort();
	}
	return v;
}

std::string submit_id(const std::vector<std::string> &args, const GpuPlatformOps &ops)
{
	const CapturedCmd s = run_gpu_captured(args, ops);
	REQUIRE(s.exit_code == 0);
	const std::string id = trim_newlines(s.stdout_str);
	REQUIRE(is_valid_gpu_job_id(id));
	return id;
}

int wait_job(const std::string &id, const std::string &state_dir, const GpuPlatformOps &ops)
{
	return run_gpu_captured({"wait", id, "--timeout", "10", "--state-dir", state_dir}, ops)
	        .exit_code;
}

/* Poll state.json until the single active job has a child process group. */
GpuSchedState wait_for_active_child(const std::string &state_dir)
{
	GpuSchedState cur;
	std::string err;
	for (int i = 0; i < 100; ++i) {
		REQUIRE(load_gpu_sched_state_file(state_dir + "/state.json", cur, err) == 0);
		if (!cur.active.empty() && cur.active[0].child_pgid > 0)
			break;
		::usleep(20000);
	}
	REQUIRE(cur.active.size() == 1u);
	return cur;
}

/* ------------------------------------------------------------------------- */

void test_help_and_device_aliases()
{
	const std::string root = make_temp_dir("help");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	const GpuPlatformOps ops = svc.make_ops();

	const CapturedCmd help = run_gpu_captured({"--help"}, ops);
	REQUIRE(help.exit_code == 0);
	REQUIRE(help.stdout_str.find("Usage: macnv gpu") != std::string::npos);
	REQUIRE(run_gpu_captured({"frobnicate"}, ops).exit_code == 2);

	uint32_t mask = 0u;
	std::string err;
	REQUIRE(parse_gpu_device_spec("cuda", mask, err) == 0 && mask == kGpuDevCuda);
	REQUIRE(parse_gpu_device_spec("nv", mask, err) == 0 && mask == kGpuDevCuda);
	REQUIRE(parse_gpu_device_spec("both", mask, err) == 0 && mask == kGpuDevBoth);
	REQUIRE(parse_gpu_device_spec("all", mask, err) == 0 && mask == kGpuDevBoth);
	REQUIRE(parse_gpu_device_spec("metal,nv", mask, err) == 0 && mask == kGpuDevBoth);
	REQUIRE(parse_gpu_device_spec("r9700", mask, err) != 0);

	/* Every alias runs, and the child sees the canonical device list. */
	const struct {
		const char *spec;
		const char *expect;
	} cases[] = {
		{"nv", "DEV=cuda\n"},         {"cuda", "DEV=cuda\n"},   {"all", "DEV=metal,cuda\n"},
		{"both", "DEV=metal,cuda\n"}, {"metal", "DEV=metal\n"},
	};
	for (const auto &c : cases) {
		const CapturedCmd r = run_gpu_captured(
			{"run", "--device", c.spec, "--no-yield", "--state-dir", state_dir, "--",
		         "/bin/sh", "-c", "printf 'DEV=%s\\n' \"$MACNV_GPU_DEVICES\""},
			ops);
		REQUIRE(r.exit_code == 0);
		REQUIRE(r.stdout_str == c.expect);
	}
	REQUIRE(run_gpu_captured({"run", "--device", "r9700", "--state-dir", state_dir, "--",
	                          "/usr/bin/true"},
	                         ops)
	                .exit_code == 2);
	REQUIRE(run_gpu_captured({"run", "--device", "cuda", "--state-dir", state_dir}, ops)
	                .exit_code == 2);

	rm_rf(root);
	std::printf("  [PASS] help_and_device_aliases\n");
}

void test_concurrent_metal_and_cuda_overlap()
{
	const std::string root = make_temp_dir("overlap");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	const GpuPlatformOps ops = svc.make_ops();

	const std::string m_flag = root + "/metal.started";
	const std::string c_flag = root + "/cuda.started";
	/* Each job exits 0 only if it sees the other job's flag, i.e. they overlap. */
	const std::string m_cmd = "touch '" + m_flag + "'; i=0; while [ ! -f '" + c_flag +
	                          "' ] && [ $i -lt 150 ]; do sleep 0.02; i=$((i+1)); done; "
	                          "test -f '" +
	                          c_flag + "'";
	const std::string c_cmd = "touch '" + c_flag + "'; i=0; while [ ! -f '" + m_flag +
	                          "' ] && [ $i -lt 150 ]; do sleep 0.02; i=$((i+1)); done; "
	                          "test -f '" +
	                          m_flag + "'";

	const std::string id1 = submit_id({"submit", "--device", "metal", "--state-dir", state_dir,
	                                   "--", "/bin/sh", "-c", m_cmd},
	                                  ops);
	const std::string id2 = submit_id({"submit", "--device", "nv", "--state-dir", state_dir,
	                                   "--", "/bin/sh", "-c", c_cmd},
	                                  ops);
	REQUIRE(wait_job(id1, state_dir, ops) == 0);
	REQUIRE(wait_job(id2, state_dir, ops) == 0);

	rm_rf(root);
	std::printf("  [PASS] concurrent_metal_and_cuda_overlap\n");
}

void test_strict_fifo_both_reservation_and_queue()
{
	const std::string root = make_temp_dir("fifo_both");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	const GpuPlatformOps ops = svc.make_ops();

	const std::string j1_started = root + "/j1.started";
	const std::string j1_release = root + "/j1.release";
	const std::string order_log = root + "/order.log";

	const std::string cmd1 = "echo j1_start >> '" + order_log + "'; touch '" + j1_started +
	                         "'; while [ ! -f '" + j1_release +
	                         "' ]; do sleep 0.02; done; echo j1_end >> '" + order_log + "'";
	const std::string cmd2 = "echo j2_start >> '" + order_log +
	                         "'; sleep 0.05; echo j2_end >> '" + order_log + "'";
	const std::string cmd3 =
		"echo j3_start >> '" + order_log + "'; echo j3_end >> '" + order_log + "'";

	const std::string id1 = submit_id({"submit", "--device", "cuda", "--label", "j1",
	                                   "--state-dir", state_dir, "--", "/bin/sh", "-c", cmd1},
	                                  ops);
	REQUIRE(wait_for_file(j1_started));
	/* `both` (j2) and then `metal` (j3) queue up while j1 holds the CUDA GPU. */
	const std::string id2 = submit_id({"submit", "--device", "both", "--label", "j2",
	                                   "--state-dir", state_dir, "--", "/bin/sh", "-c", cmd2},
	                                  ops);
	const std::string id3 = submit_id({"submit", "--device", "metal", "--label", "j3",
	                                   "--state-dir", state_dir, "--", "/bin/sh", "-c", cmd3},
	                                  ops);

	::usleep(120000);
	const CapturedCmd st =
		run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	REQUIRE(st.exit_code == 0);
	JsonValue sj = parse_json_or_die(st.stdout_str);
	REQUIRE(sj["devices"]["cuda"]["state"].as_string() == "busy");
	REQUIRE(sj["devices"]["cuda"]["active_job"].as_string() == id1);
	REQUIRE(sj["devices"]["metal"]["state"].as_string() == "reserved");
	REQUIRE(sj["devices"]["metal"]["reserved_by"].as_string() == id2);

	const CapturedCmd q = run_gpu_captured({"queue", "--json", "--state-dir", state_dir}, ops);
	REQUIRE(q.exit_code == 0);
	JsonValue qj = parse_json_or_die(q.stdout_str);
	REQUIRE(qj["active"].as_array().size() == 1u);
	REQUIRE(qj["queue"].as_array().size() == 2u);
	REQUIRE(qj["queue"].as_array()[0]["id"].as_string() == id2);
	REQUIRE(qj["queue"].as_array()[0]["position"].as_int() == 1);
	REQUIRE(qj["queue"].as_array()[1]["id"].as_string() == id3);

	write_file_text(j1_release, "go\n");
	REQUIRE(wait_job(id1, state_dir, ops) == 0);
	REQUIRE(wait_job(id2, state_dir, ops) == 0);
	REQUIRE(wait_job(id3, state_dir, ops) == 0);
	REQUIRE(read_file_text(order_log) ==
	        "j1_start\nj1_end\nj2_start\nj2_end\nj3_start\nj3_end\n");

	/* clean --keep 1 drops older finished jobs and their logs. */
	const CapturedCmd cl =
		run_gpu_captured({"clean", "--keep", "1", "--json", "--state-dir", state_dir}, ops);
	REQUIRE(cl.exit_code == 0);
	JsonValue cj = parse_json_or_die(cl.stdout_str);
	REQUIRE(cj["removed"].as_array().size() == 2u);
	GpuSchedState after;
	std::string err;
	REQUIRE(load_gpu_sched_state_file(state_dir + "/state.json", after, err) == 0);
	REQUIRE(after.history.size() == 1u);
	REQUIRE(!file_exists(state_dir + "/jobs/" + id1 + ".log"));

	rm_rf(root);
	std::printf("  [PASS] strict_fifo_both_reservation_and_queue\n");
}

void test_sync_run_stdin_exit_env_timeout_nowait()
{
	const std::string root = make_temp_dir("sync_run");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	const GpuPlatformOps ops = svc.make_ops();

	const std::string script =
		"cat; printf 'DEV=%s ID=%s SOCK=%s\\n' "
		"\"$MACNV_GPU_DEVICES\" \"$MACNV_GPU_JOB_ID\" \"$MACNV_SOCKET\"; "
		"exit 7";
	::setenv("MACNV_SOCKET", "/tmp/ambient.sock", 1);
	const CapturedCmd res =
		run_gpu_captured({"run", "--device", "metal", "--socket", "/tmp/selected.sock",
	                          "--state-dir", state_dir, "--", "/bin/sh", "-c", script},
	                         ops, "hello_stdin\n");
	::unsetenv("MACNV_SOCKET");
	REQUIRE(res.exit_code == 7);
	REQUIRE(res.stdout_str.find("hello_stdin\n") != std::string::npos);
	REQUIRE(res.stdout_str.find("DEV=metal ID=job_0001 SOCK=/tmp/selected.sock\n") !=
	        std::string::npos);

	/* Hold Metal with an async job, then check --no-wait and --timeout. */
	const std::string hold_started = root + "/hold.started";
	const std::string hold_release = root + "/hold.release";
	const std::string hold_id = submit_id({"submit", "--device", "metal", "--state-dir",
	                                       state_dir, "--", "/bin/sh", "-c",
	                                       "touch '" + hold_started + "'; while [ ! -f '" +
	                                               hold_release + "' ]; do sleep 0.02; done"},
	                                      ops);
	REQUIRE(wait_for_file(hold_started));
	REQUIRE(run_gpu_captured({"run", "--device", "metal", "--no-wait", "--state-dir", state_dir,
	                          "--", "/bin/echo", "nope"},
	                         ops)
	                .exit_code == 124);
	REQUIRE(run_gpu_captured({"run", "--device", "metal", "--timeout", "1", "--state-dir",
	                          state_dir, "--", "/bin/echo", "nope"},
	                         ops)
	                .exit_code == 124);
	/* The CUDA GPU is independent of the held Metal lease. */
	const CapturedCmd cuda =
		run_gpu_captured({"run", "--device", "cuda", "--no-wait", "--no-yield",
	                          "--state-dir", state_dir, "--", "/bin/echo", "cuda_ok"},
	                         ops);
	REQUIRE(cuda.exit_code == 0 && cuda.stdout_str == "cuda_ok\n");

	write_file_text(hold_release, "done\n");
	REQUIRE(wait_job(hold_id, state_dir, ops) == 0);

	rm_rf(root);
	std::printf("  [PASS] sync_run_stdin_exit_env_timeout_nowait\n");
}

/* `run` killed by sig: its process group dies and the job is recorded as cancelled. */
void check_signal_cleanup(int sig, const char *tag)
{
	const std::string root = make_temp_dir(tag);
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	const GpuPlatformOps ops = svc.make_ops();
	const std::string gpid_file = root + "/grandchild.pid";
	const std::string ready_file = root + "/ready";

	std::fflush(stdout);
	std::fflush(stderr);
	const pid_t child = ::fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		const int rc = cmd_gpu_with_ops(InstallPaths{},
		                                {"run", "--device", "metal", "--state-dir",
		                                 state_dir, "--", "/bin/sh", "-c",
		                                 "sleep 30 & echo $! > '" + gpid_file +
		                                         "'; touch '" + ready_file + "'; wait"},
		                                ops);
		_exit(rc);
	}
	REQUIRE(wait_for_file(ready_file));
	const pid_t gpid = read_pid_file(gpid_file);
	REQUIRE(gpid > 0 && ::kill(gpid, 0) == 0);

	REQUIRE(::kill(child, sig) == 0);
	int ws = 0;
	while (::waitpid(child, &ws, 0) < 0 && errno == EINTR) {}
	REQUIRE(WIFSIGNALED(ws) && WTERMSIG(ws) == sig);
	REQUIRE(wait_for_pid_dead(gpid, 5000));

	const CapturedCmd st =
		run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	REQUIRE(st.exit_code == 0);
	JsonValue sj = parse_json_or_die(st.stdout_str);
	REQUIRE(sj["devices"]["metal"]["state"].as_string() == "idle");
	REQUIRE(sj["active"].as_array().empty());
	REQUIRE(sj["history"].as_array().size() == 1u);
	REQUIRE(sj["history"].as_array()[0]["status"].as_string() == "cancelled");
	rm_rf(root);
}

void test_signal_process_group_cleanup()
{
	check_signal_cleanup(SIGINT, "sigint");
	check_signal_cleanup(SIGHUP, "sighup");
	std::printf("  [PASS] signal_process_group_cleanup\n");
}

void test_async_submit_wait_logs_and_cancel()
{
	const std::string root = make_temp_dir("async_ops");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	const GpuPlatformOps ops = svc.make_ops();

	const std::string j1_started = root + "/j1.started";
	const std::string j1_release = root + "/j1.release";
	const std::string id1 = submit_id({"submit", "--device", "metal", "--label", "logger",
	                                   "--state-dir", state_dir, "--", "/bin/sh", "-c",
	                                   "echo line1; echo line2; echo line3; touch '" +
	                                           j1_started + "'; while [ ! -f '" + j1_release +
	                                           "' ]; do sleep 0.02; done; exit 5"},
	                                  ops);
	REQUIRE(wait_for_file(j1_started));

	/* A queued job is cancelled without ever running. */
	const std::string id2 = submit_id({"submit", "--device", "metal", "--state-dir", state_dir,
	                                   "--", "/bin/echo", "never"},
	                                  ops);
	REQUIRE(run_gpu_captured({"cancel", id2, "--state-dir", state_dir}, ops).exit_code == 0);
	const CapturedCmd w2 =
		run_gpu_captured({"wait", id2, "--json", "--state-dir", state_dir}, ops);
	REQUIRE(w2.exit_code != 0);
	REQUIRE(parse_json_or_die(w2.stdout_str)["status"].as_string() == "cancelled");

	write_file_text(j1_release, "go\n");
	const CapturedCmd w1 = run_gpu_captured(
		{"wait", id1, "--json", "--timeout", "10", "--state-dir", state_dir}, ops);
	REQUIRE(w1.exit_code == 5);
	JsonValue w1j = parse_json_or_die(w1.stdout_str);
	REQUIRE(w1j["status"].as_string() == "failed");
	REQUIRE(w1j["exit_code"].as_int() == 5);

	const CapturedCmd all = run_gpu_captured({"logs", id1, "--state-dir", state_dir}, ops);
	REQUIRE(all.exit_code == 0 && all.stdout_str == "line1\nline2\nline3\n");
	const CapturedCmd tail =
		run_gpu_captured({"logs", id1, "-n", "1", "--state-dir", state_dir}, ops);
	REQUIRE(tail.exit_code == 0 && tail.stdout_str == "line3\n");

	/* A running job is cancelled through its process group. */
	const std::string j3_started = root + "/j3.started";
	const std::string j3_gpid = root + "/j3.gpid";
	const std::string id3 = submit_id(
		{"submit", "--device", "cuda", "--no-yield", "--state-dir", state_dir, "--",
	         "/bin/sh", "-c",
	         "sleep 30 & echo $! > '" + j3_gpid + "'; touch '" + j3_started + "'; wait"},
		ops);
	REQUIRE(wait_for_file(j3_started));
	const pid_t gpid3 = read_pid_file(j3_gpid);
	REQUIRE(gpid3 > 0);
	REQUIRE(run_gpu_captured({"cancel", id3, "--state-dir", state_dir}, ops).exit_code == 0);
	const CapturedCmd w3 = run_gpu_captured(
		{"wait", id3, "--json", "--timeout", "10", "--state-dir", state_dir}, ops);
	REQUIRE(w3.exit_code != 0);
	REQUIRE(parse_json_or_die(w3.stdout_str)["status"].as_string() == "cancelled");
	REQUIRE(wait_for_pid_dead(gpid3, 5000));
	REQUIRE(run_gpu_captured({"wait", "job_9999", "--state-dir", state_dir}, ops).exit_code !=
	        0);
	REQUIRE(run_gpu_captured({"wait", "bogus-id", "--state-dir", state_dir}, ops).exit_code ==
	        2);

	rm_rf(root);
	std::printf("  [PASS] async_submit_wait_logs_and_cancel\n");
}

void test_pause_resume_isolation_and_stop_services()
{
	const std::string root = make_temp_dir("pause_resume");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	svc.set_running({kLlamaLabel});
	const GpuPlatformOps ops = svc.make_ops();
	const std::string stop = std::string("STOP ") + kLlamaLabel;
	const std::string start = std::string("START ") + kLlamaLabel;

	/* Pausing CUDA with --stop-services yields llama-server and holds it. */
	REQUIRE(run_gpu_captured({"pause", "nv", "--reason", "maint", "--stop-services",
	                          "--state-dir", state_dir},
	                         ops)
	                .exit_code == 0);
	auto evs = svc.read_events();
	REQUIRE(evs.size() == 1u && evs[0] == stop);

	const CapturedCmd st =
		run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	JsonValue sj = parse_json_or_die(st.stdout_str);
	REQUIRE(sj["devices"]["cuda"]["state"].as_string() == "paused");
	REQUIRE(sj["devices"]["cuda"]["pause_reason"].as_string() == "maint");

	/* A `both` job waits on the paused CUDA GPU... */
	const std::string id_both = submit_id(
		{"submit", "--device", "both", "--state-dir", state_dir, "--", "/bin/echo", "both"},
		ops);
	/* ...while Metal-only work still runs immediately. */
	const CapturedCmd rm =
		run_gpu_captured({"run", "--device", "metal", "--no-wait", "--state-dir", state_dir,
	                          "--", "/bin/echo", "metal_ok"},
	                         ops);
	REQUIRE(rm.exit_code == 0 && rm.stdout_str == "metal_ok\n");
	REQUIRE(svc.read_events().size() == 1u);

	/* Resume: `both` runs, the queue drains, and llama-server comes back once. */
	REQUIRE(run_gpu_captured({"resume", "cuda", "--state-dir", state_dir}, ops).exit_code == 0);
	REQUIRE(wait_job(id_both, state_dir, ops) == 0);
	evs = svc.read_events();
	REQUIRE(evs.size() == 2u && evs[0] == stop && evs[1] == start);

	rm_rf(root);
	std::printf("  [PASS] pause_resume_isolation_and_stop_services\n");
}

void test_auto_yield_burst_telemetry_and_crash_recovery()
{
	const std::string root = make_temp_dir("yield_burst");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	svc.set_running({kLlamaLabel});
	const GpuPlatformOps ops = svc.make_ops();
	const std::string stop = std::string("STOP ") + kLlamaLabel;
	const std::string start = std::string("START ") + kLlamaLabel;

	const CapturedCmd st0 =
		run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	REQUIRE(st0.exit_code == 0);
	JsonValue s0 = parse_json_or_die(st0.stdout_str);
	REQUIRE(s0["devices"]["cuda"]["macnvd_online"].as_bool());
	REQUIRE(s0["devices"]["cuda"]["gpu_name"].as_string() == "NVIDIA GeForce RTX 3090");
	REQUIRE(s0["devices"]["cuda"]["sm_arch"].as_string() == "sm_86");
	REQUIRE(s0["devices"]["cuda"]["vram_used_bytes"].as_int() ==
	        static_cast<int64_t>(4ULL << 30));
	REQUIRE(s0["devices"]["cuda"]["active_clients"].as_int() == 1);

	/* --no-yield leaves managed services alone. */
	REQUIRE(run_gpu_captured({"run", "--device", "cuda", "--no-yield", "--state-dir", state_dir,
	                          "--", "/usr/bin/true"},
	                         ops)
	                .exit_code == 0);
	REQUIRE(svc.read_events().empty());

	/* A burst of two yielding CUDA jobs: one STOP before the first, one START after the last */
	const std::string b1_started = root + "/b1.started";
	const std::string b1_release = root + "/b1.release";
	const std::string id_b1 = submit_id({"submit", "--device", "cuda", "--state-dir", state_dir,
	                                     "--", "/bin/sh", "-c",
	                                     "touch '" + b1_started + "'; while [ ! -f '" +
	                                             b1_release + "' ]; do sleep 0.02; done"},
	                                    ops);
	REQUIRE(wait_for_file(b1_started));
	const std::string id_b2 = submit_id(
		{"submit", "--device", "nv", "--state-dir", state_dir, "--", "/bin/echo", "b2"},
		ops);
	write_file_text(b1_release, "go\n");
	REQUIRE(wait_job(id_b1, state_dir, ops) == 0);
	REQUIRE(wait_job(id_b2, state_dir, ops) == 0);
	auto evs = svc.read_events();
	REQUIRE(evs.size() == 2u && evs[0] == stop && evs[1] == start);

	/* Crash recovery: SIGKILL a CUDA worker and its job; the next status reaps and restores. */
	const std::string cr_started = root + "/cr.started";
	const std::string id_cr =
		submit_id({"submit", "--device", "cuda", "--state-dir", state_dir, "--", "/bin/sh",
	                   "-c", "touch '" + cr_started + "'; sleep 30"},
	                  ops);
	REQUIRE(wait_for_file(cr_started));
	const GpuSchedState cur = wait_for_active_child(state_dir);
	REQUIRE(cur.active[0].id == id_cr);
	const pid_t wpid = static_cast<pid_t>(cur.active[0].worker_pid);
	const pid_t pgid = static_cast<pid_t>(cur.active[0].child_pgid);
	REQUIRE(wpid > 0 && pgid > 0);
	(void)::kill(-pgid, SIGKILL);
	(void)::kill(wpid, SIGKILL);
	REQUIRE(wait_for_pid_dead(wpid, 5000));

	const CapturedCmd st1 =
		run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	REQUIRE(st1.exit_code == 0);
	JsonValue s1 = parse_json_or_die(st1.stdout_str);
	REQUIRE(s1["devices"]["cuda"]["state"].as_string() == "idle");
	REQUIRE(s1["active"].as_array().empty());
	REQUIRE(s1["yield_state"]["yielded_labels"].as_array().empty());
	evs = svc.read_events();
	REQUIRE(evs.size() == 4u && evs[2] == stop && evs[3] == start);

	rm_rf(root);
	std::printf("  [PASS] auto_yield_burst_telemetry_and_crash_recovery\n");
}

void test_symlink_state_dir_rejected()
{
	const std::string root = make_temp_dir("symlink");
	const std::string target = root + "/real_dir";
	const std::string link = root + "/sym_state";
	REQUIRE(::mkdir(target.c_str(), 0700) == 0);
	REQUIRE(::symlink(target.c_str(), link.c_str()) == 0);
	FakeServiceFixture svc(root);
	const GpuPlatformOps ops = svc.make_ops();

	REQUIRE(run_gpu_captured({"status", "--state-dir", link}, ops).exit_code != 0);
	REQUIRE(run_gpu_captured({"pause", "metal", "--state-dir", link}, ops).exit_code != 0);
	REQUIRE(run_gpu_captured(
			{"run", "--device", "metal", "--state-dir", link, "--", "/usr/bin/true"},
			ops)
	                .exit_code != 0);
	rm_rf(root);
	std::printf("  [PASS] symlink_state_dir_rejected\n");
}

void test_logs_follow_and_log_truncation()
{
	const std::string root = make_temp_dir("logs_follow");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	const GpuPlatformOps ops = svc.make_ops();

	/* A stale job_0001.log from before state.json existed must be truncated by submit. */
	std::string err;
	REQUIRE(ensure_safe_gpu_state_dir(state_dir, err) == 0);
	write_file_text(state_dir + "/jobs/job_0001.log", "STALE_OLD_LINE\n");

	const std::string gate = root + "/gate";
	const std::string id1 = submit_id({"submit", "--device", "metal", "--state-dir", state_dir,
	                                   "--", "/bin/sh", "-c",
	                                   "echo first_line; while [ ! -f '" + gate +
	                                           "' ]; do sleep 0.02; done; echo final_line"},
	                                  ops);
	REQUIRE(id1 == "job_0001");

	int pipefd[2] = {-1, -1};
	REQUIRE(::pipe(pipefd) == 0);
	std::fflush(stdout);
	std::fflush(stderr);
	const pid_t lpid = ::fork();
	REQUIRE(lpid >= 0);
	if (lpid == 0) {
		::close(pipefd[0]);
		::dup2(pipefd[1], STDOUT_FILENO);
		::close(pipefd[1]);
		const int rc = cmd_gpu_with_ops(InstallPaths{},
		                                {"logs", id1, "-f", "--state-dir", state_dir}, ops);
		std::fflush(stdout);
		_exit(rc);
	}
	::close(pipefd[1]);
	::usleep(120000);
	write_file_text(gate, "go\n");

	std::string followed;
	char buf[1024];
	for (;;) {
		const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
		if (n > 0)
			followed.append(buf, static_cast<size_t>(n));
		else if (!(n < 0 && errno == EINTR))
			break;
	}
	::close(pipefd[0]);
	int ws = 0;
	while (::waitpid(lpid, &ws, 0) < 0 && errno == EINTR) {}
	REQUIRE(WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
	REQUIRE(followed == "first_line\nfinal_line\n");

	rm_rf(root);
	std::printf("  [PASS] logs_follow_and_log_truncation\n");
}

void test_cancel_force_and_restore_failure_single_attempt()
{
	const std::string root = make_temp_dir("force_restore");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	svc.set_running({kLlamaLabel});
	GpuPlatformOps ops = svc.make_ops();

	/* A permanently failing LaunchAgent start is attempted once, not on every status. */
	const std::string attempts = root + "/start_attempts.log";
	ops.start_service = [attempts](const std::string &lbl) {
		std::ofstream ofs(attempts, std::ios::out | std::ios::app);
		ofs << lbl << "\n";
		return -EPERM;
	};
	REQUIRE(run_gpu_captured({"run", "--device", "cuda", "--state-dir", state_dir, "--",
	                          "/usr/bin/true"},
	                         ops)
	                .exit_code == 0);
	REQUIRE(run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops).exit_code ==
	        0);
	REQUIRE(run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops).exit_code ==
	        0);
	REQUIRE(read_file_text(attempts) == std::string(kLlamaLabel) + "\n");

	/* cancel --force kills a child that ignores SIGTERM. */
	const std::string ready = root + "/trap.ready";
	const std::string idf =
		submit_id({"submit", "--device", "metal", "--state-dir", state_dir, "--", "/bin/sh",
	                   "-c", "trap '' TERM; touch '" + ready + "'; sleep 30"},
	                  ops);
	REQUIRE(wait_for_file(ready));
	REQUIRE(run_gpu_captured({"cancel", idf, "--force", "--state-dir", state_dir}, ops)
	                .exit_code == 0);
	const CapturedCmd wf = run_gpu_captured(
		{"wait", idf, "--json", "--timeout", "10", "--state-dir", state_dir}, ops);
	REQUIRE(wf.exit_code != 0);
	REQUIRE(parse_json_or_die(wf.stdout_str)["status"].as_string() == "cancelled");

	rm_rf(root);
	std::printf("  [PASS] cancel_force_and_restore_failure_single_attempt\n");
}

void test_worker_killed_retains_lease_while_child_pgid_alive()
{
	const std::string root = make_temp_dir("orphan_pgid");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	svc.set_running({kLlamaLabel});
	const GpuPlatformOps ops = svc.make_ops();

	const std::string ready = root + "/orph.ready";
	const std::string id1 =
		submit_id({"submit", "--device", "cuda", "--state-dir", state_dir, "--", "/bin/sh",
	                   "-c", "touch '" + ready + "'; sleep 30"},
	                  ops);
	REQUIRE(wait_for_file(ready));
	const GpuSchedState cur = wait_for_active_child(state_dir);
	REQUIRE(cur.active[0].id == id1);
	const pid_t wpid = static_cast<pid_t>(cur.active[0].worker_pid);
	const pid_t pgid = static_cast<pid_t>(cur.active[0].child_pgid);

	/* Only the worker dies: the job's process group still owns the GPU. */
	(void)::kill(wpid, SIGKILL);
	REQUIRE(wait_for_pid_dead(wpid, 5000));
	const CapturedCmd mid =
		run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	REQUIRE(mid.exit_code == 0);
	JsonValue mj = parse_json_or_die(mid.stdout_str);
	REQUIRE(mj["devices"]["cuda"]["state"].as_string() == "busy");
	REQUIRE(mj["active"].as_array().size() == 1u);
	REQUIRE(svc.read_events().size() == 1u);

	(void)::kill(-pgid, SIGKILL);
	REQUIRE(wait_for_pid_dead(pgid, 5000));
	const CapturedCmd end =
		run_gpu_captured({"status", "--json", "--state-dir", state_dir}, ops);
	REQUIRE(end.exit_code == 0);
	JsonValue ej = parse_json_or_die(end.stdout_str);
	REQUIRE(ej["devices"]["cuda"]["state"].as_string() == "idle");
	REQUIRE(ej["active"].as_array().empty());
	const auto evs = svc.read_events();
	REQUIRE(evs.size() == 2u && evs[1] == std::string("START ") + kLlamaLabel);

	rm_rf(root);
	std::printf("  [PASS] worker_killed_retains_lease_while_child_pgid_alive\n");
}

void test_detached_worker_sigstop_and_interactive_pty()
{
	const std::string root = make_temp_dir("stop_pty");
	const std::string state_dir = root + "/state";
	FakeServiceFixture svc(root);
	const GpuPlatformOps ops = svc.make_ops();

	/* External SIGSTOP/SIGCONT of a detached job's group must not stall its worker. */
	const std::string ready = root + "/stop.ready";
	const std::string go = root + "/stop.go";
	const std::string id1 = submit_id({"submit", "--device", "metal", "--state-dir", state_dir,
	                                   "--", "/bin/sh", "-c",
	                                   "touch '" + ready + "'; while [ ! -f '" + go +
	                                           "' ]; do sleep 0.02; done; echo resumed_ok"},
	                                  ops);
	REQUIRE(wait_for_file(ready));
	const GpuSchedState cur = wait_for_active_child(state_dir);
	const pid_t pgid = static_cast<pid_t>(cur.active[0].child_pgid);
	REQUIRE(::kill(-pgid, SIGSTOP) == 0);
	::usleep(120000);
	write_file_text(go, "1\n");
	REQUIRE(::kill(-pgid, SIGCONT) == 0);
	REQUIRE(wait_job(id1, state_dir, ops) == 0);
	const CapturedCmd l1 = run_gpu_captured({"logs", id1, "--state-dir", state_dir}, ops);
	REQUIRE(l1.exit_code == 0 && l1.stdout_str == "resumed_ok\n");

	/* An interactive `run` on a PTY hands the terminal over without SIGTTIN/SIGTTOU hangs. */
	int master_fd = -1;
	int slave_fd = -1;
	REQUIRE(::openpty(&master_fd, &slave_fd, nullptr, nullptr, nullptr) == 0);
	std::fflush(stdout);
	std::fflush(stderr);
	const pid_t pty_pid = ::fork();
	REQUIRE(pty_pid >= 0);
	if (pty_pid == 0) {
		::close(master_fd);
		if (::setsid() < 0)
			_exit(90);
		(void)::ioctl(slave_fd, TIOCSCTTY, 0);
		::dup2(slave_fd, STDIN_FILENO);
		::dup2(slave_fd, STDOUT_FILENO);
		::dup2(slave_fd, STDERR_FILENO);
		if (slave_fd > STDERR_FILENO)
			::close(slave_fd);
		const int rc =
			cmd_gpu_with_ops(InstallPaths{},
		                         {"run", "--device", "metal", "--state-dir", state_dir,
		                          "--", "/bin/sh", "-c", "read line; echo TTY_GOT:$line"},
		                         ops);
		std::fflush(stdout);
		_exit(rc);
	}
	::close(slave_fd);
	::usleep(120000);
	const char *msg = "hello_pty\n";
	REQUIRE(::write(master_fd, msg, std::strlen(msg)) ==
	        static_cast<ssize_t>(std::strlen(msg)));

	std::string pty_out;
	char buf[1024];
	int ws = 0;
	const int flags = ::fcntl(master_fd, F_GETFL, 0);
	(void)::fcntl(master_fd, F_SETFL, flags | O_NONBLOCK);
	bool exited = false;
	for (int i = 0; i < 250; ++i) {
		const ssize_t n = ::read(master_fd, buf, sizeof(buf));
		if (n > 0)
			pty_out.append(buf, static_cast<size_t>(n));
		if (!exited && ::waitpid(pty_pid, &ws, WNOHANG) == pty_pid)
			exited = true;
		if (exited && n <= 0)
			break;
		::usleep(20000);
	}
	::close(master_fd);
	if (!exited) {
		while (::waitpid(pty_pid, &ws, 0) < 0 && errno == EINTR) {}
	}
	REQUIRE(WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
	REQUIRE(pty_out.find("TTY_GOT:hello_pty") != std::string::npos);

	rm_rf(root);
	std::printf("  [PASS] detached_worker_sigstop_and_interactive_pty\n");
}

} /* namespace */

int main()
{
	std::printf("Running macnv GPU scheduler CLI integration tests...\n");
	::unsetenv("MACNV_GPU_STATE_DIR");
	test_help_and_device_aliases();
	test_concurrent_metal_and_cuda_overlap();
	test_strict_fifo_both_reservation_and_queue();
	test_sync_run_stdin_exit_env_timeout_nowait();
	test_signal_process_group_cleanup();
	test_async_submit_wait_logs_and_cancel();
	test_pause_resume_isolation_and_stop_services();
	test_auto_yield_burst_telemetry_and_crash_recovery();
	test_symlink_state_dir_rejected();
	test_logs_follow_and_log_truncation();
	test_cancel_force_and_restore_failure_single_attempt();
	test_worker_killed_retains_lease_while_child_pgid_alive();
	test_detached_worker_sigstop_and_interactive_pty();
	std::printf("All macnv GPU scheduler CLI integration tests passed.\n");
	return 0;
}
