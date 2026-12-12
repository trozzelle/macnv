/*
 * macnv CLI unit tests: tests/test_macnv_gpu_state.cpp
 *
 * Offline, zero-GPU verification of the multi-device GPU scheduler state
 * machine: device spec parsing, strict FIFO head-of-line reservation, pause
 * isolation, dead-PID reaping, LaunchAgent auto-yield/drain-restore
 * predicates, history pruning, JSON round-trip, atomic state-file I/O, and the
 * flock-serialized `macnv gpu` run/queue/clean/cancel paths with stale-PID reaping.
 */

#include "cli/macnv_gpu.h"
#include "cli/macnv_gpu_state.h"
#include "cli/json.h"

#include <cassert>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace macnv;
using namespace macnv::cli;

namespace
{

std::string make_temp_dir(const char *tag)
{
	std::string tmpl = std::string("/tmp/macnv_gpustate_test_") + tag + "_XXXXXX";
	std::vector<char> buf(tmpl.begin(), tmpl.end());
	buf.push_back('\0');
	char *res = ::mkdtemp(buf.data());
	assert(res != nullptr);
	return std::string(res);
}

void rm_rf(const std::string &path)
{
	if (path.empty() || path == "/" || path.rfind("/tmp/macnv_gpustate_test_", 0u) != 0u) {
		return;
	}
	std::string cmd = "rm -rf '" + path + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;
}

GpuJobRecord make_queued_job(GpuSchedState &st, uint32_t devices, int64_t pid,
                             bool yield_services = true, GpuJobMode mode = GpuJobMode::Sync,
                             const char *label = "")
{
	GpuJobRecord j;
	j.id = allocate_next_gpu_job_id(st);
	j.devices = devices;
	j.mode = mode;
	j.status = GpuJobStatus::Queued;
	j.label = label;
	j.cwd = "/tmp";
	j.argv = {"/bin/echo", "hi"};
	j.worker_pid = pid;
	j.yield_services = yield_services;
	j.enqueued_at = 1000;
	return j;
}

void test_device_spec_and_job_id()
{
	uint32_t mask = 0u;
	std::string err;

	assert(parse_gpu_device_spec("metal", mask, err) == 0 && mask == kGpuDevMetal);
	assert(parse_gpu_device_spec("CUDA", mask, err) == 0 && mask == kGpuDevCuda);
	assert(parse_gpu_device_spec("nv", mask, err) == 0 && mask == kGpuDevCuda);
	assert(parse_gpu_device_spec("both", mask, err) == 0 && mask == kGpuDevBoth);
	assert(parse_gpu_device_spec("ALL", mask, err) == 0 && mask == kGpuDevBoth);
	assert(parse_gpu_device_spec(" metal , cuda ", mask, err) == 0 && mask == kGpuDevBoth);
	assert(parse_gpu_device_spec("metal,NV", mask, err) == 0 && mask == kGpuDevBoth);
	assert(parse_gpu_device_spec("metal,metal", mask, err) == 0 && mask == kGpuDevMetal);

	assert(parse_gpu_device_spec("", mask, err) == -EINVAL && !err.empty());
	assert(parse_gpu_device_spec("metal,", mask, err) == -EINVAL);
	assert(parse_gpu_device_spec(",cuda", mask, err) == -EINVAL);
	assert(parse_gpu_device_spec("amd", mask, err) == -EINVAL);
	assert(parse_gpu_device_spec("nvidia0", mask, err) == -EINVAL);
	assert(parse_gpu_device_spec("metal,vulkan", mask, err) == -EINVAL);

	assert(format_gpu_device_mask(0u) == "none");
	assert(format_gpu_device_mask(kGpuDevMetal) == "metal");
	assert(format_gpu_device_mask(kGpuDevCuda) == "cuda");
	assert(format_gpu_device_mask(kGpuDevBoth) == "metal,cuda");

	assert(is_valid_gpu_job_id("job_0001"));
	assert(is_valid_gpu_job_id("job_1"));
	assert(is_valid_gpu_job_id("job_1234567890123456"));
	assert(!is_valid_gpu_job_id(""));
	assert(!is_valid_gpu_job_id("job_"));
	assert(!is_valid_gpu_job_id("job_abc"));
	assert(!is_valid_gpu_job_id("job_0001/../../etc"));
	assert(!is_valid_gpu_job_id("../job_0001"));
	assert(!is_valid_gpu_job_id("job_12345678901234567")); /* 17 digits */

	std::printf("  [PASS] device_spec_and_job_id\n");
}

void test_parallel_single_device_acquisition()
{
	GpuSchedState st;
	auto j1 = make_queued_job(st, kGpuDevMetal, 101);
	auto j2 = make_queued_job(st, kGpuDevCuda, 102);
	auto j3 = make_queued_job(st, kGpuDevMetal, 103);
	st.queue.push_back(j1);
	st.queue.push_back(j2);
	st.queue.push_back(j3);

	/* Both single-GPU jobs acquire concurrently on disjoint devices. */
	assert(try_acquire_gpu_job(st, j1.id, 1010));
	assert(try_acquire_gpu_job(st, j2.id, 1011));
	assert(!try_acquire_gpu_job(st, j3.id, 1012));

	assert(active_gpu_device_mask(st) == kGpuDevBoth);
	assert(st.active.size() == 2u);
	assert(st.queue.size() == 1u);

	auto snap = compute_gpu_reservations(st);
	assert(snap.leased_mask == kGpuDevBoth);
	assert(snap.reserved_mask == 0u);
	assert(snap.metal_active_id == j1.id);
	assert(snap.cuda_active_id == j2.id);

	/* Completing j1 frees metal so j3 can acquire while j2 still holds cuda. */
	assert(complete_gpu_job(st, j1.id, GpuJobStatus::Succeeded, 0, "", 1020));
	assert(active_gpu_device_mask(st) == kGpuDevCuda);
	assert(try_acquire_gpu_job(st, j3.id, 1021));
	assert(active_gpu_device_mask(st) == kGpuDevBoth);
	assert(st.history.size() == 1u);
	assert(st.history[0].id == j1.id);
	assert(st.history[0].status == GpuJobStatus::Succeeded);

	std::printf("  [PASS] parallel_single_device_acquisition\n");
}

void test_strict_fifo_both_reservation()
{
	GpuSchedState st;
	auto j_cuda = make_queued_job(st, kGpuDevCuda, 201);
	auto j_both = make_queued_job(st, kGpuDevBoth, 202);
	auto j_metal = make_queued_job(st, kGpuDevMetal, 203);
	st.queue.push_back(j_cuda);
	st.queue.push_back(j_both);
	st.queue.push_back(j_metal);

	/* j_cuda acquires CUDA. */
	assert(try_acquire_gpu_job(st, j_cuda.id, 1100));
	assert(active_gpu_device_mask(st) == kGpuDevCuda);

	/* j_both cannot acquire yet (CUDA busy), AND reserves Metal so j_metal cannot starve it. */
	auto snap = compute_gpu_reservations(st);
	assert(snap.leased_mask == kGpuDevCuda);
	assert(snap.reserved_mask == kGpuDevMetal);
	assert(snap.metal_reserved_by == j_both.id);
	assert(snap.cuda_reserved_by.empty());

	assert(!try_acquire_gpu_job(st, j_both.id, 1101));
	assert(!try_acquire_gpu_job(st, j_metal.id, 1102));

	/* Once j_cuda finishes, j_both atomically acquires both GPUs; j_metal stays blocked. */
	assert(complete_gpu_job(st, j_cuda.id, GpuJobStatus::Succeeded, 0, "", 1110));
	assert(!try_acquire_gpu_job(st, j_metal.id, 1111));
	assert(try_acquire_gpu_job(st, j_both.id, 1112));
	assert(active_gpu_device_mask(st) == kGpuDevBoth);
	assert(!try_acquire_gpu_job(st, j_metal.id, 1113));

	/* After j_both completes, j_metal acquires. */
	assert(complete_gpu_job(st, j_both.id, GpuJobStatus::Succeeded, 0, "", 1120));
	assert(try_acquire_gpu_job(st, j_metal.id, 1121));
	assert(active_gpu_device_mask(st) == kGpuDevMetal);

	std::printf("  [PASS] strict_fifo_both_reservation\n");
}

void test_pause_isolation()
{
	GpuSchedState st;
	st.cuda_pause.paused = true;
	st.cuda_pause.reason = "maintenance";
	st.cuda_pause.paused_at = 1200;

	auto j_both = make_queued_job(st, kGpuDevBoth, 301);
	auto j_cuda = make_queued_job(st, kGpuDevCuda, 302);
	auto j_metal = make_queued_job(st, kGpuDevMetal, 303);
	st.queue.push_back(j_both);
	st.queue.push_back(j_cuda);
	st.queue.push_back(j_metal);

	/* Paused CUDA blocks j_both and j_cuda, and j_both does NOT reserve Metal. */
	auto snap = compute_gpu_reservations(st);
	assert(snap.paused_mask == kGpuDevCuda);
	assert(snap.metal_reserved_by == j_metal.id);
	assert(!try_acquire_gpu_job(st, j_both.id, 1201));
	assert(!try_acquire_gpu_job(st, j_cuda.id, 1202));
	assert(try_acquire_gpu_job(st, j_metal.id, 1203));
	assert(active_gpu_device_mask(st) == kGpuDevMetal);

	/* Unpausing CUDA allows j_both to reserve CUDA (blocking j_cuda behind it). */
	st.cuda_pause.paused = false;
	snap = compute_gpu_reservations(st);
	assert(snap.paused_mask == 0u);
	assert(snap.reserved_mask == kGpuDevCuda);
	assert(snap.cuda_reserved_by == j_both.id);
	assert(!try_acquire_gpu_job(st, j_cuda.id, 1204));
	assert(!try_acquire_gpu_job(st, j_both.id, 1205)); /* metal still busy */

	/* Once j_metal finishes, j_both acquires both atomically. */
	assert(complete_gpu_job(st, j_metal.id, GpuJobStatus::Succeeded, 0, "", 1210));
	assert(try_acquire_gpu_job(st, j_both.id, 1211));
	assert(active_gpu_device_mask(st) == kGpuDevBoth);

	std::printf("  [PASS] pause_isolation\n");
}

void test_dead_pid_reaping()
{
	GpuSchedState st;
	auto j_active_dead = make_queued_job(st, kGpuDevMetal, 401);
	auto j_active_alive = make_queued_job(st, kGpuDevCuda, 402);
	auto j_queue_dead = make_queued_job(st, kGpuDevMetal, 403);
	auto j_queue_alive = make_queued_job(st, kGpuDevBoth, 404);
	st.queue.push_back(j_active_dead);
	st.queue.push_back(j_active_alive);
	st.queue.push_back(j_queue_dead);
	st.queue.push_back(j_queue_alive);

	assert(try_acquire_gpu_job(st, j_active_dead.id, 1300));
	assert(try_acquire_gpu_job(st, j_active_alive.id, 1301));
	st.yield_state.transition_pid = 405; /* dead transition owner */

	std::set<int64_t> alive = {402, 404};
	auto is_alive = [&](int64_t pid, int64_t) { return alive.count(pid) > 0u; };

	assert(reap_dead_gpu_entries(st, is_alive, 1350));
	assert(st.active.size() == 1u && st.active[0].id == j_active_alive.id);
	assert(st.queue.size() == 1u && st.queue[0].id == j_queue_alive.id);
	assert(st.yield_state.transition_pid == 0);
	assert(st.history.size() == 2u);

	const GpuJobRecord *dead_act = find_gpu_job(st, j_active_dead.id);
	assert(dead_act != nullptr);
	assert(dead_act->status == GpuJobStatus::Failed);
	assert(dead_act->exit_code == -1);
	assert(dead_act->finished_at == 1350);

	const GpuJobRecord *dead_q = find_gpu_job(st, j_queue_dead.id);
	assert(dead_q != nullptr);
	assert(dead_q->status == GpuJobStatus::Cancelled);
	assert(dead_q->exit_code == -1);
	assert(dead_q->finished_at == 1350);

	/* Second pass with no new dead PIDs is a no-op. */
	assert(!reap_dead_gpu_entries(st, is_alive, 1360));

	/* Dead worker with LIVE child_pgid MUST retain GPU lease until group exits. */
	GpuSchedState st_orphan;
	auto j_orph = make_queued_job(st_orphan, kGpuDevCuda, 9001);
	st_orphan.queue.push_back(j_orph);
	assert(try_acquire_gpu_job(st_orphan, j_orph.id, 1370));
	st_orphan.active[0].child_pgid = 9002;

	std::set<int64_t> alive_orph = {-9002}; /* worker 9001 dead, group -9002 alive */
	auto is_alive_orph = [&](int64_t pid, int64_t) { return alive_orph.count(pid) > 0u; };
	assert(reap_dead_gpu_entries(st_orphan, is_alive_orph, 1375));
	assert(st_orphan.active.size() == 1u);
	assert(active_gpu_device_mask(st_orphan) == kGpuDevCuda);
	assert(!st_orphan.active[0].error.empty());

	/* Once child_pgid group exits, reaper moves job to history and clears child_pgid. */
	alive_orph.clear();
	assert(reap_dead_gpu_entries(st_orphan, is_alive_orph, 1380));
	assert(st_orphan.active.empty());
	assert(st_orphan.history.size() == 1u);
	assert(st_orphan.history[0].status == GpuJobStatus::Failed);
	assert(st_orphan.history[0].child_pgid == 0);

	/* The reaper hands every check the recorded start time: a live PID now owned by another
	 * process (start time differs) is dead for the worker, its child group, and the waiter. */
	GpuSchedState st_reuse;
	auto j_reuse = make_queued_job(st_reuse, kGpuDevCuda, 9101);
	j_reuse.worker_start_us = 111;
	st_reuse.queue.push_back(j_reuse);
	assert(try_acquire_gpu_job(st_reuse, j_reuse.id, 1390));
	st_reuse.active[0].child_pgid = 9102;
	st_reuse.active[0].child_start_us = 222;
	auto j_reuse_q = make_queued_job(st_reuse, kGpuDevMetal, 9103);
	j_reuse_q.worker_start_us = 333;
	st_reuse.queue.push_back(j_reuse_q);
	st_reuse.yield_state.transition_pid = 9104;
	st_reuse.yield_state.transition_start_us = 444;
	/* Every PID is alive, but each now carries a different start time. */
	auto is_alive_reused = [](int64_t, int64_t start_us) { return start_us == 0; };
	assert(reap_dead_gpu_entries(st_reuse, is_alive_reused, 1395));
	assert(st_reuse.active.empty() && st_reuse.queue.empty());
	assert(st_reuse.history.size() == 2u);
	assert(find_gpu_job(st_reuse, j_reuse.id)->status == GpuJobStatus::Failed);
	assert(find_gpu_job(st_reuse, j_reuse_q.id)->status == GpuJobStatus::Cancelled);
	assert(st_reuse.yield_state.transition_pid == 0 &&
	       st_reuse.yield_state.transition_start_us == 0);

	std::printf("  [PASS] dead_pid_reaping\n");
}

void test_auto_yield_and_drain_restore_predicates()
{
	GpuSchedState st;
	assert(!should_yield_cuda_services(st));
	assert(!should_restore_cuda_services(st));

	/* Metal-only jobs never trigger CUDA yield. */
	auto j_m = make_queued_job(st, kGpuDevMetal, 501, /*yield=*/true);
	st.queue.push_back(j_m);
	assert(try_acquire_gpu_job(st, j_m.id, 1400));
	assert(!should_yield_cuda_services(st));
	assert(complete_gpu_job(st, j_m.id, GpuJobStatus::Succeeded, 0, "", 1405));

	/* Burst of two CUDA yielding jobs. */
	auto j_r1 = make_queued_job(st, kGpuDevCuda, 502, /*yield=*/true);
	auto j_r2 = make_queued_job(st, kGpuDevCuda, 503, /*yield=*/true);
	st.queue.push_back(j_r1);
	st.queue.push_back(j_r2);
	assert(try_acquire_gpu_job(st, j_r1.id, 1410));

	assert(should_yield_cuda_services(st));
	assert(record_yielded_service_label(st, "com.macnv.llama-server"));
	assert(!record_yielded_service_label(st, "com.macnv.llama-server")); /* dedup */
	assert(!record_yielded_service_label(st, ""));
	assert(!should_restore_cuda_services(st));

	/* Completing j_r1 while j_r2 is still queued MUST NOT trigger restore mid-burst. */
	assert(complete_gpu_job(st, j_r1.id, GpuJobStatus::Succeeded, 0, "", 1420));
	assert(!should_restore_cuda_services(st));

	/* Completing j_r2 drains the CUDA queue -> restore now allowed. */
	assert(try_acquire_gpu_job(st, j_r2.id, 1421));
	assert(!should_restore_cuda_services(st));
	assert(complete_gpu_job(st, j_r2.id, GpuJobStatus::Succeeded, 0, "", 1430));
	assert(should_restore_cuda_services(st));

	/* --no-yield active CUDA job does not force yield, but blocks restore if already yielded. */
	auto j_ny = make_queued_job(st, kGpuDevCuda, 504, /*yield=*/false);
	st.queue.push_back(j_ny);
	assert(try_acquire_gpu_job(st, j_ny.id, 1440));
	assert(!should_yield_cuda_services(st));
	assert(!should_restore_cuda_services(st));
	assert(complete_gpu_job(st, j_ny.id, GpuJobStatus::Succeeded, 0, "", 1450));
	assert(should_restore_cuda_services(st));

	/* paused_hold (pause cuda --stop-services) keeps services yielded until resume. */
	st.yield_state.paused_hold = true;
	assert(should_yield_cuda_services(st));
	assert(!should_restore_cuda_services(st));
	st.yield_state.paused_hold = false;
	assert(should_restore_cuda_services(st));

	/* Paused queued CUDA job without paused_hold does NOT block restore. */
	st.cuda_pause.paused = true;
	auto j_paused = make_queued_job(st, kGpuDevCuda, 505, /*yield=*/true);
	st.queue.push_back(j_paused);
	assert(should_restore_cuda_services(st));
	assert(cancel_queued_gpu_job(st, j_paused.id, 1460));
	assert(st.queue.empty());

	std::printf("  [PASS] auto_yield_and_drain_restore_predicates\n");
}

void test_history_pruning()
{
	GpuSchedState st;
	std::vector<std::string> pruned;

	for (size_t i = 0u; i < kGpuMaxHistoryJobs + 5u; ++i) {
		auto j = make_queued_job(st, kGpuDevMetal, 600 + static_cast<int64_t>(i));
		st.queue.push_back(j);
		assert(try_acquire_gpu_job(st, j.id, 1500 + static_cast<int64_t>(i)));
		assert(complete_gpu_job(st, j.id, GpuJobStatus::Succeeded, 0, "",
		                        1600 + static_cast<int64_t>(i), &pruned));
	}

	assert(st.history.size() == kGpuMaxHistoryJobs);
	assert(pruned.size() == 5u);
	assert(pruned[0] == "job_0001");
	assert(pruned[1] == "job_0002");
	assert(pruned[4] == "job_0005");
	assert(st.history.front().id == "job_0006");
	assert(st.history.back().id == "job_0055");

	std::printf("  [PASS] history_pruning\n");
}

void test_json_roundtrip_and_atomic_persistence()
{
	const std::string root = make_temp_dir("persist");
	const std::string state_dir = root + "/nested/gpu_state";
	std::string err;

	assert(ensure_safe_gpu_state_dir(state_dir, err) == 0);
	struct stat st_dir = {};
	assert(::lstat(state_dir.c_str(), &st_dir) == 0);
	assert(S_ISDIR(st_dir.st_mode));
	assert((st_dir.st_mode & 0777) == 0700);
	assert(::lstat((state_dir + "/jobs").c_str(), &st_dir) == 0);
	assert((st_dir.st_mode & 0777) == 0700);

	/* Overly broad permissions get tightened to 0700. */
	assert(::chmod(state_dir.c_str(), 0755) == 0);
	assert(ensure_safe_gpu_state_dir(state_dir, err) == 0);
	assert(::lstat(state_dir.c_str(), &st_dir) == 0);
	assert((st_dir.st_mode & 0777) == 0700);

	/* Loading nonexistent state.json returns empty default state. */
	const std::string state_file = state_dir + "/state.json";
	GpuSchedState loaded;
	assert(load_gpu_sched_state_file(state_file, loaded, err) == 0);
	assert(loaded.next_job_id == 1u);
	assert(loaded.active.empty() && loaded.queue.empty() && loaded.history.empty());

	/* Populate rich state and persist atomically. */
	GpuSchedState orig;
	orig.metal_pause.paused = true;
	orig.metal_pause.reason = "thermal check";
	orig.metal_pause.paused_at = 1700;
	auto ja = make_queued_job(orig, kGpuDevCuda, 701, true, GpuJobMode::Async, "bench");
	ja.child_pgid = 7010;
	ja.worker_start_us = 1765400000123456;
	ja.child_start_us = 1765400000654321;
	ja.log_path = state_dir + "/jobs/job_0001.log";
	ja.argv = {"/usr/bin/env", "FOO=bar", "echo", "hello world"};
	orig.queue.push_back(ja);
	assert(try_acquire_gpu_job(orig, ja.id, 1710));

	auto jq = make_queued_job(orig, kGpuDevBoth, 702, false, GpuJobMode::Sync, "dual");
	jq.cancel_requested = true;
	orig.queue.push_back(jq);

	auto jh = make_queued_job(orig, kGpuDevMetal, 703, true, GpuJobMode::Sync, "done");
	jh.status = GpuJobStatus::Failed;
	jh.exit_code = 42;
	jh.finished_at = 1720;
	jh.error = "non-zero exit";
	orig.history.push_back(jh);

	record_yielded_service_label(orig, "com.macnv.llama-server");
	record_yielded_service_label(orig, "com.macnv.example-server");
	orig.yield_state.paused_hold = true;
	orig.yield_state.transition_pid = 799;
	orig.yield_state.transition_start_us = 1765400000000042;

	assert(save_gpu_sched_state_file_atomic(state_file, orig, err) == 0);

	struct stat st_file = {};
	assert(::lstat(state_file.c_str(), &st_file) == 0);
	assert((st_file.st_mode & 0777) == 0600);

	assert(load_gpu_sched_state_file(state_file, loaded, err) == 0);
	assert(loaded.next_job_id == orig.next_job_id);
	assert(loaded.metal_pause.paused == true);
	assert(loaded.metal_pause.reason == "thermal check");
	assert(loaded.metal_pause.paused_at == 1700);
	assert(loaded.cuda_pause.paused == false);
	assert(loaded.active.size() == 1u);
	assert(loaded.active[0].id == ja.id);
	assert(loaded.active[0].mode == GpuJobMode::Async);
	assert(loaded.active[0].status == GpuJobStatus::Running);
	assert(loaded.active[0].child_pgid == 7010);
	assert(loaded.active[0].worker_start_us == ja.worker_start_us);
	assert(loaded.active[0].child_start_us == ja.child_start_us);
	assert(loaded.active[0].argv == ja.argv);
	assert(loaded.active[0].log_path == ja.log_path);
	assert(loaded.queue.size() == 1u);
	assert(loaded.queue[0].id == jq.id);
	assert(loaded.queue[0].devices == kGpuDevBoth);
	assert(loaded.queue[0].yield_services == false);
	assert(loaded.queue[0].cancel_requested == true);
	assert(loaded.history.size() == 1u);
	assert(loaded.history[0].exit_code == 42);
	assert(loaded.history[0].error == "non-zero exit");
	assert(loaded.yield_state.yielded_labels.size() == 2u);
	assert(loaded.yield_state.paused_hold == true);
	assert(loaded.yield_state.transition_pid == 799);
	assert(loaded.yield_state.transition_start_us == 1765400000000042);

	/* Reject invalid schema_version / invalid job id / bad device_mask. */
	JsonValue bad_ver = gpu_sched_state_to_json(orig);
	bad_ver["schema_version"] = 99;
	assert(gpu_sched_state_from_json(bad_ver, loaded, err) == -EINVAL);

	JsonValue bad_job = gpu_job_to_json(ja);
	bad_job["id"] = "../escape";
	GpuJobRecord dummy;
	assert(gpu_job_from_json(bad_job, dummy, err) == -EINVAL);

	JsonValue bad_mask = gpu_job_to_json(ja);
	bad_mask["device_mask"] = 0x10;
	assert(gpu_job_from_json(bad_mask, dummy, err) == -EINVAL);

	/* Reject out-of-range / non-integer PIDs and PGIDs. */
	for (const char *field : {"worker_pid", "child_pgid"}) {
		for (int64_t bad_v :
		     {int64_t(1), int64_t(-1), int64_t(2147483648LL), int64_t(4294967297LL)}) {
			JsonValue bj = gpu_job_to_json(ja);
			bj[field] = bad_v;
			assert(gpu_job_from_json(bj, dummy, err) == -EINVAL);
		}
		JsonValue bj_flt = gpu_job_to_json(ja);
		bj_flt[field] = 1.5;
		assert(gpu_job_from_json(bj_flt, dummy, err) == -EINVAL);
	}
	{
		JsonValue bad_tp = gpu_sched_state_to_json(orig);
		bad_tp["yield_state"]["transition_pid"] = 1;
		assert(gpu_sched_state_from_json(bad_tp, loaded, err) == -EINVAL);
	}
	for (const char *field : {"worker_start_us", "child_start_us"}) {
		JsonValue bj = gpu_job_to_json(ja);
		bj[field] = -5;
		assert(gpu_job_from_json(bj, dummy, err) == -EINVAL);
		bj[field] = "soon";
		assert(gpu_job_from_json(bj, dummy, err) == -EINVAL);
	}

	/* Reject duplicate job IDs, next_job_id <= max_id, next_job_id > ceiling, and list-status mismatches. */
	{
		JsonValue dup = gpu_sched_state_to_json(orig);
		dup["history"].push_back(gpu_job_to_json(jh)); /* duplicate jh.id */
		assert(gpu_sched_state_from_json(dup, loaded, err) == -EINVAL);
	}
	{
		JsonValue low_next = gpu_sched_state_to_json(orig);
		low_next["next_job_id"] = 2; /* <= existing job_0003 */
		assert(gpu_sched_state_from_json(low_next, loaded, err) == -EINVAL);
	}
	{
		JsonValue huge_next = gpu_sched_state_to_json(orig);
		huge_next["next_job_id"] = static_cast<int64_t>(kGpuMaxJobId + 1u);
		assert(gpu_sched_state_from_json(huge_next, loaded, err) == -EINVAL);
	}
	{
		GpuSchedState cap_st;
		cap_st.next_job_id = kGpuMaxJobId + 1u;
		assert(allocate_next_gpu_job_id(cap_st).empty());
	}
	{
		JsonValue bad_act = gpu_sched_state_to_json(orig);
		bad_act["active"].as_array()[0]["status"] = "queued";
		assert(gpu_sched_state_from_json(bad_act, loaded, err) == -EINVAL);
	}
	{
		JsonValue bad_q = gpu_sched_state_to_json(orig);
		bad_q["queue"].as_array()[0]["status"] = "running";
		assert(gpu_sched_state_from_json(bad_q, loaded, err) == -EINVAL);
	}
	{
		JsonValue bad_h = gpu_sched_state_to_json(orig);
		bad_h["history"].as_array()[0]["status"] = "running";
		assert(gpu_sched_state_from_json(bad_h, loaded, err) == -EINVAL);
	}

	/* Reject symlink state dir, symlink jobs dir, regular-file state dir, symlink state.json. */
	const std::string real_target = root + "/real_target";
	assert(::mkdir(real_target.c_str(), 0700) == 0);
	const std::string link_dir = root + "/symlink_state";
	assert(::symlink(real_target.c_str(), link_dir.c_str()) == 0);
	assert(ensure_safe_gpu_state_dir(link_dir, err) == -EPERM);

	const std::string bad_jobs_parent = root + "/bad_jobs_parent";
	assert(::mkdir(bad_jobs_parent.c_str(), 0700) == 0);
	assert(::symlink(real_target.c_str(), (bad_jobs_parent + "/jobs").c_str()) == 0);
	assert(ensure_safe_gpu_state_dir(bad_jobs_parent, err) == -EPERM);

	const std::string reg_file = root + "/not_a_dir";
	{
		std::ofstream ofs(reg_file);
		ofs << "x";
	}
	assert(ensure_safe_gpu_state_dir(reg_file, err) == -ENOTDIR);

	const std::string link_state = root + "/link_state.json";
	assert(::symlink(state_file.c_str(), link_state.c_str()) == 0);
	assert(load_gpu_sched_state_file(link_state, loaded, err) == -ELOOP);

	const std::string corrupt_state = root + "/corrupt_state.json";
	{
		std::ofstream ofs(corrupt_state);
		ofs << "{not valid json";
	}
	assert(load_gpu_sched_state_file(corrupt_state, loaded, err) == -EINVAL);

	/* Reject empty (0-byte) truncated state.json and group-writable state.json. */
	const std::string empty_state = root + "/empty_state.json";
	{
		std::ofstream ofs(empty_state);
	}
	assert(load_gpu_sched_state_file(empty_state, loaded, err) == -EINVAL);

	const std::string writable_state = root + "/writable_state.json";
	assert(save_gpu_sched_state_file_atomic(writable_state, orig, err) == 0);
	assert(::chmod(writable_state.c_str(), 0620) == 0);
	assert(load_gpu_sched_state_file(writable_state, loaded, err) == -EPERM);

	/* Stale temp file collision (EEXIST) recovers cleanly via sequence retry. */
	const std::string retry_state = root + "/retry_state.json";
	for (int k = 0; k < 8; ++k) {
		const std::string stale = retry_state + ".tmp." +
		                          std::to_string(static_cast<unsigned long>(::getpid())) +
		                          "." + std::to_string(k);
		std::ofstream ofs(stale);
		ofs << "stale";
	}
	assert(save_gpu_sched_state_file_atomic(retry_state, orig, err) == 0);
	assert(load_gpu_sched_state_file(retry_state, loaded, err) == 0);

	/*
	 * A job started from a directory whose name is not UTF-8 (possible on non-APFS volumes)
	 * is refused, so state.json never holds JSON the parser rejects.
	 */
	GpuSchedState bad_cwd = orig;
	auto jc = make_queued_job(bad_cwd, kGpuDevCuda, 704, true, GpuJobMode::Sync, "latin1");
	jc.cwd = "/Volumes/ext/caf\xe9";
	bad_cwd.queue.push_back(jc);
	assert(save_gpu_sched_state_file_atomic(retry_state, bad_cwd, err) == -EILSEQ);
	assert(err.find("UTF-8") != std::string::npos);
	assert(load_gpu_sched_state_file(retry_state, loaded, err) == 0);
	assert(loaded.next_job_id == orig.next_job_id && loaded.queue.size() == orig.queue.size());

	rm_rf(root);
	std::printf("  [PASS] json_roundtrip_and_atomic_persistence\n");
}

/* ------------------------------------------------------------------------- */
/* Locked scheduler through `macnv gpu` (no daemon, no LaunchAgents)          */
/* ------------------------------------------------------------------------- */

GpuPlatformOps offline_ops()
{
	GpuPlatformOps ops = default_gpu_platform_ops();
	ops.probe_daemon = [](const std::string &, struct macnv_telemetry_resp *) {
		return -MACNV_LX_ECONNREFUSED;
	};
	ops.list_running_servers = []() { return std::vector<std::string>{}; };
	ops.stop_service = [](const std::string &) { return 0; };
	ops.start_service = [](const std::string &) { return 0; };
	ops.reraise_on_signal = false;
	return ops;
}

struct Captured {
	int rc = -1;
	std::string out;
};

std::string slurp(const std::string &path)
{
	std::ifstream ifs(path);
	return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

Captured run_gpu(const std::string &dir, std::vector<std::string> args)
{
	const std::string out_path = dir + "/stdout.txt";
	std::fflush(stdout);
	const int saved = ::dup(STDOUT_FILENO);
	const int fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
	assert(saved >= 0 && fd >= 0);
	::dup2(fd, STDOUT_FILENO);
	::close(fd);

	Captured c;
	c.rc = cmd_gpu_with_ops(InstallPaths{}, args, offline_ops());

	std::fflush(stdout);
	::dup2(saved, STDOUT_FILENO);
	::close(saved);
	c.out = slurp(out_path);
	::unlink(out_path.c_str());
	return c;
}

/* Concurrent `gpu run --device cuda` processes must never overlap on the GPU. */
void test_cli_flock_mutual_exclusion()
{
	const std::string root = make_temp_dir("flock");
	const std::string state = root + "/state";
	const std::string script = "mkdir '" + root + "/excl' || exit 9; sleep 0.05; rmdir '" +
	                           root + "/excl'; echo x >> '" + root + "/count'";
	constexpr int kWorkers = 4;
	pid_t kids[kWorkers];
	std::fflush(stdout);
	for (int i = 0; i < kWorkers; ++i) {
		kids[i] = ::fork();
		assert(kids[i] >= 0);
		if (kids[i] == 0) {
			/* No controlling-TTY handoff and no queue chatter from the workers. */
			const int devnull = ::open("/dev/null", O_RDWR);
			::dup2(devnull, STDIN_FILENO);
			::dup2(devnull, STDERR_FILENO);
			const int rc = cmd_gpu_with_ops(InstallPaths{},
			                                {"run", "--device", i % 2 ? "nv" : "cuda",
			                                 "--no-yield", "--state-dir", state, "--",
			                                 "/bin/sh", "-c", script},
			                                offline_ops());
			_exit(rc);
		}
	}
	for (pid_t kid : kids) {
		int status = 0;
		assert(::waitpid(kid, &status, 0) == kid);
		assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
	}
	assert(slurp(root + "/count") == "x\nx\nx\nx\n");

	GpuSchedState st;
	std::string err;
	assert(load_gpu_sched_state_file(state + "/state.json", st, err) == 0);
	assert(st.active.empty() && st.queue.empty() && st.history.size() == kWorkers);
	for (const auto &j : st.history)
		assert(j.status == GpuJobStatus::Succeeded && j.devices == kGpuDevCuda);

	rm_rf(root);
	std::printf("  [PASS] cli_flock_mutual_exclusion\n");
}

/* A lease held by a dead worker is reaped on the next locked access; queue/clean report it. */
void test_cli_stale_pid_queue_and_clean()
{
	const std::string root = make_temp_dir("stale");
	const std::string state_dir = root + "/state";
	std::string err;
	assert(ensure_safe_gpu_state_dir(state_dir, err) == 0);

	std::fflush(stdout);
	pid_t dead = ::fork();
	assert(dead >= 0);
	if (dead == 0)
		_exit(0);
	int status = 0;
	assert(::waitpid(dead, &status, 0) == dead);

	GpuSchedState st;
	auto j_dead = make_queued_job(st, kGpuDevCuda, static_cast<int64_t>(dead));
	auto j_wait = make_queued_job(st, kGpuDevBoth, static_cast<int64_t>(::getpid()));
	st.queue.push_back(j_dead);
	st.queue.push_back(j_wait);
	assert(try_acquire_gpu_job(st, j_dead.id, 2000));
	const std::string dead_log = state_dir + "/jobs/" + j_dead.id + ".log";
	{
		std::ofstream ofs(dead_log);
		ofs << "partial output\n";
	}
	assert(save_gpu_sched_state_file_atomic(state_dir + "/state.json", st, err) == 0);

	/* queue: the dead lease is reaped, so the live waiter heads the FIFO and reserves both. */
	Captured c = run_gpu(root, {"queue", "--json", "--state-dir", state_dir});
	assert(c.rc == 0);
	JsonValue q;
	assert(json_parse(c.out, q, &err) == 0);
	assert(q.find("active")->as_array().empty());
	const auto &queue = q.find("queue")->as_array();
	assert(queue.size() == 1u);
	assert(queue[0].find("id")->as_string() == j_wait.id);
	assert(queue[0].find("position")->as_int() == 1);
	assert(queue[0].find("reserved")->as_string() == "metal,cuda");
	assert(!queue[0].find("blocked_by_pause")->as_bool());

	c = run_gpu(root, {"queue", "--state-dir", state_dir});
	assert(c.rc == 0 && c.out.find(j_wait.id) != std::string::npos);
	assert(c.out.find("[reserves metal,cuda]") != std::string::npos);

	/* The reaped job is history; clean drops it and its log but keeps the live waiter. */
	assert(load_gpu_sched_state_file(state_dir + "/state.json", st, err) == 0);
	assert(st.history.size() == 1u && st.history[0].id == j_dead.id);
	assert(st.history[0].status == GpuJobStatus::Failed);
	assert(::access(dead_log.c_str(), F_OK) == 0);

	c = run_gpu(root, {"clean", "--json", "--state-dir", state_dir});
	assert(c.rc == 0);
	JsonValue cl;
	assert(json_parse(c.out, cl, &err) == 0);
	assert(cl.find("removed")->as_array().size() == 1u);
	assert(cl.find("removed")->as_array()[0].as_string() == j_dead.id);
	assert(cl.find("queued")->as_int() == 1 && cl.find("active")->as_int() == 0);
	assert(::access(dead_log.c_str(), F_OK) != 0);
	assert(load_gpu_sched_state_file(state_dir + "/state.json", st, err) == 0);
	assert(st.history.empty() && st.queue.size() == 1u);

	assert(run_gpu(root, {"clean", "--keep", "51", "--state-dir", state_dir}).rc == 2);
	assert(run_gpu(root, {"queue", "--bogus", "--state-dir", state_dir}).rc == 2);
	/* A pause reason that is not UTF-8 is refused and leaves the state untouched. */
	assert(run_gpu(root, {"pause", "metal", "--reason", "hot\xff", "--state-dir", state_dir})
	               .rc == 2);
	assert(load_gpu_sched_state_file(state_dir + "/state.json", st, err) == 0);
	assert(!st.metal_pause.paused && st.queue.size() == 1u);

	/* Cancelling the waiter empties the queue. */
	c = run_gpu(root, {"cancel", j_wait.id, "--state-dir", state_dir});
	assert(c.rc == 0 && c.out.find("cancelled queued job") != std::string::npos);
	c = run_gpu(root, {"queue", "--state-dir", state_dir});
	assert(c.rc == 0 && c.out == "GPU queue is empty\n");

	rm_rf(root);
	std::printf("  [PASS] cli_stale_pid_queue_and_clean\n");
}

/*
 * PID reuse (after a reboot or PID wrap): a job whose recorded worker and child PIDs now belong
 * to an unrelated process is reaped, and `gpu cancel --force` never signals that process.
 */
void test_cli_recycled_pid_is_reaped_and_never_signaled()
{
	const std::string root = make_temp_dir("reuse");
	const std::string state_dir = root + "/state";
	std::string err;
	assert(ensure_safe_gpu_state_dir(state_dir, err) == 0);

	std::fflush(stdout);
	const pid_t impostor = ::fork();
	assert(impostor >= 0);
	if (impostor == 0) {
		(void)::setpgid(0, 0);
		for (;;)
			::pause();
	}
	(void)::setpgid(impostor, impostor);

	const int64_t start = gpu_process_start_us(impostor);
	assert(start > 0);
	assert(gpu_process_start_us(::getpid()) > 0);
	assert(gpu_pid_identity_alive(impostor, start));
	assert(gpu_pid_identity_alive(-impostor, start));
	assert(!gpu_pid_identity_alive(impostor, start + 1));
	assert(!gpu_pid_identity_alive(-impostor, start - 1));
	assert(gpu_pid_identity_alive(impostor, 0)); /* records without a start time */

	GpuSchedState st;
	auto j_run = make_queued_job(st, kGpuDevCuda, impostor);
	j_run.worker_start_us = start + 1;
	st.queue.push_back(j_run);
	assert(try_acquire_gpu_job(st, j_run.id, 3000));
	st.active[0].child_pgid = impostor;
	st.active[0].child_start_us = start + 1;
	auto j_wait = make_queued_job(st, kGpuDevCuda, impostor);
	j_wait.worker_start_us = start + 1;
	st.queue.push_back(j_wait);
	assert(save_gpu_sched_state_file_atomic(state_dir + "/state.json", st, err) == 0);

	Captured c = run_gpu(root, {"cancel", j_run.id, "--force", "--state-dir", state_dir});
	assert(c.rc == 0 && c.out.find("already terminal") != std::string::npos);
	c = run_gpu(root, {"cancel", j_wait.id, "--state-dir", state_dir});
	assert(c.rc == 0 && c.out.find("already terminal") != std::string::npos);

	/* The unrelated process was never signalled. */
	int status = 0;
	assert(::waitpid(impostor, &status, WNOHANG) == 0);
	assert(gpu_pid_identity_alive(impostor, start));

	assert(load_gpu_sched_state_file(state_dir + "/state.json", st, err) == 0);
	assert(st.active.empty() && st.queue.empty());
	assert(find_gpu_job(st, j_run.id)->status == GpuJobStatus::Failed);
	assert(find_gpu_job(st, j_wait.id)->status == GpuJobStatus::Cancelled);

	(void)::kill(impostor, SIGKILL);
	assert(::waitpid(impostor, &status, 0) == impostor);
	assert(!gpu_pid_identity_alive(impostor, start));

	rm_rf(root);
	std::printf("  [PASS] cli_recycled_pid_is_reaped_and_never_signaled\n");
}

} /* namespace */

int main()
{
	std::printf("Running macnv GPU scheduler state tests...\n");
	test_device_spec_and_job_id();
	test_parallel_single_device_acquisition();
	test_strict_fifo_both_reservation();
	test_pause_isolation();
	test_dead_pid_reaping();
	test_auto_yield_and_drain_restore_predicates();
	test_history_pruning();
	test_json_roundtrip_and_atomic_persistence();
	test_cli_flock_mutual_exclusion();
	test_cli_stale_pid_queue_and_clean();
	test_cli_recycled_pid_is_reaped_and_never_signaled();
	std::printf("All macnv GPU scheduler state tests passed.\n");
	return 0;
}
