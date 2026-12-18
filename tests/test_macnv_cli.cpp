/*
 * macnv CLI unit tests: tests/test_macnv_cli.cpp
 *
 * Offline verification of the `macnv` command modules in an isolated temporary
 * HOME: install-layout resolution (installed, in-tree, $MACNV_HOME), `sdk`
 * prefix/env/info/register/unregister, `exec` validation and environment,
 * `version --json`, `app` lifecycle and recipe dispatch, `doctor` checks over
 * injected host probes, the `setup` wizard, `uninstall` planning and removal,
 * LaunchAgent plist rendering, `runtime` components (including GSP firmware pin
 * parity with macnvd's manifest, including NVK `--universal`), the gaming recipe
 * shortcut, the universal Vulkan loader preference of `exec vulkan`, Mach-O slice
 * reporting in `doctor`, and `nvcc` architecture auto-detection.
 */

#include "cli/json.h"
#include "cli/macnv_app.h"
#include "cli/macnv_daemon_check.h"
#include "cli/macnv_doctor.h"
#include "cli/macnv_nvcc.h"
#include "cli/macnv_paths.h"
#include "cli/macnv_runtime.h"
#include "cli/macnv_sdk.h"
#include "cli/macnv_service.h"
#include "cli/macnv_setup.h"
#include "cli/macnv_uninstall.h"
#include "macnv/wire.h"
#include "macnv_firmware.h"

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace macnv::cli;

namespace
{

int g_failures = 0;
int g_reported_failures = 0;

/* One status line per test: PASS unless a CHECK failed since the previous report. */
void report(const char *name)
{
	std::printf("  [%s] %s\n", g_failures == g_reported_failures ? "PASS" : "FAIL", name);
	g_reported_failures = g_failures;
}

#define CHECK(cond, ...)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);       \
			std::fprintf(stderr, __VA_ARGS__);                                         \
			std::fprintf(stderr, "\n");                                                \
			++g_failures;                                                              \
		}                                                                                  \
	} while (0)

bool contains(const std::string &hay, const std::string &needle)
{
	return hay.find(needle) != std::string::npos;
}

/* Scratch directory under /tmp, removed without following symlinks. */
class TempDir
{
public:
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/macnv_cli_") + tag + "_XXXXXX";
		if (::mkdtemp(tmpl.data()) != nullptr)
			path_ = tmpl;
	}
	~TempDir()
	{
		if (path_.rfind("/tmp/macnv_cli_", 0u) == 0u)
			(void)remove_path_tree_nofollow(path_);
	}
	TempDir(const TempDir &) = delete;
	TempDir &operator=(const TempDir &) = delete;
	const std::string &path() const
	{
		return path_;
	}

private:
	std::string path_;
};

/* Sets (or unsets, for nullptr) an environment variable for one scope. */
class ScopedEnv
{
public:
	ScopedEnv(const char *name, const char *value) : name_(name)
	{
		if (const char *old = std::getenv(name)) {
			had_ = true;
			old_ = old;
		}
		if (value)
			::setenv(name, value, 1);
		else
			::unsetenv(name);
	}
	~ScopedEnv()
	{
		if (had_)
			::setenv(name_.c_str(), old_.c_str(), 1);
		else
			::unsetenv(name_.c_str());
	}
	ScopedEnv(const ScopedEnv &) = delete;
	ScopedEnv &operator=(const ScopedEnv &) = delete;

private:
	std::string name_;
	std::string old_;
	bool had_ = false;
};

void write_file(const std::string &path, const std::string &content, mode_t mode = 0644)
{
	fs::create_directories(fs::path(path).parent_path());
	{
		std::ofstream ofs(path, std::ios::out | std::ios::trunc | std::ios::binary);
		ofs << content;
	}
	::chmod(path.c_str(), mode);
}

std::string read_file(const std::string &path)
{
	std::ifstream ifs(path, std::ios::binary);
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

bool exists(const std::string &path)
{
	struct stat st = {};
	return ::lstat(path.c_str(), &st) == 0;
}

/* Run fn with stdout redirected to a temporary file; returns what it printed. */
std::string capture_stdout(const std::function<int()> &fn, int &rc)
{
	std::fflush(stdout);
	FILE *tmp = std::tmpfile();
	const int saved = ::dup(STDOUT_FILENO);
	::dup2(::fileno(tmp), STDOUT_FILENO);
	rc = fn();
	std::fflush(stdout);
	::dup2(saved, STDOUT_FILENO);
	::close(saved);
	std::string out;
	std::rewind(tmp);
	char buf[4096];
	size_t n;
	while ((n = std::fread(buf, 1u, sizeof(buf), tmp)) > 0u)
		out.append(buf, n);
	std::fclose(tmp);
	return out;
}

/* Read back everything written to a tmpfile() FILE*. */
std::string drain(FILE *f)
{
	std::fflush(f);
	std::rewind(f);
	std::string out;
	char buf[4096];
	size_t n;
	while ((n = std::fread(buf, 1u, sizeof(buf), f)) > 0u)
		out.append(buf, n);
	return out;
}

JsonValue parse_json(const std::string &text)
{
	JsonValue v;
	std::string err;
	const int rc = json_parse(text, v, &err);
	CHECK(rc == 0, "invalid JSON (%s): %s", err.c_str(), text.c_str());
	return v;
}

const JsonValue &field(const JsonValue &obj, const char *key)
{
	static const JsonValue kNull;
	const JsonValue *v = obj.find(key);
	return v ? *v : kNull;
}

/* CUDA ELF header: magic, then e_machine (offset 18) = EM_CUDA (190). */
std::string fake_cubin()
{
	std::string s(64u, '\0');
	s[0] = '\x7f';
	s[1] = 'E';
	s[2] = 'L';
	s[3] = 'F';
	s[18] = static_cast<char>(190);
	return s;
}

/* A staged installed prefix: core binaries, libraries, discovery dirs, VERSION, kernels. */
InstallPaths make_fake_prefix(const std::string &root)
{
	write_file(root + "/bin/macnv", "#!/bin/sh\nexit 0\n", 0755);
	write_file(root + "/bin/macnv-stat", "#!/bin/sh\nexit 0\n", 0755);
	write_file(root + "/bin/macnv-nvcc", "#!/bin/sh\nexit 0\n", 0755);
	write_file(root + "/libexec/macnv/macnvd", "#!/bin/sh\nexit 0\n", 0755);
	for (const char *lib : {"libmacnv_wire", "libcuda", "libcudart", "libcublas"})
		write_file(root + "/lib/" + lib + ".dylib", "lib");
	fs::create_directories(root + "/lib/pkgconfig");
	fs::create_directories(root + "/lib/cmake/macnv");
	write_file(root + "/share/macnv/VERSION", "9.8.7\n");
	for (const auto &k : expected_device_kernels())
		write_file(root + "/share/macnv/kernels/" + k, fake_cubin());
	return resolve_install_paths_from_exe(root + "/bin/macnv");
}

/* ------------------------------------------------------------------------- */

void test_path_layouts()
{
	TempDir t("paths");
	const std::string prefix = t.path() + "/prefix";
	const InstallPaths inst = make_fake_prefix(prefix);
	CHECK(inst.mode == LayoutMode::Installed, "bin/macnv inside a prefix is Installed");
	CHECK(inst.root == prefix, "root %s", inst.root.c_str());
	CHECK(inst.libexec_dir == prefix + "/libexec/macnv", "libexec %s",
	      inst.libexec_dir.c_str());
	CHECK(inst.lib_dir == prefix + "/lib", "lib %s", inst.lib_dir.c_str());
	CHECK(inst.apps_dir == prefix + "/apps", "apps %s", inst.apps_dir.c_str());
	CHECK(inst.cuda_sysroot == prefix + "/share/macnv/cuda-sysroot", "sysroot %s",
	      inst.cuda_sysroot.c_str());

	const std::string repo = t.path() + "/repo";
	fs::create_directories(repo + "/build");
	const InstallPaths tree = resolve_install_paths_from_exe(repo + "/build/macnv");
	CHECK(tree.mode == LayoutMode::InTree, "build/macnv is InTree");
	CHECK(tree.root == repo, "in-tree root %s", tree.root.c_str());
	CHECK(tree.lib_dir == repo + "/build", "in-tree lib %s", tree.lib_dir.c_str());
	CHECK(tree.share_dir == repo + "/share/macnv", "in-tree share %s", tree.share_dir.c_str());
	CHECK(tree.cuda_sysroot == repo + "/share/macnv/cuda-sysroot", "in-tree sysroot %s",
	      tree.cuda_sysroot.c_str());
	{
		/* Opt-in apps install into the target prefix, never into the build tree. */
		const std::string target = t.path() + "/target";
		ScopedEnv macnv_home("MACNV_HOME", target.c_str());
		const InstallPaths dev = resolve_install_paths_from_exe(repo + "/build/macnv");
		CHECK(dev.apps_dir == target + "/apps", "in-tree apps %s", dev.apps_dir.c_str());
		CHECK(app_target_prefix(dev) == target, "in-tree app prefix %s",
		      app_target_prefix(dev).c_str());
	}

	/* A bin/ directory that is not a staged prefix must not be treated as one. */
	fs::create_directories(t.path() + "/loose/bin");
	const InstallPaths loose = resolve_install_paths_from_exe(t.path() + "/loose/bin/macnv");
	CHECK(loose.mode == LayoutMode::InTree, "bare bin/ is not an installed prefix");

	const InstallPaths slashed = resolve_install_paths_from_prefix(prefix + "//", "/x/macnv");
	CHECK(slashed.root == prefix && slashed.exe_path == "/x/macnv", "trailing slashes: %s",
	      slashed.root.c_str());

	{
		ScopedEnv home("MACNV_HOME", prefix.c_str());
		const InstallPaths cur = resolve_current_install_paths();
		CHECK(cur.mode == LayoutMode::Installed && cur.root == prefix,
		      "MACNV_HOME prefix wins: %s", cur.root.c_str());
	}
	{
		const std::string not_prefix = t.path() + "/empty";
		fs::create_directories(not_prefix);
		ScopedEnv home("MACNV_HOME", not_prefix.c_str());
		const InstallPaths cur = resolve_current_install_paths();
		CHECK(cur.root != not_prefix, "MACNV_HOME without a prefix layout is ignored");
	}
	report("path_layouts");
}

void test_sdk_json_and_env()
{
	TempDir t("sdkenv");
	const std::string prefix = t.path() + "/pre'fix";
	const InstallPaths p = make_fake_prefix(prefix);

	JsonValue sdk = build_sdk_json(p);
	CHECK(field(sdk, "schema_version").as_int() == 1, "schema_version");
	CHECK(field(sdk, "version").as_string() == "9.8.7", "version %s",
	      field(sdk, "version").as_string().c_str());
	CHECK(field(sdk, "prefix").as_string() == prefix, "prefix");
	CHECK(field(sdk, "nvcc").as_string() == prefix + "/bin/macnv-nvcc", "nvcc");
	CHECK(field(sdk, "pkgconfig_dir").as_string() == prefix + "/lib/pkgconfig", "pkgconfig");
	CHECK(field(sdk, "cmake_dir").as_string() == prefix + "/lib/cmake/macnv", "cmake");
	const JsonValue &libs = field(sdk, "libs");
	CHECK(field(libs, "cuda").as_string() == prefix + "/lib/libcuda.dylib", "libs.cuda");
	CHECK(field(libs, "wire").is_string() && field(libs, "cublas").is_string(), "libs");
	CHECK(libs.find("metal") == nullptr, "libs.metal only when the Metal fabric is installed");
	write_file(prefix + "/lib/libmacnv_metal.dylib", "metal");
	sdk = build_sdk_json(p);
	CHECK(field(field(sdk, "libs"), "metal").as_string() ==
	              prefix + "/lib/libmacnv_metal.dylib",
	      "libs.metal once installed");

	const std::string env = format_sdk_env(p);
	CHECK(contains(env, "export MACNV_HOME='" + t.path() + "/pre'\\''fix'\n"),
	      "POSIX-quoted MACNV_HOME: %s", env.c_str());
	CHECK(contains(env,
	               "export PKG_CONFIG_PATH='" + t.path() +
	                       "/pre'\\''fix/lib/pkgconfig'${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"),
	      "PKG_CONFIG_PATH: %s", env.c_str());
	CHECK(contains(env, "export CMAKE_PREFIX_PATH="), "CMAKE_PREFIX_PATH");
	CHECK(contains(env, "export MACNV_SOCKET="), "MACNV_SOCKET");
	CHECK(contains(env, "export MACNV_CUDA_LIB=") && contains(env, "export MACNV_METAL_LIB="),
	      "library exports: %s", env.c_str());
	const std::string fish = format_sdk_env(p, SdkShell::Fish);
	CHECK(contains(fish, "set -gx MACNV_HOME '" + t.path() + "/pre\\'fix'\n"),
	      "fish-quoted MACNV_HOME: %s", fish.c_str());
	CHECK(contains(fish, "$PKG_CONFIG_PATH\n"), "fish PKG_CONFIG_PATH append");

	int rc = -1;
	std::string out = capture_stdout([&] { return cmd_sdk(p, {"prefix"}); }, rc);
	CHECK(rc == 0 && out == prefix + "\n", "sdk prefix: rc=%d out=%s", rc, out.c_str());
	out = capture_stdout([&] { return cmd_sdk(p, {"env", "--shell", "fish"}); }, rc);
	CHECK(rc == 0 && contains(out, "set -gx MACNV_HOME"), "sdk env --shell fish");
	CHECK(cmd_sdk(p, {"env", "--shell", "tcsh"}) == 2, "unknown shell is a usage error");
	CHECK(cmd_sdk(p, {"bogus"}) == 2, "unknown sdk subcommand");
	CHECK(cmd_sdk(p, {}) == 2, "sdk without subcommand");
	report("sdk_json_and_env");
}

void test_sdk_register_unregister()
{
	TempDir t("sdkreg");
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	SdkRegistrationEnv env;
	env.home_dir = t.path() + "/home";
	env.system_sdk_json = t.path() + "/system/macnv/sdk.json";
	const std::string user_json = env.home_dir + "/.config/macnv/sdk.json";
	CHECK(user_sdk_json_path(env) == user_json, "user sdk.json path");

	SdkRegisterResult r = register_sdk(p, {}, env);
	CHECK(r.exit_code == 0 && r.sdk_json_written && r.sdk_json_path == user_json,
	      "register: %s", r.message.c_str());
	JsonValue written = parse_json(read_file(user_json));
	CHECK(field(written, "prefix").as_string() == p.root, "written prefix");
	CHECK(field(field(written, "libs"), "cudart").is_string(), "written libs.cudart");
	for (const auto &entry : fs::directory_iterator(env.home_dir + "/.config/macnv"))
		CHECK(entry.path().filename() == "sdk.json", "no temp file left: %s",
		      entry.path().c_str());

	SdkDiscoveryStatus ds = inspect_sdk_discovery(p, env);
	CHECK(ds.user_sdk_json == user_json && ds.user_sdk_matches_prefix &&
	              ds.sdk_json_matches_prefix,
	      "discovery after register");

	/* Another prefix's registration is left alone unless --all. */
	write_file(user_json, "{\"schema_version\": 1, \"prefix\": \"/opt/other\"}\n");
	ds = inspect_sdk_discovery(p, env);
	CHECK(!ds.sdk_json_matches_prefix && !ds.user_sdk_matches_prefix, "foreign sdk.json");
	r = unregister_sdk(p, {}, env);
	CHECK(r.exit_code == 0 && !r.sdk_json_removed && exists(user_json),
	      "unregister keeps a foreign sdk.json");
	SdkRegisterOptions all;
	all.all = true;
	r = unregister_sdk(p, all, env);
	CHECK(r.exit_code == 0 && r.sdk_json_removed && !exists(user_json), "unregister --all");

	/* Never write through a symlink. */
	const std::string victim = t.path() + "/victim.txt";
	write_file(victim, "keep");
	fs::create_directories(env.home_dir + "/.config/macnv");
	fs::create_symlink(victim, user_json);
	r = register_sdk(p, {}, env);
	CHECK(r.exit_code == 1 && read_file(victim) == "keep", "symlinked sdk.json refused: %s",
	      r.message.c_str());
	::unlink(user_json.c_str());

	/* --system targets the system pointer. */
	SdkRegisterOptions sys;
	sys.system = true;
	r = register_sdk(p, sys, env);
	CHECK(r.exit_code == 0 && exists(env.system_sdk_json) && !exists(user_json),
	      "register --system");
	ds = inspect_sdk_discovery(p, env);
	CHECK(ds.system_sdk_matches_prefix && ds.sdk_json_matches_prefix &&
	              ds.user_sdk_json.empty(),
	      "system pointer is followed without a user pointer");
	r = unregister_sdk(p, sys, env);
	CHECK(r.exit_code == 0 && r.sdk_json_removed && !exists(env.system_sdk_json),
	      "unregister --system");

	/* In-tree checkouts need --force. */
	const InstallPaths tree = resolve_install_paths_from_exe(t.path() + "/repo/build/macnv");
	r = register_sdk(tree, {}, env);
	CHECK(r.exit_code == 1 && !exists(user_json), "in-tree register refused without --force");
	SdkRegisterOptions force;
	force.force = true;
	r = register_sdk(tree, force, env);
	CHECK(r.exit_code == 0 && exists(user_json), "in-tree register --force");
	::unlink(user_json.c_str());

	/* End to end through `macnv sdk` with $HOME pointing at the scratch home. */
	ScopedEnv home("HOME", env.home_dir.c_str());
	int rc = -1;
	std::string out = capture_stdout([&] { return cmd_sdk(p, {"register"}); }, rc);
	CHECK(rc == 0 && exists(user_json), "sdk register: %s", out.c_str());
	out = capture_stdout([&] { return cmd_sdk(p, {"unregister"}); }, rc);
	CHECK(rc == 0 && !exists(user_json), "sdk unregister: %s", out.c_str());
	CHECK(cmd_sdk(p, {"register", "--all"}) == 2, "register rejects --all");
	CHECK(cmd_sdk(p, {"unregister", "--force"}) == 2, "unregister rejects --force");
	report("sdk_register_unregister");
}

void test_sdk_info_json()
{
	TempDir t("sdkinfo");
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	SdkRegistrationEnv env;
	env.home_dir = t.path() + "/home";
	env.system_sdk_json = t.path() + "/system/sdk.json";
	(void)register_sdk(p, {}, env);

	JsonValue info = parse_json(format_sdk_info_json(p, env, nullptr, "/tmp/x.sock"));
	CHECK(field(info, "layout").as_string() == "installed", "layout");
	CHECK(field(info, "socket").as_string() == "/tmp/x.sock", "socket override");
	CHECK(field(field(info, "daemon"), "online").is_bool() &&
	              !field(field(info, "daemon"), "online").as_bool(),
	      "offline daemon");
	CHECK(field(field(info, "discovery"), "sdk_json_matches_prefix").as_bool(),
	      "discovery matches after register");
	CHECK(field(info, "cuda_sysroot").is_null(), "no sysroot staged");

	struct macnv_telemetry_resp telem = {};
	telem.pci_vendor_id = 0x10de;
	telem.pci_device_id = 0x2204;
	std::snprintf(telem.gpu_name, sizeof(telem.gpu_name), "NVIDIA GeForce RTX 3090");
	std::snprintf(telem.sm_arch, sizeof(telem.sm_arch), "sm_86");
	telem.vram_total_bytes = 24ull << 30;
	info = parse_json(format_sdk_info_json(p, env, &telem, "/tmp/x.sock"));
	const JsonValue &d = field(info, "daemon");
	CHECK(field(d, "online").as_bool() && field(d, "pci_id").as_string() == "10de:2204" &&
	              field(d, "sm_arch").as_string() == "sm_86" &&
	              field(d, "vram_total_bytes").as_int() == static_cast<int64_t>(24ull << 30),
	      "online daemon fields");
	const std::string human = format_sdk_info_human(p, env, &telem, "/tmp/x.sock");
	CHECK(contains(human, "NVIDIA GeForce RTX 3090") && contains(human, "10de:2204"),
	      "human info: %s", human.c_str());

	ScopedEnv home("HOME", env.home_dir.c_str());
	int rc = -1;
	const std::string sock = t.path() + "/absent.sock";
	const std::string out = capture_stdout(
		[&] { return cmd_sdk(p, {"info", "--json", "--socket", sock}); }, rc);
	info = parse_json(out);
	CHECK(rc == 0 && !field(field(info, "daemon"), "online").as_bool() &&
	              field(field(info, "daemon"), "socket").as_string() == sock,
	      "sdk info --json offline: %s", out.c_str());
	CHECK(cmd_sdk(p, {"info", "--socket"}) == 2, "--socket needs a value");
	report("sdk_info_json");
}

void test_exec_env_and_validation()
{
	TempDir t("exec");
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");

	CHECK(cmd_exec(p, {}) == 2, "exec without runtime");
	CHECK(cmd_exec(p, {"bogus", "--", "/usr/bin/true"}) == 2, "unknown runtime");
	CHECK(cmd_exec(p, {"cuda"}) == 2, "missing command");
	CHECK(cmd_exec(p, {"cuda", "--"}) == 2, "missing command after --");
	int rc = -1;
	(void)capture_stdout([&] { return cmd_exec(p, {"--help"}); }, rc);
	CHECK(rc == 0, "exec --help");

	std::vector<std::pair<std::string, std::string>> env;
	std::string err;
	auto value_of = [&](const char *name) -> std::string {
		for (const auto &kv : env) {
			if (kv.first == name)
				return kv.second;
		}
		return "<unset>";
	};
	{
		ScopedEnv dyld("DYLD_LIBRARY_PATH", "/prev/lib");
		ScopedEnv sock("MACNV_SOCKET", "/tmp/mine.sock");
		CHECK(build_exec_env(p, "nv", env, err) == 0, "nv alias: %s", err.c_str());
		CHECK(value_of("MACNV_HOME") == p.root, "MACNV_HOME");
		CHECK(value_of("MACNV_CUDA_LIB") == p.lib_dir + "/libcuda.dylib", "MACNV_CUDA_LIB");
		CHECK(value_of("MACNV_CUDART_LIB") == p.lib_dir + "/libcudart.dylib", "CUDART");
		CHECK(value_of("MACNV_CUBLAS_LIB") == p.lib_dir + "/libcublas.dylib", "CUBLAS");
		CHECK(value_of("MACNV_WIRE_LIB") == p.lib_dir + "/libmacnv_wire.dylib", "WIRE");
		CHECK(value_of("MACNV_METAL_LIB") == "<unset>", "no Metal library yet");
		CHECK(value_of("MACNV_SOCKET") == "<unset>", "a caller's MACNV_SOCKET is kept");
		CHECK(value_of("DYLD_LIBRARY_PATH") == p.lib_dir + ":/prev/lib", "DYLD %s",
		      value_of("DYLD_LIBRARY_PATH").c_str());
	}
	CHECK(build_exec_env(p, "metal", env, err) == -ENOENT, "metal needs libmacnv_metal");
	write_file(p.lib_dir + "/libmacnv_metal.dylib", "metal");
	CHECK(build_exec_env(p, "metal", env, err) == 0 &&
	              value_of("MACNV_METAL_LIB") == p.lib_dir + "/libmacnv_metal.dylib",
	      "metal runtime");
	CHECK(build_exec_env(p, "rocm", env, err) == -EINVAL, "unknown runtime rejected");
	::unlink((p.lib_dir + "/libcuda.dylib").c_str());
	CHECK(build_exec_env(p, "cuda", env, err) == -ENOENT, "cuda needs libcuda");
	CHECK(cmd_exec(p, {"cuda", "--", "/usr/bin/true"}) == 1, "missing libcuda is a failure");
	write_file(p.lib_dir + "/libcuda.dylib", "lib");

	/* The child really runs with the environment applied. (DYLD_* is checked through
	 * build_exec_env above: SIP strips it before a protected /bin/sh starts.) */
	const std::string out_file = t.path() + "/child.env";
	std::fflush(stdout);
	const pid_t pid = ::fork();
	if (pid == 0) {
		const int crc =
			cmd_exec(p, {"cuda", "--", "/bin/sh", "-c",
		                     "printf '%s|%s|%s' \"$MACNV_CUDA_LIB\" \"$MACNV_HOME\" "
		                     "\"$MACNV_WIRE_LIB\" > '" +
		                             out_file + "'"});
		_exit(crc);
	}
	int ws = 0;
	while (::waitpid(pid, &ws, 0) < 0 && errno == EINTR) {}
	CHECK(WIFEXITED(ws) && WEXITSTATUS(ws) == 0, "exec child status");
	CHECK(read_file(out_file) == p.lib_dir + "/libcuda.dylib|" + p.root + "|" + p.lib_dir +
	                                     "/libmacnv_wire.dylib",
	      "child environment: %s", read_file(out_file).c_str());
	report("exec_env_and_validation");
}

void test_version_json()
{
	TempDir t("version");
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	int rc = -1;
	std::string out = capture_stdout([&] { return cmd_version(p, {"--json"}); }, rc);
	JsonValue v = parse_json(out);
	CHECK(rc == 0 && field(v, "version").as_string() == "9.8.7" &&
	              field(v, "prefix").as_string() == p.root &&
	              field(v, "layout").as_string() == "installed" &&
	              field(v, "build_id").is_string(),
	      "version --json: %s", out.c_str());
	out = capture_stdout([&] { return cmd_version(p, {}); }, rc);
	CHECK(rc == 0 && out.rfind("macnv 9.8.7 (build ", 0u) == 0u, "version text: %s",
	      out.c_str());
	CHECK(cmd_version(p, {"--bogus"}) == 2, "unknown version flag");
	report("version_json");
}

void test_app_list_and_lifecycle()
{
	TempDir t("app");
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	const std::string recipes = p.libexec_dir + "/recipes";
	const std::string args_file = t.path() + "/run.args";
	write_file(recipes + "/llama/run.sh",
	           "printf '%s\\n' \"$@\" > '" + args_file + "'\nexit 3\n");
	write_file(recipes + "/llama/install.sh",
	           "printf '%s\\n' \"$@\" > '" + args_file + "'\nexit 0\n");
	write_file(recipes + "/sd/run.sh", "printf '%s\\n' \"$@\" > '" + args_file + "'\n");
	for (const char *script : {"run.sh", "install.sh", "bottle.sh"})
		write_file(recipes + "/gaming/" + script,
		           std::string("printf '%s\\n' \"$0\" \"$@\" > '") + args_file +
		                   "'\nexit 4\n");

	CHECK(is_known_app_recipe("llama") && is_known_app_recipe("sd") &&
	              is_known_app_recipe("gaming"),
	      "known apps");
	CHECK(!is_known_app_recipe("loom"), "unknown app");
	CHECK(app_target_prefix(p) == p.root, "installed prefix hosts apps");
	CHECK(find_app_recipe_dir(p, "llama") == recipes + "/llama", "installed recipe dir");
	CHECK(!is_app_installed(p, "llama"), "llama not installed yet");
	CHECK(cmd_app(p, {"run", "llama", "-m", "m.gguf"}) == 1, "run fails fast when missing");
	CHECK(cmd_app(p, {"bench", "sd"}) == 2, "sd has no bench");
	CHECK(cmd_app(p, {"run", "loom"}) == 2, "unknown app is a usage error");
	CHECK(cmd_app(p, {"run"}) == 2, "missing app name");
	CHECK(cmd_app(p, {"frobnicate", "llama"}) == 2, "unknown app subcommand");

	write_file(p.root + "/apps/llama/bin/llama-server", "#!/bin/sh\n", 0755);
	CHECK(is_app_installed(p, "llama") && !is_app_installed(p, "sd"), "llama installed");
	int rc = -1;
	const std::string out = capture_stdout([&] { return cmd_app(p, {"list", "--json"}); }, rc);
	const JsonValue list = parse_json(out);
	CHECK(rc == 0 && field(list, "prefix").as_string() == p.root, "app list --json prefix");
	const auto &apps = field(list, "apps").as_array();
	CHECK(apps.size() == 3u, "three apps");
	if (apps.size() == 3u) {
		CHECK(field(apps[0], "name").as_string() == "llama" &&
		              field(apps[0], "installed").as_bool() &&
		              field(apps[0], "recipe_dir").as_string() == recipes + "/llama",
		      "llama entry");
		CHECK(field(apps[1], "name").as_string() == "sd" &&
		              !field(apps[1], "installed").as_bool(),
		      "sd entry");
		CHECK(field(apps[2], "name").as_string() == "gaming" &&
		              !field(apps[2], "installed").as_bool() &&
		              field(apps[2], "recipe_dir").as_string() == recipes + "/gaming",
		      "gaming entry");
	}
	const std::string text = capture_stdout([&] { return cmd_app(p, {"list"}); }, rc);
	CHECK(rc == 0 && contains(text, "gaming") && contains(text, "[not installed]"),
	      "app list includes gaming: %s", text.c_str());

	/* run/serve/bench go to run.sh with the prefix and mode; install to install.sh. */
	auto run_child = [&](const std::vector<std::string> &argv) {
		std::fflush(stdout);
		const pid_t pid = ::fork();
		if (pid == 0)
			_exit(cmd_app(p, argv));
		int ws = 0;
		while (::waitpid(pid, &ws, 0) < 0 && errno == EINTR) {}
		return WIFEXITED(ws) ? WEXITSTATUS(ws) : -1;
	};
	CHECK(run_child({"bench", "llama", "-m", "m.gguf", "--", "-r", "2"}) == 3,
	      "run.sh exit status is forwarded");
	CHECK(read_file(args_file) == "--prefix\n" + p.root + "\nbench\n-m\nm.gguf\n--\n-r\n2\n",
	      "run.sh args: %s", read_file(args_file).c_str());
	CHECK(run_child({"install", "llama", "--cuda-only"}) == 0, "install.sh runs");
	CHECK(read_file(args_file) == "--prefix\n" + p.root + "\n--cuda-only\n",
	      "install.sh args: %s", read_file(args_file).c_str());

	write_file(p.root + "/apps/sd/bin/sd-cli", "#!/bin/sh\n", 0755);
	CHECK(run_child({"run", "sd", "--", "--help"}) == 0 &&
	              read_file(args_file) == "--prefix\n" + p.root + "\nrun\n--\n--help\n",
	      "sd help must reach the app: %s", read_file(args_file).c_str());

	/* gaming: sentinel is apps/gaming/bin/macnv-wine; bottle needs no installation. */
	const std::string recipe_script = recipes + "/gaming/";
	auto gaming_args = [&](const char *script, const std::vector<std::string> &rest) {
		return recipe_script + script + "\n--prefix\n" + p.root + "\n" + [&] {
			std::string s;
			for (const auto &a : rest)
				s += a + "\n";
			return s;
		}();
	};
	CHECK(cmd_app(p, {"bottle", "llama"}) == 2, "only gaming has bottles");
	CHECK(cmd_app(p, {"bottle"}) == 2, "bottle needs an app name");
	CHECK(run_child({"run", "gaming", "--", "game.exe"}) == 1, "run needs gaming installed");
	CHECK(run_child({"bench", "gaming", "--dry-run"}) == 1, "bench needs gaming installed");
	CHECK(run_child({"install", "gaming", "--no-vulkan-loader"}) == 4,
	      "gaming install.sh runs");
	CHECK(read_file(args_file) == gaming_args("install.sh", {"--no-vulkan-loader"}),
	      "gaming install args: %s", read_file(args_file).c_str());
	CHECK(run_child({"bottle", "gaming", "enable", "Steam", "--dry-run"}) == 4,
	      "gaming bottle.sh runs");
	CHECK(read_file(args_file) == gaming_args("bottle.sh", {"enable", "Steam", "--dry-run"}),
	      "gaming bottle args: %s", read_file(args_file).c_str());
	CHECK(!is_app_installed(p, "gaming"), "gaming not installed yet");
	write_file(p.root + "/apps/gaming/bin/macnv-wine", "#!/bin/sh\n", 0755);
	CHECK(is_app_installed(p, "gaming"), "macnv-wine is the gaming sentinel");
	CHECK(run_child({"run", "gaming", "--", "bottle"}) == 4 &&
	              read_file(args_file) == gaming_args("run.sh", {"run", "--", "bottle"}),
	      "gaming run preserves the escape for a game named bottle: %s",
	      read_file(args_file).c_str());
	CHECK(run_child({"run", "gaming", "--", "--", "--literal-game-arg"}) == 4 &&
	              read_file(args_file) ==
	                      gaming_args("run.sh", {"run", "--", "--", "--literal-game-arg"}),
	      "gaming run keeps both separators: %s", read_file(args_file).c_str());
	CHECK(run_child({"run", "gaming", "game.exe", "--", "-x"}) == 4 &&
	              read_file(args_file) ==
	                      gaming_args("run.sh", {"run", "game.exe", "--", "-x"}),
	      "gaming run preserves in-game arguments: %s", read_file(args_file).c_str());

	CHECK(run_child({"bench", "gaming", "--", "bench"}) == 4 &&
	              read_file(args_file) == gaming_args("run.sh", {"bench", "--", "bench"}),
	      "gaming bench forwards its arguments untouched: %s", read_file(args_file).c_str());
	CHECK(run_child({"bench", "gaming", "--help"}) == 4 &&
	              read_file(args_file) == gaming_args("run.sh", {"bench", "--help"}),
	      "gaming bench --help reaches run.sh: %s", read_file(args_file).c_str());

	/* `macnv gaming <install|bottle|run|bench>` is the same recipe through a shortcut. */
	CHECK(cmd_gaming(p, {}) == 2, "gaming without a command");
	CHECK(cmd_gaming(p, {"frobnicate"}) == 2, "unknown gaming command");
	const std::string gaming_help =
		capture_stdout([&] { return cmd_gaming(p, {"--help"}); }, rc);
	CHECK(rc == 0 && contains(gaming_help, "macnv gaming <command>") &&
	              contains(gaming_help, "install") && contains(gaming_help, "bottle") &&
	              contains(gaming_help, "run"),
	      "gaming --help: %s", gaming_help.c_str());
	auto gaming_child = [&](const InstallPaths &paths, const std::vector<std::string> &argv) {
		std::fflush(stdout);
		const pid_t pid = ::fork();
		if (pid == 0)
			_exit(cmd_gaming(paths, argv));
		int ws = 0;
		while (::waitpid(pid, &ws, 0) < 0 && errno == EINTR) {}
		return WIFEXITED(ws) ? WEXITSTATUS(ws) : -1;
	};
	CHECK(gaming_child(p, {"install", "--reconfigure"}) == 4 &&
	              read_file(args_file) == gaming_args("install.sh", {"--reconfigure"}),
	      "gaming install shortcut: %s", read_file(args_file).c_str());
	CHECK(gaming_child(p, {"bench", "--dry-run", "--scenario", "x"}) == 4 &&
	              read_file(args_file) ==
	                      gaming_args("run.sh", {"bench", "--dry-run", "--scenario", "x"}),
	      "gaming bench shortcut: %s", read_file(args_file).c_str());
	CHECK(gaming_child(p, {"bottle", "list"}) == 4 &&
	              read_file(args_file) == gaming_args("bottle.sh", {"list"}),
	      "gaming bottle shortcut: %s", read_file(args_file).c_str());
	const auto keg = t.path() + "/Cellar/macnv/0.2.0";
	const auto brew = make_fake_prefix(keg + "/libexec");
	const auto brew_var_apps = t.path() + "/var/macnv/apps";
	fs::create_directories(t.path() + "/opt");
	fs::create_directories(brew_var_apps);
	fs::create_directory_symlink(keg, t.path() + "/opt/macnv");
	fs::create_directory_symlink("../../../../var/macnv/apps", keg + "/libexec/apps");
	write_file(brew.libexec_dir + "/recipes/gaming/bottle.sh",
	           "printf '%s\\n' \"$@\" > '" + args_file + "'\n");
	write_file(brew.libexec_dir + "/recipes/gaming/install.sh",
	           "printf '%s\\n' \"$@\" > '" + args_file + "'\n");
	const std::string brew_opt = t.path() + "/opt/macnv/libexec";
	CHECK(app_target_prefix(brew) == brew_opt,
	      "Homebrew app_target_prefix uses stable opt prefix: %s",
	      app_target_prefix(brew).c_str());
	{
		const JsonValue brew_list = parse_json(format_app_list_json(brew));
		CHECK(field(brew_list, "prefix").as_string() == brew_opt,
		      "Homebrew app list --json prefix uses opt: %s",
		      field(brew_list, "prefix").as_string().c_str());
		const auto &brew_apps = field(brew_list, "apps").as_array();
		CHECK(brew_apps.size() == 3u, "Homebrew app list has three apps");
		if (brew_apps.size() == 3u) {
			for (const auto &entry : brew_apps) {
				const std::string name = field(entry, "name").as_string();
				CHECK(field(entry, "bin_dir").as_string() ==
				              brew_opt + "/apps/" + name + "/bin",
				      "Homebrew bin_dir uses opt for %s: %s", name.c_str(),
				      field(entry, "bin_dir").as_string().c_str());
			}
			CHECK(field(brew_apps[2], "recipe_dir").as_string() ==
			              brew_opt + "/libexec/macnv/recipes/gaming",
			      "Homebrew recipe_dir uses opt: %s",
			      field(brew_apps[2], "recipe_dir").as_string().c_str());
		}
	}
	CHECK(gaming_child(brew, {"bottle", "enable", "Steam"}) == 0 &&
	              read_file(args_file) == "--prefix\n" + brew_opt + "\nenable\nSteam\n",
	      "bottle configuration needs a stable prefix: %s", read_file(args_file).c_str());
	const std::string want_install_args = "--prefix\n" + brew_opt + "\n--no-vulkan-loader\n";
	CHECK(gaming_child(brew, {"install", "--no-vulkan-loader"}) == 0 &&
	              read_file(args_file) == want_install_args,
	      "Homebrew gaming install uses stable prefix: %s", read_file(args_file).c_str());
	write_file(brew_var_apps + "/gaming/bin/macnv-wine", "#!/bin/sh\n", 0755);
	write_file(brew_var_apps + "/gaming/lib/libvulkan.1.dylib", "stub\n", 0644);
	write_file(keg + "/libexec/lib/libvulkan_nouveau.dylib", "stub\n", 0644);
	write_file(
		keg + "/libexec/share/vulkan/icd.d/nouveau_icd.json",
		R"({"ICD":{"api_version":"1.4.321","library_path":"../../../lib/libvulkan_nouveau.dylib"}})");
	CHECK(is_app_installed(brew, "gaming"), "Homebrew gaming visible through var/macnv/apps");
	/* Simulate brew upgrade 0.2.0 -> 0.3.0 (deleting 0.2.0): persisted app survives. */
	const auto keg_next = t.path() + "/Cellar/macnv/0.3.0";
	const auto brew_next = make_fake_prefix(keg_next + "/libexec");
	fs::create_directory_symlink("../../../../var/macnv/apps", keg_next + "/libexec/apps");
	write_file(keg_next + "/libexec/lib/libvulkan_nouveau.dylib", "stub\n", 0644);
	write_file(
		keg_next + "/libexec/share/vulkan/icd.d/nouveau_icd.json",
		R"({"ICD":{"api_version":"1.4.321","library_path":"../../../lib/libvulkan_nouveau.dylib"}})");
	fs::remove(t.path() + "/opt/macnv");
	fs::create_directory_symlink(keg_next, t.path() + "/opt/macnv");
	fs::remove_all(keg);
	CHECK(is_app_installed(brew_next, "gaming"),
	      "persisted gaming app survives Homebrew keg upgrade");
	{
		ScopedEnv sdl("SDL_VULKAN_LIBRARY", nullptr);
		ScopedEnv icd("MACNV_VULKAN_ICD", nullptr);
		std::vector<std::pair<std::string, std::string>> vk_env;
		std::string vk_err;
		const int vk_rc = build_exec_env(brew_next, "vulkan", vk_env, vk_err);
		auto vk_val = [&](const char *name) -> std::string {
			for (const auto &kv : vk_env) {
				if (kv.first == name)
					return kv.second;
			}
			return {};
		};
		const std::string want_icd = brew_opt + "/share/vulkan/icd.d/nouveau_icd.json";
		const std::string want_sdl = brew_opt + "/apps/gaming/lib/libvulkan.1.dylib";
		CHECK(vk_rc == 0 && vk_val("VK_DRIVER_FILES") == want_icd &&
		              vk_val("VK_ICD_FILENAMES") == want_icd &&
		              vk_val("SDL_VULKAN_LIBRARY") == want_sdl,
		      "exec vulkan uses stable Homebrew paths (rc=%d err=%s drv=%s icd=%s sdl=%s)",
		      vk_rc, vk_err.c_str(), vk_val("VK_DRIVER_FILES").c_str(),
		      vk_val("VK_ICD_FILENAMES").c_str(), vk_val("SDL_VULKAN_LIBRARY").c_str());
		for (const auto &kv : vk_env) {
			CHECK(!contains(kv.second, "/Cellar/"),
			      "exec vulkan env %s must not reference /Cellar/: %s",
			      kv.first.c_str(), kv.second.c_str());
		}
	}
	{
		ScopedEnv home_env("MACNV_HOME", nullptr);
		ScopedEnv cuda_env_var("MACNV_CUDA_LIB", nullptr);
		ScopedEnv cudart_env("MACNV_CUDART_LIB", nullptr);
		ScopedEnv cublas_env("MACNV_CUBLAS_LIB", nullptr);
		ScopedEnv wire_env("MACNV_WIRE_LIB", nullptr);
		ScopedEnv dyld_env("DYLD_LIBRARY_PATH", nullptr);
		std::vector<std::pair<std::string, std::string>> cuda_env;
		std::string cuda_err;
		const int cuda_rc = build_exec_env(brew_next, "cuda", cuda_env, cuda_err);
		auto cuda_val = [&](const char *name) -> std::string {
			for (const auto &kv : cuda_env) {
				if (kv.first == name)
					return kv.second;
			}
			return {};
		};
		CHECK(cuda_rc == 0 && cuda_val("MACNV_HOME") == brew_opt &&
		              cuda_val("MACNV_CUDA_LIB") == brew_opt + "/lib/libcuda.dylib" &&
		              cuda_val("MACNV_CUDART_LIB") == brew_opt + "/lib/libcudart.dylib" &&
		              cuda_val("MACNV_CUBLAS_LIB") == brew_opt + "/lib/libcublas.dylib" &&
		              cuda_val("MACNV_WIRE_LIB") == brew_opt + "/lib/libmacnv_wire.dylib" &&
		              cuda_val("DYLD_LIBRARY_PATH") == brew_opt + "/lib",
		      "exec cuda uses stable Homebrew paths (rc=%d err=%s home=%s cuda=%s)",
		      cuda_rc, cuda_err.c_str(), cuda_val("MACNV_HOME").c_str(),
		      cuda_val("MACNV_CUDA_LIB").c_str());
		for (const auto &kv : cuda_env) {
			CHECK(!contains(kv.second, "/Cellar/"),
			      "exec cuda env %s must not reference /Cellar/: %s", kv.first.c_str(),
			      kv.second.c_str());
		}
	}
	(void)capture_stdout([&] { return cmd_app(brew_next, {"remove", "gaming"}); }, rc);
	CHECK(rc == 0 && !exists(brew_var_apps + "/gaming") &&
	              fs::is_symlink(keg_next + "/libexec/apps"),
	      "remove deletes only apps/gaming and preserves the libexec/apps symlink");
	CHECK(gaming_child(p, {"run", "--crossover", "game.exe"}) == 4 &&
	              read_file(args_file) ==
	                      gaming_args("run.sh", {"run", "--crossover", "game.exe"}),
	      "gaming run shortcut: %s", read_file(args_file).c_str());
	(void)capture_stdout([&] { return cmd_app(p, {"remove", "gaming"}); }, rc);
	CHECK(rc == 0 && !exists(p.root + "/apps/gaming"), "remove deletes apps/gaming");

	(void)capture_stdout([&] { return cmd_app(p, {"remove", "llama"}); }, rc);
	CHECK(rc == 0 && !exists(p.root + "/apps/llama") && exists(p.lib_dir + "/libcuda.dylib"),
	      "remove deletes only apps/llama");
	(void)capture_stdout([&] { return cmd_app(p, {"remove", "llama"}); }, rc);
	CHECK(rc == 0, "removing an absent app succeeds");
	report("app_list_and_lifecycle");
}

/* ------------------------------------------------------------------------- */
/* Fake host for doctor and setup                                            */
/* ------------------------------------------------------------------------- */

constexpr const char *kCodesignOutput =
	"Identifier=org.tinygrad.tinygpu\nTeamIdentifier=9YG3G8543N\n";
constexpr const char *kDextActiveLine = "*\t*\t9YG3G8543N\torg.tinygrad.tinygpu.driver2\t"
					"TinyGPU\t[activated enabled]\n";

struct FakeHost {
	std::string macos = "15.4.1";
	std::string sip = "System Integrity Protection status: enabled.\n";
	std::string ioreg;
	bool codesign_ok = true;
	bool dext_active = true;
	bool firmware_ok = true;
	int firmware_err = -ENOENT;
	bool daemon_up = false;
	std::string daemon_version = "9.8.7";
	int daemon_queries = 0;
	std::vector<std::string> fw_chips_checked;

	DoctorProbes probes()
	{
		DoctorProbes pr;
		pr.run_cmd = [this](const std::vector<std::string> &argv, std::string &out) {
			out.clear();
			const std::string &bin = argv[0];
			if (bin == "/usr/bin/sw_vers") {
				out = macos + "\n";
				return 0;
			}
			if (bin == "/usr/bin/csrutil") {
				out = sip;
				return 0;
			}
			if (bin == "/usr/bin/codesign") {
				if (!codesign_ok)
					return 1;
				if (argv[1] == "-dv")
					out = kCodesignOutput;
				return 0;
			}
			if (bin == "/usr/bin/systemextensionsctl") {
				out = "1 extension(s)\n";
				if (dext_active)
					out += kDextActiveLine;
				return 0;
			}
			if (bin == "/usr/sbin/ioreg") {
				out = ioreg;
				return 0;
			}
			return 127;
		};
		pr.query_daemon = [this](const std::string &, struct macnv_telemetry_resp *t) {
			++daemon_queries;
			if (!daemon_up)
				return -MACNV_LX_ECONNREFUSED;
			std::memset(t, 0, sizeof(*t));
			t->pci_vendor_id = 0x10de;
			t->pci_device_id = 0x2204;
			std::snprintf(t->gpu_name, sizeof(t->gpu_name), "NVIDIA GeForce RTX 3090");
			std::snprintf(t->sm_arch, sizeof(t->sm_arch), "sm_86");
			std::snprintf(t->daemon_version, sizeof(t->daemon_version), "%s",
			              daemon_version.c_str());
			t->sensor_valid_mask = MACNV_SENSOR_VRAM_VALID | MACNV_SENSOR_TEMP_VALID;
			t->vram_total_bytes = 24ull << 30;
			t->vram_free_bytes = 20ull << 30;
			t->gpu_temp_mc = 41500;
			return 0;
		};
		pr.file_exists = [](const std::string &path) { return exists(path); };
		pr.is_arm64 = [] { return true; };
		pr.verify_firmware = [this](const std::string &, const std::string &chip,
		                            std::string &err) {
			fw_chips_checked.push_back(chip);
			if (firmware_ok)
				return 0;
			err = "fake firmware failure for " + chip;
			return firmware_err;
		};
		pr.inspect_discovery = [](const InstallPaths &) { return SdkDiscoveryStatus{}; };
		return pr;
	}
};

const char *kIoregNvidia =
	"+-o GPU@0  <class IOPCIDevice>\n"
	"    |   \"compatible\" = <\"pci10de,1612\",\"pci10de,2204\",\"pciclass,030000\">\n"
	"+-o HDMI@0,1  <class IOPCIDevice>\n"
	"    |   \"compatible\" = <\"pci10de,1612\",\"pci10de,1aef\",\"pciclass,040300\">\n";
const char *kIoregAmd =
	"+-o GPU@1  <class IOPCIDevice>\n"
	"    |   \"compatible\" = <\"pci1002,0e3b\",\"pci1002,7551\",\"pciclass,030000\">\n";

CheckStatus status_of(const std::vector<DoctorCheck> &checks, const char *name)
{
	const DoctorCheck *c = find_doctor_check(checks, name);
	CHECK(c != nullptr, "missing check %s", name);
	return c ? c->status : CheckStatus::Fail;
}

// Produce the build artifacts offline; let the CLI stage and register them.
void stage_nvk_builder(const InstallPaths &p)
{
	write_file(p.libexec_dir + "/nvk/scripts/build-nvk.sh", R"(#!/bin/sh
set -eu
mkdir -p "$4/install/lib" "$4/install/share/vulkan/icd.d" "$4/install/share/drirc.d"
echo driver > "$4/install/lib/libvulkan_nouveau.dylib"
echo '{"ICD":{"api_version":"1.4.321","library_path":"../../../lib/libvulkan_nouveau.dylib"}}' > "$4/install/share/vulkan/icd.d/nouveau_icd.json"
echo '<driconf/>' > "$4/install/share/drirc.d/00-mesa-defaults.conf"
echo '<driconf/>' > "$4/install/share/drirc.d/00-nvk-defaults.conf"
)",
	           0755);
}

void test_nvk_registration_refresh()
{
	TempDir t("nvk_refresh");
	ScopedEnv home("HOME", t.path().c_str());
	ScopedEnv data("XDG_DATA_HOME", (t.path() + "/data").c_str());
	const auto p = make_fake_prefix(t.path() + "/prefix");
	stage_nvk_builder(p);
	auto env = make_default_sdk_registration_env();
	env.homebrew_icds.clear();
	const auto user = user_vulkan_icd_path(env.home_dir);
	const auto sdk = user_sdk_json_path(env);
	const auto lib = p.root + "/" + kVulkanLibrary;
	const auto drirc_mesa = p.root + "/" + kVulkanDrircMesa;
	const auto drirc_nvk = p.root + "/" + kVulkanDrircNvk;
	CHECK(cmd_sdk(p, {"register", "--no-vulkan"}) == 0, "opt out before NVK install");
	CHECK(cmd_runtime(p, {"install", "nvk"}) == 0 && !exists(user),
	      "NVK install respects loader opt-out");
	CHECK(exists(drirc_mesa) && exists(drirc_nvk), "NVK install stages share/drirc.d configs");
	auto json = parse_json(read_file(sdk));
	CHECK(field(json, "vulkan_icd_disabled").as_bool() &&
	              field(field(json, "libraries"), "vulkan").as_string() == lib,
	      "refresh keeps the opt-out and publishes the SDK path");
	CHECK(register_sdk(p, {}, env).exit_code == 0 && vulkan_icd_target(user) == lib &&
	              !parse_json(read_file(sdk)).find("vulkan_icd_disabled"),
	      "plain registration re-enables loader discovery");
	CHECK(cmd_runtime(p, {"remove", "nvk"}) == 0 && !exists(user) && !exists(drirc_mesa) &&
	              !exists(drirc_nvk),
	      "remove NVK cleans ICD and drirc.d");
	CHECK(register_sdk(p, {}, env).exit_code == 0 && !exists(user), "register before NVK");
	CHECK(cmd_runtime(p, {"install", "nvk"}) == 0 && exists(drirc_nvk), "reinstall NVK");
	std::string err;
	// Exercise refresh without any shared ICD, even on hosts with Homebrew macnv.
	CHECK(refresh_vulkan_registration(p, env, err) == 0 && vulkan_icd_target(user) == lib,
	      "a registration without the opt-out picks up NVK: %s", err.c_str());
	report("nvk_registration_refresh");
}

void test_homebrew_nvk()
{
	TempDir t("brew_icd");
	ScopedEnv home("HOME", t.path().c_str());
	ScopedEnv data("XDG_DATA_HOME", (t.path() + "/data").c_str());
	const auto keg = t.path() + "/Cellar/macnv/1.0";
	const auto p = make_fake_prefix(keg + "/libexec");
	stage_nvk_builder(p);
	fs::create_directories(t.path() + "/opt");
	fs::create_directory_symlink(keg, t.path() + "/opt/macnv");
	const auto lib = p.root + "/" + kVulkanLibrary;
	const auto icd = p.root + "/" + kVulkanIcd;
	write_file(lib, "brew driver");
	write_file(
		icd,
		R"({"ICD":{"api_version":"1.4.321","library_path":"../../../lib/libvulkan_nouveau.dylib"}})");
	const auto manifest = keg + "/share/vulkan/icd.d/macnv_nouveau_icd.json";
	const auto shared = t.path() + "/share/vulkan/icd.d/macnv_nouveau_icd.json";
	fs::create_directories(fs::path(shared).parent_path());
	fs::create_symlink(manifest, shared);
	auto env = make_default_sdk_registration_env();
	env.homebrew_icds = {shared};
	const auto user = user_vulkan_icd_path(env.home_dir);
	auto publish = [&](const std::string &path) {
		auto doc = parse_json(read_file(icd));
		doc["ICD"]["library_path"] = path;
		write_file(manifest, json_stringify(doc));
		return register_sdk(p, {}, env);
	};
	auto result = publish(lib);
	CHECK(result.exit_code == 0 && contains(result.message, "Homebrew") &&
	              !contains(result.message, "warning") &&
	              !contains(result.message, "--force") && !exists(user),
	      "Homebrew already registers this driver: %s", result.message.c_str());
	result = publish("/other/lib/libvulkan_nouveau.dylib");
	CHECK(result.exit_code == 0 && contains(result.message, "warning") &&
	              contains(result.message, "--force") && !exists(user),
	      "different Homebrew driver requires an explicit override");

	const auto opt =
		resolve_install_paths_from_prefix(t.path() + "/opt/macnv/libexec", p.exe_path);
	publish(opt.root + "/" + kVulkanLibrary);
	const auto staged = read_file(icd);
	const auto linked = read_file(shared);
	for (const auto *prefix : {&p, &opt}) {
		for (const auto *action : {"install", "remove"}) {
			CHECK(cmd_runtime(*prefix, {action, "nvk"}) == 1,
			      "refuse Homebrew runtime %s nvk", action);
			CHECK(read_file(lib) == "brew driver" && read_file(icd) == staged &&
			              read_file(shared) == linked && !exists(p.manifest_path),
			      "runtime %s must not change Homebrew files", action);
		}
	}
	report("homebrew_nvk");
}

void test_vulkan_registration()
{
	TempDir t("vulkan");
	ScopedEnv home("HOME", t.path().c_str());
	ScopedEnv data("XDG_DATA_HOME", (t.path() + "/data").c_str());
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	const std::string lib = p.lib_dir + "/libvulkan_nouveau.dylib";
	const std::string icd = p.root + "/share/vulkan/icd.d/nouveau_icd.json";
	const std::string user = t.path() + "/data/vulkan/icd.d/macnv_nouveau_icd.json";
	const std::string brew = t.path() + "/brew/macnv_nouveau_icd.json";
	auto env = make_default_sdk_registration_env();
	env.homebrew_icds = {brew};
	std::vector<std::pair<std::string, std::string>> exec_env;
	std::string err;
	CHECK(build_exec_env(p, "vulkan", exec_env, err) == -ENOENT,
	      "missing NVK is not a usage error");
	write_file(lib, "driver");
	write_file(
		icd,
		R"({"file_format_version":"1.0.1","ICD":{"api_version":"1.4.321","library_path":"../../../lib/libvulkan_nouveau.dylib"}})");
	fs::remove(lib);
	CHECK(build_exec_env(p, "vulkan", exec_env, err) == -ENOENT,
	      "staged ICD without a driver is unusable");
	write_file(lib, "driver");
	CHECK(build_exec_env(p, "vulkan", exec_env, err) == 0,
	      "staged ICD can run before registration");
	CHECK(cmd_runtime(p, {"install", "nvk", "--source"}) == 2,
	      "missing Mesa checkout argument");
	CHECK(cmd_runtime(p, {"install", "nvk", "--source", t.path(), "--debug",
	                      "--reconfigure"}) == 1 &&
	              exists(icd) && exists(lib),
	      "a failed NVK build must preserve the installed runtime");
	CHECK(cmd_sdk(p, {"register", "--no-vulkan"}) == 0 && !exists(user),
	      "skip Vulkan registration");
	auto json = parse_json(read_file(user_sdk_json_path(env)));
	CHECK(field(field(json, "libraries"), "vulkan").as_string() == lib &&
	              field(json, "vulkan_icd").as_string() == icd,
	      "SDK paths with opt-out");
	const auto exports = format_sdk_env(p);
	CHECK(contains(exports, "MACNV_VULKAN_LIB=") && contains(exports, "MACNV_VULKAN_ICD=") &&
	              !contains(exports, "VK_DRIVER_FILES=") &&
	              !contains(exports, "VK_ICD_FILENAMES="),
	      "SDK env coexists with other drivers");
	CHECK(contains(format_sdk_info_human(p, env, nullptr, "/tmp/socket"), icd),
	      "human SDK info");
	write_file(brew, "{}");
	auto result = register_sdk(p, {}, env);
	CHECK(result.exit_code == 0 && contains(result.message, "Homebrew") && !exists(user),
	      "avoid duplicate Homebrew ICD");
	SdkRegisterOptions force;
	force.force = true;
	CHECK(register_sdk(p, force, env).exit_code == 0, "forced registration");
	auto doc = parse_json(read_file(user));
	CHECK(field(field(doc, "ICD"), "library_path").as_string() == lib &&
	              field(field(doc, "ICD"), "api_version").as_string() == "1.4.321",
	      "absolute library and staged API version");
	FakeHost host;
	auto probes = host.probes();
	probes.sdk_env = env;
	auto checks = [&] { return run_doctor_checks(p, "/tmp/none.sock", probes); };
	CHECK(status_of(checks(), "vulkan_discovery") == CheckStatus::Warn,
	      "duplicate registration");
	fs::remove(brew);
	auto good = checks();
	CHECK(status_of(good, "vulkan_icd") == CheckStatus::Pass &&
	              status_of(good, "vulkan_discovery") == CheckStatus::Pass,
	      "valid Vulkan installation");
	CHECK(contains(format_doctor_human(good), "[PASS] vulkan_discovery") &&
	              contains(format_doctor_json(good), "vulkan_icd"),
	      "doctor output");
	write_file(user, "not json");
	CHECK(status_of(checks(), "vulkan_discovery") == CheckStatus::Warn, "broken registration");
	write_file(
		user,
		R"({"ICD":{"api_version":"1.4.321","library_path":"/other/lib/libvulkan_nouveau.dylib"}})");
	CHECK(status_of(checks(), "vulkan_discovery") == CheckStatus::Warn, "stale registration");
	CHECK(unregister_sdk(p, {}, env).exit_code == 0 && exists(user),
	      "another prefix's registration survives");
	CHECK(register_sdk(p, {}, env).exit_code == 0 &&
	              unregister_sdk(p, {}, env).exit_code == 0 && !exists(user),
	      "unregister owned ICD");
	fs::create_symlink(icd, user);
	CHECK(register_sdk(p, {}, env).exit_code != 0 && fs::is_symlink(user),
	      "refuse user ICD symlink");
	fs::remove(user);
	CHECK(register_sdk(p, {}, env).exit_code == 0, "restore registration");
	{
		ScopedEnv lib_override("MACNV_VULKAN_LIB", icd.c_str());
		ScopedEnv icd_override("MACNV_VULKAN_ICD", lib.c_str());
		CHECK(find_vulkan_library(p) == icd && find_vulkan_icd(p) == lib,
		      "override resolution");
	}
	InstallManifest m;
	m.runtimes = {{"other", "1", {"lib/keep"}},
	              {"nvk", "26.2.4", {"lib/libvulkan_nouveau.dylib"}}};
	CHECK(save_install_manifest(p.manifest_path, m) == 0, "save runtime records");
	auto registered = parse_json(read_file(user_sdk_json_path(env)));
	registered["socket"] = "/tmp/custom-macnvd.sock";
	write_file(user_sdk_json_path(env), json_stringify(registered));
	CHECK(cmd_runtime(p, {"remove", "nvk"}) == 0 && !exists(user) && !exists(lib) &&
	              !exists(icd),
	      "remove staged runtime and registration");
	CHECK(load_install_manifest(p.manifest_path, m) == 0 && m.runtimes.size() == 1 &&
	              m.runtimes.front().name == "other",
	      "preserve unrelated runtimes");
	CHECK(!parse_json(read_file(user_sdk_json_path(env))).find("vulkan_icd"),
	      "refresh SDK after removal");
	CHECK(field(parse_json(read_file(user_sdk_json_path(env))), "socket").as_string() ==
	              "/tmp/custom-macnvd.sock",
	      "runtime removal preserves the configured socket");
	const InstallPaths tree = resolve_install_paths_from_exe(t.path() + "/src/build/macnv");
	const std::string root = tree.root + "/build/nvk/install";
	write_file(root + "/lib/libvulkan_nouveau.dylib", "lib");
	write_file(root + "/share/vulkan/icd.d/nouveau_icd.json", "{}");
	CHECK(find_vulkan_library(tree) == root + "/lib/libvulkan_nouveau.dylib" &&
	              find_vulkan_icd(tree) == root + "/share/vulkan/icd.d/nouveau_icd.json",
	      "in-tree lookup");
	report("vulkan_registration");
}

void test_doctor_checks()
{
	CHECK(find_pci_display_devices(kIoregNvidia, "10de") == std::vector<std::string>{"2204"},
	      "HDMI audio function is not a GPU");
	CHECK(find_pci_display_devices(std::string(kIoregNvidia) + kIoregAmd, "1002") ==
	              std::vector<std::string>{"7551"},
	      "AMD display device");
	CHECK(firmware_chip_for_device("2204") == "ga102" &&
	              firmware_chip_for_device("2684") == "ad102" &&
	              firmware_chip_for_device("2b85") == "gb202" &&
	              firmware_chip_for_device("1b06").empty() &&
	              firmware_chip_for_device("zz").empty(),
	      "device -> firmware chip");
	CHECK(macos_version_supported("15.0") && macos_version_supported("26.1\n") &&
	              !macos_version_supported("14.6.1") && !macos_version_supported(""),
	      "macOS 15.0+");

	TempDir t("doctor");
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	const std::string app = t.path() + "/TinyGPU.app";
	write_file(app + "/Contents/MacOS/TinyGPU", "bin", 0755);
	fs::create_directories(t.path() + "/fw/nvidia");
	ScopedEnv tg("MACNV_TINYGPU_APP", app.c_str());
	ScopedEnv fw("MACNV_FW_DIR", (t.path() + "/fw").c_str());

	FakeHost host;
	host.ioreg = std::string(kIoregNvidia) + kIoregAmd;
	auto checks = run_doctor_checks(p, "/tmp/none.sock", host.probes());
	const std::vector<std::string> order = {
		"host",   "tinygpu_app", "nvidia_gpu",    "firmware",   "cuda_sysroot",
		"prefix", "macnvd",      "sdk_discovery", "vulkan_icd", "vulkan_discovery"};
	CHECK(checks.size() == order.size(), "check count %zu", checks.size());
	for (size_t i = 0u; i < checks.size() && i < order.size(); ++i)
		CHECK(checks[i].name == order[i], "check %zu is %s", i, checks[i].name.c_str());
	CHECK(status_of(checks, "host") == CheckStatus::Pass, "host pass");
	CHECK(status_of(checks, "tinygpu_app") == CheckStatus::Pass, "tinygpu pass");
	const DoctorCheck *gpu = find_doctor_check(checks, "nvidia_gpu");
	CHECK(gpu && gpu->status == CheckStatus::Warn && contains(gpu->detail, "10de:2204") &&
	              contains(gpu->detail, "hardware-verified") &&
	              contains(gpu->detail, "1002:7551") && contains(gpu->fix, "pci:10de:2204"),
	      "co-attached AMD advisory: %s", gpu ? gpu->detail.c_str() : "");
	CHECK(host.fw_chips_checked == std::vector<std::string>{"ga102"},
	      "firmware verified for the attached GPU's chip only");
	CHECK(status_of(checks, "firmware") == CheckStatus::Pass, "firmware pass");
	CHECK(status_of(checks, "cuda_sysroot") == CheckStatus::Warn, "no sysroot");
	CHECK(status_of(checks, "prefix") == CheckStatus::Pass, "prefix pass");
	CHECK(status_of(checks, "macnvd") == CheckStatus::Warn, "daemon offline");
	CHECK(status_of(checks, "sdk_discovery") == CheckStatus::Warn, "unregistered prefix");
	CHECK(status_of(checks, "vulkan_icd") == CheckStatus::Warn, "optional NVK absent");
	const auto *discovery = find_doctor_check(checks, "vulkan_discovery");
	CHECK(discovery && contains(discovery->fix, "macnv runtime install nvk"),
	      "install missing NVK before registering it");
	JsonValue j = parse_json(format_doctor_json(checks));
	CHECK(field(j, "ok").as_bool() && field(j, "checks").as_array().size() == order.size(),
	      "doctor json ok");
	CHECK(contains(format_doctor_human(checks), "[WARN] macnvd: Not reachable"),
	      "human output");

	/* Live daemon, sole Ampere card, verified-but-experimental, firmware mismatch. */
	host.daemon_up = true;
	host.ioreg = "    |   \"compatible\" = <\"pci10de,2484\",\"pciclass,030000\">\n";
	host.firmware_ok = false;
	host.firmware_err = -EBADMSG;
	checks = run_doctor_checks(p, "/tmp/live.sock", host.probes());
	const DoctorCheck *d = find_doctor_check(checks, "macnvd");
	CHECK(d && d->status == CheckStatus::Pass && contains(d->detail, "v9.8.7") &&
	              contains(d->detail, "sm_86") && contains(d->detail, "VRAM 4096/24576 MiB"),
	      "live daemon detail: %s", d ? d->detail.c_str() : "");

	/* Daemon version mismatch warns with restart remediation (explicit, legacy empty, invalid). */
	host.daemon_version = "0.3.1";
	checks = run_doctor_checks(p, "/tmp/live.sock", host.probes());
	d = find_doctor_check(checks, "macnvd");
	CHECK(d && d->status == CheckStatus::Warn && contains(d->detail, "Version mismatch") &&
	              contains(d->detail, "0.3.1") && contains(d->detail, "9.8.7") &&
	              contains(d->fix, "macnv service restart"),
	      "daemon version mismatch warning: %s", d ? d->detail.c_str() : "");

	host.daemon_version.clear();
	checks = run_doctor_checks(p, "/tmp/live.sock", host.probes());
	d = find_doctor_check(checks, "macnvd");
	CHECK(d && d->status == CheckStatus::Warn && contains(d->detail, "<= 0.3.2") &&
	              contains(d->detail, "9.8.7") && contains(d->fix, "macnv service restart"),
	      "legacy daemon version warning: %s", d ? d->detail.c_str() : "");

	host.daemon_version = "\x1b\n";
	checks = run_doctor_checks(p, "/tmp/live.sock", host.probes());
	d = find_doctor_check(checks, "macnvd");
	CHECK(d && d->status == CheckStatus::Warn && contains(d->detail, "invalid version") &&
	              contains(d->fix, "macnv service restart"),
	      "invalid daemon version warning: %s", d ? d->detail.c_str() : "");

	/* Versions >= 16 bytes match their 15-char wire-truncated daemon_version. */
	{
		struct macnv_telemetry_resp resp = {};
		std::snprintf(resp.daemon_version, sizeof(resp.daemon_version), "%s",
		              "0.3.3-preview.10");
		std::string daemon_ver, detail, fix;
		CHECK(daemon_version_matches(resp, "0.3.3-preview.10", daemon_ver, detail, fix),
		      "16-byte installed version matches 15-char wire version: %s", detail.c_str());
		CHECK(daemon_ver == "0.3.3-preview.1", "truncated wire version: %s",
		      daemon_ver.c_str());
		CHECK(!daemon_version_matches(resp, "0.3.3-preview.2", daemon_ver, detail, fix) &&
		              contains(detail, "0.3.3-preview.1") &&
		              contains(detail, "0.3.3-preview.2"),
		      "distinct long version still mismatches: %s", detail.c_str());
	}
	host.daemon_version = "9.8.7";
	gpu = find_doctor_check(checks, "nvidia_gpu");
	CHECK(gpu && gpu->status == CheckStatus::Warn && contains(gpu->detail, "experimental"),
	      "experimental Ampere card");
	CHECK(status_of(checks, "firmware") == CheckStatus::Fail, "SHA-256 mismatch fails");
	j = parse_json(format_doctor_json(checks));
	CHECK(!field(j, "ok").as_bool(), "doctor json not ok on failure");

	/* No GPU: every chip is checked; missing firmware only warns. */
	host.ioreg.clear();
	host.firmware_err = -ENOENT;
	host.fw_chips_checked.clear();
	checks = run_doctor_checks(p, "/tmp/live.sock", host.probes());
	CHECK(host.fw_chips_checked.size() == 3u, "all chips checked without a GPU");
	CHECK(status_of(checks, "firmware") == CheckStatus::Warn, "missing firmware warns");
	CHECK(status_of(checks, "nvidia_gpu") == CheckStatus::Warn, "no GPU warns");

	/* Old macOS, SIP disabled, unsigned app, missing core artifact. */
	host.macos = "14.6.1";
	checks = run_doctor_checks(p, "/tmp/live.sock", host.probes());
	CHECK(status_of(checks, "host") == CheckStatus::Fail, "macOS 14 fails");
	host.macos = "15.1";
	host.sip = "System Integrity Protection status: disabled.\n";
	host.codesign_ok = false;
	::unlink((p.lib_dir + "/libcublas.dylib").c_str());
	checks = run_doctor_checks(p, "/tmp/live.sock", host.probes());
	CHECK(status_of(checks, "host") == CheckStatus::Warn, "SIP disabled warns");
	CHECK(status_of(checks, "tinygpu_app") == CheckStatus::Fail, "bad signature fails");
	const DoctorCheck *pre = find_doctor_check(checks, "prefix");
	CHECK(pre && pre->status == CheckStatus::Fail && contains(pre->detail, "libcublas"),
	      "missing libcublas");
	{
		ScopedEnv bad("MACNV_TINYGPU_APP", "relative/TinyGPU.app");
		checks = run_doctor_checks(p, "/tmp/live.sock", host.probes());
		CHECK(status_of(checks, "tinygpu_app") == CheckStatus::Fail, "relative override");
	}

	/* The real command prints parseable JSON offline. */
	int rc = -1;
	const std::string sock = t.path() + "/absent.sock";
	const std::string out =
		capture_stdout([&] { return cmd_doctor(p, {"--json", "--socket", sock}); }, rc);
	j = parse_json(out);
	CHECK((rc == 0 || rc == 1) && field(j, "checks").as_array().size() == order.size(),
	      "doctor --json: rc=%d", rc);
	CHECK(cmd_doctor(p, {"--bogus"}) == 2, "unknown doctor flag");
	report("doctor_checks");
}

void test_setup_flow()
{
	SetupOptions o;
	std::string err;
	CHECK(parse_setup_args({"--yes", "--skip-service", "--skip-firmware", "--skip-tinygpu",
	                        "--non-interactive", "--dry-run", "--no-register", "--no-wait",
	                        "--wait-secs", "30", "--device", "pci:10de:2204", "--socket",
	                        "/tmp/s.sock"},
	                       o, err) == 0,
	      "setup flags: %s", err.c_str());
	CHECK(o.assume_yes && o.skip_service && o.skip_firmware && o.skip_tinygpu &&
	              o.non_interactive && o.dry_run && o.no_register && o.no_wait &&
	              o.wait_secs == 30u && o.device_spec == "pci:10de:2204" &&
	              o.socket_path == "/tmp/s.sock",
	      "setup options parsed");
	SetupOptions o2;
	CHECK(parse_setup_args({"--no-service"}, o2, err) == 0 && o2.skip_service, "--no-service");
	CHECK(parse_setup_args({"--wait-secs", "9999"}, o2, err) == -EINVAL, "wait-secs bound");
	CHECK(parse_setup_args({"--device", "gpu0"}, o2, err) == -EINVAL, "bad device");
	CHECK(parse_setup_args({"--bogus"}, o2, err) == -EINVAL, "unknown flag");
	CHECK(cmd_setup(InstallPaths{}, {"--bogus"}) == 2, "cmd_setup usage error");

	TempDir t("setup");
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	const std::string app = t.path() + "/TinyGPU.app";
	fs::create_directories(t.path() + "/fw");
	ScopedEnv tg("MACNV_TINYGPU_APP", app.c_str());
	ScopedEnv fw("MACNV_FW_DIR", (t.path() + "/fw").c_str());

	FakeHost host;
	host.ioreg = kIoregNvidia;
	host.dext_active = false;
	host.firmware_ok = false;
	int installs = 0, activations = 0, opens = 0, fw_installs = 0, registers = 0, services = 0;
	std::string service_device;
	auto make_hooks = [&](FILE *out) {
		SetupHooks h;
		h.doctor_probes = host.probes();
		h.is_stdin_tty = [] { return false; };
		h.confirm = [](const std::string &, bool) { return false; };
		h.install_tinygpu = [&](const InstallPaths &) {
			++installs;
			write_file(app + "/Contents/MacOS/TinyGPU", "bin", 0755);
			return 0;
		};
		h.activate_tinygpu_dext = [&](const std::string &) {
			++activations;
			return 4;
		};
		h.open_driver_ext_settings = [&] {
			++opens;
			return 0;
		};
		h.install_firmware = [&](const InstallPaths &) {
			++fw_installs;
			host.firmware_ok = true;
			return 0;
		};
		h.register_sdk = [&](const InstallPaths &) {
			++registers;
			return 0;
		};
		h.install_service = [&](const InstallPaths &, const std::string &,
		                        const std::string &dev) {
			++services;
			service_device = dev;
			host.daemon_up = true;
			return 0;
		};
		/* The user approves the extension while setup waits. */
		h.sleep_secs = [&](uint32_t) { host.dext_active = true; };
		h.out = out;
		h.err = out;
		return h;
	};

	FILE *log = std::tmpfile();
	SetupOptions dry;
	dry.dry_run = true;
	SetupResult r = run_setup(p, dry, make_hooks(log));
	std::string text = drain(log);
	CHECK(r.exit_code == 0 && installs + fw_installs + registers + services == 0,
	      "dry run changes nothing: %s", text.c_str());
	CHECK(contains(text, "would run: macnv runtime install tinygpu") &&
	              contains(text, "would run: macnv runtime install firmware-all") &&
	              contains(text, "would run: macnv sdk register"),
	      "dry run plan: %s", text.c_str());
	std::fclose(log);

	log = std::tmpfile();
	SetupOptions nonint;
	nonint.non_interactive = true;
	r = run_setup(p, nonint, make_hooks(log));
	text = drain(log);
	CHECK(r.exit_code == 1 && installs == 0 && contains(text, "--yes"),
	      "non-interactive without --yes stops before installing: %s", text.c_str());
	std::fclose(log);

	log = std::tmpfile();
	SetupOptions yes;
	yes.assume_yes = true;
	yes.device_spec = "pci:10de:2204";
	r = run_setup(p, yes, make_hooks(log));
	text = drain(log);
	CHECK(r.exit_code == 0, "guided setup succeeds: %s", text.c_str());
	CHECK(r.tinygpu_installed && r.dext_active && r.egpu_detected && r.firmware_ready &&
	              r.sdk_registered && r.service_installed && r.daemon_running,
	      "every step done: %s", text.c_str());
	CHECK(installs == 1 && activations == 0 && opens == 1 && fw_installs == 1 &&
	              registers == 1 && services == 1 && service_device == "pci:10de:2204",
	      "hooks: install=%d activate=%d open=%d fw=%d reg=%d svc=%d", installs, activations,
	      opens, fw_installs, registers, services);
	std::fclose(log);

	/* Re-run: everything is in place, so setup only reports. */
	log = std::tmpfile();
	r = run_setup(p, yes, make_hooks(log));
	text = drain(log);
	CHECK(r.exit_code == 0 && installs == 1 && fw_installs == 1 && services == 1 &&
	              contains(text, "already running"),
	      "idempotent re-run: %s", text.c_str());
	std::fclose(log);
	report("setup_flow");
}

/* ------------------------------------------------------------------------- */

void test_uninstall()
{
	UninstallOptions o;
	std::string err;
	CHECK(parse_uninstall_args({"--dry-run", "--purge", "-y"}, o, err) == 0 && o.dry_run &&
	              o.purge && o.assume_yes,
	      "uninstall flags");
	CHECK(parse_uninstall_args({"--force"}, o, err) == -EINVAL, "unknown uninstall flag");

	const std::string h = "/srv/homes/qa"; /* a home outside the system trees */
	CHECK(!is_safe_uninstall_prefix("/", h) && !is_safe_uninstall_prefix("/opt", h) &&
	              !is_safe_uninstall_prefix("/usr/local", h) &&
	              !is_safe_uninstall_prefix(h, h) &&
	              !is_safe_uninstall_prefix(h + "/.local", h) &&
	              !is_safe_uninstall_prefix(h + "/Documents", h) &&
	              !is_safe_uninstall_prefix("/opt/macnv/../etc", h) &&
	              !is_safe_uninstall_prefix("/Library/macnv", h) &&
	              !is_safe_uninstall_prefix("relative", h),
	      "unsafe prefixes rejected");
	CHECK(is_safe_uninstall_prefix("/opt/macnv", h) &&
	              is_safe_uninstall_prefix(h + "/.local/macnv", h),
	      "standard prefixes accepted");

	TempDir t("uninstall");
	const std::string home = t.path() + "/home";
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	fs::create_directories(home + "/.local/bin");
	fs::create_symlink(p.root + "/bin/macnv", home + "/.local/bin/macnv");
	fs::create_symlink("/usr/bin/true", home + "/.local/bin/macnv-stat");
	SdkRegistrationEnv senv;
	senv.home_dir = home;
	senv.system_sdk_json = t.path() + "/sys/sdk.json";
	const std::string user_icd = home + "/.local/share/vulkan/icd.d/macnv_nouveau_icd.json";
	write_file(p.lib_dir + "/libvulkan_nouveau.dylib", "driver");
	write_file(
		p.root + "/share/vulkan/icd.d/nouveau_icd.json",
		R"({"ICD":{"library_path":"../../../lib/libvulkan_nouveau.dylib","api_version":"1.4.321"}})");
	(void)register_sdk(p, {}, senv);
	fs::create_directories(home + "/.config/macnv");
	fs::create_directories(home + "/Library/Logs/macnv");

	int service_calls = 0;
	std::vector<std::vector<std::string>> commands;
	auto hooks_for = [&](FILE *out, bool tty) {
		UninstallHooks hk = make_default_uninstall_hooks();
		hk.is_stdin_tty = [tty] { return tty; };
		hk.confirm = [](const std::string &, bool) { return true; };
		hk.pkg_receipt_exists = [](const std::string &) { return false; };
		hk.uninstall_service = [&](const InstallPaths &) {
			++service_calls;
			return 0;
		};
		hk.run_cmd = [&](const std::vector<std::string> &argv) {
			commands.push_back(argv);
			return 0;
		};
		hk.is_dir_writable = [](const std::string &) { return true; };
		hk.home_dir = [home] { return home; };
		hk.effective_uid = [] { return 501u; };
		hk.is_under_sudo = [] { return false; };
		hk.sdk_env = [senv] { return senv; };
		hk.out = out;
		hk.err = out;
		return hk;
	};

	FILE *log = std::tmpfile();
	UninstallOptions dry;
	dry.dry_run = true;
	dry.purge = true;
	UninstallResult r = run_uninstall(p, dry, hooks_for(log, false));
	std::string text = drain(log);
	CHECK(exists(user_icd) && contains(text, user_icd), "dry run reports and preserves ICD");
	CHECK(r.exit_code == 0 && r.origin == InstallOrigin::Prefix && exists(p.root) &&
	              service_calls == 0,
	      "dry run keeps everything: %s", text.c_str());
	CHECK(contains(text, "Remove symlink " + home + "/.local/bin/macnv\n") &&
	              !contains(text, "macnv-stat") && contains(text, "2. Remove " + p.root) &&
	              contains(text, home + "/.config/macnv/sdk.json") &&
	              contains(text, "Dry run") && contains(text, "TinyGPU.app"),
	      "dry run plan: %s", text.c_str());
	std::fclose(log);

	log = std::tmpfile();
	r = run_uninstall(p, UninstallOptions{}, hooks_for(log, false));
	CHECK(r.exit_code == 1 && exists(p.root), "no terminal and no --yes refuses");
	std::fclose(log);

	log = std::tmpfile();
	UninstallOptions go;
	go.assume_yes = true;
	go.purge = true;
	r = run_uninstall(p, go, hooks_for(log, false));
	text = drain(log);
	CHECK(!exists(user_icd), "uninstall removes user ICD");
	CHECK(r.exit_code == 0 && r.prefix_removed && r.service_removed && r.user_data_purged &&
	              r.registrations_removed,
	      "uninstall: %s", text.c_str());
	CHECK(!exists(p.root) && !exists(home + "/.local/bin/macnv") &&
	              exists(home + "/.local/bin/macnv-stat") && !exists(home + "/.config/macnv") &&
	              !exists(home + "/Library/Logs/macnv"),
	      "prefix, own symlink, and purged dirs removed; foreign symlink kept");
	std::fclose(log);

	/* Homebrew and in-tree get guidance only. */
	log = std::tmpfile();
	const InstallPaths brew = resolve_install_paths_from_prefix(
		"/opt/homebrew/Cellar/macnv/1.0.0/libexec", "/opt/homebrew/bin/macnv");
	r = run_uninstall(brew, go, hooks_for(log, false));
	text = drain(log);
	CHECK(r.exit_code == 0 && r.origin == InstallOrigin::Homebrew &&
	              contains(text, "brew uninstall macnv") && contains(text, "var/macnv") &&
	              commands.empty(),
	      "Homebrew guidance: %s", text.c_str());
	std::fclose(log);
	log = std::tmpfile();
	r = run_uninstall(resolve_install_paths_from_exe(t.path() + "/repo/build/macnv"), go,
	                  hooks_for(log, false));
	CHECK(r.exit_code == 1 && r.origin == InstallOrigin::InTree, "in-tree refused");
	std::fclose(log);

	/* .pkg registrations owned by /opt/macnv under a re-rooted system tree. */
	const std::string sys = t.path() + "/sysroot";
	write_file(sys + "/usr/local/lib/pkgconfig/macnv-cuda.pc", "prefix=/opt/macnv\nName: x\n");
	write_file(sys + "/usr/local/lib/pkgconfig/macnv-wire.pc", "prefix=/opt/other\n");
	write_file(sys + "/usr/local/lib/pkgconfig/other.pc", "prefix=/opt/macnv\n");
	fs::create_directories(sys + "/usr/local/lib/cmake/macnv");
	fs::create_symlink("/opt/macnv/lib/cmake/macnv/macnvConfig.cmake",
	                   sys + "/usr/local/lib/cmake/macnv/macnvConfig.cmake");
	write_file(sys + "/Library/Application Support/macnv/sdk.json",
	           "{\"schema_version\": 1, \"prefix\": \"/opt/macnv\"}\n");
	const auto regs = collect_owned_pkg_registrations("/opt/macnv", sys);
	CHECK(regs == (std::vector<std::string>{"/usr/local/lib/pkgconfig/macnv-cuda.pc",
	                                        "/usr/local/lib/cmake/macnv",
	                                        "/Library/Application Support/macnv"}),
	      "owned .pkg registrations (%zu)", regs.size());

	int rc = -1;
	(void)capture_stdout([&] { return cmd_uninstall(p, {"--help"}); }, rc);
	CHECK(rc == 0, "uninstall --help");
	CHECK(cmd_uninstall(p, {"--bogus"}) == 2, "uninstall usage error");
	report("uninstall");
}

void test_service_plist_and_flags()
{
	ServiceInstallConfig cfg;
	std::string err;
	CHECK(parse_service_install_args({"--socket", "/tmp/a&b.sock", "--device", "pci:10de:2204",
	                                  "--slabs", "4", "--max-slabs", "12", "--slab-mib", "128",
	                                  "--model", "/models/m.gguf", "--listen", "0.0.0.0:9000",
	                                  "--", "-c", "8192"},
	                                 cfg, err) == 0,
	      "service flags: %s", err.c_str());
	CHECK(cfg.server_kind == ServiceServerKind::LlamaServer && cfg.slabs == 4u &&
	              cfg.max_slabs == 12u && cfg.slab_mib == 128u && cfg.listen_port == 9000u &&
	              cfg.listen_host == "0.0.0.0" && cfg.extra_server_args.size() == 2u,
	      "parsed service config");
	ServiceInstallConfig bad;
	CHECK(parse_service_install_args({"--slabs", "0"}, bad, err) == -EINVAL, "slabs range");
	CHECK(parse_service_install_args({"--slabs", "8", "--max-slabs", "4"}, bad, err) == -EINVAL,
	      "max-slabs >= slabs");
	CHECK(parse_service_install_args({"--server", "llama"}, bad, err) == -EINVAL,
	      "llama server needs --model");
	CHECK(parse_service_install_args({"--socket", "rel.sock"}, bad, err) == -EINVAL,
	      "socket must be absolute");

	{
		ServiceInstallConfig g;
		std::string gerr;
		CHECK(parse_service_install_args({"--gaming"}, g, gerr) == 0 && g.gaming &&
		              !g.slabs_explicit && !g.max_slabs_explicit && !g.slab_mib_explicit,
		      "--gaming parses: %s", gerr.c_str());
		TempDir gt("plist-gaming");
		const InstallPaths gp = make_fake_prefix(gt.path() + "/prefix");
		std::string gout;
		CHECK(render_macnvd_plist(gp, g, "/logs", gout, gerr) == 0, "render gaming: %s",
		      gerr.c_str());
		CHECK(contains(gout, "<string>--gaming</string>") &&
		              !contains(gout, "<string>--slabs</string>") &&
		              !contains(gout, "<string>--max-slabs</string>") &&
		              !contains(gout, "<string>--slab-mib</string>"),
		      "gaming plist omits default slab flags: %s", gout.c_str());

		ServiceInstallConfig g2;
		CHECK(parse_service_install_args(
			      {"--gaming", "--max-slabs", "16", "--slab-mib", "64"}, g2, gerr) == 0,
		      "--gaming overrides: %s", gerr.c_str());
		std::string gout2;
		CHECK(render_macnvd_plist(gp, g2, "/logs", gout2, gerr) == 0, "render gaming2");
		CHECK(contains(gout2, "<string>--gaming</string>") &&
		              contains(gout2, "<string>--max-slabs</string>") &&
		              contains(gout2, "<string>16</string>") &&
		              contains(gout2, "<string>--slab-mib</string>") &&
		              contains(gout2, "<string>64</string>") &&
		              !contains(gout2, "<string>--slabs</string>"),
		      "gaming explicit overrides: %s", gout2.c_str());

		ServiceInstallConfig small_max, large_initial, expanded;
		CHECK(parse_service_install_args({"--gaming", "--max-slabs", "2"}, small_max,
		                                 gerr) == -EINVAL &&
		              contains(gerr, "--max-slabs"),
		      "gaming max below preset initial count: %s", gerr.c_str());
		CHECK(parse_service_install_args({"--gaming", "--slabs", "16"}, large_initial,
		                                 gerr) == -EINVAL &&
		              contains(gerr, "--slabs"),
		      "gaming initial count above preset max: %s", gerr.c_str());
		CHECK(parse_service_install_args({"--gaming", "--slabs", "16", "--max-slabs", "16"},
		                                 expanded, gerr) == 0 &&
		              expanded.slabs == 16 && expanded.max_slabs == 16,
		      "matching explicit gaming slab counts: %s", gerr.c_str());

		ServiceInstallConfig m;
		CHECK(parse_service_install_args({"--max-slabs", "24"}, m, gerr) == 0 &&
		              m.max_slabs == 24u,
		      "--max-slabs 24 accepted");
		ServiceInstallConfig m2;
		CHECK(parse_service_install_args({"--max-slabs", "25"}, m2, gerr) == -EINVAL,
		      "--max-slabs 25 rejected");

		ServiceInstallConfig d;
		CHECK(parse_service_install_args({}, d, gerr) == 0 && !d.gaming, "default parse");
		std::string dout;
		CHECK(render_macnvd_plist(gp, d, "/logs", dout, gerr) == 0, "render default");
		CHECK(!contains(dout, "<string>--gaming</string>") &&
		              contains(dout, "<string>--slabs</string>") &&
		              contains(dout, "<string>--max-slabs</string>") &&
		              contains(dout, "<string>--slab-mib</string>") &&
		              contains(dout, "<string>2</string>") &&
		              contains(dout, "<string>8</string>") &&
		              contains(dout, "<string>64</string>"),
		      "default plist keeps slab flags: %s", dout.c_str());
	}

	TempDir t("plist");
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	std::string daemon;
	CHECK(render_macnvd_plist(p, cfg, "/logs", daemon, err) == 0, "render macnvd: %s",
	      err.c_str());
	CHECK(contains(daemon, "<string>com.macnv.macnvd</string>") &&
	              contains(daemon, "<string>" + p.libexec_dir + "/macnvd</string>") &&
	              contains(daemon, "<string>/tmp/a&amp;b.sock</string>") &&
	              contains(daemon, "<string>pci:10de:2204</string>") &&
	              contains(daemon, "<string>/logs/macnvd.log</string>"),
	      "macnvd plist: %s", daemon.c_str());
	std::string llama;
	CHECK(render_llama_server_plist(p, cfg, "/logs", llama, err) == 0, "render llama: %s",
	      err.c_str());
	CHECK(contains(llama, "<string>com.macnv.llama-server</string>") &&
	              contains(llama, "<string>exec</string>") &&
	              contains(llama, "<string>cuda</string>") &&
	              contains(llama, p.root + "/apps/llama/bin/llama-server") &&
	              contains(llama, "<string>9000</string>") &&
	              contains(llama, "<string>8192</string>"),
	      "llama-server plist: %s", llama.c_str());
	CHECK(xml_escape("<a&'\">") == "&lt;a&amp;&apos;&quot;&gt;", "xml_escape: %s",
	      xml_escape("<a&'\">").c_str());

	/* ":PORT" stays on loopback; every interface needs an explicit 0.0.0.0. */
	ServiceInstallConfig loop;
	CHECK(parse_service_install_args({"--model", "/m.gguf", "--listen", ":9001"}, loop, err) ==
	                      0 &&
	              loop.listen_host == "127.0.0.1" && loop.listen_port == 9001u,
	      "--listen :PORT host %s", loop.listen_host.c_str());

	/* A relative --model is resolved against the caller's directory, not the prefix. */
	char cwd[PATH_MAX];
	CHECK(::getcwd(cwd, sizeof(cwd)) != nullptr, "getcwd");
	ServiceInstallConfig rel;
	CHECK(parse_service_install_args({"--model", "./models/m.gguf"}, rel, err) == 0 &&
	              rel.model_path == std::string(cwd) + "/models/m.gguf",
	      "relative model resolved: %s", rel.model_path.c_str());
	std::string rel_plist;
	CHECK(render_llama_server_plist(p, rel, "/logs", rel_plist, err) == 0 &&
	              contains(rel_plist,
	                       "<string>" + std::string(cwd) + "/models/m.gguf</string>"),
	      "plist carries the absolute model path");

	/* Values XML 1.0 cannot carry never reach a plist. */
	for (const std::vector<std::string> &bad_args :
	     {std::vector<std::string>{"--model", "/m\x01.gguf"},
	      std::vector<std::string>{"--model", "/m.gguf", "--", "--alias", "a\x1b"},
	      std::vector<std::string>{"--device", "pci:10de:\x7f"},
	      std::vector<std::string>{"--model", "/m\xff.gguf"}}) {
		ServiceInstallConfig c2;
		CHECK(parse_service_install_args(bad_args, c2, err) == -EINVAL &&
		              contains(err, "plist"),
		      "plist-unsafe value rejected: %s", err.c_str());
	}
	CHECK(is_plist_safe_text("caf\xc3\xa9\ttab") && !is_plist_safe_text("nul\x01"),
	      "is_plist_safe_text");
	/* XML 1.0 noncharacters U+FFFE and U+FFFF are valid UTF-8 but not valid XML. */
	CHECK(!is_plist_safe_text("a\xef\xbf\xbe") && !is_plist_safe_text("\xef\xbf\xbf") &&
	              is_plist_safe_text("\xef\xbf\xbd"),
	      "is_plist_safe_text rejects U+FFFE and U+FFFF only");

	/*
	 * The renderers validate every value they embed (inherited environment, install and log
	 * paths, and configs built without the CLI parser), naming the source and never
	 * rewriting or dropping bytes.
	 */
	auto rejects = [&err](int rc, const std::string &out, const char *source) {
		return rc == -EINVAL && out.empty() && contains(err, source) &&
		       contains(err, "plist");
	};
	{
		std::string out;
		ServiceInstallConfig fffe = cfg;
		fffe.device_spec = "pci:\xef\xbf\xbe";
		CHECK(rejects(render_macnvd_plist(p, fffe, "/logs", out, err), out, "--device"),
		      "U+FFFE in macnvd plist: %s", err.c_str());
		ServiceInstallConfig ffff = cfg;
		ffff.model_path = "/m\xef\xbf\xbf.gguf";
		CHECK(rejects(render_llama_server_plist(p, ffff, "/logs", out, err), out,
		              "--model"),
		      "U+FFFF in llama-server plist: %s", err.c_str());
		ServiceInstallConfig extra = cfg;
		extra.extra_server_args = {"\xef\xbf\xbe"};
		CHECK(rejects(render_llama_server_plist(p, extra, "/logs", out, err), out,
		              "llama-server argument"),
		      "U+FFFE in a server argument: %s", err.c_str());
		ServiceInstallConfig parsed;
		CHECK(parse_service_install_args({"--device", "pci:\xef\xbf\xbf"}, parsed, err) ==
		                      -EINVAL &&
		              contains(err, "plist"),
		      "U+FFFF rejected at parse time: %s", err.c_str());
	}
	{
		/* An overlong socket path cannot fit sockaddr_un and never reaches launchd. */
		const std::string longsock = "/tmp/" + std::string(200u, 's') + ".sock";
		ServiceInstallConfig long_cfg;
		CHECK(parse_service_install_args({"--socket", longsock}, long_cfg, err) ==
		                      -EINVAL &&
		              contains(err, "too long"),
		      "overlong --socket rejected by the parser: %s", err.c_str());
		ServiceInstallConfig direct = cfg;
		direct.socket_path = longsock;
		std::string out;
		CHECK(render_macnvd_plist(p, direct, "/logs", out, err) == -EINVAL &&
		              contains(err, "too long") && out.empty(),
		      "overlong socket rejected by render_macnvd_plist: %s", err.c_str());
	}
	{
		/* MACNV_TINYGPU_APP reaches the LaunchAgent environment (and is checked like the rest). */
		ScopedEnv app("MACNV_TINYGPU_APP", "/Applications/Tiny GPU.app");
		std::string out;
		CHECK(render_macnvd_plist(p, cfg, "/logs", out, err) == 0 &&
		              contains(out, "<key>MACNV_TINYGPU_APP</key>") &&
		              contains(out, "<string>/Applications/Tiny GPU.app</string>"),
		      "MACNV_TINYGPU_APP forwarded: %s", err.c_str());
		out.clear();
		ScopedEnv bad_app("MACNV_TINYGPU_APP", "/Applications/\xef\xbf\xbe.app");
		CHECK(rejects(render_macnvd_plist(p, cfg, "/logs", out, err), out,
		              "MACNV_TINYGPU_APP"),
		      "unsafe MACNV_TINYGPU_APP rejected: %s", err.c_str());
	}

	{
		ScopedEnv fw("MACNV_FW_DIR", "/fw\x01"
		                             "dir");
		std::string out;
		CHECK(rejects(render_macnvd_plist(p, cfg, "/logs", out, err), out, "MACNV_FW_DIR"),
		      "control character in MACNV_FW_DIR: %s", err.c_str());
	}
	{
		ScopedEnv xdg("XDG_DATA_HOME", "/data/\xc3\x28");
		std::string out;
		CHECK(rejects(render_macnvd_plist(p, cfg, "/logs", out, err), out, "XDG_DATA_HOME"),
		      "invalid UTF-8 in XDG_DATA_HOME: %s", err.c_str());
	}
	{
		ScopedEnv hb("HOMEBREW_PREFIX", "/opt/brew\x1b");
		std::string out;
		CHECK(rejects(render_llama_server_plist(p, cfg, "/logs", out, err), out, "PATH"),
		      "control character in PATH: %s", err.c_str());
	}
	{
		std::string out;
		CHECK(rejects(render_macnvd_plist(p, cfg, "/logs\xff", out, err), out,
		              "log directory"),
		      "invalid UTF-8 in the log directory: %s", err.c_str());
		const InstallPaths bad_prefix =
			resolve_install_paths_from_prefix(t.path() + "/pre\x7f"
		                                                     "fix",
		                                          "");
		CHECK(rejects(render_llama_server_plist(bad_prefix, cfg, "/logs", out, err), out,
		              "install prefix"),
		      "DEL in the install prefix: %s", err.c_str());
		ServiceInstallConfig direct = cfg;
		direct.device_spec = "pci:\x01";
		CHECK(rejects(render_macnvd_plist(p, direct, "/logs", out, err), out, "--device"),
		      "unparsed --device: %s", err.c_str());
		direct = cfg;
		direct.model_path = "/m\xed\xa0\x80.gguf";
		CHECK(rejects(render_llama_server_plist(p, direct, "/logs", out, err), out,
		              "--model"),
		      "surrogate in --model: %s", err.c_str());
		direct = cfg;
		direct.extra_server_args = {"-c", "bad\xc0\x80"};
		CHECK(rejects(render_llama_server_plist(p, direct, "/logs", out, err), out,
		              "llama-server argument"),
		      "overlong UTF-8 in a server argument: %s", err.c_str());
	}
	report("service_plist_and_flags");
}

void test_runtime_components()
{
	/* The CLI's firmware pins must match macnvd's manifest exactly. */
	size_t count = 0u;
	const struct macnv_fw_entry *manifest = macnv_firmware_manifest(&count);
	CHECK(count == firmware_pins().size(), "pin count %zu vs %zu", count,
	      firmware_pins().size());
	for (size_t i = 0u; i < count && i < firmware_pins().size(); ++i) {
		const FirmwarePin &pin = firmware_pins()[i];
		CHECK(std::strcmp(manifest[i].chip_dir, pin.chip_dir) == 0 &&
		              std::strcmp(manifest[i].name, pin.name) == 0 &&
		              std::strcmp(manifest[i].sha256, pin.sha256) == 0,
		      "pin %zu differs (%s/%s)", i, pin.chip_dir, pin.name);
	}

	TempDir t("runtime");
	write_file(t.path() + "/abc", "abc");
	CHECK(sha256_file_hex(t.path() + "/abc") ==
	              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
	      "SHA-256 test vector");
	CHECK(sha256_file_hex(t.path() + "/missing").empty(), "unreadable file has no digest");

	std::string err;
	CHECK(verify_cubin_file(t.path() + "/abc", err) == -ENOEXEC, "short file is no cubin");
	write_file(t.path() + "/k.cubin", fake_cubin());
	CHECK(verify_cubin_file(t.path() + "/k.cubin", err) == 0, "cubin: %s", err.c_str());
	std::string elf = fake_cubin();
	elf[18] = 62; /* x86-64 */
	write_file(t.path() + "/x.o", elf);
	CHECK(verify_cubin_file(t.path() + "/x.o", err) == -ENOEXEC, "non-CUDA ELF rejected");

	const std::string fw = t.path() + "/fw";
	CHECK(verify_firmware_chip(fw, "ga102", err) == -ENOENT, "missing firmware");
	CHECK(verify_firmware_chip(fw, "gk110", err) == -EINVAL, "unknown chip");
	CHECK(!firmware_files_present(fw), "no firmware present");
	for (const auto &pin : firmware_pins())
		write_file(fw + "/nvidia/" + pin.chip_dir + "/gsp/" + pin.name, "not firmware");
	CHECK(firmware_files_present(fw), "every pinned file present");
	CHECK(verify_firmware_chip(fw, "ad102", err) == -EBADMSG && contains(err, "SHA-256"),
	      "tampered firmware: %s", err.c_str());
	CHECK(macnv_firmware_verify_chip(fw.c_str(), "ad102", nullptr, 0u) == -EBADMSG,
	      "macnvd's verifier agrees");

	const std::string home = t.path() + "/home";
	const std::string app = t.path() + "/TinyGPU.app";
	write_file(app + "/Contents/MacOS/TinyGPU", "bin", 0755);
	ScopedEnv h("HOME", home.c_str());
	ScopedEnv x("XDG_DATA_HOME", nullptr);
	ScopedEnv tg("MACNV_TINYGPU_APP", (app + "/Contents/MacOS/TinyGPU").c_str());
	CHECK(tinygpu_app_path() == app, "MACNV_TINYGPU_APP executable form");
	CHECK(user_firmware_root() == home + "/.local/share/macnv/firmware", "user firmware root");

	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	write_file(p.cuda_sysroot + "/include/cuda_runtime.h", "/* */\n");
	write_file(p.cuda_sysroot + "/include/cuda.h", "#define CUDA_VERSION 12080\n");
	for (const auto &pin : firmware_pins())
		write_file(user_firmware_root() + "/nvidia/" + pin.chip_dir + "/gsp/" + pin.name,
		           "x");

	int rc = -1;
	std::string out = capture_stdout([&] { return cmd_runtime(p, {"list", "--json"}); }, rc);
	JsonValue list = parse_json(out);
	CHECK(rc == 0 && field(list, "mode").as_string() == "installed", "runtime list --json");
	const auto &rts = field(list, "runtimes").as_array();
	CHECK(is_known_runtime("nvk") && contains(out, "libvulkan_nouveau.dylib"),
	      "NVK in runtime list");
	for (const auto &rt : rts) {
		const std::string &name = field(rt, "name").as_string();
		CHECK(is_known_runtime(name), "known %s", name.c_str());
		CHECK(field(rt, "installed").as_bool() == (name != "nvk"), "%s installed state",
		      name.c_str());
		if (name == "cuda-headers")
			CHECK(field(rt, "version").as_string() == "12.8", "CUDA 12.8 headers");
		if (name == "firmware-all")
			CHECK(field(rt, "version").as_string() == "570.144", "firmware version");
	}
	write_file(p.share_dir + "/kernels/gemm.sm_86.cubin", "garbage");
	out = capture_stdout([&] { return cmd_runtime(p, {"list", "--json"}); }, rc);
	list = parse_json(out);
	for (const auto &rt : field(list, "runtimes").as_array()) {
		if (field(rt, "name").as_string() == "cublas")
			CHECK(!field(rt, "installed").as_bool(),
			      "corrupt kernel => cublas missing");
	}

	/* cublas restage from a source checkout. */
	const std::string src = t.path() + "/checkout";
	for (const auto &k : expected_device_kernels())
		write_file(src + "/share/macnv/kernels/" + k, fake_cubin());
	out = capture_stdout([&] { return cmd_runtime(p, {"install", "cublas", "--source", src}); },
	                     rc);
	CHECK(rc == 0 && verify_cubin_file(p.share_dir + "/kernels/gemm.sm_86.cubin", err) == 0,
	      "cublas restaged: %s", out.c_str());

	CHECK(cmd_runtime(p, {"install"}) == 2, "install needs a component");
	CHECK(cmd_runtime(p, {"install", "hip"}) == 2, "unknown component");
	CHECK(cmd_runtime(p, {"remove", "tinygpu"}) == 1, "tinygpu is never removed");
	CHECK(cmd_runtime(p, {"remove", "cublas"}) == 1, "core kernels are never removed");
	CHECK(cmd_runtime(p, {"remove", "bogus"}) == 2, "unknown removal");
	CHECK(cmd_runtime(p, {"remove", "cuda-headers", "tinygpu"}) == 1 && exists(p.cuda_sysroot),
	      "mixed removal is all-or-nothing");
	(void)capture_stdout([&] { return cmd_runtime(p, {"remove", "cuda-headers"}); }, rc);
	CHECK(rc == 0 && !exists(p.cuda_sysroot), "cuda-headers removed");
	(void)capture_stdout([&] { return cmd_runtime(p, {"remove", "firmware-all"}); }, rc);
	CHECK(rc == 0 && !exists(user_firmware_root() + "/nvidia"), "firmware-all removed");
	CHECK(cmd_runtime(p, {"remove", "firmware-all"}) == 1, "removing it twice fails");
	CHECK(cmd_runtime(p, {"frob"}) == 2, "unknown runtime subcommand");
	report("runtime_components");
}

void test_source_checkout_is_never_a_prefix()
{
	TempDir t("checkout");
	/* A source checkout tracks share/macnv/; even a stray VERSION must not make it a prefix. */
	const std::string repo = t.path() + "/repo";
	write_file(repo + "/Makefile", "all:\n");
	write_file(repo + "/src/macnvd.c", "int main(void) { return 0; }\n");
	write_file(repo + "/src/work.c", "/* uncommitted */\n");
	write_file(repo + "/share/macnv/python/macnv_discover.py", "\n");
	write_file(repo + "/share/macnv/VERSION", "0.1.0\n");
	write_file(repo + "/build/libcuda.dylib", "lib");
	CHECK(is_source_checkout(repo), "Makefile + src/macnvd.c is a checkout");
	CHECK(!looks_like_installed_prefix(repo), "a source checkout is never an installed prefix");

	const std::string git_tree = t.path() + "/gittree";
	write_file(git_tree + "/.git", "gitdir: elsewhere\n");
	write_file(git_tree + "/libexec/macnv/macnvd", "#!/bin/sh\n", 0755);
	CHECK(is_source_checkout(git_tree) && !looks_like_installed_prefix(git_tree),
	      "a git work tree is never an installed prefix");

	/* ~/.local holds share/macnv/firmware but is not a prefix either. */
	const std::string dot_local = t.path() + "/dot-local";
	fs::create_directories(dot_local + "/share/macnv/firmware");
	CHECK(!looks_like_installed_prefix(dot_local), "share/macnv alone is not a prefix");

	const InstallPaths prefix = make_fake_prefix(t.path() + "/prefix");
	CHECK(looks_like_installed_prefix(prefix.root) && !is_source_checkout(prefix.root),
	      "a staged prefix is an installed prefix");

	{
		ScopedEnv home("MACNV_HOME", repo.c_str());
		const InstallPaths cur = resolve_current_install_paths();
		CHECK(!(cur.mode == LayoutMode::Installed && cur.root == repo),
		      "MACNV_HOME=<checkout> is not an installed prefix: %s", cur.root.c_str());
		CHECK(default_install_prefix() == user_home_dir() + "/.local/macnv",
		      "apps never install into a checkout: %s", default_install_prefix().c_str());
	}

	/* In-tree environments never export MACNV_HOME (the checkout is not a prefix). */
	const InstallPaths tree = resolve_install_paths_from_exe(repo + "/build/macnv");
	CHECK(tree.mode == LayoutMode::InTree, "build/macnv is InTree");
	const std::string env = format_sdk_env(tree);
	CHECK(!contains(env, "MACNV_HOME") && contains(env, "MACNV_CUDA_LIB"),
	      "in-tree sdk env: %s", env.c_str());
	std::vector<std::pair<std::string, std::string>> exec_env;
	std::string err;
	CHECK(build_exec_env(tree, "cuda", exec_env, err) == 0, "in-tree exec env: %s",
	      err.c_str());
	for (const auto &kv : exec_env)
		CHECK(kv.first != "MACNV_HOME", "in-tree exec env exports MACNV_HOME=%s",
		      kv.second.c_str());
	report("source_checkout_is_never_a_prefix");
}

void test_json_rejects_invalid_utf8_and_nul()
{
	JsonValue v;
	std::string err;
	CHECK(json_parse("\"h\xc3\xa9llo \xe2\x82\xac \xf0\x9f\x98\x80\"", v, &err) == 0 &&
	              v.as_string() == "h\xc3\xa9llo \xe2\x82\xac \xf0\x9f\x98\x80",
	      "valid UTF-8: %s", err.c_str());
	/* Not UTF-8, overlong '/', overlong '/', surrogate, above U+10FFFF, truncated, stray
	 * continuation, bad object key, escaped NUL. */
	const char *const bad_strings[] = {
		"\"\xff\"",         "\"\xc0\xaf\"",         "\"\xe0\x80\xaf\"",
		"\"\xed\xa0\x80\"", "\"\xf4\x90\x80\x80\"", "\"\xe2\x82\"",
		"\"\x80\"",         "{\"\xfe\": 1}",        "\"a\\u0000b\"",
		"[\"\\u0000\"]",
	};
	for (const char *bad : bad_strings) {
		CHECK(json_parse(bad, v, &err) == -EINVAL, "accepted invalid string: %s", bad);
	}
	CHECK(json_parse(std::string_view("\"a\0b\"", 5u), v, &err) == -EINVAL, "raw NUL");
	CHECK(is_valid_utf8("plain \xc3\xa9") && !is_valid_utf8("\xc3") &&
	              !is_valid_utf8("\xed\xbf\xbf"),
	      "is_valid_utf8");

	/* A manifest path with an embedded NUL is rejected rather than truncated at c_str(). */
	TempDir t("json");
	write_file(t.path() + "/install.json",
	           "{\"version\": \"1\", \"source_root\": \"/src\\u0000/evil\"}\n");
	InstallManifest m;
	CHECK(load_install_manifest(t.path() + "/install.json", m, &err) == -EINVAL &&
	              m.source_root.empty(),
	      "NUL in manifest path");
	report("json_rejects_invalid_utf8_and_nul");
}

void test_remove_tree_and_runtime_locations()
{
	TempDir t("rmtree");
	/* Symlinks inside the tree are unlinked, never followed. */
	const std::string outside = t.path() + "/outside";
	write_file(outside + "/keep.txt", "keep");
	const std::string tree = t.path() + "/tree";
	write_file(tree + "/a/b/file", "x");
	fs::create_directory_symlink(outside, tree + "/a/link");
	write_file(tree + "/ro/inner", "x");
	::chmod((tree + "/ro").c_str(), 0500);
	CHECK(remove_path_tree_nofollow(tree) == 0 && !exists(tree), "tree removed");
	CHECK(read_file(outside + "/keep.txt") == "keep", "symlink target untouched");
	CHECK(remove_path_tree_nofollow(tree) == 0, "missing tree is success");
	const std::string link_root = t.path() + "/link-root";
	fs::create_directory_symlink(outside, link_root);
	CHECK(remove_path_tree_nofollow(link_root) == 0 && !exists(link_root) &&
	              exists(outside + "/keep.txt"),
	      "a symlinked root is unlinked, not traversed");

	/* Recursion is bounded. */
	std::string deep = t.path() + "/deep";
	for (int i = 0; i < 70; ++i)
		deep += "/d";
	fs::create_directories(deep);
	CHECK(remove_path_tree_nofollow(t.path() + "/deep") == -ELOOP, "depth cap");
	fs::remove_all(t.path() + "/deep");

	/* firmware-all and cuda-headers resolve one location for list, install, and remove. */
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	const std::string fw_dest = t.path() + "/fw-dest";
	const std::string sysroot = t.path() + "/sysroot";
	ScopedEnv dest("MACNV_FW_DEST", fw_dest.c_str());
	ScopedEnv cuda("MACNV_CUDA_SYSROOT", sysroot.c_str());
	CHECK(runtime_firmware_root() == fw_dest, "MACNV_FW_DEST wins");
	{
		ScopedEnv no_dest("MACNV_FW_DEST", nullptr);
		ScopedEnv fw_dir("MACNV_FW_DIR", (t.path() + "/fw-dir").c_str());
		CHECK(runtime_firmware_root() == t.path() + "/fw-dir", "then MACNV_FW_DIR");
	}
	for (const auto &pin : firmware_pins())
		write_file(fw_dest + "/nvidia/" + pin.chip_dir + "/gsp/" + pin.name, "x");
	write_file(sysroot + "/include/cuda_runtime.h", "/* */\n");
	int rc = -1;
	const std::string out =
		capture_stdout([&] { return cmd_runtime(p, {"list", "--json"}); }, rc);
	const JsonValue listed = parse_json(out);
	for (const auto &rt : field(listed, "runtimes").as_array()) {
		const std::string &name = field(rt, "name").as_string();
		if (name == "firmware-all")
			CHECK(field(rt, "installed").as_bool() &&
			              field(rt, "location").as_string() == fw_dest,
			      "firmware listed at MACNV_FW_DEST");
		if (name == "cuda-headers")
			CHECK(field(rt, "installed").as_bool() &&
			              field(rt, "location").as_string() == sysroot,
			      "headers listed at MACNV_CUDA_SYSROOT");
	}
	(void)capture_stdout(
		[&] { return cmd_runtime(p, {"remove", "firmware-all", "cuda-headers"}); }, rc);
	CHECK(rc == 0 && !exists(fw_dest + "/nvidia") && !exists(sysroot),
	      "remove uses the same locations");
	report("remove_tree_and_runtime_locations");
}

void test_nvcc_plan()
{
	CHECK(is_valid_sm_arch("sm_86") && is_valid_sm_arch("sm_120") &&
	              is_valid_sm_arch("sm_90a") && !is_valid_sm_arch("sm_8") &&
	              !is_valid_sm_arch("compute_86") && !is_valid_sm_arch("sm_86;rm"),
	      "sm arch syntax");
	CHECK(nvcc_args_select_arch({"-arch=sm_86"}) && nvcc_args_select_arch({"-arch", "sm_86"}) &&
	              nvcc_args_select_arch({"-gencode", "arch=compute_86,code=sm_86"}) &&
	              !nvcc_args_select_arch({"-c", "k.cu"}) &&
	              !nvcc_args_select_arch({"--", "-arch=sm_86"}),
	      "explicit architecture detection");

	TempDir t("nvcc");
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	ScopedEnv arch("MACNV_CUDA_ARCH", nullptr);
	ScopedEnv home("MACNV_HOME", nullptr);
	int probes = 0;
	std::string live = "sm_89";
	const NvccProbeFn probe = [&](const std::string &, struct macnv_telemetry_resp *tr) {
		++probes;
		std::snprintf(tr->sm_arch, sizeof(tr->sm_arch), "%s", live.c_str());
		return 0;
	};
	NvccPlan plan;
	std::string err;
	auto env_of = [&](const char *name) -> std::string {
		for (const auto &kv : plan.env) {
			if (kv.first == name)
				return kv.second;
		}
		return "<unset>";
	};
	CHECK(build_nvcc_plan(p, {"-cubin", "k.cu"}, probe, plan, err) == 0, "plan: %s",
	      err.c_str());
	CHECK(plan.driver == p.bin_dir + "/macnv-nvcc" && plan.argv.size() == 3u &&
	              plan.argv[0] == plan.driver && plan.argv[2] == "k.cu",
	      "driver and forwarded args");
	CHECK(probes == 1 && env_of("MACNV_CUDA_ARCH") == "sm_89" && plan.detected_arch == "sm_89",
	      "live arch exported");
	CHECK(env_of("MACNV_HOME") == p.root, "MACNV_HOME for an installed prefix");
	CHECK(build_nvcc_plan(p, {"-arch=sm_86", "k.cu"}, probe, plan, err) == 0 && probes == 1 &&
	              env_of("MACNV_CUDA_ARCH") == "<unset>",
	      "explicit -arch skips the probe");
	CHECK(build_nvcc_plan(p, {"--help"}, probe, plan, err) == 0 && probes == 1,
	      "--help skips the probe");
	{
		ScopedEnv set("MACNV_CUDA_ARCH", "sm_120");
		CHECK(build_nvcc_plan(p, {"k.cu"}, probe, plan, err) == 0 && probes == 1 &&
		              env_of("MACNV_CUDA_ARCH") == "<unset>",
		      "MACNV_CUDA_ARCH wins");
	}
	live = "bogus";
	CHECK(build_nvcc_plan(p, {"k.cu"}, probe, plan, err) == 0 &&
	              env_of("MACNV_CUDA_ARCH") == "<unset>",
	      "malformed live arch ignored");
	const NvccProbeFn offline = [](const std::string &, struct macnv_telemetry_resp *) {
		return -MACNV_LX_ECONNREFUSED;
	};
	CHECK(build_nvcc_plan(p, {"k.cu"}, offline, plan, err) == 0 &&
	              env_of("MACNV_CUDA_ARCH") == "<unset>",
	      "offline daemon leaves arch to macnv-nvcc");
	::unlink((p.bin_dir + "/macnv-nvcc").c_str());
	CHECK(build_nvcc_plan(p, {"k.cu"}, probe, plan, err) == -ENOENT &&
	              contains(err, "macnv-nvcc"),
	      "missing driver");
	CHECK(cmd_nvcc(p, {"k.cu"}) == 1, "cmd_nvcc without a driver fails");
	report("nvcc_plan");
}

} /* namespace */

void test_runtime_install_universal()
{
	TempDir t("universal");
	ScopedEnv home("HOME", t.path().c_str());
	ScopedEnv data("XDG_DATA_HOME", (t.path() + "/data").c_str());
	const auto p = make_fake_prefix(t.path() + "/prefix");
	const std::string args_file = t.path() + "/build.args";
	write_file(p.libexec_dir + "/nvk/scripts/build-nvk.sh",
	           "#!/bin/sh\nset -eu\nprintf '%s\\n' \"$@\" > '" + args_file +
	                   R"('
mkdir -p "$4/install/lib" "$4/install/share/vulkan/icd.d"
echo driver > "$4/install/lib/libvulkan_nouveau.dylib"
echo '{"ICD":{"api_version":"1.4.321","library_path":"../../../lib/libvulkan_nouveau.dylib"}}' > "$4/install/share/vulkan/icd.d/nouveau_icd.json"
)",
	           0755);

	CHECK(cmd_runtime(p, {"install", "nvk"}) == 0, "plain NVK install");
	CHECK(!contains(read_file(args_file), "--universal"), "no --universal by default: %s",
	      read_file(args_file).c_str());
	CHECK(cmd_runtime(p, {"install", "nvk", "--universal"}) == 0, "universal NVK install");
	const std::string args = read_file(args_file);
	CHECK(contains(args, "--sdk-prefix\n" + p.root + "\n") && contains(args, "\n--universal\n"),
	      "build-nvk.sh gets --universal: %s", args.c_str());
	CHECK(cmd_runtime(p, {"install", "nvk", "--universal", "--reconfigure"}) == 0 &&
	              contains(read_file(args_file), "--universal\n--reconfigure\n"),
	      "--universal combines with the other NVK options");
	CHECK(exists(p.root + "/" + kVulkanLibrary), "universal install stages the driver");

	/* --universal is an NVK option: other components and bare requests reject it cleanly. */
	CHECK(cmd_runtime(p, {"install", "cublas", "--universal"}) == 2,
	      "--universal is rejected for cublas");
	CHECK(cmd_runtime(p, {"install", "cuda-headers", "--universal"}) == 2,
	      "--universal is rejected for cuda-headers");
	CHECK(cmd_runtime(p, {"install", "--universal"}) == 2, "--universal needs a component");
	fs::remove(args_file);
	CHECK(cmd_runtime(p, {"install", "cublas", "--universal"}) == 2 && !exists(args_file),
	      "a rejected request builds nothing");
	int rc = -1;
	const std::string help =
		capture_stdout([&] { return cmd_runtime(p, {"install", "--help"}); }, rc);
	CHECK(rc == 0 && contains(help, "--universal"),
	      "runtime install --help documents --universal");
	report("runtime_install_universal");
}

void test_exec_vulkan_universal_loader()
{
	TempDir t("exec_loader");
	ScopedEnv home("HOME", t.path().c_str());
	ScopedEnv sdl("SDL_VULKAN_LIBRARY", nullptr);
	ScopedEnv dyld("DYLD_FALLBACK_LIBRARY_PATH", nullptr);
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	write_file(p.lib_dir + "/libvulkan_nouveau.dylib", "driver");
	write_file(
		p.root + "/share/vulkan/icd.d/nouveau_icd.json",
		R"({"ICD":{"api_version":"1.4.321","library_path":"../../../lib/libvulkan_nouveau.dylib"}})");
	const std::string gaming_lib = p.root + "/apps/gaming/lib";
	const std::string loader = gaming_lib + "/libvulkan.1.dylib";

	std::vector<std::pair<std::string, std::string>> env;
	std::string err;
	auto value_of = [&](const char *name) -> std::string {
		for (const auto &kv : env) {
			if (kv.first == name)
				return kv.second;
		}
		return "<unset>";
	};
	CHECK(build_exec_env(p, "vulkan", env, err) == 0, "vulkan env: %s", err.c_str());
	CHECK(value_of("SDL_VULKAN_LIBRARY") == "<unset>" &&
	              value_of("DYLD_FALLBACK_LIBRARY_PATH") == "<unset>",
	      "no staged gaming loader, no loader environment");

	write_file(loader, "universal loader");
	CHECK(build_exec_env(p, "vulkan", env, err) == 0, "vulkan env with loader: %s",
	      err.c_str());
	CHECK(value_of("SDL_VULKAN_LIBRARY") == loader, "SDL_VULKAN_LIBRARY %s",
	      value_of("SDL_VULKAN_LIBRARY").c_str());
	CHECK(value_of("DYLD_FALLBACK_LIBRARY_PATH") == gaming_lib + ":/usr/local/lib:/usr/lib",
	      "DYLD_FALLBACK_LIBRARY_PATH %s", value_of("DYLD_FALLBACK_LIBRARY_PATH").c_str());
	{
		ScopedEnv mine_sdl("SDL_VULKAN_LIBRARY", "/mine/libvulkan.dylib");
		ScopedEnv mine_dyld("DYLD_FALLBACK_LIBRARY_PATH", "/prev/lib");
		CHECK(build_exec_env(p, "vulkan", env, err) == 0, "caller overrides: %s",
		      err.c_str());
		CHECK(value_of("SDL_VULKAN_LIBRARY") == "<unset>",
		      "a caller's SDL_VULKAN_LIBRARY wins");
		CHECK(value_of("DYLD_FALLBACK_LIBRARY_PATH") == gaming_lib + ":/prev/lib",
		      "loader directory goes first: %s",
		      value_of("DYLD_FALLBACK_LIBRARY_PATH").c_str());
	}
	CHECK(build_exec_env(p, "cuda", env, err) == 0 &&
	              value_of("SDL_VULKAN_LIBRARY") == "<unset>" &&
	              value_of("DYLD_FALLBACK_LIBRARY_PATH") == "<unset>",
	      "only the vulkan runtime prefers the gaming loader");

	/* From a source checkout the loader comes from the target prefix ($MACNV_HOME). */
	const std::string repo = t.path() + "/repo";
	const std::string target = t.path() + "/target";
	fs::create_directories(repo + "/build");
	write_file(target + "/apps/gaming/lib/libvulkan.1.dylib", "universal loader");
	write_file(t.path() + "/tree-icd.json", "{}");
	ScopedEnv macnv_home("MACNV_HOME", target.c_str());
	ScopedEnv icd_env("MACNV_VULKAN_ICD", (t.path() + "/tree-icd.json").c_str());
	const InstallPaths tree = resolve_install_paths_from_exe(repo + "/build/macnv");
	CHECK(tree.mode == LayoutMode::InTree, "source checkout layout");
	CHECK(build_exec_env(tree, "vulkan", env, err) == 0, "in-tree vulkan env: %s", err.c_str());
	CHECK(value_of("SDL_VULKAN_LIBRARY") == target + "/apps/gaming/lib/libvulkan.1.dylib" &&
	              value_of("DYLD_FALLBACK_LIBRARY_PATH") ==
	                      target + "/apps/gaming/lib:/usr/local/lib:/usr/lib",
	      "in-tree uses the target prefix loader: %s", value_of("SDL_VULKAN_LIBRARY").c_str());
	report("exec_vulkan_universal_loader");
}

/* Big-endian fat header with one entry per cputype (fat_arch: cputype, subtype, offset, size, align). */
std::string fake_fat_macho(const std::vector<uint32_t> &cputypes)
{
	auto be32 = [](uint32_t v) {
		std::string s(4u, '\0');
		for (int i = 0; i < 4; ++i)
			s[size_t(i)] = char((v >> (24 - 8 * i)) & 0xffu);
		return s;
	};
	std::string s = be32(0xcafebabeu) + be32(uint32_t(cputypes.size()));
	for (uint32_t cpu : cputypes)
		s += be32(cpu) + be32(0u) + be32(0x4000u) + be32(0x100u) + be32(14u);
	return s + std::string(64u, '\0');
}

/* Thin 64-bit little-endian Mach-O header: MH_MAGIC_64 then cputype. */
std::string fake_thin_macho(uint32_t cputype)
{
	std::string s = "\xcf\xfa\xed\xfe";
	for (int i = 0; i < 4; ++i)
		s += char((cputype >> (8 * i)) & 0xffu);
	return s + std::string(64u, '\0');
}

void test_doctor_vulkan_arch_slices()
{
	constexpr uint32_t kArm64 = 0x0100000cu;
	constexpr uint32_t kX86_64 = 0x01000007u;
	TempDir t("doctor_arch");
	ScopedEnv home("HOME", t.path().c_str());
	ScopedEnv data("XDG_DATA_HOME", (t.path() + "/data").c_str());
	const InstallPaths p = make_fake_prefix(t.path() + "/prefix");
	const std::string lib = p.lib_dir + "/libvulkan_nouveau.dylib";
	const std::string wsi = p.lib_dir + "/libmacnv_wsi_metal.dylib";
	write_file(
		p.root + "/share/vulkan/icd.d/nouveau_icd.json",
		R"({"ICD":{"api_version":"1.4.321","library_path":"../../../lib/libvulkan_nouveau.dylib"}})");
	FakeHost host;
	auto probes = host.probes();
	auto env = make_default_sdk_registration_env();
	env.homebrew_icds.clear();
	probes.sdk_env = env;
	auto icd_check = [&](const InstallPaths &paths) {
		auto checks = run_doctor_checks(paths, t.path() + "/none.sock", probes);
		const DoctorCheck *c = find_doctor_check(checks, "vulkan_icd");
		CHECK(c != nullptr, "vulkan_icd check present");
		return c ? *c : DoctorCheck{};
	};

	write_file(lib, fake_thin_macho(kArm64));
	DoctorCheck c = icd_check(p);
	CHECK(c.status == CheckStatus::Pass && contains(c.detail, "libvulkan_nouveau: arm64;") &&
	              !contains(c.detail, "x86_64") &&
	              contains(c.detail, "libmacnv_wsi_metal: not installed"),
	      "single-arch driver, no WSI: %s", c.detail.c_str());
	write_file(wsi, fake_thin_macho(kArm64));
	c = icd_check(p);
	CHECK(c.status == CheckStatus::Pass && contains(c.detail, "libvulkan_nouveau: arm64;") &&
	              contains(c.detail, "libmacnv_wsi_metal: arm64") &&
	              !contains(c.detail, "x86_64"),
	      "arm64 driver and WSI: %s", c.detail.c_str());

	const auto universal = fake_fat_macho({kX86_64, kArm64});
	write_file(lib, fake_fat_macho({kArm64, kX86_64}));
	for (const char *name : {"libmacnv_wire", "libmacnv_metal", "libmacnv_wsi_metal"})
		write_file(p.lib_dir + "/" + name + ".dylib", universal);
	for (const char *name : {"libmacnv_wire", "libmacnv_metal", "libmacnv_wsi_metal"}) {
		const std::string client = p.lib_dir + "/" + name + ".dylib";
		fs::remove(client);
		c = icd_check(p);
		CHECK(c.status == CheckStatus::Warn &&
		              contains(c.detail, std::string(name) + ": not installed"),
		      "missing %s: %s", name, c.detail.c_str());
		write_file(client, fake_thin_macho(kArm64));
		c = icd_check(p);
		CHECK(c.status == CheckStatus::Warn &&
		              contains(c.detail, std::string(name) + ": arm64") &&
		              contains(c.fix, "release package") &&
		              !contains(c.fix, "runtime install"),
		      "thin %s: %s / %s", name, c.detail.c_str(), c.fix.c_str());
		write_file(client, universal);
	}
	c = icd_check(p);
	CHECK(c.status == CheckStatus::Pass &&
	              contains(c.detail, "libvulkan_nouveau: arm64 + x86_64") &&
	              contains(c.detail, "libmacnv_wsi_metal: x86_64 + arm64"),
	      "universal driver and clients: %s", c.detail.c_str());
	const auto brew = make_fake_prefix(t.path() + "/Cellar/macnv/0.2.0/libexec");
	const auto tree = resolve_install_paths_from_exe(t.path() + "/src/build/macnv");
	for (const auto &layout : {brew, tree}) {
		write_file(vulkan_root(layout) + "/" + kVulkanLibrary, universal);
		write_file(vulkan_root(layout) + "/" + kVulkanIcd,
		           read_file(p.root + "/" + kVulkanIcd));
		c = icd_check(layout);
		CHECK(c.status == CheckStatus::Warn &&
		              contains(c.detail, "libmacnv_metal: not installed") &&
		              contains(c.fix, layout.mode == LayoutMode::InTree
		                                      ? "make nvk-universal"
		                                      : "brew reinstall macnv"),
		      "universal client repair: %s / %s", c.detail.c_str(), c.fix.c_str());
	}
	write_file(lib, "not a mach-o file");
	c = icd_check(p);
	CHECK(c.status == CheckStatus::Pass &&
	              contains(c.detail, "libvulkan_nouveau: unknown architecture"),
	      "non-Mach-O driver is reported, not fatal: %s", c.detail.c_str());
	write_file(lib, std::string("\xca\xfe\xba\xbe\x00\x00", 6));
	c = icd_check(p);
	CHECK(contains(c.detail, "unknown architecture"), "truncated fat header: %s",
	      c.detail.c_str());
	report("doctor_vulkan_arch_slices");
}

int main()
{
	std::printf("Running macnv CLI tests...\n");
	/* Isolate every test from the real user environment and daemon. */
	TempDir root("main");
	const std::string home = root.path() + "/home";
	fs::create_directories(home);
	::setenv("HOME", home.c_str(), 1);
	::setenv("MACNV_SOCKET", (root.path() + "/no-daemon.sock").c_str(), 1);
	for (const char *name :
	     {"MACNV_HOME", "MACNV_CUDA_LIB", "MACNV_CUDART_LIB", "MACNV_CUBLAS_LIB",
	      "MACNV_WIRE_LIB", "MACNV_METAL_LIB", "MACNV_FW_DIR", "MACNV_FW_DEST",
	      "MACNV_CUDA_SYSROOT", "MACNV_CUDA_ARCH", "MACNV_TINYGPU_APP", "XDG_DATA_HOME",
	      "MACNV_VULKAN_LIB", "MACNV_VULKAN_ICD", "XDG_STATE_HOME", "DYLD_LIBRARY_PATH",
	      "SDL_VULKAN_LIBRARY", "DYLD_FALLBACK_LIBRARY_PATH"})
		::unsetenv(name);

	test_path_layouts();
	test_sdk_json_and_env();
	test_sdk_register_unregister();
	test_sdk_info_json();
	test_exec_env_and_validation();
	test_version_json();
	test_app_list_and_lifecycle();
	test_doctor_checks();
	test_vulkan_registration();
	test_exec_vulkan_universal_loader();
	test_runtime_install_universal();
	test_doctor_vulkan_arch_slices();
	test_nvk_registration_refresh();
	test_homebrew_nvk();
	test_setup_flow();
	test_uninstall();
	test_service_plist_and_flags();
	test_runtime_components();
	test_source_checkout_is_never_a_prefix();
	test_json_rejects_invalid_utf8_and_nul();
	test_remove_tree_and_runtime_locations();
	test_nvcc_plan();

	if (g_failures != 0) {
		std::fprintf(stderr, "%d macnv CLI check(s) failed\n", g_failures);
		return 1;
	}
	std::printf("All macnv CLI tests passed.\n");
	return 0;
}
