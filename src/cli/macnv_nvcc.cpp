/*
 * macnv CLI: src/cli/macnv_nvcc.cpp
 */

#include "cli/macnv_nvcc.h"
#include "cli/macnv_daemon_check.h"

#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace macnv::cli
{
namespace
{

constexpr int kArchProbeTimeoutMs = 1000;

const char *env_nonempty(const char *name)
{
	const char *v = std::getenv(name);
	return (v && v[0] != '\0') ? v : nullptr;
}

bool starts_with(const std::string &s, const char *prefix)
{
	return s.rfind(prefix, 0u) == 0u;
}

} /* namespace */

bool nvcc_args_select_arch(const std::vector<std::string> &args)
{
	for (const auto &a : args) {
		if (a == "--")
			break;
		if (a == "-arch" || a == "--arch" || a == "--gpu-architecture" || a == "-gencode" ||
		    a == "--generate-code" || starts_with(a, "-arch=") ||
		    starts_with(a, "--arch=") || starts_with(a, "--gpu-architecture=") ||
		    starts_with(a, "-gencode=") || starts_with(a, "--generate-code="))
			return true;
	}
	return false;
}

bool is_valid_sm_arch(const std::string &arch)
{
	if (!starts_with(arch, "sm_"))
		return false;
	size_t i = 3u;
	size_t digits = 0u;
	while (i < arch.size() && std::isdigit(static_cast<unsigned char>(arch[i]))) {
		++i;
		++digits;
	}
	if (digits < 2u || digits > 3u)
		return false;
	if (i < arch.size() && (arch[i] == 'a' || arch[i] == 'f'))
		++i;
	return i == arch.size();
}

int build_nvcc_plan(const InstallPaths &paths, const std::vector<std::string> &args,
                    const NvccProbeFn &probe, NvccPlan &out, std::string &err)
{
	out = NvccPlan{};
	err.clear();
	out.driver = find_nvcc_binary(paths);
	if (out.driver.empty()) {
		err = "CUDA compiler driver not found (expected " +
		      ((paths.mode == LayoutMode::Installed)
		               ? paths.bin_dir + "/macnv-nvcc"
		               : paths.root + "/scripts/macnv-nvcc.sh") +
		      ")";
		return -ENOENT;
	}
	out.argv.push_back(out.driver);
	out.argv.insert(out.argv.end(), args.begin(), args.end());

	if (paths.mode == LayoutMode::Installed && !env_nonempty("MACNV_HOME"))
		out.env.emplace_back("MACNV_HOME", paths.root);
	if (!env_nonempty("MACNV_CUDA_SYSROOT")) {
		if (const std::string sysroot = find_cuda_sysroot(paths); !sysroot.empty())
			out.env.emplace_back("MACNV_CUDA_SYSROOT", sysroot);
	}

	bool help = false;
	for (const auto &a : args)
		help = help || a == "-h" || a == "--help";
	if (help || env_nonempty("MACNV_CUDA_ARCH") || nvcc_args_select_arch(args) || !probe)
		return 0;
	struct macnv_telemetry_resp t = {};
	if (probe(default_socket_path(), &t) == 0) {
		t.sm_arch[sizeof(t.sm_arch) - 1u] = '\0';
		const std::string arch = t.sm_arch;
		if (is_valid_sm_arch(arch)) {
			out.detected_arch = arch;
			out.env.emplace_back("MACNV_CUDA_ARCH", arch);
		}
	}
	return 0;
}

int cmd_nvcc(const InstallPaths &paths, const std::vector<std::string> &args)
{
	NvccPlan plan;
	std::string err;
	const NvccProbeFn probe = [](const std::string &sock, struct macnv_telemetry_resp *t) {
		return probe_macnvd(sock, t, kArchProbeTimeoutMs);
	};
	if (build_nvcc_plan(paths, args, probe, plan, err) != 0) {
		std::fprintf(stderr, "macnv nvcc: %s\n", err.c_str());
		return 1;
	}
	for (const auto &kv : plan.env)
		::setenv(kv.first.c_str(), kv.second.c_str(), 1);
	std::vector<char *> cargv;
	cargv.reserve(plan.argv.size() + 1u);
	for (const auto &s : plan.argv)
		cargv.push_back(const_cast<char *>(s.c_str()));
	cargv.push_back(nullptr);
	std::fflush(stdout);
	::execv(plan.driver.c_str(), cargv.data());
	std::fprintf(stderr, "macnv nvcc: cannot run %s: %s\n", plan.driver.c_str(),
	             std::strerror(errno));
	return 127;
}

} /* namespace macnv::cli */
