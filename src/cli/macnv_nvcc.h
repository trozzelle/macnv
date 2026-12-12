/*
 * macnv CLI: src/cli/macnv_nvcc.h
 *
 * `macnv nvcc [args...]`: forwards to the macnv-nvcc CUDA compiler driver
 * (<prefix>/bin/macnv-nvcc, or scripts/macnv-nvcc.sh in a source checkout),
 * exporting the live macnvd SM architecture as MACNV_CUDA_ARCH when neither
 * the environment nor the arguments choose one, plus the prefix and CUDA sysroot.
 */
#ifndef MACNV_CLI_NVCC_H
#define MACNV_CLI_NVCC_H

#include "cli/macnv_paths.h"
#include "macnv/wire.h"

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace macnv::cli
{

using NvccProbeFn = std::function<int(const std::string &sock, struct macnv_telemetry_resp *)>;

struct NvccPlan {
	std::string driver;                                   /* executable to run */
	std::vector<std::string> argv;                        /* argv[0] = driver */
	std::vector<std::pair<std::string, std::string>> env; /* variables to export */
	std::string detected_arch;                            /* live sm_XY, "" if not probed */
};

/* True when args already select an architecture (-arch, --gpu-architecture, -gencode ...). */
bool nvcc_args_select_arch(const std::vector<std::string> &args);

/* True for an "sm_<2-3 digits>[a|f]" architecture string. */
bool is_valid_sm_arch(const std::string &arch);

/*
 * Resolve the driver and environment. MACNV_CUDA_ARCH is probed from macnvd (via probe)
 * only when it is unset, args do not select an architecture, and args are not --help.
 * Returns 0, or -ENOENT with err set when no driver exists.
 */
int build_nvcc_plan(const InstallPaths &paths, const std::vector<std::string> &args,
                    const NvccProbeFn &probe, NvccPlan &out, std::string &err);

int cmd_nvcc(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_NVCC_H */
