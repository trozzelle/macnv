/*
 * macnv CLI: src/cli/macnv_power.h
 *
 * `macnv power [show|set|reset]`: view and change the NVIDIA GPU power limit
 * and fan PWM through macnvd (Wire v3 MACNV_OP_POWER_GET / MACNV_OP_POWER_SET via
 * macnv_wire_power_get() / macnv_wire_power_set(); a reset is a POWER_SET whose
 * reset_mask names the fields to restore).
 */
#ifndef MACNV_CLI_POWER_H
#define MACNV_CLI_POWER_H

#include "cli/macnv_paths.h"
#include "macnv/wire.h"

#include <cstdint>
#include <string>
#include <vector>

namespace macnv::cli
{

enum class PowerPreset : uint8_t {
	None = 0,
	Quiet = 1,
	Balanced = 2,
	Full = 3,
};

struct PowerCliParsed {
	enum class Action : uint8_t { Show, Set, Reset, Help };
	Action action = Action::Show;
	std::string socket_path;
	bool json_out = false;
	PowerPreset preset = PowerPreset::None;
	struct macnv_power_set_req req = {};
};

/*
 * quiet = 70%, balanced = 80% of default_mw rounded to the nearest 5 W and clamped to
 * [min_mw, default_mw]; full = default_mw. None, or an unknown default (0), returns 0.
 */
uint32_t compute_power_preset_mw(PowerPreset preset, uint32_t min_mw, uint32_t default_mw);

/*
 * True when the daemon reported the power-limit bounds. Hardware that exposes its enforced
 * limit read-only reports min = default = max = 0 (unknown bounds).
 */
bool power_limit_bounds_known(const struct macnv_power_state_resp &st);

/* Parse the arguments following `macnv power`. Returns 0 or -EINVAL with a message in err. */
int parse_power_cli_args(const std::vector<std::string> &args, PowerCliParsed &out,
                         std::string &err);

/*
 * Actionable explanation of a rejected POWER_SET (status = -MACNV_LX_*). `live` is a fresh
 * POWER_GET snapshot or nullptr when unavailable; it sharpens read-only / range messages.
 */
std::string explain_power_set_error(const struct macnv_power_set_req &req, int32_t status,
                                    const struct macnv_power_state_resp *live);

std::string format_power_state_human(const struct macnv_power_state_resp &st);
std::string format_power_state_json(const struct macnv_power_state_resp &st);

int cmd_power(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace macnv::cli */

#endif /* MACNV_CLI_POWER_H */
