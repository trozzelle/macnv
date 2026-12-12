/*
 * macnv CLI: src/cli/macnv_power.cpp
 *
 * `macnv power [show|set|reset]` argument parsing, presets, state rendering
 * (human and JSON), and the macnvd POWER_GET / POWER_SET client.
 */

#include "cli/macnv_power.h"

#include "cli/json.h"
#include "cli/macnv_daemon_check.h"

#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>

namespace macnv::cli
{
namespace
{

struct FieldInfo {
	uint32_t field; /* MACNV_POWER_FIELD_* */
	const char *name;
};

/* Reset targets and persisted-field names, in wire bit order. */
constexpr FieldInfo k_fields[] = {
	{MACNV_POWER_FIELD_POWER_LIMIT, "watts"},
	{MACNV_POWER_FIELD_FAN_PWM, "fan-pwm"},
};

struct SourceInfo {
	uint32_t bit; /* MACNV_POWER_SRC_* */
	const char *name;
};

constexpr SourceInfo k_sources[] = {
	{MACNV_POWER_SRC_BOOT_DEFAULT, "boot-default"},
	{MACNV_POWER_SRC_SAVED_CONFIG, "saved-config"},
	{MACNV_POWER_SRC_CLI_OVERRIDE, "cli-override"},
	{MACNV_POWER_SRC_LIVE_RPC, "live"},
};

/* Largest whole-watt value whose milliwatt form fits the 32-bit wire field. */
constexpr uint32_t kMaxWatts = UINT32_MAX / 1000u;
constexpr uint32_t kPresetStepMw = 5000u;

[[gnu::format(printf, 1, 2)]] std::string strf(const char *fmt, ...)
{
	char buf[512];
	va_list ap;
	va_start(ap, fmt);
	int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
	va_end(ap);
	if (n < 0)
		return std::string();
	if (static_cast<size_t>(n) < sizeof(buf))
		return std::string(buf, static_cast<size_t>(n));
	std::string big(static_cast<size_t>(n) + 1u, '\0');
	va_start(ap, fmt);
	std::vsnprintf(big.data(), big.size(), fmt, ap);
	va_end(ap);
	big.resize(static_cast<size_t>(n));
	return big;
}

/* Strict unsigned base-10: digits only, no sign/space/prefix, value <= max. */
bool parse_u32(std::string_view s, uint32_t max, uint32_t &out)
{
	if (s.empty())
		return false;
	uint64_t v = 0u;
	for (char c : s) {
		if (c < '0' || c > '9')
			return false;
		v = v * 10u + static_cast<uint64_t>(c - '0');
		if (v > max)
			return false;
	}
	out = static_cast<uint32_t>(v);
	return true;
}

/* "350 W" for whole watts, "231.5 W" otherwise. */
std::string watts_str(uint32_t mw)
{
	if (mw % 1000u == 0u)
		return strf("%u W", mw / 1000u);
	return strf("%.1f W", static_cast<double>(mw) / 1000.0);
}

std::string usage_text()
{
	return "Usage: macnv power [show] [--json] [--socket PATH]\n"
	       "       macnv power set [WATTS|quiet|balanced|full] [options]\n"
	       "       macnv power reset [all|watts|fan] [--no-persist] [--json] [--socket PATH]\n"
	       "\n"
	       "View or change the NVIDIA GPU power limit and fan PWM via macnvd.\n"
	       "\n"
	       "show                      Print live power draw, power limit, and fan state "
	       "(default)\n"
	       "set                       Apply a power limit and/or fan PWM; saved to power.json "
	       "unless --no-persist\n"
	       "reset                     Restore firmware defaults and drop the saved setting "
	       "(default target: all)\n"
	       "\n"
	       "Power limit (set; one form per request):\n"
	       "  WATTS | --watts W       Power limit in whole watts\n"
	       "  --mw MW                 Power limit in milliwatts\n"
	       "  quiet                   70% of the default limit (rounded to 5 W)\n"
	       "  balanced                80% of the default limit (rounded to 5 W)\n"
	       "  full                    The default (board) limit\n"
	       "  --allow-over-default    Permit a limit above the board default\n"
	       "\n"
	       "Fan (set):\n"
	       "  --fan-pwm PCT           Fixed fan duty cycle 0..100 (reset fan returns to "
	       "automatic)\n"
	       "\n"
	       "Common options:\n"
	       "  --no-persist, --no-save Apply to the GPU without writing power.json\n"
	       "  --json                  Machine-readable output\n"
	       "  --socket PATH           macnvd socket (default: $MACNV_SOCKET or "
	       "/tmp/macnvd.sock)\n"
	       "  -h, --help              Show this help\n"
	       "\n"
	       "GPUs that report their power limit read-only show unknown bounds; set/reset of "
	       "the\n"
	       "limit is then refused by macnvd.\n"
	       "\n"
	       "Examples:\n"
	       "  macnv power\n"
	       "  macnv power set 300\n"
	       "  macnv power set --mw 287500 --no-persist\n"
	       "  macnv power set quiet\n"
	       "  macnv power set --fan-pwm 60\n"
	       "  macnv power reset fan\n";
}

std::string join_field_names(uint32_t mask)
{
	std::string out;
	for (const auto &f : k_fields) {
		if (!(mask & f.field))
			continue;
		if (!out.empty())
			out += ", ";
		out += f.name;
	}
	return out;
}

std::string source_list(uint32_t mask)
{
	std::string out;
	for (const auto &s : k_sources) {
		if (!(mask & s.bit))
			continue;
		if (!out.empty())
			out += ", ";
		out += s.name;
	}
	return out;
}

JsonValue u32_or_null(uint32_t mw, bool known)
{
	return known ? JsonValue(mw) : JsonValue(nullptr);
}

std::string read_only_limit_message(const struct macnv_power_state_resp &st)
{
	return "this GPU reports its power limit (" + watts_str(st.power_limit_current_mw) +
	       ") read-only with unknown bounds; macnvd cannot change it on this GPU or firmware";
}

/* ------------------------------------------------------------------------- */
/* Daemon I/O                                                                */
/* ------------------------------------------------------------------------- */

/* 0, a transport error, or the daemon status (all -MACNV_LX_*). */
int32_t power_get(const std::string &sock, struct macnv_power_state_resp &st)
{
	int32_t status = 0;
	const int rc = macnv_wire_power_get(sock.c_str(), &st, &status);
	return rc != 0 ? rc : status;
}

int32_t power_set(const std::string &sock, const struct macnv_power_set_req &req,
                  struct macnv_power_state_resp &st)
{
	int32_t status = 0;
	const int rc = macnv_wire_power_set(sock.c_str(), &req, &st, &status);
	return rc != 0 ? rc : status;
}

void emit_error(const std::string &msg, int32_t rc, bool json_out)
{
	std::fprintf(stderr, "macnv power: %s\n", msg.c_str());
	if (json_out) {
		JsonValue j = JsonValue::make_object();
		j["ok"] = false;
		j["error"] = msg;
		j["errno"] = rc;
		std::string s = json_stringify(j) + "\n";
		std::fwrite(s.data(), 1u, s.size(), stdout);
	}
}

} /* namespace */

/* ------------------------------------------------------------------------- */
/* Pure helpers                                                              */
/* ------------------------------------------------------------------------- */

uint32_t compute_power_preset_mw(PowerPreset preset, uint32_t min_mw, uint32_t default_mw)
{
	if (default_mw == 0u)
		return 0u;
	uint64_t pct;
	switch (preset) {
	case PowerPreset::Quiet:
		pct = 70u;
		break;
	case PowerPreset::Balanced:
		pct = 80u;
		break;
	case PowerPreset::Full:
		return default_mw;
	default:
		return 0u;
	}
	const uint64_t raw = (static_cast<uint64_t>(default_mw) * pct + 50u) / 100u;
	uint64_t v = ((raw + kPresetStepMw / 2u) / kPresetStepMw) * kPresetStepMw;
	/* min_mw > default_mw is nonsensical; the default limit wins. */
	const uint64_t lo = min_mw < default_mw ? min_mw : default_mw;
	if (v < lo)
		v = lo;
	if (v > default_mw)
		v = default_mw;
	return static_cast<uint32_t>(v);
}

bool power_limit_bounds_known(const struct macnv_power_state_resp &st)
{
	return st.power_limit_min_mw != 0u || st.power_limit_default_mw != 0u ||
	       st.power_limit_max_mw != 0u;
}

int parse_power_cli_args(const std::vector<std::string> &args, PowerCliParsed &out,
                         std::string &err)
{
	out = PowerCliParsed{};
	err.clear();

	size_t i = 0u;
	PowerCliParsed::Action action = PowerCliParsed::Action::Show;
	if (!args.empty() && !args[0].empty() && args[0][0] != '-') {
		const std::string &sub = args[0];
		if (sub == "show") {
			action = PowerCliParsed::Action::Show;
		} else if (sub == "set") {
			action = PowerCliParsed::Action::Set;
		} else if (sub == "reset") {
			action = PowerCliParsed::Action::Reset;
		} else if (sub == "help") {
			out.action = PowerCliParsed::Action::Help;
			return 0;
		} else {
			err = "unknown subcommand '" + sub + "' (expected show, set, or reset)";
			return -EINVAL;
		}
		i = 1u;
	}
	out.action = action;
	const bool is_set = action == PowerCliParsed::Action::Set;
	const bool is_reset = action == PowerCliParsed::Action::Reset;

	bool no_persist = false, allow_over = false, power_specified = false, have_target = false;
	const char *const k_power_twice =
		"power limit specified more than once (WATTS, presets, --watts and --mw are "
		"mutually exclusive)";

	for (; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			out = PowerCliParsed{};
			out.action = PowerCliParsed::Action::Help;
			return 0;
		}

		if (a.empty() || a[0] != '-') {
			/* Positional */
			if (is_set) {
				if (power_specified) {
					err = k_power_twice;
					return -EINVAL;
				}
				if (a == "quiet") {
					out.preset = PowerPreset::Quiet;
				} else if (a == "balanced") {
					out.preset = PowerPreset::Balanced;
				} else if (a == "full") {
					out.preset = PowerPreset::Full;
				} else {
					uint32_t w = 0u;
					if (!parse_u32(a, kMaxWatts, w)) {
						err = "invalid power limit '" + a +
						      "' (expected whole watts or "
						      "quiet|balanced|full)";
						return -EINVAL;
					}
					out.req.power_limit_mw = w * 1000u;
					out.req.set_mask |= MACNV_POWER_FIELD_POWER_LIMIT;
				}
				power_specified = true;
			} else if (is_reset) {
				if (have_target) {
					err = "reset takes a single target";
					return -EINVAL;
				}
				have_target = true;
				if (a == "all")
					out.req.reset_mask = MACNV_POWER_FIELD_ALL;
				else if (a == "watts")
					out.req.reset_mask = MACNV_POWER_FIELD_POWER_LIMIT;
				else if (a == "fan" || a == "fan-pwm")
					out.req.reset_mask = MACNV_POWER_FIELD_FAN_PWM;
				else {
					err = "unknown reset target '" + a +
					      "' (expected all, watts, or fan)";
					return -EINVAL;
				}
			} else {
				err = "unexpected argument '" + a + "'";
				return -EINVAL;
			}
			continue;
		}

		if (a.size() < 3u || a[1] != '-') {
			err = "unknown option '" + a + "'";
			return -EINVAL;
		}

		std::string name = a, inline_val;
		bool has_inline = false;
		if (const size_t eq = a.find('='); eq != std::string::npos) {
			name = a.substr(0u, eq);
			inline_val = a.substr(eq + 1u);
			has_inline = true;
		}
		auto take = [&](std::string &v) -> bool {
			if (has_inline) {
				v = inline_val;
				return true;
			}
			if (i + 1u < args.size()) {
				v = args[++i];
				return true;
			}
			err = name + " requires a value";
			return false;
		};
		auto flag_only = [&]() -> bool {
			if (has_inline) {
				err = name + " does not take a value";
				return false;
			}
			return true;
		};

		if (name == "--json") {
			if (!flag_only())
				return -EINVAL;
			out.json_out = true;
		} else if (name == "--socket") {
			if (!take(out.socket_path))
				return -EINVAL;
			if (out.socket_path.empty()) {
				err = "--socket requires a non-empty path";
				return -EINVAL;
			}
		} else if ((is_set || is_reset) &&
		           (name == "--no-persist" || name == "--no-save")) {
			if (!flag_only())
				return -EINVAL;
			no_persist = true;
		} else if (is_set && name == "--allow-over-default") {
			if (!flag_only())
				return -EINVAL;
			allow_over = true;
		} else if (is_set && (name == "--watts" || name == "--mw")) {
			if (power_specified) {
				err = k_power_twice;
				return -EINVAL;
			}
			std::string v;
			if (!take(v))
				return -EINVAL;
			const bool watts = name == "--watts";
			uint32_t n = 0u;
			if (!parse_u32(v, watts ? kMaxWatts : UINT32_MAX, n)) {
				err = "invalid value '" + v + "' for " + name + " (expected a " +
				      (watts ? "whole number of watts" : "number of milliwatts") +
				      ")";
				return -EINVAL;
			}
			out.req.power_limit_mw = watts ? n * 1000u : n;
			out.req.set_mask |= MACNV_POWER_FIELD_POWER_LIMIT;
			power_specified = true;
		} else if (is_set && name == "--fan-pwm") {
			std::string v;
			if (!take(v))
				return -EINVAL;
			if (out.req.set_mask & MACNV_POWER_FIELD_FAN_PWM) {
				err = "--fan-pwm specified more than once";
				return -EINVAL;
			}
			uint32_t n = 0u;
			if (!parse_u32(v, 100u, n)) {
				err = "invalid value '" + v + "' for --fan-pwm (expected 0..100)";
				return -EINVAL;
			}
			out.req.fan_pwm_pct = n;
			out.req.set_mask |= MACNV_POWER_FIELD_FAN_PWM;
		} else {
			err = "unknown option '" + name + "'";
			return -EINVAL;
		}
	}

	if (is_set && !power_specified && out.req.set_mask == 0u) {
		err = "set needs a power limit (WATTS, --watts, --mw, quiet, balanced, full) or "
		      "--fan-pwm";
		return -EINVAL;
	}
	if (is_reset && !have_target)
		out.req.reset_mask = MACNV_POWER_FIELD_ALL;
	if (is_set || is_reset) {
		out.req.flags = no_persist ? 0u : MACNV_POWER_SET_FLAG_PERSIST;
		if (allow_over)
			out.req.flags |= MACNV_POWER_SET_FLAG_ALLOW_OVER_DEFAULT;
	}
	return 0;
}

std::string explain_power_set_error(const struct macnv_power_set_req &req, int32_t status,
                                    const struct macnv_power_state_resp *live)
{
	const uint32_t touched = req.set_mask | req.reset_mask;
	const bool limit_read_only = live && (live->caps_mask & MACNV_POWER_CAP_POWER_LIMIT) &&
	                             !power_limit_bounds_known(*live);

	switch (-status) {
	case MACNV_LX_EPERM: {
		std::string m = "a " + watts_str(req.power_limit_mw) +
		                " power limit is above this GPU's default";
		if (live && live->power_limit_default_mw != 0u)
			m += " of " + watts_str(live->power_limit_default_mw);
		return m + "; pass --allow-over-default if that is intentional";
	}
	case MACNV_LX_EOPNOTSUPP: {
		std::string m;
		auto add = [&m](const std::string &part) {
			if (!m.empty())
				m += "; ";
			m += part;
		};
		if (touched & MACNV_POWER_FIELD_POWER_LIMIT) {
			if (live && !(live->caps_mask & MACNV_POWER_CAP_POWER_LIMIT))
				add("this GPU does not report a power limit");
			else if (limit_read_only)
				add(read_only_limit_message(*live));
			else
				add("the power limit is not writable (macnvd may be running with "
				    "--no-power-control)");
		}
		if (touched & MACNV_POWER_FIELD_FAN_PWM) {
			if (live && !(live->caps_mask & MACNV_POWER_CAP_FAN_PWM))
				add("this GPU does not expose fan PWM control");
			else
				add("fan PWM is not writable on this GPU (or macnvd runs with "
				    "--no-power-control)");
		}
		if (m.empty())
			m = "the requested control is not supported by this GPU";
		return m + "; run `macnv power` to see what this GPU exposes";
	}
	case MACNV_LX_ERANGE: {
		if ((req.set_mask & MACNV_POWER_FIELD_POWER_LIMIT) && live) {
			if (limit_read_only)
				return read_only_limit_message(*live);
			const uint32_t mw = req.power_limit_mw;
			if (mw < live->power_limit_min_mw || mw > live->power_limit_max_mw)
				return watts_str(mw) + " is outside this GPU's power limit range " +
				       watts_str(live->power_limit_min_mw) + ".." +
				       watts_str(live->power_limit_max_mw) +
				       "; run `macnv power` to see the valid range";
		}
		return "a requested value is outside the range this GPU supports; run `macnv "
		       "power` to see the valid range";
	}
	case MACNV_LX_EINVAL:
		return "macnvd rejected the request as invalid (check the option values)";
	default:
		return describe_wire_errno(status);
	}
}

/* ------------------------------------------------------------------------- */
/* State rendering                                                           */
/* ------------------------------------------------------------------------- */

std::string format_power_state_human(const struct macnv_power_state_resp &st)
{
	std::string out;
	const uint32_t caps = st.caps_mask;

	out += "Power\n";
	if (caps & MACNV_POWER_CAP_POWER_NOW)
		out += strf("  %-17s %s\n", "draw", watts_str(st.power_now_mw).c_str());
	if (!(caps & MACNV_POWER_CAP_POWER_LIMIT)) {
		out += strf("  %-17s unsupported by this GPU\n", "limit");
	} else if (!power_limit_bounds_known(st)) {
		out += strf("  %-17s %s  (read-only; default and range not reported by this GPU)\n",
		            "limit", watts_str(st.power_limit_current_mw).c_str());
	} else {
		out += strf("  %-17s %s  (default %s, range %s..%s)\n", "limit",
		            watts_str(st.power_limit_current_mw).c_str(),
		            watts_str(st.power_limit_default_mw).c_str(),
		            watts_str(st.power_limit_min_mw).c_str(),
		            watts_str(st.power_limit_max_mw).c_str());
	}

	if ((caps & MACNV_POWER_CAP_FAN_RPM) && (caps & MACNV_POWER_CAP_FAN_PWM))
		out += strf("  %-17s %u RPM (%u%% PWM)\n", "fan", st.fan_rpm, st.fan_pwm_pct);
	else if (caps & MACNV_POWER_CAP_FAN_RPM)
		out += strf("  %-17s %u RPM\n", "fan", st.fan_rpm);
	else if (caps & MACNV_POWER_CAP_FAN_PWM)
		out += strf("  %-17s %u%% PWM\n", "fan", st.fan_pwm_pct);
	else
		out += strf("  %-17s not reported by this GPU\n", "fan");

	const std::string src = source_list(st.source_mask);
	out += strf("  %-17s %s\n", "source", src.empty() ? "none" : src.c_str());

	if (st.config_path[0] != '\0') {
		const std::string saved = join_field_names(st.persisted_mask);
		out += strf("  %-17s %s\n", "config", st.config_path);
		out += strf("  %-17s %s\n", "saved", saved.empty() ? "none" : saved.c_str());
	} else {
		out += strf("  %-17s persistence disabled\n", "config");
	}
	if (st.persist_err != 0)
		out += strf("  %-17s failed (%s)\n", "last save",
		            describe_wire_errno(st.persist_err).c_str());
	return out;
}

std::string format_power_state_json(const struct macnv_power_state_resp &st)
{
	const uint32_t caps = st.caps_mask;
	JsonValue root = JsonValue::make_object();

	root["ok"] = (st.persist_err == 0);
	root["power_now_mw"] =
		u32_or_null(st.power_now_mw, (caps & MACNV_POWER_CAP_POWER_NOW) != 0u);

	if (caps & MACNV_POWER_CAP_POWER_LIMIT) {
		const bool known = power_limit_bounds_known(st);
		JsonValue pl = JsonValue::make_object();
		pl["current_mw"] = static_cast<uint32_t>(st.power_limit_current_mw);
		pl["default_mw"] = u32_or_null(st.power_limit_default_mw, known);
		pl["min_mw"] = u32_or_null(st.power_limit_min_mw, known);
		pl["max_mw"] = u32_or_null(st.power_limit_max_mw, known);
		pl["bounds_known"] = known;
		root["power_limit"] = std::move(pl);
	} else {
		root["power_limit"] = JsonValue(nullptr);
	}

	if (caps & (MACNV_POWER_CAP_FAN_RPM | MACNV_POWER_CAP_FAN_PWM)) {
		JsonValue fan = JsonValue::make_object();
		fan["rpm"] = u32_or_null(st.fan_rpm, (caps & MACNV_POWER_CAP_FAN_RPM) != 0u);
		fan["pwm_pct"] =
			u32_or_null(st.fan_pwm_pct, (caps & MACNV_POWER_CAP_FAN_PWM) != 0u);
		root["fan"] = std::move(fan);
	} else {
		root["fan"] = JsonValue(nullptr);
	}

	JsonValue sources = JsonValue::make_array();
	for (const auto &s : k_sources)
		if (st.source_mask & s.bit)
			sources.push_back(JsonValue(s.name));
	root["sources"] = std::move(sources);

	JsonValue persisted = JsonValue::make_array();
	for (const auto &f : k_fields)
		if (st.persisted_mask & f.field)
			persisted.push_back(JsonValue(f.name));
	root["persisted_fields"] = std::move(persisted);

	root["config_path"] = st.config_path[0] != '\0' ? JsonValue(std::string(st.config_path))
	                                                : JsonValue(nullptr);
	root["persist_err"] = static_cast<int32_t>(st.persist_err);

	return json_stringify(root) + "\n";
}

/* ------------------------------------------------------------------------- */
/* Command                                                                   */
/* ------------------------------------------------------------------------- */

int cmd_power(const InstallPaths &paths, const std::vector<std::string> &args)
{
	(void)paths;
	PowerCliParsed p;
	std::string err;
	if (parse_power_cli_args(args, p, err) != 0) {
		std::fprintf(stderr, "macnv power: %s\nRun 'macnv power --help' for usage.\n",
		             err.c_str());
		return 2;
	}
	if (p.action == PowerCliParsed::Action::Help) {
		const std::string u = usage_text();
		std::fwrite(u.data(), 1u, u.size(), stdout);
		return 0;
	}

	const std::string sock = p.socket_path.empty() ? default_socket_path() : p.socket_path;
	const int probe = probe_macnvd(sock);
	if (probe != 0) {
		const std::string msg = format_daemon_unavailable_error(sock, probe);
		std::fwrite(msg.data(), 1u, msg.size(), stderr);
		if (p.json_out) {
			JsonValue j = JsonValue::make_object();
			j["ok"] = false;
			j["error"] = "macnvd is not running or unreachable on " + sock + " (" +
			             describe_wire_errno(probe) + ")";
			j["errno"] = probe;
			std::string s = json_stringify(j) + "\n";
			std::fwrite(s.data(), 1u, s.size(), stdout);
		}
		return 1;
	}

	struct macnv_power_state_resp st = {};
	int32_t rc;

	if (p.action == PowerCliParsed::Action::Show) {
		rc = power_get(sock, st);
		if (rc != 0) {
			emit_error("failed to read power state: " + describe_wire_errno(rc), rc,
			           p.json_out);
			return 1;
		}
	} else {
		if (p.preset != PowerPreset::None) {
			struct macnv_power_state_resp live = {};
			rc = power_get(sock, live);
			if (rc != 0) {
				emit_error("failed to read power limits: " +
				                   describe_wire_errno(rc),
				           rc, p.json_out);
				return 1;
			}
			if (!(live.caps_mask & MACNV_POWER_CAP_POWER_LIMIT)) {
				emit_error("this GPU does not report a power limit",
				           -MACNV_LX_EOPNOTSUPP, p.json_out);
				return 1;
			}
			if (live.power_limit_default_mw == 0u) {
				emit_error(read_only_limit_message(live) +
				                   "; presets need the default limit",
				           -MACNV_LX_EOPNOTSUPP, p.json_out);
				return 1;
			}
			p.req.power_limit_mw = compute_power_preset_mw(
				p.preset, live.power_limit_min_mw, live.power_limit_default_mw);
			p.req.set_mask |= MACNV_POWER_FIELD_POWER_LIMIT;
		}
		rc = power_set(sock, p.req, st);
		if (rc != 0) {
			struct macnv_power_state_resp live = {};
			const bool have = power_get(sock, live) == 0;
			emit_error(explain_power_set_error(p.req, rc, have ? &live : nullptr), rc,
			           p.json_out);
			return 1;
		}
	}

	const std::string text =
		p.json_out ? format_power_state_json(st) : format_power_state_human(st);
	std::fwrite(text.data(), 1u, text.size(), stdout);
	std::fflush(stdout);

	if (p.action != PowerCliParsed::Action::Show &&
	    (p.req.flags & MACNV_POWER_SET_FLAG_PERSIST) && st.persist_err != 0) {
		if (st.persist_err == -MACNV_LX_ENOENT && st.config_path[0] == '\0')
			std::fprintf(stderr,
			             "macnv power: applied live to GPU, but macnvd has persistence "
			             "disabled (no power config path); pass --no-persist to apply "
			             "live only\n");
		else
			std::fprintf(stderr,
			             "macnv power: applied live to GPU, but failed to persist "
			             "config: %s\n",
			             describe_wire_errno(st.persist_err).c_str());
		return 1;
	}
	return 0;
}

} /* namespace macnv::cli */
