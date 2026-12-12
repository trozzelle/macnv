/*
 * macnv CLI unit tests: tests/test_macnv_power_cli.cpp
 *
 * Offline verification of `macnv power`: preset math, argument parsing,
 * human/JSON state rendering, read-only hardware degradation, set-error
 * explanations, and end-to-end cmd_power runs against an in-process mock
 * macnvd that serves Wire v3 POWER_GET / POWER_SET / TELEMETRY from the real
 * daemon power manager (macnvd_power) over mock hardware on an AF_UNIX socket.
 */

#include "cli/json.h"
#include "cli/macnv_daemon_check.h"
#include "cli/macnv_paths.h"
#include "cli/macnv_power.h"
#include "macnv/wire.h"
#include "macnvd_power.h"

#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace macnv::cli;

namespace
{

bool contains(const std::string &hay, const char *needle)
{
	return hay.find(needle) != std::string::npos;
}

std::string slurp(const std::string &path)
{
	std::string out;
	int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
		return out;
	char buf[1024];
	ssize_t n;
	while ((n = ::read(fd, buf, sizeof(buf))) > 0)
		out.append(buf, static_cast<size_t>(n));
	::close(fd);
	return out;
}

bool file_exists(const std::string &path)
{
	struct stat st;
	return ::lstat(path.c_str(), &st) == 0;
}

/* AF_UNIX paths are limited to 104 bytes, so the scratch tree stays short. */
std::string make_temp_dir()
{
	char tmpl[] = "/tmp/macnv_pwrcli_XXXXXX";
	char *res = ::mkdtemp(tmpl);
	assert(res != nullptr);
	return std::string(res);
}

void rm_rf(const std::string &path)
{
	if (path.rfind("/tmp/macnv_pwrcli_", 0u) != 0u)
		return;
	std::string cmd = "rm -rf '" + path + "'";
	int rc = std::system(cmd.c_str());
	(void)rc;
}

/* ------------------------------------------------------------------------- */
/* Pure helpers                                                              */
/* ------------------------------------------------------------------------- */

void test_preset_math()
{
	assert(compute_power_preset_mw(PowerPreset::Quiet, 100000u, 350000u) == 245000u);
	assert(compute_power_preset_mw(PowerPreset::Balanced, 100000u, 350000u) == 280000u);
	assert(compute_power_preset_mw(PowerPreset::Full, 100000u, 350000u) == 350000u);

	/* 70% of 350 W is 245 W, below the 260 W floor. */
	assert(compute_power_preset_mw(PowerPreset::Quiet, 260000u, 350000u) == 260000u);
	assert(compute_power_preset_mw(PowerPreset::Balanced, 290000u, 350000u) == 290000u);

	/* Nearest 5 W: 70% of 275 W = 192.5 W -> 195 W; 80% of 273 W = 218.4 W -> 220 W. */
	assert(compute_power_preset_mw(PowerPreset::Quiet, 100000u, 275000u) == 195000u);
	assert(compute_power_preset_mw(PowerPreset::Balanced, 100000u, 273000u) == 220000u);

	/* A floor above the default is nonsensical; the default wins. */
	assert(compute_power_preset_mw(PowerPreset::Quiet, 400000u, 350000u) == 350000u);

	/* Unknown default (read-only hardware) and None yield 0. */
	assert(compute_power_preset_mw(PowerPreset::Quiet, 0u, 0u) == 0u);
	assert(compute_power_preset_mw(PowerPreset::Full, 0u, 0u) == 0u);
	assert(compute_power_preset_mw(PowerPreset::None, 100000u, 350000u) == 0u);

	/* No overflow near the 32-bit milliwatt ceiling. */
	assert(compute_power_preset_mw(PowerPreset::Balanced, 0u, UINT32_MAX) <= UINT32_MAX);
	std::printf("  [PASS] preset_math\n");
}

int parse(std::vector<std::string> args, PowerCliParsed &p)
{
	std::string err;
	return parse_power_cli_args(args, p, err);
}

void test_parse_power_cli_args()
{
	PowerCliParsed p;
	std::string err;

	/* show forms */
	assert(parse({}, p) == 0 && p.action == PowerCliParsed::Action::Show && !p.json_out);
	assert(parse({"show"}, p) == 0 && p.action == PowerCliParsed::Action::Show);
	assert(parse({"--json", "--socket", "/tmp/x.sock"}, p) == 0);
	assert(p.action == PowerCliParsed::Action::Show && p.json_out &&
	       p.socket_path == "/tmp/x.sock");
	assert(parse({"show", "--socket=/tmp/y.sock"}, p) == 0 && p.socket_path == "/tmp/y.sock");

	/* help forms */
	assert(parse({"-h"}, p) == 0 && p.action == PowerCliParsed::Action::Help);
	assert(parse({"help"}, p) == 0 && p.action == PowerCliParsed::Action::Help);
	assert(parse({"set", "--help"}, p) == 0 && p.action == PowerCliParsed::Action::Help);
	assert(parse({"reset", "-h"}, p) == 0 && p.action == PowerCliParsed::Action::Help);

	/* set <watts> persists by default */
	assert(parse({"set", "300"}, p) == 0 && p.action == PowerCliParsed::Action::Set);
	assert(p.req.set_mask == MACNV_POWER_FIELD_POWER_LIMIT && p.req.power_limit_mw == 300000u);
	assert(p.req.flags == MACNV_POWER_SET_FLAG_PERSIST && p.preset == PowerPreset::None);
	assert(p.req.reset_mask == 0u);

	/* --watts / --mw, both spellings */
	assert(parse({"set", "--watts", "225"}, p) == 0 && p.req.power_limit_mw == 225000u);
	assert(parse({"set", "--watts=226"}, p) == 0 && p.req.power_limit_mw == 226000u);
	assert(parse({"set", "--mw", "287500"}, p) == 0 && p.req.power_limit_mw == 287500u);
	assert(parse({"set", "--mw=4294967295"}, p) == 0 && p.req.power_limit_mw == UINT32_MAX);
	assert(parse({"set", "4294967"}, p) == 0 && p.req.power_limit_mw == 4294967000u);

	/* presets resolve against the live GPU later */
	assert(parse({"set", "quiet", "--no-persist"}, p) == 0);
	assert(p.preset == PowerPreset::Quiet && p.req.set_mask == 0u);
	assert((p.req.flags & MACNV_POWER_SET_FLAG_PERSIST) == 0u);
	assert(parse({"set", "balanced"}, p) == 0 && p.preset == PowerPreset::Balanced);
	assert(parse({"set", "full"}, p) == 0 && p.preset == PowerPreset::Full);
	assert((p.req.flags & MACNV_POWER_SET_FLAG_PERSIST) != 0u);

	/* power + fan */
	assert(parse({"set", "280", "--fan-pwm", "60"}, p) == 0);
	assert(p.req.set_mask == (MACNV_POWER_FIELD_POWER_LIMIT | MACNV_POWER_FIELD_FAN_PWM));
	assert(p.req.power_limit_mw == 280000u && p.req.fan_pwm_pct == 60u);
	assert(parse({"set", "--fan-pwm=0"}, p) == 0 &&
	       p.req.set_mask == MACNV_POWER_FIELD_FAN_PWM);

	assert(parse({"set", "380", "--allow-over-default"}, p) == 0);
	assert(p.req.flags ==
	       (MACNV_POWER_SET_FLAG_PERSIST | MACNV_POWER_SET_FLAG_ALLOW_OVER_DEFAULT));

	/* reset targets */
	assert(parse({"reset"}, p) == 0 && p.action == PowerCliParsed::Action::Reset);
	assert(p.req.reset_mask == MACNV_POWER_FIELD_ALL && p.req.set_mask == 0u);
	assert(p.req.flags == MACNV_POWER_SET_FLAG_PERSIST);
	assert(parse({"reset", "all", "--no-persist"}, p) == 0 && p.req.flags == 0u);
	assert(parse({"reset", "watts"}, p) == 0 &&
	       p.req.reset_mask == MACNV_POWER_FIELD_POWER_LIMIT);
	assert(parse({"reset", "fan"}, p) == 0 && p.req.reset_mask == MACNV_POWER_FIELD_FAN_PWM);
	assert(parse({"reset", "fan-pwm"}, p) == 0 &&
	       p.req.reset_mask == MACNV_POWER_FIELD_FAN_PWM);

	/* --no-save is an alias for --no-persist on set and reset */
	assert(parse({"set", "300", "--no-save"}, p) == 0 &&
	       p.action == PowerCliParsed::Action::Set);
	assert(p.req.power_limit_mw == 300000u && p.req.flags == 0u);
	assert(parse({"set", "380", "--allow-over-default", "--no-save"}, p) == 0);
	assert(p.req.flags == MACNV_POWER_SET_FLAG_ALLOW_OVER_DEFAULT);
	assert(parse({"set", "--no-save", "--fan-pwm", "55"}, p) == 0);
	assert(p.req.set_mask == MACNV_POWER_FIELD_FAN_PWM && p.req.flags == 0u);
	assert(parse({"reset", "--no-save"}, p) == 0 && p.action == PowerCliParsed::Action::Reset);
	assert(p.req.reset_mask == MACNV_POWER_FIELD_ALL && p.req.flags == 0u);
	assert(parse({"reset", "fan", "--no-save"}, p) == 0);
	assert(p.req.reset_mask == MACNV_POWER_FIELD_FAN_PWM && p.req.flags == 0u);
	assert(parse({"set", "300", "--no-save", "--no-persist"}, p) == 0 && p.req.flags == 0u);

	/* errors */
	assert(parse_power_cli_args({"bogus"}, p, err) == -EINVAL && contains(err, "bogus"));
	assert(parse_power_cli_args({"set"}, p, err) == -EINVAL && contains(err, "set needs"));
	assert(parse_power_cli_args({"set", "300", "--watts", "200"}, p, err) == -EINVAL &&
	       contains(err, "mutually exclusive"));
	assert(parse({"set", "--mw", "1", "--watts", "2"}, p) == -EINVAL);
	assert(parse({"set", "quiet", "300"}, p) == -EINVAL);
	assert(parse({"set", "4294968"}, p) == -EINVAL);
	assert(parse({"set", "--mw", "4294967296"}, p) == -EINVAL);
	assert(parse({"set", "30.5"}, p) == -EINVAL);
	assert(parse({"set", "-5"}, p) == -EINVAL);
	assert(parse({"set", "+5"}, p) == -EINVAL);
	assert(parse({"set", "--watts"}, p) == -EINVAL);
	assert(parse_power_cli_args({"set", "--fan-pwm", "101"}, p, err) == -EINVAL &&
	       contains(err, "0..100"));
	assert(parse({"set", "--fan-pwm", "10", "--fan-pwm", "20"}, p) == -EINVAL);
	assert(parse({"reset", "watts", "fan"}, p) == -EINVAL);
	assert(parse_power_cli_args({"reset", "fan-curve"}, p, err) == -EINVAL &&
	       contains(err, "fan-curve"));
	assert(parse({"show", "300"}, p) == -EINVAL);
	assert(parse({"--no-persist"}, p) == -EINVAL);
	assert(parse({"--no-save"}, p) == -EINVAL);
	assert(parse({"show", "--no-save"}, p) == -EINVAL);
	assert(parse_power_cli_args({"set", "300", "--no-save=1"}, p, err) == -EINVAL &&
	       contains(err, "--no-save does not take a value"));
	assert(parse_power_cli_args({"reset", "--no-persist=yes"}, p, err) == -EINVAL &&
	       contains(err, "--no-persist does not take a value"));
	assert(parse({"reset", "--allow-over-default"}, p) == -EINVAL);
	assert(parse({"reset", "--fan-pwm", "5"}, p) == -EINVAL);
	assert(parse({"--json=1"}, p) == -EINVAL);
	assert(parse({"--socket="}, p) == -EINVAL);
	assert(parse({"-x"}, p) == -EINVAL);
	std::printf("  [PASS] parse_power_cli_args\n");
}

struct macnv_power_state_resp writable_state()
{
	struct macnv_power_state_resp st = {};
	st.caps_mask = MACNV_POWER_CAP_POWER_LIMIT | MACNV_POWER_CAP_POWER_NOW |
	               MACNV_POWER_CAP_FAN_RPM | MACNV_POWER_CAP_FAN_PWM;
	st.source_mask = MACNV_POWER_SRC_SAVED_CONFIG | MACNV_POWER_SRC_LIVE_RPC;
	st.persisted_mask = MACNV_POWER_FIELD_POWER_LIMIT;
	st.power_now_mw = 231500u;
	st.power_limit_current_mw = 300000u;
	st.power_limit_default_mw = 350000u;
	st.power_limit_min_mw = 100000u;
	st.power_limit_max_mw = 400000u;
	st.fan_rpm = 1500u;
	st.fan_pwm_pct = 45u;
	std::snprintf(st.config_path, sizeof(st.config_path), "/cfg/power.json");
	return st;
}

/* RTX 3090 on GSP-RM firmware: the enforced limit is readable, bounds and control are not. */
struct macnv_power_state_resp read_only_state()
{
	struct macnv_power_state_resp st = {};
	st.caps_mask = MACNV_POWER_CAP_POWER_LIMIT | MACNV_POWER_CAP_POWER_NOW;
	st.source_mask = MACNV_POWER_SRC_BOOT_DEFAULT;
	st.power_now_mw = 30250u;
	st.power_limit_current_mw = 350000u;
	return st;
}

void test_format_human_and_json()
{
	JsonValue j;

	const auto w = writable_state();
	std::string h = format_power_state_human(w);
	assert(contains(h, "draw              231.5 W"));
	assert(contains(h, "300 W  (default 350 W, range 100 W..400 W)"));
	assert(contains(h, "1500 RPM (45% PWM)"));
	assert(contains(h, "saved-config, live") && contains(h, "/cfg/power.json"));
	assert(contains(h, "saved             watts"));
	assert(!contains(h, "last save"));

	assert(json_parse(format_power_state_json(w), j, nullptr) == 0);
	assert(j.find("ok")->as_bool());
	assert(j.find("power_now_mw")->as_int() == 231500);
	const JsonValue *pl = j.find("power_limit");
	assert(pl->find("current_mw")->as_int() == 300000 &&
	       pl->find("default_mw")->as_int() == 350000);
	assert(pl->find("min_mw")->as_int() == 100000 && pl->find("max_mw")->as_int() == 400000);
	assert(pl->find("bounds_known")->as_bool());
	assert(j.find("fan")->find("rpm")->as_int() == 1500 &&
	       j.find("fan")->find("pwm_pct")->as_int() == 45);
	assert(j.find("sources")->as_array().size() == 2u);
	assert(j.find("persisted_fields")->as_array()[0].as_string() == "watts");
	assert(j.find("config_path")->as_string() == "/cfg/power.json");
	assert(j.find("persist_err")->as_int() == 0);

	/* Read-only hardware: min = default = max = 0 means unknown bounds. */
	const auto ro = read_only_state();
	assert(!power_limit_bounds_known(ro) && power_limit_bounds_known(w));
	h = format_power_state_human(ro);
	assert(contains(h, "350 W  (read-only; default and range not reported by this GPU)"));
	assert(contains(h, "not reported by this GPU") && contains(h, "boot-default"));
	assert(contains(h, "persistence disabled"));
	assert(json_parse(format_power_state_json(ro), j, nullptr) == 0);
	pl = j.find("power_limit");
	assert(pl->find("current_mw")->as_int() == 350000 && !pl->find("bounds_known")->as_bool());
	assert(pl->find("default_mw")->is_null() && pl->find("min_mw")->is_null() &&
	       pl->find("max_mw")->is_null());
	assert(j.find("fan")->is_null() && j.find("config_path")->is_null());

	/* No sensors at all. */
	struct macnv_power_state_resp none = {};
	h = format_power_state_human(none);
	assert(contains(h, "unsupported by this GPU") && !contains(h, "draw"));
	assert(json_parse(format_power_state_json(none), j, nullptr) == 0);
	assert(j.find("power_limit")->is_null() && j.find("power_now_mw")->is_null());

	/* A failed save surfaces in both renderings. */
	auto failed = writable_state();
	failed.persist_err = -MACNV_LX_EACCES;
	assert(contains(format_power_state_human(failed), "last save         failed ("));
	assert(json_parse(format_power_state_json(failed), j, nullptr) == 0);
	assert(!j.find("ok")->as_bool() && j.find("persist_err")->as_int() == -MACNV_LX_EACCES);
	std::printf("  [PASS] format_human_and_json\n");
}

void test_explain_power_set_error()
{
	PowerCliParsed p;
	std::string err;
	const auto w = writable_state();
	const auto ro = read_only_state();

	assert(parse_power_cli_args({"set", "380"}, p, err) == 0);
	std::string m = explain_power_set_error(p.req, -MACNV_LX_EPERM, &w);
	assert(contains(m, "380 W") && contains(m, "default of 350 W") &&
	       contains(m, "--allow-over-default"));
	m = explain_power_set_error(p.req, -MACNV_LX_EPERM, nullptr);
	assert(contains(m, "380 W") && !contains(m, "default of"));

	assert(parse_power_cli_args({"set", "--mw", "450000"}, p, err) == 0);
	m = explain_power_set_error(p.req, -MACNV_LX_ERANGE, &w);
	assert(contains(m, "450 W is outside") && contains(m, "100 W..400 W"));
	m = explain_power_set_error(p.req, -MACNV_LX_ERANGE, &ro);
	assert(contains(m, "read-only") && contains(m, "350 W"));

	assert(parse_power_cli_args({"set", "300"}, p, err) == 0);
	m = explain_power_set_error(p.req, -MACNV_LX_EOPNOTSUPP, &ro);
	assert(contains(m, "read-only") && contains(m, "macnv power"));
	m = explain_power_set_error(p.req, -MACNV_LX_EOPNOTSUPP, &w);
	assert(contains(m, "--no-power-control"));
	struct macnv_power_state_resp none = {};
	m = explain_power_set_error(p.req, -MACNV_LX_EOPNOTSUPP, &none);
	assert(contains(m, "does not report a power limit"));

	assert(parse_power_cli_args({"set", "--fan-pwm", "60"}, p, err) == 0);
	m = explain_power_set_error(p.req, -MACNV_LX_EOPNOTSUPP, &ro);
	assert(contains(m, "does not expose fan PWM") && !contains(m, "power limit"));

	assert(parse_power_cli_args({"reset"}, p, err) == 0);
	m = explain_power_set_error(p.req, -MACNV_LX_EOPNOTSUPP, &ro);
	assert(contains(m, "read-only") && contains(m, "fan PWM"));

	m = explain_power_set_error(p.req, -MACNV_LX_EINVAL, nullptr);
	assert(contains(m, "invalid"));
	m = explain_power_set_error(p.req, -MACNV_LX_ENODEV, nullptr);
	assert(contains(m, "no NVIDIA GPU"));
	m = explain_power_set_error(p.req, -MACNV_LX_EIO, nullptr);
	assert(m == std::strerror(EIO));
	std::printf("  [PASS] explain_power_set_error\n");
}

void test_daemon_check_helpers()
{
	assert(wire_errno_to_host(0) == 0);
	assert(wire_errno_to_host(-MACNV_LX_EOPNOTSUPP) == EOPNOTSUPP);
	assert(wire_errno_to_host(MACNV_LX_ECONNREFUSED) == ECONNREFUSED);
	assert(wire_errno_to_host(-MACNV_LX_ETIMEDOUT) == ETIMEDOUT);
	assert(wire_errno_to_host(-9999) == EIO);
	assert(describe_wire_errno(-MACNV_LX_ETIMEDOUT) == "timed out waiting for macnvd");
	assert(describe_wire_errno(-MACNV_LX_ENOENT) == std::strerror(ENOENT));
	const std::string u = format_daemon_unavailable_error("/tmp/none.sock", -MACNV_LX_ENOENT);
	assert(contains(u, "/tmp/none.sock") && contains(u, "macnv service install") &&
	       contains(u, "macnv doctor"));

	/* ioreg: the last pci10de token on a display-class "compatible" line is the device id. */
	std::string dev;
	const std::string ioreg =
		"  \"compatible\" = <\"pci10de,1aef\",\"pciclass,040300\">\n"
		"  \"compatible\" = <\"pci10de,147d\",\"pci10de,2486\",\"pciclass,030000\">\n"
		"  \"compatible\" = <\"pci10de,1467\",\"pci10de,2204\",\"pciclass,030200\">\n";
	assert(find_nvidia_pci_device(ioreg, dev) && dev == "2204");
	assert(find_nvidia_pci_device(ioreg.substr(0u, ioreg.rfind("  \"compatible")), dev) &&
	       dev == "2486");
	assert(!find_nvidia_pci_device("  \"compatible\" = <\"pci1002,7551\">\n", dev));
	assert(!find_nvidia_pci_device(
		"  \"compatible\" = <\"pci10de,1aef\",\"pciclass,040300\">\n", dev));

	/* Log hints: banners skipped, ANSI colour and control bytes stripped. */
	assert(extract_last_daemon_log_hint("macnvd: serving x\n\x1b[31mmacnvd: boom\x1b[0m\t!\n"
	                                    "=== macnvd start\nmacnvd 0.1.0\n\n") ==
	       "macnvd: boom !");
	assert(extract_last_daemon_log_hint("macnvd 0.1.0\n").empty());
	assert(extract_last_daemon_log_hint(std::string(500u, 'x')).size() == 200u);

	std::string s = format_daemon_offline_summary("/tmp/s.sock", -MACNV_LX_ECONNREFUSED,
	                                              "not installed", "", false);
	assert(contains(s, "/tmp/s.sock") && contains(s, std::strerror(ECONNREFUSED)));
	assert(contains(s, "com.macnv.macnvd not installed") && contains(s, "eGPU"));
	assert(contains(s, "macnv service status") && contains(s, "macnv logs") &&
	       contains(s, "macnv doctor"));
	s = format_daemon_offline_summary("/tmp/s.sock", -MACNV_LX_ENOENT, "spawn scheduled",
	                                  "macnvd: GPU initialization failed (status -19)", true);
	assert(contains(s, "launchd ThrottleInterval") && contains(s, "last log: macnvd: GPU"));
	s = format_daemon_offline_summary("/tmp/s.sock", -MACNV_LX_ENOENT, "installed (stopped)",
	                                  "", true);
	assert(contains(s, "macnv service start") && !contains(s, "last log"));
	std::printf("  [PASS] daemon_check_helpers\n");
}

/* ------------------------------------------------------------------------- */
/* Mock macnvd                                                               */
/* ------------------------------------------------------------------------- */

struct MockHw {
	bool bounds_known = true;
	uint32_t cur = 350000u, def = 350000u, min = 100000u, max = 400000u;
	uint32_t power_now = 231500u;
	uint32_t rpm = 1500u, pwm = 40u;
	bool fan_auto = true;
};

int m_get_power_now(void *ctx, uint32_t *mw_out)
{
	*mw_out = static_cast<MockHw *>(ctx)->power_now;
	return 0;
}

int m_get_power_limits(void *ctx, struct macnv_power_limits_hw *out)
{
	auto *h = static_cast<MockHw *>(ctx);
	out->readable = true;
	out->writable = h->bounds_known;
	out->current_mw = h->cur;
	out->default_mw = h->bounds_known ? h->def : 0u;
	out->min_mw = h->bounds_known ? h->min : 0u;
	out->max_mw = h->bounds_known ? h->max : 0u;
	return 0;
}

int m_set_power_limit(void *ctx, uint32_t mw)
{
	auto *h = static_cast<MockHw *>(ctx);
	if (mw < h->min || mw > h->max)
		return -MACNV_LX_EINVAL;
	h->cur = mw;
	return 0;
}

int m_get_fan(void *ctx, bool *rpm_ok, uint32_t *rpm, bool *pwm_ok, uint32_t *pwm_pct)
{
	auto *h = static_cast<MockHw *>(ctx);
	*rpm_ok = true;
	*rpm = h->rpm;
	*pwm_ok = true;
	*pwm_pct = h->pwm;
	return 0;
}

int m_set_fan_pwm(void *ctx, uint32_t pwm_pct)
{
	auto *h = static_cast<MockHw *>(ctx);
	h->fan_auto = pwm_pct == MACNVD_POWER_FAN_PWM_AUTO;
	h->pwm = h->fan_auto ? 40u : pwm_pct;
	return 0;
}

/* Fully controllable board. */
const struct macnv_power_hw_ops k_ops_full = {
	m_get_power_now, m_get_power_limits, m_set_power_limit, m_get_fan, m_set_fan_pwm,
};

/* Read-only board: telemetry readable, no setters. */
const struct macnv_power_hw_ops k_ops_read_only = {
	m_get_power_now, m_get_power_limits, nullptr, m_get_fan, nullptr,
};

void reply(int fd, const struct macnv_msg_hdr &req, int32_t status, const void *payload,
           uint32_t len)
{
	struct macnv_msg_hdr rep = {};
	rep.magic = MACNV_WIRE_MAGIC;
	rep.version = MACNV_WIRE_VERSION;
	rep.op = req.op;
	rep.req_id = req.req_id;
	rep.payload_len = len;
	rep.status = status;
	(void)macnv_wire_send(fd, &rep, payload, nullptr, 0u);
}

void serve_connection(int fd, struct macnvd_power *mgr)
{
	for (;;) {
		struct macnv_msg_hdr hdr = {};
		uint8_t *payload = nullptr;
		if (macnv_wire_recv(fd, &hdr, &payload, nullptr, nullptr, 0u) != 0)
			return;
		struct macnv_power_state_resp st = {};
		switch (hdr.op) {
		case MACNV_OP_POWER_GET: {
			const int32_t r = macnvd_power_get_state(mgr, &st);
			reply(fd, hdr, r, r == 0 ? &st : nullptr, r == 0 ? sizeof(st) : 0u);
			break;
		}
		case MACNV_OP_POWER_SET: {
			struct macnv_power_set_req rq = {};
			if (hdr.payload_len != sizeof(rq)) {
				reply(fd, hdr, -MACNV_LX_EINVAL, nullptr, 0u);
				break;
			}
			std::memcpy(&rq, payload, sizeof(rq));
			const int32_t r = macnvd_power_apply_set(mgr, &rq, &st);
			reply(fd, hdr, r, r == 0 ? &st : nullptr, r == 0 ? sizeof(st) : 0u);
			break;
		}
		case MACNV_OP_TELEMETRY: {
			struct macnv_telemetry_resp t = {};
			t.pci_vendor_id = 0x10deu;
			t.pci_device_id = 0x2204u;
			std::snprintf(t.gpu_name, sizeof(t.gpu_name), "NVIDIA GeForce RTX 3090");
			reply(fd, hdr, 0, &t, sizeof(t));
			break;
		}
		default:
			reply(fd, hdr, -MACNV_LX_ENOTTY, nullptr, 0u);
			break;
		}
		std::free(payload);
	}
}

/* Serves connections one at a time: the CLI's wire helpers connect, call, and close. */
struct MockDaemon {
	std::string sock;
	MockHw hw;
	struct macnvd_power *mgr = nullptr;
	int lfd = -1;
	std::atomic<bool> stop{false};
	std::thread th;

	void start(const std::string &dir, const std::string &cfg_path,
	           const struct macnv_power_hw_ops *ops, bool control_enabled = true)
	{
		sock = dir + "/d.sock";
		mgr = macnvd_power_create(ops, &hw, cfg_path.c_str(), true, control_enabled);
		assert(mgr != nullptr);

		lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
		assert(lfd >= 0);
		struct sockaddr_un addr;
		std::memset(&addr, 0, sizeof(addr));
		addr.sun_family = AF_UNIX;
		assert(sock.size() < sizeof(addr.sun_path));
		std::memcpy(addr.sun_path, sock.c_str(), sock.size() + 1u);
		assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
		assert(::listen(lfd, 8) == 0);

		th = std::thread([this] {
			while (!stop.load()) {
				struct pollfd pfd = {lfd, POLLIN, 0};
				if (::poll(&pfd, 1, 20) <= 0)
					continue;
				int fd = ::accept(lfd, nullptr, nullptr);
				if (fd < 0)
					continue;
				serve_connection(fd, mgr);
				::close(fd);
			}
		});
	}

	void shutdown()
	{
		stop.store(true);
		if (th.joinable())
			th.join();
		if (lfd >= 0)
			::close(lfd);
		lfd = -1;
		::unlink(sock.c_str());
		macnvd_power_destroy(mgr);
		mgr = nullptr;
	}
};

struct Run {
	int rc = -1;
	std::string out;
	std::string err;
};

Run run_power(const std::string &sock, std::vector<std::string> args)
{
	args.push_back("--socket");
	args.push_back(sock);

	char otmpl[] = "/tmp/macnv_pwrcli_out_XXXXXX";
	char etmpl[] = "/tmp/macnv_pwrcli_err_XXXXXX";
	int ofd = ::mkstemp(otmpl);
	int efd = ::mkstemp(etmpl);
	assert(ofd >= 0 && efd >= 0);

	std::fflush(stdout);
	std::fflush(stderr);
	int so = ::dup(1), se = ::dup(2);
	::dup2(ofd, 1);
	::dup2(efd, 2);

	Run r;
	r.rc = cmd_power(InstallPaths{}, args);

	std::fflush(stdout);
	std::fflush(stderr);
	::dup2(so, 1);
	::dup2(se, 2);
	::close(so);
	::close(se);
	::close(ofd);
	::close(efd);
	r.out = slurp(otmpl);
	r.err = slurp(etmpl);
	::unlink(otmpl);
	::unlink(etmpl);
	return r;
}

void test_cmd_power_writable_board()
{
	const std::string dir = make_temp_dir();
	const std::string cfg = dir + "/power.json";
	MockDaemon d;
	d.start(dir, cfg, &k_ops_full);

	/* show */
	Run r = run_power(d.sock, {});
	assert(r.rc == 0);
	assert(contains(r.out, "350 W  (default 350 W, range 100 W..400 W)"));
	assert(contains(r.out, "231.5 W") && contains(r.out, "1500 RPM (40% PWM)"));
	assert(contains(r.out, "boot-default") && contains(r.out, cfg.c_str()));
	assert(!file_exists(cfg));

	r = run_power(d.sock, {"show", "--json"});
	assert(r.rc == 0);
	JsonValue j;
	assert(json_parse(r.out, j, nullptr) == 0);
	assert(j.find("power_limit")->find("current_mw")->as_int() == 350000);
	assert(j.find("power_limit")->find("bounds_known")->as_bool());
	assert(j.find("fan")->find("pwm_pct")->as_int() == 40);

	/* set 300: applied and persisted */
	r = run_power(d.sock, {"set", "300"});
	assert(r.rc == 0 && d.hw.cur == 300000u);
	assert(contains(r.out, "300 W  (default") && contains(r.out, "live"));
	assert(contains(slurp(cfg), "\"power_limit_mw\": 300000"));

	/* preset, live only: 70% of 350 W = 245 W; file untouched */
	r = run_power(d.sock, {"set", "quiet", "--no-persist"});
	assert(r.rc == 0 && d.hw.cur == 245000u);
	assert(contains(slurp(cfg), "\"power_limit_mw\": 300000"));

	/* --no-save applies live without touching power.json, for set and reset alike */
	r = run_power(d.sock, {"set", "260", "--no-save"});
	assert(r.rc == 0 && d.hw.cur == 260000u);
	assert(contains(slurp(cfg), "\"power_limit_mw\": 300000"));
	r = run_power(d.sock, {"reset", "watts", "--no-save"});
	assert(r.rc == 0 && d.hw.cur == 350000u);
	assert(contains(slurp(cfg), "\"power_limit_mw\": 300000"));

	/* milliwatt precision */
	r = run_power(d.sock, {"set", "--mw", "287500", "--no-persist"});
	assert(r.rc == 0 && d.hw.cur == 287500u && contains(r.out, "287.5 W"));

	/* above the board default requires --allow-over-default */
	r = run_power(d.sock, {"set", "380"});
	assert(r.rc == 1 && d.hw.cur == 287500u);
	assert(contains(r.err, "--allow-over-default") && contains(r.err, "350 W"));
	r = run_power(d.sock, {"set", "380", "--allow-over-default"});
	assert(r.rc == 0 && d.hw.cur == 380000u);
	{
		const std::string f = slurp(cfg);
		assert(contains(f, "\"power_limit_mw\": 380000") &&
		       contains(f, "\"allow_over_default\": true"));
	}

	/* out of range */
	r = run_power(d.sock, {"set", "500"});
	assert(r.rc == 1 && d.hw.cur == 380000u);
	assert(contains(r.err, "macnv power:") && contains(r.err, "100 W..400 W"));

	/* fan PWM, then back to automatic */
	r = run_power(d.sock, {"set", "--fan-pwm", "60"});
	assert(r.rc == 0 && d.hw.pwm == 60u && !d.hw.fan_auto);
	assert(contains(r.out, "(60% PWM)") && contains(slurp(cfg), "\"fan_pwm_pct\": 60"));
	r = run_power(d.sock, {"reset", "fan"});
	assert(r.rc == 0 && d.hw.fan_auto && d.hw.cur == 380000u);
	assert(!contains(slurp(cfg), "fan_pwm_pct") && contains(slurp(cfg), "380000"));

	/* --json set */
	r = run_power(d.sock, {"set", "250", "--json"});
	assert(r.rc == 0);
	assert(json_parse(r.out, j, nullptr) == 0);
	assert(j.find("ok")->as_bool() &&
	       j.find("power_limit")->find("current_mw")->as_int() == 250000);
	assert(j.find("persist_err")->as_int() == 0);
	assert(j.find("persisted_fields")->as_array()[0].as_string() == "watts");

	/* error surfaced as JSON too */
	r = run_power(d.sock, {"set", "500", "--json"});
	assert(r.rc == 1);
	assert(json_parse(r.out, j, nullptr) == 0);
	assert(!j.find("ok")->as_bool() && contains(j.find("error")->as_string(), "outside"));
	assert(j.find("errno")->as_int() == -MACNV_LX_ERANGE);

	/* reset everything: defaults restored, saved file removed */
	r = run_power(d.sock, {"reset"});
	assert(r.rc == 0 && d.hw.cur == 350000u && d.hw.fan_auto);
	assert(!file_exists(cfg));
	assert(contains(r.out, "saved             none"));

	/* help needs no daemon */
	r = run_power("/nonexistent/sock", {"set", "--help"});
	assert(r.rc == 0 && contains(r.out, "Usage: macnv power"));
	assert(contains(r.out, "--no-persist") && contains(r.out, "--no-save") &&
	       contains(r.out, "--allow-over-default"));

	/* usage errors exit 2 without touching the daemon */
	r = run_power(d.sock, {"set"});
	assert(r.rc == 2 && contains(r.err, "macnv power:") && contains(r.err, "--help"));

	d.shutdown();

	/* daemon unavailable */
	r = run_power(dir + "/gone.sock", {});
	assert(r.rc == 1 && contains(r.err, "macnvd is not running"));
	assert(contains(r.err, "macnv service status") && contains(r.err, "macnv doctor"));
	r = run_power(dir + "/gone.sock", {"set", "230", "--json"});
	assert(r.rc == 1 && contains(r.err, "macnvd is not running"));
	assert(json_parse(r.out, j, nullptr) == 0 && !j.find("ok")->as_bool());

	rm_rf(dir);
	std::printf("  [PASS] cmd_power_writable_board\n");
}

void test_cmd_power_read_only_board()
{
	const std::string dir = make_temp_dir();
	const std::string cfg = dir + "/power.json";
	MockDaemon d;
	d.hw.bounds_known = false;
	d.start(dir, cfg, &k_ops_read_only);

	Run r = run_power(d.sock, {});
	assert(r.rc == 0);
	assert(contains(r.out, "350 W  (read-only; default and range not reported by this GPU)"));

	r = run_power(d.sock, {"--json"});
	assert(r.rc == 0);
	JsonValue j;
	assert(json_parse(r.out, j, nullptr) == 0);
	assert(!j.find("power_limit")->find("bounds_known")->as_bool());
	assert(j.find("power_limit")->find("max_mw")->is_null());

	/* explicit limit: macnvd answers -EOPNOTSUPP, the CLI explains it */
	r = run_power(d.sock, {"set", "300"});
	assert(r.rc == 1 && d.hw.cur == 350000u);
	assert(contains(r.err, "read-only") && contains(r.err, "350 W"));

	/* presets cannot be computed without a default */
	r = run_power(d.sock, {"set", "balanced", "--json"});
	assert(r.rc == 1 && contains(r.err, "presets need the default limit"));
	assert(json_parse(r.out, j, nullptr) == 0);
	assert(j.find("errno")->as_int() == -MACNV_LX_EOPNOTSUPP);

	r = run_power(d.sock, {"set", "--fan-pwm", "50"});
	assert(r.rc == 1 && contains(r.err, "fan PWM is not writable"));

	/* nothing controllable: even a bulk reset is refused, with both reasons */
	r = run_power(d.sock, {"reset"});
	assert(r.rc == 1 && contains(r.err, "read-only") && contains(r.err, "fan PWM"));
	assert(!file_exists(cfg));

	d.shutdown();
	rm_rf(dir);
	std::printf("  [PASS] cmd_power_read_only_board\n");
}

void test_cmd_power_control_disabled_and_persistence()
{
	const std::string dir = make_temp_dir();

	/* --no-power-control daemon: telemetry only */
	{
		MockDaemon d;
		d.start(dir, dir + "/power.json", &k_ops_full, /*control_enabled=*/false);
		Run r = run_power(d.sock, {"set", "300"});
		assert(r.rc == 1 && d.hw.cur == 350000u);
		assert(contains(r.err, "--no-power-control"));
		d.shutdown();
	}

	/* persistence disabled in macnvd (no config path) */
	{
		MockDaemon d;
		d.start(dir, "", &k_ops_full);
		Run r = run_power(d.sock, {"set", "300"});
		assert(r.rc == 1 && d.hw.cur == 300000u && contains(r.out, "300 W"));
		assert(contains(r.err, "persistence disabled") && contains(r.err, "--no-persist"));
		r = run_power(d.sock, {"set", "290", "--no-persist"});
		assert(r.rc == 0 && d.hw.cur == 290000u);
		d.shutdown();
	}

	/* a regular file where the config's parent directory should be makes every save fail */
	{
		const int fd = ::open((dir + "/blocker").c_str(), O_WRONLY | O_CREAT, 0600);
		assert(fd >= 0);
		::close(fd);
		MockDaemon d;
		d.start(dir, dir + "/blocker/power.json", &k_ops_full);
		Run r = run_power(d.sock, {"set", "300"});
		assert(r.rc == 1 && d.hw.cur == 300000u);
		assert(contains(r.err, "applied live to GPU, but failed to persist config"));

		r = run_power(d.sock, {"set", "300", "--json"});
		assert(r.rc == 1);
		JsonValue j;
		assert(json_parse(r.out, j, nullptr) == 0);
		assert(!j.find("ok")->as_bool() && j.find("persist_err")->as_int() != 0);

		/* --no-persist never attempts the write */
		r = run_power(d.sock, {"set", "225", "--no-persist"});
		assert(r.rc == 0 && d.hw.cur == 225000u);
		d.shutdown();
	}

	rm_rf(dir);
	std::printf("  [PASS] cmd_power_control_disabled_and_persistence\n");
}

void test_probe_macnvd()
{
	const std::string dir = make_temp_dir();
	MockDaemon d;
	d.start(dir, "", &k_ops_full);

	struct macnv_telemetry_resp t = {};
	assert(probe_macnvd(d.sock, &t) == 0);
	assert(t.pci_vendor_id == 0x10deu &&
	       std::strcmp(t.gpu_name, "NVIDIA GeForce RTX 3090") == 0);
	assert(probe_macnvd(d.sock) == 0);
	d.shutdown();

	assert(probe_macnvd(dir + "/d.sock") == -MACNV_LX_ENOENT);

	/* A listener that never answers trips the timeout instead of hanging. */
	const std::string mute = dir + "/mute.sock";
	const int lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
	struct sockaddr_un addr;
	std::memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	std::memcpy(addr.sun_path, mute.c_str(), mute.size() + 1u);
	assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	assert(::listen(lfd, 1) == 0);
	assert(probe_macnvd(mute, nullptr, 100) == -MACNV_LX_ETIMEDOUT);
	::close(lfd);

	rm_rf(dir);
	std::printf("  [PASS] probe_macnvd\n");
}

} /* namespace */

int main()
{
	std::printf("Running macnv power CLI tests...\n");
	test_preset_math();
	test_parse_power_cli_args();
	test_format_human_and_json();
	test_explain_power_set_error();
	test_daemon_check_helpers();
	test_probe_macnvd();
	test_cmd_power_writable_board();
	test_cmd_power_read_only_board();
	test_cmd_power_control_disabled_and_persistence();
	std::printf("All macnv power CLI tests passed.\n");
	return 0;
}
