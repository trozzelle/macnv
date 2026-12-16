/*
 * macnv CLI: src/cli/macnv_service.cpp
 */

#include "cli/macnv_service.h"
#include "cli/macnv_daemon_check.h"
#include "macnvd_gaming.h"

#include "cli/json.h"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <initializer_list>
#include <poll.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>

namespace macnv::cli
{
namespace
{

constexpr const char *kSystemLaunchPath =
	"/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";

/*
 * Model-server launcher: wait up to 60 s for macnvd to answer `macnv status`, then exec the
 * remaining arguments. Keeps launchd from crash-looping the server while macnvd boots the GPU.
 */
constexpr const char *kWaitAndExecScript =
	"macnv=\"$1\"; sock=\"$2\"; label=\"$3\"; shift 3; "
	"i=0; "
	"while [ \"$i\" -lt 120 ]; do "
	"\"$macnv\" status --socket \"$sock\" >/dev/null 2>&1 && break; "
	"i=$((i + 1)); sleep 0.5; "
	"done; "
	"\"$macnv\" status --socket \"$sock\" >/dev/null 2>&1 || "
	"{ echo \"$label: timed out waiting for macnvd on $sock\" >&2; exit 1; }; "
	"exec \"$@\"";

/* Bring-up order; teardown runs in reverse. */
constexpr const char *kServicesUp[] = {kMacnvdServiceLabel, kLlamaServerServiceLabel};
constexpr const char *kServicesDown[] = {kLlamaServerServiceLabel, kMacnvdServiceLabel};

struct PlistSpec {
	std::string label;
	std::vector<std::string> program_args;
	std::vector<std::pair<std::string, std::string>> env_vars;
	std::string working_dir;
	std::string process_type = "Interactive";
	uint32_t exit_timeout = 30u;
	std::string log_path;
	std::string launch_path;
};

/*
 * LaunchAgent PATH: a custom Homebrew prefix and the macnv bin dir come
 * ahead of the stock locations so the agent resolves the same tools as the CLI.
 */
std::string launch_agent_path(const InstallPaths &paths)
{
	std::string out;
	auto add = [&out](const std::string &dir) {
		if (dir.empty())
			return;
		const std::string padded_out = ":" + out + ":";
		if (padded_out.find(":" + dir + ":") != std::string::npos)
			return;
		if (!out.empty())
			out += ':';
		out += dir;
	};
	if (const char *hb = std::getenv("HOMEBREW_PREFIX"); hb && hb[0] != '\0') {
		std::string prefix = hb;
		while (prefix.size() > 1u && prefix.back() == '/')
			prefix.pop_back();
		add(prefix + "/bin");
	}
	add("/opt/homebrew/bin");
	add("/usr/local/bin");
	add(paths.bin_dir);
	add("/usr/bin");
	add("/bin");
	add("/usr/sbin");
	add("/sbin");
	return out;
}

std::string render_plist_xml(const PlistSpec &spec)
{
	std::ostringstream oss;
	oss << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
	    << "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
	       "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
	    << "<plist version=\"1.0\">\n"
	    << "<dict>\n"
	    << "\t<key>Label</key>\n"
	    << "\t<string>" << xml_escape(spec.label) << "</string>\n"
	    << "\t<key>ProgramArguments</key>\n"
	    << "\t<array>\n";
	for (const auto &arg : spec.program_args)
		oss << "\t\t<string>" << xml_escape(arg) << "</string>\n";
	oss << "\t</array>\n"
	    << "\t<key>EnvironmentVariables</key>\n"
	    << "\t<dict>\n"
	    << "\t\t<key>PATH</key>\n"
	    << "\t\t<string>"
	    << xml_escape(spec.launch_path.empty() ? kSystemLaunchPath : spec.launch_path)
	    << "</string>\n";
	for (const auto &kv : spec.env_vars) {
		oss << "\t\t<key>" << xml_escape(kv.first) << "</key>\n"
		    << "\t\t<string>" << xml_escape(kv.second) << "</string>\n";
	}
	oss << "\t</dict>\n";
	if (!spec.working_dir.empty()) {
		oss << "\t<key>WorkingDirectory</key>\n"
		    << "\t<string>" << xml_escape(spec.working_dir) << "</string>\n";
	}
	oss << "\t<key>RunAtLoad</key>\n"
	    << "\t<true/>\n"
	    << "\t<key>KeepAlive</key>\n"
	    << "\t<true/>\n"
	    << "\t<key>ThrottleInterval</key>\n"
	    << "\t<integer>10</integer>\n"
	    << "\t<key>ExitTimeOut</key>\n"
	    << "\t<integer>" << spec.exit_timeout << "</integer>\n"
	    << "\t<key>ProcessType</key>\n"
	    << "\t<string>" << xml_escape(spec.process_type) << "</string>\n"
	    << "\t<key>StandardOutPath</key>\n"
	    << "\t<string>" << xml_escape(spec.log_path) << "</string>\n"
	    << "\t<key>StandardErrorPath</key>\n"
	    << "\t<string>" << xml_escape(spec.log_path) << "</string>\n"
	    << "</dict>\n"
	    << "</plist>\n";
	return oss.str();
}

std::string macnv_cli_binary_path(const InstallPaths &paths)
{
	if (!paths.bin_dir.empty())
		return paths.bin_dir + "/macnv";
	if (!paths.exe_path.empty())
		return paths.exe_path;
	return "macnv";
}

std::string llama_server_binary_path(const InstallPaths &paths)
{
	return paths.apps_dir + "/llama/bin/llama-server";
}

bool parse_u32_range(const std::string &s, uint32_t lo, uint32_t hi, uint32_t &out)
{
	if (s.empty() || s[0] == '-' || s[0] == '+')
		return false;
	char *end = nullptr;
	errno = 0;
	unsigned long v = std::strtoul(s.c_str(), &end, 10);
	if (errno != 0 || end == nullptr || *end != '\0')
		return false;
	if (v < lo || v > hi)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool parse_listen_addr(const std::string &addr, std::string &host_out, uint16_t &port_out)
{
	if (addr.empty())
		return false;
	std::string host;
	std::string port_str;
	if (addr.front() == '[') {
		size_t rb = addr.find(']');
		if (rb == std::string::npos || rb + 2u > addr.size() || addr[rb + 1u] != ':')
			return false;
		host = addr.substr(0u, rb + 1u);
		port_str = addr.substr(rb + 2u);
	} else {
		size_t colon = addr.rfind(':');
		if (colon == std::string::npos)
			return false;
		host = addr.substr(0u, colon);
		port_str = addr.substr(colon + 1u);
		/* ":PORT" stays on loopback; binding every interface needs an explicit 0.0.0.0. */
		if (host.empty())
			host = "127.0.0.1";
	}
	uint32_t p = 0u;
	if (!parse_u32_range(port_str, 1u, 65535u, p))
		return false;
	host_out = host;
	port_out = static_cast<uint16_t>(p);
	return true;
}

int64_t monotonic_ms()
{
	struct timespec ts = {};
	(void)::clock_gettime(CLOCK_MONOTONIC, &ts);
	return static_cast<int64_t>(ts.tv_sec) * 1000 + static_cast<int64_t>(ts.tv_nsec / 1000000);
}

/* Bytes XML 1.0 cannot carry (C0 controls other than TAB, LF, CR; and DEL). */
bool is_xml_forbidden_byte(unsigned char c)
{
	return (c < 0x20u && c != '\t' && c != '\n' && c != '\r') || c == 0x7fu;
}

std::string plist_unsafe_error(std::string_view what)
{
	return std::string(what) +
	       " contains control characters or invalid UTF-8 that a LaunchAgent plist cannot hold";
}

/* True when every named value can be carried by a plist; otherwise err names the first one. */
bool plist_values_safe(
	std::initializer_list<std::pair<std::string_view, std::string_view>> named_values,
	std::string &err)
{
	for (const auto &[what, value] : named_values) {
		if (!is_plist_safe_text(value)) {
			err = plist_unsafe_error(what);
			return false;
		}
	}
	return true;
}

bool path_exists(const std::string &path)
{
	struct stat st = {};
	return !path.empty() && ::stat(path.c_str(), &st) == 0;
}

std::string plist_path_for(const std::string &agents_dir, const char *label)
{
	return agents_dir + "/" + label + ".plist";
}

std::string gui_domain()
{
	return "gui/" + std::to_string(static_cast<unsigned long>(::getuid()));
}

void bootout_label(const std::string &agents_dir, const char *label)
{
	const std::string dom = gui_domain();
	const std::string svc = dom + "/" + label;
	const std::string plist = plist_path_for(agents_dir, label);
	std::string ignored;
	run_cmd_capture({"/bin/launchctl", "bootout", svc}, ignored);
	if (is_regular_file(plist))
		run_cmd_capture({"/bin/launchctl", "bootout", dom, plist}, ignored);

	/* macnvd unloads GSP on SIGTERM; give it the plist ExitTimeOut to finish. */
	for (int i = 0; i < 60; ++i) {
		if (run_cmd_capture({"/bin/launchctl", "print", svc}, ignored) != 0)
			return;
		::usleep(500000);
	}
	std::fprintf(stderr, "macnv service: warning: %s still loaded after 30s\n", label);
}

void remove_label(const std::string &agents_dir, const char *label)
{
	bootout_label(agents_dir, label);
	const std::string plist = plist_path_for(agents_dir, label);
	if (is_regular_file(plist))
		::unlink(plist.c_str());
}

int bootstrap_label(const std::string &agents_dir, const char *label)
{
	const std::string plist = plist_path_for(agents_dir, label);
	if (!is_regular_file(plist))
		return 0;
	bootout_label(agents_dir, label);
	std::string out;
	int rc = run_cmd_capture({"/bin/launchctl", "bootstrap", gui_domain(), plist}, out);
	if (rc != 0) {
		std::fprintf(stderr, "macnv service: launchctl bootstrap %s failed (rc=%d): %s\n",
		             label, rc, out.c_str());
		return rc;
	}
	return 0;
}

std::string extract_launchctl_field(const std::string &text, const std::string &key)
{
	const std::string needle = key + " = ";
	size_t pos = text.find(needle);
	if (pos == std::string::npos)
		return {};
	pos += needle.size();
	size_t end = text.find_first_of("\r\n", pos);
	std::string val =
		(end == std::string::npos) ? text.substr(pos) : text.substr(pos, end - pos);
	while (!val.empty() && (val.back() == ' ' || val.back() == '\t'))
		val.pop_back();
	return val;
}

int install_agent(const std::string &agents_dir, const char *label, const std::string &xml)
{
	const std::string p = plist_path_for(agents_dir, label);
	std::string err;
	if (write_file_atomic_nofollow(p, xml, err) != 0) {
		std::fprintf(stderr, "macnv service install: failed to write %s: %s\n", p.c_str(),
		             err.c_str());
		return 1;
	}
	std::printf("Wrote %s\n", p.c_str());
	return bootstrap_label(agents_dir, label) != 0 ? 1 : 0;
}

void print_service_usage()
{
	std::printf(
		"Usage: macnv service <command> [options]\n"
		"\n"
		"Commands:\n"
		"  install    Write LaunchAgent plists and bootstrap services\n"
		"  status     Show launchd service state and macnvd GPU status\n"
		"  logs       Show or tail LaunchAgent logs under ~/Library/Logs/macnv\n"
		"  restart    Restart installed macnv LaunchAgents\n"
		"  start      Start installed macnv LaunchAgents\n"
		"  stop       Stop installed macnv LaunchAgents\n"
		"  uninstall  Bootout and remove all macnv LaunchAgent plists\n"
		"\n"
		"Install options:\n"
		"  --socket PATH              macnvd Unix socket (default: $MACNV_SOCKET or "
		"/tmp/macnvd.sock)\n"
		"  --device SEL               macnvd GPU selector: auto | index:N | pci:10de:XXXX\n"
		"  --gaming                   Run macnvd with its gaming DART preset (4..14 x 130 "
		"MiB "
		"= 1820 MiB; explicit slab flags override it)\n"
		"  --slabs N                  Pinned-memory slabs mapped at startup (1-24, "
		"default: 2; gaming preset when --gaming)\n"
		"  --max-slabs M              Pinned-memory slab ceiling (1-24, default: 8; gaming "
		"preset when --gaming)\n"
		"  --max-slabs-per-client N   Slabs one client process may hold (1-24, macnvd "
		"default unless set)\n"
		"  --slab-mib S               Slab size in MiB (1-512, default: 64; gaming preset "
		"when --gaming)\n"
		"  --power-limit W            GPU power limit in watts applied at startup "
		"(1-2000)\n"
		"  --allow-over-default       Permit a --power-limit above the board default\n"
		"  --no-power-control         Run macnvd with power telemetry only (no limit/fan "
		"writes)\n"
		"  --server KIND              Model server: llama | none (default: none)\n"
		"  --no-server                Install macnvd without a model server\n"
		"  --model PATH               GGUF model for llama-server (implies --server "
		"llama)\n"
		"  --host ADDR                Listen host for llama-server (default: 127.0.0.1)\n"
		"  --port PORT                Listen port (default: 18080)\n"
		"  --listen HOST:PORT         Listen host and port for llama-server\n"
		"  -- [args...]               Extra flags forwarded to llama-server\n"
		"\n"
		"llama-server comes from the opt-in recipe: macnv app install llama\n");
}

void print_logs_usage()
{
	std::printf("Usage: macnv logs [macnvd|llama-server|all] [-n N] [-f|--follow]\n"
	            "Logs live under ~/Library/Logs/macnv (macnvd.log, llama-server.log).\n");
}

} /* namespace */

int run_cmd_capture(const std::vector<std::string> &argv, std::string &out, int timeout_sec)
{
	out.clear();
	if (argv.empty())
		return -EINVAL;
	int pipefd[2] = {-1, -1};
	if (::pipe(pipefd) != 0)
		return -errno;

	std::fflush(stdout);
	std::fflush(stderr);
	pid_t pid = ::fork();
	if (pid < 0) {
		int e = errno;
		::close(pipefd[0]);
		::close(pipefd[1]);
		return -e;
	}
	if (pid == 0) {
		::close(pipefd[0]);
		::dup2(pipefd[1], STDOUT_FILENO);
		::dup2(pipefd[1], STDERR_FILENO);
		::close(pipefd[1]);
		int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			::close(devnull);
		}
		std::vector<char *> cargv;
		cargv.reserve(argv.size() + 1u);
		for (const auto &s : argv)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execvp(cargv[0], cargv.data());
		_exit(127);
	}

	::close(pipefd[1]);
	/* Read until EOF or the deadline; a hung child (or a grandchild holding the pipe) is
	 * killed instead of blocking the CLI forever. */
	const int64_t deadline_ms =
		monotonic_ms() + static_cast<int64_t>(timeout_sec > 0 ? timeout_sec : 1) * 1000;
	bool timed_out = false;
	char buf[4096];
	while (true) {
		const int64_t left = deadline_ms - monotonic_ms();
		if (left <= 0) {
			timed_out = true;
			break;
		}
		struct pollfd pfd = {};
		pfd.fd = pipefd[0];
		pfd.events = POLLIN;
		const int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(left, 1000)));
		if (pr < 0 && errno == EINTR)
			continue;
		if (pr < 0)
			break;
		if (pr == 0)
			continue;
		ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
		if (n > 0) {
			out.append(buf, static_cast<size_t>(n));
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else {
			break;
		}
	}
	::close(pipefd[0]);
	if (timed_out)
		(void)::kill(pid, SIGKILL);

	/* After EOF the child normally exits at once; the deadline still bounds the wait. */
	int status = 0;
	for (;;) {
		const pid_t wr = ::waitpid(pid, &status, WNOHANG);
		if (wr == pid)
			break;
		if (wr < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (!timed_out && monotonic_ms() >= deadline_ms) {
			timed_out = true;
			(void)::kill(pid, SIGKILL);
		}
		::usleep(2000);
	}
	if (timed_out)
		return -ETIMEDOUT;
	if (WIFEXITED(status))
		return WEXITSTATUS(status);
	return 128;
}

std::string read_log_tail(const std::string &path, size_t max_bytes)
{
	int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return {};
	struct stat st = {};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
		::close(fd);
		return {};
	}
	off_t off = 0;
	if (static_cast<uint64_t>(st.st_size) > max_bytes)
		off = st.st_size - static_cast<off_t>(max_bytes);
	if (off > 0 && ::lseek(fd, off, SEEK_SET) < 0) {
		::close(fd);
		return {};
	}
	std::string out;
	char buf[4096];
	while (out.size() < max_bytes) {
		size_t want = std::min<size_t>(sizeof(buf), max_bytes - out.size());
		ssize_t n = ::read(fd, buf, want);
		if (n > 0) {
			out.append(buf, static_cast<size_t>(n));
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else {
			break;
		}
	}
	::close(fd);
	return out;
}

std::string query_macnvd_service_state()
{
	std::string out;
	if (run_cmd_capture({"/bin/launchctl", "print", gui_domain() + "/" + kMacnvdServiceLabel},
	                    out) == 0) {
		std::string state = extract_launchctl_field(out, "state");
		return state.empty() ? std::string("unknown") : state;
	}
	if (is_regular_file(plist_path_for(user_launch_agents_dir(), kMacnvdServiceLabel)))
		return "installed (stopped)";
	return "not installed";
}

std::string xml_escape(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s) {
		switch (c) {
		case '&':
			out += "&amp;";
			break;
		case '<':
			out += "&lt;";
			break;
		case '>':
			out += "&gt;";
			break;
		case '"':
			out += "&quot;";
			break;
		case '\'':
			out += "&apos;";
			break;
		default:
			out.push_back(c);
			break;
		}
	}
	return out;
}

bool is_plist_safe_text(std::string_view s)
{
	for (char c : s) {
		if (is_xml_forbidden_byte(static_cast<unsigned char>(c)))
			return false;
	}
	/* XML 1.0 excludes U+FFFE and U+FFFF; in valid UTF-8 a byte search is exact. */
	return is_valid_utf8(s) && s.find("\xef\xbf\xbe") == std::string_view::npos &&
	       s.find("\xef\xbf\xbf") == std::string_view::npos;
}

/* A Unix socket path must fit sockaddr_un::sun_path including its terminator. */
bool socket_path_fits(std::string_view path)
{
	return path.size() < sizeof(sockaddr_un::sun_path);
}

bool path_is_external_volume(std::string_view path)
{
	return path == "/Volumes" || path.rfind("/Volumes/", 0u) == 0u;
}

int parse_service_install_args(const std::vector<std::string> &args, ServiceInstallConfig &cfg,
                               std::string &err)
{
	err.clear();
	bool server_explicit = false;
	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		auto need_val = [&](std::string &dst) -> bool {
			if (i + 1u >= args.size()) {
				err = a + " requires a value";
				return false;
			}
			dst = args[++i];
			return true;
		};
		auto need_u32 = [&](uint32_t lo, uint32_t hi, uint32_t &dst) -> bool {
			std::string v;
			if (!need_val(v))
				return false;
			if (!parse_u32_range(v, lo, hi, dst)) {
				err = "invalid " + a + " value: " + v + " (expected " +
				      std::to_string(lo) + "-" + std::to_string(hi) + ")";
				return false;
			}
			return true;
		};

		if (a == "--") {
			for (size_t j = i + 1u; j < args.size(); ++j)
				cfg.extra_server_args.push_back(args[j]);
			break;
		} else if (a == "--socket") {
			if (!need_val(cfg.socket_path))
				return -EINVAL;
			if (cfg.socket_path.empty() || cfg.socket_path[0] != '/') {
				err = "--socket requires an absolute path";
				return -EINVAL;
			}
			if (!socket_path_fits(cfg.socket_path)) {
				err = "--socket path is too long for a Unix socket (limit " +
				      std::to_string(sizeof(sockaddr_un::sun_path) - 1u) +
				      " bytes)";
				return -EINVAL;
			}
		} else if (a == "--device") {
			if (!need_val(cfg.device_spec))
				return -EINVAL;
			if (cfg.device_spec.empty()) {
				err = "--device requires a non-empty selector";
				return -EINVAL;
			}
		} else if (a == "--slabs") {
			if (!need_u32(1u, 24u, cfg.slabs))
				return -EINVAL;
			cfg.slabs_explicit = true;
		} else if (a == "--max-slabs") {
			if (!need_u32(1u, 24u, cfg.max_slabs))
				return -EINVAL;
			cfg.max_slabs_explicit = true;
		} else if (a == "--max-slabs-per-client") {
			if (!need_u32(1u, 24u, cfg.max_slabs_per_client))
				return -EINVAL;
			cfg.max_per_client_explicit = true;
		} else if (a == "--gaming") {
			cfg.gaming = true;
		} else if (a == "--slab-mib") {
			if (!need_u32(1u, 512u, cfg.slab_mib))
				return -EINVAL;
			cfg.slab_mib_explicit = true;
		} else if (a == "--power-limit") {
			if (!need_u32(1u, 2000u, cfg.power_limit_w))
				return -EINVAL;
		} else if (a == "--allow-over-default") {
			cfg.allow_over_default = true;
		} else if (a == "--no-power-control") {
			cfg.no_power_control = true;
		} else if (a == "--server") {
			std::string v;
			if (!need_val(v))
				return -EINVAL;
			server_explicit = true;
			if (v == "llama" || v == "llama-server") {
				cfg.server_kind = ServiceServerKind::LlamaServer;
			} else if (v == "none") {
				cfg.server_kind = ServiceServerKind::None;
			} else {
				err = "unknown --server value '" + v + "' (expected llama or none)";
				return -EINVAL;
			}
		} else if (a == "--no-server") {
			server_explicit = true;
			cfg.server_kind = ServiceServerKind::None;
		} else if (a == "--model") {
			if (!need_val(cfg.model_path))
				return -EINVAL;
		} else if (a == "--host") {
			if (!need_val(cfg.listen_host))
				return -EINVAL;
		} else if (a == "--port") {
			uint32_t p = 0u;
			if (!need_u32(1u, 65535u, p))
				return -EINVAL;
			cfg.listen_port = static_cast<uint16_t>(p);
		} else if (a == "--listen") {
			std::string v;
			if (!need_val(v))
				return -EINVAL;
			if (!parse_listen_addr(v, cfg.listen_host, cfg.listen_port)) {
				err = "invalid --listen address '" + v + "' (expected HOST:PORT)";
				return -EINVAL;
			}
		} else {
			err = "unknown option: " + a;
			return -EINVAL;
		}
	}

	if (!server_explicit && !cfg.model_path.empty())
		cfg.server_kind = ServiceServerKind::LlamaServer;

	const uint32_t eff_slabs =
		(cfg.gaming && !cfg.slabs_explicit) ? MACNV_GAMING_SLAB_COUNT : cfg.slabs;
	const uint32_t eff_max = (cfg.gaming && !cfg.max_slabs_explicit)
	                                 ? MACNV_GAMING_MAX_SLAB_COUNT
	                                 : cfg.max_slabs;
	if (eff_max < eff_slabs) {
		err = "--max-slabs must be >= --slabs (the --gaming preset is 4..14)";
		return -EINVAL;
	}
	if (cfg.allow_over_default && cfg.power_limit_w == 0u) {
		err = "--allow-over-default requires --power-limit";
		return -EINVAL;
	}
	if (cfg.no_power_control && cfg.power_limit_w != 0u) {
		err = "--power-limit cannot be combined with --no-power-control";
		return -EINVAL;
	}
	if (cfg.server_kind != ServiceServerKind::None && cfg.model_path.empty()) {
		err = "--model PATH is required when a model server is enabled (or pass "
		      "--no-server)";
		return -EINVAL;
	}

	/* Every value lands in a LaunchAgent plist: refuse what XML 1.0 cannot represent. */
	auto plist_unsafe = [&err](const std::string &what) {
		err = plist_unsafe_error(what);
		return -EINVAL;
	};
	if (!is_plist_safe_text(cfg.socket_path))
		return plist_unsafe("--socket");
	if (!is_plist_safe_text(cfg.device_spec))
		return plist_unsafe("--device");
	if (!is_plist_safe_text(cfg.model_path))
		return plist_unsafe("--model");
	if (!is_plist_safe_text(cfg.listen_host))
		return plist_unsafe("--host");
	for (const auto &extra : cfg.extra_server_args) {
		if (!is_plist_safe_text(extra))
			return plist_unsafe("a llama-server argument");
	}

	/* launchd starts the agent in the prefix, not the caller's directory. */
	if (!cfg.model_path.empty() && cfg.model_path[0] != '/') {
		const std::string abs = absolute_path(cfg.model_path);
		if (abs.empty()) {
			err = "cannot resolve relative --model path '" + cfg.model_path +
			      "' (current directory is unavailable)";
			return -EINVAL;
		}
		cfg.model_path = abs;
	}
	return 0;
}

int render_macnvd_plist(const InstallPaths &raw_paths, const ServiceInstallConfig &cfg,
                        const std::string &logs_dir, std::string &out, std::string &err)
{
	err.clear();
	const InstallPaths paths = resolve_stable_service_paths(raw_paths);
	PlistSpec spec;
	spec.label = kMacnvdServiceLabel;
	spec.working_dir = paths.root;
	spec.launch_path = launch_agent_path(paths);
	spec.process_type = "Interactive";
	spec.exit_timeout = 30u;
	spec.log_path = logs_dir + "/macnvd.log";
	const std::string macnvd_bin = find_libexec_binary(paths, "macnvd");
	if (!plist_values_safe(
		    {{"the install prefix", spec.working_dir},
	             {"the macnvd path", macnvd_bin},
	             {"PATH (from HOMEBREW_PREFIX or the install prefix)", spec.launch_path},
	             {"the log directory", logs_dir},
	             {"--socket", cfg.socket_path},
	             {"--device", cfg.device_spec}},
		    err))
		return -EINVAL;
	if (!socket_path_fits(cfg.socket_path)) {
		err = "--socket path is too long for a Unix socket (limit " +
		      std::to_string(sizeof(sockaddr_un::sun_path) - 1u) + " bytes)";
		return -EINVAL;
	}
	spec.program_args = {
		macnvd_bin,
		"--socket",
		cfg.socket_path,
	};
	/* macnvd records explicit slab flags and resolves them against --gaming after
	 * parsing, regardless of argument order. */
	if (cfg.gaming)
		spec.program_args.push_back("--gaming");
	if (!cfg.gaming || cfg.slabs_explicit) {
		spec.program_args.push_back("--slabs");
		spec.program_args.push_back(std::to_string(cfg.slabs));
	}
	if (!cfg.gaming || cfg.max_slabs_explicit) {
		spec.program_args.push_back("--max-slabs");
		spec.program_args.push_back(std::to_string(cfg.max_slabs));
	}
	if (cfg.max_per_client_explicit) {
		spec.program_args.push_back("--max-slabs-per-client");
		spec.program_args.push_back(std::to_string(cfg.max_slabs_per_client));
	}
	if (!cfg.gaming || cfg.slab_mib_explicit) {
		spec.program_args.push_back("--slab-mib");
		spec.program_args.push_back(std::to_string(cfg.slab_mib));
	}
	if (!cfg.device_spec.empty()) {
		spec.program_args.push_back("--device");
		spec.program_args.push_back(cfg.device_spec);
	}
	if (cfg.power_limit_w > 0u) {
		spec.program_args.push_back("--power-limit");
		spec.program_args.push_back(std::to_string(cfg.power_limit_w));
		if (cfg.allow_over_default)
			spec.program_args.push_back("--allow-over-default");
	}
	if (cfg.no_power_control)
		spec.program_args.push_back("--no-power-control");
	for (const char *name : {"MACNV_TINYGPU_APP", "MACNV_FW_DIR", "MACNV_DEVICE",
	                         "MACNV_POWER_CONFIG", "MACNV_LOCK_PATH", "MACNV_KERNEL_DIR",
	                         "TINYNV_SOCKET", "XDG_CONFIG_HOME", "XDG_DATA_HOME"}) {
		const char *val = std::getenv(name);
		if (val == nullptr || val[0] == '\0')
			continue;
		if (!is_plist_safe_text(val)) {
			err = plist_unsafe_error(std::string("environment variable ") + name);
			return -EINVAL;
		}
		spec.env_vars.emplace_back(name, val);
	}
	out = render_plist_xml(spec);
	return 0;
}

int render_llama_server_plist(const InstallPaths &raw_paths, const ServiceInstallConfig &cfg,
                              const std::string &logs_dir, std::string &out, std::string &err)
{
	err.clear();
	const InstallPaths paths = resolve_stable_service_paths(raw_paths);
	PlistSpec spec;
	spec.label = kLlamaServerServiceLabel;
	spec.working_dir = paths.root;
	spec.launch_path = launch_agent_path(paths);
	spec.process_type = "Interactive";
	spec.exit_timeout = 30u;
	spec.log_path = logs_dir + "/llama-server.log";
	const std::string macnv_bin = macnv_cli_binary_path(paths);
	const std::string server_bin = llama_server_binary_path(paths);
	if (!plist_values_safe(
		    {{"the install prefix", spec.working_dir},
	             {"the macnv path", macnv_bin},
	             {"the llama-server path", server_bin},
	             {"PATH (from HOMEBREW_PREFIX or the install prefix)", spec.launch_path},
	             {"the log directory", logs_dir},
	             {"--socket", cfg.socket_path},
	             {"--model", cfg.model_path},
	             {"--host", cfg.listen_host}},
		    err))
		return -EINVAL;
	for (const auto &extra : cfg.extra_server_args) {
		if (!plist_values_safe({{"a llama-server argument", extra}}, err))
			return -EINVAL;
	}
	spec.env_vars.emplace_back("MACNV_SOCKET", cfg.socket_path);
	spec.program_args = {
		"/bin/sh",
		"-c",
		kWaitAndExecScript,
		"llama-server-launch",
		macnv_bin,
		cfg.socket_path,
		kLlamaServerServiceLabel,
		macnv_bin,
		"exec",
		"cuda",
		"--",
		server_bin,
		"--model",
		cfg.model_path,
		"--host",
		cfg.listen_host,
		"--port",
		std::to_string(cfg.listen_port),
	};
	for (const auto &extra : cfg.extra_server_args)
		spec.program_args.push_back(extra);
	out = render_plist_xml(spec);
	return 0;
}

int cmd_logs(const InstallPaths & /*paths*/, const std::vector<std::string> &args)
{
	std::string target = "all";
	uint32_t lines = 80u;
	bool follow = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_logs_usage();
			return 0;
		} else if (a == "-f" || a == "--follow") {
			follow = true;
		} else if (a == "-n" || a == "--lines") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "macnv logs: %s requires a value\n",
				             a.c_str());
				return 2;
			}
			if (!parse_u32_range(args[++i], 1u, 100000u, lines)) {
				std::fprintf(stderr, "macnv logs: invalid line count '%s'\n",
				             args[i].c_str());
				return 2;
			}
		} else if (!a.empty() && a[0] != '-') {
			target = a;
		} else {
			std::fprintf(stderr, "macnv logs: unknown option '%s'\n", a.c_str());
			return 2;
		}
	}

	const std::string logs_dir = user_log_dir();
	std::vector<std::string> files;
	if (target == "all") {
		files.push_back(logs_dir + "/macnvd.log");
		files.push_back(logs_dir + "/llama-server.log");
	} else if (target == "macnvd" || target == "daemon") {
		files.push_back(logs_dir + "/macnvd.log");
	} else if (target == "llama-server" || target == "llama" || target == "serve") {
		files.push_back(logs_dir + "/llama-server.log");
	} else {
		std::fprintf(
			stderr,
			"macnv logs: unknown service '%s' (expected macnvd|llama-server|all)\n",
			target.c_str());
		return 2;
	}

	std::vector<std::string> existing;
	for (const auto &f : files) {
		if (is_regular_file(f))
			existing.push_back(f);
	}
	if (existing.empty()) {
		std::fprintf(stderr,
		             "macnv logs: no log files found in %s (install the service with "
		             "'macnv service install')\n",
		             logs_dir.c_str());
		return 1;
	}

	std::vector<std::string> tail_args = {"/usr/bin/tail", "-n", std::to_string(lines)};
	if (follow)
		tail_args.push_back("-f");
	for (const auto &f : existing)
		tail_args.push_back(f);

	std::vector<char *> cargv;
	cargv.reserve(tail_args.size() + 1u);
	for (const auto &s : tail_args)
		cargv.push_back(const_cast<char *>(s.c_str()));
	cargv.push_back(nullptr);

	std::fflush(stdout);
	::execv("/usr/bin/tail", cargv.data());
	std::fprintf(stderr, "macnv logs: execv(/usr/bin/tail) failed: %s\n", std::strerror(errno));
	return 127;
}

int cmd_service(const InstallPaths &paths, const std::vector<std::string> &args)
{
	if (args.empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help") {
		print_service_usage();
		return 0;
	}

	const std::string &sub = args[0];
	std::vector<std::string> rest(args.begin() + 1, args.end());

	if (sub == "logs")
		return cmd_logs(paths, rest);

	const std::string agents_dir = user_launch_agents_dir();
	const std::string logs_dir = user_log_dir();

	if (sub == "install") {
		for (const auto &a : rest) {
			if (a == "-h" || a == "--help") {
				print_service_usage();
				return 0;
			}
			if (a == "--")
				break;
		}
		ServiceInstallConfig cfg;
		cfg.socket_path = default_socket_path();
		std::string err;
		if (parse_service_install_args(rest, cfg, err) != 0) {
			std::fprintf(stderr, "macnv service install: %s\n", err.c_str());
			return 2;
		}

		const std::string macnvd_bin = find_libexec_binary(paths, "macnvd");
		if (::access(macnvd_bin.c_str(), X_OK) != 0) {
			std::fprintf(stderr, "macnv service install: macnvd not found at %s\n",
			             macnvd_bin.c_str());
			return 1;
		}
		if (cfg.server_kind == ServiceServerKind::LlamaServer) {
			const std::string bin = llama_server_binary_path(paths);
			if (::access(bin.c_str(), X_OK) != 0) {
				std::fprintf(stderr,
				             "macnv service install: llama-server not found at %s "
				             "(install with: macnv app install llama)\n",
				             bin.c_str());
				return 1;
			}
			if (!path_exists(cfg.model_path)) {
				std::fprintf(
					stderr,
					"macnv service install: model path does not exist: %s\n",
					cfg.model_path.c_str());
				return 1;
			}
			if (path_is_external_volume(cfg.model_path)) {
				std::fprintf(
					stderr,
					"macnv service install: warning: model path '%s' is under "
					"/Volumes/.\n"
					"  External volumes may not be mounted immediately at "
					"login "
					"when launchd starts the agent.\n",
					cfg.model_path.c_str());
			}
		}

		/* Render both agents before touching launchd so a bad value leaves services as-is. */
		std::string macnvd_plist;
		std::string llama_plist;
		if (render_macnvd_plist(paths, cfg, logs_dir, macnvd_plist, err) != 0 ||
		    (cfg.server_kind == ServiceServerKind::LlamaServer &&
		     render_llama_server_plist(paths, cfg, logs_dir, llama_plist, err) != 0)) {
			std::fprintf(stderr, "macnv service install: %s\n", err.c_str());
			return 1;
		}

		if (int rc = mkdir_p(agents_dir); rc != 0) {
			std::fprintf(stderr, "macnv service install: cannot create %s: %s\n",
			             agents_dir.c_str(), std::strerror(-rc));
			return 1;
		}
		if (int rc = mkdir_p(logs_dir); rc != 0) {
			std::fprintf(stderr, "macnv service install: cannot create %s: %s\n",
			             logs_dir.c_str(), std::strerror(-rc));
			return 1;
		}

		for (const char *lbl : kServicesDown)
			bootout_label(agents_dir, lbl);

		if (install_agent(agents_dir, kMacnvdServiceLabel, macnvd_plist) != 0)
			return 1;
		if (cfg.server_kind == ServiceServerKind::LlamaServer) {
			if (install_agent(agents_dir, kLlamaServerServiceLabel, llama_plist) != 0)
				return 1;
		} else {
			remove_label(agents_dir, kLlamaServerServiceLabel);
		}
		return 0;
	}

	if (sub == "uninstall") {
		for (const char *lbl : kServicesDown) {
			remove_label(agents_dir, lbl);
			std::printf("Removed %s\n", lbl);
		}
		return 0;
	}

	if (sub == "start") {
		for (const char *lbl : kServicesUp) {
			if (is_regular_file(plist_path_for(agents_dir, lbl))) {
				if (bootstrap_label(agents_dir, lbl) != 0)
					return 1;
				std::printf("Started %s\n", lbl);
			}
		}
		return 0;
	}

	if (sub == "stop") {
		for (const char *lbl : kServicesDown) {
			bootout_label(agents_dir, lbl);
			std::printf("Stopped %s\n", lbl);
		}
		return 0;
	}

	if (sub == "restart") {
		for (const char *lbl : kServicesDown)
			bootout_label(agents_dir, lbl);
		::sleep(1);
		for (const char *lbl : kServicesUp) {
			if (is_regular_file(plist_path_for(agents_dir, lbl))) {
				if (bootstrap_label(agents_dir, lbl) != 0)
					return 1;
				std::printf("Restarted %s\n", lbl);
			}
		}
		return 0;
	}

	if (sub == "status") {
		std::string sock = default_socket_path();
		for (size_t i = 0u; i < rest.size(); ++i) {
			if (rest[i] == "-h" || rest[i] == "--help") {
				std::printf("Usage: macnv service status [--socket PATH]\n");
				return 0;
			} else if (rest[i] == "--socket" && i + 1u < rest.size()) {
				sock = rest[++i];
			} else {
				std::fprintf(stderr, "macnv service status: unknown option '%s'\n",
				             rest[i].c_str());
				return 2;
			}
		}

		std::printf("=== launchd services ===\n");
		const std::string dom = gui_domain();
		std::string macnvd_state = "not installed";
		for (const char *lbl : kServicesUp) {
			std::string out;
			const bool is_daemon = std::strcmp(lbl, kMacnvdServiceLabel) == 0;
			if (run_cmd_capture({"/bin/launchctl", "print", dom + "/" + lbl}, out) ==
			    0) {
				std::string state = extract_launchctl_field(out, "state");
				std::string pid = extract_launchctl_field(out, "pid");
				if (is_daemon)
					macnvd_state = state.empty() ? "unknown" : state;
				std::printf("  %-24s state=%-10s pid=%s\n", lbl,
				            state.empty() ? "unknown" : state.c_str(),
				            pid.empty() ? "-" : pid.c_str());
			} else if (is_regular_file(plist_path_for(agents_dir, lbl))) {
				if (is_daemon)
					macnvd_state = "installed (stopped)";
				std::printf("  %-24s installed (stopped)\n", lbl);
			} else {
				std::printf("  %-24s not installed\n", lbl);
			}
		}

		std::printf("=== macnvd (%s) ===\n", sock.c_str());
		struct macnv_telemetry_resp resp = {};
		int rc = probe_macnvd(sock, &resp);
		if (rc == 0) {
			const std::string installed_ver = read_macnv_version(paths);
			std::string daemon_ver;
			std::string mismatch_detail;
			std::string mismatch_fix;
			const bool version_ok = daemon_version_matches(
				resp, installed_ver, daemon_ver, mismatch_detail, mismatch_fix);
			std::printf("  online  %s (%s, %u SMs)", resp.gpu_name, resp.sm_arch,
			            resp.sm_count);
			if (!daemon_ver.empty())
				std::printf("  v%s", daemon_ver.c_str());
			if (resp.sensor_valid_mask & MACNV_SENSOR_VRAM_VALID) {
				const double gib = 1024.0 * 1024.0 * 1024.0;
				const uint64_t used =
					resp.vram_total_bytes > resp.vram_free_bytes
						? resp.vram_total_bytes - resp.vram_free_bytes
						: 0u;
				std::printf("  VRAM=%.2f/%.2f GiB", static_cast<double>(used) / gib,
				            static_cast<double>(resp.vram_total_bytes) / gib);
			}
			std::printf("  clients=%u\n", resp.active_clients);
			if (!version_ok)
				std::printf("  warning: %s; run 'macnv service restart'\n",
				            mismatch_detail.c_str());
		} else {
			const std::string log_hint = extract_last_daemon_log_hint(
				read_log_tail(logs_dir + "/macnvd.log", 8192u));
			const std::string summary = format_daemon_offline_summary(
				sock, rc, macnvd_state, log_hint, detect_nvidia_pcie_gpu_live());
			std::istringstream iss(summary);
			std::string line;
			while (std::getline(iss, line))
				std::printf("  %s\n", line.c_str());
		}
		return 0;
	}

	std::fprintf(stderr,
	             "macnv service: unknown subcommand '%s'\nRun 'macnv service --help' for "
	             "usage.\n",
	             sub.c_str());
	return 2;
}

bool is_managed_service_loaded(const std::string &label)
{
	if (label.empty())
		return false;
	std::string ignored;
	return run_cmd_capture({"/bin/launchctl", "print", gui_domain() + "/" + label}, ignored) ==
	       0;
}

std::vector<std::string> list_running_managed_servers()
{
	std::vector<std::string> out;
	if (is_managed_service_loaded(kLlamaServerServiceLabel))
		out.emplace_back(kLlamaServerServiceLabel);
	return out;
}

int stop_managed_service(const std::string &label)
{
	if (label.empty())
		return -EINVAL;
	bootout_label(user_launch_agents_dir(), label.c_str());
	return is_managed_service_loaded(label) ? -ETIMEDOUT : 0;
}

int start_managed_service(const std::string &label)
{
	if (label.empty())
		return -EINVAL;
	const std::string agents_dir = user_launch_agents_dir();
	const std::string plist = plist_path_for(agents_dir, label.c_str());
	if (!is_regular_file(plist))
		return -ENOENT;
	return bootstrap_label(agents_dir, label.c_str());
}

} /* namespace macnv::cli */
