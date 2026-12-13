/*
 * macnv CLI: src/cli/macnv_daemon_check.cpp
 */

#include "cli/macnv_daemon_check.h"

#include "cli/macnv_paths.h"
#include "cli/macnv_service.h"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <vector>

namespace macnv::cli
{
namespace
{

struct ErrnoPair {
	int lx;
	int host;
};

/* Linux asm-generic wire errno magnitudes (include/macnv/wire.h) -> host errno. */
constexpr ErrnoPair k_wire_errnos[] = {
	{MACNV_LX_EPERM, EPERM},
	{MACNV_LX_ENOENT, ENOENT},
	{MACNV_LX_ESRCH, ESRCH},
	{MACNV_LX_EINTR, EINTR},
	{MACNV_LX_EIO, EIO},
	{MACNV_LX_ENXIO, ENXIO},
	{MACNV_LX_E2BIG, E2BIG},
	{MACNV_LX_ENOEXEC, ENOEXEC},
	{MACNV_LX_EBADF, EBADF},
	{MACNV_LX_ECHILD, ECHILD},
	{MACNV_LX_EAGAIN, EAGAIN},
	{MACNV_LX_ENOMEM, ENOMEM},
	{MACNV_LX_EACCES, EACCES},
	{MACNV_LX_EFAULT, EFAULT},
	{MACNV_LX_EBUSY, EBUSY},
	{MACNV_LX_EEXIST, EEXIST},
	{MACNV_LX_EXDEV, EXDEV},
	{MACNV_LX_ENODEV, ENODEV},
	{MACNV_LX_ENOTDIR, ENOTDIR},
	{MACNV_LX_EISDIR, EISDIR},
	{MACNV_LX_EINVAL, EINVAL},
	{MACNV_LX_ENFILE, ENFILE},
	{MACNV_LX_EMFILE, EMFILE},
	{MACNV_LX_ENOTTY, ENOTTY},
	{MACNV_LX_EFBIG, EFBIG},
	{MACNV_LX_ENOSPC, ENOSPC},
	{MACNV_LX_ESPIPE, ESPIPE},
	{MACNV_LX_EROFS, EROFS},
	{MACNV_LX_EMLINK, EMLINK},
	{MACNV_LX_EPIPE, EPIPE},
	{MACNV_LX_EDOM, EDOM},
	{MACNV_LX_ERANGE, ERANGE},
	{MACNV_LX_EDEADLK, EDEADLK},
	{MACNV_LX_ENAMETOOLONG, ENAMETOOLONG},
	{MACNV_LX_ENOSYS, ENOSYS},
	{MACNV_LX_ELOOP, ELOOP},
#ifdef ETIME
	{MACNV_LX_ETIME, ETIME},
#endif
	{MACNV_LX_EPROTO, EPROTO},
	{MACNV_LX_EOVERFLOW, EOVERFLOW},
	{MACNV_LX_ENOTSOCK, ENOTSOCK},
	{MACNV_LX_EMSGSIZE, EMSGSIZE},
	{MACNV_LX_EOPNOTSUPP, EOPNOTSUPP},
	{MACNV_LX_ECONNABORTED, ECONNABORTED},
	{MACNV_LX_ECONNRESET, ECONNRESET},
	{MACNV_LX_ENOBUFS, ENOBUFS},
	{MACNV_LX_ESHUTDOWN, ESHUTDOWN},
	{MACNV_LX_ETIMEDOUT, ETIMEDOUT},
	{MACNV_LX_ECONNREFUSED, ECONNREFUSED},
	{MACNV_LX_EALREADY, EALREADY},
	{MACNV_LX_EINPROGRESS, EINPROGRESS},
	{MACNV_LX_EDQUOT, EDQUOT},
	{MACNV_LX_ECANCELED, ECANCELED},
};

/* NVIDIA GA102 GeForce RTX 3090, the reference eGPU. */
constexpr const char *kPreferredNvidiaDevice = "2204";

/* Lowercase device id of the `pci10de,<1..4 hex>` token that is last on `line`, or "" if none. */
std::string last_nvidia_device_token(const std::string &line)
{
	static const std::string kTok = "\"pci10de,";
	std::string found;
	size_t pos = 0u;
	while ((pos = line.find(kTok, pos)) != std::string::npos) {
		pos += kTok.size();
		size_t n = 0u;
		while (pos + n < line.size() &&
		       std::isxdigit(static_cast<unsigned char>(line[pos + n])))
			++n;
		if (n >= 1u && n <= 4u) {
			found = std::string(4u - n, '0') + line.substr(pos, n);
			for (auto &ch : found)
				ch = static_cast<char>(
					std::tolower(static_cast<unsigned char>(ch)));
		}
	}
	return found;
}

/* True unless the line carries a pciclass token that is not a display controller (class 03xxxx). */
bool compatible_is_display_class(const std::string &line)
{
	static const std::string kClass = "pciclass,";
	const size_t at = line.find(kClass);
	if (at == std::string::npos)
		return true;
	const size_t v = at + kClass.size();
	return v + 1u < line.size() && line[v] == '0' && line[v + 1u] == '3';
}

/* Printable ASCII only: ANSI CSI sequences (ESC [ ... final) are dropped whole, tabs become spaces. */
std::string sanitize_single_line(std::string_view raw)
{
	std::string s;
	s.reserve(raw.size());
	for (size_t i = 0u; i < raw.size(); ++i) {
		const unsigned char c = static_cast<unsigned char>(raw[i]);
		if (c == 0x1bu && i + 1u < raw.size() && raw[i + 1u] == '[') {
			i += 2u;
			while (i < raw.size() && (static_cast<unsigned char>(raw[i]) < 0x40u ||
			                          static_cast<unsigned char>(raw[i]) > 0x7eu))
				++i;
			continue;
		}
		if (c >= 0x20u && c < 0x7fu)
			s.push_back(static_cast<char>(c));
		else if (c == '\t')
			s.push_back(' ');
	}
	size_t lo = 0u;
	while (lo < s.size() && s[lo] == ' ')
		++lo;
	size_t hi = s.size();
	while (hi > lo && s[hi - 1u] == ' ')
		--hi;
	s = s.substr(lo, hi - lo);
	constexpr size_t kMaxHintLen = 200u;
	if (s.size() > kMaxHintLen) {
		s.resize(kMaxHintLen - 3u);
		s += "...";
	}
	return s;
}

/* Wrapper banners ("=== macnvd ...") and `macnvd <version>` lines carry no diagnosis. */
bool is_daemon_banner_line(std::string_view line)
{
	if (line.rfind("=== macnvd", 0u) == 0u)
		return true;
	constexpr std::string_view kVer = "macnvd ";
	return line.rfind(kVer, 0u) == 0u && line.size() > kVer.size() &&
	       std::isdigit(static_cast<unsigned char>(line[kVer.size()]));
}

} /* namespace */

int probe_macnvd(const std::string &sock_path, struct macnv_telemetry_resp *out_resp,
                 int timeout_ms)
{
	int fd = -1;
	int rc = macnv_wire_connect(sock_path.c_str(), &fd);
	if (rc != 0)
		return rc;

	if (timeout_ms > 0) {
		struct timeval tv = {};
		tv.tv_sec = static_cast<time_t>(timeout_ms / 1000);
		tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000) * 1000);
		(void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
		(void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
	}

	uint8_t *resp = nullptr;
	uint32_t resp_len = 0u;
	int32_t status = 0;
	rc = macnv_wire_call(fd, MACNV_OP_TELEMETRY, 0u, 1u, nullptr, 0u, &resp, &resp_len,
	                     &status);
	::close(fd);
	if (rc != 0)
		return rc;
	if (status != 0) {
		std::free(resp);
		return status < 0 ? static_cast<int>(status) : -MACNV_LX_EPROTO;
	}
	if (resp_len < sizeof(struct macnv_telemetry_resp) || resp == nullptr) {
		std::free(resp);
		return -MACNV_LX_EPROTO;
	}
	if (out_resp) {
		std::memcpy(out_resp, resp, sizeof(*out_resp));
		out_resp->sm_arch[sizeof(out_resp->sm_arch) - 1u] = '\0';
		out_resp->chip_name[sizeof(out_resp->chip_name) - 1u] = '\0';
		out_resp->gpu_name[sizeof(out_resp->gpu_name) - 1u] = '\0';
		out_resp->daemon_version[sizeof(out_resp->daemon_version) - 1u] = '\0';
	}
	std::free(resp);
	return 0;
}

bool daemon_version_matches(const struct macnv_telemetry_resp &resp,
                            const std::string &installed_ver, std::string &daemon_ver_out,
                            std::string &mismatch_detail_out, std::string &fix_out)
{
	daemon_ver_out.clear();
	mismatch_detail_out.clear();
	fix_out.clear();

	constexpr size_t kMaxWireVerLen = sizeof(resp.daemon_version) - 1u;
	bool has_raw_bytes = false;
	for (size_t i = 0u; i < sizeof(resp.daemon_version) && resp.daemon_version[i] != '\0';
	     ++i) {
		has_raw_bytes = true;
		const unsigned char c = static_cast<unsigned char>(resp.daemon_version[i]);
		if (c >= 0x21u && c <= 0x7eu && daemon_ver_out.size() < kMaxWireVerLen)
			daemon_ver_out.push_back(static_cast<char>(c));
	}

	std::string installed_clean;
	installed_clean.reserve(installed_ver.size());
	for (const unsigned char c : installed_ver) {
		if (c >= 0x21u && c <= 0x7eu)
			installed_clean.push_back(static_cast<char>(c));
	}
	const std::string installed_wire = installed_clean.substr(0u, kMaxWireVerLen);

	if (!daemon_ver_out.empty() && daemon_ver_out == installed_wire)
		return true;

	const std::string &installed_disp =
		installed_clean.empty() ? installed_ver : installed_clean;
	if (daemon_ver_out.empty()) {
		if (has_raw_bytes)
			mismatch_detail_out = "running macnvd reported an invalid version, "
			                      "installed macnv is " +
			                      installed_disp;
		else
			mismatch_detail_out = "running macnvd did not report its version "
			                      "(<= 0.3.2), installed macnv is " +
			                      installed_disp;
	} else {
		mismatch_detail_out = "running macnvd " + daemon_ver_out +
		                      " does not match installed macnv " + installed_disp;
	}
	fix_out = "Run 'macnv service restart' (or restart your manually started macnvd) so "
	          "the daemon matches installed macnv " +
	          installed_disp;
	return false;
}

int wire_errno_to_host(int wire_rc)
{
	const int mag = wire_rc < 0 ? -wire_rc : wire_rc;
	if (mag == 0)
		return 0;
	for (const auto &e : k_wire_errnos) {
		if (e.lx == mag)
			return e.host;
	}
	return EIO;
}

std::string describe_wire_errno(int wire_rc)
{
	const int mag = wire_rc < 0 ? -wire_rc : wire_rc;
	switch (mag) {
	case 0:
		return "success";
	case MACNV_LX_ENODEV:
		return "macnvd has no NVIDIA GPU (none attached, or GPU initialization failed)";
	case MACNV_LX_ETIMEDOUT:
		return "timed out waiting for macnvd";
	default:
		return std::strerror(wire_errno_to_host(mag));
	}
}

std::string format_daemon_unavailable_error(const std::string &sock_path, int wire_rc)
{
	std::ostringstream oss;
	oss << "macnv: macnvd is not running or unreachable on " << sock_path;
	if (wire_rc != 0)
		oss << " (" << describe_wire_errno(wire_rc) << ")";
	oss << ".\n"
	    << "Start it in the foreground with:\n"
	    << "  macnv daemon\n"
	    << "Or install it as a background service with:\n"
	    << "  macnv service install\n"
	    << "Diagnose with 'macnv service status', 'macnv logs', or 'macnv doctor'.\n";
	return oss.str();
}

/*
 * Device id (4 lowercase hex digits) of an NVIDIA display-class PCI device in
 * `ioreg -r -c IOPCIDevice -l` output; see the header for the selection rules.
 */
bool find_nvidia_pci_device(const std::string &ioreg_out, std::string &dev_hex)
{
	std::string first;
	std::istringstream iss(ioreg_out);
	std::string line;
	while (std::getline(iss, line)) {
		if (line.find("\"compatible\"") == std::string::npos ||
		    !compatible_is_display_class(line))
			continue;
		const std::string id = last_nvidia_device_token(line);
		if (id.empty())
			continue;
		if (id == kPreferredNvidiaDevice) {
			dev_hex = id;
			return true;
		}
		if (first.empty())
			first = id;
	}
	if (first.empty())
		return false;
	dev_hex = first;
	return true;
}

bool detect_nvidia_pcie_gpu_live()
{
	std::string pci_out;
	if (run_cmd_capture({"/usr/sbin/ioreg", "-r", "-c", "IOPCIDevice", "-l"}, pci_out) != 0)
		return false;
	std::string dev_hex;
	return find_nvidia_pci_device(pci_out, dev_hex);
}

std::string extract_last_daemon_log_hint(const std::string &log_tail)
{
	std::vector<std::string> lines;
	size_t pos = 0u;
	while (pos <= log_tail.size()) {
		size_t nl = log_tail.find('\n', pos);
		std::string_view raw = (nl == std::string::npos)
		                               ? std::string_view(log_tail).substr(pos)
		                               : std::string_view(log_tail).substr(pos, nl - pos);
		std::string cleaned = sanitize_single_line(raw);
		if (!cleaned.empty())
			lines.push_back(std::move(cleaned));
		if (nl == std::string::npos)
			break;
		pos = nl + 1u;
	}
	for (size_t i = lines.size(); i > 0u; --i) {
		const std::string &line = lines[i - 1u];
		if (!is_daemon_banner_line(line))
			return line;
	}
	return {};
}

std::string format_daemon_offline_summary(const std::string &sock_path, int probe_err,
                                          const std::string &service_state,
                                          const std::string &log_hint, bool egpu_detected)
{
	const std::string emsg = probe_err != 0 ? describe_wire_errno(probe_err) : "offline";
	const char *label = kMacnvdServiceLabel;
	std::ostringstream oss;
	oss << "macnvd is offline (" << sock_path << ": " << emsg << ")\n";
	if (service_state == "spawn scheduled") {
		if (!egpu_detected)
			oss << "  service:  " << label
			    << " (waiting to respawn; no NVIDIA GPU detected on PCIe)\n";
		else
			oss << "  service:  " << label
			    << " (waiting to respawn; launchd ThrottleInterval)\n";
	} else if (service_state == "installed (stopped)") {
		oss << "  service:  " << label
		    << " installed (stopped; run 'macnv service start')\n";
	} else if (service_state.empty() || service_state == "not installed") {
		oss << "  service:  " << label
		    << " not installed (run 'macnv service install' or 'macnv daemon')\n";
	} else {
		oss << "  service:  " << label << " (" << service_state << ")\n";
	}
	if (!log_hint.empty())
		oss << "  last log: " << log_hint << "\n";
	if (!egpu_detected)
		oss << "  next:     Connect and power the Thunderbolt NVIDIA eGPU enclosure, then "
		       "run "
		       "'macnv service status', 'macnv logs', or 'macnv doctor'.\n";
	else
		oss << "  next:     Run 'macnv service status', 'macnv logs', and 'macnv doctor' "
		       "to "
		       "inspect startup errors.\n";
	return oss.str();
}

std::string describe_daemon_offline(const std::string &sock_path, int probe_err)
{
	const std::string state = query_macnvd_service_state();
	const std::string log_hint =
		extract_last_daemon_log_hint(read_log_tail(user_log_dir() + "/macnvd.log", 8192u));
	const bool egpu_detected = detect_nvidia_pcie_gpu_live();
	return format_daemon_offline_summary(sock_path, probe_err, state, log_hint, egpu_detected);
}

} /* namespace macnv::cli */
