/*
 * bench_window.c - launch one game, centre its window on a chosen display,
 * report window state as JSON lines, and stop it on request.
 *
 * Build: x86_64-w64-mingw32-gcc -municode -O2 -Wall -Wextra -Werror \
 *          bench_window.c -o bench_window.exe -luser32
 *
 * Usage:
 *   bench_window.exe <status-file> <stop-file> <abort-file> <heartbeat-file> \
 *                    <display-number> <hard-timeout-seconds> -- <exe-path> [args...]
 *
 * Everything after "--" is passed to the target verbatim (raw command line),
 * so quoting and Unicode are preserved. The controller only ever touches the
 * process it created: it never injects input, never activates windows and
 * never targets any other process.
 *
 * stop-file: request a graceful close (WM_CLOSE, then terminate after a grace).
 * abort-file: terminate the target and its job at once (cancellation).
 * heartbeat-file: the host rewrites it several times a second. If its content
 * does not change for HEARTBEAT_STALE_MS (measured on a monotonic clock from
 * the last observed change) the host is presumed dead and the target is
 * terminated, including during startup and the close grace.
 *
 * Status file (newline-delimited JSON, flushed after every line):
 *   {"event":"started","pid":N}
 *   {"event":"window","display":N,"width":W,"height":H,"focused":B,"minimized":B}
 *   {"event":"exit","code":N,"forced":B}
 *   {"event":"error","message":"..."}
 *
 * Exit codes: 0 target ran and exit was reported, 2 bad usage / startup
 * failure (an "error" event is written when the status file is available),
 * 3 aborted or host heartbeat lost (the target was terminated).
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>

#define POLL_MS 100
#define PLACE_MS 250
#define REPORT_MS 500
#define GRACE_MS 10000
#define REPOST_MS 2000
#define MAX_MOVES_PER_WINDOW 10
#define HEARTBEAT_STALE_MS 1500

static HANDLE g_status = INVALID_HANDLE_VALUE;

static void put_line(const char *s)
{
	DWORD n;
	if (g_status == INVALID_HANDLE_VALUE)
		return;
	WriteFile(g_status, s, (DWORD)strlen(s), &n, NULL);
	WriteFile(g_status, "\n", 1, &n, NULL);
	FlushFileBuffers(g_status);
}

static void emit_error(const wchar_t *msg, DWORD code)
{
	char u8[512], esc[1100], line[1300];
	size_t o = 0;
	wchar_t full[300];
	int n;
	if (code)
		_snwprintf(full, 300, L"%ls (error %lu)", msg, (unsigned long)code);
	else
		_snwprintf(full, 300, L"%ls", msg);
	full[299] = 0;
	n = WideCharToMultiByte(CP_UTF8, 0, full, -1, u8, (int)sizeof u8 - 1, NULL, NULL);
	if (n <= 0)
		u8[0] = 0;
	u8[sizeof u8 - 1] = 0;
	for (const unsigned char *p = (const unsigned char *)u8; *p && o < sizeof esc - 8; p++) {
		if (*p == '"' || *p == '\\') {
			esc[o++] = '\\';
			esc[o++] = (char)*p;
		} else if (*p < 0x20) {
			o += (size_t)snprintf(esc + o, 7, "\\u%04x", *p);
		} else {
			esc[o++] = (char)*p;
		}
	}
	esc[o] = 0;
	snprintf(line, sizeof line, "{\"event\":\"error\",\"message\":\"%s\"}", esc);
	put_line(line);
}

/* Skip one command-line token using CommandLineToArgvW quoting rules. */
static const wchar_t *skip_token(const wchar_t *p)
{
	int inq = 0;
	while (*p == L' ' || *p == L'\t')
		p++;
	while (*p && (inq || (*p != L' ' && *p != L'\t'))) {
		if (*p == L'\\') {
			const wchar_t *q = p;
			while (*q == L'\\')
				q++;
			if (*q == L'"') {
				size_t bs = (size_t)(q - p);
				p = q;
				if (bs % 2 == 0) {
					inq = !inq;
				}
				p++;
				continue;
			}
			p = q;
			continue;
		}
		if (*p == L'"')
			inq = !inq;
		p++;
	}
	while (*p == L' ' || *p == L'\t')
		p++;
	return p;
}

/* ---- window discovery --------------------------------------------------- */

struct find_ctx {
	DWORD pid;
	HWND best;
	long long best_area;
};

static BOOL CALLBACK find_cb(HWND h, LPARAM lp)
{
	struct find_ctx *c = (struct find_ctx *)lp;
	DWORD pid = 0;
	RECT r;
	long long area;
	GetWindowThreadProcessId(h, &pid);
	if (pid != c->pid || !IsWindowVisible(h) || GetWindow(h, GW_OWNER))
		return TRUE;
	if (GetWindowLongW(h, GWL_EXSTYLE) & WS_EX_TOOLWINDOW)
		return TRUE;
	if (!GetWindowRect(h, &r))
		return TRUE;
	/* Minimized windows score lowest but are still reportable. */
	area = IsIconic(h) ? 0 : (long long)(r.right - r.left) * (r.bottom - r.top);
	if (!c->best || area > c->best_area) {
		c->best = h;
		c->best_area = area;
	}
	return TRUE;
}

static HWND find_main_window(DWORD pid)
{
	struct find_ctx c = {pid, NULL, -1};
	EnumWindows(find_cb, (LPARAM)&c);
	return c.best;
}

static void request_close(DWORD pid)
{
	HWND h = find_main_window(pid);
	if (h)
		PostMessageW(h, WM_CLOSE, 0, 0);
}

/* ---- display lookup ----------------------------------------------------- */

struct mon_ctx {
	const wchar_t *name;
	RECT work;
	int found;
};

static BOOL CALLBACK mon_cb(HMONITOR m, HDC dc, LPRECT rc, LPARAM lp)
{
	struct mon_ctx *c = (struct mon_ctx *)lp;
	MONITORINFOEXW mi;
	(void)dc;
	(void)rc;
	memset(&mi, 0, sizeof mi);
	mi.cbSize = sizeof mi;
	if (GetMonitorInfoW(m, (MONITORINFO *)&mi) && _wcsicmp(mi.szDevice, c->name) == 0) {
		c->work = mi.rcWork;
		c->found = 1;
		return FALSE;
	}
	return TRUE;
}

/* Returns 1 and fills work if the display is attached and has a work area. */
static int lookup_display(int number, RECT *work)
{
	wchar_t name[32];
	DISPLAY_DEVICEW dd;
	struct mon_ctx c;
	int attached = 0;
	_snwprintf(name, 32, L"\\\\.\\DISPLAY%d", number);
	for (DWORD i = 0;; i++) {
		memset(&dd, 0, sizeof dd);
		dd.cb = sizeof dd;
		if (!EnumDisplayDevicesW(NULL, i, &dd, 0))
			break;
		if (_wcsicmp(dd.DeviceName, name) == 0) {
			attached = (dd.StateFlags & DISPLAY_DEVICE_ATTACHED_TO_DESKTOP) != 0;
			break;
		}
	}
	if (!attached)
		return 0;
	c.name = name;
	c.found = 0;
	EnumDisplayMonitors(NULL, NULL, mon_cb, (LPARAM)&c);
	if (c.found) {
		*work = c.work;
		return 1;
	}
	{
		DEVMODEW dm;
		memset(&dm, 0, sizeof dm);
		dm.dmSize = sizeof dm;
		if (!EnumDisplaySettingsW(name, ENUM_CURRENT_SETTINGS, &dm))
			return 0;
		work->left = dm.dmPosition.x;
		work->top = dm.dmPosition.y;
		work->right = work->left + (LONG)dm.dmPelsWidth;
		work->bottom = work->top + (LONG)dm.dmPelsHeight;
		return dm.dmPelsWidth && dm.dmPelsHeight;
	}
}

static int window_display(HWND h)
{
	HMONITOR m = MonitorFromWindow(h, MONITOR_DEFAULTTONEAREST);
	MONITORINFOEXW mi;
	int n = 0;
	memset(&mi, 0, sizeof mi);
	mi.cbSize = sizeof mi;
	if (m && GetMonitorInfoW(m, (MONITORINFO *)&mi) &&
	    swscanf(mi.szDevice, L"\\\\.\\DISPLAY%d", &n) == 1 && n > 0)
		return n;
	return 0;
}

/* ---- placement / reporting ---------------------------------------------- */

static void place_window(HWND h, const RECT *work, int *moves)
{
	RECT r;
	LONG w, ht, x, y;
	if (IsIconic(h) || !GetWindowRect(h, &r))
		return;
	w = r.right - r.left;
	ht = r.bottom - r.top;
	x = work->left + ((work->right - work->left) - w) / 2;
	y = work->top + ((work->bottom - work->top) - ht) / 2;
	if (w > work->right - work->left)
		x = work->left;
	if (ht > work->bottom - work->top)
		y = work->top;
	if (labs(x - r.left) <= 1 && labs(y - r.top) <= 1)
		return;
	if (*moves >= MAX_MOVES_PER_WINDOW)
		return; /* the game keeps relocating itself; stop fighting it */
	(*moves)++;
	SetWindowPos(h, NULL, x, y, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
}

static void report_window(HWND h, DWORD pid)
{
	RECT c;
	DWORD fpid = 0;
	HWND fg = GetForegroundWindow();
	char line[256];
	if (!GetClientRect(h, &c))
		return;
	if (fg)
		GetWindowThreadProcessId(fg, &fpid);
	snprintf(line, sizeof line,
	         "{\"event\":\"window\",\"display\":%d,\"width\":%ld,\"height\":%ld,"
	         "\"focused\":%s,\"minimized\":%s}",
	         window_display(h), (long)(c.right - c.left), (long)(c.bottom - c.top),
	         (fg && fpid == pid) ? "true" : "false", IsIconic(h) ? "true" : "false");
	put_line(line);
}

/* ---- main ---------------------------------------------------------------- */

static int file_exists(const wchar_t *p)
{
	return GetFileAttributesW(p) != INVALID_FILE_ATTRIBUTES;
}

static char g_beat[32];
static DWORD g_beat_len;
static ULONGLONG g_beat_change;

/* Returns 1 if the heartbeat file was readable and non-empty. A changed
 * value restarts the staleness clock. */
static int read_heartbeat(const wchar_t *path, ULONGLONG now)
{
	char buf[sizeof g_beat];
	DWORD n = 0;
	HANDLE h = CreateFileW(path, GENERIC_READ,
	                       FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
	                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
	if (h == INVALID_HANDLE_VALUE)
		return 0;
	if (!ReadFile(h, buf, sizeof buf, &n, NULL))
		n = 0;
	CloseHandle(h);
	if (!n)
		return 0;
	if (n != g_beat_len || memcmp(buf, g_beat, n) != 0) {
		memcpy(g_beat, buf, n);
		g_beat_len = n;
		g_beat_change = now;
	}
	return 1;
}

/* 0 keep running, 1 abort requested, 2 host heartbeat stale. */
static int stop_reason(const wchar_t *abort_file, const wchar_t *beat_file, ULONGLONG now)
{
	if (file_exists(abort_file))
		return 1;
	read_heartbeat(beat_file, now);
	return now - g_beat_change >= HEARTBEAT_STALE_MS ? 2 : 0;
}

/* Kill only the process this controller created and its job. */
static int kill_target(HANDLE job, HANDLE process, int reason)
{
	char line[128];
	DWORD code = 1;
	if (job)
		TerminateJobObject(job, 1);
	TerminateProcess(process, 1);
	WaitForSingleObject(process, 2000);
	GetExitCodeProcess(process, &code);
	snprintf(line, sizeof line, "{\"event\":\"aborted\",\"reason\":\"%s\"}",
	         reason == 1 ? "abort" : "heartbeat");
	put_line(line);
	snprintf(line, sizeof line, "{\"event\":\"exit\",\"code\":%lu,\"forced\":true}",
	         (unsigned long)code);
	put_line(line);
	return 3;
}

int wmain(int argc, wchar_t **argv)
{
	const wchar_t *p;
	wchar_t *cmd = NULL, *cwd = NULL, *end = NULL;
	wchar_t *slash;
	int display, reason;
	unsigned long timeout_s;
	RECT work;
	STARTUPINFOW si;
	PROCESS_INFORMATION pi;
	HANDLE job;
	DWORD pid, code = 0;
	ULONGLONG t0, now, last_place = 0, last_report = 0, close_at = 0, last_post = 0;
	int closing = 0, forced = 0, moves = 0;
	HWND cur = NULL;
	size_t len;
	char line[128];

	if (argc < 9 || wcscmp(argv[7], L"--") != 0) {
		fputs("usage: bench_window.exe <status-file> <stop-file> <abort-file> "
		      "<heartbeat-file> "
		      "<display> <timeout-s> -- <exe> [args...]\n",
		      stderr);
		return 2;
	}
	g_status = CreateFileW(argv[1], GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
	                       CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
	if (g_status == INVALID_HANDLE_VALUE) {
		fputs("cannot open status file\n", stderr);
		return 2;
	}
	display = (int)wcstol(argv[5], &end, 10);
	if (!*argv[5] || *end || display < 1 || display > 64) {
		emit_error(L"invalid display number", 0);
		return 2;
	}
	timeout_s = wcstoul(argv[6], &end, 10);
	if (!*argv[6] || *end || timeout_s < 1 || timeout_s > 86400) {
		emit_error(L"invalid hard timeout", 0);
		return 2;
	}
	if (!argv[8][0]) {
		emit_error(L"empty target path", 0);
		return 2;
	}

	g_beat_change = GetTickCount64();
	if (!read_heartbeat(argv[4], g_beat_change)) {
		emit_error(L"host heartbeat is missing", 0);
		return 2;
	}
	reason = stop_reason(argv[3], argv[4], GetTickCount64());
	if (reason) {
		put_line(reason == 1 ? "{\"event\":\"aborted\",\"reason\":\"abort\"}"
		                     : "{\"event\":\"aborted\",\"reason\":\"heartbeat\"}");
		return 3;
	}

	SetProcessDPIAware(); /* real pixel coordinates */

	if (!lookup_display(display, &work)) {
		emit_error(L"requested display is not connected", 0);
		return 2;
	}

	/* Raw target command line: everything after the 8th token ("--"). */
	p = GetCommandLineW();
	for (int i = 0; i < 8; i++)
		p = skip_token(p);
	len = wcslen(p);
	cmd = (wchar_t *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, (len + 1) * sizeof(wchar_t));
	cwd = (wchar_t *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY,
	                           (wcslen(argv[8]) + 1) * sizeof(wchar_t));
	if (!cmd || !cwd) {
		emit_error(L"out of memory", 0);
		return 2;
	}
	wcscpy(cmd, p);
	wcscpy(cwd, argv[8]);
	slash = wcsrchr(cwd, L'\\');
	if (!slash)
		slash = wcsrchr(cwd, L'/');
	if (slash && slash != cwd)
		*slash = 0;
	else {
		HeapFree(GetProcessHeap(), 0, cwd);
		cwd = NULL;
	}

	/* Kill-on-close job so the target cannot outlive a crashed controller. */
	job = CreateJobObjectW(NULL, NULL);
	if (job) {
		JOBOBJECT_EXTENDED_LIMIT_INFORMATION ji;
		memset(&ji, 0, sizeof ji);
		ji.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
		if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &ji,
		                             sizeof ji)) {
			CloseHandle(job);
			job = NULL;
		}
	}

	memset(&si, 0, sizeof si);
	si.cb = sizeof si;
	memset(&pi, 0, sizeof pi);
	reason = stop_reason(argv[3], argv[4], GetTickCount64());
	if (reason) {
		put_line(reason == 1 ? "{\"event\":\"aborted\",\"reason\":\"abort\"}"
		                     : "{\"event\":\"aborted\",\"reason\":\"heartbeat\"}");
		return 3;
	}
	if (!CreateProcessW(argv[8], cmd, NULL, NULL, FALSE,
	                    CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT, NULL, cwd, &si, &pi)) {
		emit_error(L"cannot start target", GetLastError());
		return 2;
	}
	if (!job || !AssignProcessToJobObject(job, pi.hProcess) ||
	    ResumeThread(pi.hThread) == (DWORD)-1) {
		emit_error(L"cannot supervise target", GetLastError());
		TerminateProcess(pi.hProcess, 1);
		return 2;
	}
	CloseHandle(pi.hThread);
	pid = pi.dwProcessId;

	snprintf(line, sizeof line, "{\"event\":\"started\",\"pid\":%lu}", (unsigned long)pid);
	put_line(line);

	t0 = GetTickCount64();
	for (;;) {
		DWORD w = WaitForSingleObject(pi.hProcess, POLL_MS);
		now = GetTickCount64();
		if (w == WAIT_OBJECT_0)
			break;
		reason = stop_reason(argv[3], argv[4], now);
		if (reason) {
			int rc = kill_target(job, pi.hProcess, reason);
			CloseHandle(pi.hProcess);
			return rc;
		}

		if (!closing &&
		    (file_exists(argv[2]) || now - t0 >= (ULONGLONG)timeout_s * 1000ULL)) {
			closing = 1;
			close_at = now;
			last_post = now;
			request_close(pid);
		}
		if (closing) {
			if (now - close_at >= GRACE_MS) {
				TerminateProcess(pi.hProcess, 1);
				forced = 1;
				WaitForSingleObject(pi.hProcess, 5000);
				break;
			}
			if (now - last_post >= REPOST_MS) {
				last_post = now;
				request_close(pid);
			}
			continue;
		}

		if (now - last_place >= PLACE_MS) {
			HWND h = find_main_window(pid);
			last_place = now;
			if (h != cur) {
				cur = h; /* new or recreated window: fresh move budget */
				moves = 0;
			}
			if (h) {
				int before = moves;
				lookup_display(display, &work); /* tolerate work-area changes */
				place_window(h, &work, &moves);
				if (moves != before || now - last_report >= REPORT_MS) {
					last_report = now;
					report_window(h, pid);
				}
			}
		}
	}

	GetExitCodeProcess(pi.hProcess, &code);
	snprintf(line, sizeof line, "{\"event\":\"exit\",\"code\":%lu,\"forced\":%s}",
	         (unsigned long)code, forced ? "true" : "false");
	put_line(line);
	CloseHandle(pi.hProcess);
	return 0; /* job handle closes on exit, reaping any stray descendants */
}
