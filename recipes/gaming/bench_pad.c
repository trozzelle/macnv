/* Virtual XInput gamepad for the private offline benchmark copy only. No
 * desktop input: the game polls this state through its XInputDevice plugin.
 * One writer per field: the host publishes a timed command by changing seq;
 * the game acknowledges it after returning the sticks to their neutral state. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <xinput.h>

struct control {
	LONG seq, duration_ms;
	SHORT x, y, rx, ry;
	LONG polls, completed, active_polls, elapsed_ms;
};
_Static_assert(sizeof(struct control) == 32, "pad file layout");

static volatile struct control *pad;
static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
static SRWLOCK lock = SRWLOCK_INIT;

static BOOL CALLBACK connect_pad(PINIT_ONCE init, void *arg, void **context)
{
	(void)init;
	(void)arg;
	(void)context;
	HANDLE f = CreateFileW(L"C:\\macnv-control\\pad.bin", GENERIC_READ | GENERIC_WRITE,
	                       FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
	if (f == INVALID_HANDLE_VALUE)
		return FALSE;
	HANDLE map = CreateFileMappingW(f, NULL, PAGE_READWRITE, 0, sizeof(*pad), NULL);
	CloseHandle(f);
	if (!map)
		return FALSE;
	pad = MapViewOfFile(map, FILE_MAP_WRITE, 0, 0, sizeof(*pad));
	CloseHandle(map);
	return pad != NULL;
}

__declspec(dllexport) DWORD WINAPI XInputGetState(DWORD index, XINPUT_STATE *state)
{
	static LONG seq;
	static ULONGLONG start;
	if (index != 0 || !InitOnceExecuteOnce(&once, connect_pad, NULL, NULL))
		return ERROR_DEVICE_NOT_CONNECTED;
	if (!state)
		return ERROR_BAD_ARGUMENTS;
	AcquireSRWLockExclusive(&lock);
	ZeroMemory(state, sizeof(*state));
	ULONGLONG now = GetTickCount64();
	LONG current = pad->seq;
	MemoryBarrier();
	if (current != seq) {
		seq = current;
		start = now;
		pad->active_polls = 0;
	}
	if (seq != pad->completed) {
		if (now - start < (DWORD)pad->duration_ms) {
			state->Gamepad.sThumbLX = pad->x;
			state->Gamepad.sThumbLY = pad->y;
			state->Gamepad.sThumbRX = pad->rx;
			state->Gamepad.sThumbRY = pad->ry;
			++pad->active_polls;
		} else {
			pad->elapsed_ms = (LONG)(now - start);
			MemoryBarrier();
			pad->completed = seq;
		}
	}
	state->dwPacketNumber = (DWORD)++pad->polls;
	ReleaseSRWLockExclusive(&lock);
	return ERROR_SUCCESS;
}

/* There is deliberately no physical device to vibrate. */
__declspec(dllexport) DWORD WINAPI XInputSetState(DWORD index, XINPUT_VIBRATION *vibration)
{
	(void)vibration;
	return index == 0 ? ERROR_SUCCESS : ERROR_DEVICE_NOT_CONNECTED;
}
