/*
 * macnv: tinygpu_select.h
 *
 * NVIDIA-safe PCI device selector and TinyGPU.app protocol probe.
 * Testable offline over an AF_UNIX socketpair.
 */
#ifndef MACNV_TINYGPU_SELECT_H
#define MACNV_TINYGPU_SELECT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MACNV_PCI_VENDOR_NVIDIA	   0x10deu
#define MACNV_TINYGPU_MAX_DEVICES 16u

/* TinyGPU.app server wire protocol */
enum tinygpu_cmd {
	CMD_PROBE	  = 0,
	CMD_MAP_BAR	  = 1,
	CMD_MAP_SYSMEM_FD = 2,
	CMD_CFG_READ	  = 3,
	CMD_CFG_WRITE	  = 4,
	CMD_RESET	  = 5,
	CMD_MMIO_READ	  = 6,
	CMD_MMIO_WRITE	  = 7,
	CMD_MAP_SYSMEM	  = 8,
	CMD_SYSMEM_READ	  = 9,
	CMD_SYSMEM_WRITE  = 10,
	CMD_RESIZE_BAR	  = 11,
	CMD_PING	  = 12,
};

typedef struct __attribute__((packed)) {
	uint8_t cmd;
	uint32_t dev_id;
	uint32_t bar;
	uint64_t arg0;
	uint64_t arg1;
	uint64_t arg2;
} tgpu_req_t;

typedef struct __attribute__((packed)) {
	uint8_t status;
	uint64_t resp0;
	uint64_t resp1;
} tgpu_resp_t;

_Static_assert(sizeof(tgpu_req_t) == 33, "request is 33 packed bytes");
_Static_assert(sizeof(tgpu_resp_t) == 17, "response is 17 packed bytes");

enum macnv_device_match_kind {
	MACNV_DEV_MATCH_AUTO   = 0,
	MACNV_DEV_MATCH_INDEX  = 1,
	MACNV_DEV_MATCH_PCI_ID = 2,
};

struct macnv_device_selector {
	enum macnv_device_match_kind kind;
	uint32_t dev_index; /* valid when kind == MACNV_DEV_MATCH_INDEX */
	uint16_t device_id; /* valid when kind == MACNV_DEV_MATCH_PCI_ID */
};

struct macnv_tinygpu_selected {
	uint32_t dev_id;
	uint16_t vendor_id;
	uint16_t device_id;
	uint32_t class_code; /* 24-bit PCI class code (base << 16 | sub << 8 | prog-if) */
	uint8_t revision_id;
	bool multi_device_server;
	uint32_t probed_count;
};

/*
 * Parse "--device" / "$MACNV_DEVICE" syntax:
 *   NULL / "" / "auto" -> MACNV_DEV_MATCH_AUTO
 *   "index:<N>"        -> MACNV_DEV_MATCH_INDEX (0 <= N < MACNV_TINYGPU_MAX_DEVICES)
 *   "pci:10de:<XXXX>"  -> MACNV_DEV_MATCH_PCI_ID (4-hex NVIDIA device ID)
 * Returns 0 on success or -EINVAL on malformed / non-NVIDIA vendor input.
 */
int macnv_parse_device_selector(const char *spec, struct macnv_device_selector *out);

/*
 * Probe the TinyGPU server on sock_fd and select a matching NVIDIA (0x10de)
 * display/compute GPU (PCI base class 0x03).
 *
 * Selection is read-only: it issues CMD_PROBE and CMD_CFG_READ only and never
 * CMD_RESET or CMD_MAP_BAR.
 *
 * Supports multi-device servers (CMD_PROBE succeeds with a count of 2 or more)
 * and legacy single-device servers (CMD_PROBE reports a count of 0 or 1, or
 * fails without a device list); in the legacy case device 0 is inspected.
 *
 * Returns 0 on success, -ENODEV if no matching NVIDIA GPU is attached, -EIO on
 * socket transport failure, or -EINVAL for bad arguments.
 */
int macnv_tinygpu_select_fd(int sock_fd, const struct macnv_device_selector *sel,
			    struct macnv_tinygpu_selected *out);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_TINYGPU_SELECT_H */
