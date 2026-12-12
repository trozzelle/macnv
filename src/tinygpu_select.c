/*
 * macnv: tinygpu_select.c
 *
 * NVIDIA-safe multi-device selector over TinyGPU.app's Unix socket protocol.
 */
#include "tinygpu_select.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

/* Longest error message a server may attach to a failed reply. */
#define MAX_ERROR_LEN 4096u

static int send_all_fd(int fd, const void *buf, size_t len)
{
	const uint8_t *p = (const uint8_t *)buf;

	for (size_t off = 0; off < len;) {
		ssize_t n = send(fd, p + off, len - off, MSG_NOSIGNAL);
		if (n <= 0) {
			if (n < 0 && errno == EINTR)
				continue;
			return -EIO;
		}
		off += (size_t)n;
	}
	return 0;
}

static int recv_all_fd(int fd, void *buf, size_t len)
{
	uint8_t *p = (uint8_t *)buf;

	for (size_t off = 0; off < len;) {
		ssize_t n = recv(fd, p + off, len - off, 0);
		if (n <= 0) {
			if (n < 0 && errno == EINTR)
				continue;
			return -EIO;
		}
		off += (size_t)n;
	}
	return 0;
}

static int raw_rpc(int fd, const tgpu_req_t *req, tgpu_resp_t *resp)
{
	if (send_all_fd(fd, req, sizeof(*req)) != 0)
		return -EIO;
	if (recv_all_fd(fd, resp, sizeof(*resp)) != 0)
		return -EIO;
	return 0;
}

/*
 * A failed reply is followed by resp0 bytes of message. Consume all of it so the
 * stream stays in step; keep up to cap - 1 bytes in msg (NUL-terminated).
 */
static int take_error_message(int fd, uint64_t len, char *msg, size_t cap)
{
	size_t total, keep;
	char drain[256];

	msg[0] = '\0';
	if (len > MAX_ERROR_LEN)
		return -EIO;
	total = (size_t)len;
	keep = total < cap - 1u ? total : cap - 1u;
	if (keep && recv_all_fd(fd, msg, keep) != 0)
		return -EIO;
	msg[keep] = '\0';
	for (size_t rem = total - keep; rem > 0;) {
		size_t chunk = rem > sizeof(drain) ? sizeof(drain) : rem;

		if (recv_all_fd(fd, drain, chunk) != 0)
			return -EIO;
		rem -= chunk;
	}
	return 0;
}

static int read_cfg32(int fd, uint32_t dev_id, uint64_t offset, uint32_t *out)
{
	tgpu_req_t req = {
		.cmd = CMD_CFG_READ,
		.dev_id = dev_id,
		.arg0 = offset,
		.arg1 = 4,
	};
	tgpu_resp_t resp = {0};
	char msg[64];
	int rc = raw_rpc(fd, &req, &resp);

	if (rc != 0)
		return rc;
	if (resp.status != 0) {
		if (take_error_message(fd, resp.resp0, msg, sizeof(msg)) != 0)
			return -EIO;
		return -ENODEV;
	}
	*out = (uint32_t)resp.resp0;
	return 0;
}

static bool parse_hex_u16(const char *s, size_t len, uint16_t *out)
{
	uint32_t val = 0;

	if (len != 4u)
		return false;
	for (size_t i = 0; i < 4u; i++) {
		unsigned char c = (unsigned char)s[i];
		uint32_t nib;

		if (c >= '0' && c <= '9')
			nib = (uint32_t)(c - '0');
		else if (c >= 'a' && c <= 'f')
			nib = 10u + (uint32_t)(c - 'a');
		else if (c >= 'A' && c <= 'F')
			nib = 10u + (uint32_t)(c - 'A');
		else
			return false;
		val = (val << 4) | nib;
	}
	*out = (uint16_t)val;
	return true;
}

int macnv_parse_device_selector(const char *spec, struct macnv_device_selector *out)
{
	if (!out)
		return -EINVAL;
	memset(out, 0, sizeof(*out));
	if (!spec || spec[0] == '\0' || strcmp(spec, "auto") == 0) {
		out->kind = MACNV_DEV_MATCH_AUTO;
		return 0;
	}

	if (strncmp(spec, "index:", 6) == 0) {
		const char *p = spec + 6;
		char *end = NULL;
		unsigned long idx;

		if (!isdigit((unsigned char)p[0]))
			return -EINVAL;
		errno = 0;
		idx = strtoul(p, &end, 10);
		if (errno != 0 || !end || *end != '\0' || idx >= MACNV_TINYGPU_MAX_DEVICES)
			return -EINVAL;
		out->kind = MACNV_DEV_MATCH_INDEX;
		out->dev_index = (uint32_t)idx;
		return 0;
	}

	if (strncmp(spec, "pci:", 4) == 0) {
		const char *p = spec + 4;
		uint16_t vendor = 0, dev = 0;

		if (strlen(p) != 9u || p[4] != ':')
			return -EINVAL;
		if (!parse_hex_u16(p, 4u, &vendor) || !parse_hex_u16(p + 5, 4u, &dev))
			return -EINVAL;
		if (vendor != MACNV_PCI_VENDOR_NVIDIA || dev == 0u)
			return -EINVAL;
		out->kind = MACNV_DEV_MATCH_PCI_ID;
		out->device_id = dev;
		return 0;
	}

	return -EINVAL;
}

static bool is_nvidia_gpu_class(uint16_t vendor_id, uint32_t class_code)
{
	if (vendor_id != MACNV_PCI_VENDOR_NVIDIA)
		return false;
	/* PCI base class 0x03 = Display Controller (0x0300 VGA, 0x0302 3D, 0x0380 other) */
	return ((class_code >> 16) & 0xFFu) == 0x03u;
}

/*
 * Learn how many device slots to inspect. Legacy single-device servers answer
 * CMD_PROBE with a count of 0 or 1, or with a failure that carries no message;
 * in those cases slot 0 is inspected read-only. A failure with a message means
 * the server could not open any device.
 */
static int probe_count(int sock_fd, uint32_t *count, bool *multi_dev)
{
	tgpu_req_t req = {.cmd = CMD_PROBE};
	tgpu_resp_t resp = {0};
	int rc = raw_rpc(sock_fd, &req, &resp);

	if (rc != 0)
		return rc;

	*count = 1u;
	*multi_dev = false;
	if (resp.status == 0) {
		if (resp.resp0 > 1u) {
			*count = resp.resp0 > MACNV_TINYGPU_MAX_DEVICES ? MACNV_TINYGPU_MAX_DEVICES
			                                                : (uint32_t)resp.resp0;
			*multi_dev = true;
		}
		return 0;
	}
	if (resp.resp0 > 0) {
		char msg[513];

		if (take_error_message(sock_fd, resp.resp0, msg, sizeof(msg)) != 0)
			return -EIO;
		fprintf(stderr, "[macnv] TinyGPU server error: %s\n", msg);
		return -ENODEV;
	}
	return 0;
}

int macnv_tinygpu_select_fd(int sock_fd, const struct macnv_device_selector *sel,
                            struct macnv_tinygpu_selected *out)
{
	struct macnv_device_selector effective = {.kind = MACNV_DEV_MATCH_AUTO};
	struct {
		uint16_t vendor_id;
		uint16_t device_id;
		uint32_t class_code;
		uint8_t revision_id;
		bool valid;
	} found[MACNV_TINYGPU_MAX_DEVICES];
	uint32_t count = 0;
	bool multi_dev = false;
	int rc;

	if (sock_fd < 0 || !out)
		return -EINVAL;
	memset(out, 0, sizeof(*out));
	if (sel)
		effective = *sel;

	rc = probe_count(sock_fd, &count, &multi_dev);
	if (rc != 0)
		return rc;

	memset(found, 0, sizeof(found));
	for (uint32_t i = 0; i < count; i++) {
		uint32_t id_reg = 0, class_reg = 0;

		rc = read_cfg32(sock_fd, i, 0x00, &id_reg);
		if (rc == -EIO)
			return -EIO;
		if (rc != 0)
			continue;
		rc = read_cfg32(sock_fd, i, 0x08, &class_reg);
		if (rc == -EIO)
			return -EIO;
		if (rc != 0)
			continue;

		found[i].vendor_id = (uint16_t)(id_reg & 0xFFFFu);
		found[i].device_id = (uint16_t)(id_reg >> 16);
		found[i].revision_id = (uint8_t)(class_reg & 0xFFu);
		found[i].class_code = class_reg >> 8;
		found[i].valid = true;
	}

	for (uint32_t i = 0; i < count; i++) {
		if (!found[i].valid)
			continue;
		if (effective.kind == MACNV_DEV_MATCH_INDEX && i != effective.dev_index)
			continue;
		if (!is_nvidia_gpu_class(found[i].vendor_id, found[i].class_code))
			continue;
		if (effective.kind == MACNV_DEV_MATCH_PCI_ID &&
		    found[i].device_id != effective.device_id)
			continue;

		out->dev_id = i;
		out->vendor_id = found[i].vendor_id;
		out->device_id = found[i].device_id;
		out->class_code = found[i].class_code;
		out->revision_id = found[i].revision_id;
		out->multi_device_server = multi_dev;
		out->probed_count = count;
		return 0;
	}

	fprintf(stderr,
	        "[macnv] No matching NVIDIA GPU (vendor 0x10de, display/compute class 0x03) found "
	        "(probed %u device(s), read-only):\n",
	        count);
	for (uint32_t i = 0; i < count; i++) {
		if (!found[i].valid)
			continue;
		fprintf(stderr, "  dev_id=%u: PCI %04x:%04x rev 0x%02x class 0x%06x\n", i,
		        found[i].vendor_id, found[i].device_id, found[i].revision_id,
		        found[i].class_code);
	}
	return -ENODEV;
}
