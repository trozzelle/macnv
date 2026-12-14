/*
 * libFuzzer harness for the macnv wire protocol.
 *
 * Input layout:
 *   byte 0     mode selector (bit 0: stream mode; else bit 1: Vulkan mode; else bundle mode)
 *   stream mode:  byte 1 = number of fds (0..20) attached to the first byte of the stream,
 *                 remaining bytes = raw stream fed to macnv_wire_recv() until it fails
 *   bundle mode:  byte 1 = nfds, remaining bytes = buffer for macnv_wire_unpack_slab_bundle();
 *                 a successful unpack must survive a pack/unpack round trip
 *   Vulkan mode:  byte 1 % 3 picks the VK_VM_BIND, VK_EXEC or VK_SYNC_WAIT parser, remaining
 *                 bytes = payload; whatever is accepted must survive a pack/parse round trip
 *
 * Build with:  cc -std=c11 -g -fsanitize=fuzzer,address,undefined -Iinclude \
 *                 tests/fuzz/fuzz_wire.c src/macnv_wire.c
 * Without libFuzzer, -DMACNV_FUZZ_STANDALONE adds a main() that replays the files named on the
 * command line.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv/wire.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#define FUZZ_MAX_ATTACH_FDS 20u
/* Keeps a whole input inside the socket buffer so the harness never needs a second thread. */
#define FUZZ_MAX_STREAM_BYTES 4096u

static void fuzz_stream(const uint8_t *data, size_t size)
{
	if (size < 1)
		return;
	uint32_t want_fds = data[0] % (FUZZ_MAX_ATTACH_FDS + 1u);
	data++;
	size--;
	if (size > FUZZ_MAX_STREAM_BYTES)
		size = FUZZ_MAX_STREAM_BYTES;

	int sv[2];
	if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
		return;
	(void)fcntl(sv[0], F_SETFL, fcntl(sv[0], F_GETFL, 0) | O_NONBLOCK);

	int fds[FUZZ_MAX_ATTACH_FDS];
	uint32_t nfds = 0;
	for (; nfds < want_fds; nfds++) {
		fds[nfds] = open("/dev/null", O_RDONLY);
		if (fds[nfds] < 0)
			break;
	}

	if (size > 0) {
		struct iovec iov = {.iov_base = (void *)(uintptr_t)data, .iov_len = size};
		union {
			struct cmsghdr align;
			uint8_t buf[CMSG_SPACE(sizeof(int) * FUZZ_MAX_ATTACH_FDS)];
		} cbuf;
		struct msghdr msg;
		memset(&msg, 0, sizeof(msg));
		msg.msg_iov = &iov;
		msg.msg_iovlen = 1;
		if (nfds > 0) {
			memset(&cbuf, 0, sizeof(cbuf));
			msg.msg_control = cbuf.buf;
			msg.msg_controllen = (socklen_t)CMSG_SPACE(sizeof(int) * nfds);
			struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
			cm->cmsg_level = SOL_SOCKET;
			cm->cmsg_type = SCM_RIGHTS;
			cm->cmsg_len = (socklen_t)CMSG_LEN(sizeof(int) * nfds);
			memcpy(CMSG_DATA(cm), fds, sizeof(int) * nfds);
		}
		(void)sendmsg(sv[0], &msg, 0);
	}
	for (uint32_t i = 0; i < nfds; i++)
		close(fds[i]);
	close(sv[0]); /* EOF terminates the stream */

	for (;;) {
		struct macnv_msg_hdr h;
		uint8_t *payload = NULL;
		int rfds[MACNV_MAX_WIRE_SLABS];
		uint32_t nf = 0;
		int rc = macnv_wire_recv(sv[1], &h, &payload, rfds, &nf, MACNV_MAX_WIRE_SLABS);
		if (rc != 0) {
			if (payload != NULL || nf != 0)
				abort(); /* failure must not hand out resources */
			break;
		}
		bool has_slab_fds = (h.flags & MACNV_FLAG_HAS_SLAB_FDS) != 0;
		bool has_raw_fds = (h.flags & MACNV_FLAG_HAS_FDS) != 0;
		if (nf > MACNV_MAX_WIRE_SLABS || (has_slab_fds && has_raw_fds) ||
		    ((has_slab_fds || has_raw_fds) != (nf > 0)))
			abort();
		if (has_slab_fds) {
			struct macnv_slab_desc descs[MACNV_MAX_WIRE_SLABS];
			const uint8_t *op = NULL;
			uint32_t op_len = 0;
			if (macnv_wire_unpack_slab_bundle(payload, h.payload_len, nf, descs,
			                                  MACNV_MAX_WIRE_SLABS, &op,
			                                  &op_len) == 0 &&
			    (op < payload || op_len > h.payload_len ||
			     op + op_len != payload + h.payload_len))
				abort();
		}
		for (uint32_t i = 0; i < nf; i++)
			close(rfds[i]);
		free(payload);
	}
	close(sv[1]);
}

static void fuzz_bundle(const uint8_t *data, size_t size)
{
	if (size < 1)
		return;
	uint32_t nfds = data[0] % (MACNV_MAX_WIRE_SLABS + 2u);
	data++;
	size--;
	if (size > MACNV_MAX_PAYLOAD_BYTES)
		size = MACNV_MAX_PAYLOAD_BYTES;

	struct macnv_slab_desc descs[MACNV_MAX_WIRE_SLABS];
	const uint8_t *op = NULL;
	uint32_t op_len = 0;
	if (macnv_wire_unpack_slab_bundle(data, (uint32_t)size, nfds, descs, MACNV_MAX_WIRE_SLABS,
	                                  &op, &op_len) != 0)
		return;
	if (nfds == 0 || nfds > MACNV_MAX_WIRE_SLABS || op < data || op_len > size ||
	    op + op_len != data + size)
		abort();

	uint8_t *buf = NULL;
	uint32_t len = 0;
	if (macnv_wire_pack_slab_bundle(descs, nfds, op, op_len, &buf, &len) != 0)
		abort(); /* anything unpack accepts must pack */
	if (len != size || memcmp(buf, data, size) != 0)
		abort();
	free(buf);
}

/*
 * Vulkan request parsers. Byte 0 picks VK_VM_BIND, VK_EXEC or VK_SYNC_WAIT; the rest is the
 * payload, copied to an aligned buffer as the daemon receives it. Whatever a parser accepts must
 * lie inside the payload, respect the limits and survive a pack/parse round trip byte for byte.
 */
static void fuzz_vk(const uint8_t *data, size_t size)
{
	if (size < 1)
		return;
	const unsigned which = data[0] % 3u;
	data++;
	size--;
	if (size > MACNV_MAX_PAYLOAD_BYTES)
		size = MACNV_MAX_PAYLOAD_BYTES;
	uint8_t *in = (uint8_t *)malloc(size ? size : 1u);
	if (!in)
		return;
	if (size)
		memcpy(in, data, size);
	const uint32_t len = (uint32_t)size;
	uint8_t *buf = NULL;
	uint32_t blen = 0;
	int rc = 0;

	if (which == 0) {
		struct macnv_vk_vm_bind_view v;
		if (macnv_wire_vk_parse_vm_bind(in, len, &v) == 0) {
			if (v.hdr.nops > MACNV_VK_MAX_BIND_OPS ||
			    v.hdr.nwaits > MACNV_VK_MAX_SYNC_OPS ||
			    v.hdr.nsignals > MACNV_VK_MAX_SYNC_OPS)
				abort();
			if ((v.ops && (const uint8_t *)(v.ops + v.hdr.nops) > in + len) ||
			    (v.signals &&
			     (const uint8_t *)(v.signals + v.hdr.nsignals) != in + len))
				abort();
			rc = macnv_wire_vk_pack_vm_bind(&v.hdr, v.ops, v.waits, v.signals, &buf,
			                                &blen);
			if (rc != 0 || blen != len || memcmp(buf, in, len) != 0)
				abort();
		}
	} else if (which == 1) {
		struct macnv_vk_exec_view v;
		if (macnv_wire_vk_parse_exec(in, len, &v) == 0) {
			if (v.hdr.npushes > MACNV_VK_MAX_PUSHES ||
			    v.hdr.nwaits > MACNV_VK_MAX_SYNC_OPS ||
			    v.hdr.nsignals > MACNV_VK_MAX_SYNC_OPS)
				abort();
			if ((v.pushes && (const uint8_t *)(v.pushes + v.hdr.npushes) > in + len) ||
			    (v.signals &&
			     (const uint8_t *)(v.signals + v.hdr.nsignals) != in + len))
				abort();
			rc = macnv_wire_vk_pack_exec(&v.hdr, v.pushes, v.waits, v.signals, &buf,
			                             &blen);
			if (rc != 0 || blen != len || memcmp(buf, in, len) != 0)
				abort();
		}
	} else {
		struct macnv_vk_sync_wait_view v;
		if (macnv_wire_vk_parse_sync_wait(in, len, &v) == 0) {
			if (v.hdr.count == 0 || v.hdr.count > MACNV_VK_MAX_WAIT_ENTRIES ||
			    (const uint8_t *)(v.entries + v.hdr.count) != in + len)
				abort();
			rc = macnv_wire_vk_pack_sync_wait(&v.hdr, v.entries, &buf, &blen);
			if (rc != 0 || blen != len || memcmp(buf, in, len) != 0)
				abort();
		}
	}
	free(buf);
	free(in);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

/* Byte 0: bit 0 set selects stream mode; otherwise bit 1 set selects the Vulkan parsers, clear
 * the slab bundle mode. */
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
	if (size < 1)
		return 0;
	if (data[0] & 1u)
		fuzz_stream(data + 1, size - 1);
	else if (data[0] & 2u)
		fuzz_vk(data + 1, size - 1);
	else
		fuzz_bundle(data + 1, size - 1);
	return 0;
}

#ifdef MACNV_FUZZ_STANDALONE
/* Valid Vulkan requests with random bytes flipped, so the parsers are reached past their header
 * checks even without libFuzzer's coverage guidance. */
static void smoke_vk(uint32_t *rng)
{
	uint8_t in[1 + 2 + 16 + 3 * 40 + 4 * 16];
	struct macnv_vk_bind_op ops[3] = {
		{.op = MACNV_VK_BIND_MAP, .bo_id = 1, .va = 1ull << 22, .range = 0x2000},
		{.op = MACNV_VK_BIND_UNMAP, .va = 1ull << 23, .range = 0x1000},
		{.op = MACNV_VK_BIND_MAP_SPARSE, .va = 1ull << 24, .range = 0x10000},
	};
	struct macnv_vk_sync_op syncs[4] = {{.sync_id = 1, .value = 1},
	                                    {.sync_id = 2},
	                                    {.sync_id = 3, .value = 9},
	                                    {.sync_id = 4}};
	struct macnv_vk_push pushes[2] = {{.va = 1ull << 22, .size_bytes = 8},
	                                  {.va = 1ull << 23, .size_bytes = 4, .flags = 1}};
	for (unsigned which = 0; which < 3; which++) {
		uint8_t *p = NULL;
		uint32_t n = 0;
		if (which == 0) {
			struct macnv_vk_vm_bind_req h = {
				.vm_id = 1, .nops = 3, .nwaits = 2, .nsignals = 2};
			(void)macnv_wire_vk_pack_vm_bind(&h, ops, syncs, syncs + 2, &p, &n);
		} else if (which == 1) {
			struct macnv_vk_exec_req h = {
				.chan_id = 1, .npushes = 2, .nwaits = 2, .nsignals = 2};
			(void)macnv_wire_vk_pack_exec(&h, pushes, syncs, syncs + 2, &p, &n);
		} else {
			struct macnv_vk_sync_wait_req h = {.count = 4, .flags = MACNV_VK_WAIT_ANY};
			(void)macnv_wire_vk_pack_sync_wait(&h, syncs, &p, &n);
		}
		if (!p || n + 2u > sizeof(in))
			abort();
		for (int iter = 0; iter < 256; iter++) {
			in[0] = 2u;
			in[1] = (uint8_t)which;
			memcpy(in + 2, p, n);
			size_t len = n + 2u;
			*rng = *rng * 1664525u + 1013904223u;
			if (iter > 0)
				in[2 + (*rng >> 8) % n] ^= (uint8_t)(1u << ((*rng >> 4) & 7u));
			if ((*rng & 0xfu) == 0)
				len -= (*rng >> 16) % n;
			(void)LLVMFuzzerTestOneInput(in, len);
		}
		free(p);
	}
}

int main(int argc, char **argv)
{
	int files_run = 0;
	for (int i = 1; i < argc; i++) {
		if (argv[i][0] == '-')
			continue; /* ignore libFuzzer flags (-max_total_time, -runs, etc.) */
		FILE *f = fopen(argv[i], "rb");
		if (!f) {
			perror(argv[i]);
			return 2;
		}
		uint8_t *buf = (uint8_t *)malloc(MACNV_MAX_PAYLOAD_BYTES + 4096u);
		size_t n = buf ? fread(buf, 1, MACNV_MAX_PAYLOAD_BYTES + 4096u, f) : 0;
		fclose(f);
		if (buf)
			(void)LLVMFuzzerTestOneInput(buf, n);
		free(buf);
		files_run++;
	}
	if (files_run == 0) {
		/* Built-in deterministic smoke corpus when libFuzzer is unavailable. */
		uint32_t rng = 0x51a7f00du;
		uint8_t buf[256];
		for (int iter = 0; iter < 512; iter++) {
			size_t len = (size_t)(rng % sizeof(buf));
			for (size_t j = 0; j < len; j++) {
				rng = rng * 1664525u + 1013904223u;
				buf[j] = (uint8_t)(rng >> 24);
			}
			(void)LLVMFuzzerTestOneInput(buf, len);
		}
		smoke_vk(&rng);
	}
	return 0;
}
#endif
