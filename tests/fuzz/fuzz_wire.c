/*
 * libFuzzer harness for the macnv wire protocol.
 *
 * Input layout:
 *   byte 0     mode selector (bit 0: stream mode, otherwise bundle mode)
 *   stream mode:  byte 1 = number of fds (0..20) attached to the first byte of the stream,
 *                 remaining bytes = raw stream fed to macnv_wire_recv() until it fails
 *   bundle mode:  byte 1 = nfds, remaining bytes = buffer for macnv_wire_unpack_slab_bundle();
 *                 a successful unpack must survive a pack/unpack round trip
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
		struct iovec iov = { .iov_base = (void *)(uintptr_t)data, .iov_len = size };
		union {
			struct cmsghdr align;
			uint8_t        buf[CMSG_SPACE(sizeof(int) * FUZZ_MAX_ATTACH_FDS)];
		} cbuf;
		struct msghdr msg;
		memset(&msg, 0, sizeof(msg));
		msg.msg_iov    = &iov;
		msg.msg_iovlen = 1;
		if (nfds > 0) {
			memset(&cbuf, 0, sizeof(cbuf));
			msg.msg_control    = cbuf.buf;
			msg.msg_controllen = (socklen_t)CMSG_SPACE(sizeof(int) * nfds);
			struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
			cm->cmsg_level     = SOL_SOCKET;
			cm->cmsg_type      = SCM_RIGHTS;
			cm->cmsg_len       = (socklen_t)CMSG_LEN(sizeof(int) * nfds);
			memcpy(CMSG_DATA(cm), fds, sizeof(int) * nfds);
		}
		(void)sendmsg(sv[0], &msg, 0);
	}
	for (uint32_t i = 0; i < nfds; i++)
		close(fds[i]);
	close(sv[0]); /* EOF terminates the stream */

	for (;;) {
		struct macnv_msg_hdr h;
		uint8_t             *payload = NULL;
		int                  rfds[MACNV_MAX_WIRE_SLABS];
		uint32_t             nf = 0;
		int rc = macnv_wire_recv(sv[1], &h, &payload, rfds, &nf, MACNV_MAX_WIRE_SLABS);
		if (rc != 0) {
			if (payload != NULL || nf != 0)
				abort(); /* failure must not hand out resources */
			break;
		}
		if (nf > MACNV_MAX_WIRE_SLABS || ((h.flags & MACNV_FLAG_HAS_SLAB_FDS) != 0) != (nf > 0))
			abort();
		if (nf > 0) {
			struct macnv_slab_desc descs[MACNV_MAX_WIRE_SLABS];
			const uint8_t         *op = NULL;
			uint32_t               op_len = 0;
			if (macnv_wire_unpack_slab_bundle(payload, h.payload_len, nf, descs,
							  MACNV_MAX_WIRE_SLABS, &op, &op_len) == 0 &&
			    (op < payload || op_len > h.payload_len || op + op_len != payload + h.payload_len))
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
	const uint8_t         *op     = NULL;
	uint32_t               op_len = 0;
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

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
	if (size < 1)
		return 0;
	if (data[0] & 1u)
		fuzz_stream(data + 1, size - 1);
	else
		fuzz_bundle(data + 1, size - 1);
	return 0;
}

#ifdef MACNV_FUZZ_STANDALONE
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
		size_t   n   = buf ? fread(buf, 1, MACNV_MAX_PAYLOAD_BYTES + 4096u, f) : 0;
		fclose(f);
		if (buf)
			(void)LLVMFuzzerTestOneInput(buf, n);
		free(buf);
		files_run++;
	}
	if (files_run == 0) {
		/* Built-in deterministic smoke corpus when libFuzzer is unavailable. */
		uint32_t rng = 0x51a7f00du;
		uint8_t  buf[256];
		for (int iter = 0; iter < 512; iter++) {
			size_t len = (size_t)(rng % sizeof(buf));
			for (size_t j = 0; j < len; j++) {
				rng = rng * 1664525u + 1013904223u;
				buf[j] = (uint8_t)(rng >> 24);
			}
			(void)LLVMFuzzerTestOneInput(buf, len);
		}
	}
	return 0;
}
#endif
