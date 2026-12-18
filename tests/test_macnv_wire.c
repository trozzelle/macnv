/*
 * macnv wire protocol tests: framing round trips, SCM_RIGHTS slab bundles, NOREPLY bursts,
 * malformed-frame rejection with fd-leak accounting, and the client helpers.
 *
 * Link with -pthread on platforms that need it.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv/wire.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#ifndef MACNV_VERSION
#define MACNV_VERSION "0.1.0-dev"
#endif

static int g_fail;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);   \
			g_fail++;                                                                  \
		}                                                                                  \
	} while (0)

#define CHECK_RC(expr, want)                                                                       \
	do {                                                                                       \
		long got_ = (long)(expr);                                                          \
		long want_ = (long)(want);                                                         \
		if (got_ != want_) {                                                               \
			fprintf(stderr, "%s:%d: %s = %ld, want %ld\n", __FILE__, __LINE__, #expr,  \
			        got_, want_);                                                      \
			g_fail++;                                                                  \
		}                                                                                  \
	} while (0)

/* ------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* ------------------------------------------------------------------------- */

static struct macnv_msg_hdr make_hdr(uint16_t op, uint32_t flags, uint32_t req_id, uint32_t len)
{
	struct macnv_msg_hdr h;
	memset(&h, 0, sizeof(h));
	h.magic = MACNV_WIRE_MAGIC;
	h.version = MACNV_WIRE_VERSION;
	h.op = op;
	h.flags = flags;
	h.req_id = req_id;
	h.payload_len = len;
	return h;
}

static void fill_pattern(uint8_t *p, size_t len, uint32_t seed)
{
	for (size_t i = 0; i < len; i++)
		p[i] = (uint8_t)((i * 131u + seed) & 0xffu);
}

static bool check_pattern(const uint8_t *p, size_t len, uint32_t seed)
{
	for (size_t i = 0; i < len; i++) {
		if (p[i] != (uint8_t)((i * 131u + seed) & 0xffu))
			return false;
	}
	return true;
}

static int count_open_fds(void)
{
	int n = 0;
	for (int i = 0; i < 512; i++) {
		if (fcntl(i, F_GETFD) >= 0)
			n++;
	}
	return n;
}

static void open_null_fds(int *out, int n)
{
	for (int i = 0; i < n; i++)
		out[i] = open("/dev/null", O_RDWR);
}

static void close_all(int *fds, int n)
{
	for (int i = 0; i < n; i++) {
		if (fds[i] >= 0)
			close(fds[i]);
		fds[i] = -1;
	}
}

/* Production sockets carry SO_NOSIGPIPE from connect/accept; mirror that on test sockets. */
static void set_nosigpipe(int fd)
{
#ifdef SO_NOSIGPIPE
	const int on = 1;
	(void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#else
	(void)fd;
#endif
}

static void make_pair(int sv[2])
{
	if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
		perror("socketpair");
		exit(2);
	}
	set_nosigpipe(sv[0]);
	set_nosigpipe(sv[1]);
}

/*
 * Write raw bytes bypassing macnv_wire_send() validation. The header is written in chunks of
 * `chunk` bytes (0 = one chunk); the fds ride on the chunk starting at `fd_at`.
 */
static void raw_send(int fd, const void *hdr, size_t hdr_len, const void *payload, size_t plen,
                     const int *fds, int nfds, size_t chunk, size_t fd_at)
{
	const uint8_t *h = (const uint8_t *)hdr;
	size_t step = chunk ? chunk : hdr_len;
	for (size_t off = 0; off < hdr_len; off += step) {
		size_t n = (hdr_len - off < step) ? hdr_len - off : step;
		struct iovec iov = {.iov_base = (void *)(uintptr_t)(h + off), .iov_len = n};
		union {
			struct cmsghdr align;
			uint8_t buf[CMSG_SPACE(sizeof(int) * 64)];
		} cbuf;
		struct msghdr msg;
		memset(&msg, 0, sizeof(msg));
		msg.msg_iov = &iov;
		msg.msg_iovlen = 1;
		if (nfds > 0 && off == fd_at) {
			memset(&cbuf, 0, sizeof(cbuf));
			msg.msg_control = cbuf.buf;
			msg.msg_controllen = (socklen_t)CMSG_SPACE(sizeof(int) * (size_t)nfds);
			struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
			cm->cmsg_level = SOL_SOCKET;
			cm->cmsg_type = SCM_RIGHTS;
			cm->cmsg_len = (socklen_t)CMSG_LEN(sizeof(int) * (size_t)nfds);
			memcpy(CMSG_DATA(cm), fds, sizeof(int) * (size_t)nfds);
		}
		if (sendmsg(fd, &msg, 0) != (ssize_t)n) {
			perror("raw_send sendmsg");
			exit(2);
		}
	}
	const uint8_t *p = (const uint8_t *)payload;
	while (plen > 0) {
		ssize_t w = write(fd, p, plen);
		if (w <= 0) {
			perror("raw_send write");
			exit(2);
		}
		p += w;
		plen -= (size_t)w;
	}
}

/* ------------------------------------------------------------------------- */
/* Layout                                                                     */
/* ------------------------------------------------------------------------- */

static void test_layout(void)
{
	CHECK(offsetof(struct macnv_msg_hdr, magic) == 0);
	CHECK(offsetof(struct macnv_msg_hdr, version) == 4);
	CHECK(offsetof(struct macnv_msg_hdr, op) == 6);
	CHECK(offsetof(struct macnv_msg_hdr, flags) == 8);
	CHECK(offsetof(struct macnv_msg_hdr, req_id) == 12);
	CHECK(offsetof(struct macnv_msg_hdr, payload_len) == 16);
	CHECK(offsetof(struct macnv_msg_hdr, status) == 20);
	CHECK(offsetof(struct macnv_slab_desc, slab_size) == 8);
	CHECK(offsetof(struct macnv_cuda_param_desc, size) == 2);
	CHECK(offsetof(struct macnv_cuda_get_kernel_resp, params) == 32);

	CHECK(MACNV_WIRE_MAGIC == 0x4D434E56u);
	CHECK(MACNV_WIRE_VERSION == 3u);
	CHECK(MACNV_MAX_WIRE_SLABS == 24u);
	CHECK(MACNV_MAX_PAYLOAD_BYTES == 20u * 1024u * 1024u);
	CHECK(strcmp(MACNV_DEFAULT_SOCK_PATH, "/tmp/macnvd.sock") == 0);

	CHECK(MACNV_OP_PING == 0);
	CHECK(MACNV_OP_TELEMETRY == 0x10 && MACNV_OP_POWER_GET == 0x11 &&
	      MACNV_OP_POWER_SET == 0x12);
	CHECK(MACNV_OP_CUDA_INFO == 0x100 && MACNV_OP_CUDA_GET_GLOBAL == 0x10B);
	CHECK(MACNV_OP_CUDA_EVENT_ELAPSED == 0x116 && MACNV_OP_CUDA_GRAPH_DESTROY == 0x11A);
	CHECK(MACNV_OP_SLAB_ALLOC == 0x200 && MACNV_OP_SLAB_INFO == 0x202);
	CHECK(MACNV_LX_EPERM == 1 && MACNV_LX_ECANCELED == 125 && MACNV_LX_EPROTO == 71);
}

/* ------------------------------------------------------------------------- */
/* Round trips                                                                */
/* ------------------------------------------------------------------------- */

static void test_roundtrip_basic(void)
{
	int sv[2];
	make_pair(sv);

	/* header only */
	struct macnv_msg_hdr h = make_hdr(MACNV_OP_PING, MACNV_FLAG_ASYNC, 7, 0);
	h.status = -MACNV_LX_EBUSY;
	CHECK_RC(macnv_wire_send(sv[0], &h, NULL, NULL, 0), 0);

	struct macnv_msg_hdr r;
	uint8_t *p = (uint8_t *)0x1;
	uint32_t nf = 99;
	CHECK_RC(macnv_wire_recv(sv[1], &r, &p, NULL, &nf, 0), 0);
	CHECK(memcmp(&h, &r, sizeof(h)) == 0);
	CHECK(p == NULL);
	CHECK(nf == 0);

	/* with payload */
	uint8_t buf[777];
	fill_pattern(buf, sizeof(buf), 5);
	h = make_hdr(MACNV_OP_CUDA_MEMCPY_HTOD, 0, 0xdeadbeefu, sizeof(buf));
	CHECK_RC(macnv_wire_send(sv[0], &h, buf, NULL, 0), 0);
	CHECK_RC(macnv_wire_recv(sv[1], &r, &p, NULL, NULL, 0), 0);
	CHECK(memcmp(&h, &r, sizeof(h)) == 0);
	CHECK(p != NULL && check_pattern(p, sizeof(buf), 5));
	free(p);

	/* back-to-back messages keep their boundaries */
	for (uint32_t i = 0; i < 10; i++) {
		h = make_hdr(MACNV_OP_CUDA_MALLOC, 0, i, i * 3);
		CHECK_RC(macnv_wire_send(sv[0], &h, buf, NULL, 0), 0);
	}
	for (uint32_t i = 0; i < 10; i++) {
		CHECK_RC(macnv_wire_recv(sv[1], &r, &p, NULL, NULL, 0), 0);
		CHECK(r.req_id == i && r.payload_len == i * 3);
		free(p);
	}

	/* argument validation */
	CHECK_RC(macnv_wire_recv(sv[1], NULL, &p, NULL, NULL, 0), -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_recv(sv[1], &r, NULL, NULL, NULL, 0), -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_recv(sv[1], &r, &p, NULL, NULL, 2), -MACNV_LX_EINVAL);

	close(sv[0]);
	close(sv[1]);
}

struct big_job {
	int fd;
	uint32_t len;
	uint32_t seed;
	int rc;
};

static void *big_sender(void *arg)
{
	struct big_job *j = (struct big_job *)arg;
	uint8_t *buf = (uint8_t *)malloc(j->len ? j->len : 1);
	fill_pattern(buf, j->len, j->seed);
	struct macnv_msg_hdr h = make_hdr(MACNV_OP_CUDA_MEMCPY_HTOD, 0, j->seed, j->len);
	j->rc = macnv_wire_send(j->fd, &h, buf, NULL, 0);
	free(buf);
	return NULL;
}

static void run_big(int sv[2], uint32_t len, uint32_t seed)
{
	struct big_job j = {.fd = sv[0], .len = len, .seed = seed, .rc = -1};
	pthread_t t;
	CHECK(pthread_create(&t, NULL, big_sender, &j) == 0);

	struct macnv_msg_hdr r;
	uint8_t *p = NULL;
	CHECK_RC(macnv_wire_recv(sv[1], &r, &p, NULL, NULL, 0), 0);
	pthread_join(t, NULL);
	CHECK_RC(j.rc, 0);
	CHECK(r.payload_len == len && r.req_id == seed);
	CHECK(p != NULL && check_pattern(p, len, seed));
	free(p);
}

static void test_large_payloads(void)
{
	int sv[2];
	make_pair(sv);
	run_big(sv, 1u << 20, 11);
	run_big(sv, MACNV_MAX_PAYLOAD_BYTES, 12);
	run_big(sv, 1, 13);
	close(sv[0]);
	close(sv[1]);
}

static void test_nonblocking(void)
{
	int sv[2];
	make_pair(sv);
	CHECK(fcntl(sv[0], F_SETFL, fcntl(sv[0], F_GETFL, 0) | O_NONBLOCK) == 0);
	CHECK(fcntl(sv[1], F_SETFL, fcntl(sv[1], F_GETFL, 0) | O_NONBLOCK) == 0);

	/* receiver starts before the sender; both sides must wait with poll() instead of failing */
	struct big_job j = {.fd = sv[0], .len = 3u << 20, .seed = 21, .rc = -1};
	pthread_t t;
	CHECK(pthread_create(&t, NULL, big_sender, &j) == 0);

	struct macnv_msg_hdr r;
	uint8_t *p = NULL;
	usleep(30000);
	CHECK_RC(macnv_wire_recv(sv[1], &r, &p, NULL, NULL, 0), 0);
	pthread_join(t, NULL);
	CHECK_RC(j.rc, 0);
	CHECK(p != NULL && check_pattern(p, j.len, 21));
	free(p);
	close(sv[0]);
	close(sv[1]);
}

/* ------------------------------------------------------------------------- */
/* Slab bundles + SCM_RIGHTS                                                  */
/* ------------------------------------------------------------------------- */

static int make_slab_file(uint32_t idx, uint64_t size)
{
	char path[] = "/tmp/macnv-wire-slab-XXXXXX";
	int fd = mkstemp(path);
	if (fd < 0) {
		perror("mkstemp");
		exit(2);
	}
	unlink(path);
	if (ftruncate(fd, (off_t)size) != 0) {
		perror("ftruncate");
		exit(2);
	}
	char tag[32];
	int n = snprintf(tag, sizeof(tag), "slab-%u", idx);
	if (pwrite(fd, tag, (size_t)n, 0) != n) {
		perror("pwrite");
		exit(2);
	}
	return fd;
}

static void check_slab_fd(int fd, uint32_t idx, uint64_t size)
{
	struct stat st;
	CHECK(fstat(fd, &st) == 0 && (uint64_t)st.st_size == size);
	char want[32], got[32];
	int n = snprintf(want, sizeof(want), "slab-%u", idx);
	memset(got, 0, sizeof(got));
	CHECK(pread(fd, got, (size_t)n, 0) == n);
	CHECK(memcmp(want, got, (size_t)n) == 0);
	int fl = fcntl(fd, F_GETFD);
	CHECK(fl >= 0 && (fl & FD_CLOEXEC) != 0);
}

static void test_slab_bundle_fds(void)
{
	int sv[2];
	make_pair(sv);

	enum { N = 3 };
	struct macnv_slab_desc descs[N] = {
		{.slab_id = 4, .reserved = 0, .slab_size = 4096},
		{.slab_id = 0, .reserved = 0, .slab_size = 8192},
		{.slab_id = 15, .reserved = 0, .slab_size = 65536},
	};
	int fds[N];
	for (int i = 0; i < N; i++)
		fds[i] = make_slab_file((uint32_t)i, descs[i].slab_size);

	struct macnv_slab_alloc_resp op = {
		.handle = 42, .slab_id = 4, .slab_offset = 0, .alloc_size = 4096, .devptr = 0x1000};
	uint8_t *wire = NULL;
	uint32_t wlen = 0;
	CHECK_RC(macnv_wire_pack_slab_bundle(descs, N, &op, sizeof(op), &wire, &wlen), 0);
	CHECK(wlen == 8 + N * 16 + sizeof(op));

	struct macnv_msg_hdr h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 9, wlen);
	CHECK_RC(macnv_wire_send(sv[0], &h, wire, fds, N), 0);
	free(wire);
	close_all(fds, N);

	struct macnv_msg_hdr r;
	uint8_t *p = NULL;
	int rfds[MACNV_MAX_WIRE_SLABS];
	uint32_t nf = 0;
	CHECK_RC(macnv_wire_recv(sv[1], &r, &p, rfds, &nf, MACNV_MAX_WIRE_SLABS), 0);
	CHECK(nf == N);
	CHECK(r.flags & MACNV_FLAG_HAS_SLAB_FDS);

	struct macnv_slab_desc out[MACNV_MAX_WIRE_SLABS];
	const uint8_t *opp = NULL;
	uint32_t oplen = 0;
	CHECK_RC(macnv_wire_unpack_slab_bundle(p, r.payload_len, nf, out, MACNV_MAX_WIRE_SLABS,
	                                       &opp, &oplen),
	         0);
	CHECK(oplen == sizeof(op) && opp == p + 8 + N * 16);
	struct macnv_slab_alloc_resp got;
	memcpy(&got, opp, sizeof(got));
	CHECK(got.handle == 42 && got.slab_id == 4 && got.alloc_size == 4096 &&
	      got.devptr == 0x1000);
	for (int i = 0; i < N; i++) {
		CHECK(out[i].slab_id == descs[i].slab_id && out[i].slab_size == descs[i].slab_size);
		check_slab_fd(rfds[i], (uint32_t)i, out[i].slab_size);
	}
	free(p);
	close_all(rfds, (int)nf);

	/* maximum slab count */
	struct macnv_slab_desc many[MACNV_MAX_WIRE_SLABS];
	int mfds[MACNV_MAX_WIRE_SLABS];
	for (uint32_t i = 0; i < MACNV_MAX_WIRE_SLABS; i++) {
		many[i].slab_id = MACNV_MAX_WIRE_SLABS - 1 - i;
		many[i].reserved = 0;
		many[i].slab_size = 4096;
		mfds[i] = make_slab_file(i, 4096);
	}
	CHECK_RC(macnv_wire_pack_slab_bundle(many, MACNV_MAX_WIRE_SLABS, NULL, 0, &wire, &wlen), 0);
	h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 10, wlen);
	CHECK_RC(macnv_wire_send(sv[0], &h, wire, mfds, MACNV_MAX_WIRE_SLABS), 0);
	free(wire);
	close_all(mfds, MACNV_MAX_WIRE_SLABS);
	CHECK_RC(macnv_wire_recv(sv[1], &r, &p, rfds, &nf, MACNV_MAX_WIRE_SLABS), 0);
	CHECK(nf == MACNV_MAX_WIRE_SLABS);
	CHECK_RC(macnv_wire_unpack_slab_bundle(p, r.payload_len, nf, out, MACNV_MAX_WIRE_SLABS,
	                                       &opp, &oplen),
	         0);
	CHECK(oplen == 0);
	for (uint32_t i = 0; i < nf; i++)
		check_slab_fd(rfds[i], i, 4096);
	free(p);
	close_all(rfds, (int)nf);

	close(sv[0]);
	close(sv[1]);
}

/* The header may arrive in pieces and the fds may be attached to any piece. */
static void test_split_header_with_fds(void)
{
	static const size_t fd_at[] = {0, 5, 23};
	for (size_t k = 0; k < sizeof(fd_at) / sizeof(fd_at[0]); k++) {
		int sv[2];
		make_pair(sv);

		int fds[2];
		for (int i = 0; i < 2; i++)
			fds[i] = make_slab_file((uint32_t)i, 4096);
		struct macnv_slab_desc descs[2] = {
			{.slab_id = 1, .slab_size = 4096},
			{.slab_id = 2, .slab_size = 4096},
		};
		uint8_t *wire = NULL;
		uint32_t wlen = 0;
		CHECK_RC(macnv_wire_pack_slab_bundle(descs, 2, "xyz", 3, &wire, &wlen), 0);

		struct macnv_msg_hdr h =
			make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 3, wlen);
		raw_send(sv[0], &h, sizeof(h), wire, wlen, fds, 2, 1, fd_at[k]);
		free(wire);
		close_all(fds, 2);

		struct macnv_msg_hdr r;
		uint8_t *p = NULL;
		int rfds[4];
		uint32_t nf = 0;
		CHECK_RC(macnv_wire_recv(sv[1], &r, &p, rfds, &nf, 4), 0);
		CHECK(nf == 2);
		CHECK(memcmp(&h, &r, sizeof(h)) == 0);
		if (nf == 2) {
			check_slab_fd(rfds[0], 0, 4096);
			check_slab_fd(rfds[1], 1, 4096);
		}
		free(p);
		close_all(rfds, (int)nf);
		close(sv[0]);
		close(sv[1]);
	}
}

static void test_bundle_pack_unpack(void)
{
	struct macnv_slab_desc d[2] = {
		{.slab_id = 3, .reserved = 77, .slab_size = 1},
		{.slab_id = 9, .slab_size = 1ull << 40},
	};
	uint8_t *buf = NULL;
	uint32_t len = 0;

	/* reserved is canonicalised to zero on the wire */
	CHECK_RC(macnv_wire_pack_slab_bundle(d, 2, "hello", 5, &buf, &len), 0);
	CHECK(len == 8 + 32 + 5);
	struct macnv_slab_desc out[4];
	const uint8_t *op = NULL;
	uint32_t ol = 0;
	CHECK_RC(macnv_wire_unpack_slab_bundle(buf, len, 2, out, 4, &op, &ol), 0);
	CHECK(ol == 5 && memcmp(op, "hello", 5) == 0);
	CHECK(out[0].slab_id == 3 && out[0].reserved == 0 && out[0].slab_size == 1);
	CHECK(out[1].slab_id == 9 && out[1].slab_size == (1ull << 40));

	/* every malformed variation of a valid buffer is rejected */
	CHECK_RC(macnv_wire_unpack_slab_bundle(buf, len, 1, out, 4, &op, &ol), -MACNV_LX_EPROTO);
	CHECK_RC(macnv_wire_unpack_slab_bundle(buf, len, 3, out, 4, &op, &ol), -MACNV_LX_EPROTO);
	CHECK_RC(macnv_wire_unpack_slab_bundle(buf, len, 2, out, 1, &op, &ol), -MACNV_LX_E2BIG);
	CHECK_RC(macnv_wire_unpack_slab_bundle(buf, 7, 2, out, 4, &op, &ol), -MACNV_LX_EPROTO);
	CHECK_RC(macnv_wire_unpack_slab_bundle(buf, 8 + 31, 2, out, 4, &op, &ol), -MACNV_LX_EPROTO);
	CHECK_RC(macnv_wire_unpack_slab_bundle(buf, 8 + 32, 2, out, 4, &op, &ol), 0);
	CHECK(ol == 0);
	CHECK_RC(macnv_wire_unpack_slab_bundle(NULL, len, 2, out, 4, &op, &ol), -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_unpack_slab_bundle(buf, len, 2, NULL, 4, &op, &ol), -MACNV_LX_EINVAL);

	uint8_t bad[sizeof(struct macnv_slab_bundle_hdr) + 2 * sizeof(struct macnv_slab_desc)];
	memcpy(bad, buf, sizeof(bad));
	bad[4] = 1; /* bundle.reserved */
	CHECK_RC(macnv_wire_unpack_slab_bundle(bad, sizeof(bad), 2, out, 4, &op, &ol),
	         -MACNV_LX_EPROTO);
	memcpy(bad, buf, sizeof(bad));
	bad[8 + 4] = 1; /* descs[0].reserved */
	CHECK_RC(macnv_wire_unpack_slab_bundle(bad, sizeof(bad), 2, out, 4, &op, &ol),
	         -MACNV_LX_EPROTO);
	memcpy(bad, buf, sizeof(bad));
	bad[8 + 16] = 3; /* descs[1].slab_id = descs[0].slab_id (duplicate) */
	CHECK_RC(macnv_wire_unpack_slab_bundle(bad, sizeof(bad), 2, out, 4, &op, &ol),
	         -MACNV_LX_EPROTO);
	memcpy(bad, buf, sizeof(bad));
	bad[8] = (uint8_t)MACNV_MAX_WIRE_SLABS; /* descs[0].slab_id out of range */
	CHECK_RC(macnv_wire_unpack_slab_bundle(bad, sizeof(bad), 2, out, 4, &op, &ol),
	         -MACNV_LX_EPROTO);
	memcpy(bad, buf, sizeof(bad));
	memset(bad + 8 + 8, 0, 8); /* descs[0].slab_size = 0 */
	CHECK_RC(macnv_wire_unpack_slab_bundle(bad, sizeof(bad), 2, out, 4, &op, &ol),
	         -MACNV_LX_EPROTO);
	memcpy(bad, buf, sizeof(bad));
	bad[0] = 0; /* nslab_fds = 0 */
	bad[1] = bad[2] = bad[3] = 0;
	CHECK_RC(macnv_wire_unpack_slab_bundle(bad, sizeof(bad), 0, out, 4, &op, &ol),
	         -MACNV_LX_EPROTO);
	memcpy(bad, buf, sizeof(bad));
	bad[0] = (uint8_t)(MACNV_MAX_WIRE_SLABS + 1u); /* nslab_fds above the protocol cap */
	CHECK_RC(macnv_wire_unpack_slab_bundle(bad, sizeof(bad), MACNV_MAX_WIRE_SLABS + 1u, out, 32,
	                                       &op, &ol),
	         -MACNV_LX_EPROTO);
	free(buf);

	/* pack argument validation */
	struct macnv_slab_desc one = {.slab_id = 0, .slab_size = 1};
	buf = (uint8_t *)0x1;
	len = 5;
	CHECK_RC(macnv_wire_pack_slab_bundle(&one, 0, NULL, 0, &buf, &len), -MACNV_LX_EINVAL);
	CHECK(buf == NULL && len == 0);
	CHECK_RC(macnv_wire_pack_slab_bundle(NULL, 1, NULL, 0, &buf, &len), -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_pack_slab_bundle(&one, 1, NULL, 4, &buf, &len), -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_pack_slab_bundle(&one, 1, NULL, 0, NULL, &len), -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_pack_slab_bundle(&one, 1, NULL, 0, &buf, NULL), -MACNV_LX_EINVAL);

	struct macnv_slab_desc over_cap[MACNV_MAX_WIRE_SLABS + 1u];
	for (uint32_t i = 0; i < MACNV_MAX_WIRE_SLABS + 1u; i++)
		over_cap[i] = (struct macnv_slab_desc){.slab_id = i % MACNV_MAX_WIRE_SLABS,
		                                       .slab_size = 1};
	CHECK_RC(macnv_wire_pack_slab_bundle(over_cap, MACNV_MAX_WIRE_SLABS + 1u, NULL, 0, &buf,
	                                     &len),
	         -MACNV_LX_EINVAL);

	struct macnv_slab_desc dup[2] = {{.slab_id = 2, .slab_size = 1},
	                                 {.slab_id = 2, .slab_size = 1}};
	CHECK_RC(macnv_wire_pack_slab_bundle(dup, 2, NULL, 0, &buf, &len), -MACNV_LX_EINVAL);
	struct macnv_slab_desc zero = {.slab_id = 2, .slab_size = 0};
	CHECK_RC(macnv_wire_pack_slab_bundle(&zero, 1, NULL, 0, &buf, &len), -MACNV_LX_EINVAL);
	struct macnv_slab_desc oob = {.slab_id = MACNV_MAX_WIRE_SLABS, .slab_size = 1};
	CHECK_RC(macnv_wire_pack_slab_bundle(&oob, 1, NULL, 0, &buf, &len), -MACNV_LX_EINVAL);

	/* the op payload must fit the wire limit together with the prefix */
	static uint8_t dummy[1];
	CHECK_RC(macnv_wire_pack_slab_bundle(&one, 1, dummy, MACNV_MAX_PAYLOAD_BYTES, &buf, &len),
	         -MACNV_LX_EMSGSIZE);
	CHECK(buf == NULL && len == 0);
}

/* ------------------------------------------------------------------------- */
/* NOREPLY burst                                                              */
/* ------------------------------------------------------------------------- */

#define BURST_COUNT 3000u

static uint32_t burst_len(uint32_t i)
{
	return (i * 37u) % 1531u;
}

static void *burst_sender(void *arg)
{
	int *job = (int *)arg; /* job[0] = fd, job[1] = rc */
	uint8_t buf[2048];
	job[1] = 0;
	for (uint32_t i = 1; i <= BURST_COUNT; i++) {
		fill_pattern(buf, burst_len(i), i);
		int rc =
			macnv_wire_send_noreply(job[0], MACNV_OP_CUDA_LAUNCH, i, buf, burst_len(i));
		if (rc != 0) {
			job[1] = rc;
			break;
		}
	}
	return NULL;
}

static void test_noreply_burst(void)
{
	int sv[2];
	make_pair(sv);

	int job[2] = {sv[0], -1};
	pthread_t t;
	CHECK(pthread_create(&t, NULL, burst_sender, job) == 0);

	for (uint32_t i = 1; i <= BURST_COUNT; i++) {
		struct macnv_msg_hdr r;
		uint8_t *p = NULL;
		int rc = macnv_wire_recv(sv[1], &r, &p, NULL, NULL, 0);
		if (rc != 0) {
			CHECK_RC(rc, 0);
			break;
		}
		if (r.req_id != i || r.op != MACNV_OP_CUDA_LAUNCH ||
		    r.flags != MACNV_FLAG_NOREPLY || r.payload_len != burst_len(i) ||
		    !check_pattern(p, burst_len(i), i)) {
			fprintf(stderr, "%s:%d: burst message %u corrupted\n", __FILE__, __LINE__,
			        i);
			g_fail++;
			free(p);
			break;
		}
		free(p);
	}
	pthread_join(t, NULL);
	CHECK_RC(job[1], 0);

	/* nothing was sent back to the sender */
	char c;
	CHECK(recv(sv[0], &c, 1, MSG_DONTWAIT) < 0 && (errno == EAGAIN || errno == EWOULDBLOCK));
	close(sv[0]);
	close(sv[1]);
}

/* ------------------------------------------------------------------------- */
/* Synchronous calls                                                          */
/* ------------------------------------------------------------------------- */

static void *call_server(void *arg)
{
	int fd = *(int *)arg;
	for (;;) {
		struct macnv_msg_hdr h;
		uint8_t *p = NULL;
		if (macnv_wire_recv(fd, &h, &p, NULL, NULL, 0) != 0)
			break;
		if (h.flags & MACNV_FLAG_NOREPLY) {
			free(p);
			continue;
		}

		struct macnv_msg_hdr r = make_hdr(h.op, 0, h.req_id, h.payload_len);
		const void *rp = p;
		int rfd = -1;
		uint8_t *bundle = NULL;

		switch (h.op) {
		case MACNV_OP_CUDA_MALLOC:
			r.status = -MACNV_LX_ENOMEM;
			r.payload_len = 0;
			rp = NULL;
			break;
		case MACNV_OP_CUDA_FREE:
			r.req_id = h.req_id + 1;
			break;
		case MACNV_OP_CUDA_INFO:
			r.op = MACNV_OP_CUDA_MEM_INFO;
			break;
		case MACNV_OP_SLAB_INFO: {
			struct macnv_slab_desc d = {.slab_id = 0, .slab_size = 4096};
			uint32_t blen = 0;
			rfd = open("/dev/null", O_RDWR);
			if (macnv_wire_pack_slab_bundle(&d, 1, NULL, 0, &bundle, &blen) != 0)
				abort();
			r.flags = MACNV_FLAG_HAS_SLAB_FDS;
			r.payload_len = blen;
			rp = bundle;
			break;
		}
		default:
			break;
		}
		int rc = macnv_wire_send(fd, &r, rp, rfd >= 0 ? &rfd : NULL, rfd >= 0 ? 1 : 0);
		if (rfd >= 0)
			close(rfd);
		free(bundle);
		free(p);
		if (rc != 0)
			break;
	}
	return NULL;
}

static void test_call(void)
{
	int before = count_open_fds();
	int sv[2];
	make_pair(sv);
	pthread_t t;
	CHECK(pthread_create(&t, NULL, call_server, &sv[1]) == 0);

	uint8_t req[300];
	uint8_t *resp = NULL;
	uint32_t rlen = 0;
	int32_t st = 123;
	fill_pattern(req, sizeof(req), 99);

	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_PING, 0, 1, req, sizeof(req), &resp, &rlen, &st),
	         0);
	CHECK(st == 0 && rlen == sizeof(req) && resp && check_pattern(resp, rlen, 99));
	free(resp);

	/* empty reply payload -> NULL, length 0 */
	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_PING, MACNV_FLAG_ASYNC, 2, NULL, 0, &resp, &rlen,
	                         &st),
	         0);
	CHECK(st == 0 && rlen == 0 && resp == NULL);

	/* daemon status is reported separately from transport success */
	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_CUDA_MALLOC, 0, 3, req, 8, &resp, &rlen, &st), 0);
	CHECK(st == -MACNV_LX_ENOMEM && rlen == 0 && resp == NULL);

	/* reply payload may be discarded */
	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_PING, 0, 4, req, sizeof(req), NULL, NULL, &st), 0);
	CHECK(st == 0);

	/* NOREPLY requests never produce a reply: the next call sees only its own reply */
	for (uint32_t i = 0; i < 20; i++)
		CHECK_RC(macnv_wire_send_noreply(sv[0], MACNV_OP_CUDA_MEMSET, 100 + i, req, 32), 0);
	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_PING, 0, 5, NULL, 0, &resp, &rlen, &st), 0);

	/* invalid flags for a call */
	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_PING, MACNV_FLAG_NOREPLY, 6, NULL, 0, &resp, &rlen,
	                         &st),
	         -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_PING, MACNV_FLAG_HAS_SLAB_FDS, 6, NULL, 0, &resp,
	                         &rlen, &st),
	         -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_PING, 0, 6, NULL, 0, &resp, &rlen, NULL),
	         -MACNV_LX_EINVAL);

	/* a reply for a different request id or op is a protocol error */
	resp = (uint8_t *)0x1;
	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_CUDA_FREE, 0, 7, req, 8, &resp, &rlen, &st),
	         -MACNV_LX_EPROTO);
	CHECK(resp == NULL);
	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_CUDA_INFO, 0, 8, NULL, 0, &resp, &rlen, &st),
	         -MACNV_LX_EPROTO);

	/* slab replies carry fds that macnv_wire_call cannot deliver: rejected, fds closed */
	CHECK_RC(macnv_wire_call(sv[0], MACNV_OP_SLAB_INFO, 0, 9, NULL, 0, &resp, &rlen, &st),
	         -MACNV_LX_EPROTO);

	/* the stream is no longer in sync after a protocol error: tear the connection down */
	close(sv[0]);
	pthread_join(t, NULL);
	close(sv[1]);
	CHECK(count_open_fds() == before);
}

/* ------------------------------------------------------------------------- */
/* Malformed frames                                                           */
/* ------------------------------------------------------------------------- */

static int recv_expect(int rfd, uint32_t max_fds)
{
	struct macnv_msg_hdr r;
	uint8_t *p = (uint8_t *)0x1;
	int fds[MACNV_MAX_WIRE_SLABS];
	uint32_t nf = 77;
	int rc = macnv_wire_recv(rfd, &r, &p, fds, &nf, max_fds);
	if (rc != 0) {
		CHECK(p == NULL);
		CHECK(nf == 0);
	} else {
		free(p);
		close_all(fds, (int)nf);
	}
	return rc;
}

static void test_malformed(void)
{
	int sv[2];
	int fds[64];
	int base = count_open_fds();

	/* bad magic */
	make_pair(sv);
	struct macnv_msg_hdr h = make_hdr(MACNV_OP_PING, 0, 1, 0);
	h.magic = MACNV_WIRE_MAGIC ^ 1u;
	raw_send(sv[0], &h, sizeof(h), NULL, 0, NULL, 0, 0, 0);
	CHECK_RC(recv_expect(sv[1], 0), -MACNV_LX_EPROTO);
	close(sv[0]);
	close(sv[1]);

	/* bad version */
	make_pair(sv);
	h = make_hdr(MACNV_OP_PING, 0, 1, 0);
	h.version = MACNV_WIRE_VERSION - 1u; /* the previous protocol revision */
	raw_send(sv[0], &h, sizeof(h), NULL, 0, NULL, 0, 0, 0);
	CHECK_RC(recv_expect(sv[1], 0), -MACNV_LX_EPROTO);
	close(sv[0]);
	close(sv[1]);

	/* oversized payload lengths are refused before any allocation */
	static const uint32_t oversize[] = {MACNV_MAX_PAYLOAD_BYTES + 1, UINT32_MAX};
	for (size_t k = 0; k < sizeof(oversize) / sizeof(oversize[0]); k++) {
		make_pair(sv);
		h = make_hdr(MACNV_OP_PING, 0, 1, oversize[k]);
		raw_send(sv[0], &h, sizeof(h), NULL, 0, NULL, 0, 0, 0);
		CHECK_RC(recv_expect(sv[1], 0), -MACNV_LX_EMSGSIZE);
		close(sv[0]);
		close(sv[1]);
	}

	/* HAS_SLAB_FDS without any fd */
	make_pair(sv);
	h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 1, 64);
	raw_send(sv[0], &h, sizeof(h), NULL, 0, NULL, 0, 0, 0);
	CHECK_RC(recv_expect(sv[1], 4), -MACNV_LX_EPROTO);
	close(sv[0]);
	close(sv[1]);

	/* fds without HAS_SLAB_FDS: refused and closed */
	make_pair(sv);
	open_null_fds(fds, 3);
	h = make_hdr(MACNV_OP_PING, 0, 1, 0);
	raw_send(sv[0], &h, sizeof(h), NULL, 0, fds, 3, 0, 0);
	close_all(fds, 3);
	CHECK_RC(recv_expect(sv[1], 4), -MACNV_LX_EPROTO);
	close(sv[0]);
	close(sv[1]);
	CHECK(count_open_fds() == base);

	/* fds with a client that accepts none */
	make_pair(sv);
	open_null_fds(fds, 2);
	h = make_hdr(MACNV_OP_PING, 0, 1, 0);
	raw_send(sv[0], &h, sizeof(h), NULL, 0, fds, 2, 0, 0);
	close_all(fds, 2);
	CHECK_RC(recv_expect(sv[1], 0), -MACNV_LX_EPROTO);
	close(sv[0]);
	close(sv[1]);
	CHECK(count_open_fds() == base);

	/* flag + fds but the payload cannot hold the bundle prefix */
	make_pair(sv);
	open_null_fds(fds, 2);
	h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 1, 8 + 31);
	raw_send(sv[0], &h, sizeof(h), NULL, 0, fds, 2, 0, 0);
	close_all(fds, 2);
	CHECK_RC(recv_expect(sv[1], 4), -MACNV_LX_EPROTO);
	close(sv[0]);
	close(sv[1]);
	CHECK(count_open_fds() == base);

	/* more fds than the protocol allows (cap + 1 and 40), all closed */
	static const int too_many[] = {(int)(MACNV_MAX_WIRE_SLABS + 1u), 40};
	for (size_t k = 0; k < sizeof(too_many) / sizeof(too_many[0]); k++) {
		make_pair(sv);
		open_null_fds(fds, too_many[k]);
		h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 1,
		             8u + (MACNV_MAX_WIRE_SLABS + 1u) * 16u);
		raw_send(sv[0], &h, sizeof(h), NULL, 0, fds, too_many[k], 0, 0);
		close_all(fds, too_many[k]);
		CHECK_RC(recv_expect(sv[1], MACNV_MAX_WIRE_SLABS), -MACNV_LX_EPROTO);
		close(sv[0]);
		close(sv[1]);
		CHECK(count_open_fds() == base);
	}

	/* a valid frame with more fds than the caller's capacity */
	make_pair(sv);
	open_null_fds(fds, 3);
	h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 1, 8 + 3 * 16);
	{
		uint8_t pl[8 + 3 * 16];
		memset(pl, 0, sizeof(pl));
		raw_send(sv[0], &h, sizeof(h), pl, sizeof(pl), fds, 3, 0, 0);
	}
	close_all(fds, 3);
	CHECK_RC(recv_expect(sv[1], 2), -MACNV_LX_EPROTO);
	close(sv[0]);
	close(sv[1]);
	CHECK(count_open_fds() == base);

	/* clean EOF and EOF inside the header */
	make_pair(sv);
	close(sv[0]);
	CHECK_RC(recv_expect(sv[1], 0), -MACNV_LX_ECONNRESET);
	close(sv[1]);

	make_pair(sv);
	h = make_hdr(MACNV_OP_PING, 0, 1, 0);
	raw_send(sv[0], &h, 10, NULL, 0, NULL, 0, 0, 0);
	close(sv[0]);
	CHECK_RC(recv_expect(sv[1], 0), -MACNV_LX_ECONNRESET);
	close(sv[1]);

	/* EOF inside the header after fds were attached to it */
	make_pair(sv);
	open_null_fds(fds, 2);
	h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 1, 8 + 2 * 16);
	raw_send(sv[0], &h, 10, NULL, 0, fds, 2, 0, 0);
	close_all(fds, 2);
	close(sv[0]);
	CHECK_RC(recv_expect(sv[1], 4), -MACNV_LX_ECONNRESET);
	close(sv[1]);
	CHECK(count_open_fds() == base);

	/* EOF inside the payload after a complete header with fds */
	make_pair(sv);
	open_null_fds(fds, 1);
	h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 1, 1000);
	{
		uint8_t pl[100] = {0};
		raw_send(sv[0], &h, sizeof(h), pl, sizeof(pl), fds, 1, 0, 0);
	}
	close_all(fds, 1);
	close(sv[0]);
	CHECK_RC(recv_expect(sv[1], 4), -MACNV_LX_ECONNRESET);
	close(sv[1]);
	CHECK(count_open_fds() == base);

	/* EOF inside a large payload without fds */
	make_pair(sv);
	h = make_hdr(MACNV_OP_PING, 0, 1, 4096);
	{
		uint8_t pl[10] = {0};
		raw_send(sv[0], &h, sizeof(h), pl, sizeof(pl), NULL, 0, 0, 0);
	}
	close(sv[0]);
	CHECK_RC(recv_expect(sv[1], 0), -MACNV_LX_ECONNRESET);
	close(sv[1]);

	/* garbage bytes */
	make_pair(sv);
	{
		uint8_t junk[64];
		memset(junk, 0xA5, sizeof(junk));
		raw_send(sv[0], junk, sizeof(junk), NULL, 0, NULL, 0, 0, 0);
	}
	CHECK_RC(recv_expect(sv[1], 0), -MACNV_LX_EPROTO);
	close(sv[0]);
	close(sv[1]);

	CHECK(count_open_fds() == base);
}

static void test_send_validation(void)
{
	int sv[2];
	make_pair(sv);
	uint8_t buf[16] = {0};
	int fds[MACNV_MAX_WIRE_SLABS + 1u];
	open_null_fds(fds, (int)(MACNV_MAX_WIRE_SLABS + 1u));

	struct macnv_msg_hdr h = make_hdr(MACNV_OP_PING, 0, 1, 0);

	h.magic = 0;
	CHECK_RC(macnv_wire_send(sv[0], &h, NULL, NULL, 0), -MACNV_LX_EINVAL);
	h = make_hdr(MACNV_OP_PING, 0, 1, 0);
	h.version = MACNV_WIRE_VERSION + 1u;
	CHECK_RC(macnv_wire_send(sv[0], &h, NULL, NULL, 0), -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_send(sv[0], NULL, NULL, NULL, 0), -MACNV_LX_EINVAL);

	h = make_hdr(MACNV_OP_PING, 0, 1, MACNV_MAX_PAYLOAD_BYTES + 1);
	CHECK_RC(macnv_wire_send(sv[0], &h, buf, NULL, 0), -MACNV_LX_EMSGSIZE);
	h = make_hdr(MACNV_OP_PING, 0, 1, 16);
	CHECK_RC(macnv_wire_send(sv[0], &h, NULL, NULL, 0), -MACNV_LX_EINVAL);

	/* fd count and HAS_SLAB_FDS must agree */
	h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 1, 0);
	CHECK_RC(macnv_wire_send(sv[0], &h, NULL, NULL, 0), -MACNV_LX_EINVAL);
	h = make_hdr(MACNV_OP_PING, 0, 1, 0);
	CHECK_RC(macnv_wire_send(sv[0], &h, NULL, fds, 1), -MACNV_LX_EINVAL);
	h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 1, 0);
	CHECK_RC(macnv_wire_send(sv[0], &h, NULL, fds, MACNV_MAX_WIRE_SLABS + 1u),
	         -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_send(sv[0], &h, NULL, NULL, 1), -MACNV_LX_EINVAL);

	/* a bad descriptor is a transport error and sends nothing */
	int bad = -1;
	CHECK_RC(macnv_wire_send(sv[0], &h, NULL, &bad, 1), -MACNV_LX_EBADF);

	/* none of the rejected frames put a byte on the wire */
	char c;
	CHECK(recv(sv[1], &c, 1, MSG_DONTWAIT) < 0 && (errno == EAGAIN || errno == EWOULDBLOCK));

	close_all(fds, (int)(MACNV_MAX_WIRE_SLABS + 1u));
	close(sv[0]);
	close(sv[1]);
}

static void test_sigpipe(void)
{
	/* a closed peer yields an error, never SIGPIPE */
	signal(SIGPIPE, SIG_DFL);
	int sv[2];
	make_pair(sv);
	close(sv[1]);

	uint8_t buf[64] = {0};
	struct macnv_msg_hdr h = make_hdr(MACNV_OP_PING, 0, 1, sizeof(buf));
	int rc = macnv_wire_send(sv[0], &h, buf, NULL, 0);
	CHECK(rc == -MACNV_LX_EPIPE || rc == -MACNV_LX_ECONNRESET);
	rc = macnv_wire_send_noreply(sv[0], MACNV_OP_PING, 2, NULL, 0);
	CHECK(rc == -MACNV_LX_EPIPE || rc == -MACNV_LX_ECONNRESET);

	int fd = open("/dev/null", O_RDWR);
	h = make_hdr(MACNV_OP_SLAB_ALLOC, MACNV_FLAG_HAS_SLAB_FDS, 1, 0);
	rc = macnv_wire_send(sv[0], &h, NULL, &fd, 1);
	CHECK(rc == -MACNV_LX_EPIPE || rc == -MACNV_LX_ECONNRESET);
	close(fd);
	close(sv[0]);
}

/* ------------------------------------------------------------------------- */
/* connect + telemetry                                                        */
/* ------------------------------------------------------------------------- */

struct telem_server {
	int lfd;
	int rc;
};

static void fill_telemetry(struct macnv_telemetry_resp *t)
{
	memset(t, 0, sizeof(*t));
	t->version = 1;
	t->pci_vendor_id = 0x10de;
	t->pci_device_id = 0x2684;
	t->pci_revision_id = 0xa1;
	t->cc_major = 8;
	t->cc_minor = 9;
	t->sm_count = 128;
	/* deliberately unterminated: the client must terminate the strings */
	memset(t->sm_arch, 'a', sizeof(t->sm_arch));
	memset(t->chip_name, 'c', sizeof(t->chip_name));
	memset(t->gpu_name, 'g', sizeof(t->gpu_name));
	t->sensor_valid_mask = MACNV_SENSOR_TEMP_VALID | MACNV_SENSOR_POWER_VALID;
	t->gpu_temp_mc = 42500;
	t->mem_temp_mc = -1000;
	t->gpu_power_mw = 215000;
	t->vram_total_bytes = 24ull << 30;
	t->vram_free_bytes = 20ull << 30;
	t->uptime_ms = 123456789ull;
}

static void *telem_serve(void *arg)
{
	struct telem_server *s = (struct telem_server *)arg;
	s->rc = 0;
	for (int conn = 0; conn < 4; conn++) {
		int cfd = accept(s->lfd, NULL, NULL);
		if (cfd < 0) {
			s->rc = -1;
			return NULL;
		}
		set_nosigpipe(cfd);
		struct macnv_msg_hdr h;
		uint8_t *p = NULL;
		if (macnv_wire_recv(cfd, &h, &p, NULL, NULL, 0) != 0 ||
		    h.op != MACNV_OP_TELEMETRY || h.payload_len != 0) {
			s->rc = -2;
			close(cfd);
			continue;
		}
		free(p);

		uint8_t payload[sizeof(struct macnv_telemetry_resp) + 16];
		struct macnv_telemetry_resp t;
		fill_telemetry(&t);
		memset(payload, 0xEE, sizeof(payload));
		memcpy(payload, &t, sizeof(t));

		struct macnv_msg_hdr r = make_hdr(MACNV_OP_TELEMETRY, 0, h.req_id, sizeof(t));
		switch (conn) {
		case 1: /* daemon-side failure */
			r.status = -MACNV_LX_ENODEV;
			r.payload_len = 0;
			break;
		case 2: /* truncated payload */
			r.payload_len = sizeof(t) - 1;
			break;
		case 3: /* newer daemon with a longer payload */
			r.payload_len = sizeof(payload);
			break;
		default:
			break;
		}
		if (macnv_wire_send(cfd, &r, payload, NULL, 0) != 0)
			s->rc = -3;
		close(cfd);
	}
	return NULL;
}

static void test_connect_and_telemetry(void)
{
	char dir[] = "/tmp/macnv-wire-XXXXXX";
	if (!mkdtemp(dir)) {
		perror("mkdtemp");
		exit(2);
	}
	char path[128];
	snprintf(path, sizeof(path), "%s/s", dir);

	int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
	if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(lfd, 8) != 0) {
		perror("bind/listen");
		exit(2);
	}

	struct telem_server srv = {.lfd = lfd, .rc = -9};
	pthread_t t;
	CHECK(pthread_create(&t, NULL, telem_serve, &srv) == 0);

	struct macnv_telemetry_resp out;
	memset(&out, 0, sizeof(out));
	CHECK_RC(macnv_wire_query_telemetry(path, &out), 0);
	CHECK(out.version == 1 && out.pci_vendor_id == 0x10de && out.pci_device_id == 0x2684);
	CHECK(out.pci_revision_id == 0xa1 && out.cc_major == 8 && out.cc_minor == 9);
	CHECK(out.sm_count == 128 && out.gpu_temp_mc == 42500 && out.mem_temp_mc == -1000);
	CHECK(out.vram_total_bytes == (24ull << 30) && out.uptime_ms == 123456789ull);
	CHECK(strlen(out.sm_arch) == sizeof(out.sm_arch) - 1);
	CHECK(strlen(out.chip_name) == sizeof(out.chip_name) - 1);
	CHECK(strlen(out.gpu_name) == sizeof(out.gpu_name) - 1);

	CHECK_RC(macnv_wire_query_telemetry(path, &out), -MACNV_LX_ENODEV);
	CHECK_RC(macnv_wire_query_telemetry(path, &out), -MACNV_LX_EPROTO);
	memset(&out, 0, sizeof(out));
	CHECK_RC(macnv_wire_query_telemetry(path, &out), 0);
	CHECK(out.sm_count == 128);

	pthread_join(t, NULL);
	CHECK(srv.rc == 0);
	close(lfd);
	unlink(path);
	rmdir(dir);

	/* connect failures */
	int fd = 5;
	CHECK_RC(macnv_wire_connect(path, &fd), -MACNV_LX_ENOENT);
	CHECK(fd == -1);
	CHECK_RC(macnv_wire_query_telemetry(path, &out), -MACNV_LX_ENOENT);
	char longp[300];
	memset(longp, 'x', sizeof(longp) - 1);
	longp[sizeof(longp) - 1] = '\0';
	CHECK_RC(macnv_wire_connect(longp, &fd), -MACNV_LX_ENAMETOOLONG);
	CHECK_RC(macnv_wire_connect(path, NULL), -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_query_telemetry(path, NULL), -MACNV_LX_EINVAL);
}

/* ------------------------------------------------------------------------- */
/* Persistent VK_INFO connection                                              */
/* ------------------------------------------------------------------------- */

struct info_server {
	int lfd;
	atomic_int accepted;
	int rc;
};

/* Answer one VK_INFO request; vram_free_bytes carries the reply sequence number. */
static int info_reply(int cfd, uint64_t seq)
{
	struct macnv_msg_hdr h;
	uint8_t *p = NULL;
	if (macnv_wire_recv(cfd, &h, &p, NULL, NULL, 0) != 0 || h.op != MACNV_OP_VK_INFO ||
	    h.payload_len != 0)
		return -1;
	free(p);
	struct macnv_vk_info_resp info;
	memset(&info, 0, sizeof(info));
	info.vram_free_bytes = seq;
	/* deliberately unterminated: the client must terminate the strings */
	memset(info.chip_name, 'c', sizeof(info.chip_name));
	memset(info.device_name, 'd', sizeof(info.device_name));
	memcpy(info.daemon_version, MACNV_VERSION, strlen(MACNV_VERSION) + 1);
	struct macnv_msg_hdr r = make_hdr(MACNV_OP_VK_INFO, 0, h.req_id, sizeof(info));
	return macnv_wire_send(cfd, &r, &info, NULL, 0);
}

static void *info_serve(void *arg)
{
	struct info_server *s = arg;
	uint64_t seq = 0;
	s->rc = 0;
	for (int conn = 0; conn < 4; conn++) {
		int cfd = accept(s->lfd, NULL, NULL);
		if (cfd < 0) {
			s->rc = -1;
			return NULL;
		}
		set_nosigpipe(cfd);
		atomic_fetch_add(&s->accepted, 1);
		int replies = conn == 0 ? 2 : conn == 1 ? 2 : 1;
		for (int i = 0; i < replies; i++)
			if (info_reply(cfd, ++seq) != 0)
				s->rc = -2;
		if (conn == 1) {
			/* Daemon wedged: read the next request, never answer, wait for the client. */
			struct macnv_msg_hdr h;
			uint8_t *p = NULL;
			if (macnv_wire_recv(cfd, &h, &p, NULL, NULL, 0) != 0)
				s->rc = -3;
			free(p);
		}
		if (conn >= 1) {
			char b;
			if (read(cfd, &b, 1) != 0)
				s->rc = -4;
		}
		/* conn 0 closes with the client still caching it: a daemon restart. */
		close(cfd);
	}
	return NULL;
}

static int64_t now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void test_vk_info_cached(void)
{
	const int fds_base = count_open_fds();
	char dir[] = "/tmp/macnv-wire-XXXXXX";
	if (!mkdtemp(dir)) {
		perror("mkdtemp");
		exit(2);
	}
	char path[128];
	snprintf(path, sizeof(path), "%s/s", dir);

	int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
	if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(lfd, 8) != 0) {
		perror("bind/listen");
		exit(2);
	}
	struct info_server srv = {.lfd = lfd, .rc = -9};
	pthread_t t;
	CHECK(pthread_create(&t, NULL, info_serve, &srv) == 0);

	struct macnv_vk_info_resp info;
	int fd = -1;
	CHECK_RC(macnv_wire_vk_info_cached(path, &fd, NULL), -MACNV_LX_EINVAL);
	CHECK(fd == -1);

	/* First call connects; the second reuses that very connection. */
	memset(&info, 0, sizeof(info));
	CHECK_RC(macnv_wire_vk_info_cached(path, &fd, &info), 0);
	CHECK(fd >= 0 && info.vram_free_bytes == 1 && atomic_load(&srv.accepted) == 1);
	CHECK(strlen(info.chip_name) == sizeof(info.chip_name) - 1);
	CHECK(strlen(info.device_name) == sizeof(info.device_name) - 1);
	const int cached_fd = fd;
	CHECK_RC(macnv_wire_vk_info_cached(path, &fd, &info), 0);
	CHECK(fd == cached_fd && info.vram_free_bytes == 2 && atomic_load(&srv.accepted) == 1);

	/* The daemon dropped the cached connection: reconnect exactly once and recover. */
	CHECK_RC(macnv_wire_vk_info_cached(path, &fd, &info), 0);
	CHECK(fd >= 0 && info.vram_free_bytes == 3 && atomic_load(&srv.accepted) == 2);
	CHECK_RC(macnv_wire_vk_info_cached(path, &fd, &info), 0);
	CHECK(info.vram_free_bytes == 4 && atomic_load(&srv.accepted) == 2);

	/* A silent daemon times out in ~300 ms without a retry and leaves no cached fd. */
	int64_t start = now_ms();
	CHECK_RC(macnv_wire_vk_info_cached(path, &fd, &info), -MACNV_LX_ETIMEDOUT);
	int64_t ms = now_ms() - start;
	CHECK(ms >= 250 && ms < 750);
	CHECK(fd == -1 && atomic_load(&srv.accepted) == 2);

	/* The next call starts clean on a fresh connection. */
	CHECK_RC(macnv_wire_vk_info_cached(path, &fd, &info), 0);
	CHECK(fd >= 0 && info.vram_free_bytes == 5 && atomic_load(&srv.accepted) == 3);
	close(fd);
	fd = -1;

	/* The plain wrapper uses a private connection that it closes itself. */
	CHECK_RC(macnv_wire_vk_info(path, &info), 0);
	CHECK(info.vram_free_bytes == 6 && atomic_load(&srv.accepted) == 4);
	pthread_join(t, NULL);
	CHECK(srv.rc == 0);

	/* Daemon gone: a stale cached fd is dropped and the failed reconnect reported. */
	close(lfd);
	unlink(path);
	rmdir(dir);
	int sv[2];
	make_pair(sv);
	close(sv[1]);
	fd = sv[0];
	CHECK_RC(macnv_wire_vk_info_cached(path, &fd, &info), -MACNV_LX_ENOENT);
	CHECK(fd == -1);
	CHECK_RC(macnv_wire_vk_info(path, &info), -MACNV_LX_ENOENT);
	/* No path leaves a descriptor behind. */
	CHECK(count_open_fds() == fds_base);
}

/* ------------------------------------------------------------------------- */
/* Vulkan payloads                                                            */
/* ------------------------------------------------------------------------- */

static void test_vk_layout(void)
{
	const uint16_t ops[] = {
		MACNV_OP_VK_INFO,        MACNV_OP_VK_DEV_CREATE,   MACNV_OP_VK_DEV_DESTROY,
		MACNV_OP_VK_BO_ALLOC,    MACNV_OP_VK_BO_FREE,      MACNV_OP_VK_VM_BIND,
		MACNV_OP_VK_CHAN_CREATE, MACNV_OP_VK_CHAN_DESTROY, MACNV_OP_VK_EXEC,
		MACNV_OP_VK_SYNC_CREATE, MACNV_OP_VK_SYNC_DESTROY, MACNV_OP_VK_SYNC_WAIT,
		MACNV_OP_VK_SYNC_SIGNAL, MACNV_OP_VK_SYNC_QUERY,   MACNV_OP_VK_TIMESTAMP,
	};
	for (uint16_t i = 0; i < sizeof(ops) / sizeof(ops[0]); i++)
		CHECK(ops[i] == i + 1u);
	CHECK(MACNV_WIRE_VERSION == 3u && MACNV_OP_TELEMETRY == 0x10);
	CHECK(offsetof(struct macnv_vk_info_resp, architecture) == 8);
	CHECK(offsetof(struct macnv_vk_info_resp, vram_total_bytes) == 80);
	CHECK(offsetof(struct macnv_vk_info_resp, chip_name) == 152);
	CHECK(offsetof(struct macnv_vk_dev_create_resp, va_start) == 16);
	CHECK(offsetof(struct macnv_vk_bind_op, pte_kind) == 32);
	CHECK(offsetof(struct macnv_vk_bo_alloc_resp, actual_size) == 8);
	CHECK(MACNV_VK_SEM_PAGE_BYTES / 8u == 2048u);
	/* the largest variable-length requests fit one frame */
	CHECK(sizeof(struct macnv_vk_vm_bind_req) +
	              (uint64_t)MACNV_VK_MAX_BIND_OPS * sizeof(struct macnv_vk_bind_op) +
	              2ull * MACNV_VK_MAX_SYNC_OPS * sizeof(struct macnv_vk_sync_op) <=
	      MACNV_MAX_PAYLOAD_BYTES);
	CHECK(sizeof(struct macnv_vk_exec_req) +
	              (uint64_t)MACNV_VK_MAX_PUSHES * sizeof(struct macnv_vk_push) +
	              2ull * MACNV_VK_MAX_SYNC_OPS * sizeof(struct macnv_vk_sync_op) <=
	      MACNV_MAX_PAYLOAD_BYTES);
}

/* Pack a VM_BIND with one tweak applied to a copy of the good op/sync arrays, and parse it. */
static int vk_bind_try(const struct macnv_vk_vm_bind_req *h, const struct macnv_vk_bind_op *ops,
                       const struct macnv_vk_sync_op *waits, const struct macnv_vk_sync_op *sigs)
{
	uint64_t len = sizeof(*h) + (uint64_t)h->nops * sizeof(*ops) +
	               ((uint64_t)h->nwaits + h->nsignals) * sizeof(*waits);
	uint8_t *buf = malloc((size_t)len);
	if (!buf)
		abort();
	memcpy(buf, h, sizeof(*h));
	memcpy(buf + sizeof(*h), ops, (size_t)h->nops * sizeof(*ops));
	memcpy(buf + sizeof(*h) + h->nops * sizeof(*ops), waits, h->nwaits * sizeof(*waits));
	memcpy(buf + sizeof(*h) + h->nops * sizeof(*ops) + h->nwaits * sizeof(*waits), sigs,
	       h->nsignals * sizeof(*sigs));
	struct macnv_vk_vm_bind_view v;
	int rc = macnv_wire_vk_parse_vm_bind(buf, (uint32_t)len, &v);
	free(buf);
	return rc;
}

static void test_vk_vm_bind(void)
{
	struct macnv_vk_bind_op ops[3];
	memset(ops, 0, sizeof(ops));
	ops[0] = (struct macnv_vk_bind_op){.op = MACNV_VK_BIND_MAP,
	                                   .bo_id = 5,
	                                   .va = 16ull << 20,
	                                   .range = 0x10000,
	                                   .bo_offset = 0x4000,
	                                   .pte_kind = MACNV_VK_PTE_KIND_GENERIC};
	ops[1] = (struct macnv_vk_bind_op){
		.op = MACNV_VK_BIND_MAP_SPARSE, .va = 32ull << 20, .range = 0x200000};
	ops[2] = (struct macnv_vk_bind_op){
		.op = MACNV_VK_BIND_UNMAP, .va = 16ull << 20, .range = 0x1000};
	struct macnv_vk_sync_op waits[2] = {{.sync_id = 1, .value = 9}, {.sync_id = 2, .value = 1}};
	struct macnv_vk_sync_op sigs[1] = {{.sync_id = 3, .value = 4}};
	struct macnv_vk_vm_bind_req h = {.vm_id = 1, .nops = 3, .nwaits = 2, .nsignals = 1};

	uint8_t *buf = NULL;
	uint32_t len = 0;
	CHECK_RC(macnv_wire_vk_pack_vm_bind(&h, ops, waits, sigs, &buf, &len), 0);
	CHECK(len == 16u + 3u * 40u + 3u * 16u);
	struct macnv_vk_vm_bind_view v;
	CHECK_RC(macnv_wire_vk_parse_vm_bind(buf, len, &v), 0);
	CHECK(v.hdr.nops == 3 && v.ops[0].bo_id == 5 && v.ops[2].op == MACNV_VK_BIND_UNMAP);
	CHECK(v.waits[1].sync_id == 2 && v.signals[0].value == 4);
	/* the exact length only */
	CHECK_RC(macnv_wire_vk_parse_vm_bind(buf, len - 1, &v), -MACNV_LX_EINVAL);
	uint8_t *longer = calloc(1, len + 8);
	memcpy(longer, buf, len);
	CHECK_RC(macnv_wire_vk_parse_vm_bind(longer, len + 8, &v), -MACNV_LX_EINVAL);
	free(longer);
	CHECK_RC(macnv_wire_vk_parse_vm_bind(buf, 15, &v), -MACNV_LX_EINVAL);
	/* a payload the parser would have to read unaligned is refused */
	uint8_t *odd = malloc(len + 1);
	memcpy(odd + 1, buf, len);
	CHECK_RC(macnv_wire_vk_parse_vm_bind(odd + 1, len, &v), -MACNV_LX_EINVAL);
	free(odd);
	free(buf);

	/* no ops and no syncs is a valid (empty) request */
	struct macnv_vk_vm_bind_req empty = {.vm_id = 2};
	CHECK_RC(vk_bind_try(&empty, ops, waits, sigs), 0);

	struct macnv_vk_vm_bind_req bad = h;
	bad.vm_id = 0;
	CHECK_RC(vk_bind_try(&bad, ops, waits, sigs), -MACNV_LX_EINVAL);

	/* each malformed op is refused */
	const struct {
		int field;
		uint64_t value;
	} tweaks[] = {
		{0, 0},                      /* unknown op kind */
		{0, 4},                      /* unknown op kind */
		{1, 0},                      /* MAP without a BO */
		{2, (16ull << 20) + 8},      /* unaligned va */
		{3, 0},                      /* empty range */
		{3, 0x10800},                /* unaligned range */
		{2, UINT64_MAX & ~0xfffull}, /* va + range wraps */
		{4, 0x4800},                 /* unaligned BO offset */
		{4, UINT64_MAX & ~0xfffull}, /* BO offset + range wraps */
		{5, 7},                      /* reserved kind */
		{5, 8},                      /* compressible generic */
		{5, 0x10},                   /* kind wider than four bits */
		{6, 1},                      /* reserved */
	};
	for (size_t i = 0; i < sizeof(tweaks) / sizeof(tweaks[0]); i++) {
		struct macnv_vk_bind_op t[3];
		memcpy(t, ops, sizeof(t));
		switch (tweaks[i].field) {
		case 0:
			t[0].op = (uint32_t)tweaks[i].value;
			break;
		case 1:
			t[0].bo_id = (uint32_t)tweaks[i].value;
			break;
		case 2:
			t[0].va = tweaks[i].value;
			break;
		case 3:
			t[0].range = tweaks[i].value;
			break;
		case 4:
			t[0].bo_offset = tweaks[i].value;
			break;
		case 5:
			t[0].pte_kind = (uint8_t)tweaks[i].value;
			break;
		default:
			t[0].reserved[6] = (uint8_t)tweaks[i].value;
			break;
		}
		CHECK_RC(vk_bind_try(&h, t, waits, sigs), -MACNV_LX_EINVAL);
	}
	/* UNMAP and MAP_SPARSE name no BO, offset or kind */
	for (int f = 0; f < 3; f++) {
		struct macnv_vk_bind_op t[3];
		memcpy(t, ops, sizeof(t));
		if (f == 0)
			t[1].bo_id = 5;
		else if (f == 1)
			t[2].bo_offset = 0x1000;
		else
			t[2].pte_kind = MACNV_VK_PTE_KIND_GENERIC;
		CHECK_RC(vk_bind_try(&h, t, waits, sigs), -MACNV_LX_EINVAL);
	}
	/* sync ops need an id and zero reserved */
	struct macnv_vk_sync_op w2[2];
	memcpy(w2, waits, sizeof(w2));
	w2[1].sync_id = 0;
	CHECK_RC(vk_bind_try(&h, ops, w2, sigs), -MACNV_LX_EINVAL);
	memcpy(w2, waits, sizeof(w2));
	w2[0].reserved = 1;
	CHECK_RC(vk_bind_try(&h, ops, w2, sigs), -MACNV_LX_EINVAL);

	/* counts over the limits are refused even when the length matches them */
	struct macnv_vk_bind_op *many = calloc(MACNV_VK_MAX_BIND_OPS + 1u, sizeof(*many));
	for (uint32_t i = 0; i <= MACNV_VK_MAX_BIND_OPS; i++)
		many[i] = ops[1];
	struct macnv_vk_vm_bind_req big = {.vm_id = 1, .nops = MACNV_VK_MAX_BIND_OPS};
	CHECK_RC(vk_bind_try(&big, many, waits, sigs), 0);
	big.nops++;
	CHECK_RC(vk_bind_try(&big, many, waits, sigs), -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_vk_pack_vm_bind(&big, many, waits, sigs, &buf, &len), -MACNV_LX_EINVAL);
	CHECK(buf == NULL && len == 0);
	free(many);
	/* counts that would wrap 32-bit size arithmetic */
	uint8_t hdr_only[16];
	struct macnv_vk_vm_bind_req wrap = {.vm_id = 1, .nops = 0x06666667u};
	memcpy(hdr_only, &wrap, sizeof(wrap));
	CHECK_RC(macnv_wire_vk_parse_vm_bind(hdr_only, 16, &v), -MACNV_LX_EINVAL);

	for (uint8_t kind = 1; kind <= 5; kind++) {
		ops[0].pte_kind = kind;
		CHECK_RC(macnv_wire_vk_pack_vm_bind(&h, ops, waits, sigs, &buf, &len), 0);
		CHECK_RC(macnv_wire_vk_parse_vm_bind(buf, len, &v), 0);
		CHECK(v.ops && v.ops[0].pte_kind == kind);
		free(buf);
	}
	/* packing never produces what the parser refuses */
	struct macnv_vk_bind_op badop = ops[0];
	badop.pte_kind = 0x0b;
	struct macnv_vk_vm_bind_req one = {.vm_id = 1, .nops = 1};
	CHECK_RC(macnv_wire_vk_pack_vm_bind(&one, &badop, NULL, NULL, &buf, &len),
	         -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_vk_pack_vm_bind(&one, NULL, NULL, NULL, &buf, &len), -MACNV_LX_EINVAL);
	CHECK_RC(macnv_wire_vk_parse_vm_bind(NULL, 16, &v), -MACNV_LX_EINVAL);
}

static void test_vk_exec(void)
{
	struct macnv_vk_push pushes[2] = {
		{.va = 0x10000000ull,
	         .size_bytes = 64,
	         .flags = MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN},
		{.va = 0x10001000ull, .size_bytes = 4, .flags = MACNV_VK_PUSH_NO_PREFETCH},
	};
	struct macnv_vk_sync_op waits[1] = {{.sync_id = 7, .value = 3}};
	struct macnv_vk_sync_op sigs[2] = {{.sync_id = 8, .value = 1}, {.sync_id = 9, .value = 2}};
	struct macnv_vk_exec_req h = {.chan_id = 4, .npushes = 2, .nwaits = 1, .nsignals = 2};
	uint8_t *buf = NULL;
	uint32_t len = 0;
	struct macnv_vk_exec_view v;

	CHECK_RC(macnv_wire_vk_pack_exec(&h, pushes, waits, sigs, &buf, &len), 0);
	CHECK(len == 16u + 2u * 16u + 3u * 16u);
	CHECK_RC(macnv_wire_vk_parse_exec(buf, len, &v), 0);
	CHECK(v.hdr.chan_id == 4 &&
	      v.pushes[0].flags == (MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN) &&
	      v.pushes[1].flags == MACNV_VK_PUSH_NO_PREFETCH);
	CHECK(v.waits[0].sync_id == 7 && v.signals[1].value == 2);
	CHECK_RC(macnv_wire_vk_parse_exec(buf, len - 16, &v), -MACNV_LX_EINVAL);
	free(buf);

	/* signals alone: no pushes at all */
	struct macnv_vk_exec_req sig_only = {.chan_id = 4, .nsignals = 1};
	CHECK_RC(macnv_wire_vk_pack_exec(&sig_only, NULL, NULL, sigs, &buf, &len), 0);
	CHECK_RC(macnv_wire_vk_parse_exec(buf, len, &v), 0);
	CHECK(v.pushes == NULL && v.waits == NULL && v.signals != NULL);
	free(buf);

	/* Valid MACNV_VK_PUSH_MIRROR_RANGE and MACNV_VK_PUSH_MIRROR_WRITE_RANGE pseudo-pushes. */
	struct macnv_vk_push range_pushes[3] = {
		{.va = MACNV_VK_MIRROR_VA_START,
	         .size_bytes = 256u * 1024u,
	         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = MACNV_VK_MIRROR_VA_START + 4096u,
	         .size_bytes = 8192u,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = 0x10000000ull, .size_bytes = 64, .flags = MACNV_VK_PUSH_MIRROR_SYNC},
	};
	struct macnv_vk_exec_req rh = {.chan_id = 4, .npushes = 3};
	CHECK_RC(macnv_wire_vk_pack_exec(&rh, range_pushes, NULL, NULL, &buf, &len), 0);
	CHECK_RC(macnv_wire_vk_parse_exec(buf, len, &v), 0);
	CHECK(v.hdr.npushes == 3 && v.pushes[0].flags == MACNV_VK_PUSH_MIRROR_RANGE &&
	      v.pushes[0].va == MACNV_VK_MIRROR_VA_START &&
	      v.pushes[0].size_bytes == 256u * 1024u &&
	      v.pushes[1].flags == MACNV_VK_PUSH_MIRROR_WRITE_RANGE &&
	      v.pushes[1].va == MACNV_VK_MIRROR_VA_START + 4096u &&
	      v.pushes[1].size_bytes == 8192u &&
	      v.pushes[2].flags == MACNV_VK_PUSH_MIRROR_SYNC);
	free(buf);

	const struct macnv_vk_push bad_pushes[] = {
		{.va = 0x10000000ull, .size_bytes = 0},
		{.va = 0x10000000ull, .size_bytes = 6},
		{.va = 0x10000002ull, .size_bytes = 8},
		{.va = 0x10000000ull, .size_bytes = 8, .flags = (1u << 3)},
		{.va = 0x10000000ull, .size_bytes = 8, .flags = (1u << 4)},
		{.va = 0x10000000ull, .size_bytes = 8, .flags = (1u << 5)},
		{.va = MACNV_VK_MIRROR_VA_START,
	         .size_bytes = 4096,
	         .flags = MACNV_VK_PUSH_MIRROR_RANGE | MACNV_VK_PUSH_MIRROR_SYNC},
		{.va = MACNV_VK_MIRROR_VA_START,
	         .size_bytes = 4096,
	         .flags = MACNV_VK_PUSH_MIRROR_RANGE | MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = MACNV_VK_MIRROR_VA_START,
	         .size_bytes = 4096,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE | MACNV_VK_PUSH_MIRROR_SYNC},
		{.va = MACNV_VK_MIRROR_VA_START,
	         .size_bytes = 4096,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE | MACNV_VK_PUSH_MIRROR_DRAIN},
		{.va = MACNV_VK_MIRROR_VA_START,
	         .size_bytes = 4096,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE | MACNV_VK_PUSH_NO_PREFETCH},
		{.va = MACNV_VK_MIRROR_VA_START,
	         .size_bytes = 0,
	         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = MACNV_VK_MIRROR_VA_START,
	         .size_bytes = 0,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = MACNV_VK_MIRROR_VA_START + 4,
	         .size_bytes = 4096,
	         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = MACNV_VK_MIRROR_VA_START + 4,
	         .size_bytes = 4096,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = MACNV_VK_MIRROR_VA_START,
	         .size_bytes = 4092,
	         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = MACNV_VK_MIRROR_VA_START,
	         .size_bytes = 4092,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = MACNV_VK_MIRROR_VA_END - 4096,
	         .size_bytes = 8192,
	         .flags = MACNV_VK_PUSH_MIRROR_RANGE},
		{.va = MACNV_VK_MIRROR_VA_END - 4096,
	         .size_bytes = 8192,
	         .flags = MACNV_VK_PUSH_MIRROR_WRITE_RANGE},
		{.va = UINT64_MAX - 3u, .size_bytes = 8},
	};
	for (size_t i = 0; i < sizeof(bad_pushes) / sizeof(bad_pushes[0]); i++) {
		struct macnv_vk_exec_req one = {.chan_id = 1, .npushes = 1};
		CHECK_RC(macnv_wire_vk_pack_exec(&one, &bad_pushes[i], NULL, NULL, &buf, &len),
		         -MACNV_LX_EINVAL);
	}
	struct macnv_vk_exec_req bad = h;
	bad.chan_id = 0;
	CHECK_RC(macnv_wire_vk_pack_exec(&bad, pushes, waits, sigs, &buf, &len), -MACNV_LX_EINVAL);
	bad = h;
	bad.nsignals = MACNV_VK_MAX_SYNC_OPS + 1u;
	CHECK_RC(macnv_wire_vk_pack_exec(&bad, pushes, waits, sigs, &buf, &len), -MACNV_LX_EINVAL);
	bad = h;
	bad.npushes = MACNV_VK_MAX_PUSHES + 1u;
	CHECK_RC(macnv_wire_vk_pack_exec(&bad, pushes, waits, sigs, &buf, &len), -MACNV_LX_EINVAL);

	struct macnv_vk_push *max = calloc(MACNV_VK_MAX_PUSHES, sizeof(*max));
	for (uint32_t i = 0; i < MACNV_VK_MAX_PUSHES; i++)
		max[i] = pushes[0];
	struct macnv_vk_exec_req full = {.chan_id = 1, .npushes = MACNV_VK_MAX_PUSHES};
	CHECK_RC(macnv_wire_vk_pack_exec(&full, max, NULL, NULL, &buf, &len), 0);
	CHECK_RC(macnv_wire_vk_parse_exec(buf, len, &v), 0);
	free(buf);
	free(max);
}

static void test_vk_sync_wait(void)
{
	struct macnv_vk_sync_op e[3] = {
		{.sync_id = 1, .value = 5}, {.sync_id = 2, .value = 6}, {.sync_id = 3, .value = 7}};
	struct macnv_vk_sync_wait_req h = {
		.count = 3, .flags = MACNV_VK_WAIT_ANY, .timeout_ns = 1000};
	uint8_t *buf = NULL;
	uint32_t len = 0;
	struct macnv_vk_sync_wait_view v;

	CHECK_RC(macnv_wire_vk_pack_sync_wait(&h, e, &buf, &len), 0);
	CHECK(len == 16u + 3u * 16u);
	CHECK_RC(macnv_wire_vk_parse_sync_wait(buf, len, &v), 0);
	CHECK(v.hdr.flags == MACNV_VK_WAIT_ANY && v.entries[2].value == 7);
	CHECK_RC(macnv_wire_vk_parse_sync_wait(buf, len + 0u - 1u, &v), -MACNV_LX_EINVAL);
	free(buf);

	struct macnv_vk_sync_wait_req bad = h;
	bad.count = 0;
	CHECK_RC(macnv_wire_vk_pack_sync_wait(&bad, e, &buf, &len), -MACNV_LX_EINVAL);
	bad = h;
	bad.flags = 2;
	CHECK_RC(macnv_wire_vk_pack_sync_wait(&bad, e, &buf, &len), -MACNV_LX_EINVAL);
	bad = h;
	bad.count = MACNV_VK_MAX_WAIT_ENTRIES + 1u;
	CHECK_RC(macnv_wire_vk_pack_sync_wait(&bad, e, &buf, &len), -MACNV_LX_EINVAL);
	e[1].sync_id = 0;
	CHECK_RC(macnv_wire_vk_pack_sync_wait(&h, e, &buf, &len), -MACNV_LX_EINVAL);
	CHECK(buf == NULL && len == 0);
}

/* Replies to VK_BO_ALLOC by request id: 1 with a slab fd, 2 without, 3 a daemon error carrying
 * an fd anyway, 4 a short payload with an fd, 5 a stray request id. */
static void *vk_slab_server(void *arg)
{
	int fd = *(int *)arg;
	for (;;) {
		struct macnv_msg_hdr h;
		uint8_t *p = NULL;
		if (macnv_wire_recv(fd, &h, &p, NULL, NULL, 0) != 0)
			break;
		free(p);
		struct macnv_vk_bo_alloc_resp resp = {.bo_id = 7,
		                                      .slab_id = 3,
		                                      .actual_size = 0x4000,
		                                      .slab_offset = 0x8000,
		                                      .slab_total_size = 0x40000};
		struct macnv_slab_desc d = {.slab_id = 3, .slab_size = 0x40000};
		struct macnv_msg_hdr r = make_hdr(h.op, 0, h.req_id, sizeof(resp));
		uint8_t *bundle = NULL;
		uint32_t blen = 0;
		const void *rp = &resp;
		int rfd = -1;
		if (h.req_id == 1 || h.req_id == 3 || h.req_id == 4) {
			rfd = make_slab_file(3, 0x40000);
			if (macnv_wire_pack_slab_bundle(&d, 1, &resp,
			                                h.req_id == 4 ? 8u : sizeof(resp), &bundle,
			                                &blen) != 0)
				abort();
			r.flags = MACNV_FLAG_HAS_SLAB_FDS;
			r.payload_len = blen;
			rp = bundle;
		}
		if (h.req_id == 3)
			r.status = -MACNV_LX_ENOSPC;
		if (h.req_id == 5)
			r.req_id = 99;
		int rc = macnv_wire_send(fd, &r, rp, rfd >= 0 ? &rfd : NULL, rfd >= 0 ? 1 : 0);
		if (rfd >= 0)
			close(rfd);
		free(bundle);
		if (rc != 0)
			break;
	}
	return NULL;
}

static void test_vk_call_slab(void)
{
	int before = count_open_fds();
	int sv[2];
	make_pair(sv);
	pthread_t t;
	CHECK(pthread_create(&t, NULL, vk_slab_server, &sv[1]) == 0);

	struct macnv_vk_bo_alloc_req q = {.vm_id = 1, .flags = MACNV_VK_BO_GART, .size = 0x4000};
	struct macnv_vk_bo_alloc_resp resp;
	struct macnv_slab_desc d;
	int sfd = -2;
	int32_t st = 1;

	CHECK_RC(macnv_wire_call_slab(sv[0], MACNV_OP_VK_BO_ALLOC, 1, &q, sizeof(q), &resp,
	                              sizeof(resp), &sfd, &d, &st),
	         0);
	CHECK(st == 0 && resp.bo_id == 7 && resp.slab_offset == 0x8000 && d.slab_id == 3 &&
	      d.slab_size == 0x40000 && sfd >= 0);
	if (sfd >= 0) {
		check_slab_fd(sfd, 3, 0x40000);
		close(sfd);
	}
	CHECK_RC(macnv_wire_call_slab(sv[0], MACNV_OP_VK_BO_ALLOC, 2, &q, sizeof(q), &resp,
	                              sizeof(resp), &sfd, &d, &st),
	         0);
	CHECK(st == 0 && resp.bo_id == 7 && sfd == -1 && d.slab_size == 0);
	/* a daemon error: status reported, any fd closed, nothing filled */
	CHECK_RC(macnv_wire_call_slab(sv[0], MACNV_OP_VK_BO_ALLOC, 3, &q, sizeof(q), &resp,
	                              sizeof(resp), &sfd, &d, &st),
	         0);
	CHECK(st == -MACNV_LX_ENOSPC && sfd == -1 && resp.bo_id == 0);
	/* a reply of the wrong size is a protocol error, and its fd is closed */
	CHECK_RC(macnv_wire_call_slab(sv[0], MACNV_OP_VK_BO_ALLOC, 4, &q, sizeof(q), &resp,
	                              sizeof(resp), &sfd, &d, &st),
	         -MACNV_LX_EPROTO);
	CHECK(sfd == -1);
	CHECK_RC(macnv_wire_call_slab(sv[0], MACNV_OP_VK_BO_ALLOC, 5, &q, sizeof(q), &resp,
	                              sizeof(resp), &sfd, &d, &st),
	         -MACNV_LX_EPROTO);
	CHECK_RC(macnv_wire_call_slab(sv[0], MACNV_OP_VK_BO_ALLOC, 6, &q, sizeof(q), NULL,
	                              sizeof(resp), &sfd, &d, &st),
	         -MACNV_LX_EINVAL);

	close(sv[0]);
	pthread_join(t, NULL);
	close(sv[1]);
	CHECK(count_open_fds() == before);
}

static void test_vk_raw_fds(void)
{
	int sv[2];
	int pipe_fds[2];
	int before = count_open_fds();

	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pipe_fds) == 0);
	const char token[] = "MCNVFD01";
	CHECK(send(pipe_fds[0], token, 8, 0) == 8);

	/* 1. Send/recv MACNV_FLAG_HAS_FDS with 0-byte payload (export reply shape). */
	struct macnv_msg_hdr sh = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = MACNV_OP_VK_BO_EXPORT,
		.flags = MACNV_FLAG_HAS_FDS,
		.req_id = 41,
		.payload_len = 0,
	};
	CHECK(macnv_wire_send(sv[0], &sh, NULL, &pipe_fds[1], 1) == 0);

	struct macnv_msg_hdr rh;
	uint8_t *rp = NULL;
	int rfd = -1;
	uint32_t rnfds = 99;
	CHECK(macnv_wire_recv(sv[1], &rh, &rp, &rfd, &rnfds, 1) == 0);
	CHECK(rh.op == MACNV_OP_VK_BO_EXPORT);
	CHECK(rh.flags == MACNV_FLAG_HAS_FDS);
	CHECK(rh.req_id == 41);
	CHECK(rh.payload_len == 0);
	CHECK(rp == NULL);
	CHECK(rnfds == 1);
	CHECK(rfd >= 0);
	char peeked[8] = {0};
	CHECK(recv(rfd, peeked, sizeof(peeked), MSG_PEEK | MSG_DONTWAIT) ==
	      (ssize_t)sizeof(peeked));
	CHECK(memcmp(peeked, token, 8) == 0);

	/* 2. Send/recv MACNV_FLAG_HAS_FDS with 8-byte payload (import request shape). */
	struct macnv_vk_bo_import_req ireq = {.vm_id = 7, .flags = 0};
	struct macnv_msg_hdr ih = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = MACNV_OP_VK_BO_IMPORT,
		.flags = MACNV_FLAG_HAS_FDS,
		.req_id = 42,
		.payload_len = sizeof(ireq),
	};
	CHECK(macnv_wire_send(sv[0], &ih, &ireq, &rfd, 1) == 0);
	close(rfd);
	rfd = -1;
	CHECK(macnv_wire_recv(sv[1], &rh, &rp, &rfd, &rnfds, 1) == 0);
	CHECK(rh.op == MACNV_OP_VK_BO_IMPORT);
	CHECK(rh.flags == MACNV_FLAG_HAS_FDS);
	CHECK(rh.payload_len == sizeof(ireq));
	CHECK(rnfds == 1);
	CHECK(rp != NULL);
	if (rp) {
		struct macnv_vk_bo_import_req got;
		memcpy(&got, rp, sizeof(got));
		CHECK(got.vm_id == 7);
		CHECK(got.flags == 0);
	}
	free(rp);
	close(rfd);

	/* 3. Validation: mutual exclusion and nfds/flag mismatches. */
	sh.flags = MACNV_FLAG_HAS_FDS | MACNV_FLAG_HAS_SLAB_FDS;
	CHECK(macnv_wire_send(sv[0], &sh, NULL, &pipe_fds[1], 1) == -MACNV_LX_EINVAL);
	sh.flags = MACNV_FLAG_HAS_FDS;
	CHECK(macnv_wire_send(sv[0], &sh, NULL, NULL, 0) == -MACNV_LX_EINVAL);
	sh.flags = 0;
	CHECK(macnv_wire_send(sv[0], &sh, NULL, &pipe_fds[1], 1) == -MACNV_LX_EINVAL);

	/* 4. macnv_wire_call rejects MACNV_FLAG_HAS_FDS in flags or on reply without leaking fd. */
	uint8_t *call_resp = NULL;
	uint32_t call_len = 0;
	int32_t st = 0;
	CHECK(macnv_wire_call(sv[0], MACNV_OP_VK_BO_EXPORT, MACNV_FLAG_HAS_FDS, 76, NULL, 0,
	                      &call_resp, &call_len, &st) == -MACNV_LX_EINVAL);
	struct macnv_msg_hdr bad_reply = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = MACNV_OP_VK_BO_EXPORT,
		.flags = MACNV_FLAG_HAS_FDS,
		.req_id = 77,
		.payload_len = 0,
	};
	CHECK(macnv_wire_send(sv[1], &bad_reply, NULL, &pipe_fds[1], 1) == 0);
	CHECK(macnv_wire_call(sv[0], MACNV_OP_VK_BO_EXPORT, 0, 77, NULL, 0, &call_resp, &call_len,
	                      &st) == -MACNV_LX_EPROTO);
	CHECK(call_resp == NULL);
	/* Drain the sent request from sv[1]. */
	CHECK(macnv_wire_recv(sv[1], &rh, &rp, NULL, NULL, 0) == 0);
	free(rp);

	close(pipe_fds[0]);
	close(pipe_fds[1]);
	close(sv[0]);
	close(sv[1]);
	CHECK(count_open_fds() == before);
}

static void test_version_match(void)
{
	char msg[192];

	/* Exact release and dev matches succeed with cleared msg. */
	msg[0] = 'x';
	CHECK(macnv_wire_check_version_match("0.3.3", "0.3.3", msg, sizeof(msg)) == 0);
	CHECK(msg[0] == '\0');
	CHECK(macnv_wire_check_version_match("0.1.0-dev", "0.1.0-dev", msg, sizeof(msg)) == 0);
	/* NULL / empty client_version defaults to compiled-in MACNV_VERSION. */
	CHECK(macnv_wire_check_version_match(NULL, MACNV_VERSION, msg, sizeof(msg)) == 0);
	CHECK(macnv_wire_check_version_match(NULL, "", msg, sizeof(msg)) ==
	      (strcmp(MACNV_VERSION, "0.1.0-dev") == 0 ? 0 : 1));
	CHECK(macnv_wire_check_version_match("0.1.0-dev", "", msg, sizeof(msg)) == 0);

	/* Versions >= 16 bytes match their 15-char wire-truncated daemon_version. */
	CHECK(macnv_wire_check_version_match("0.3.3-preview.10", "0.3.3-preview.1", msg,
	                                     sizeof(msg)) == 0);
	CHECK(msg[0] == '\0');
	CHECK(macnv_wire_check_version_match("0.3.3-preview.10", "0.3.3-preview.2", msg,
	                                     sizeof(msg)) == 1);
	CHECK(strstr(msg, "0.3.3-preview.2") != NULL && strstr(msg, "0.3.3-preview.10") != NULL);

	/* Release client against legacy daemon (empty daemon_version) warns. */
	CHECK(macnv_wire_check_version_match("0.3.3", "", msg, sizeof(msg)) == 1);
	CHECK(strstr(msg, "<= 0.3.2") != NULL && strstr(msg, "0.3.3") != NULL &&
	      strstr(msg, "macnv service restart") != NULL);

	/* Mismatched versions warn and name both versions. */
	CHECK(macnv_wire_check_version_match("0.3.3", "0.3.1", msg, sizeof(msg)) == 1);
	CHECK(strstr(msg, "0.3.1") != NULL && strstr(msg, "0.3.3") != NULL &&
	      strstr(msg, "macnv service restart") != NULL);

	/* Control characters are stripped before comparing/printing; all-control is invalid. */
	CHECK(macnv_wire_check_version_match("0.3.3", "0.3.3\n", msg, sizeof(msg)) == 0);
	CHECK(macnv_wire_check_version_match("0.3.3", "\x1b\n\r", msg, sizeof(msg)) == 1);
	CHECK(strstr(msg, "invalid version") != NULL && strchr(msg, '\x1b') == NULL);

	/* NULL / zero-sized output buffer is safe. */
	CHECK(macnv_wire_check_version_match("0.3.3", "0.3.1", NULL, 0) == 1);
	CHECK(macnv_wire_check_version_match("0.3.3", "0.3.1", msg, 0) == 1);
}

int main(void)
{
	test_layout();
	test_version_match();
	test_roundtrip_basic();
	test_large_payloads();
	test_nonblocking();
	test_slab_bundle_fds();
	test_split_header_with_fds();
	test_bundle_pack_unpack();
	test_noreply_burst();
	test_call();
	test_malformed();
	test_send_validation();
	test_sigpipe();
	test_connect_and_telemetry();
	test_vk_info_cached();
	test_vk_layout();
	test_vk_vm_bind();
	test_vk_exec();
	test_vk_sync_wait();
	test_vk_call_slab();
	test_vk_raw_fds();

	if (g_fail) {
		fprintf(stderr, "test_macnv_wire: FAIL (%d check(s))\n", g_fail);
		return 1;
	}
	printf("test_macnv_wire: PASS\n");
	return 0;
}
