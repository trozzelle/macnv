/*
 * macnv wire protocol (Wire v3): framing, slab bundle and client helpers.
 *
 * SOCK_STREAM + SCM_RIGHTS exact framing: fds travel only on the 24-byte header, every received
 * fd is close-on-exec, and every received fd is closed on any validation or transport error.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv/wire.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#ifdef __APPLE__
#include <mach/vm_inherit.h>
#endif
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <unistd.h>

#ifdef MSG_NOSIGNAL
#define MACNV_SEND_FLAGS MSG_NOSIGNAL
#else
#define MACNV_SEND_FLAGS 0
#endif

/* The receiver tolerates more fds than the protocol allows so that it can close all of them. */
#define MACNV_RECV_CMSG_MAX_FDS 64u

#ifndef MACNV_VERSION
#define MACNV_VERSION "0.1.0-dev"
#endif

static void sanitize_version_str(const char *raw, char *out, size_t out_sz)
{
	if (!out || out_sz == 0)
		return;
	size_t n = 0;
	if (raw) {
		for (size_t i = 0; raw[i] != '\0' && n + 1u < out_sz; ++i) {
			unsigned char c = (unsigned char)raw[i];
			if (c >= 0x21u && c <= 0x7eu)
				out[n++] = (char)c;
		}
	}
	out[n] = '\0';
}

int macnv_wire_check_version_match(const char *client_version, const char *daemon_version,
                                   char *msg, size_t msg_sz)
{
	char client_clean[32];
	char client_wire[sizeof(((struct macnv_telemetry_resp *)0)->daemon_version)];
	char daemon_clean[sizeof(((struct macnv_telemetry_resp *)0)->daemon_version)];
	const char *cv = (client_version && client_version[0]) ? client_version : MACNV_VERSION;
	sanitize_version_str(cv, client_clean, sizeof(client_clean));
	sanitize_version_str(cv, client_wire, sizeof(client_wire));
	sanitize_version_str(daemon_version, daemon_clean, sizeof(daemon_clean));

	if (msg && msg_sz > 0)
		msg[0] = '\0';

	if (daemon_clean[0] != '\0') {
		if (strcmp(daemon_clean, client_wire) == 0)
			return 0;
		if (msg && msg_sz > 0)
			snprintf(msg, msg_sz,
			         "running macnvd is version %s, client is version %s; "
			         "run 'macnv service restart'",
			         daemon_clean, client_clean);
		return 1;
	}

	if (daemon_version && daemon_version[0] != '\0') {
		if (msg && msg_sz > 0)
			snprintf(
				msg, msg_sz,
				"running macnvd reported an invalid version, client is version %s; "
				"run 'macnv service restart'",
				client_clean);
		return 1;
	}

	if (strcmp(client_clean, "0.1.0-dev") == 0)
		return 0;

	if (msg && msg_sz > 0)
		snprintf(msg, msg_sz,
		         "running macnvd did not report its version (<= 0.3.2), client is version "
		         "%s; "
		         "run 'macnv service restart'",
		         client_clean);
	return 1;
}

void macnv_wire_warn_daemon_version(const char *client_label, const char *daemon_version)
{
	static atomic_flag warned = ATOMIC_FLAG_INIT;
	char msg[192];
	if (macnv_wire_check_version_match(MACNV_VERSION, daemon_version, msg, sizeof(msg)) == 0)
		return;
	if (!atomic_flag_test_and_set(&warned)) {
		const char *label = (client_label && client_label[0]) ? client_label : "client";
		fprintf(stderr, "[macnv] warning (%s): %s\n", label, msg);
	}
}

/* ------------------------------------------------------------------------- */
/* Host errno -> Linux asm-generic errno                                      */
/* ------------------------------------------------------------------------- */

struct errno_entry {
	int host_err;
	int lx_err;
};

static const struct errno_entry k_errno_table[] = {
	{EPERM, MACNV_LX_EPERM},
	{ENOENT, MACNV_LX_ENOENT},
	{ESRCH, MACNV_LX_ESRCH},
	{EINTR, MACNV_LX_EINTR},
	{EIO, MACNV_LX_EIO},
	{ENXIO, MACNV_LX_ENXIO},
	{E2BIG, MACNV_LX_E2BIG},
	{ENOEXEC, MACNV_LX_ENOEXEC},
	{EBADF, MACNV_LX_EBADF},
	{ECHILD, MACNV_LX_ECHILD},
	{EAGAIN, MACNV_LX_EAGAIN},
	{ENOMEM, MACNV_LX_ENOMEM},
	{EACCES, MACNV_LX_EACCES},
	{EFAULT, MACNV_LX_EFAULT},
	{EBUSY, MACNV_LX_EBUSY},
	{EEXIST, MACNV_LX_EEXIST},
	{EXDEV, MACNV_LX_EXDEV},
	{ENODEV, MACNV_LX_ENODEV},
	{ENOTDIR, MACNV_LX_ENOTDIR},
	{EISDIR, MACNV_LX_EISDIR},
	{EINVAL, MACNV_LX_EINVAL},
	{ENFILE, MACNV_LX_ENFILE},
	{EMFILE, MACNV_LX_EMFILE},
	{ENOTTY, MACNV_LX_ENOTTY},
	{EFBIG, MACNV_LX_EFBIG},
	{ENOSPC, MACNV_LX_ENOSPC},
	{ESPIPE, MACNV_LX_ESPIPE},
	{EROFS, MACNV_LX_EROFS},
	{EMLINK, MACNV_LX_EMLINK},
	{EPIPE, MACNV_LX_EPIPE},
	{EDOM, MACNV_LX_EDOM},
	{ERANGE, MACNV_LX_ERANGE},
	{EDEADLK, MACNV_LX_EDEADLK},
	{ENAMETOOLONG, MACNV_LX_ENAMETOOLONG},
	{ENOSYS, MACNV_LX_ENOSYS},
#ifdef ETIME
	{ETIME, MACNV_LX_ETIME},
#endif
	{EPROTO, MACNV_LX_EPROTO},
	{EOVERFLOW, MACNV_LX_EOVERFLOW},
	{ENOTSOCK, MACNV_LX_ENOTSOCK},
	{EMSGSIZE, MACNV_LX_EMSGSIZE},
	{EOPNOTSUPP, MACNV_LX_EOPNOTSUPP},
	{ECONNABORTED, MACNV_LX_ECONNABORTED},
	{ECONNRESET, MACNV_LX_ECONNRESET},
	{ENOBUFS, MACNV_LX_ENOBUFS},
	{ESHUTDOWN, MACNV_LX_ESHUTDOWN},
	{ETIMEDOUT, MACNV_LX_ETIMEDOUT},
	{ECONNREFUSED, MACNV_LX_ECONNREFUSED},
	{EALREADY, MACNV_LX_EALREADY},
	{EINPROGRESS, MACNV_LX_EINPROGRESS},
	{EDQUOT, MACNV_LX_EDQUOT},
	{ECANCELED, MACNV_LX_ECANCELED},
};

/* Positive Linux errno magnitude for a host errno; unknown values map to EIO. */
static int lx_errno(int host_errno)
{
	if (host_errno == EWOULDBLOCK)
		return MACNV_LX_EAGAIN;
	for (size_t i = 0; i < sizeof(k_errno_table) / sizeof(k_errno_table[0]); i++) {
		if (k_errno_table[i].host_err == host_errno)
			return k_errno_table[i].lx_err;
	}
	return MACNV_LX_EIO;
}

/* ------------------------------------------------------------------------- */
/* Socket helpers                                                             */
/* ------------------------------------------------------------------------- */

static void close_fds(int *fds, uint32_t nfds)
{
	for (uint32_t i = 0; i < nfds; i++) {
		if (fds[i] >= 0) {
			close(fds[i]);
			fds[i] = -1;
		}
	}
}

/* Set once per socket at creation or accept: Linux suppresses SIGPIPE per send with MSG_NOSIGNAL,
 * macOS per socket with SO_NOSIGPIPE. */
static void suppress_sigpipe(int fd)
{
#ifdef SO_NOSIGPIPE
	int one = 1;
	(void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
	(void)fd;
#endif
}

static int64_t monotonic_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * INT64_C(1000) + ts.tv_nsec / 1000000;
}

/*
 * Called after EAGAIN. A non-blocking descriptor is waited on with poll(); a blocking one only
 * gets EAGAIN when SO_RCVTIMEO/SO_SNDTIMEO expired.
 */
static int wait_ready(int fd, short events, int64_t deadline)
{
	int fl = fcntl(fd, F_GETFL, 0);
	if (fl < 0)
		return -lx_errno(errno);
	if (!(fl & O_NONBLOCK))
		return -MACNV_LX_ETIMEDOUT;

	struct pollfd pfd = {.fd = fd, .events = events, .revents = 0};
	for (;;) {
		int64_t left = deadline ? deadline - monotonic_ms() : -1;
		if (deadline && left <= 0)
			return -MACNV_LX_ETIMEDOUT;
		int pr = poll(&pfd, 1, (int)left);
		if (!pr)
			return -MACNV_LX_ETIMEDOUT;
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			return -lx_errno(errno);
		}
		if (pfd.revents & POLLNVAL)
			return -MACNV_LX_EBADF;
		return 0;
	}
}

/*
 * Send every iovec byte. `ctrl`/`ctrllen` (SCM_RIGHTS) ride only on the first sendmsg() and are
 * dropped once any byte has been accepted.
 */
static int send_iov_all(int fd, struct iovec *iov, int iovcnt, void *ctrl, size_t ctrllen,
                        int64_t deadline)
{
	int idx = 0;

	while (idx < iovcnt) {
		if (deadline && monotonic_ms() >= deadline)
			return -MACNV_LX_ETIMEDOUT;
		if (iov[idx].iov_len == 0) {
			idx++;
			continue;
		}
		struct msghdr msg;
		memset(&msg, 0, sizeof(msg));
		msg.msg_iov = &iov[idx];
		msg.msg_iovlen = iovcnt - idx;
		if (ctrl) {
			msg.msg_control = ctrl;
			msg.msg_controllen = (socklen_t)ctrllen;
		}

		ssize_t n = sendmsg(fd, &msg, MACNV_SEND_FLAGS);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			if (errno == EAGAIN || errno == EWOULDBLOCK) {
				int rc = wait_ready(fd, POLLOUT, deadline);
				if (rc != 0)
					return rc;
				continue;
			}
			return -lx_errno(errno);
		}
		if (n == 0)
			return -MACNV_LX_EIO;
		ctrl = NULL;

		size_t rem = (size_t)n;
		while (idx < iovcnt && rem > 0) {
			if (rem < iov[idx].iov_len) {
				iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
				iov[idx].iov_len -= rem;
				rem = 0;
			} else {
				rem -= iov[idx].iov_len;
				idx++;
			}
		}
	}
	return 0;
}

static int recv_all(int fd, void *buf, size_t len, int64_t deadline)
{
	uint8_t *p = (uint8_t *)buf;
	while (len > 0) {
		if (deadline && monotonic_ms() >= deadline)
			return -MACNV_LX_ETIMEDOUT;
		ssize_t n = recv(fd, p, len, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			if (errno == EAGAIN || errno == EWOULDBLOCK) {
				int rc = wait_ready(fd, POLLIN, deadline);
				if (rc != 0)
					return rc;
				continue;
			}
			return -lx_errno(errno);
		}
		if (n == 0)
			return -MACNV_LX_ECONNRESET;
		p += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

/*
 * Read exactly sizeof(*hdr) bytes with recvmsg(), collecting any SCM_RIGHTS fds (at most
 * MACNV_MAX_WIRE_SLABS; `fds` must have that capacity). On failure every fd is closed.
 */
static int recv_hdr_with_fds(int fd, struct macnv_msg_hdr *hdr, int *fds, uint32_t *nfds_out,
                             int64_t deadline)
{
	uint8_t *dst = (uint8_t *)hdr;
	size_t got = 0;
	uint32_t nf = 0;
	bool proto = false;

	while (got < sizeof(*hdr) && !proto) {
		if (deadline && monotonic_ms() >= deadline) {
			close_fds(fds, nf);
			return -MACNV_LX_ETIMEDOUT;
		}
		struct iovec iov = {
			.iov_base = dst + got,
			.iov_len = sizeof(*hdr) - got,
		};
		union {
			struct cmsghdr align;
			uint8_t buf[CMSG_SPACE(sizeof(int) * MACNV_RECV_CMSG_MAX_FDS)];
		} cbuf;
		memset(&cbuf, 0, sizeof(cbuf));

		struct msghdr msg;
		memset(&msg, 0, sizeof(msg));
		msg.msg_iov = &iov;
		msg.msg_iovlen = 1;
		msg.msg_control = cbuf.buf;
		msg.msg_controllen = sizeof(cbuf.buf);

		ssize_t n = recvmsg(fd, &msg, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			int rc;
			if (errno == EAGAIN || errno == EWOULDBLOCK) {
				rc = wait_ready(fd, POLLIN, deadline);
				if (rc == 0)
					continue;
			} else {
				rc = -lx_errno(errno);
			}
			close_fds(fds, nf);
			return rc;
		}
		if (n == 0) {
			close_fds(fds, nf);
			return -MACNV_LX_ECONNRESET;
		}
		got += (size_t)n;

		if (msg.msg_flags & MSG_CTRUNC)
			proto = true;

		/*
		 * Clamp every cmsg to msg_controllen: on Darwin a truncated control buffer leaves
		 * cmsg_len at the sender's untruncated length.
		 */
		const uint8_t *ctrl_end = (const uint8_t *)msg.msg_control + msg.msg_controllen;
		for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
			const uint8_t *cm_base = (const uint8_t *)cm;
			if (cm_base + CMSG_LEN(0) > ctrl_end || cm->cmsg_len < CMSG_LEN(0)) {
				proto = true;
				break;
			}
			if (cm->cmsg_level != SOL_SOCKET || cm->cmsg_type != SCM_RIGHTS)
				continue;

			const uint8_t *data = (const uint8_t *)CMSG_DATA(cm);
			size_t avail = (size_t)(ctrl_end - data);
			size_t claimed = (size_t)(cm->cmsg_len - CMSG_LEN(0));
			if (claimed > avail)
				proto = true;
			size_t count = ((claimed < avail) ? claimed : avail) / sizeof(int);
			for (size_t i = 0; i < count; i++) {
				int rfd = -1;
				memcpy(&rfd, data + i * sizeof(int), sizeof(int));
				if (!proto && nf < MACNV_MAX_WIRE_SLABS) {
					(void)fcntl(rfd, F_SETFD, FD_CLOEXEC);
					fds[nf++] = rfd;
				} else {
					close(rfd);
					proto = true;
				}
			}
			if (claimed > avail)
				break;
		}
	}

	if (proto) {
		close_fds(fds, nf);
		return -MACNV_LX_EPROTO;
	}
	*nfds_out = nf;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Framing                                                                    */
/* ------------------------------------------------------------------------- */

int macnv_wire_send(int fd, const struct macnv_msg_hdr *hdr, const void *payload, const int *fds,
                    uint32_t nfds)
{
	if (!hdr || hdr->magic != MACNV_WIRE_MAGIC || hdr->version != MACNV_WIRE_VERSION)
		return -MACNV_LX_EINVAL;
	if (hdr->payload_len > MACNV_MAX_PAYLOAD_BYTES)
		return -MACNV_LX_EMSGSIZE;
	if (hdr->payload_len > 0 && !payload)
		return -MACNV_LX_EINVAL;
	if (nfds > MACNV_MAX_WIRE_SLABS || (nfds > 0 && !fds))
		return -MACNV_LX_EINVAL;
	bool has_slab_fds = (hdr->flags & MACNV_FLAG_HAS_SLAB_FDS) != 0;
	bool has_raw_fds = (hdr->flags & MACNV_FLAG_HAS_FDS) != 0;
	if (has_slab_fds && has_raw_fds)
		return -MACNV_LX_EINVAL;
	if ((has_slab_fds || has_raw_fds) != (nfds > 0))
		return -MACNV_LX_EINVAL;

	struct iovec iov[2] = {
		{.iov_base = (void *)(uintptr_t)hdr, .iov_len = sizeof(*hdr)},
		{.iov_base = (void *)(uintptr_t)payload, .iov_len = hdr->payload_len},
	};

	if (nfds == 0)
		return send_iov_all(fd, iov, 2, NULL, 0, 0);

	/* fds ride only on the header sendmsg(); the payload follows separately */
	union {
		struct cmsghdr align;
		uint8_t buf[CMSG_SPACE(sizeof(int) * MACNV_MAX_WIRE_SLABS)];
	} cbuf;
	memset(&cbuf, 0, sizeof(cbuf));

	size_t ctrllen = CMSG_SPACE(sizeof(int) * nfds);
	struct msghdr probe;
	memset(&probe, 0, sizeof(probe));
	probe.msg_control = cbuf.buf;
	probe.msg_controllen = (socklen_t)ctrllen;
	struct cmsghdr *cm = CMSG_FIRSTHDR(&probe);
	cm->cmsg_level = SOL_SOCKET;
	cm->cmsg_type = SCM_RIGHTS;
	cm->cmsg_len = (socklen_t)CMSG_LEN(sizeof(int) * nfds);
	memcpy(CMSG_DATA(cm), fds, sizeof(int) * nfds);

	int rc = send_iov_all(fd, &iov[0], 1, cbuf.buf, ctrllen, 0);
	if (rc != 0)
		return rc;
	return send_iov_all(fd, &iov[1], 1, NULL, 0, 0);
}

int macnv_wire_recv(int fd, struct macnv_msg_hdr *hdr_out, uint8_t **payload_out, int *fds_out,
                    uint32_t *nfds_out, uint32_t max_fds)
{
	if (!hdr_out || !payload_out || (max_fds > 0 && !fds_out))
		return -MACNV_LX_EINVAL;
	*payload_out = NULL;
	if (nfds_out)
		*nfds_out = 0;

	int local[MACNV_MAX_WIRE_SLABS];
	uint32_t nf = 0;
	int rc = recv_hdr_with_fds(fd, hdr_out, local, &nf, 0);
	if (rc != 0)
		return rc;

	const struct macnv_msg_hdr *h = hdr_out;
	bool has_slab_fds = (h->flags & MACNV_FLAG_HAS_SLAB_FDS) != 0;
	bool has_raw_fds = (h->flags & MACNV_FLAG_HAS_FDS) != 0;
	if (h->magic != MACNV_WIRE_MAGIC || h->version != MACNV_WIRE_VERSION) {
		rc = -MACNV_LX_EPROTO;
	} else if (h->payload_len > MACNV_MAX_PAYLOAD_BYTES) {
		rc = -MACNV_LX_EMSGSIZE;
	} else if ((has_slab_fds && has_raw_fds) || ((has_slab_fds || has_raw_fds) != (nf > 0)) ||
	           nf > max_fds) {
		rc = -MACNV_LX_EPROTO;
	} else if (has_slab_fds && (uint64_t)h->payload_len <
	                                   sizeof(struct macnv_slab_bundle_hdr) +
	                                           (uint64_t)nf * sizeof(struct macnv_slab_desc)) {
		rc = -MACNV_LX_EPROTO;
	}
	if (rc != 0) {
		close_fds(local, nf);
		return rc;
	}

	uint8_t *payload = NULL;
	if (h->payload_len > 0) {
		payload = (uint8_t *)malloc(h->payload_len);
		if (!payload) {
			close_fds(local, nf);
			return -MACNV_LX_ENOMEM;
		}
		rc = recv_all(fd, payload, h->payload_len, 0);
		if (rc != 0) {
			free(payload);
			close_fds(local, nf);
			return rc;
		}
	}

	if (nf > 0)
		memcpy(fds_out, local, sizeof(int) * nf);
	if (nfds_out)
		*nfds_out = nf;
	*payload_out = payload;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Slab bundle                                                                */
/* ------------------------------------------------------------------------- */

/* Descriptors must already have been copied out of untrusted memory. */
static int validate_slab_descs(const struct macnv_slab_desc *descs, uint32_t nslabs)
{
	uint32_t seen = 0;
	for (uint32_t i = 0; i < nslabs; i++) {
		uint32_t sid = descs[i].slab_id;
		if (sid >= MACNV_MAX_WIRE_SLABS || descs[i].reserved != 0 ||
		    descs[i].slab_size == 0 || (seen & (1u << sid)) != 0)
			return -MACNV_LX_EINVAL;
		seen |= 1u << sid;
	}
	return 0;
}

int macnv_wire_pack_slab_bundle(const struct macnv_slab_desc *descs, uint32_t nslabs,
                                const void *op_payload, uint32_t op_len, uint8_t **out_buf,
                                uint32_t *out_len)
{
	if (!out_buf || !out_len)
		return -MACNV_LX_EINVAL;
	*out_buf = NULL;
	*out_len = 0;
	if (!descs || nslabs == 0 || nslabs > MACNV_MAX_WIRE_SLABS || (op_len > 0 && !op_payload))
		return -MACNV_LX_EINVAL;

	uint64_t prefix = sizeof(struct macnv_slab_bundle_hdr) +
	                  (uint64_t)nslabs * sizeof(struct macnv_slab_desc);
	uint64_t total = prefix + op_len;
	if (total > MACNV_MAX_PAYLOAD_BYTES)
		return -MACNV_LX_EMSGSIZE;

	struct macnv_slab_desc clean[MACNV_MAX_WIRE_SLABS];
	for (uint32_t i = 0; i < nslabs; i++) {
		clean[i].slab_id = descs[i].slab_id;
		clean[i].reserved = 0;
		clean[i].slab_size = descs[i].slab_size;
	}
	int rc = validate_slab_descs(clean, nslabs);
	if (rc != 0)
		return rc;

	uint8_t *buf = (uint8_t *)malloc((size_t)total);
	if (!buf)
		return -MACNV_LX_ENOMEM;

	struct macnv_slab_bundle_hdr bh = {.nslab_fds = nslabs, .reserved = 0};
	memcpy(buf, &bh, sizeof(bh));
	memcpy(buf + sizeof(bh), clean, (size_t)nslabs * sizeof(clean[0]));
	if (op_len > 0)
		memcpy(buf + prefix, op_payload, op_len);

	*out_buf = buf;
	*out_len = (uint32_t)total;
	return 0;
}

int macnv_wire_unpack_slab_bundle(const uint8_t *buf, uint32_t len, uint32_t nfds,
                                  struct macnv_slab_desc *descs_out, uint32_t max_slabs,
                                  const uint8_t **op_payload_out, uint32_t *op_len_out)
{
	if (!buf || !descs_out || !op_payload_out || !op_len_out)
		return -MACNV_LX_EINVAL;
	if (len < sizeof(struct macnv_slab_bundle_hdr))
		return -MACNV_LX_EPROTO;

	struct macnv_slab_bundle_hdr bh;
	memcpy(&bh, buf, sizeof(bh));
	if (bh.reserved != 0 || bh.nslab_fds == 0 || bh.nslab_fds > MACNV_MAX_WIRE_SLABS ||
	    bh.nslab_fds != nfds)
		return -MACNV_LX_EPROTO;
	if (bh.nslab_fds > max_slabs)
		return -MACNV_LX_E2BIG;

	uint64_t prefix = sizeof(bh) + (uint64_t)bh.nslab_fds * sizeof(struct macnv_slab_desc);
	if (prefix > len)
		return -MACNV_LX_EPROTO;

	struct macnv_slab_desc tmp[MACNV_MAX_WIRE_SLABS];
	memcpy(tmp, buf + sizeof(bh), (size_t)bh.nslab_fds * sizeof(tmp[0]));
	if (validate_slab_descs(tmp, bh.nslab_fds) != 0)
		return -MACNV_LX_EPROTO;

	memcpy(descs_out, tmp, (size_t)bh.nslab_fds * sizeof(tmp[0]));
	*op_payload_out = buf + prefix;
	*op_len_out = len - (uint32_t)prefix;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Client helpers                                                             */
/* ------------------------------------------------------------------------- */

void *macnv_wire_map_slab(int fd, size_t size)
{
	void *map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
#ifdef __APPLE__
	/* The daemon tracks only the original peer PID when reassigning slabs. */
	if (map != MAP_FAILED && minherit(map, size, VM_INHERIT_NONE)) {
		munmap(map, size);
		return MAP_FAILED;
	}
#endif
	return map;
}

static int connect_until(const char *sock_path, int *fd_out, int64_t deadline)
{
	if (!fd_out)
		return -MACNV_LX_EINVAL;
	*fd_out = -1;
	if (!sock_path || !sock_path[0])
		sock_path = MACNV_DEFAULT_SOCK_PATH;

	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	size_t plen = strlen(sock_path);
	if (plen >= sizeof(addr.sun_path))
		return -MACNV_LX_ENAMETOOLONG;
	memcpy(addr.sun_path, sock_path, plen);

	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
		return -lx_errno(errno);
	(void)fcntl(fd, F_SETFD, FD_CLOEXEC);
	suppress_sigpipe(fd);
	if (deadline && fcntl(fd, F_SETFL, O_NONBLOCK) < 0) {
		int err = errno;
		close(fd);
		return -lx_errno(err);
	}

	bool retried = false;
	while (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
		if (deadline && (errno == EINPROGRESS || errno == EINTR)) {
			int rc = wait_ready(fd, POLLOUT, deadline);
			int err = 0;
			socklen_t size = sizeof(err);
			if (!rc && getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &size))
				err = errno;
			if (!rc && !err)
				break;
			close(fd);
			return rc ? rc : -lx_errno(err);
		}
		if (errno == EINTR) {
			retried = true;
			continue;
		}
		if (errno == EISCONN && retried)
			break;
		int err = errno;
		close(fd);
		return -lx_errno(err);
	}
#if defined(__APPLE__)
	{
		uid_t peer_uid = (uid_t)-1;
		gid_t peer_gid = (gid_t)-1;
		if (getpeereid(fd, &peer_uid, &peer_gid) != 0 ||
		    (peer_uid != geteuid() && peer_uid != 0)) {
			close(fd);
			return -MACNV_LX_EACCES;
		}
	}
#endif
	*fd_out = fd;
	return 0;
}

int macnv_wire_connect(const char *sock_path, int *fd_out)
{
	return connect_until(sock_path, fd_out, 0);
}

/* One VK_INFO request/response on an established fd, bounded by `deadline`. */
static int vk_info_exchange(int fd, struct macnv_vk_info_resp *info, int64_t deadline)
{
	struct macnv_msg_hdr h = {.magic = MACNV_WIRE_MAGIC,
	                          .version = MACNV_WIRE_VERSION,
	                          .op = MACNV_OP_VK_INFO,
	                          .req_id = 1};
	struct iovec iov = {.iov_base = &h, .iov_len = sizeof(h)};
	int rc = send_iov_all(fd, &iov, 1, NULL, 0, deadline);
	if (rc)
		return rc;
	int fds[MACNV_MAX_WIRE_SLABS];
	uint32_t nfds = 0;
	rc = recv_hdr_with_fds(fd, &h, fds, &nfds, deadline);
	if (rc)
		return rc;
	close_fds(fds, nfds);
	if (nfds || h.magic != MACNV_WIRE_MAGIC || h.version != MACNV_WIRE_VERSION ||
	    h.op != MACNV_OP_VK_INFO || h.req_id != 1 || h.flags || h.status ||
	    h.payload_len != sizeof(*info))
		return -MACNV_LX_EPROTO;
	return recv_all(fd, info, sizeof(*info), deadline);
}

int macnv_wire_vk_info_cached(const char *sock_path, int *fd_inout, struct macnv_vk_info_resp *info)
{
	if (!info)
		return -MACNV_LX_EINVAL;
	const int64_t deadline = monotonic_ms() + 300;
	int fd = fd_inout ? *fd_inout : -1;
	bool reused = fd >= 0;
	int rc = 0;

	for (;;) {
		if (fd < 0) {
			rc = connect_until(sock_path, &fd, deadline);
			if (rc)
				break;
		}
		rc = vk_info_exchange(fd, info, deadline);
		if (!rc)
			break;
		/* A failed or timed-out exchange leaves the stream desynchronized. */
		close(fd);
		fd = -1;
		/* A stale cached fd (daemon restart) gets exactly one fresh attempt. */
		if (!reused || rc == -MACNV_LX_ETIMEDOUT || monotonic_ms() >= deadline)
			break;
		reused = false;
	}

	if (rc) {
		if (fd_inout)
			*fd_inout = -1;
		return rc;
	}
	info->daemon_version[sizeof(info->daemon_version) - 1] = '\0';
	info->chip_name[sizeof(info->chip_name) - 1] = '\0';
	info->device_name[sizeof(info->device_name) - 1] = '\0';
	macnv_wire_warn_daemon_version("Vulkan client", info->daemon_version);
	if (fd_inout)
		*fd_inout = fd;
	else
		close(fd);
	return 0;
}

int macnv_wire_vk_info(const char *sock_path, struct macnv_vk_info_resp *info)
{
	return macnv_wire_vk_info_cached(sock_path, NULL, info);
}

int macnv_wire_call(int fd, uint16_t op, uint32_t flags, uint32_t req_id, const void *req,
                    uint32_t req_len, uint8_t **resp_out, uint32_t *resp_len_out,
                    int32_t *status_out)
{
	if (!status_out ||
	    (flags & (MACNV_FLAG_NOREPLY | MACNV_FLAG_HAS_SLAB_FDS | MACNV_FLAG_HAS_FDS)))
		return -MACNV_LX_EINVAL;
	if (resp_out)
		*resp_out = NULL;
	if (resp_len_out)
		*resp_len_out = 0;

	struct macnv_msg_hdr hdr = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = op,
		.flags = flags,
		.req_id = req_id,
		.payload_len = req_len,
		.status = 0,
	};
	int rc = macnv_wire_send(fd, &hdr, req, NULL, 0);
	if (rc != 0)
		return rc;

	struct macnv_msg_hdr rh;
	uint8_t *payload = NULL;
	rc = macnv_wire_recv(fd, &rh, &payload, NULL, NULL, 0);
	if (rc != 0)
		return rc;
	if (rh.op != op || rh.req_id != req_id) {
		free(payload);
		return -MACNV_LX_EPROTO;
	}

	*status_out = rh.status;
	if (resp_out) {
		*resp_out = payload;
		if (resp_len_out)
			*resp_len_out = rh.payload_len;
	} else {
		free(payload);
	}
	return 0;
}

int macnv_wire_send_noreply(int fd, uint16_t op, uint32_t req_id, const void *req, uint32_t req_len)
{
	struct macnv_msg_hdr hdr = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = op,
		.flags = MACNV_FLAG_NOREPLY,
		.req_id = req_id,
		.payload_len = req_len,
		.status = 0,
	};
	return macnv_wire_send(fd, &hdr, req, NULL, 0);
}

int macnv_wire_query_telemetry(const char *sock_path, struct macnv_telemetry_resp *out)
{
	if (!out)
		return -MACNV_LX_EINVAL;

	int fd = -1;
	int rc = macnv_wire_connect(sock_path, &fd);
	if (rc != 0)
		return rc;

	uint8_t *resp = NULL;
	uint32_t resp_len = 0;
	int32_t status = 0;
	rc = macnv_wire_call(fd, MACNV_OP_TELEMETRY, 0, 1, NULL, 0, &resp, &resp_len, &status);
	close(fd);
	if (rc != 0)
		return rc;

	if (status != 0) {
		free(resp);
		return status < 0 ? (int)status : -MACNV_LX_EPROTO;
	}
	if (resp_len < sizeof(*out)) {
		free(resp);
		return -MACNV_LX_EPROTO;
	}

	memcpy(out, resp, sizeof(*out));
	free(resp);
	out->sm_arch[sizeof(out->sm_arch) - 1] = '\0';
	out->chip_name[sizeof(out->chip_name) - 1] = '\0';
	out->gpu_name[sizeof(out->gpu_name) - 1] = '\0';
	out->daemon_version[sizeof(out->daemon_version) - 1] = '\0';
	return 0;
}

int macnv_wire_call_slab(int fd, uint16_t op, uint32_t req_id, const void *req, uint32_t req_len,
                         void *resp, uint32_t resp_len, int *slab_fd_out,
                         struct macnv_slab_desc *desc_out, int32_t *status_out)
{
	if (!resp || resp_len == 0 || !slab_fd_out || !desc_out || !status_out)
		return -MACNV_LX_EINVAL;
	memset(resp, 0, resp_len);
	memset(desc_out, 0, sizeof(*desc_out));
	*slab_fd_out = -1;
	*status_out = 0;

	struct macnv_msg_hdr hdr = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = op,
		.flags = 0,
		.req_id = req_id,
		.payload_len = req_len,
		.status = 0,
	};
	int rc = macnv_wire_send(fd, &hdr, req, NULL, 0);
	if (rc != 0)
		return rc;

	struct macnv_msg_hdr rh;
	uint8_t *payload = NULL;
	int rfd = -1;
	uint32_t nfds = 0;
	rc = macnv_wire_recv(fd, &rh, &payload, &rfd, &nfds, 1u);
	if (rc != 0)
		return rc;

	const uint8_t *op_buf = payload;
	uint32_t op_len = rh.payload_len;
	struct macnv_slab_desc desc;
	memset(&desc, 0, sizeof(desc));
	if (rh.op != op || rh.req_id != req_id)
		rc = -MACNV_LX_EPROTO;
	else if (rh.status != 0)
		*status_out = rh.status;
	else if (rh.flags & MACNV_FLAG_HAS_FDS)
		rc = -MACNV_LX_EPROTO;
	else if (rh.flags & MACNV_FLAG_HAS_SLAB_FDS)
		rc = (nfds != 1u || !payload)
		             ? -MACNV_LX_EPROTO
		             : macnv_wire_unpack_slab_bundle(payload, rh.payload_len, nfds, &desc,
		                                             1u, &op_buf, &op_len);
	if (rc == 0 && rh.status == 0 && (op_len != resp_len || !op_buf))
		rc = -MACNV_LX_EPROTO;
	if (rc != 0 || rh.status != 0) {
		if (nfds > 0)
			close(rfd);
		free(payload);
		return rc;
	}

	memcpy(resp, op_buf, resp_len);
	if (nfds > 0) {
		*slab_fd_out = rfd;
		*desc_out = desc;
	}
	free(payload);
	return 0;
}

int macnv_wire_slab_alloc(int fd, uint32_t req_id, uint64_t nbytes, uint32_t flags,
                          struct macnv_slab_alloc_resp *resp_out, int *slab_fd_out,
                          uint64_t *slab_total_size_out, int32_t *status_out)
{
	if (!resp_out || !slab_fd_out || !status_out)
		return -MACNV_LX_EINVAL;
	if (slab_total_size_out)
		*slab_total_size_out = 0;

	struct macnv_slab_alloc_req req = {
		.nbytes = nbytes,
		.flags = flags,
		.reserved = 0,
	};
	struct macnv_slab_desc desc;
	int rc = macnv_wire_call_slab(fd, MACNV_OP_SLAB_ALLOC, req_id, &req, (uint32_t)sizeof(req),
	                              resp_out, (uint32_t)sizeof(*resp_out), slab_fd_out, &desc,
	                              status_out);
	if (rc != 0 || *status_out != 0)
		return rc;
	if (resp_out->slab_id >= MACNV_MAX_WIRE_SLABS ||
	    (*slab_fd_out >= 0 && desc.slab_id != resp_out->slab_id)) {
		if (*slab_fd_out >= 0)
			close(*slab_fd_out);
		*slab_fd_out = -1;
		memset(resp_out, 0, sizeof(*resp_out));
		return -MACNV_LX_EPROTO;
	}
	if (*slab_fd_out >= 0 && slab_total_size_out)
		*slab_total_size_out = desc.slab_size;
	return 0;
}

int macnv_wire_slab_free(int fd, uint32_t req_id, uint64_t handle, int32_t *status_out)
{
	if (!status_out)
		return -MACNV_LX_EINVAL;
	struct macnv_slab_free_req req = {.handle = handle};
	return macnv_wire_call(fd, MACNV_OP_SLAB_FREE, 0, req_id, &req, (uint32_t)sizeof(req), NULL,
	                       NULL, status_out);
}

int macnv_wire_slab_info(int fd, uint32_t req_id, struct macnv_slab_info_resp *resp_out,
                         int32_t *status_out)
{
	if (!resp_out || !status_out)
		return -MACNV_LX_EINVAL;
	memset(resp_out, 0, sizeof(*resp_out));
	*status_out = 0;

	uint8_t *resp = NULL;
	uint32_t resp_len = 0;
	int rc = macnv_wire_call(fd, MACNV_OP_SLAB_INFO, 0, req_id, NULL, 0, &resp, &resp_len,
	                         status_out);
	if (rc != 0)
		return rc;
	if (*status_out != 0) {
		free(resp);
		return 0;
	}
	if (resp_len != sizeof(*resp_out) || !resp) {
		free(resp);
		return -MACNV_LX_EPROTO;
	}
	memcpy(resp_out, resp, sizeof(*resp_out));
	free(resp);
	return 0;
}

int macnv_wire_power_get(const char *sock_path, struct macnv_power_state_resp *out,
                         int32_t *status_out)
{
	if (!out)
		return -MACNV_LX_EINVAL;
	memset(out, 0, sizeof(*out));
	if (status_out)
		*status_out = 0;

	int fd = -1;
	int rc = macnv_wire_connect(sock_path, &fd);
	if (rc != 0)
		return rc;

	uint8_t *resp = NULL;
	uint32_t resp_len = 0;
	int32_t st = 0;
	rc = macnv_wire_call(fd, MACNV_OP_POWER_GET, 0, 1, NULL, 0, &resp, &resp_len, &st);
	close(fd);
	if (rc != 0)
		return rc;
	if (status_out)
		*status_out = st;
	if (st != 0) {
		free(resp);
		return status_out ? 0 : (st < 0 ? (int)st : -MACNV_LX_EPROTO);
	}
	if (resp_len != sizeof(*out) || !resp) {
		free(resp);
		return -MACNV_LX_EPROTO;
	}
	memcpy(out, resp, sizeof(*out));
	free(resp);
	out->config_path[sizeof(out->config_path) - 1] = '\0';
	return 0;
}

int macnv_wire_power_set(const char *sock_path, const struct macnv_power_set_req *req,
                         struct macnv_power_state_resp *out, int32_t *status_out)
{
	if (!req || !out)
		return -MACNV_LX_EINVAL;
	memset(out, 0, sizeof(*out));
	if (status_out)
		*status_out = 0;

	int fd = -1;
	int rc = macnv_wire_connect(sock_path, &fd);
	if (rc != 0)
		return rc;

	uint8_t *resp = NULL;
	uint32_t resp_len = 0;
	int32_t st = 0;
	rc = macnv_wire_call(fd, MACNV_OP_POWER_SET, 0, 1, req, (uint32_t)sizeof(*req), &resp,
	                     &resp_len, &st);
	close(fd);
	if (rc != 0)
		return rc;
	if (status_out)
		*status_out = st;
	if (st != 0) {
		free(resp);
		return status_out ? 0 : (st < 0 ? (int)st : -MACNV_LX_EPROTO);
	}
	if (resp_len != sizeof(*out) || !resp) {
		free(resp);
		return -MACNV_LX_EPROTO;
	}
	memcpy(out, resp, sizeof(*out));
	free(resp);
	out->config_path[sizeof(out->config_path) - 1] = '\0';
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Vulkan variable-length payloads                                           */
/* ------------------------------------------------------------------------- */

static bool vk_aligned(const void *p)
{
	return ((uintptr_t)p & 7u) == 0;
}

static bool vk_sync_ops_ok(const struct macnv_vk_sync_op *ops, uint32_t n)
{
	for (uint32_t i = 0; i < n; i++) {
		if (ops[i].sync_id == 0 || ops[i].reserved != 0)
			return false;
	}
	return true;
}

static bool vk_bind_op_ok(const struct macnv_vk_bind_op *op)
{
	const uint64_t mask = MACNV_VK_PAGE_BYTES - 1u;

	for (size_t i = 0; i < sizeof(op->reserved); i++) {
		if (op->reserved[i] != 0)
			return false;
	}
	if (op->range == 0 || (op->va & mask) || (op->range & mask) ||
	    op->range > UINT64_MAX - op->va)
		return false;
	switch (op->op) {
	case MACNV_VK_BIND_MAP:
		return op->bo_id != 0 && (op->bo_offset & mask) == 0 &&
		       op->bo_offset <= UINT64_MAX - op->range &&
		       op->pte_kind <= MACNV_VK_PTE_KIND_GENERIC;
	case MACNV_VK_BIND_UNMAP:
	case MACNV_VK_BIND_MAP_SPARSE:
		return op->bo_id == 0 && op->bo_offset == 0 && op->pte_kind == 0;
	default:
		return false;
	}
}

static bool vk_push_ok(const struct macnv_vk_push *p)
{
	if (p->flags & (MACNV_VK_PUSH_MIRROR_RANGE | MACNV_VK_PUSH_MIRROR_WRITE_RANGE)) {
		const uint64_t pmask = MACNV_VK_PAGE_BYTES - 1ull;
		const bool exact_flag = (p->flags == MACNV_VK_PUSH_MIRROR_RANGE) ||
		                        (p->flags == MACNV_VK_PUSH_MIRROR_WRITE_RANGE);
		return exact_flag && p->size_bytes != 0 && (p->va & pmask) == 0 &&
		       (p->size_bytes & pmask) == 0 && p->va >= MACNV_VK_MIRROR_VA_START &&
		       p->va < MACNV_VK_MIRROR_VA_END &&
		       (uint64_t)p->size_bytes <= MACNV_VK_MIRROR_VA_END - p->va;
	}


	const uint32_t allowed =
		MACNV_VK_PUSH_NO_PREFETCH | MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN;

	return (p->flags & ~allowed) == 0 && p->size_bytes != 0 && (p->size_bytes & 3u) == 0 &&
	       (p->va & 3u) == 0 && p->size_bytes <= UINT64_MAX - p->va;
}

int macnv_wire_vk_parse_vm_bind(const void *payload, uint32_t len,
                                struct macnv_vk_vm_bind_view *out)
{
	struct macnv_vk_vm_bind_req h;

	if (!out)
		return -MACNV_LX_EINVAL;
	memset(out, 0, sizeof(*out));
	if (!payload || !vk_aligned(payload) || len < sizeof(h))
		return -MACNV_LX_EINVAL;
	memcpy(&h, payload, sizeof(h));
	if (h.vm_id == 0 || h.nops > MACNV_VK_MAX_BIND_OPS || h.nwaits > MACNV_VK_MAX_SYNC_OPS ||
	    h.nsignals > MACNV_VK_MAX_SYNC_OPS)
		return -MACNV_LX_EINVAL;
	const uint64_t ops_len = (uint64_t)h.nops * sizeof(struct macnv_vk_bind_op);
	const uint64_t waits_len = (uint64_t)h.nwaits * sizeof(struct macnv_vk_sync_op);
	const uint64_t sig_len = (uint64_t)h.nsignals * sizeof(struct macnv_vk_sync_op);
	if (sizeof(h) + ops_len + waits_len + sig_len != len)
		return -MACNV_LX_EINVAL;

	const uint8_t *p = (const uint8_t *)payload + sizeof(h);
	const struct macnv_vk_bind_op *ops = (const struct macnv_vk_bind_op *)p;
	const struct macnv_vk_sync_op *waits = (const struct macnv_vk_sync_op *)(p + ops_len);
	const struct macnv_vk_sync_op *sigs =
		(const struct macnv_vk_sync_op *)(p + ops_len + waits_len);
	for (uint32_t i = 0; i < h.nops; i++) {
		if (!vk_bind_op_ok(&ops[i]))
			return -MACNV_LX_EINVAL;
	}
	if (!vk_sync_ops_ok(waits, h.nwaits) || !vk_sync_ops_ok(sigs, h.nsignals))
		return -MACNV_LX_EINVAL;

	out->hdr = h;
	out->ops = h.nops ? ops : NULL;
	out->waits = h.nwaits ? waits : NULL;
	out->signals = h.nsignals ? sigs : NULL;
	return 0;
}

int macnv_wire_vk_parse_exec(const void *payload, uint32_t len, struct macnv_vk_exec_view *out)
{
	struct macnv_vk_exec_req h;

	if (!out)
		return -MACNV_LX_EINVAL;
	memset(out, 0, sizeof(*out));
	if (!payload || !vk_aligned(payload) || len < sizeof(h))
		return -MACNV_LX_EINVAL;
	memcpy(&h, payload, sizeof(h));
	if (h.chan_id == 0 || h.npushes > MACNV_VK_MAX_PUSHES || h.nwaits > MACNV_VK_MAX_SYNC_OPS ||
	    h.nsignals > MACNV_VK_MAX_SYNC_OPS)
		return -MACNV_LX_EINVAL;
	const uint64_t push_len = (uint64_t)h.npushes * sizeof(struct macnv_vk_push);
	const uint64_t waits_len = (uint64_t)h.nwaits * sizeof(struct macnv_vk_sync_op);
	const uint64_t sig_len = (uint64_t)h.nsignals * sizeof(struct macnv_vk_sync_op);
	if (sizeof(h) + push_len + waits_len + sig_len != len)
		return -MACNV_LX_EINVAL;

	const uint8_t *p = (const uint8_t *)payload + sizeof(h);
	const struct macnv_vk_push *pushes = (const struct macnv_vk_push *)p;
	const struct macnv_vk_sync_op *waits = (const struct macnv_vk_sync_op *)(p + push_len);
	const struct macnv_vk_sync_op *sigs =
		(const struct macnv_vk_sync_op *)(p + push_len + waits_len);
	for (uint32_t i = 0; i < h.npushes; i++) {
		if (!vk_push_ok(&pushes[i]))
			return -MACNV_LX_EINVAL;
	}
	if (!vk_sync_ops_ok(waits, h.nwaits) || !vk_sync_ops_ok(sigs, h.nsignals))
		return -MACNV_LX_EINVAL;

	out->hdr = h;
	out->pushes = h.npushes ? pushes : NULL;
	out->waits = h.nwaits ? waits : NULL;
	out->signals = h.nsignals ? sigs : NULL;
	return 0;
}

int macnv_wire_vk_parse_sync_wait(const void *payload, uint32_t len,
                                  struct macnv_vk_sync_wait_view *out)
{
	struct macnv_vk_sync_wait_req h;

	if (!out)
		return -MACNV_LX_EINVAL;
	memset(out, 0, sizeof(*out));
	if (!payload || !vk_aligned(payload) || len < sizeof(h))
		return -MACNV_LX_EINVAL;
	memcpy(&h, payload, sizeof(h));
	if (h.count == 0 || h.count > MACNV_VK_MAX_WAIT_ENTRIES || (h.flags & ~MACNV_VK_WAIT_ANY))
		return -MACNV_LX_EINVAL;
	if (sizeof(h) + (uint64_t)h.count * sizeof(struct macnv_vk_sync_op) != len)
		return -MACNV_LX_EINVAL;
	const struct macnv_vk_sync_op *entries =
		(const struct macnv_vk_sync_op *)((const uint8_t *)payload + sizeof(h));
	if (!vk_sync_ops_ok(entries, h.count))
		return -MACNV_LX_EINVAL;
	out->hdr = h;
	out->entries = entries;
	return 0;
}

/* Header + up to three arrays, copied into one malloc()ed payload. */
static int vk_pack(const void *hdr, size_t hdr_len, const void *a0, uint64_t l0, const void *a1,
                   uint64_t l1, const void *a2, uint64_t l2, uint8_t **out_buf, uint32_t *out_len)
{
	if ((l0 && !a0) || (l1 && !a1) || (l2 && !a2))
		return -MACNV_LX_EINVAL;
	const uint64_t total = hdr_len + l0 + l1 + l2;
	if (total > MACNV_MAX_PAYLOAD_BYTES)
		return -MACNV_LX_EINVAL;
	uint8_t *buf = (uint8_t *)malloc((size_t)total);
	if (!buf)
		return -MACNV_LX_ENOMEM;
	memcpy(buf, hdr, hdr_len);
	if (l0)
		memcpy(buf + hdr_len, a0, (size_t)l0);
	if (l1)
		memcpy(buf + hdr_len + l0, a1, (size_t)l1);
	if (l2)
		memcpy(buf + hdr_len + l0 + l1, a2, (size_t)l2);
	*out_buf = buf;
	*out_len = (uint32_t)total;
	return 0;
}

int macnv_wire_vk_pack_vm_bind(const struct macnv_vk_vm_bind_req *hdr,
                               const struct macnv_vk_bind_op *ops,
                               const struct macnv_vk_sync_op *waits,
                               const struct macnv_vk_sync_op *signals, uint8_t **out_buf,
                               uint32_t *out_len)
{
	struct macnv_vk_vm_bind_view v;

	if (!out_buf || !out_len)
		return -MACNV_LX_EINVAL;
	*out_buf = NULL;
	*out_len = 0;
	/* the counts are checked before they size a copy */
	if (!hdr || hdr->nops > MACNV_VK_MAX_BIND_OPS || hdr->nwaits > MACNV_VK_MAX_SYNC_OPS ||
	    hdr->nsignals > MACNV_VK_MAX_SYNC_OPS)
		return -MACNV_LX_EINVAL;
	int rc = vk_pack(hdr, sizeof(*hdr), ops, (uint64_t)hdr->nops * sizeof(*ops), waits,
	                 (uint64_t)hdr->nwaits * sizeof(*waits), signals,
	                 (uint64_t)hdr->nsignals * sizeof(*signals), out_buf, out_len);
	if (rc == 0 && (rc = macnv_wire_vk_parse_vm_bind(*out_buf, *out_len, &v)) != 0) {
		free(*out_buf);
		*out_buf = NULL;
		*out_len = 0;
	}
	return rc;
}

int macnv_wire_vk_pack_exec(const struct macnv_vk_exec_req *hdr, const struct macnv_vk_push *pushes,
                            const struct macnv_vk_sync_op *waits,
                            const struct macnv_vk_sync_op *signals, uint8_t **out_buf,
                            uint32_t *out_len)
{
	struct macnv_vk_exec_view v;

	if (!out_buf || !out_len)
		return -MACNV_LX_EINVAL;
	*out_buf = NULL;
	*out_len = 0;
	if (!hdr || hdr->npushes > MACNV_VK_MAX_PUSHES || hdr->nwaits > MACNV_VK_MAX_SYNC_OPS ||
	    hdr->nsignals > MACNV_VK_MAX_SYNC_OPS)
		return -MACNV_LX_EINVAL;
	int rc = vk_pack(hdr, sizeof(*hdr), pushes, (uint64_t)hdr->npushes * sizeof(*pushes), waits,
	                 (uint64_t)hdr->nwaits * sizeof(*waits), signals,
	                 (uint64_t)hdr->nsignals * sizeof(*signals), out_buf, out_len);
	if (rc == 0 && (rc = macnv_wire_vk_parse_exec(*out_buf, *out_len, &v)) != 0) {
		free(*out_buf);
		*out_buf = NULL;
		*out_len = 0;
	}
	return rc;
}

int macnv_wire_vk_pack_sync_wait(const struct macnv_vk_sync_wait_req *hdr,
                                 const struct macnv_vk_sync_op *entries, uint8_t **out_buf,
                                 uint32_t *out_len)
{
	struct macnv_vk_sync_wait_view v;

	if (!out_buf || !out_len)
		return -MACNV_LX_EINVAL;
	*out_buf = NULL;
	*out_len = 0;
	if (!hdr || hdr->count > MACNV_VK_MAX_WAIT_ENTRIES)
		return -MACNV_LX_EINVAL;
	int rc = vk_pack(hdr, sizeof(*hdr), entries, (uint64_t)hdr->count * sizeof(*entries), NULL,
	                 0, NULL, 0, out_buf, out_len);
	if (rc == 0 && (rc = macnv_wire_vk_parse_sync_wait(*out_buf, *out_len, &v)) != 0) {
		free(*out_buf);
		*out_buf = NULL;
		*out_len = 0;
	}
	return rc;
}
