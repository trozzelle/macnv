/*
 * macnv: macnv_pci.c
 *
 * TinyGPU.app PCI backend for libtinynv bound to a selected device. Wire format
 * and semantics follow the TinyGPU client in libtinynv; the difference is that
 * every request carries the selected device's id instead of device 0. Writes
 * are posted and carry no reply; reads are round trips.
 */
#include "macnv_pci.h"
#include "macnv_slab_pool.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#ifdef __APPLE__
#include <libproc.h>
#include <sys/sysctl.h>
#endif
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

/* Provided by libtinynv: records the message for tinynv_last_error() and returns -1. */
int tinynv_fail(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#define PCI_COMMAND 0x04
#define PCI_COMMAND_MASTER 0x4
#define PAGE_BYTES 0x1000u
/* The server keeps at most this many mappings per session and frees none of them. */
#define MAX_DMA 128
/* Longest error message a server may attach to a failed reply. */
#define MAX_ERROR_LEN 4096u

struct tg_server {
	pid_t child_pid;
	bool recorded;
	char sock_dir[sizeof(((struct sockaddr_un *)0)->sun_path) - 2];
	char sock_path[sizeof(((struct sockaddr_un *)0)->sun_path)];
};

typedef struct {
	int fd;
	struct tg_server server; /* empty for an attached socket */
	uint32_t dev_id;
	/*
	 * A read whose request has been sent and whose reply has not been taken. Any other
	 * request must first take that reply (the socket carries one conversation), so rpc()
	 * drains it into pending_val and rd32_recv finds it there.
	 */
	int pending, pending_done;
	uint32_t pending_val;
	int ndma;
	struct {
		void *va;
		size_t size;
	} dma[MAX_DMA];
	bool bar_mapped[TINYNV_MAX_BARS];
	uint64_t bar_base[TINYNV_MAX_BARS];
	uint64_t bar_size[TINYNV_MAX_BARS];
	struct macnv_pci_transport_state transport;
	/* Daemon-private libtinynv DMA; its slabs and fds never leave the daemon. */
	struct macnv_slab_pool *internal_pool;
	/* Client-exportable MACNV_OP_SLAB_* memory; shares no slab with internal_pool. */
	struct macnv_slab_pool *client_pool;
	int slab_err; /* negated errno of the last failed slab mapping, 0 after a success */
} tg_t;

static pid_t poll_child(pid_t pid, int *status);

static void tg_note_transport_error(tg_t *tg, uint8_t cmd, int err_no, const char *phase,
                                    size_t off, size_t len)
{
	if (!tg || tg->transport.failed)
		return;
	tg->transport.failed = true;
	tg->transport.err_no = err_no;
	tg->transport.cmd = cmd;
	if (tg->server.child_pid > 0) {
		int st = 0;
		pid_t rc = poll_child(tg->server.child_pid, &st);
		if (rc == tg->server.child_pid) {
			tg->transport.server_exited = true;
			tg->transport.server_exit_status = st;
			tg->server.child_pid = 0;
		}
	}
	if (tg->transport.server_exited) {
		if (WIFEXITED(tg->transport.server_exit_status)) {
			snprintf(tg->transport.detail, sizeof(tg->transport.detail),
			         "cmd=%u %s (%zu/%zu B): %s (server exited %d)", (unsigned)cmd,
			         phase, off, len, err_no ? strerror(err_no) : "EOF",
			         WEXITSTATUS(tg->transport.server_exit_status));
		} else if (WIFSIGNALED(tg->transport.server_exit_status)) {
			snprintf(tg->transport.detail, sizeof(tg->transport.detail),
			         "cmd=%u %s (%zu/%zu B): %s (server killed by signal %d)",
			         (unsigned)cmd, phase, off, len, err_no ? strerror(err_no) : "EOF",
			         WTERMSIG(tg->transport.server_exit_status));
		} else {
			snprintf(tg->transport.detail, sizeof(tg->transport.detail),
			         "cmd=%u %s (%zu/%zu B): %s (server exited status %#x)",
			         (unsigned)cmd, phase, off, len, err_no ? strerror(err_no) : "EOF",
			         (unsigned)tg->transport.server_exit_status);
		}
	} else {
		snprintf(tg->transport.detail, sizeof(tg->transport.detail),
		         "cmd=%u %s (%zu/%zu B): %s", (unsigned)cmd, phase, off, len,
		         err_no ? strerror(err_no) : "EOF");
	}
	fprintf(stderr, "macnv: tinygpu transport lost (%s)\n", tg->transport.detail);
}

static int xfer_all(tg_t *tg, uint8_t cmd, void *buf, size_t len, int sending)
{
	for (size_t off = 0; off < len;) {
		ssize_t n = sending ? send(tg->fd, (char *)buf + off, len - off, MSG_NOSIGNAL)
		                    : recv(tg->fd, (char *)buf + off, len - off, 0);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			int err = (n < 0) ? errno : 0;
			tg_note_transport_error(tg, cmd, err, sending ? "send" : "recv", off, len);
			return tinynv_fail("tinygpu: connection closed after %zu of %zu bytes (%s)",
			                   off, len, err ? strerror(err) : "EOF");
		}
		off += (size_t)n;
	}
	return 0;
}

static void tg_request(const tg_t *tg, tgpu_req_t *rq, uint8_t cmd, uint32_t bar, uint64_t a0,
                       uint64_t a1, uint64_t a2)
{
	*rq = (tgpu_req_t){
		.cmd = cmd,
		.dev_id = tg->dev_id,
		.bar = bar,
		.arg0 = a0,
		.arg1 = a1,
		.arg2 = a2,
	};
}

/*
 * A failed reply is followed by resp0 bytes of message. Consume all of it so the stream
 * stays in step; keep up to cap - 1 bytes in msg (NUL-terminated).
 */
static int tg_take_error(tg_t *tg, uint64_t len, char *msg, size_t cap)
{
	char drain[256];
	size_t keep;

	msg[0] = '\0';
	if (len > MAX_ERROR_LEN)
		return tinynv_fail("tinygpu: oversized error message (%llu bytes)",
		                   (unsigned long long)len);
	keep = (size_t)len < cap - 1u ? (size_t)len : cap - 1u;
	if (keep && xfer_all(tg, 0xffu, msg, keep, 0))
		return -1;
	msg[keep] = '\0';
	for (size_t rem = (size_t)len - keep; rem > 0;) {
		size_t chunk = rem > sizeof(drain) ? sizeof(drain) : rem;

		if (xfer_all(tg, 0xffu, drain, chunk, 0))
			return -1;
		rem -= chunk;
	}
	return 0;
}

/*
 * Take the reply of a split read that is still on the socket: the header, an error
 * message if it carries one, and the four bytes read. Kept for rd32_recv, which may be
 * asked for it after other requests have gone by.
 */
static uint32_t tg_take_pending(tg_t *tg)
{
	tgpu_resp_t rp;
	uint32_t v = 0xffffffffu;

	tg->pending = 0;
	if (xfer_all(tg, CMD_MMIO_READ, &rp, sizeof(rp), 0))
		return v;
	if (rp.status != 0) {
		char msg[256];

		tg_take_error(tg, rp.resp0, msg, sizeof(msg));
		return v;
	}
	xfer_all(tg, CMD_MMIO_READ, &v, 4, 0);
	return v;
}

/*
 * One request, one reply. payload is appended to the request; readout is the bulk data
 * that follows the reply; fd_out receives the descriptor the reply carries, if asked for.
 */
static int rpc(tg_t *tg, tgpu_resp_t *rp, uint8_t cmd, uint32_t bar, uint64_t a0, uint64_t a1,
               uint64_t a2, const void *payload, size_t payload_len, void *readout,
               size_t readout_len, int *fd_out)
{
	tgpu_req_t rq;

	if (tg->pending) {
		tg->pending_val = tg_take_pending(tg);
		tg->pending_done = 1;
	}
	tg_request(tg, &rq, cmd, bar, a0, a1, a2);
	if (xfer_all(tg, cmd, &rq, sizeof(rq), 1))
		return -1;
	if (payload_len && xfer_all(tg, cmd, (void *)payload, payload_len, 1))
		return -1;

	if (fd_out) { /* the reply carries a descriptor for the shared memory the server created */
		char cbuf[CMSG_SPACE(sizeof(int))];
		struct iovec iov = {.iov_base = rp, .iov_len = sizeof(*rp)};
		struct msghdr msg = {
			.msg_iov = &iov,
			.msg_iovlen = 1,
			.msg_control = cbuf,
			.msg_controllen = sizeof(cbuf),
		};
		ssize_t n;

		*fd_out = -1;
		do {
			n = recvmsg(tg->fd, &msg, 0);
		} while (n < 0 && errno == EINTR);
		if (n <= 0) {
			int err = (n < 0) ? errno : 0;
			tg_note_transport_error(tg, cmd, err, "recvmsg", 0, sizeof(*rp));
			return tinynv_fail("tinygpu: no reply (%zd bytes)", n);
		}
		for (struct cmsghdr *c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c))
			if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS)
				memcpy(fd_out, CMSG_DATA(c), sizeof(int));
		if ((size_t)n < sizeof(*rp) &&
		    xfer_all(tg, cmd, (char *)rp + n, sizeof(*rp) - (size_t)n, 0)) {
			if (*fd_out >= 0)
				close(*fd_out);
			*fd_out = -1;
			return -1;
		}
	} else if (xfer_all(tg, cmd, rp, sizeof(*rp), 0)) {
		return -1;
	}

	if (rp->status != 0) { /* the message follows the reply, resp0 bytes of it */
		char msg[256];

		if (fd_out && *fd_out >= 0) {
			close(*fd_out);
			*fd_out = -1;
		}
		if (tg_take_error(tg, rp->resp0, msg, sizeof(msg)))
			return -1;
		return tinynv_fail("tinygpu: command %u failed on device %u: %s", cmd, tg->dev_id,
		                   msg[0] ? msg : "unknown error");
	}
	if (readout_len && xfer_all(tg, cmd, readout, readout_len, 0))
		return -1;
	return 0;
}

static uint32_t tg_cfg_read(tinynv_pci_t *p, uint32_t off, uint32_t size)
{
	tgpu_resp_t rp;

	if (rpc(p->ctx, &rp, CMD_CFG_READ, 0, off, size, 0, NULL, 0, NULL, 0, NULL))
		return 0xffffffffu;
	return (uint32_t)rp.resp0;
}

static void tg_cfg_write(tinynv_pci_t *p, uint32_t off, uint32_t size, uint32_t val)
{
	tgpu_resp_t rp;

	rpc(p->ctx, &rp, CMD_CFG_WRITE, 0, off, size, val, NULL, 0, NULL, 0, NULL);
}

static int tg_bar_info(tinynv_pci_t *p, int bar, uint64_t *base, uint64_t *size)
{
	tg_t *tg = p->ctx;
	tgpu_resp_t rp;

	if (bar < 0 || bar >= TINYNV_MAX_BARS)
		return tinynv_fail("tinygpu: bar %d out of range", bar);
	if (!tg->bar_mapped[bar]) {
		if (rpc(tg, &rp, CMD_MAP_BAR, (uint32_t)bar, 0, 0, 0, NULL, 0, NULL, 0, NULL))
			return -1;
		tg->bar_base[bar] = rp.resp0; /* server mapping address, not a bus address */
		tg->bar_size[bar] = rp.resp1;
		tg->bar_mapped[bar] = true;
	}
	if (base)
		*base = tg->bar_base[bar];
	if (size)
		*size = tg->bar_size[bar];
	return 0;
}

/* The window never lives in this address space: each access is one message. */
static uint32_t tg_rd32(tinynv_mmio_t *m, uint64_t off)
{
	uint32_t v = 0xffffffffu;
	tgpu_resp_t rp;

	rpc(m->ctx, &rp, CMD_MMIO_READ, (uint32_t)m->bar, m->off + off, 4, 0, NULL, 0, &v, 4, NULL);
	return v;
}

/*
 * The split read over the socket: the request goes now and the reply stays on the socket
 * until asked for. Posted writes may go between; another request first drains it (rpc).
 */
static int tg_rd32_send(tinynv_mmio_t *m, uint64_t off)
{
	tg_t *tg = m->ctx;
	tgpu_req_t rq;

	if (tg->pending) {
		tg->pending_val = tg_take_pending(tg);
		tg->pending_done = 1;
	}
	tg->pending_done = 0;
	tg_request(tg, &rq, CMD_MMIO_READ, (uint32_t)m->bar, m->off + off, 4, 0);
	if (xfer_all(tg, CMD_MMIO_READ, &rq, sizeof(rq), 1))
		return -1;
	tg->pending = 1;
	return 0;
}

static uint32_t tg_rd32_recv(tinynv_mmio_t *m)
{
	tg_t *tg = m->ctx;

	if (tg->pending_done) {
		tg->pending_done = 0;
		return tg->pending_val;
	}
	if (tg->pending)
		return tg_take_pending(tg);
	return 0xffffffffu;
}

static void tg_wr32(tinynv_mmio_t *m, uint64_t off, uint32_t v)
{
	tg_t *tg = m->ctx;
	tgpu_req_t rq;

	tg_request(tg, &rq, CMD_MMIO_WRITE, (uint32_t)m->bar, m->off + off, 4, 0);
	if (!xfer_all(tg, CMD_MMIO_WRITE, &rq, sizeof(rq), 1))
		xfer_all(tg, CMD_MMIO_WRITE, &v, 4, 1);
}

static void tg_rd_block(tinynv_mmio_t *m, uint64_t off, void *dst, size_t n)
{
	tgpu_resp_t rp;

	if (rpc(m->ctx, &rp, CMD_MMIO_READ, (uint32_t)m->bar, m->off + off, n, 0, NULL, 0, dst, n,
	        NULL))
		memset(dst, 0xff, n);
}

static void tg_wr_block(tinynv_mmio_t *m, uint64_t off, const void *src, size_t n)
{
	tg_t *tg = m->ctx;
	tgpu_req_t rq;

	tg_request(tg, &rq, CMD_MMIO_WRITE, (uint32_t)m->bar, m->off + off, n, 0);
	if (!xfer_all(tg, CMD_MMIO_WRITE, &rq, sizeof(rq), 1))
		xfer_all(tg, CMD_MMIO_WRITE, (void *)src, n, 1);
}

static int tg_bar_map(tinynv_pci_t *p, int bar, uint64_t off, uint64_t size, tinynv_mmio_t *out)
{
	tg_t *tg = p->ctx;
	uint64_t bar_size;

	if (tg_bar_info(p, bar, NULL, &bar_size))
		return -1;
	if (off > bar_size)
		return tinynv_fail("tinygpu: offset %#llx is outside bar %d of %#llx bytes",
		                   (unsigned long long)off, bar, (unsigned long long)bar_size);
	if (!size)
		size = bar_size - off;
	if (size > bar_size - off)
		return tinynv_fail("tinygpu: window [%#llx,%#llx) is outside bar %d of %#llx bytes",
		                   (unsigned long long)off, (unsigned long long)(off + size), bar,
		                   (unsigned long long)bar_size);
	*out = (tinynv_mmio_t){
		.ptr = NULL,
		.ctx = tg,
		.bar = bar,
		.off = off,
		.size = size,
		.rd32 = tg_rd32,
		.wr32 = tg_wr32,
		.rd_block = tg_rd_block,
		.wr_block = tg_wr_block,
		.rd32_send = tg_rd32_send,
		.rd32_recv = tg_rd32_recv,
	};
	return 0;
}

static void tg_bar_unmap(tinynv_pci_t *p, tinynv_mmio_t *m)
{
	(void)p;
	memset(m, 0, sizeof(*m));
}

static int tg_slab_alloc_cb(void *ctx, size_t requested_bytes, struct macnv_slab_backing *out)
{
	tg_t *tg = (tg_t *)ctx;
	tgpu_resp_t rp;
	uint64_t *seg;
	size_t mapped, nseg_max, nseg = 0;
	uint64_t total = 0;
	void *va;
	int fd = -1;

	if (!tg || !out || requested_bytes == 0)
		return -1;
	tg->slab_err = -EIO; /* transport or protocol failure unless refined below */
	if (tg->ndma >= MAX_DMA) {
		tg->slab_err = -ENOSPC;
		(void)tinynv_fail("tinygpu: the server allows %d dma mappings per session",
		                  MAX_DMA);
		return -1;
	}
	if (rpc(tg, &rp, CMD_MAP_SYSMEM_FD, 0, requested_bytes, 0, 0, NULL, 0, NULL, 0, &fd))
		return -1;
	if (fd < 0) {
		(void)tinynv_fail("tinygpu: dma reply carried no descriptor");
		return -1;
	}
	(void)fcntl(fd, F_SETFD, FD_CLOEXEC);

	mapped = (size_t)rp.resp0;
	if (mapped < PAGE_BYTES || mapped % PAGE_BYTES) {
		close(fd);
		(void)tinynv_fail("tinygpu: dma mapping of %zu bytes is not page-sized", mapped);
		return -1;
	}
	va = mmap(NULL, mapped, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (va == MAP_FAILED) {
		int err = errno;
		tg->slab_err = -err;
		close(fd);
		(void)tinynv_fail("tinygpu: mmap of %zu dma bytes failed: %s", mapped,
		                  strerror(err));
		return -1;
	}

	nseg_max = mapped / (2 * sizeof(uint64_t));
	seg = (uint64_t *)va;
	memset(out, 0, sizeof(*out));
	out->cpu_base = (uint8_t *)va;
	out->size = mapped;
	out->shm_fd = fd;

	for (size_t i = 0; i < nseg_max && nseg < MACNV_SLAB_MAX_SEGMENTS && seg[2 * i + 1]; i++) {
		uint64_t iova = seg[2 * i];
		uint64_t len = seg[2 * i + 1];
		if ((iova & (PAGE_BYTES - 1u)) != 0 || (len & (PAGE_BYTES - 1u)) != 0 ||
		    len > (uint64_t)mapped - total) {
			munmap(va, mapped);
			close(fd);
			(void)tinynv_fail("tinygpu: malformed dma segment %zu", i);
			return -1;
		}
		out->segments[nseg].iova = iova;
		out->segments[nseg].len = len;
		nseg++;
		total += len;
	}
	if (nseg == 0 || total < (uint64_t)mapped) {
		munmap(va, mapped);
		close(fd);
		(void)tinynv_fail("tinygpu: dma slab describes %llu of %zu bytes (dext truncates "
		                  "past 32 segments)",
		                  (unsigned long long)total, mapped);
		return -1;
	}

	out->nsegments = nseg;
	tg->ndma++;
	tg->slab_err = 0;
	if (mapped >= (1u << 20)) {
		fprintf(stderr,
		        "macnv: slab mapping %d: %zu bytes, iova %#llx..%#llx in %zu segment(s)\n",
		        tg->ndma - 1, mapped, (unsigned long long)out->segments[0].iova,
		        (unsigned long long)(out->segments[nseg - 1].iova +
		                             out->segments[nseg - 1].len - 1u),
		        nseg);
	}
	return 0;
}

static int tg_dma_alloc_pooled(tg_t *tg, size_t size, tinynv_dma_t *out)
{
	struct macnv_slab_alloc_info info;
	size_t npages, got = 0;
	uint64_t *pages;

	if (macnv_slab_pool_alloc(tg->internal_pool, size, &info) != 0)
		return tinynv_fail("tinygpu: slab pool exhausted for %zu byte dma allocation",
		                   size);
	npages = info.alloc_size / PAGE_BYTES;
	pages = calloc(npages, sizeof(*pages));
	if (!pages) {
		(void)macnv_slab_pool_free(tg->internal_pool, info.cpu_addr);
		return tinynv_fail("tinygpu: out of memory for %zu dma pages", npages);
	}
	if (macnv_slab_pool_expand_4k_pages(tg->internal_pool, info.slab_id, info.slab_offset,
	                                    info.alloc_size, pages, npages, &got) != 0 ||
	    got != npages) {
		free(pages);
		(void)macnv_slab_pool_free(tg->internal_pool, info.cpu_addr);
		return tinynv_fail("tinygpu: failed to expand %zu slab dma pages", npages);
	}
	*out = (tinynv_dma_t){
		.va = info.cpu_addr,
		.size = info.alloc_size,
		.pages = pages,
		.npages = npages,
		.ctx = tg,
	};
	tinynv_dma_bind_host(out);
	return 0;
}

static int tg_dma_alloc(tinynv_pci_t *p, size_t size, tinynv_dma_t *out)
{
	tg_t *tg = p->ctx;
	tgpu_resp_t rp;
	uint64_t *pages, *seg;
	size_t mapped, npages, nseg_max, n = 0;
	void *va;
	int fd = -1;

	if (size == 0)
		return tinynv_fail("tinygpu: zero-sized dma mapping");
	if (tg->internal_pool)
		return tg_dma_alloc_pooled(tg, size, out);
	if (tg->ndma >= MAX_DMA)
		return tinynv_fail("tinygpu: the server allows %d dma mappings per session",
		                   MAX_DMA);
	if (rpc(tg, &rp, CMD_MAP_SYSMEM_FD, 0, size, 0, 0, NULL, 0, NULL, 0, &fd))
		return -1;
	if (fd < 0)
		return tinynv_fail("tinygpu: dma reply carried no descriptor");

	mapped = (size_t)rp.resp0;
	if (mapped < PAGE_BYTES || mapped % PAGE_BYTES) {
		close(fd);
		return tinynv_fail("tinygpu: dma mapping of %zu bytes is not page-sized", mapped);
	}
	va = mmap(NULL, mapped, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	if (va == MAP_FAILED)
		return tinynv_fail("tinygpu: mmap of %zu dma bytes failed: %s", mapped,
		                   strerror(errno));

	/*
	 * The server leaves the mapping described at its own head: (address, length) pairs,
	 * terminated by (0, 0). Expand them into 4 KiB page addresses.
	 */
	npages = mapped / PAGE_BYTES;
	nseg_max = mapped / (2 * sizeof(uint64_t));
	seg = va;
	pages = calloc(npages, sizeof(*pages));
	if (!pages) {
		munmap(va, mapped);
		return tinynv_fail("tinygpu: out of memory for %zu dma pages", npages);
	}
	for (size_t i = 0; i < nseg_max && seg[2 * i + 1] && n < npages; i++)
		for (uint64_t o = 0; o < seg[2 * i + 1] && n < npages; o += PAGE_BYTES)
			pages[n++] = seg[2 * i] + o;
	if (n < npages) {
		free(pages);
		munmap(va, mapped);
		return tinynv_fail("tinygpu: dma mapping describes %zu of %zu pages (the dext "
		                   "truncates past 32 segments)",
		                   n, npages);
	}

	tg->dma[tg->ndma].va = va;
	tg->dma[tg->ndma].size = mapped;
	tg->ndma++;
	if (mapped >= (1u << 20)) {
		size_t nseg = 0;

		while (nseg < nseg_max && seg[2 * nseg + 1])
			nseg++;
		fprintf(stderr,
		        "macnv: dma mapping %d: %zu bytes, iova %#llx..%#llx in %zu segment(s)\n",
		        tg->ndma - 1, mapped, (unsigned long long)pages[0],
		        (unsigned long long)(pages[npages - 1] + (PAGE_BYTES - 1)), nseg);
	}
	*out = (tinynv_dma_t){
		.va = va, .size = mapped, .pages = pages, .npages = npages, .ctx = tg};
	tinynv_dma_bind_host(out);
	return 0;
}

static void tg_dma_free(tinynv_pci_t *p, tinynv_dma_t *dma)
{
	tg_t *tg = p ? (tg_t *)p->ctx : NULL;

	if (!dma)
		return;
	if (tg && tg->internal_pool && dma->va)
		(void)macnv_slab_pool_free(tg->internal_pool, dma->va);
	free(dma->pages);
	dma->pages = NULL;
	dma->npages = 0;
	dma->va = NULL;
	dma->size = 0;
}

static int tg_reset(tinynv_pci_t *p)
{
	tgpu_resp_t rp;

	return rpc(p->ctx, &rp, CMD_RESET, 0, 0, 0, 0, NULL, 0, NULL, 0, NULL);
}

static void tg_quiesce(tinynv_pci_t *p)
{
	uint32_t cmd = tg_cfg_read(p, PCI_COMMAND, 2);

	if (cmd == 0xffffffffu) /* already gone from the bus */
		return;
	tg_cfg_write(p, PCI_COMMAND, 2, cmd & ~(uint32_t)PCI_COMMAND_MASTER);
	tg_cfg_read(p, PCI_COMMAND, 2); /* read back, so the write has landed before any unmap */
}

/* libtinynv owns one device. Keep a static copy for fatal signals, independent
 * of the PCI allocation. A positive pid publishes all cleanup paths. */
static _Atomic pid_t active_pid;
static struct tg_server active_server;
static char server_record_path[PATH_MAX];

int macnv_pci_set_server_record_path(const char *path)
{
	if (atomic_load(&active_pid) != 0)
		return -EBUSY;
	if (path && strlen(path) >= sizeof(server_record_path))
		return -ENAMETOOLONG;
	strcpy(server_record_path, path ? path : "");
	return 0;
}

static pid_t poll_child(pid_t pid, int *status)
{
	pid_t rc;
	do {
		rc = waitpid(pid, status, WNOHANG);
	} while (rc < 0 && errno == EINTR);
	return rc;
}

static void remove_server_socket(const struct tg_server *server, bool exited)
{
	(void)unlink(server->sock_path);
	(void)rmdir(server->sock_dir);
	/* The next lock holder needs the record if the server ignores SIGTERM. */
	if (exited && server->recorded)
		(void)unlink(server_record_path);
}

void macnv_pci_crash_cleanup_async_safe(void)
{
	pid_t pid = atomic_exchange(&active_pid, 0);
	if (pid > 0) {
		pid_t rc = poll_child(pid, NULL);
		bool exited = rc == pid || (rc == -1 && errno == ECHILD);
		if (rc == 0)
			(void)kill(pid, SIGTERM);
		remove_server_socket(&active_server, exited);
	}
}

static void crash_handler(int sig)
{
	macnv_pci_crash_cleanup_async_safe();
	raise(sig); /* SA_RESETHAND preserves normal signal termination. */
}

void macnv_pci_install_crash_handlers(bool include_stop)
{
	struct sigaction sa = {.sa_handler = crash_handler, .sa_flags = SA_RESETHAND};
	sigemptyset(&sa.sa_mask);
	sigaction(SIGABRT, &sa, NULL);
	sigaction(SIGBUS, &sa, NULL);
	sigaction(SIGSEGV, &sa, NULL);
	sigaction(SIGILL, &sa, NULL);
	sigaction(SIGFPE, &sa, NULL);
	sigaction(SIGQUIT, &sa, NULL);
	if (include_stop) {
		sigaction(SIGINT, &sa, NULL);
		sigaction(SIGTERM, &sa, NULL);
		sigaction(SIGHUP, &sa, NULL);
	}
}

static void stop_server(struct tg_server *server)
{
	if (!server->sock_dir[0])
		return;
	pid_t pid = server->child_pid;
	if (pid > 0 && poll_child(pid, NULL) == 0) {
		(void)kill(pid, SIGTERM);
		for (int i = 0; poll_child(pid, NULL) == 0; i++) {
			if (i == 50) {
				(void)kill(pid, SIGKILL);
				while (waitpid(pid, NULL, 0) < 0 && errno == EINTR)
					;
				break;
			}
			usleep(10000);
		}
	}
	remove_server_socket(server, true);
	atomic_store(&active_pid, 0);
}

static int server_binary(char bin[PATH_MAX])
{
	const char *app = getenv("MACNV_TINYGPU_APP");
	if (!app || !app[0])
		app = "/Applications/TinyGPU.app";
	size_t len = strlen(app);
	while (len > 1 && app[len - 1] == '/')
		len--;
	struct stat st;
	bool bundle = (len >= 4 && !memcmp(app + len - 4, ".app", 4)) ||
	              (stat(app, &st) == 0 && S_ISDIR(st.st_mode));
	int n = snprintf(bin, PATH_MAX, "%.*s%s", (int)len, app,
	                 bundle ? "/Contents/MacOS/TinyGPU" : "");
	return n < 0 || n >= PATH_MAX ? -ENAMETOOLONG : 0;
}

#ifdef __APPLE__
/* Recheck before escalation, since an orphan is no longer our waitable child.
 * A process born after the record was written cannot be the original server. */
static bool is_recorded_server(pid_t pid, const struct stat *record)
{
	struct proc_bsdinfo info;
	char path[PROC_PIDPATHINFO_MAXSIZE], bin[PATH_MAX], resolved[PATH_MAX];
	if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof(info)) != sizeof(info) ||
	    info.pbi_uid != geteuid() ||
	    info.pbi_start_tvsec > (uint64_t)record->st_mtimespec.tv_sec ||
	    proc_pidpath(pid, path, sizeof(path)) <= 0)
		return false;
	const char suffix[] = "/Contents/MacOS/TinyGPU";
	size_t len = strlen(path);
	if (len >= sizeof(suffix) - 1 && !strcmp(path + len - (sizeof(suffix) - 1), suffix))
		return true;
	return server_binary(bin) == 0 && realpath(bin, resolved) && !strcmp(path, resolved);
}
#endif

static void reap_record(int fd)
{
	struct stat st;
	char buf[32 + sizeof(((struct tg_server *)0)->sock_dir)];
	if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink != 1 ||
	    (st.st_mode & 0022) || st.st_size <= 0 || st.st_size >= (off_t)sizeof(buf))
		return;
	ssize_t n = read(fd, buf, sizeof(buf));
	if (n != st.st_size || buf[n - 1] != '\n' || memchr(buf, '\0', (size_t)n))
		return;
	buf[n - 1] = '\0';
	char *end;
	long value = strtol(buf, &end, 10);
	if (value <= 1 || value > INT_MAX || value == getpid() || *end != '\n' ||
	    end != buf + strspn(buf, "0123456789"))
		return;
	const char *dir = end + 1;
	const char *base = strrchr(dir, '/');
	if (*dir != '/' || !base || strncmp(base + 1, "macnv-tgpu.", 11) || strchr(dir, '\n'))
		return;
#ifdef __APPLE__
	pid_t pid = (pid_t)value;
	if (kill(pid, 0) == 0 && is_recorded_server(pid, &st) && kill(pid, SIGTERM) == 0) {
		for (int i = 0; i < 50 && kill(pid, 0) == 0; ++i)
			usleep(10000);
		if (kill(pid, 0) == 0 && is_recorded_server(pid, &st))
			(void)kill(pid, SIGKILL);
	}
#endif
	if (lstat(dir, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid())
		return;
	int dfd = open(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	if (dfd < 0)
		return;
	struct stat opened;
	if (!fstat(dfd, &opened) && opened.st_dev == st.st_dev && opened.st_ino == st.st_ino) {
		(void)unlinkat(dfd, "s", 0);
		(void)rmdir(dir);
	}
	close(dfd);
}

void macnv_pci_reap_stale_server(const char *path)
{
	int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
	if (fd >= 0) {
		reap_record(fd);
		close(fd);
	}
	(void)unlink(path);
}

static int record_server(struct tg_server *server)
{
	if (!server_record_path[0])
		return 0;
	/* The lock owner has already consumed the previous record. Never open an
	 * existing inode for writing, even if a new link appeared since then. */
	int fd = open(server_record_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW,
	              0600);
	if (fd < 0)
		return -errno;
	server->recorded = true;
	char buf[32 + sizeof(server->sock_dir)];
	int n = snprintf(buf, sizeof(buf), "%d\n%s\n", (int)server->child_pid, server->sock_dir);
	ssize_t written = write(fd, buf, (size_t)n);
	int rc = written < 0 ? -errno : (written == n ? 0 : -EIO);
	if (close(fd) && !rc)
		rc = -errno;
	return rc;
}

static int start_server(struct tg_server *server, const sigset_t *child_mask)
{
	char bin[PATH_MAX];
	if (server_binary(bin) != 0) {
		tinynv_fail("tinygpu: MACNV_TINYGPU_APP path too long");
		return -ENAMETOOLONG;
	}
	if (access(bin, X_OK) != 0) {
		int err = errno;
		tinynv_fail("tinygpu: TinyGPU executable unavailable: %s (%s); "
		            "install TinyGPU.app or set MACNV_TINYGPU_APP",
		            bin, strerror(err));
		return -err;
	}

	pid_t idle = 0;
	if (!atomic_compare_exchange_strong(&active_pid, &idle, -1)) {
		tinynv_fail("tinygpu: private server already active");
		return -EBUSY;
	}
	const char *tmp = getenv("TMPDIR");
	size_t len = tmp ? strlen(tmp) : 0;
	while (len && tmp[len - 1] == '/')
		len--;
	if (!len || tmp[0] != '/' || strchr(tmp, '\n') ||
	    len + sizeof("/macnv-tgpu.XXXXXX") > sizeof(server->sock_dir)) {
		tmp = "/tmp";
		len = 4;
	}
	snprintf(server->sock_dir, sizeof(server->sock_dir), "%.*s/macnv-tgpu.XXXXXX", (int)len,
	         tmp);
	if (!mkdtemp(server->sock_dir)) {
		int err = errno;
		tinynv_fail("tinygpu: cannot create private socket directory: %s", strerror(err));
		atomic_store(&active_pid, 0);
		return -err;
	}
	struct stat st;
	if (lstat(server->sock_dir, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() ||
	    (st.st_mode & 0077)) {
		tinynv_fail("tinygpu: unsafe socket directory %s", server->sock_dir);
		(void)rmdir(server->sock_dir);
		atomic_store(&active_pid, 0);
		return -EACCES;
	}
	snprintf(server->sock_path, sizeof(server->sock_path), "%s/s", server->sock_dir);
	char *argv[] = {bin, "server", server->sock_path, NULL};
	/* Put TinyGPU server in its own process group so Ctrl-C / group SIGTERM
	 * reaches macnvd first and lets GSP-RM unload cleanly before the transport exits. */
	posix_spawnattr_t attr;
	posix_spawn_file_actions_t actions;
	int rc = posix_spawnattr_init(&attr);
	if (!rc) {
		rc = posix_spawnattr_setflags(&attr,
		                              POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK);
		if (!rc)
			rc = posix_spawnattr_setsigmask(&attr, child_mask);
		if (!rc)
			rc = posix_spawnattr_setpgroup(&attr, 0);
		if (!rc) {
			rc = posix_spawn_file_actions_init(&actions);
			if (!rc) {
				rc = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO,
				                                      "/dev/null", O_WRONLY, 0);
				if (!rc)
					rc = posix_spawn_file_actions_addopen(
						&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
				if (!rc)
					rc = posix_spawn(&server->child_pid, bin, &actions, &attr,
					                 argv, environ);
				posix_spawn_file_actions_destroy(&actions);
			}
		}
		posix_spawnattr_destroy(&attr);
	}
	if (rc) {
		tinynv_fail("tinygpu: cannot start %s: %s", bin, strerror(rc));
		server->child_pid = 0;
		stop_server(server);
		return -rc;
	}
	rc = record_server(server);
	if (rc) {
		tinynv_fail("tinygpu: cannot record private server: %s", strerror(-rc));
		stop_server(server);
		return rc;
	}
	active_server = *server;
	atomic_store(&active_pid, server->child_pid);
	return 0;
}

/* Defer terminal signals until the handler can see both the child and its
 * cleanup paths. The child must inherit the original mask, not our guard. */
static int spawn_server(struct tg_server *server)
{
	sigset_t guard, previous;
	sigemptyset(&guard);
	sigaddset(&guard, SIGINT);
	sigaddset(&guard, SIGTERM);
	sigaddset(&guard, SIGHUP);
	sigaddset(&guard, SIGQUIT);
	if (sigprocmask(SIG_BLOCK, &guard, &previous) != 0)
		return -errno;
	int rc = start_server(server, &previous);
	sigprocmask(SIG_SETMASK, &previous, NULL);
	return rc;
}

static int connect_server(struct tg_server *server, const char *path)
{
	struct sockaddr_un addr = {.sun_family = AF_UNIX};
	if (strlen(path) >= sizeof(addr.sun_path)) {
		tinynv_fail("tinygpu: socket path is too long");
		return -ENAMETOOLONG;
	}
	strcpy(addr.sun_path, path);
	for (int i = 0;; i++) {
		if (server->child_pid > 0) {
			int status;
			pid_t rc = poll_child(server->child_pid, &status);
			if (rc != 0) {
				server->child_pid = 0;
				if (rc < 0)
					tinynv_fail("tinygpu: waiting for server: %s",
					            strerror(errno));
				else if (WIFEXITED(status))
					tinynv_fail(
						"tinygpu: server exited before connect (status %d)",
						WEXITSTATUS(status));
				else
					tinynv_fail(
						"tinygpu: server died before connect (signal %d)",
						WTERMSIG(status));
				return -ECHILD;
			}
			if (i == 150) {
				tinynv_fail("tinygpu: timed out connecting to private server at %s",
				            path);
				return -ETIMEDOUT;
			}
		}
		/* A failed connect leaves the socket state unspecified. */
		int fd = socket(AF_UNIX, SOCK_STREAM, 0);
		if (fd < 0) {
			int err = errno;
			tinynv_fail("tinygpu: socket: %s", strerror(err));
			return -err;
		}
		(void)fcntl(fd, F_SETFD, FD_CLOEXEC);
		if (!connect(fd, (struct sockaddr *)&addr, sizeof(addr)))
			return fd;
		int err = errno;
		close(fd);
		if (!server->child_pid || (err != ENOENT && err != ECONNREFUSED && err != EINTR)) {
			tinynv_fail("tinygpu: no server on %s: %s", path, strerror(err));
			return -err;
		}
		usleep(20000);
	}
}

static void tg_close(tinynv_pci_t *p)
{
	tg_t *tg = p->ctx;

	if (!tg)
		return;
	if (tg->fd >= 0)
		close(tg->fd);
	macnv_slab_pool_destroy(tg->client_pool);
	macnv_slab_pool_destroy(tg->internal_pool);
	for (int i = 0; i < tg->ndma; i++) {
		if (tg->dma[i].va && tg->dma[i].size)
			munmap(tg->dma[i].va, tg->dma[i].size);
	}
	stop_server(&tg->server);
	free(tg);
	p->ctx = NULL;
}

static const tg_t *tg_of(const tinynv_pci_t *pci)
{
	if (!pci || !pci->ctx || pci->close != tg_close)
		return NULL;
	return (const tg_t *)pci->ctx;
}

struct macnv_slab_pool *macnv_pci_get_internal_slab_pool(const tinynv_pci_t *pci)
{
	const tg_t *tg = tg_of(pci);
	return tg ? tg->internal_pool : NULL;
}

struct macnv_slab_pool *macnv_pci_get_client_slab_pool(const tinynv_pci_t *pci)
{
	const tg_t *tg = tg_of(pci);
	return tg ? tg->client_pool : NULL;
}

bool macnv_pci_get_transport_state(const tinynv_pci_t *pci, struct macnv_pci_transport_state *out)
{
	const tg_t *tg = tg_of(pci);
	if (!tg || !out)
		return false;
	*out = tg->transport;
	return true;
}

int macnv_pci_ping(tinynv_pci_t *pci)
{
	tg_t *tg = (tg_t *)tg_of(pci);
	tgpu_resp_t rp;

	if (!tg)
		return -EINVAL;
	if (rpc(tg, &rp, CMD_PING, 0, 0, 0, 0, NULL, 0, NULL, 0, NULL) != 0)
		return -EIO;
	return 0;
}

static void current_boot_id(char out[64])
{
#ifdef __APPLE__
	struct timeval bt = {0, 0};
	size_t len = sizeof(bt);
	int mib[2] = {CTL_KERN, KERN_BOOTTIME};
	if (sysctl(mib, 2, &bt, &len, NULL, 0) == 0 && len == sizeof(bt)) {
		snprintf(out, 64, "%lld.%ld", (long long)bt.tv_sec, (long)bt.tv_usec);
		return;
	}
#endif
	snprintf(out, 64, "0.0");
}

static int ensure_parent_dir(const char *path)
{
	char tmp[PATH_MAX];
	size_t n = strlen(path);
	if (n == 0 || n >= sizeof(tmp))
		return -ENAMETOOLONG;
	memcpy(tmp, path, n + 1u);
	char *slash = strrchr(tmp, '/');
	if (!slash || slash == tmp)
		return 0;
	*slash = '\0';
	for (char *p = tmp + 1; *p; ++p) {
		if (*p == '/') {
			*p = '\0';
			if (mkdir(tmp, 0700) != 0 && errno != EEXIST)
				return -errno;
			*p = '/';
		}
	}
	if (mkdir(tmp, 0700) != 0 && errno != EEXIST)
		return -errno;
	struct stat st;
	if (lstat(tmp, &st) != 0)
		return -errno;
	if (!S_ISDIR(st.st_mode))
		return -ENOTDIR;
	return 0;
}

int macnv_pci_fault_breaker_default_path(char *out, size_t out_sz)
{
	if (!out || out_sz == 0)
		return -EINVAL;
	const char *env = getenv("MACNV_FAULT_BREAKER_PATH");
	if (env && env[0]) {
		int n = snprintf(out, out_sz, "%s", env);
		return (n > 0 && (size_t)n < out_sz) ? 0 : -ENAMETOOLONG;
	}
	const char *home = getenv("HOME");
	if (home && home[0]) {
		int n = snprintf(out, out_sz, "%s/.cache/macnv/tinygpu_faults.state", home);
		return (n > 0 && (size_t)n < out_sz) ? 0 : -ENAMETOOLONG;
	}
	int n = snprintf(out, out_sz, "/tmp/macnv-tinygpu-faults-%u.state", (unsigned)geteuid());
	return (n > 0 && (size_t)n < out_sz) ? 0 : -ENAMETOOLONG;
}

static int read_fault_breaker_count(const char *path, const char *boot_id, uint32_t *count_out,
                                    char *reason_out, size_t reason_sz)
{
	if (count_out)
		*count_out = 0;
	if (reason_out && reason_sz)
		reason_out[0] = '\0';
	int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
	if (fd < 0)
		return (errno == ENOENT) ? 0 : -errno;
	struct stat st;
	if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
	    st.st_nlink != 1 || st.st_size <= 0 || st.st_size >= 512) {
		close(fd);
		return 0;
	}
	char buf[512];
	ssize_t n = read(fd, buf, sizeof(buf) - 1u);
	close(fd);
	if (n <= 0)
		return 0;
	buf[n] = '\0';
	char file_boot[64] = {0};
	unsigned long cnt = 0;
	int parsed = sscanf(buf, "boot=%63s count=%lu", file_boot, &cnt);
	if (parsed != 2 || strcmp(file_boot, boot_id) != 0)
		return 0;
	if (count_out)
		*count_out = (cnt > UINT32_MAX) ? UINT32_MAX : (uint32_t)cnt;
	if (reason_out && reason_sz) {
		const char *rp = strstr(buf, "reason=");
		if (rp) {
			rp += 7;
			size_t len = strcspn(rp, "\r\n");
			if (len >= reason_sz)
				len = reason_sz - 1u;
			memcpy(reason_out, rp, len);
			reason_out[len] = '\0';
		}
	}
	return 0;
}

int macnv_pci_fault_breaker_check(const char *path, uint32_t *count_out)
{
	char def_path[PATH_MAX];
	if (!path || !path[0]) {
		int rc = macnv_pci_fault_breaker_default_path(def_path, sizeof(def_path));
		if (rc != 0)
			return 0;
		path = def_path;
	}
	char boot_id[64];
	current_boot_id(boot_id);
	uint32_t cnt = 0;
	char reason[128] = {0};
	(void)read_fault_breaker_count(path, boot_id, &cnt, reason, sizeof(reason));
	if (count_out)
		*count_out = cnt;
	const char *ign = getenv("MACNV_IGNORE_FAULT_BREAKER");
	if (ign && strcmp(ign, "1") == 0)
		return 0;
	if (cnt >= MACNV_FAULT_BREAKER_THRESHOLD) {
		tinynv_fail("tinygpu: fault circuit breaker tripped (%u abnormal exits this boot; "
		            "last: %s). Reboot macOS to reclaim IOPCIFamily BAR1 address space "
		            "before reopening raw TinyGPU (or set MACNV_IGNORE_FAULT_BREAKER=1).",
		            cnt, reason[0] ? reason : "unknown");
		return -EAGAIN;
	}
	return 0;
}

int macnv_pci_fault_breaker_record(const char *path, const char *reason)
{
	char def_path[PATH_MAX];
	if (!path || !path[0]) {
		int rc = macnv_pci_fault_breaker_default_path(def_path, sizeof(def_path));
		if (rc != 0)
			return rc;
		path = def_path;
	}
	int rc = ensure_parent_dir(path);
	if (rc != 0)
		return rc;
	char boot_id[64];
	current_boot_id(boot_id);
	uint32_t cnt = 0;
	(void)read_fault_breaker_count(path, boot_id, &cnt, NULL, 0);
	if (cnt < UINT32_MAX)
		cnt++;

	char safe_reason[128];
	size_t ri = 0;
	if (reason) {
		for (size_t i = 0; reason[i] && ri + 1 < sizeof(safe_reason); ++i) {
			unsigned char ch = (unsigned char)reason[i];
			safe_reason[ri++] = (ch >= 0x20u && ch < 0x7fu) ? (char)ch : ' ';
		}
	}
	safe_reason[ri] = '\0';

	char tmp_path[PATH_MAX];
	int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", path, (long)getpid());
	if (tn <= 0 || (size_t)tn >= sizeof(tmp_path))
		return -ENAMETOOLONG;
	int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
	if (fd < 0)
		return -errno;
	char buf[384];
	int bn = snprintf(buf, sizeof(buf), "boot=%s count=%u reason=%s\n", boot_id, cnt,
	                  safe_reason[0] ? safe_reason : "abnormal-exit");
	ssize_t w = (bn > 0 && (size_t)bn < sizeof(buf)) ? write(fd, buf, (size_t)bn) : -1;
	int close_rc = close(fd);
	if (w != bn || close_rc != 0) {
		(void)unlink(tmp_path);
		return -EIO;
	}
	if (rename(tmp_path, path) != 0) {
		int err = errno;
		(void)unlink(tmp_path);
		return -err;
	}
	return 0;
}

/*
 * Creates one pool over CMD_MAP_SYSMEM_FD. Returns 0 or the adapter's negated errno (-ENOMEM
 * when the pool itself failed without an adapter error).
 */
static int tg_create_pool(tg_t *tg, const struct macnv_slab_pool_config *cfg,
                          struct macnv_slab_pool **out)
{
	struct macnv_slab_allocator_ops ops = {
		.ctx = tg,
		.alloc_slab = tg_slab_alloc_cb,
		.release_slab = NULL,
	};

	tg->slab_err = 0;
	if (macnv_slab_pool_create(cfg, &ops, out) == 0)
		return 0;
	return tg->slab_err != 0 ? tg->slab_err : -ENOMEM;
}

int macnv_pci_open_tinygpu_fd_with_slabs(int sock_fd, const char *device_spec,
                                         const struct macnv_slab_pool_config *internal_cfg,
                                         const struct macnv_slab_pool_config *client_cfg,
                                         struct macnv_tinygpu_selected *selected_out,
                                         tinynv_pci_t *pci_out)
{
	struct macnv_device_selector sel;
	struct macnv_tinygpu_selected local;
	struct macnv_tinygpu_selected *selected = selected_out ? selected_out : &local;
	tg_t *tg;
	int rc;

	if (sock_fd < 0 || !pci_out)
		return -EINVAL;
	rc = macnv_parse_device_selector(device_spec, &sel);
	if (rc != 0) {
		tinynv_fail("tinygpu: bad device selector \"%s\"", device_spec);
		return rc;
	}
	rc = macnv_tinygpu_select_fd(sock_fd, &sel, selected);
	if (rc != 0) {
		tinynv_fail("tinygpu: no usable NVIDIA GPU: %s", strerror(-rc));
		return rc;
	}

	tg = calloc(1, sizeof(*tg));
	if (!tg) {
		tinynv_fail("tinygpu: out of memory");
		return -ENOMEM;
	}
	tg->fd = sock_fd;
	tg->dev_id = selected->dev_id;

	if (internal_cfg) {
		rc = tg_create_pool(tg, internal_cfg, &tg->internal_pool);
		if (rc != 0) {
			free(tg);
			return rc;
		}
	}
	if (client_cfg) {
		rc = tg_create_pool(tg, client_cfg, &tg->client_pool);
		if (rc != 0) {
			macnv_slab_pool_destroy(tg->internal_pool);
			free(tg);
			return rc;
		}
	}

	*pci_out = (tinynv_pci_t){
		.ctx = tg,
		.live = 1,
		.name = "usb4",
		.cfg_read = tg_cfg_read,
		.cfg_write = tg_cfg_write,
		.bar_info = tg_bar_info,
		.bar_map = tg_bar_map,
		.bar_unmap = tg_bar_unmap,
		.dma_alloc = tg_dma_alloc,
		.dma_free = tg_dma_free,
		.reset = tg_reset,
		.quiesce = tg_quiesce,
		.close = tg_close,
	};
	return 0;
}

int macnv_pci_open_tinygpu_fd(int sock_fd, const char *device_spec,
                              struct macnv_tinygpu_selected *selected_out, tinynv_pci_t *pci_out)
{
	return macnv_pci_open_tinygpu_fd_with_slabs(sock_fd, device_spec, NULL, NULL, selected_out,
	                                            pci_out);
}

int macnv_pci_open_tinygpu_with_slabs(const char *sock_path, const char *device_spec,
                                      const struct macnv_slab_pool_config *internal_cfg,
                                      const struct macnv_slab_pool_config *client_cfg,
                                      struct macnv_tinygpu_selected *selected_out,
                                      tinynv_pci_t *pci_out)
{
	struct tg_server server = {0};
	int buf = 64 << 20;
	int rc;

	if (!pci_out)
		return -EINVAL;
	if (!sock_path || !sock_path[0]) {
		rc = spawn_server(&server);
		if (rc)
			return rc;
		sock_path = server.sock_path;
	}
	int fd = connect_server(&server, sock_path);
	if (fd < 0) {
		stop_server(&server);
		return fd;
	}
#if defined(__APPLE__)
	{
		uid_t peer_uid = (uid_t)-1;
		gid_t peer_gid = (gid_t)-1;
		if (getpeereid(fd, &peer_uid, &peer_gid) != 0 ||
		    (peer_uid != geteuid() && peer_uid != 0)) {
			tinynv_fail("tinygpu: refusing server owned by uid %u", (unsigned)peer_uid);
			rc = -EACCES;
			goto fail;
		}
	}
#endif
#ifdef SO_NOSIGPIPE
	{
		int on = 1;

		setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
	}
#endif
	setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
	setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));

	rc = macnv_pci_open_tinygpu_fd_with_slabs(fd, device_spec, internal_cfg, client_cfg,
	                                          selected_out, pci_out);
	if (rc)
		goto fail;
	if (server.child_pid > 0)
		((tg_t *)pci_out->ctx)->server = server;
	return 0;

fail:
	close(fd);
	stop_server(&server);
	return rc;
}

int macnv_pci_open_tinygpu(const char *sock_path, const char *device_spec,
                           struct macnv_tinygpu_selected *selected_out, tinynv_pci_t *pci_out)
{
	return macnv_pci_open_tinygpu_with_slabs(sock_path, device_spec, NULL, NULL, selected_out,
	                                         pci_out);
}
