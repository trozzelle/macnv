/*
 * macnv: test_tinygpu_select.c
 *
 * Device selector and TinyGPU PCI backend against a mock TinyGPU server running
 * on a socketpair: no hardware and no TinyGPU.app needed.
 */
#include "macnv_pci.h"
#include "tinygpu_select.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

static int failures;

#define CHECK(cond)                                                                           \
	do {                                                                                  \
		if (!(cond)) {                                                                \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			failures++;                                                           \
		}                                                                             \
	} while (0)

/* ---- mock TinyGPU server ------------------------------------------------------------- */

enum probe_mode {
	PROBE_COUNT,	 /* status 0, resp0 = number of devices */
	PROBE_LEGACY,	 /* status 1, resp0 0: stock single-device server */
	PROBE_ZERO,	 /* status 0, resp0 0: single-device server that reports no count */
	PROBE_ERROR,	 /* status 1 with an error message: no device could be opened */
	PROBE_HANGUP,	 /* the server drops the connection on the first request */
};

struct mock_dev {
	uint16_t vendor, device;
	uint32_t class_code; /* 24-bit */
	uint8_t revision;
	int absent; /* config reads fail with an error message */
};

struct rec {
	uint8_t cmd;
	uint32_t dev_id;
};

#define MOCK_MAX_REC 256

struct mock {
	int fd;
	enum probe_mode mode;
	int ndev;
	struct mock_dev dev[4];
	struct rec rec[MOCK_MAX_REC];
	atomic_size_t nrec;
	pthread_t th;
};

static int io_all(int fd, void *buf, size_t len, int sending)
{
	for (size_t off = 0; off < len;) {
		ssize_t n = sending ? send(fd, (char *)buf + off, len - off, 0)
				    : recv(fd, (char *)buf + off, len - off, 0);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return -1;
		off += (size_t)n;
	}
	return 0;
}

static int reply(int fd, uint8_t status, uint64_t r0, uint64_t r1)
{
	tgpu_resp_t rp = { .status = status, .resp0 = r0, .resp1 = r1 };

	return io_all(fd, &rp, sizeof(rp), 1);
}

static int reply_error(int fd, const char *msg)
{
	if (reply(fd, 1, strlen(msg), 0))
		return -1;
	return io_all(fd, (void *)msg, strlen(msg), 1);
}

/* Reply carrying a descriptor for a shared-memory file described as the server does. */
static int reply_dma(int fd, uint64_t size)
{
	uint64_t table[6] = { 0x80000000ull, 0x2000, 0x90000000ull, 0x1000, 0, 0 };
	char path[] = "/tmp/macnv_mock_dma_XXXXXX";
	tgpu_resp_t rp = { .status = 0, .resp0 = size };
	char cbuf[CMSG_SPACE(sizeof(int))] = { 0 };
	struct iovec iov = { .iov_base = &rp, .iov_len = sizeof(rp) };
	struct msghdr msg = {
		.msg_iov = &iov,
		.msg_iovlen = 1,
		.msg_control = cbuf,
		.msg_controllen = sizeof(cbuf),
	};
	struct cmsghdr *c;
	int mfd = mkstemp(path);
	int rc = -1;

	if (mfd < 0)
		return -1;
	unlink(path);
	if (ftruncate(mfd, (off_t)size) != 0 || pwrite(mfd, table, sizeof(table), 0) < 0) {
		close(mfd);
		return -1;
	}
	c = CMSG_FIRSTHDR(&msg);
	c->cmsg_level = SOL_SOCKET;
	c->cmsg_type = SCM_RIGHTS;
	c->cmsg_len = CMSG_LEN(sizeof(int));
	memcpy(CMSG_DATA(c), &mfd, sizeof(int));
	if (sendmsg(fd, &msg, 0) == (ssize_t)sizeof(rp))
		rc = 0;
	close(mfd);
	return rc;
}

static void *mock_main(void *arg)
{
	struct mock *m = arg;

	for (;;) {
		tgpu_req_t rq;
		size_t n;
		const struct mock_dev *d;

		if (io_all(m->fd, &rq, sizeof(rq), 0))
			break;
		n = atomic_load(&m->nrec);
		if (n < MOCK_MAX_REC) {
			m->rec[n] = (struct rec){ .cmd = rq.cmd, .dev_id = rq.dev_id };
			atomic_store(&m->nrec, n + 1);
		}
		if (m->mode == PROBE_HANGUP) {
			shutdown(m->fd, SHUT_RDWR);
			break;
		}

		if (rq.cmd == CMD_PROBE) {
			int rc = 0;

			switch (m->mode) {
			case PROBE_COUNT:
				rc = reply(m->fd, 0, (uint64_t)m->ndev, 0);
				break;
			case PROBE_LEGACY:
				rc = reply(m->fd, 1, 0, 0);
				break;
			case PROBE_ZERO:
				rc = reply(m->fd, 0, 0, 0);
				break;
			default:
				rc = reply_error(m->fd, "no device could be opened");
				break;
			}
			if (rc)
				break;
			continue;
		}

		d = rq.dev_id < (uint32_t)m->ndev ? &m->dev[rq.dev_id] : NULL;
		if (!d || d->absent) {
			if (rq.cmd == CMD_MMIO_WRITE) {
				uint8_t sink[64];

				if (rq.arg1 > sizeof(sink) || io_all(m->fd, sink, (size_t)rq.arg1, 0))
					break;
				continue;
			}
			if (reply_error(m->fd, "no such device"))
				break;
			continue;
		}

		switch (rq.cmd) {
		case CMD_CFG_READ: {
			uint64_t v = 0;

			if (rq.arg0 == 0x00)
				v = ((uint32_t)d->device << 16) | d->vendor;
			else if (rq.arg0 == 0x04)
				v = 0x0006;
			else if (rq.arg0 == 0x08)
				v = (d->class_code << 8) | d->revision;
			if (reply(m->fd, 0, v, 0))
				return NULL;
			break;
		}
		case CMD_CFG_WRITE:
		case CMD_RESET:
			if (reply(m->fd, 0, 0, 0))
				return NULL;
			break;
		case CMD_MAP_BAR:
			if (reply(m->fd, 0, 0x1000000ull * (rq.dev_id + 1), 0x2000000ull + rq.bar))
				return NULL;
			break;
		case CMD_MAP_SYSMEM_FD:
			if (reply_dma(m->fd, rq.arg0))
				return NULL;
			break;
		case CMD_MMIO_READ: {
			uint32_t v = 0xC0DE0000u | rq.dev_id;

			if (rq.arg1 != 4 || reply(m->fd, 0, 4, 0) || io_all(m->fd, &v, 4, 1))
				return NULL;
			break;
		}
		case CMD_MMIO_WRITE: { /* posted: payload follows the request, no reply */
			uint8_t sink[64];

			if (rq.arg1 > sizeof(sink) || io_all(m->fd, sink, (size_t)rq.arg1, 0))
				return NULL;
			break;
		}
		default:
			if (reply_error(m->fd, "unsupported"))
				return NULL;
			break;
		}
	}
	return NULL;
}

static int mock_start(struct mock *m, int *client_fd)
{
	int sv[2];

	if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
		return -1;
	m->fd = sv[1];
	atomic_store(&m->nrec, 0);
	*client_fd = sv[0];
	if (pthread_create(&m->th, NULL, mock_main, m) != 0) {
		close(sv[0]);
		close(sv[1]);
		return -1;
	}
	return 0;
}

/* Closing the client end makes the server see EOF; then it can be joined. */
static void mock_stop(struct mock *m, int client_fd)
{
	if (client_fd >= 0)
		close(client_fd);
	pthread_join(m->th, NULL);
	close(m->fd);
}

/* Selection may only ever issue these; everything else can change device state. */
static int only_read_only_cmds(const struct mock *m, size_t from)
{
	size_t n = atomic_load(&m->nrec);

	for (size_t i = from; i < n; i++)
		if (m->rec[i].cmd != CMD_PROBE && m->rec[i].cmd != CMD_CFG_READ)
			return 0;
	return 1;
}

static int all_dev_id(const struct mock *m, size_t from, uint32_t dev_id)
{
	size_t n = atomic_load(&m->nrec);

	for (size_t i = from; i < n; i++)
		if (m->rec[i].dev_id != dev_id)
			return 0;
	return 1;
}

static size_t count_cmd(const struct mock *m, size_t from, uint8_t cmd)
{
	size_t n = atomic_load(&m->nrec), c = 0;

	for (size_t i = from; i < n; i++)
		c += m->rec[i].cmd == cmd;
	return c;
}

/* ---- fixtures --------------------------------------------------------------------------- */

#define AMD_GPU	 { 0x1002, 0x7551, 0x030000, 0xc0, 0 }
#define NV_GPU	 { 0x10de, 0x2204, 0x030000, 0xa1, 0 }
#define NV_GPU2	 { 0x10de, 0x2684, 0x030200, 0xa1, 0 }
#define NV_AUDIO { 0x10de, 0x1aef, 0x040300, 0xa1, 0 }

/* Select against a fresh mock; returns the selection result and leaves the recording in m. */
static int run_select(struct mock *m, const char *spec, struct macnv_tinygpu_selected *sel)
{
	struct macnv_device_selector s;
	int fd = -1, rc;

	CHECK(macnv_parse_device_selector(spec, &s) == 0);
	CHECK(mock_start(m, &fd) == 0);
	rc = macnv_tinygpu_select_fd(fd, &s, sel);
	mock_stop(m, fd);
	CHECK(only_read_only_cmds(m, 0));
	CHECK(count_cmd(m, 0, CMD_RESET) == 0);
	CHECK(count_cmd(m, 0, CMD_MAP_BAR) == 0);
	return rc;
}

/* ---- tests ------------------------------------------------------------------------------ */

static void test_parse(void)
{
	struct macnv_device_selector s;

	CHECK(macnv_parse_device_selector(NULL, &s) == 0 && s.kind == MACNV_DEV_MATCH_AUTO);
	CHECK(macnv_parse_device_selector("", &s) == 0 && s.kind == MACNV_DEV_MATCH_AUTO);
	CHECK(macnv_parse_device_selector("auto", &s) == 0 && s.kind == MACNV_DEV_MATCH_AUTO);
	CHECK(macnv_parse_device_selector("index:0", &s) == 0 && s.kind == MACNV_DEV_MATCH_INDEX &&
	      s.dev_index == 0);
	CHECK(macnv_parse_device_selector("index:15", &s) == 0 && s.dev_index == 15);
	CHECK(macnv_parse_device_selector("pci:10de:2204", &s) == 0 &&
	      s.kind == MACNV_DEV_MATCH_PCI_ID && s.device_id == 0x2204);
	CHECK(macnv_parse_device_selector("pci:10DE:2BB1", &s) == 0 && s.device_id == 0x2bb1);

	CHECK(macnv_parse_device_selector("pci:1002:7551", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("pci:8086:2204", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("pci:10de:0000", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("pci:10de:220", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("pci:10de:22040", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("pci:10de:22g4", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("pci:10de", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("pci:10de-2204", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("index:", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("index:16", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("index:-1", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("index:1x", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("index: 1", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("AUTO", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("gpu0", &s) == -EINVAL);
	CHECK(macnv_parse_device_selector("auto", NULL) == -EINVAL);
}

static void test_select_mixed_server(void)
{
	/* dev 0 is an AMD card, dev 1 an NVIDIA card */
	struct mock m = { .mode = PROBE_COUNT, .ndev = 2, .dev = { AMD_GPU, NV_GPU } };
	struct macnv_tinygpu_selected sel;
	int rc;

	rc = run_select(&m, "auto", &sel);
	CHECK(rc == 0);
	CHECK(sel.dev_id == 1);
	CHECK(sel.vendor_id == 0x10de && sel.device_id == 0x2204);
	CHECK(sel.class_code == 0x030000 && sel.revision_id == 0xa1);
	CHECK(sel.multi_device_server && sel.probed_count == 2);

	rc = run_select(&m, NULL, &sel);
	CHECK(rc == 0 && sel.dev_id == 1);

	rc = run_select(&m, "index:0", &sel);
	CHECK(rc == -ENODEV);

	rc = run_select(&m, "index:1", &sel);
	CHECK(rc == 0 && sel.dev_id == 1);

	rc = run_select(&m, "pci:10de:2204", &sel);
	CHECK(rc == 0 && sel.dev_id == 1);

	rc = run_select(&m, "pci:10de:2684", &sel);
	CHECK(rc == -ENODEV);

	/* a slot past the probed count is never inspected */
	rc = run_select(&m, "index:5", &sel);
	CHECK(rc == -ENODEV);
}

static void test_select_amd_only(void)
{
	struct mock m = { .mode = PROBE_COUNT, .ndev = 1, .dev = { AMD_GPU } };
	struct macnv_tinygpu_selected sel;

	CHECK(run_select(&m, "auto", &sel) == -ENODEV);
	CHECK(run_select(&m, "index:0", &sel) == -ENODEV);
	/* the selector rejects an AMD ID outright, so it can never be asked for */
	CHECK(macnv_parse_device_selector("pci:1002:7551", &(struct macnv_device_selector){ 0 }) ==
	      -EINVAL);
}

static void test_select_class_and_ids(void)
{
	struct mock m = { .mode = PROBE_COUNT,
			  .ndev = 3,
			  .dev = { NV_AUDIO, NV_GPU, NV_GPU2 } };
	struct macnv_tinygpu_selected sel;

	/* the audio function of an NVIDIA card is not a GPU */
	CHECK(run_select(&m, "auto", &sel) == 0 && sel.dev_id == 1);
	CHECK(run_select(&m, "index:0", &sel) == -ENODEV);
	CHECK(run_select(&m, "pci:10de:2684", &sel) == 0 && sel.dev_id == 2);
	CHECK(sel.class_code == 0x030200);
	CHECK(run_select(&m, "pci:10de:1aef", &sel) == -ENODEV);
}

static void test_select_absent_slot_keeps_stream_in_sync(void)
{
	struct mock m = { .mode = PROBE_COUNT, .ndev = 2, .dev = { AMD_GPU, NV_GPU } };
	struct macnv_tinygpu_selected sel;

	m.dev[0].absent = 1; /* its config reads fail with a message that must be consumed */
	CHECK(run_select(&m, "auto", &sel) == 0 && sel.dev_id == 1);
}

static void test_select_legacy_servers(void)
{
	struct macnv_tinygpu_selected sel;
	struct mock m = { .mode = PROBE_LEGACY, .ndev = 1, .dev = { NV_GPU } };

	CHECK(run_select(&m, "auto", &sel) == 0);
	CHECK(sel.dev_id == 0 && !sel.multi_device_server && sel.probed_count == 1);

	m.mode = PROBE_ZERO;
	CHECK(run_select(&m, "auto", &sel) == 0 && sel.dev_id == 0 && !sel.multi_device_server);

	m.mode = PROBE_COUNT; /* a count of exactly 1 is the same single-device case */
	CHECK(run_select(&m, "auto", &sel) == 0 && sel.dev_id == 0 && sel.probed_count == 1);

	m.mode = PROBE_LEGACY;
	m.dev[0] = (struct mock_dev)AMD_GPU;
	CHECK(run_select(&m, "auto", &sel) == -ENODEV);

	m.mode = PROBE_ZERO;
	m.ndev = 0; /* nothing answers on slot 0 */
	CHECK(run_select(&m, "auto", &sel) == -ENODEV);

	m.mode = PROBE_ERROR;
	m.ndev = 1;
	m.dev[0] = (struct mock_dev)NV_GPU;
	CHECK(run_select(&m, "auto", &sel) == -ENODEV);
}

static void test_select_transport_failure(void)
{
	struct mock m = { .mode = PROBE_HANGUP, .ndev = 1, .dev = { NV_GPU } };
	struct macnv_tinygpu_selected sel;

	CHECK(run_select(&m, "auto", &sel) == -EIO);
	CHECK(macnv_tinygpu_select_fd(-1, NULL, &sel) == -EINVAL);
}

static void test_pci_routes_selected_device(void)
{
	struct mock m = { .mode = PROBE_COUNT, .ndev = 2, .dev = { AMD_GPU, NV_GPU } };
	struct macnv_tinygpu_selected sel;
	tinynv_pci_t pci;
	tinynv_mmio_t win;
	tinynv_dma_t dma;
	uint64_t base = 0, size = 0;
	size_t mark;
	int fd = -1;

	CHECK(mock_start(&m, &fd) == 0);
	CHECK(macnv_pci_open_tinygpu_fd(fd, "pci:10de:2204", &sel, &pci) == 0);
	CHECK(sel.dev_id == 1);
	CHECK(pci.live && pci.ctx);
	mark = atomic_load(&m.nrec);
	CHECK(count_cmd(&m, 0, CMD_RESET) == 0 && count_cmd(&m, 0, CMD_MAP_BAR) == 0);

	/* config space and BAR queries land on the selected device, not device 0 */
	CHECK(pci.cfg_read(&pci, 0x00, 4) == 0x220410deu);
	CHECK(pci.bar_info(&pci, 1, &base, &size) == 0);
	CHECK(base == 0x2000000ull && size == 0x2000001ull);
	CHECK(count_cmd(&m, mark, CMD_CFG_READ) == 1 && count_cmd(&m, mark, CMD_MAP_BAR) == 1);

	/* register windows: blocking read, split read, posted write */
	CHECK(pci.bar_map(&pci, 0, 0, 0x1000, &win) == 0);
	CHECK(win.size == 0x1000 && win.ptr == NULL);
	CHECK(nv_rd32(&win, 0x10) == 0xC0DE0001u);
	nv_rd32_send(&win, 0x14);
	nv_wr32(&win, 0x20, 0x1234);
	CHECK(nv_rd32_recv(&win) == 0xC0DE0001u);
	nv_rd32_send(&win, 0x18);
	CHECK(pci.cfg_read(&pci, 0x04, 2) == 0x6); /* drains the pending reply first */
	CHECK(nv_rd32_recv(&win) == 0xC0DE0001u);
	pci.bar_unmap(&pci, &win);

	/* host memory: segments are expanded into 4 KiB pages */
	CHECK(pci.dma_alloc(&pci, 0x3000, &dma) == 0);
	CHECK(dma.size == 0x3000 && dma.npages == 3);
	if (dma.npages == 3) {
		CHECK(dma.pages[0] == 0x80000000ull && dma.pages[1] == 0x80001000ull);
		CHECK(dma.pages[2] == 0x90000000ull);
	}
	pci.dma_free(&pci, &dma);

	pci.quiesce(&pci);
	CHECK(pci.reset(&pci) == 0);
	pci.close(&pci);
	fd = -1; /* closed by pci.close */
	mock_stop(&m, fd);

	CHECK(atomic_load(&m.nrec) > mark);
	CHECK(all_dev_id(&m, mark, 1));
	CHECK(count_cmd(&m, mark, CMD_MMIO_READ) == 3);
	CHECK(count_cmd(&m, mark, CMD_MMIO_WRITE) == 1);
	CHECK(count_cmd(&m, mark, CMD_MAP_SYSMEM_FD) == 1);
	CHECK(count_cmd(&m, mark, CMD_RESET) == 1);
	CHECK(count_cmd(&m, mark, CMD_CFG_WRITE) == 1);
}

static void test_pci_open_failures(void)
{
	struct mock m = { .mode = PROBE_COUNT, .ndev = 1, .dev = { AMD_GPU } };
	struct macnv_tinygpu_selected sel;
	tinynv_pci_t pci;
	int fd = -1;

	CHECK(mock_start(&m, &fd) == 0);
	CHECK(macnv_pci_open_tinygpu_fd(fd, "auto", &sel, &pci) == -ENODEV);
	CHECK(macnv_pci_open_tinygpu_fd(fd, "pci:1002:7551", &sel, &pci) == -EINVAL);
	CHECK(count_cmd(&m, 0, CMD_RESET) == 0 && count_cmd(&m, 0, CMD_MAP_BAR) == 0);
	mock_stop(&m, fd); /* the caller still owns the descriptor after a failed open */

	CHECK(macnv_pci_open_tinygpu("/nonexistent/macnv/tinygpu.sock", NULL, &sel, &pci) < 0);
}

int main(void)
{
	test_parse();
	test_select_mixed_server();
	test_select_amd_only();
	test_select_class_and_ids();
	test_select_absent_slot_keeps_stream_in_sync();
	test_select_legacy_servers();
	test_select_transport_failure();
	test_pci_routes_selected_device();
	test_pci_open_failures();

	if (failures) {
		fprintf(stderr, "test_tinygpu_select: %d check(s) failed\n", failures);
		return 1;
	}
	printf("test_tinygpu_select: PASS\n");
	return 0;
}
