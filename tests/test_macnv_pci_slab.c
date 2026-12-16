/*
 * test_macnv_pci_slab.c — Offline ASan/UBSan test for TinyGPU slab-pooled DMA in
 * macnv_pci.c (daemon-private internal pool vs client-exportable pool, adapter error
 * propagation) and argument validation for tinynv_map_host_dma / power limits.
 */
#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv_pci.h"
#include "macnv_slab_pool.h"
#include "tinynv.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#define PAGE_BYTES 4096u

struct mock_tgpu {
	int fd;
	uint32_t map_calls;
	uint32_t bar_map_calls[TINYNV_MAX_BARS];
	uint32_t probe_calls;
	uint32_t ping_calls;
	uint32_t mmio_reads;
	uint32_t mmio_writes;
	uint32_t mmio_bar1_val;
	uint8_t mmio_log[32]; /* 1=wr_bar1, 2=rd_bar1, 3=wr_bar0 */
	uint32_t mmio_log_n;
	bool fail_map;          /* answer CMD_MAP_SYSMEM_FD with a failed reply */
	bool hw_ones_cfg;       /* return 0xffffffff with status=0 on offset 0x04 */
	bool drop_on_cfg_04;    /* close socket on offset 0x04 to simulate server crash */
	bool probe_fail;        /* reply status=1 on subsequent CMD_PROBE calls */
	bool oversized_cfg_err; /* reply status=1 with oversized error length on offset 0x04 */
	int open_fds[16];
	size_t nopen_fds;
};

static int xfer_all(int fd, void *buf, size_t n, int sending)
{
	uint8_t *p = (uint8_t *)buf;
	for (size_t off = 0; off < n;) {
		ssize_t r = sending ? send(fd, p + off, n - off, 0) : recv(fd, p + off, n - off, 0);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			return -1;
		off += (size_t)r;
	}
	return 0;
}

static int send_resp_with_fd(int sock, const tgpu_resp_t *rp, int send_fd)
{
	struct iovec iov = {.iov_base = (void *)(uintptr_t)rp, .iov_len = sizeof(*rp)};
	struct msghdr msg;
	memset(&msg, 0, sizeof(msg));
	msg.msg_iov = &iov;
	msg.msg_iovlen = 1;

	union {
		struct cmsghdr align;
		uint8_t buf[CMSG_SPACE(sizeof(int))];
	} cbuf;
	memset(&cbuf, 0, sizeof(cbuf));
	if (send_fd >= 0) {
		msg.msg_control = cbuf.buf;
		msg.msg_controllen = sizeof(cbuf.buf);
		struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
		cm->cmsg_level = SOL_SOCKET;
		cm->cmsg_type = SCM_RIGHTS;
		cm->cmsg_len = CMSG_LEN(sizeof(int));
		memcpy(CMSG_DATA(cm), &send_fd, sizeof(int));
	}
	for (;;) {
		ssize_t r = sendmsg(sock, &msg, 0);
		if (r < 0 && errno == EINTR)
			continue;
		return r == (ssize_t)sizeof(*rp) ? 0 : -1;
	}
}

static int make_mock_shm(size_t size, uint64_t base_iova)
{
	char name[64];
	static uint32_t seq = 0;
	snprintf(name, sizeof(name), "/macnv_pci_slab_%d_%u", (int)getpid(), ++seq);
	int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
	assert(fd >= 0);
	assert(shm_unlink(name) == 0);
	assert(ftruncate(fd, (off_t)size) == 0);

	void *va = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	assert(va != MAP_FAILED);
	memset(va, 0, size);

	/* Split into two non-contiguous DART segments to test cross-segment 4 KiB expansion. */
	size_t half = size / 2u;
	uint64_t *seg = (uint64_t *)va;
	seg[0] = base_iova;
	seg[1] = half;
	seg[2] = base_iova + 0x10000000ull;
	seg[3] = size - half;
	seg[4] = 0;
	seg[5] = 0;
	assert(munmap(va, size) == 0);
	return fd;
}

static void *mock_tgpu_thread(void *arg)
{
	struct mock_tgpu *m = (struct mock_tgpu *)arg;
	for (;;) {
		tgpu_req_t rq;
		if (xfer_all(m->fd, &rq, sizeof(rq), 0) != 0)
			break;
		tgpu_resp_t rp;
		memset(&rp, 0, sizeof(rp));
		switch (rq.cmd) {
		case CMD_PROBE:
			m->probe_calls++;
			if (m->probe_fail && m->probe_calls > 1u) {
				const char *msg = "probe-denied";
				rp.status = 1;
				rp.resp0 = strlen(msg);
				assert(xfer_all(m->fd, &rp, sizeof(rp), 1) == 0);
				assert(xfer_all(m->fd, (void *)(uintptr_t)msg, strlen(msg), 1) ==
				       0);
				break;
			}
			rp.resp0 = 1;
			assert(xfer_all(m->fd, &rp, sizeof(rp), 1) == 0);
			break;
		case CMD_CFG_READ:
			if (rq.arg0 == 0x04 && m->drop_on_cfg_04) {
				close(m->fd);
				return NULL;
			}
			if (rq.arg0 == 0x04 && m->oversized_cfg_err) {
				rp.status = 1;
				rp.resp0 = 8192u;
				assert(xfer_all(m->fd, &rp, sizeof(rp), 1) == 0);
				break;
			}
			if (rq.arg0 == 0x00)
				rp.resp0 = 0x220410deu; /* NVIDIA RTX 3090 */
			else if (rq.arg0 == 0x08)
				rp.resp0 = 0x030000a1u; /* VGA display controller rev 0xa1 */
			else if (rq.arg0 == 0x04 && m->hw_ones_cfg)
				rp.resp0 = 0xffffffffu;
			else
				rp.resp0 = 0;
			assert(xfer_all(m->fd, &rp, sizeof(rp), 1) == 0);
			break;
		case CMD_MAP_BAR:
			assert(rq.bar < TINYNV_MAX_BARS);
			m->bar_map_calls[rq.bar]++;
			rp.resp0 = 0x7000000000ull + (uint64_t)rq.bar * 0x10000000ull;
			rp.resp1 = (rq.bar == 1u) ? (256ull << 20) : (16ull << 20);
			assert(xfer_all(m->fd, &rp, sizeof(rp), 1) == 0);
			break;
		case CMD_PING:
			m->ping_calls++;
			assert(xfer_all(m->fd, &rp, sizeof(rp), 1) == 0);
			break;
		case CMD_MMIO_WRITE: {
			uint32_t v = 0;
			assert(rq.arg1 == 4u);
			assert(xfer_all(m->fd, &v, 4u, 0) == 0);
			m->mmio_writes++;
			if (rq.bar == 1u) {
				m->mmio_bar1_val = v;
				if (m->mmio_log_n < sizeof(m->mmio_log))
					m->mmio_log[m->mmio_log_n++] = 1u;
			} else if (rq.bar == 0u) {
				if (m->mmio_log_n < sizeof(m->mmio_log))
					m->mmio_log[m->mmio_log_n++] = 3u;
			}
			break;
		}
		case CMD_MMIO_READ: {
			assert(rq.arg1 == 4u);
			m->mmio_reads++;
			if (rq.bar == 1u && m->mmio_log_n < sizeof(m->mmio_log))
				m->mmio_log[m->mmio_log_n++] = 2u;
			uint32_t v = (rq.bar == 1u) ? m->mmio_bar1_val : 0x12345678u;
			assert(xfer_all(m->fd, &rp, sizeof(rp), 1) == 0);
			assert(xfer_all(m->fd, &v, 4u, 1) == 0);
			break;
		}
		case CMD_MAP_SYSMEM_FD: {
			if (m->fail_map) {
				rp.status = 1;
				assert(xfer_all(m->fd, &rp, sizeof(rp), 1) == 0);
				break;
			}
			size_t sz = (size_t)rq.arg0;
			if (sz < 16384u)
				sz = 16384u;
			sz = (sz + 16383u) & ~(size_t)16383u;
			uint64_t base = 0x80000000ull + (uint64_t)m->map_calls * 0x20000000ull;
			int shm_fd = make_mock_shm(sz, base);
			m->map_calls++;
			rp.resp0 = sz;
			assert(send_resp_with_fd(m->fd, &rp, shm_fd) == 0);
			close(shm_fd);
			break;
		}
		default:
			rp.status = 1;
			rp.resp0 = 0;
			assert(xfer_all(m->fd, &rp, sizeof(rp), 1) == 0);
			break;
		}
	}
	close(m->fd);
	return NULL;
}

static FILE *create_record(const char *path)
{
	int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
	assert(fd >= 0 && fchmod(fd, 0600) == 0);
	FILE *fp = fdopen(fd, "w");
	assert(fp);
	return fp;
}

/* Re-exec this binary as the private server. Record the actual child and socket
 * before listen so even failed opens can be checked for leaked resources. */
static int mock_server(const char *path)
{
	alarm(10);
	const char *mode = getenv("MOCK_TGPU_MODE");
	FILE *fp = create_record(getenv("MOCK_TGPU_RECORD"));
	fprintf(fp, "%d %s\n", (int)getpid(), path);
	assert(fclose(fp) == 0);
	if (!strcmp(mode, "exit"))
		return 17;
	if (!strcmp(mode, "ignore-term"))
		assert(signal(SIGTERM, SIG_IGN) != SIG_ERR);

	struct sockaddr_un addr = {.sun_family = AF_UNIX};
	assert(strlen(path) < sizeof(addr.sun_path));
	strcpy(addr.sun_path, path);
	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	assert(fd >= 0 && bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
	assert(listen(fd, 1) == 0);
	struct mock_tgpu mock = {
		.fd = accept(fd, NULL, NULL),
		.fail_map = !strcmp(mode, "fail"),
		.drop_on_cfg_04 = !strcmp(mode, "drop-mid-session"),
	};
	assert(mock.fd >= 0);
	close(fd);
	mock_tgpu_thread(&mock);
	if (!strcmp(mode, "drop-mid-session"))
		_exit(42);
	/* Disconnect alone must not leave a server running. */
	for (;;)
		pause();
}

/* The server outlives a disconnected transport. Kill the owner, not the server,
 * and compare the backend's sidecar with the child's independent observation. */
static void test_owner_death(const char *record, const char *sidecar, int sig)
{
	pid_t owner = fork();
	assert(owner >= 0);
	if (!owner) {
		macnv_pci_install_crash_handlers(sig == SIGHUP);
		tinynv_pci_t pci = {0};
		assert(macnv_pci_open_tinygpu(NULL, NULL, NULL, &pci) == 0);
		raise(sig);
		_exit(1);
	}
	int status;
	assert(waitpid(owner, &status, 0) == owner);
	assert(WIFSIGNALED(status) && WTERMSIG(status) == sig);
	FILE *fp = fopen(record, "r");
	int pid;
	char sock[128];
	assert(fp && fscanf(fp, "%d %127s", &pid, sock) == 2 && pid > 1);
	fclose(fp);
	assert(unlink(record) == 0);
	char *slash = strrchr(sock, '/');
	assert(slash && !strcmp(slash, "/s"));
	if (sig != SIGKILL) {
		assert(access(sock, F_OK) == -1 && errno == ENOENT);
		assert(access(sidecar, F_OK) == 0);
	}
	bool needs_reap = sig == SIGKILL || !strcmp(getenv("MOCK_TGPU_MODE"), "ignore-term");
	if (needs_reap) {
		struct stat st;
		assert(lstat(sidecar, &st) == 0 && S_ISREG(st.st_mode));
		assert((st.st_mode & 0777) == 0600 && st.st_uid == geteuid());
		char expected[160], actual[160];
		snprintf(expected, sizeof(expected), "%d\n%.*s\n", pid, (int)(slash - sock), sock);
		fp = fopen(sidecar, "r");
		assert(fp && fread(actual, 1, sizeof(actual), fp) == strlen(expected));
		assert(!memcmp(actual, expected, strlen(expected)));
		fclose(fp);
		assert(kill(pid, 0) == 0);
		if (sig == SIGKILL)
			assert(access(sock, F_OK) == 0);
		macnv_pci_reap_stale_server(sidecar);
	}
	assert(access(sock, F_OK) == -1 && errno == ENOENT);
	*slash = '\0';
	assert(access(sock, F_OK) == -1 && errno == ENOENT);
	for (int i = 0; i < 100 && kill(pid, 0) == 0; ++i)
		usleep(10000);
	assert(kill(pid, 0) == -1 && errno == ESRCH);
	/* Do not let the reaper mask a missing SIGTERM for a responsive server. */
	if (!needs_reap)
		macnv_pci_reap_stale_server(sidecar);
	assert(access(sidecar, F_OK) == -1 && errno == ENOENT);
}

static void test_unrelated_pid(const char *tmp, const char *sidecar)
{
	/* The live child is the test binary, no longer configured as TinyGPU. */
	assert(unsetenv("MACNV_TINYGPU_APP") == 0);
	pid_t child = fork();
	assert(child >= 0);
	if (!child) {
		alarm(10);
		for (;;)
			pause();
	}
	char dir[128];
	snprintf(dir, sizeof(dir), "%s/macnv-tgpu.XXXXXX", tmp);
	assert(mkdtemp(dir));
	FILE *fp = create_record(sidecar);
	assert(fprintf(fp, "%d\n%s\n", (int)child, dir) > 0);
	assert(fclose(fp) == 0);
	macnv_pci_reap_stale_server(sidecar);
	assert(access(sidecar, F_OK) == -1 && errno == ENOENT);
	assert(access(dir, F_OK) == -1 && errno == ENOENT);
	assert(waitpid(child, NULL, WNOHANG) == 0);
	assert(kill(child, SIGKILL) == 0);
	int status;
	assert(waitpid(child, &status, 0) == child);
	assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
}

static void test_external_server(const char *path)
{
	struct sockaddr_un addr = {.sun_family = AF_UNIX};
	assert(strlen(path) < sizeof(addr.sun_path));
	strcpy(addr.sun_path, path);
	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	assert(fd >= 0 && bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
	assert(listen(fd, 1) == 0);
	pid_t child = fork();
	assert(child >= 0);
	if (!child) {
		alarm(10);
		struct mock_tgpu mock = {.fd = accept(fd, NULL, NULL)};
		assert(mock.fd >= 0);
		mock_tgpu_thread(&mock);
		_exit(0);
	}
	close(fd);
	tinynv_pci_t pci = {0};
	assert(macnv_pci_open_tinygpu(path, NULL, NULL, &pci) == 0);
	pci.close(&pci);
	int status;
	assert(waitpid(child, &status, 0) == child && WIFEXITED(status) &&
	       WEXITSTATUS(status) == 0);
	assert(unlink(path) == 0);
}

static void test_unsafe_record(const char *tmp, const char *record, const char *sidecar)
{
	char dir[128];
	snprintf(dir, sizeof(dir), "%s/macnv-tgpu.XXXXXX", tmp);
	assert(mkdtemp(dir));
	FILE *fp = create_record(record);
	assert(fprintf(fp, "2147483647\n%s\n", dir) > 0);
	assert(fclose(fp) == 0);
	assert(symlink(record, sidecar) == 0);
	macnv_pci_reap_stale_server(sidecar);
	struct stat st;
	assert(lstat(sidecar, &st) == -1 && errno == ENOENT);
	assert(unlink(record) == 0 && rmdir(dir) == 0);

	/* A private-looking symlink must not authorize unlinking its target's s. */
	assert(symlink(tmp, dir) == 0);
	char sentinel[128];
	snprintf(sentinel, sizeof(sentinel), "%s/s", tmp);
	int fd = open(sentinel, O_CREAT | O_EXCL | O_WRONLY, 0600);
	assert(fd >= 0);
	close(fd);
	fp = create_record(sidecar);
	assert(fprintf(fp, "2147483647\n%s\n", dir) > 0);
	assert(fclose(fp) == 0);
	macnv_pci_reap_stale_server(sidecar);
	assert(access(sidecar, F_OK) == -1 && errno == ENOENT);
	assert(unlink(sentinel) == 0 && unlink(dir) == 0);
}

static void test_private_server(const char *exe)
{
	char tmp[] = "/tmp/macnv-pci.XXXXXX";
	char record[128], bin[PATH_MAX], sidecar[128];
	assert(mkdtemp(tmp));
	snprintf(sidecar, sizeof(sidecar), "%s/gpu.lock.tinygpu", tmp);
	assert(macnv_pci_set_server_record_path(sidecar) == 0);
	snprintf(record, sizeof(record), "%s/child", tmp);
	assert(setenv("TMPDIR", tmp, 1) == 0);
	assert(setenv("MOCK_TGPU_RECORD", record, 1) == 0);
	assert(setenv("MACNV_TINYGPU_APP", record, 1) == 0);
	tinynv_pci_t pci = {0};
	assert(macnv_pci_open_tinygpu_with_slabs(NULL, NULL, NULL, NULL, NULL, &pci) == -ENOENT);
	assert(strstr(tinynv_last_error(), "executable"));

	assert(realpath(exe, bin));
	assert(setenv("MACNV_TINYGPU_APP", bin, 1) == 0);
	/* An external socket must never cause a spawn or consume a private record. */
	int sentinel = open(sidecar, O_WRONLY | O_CREAT | O_EXCL, 0600);
	assert(sentinel >= 0 && write(sentinel, "keep", 4) == 4);
	close(sentinel);
	assert(setenv("MOCK_TGPU_MODE", "exit", 1) == 0);
	assert(macnv_pci_open_tinygpu(record, NULL, NULL, &pci) == -ENOENT);
	assert(access(record, F_OK) == -1 && errno == ENOENT);
	test_external_server(record);
	char data[5];
	sentinel = open(sidecar, O_RDONLY);
	assert(sentinel >= 0 && read(sentinel, data, sizeof(data)) == 4 &&
	       !memcmp(data, "keep", 4));
	close(sentinel);
	assert(unlink(sidecar) == 0);

	const char *modes[] = {"exit", "fail", "serve"};
	const int expected[] = {-ECHILD, -EIO, 0};
	struct macnv_slab_pool_config cfg = {.initial_slabs = 1, .slab_size_bytes = 256u * 1024u};
	for (int i = 0; i < 3; i++) {
		assert(setenv("MOCK_TGPU_MODE", modes[i], 1) == 0);
		struct macnv_tinygpu_selected sel;
		int rc = macnv_pci_open_tinygpu_with_slabs(NULL, "auto", NULL, &cfg, &sel, &pci);
		assert(rc == expected[i]);
		if (rc == -ECHILD)
			assert(strstr(tinynv_last_error(), "17"));

		FILE *fp = fopen(record, "r");
		int pid;
		char path[128];
		assert(fp && fscanf(fp, "%d %127s", &pid, path) == 2 && pid > 0);
		fclose(fp);
		assert(unlink(record) == 0);
		assert(!strncmp(path, tmp, strlen(tmp)) && path[strlen(tmp)] == '/');
		char *slash = strrchr(path, '/');
		assert(slash && !strcmp(slash, "/s"));
		if (!rc) {
			struct stat st;
			assert(sel.vendor_id == 0x10de && macnv_pci_get_client_slab_pool(&pci));
			assert(lstat(path, &st) == 0 && S_ISSOCK(st.st_mode));
			*slash = '\0';
			assert(lstat(path, &st) == 0 && S_ISDIR(st.st_mode));
			assert((st.st_mode & 0777) == 0700 && st.st_uid == geteuid());
			*slash = '/';
			assert(waitpid(pid, NULL, WNOHANG) == 0);
			pci.close(&pci);
		}
		assert(waitpid(pid, NULL, WNOHANG) == -1 && errno == ECHILD);
		assert(access(sidecar, F_OK) == -1 && errno == ENOENT);
		assert(access(path, F_OK) == -1 && errno == ENOENT);
		*slash = '\0';
		assert(access(path, F_OK) == -1 && errno == ENOENT);
	}
	test_owner_death(record, sidecar, SIGHUP);
	test_owner_death(record, sidecar, SIGQUIT);
#ifdef __APPLE__
	test_owner_death(record, sidecar, SIGKILL);
	assert(setenv("MOCK_TGPU_MODE", "ignore-term", 1) == 0);
	test_owner_death(record, sidecar, SIGKILL);
	test_owner_death(record, sidecar, SIGQUIT);
#endif
	/* Mid-session server crash captures server_exited, exit status, and cleans sidecar. */
	{
		assert(setenv("MOCK_TGPU_MODE", "drop-mid-session", 1) == 0);
		tinynv_pci_t crash_pci = {0};
		assert(macnv_pci_open_tinygpu_with_slabs(NULL, "auto", NULL, NULL, NULL,
		                                         &crash_pci) == 0);
		FILE *fp = fopen(record, "r");
		int pid = 0;
		char path[128] = {0};
		assert(fp && fscanf(fp, "%d %127s", &pid, path) == 2 && pid > 0);
		fclose(fp);
		assert(unlink(record) == 0);

		assert(crash_pci.cfg_read(&crash_pci, 0x04, 2) == 0xffffffffu);
		struct macnv_pci_transport_state ts;
		memset(&ts, 0, sizeof(ts));
		for (int i = 0; i < 100; ++i) {
			assert(macnv_pci_get_transport_state(&crash_pci, &ts));
			if (ts.server_exited)
				break;
			usleep(5000);
		}
		assert(ts.failed);
		assert(ts.cmd == CMD_CFG_READ);
		assert(ts.server_exited);
		assert(WIFEXITED(ts.server_exit_status) &&
		       WEXITSTATUS(ts.server_exit_status) == 42);
		assert(strstr(ts.detail, "server exited 42") != NULL);
		assert(macnv_pci_ping(&crash_pci) == -EIO);
		assert(access(sidecar, F_OK) == -1 && errno == ENOENT);
		crash_pci.close(&crash_pci);
		assert(waitpid(pid, NULL, WNOHANG) == -1 && errno == ECHILD);
	}

	test_unrelated_pid(tmp, sidecar);
	test_unsafe_record(tmp, record, sidecar);
	assert(macnv_pci_set_server_record_path(NULL) == 0);
	assert(rmdir(tmp) == 0);
}

static void test_pci_slab_pooling(void)
{
	int sv[2];
	assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);

	struct mock_tgpu srv;
	memset(&srv, 0, sizeof(srv));
	srv.fd = sv[1];
	pthread_t tid;
	assert(pthread_create(&tid, NULL, mock_tgpu_thread, &srv) == 0);

	struct macnv_slab_pool_config icfg;
	memset(&icfg, 0, sizeof(icfg));
	icfg.initial_slabs = 1;
	icfg.max_slabs = 4;
	icfg.slab_size_bytes = 256u * 1024u;
	icfg.page_size = MACNV_SLAB_PAGE_SIZE;
	struct macnv_slab_pool_config ccfg = icfg;
	ccfg.max_slabs = 2;

	struct macnv_tinygpu_selected sel;
	tinynv_pci_t pci;
	memset(&sel, 0, sizeof(sel));
	memset(&pci, 0, sizeof(pci));

	assert(macnv_pci_open_tinygpu_fd_with_slabs(sv[0], "auto", &icfg, &ccfg, &sel, &pci) == 0);
	assert(sel.vendor_id == 0x10deu && sel.device_id == 0x2204u);

	struct macnv_slab_pool *pool = macnv_pci_get_internal_slab_pool(&pci);
	struct macnv_slab_pool *cpool = macnv_pci_get_client_slab_pool(&pci);
	assert(pool != NULL && cpool != NULL && pool != cpool);
	size_t slab_sz = 0;
	int slab_fd = macnv_slab_pool_slab_fd(pool, 0, &slab_sz);
	assert(slab_fd >= 0 && slab_sz == 256u * 1024u);
	assert(fcntl(slab_fd, F_GETFD) >= 0);
	int client_fd = macnv_slab_pool_slab_fd(cpool, 0, NULL);
	assert(client_fd >= 0 && client_fd != slab_fd);

	/* 200 alloc/free cycles of 160 KiB (crossing the 128 KiB segment boundary!) must reuse
	 * the single pre-allocated internal slab and never issue another CMD_MAP_SYSMEM_FD RPC. */
	for (int i = 0; i < 200; ++i) {
		tinynv_dma_t dma;
		memset(&dma, 0, sizeof(dma));
		assert(pci.dma_alloc(&pci, 160u * 1024u, &dma) == 0);
		assert(dma.va != NULL);
		assert(dma.size == 160u * 1024u);
		assert(dma.npages == (160u * 1024u) / PAGE_BYTES);
		/* First 32 pages (128 KiB) come from segment 0, remaining 8 pages from segment 1. */
		assert(dma.pages[0] == 0x80000000ull);
		assert(dma.pages[31] == 0x80000000ull + 31ull * PAGE_BYTES);
		assert(dma.pages[32] == 0x90000000ull);
		assert(dma.pages[39] == 0x90000000ull + 7ull * PAGE_BYTES);
		assert(macnv_slab_pool_va_to_slab(cpool, dma.va, NULL, NULL, NULL) == -1);
		memset(dma.va, (int)(i & 0xff), dma.size);
		pci.dma_free(&pci, &dma);
	}

	struct macnv_slab_pool_stats st;
	macnv_slab_pool_get_stats(pool, &st);
	assert(st.slab_count == 1u);
	assert(st.used_bytes == 0u);
	assert(st.alloc_count == 200u && st.free_count == 200u);
	macnv_slab_pool_get_stats(cpool, &st);
	assert(st.slab_count == 1u && st.alloc_count == 0u);

	/* Client slabs never alias internal DMA, and exhausting them never starves libtinynv. */
	struct macnv_slab_alloc_info c0, c1, c2;
	assert(macnv_slab_pool_alloc_owned(cpool, 7, 0, 256u * 1024u, &c0) == 0);
	assert(macnv_slab_pool_alloc_owned(cpool, 8, 0, 256u * 1024u, &c1) == 0);
	assert(macnv_slab_pool_alloc_owned(cpool, 9, 0, 16384u, &c2) == -1);
	assert(c0.shm_fd != slab_fd && c1.shm_fd != slab_fd && c0.shm_fd != c1.shm_fd);
	assert(macnv_slab_pool_va_to_slab(pool, c0.cpu_addr, NULL, NULL, NULL) == -1);
	assert(macnv_slab_pool_va_to_slab(pool, c1.cpu_addr, NULL, NULL, NULL) == -1);
	tinynv_dma_t dma;
	memset(&dma, 0, sizeof(dma));
	assert(pci.dma_alloc(&pci, 64u * 1024u, &dma) == 0);
	assert(macnv_slab_pool_va_to_slab(pool, dma.va, NULL, NULL, NULL) == 0);
	pci.dma_free(&pci, &dma);
	assert(macnv_slab_pool_free(cpool, c0.cpu_addr) == 0);
	assert(macnv_slab_pool_free(cpool, c1.cpu_addr) == 0);

	pci.close(&pci);
	assert(pthread_join(tid, NULL) == 0);
	assert(srv.map_calls == 3u);
}

/* A failed slab mapping surfaces the transport error instead of a generic -ENOMEM. */
static void test_pci_slab_pool_error(void)
{
	int sv[2];
	assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);

	struct mock_tgpu srv;
	memset(&srv, 0, sizeof(srv));
	srv.fd = sv[1];
	srv.fail_map = true;
	pthread_t tid;
	assert(pthread_create(&tid, NULL, mock_tgpu_thread, &srv) == 0);

	struct macnv_slab_pool_config cfg;
	memset(&cfg, 0, sizeof(cfg));
	cfg.initial_slabs = 1;
	cfg.slab_size_bytes = 256u * 1024u;

	struct macnv_tinygpu_selected sel;
	tinynv_pci_t pci;
	memset(&sel, 0, sizeof(sel));
	memset(&pci, 0, sizeof(pci));
	assert(macnv_pci_open_tinygpu_fd_with_slabs(sv[0], "auto", NULL, &cfg, &sel, &pci) == -EIO);
	assert(macnv_pci_get_client_slab_pool(&pci) == NULL);

	close(sv[0]); /* on failure the caller keeps the socket */
	assert(pthread_join(tid, NULL) == 0);
	assert(srv.map_calls == 0u);
}

static void test_tinynv_host_dma_and_power_validation(void)
{
	assert(tinynv_init() == TINYNV_OK);
	tinynv_device_t dev = NULL;
	assert(tinynv_device_get(&dev, 0) == TINYNV_OK && dev != NULL);

	uint64_t bad_pages[1] = {0x1001ull};
	uint64_t good_pages[2] = {0x10000ull, 0x11000ull};
	tinynv_devptr_t va = 0;

	assert(tinynv_map_host_dma(NULL, good_pages, 2, &va) == TINYNV_ERR_INVALID);
	assert(tinynv_map_host_dma(dev, NULL, 2, &va) == TINYNV_ERR_INVALID);
	assert(tinynv_map_host_dma(dev, good_pages, 0, &va) == TINYNV_ERR_INVALID);
	assert(tinynv_map_host_dma(dev, good_pages, 2, NULL) == TINYNV_ERR_INVALID);
	assert(tinynv_map_host_dma(dev, bad_pages, 1, &va) == TINYNV_ERR_INVALID);
	/* Null device refuses GPU MMU mapping cleanly. */
	assert(tinynv_map_host_dma(dev, good_pages, 2, &va) == TINYNV_ERR_UNSUPPORTED);
	assert(tinynv_unmap_host_dma(dev, 0) == TINYNV_ERR_INVALID);
	assert(tinynv_unmap_host_dma(dev, 0x1000000000ull) == TINYNV_ERR_UNSUPPORTED);

	tinynv_power_limits_t lim;
	assert(tinynv_power_limits_get(NULL, &lim) == TINYNV_ERR_INVALID);
	assert(tinynv_power_limits_get(dev, NULL) == TINYNV_ERR_INVALID);
	assert(tinynv_power_limits_get(dev, &lim) == TINYNV_ERR_NODEV);
	assert(tinynv_power_limit_set(dev, 0) == TINYNV_ERR_INVALID);
	assert(tinynv_power_limit_set(dev, 250000u) == TINYNV_ERR_NODEV);

	tinynv_shutdown();
}

struct accept_mock_ctx {
	int listen_fd;
	struct mock_tgpu srv;
};

static void *accept_mock_thread(void *arg)
{
	struct accept_mock_ctx *ctx = (struct accept_mock_ctx *)arg;
	ctx->srv.fd = accept(ctx->listen_fd, NULL, NULL);
	assert(ctx->srv.fd >= 0);
	close(ctx->listen_fd);
	ctx->listen_fd = -1;
	return mock_tgpu_thread(&ctx->srv);
}

static void assert_bar_memoization_on_pci(tinynv_pci_t *pci)
{
	for (int i = 0; i < 6; ++i) {
		uint64_t base = 0, size = 0;
		assert(pci->bar_info(pci, 0, &base, &size) == 0);
		assert(base == 0x7000000000ull && size == (16ull << 20));
		assert(pci->bar_info(pci, 1, &base, &size) == 0);
		assert(base == 0x7010000000ull && size == (256ull << 20));

		tinynv_mmio_t m0, m1;
		assert(pci->bar_map(pci, 0, 0, 0, &m0) == 0);
		assert(m0.size == (16ull << 20));
		assert(pci->bar_map(pci, 1, 0, 0, &m1) == 0);
		assert(m1.size == (256ull << 20));
		pci->bar_unmap(pci, &m0);
		pci->bar_unmap(pci, &m1);
	}
}

static void test_pci_bar_map_memoization(void)
{
	/* macnv_pci.c backend */
	{
		int sv[2];
		assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);

		struct mock_tgpu srv;
		memset(&srv, 0, sizeof(srv));
		srv.fd = sv[1];
		pthread_t tid;
		assert(pthread_create(&tid, NULL, mock_tgpu_thread, &srv) == 0);

		struct macnv_tinygpu_selected sel;
		tinynv_pci_t pci;
		memset(&sel, 0, sizeof(sel));
		memset(&pci, 0, sizeof(pci));
		assert(macnv_pci_open_tinygpu_fd(sv[0], "auto", &sel, &pci) == 0);
		assert_bar_memoization_on_pci(&pci);
		pci.close(&pci);
		assert(pthread_join(tid, NULL) == 0);
		assert(srv.bar_map_calls[0] == 1u);
		assert(srv.bar_map_calls[1] == 1u);
	}

	/* src/tinynv/pci_tinygpu.c backend */
	{
		char dir[] = "/tmp/macnv-tinynv-bar-XXXXXX";
		assert(mkdtemp(dir) != NULL);
		char sock_path[PATH_MAX];
		snprintf(sock_path, sizeof(sock_path), "%s/s", dir);

		struct sockaddr_un addr = {.sun_family = AF_UNIX};
		assert(strlen(sock_path) < sizeof(addr.sun_path));
		strcpy(addr.sun_path, sock_path);
		int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
		assert(lfd >= 0);
		assert(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
		assert(listen(lfd, 1) == 0);

		struct accept_mock_ctx ctx;
		memset(&ctx, 0, sizeof(ctx));
		ctx.listen_fd = lfd;
		pthread_t tid;
		assert(pthread_create(&tid, NULL, accept_mock_thread, &ctx) == 0);

		tinynv_pci_t pci;
		memset(&pci, 0, sizeof(pci));
		assert(tinynv_pci_open_tinygpu(sock_path, &pci) == 0);
		assert_bar_memoization_on_pci(&pci);
		pci.close(&pci);
		assert(pthread_join(tid, NULL) == 0);
		assert(ctx.srv.bar_map_calls[0] == 1u);
		assert(ctx.srv.bar_map_calls[1] == 1u);
		assert(unlink(sock_path) == 0);
		assert(rmdir(dir) == 0);
	}
}

static void test_pci_pipelined_rd32_send_and_doorbell(void)
{
	int sv[2];
	assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);

	struct mock_tgpu srv;
	memset(&srv, 0, sizeof(srv));
	srv.fd = sv[1];
	pthread_t tid;
	assert(pthread_create(&tid, NULL, mock_tgpu_thread, &srv) == 0);

	struct macnv_tinygpu_selected sel;
	tinynv_pci_t pci;
	memset(&sel, 0, sizeof(sel));
	memset(&pci, 0, sizeof(pci));
	assert(macnv_pci_open_tinygpu_fd(sv[0], "auto", &sel, &pci) == 0);

	tinynv_mmio_t bar0, bar1;
	assert(pci.bar_map(&pci, 0, 0, 0x10000, &bar0) == 0);
	assert(pci.bar_map(&pci, 1, 0, 0x10000, &bar1) == 0);

	/* Back-to-back pipelined submits: wr(BAR1) -> rd32_send(BAR1) -> wr(BAR0).
	 * Second rd32_send drains the first reply; subsequent rd32 and ping drain cleanly. */
	nv_wr32(&bar1, 0x88, 0x11u);
	nv_rd32_send(&bar1, 0x88);
	nv_wr32(&bar0, 0x90, 0xaaaau);

	nv_wr32(&bar1, 0x88, 0x22u);
	nv_rd32_send(&bar1, 0x88);
	nv_wr32(&bar0, 0x90, 0xbbbbu);

	assert(nv_rd32(&bar1, 0x88) == 0x22u);
	assert(macnv_pci_ping(&pci) == 0);

	pci.close(&pci);
	assert(pthread_join(tid, NULL) == 0);

	assert(srv.mmio_writes == 4u);
	assert(srv.mmio_reads == 3u);
	assert(srv.mmio_log_n == 7u);
	assert(srv.mmio_log[0] == 1u); /* wr1(0x11) */
	assert(srv.mmio_log[1] == 2u); /* rd1(fence) */
	assert(srv.mmio_log[2] == 3u); /* wr0(doorbell 1) */
	assert(srv.mmio_log[3] == 1u); /* wr1(0x22) */
	assert(srv.mmio_log[4] == 2u); /* rd1(fence) */
	assert(srv.mmio_log[5] == 3u); /* wr0(doorbell 2) */
	assert(srv.mmio_log[6] == 2u); /* final sync rd1 */
}

static void test_pci_transport_state_and_ping(void)
{
	/* Case 1: live server returning hardware 0xffffffff on CFG_READ keeps transport healthy,
	 * ping uses CMD_PROBE (not CMD_PING), and preserves tinynv_last_error(). */
	{
		int sv[2];
		assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
		struct mock_tgpu srv;
		memset(&srv, 0, sizeof(srv));
		srv.fd = sv[1];
		srv.hw_ones_cfg = true;
		pthread_t tid;
		assert(pthread_create(&tid, NULL, mock_tgpu_thread, &srv) == 0);

		tinynv_pci_t pci;
		memset(&pci, 0, sizeof(pci));
		assert(macnv_pci_open_tinygpu_fd(sv[0], "auto", NULL, &pci) == 0);
		assert(pci.cfg_read(&pci, 0x04, 2) == 0xffffffffu);
		struct macnv_pci_transport_state ts;
		assert(macnv_pci_get_transport_state(&pci, &ts));
		assert(!ts.failed);

		assert(pci.bar_info(&pci, 99, NULL, NULL) == -1);
		assert(strstr(tinynv_last_error(), "out of range") != NULL);
		assert(macnv_pci_ping(&pci) == 0);
		assert(strstr(tinynv_last_error(), "out of range") != NULL);

		pci.close(&pci);
		assert(pthread_join(tid, NULL) == 0);
		assert(srv.probe_calls == 2u);
		assert(srv.ping_calls == 0u);
	}

	/* Case 2: well-formed non-zero CMD_PROBE reply returns -EPROTO without marking transport failed. */
	{
		int sv[2];
		assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
		struct mock_tgpu srv;
		memset(&srv, 0, sizeof(srv));
		srv.fd = sv[1];
		srv.probe_fail = true;
		pthread_t tid;
		assert(pthread_create(&tid, NULL, mock_tgpu_thread, &srv) == 0);

		tinynv_pci_t pci;
		memset(&pci, 0, sizeof(pci));
		assert(macnv_pci_open_tinygpu_fd(sv[0], "auto", NULL, &pci) == 0);
		assert(pci.bar_info(&pci, 99, NULL, NULL) == -1);
		assert(macnv_pci_ping(&pci) == -EPROTO);
		assert(strstr(tinynv_last_error(), "out of range") != NULL);
		struct macnv_pci_transport_state ts;
		assert(macnv_pci_get_transport_state(&pci, &ts));
		assert(!ts.failed);
		pci.close(&pci);
		assert(pthread_join(tid, NULL) == 0);
		assert(srv.probe_calls == 2u);
	}

	/* Case 3: peer closing socket marks transport failed and fails ping with -EIO without touching socket. */
	{
		int sv[2];
		assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
		struct mock_tgpu srv;
		memset(&srv, 0, sizeof(srv));
		srv.fd = sv[1];
		srv.drop_on_cfg_04 = true;
		pthread_t tid;
		assert(pthread_create(&tid, NULL, mock_tgpu_thread, &srv) == 0);

		tinynv_pci_t pci;
		memset(&pci, 0, sizeof(pci));
		assert(macnv_pci_open_tinygpu_fd(sv[0], "auto", NULL, &pci) == 0);
		assert(pci.cfg_read(&pci, 0x04, 2) == 0xffffffffu);
		struct macnv_pci_transport_state ts;
		assert(macnv_pci_get_transport_state(&pci, &ts));
		assert(ts.failed);
		assert(ts.cmd == CMD_CFG_READ);
		assert(macnv_pci_ping(&pci) == -EIO);
		pci.close(&pci);
		assert(pthread_join(tid, NULL) == 0);
	}

	/* Case 4: oversized error payload marks transport failed with EPROTO. */
	{
		int sv[2];
		assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
		struct mock_tgpu srv;
		memset(&srv, 0, sizeof(srv));
		srv.fd = sv[1];
		srv.oversized_cfg_err = true;
		pthread_t tid;
		assert(pthread_create(&tid, NULL, mock_tgpu_thread, &srv) == 0);

		tinynv_pci_t pci;
		memset(&pci, 0, sizeof(pci));
		assert(macnv_pci_open_tinygpu_fd(sv[0], "auto", NULL, &pci) == 0);
		assert(pci.cfg_read(&pci, 0x04, 2) == 0xffffffffu);
		struct macnv_pci_transport_state ts;
		assert(macnv_pci_get_transport_state(&pci, &ts));
		assert(ts.failed);
		assert(ts.cmd == CMD_CFG_READ);
		assert(ts.err_no == EPROTO);
		assert(strstr(ts.detail, "oversized-error") != NULL);
		assert(macnv_pci_ping(&pci) == -EIO);
		pci.close(&pci);
		assert(pthread_join(tid, NULL) == 0);
	}
}

struct fb_thread_arg {
	const char *path;
};

static void *fb_record_worker(void *arg)
{
	const struct fb_thread_arg *a = (const struct fb_thread_arg *)arg;
	for (int i = 0; i < 5; ++i)
		assert(macnv_pci_fault_breaker_record(a->path, "concurrent-fault") == 0);
	return NULL;
}

static void test_pci_fault_breaker(void)
{
	char dir[] = "/tmp/macnv-fb-XXXXXX";
	assert(mkdtemp(dir) != NULL);
	char state_path[PATH_MAX];
	char lock_path[PATH_MAX];
	snprintf(state_path, sizeof(state_path), "%s/faults.state", dir);
	snprintf(lock_path, sizeof(lock_path), "%s.lock", state_path);

	unsetenv("MACNV_IGNORE_FAULT_BREAKER");
	uint32_t cnt = 99;
	assert(macnv_pci_fault_breaker_check(state_path, &cnt) == 0);
	assert(cnt == 0u);

	assert(macnv_pci_fault_breaker_record(state_path, "first-fault") == 0);
	assert(macnv_pci_fault_breaker_check(state_path, &cnt) == 0);
	assert(cnt == 1u);

	assert(macnv_pci_fault_breaker_record(state_path, "bad\x1b[31m\nreason\t2") == 0);
	assert(macnv_pci_fault_breaker_check(state_path, &cnt) == -EAGAIN);
	assert(cnt == 2u);
	assert(strchr(tinynv_last_error(), '\x1b') == NULL);
	assert(strchr(tinynv_last_error(), '\t') == NULL);
	assert(strchr(tinynv_last_error(), '\n') == NULL);

	/* Extract current boot id from the state file to test tamper / parser edge cases. */
	char boot_id[64] = {0};
	{
		FILE *rfp = fopen(state_path, "r");
		assert(rfp != NULL);
		assert(fscanf(rfp, "boot=%63s", boot_id) == 1);
		assert(fclose(rfp) == 0);
	}

	/* Tampered / non-printable reason on read is sanitized before formatting into tinynv_fail. */
	{
		FILE *wfp = fopen(state_path, "w");
		assert(wfp != NULL);
		fprintf(wfp, "boot=%s count=2 reason=evil\x1b[31m\x07tag\n", boot_id);
		assert(fclose(wfp) == 0);
		assert(macnv_pci_fault_breaker_check(state_path, &cnt) == -EAGAIN);
		assert(strchr(tinynv_last_error(), '\x1b') == NULL);
		assert(strchr(tinynv_last_error(), '\x07') == NULL);
	}

	/* Corrupt / trailing-garbage / overflow count fails closed even with ignore flag set. */
	assert(setenv("MACNV_IGNORE_FAULT_BREAKER", "1", 1) == 0);
	{
		FILE *wfp = fopen(state_path, "w");
		assert(wfp != NULL);
		fprintf(wfp, "boot=%s count=0xyz reason=bad\n", boot_id);
		assert(fclose(wfp) == 0);
		assert(macnv_pci_fault_breaker_check(state_path, &cnt) == -EINVAL);

		wfp = fopen(state_path, "w");
		assert(wfp != NULL);
		fprintf(wfp, "boot=%s count=999999999999999999999999 reason=overflow\n", boot_id);
		assert(fclose(wfp) == 0);
		assert(macnv_pci_fault_breaker_check(state_path, &cnt) == -EINVAL);
	}
	unsetenv("MACNV_IGNORE_FAULT_BREAKER");

	/* Group-writable and hard-linked files fail closed (even with MACNV_IGNORE_FAULT_BREAKER=1). */
	{
		FILE *wfp = fopen(state_path, "w");
		assert(wfp != NULL);
		fprintf(wfp, "boot=%s count=2 reason=perm-check\n", boot_id);
		assert(fclose(wfp) == 0);
		assert(chmod(state_path, 0620) == 0);
		assert(setenv("MACNV_IGNORE_FAULT_BREAKER", "1", 1) == 0);
		assert(macnv_pci_fault_breaker_check(state_path, &cnt) == -EPERM);
		assert(chmod(state_path, 0600) == 0);

		char hardlink_path[PATH_MAX];
		snprintf(hardlink_path, sizeof(hardlink_path), "%s/hardlink.state", dir);
		assert(link(state_path, hardlink_path) == 0);
		assert(macnv_pci_fault_breaker_check(state_path, &cnt) == -EPERM);
		assert(unlink(hardlink_path) == 0);
		unsetenv("MACNV_IGNORE_FAULT_BREAKER");
	}

	/* Explicit override bypasses a valid trip while still reporting the count. */
	assert(setenv("MACNV_IGNORE_FAULT_BREAKER", "1", 1) == 0);
	assert(macnv_pci_fault_breaker_check(state_path, &cnt) == 0);
	assert(cnt == 2u);
	unsetenv("MACNV_IGNORE_FAULT_BREAKER");

	/* Symlink state file and symlink parent directory both fail closed with -ELOOP. */
	{
		char sym_state[PATH_MAX];
		snprintf(sym_state, sizeof(sym_state), "%s/sym.state", dir);
		assert(symlink(state_path, sym_state) == 0);
		assert(macnv_pci_fault_breaker_check(sym_state, &cnt) == -ELOOP);
		assert(macnv_pci_fault_breaker_record(sym_state, "sym-rec") == -ELOOP);
		assert(unlink(sym_state) == 0);

		char sym_dir[PATH_MAX];
		char sym_child[PATH_MAX];
		snprintf(sym_dir, sizeof(sym_dir), "%s/symdir", dir);
		snprintf(sym_child, sizeof(sym_child), "%s/faults.state", sym_dir);
		assert(symlink(dir, sym_dir) == 0);
		assert(macnv_pci_fault_breaker_check(sym_child, &cnt) == -ELOOP);
		assert(macnv_pci_fault_breaker_record(sym_child, "sym-dir-rec") == -ELOOP);
		assert(unlink(sym_dir) == 0);
	}

	/* A stale boot id (after reboot) resets count to 0. */
	{
		FILE *fp = fopen(state_path, "w");
		assert(fp != NULL);
		fprintf(fp, "boot=1.1 count=99 reason=old-boot\n");
		assert(fclose(fp) == 0);
		assert(macnv_pci_fault_breaker_check(state_path, &cnt) == 0);
		assert(cnt == 0u);
	}

	/* Nested directory creation, MACNV_FAULT_BREAKER_PATH, and overlong path fail-closed. */
	{
		char nested[PATH_MAX];
		snprintf(nested, sizeof(nested), "%s/a/b/c/faults.state", dir);
		assert(setenv("MACNV_FAULT_BREAKER_PATH", nested, 1) == 0);
		char resolved[PATH_MAX];
		assert(macnv_pci_fault_breaker_default_path(resolved, sizeof(resolved)) == 0);
		assert(strcmp(resolved, nested) == 0);
		assert(macnv_pci_fault_breaker_check(NULL, &cnt) == 0);
		assert(cnt == 0u);
		assert(macnv_pci_fault_breaker_record(NULL, "nested-fault") == 0);
		assert(macnv_pci_fault_breaker_check(NULL, &cnt) == 0);
		assert(cnt == 1u);

		/* Concurrent writers must serialize without losing increments. */
		pthread_t workers[4];
		struct fb_thread_arg arg = {.path = NULL};
		for (int i = 0; i < 4; ++i)
			assert(pthread_create(&workers[i], NULL, fb_record_worker, &arg) == 0);
		for (int i = 0; i < 4; ++i)
			assert(pthread_join(workers[i], NULL) == 0);
		assert(macnv_pci_fault_breaker_check(NULL, &cnt) == -EAGAIN);
		assert(cnt == 21u);

		char nested_lock[PATH_MAX];
		snprintf(nested_lock, sizeof(nested_lock), "%s.lock", nested);
		assert(unlink(nested) == 0);
		assert(unlink(nested_lock) == 0);
		char p1[PATH_MAX], p2[PATH_MAX], p3[PATH_MAX];
		snprintf(p1, sizeof(p1), "%s/a/b/c", dir);
		snprintf(p2, sizeof(p2), "%s/a/b", dir);
		snprintf(p3, sizeof(p3), "%s/a", dir);
		assert(rmdir(p1) == 0 && rmdir(p2) == 0 && rmdir(p3) == 0);

		char overlong[PATH_MAX + 32];
		memset(overlong, 'x', sizeof(overlong) - 1u);
		overlong[0] = '/';
		overlong[sizeof(overlong) - 1u] = '\0';
		assert(setenv("MACNV_FAULT_BREAKER_PATH", overlong, 1) == 0);
		assert(macnv_pci_fault_breaker_check(NULL, &cnt) == -ENAMETOOLONG);
		unsetenv("MACNV_FAULT_BREAKER_PATH");
	}

	/* Default ~/.cache/macnv directory validation (symlink and group-writable rejection). */
	{
		const char *orig_home = getenv("HOME");
		char saved_home[PATH_MAX];
		if (orig_home)
			snprintf(saved_home, sizeof(saved_home), "%s", orig_home);

		char fake_home[PATH_MAX];
		snprintf(fake_home, sizeof(fake_home), "%s/home", dir);
		assert(mkdir(fake_home, 0700) == 0);
		assert(setenv("HOME", fake_home, 1) == 0);

		char cache_dir[PATH_MAX], macnv_dir[PATH_MAX], def_file[PATH_MAX],
			def_lock[PATH_MAX];
		snprintf(cache_dir, sizeof(cache_dir), "%s/.cache", fake_home);
		snprintf(macnv_dir, sizeof(macnv_dir), "%s/.cache/macnv", fake_home);
		snprintf(def_file, sizeof(def_file), "%s/tinygpu_faults.state", macnv_dir);
		snprintf(def_lock, sizeof(def_lock), "%s.lock", def_file);

		assert(symlink(dir, cache_dir) == 0);
		assert(macnv_pci_fault_breaker_check(NULL, &cnt) == -ELOOP);
		assert(macnv_pci_fault_breaker_record(NULL, "bad-cache") == -ELOOP);
		assert(unlink(cache_dir) == 0);

		assert(mkdir(cache_dir, 0700) == 0);
		assert(chmod(cache_dir, 0775) == 0);
		assert(macnv_pci_fault_breaker_check(NULL, &cnt) == -EACCES);
		assert(macnv_pci_fault_breaker_record(NULL, "writable-cache") == -EACCES);
		assert(chmod(cache_dir, 0700) == 0);

		assert(macnv_pci_fault_breaker_record(NULL, "home-cache-ok") == 0);
		assert(macnv_pci_fault_breaker_check(NULL, &cnt) == 0);
		assert(cnt == 1u);

		assert(unlink(def_file) == 0);
		assert(unlink(def_lock) == 0);
		assert(rmdir(macnv_dir) == 0);
		assert(rmdir(cache_dir) == 0);
		assert(rmdir(fake_home) == 0);

		if (orig_home)
			assert(setenv("HOME", saved_home, 1) == 0);
		else
			unsetenv("HOME");
	}

	assert(unlink(state_path) == 0);
	assert(unlink(lock_path) == 0);
	assert(rmdir(dir) == 0);
}

int main(int argc, char **argv)
{
	if (argc == 3 && !strcmp(argv[1], "server"))
		return mock_server(argv[2]);
	unsetenv("TINYNV_SOCKET");
	unsetenv("TINYNV_PCI");
	test_pci_slab_pooling();
	test_pci_slab_pool_error();
	test_pci_bar_map_memoization();
	test_pci_pipelined_rd32_send_and_doorbell();
	test_pci_transport_state_and_ping();
	test_pci_fault_breaker();
	test_tinynv_host_dma_and_power_validation();
	test_private_server(argv[0]);
	printf("test_macnv_pci_slab: PASS\n");
	return 0;
}
