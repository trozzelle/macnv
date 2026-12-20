/*
 * macnv: macnvd_server.c
 */
#include "macnvd_server.h"

#include "macnv/wire.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

struct macnvd_peer_slot {
	int fd;
	int32_t pid;
	bool deferred;
	struct macnv_client *client;
	struct macnvd_vk_client *vk;
};

struct macnvd_server {
	struct macnvd_cuda_device *dev;
	struct macnvd_vk_device *vk;
	char sock_path[sizeof(((struct sockaddr_un *)0)->sun_path)];
	int listen_fd;
	int lock_fd;
	int stop_pipe_rd;
	int own_sig_pipe[2];
	int diag_pipe[2];
	bool diag_pending;
	uint64_t start_ms;
	struct macnvd_peer_slot peers[MACNVD_MAX_CLIENTS];
	uint32_t npeers;
};
static volatile sig_atomic_t g_sig_write_fd = -1;
static volatile sig_atomic_t g_diag_write_fd = -1;
static volatile sig_atomic_t g_diag_requested = 0;

static void macnvd_sig_handler(int sig)
{
	(void)sig;
	int saved_errno = errno;
	int fd = (int)g_sig_write_fd;
	if (fd >= 0) {
		uint8_t b = 1;
		ssize_t ignored = write(fd, &b, 1);
		(void)ignored;
	}
	errno = saved_errno;
}

static void macnvd_usr1_handler(int sig)
{
	(void)sig;
	int saved_errno = errno;
	int fd = (int)g_diag_write_fd;
	if (fd >= 0) {
		uint8_t b = 1;
		ssize_t ignored = write(fd, &b, 1);
		(void)ignored;
	} else {
		g_diag_requested = 1;
	}
	errno = saved_errno;
}

void macnvd_close_stop_pipe(int fds[2])
{
	g_sig_write_fd = -1;
	g_diag_requested = 0;
	signal(SIGINT, SIG_DFL);
	signal(SIGTERM, SIG_DFL);
	signal(SIGHUP, SIG_DFL);
	signal(SIGUSR1, SIG_DFL);
	close(fds[0]);
	close(fds[1]);
	fds[0] = fds[1] = -1;
}

int macnvd_open_stop_pipe(int fds[2])
{
	int err;
	if (pipe(fds) != 0)
		return -errno;
	for (int i = 0; i < 2; i++) {
		int fl = fcntl(fds[i], F_GETFL);
		if (fl < 0 || fcntl(fds[i], F_SETFD, FD_CLOEXEC) < 0 ||
		    fcntl(fds[i], F_SETFL, fl | O_NONBLOCK) < 0)
			goto fail;
	}
	g_sig_write_fd = fds[1];
	struct sigaction sa = {.sa_handler = macnvd_sig_handler, .sa_flags = SA_RESTART};
	sigemptyset(&sa.sa_mask);
	struct sigaction usr1 = {.sa_handler = macnvd_usr1_handler, .sa_flags = SA_RESTART};
	sigemptyset(&usr1.sa_mask);
	if (sigaction(SIGINT, &sa, NULL) || sigaction(SIGTERM, &sa, NULL) ||
	    sigaction(SIGHUP, &sa, NULL) || sigaction(SIGUSR1, &usr1, NULL) ||
	    signal(SIGPIPE, SIG_IGN) == SIG_ERR)
		goto fail;
	return 0;

fail:
	err = errno;
	macnvd_close_stop_pipe(fds);
	return -err;
}

static uint64_t now_mono_ms(void)
{
	struct timespec ts;
	if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
		return 0;
	return (uint64_t)ts.tv_sec * 1000ull + (uint64_t)(ts.tv_nsec / 1000000l);
}

static int mkdir_p_parent(const char *path)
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
	return 0;
}

#define DEFAULT_LOCK_SUFFIX "/.cache/macnv/macnvd.lock"

static int ensure_cache_dir(const char *path)
{
	if (mkdir(path, 0700) && errno != EEXIST)
		return -errno;
	struct stat st;
	if (lstat(path, &st))
		return -errno;
	if (!S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0022)) {
		errno = EACCES;
		return -EACCES;
	}
	return 0;
}

/* Validate each cache ancestor before traversing it. Explicit lock paths may
 * have different parent policies (including a shared temporary directory). */
static int prepare_lock_dir(const char *path)
{
	const char *home = getenv("HOME");
	size_t n = home ? strlen(home) : 0;
	if (!n || strncmp(path, home, n) || strcmp(path + n, DEFAULT_LOCK_SUFFIX))
		return mkdir_p_parent(path);

	char dir[PATH_MAX];
	if (strlen(path) >= sizeof(dir))
		return -ENAMETOOLONG;
	memcpy(dir, path, n);
	memcpy(dir + n, "/.cache", sizeof("/.cache"));
	int rc = ensure_cache_dir(dir);
	if (rc != 0)
		return rc;
	memcpy(dir + n, "/.cache/macnv", sizeof("/.cache/macnv"));
	return ensure_cache_dir(dir);
}

int macnvd_default_lock_path(char *out, size_t out_sz)
{
	if (!out || out_sz == 0)
		return -EINVAL;
	const char *env = getenv(MACNV_LOCK_PATH_ENV);
	if (env && env[0]) {
		int n = snprintf(out, out_sz, "%s", env);
		return (n > 0 && (size_t)n < out_sz) ? 0 : -ENAMETOOLONG;
	}
	const char *home = getenv("HOME");
	if (home && home[0]) {
		int n = snprintf(out, out_sz, "%s" DEFAULT_LOCK_SUFFIX, home);
		return (n > 0 && (size_t)n < out_sz) ? 0 : -ENAMETOOLONG;
	}
	int n = snprintf(out, out_sz, MACNV_LOCK_FALLBACK_FMT, (unsigned)geteuid());
	return (n > 0 && (size_t)n < out_sz) ? 0 : -ENAMETOOLONG;
}

int macnvd_lock_acquire(const char *path, int *fd_out)
{
	if (!path || !path[0] || !fd_out)
		return -EINVAL;
	*fd_out = -1;

	int rc = prepare_lock_dir(path);
	if (rc != 0) {
		fprintf(stderr, "[macnvd] unsafe or inaccessible lock directory for %s: %s\n", path,
		        strerror(-rc));
		return rc;
	}

	int fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (fd < 0) {
		rc = -errno;
		fprintf(stderr, "[macnvd] cannot open lockfile %s: %s\n", path, strerror(-rc));
		return rc;
	}

	struct stat st;
	if (fstat(fd, &st) != 0)
		goto fail;
	if (!S_ISREG(st.st_mode) || st.st_nlink != 1 || st.st_uid != geteuid()) {
		fprintf(stderr,
		        "[macnvd] unsafe lockfile %s: expected a regular file with "
		        "one link owned by uid %u\n",
		        path, (unsigned)geteuid());
		close(fd);
		return -EPERM;
	}

	char pid[32] = {0};
	if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
		if (errno != EWOULDBLOCK && errno != EAGAIN)
			goto fail;
		ssize_t size = pread(fd, pid, sizeof(pid) - 1, 0);
		size_t digits = strspn(pid, "0123456789");
		if (size > 1 && digits == (size_t)size - 1 && pid[digits] == '\n')
			fprintf(stderr, "[macnvd] GPU lock busy: %s (holder PID %.*s)\n", path,
			        (int)digits, pid);
		else
			fprintf(stderr, "[macnvd] GPU lock busy: %s\n", path);
		close(fd);
		return -EBUSY;
	}
	int len = snprintf(pid, sizeof(pid), "%d\n", (int)getpid());
	if (fchmod(fd, 0600) || ftruncate(fd, 0))
		goto fail;
	ssize_t written = write(fd, pid, (size_t)len);
	if (written != len) {
		if (written >= 0)
			errno = EIO;
		goto fail;
	}
	*fd_out = fd;
	return 0;

fail:
	rc = -errno;
	fprintf(stderr, "[macnvd] cannot lock or update %s: %s\n", path, strerror(-rc));
	close(fd);
	return rc;
}

void macnvd_lock_release(int fd)
{
	if (fd >= 0) {
		(void)flock(fd, LOCK_UN);
		close(fd);
	}
}

static bool peer_uid_allowed(int fd)
{
#if defined(__APPLE__)
	uid_t euid = 0;
	gid_t egid = 0;
	if (getpeereid(fd, &euid, &egid) != 0)
		return false;
	return euid == geteuid();
#elif defined(SO_PEERCRED)
	struct ucred cred;
	socklen_t len = sizeof(cred);
	if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0)
		return false;
	return cred.uid == geteuid();
#else
	(void)fd;
	return true;
#endif
}

/*
 * Process id of the connected peer (LOCAL_PEERPID on Darwin, SO_PEERCRED on Linux), or 0 when it
 * cannot be determined. The daemon retains a client's slabs until this process exits.
 */
static int32_t peer_pid_of(int fd)
{
#if defined(__APPLE__) && defined(LOCAL_PEERPID)
	pid_t pid = 0;
	socklen_t len = sizeof(pid);
	if (getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &len) != 0 || len != sizeof(pid))
		return 0;
	return pid > 0 ? (int32_t)pid : 0;
#elif defined(SO_PEERCRED)
	struct ucred cred;
	socklen_t len = sizeof(cred);
	if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &len) != 0)
		return 0;
	return cred.pid > 0 ? (int32_t)cred.pid : 0;
#else
	(void)fd;
	return 0;
#endif
}

static int bind_listen_socket(const char *path)
{
	if (!path || !path[0])
		return -EINVAL;
	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	if (strlen(path) >= sizeof(addr.sun_path))
		return -ENAMETOOLONG;
	addr.sun_family = AF_UNIX;
	memcpy(addr.sun_path, path, strlen(path) + 1u);

	struct stat st;
	if (lstat(path, &st) == 0) {
		if (!S_ISSOCK(st.st_mode))
			return -EEXIST;
		if (st.st_uid != geteuid())
			return -EACCES;
		if (unlink(path) != 0 && errno != ENOENT)
			return -errno;
	} else if (errno != ENOENT) {
		return -errno;
	}

	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
		return -errno;
	(void)fcntl(fd, F_SETFD, FD_CLOEXEC);

	mode_t prev = umask(0177);
	int rc = bind(fd, (const struct sockaddr *)&addr, sizeof(addr));
	int saved = errno;
	umask(prev);
	if (rc != 0) {
		close(fd);
		return -saved;
	}
	if (chmod(path, 0600) != 0) {
		saved = errno;
		close(fd);
		(void)unlink(path);
		return -saved;
	}
	if (listen(fd, 64) != 0) {
		saved = errno;
		close(fd);
		(void)unlink(path);
		return -saved;
	}
	return fd;
}

int macnvd_server_create(struct macnvd_cuda_device *dev, const struct macnvd_server_config *cfg,
                         struct macnvd_server **out)
{
	if (!dev || !cfg || !out)
		return -EINVAL;
	*out = NULL;

	const char *sock_path = cfg->socket_path ? cfg->socket_path : MACNV_DEFAULT_SOCK_PATH;
	if (!sock_path[0])
		return -EINVAL;
	if (strlen(sock_path) >= sizeof(((struct sockaddr_un *)0)->sun_path))
		return -ENAMETOOLONG;

	struct macnvd_server *srv = calloc(1, sizeof(*srv));
	if (!srv)
		return -ENOMEM;
	srv->dev = dev;
	srv->vk = cfg->vk;
	srv->listen_fd = -1;
	srv->lock_fd = -1;
	srv->stop_pipe_rd = cfg->stop_pipe_rd_fd;
	srv->own_sig_pipe[0] = -1;
	srv->own_sig_pipe[1] = -1;
	srv->diag_pipe[0] = -1;
	srv->diag_pipe[1] = -1;
	srv->start_ms = now_mono_ms();
	snprintf(srv->sock_path, sizeof(srv->sock_path), "%s", sock_path);
	for (uint32_t i = 0; i < MACNVD_MAX_CLIENTS; ++i)
		srv->peers[i].fd = -1;
	/* Only store locks we own. A preacquired lock must outlive this server. */
	if (cfg->preacquired_lock_fd < 0 && (!cfg->lock_path || cfg->lock_path[0])) {
		char lock_buf[PATH_MAX];
		const char *lp = cfg->lock_path;
		if (!lp) {
			int rc = macnvd_default_lock_path(lock_buf, sizeof(lock_buf));
			if (rc != 0) {
				free(srv);
				return rc;
			}
			lp = lock_buf;
		}
		int rc = macnvd_lock_acquire(lp, &srv->lock_fd);
		if (rc != 0) {
			free(srv);
			return rc;
		}
	}
	int lfd = bind_listen_socket(srv->sock_path);
	if (lfd < 0) {
		macnvd_lock_release(srv->lock_fd);
		free(srv);
		return lfd;
	}
	srv->listen_fd = lfd;

	if (cfg->install_signal_handlers) {
		int rc = macnvd_open_stop_pipe(srv->own_sig_pipe);
		if (rc != 0) {
			macnvd_server_destroy(srv);
			return rc;
		}
	}

	if (pipe(srv->diag_pipe) != 0) {
		int rc = -errno;
		macnvd_server_destroy(srv);
		return rc;
	}
	for (int i = 0; i < 2; i++) {
		int fl = fcntl(srv->diag_pipe[i], F_GETFL);
		if (fl < 0 || fcntl(srv->diag_pipe[i], F_SETFD, FD_CLOEXEC) < 0 ||
		    fcntl(srv->diag_pipe[i], F_SETFL, fl | O_NONBLOCK) < 0) {
			int rc = -errno;
			macnvd_server_destroy(srv);
			return rc;
		}
	}
	g_diag_write_fd = srv->diag_pipe[1];

	*out = srv;
	return 0;
}

static void drop_peer(struct macnvd_server *srv, uint32_t idx)
{
	if (idx >= srv->npeers)
		return;
	struct macnvd_peer_slot slot = srv->peers[idx];
	/* Vulkan first, and it destroys the CUDA client itself once its slab slices are given back
	 * (after channels still draining have retired), so that the connection's slabs are retained
	 * or released only then. */
	if (slot.vk)
		macnvd_vk_client_destroy(slot.vk);
	else if (slot.client)
		macnvd_cuda_client_destroy(slot.client);
	if (slot.fd >= 0)
		close(slot.fd);
	srv->npeers--;
	if (idx < srv->npeers)
		srv->peers[idx] = srv->peers[srv->npeers];
	srv->peers[srv->npeers].fd = -1;
	srv->peers[srv->npeers].client = NULL;
	srv->peers[srv->npeers].vk = NULL;
}

static bool is_vk_op(uint16_t op)
{
	return (op >= MACNV_OP_VK_INFO && op <= MACNV_OP_VK_TIMESTAMP) ||
	       op == MACNV_OP_VK_BO_EXPORT || op == MACNV_OP_VK_BO_IMPORT;
}

static void handle_telemetry(struct macnvd_server *srv, int peer_fd,
                             const struct macnv_msg_hdr *hdr)
{
	struct macnv_telemetry_resp t;
	uint32_t others = (srv->npeers > 0) ? (srv->npeers - 1u) : 0u;
	uint64_t up = now_mono_ms() - srv->start_ms;
	macnvd_cuda_fill_telemetry(srv->dev, others, up, &t);

	struct macnv_msg_hdr rep;
	memset(&rep, 0, sizeof(rep));
	rep.magic = MACNV_WIRE_MAGIC;
	rep.version = MACNV_WIRE_VERSION;
	rep.op = hdr->op;
	rep.req_id = hdr->req_id;
	rep.payload_len = (uint32_t)sizeof(t);
	rep.status = 0;
	(void)macnv_wire_send(peer_fd, &rep, &t, NULL, 0);
}

/*
 * One worker, at most one request in flight. It owns the entire driver and
 * the request's connection until the completion byte. The poll thread can
 * still accept connections and answer stateless discovery from a snapshot;
 * it must not touch the driver, run Vulkan ticks or tear down clients.
 */
struct cuda_worker {
	pthread_mutex_t lock;
	pthread_cond_t ready;
	int done[2];
	bool stop;
	struct macnvd_cuda_device *dev;
	struct macnv_client *client;
	int fd;
	struct macnv_msg_hdr hdr;
	uint8_t *payload;
};

static void *run_cuda(void *arg)
{
	struct cuda_worker *w = arg;
	pthread_mutex_lock(&w->lock);
	for (;;) {
		while (w->fd < 0 && !w->stop)
			pthread_cond_wait(&w->ready, &w->lock);
		if (w->fd < 0)
			break;
		macnvd_cuda_handle(w->dev, w->fd, &w->client, &w->hdr, w->payload);
		free(w->payload);
		w->fd = -1;
		while (write(w->done[1], "x", 1) < 0 && errno == EINTR) {}
	}
	pthread_mutex_unlock(&w->lock);
	return NULL;
}

static bool cuda_may_wait(uint16_t op)
{
	return op == MACNV_OP_CUDA_STREAM_SYNC || op == MACNV_OP_CUDA_STREAM_WAIT_EVENT ||
	       op == MACNV_OP_CUDA_EVENT_SYNC || op == MACNV_OP_CUDA_MEMCPY_DTOH ||
	       op == MACNV_OP_CUDA_MEMCPY_HTOD || op == MACNV_OP_CUDA_MEMCPY_DTOD;
}

/* Leave other requests in the socket, in order, until the driver is free.
 * Never wait for a payload or consume a partial frame on the discovery path. */
static void serve_discovery(struct macnvd_server *srv, uint32_t idx,
                            const struct macnv_vk_info_resp *info)
{
	struct macnvd_peer_slot *peer = &srv->peers[idx];
	struct macnv_msg_hdr hdr;
	ssize_t n = recv(peer->fd, &hdr, sizeof(hdr), MSG_PEEK | MSG_DONTWAIT);
	if (n == 0 && !peer->client) {
		drop_peer(srv, idx);
		return;
	}
	if (n != sizeof(hdr) || hdr.op != MACNV_OP_VK_INFO || hdr.payload_len || hdr.flags) {
		peer->deferred = true;
		return;
	}
	uint8_t *payload;
	if (macnv_wire_recv(peer->fd, &hdr, &payload, NULL, NULL, 0) == 0) {
		hdr.status = 0;
		hdr.payload_len = sizeof(*info);
		if (macnv_wire_send(peer->fd, &hdr, info, NULL, 0) == 0)
			return;
	}
	/* A failed frame cannot be reused. Defer any driver teardown. */
	shutdown(peer->fd, SHUT_RDWR);
	peer->deferred = true;
}

static void server_dump_diagnostics_if_due(struct macnvd_server *srv,
                                           const struct macnv_vk_info_resp *busy_info)
{
	if (busy_info)
		return;
	if (g_diag_requested) {
		g_diag_requested = 0;
		srv->diag_pending = true;
	}
	if (!srv->diag_pending)
		return;
	srv->diag_pending = false;
	macnvd_cuda_dump_diagnostics(srv->dev);
	if (srv->vk)
		macnvd_vk_dump_diagnostics(srv->vk);
}

static int poll_clients(struct macnvd_server *srv, struct cuda_worker *worker)
{
	const struct macnv_vk_info_resp *busy_info = NULL;
	uint32_t resume_before = MACNVD_MAX_CLIENTS;

	for (;;) {
		server_dump_diagnostics_if_due(srv, busy_info);

		struct pollfd pfds[MACNVD_MAX_CLIENTS + 6u];
		nfds_t nfds = 0;

		int listen_idx = (int)nfds;
		pfds[nfds].fd = srv->listen_fd;
		pfds[nfds].events = POLLIN;
		pfds[nfds].revents = 0;
		nfds++;

		int sig_idx = -1;
		if (srv->own_sig_pipe[0] >= 0) {
			sig_idx = (int)nfds;
			pfds[nfds].fd = srv->own_sig_pipe[0];
			pfds[nfds].events = POLLIN;
			pfds[nfds].revents = 0;
			nfds++;
		}

		int stop_idx = -1;
		if (srv->stop_pipe_rd >= 0) {
			stop_idx = (int)nfds;
			pfds[nfds].fd = srv->stop_pipe_rd;
			pfds[nfds].events = POLLIN;
			pfds[nfds].revents = 0;
			nfds++;
		}

		int diag_idx = -1;
		if (srv->diag_pipe[0] >= 0) {
			diag_idx = (int)nfds;
			pfds[nfds].fd = srv->diag_pipe[0];
			pfds[nfds].events = POLLIN;
			pfds[nfds].revents = 0;
			nfds++;
		}

		/* Reaping retained slabs also needs the driver. Watch for CUDA completion instead
		 * while the worker owns it; peer exit notifications stay queued. */
		int watch_idx = -1;
		int watch_fd = busy_info ? worker->done[0] : macnvd_cuda_peer_watch_fd(srv->dev);
		if (watch_fd >= 0) {
			watch_idx = (int)nfds;
			pfds[nfds].fd = watch_fd;
			pfds[nfds].events = POLLIN;
			pfds[nfds].revents = 0;
			nfds++;
		}

		int export_idx = -1;
		int export_fd = (!busy_info && srv->vk) ? macnvd_vk_export_watch_fd(srv->vk) : -1;
		if (export_fd >= 0) {
			export_idx = (int)nfds;
			pfds[nfds].fd = export_fd;
			pfds[nfds].events = POLLIN;
			pfds[nfds].revents = 0;
			nfds++;
		}

		uint32_t peer_base = (uint32_t)nfds;
		for (uint32_t i = 0; i < srv->npeers; ++i) {
			pfds[nfds].fd = srv->peers[i].deferred ? -1 : srv->peers[i].fd;
			pfds[nfds].events = POLLIN;
			pfds[nfds].revents = 0;
			nfds++;
		}

		/* Resume the interrupted sweep before taking more CUDA work from the same
		 * peer. Poll again because discovery may have consumed readable frames. */
		uint32_t limit = busy_info ? MACNVD_MAX_CLIENTS : resume_before;
		int timeout = -1;
		if (!busy_info) {
			if (limit != MACNVD_MAX_CLIENTS)
				timeout = 0;
			else if (srv->vk)
				timeout = macnvd_vk_poll_timeout_ms(srv->vk);
		}
		int prc = poll(pfds, nfds, timeout);
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		if (!busy_info)
			resume_before = MACNVD_MAX_CLIENTS;

		if ((sig_idx >= 0 && (pfds[sig_idx].revents & (POLLIN | POLLHUP))) ||
		    (stop_idx >= 0 && (pfds[stop_idx].revents & (POLLIN | POLLHUP)))) {
			break;
		}

		if (diag_idx >= 0 && (pfds[diag_idx].revents & POLLIN)) {
			uint8_t buf[64];
			bool got_byte = false;
			while (read(srv->diag_pipe[0], buf, sizeof(buf)) > 0)
				got_byte = true;
			if (got_byte)
				srv->diag_pending = true;
		}

		if (watch_idx >= 0 && (pfds[watch_idx].revents & POLLIN)) {
			if (busy_info) {
				char b;
				if (read(worker->done[0], &b, 1) < 0) {
					if (errno == EINTR)
						continue;
					return -errno;
				}
				/* Acquire the worker's writes before touching any client state. */
				pthread_mutex_lock(&worker->lock);
				pthread_mutex_unlock(&worker->lock);
				busy_info = NULL;
				limit = 0;
				for (uint32_t i = 0; i < srv->npeers; i++)
					srv->peers[i].deferred = false;
			} else {
				(void)macnvd_cuda_reap_exited_peers(srv->dev);
			}
		}

		if (export_idx >= 0 && (pfds[export_idx].revents & POLLIN))
			macnvd_vk_reap_exports(srv->vk);

		server_dump_diagnostics_if_due(srv, busy_info);

		/* Accept new clients */
		if (pfds[listen_idx].revents & POLLIN) {
			int cfd = accept(srv->listen_fd, NULL, NULL);
			if (cfd >= 0) {
				(void)fcntl(cfd, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
				const int nosigpipe = 1;
				(void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosigpipe,
				                 sizeof(nosigpipe));
#endif
				struct timeval tv = {.tv_sec = 30, .tv_usec = 0};
				(void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
				(void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
				int32_t pid = 0;
				/* A peer whose process cannot be identified could never have its
				 * slabs safely reclaimed: refuse it. */
				if (!peer_uid_allowed(cfd) || srv->npeers >= MACNVD_MAX_CLIENTS ||
				    (pid = peer_pid_of(cfd)) <= 0) {
					close(cfd);
				} else {
					srv->peers[srv->npeers++] =
						(struct macnvd_peer_slot){.fd = cfd, .pid = pid};
				}
			}
		}
		for (int i = (int)srv->npeers - 1; i >= 0; --i) {
			uint32_t pidx = (uint32_t)i;
			uint32_t fidx = peer_base + pidx;
			if (fidx >= (uint32_t)nfds)
				continue;
			short rev = pfds[fidx].revents;
			if (!(rev & (POLLIN | POLLHUP | POLLERR)))
				continue;
			if (pidx >= limit)
				continue;
			if (busy_info) {
				serve_discovery(srv, pidx, busy_info);
				continue;
			}
			struct macnvd_peer_slot *peer = &srv->peers[pidx];
			if (!peer->client &&
			    macnvd_cuda_client_create(srv->dev, peer->pid, &peer->client) != 0) {
				drop_peer(srv, pidx);
				continue;
			}

			struct macnv_msg_hdr hdr;
			uint8_t *payload = NULL;
			int in_fd = -1;
			uint32_t in_nfds = 0;
			int rrc = macnv_wire_recv(peer->fd, &hdr, &payload, &in_fd, &in_nfds, 1u);
			if (rrc != 0) {
				drop_peer(srv, pidx);
				continue;
			}

			if (srv->vk && hdr.op == MACNV_OP_VK_EXEC && in_nfds == 0 && peer->vk &&
			    hdr.payload_len >= sizeof(struct macnv_vk_exec_req)) {
				enum { MACNVD_EXEC_BATCH_MAX = 32 };
				struct macnv_msg_hdr batch_hdrs[MACNVD_EXEC_BATCH_MAX];
				uint8_t *batch_payloads[MACNVD_EXEC_BATCH_MAX];
				uint32_t nbatch = 1u;
				struct macnv_vk_exec_req first_req;
				memcpy(&first_req, payload, sizeof(first_req));
				batch_hdrs[0] = hdr;
				batch_payloads[0] = payload;
				payload = NULL;

				/* Zero-delay non-blocking drain of consecutive complete
				 * same-channel NOREPLY VK_EXEC frames already buffered in the
				 * socket receive queue. Any non-EXEC, replying, partial, fd-bearing
				 * or different-channel frame stays untouched in peer->fd in exact
				 * FIFO order. */
				bool peer_dead = false;
				while (nbatch < MACNVD_EXEC_BATCH_MAX) {
					int avail = 0;
					const size_t min_peek = sizeof(struct macnv_msg_hdr) +
					                        sizeof(struct macnv_vk_exec_req);
					if (ioctl(peer->fd, FIONREAD, &avail) != 0 ||
					    avail < (int)min_peek)
						break;
					uint8_t peek[sizeof(struct macnv_msg_hdr) +
					             sizeof(struct macnv_vk_exec_req)];
					ssize_t pn = recv(peer->fd, peek, sizeof(peek),
					                  MSG_PEEK | MSG_DONTWAIT);
					if (pn != (ssize_t)sizeof(peek))
						break;
					struct macnv_msg_hdr nh;
					struct macnv_vk_exec_req nr;
					memcpy(&nh, peek, sizeof(nh));
					memcpy(&nr, peek + sizeof(nh), sizeof(nr));
					if (nh.magic != MACNV_WIRE_MAGIC ||
					    nh.version != MACNV_WIRE_VERSION ||
					    nh.op != MACNV_OP_VK_EXEC ||
					    (nh.flags & MACNV_FLAG_NOREPLY) == 0 ||
					    (nh.flags &
					     (MACNV_FLAG_HAS_FDS | MACNV_FLAG_HAS_SLAB_FDS)) != 0 ||
					    nh.payload_len < sizeof(struct macnv_vk_exec_req) ||
					    nh.payload_len > MACNV_MAX_PAYLOAD_BYTES ||
					    (size_t)avail < sizeof(nh) + (size_t)nh.payload_len ||
					    nr.chan_id != first_req.chan_id)
						break;

					struct macnv_msg_hdr bh;
					uint8_t *bp = NULL;
					int bfd = -1;
					uint32_t bnfds = 0;
					int brrc = macnv_wire_recv(peer->fd, &bh, &bp, &bfd, &bnfds,
					                           1u);
					if (brrc != 0) {
						peer_dead = true;
						break;
					}
					if (bnfds > 0) {
						/* Unexpected SCM_RIGHTS fd: dispatch batch first,
						 * then deliver this message cleanly in order. */
						macnvd_vk_handle_exec_batch(
							srv->vk, peer->fd, &peer->client, &peer->vk,
							batch_hdrs,
							(const uint8_t *const *)batch_payloads,
							nbatch);
						for (uint32_t bi = 0; bi < nbatch; bi++)
							free(batch_payloads[bi]);
						nbatch = 0;
						macnvd_vk_handle_fd(srv->vk, peer->fd,
						                    &peer->client, &peer->vk, &bh,
						                    bp, bfd);
						free(bp);
						break;
					}
					batch_hdrs[nbatch] = bh;
					batch_payloads[nbatch] = bp;
					nbatch++;
				}
				if (nbatch == 1u) {
					macnvd_vk_handle_fd(srv->vk, peer->fd, &peer->client,
					                    &peer->vk, &batch_hdrs[0],
					                    batch_payloads[0], -1);
				} else if (nbatch > 1u) {
					macnvd_vk_handle_exec_batch(
						srv->vk, peer->fd, &peer->client, &peer->vk,
						batch_hdrs, (const uint8_t *const *)batch_payloads,
						nbatch);
				}
				for (uint32_t bi = 0; bi < nbatch; bi++)
					free(batch_payloads[bi]);
				if (peer_dead) {
					drop_peer(srv, pidx);
					continue;
				}
			} else if (srv->vk && is_vk_op(hdr.op)) {
				macnvd_vk_handle_fd(srv->vk, peer->fd, &peer->client, &peer->vk,
				                    &hdr, payload, in_fd);
			} else if (in_nfds > 0) {
				if (hdr.op == MACNV_OP_CUDA_MODULE_LOAD && in_nfds == 1u &&
				    (hdr.flags & MACNV_FLAG_HAS_FDS) != 0) {
					macnvd_cuda_handle_fd(srv->dev, peer->fd, &peer->client,
					                      &hdr, payload, in_fd);
				} else {
					close(in_fd);
					if (!(hdr.flags & MACNV_FLAG_NOREPLY)) {
						struct macnv_msg_hdr rep = {
							.magic = MACNV_WIRE_MAGIC,
							.version = MACNV_WIRE_VERSION,
							.op = hdr.op,
							.req_id = hdr.req_id,
							.status = -MACNV_LX_EINVAL,
						};
						(void)macnv_wire_send(peer->fd, &rep, NULL, NULL,
						                      0);
					}
				}
			} else if (hdr.op == MACNV_OP_TELEMETRY &&
			           !(hdr.flags & MACNV_FLAG_NOREPLY)) {
				handle_telemetry(srv, peer->fd, &hdr);
			} else if (srv->vk && cuda_may_wait(hdr.op)) {
				busy_info = macnvd_vk_snapshot(srv->vk);
				resume_before = pidx ? pidx : MACNVD_MAX_CLIENTS;
				peer->deferred = true;
				pthread_mutex_lock(&worker->lock);
				worker->fd = peer->fd;
				worker->client = peer->client;
				worker->hdr = hdr;
				worker->payload = payload;
				pthread_cond_signal(&worker->ready);
				pthread_mutex_unlock(&worker->lock);
				continue;
			} else {
				macnvd_cuda_handle(srv->dev, peer->fd, &peer->client, &hdr,
				                   payload);
			}
			free(payload);
		}

		/* Deferred Vulkan work that is due finishes - queued binds and execs, waits, channels
		 * draining - and a peer one of its replies could not reach is dropped. */
		if (srv->vk && !busy_info) {
			macnvd_vk_tick(srv->vk, macnvd_vk_now_ns());
			for (int i = (int)srv->npeers - 1; i >= 0; --i) {
				if (macnvd_vk_client_broken(srv->peers[i].vk))
					drop_peer(srv, (uint32_t)i);
			}
		}
	}

	return 0;
}

int macnvd_server_run(struct macnvd_server *srv)
{
	if (!srv || srv->listen_fd < 0)
		return -EINVAL;
	if (!srv->vk)
		return poll_clients(srv, NULL);

	struct cuda_worker worker = {.lock = PTHREAD_MUTEX_INITIALIZER,
	                             .ready = PTHREAD_COND_INITIALIZER,
	                             .fd = -1,
	                             .dev = srv->dev};
	if (pipe(worker.done) != 0)
		return -errno;
	for (int i = 0; i < 2; i++)
		(void)fcntl(worker.done[i], F_SETFD, FD_CLOEXEC);
	pthread_t thread;
	int rc = -pthread_create(&thread, NULL, run_cuda, &worker);
	if (!rc) {
		rc = poll_clients(srv, &worker);
		/* Even on SIGTERM, finish an accepted request before releasing its client. */
		pthread_mutex_lock(&worker.lock);
		worker.stop = true;
		pthread_cond_signal(&worker.ready);
		pthread_mutex_unlock(&worker.lock);
		pthread_join(thread, NULL);
	}
	close(worker.done[0]);
	close(worker.done[1]);
	pthread_cond_destroy(&worker.ready);
	pthread_mutex_destroy(&worker.lock);
	return rc;
}

void macnvd_server_destroy(struct macnvd_server *srv)
{
	if (!srv)
		return;
	while (srv->npeers > 0)
		drop_peer(srv, srv->npeers - 1u);
	if (srv->listen_fd >= 0) {
		close(srv->listen_fd);
		srv->listen_fd = -1;
	}
	if (srv->sock_path[0])
		(void)unlink(srv->sock_path);
	if (srv->diag_pipe[1] >= 0 && g_diag_write_fd == srv->diag_pipe[1]) {
		g_diag_write_fd = -1;
		g_diag_requested = 0;
	}
	if (srv->diag_pipe[1] >= 0) {
		close(srv->diag_pipe[1]);
		srv->diag_pipe[1] = -1;
	}
	if (srv->diag_pipe[0] >= 0) {
		close(srv->diag_pipe[0]);
		srv->diag_pipe[0] = -1;
	}
	if (srv->own_sig_pipe[0] >= 0)
		macnvd_close_stop_pipe(srv->own_sig_pipe);
	macnvd_lock_release(srv->lock_fd);
	free(srv);
}
