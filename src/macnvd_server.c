/*
 * macnv: macnvd_server.c
 */
#include "macnvd_server.h"

#include "macnv/wire.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

struct macnvd_peer_slot {
	int fd;
	struct macnv_client *client;
	struct macnvd_vk_client *vk;
};

struct macnvd_server {
	struct macnvd_cuda_device *dev;
	struct macnvd_vk_device *vk;
	char sock_path[PATH_MAX];
	int listen_fd;
	int lock_fd;
	int stop_pipe_rd;
	int own_sig_pipe[2];
	uint64_t start_ms;
	struct macnvd_peer_slot peers[MACNVD_MAX_CLIENTS];
	uint32_t npeers;
};
static volatile sig_atomic_t g_sig_write_fd = -1;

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
		int n = snprintf(out, out_sz, "%s/.cache/macnv/macnvd.lock", home);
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

	int rc = mkdir_p_parent(path);
	if (rc != 0)
		return rc;

	int fd = open(path, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (fd < 0)
		return -errno;

	struct stat st;
	if (fstat(fd, &st) != 0) {
		int err = -errno;
		close(fd);
		return err;
	}
	if (!S_ISREG(st.st_mode) || st.st_nlink != 1 || st.st_uid != geteuid()) {
		close(fd);
		return -EPERM;
	}

	if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
		int err = (errno == EWOULDBLOCK || errno == EAGAIN) ? -EBUSY : -errno;
		close(fd);
		return err;
	}

	*fd_out = fd;
	return 0;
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

	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
		return -errno;
	(void)fcntl(fd, F_SETFD, FD_CLOEXEC);

	/* Only unlink a pre-existing socket file, never arbitrary regular files. */
	struct stat st;
	if (lstat(path, &st) == 0) {
		if (!S_ISSOCK(st.st_mode)) {
			close(fd);
			return -EEXIST;
		}
		(void)unlink(path);
	}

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

	const char *sock_path = (cfg->socket_path && cfg->socket_path[0]) ? cfg->socket_path
	                                                                  : MACNV_DEFAULT_SOCK_PATH;
	if (strlen(sock_path) >= PATH_MAX)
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
	srv->start_ms = now_mono_ms();
	snprintf(srv->sock_path, sizeof(srv->sock_path), "%s", sock_path);
	for (uint32_t i = 0; i < MACNVD_MAX_CLIENTS; ++i)
		srv->peers[i].fd = -1;
	/* Lockfile: preacquired_lock_fd >= 0 takes ownership; NULL uses default; "" skips (tests). */
	if (cfg->preacquired_lock_fd >= 0) {
		srv->lock_fd = cfg->preacquired_lock_fd;
	} else if (cfg->lock_path == NULL || cfg->lock_path[0] != '\0') {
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
		if (pipe(srv->own_sig_pipe) != 0) {
			int err = -errno;
			macnvd_server_destroy(srv);
			return err;
		}
		for (int i = 0; i < 2; ++i) {
			(void)fcntl(srv->own_sig_pipe[i], F_SETFD, FD_CLOEXEC);
			int fl = fcntl(srv->own_sig_pipe[i], F_GETFL, 0);
			if (fl >= 0)
				(void)fcntl(srv->own_sig_pipe[i], F_SETFL, fl | O_NONBLOCK);
		}
		g_sig_write_fd = srv->own_sig_pipe[1];
		struct sigaction sa;
		memset(&sa, 0, sizeof(sa));
		sa.sa_handler = macnvd_sig_handler;
		sigemptyset(&sa.sa_mask);
		(void)sigaction(SIGINT, &sa, NULL);
		(void)sigaction(SIGTERM, &sa, NULL);
		signal(SIGPIPE, SIG_IGN);
	}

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
	return op >= MACNV_OP_VK_INFO && op <= MACNV_OP_VK_TIMESTAMP;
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

int macnvd_server_run(struct macnvd_server *srv)
{
	if (!srv || srv->listen_fd < 0)
		return -EINVAL;

	for (;;) {
		struct pollfd pfds[MACNVD_MAX_CLIENTS + 4u];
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

		/* Readable when a peer process holding retained slabs has exited. */
		int watch_idx = -1;
		int watch_fd = macnvd_cuda_peer_watch_fd(srv->dev);
		if (watch_fd >= 0) {
			watch_idx = (int)nfds;
			pfds[nfds].fd = watch_fd;
			pfds[nfds].events = POLLIN;
			pfds[nfds].revents = 0;
			nfds++;
		}

		uint32_t peer_base = (uint32_t)nfds;
		for (uint32_t i = 0; i < srv->npeers; ++i) {
			pfds[nfds].fd = srv->peers[i].fd;
			pfds[nfds].events = POLLIN;
			pfds[nfds].revents = 0;
			nfds++;
		}

		/* With Vulkan work pending the loop wakes up to poll the semaphores it waits on. */
		int prc = poll(pfds, nfds, srv->vk ? macnvd_vk_poll_timeout_ms(srv->vk) : -1);
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}

		if ((sig_idx >= 0 && (pfds[sig_idx].revents & (POLLIN | POLLHUP))) ||
		    (stop_idx >= 0 && (pfds[stop_idx].revents & (POLLIN | POLLHUP)))) {
			break;
		}

		if (watch_idx >= 0 && (pfds[watch_idx].revents & POLLIN))
			(void)macnvd_cuda_reap_exited_peers(srv->dev);

		/* Accept new clients */
		if (pfds[listen_idx].revents & POLLIN) {
			int cfd = accept(srv->listen_fd, NULL, NULL);
			if (cfd >= 0) {
				(void)fcntl(cfd, F_SETFD, FD_CLOEXEC);
				struct timeval tv = {.tv_sec = 30, .tv_usec = 0};
				(void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
				(void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
				struct macnv_client *client = NULL;
				int32_t pid = 0;
				/* A peer whose process cannot be identified could never have its
				 * slabs safely reclaimed: refuse it. */
				if (!peer_uid_allowed(cfd) || srv->npeers >= MACNVD_MAX_CLIENTS ||
				    (pid = peer_pid_of(cfd)) <= 0 ||
				    macnvd_cuda_client_create(srv->dev, pid, &client) != 0) {
					close(cfd);
				} else {
					srv->peers[srv->npeers].fd = cfd;
					srv->peers[srv->npeers].client = client;
					srv->npeers++;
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

			struct macnv_msg_hdr hdr;
			uint8_t *payload = NULL;
			int rrc =
				macnv_wire_recv(srv->peers[pidx].fd, &hdr, &payload, NULL, NULL, 0);
			if (rrc != 0) {
				drop_peer(srv, pidx);
				continue;
			}

			if (hdr.op == MACNV_OP_TELEMETRY && !(hdr.flags & MACNV_FLAG_NOREPLY)) {
				handle_telemetry(srv, srv->peers[pidx].fd, &hdr);
			} else if (srv->vk && is_vk_op(hdr.op)) {
				macnvd_vk_handle(srv->vk, srv->peers[pidx].fd,
				                 &srv->peers[pidx].client, &srv->peers[pidx].vk,
				                 &hdr, payload);
			} else {
				macnvd_cuda_handle(srv->dev, srv->peers[pidx].fd,
				                   &srv->peers[pidx].client, &hdr, payload);
			}
			free(payload);
		}

		/* Deferred Vulkan work that is due finishes - queued binds and execs, waits, channels
		 * draining - and a peer one of its replies could not reach is dropped. */
		if (srv->vk) {
			macnvd_vk_tick(srv->vk, macnvd_vk_now_ns());
			for (int i = (int)srv->npeers - 1; i >= 0; --i) {
				if (macnvd_vk_client_broken(srv->peers[i].vk))
					drop_peer(srv, (uint32_t)i);
			}
		}
	}

	return 0;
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
	if (srv->own_sig_pipe[0] >= 0) {
		g_sig_write_fd = -1;
		close(srv->own_sig_pipe[0]);
		close(srv->own_sig_pipe[1]);
	}
	macnvd_lock_release(srv->lock_fd);
	free(srv);
}
