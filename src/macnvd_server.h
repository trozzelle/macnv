/*
 * macnv: macnvd_server.h
 *
 * Persistent multi-client Unix socket server for macnvd:
 *   - Exclusive O_CLOEXEC | O_NOFOLLOW flock lockfile
 *   - 0600 AF_UNIX listen socket + getpeereid() same-UID check; the peer PID
 *     (LOCAL_PEERPID / SO_PEERCRED) keeps its delivered slabs retained until it exits
 *   - Up to 128 concurrent clients multiplexed with poll(); Vulkan waits and queued binds
 *     are advanced between requests, never blocking the loop
 *   - Self-pipe wakeup for clean SIGINT/SIGTERM/SIGHUP GSP unload and SIGUSR1 diagnostics
 */
#ifndef MACNVD_SERVER_H
#define MACNVD_SERVER_H

#include "macnvd_cuda.h"
#include "macnvd_vk.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#define MACNVD_MAX_CLIENTS 128u
struct macnvd_server_config {
	const char *socket_path;
	const char *lock_path;   /* NULL -> default lockfile; "" -> skip lockfile (tests) */
	int preacquired_lock_fd; /* >= 0 is caller-owned through teardown; -1 acquires lock_path */
	bool install_signal_handlers;
	int stop_pipe_rd_fd; /* optional caller-owned wakeup pipe (-1 if unused) */
	/* Serves the Vulkan opcodes 0x001..0x00F when set (else they fail with -ENOTTY). Built over
	 * the same CUDA device; the caller destroys it after the server. */
	struct macnvd_vk_device *vk;
};

struct macnvd_server;

/* Arm SIGINT/SIGTERM/SIGHUP (stop) and SIGUSR1 (diagnostics) before device initialization.
 * The caller owns both ends of the stop pipe. */
int macnvd_open_stop_pipe(int fds[2]);
void macnvd_close_stop_pipe(int fds[2]);

/* Acquire an exclusive, symlink-safe regular lockfile owned by geteuid(). */
int macnvd_lock_acquire(const char *path, int *fd_out);
void macnvd_lock_release(int fd);
int macnvd_default_lock_path(char *out, size_t out_sz);

/* Create/bind/listen server on socket_path (0600) backed by an initialized dev. */
int macnvd_server_create(struct macnvd_cuda_device *dev, const struct macnvd_server_config *cfg,
                         struct macnvd_server **out);

/* Run poll() loop until a stop signal arrives or stop_pipe becomes readable. */
int macnvd_server_run(struct macnvd_server *srv);

/* Drain clients, unlink socket and release only a lock acquired by the server. */
void macnvd_server_destroy(struct macnvd_server *srv);

#ifdef __cplusplus
}
#endif

#endif /* MACNVD_SERVER_H */
