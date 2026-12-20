/*
 * macnv: macnvd_cuda.h
 *
 * NVIDIA / libtinynv compute backend for the macnv Wire v3 CUDA opcodes (0x100..0x11A), daemon
 * telemetry, and read-only power queries.
 *
 * The backend is decoupled from libtinynv through struct macnvd_ops so the whole protocol
 * handler (per-client handle isolation, NOREPLY error latching, leak-free disconnect teardown)
 * can be exercised offline against a mock driver. The production adapter lives in
 * macnvd_tinynv.h.
 *
 * Pinned slab lifetime: a client that received a slab's shared-memory fd may keep the slab mapped
 * after its connection closes, for as long as its process lives. Such slabs are therefore retained
 * (unclaimable by any other client) until the peer process exits; the exit is observed through a
 * kqueue EVFILT_PROC/NOTE_EXIT watch (kill(pid, 0) polling where kqueue is unavailable or cannot
 * watch that process), and the slabs are then zeroed and returned to the pool. A slab whose fd
 * went out on a reply that then failed to send counts as delivered: part of that reply, fd
 * included, may have reached the process. libcuda maps slabs VM_INHERIT_NONE on macOS, so a
 * fork()ed child of a client never inherits them. Accepted residual limit: a same-user process
 * that forwards a received slab fd to a third process out of band (for example over its own
 * SCM_RIGHTS socket) lets that third process keep the slab mapped after the peer exits; the
 * daemon only tracks the process it delivered the fd to.
 */
#ifndef MACNVD_CUDA_H
#define MACNVD_CUDA_H

#include "macnv/wire.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct macnvd_cuda_device;
struct macnvd_power;
struct macnv_client;

/* Live GPU sensors. Mirrors tinynv_sensors_t: a field whose *_ok flag is false was not reported. */
struct macnv_driver_sensors {
	bool gpu_temp_ok;
	bool mem_temp_ok;
	bool power_ok;
	bool limit_ok;
	bool clock_ok;
	bool util_ok;
	bool pstate_ok;
	bool throttle_ok;
	double gpu_temp_c;
	double mem_temp_c;
	uint32_t gpu_power_mw;
	uint32_t mem_power_mw;
	uint32_t power_limit_mw;
	uint32_t graphics_mhz;
	uint32_t memory_mhz;
	uint32_t video_mhz;
	uint32_t sm_mhz;
	uint32_t gpu_busy_pct;
	uint32_t mem_busy_pct;
	uint32_t pstate;
	uint32_t throttle;
};

struct macnvd_cuda_config {
	const char *tinygpu_sock; /* TinyGPU.app socket path; NULL/"" selects the default */
	const char *device_spec;  /* NULL/"auto", "index:N" or "pci:10de:XXXX" */
	const char *firmware_dir; /* explicit firmware root, or NULL for the standard search */
	const char *exe_path;     /* daemon executable path for firmware discovery, or NULL */
	/* Client-exportable pinned slab pool (MACNV_OP_SLAB_*); libtinynv DMA uses its own pool. */
	size_t slab_initial_slabs; /* 0 => default (2) */
	size_t slab_max_slabs;     /* 0 => default (8) */
	size_t slab_size_bytes;    /* 0 => default (64 MiB) */
	/*
	 * Slabs one client process may hold at once (bound to any of its connections or retained
	 * for it): 0 => max(1, slab_max_slabs / 2), clamped to [1, max].
	 */
	size_t slab_max_per_client;
	/*
	 * Optional peer-process liveness hook (tests): returns whether process pid is still running.
	 * NULL watches peers with kqueue EVFILT_PROC (kill(pid, 0) where kqueue is unavailable).
	 */
	bool (*peer_alive)(void *ctx, int32_t pid);
	void *peer_alive_ctx;
};

struct macnv_driver_slab_alloc {
	void *drv_handle;
	uint32_t slab_id;
	int shm_fd;
	uint64_t slab_total_size;
	uint64_t slab_offset;
	uint64_t alloc_size;
	uint64_t devptr;
};

/*
 * Driver operations. Every callback returns 0 or a negated Linux errno (-MACNV_LX_*). Driver
 * handles (void *) never leave the daemon: clients only ever see per-client opaque ids.
 *
 * Required: init, get_props, mem_info, malloc_dev, free_dev, memcpy_*, memset_dev, module_load,
 * module_unload, get_kernel, launch, stream_create/destroy/sync, event_create/destroy/record/sync.
 * Optional (NULL answers -MACNV_LX_EOPNOTSUPP where the client asked for it): get_global,
 * stream_wait_event, event_query, event_elapsed, graph_*, slab_*; shutdown, kernel_release,
 * sensors, slab_release_owner, slab_retain_owner, slab_release_retained and dump_diagnostics may
 * be NULL as well (slab_retain_owner and slab_release_retained only together).
 *
 * Every callback runs under the device lock except slab_release_owner, slab_retain_owner and
 * slab_release_retained, which run without it (they may zero whole slabs) and must therefore be
 * safe to call concurrently with the others.
 */
struct macnvd_ops {
	void *ctx;
	/*
	 * Bring the device up. Fills vendor/device/revision ids of *info_out (everything else is
	 * overwritten by get_props) and the NUL-terminated silicon name in chip_name_out.
	 */
	int (*init)(void *ctx, const struct macnvd_cuda_config *cfg,
	            struct macnv_cuda_info_resp *info_out, char *chip_name_out, size_t chip_sz);
	void (*shutdown)(void *ctx);
	int (*get_props)(void *ctx, struct macnv_cuda_info_resp *out);
	int (*mem_info)(void *ctx, uint64_t *free_bytes, uint64_t *total_bytes);
	int (*malloc_dev)(void *ctx, size_t nbytes, uint64_t *devptr_out);
	int (*free_dev)(void *ctx, uint64_t devptr);
	int (*memcpy_htod)(void *ctx, void *stream, uint64_t dst, const void *src, size_t nbytes);
	int (*memcpy_dtoh)(void *ctx, void *stream, void *dst, uint64_t src, size_t nbytes);
	int (*memcpy_dtod)(void *ctx, void *stream, uint64_t dst, uint64_t src, size_t nbytes);
	int (*memset_dev)(void *ctx, void *stream, uint64_t dst, uint32_t value, size_t nbytes);
	int (*module_load)(void *ctx, const void *image, size_t len, void **mod_out);
	int (*module_unload)(void *ctx, void *mod);
	int (*get_kernel)(void *ctx, void *mod, const char *name, void **kernel_out,
	                  struct macnv_cuda_get_kernel_resp *info_out);
	int (*get_global)(void *ctx, void *mod, const char *name, uint64_t *devptr_out,
	                  uint64_t *nbytes_out);
	void (*kernel_release)(void *ctx, void *kernel);
	int (*launch)(void *ctx, void *stream, void *kernel, uint32_t gx, uint32_t gy, uint32_t gz,
	              uint32_t bx, uint32_t by, uint32_t bz, uint32_t dyn_smem, const void *params,
	              size_t params_len);
	int (*stream_create)(void *ctx, uint32_t flags, void **stream_out);
	int (*stream_destroy)(void *ctx, void *stream);
	int (*stream_sync)(void *ctx, void *stream);
	int (*stream_wait_event)(void *ctx, void *stream, void *event);
	int (*event_create)(void *ctx, uint32_t flags, void **event_out);
	int (*event_destroy)(void *ctx, void *event);
	int (*event_record)(void *ctx, void *event, void *stream);
	int (*event_sync)(void *ctx, void *event);
	int (*event_query)(void *ctx, void *event, int *complete_out);
	int (*event_elapsed)(void *ctx, void *start, void *end, uint64_t *elapsed_ns_out);
	int (*graph_begin)(void *ctx, void *stream, uint32_t mode);
	int (*graph_end)(void *ctx, void *stream, void **graph_out);
	int (*graph_launch)(void *ctx, void *stream, void *graph);
	int (*graph_destroy)(void *ctx, void *stream, void *graph);
	int (*sensors)(void *ctx, struct macnv_driver_sensors *out);
	/*
	 * Allocate pinned host memory for one client. owner_id is the client's device-unique id:
	 * the backing slab (and the shm_fd exported for it) must never hold memory of any other
	 * owner. peer_pid is the client's process (0 when unknown): the per-client slab quota covers
	 * every slab of that process, whether bound to one of its connections or retained for it.
	 * On success out->drv_handle is owned by the daemon until passed to slab_free.
	 */
	int (*slab_alloc)(void *ctx, uint64_t owner_id, int32_t peer_pid, size_t nbytes,
	                  uint32_t flags, struct macnv_driver_slab_alloc *out);
	/*
	 * Release one allocation. Always consumes drv_handle, even when it returns an error (for
	 * example a GPU unmap failure, after which the backing memory must be quarantined rather
	 * than reused): the caller must forget the handle and never pass it again.
	 */
	int (*slab_free)(void *ctx, void *drv_handle);
	/*
	 * Called once a client is gone and all of its allocations were passed to slab_free, when
	 * nothing outside the daemon can still map its slabs: its now-empty slabs may be zeroed and
	 * handed to other owners.
	 */
	void (*slab_release_owner)(void *ctx, uint64_t owner_id);
	/*
	 * Called instead of slab_release_owner when the gone client's process pid received slab fds
	 * and may still map them: its now-empty slabs must stay unclaimable by every owner until
	 * slab_release_retained(pid).
	 */
	void (*slab_retain_owner)(void *ctx, uint64_t owner_id, int32_t pid);
	/* Process pid has exited: zero the slabs retained for it and hand them to other owners. */
	void (*slab_release_retained)(void *ctx, int32_t pid);
	int (*slab_info)(void *ctx, uint64_t *pool_bytes, uint64_t *used_bytes, uint32_t *nslabs);
	int32_t (*power_get)(void *ctx, struct macnv_power_state_resp *out);
	int32_t (*power_set)(void *ctx, const struct macnv_power_set_req *req,
	                     struct macnv_power_state_resp *out);
	void (*dump_diagnostics)(void *ctx);
};

/*
 * Bring the device up through ops->init/get_props and create the backend. `ops` must outlive the
 * returned device. Returns 0 or a negated Linux errno.
 */
int macnvd_cuda_create(const struct macnvd_ops *ops, const struct macnvd_cuda_config *cfg,
                       struct macnvd_cuda_device **out);

/* Shut the driver down. Every client must already have been destroyed. */
void macnvd_cuda_destroy(struct macnvd_cuda_device *dev);

int macnvd_cuda_get_info(struct macnvd_cuda_device *dev, struct macnv_cuda_info_resp *out);

/*
 * Create the backend state of a new connection whose peer is process peer_pid (> 0), or 0 when
 * the peer process is unknown (its slabs are then released, not retained, on disconnect).
 * Returns 0 or a negated Linux errno.
 */
int macnvd_cuda_client_create(struct macnvd_cuda_device *dev, int32_t peer_pid,
                              struct macnv_client **out);

/*
 * Serve one request: PING, TELEMETRY, POWER_GET/SET, every MACNV_OP_CUDA_* and MACNV_OP_SLAB_*.
 * The reply (unless MACNV_FLAG_NOREPLY) is written to peer_fd with macnv_wire_send(). *client_slot
 * is the connection's backend state; when NULL it is created (peer process unknown) on the first
 * CUDA or slab op. Release it with macnvd_cuda_client_destroy() when the peer disconnects.
 */
void macnvd_cuda_handle(struct macnvd_cuda_device *dev, int peer_fd,
                        struct macnv_client **client_slot, const struct macnv_msg_hdr *hdr,
                        const uint8_t *payload);

/*
 * Like macnvd_cuda_handle(), with an optional incoming SCM_RIGHTS fd (in_fd >= 0 for
 * MACNV_OP_CUDA_MODULE_LOAD with MACNV_FLAG_HAS_FDS). Always takes ownership of in_fd and
 * closes it before returning.
 */
void macnvd_cuda_handle_fd(struct macnvd_cuda_device *dev, int peer_fd,
                           struct macnv_client **client_slot, const struct macnv_msg_hdr *hdr,
                           const uint8_t *payload, int in_fd);

/*
 * Drain and release every resource a client still owns (crash-safe disconnect cleanup). If the
 * client was ever sent a slab fd (even on a reply that then failed to send) and its peer process
 * is known and not confirmed gone, its slabs are retained until that process exits; otherwise
 * they are zeroed and released immediately.
 */
void macnvd_cuda_client_destroy(struct macnv_client *client);

/*
 * Shared client identity for the other backends of the same connection (macnvd_vk): the
 * device-unique owner id its pinned memory is allocated under, its peer process (0 when
 * unknown), and which slab fds the connection has been sent. A slab fd is sent at most once per
 * connection, whichever backend's reply carries it; note_slab_fd_offered() before a send that
 * carries one (the slab is then retained after disconnect, as for SLAB_ALLOC) and
 * note_slab_fd_sent() once that send succeeded.
 */
uint64_t macnvd_cuda_client_id(const struct macnv_client *c);
int32_t macnvd_cuda_client_peer_pid(const struct macnv_client *c);
bool macnvd_cuda_client_slab_fd_known(struct macnv_client *c, uint32_t slab_id);
void macnvd_cuda_client_note_slab_fd_offered(struct macnv_client *c, uint32_t slab_id);
void macnvd_cuda_client_note_slab_fd_sent(struct macnv_client *c, uint32_t slab_id);

/*
 * Release the slabs retained for peer processes that have exited. Also run before SLAB_ALLOC and
 * SLAB_INFO and on client create/destroy. Returns the number of exited processes reaped.
 */
size_t macnvd_cuda_reap_exited_peers(struct macnvd_cuda_device *dev);

/*
 * Descriptor that becomes readable when a watched peer process exits (then call
 * macnvd_cuda_reap_exited_peers()), or -1 when exits are only found by polling.
 */
int macnvd_cuda_peer_watch_fd(struct macnvd_cuda_device *dev);

void macnvd_cuda_fill_telemetry(struct macnvd_cuda_device *dev, uint32_t active_clients,
                                uint64_t uptime_ms, struct macnv_telemetry_resp *out);

int32_t macnvd_cuda_power_get(struct macnvd_cuda_device *dev, struct macnv_power_state_resp *out);

int32_t macnvd_cuda_power_set(struct macnvd_cuda_device *dev, const struct macnv_power_set_req *req,
                              struct macnv_power_state_resp *out);

/* Attach an optional power manager (caller owns its lifetime, must outlive dev). */
void macnvd_cuda_set_power(struct macnvd_cuda_device *dev, struct macnvd_power *power);

/* Log driver/slab-pool diagnostics to stderr if the backend supports it. */
void macnvd_cuda_dump_diagnostics(struct macnvd_cuda_device *dev);

#ifdef __cplusplus
}
#endif

#endif /* MACNVD_CUDA_H */
