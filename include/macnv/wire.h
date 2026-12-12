/*
 * macnv wire protocol (Wire v3)
 *
 * Framed little-endian binary RPC over AF_UNIX SOCK_STREAM between macnvd and macOS clients
 * (CUDA shim, macnv-stat, offline socketpair tests).
 *
 * Pure C11: depends only on <stdint.h>, <stddef.h> and <stdbool.h>.
 *
 * Framing invariant for SCM_RIGHTS alignment on SOCK_STREAM:
 *   - Every message begins with one header sendmsg()/recvmsg() of exactly
 *     sizeof(struct macnv_msg_hdr) bytes; any SCM_RIGHTS fds are attached exclusively to that
 *     header sendmsg().
 *   - Whenever (hdr.flags & MACNV_FLAG_HAS_SLAB_FDS) is set, the wire payload begins with the
 *     uniform Slab Bundle prefix:
 *       struct macnv_slab_bundle_hdr  bundle;
 *       struct macnv_slab_desc        descs[bundle.nslab_fds]; // 1:1 with SCM_RIGHTS fds
 *       uint8_t                       op_payload[...];         // op-specific bytes
 *   - Without the flag there are no fds and the payload is the op-specific bytes alone.
 *
 * Return convention for every function in this header: 0 on success, otherwise a negated Linux
 * asm-generic errno (-MACNV_LX_*). After any failure from macnv_wire_send() or
 * macnv_wire_recv() the byte stream may be desynchronised and the connection must be closed.
 */
#ifndef MACNV_WIRE_H
#define MACNV_WIRE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MACNV_WIRE_MAGIC 0x4D434E56u /* "MCNV" */
#define MACNV_WIRE_VERSION 3u
#define MACNV_DEFAULT_SOCK_PATH "/tmp/macnvd.sock"
#define MACNV_LOCK_PATH_ENV "MACNV_LOCK_PATH"
/* Last-resort lockfile location when neither MACNV_LOCK_PATH nor HOME is set; %u is the user id. */
#define MACNV_LOCK_FALLBACK_FMT "/tmp/macnvd-%u.lock"
#define MACNV_MAX_WIRE_SLABS 16u
/* Largest single MACNV_OP_SLAB_ALLOC request; larger ones fail with -MACNV_LX_ENOMEM. */
#define MACNV_SLAB_MAX_ALLOC_BYTES (256ull << 20)
#define MACNV_MAX_MMAP_EXTENTS 4096u
#define MACNV_MAX_PAYLOAD_BYTES (20u * 1024u * 1024u)

/* Header flags */
#define MACNV_FLAG_ASYNC (1u << 0)
#define MACNV_FLAG_NOREPLY (1u << 1)
#define MACNV_FLAG_HAS_SLAB_FDS (1u << 2)

/* Canonical Linux asm-generic wire errno magnitudes (wire status is 0 or -MACNV_LX_*) */
#define MACNV_LX_EPERM 1
#define MACNV_LX_ENOENT 2
#define MACNV_LX_ESRCH 3
#define MACNV_LX_EINTR 4
#define MACNV_LX_EIO 5
#define MACNV_LX_ENXIO 6
#define MACNV_LX_E2BIG 7
#define MACNV_LX_ENOEXEC 8
#define MACNV_LX_EBADF 9
#define MACNV_LX_ECHILD 10
#define MACNV_LX_EAGAIN 11
#define MACNV_LX_ENOMEM 12
#define MACNV_LX_EACCES 13
#define MACNV_LX_EFAULT 14
#define MACNV_LX_EBUSY 16
#define MACNV_LX_EEXIST 17
#define MACNV_LX_EXDEV 18
#define MACNV_LX_ENODEV 19
#define MACNV_LX_ENOTDIR 20
#define MACNV_LX_EISDIR 21
#define MACNV_LX_EINVAL 22
#define MACNV_LX_ENFILE 23
#define MACNV_LX_EMFILE 24
#define MACNV_LX_ENOTTY 25
#define MACNV_LX_EFBIG 27
#define MACNV_LX_ENOSPC 28
#define MACNV_LX_ESPIPE 29
#define MACNV_LX_EROFS 30
#define MACNV_LX_EMLINK 31
#define MACNV_LX_EPIPE 32
#define MACNV_LX_EDOM 33
#define MACNV_LX_ERANGE 34
#define MACNV_LX_EDEADLK 35
#define MACNV_LX_ENAMETOOLONG 36
#define MACNV_LX_ENOSYS 38
#define MACNV_LX_ELOOP 40
#define MACNV_LX_ETIME 62
#define MACNV_LX_EPROTO 71
#define MACNV_LX_EOVERFLOW 75
#define MACNV_LX_ENOTSOCK 88
#define MACNV_LX_EMSGSIZE 90
#define MACNV_LX_EOPNOTSUPP 95
#define MACNV_LX_ECONNABORTED 103
#define MACNV_LX_ECONNRESET 104
#define MACNV_LX_ENOBUFS 105
#define MACNV_LX_ESHUTDOWN 108
#define MACNV_LX_ETIMEDOUT 110
#define MACNV_LX_ECONNREFUSED 111
#define MACNV_LX_EALREADY 114
#define MACNV_LX_EINPROGRESS 115
#define MACNV_LX_EDQUOT 122
#define MACNV_LX_ECANCELED 125

#if defined(__cplusplus) && __cplusplus >= 201103L
#define MACNV_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__cplusplus)
#define MACNV_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define MACNV_STATIC_ASSERT(cond, msg)
#endif

enum macnv_op {
	MACNV_OP_PING = 0x000,
	/* 0x001..0x00F reserved for future DRM/NVK ops */

	/* Daemon telemetry & introspection */
	MACNV_OP_TELEMETRY = 0x010,
	MACNV_OP_POWER_GET = 0x011,
	MACNV_OP_POWER_SET = 0x012,

	/* Native Compute / CUDA (0x100..0x11A) */
	MACNV_OP_CUDA_INFO = 0x100,
	MACNV_OP_CUDA_MEM_INFO = 0x101,
	MACNV_OP_CUDA_MALLOC = 0x102,
	MACNV_OP_CUDA_FREE = 0x103,
	MACNV_OP_CUDA_MEMCPY_HTOD = 0x104,
	MACNV_OP_CUDA_MEMCPY_DTOH = 0x105,
	MACNV_OP_CUDA_MEMCPY_DTOD = 0x106,
	MACNV_OP_CUDA_MEMSET = 0x107,
	MACNV_OP_CUDA_MODULE_LOAD = 0x108,
	MACNV_OP_CUDA_MODULE_UNLOAD = 0x109,
	MACNV_OP_CUDA_GET_KERNEL = 0x10A,
	MACNV_OP_CUDA_GET_GLOBAL = 0x10B,
	MACNV_OP_CUDA_LAUNCH = 0x10C,
	MACNV_OP_CUDA_STREAM_CREATE = 0x10D,
	MACNV_OP_CUDA_STREAM_DESTROY = 0x10E,
	MACNV_OP_CUDA_STREAM_SYNC = 0x10F,
	MACNV_OP_CUDA_STREAM_WAIT_EVENT = 0x110,
	MACNV_OP_CUDA_EVENT_CREATE = 0x111,
	MACNV_OP_CUDA_EVENT_DESTROY = 0x112,
	MACNV_OP_CUDA_EVENT_RECORD = 0x113,
	MACNV_OP_CUDA_EVENT_SYNC = 0x114,
	MACNV_OP_CUDA_EVENT_QUERY = 0x115,
	MACNV_OP_CUDA_EVENT_ELAPSED = 0x116,
	MACNV_OP_CUDA_GRAPH_BEGIN = 0x117,
	MACNV_OP_CUDA_GRAPH_END = 0x118,
	MACNV_OP_CUDA_GRAPH_LAUNCH = 0x119,
	MACNV_OP_CUDA_GRAPH_DESTROY = 0x11A,

	/* Shared-memory slabs (replies carry SCM_RIGHTS fds) */
	MACNV_OP_SLAB_ALLOC = 0x200,
	MACNV_OP_SLAB_FREE = 0x201,
	MACNV_OP_SLAB_INFO = 0x202,
};

struct macnv_msg_hdr {
	uint32_t magic;
	uint16_t version;
	uint16_t op;
	uint32_t flags;
	uint32_t req_id;
	uint32_t payload_len;
	int32_t status; /* reply: 0 or negated Linux errno (-MACNV_LX_*) */
};

struct macnv_slab_bundle_hdr {
	uint32_t nslab_fds; /* 1..MACNV_MAX_WIRE_SLABS, equal to the SCM_RIGHTS fd count */
	uint32_t reserved;  /* 0 */
};

struct macnv_slab_desc {
	uint32_t slab_id;   /* 0..MACNV_MAX_WIRE_SLABS-1, unique within one bundle */
	uint32_t reserved;  /* 0 */
	uint64_t slab_size; /* bytes, non-zero */
};

MACNV_STATIC_ASSERT(sizeof(struct macnv_msg_hdr) == 24, "macnv_msg_hdr must be 24 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_slab_bundle_hdr) == 8,
                    "macnv_slab_bundle_hdr must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_slab_desc) == 16, "macnv_slab_desc must be 16 bytes");

/* ------------------------------------------------------------------------- */
/* Daemon telemetry payload (MACNV_OP_TELEMETRY)                             */
/* ------------------------------------------------------------------------- */

#define MACNV_SENSOR_TEMP_VALID (1u << 0)
#define MACNV_SENSOR_MEM_TEMP_VALID (1u << 1)
#define MACNV_SENSOR_POWER_VALID (1u << 2)
#define MACNV_SENSOR_MEM_POWER_VALID (1u << 3)
#define MACNV_SENSOR_POWER_LIMIT_VALID (1u << 4)
#define MACNV_SENSOR_CLOCKS_VALID (1u << 5)
#define MACNV_SENSOR_BUSY_VALID (1u << 6)
#define MACNV_SENSOR_PSTATE_VALID (1u << 7)
#define MACNV_SENSOR_THROTTLE_VALID (1u << 8)
#define MACNV_SENSOR_VRAM_VALID (1u << 9)

struct macnv_telemetry_resp {
	uint32_t version; /* telemetry payload revision */
	uint16_t pci_vendor_id;
	uint16_t pci_device_id;
	uint8_t pci_revision_id;
	uint8_t reserved0[3];
	uint32_t cc_major; /* CUDA compute capability */
	uint32_t cc_minor;
	uint32_t sm_count;
	char sm_arch[16];           /* e.g. "sm_89" */
	char chip_name[64];         /* e.g. "AD104" */
	char gpu_name[128];         /* marketing name */
	uint32_t sensor_valid_mask; /* MACNV_SENSOR_*_VALID */
	int32_t gpu_temp_mc;        /* millidegrees Celsius (42000 = 42.0 C) */
	int32_t mem_temp_mc;
	uint32_t gpu_power_mw;
	uint32_t mem_power_mw;
	uint32_t power_limit_mw;
	uint32_t graphics_mhz;
	uint32_t memory_mhz;
	uint32_t sm_mhz;
	uint32_t gpu_busy_pct; /* 0..100 */
	uint32_t mem_busy_pct; /* 0..100 */
	uint32_t pstate;       /* performance state, 0 = P0 */
	uint32_t throttle_mask;
	uint32_t active_clients; /* connected clients (excluding the querying one) */
	uint64_t vram_total_bytes;
	uint64_t vram_free_bytes;
	uint64_t slab_pool_bytes;
	uint64_t slab_used_bytes;
	uint64_t uptime_ms;
	uint64_t reserved_tail[2];
};

MACNV_STATIC_ASSERT(sizeof(struct macnv_telemetry_resp) == 344,
                    "macnv_telemetry_resp must be 344 bytes");

/* ------------------------------------------------------------------------- */
/* Daemon power management payloads (MACNV_OP_POWER_GET / SET)               */
/* ------------------------------------------------------------------------- */

/* Hardware capability bits (macnv_power_state_resp.caps_mask) */
#define MACNV_POWER_CAP_POWER_LIMIT (1u << 0)
#define MACNV_POWER_CAP_POWER_NOW (1u << 1)
#define MACNV_POWER_CAP_FAN_RPM (1u << 2)
#define MACNV_POWER_CAP_FAN_PWM (1u << 3)

/* Controllable field bits (set_mask / reset_mask / persisted_mask) */
#define MACNV_POWER_FIELD_POWER_LIMIT (1u << 0)
#define MACNV_POWER_FIELD_FAN_PWM (1u << 1)
#define MACNV_POWER_FIELD_ALL (MACNV_POWER_FIELD_POWER_LIMIT | MACNV_POWER_FIELD_FAN_PWM)

/* Active configuration source bits (macnv_power_state_resp.source_mask) */
#define MACNV_POWER_SRC_BOOT_DEFAULT (1u << 0)
#define MACNV_POWER_SRC_SAVED_CONFIG (1u << 1)
#define MACNV_POWER_SRC_CLI_OVERRIDE (1u << 2)
#define MACNV_POWER_SRC_LIVE_RPC (1u << 3)

/* POWER_SET request flags */
#define MACNV_POWER_SET_FLAG_PERSIST (1u << 0)
#define MACNV_POWER_SET_FLAG_ALLOW_OVER_DEFAULT (1u << 1)

struct macnv_power_state_resp {
	uint32_t caps_mask;
	uint32_t source_mask;
	uint32_t persisted_mask;
	int32_t persist_err; /* 0 or -MACNV_LX_* if save failed */
	uint32_t power_now_mw;
	uint32_t
		power_limit_current_mw; /* enforced limit (valid with MACNV_POWER_CAP_POWER_LIMIT) */
	/*
	 * Limit bounds. 0 means the bound is unknown: hardware that only reports its enforced
	 * limit read-only leaves all three at 0 while power_limit_current_mw holds that limit.
	 */
	uint32_t power_limit_default_mw;
	uint32_t power_limit_min_mw;
	uint32_t power_limit_max_mw;
	uint32_t fan_rpm;
	uint32_t fan_pwm_pct; /* 0..100 */
	uint32_t reserved0;
	char config_path[256]; /* NUL-terminated active power config path, or "" */
	uint64_t reserved_tail[4];
};

struct macnv_power_set_req {
	uint32_t set_mask;
	uint32_t reset_mask;
	uint32_t flags;
	uint32_t power_limit_mw;
	uint32_t fan_pwm_pct;
	uint32_t reserved[3];
};

MACNV_STATIC_ASSERT(sizeof(struct macnv_power_state_resp) == 336,
                    "macnv_power_state_resp must be 336 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_power_set_req) == 32,
                    "macnv_power_set_req must be 32 bytes");

/* ------------------------------------------------------------------------- */
/* Native Compute / CUDA payloads (0x100..0x11A)                             */
/* ------------------------------------------------------------------------- */

#define MACNV_CUDA_MAX_KERNEL_PARAMS 64u
#define MACNV_CUDA_MAX_CHUNK_BYTES (16u * 1024u * 1024u)

struct macnv_cuda_info_resp {
	uint16_t vendor_id;
	uint16_t device_id;
	uint8_t revision_id;
	uint8_t reserved0[3];
	uint32_t cc_major;
	uint32_t cc_minor;
	uint32_t sm_count;
	uint32_t warp_size;
	uint32_t max_threads_per_block;
	uint32_t max_shared_per_block;
	uint32_t max_shared_per_sm;
	uint32_t reserved1;
	uint64_t total_mem;
	uint64_t reserved_tail[2];
	char name[256];
};

struct macnv_cuda_mem_info_resp {
	uint64_t free_bytes;
	uint64_t total_bytes;
};

struct macnv_cuda_malloc_req {
	uint64_t nbytes;
};

struct macnv_cuda_malloc_resp {
	uint64_t devptr;
};

struct macnv_cuda_free_req {
	uint64_t devptr;
};

/* Generic single-handle request/response (stream/event/module/graph ids) */
struct macnv_cuda_handle_req {
	uint64_t handle;
};

struct macnv_cuda_handle_resp {
	uint64_t handle;
};

/* STREAM_CREATE / EVENT_CREATE */
struct macnv_cuda_create_req {
	uint32_t flags;
	uint32_t reserved;
};

/* Followed by `nbytes` bytes of host data (<= MACNV_CUDA_MAX_CHUNK_BYTES). */
struct macnv_cuda_memcpy_htod_req {
	uint64_t stream_id;
	uint64_t dst_devptr;
	uint64_t nbytes;
};

/* Reply payload is `nbytes` raw bytes (<= MACNV_CUDA_MAX_CHUNK_BYTES). */
struct macnv_cuda_memcpy_dtoh_req {
	uint64_t stream_id;
	uint64_t src_devptr;
	uint64_t nbytes;
};

struct macnv_cuda_memcpy_dtod_req {
	uint64_t stream_id;
	uint64_t dst_devptr;
	uint64_t src_devptr;
	uint64_t nbytes;
};

struct macnv_cuda_memset_req {
	uint64_t stream_id;
	uint64_t dst_devptr;
	uint64_t nbytes;
	uint32_t value;
	uint32_t reserved;
};

/* Followed by `nbytes` bytes of raw cubin ELF (<= MACNV_CUDA_MAX_CHUNK_BYTES). */
struct macnv_cuda_module_load_req {
	uint64_t nbytes;
};

/* Followed by `name_len` UTF-8 bytes (no trailing NUL required). */
struct macnv_cuda_get_kernel_req {
	uint64_t module_id;
	uint32_t name_len;
	uint32_t reserved;
};

struct macnv_cuda_param_desc {
	uint16_t offset; /* byte offset inside the packed parameter block */
	uint16_t size;   /* byte size of this parameter */
};

struct macnv_cuda_get_kernel_resp {
	uint64_t kernel_id;
	uint32_t num_params; /* <= MACNV_CUDA_MAX_KERNEL_PARAMS */
	uint32_t param_base; /* constant-bank offset of the first parameter */
	uint32_t static_smem;
	uint32_t regs;
	uint32_t max_threads;
	uint32_t reserved;
	struct macnv_cuda_param_desc params[MACNV_CUDA_MAX_KERNEL_PARAMS];
};

/* Followed by `name_len` UTF-8 bytes (no trailing NUL required). */
struct macnv_cuda_get_global_req {
	uint64_t module_id;
	uint32_t name_len;
	uint32_t reserved;
};

struct macnv_cuda_get_global_resp {
	uint64_t devptr;
	uint64_t nbytes;
};

/* Followed by `params_len` bytes of packed kernel arguments. */
struct macnv_cuda_launch_req {
	uint64_t stream_id;
	uint64_t kernel_id;
	uint32_t gx;
	uint32_t gy;
	uint32_t gz;
	uint32_t bx;
	uint32_t by;
	uint32_t bz;
	uint32_t dyn_smem;
	uint32_t params_len;
};

struct macnv_cuda_stream_wait_event_req {
	uint64_t stream_id;
	uint64_t event_id;
};

struct macnv_cuda_event_record_req {
	uint64_t event_id;
	uint64_t stream_id;
};

struct macnv_cuda_event_query_resp {
	uint32_t ready; /* 1 = recorded work complete, 0 = pending */
	uint32_t reserved;
};

struct macnv_cuda_event_elapsed_req {
	uint64_t start_event_id;
	uint64_t end_event_id;
};

struct macnv_cuda_event_elapsed_resp {
	uint64_t elapsed_ns;
};

struct macnv_cuda_graph_begin_req {
	uint64_t stream_id;
	uint32_t mode;
	uint32_t reserved;
};

struct macnv_cuda_graph_launch_req {
	uint64_t graph_id;
	uint64_t stream_id;
};

MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_info_resp) == 320,
                    "macnv_cuda_info_resp must be 320 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_mem_info_resp) == 16,
                    "macnv_cuda_mem_info_resp must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_malloc_req) == 8,
                    "macnv_cuda_malloc_req must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_malloc_resp) == 8,
                    "macnv_cuda_malloc_resp must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_free_req) == 8, "macnv_cuda_free_req must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_handle_req) == 8,
                    "macnv_cuda_handle_req must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_handle_resp) == 8,
                    "macnv_cuda_handle_resp must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_create_req) == 8,
                    "macnv_cuda_create_req must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_memcpy_htod_req) == 24,
                    "macnv_cuda_memcpy_htod_req must be 24 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_memcpy_dtoh_req) == 24,
                    "macnv_cuda_memcpy_dtoh_req must be 24 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_memcpy_dtod_req) == 32,
                    "macnv_cuda_memcpy_dtod_req must be 32 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_memset_req) == 32,
                    "macnv_cuda_memset_req must be 32 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_module_load_req) == 8,
                    "macnv_cuda_module_load_req must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_get_kernel_req) == 16,
                    "macnv_cuda_get_kernel_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_param_desc) == 4,
                    "macnv_cuda_param_desc must be 4 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_get_kernel_resp) == 288,
                    "macnv_cuda_get_kernel_resp must be 288 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_get_global_req) == 16,
                    "macnv_cuda_get_global_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_get_global_resp) == 16,
                    "macnv_cuda_get_global_resp must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_launch_req) == 48,
                    "macnv_cuda_launch_req must be 48 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_stream_wait_event_req) == 16,
                    "macnv_cuda_stream_wait_event_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_event_record_req) == 16,
                    "macnv_cuda_event_record_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_event_query_resp) == 8,
                    "macnv_cuda_event_query_resp must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_event_elapsed_req) == 16,
                    "macnv_cuda_event_elapsed_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_event_elapsed_resp) == 8,
                    "macnv_cuda_event_elapsed_resp must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_graph_begin_req) == 16,
                    "macnv_cuda_graph_begin_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_cuda_graph_launch_req) == 16,
                    "macnv_cuda_graph_launch_req must be 16 bytes");

/* ------------------------------------------------------------------------- */
/* Shared-memory slab payloads (0x200..0x202)                                */
/* ------------------------------------------------------------------------- */

struct macnv_slab_alloc_req {
	uint64_t nbytes;
	uint32_t flags;
	uint32_t reserved;
};

/*
 * SLAB_ALLOC reply: when the client has not yet received the backing slab fd, HAS_SLAB_FDS is set
 * and the payload starts with a 1-entry Slab Bundle (slab_id, slab_total_size) + one SCM_RIGHTS fd,
 * followed by this struct. Subsequent sub-allocations from an already-sent slab_id omit HAS_SLAB_FDS
 * and carry this struct directly.
 */
struct macnv_slab_alloc_resp {
	uint64_t handle;  /* per-client opaque slab allocation handle */
	uint32_t slab_id; /* backing slab id 0..MACNV_MAX_WIRE_SLABS-1 */
	uint32_t reserved;
	uint64_t slab_offset; /* 16 KiB-aligned byte offset within slab_id */
	uint64_t alloc_size;  /* 16 KiB-aligned byte length of this allocation */
	uint64_t devptr;      /* GPU virtual address of this allocation */
};

struct macnv_slab_free_req {
	uint64_t handle;
};

struct macnv_slab_info_resp {
	uint64_t pool_bytes;
	uint64_t used_bytes;
	uint32_t nslabs;
	uint32_t reserved;
	uint64_t reserved_tail[2];
};

MACNV_STATIC_ASSERT(sizeof(struct macnv_slab_alloc_req) == 16,
                    "macnv_slab_alloc_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_slab_alloc_resp) == 40,
                    "macnv_slab_alloc_resp must be 40 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_slab_free_req) == 8, "macnv_slab_free_req must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_slab_info_resp) == 40,
                    "macnv_slab_info_resp must be 40 bytes");

/* ------------------------------------------------------------------------- */
/* Framing, bundle and client API                                            */
/* ------------------------------------------------------------------------- */

/*
 * Send one framed message. `hdr` must carry MACNV_WIRE_MAGIC / MACNV_WIRE_VERSION, a payload_len
 * <= MACNV_MAX_PAYLOAD_BYTES and `payload` of that length. `nfds` (0..MACNV_MAX_WIRE_SLABS) must
 * be non-zero exactly when MACNV_FLAG_HAS_SLAB_FDS is set; the fds are attached to the header
 * sendmsg() alone. Never raises SIGPIPE. Caller keeps ownership of `fds`.
 */
int macnv_wire_send(int fd, const struct macnv_msg_hdr *hdr, const void *payload, const int *fds,
                    uint32_t nfds);

/*
 * Receive one framed message. Validates magic, version, payload_len and that the number of
 * received fds matches MACNV_FLAG_HAS_SLAB_FDS. On success *payload_out is a malloc()ed buffer
 * of hdr_out->payload_len bytes (NULL when zero) owned by the caller, and the *nfds_out
 * (optional) fds written to fds_out (capacity max_fds, FD_CLOEXEC set) are owned by the caller.
 * On any failure every received fd is closed, nothing is allocated and *nfds_out is 0.
 */
int macnv_wire_recv(int fd, struct macnv_msg_hdr *hdr_out, uint8_t **payload_out, int *fds_out,
                    uint32_t *nfds_out, uint32_t max_fds);

/*
 * Build a wire payload of Slab Bundle prefix + op_payload for 1..MACNV_MAX_WIRE_SLABS slabs
 * (unique ids, non-zero sizes). *out_buf is malloc()ed and owned by the caller. The descriptor
 * `reserved` fields are written as zero.
 */
int macnv_wire_pack_slab_bundle(const struct macnv_slab_desc *descs, uint32_t nslabs,
                                const void *op_payload, uint32_t op_len, uint8_t **out_buf,
                                uint32_t *out_len);

/*
 * Validate and strip the Slab Bundle prefix from a received payload. `nfds` is the number of
 * fds that arrived with the header and must equal the bundle's nslab_fds (and be <= max_slabs).
 * descs_out receives nfds descriptors; *op_payload_out points into `buf` after the prefix.
 */
int macnv_wire_unpack_slab_bundle(const uint8_t *buf, uint32_t len, uint32_t nfds,
                                  struct macnv_slab_desc *descs_out, uint32_t max_slabs,
                                  const uint8_t **op_payload_out, uint32_t *op_len_out);

/* Connect to the daemon socket (NULL or "" selects MACNV_DEFAULT_SOCK_PATH). FD_CLOEXEC set. */
int macnv_wire_connect(const char *sock_path, int *fd_out);

/*
 * Synchronous request/reply. `flags` must not contain NOREPLY or HAS_SLAB_FDS. On return 0 the
 * daemon's status is in *status_out (0 or -MACNV_LX_*) and the reply payload, if requested via
 * resp_out/resp_len_out, is a malloc()ed buffer (NULL when empty). Replies whose op or req_id
 * differ from the request, or that carry fds, are protocol errors (slab-returning ops must use
 * macnv_wire_send()/macnv_wire_recv() directly).
 */
int macnv_wire_call(int fd, uint16_t op, uint32_t flags, uint32_t req_id, const void *req,
                    uint32_t req_len, uint8_t **resp_out, uint32_t *resp_len_out,
                    int32_t *status_out);

/* Fire-and-forget request (MACNV_FLAG_NOREPLY set; the daemon sends no reply). */
int macnv_wire_send_noreply(int fd, uint16_t op, uint32_t req_id, const void *req,
                            uint32_t req_len);

/*
 * One-shot telemetry query: connect, MACNV_OP_TELEMETRY, disconnect. A non-zero daemon status
 * is returned as the (negative) result.
 */
int macnv_wire_query_telemetry(const char *sock_path, struct macnv_telemetry_resp *out);

/*
 * Allocate a pinned DART slab slice over an existing connection.
 * On return 0 and *status_out == 0: *resp_out is populated. If the daemon attached a new backing
 * slab fd via SCM_RIGHTS, *slab_fd_out receives the FD_CLOEXEC fd (owned by caller) and
 * *slab_total_size_out receives the full backing slab size; otherwise *slab_fd_out is -1 and
 * *slab_total_size_out is 0.
 */
int macnv_wire_slab_alloc(int fd, uint32_t req_id, uint64_t nbytes, uint32_t flags,
                          struct macnv_slab_alloc_resp *resp_out, int *slab_fd_out,
                          uint64_t *slab_total_size_out, int32_t *status_out);

int macnv_wire_slab_free(int fd, uint32_t req_id, uint64_t handle, int32_t *status_out);

int macnv_wire_slab_info(int fd, uint32_t req_id, struct macnv_slab_info_resp *resp_out,
                         int32_t *status_out);

/* One-shot power queries/updates: connect, POWER_GET / POWER_SET, disconnect. */
int macnv_wire_power_get(const char *sock_path, struct macnv_power_state_resp *out,
                         int32_t *status_out);

int macnv_wire_power_set(const char *sock_path, const struct macnv_power_set_req *req,
                         struct macnv_power_state_resp *out, int32_t *status_out);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_WIRE_H */
