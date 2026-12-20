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
 *   - Whenever (hdr.flags & MACNV_FLAG_HAS_FDS) is set (mutually exclusive with
 *     MACNV_FLAG_HAS_SLAB_FDS), raw op-specific SCM_RIGHTS fds travel on the header without a
 *     Slab Bundle prefix.
 *   - Without either flag there are no fds and the payload is the op-specific bytes alone.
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
/* Older Wire v3 clients remain compatible when the daemon configures at most 16 slabs. */
#define MACNV_MAX_WIRE_SLABS 24u
/* Largest single MACNV_OP_SLAB_ALLOC request; larger ones fail with -MACNV_LX_ENOMEM. */
#define MACNV_SLAB_MAX_ALLOC_BYTES (256ull << 20)
#define MACNV_MAX_MMAP_EXTENTS 4096u
#define MACNV_MAX_PAYLOAD_BYTES (20u * 1024u * 1024u)

/* Header flags */
#define MACNV_FLAG_ASYNC (1u << 0)
#define MACNV_FLAG_NOREPLY (1u << 1)
#define MACNV_FLAG_HAS_SLAB_FDS (1u << 2)
#define MACNV_FLAG_HAS_FDS (1u << 3) /* raw op-specific SCM_RIGHTS fds (no Slab Bundle prefix) */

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

	/* Vulkan (0x001..0x00F): see the Vulkan payloads below */
	MACNV_OP_VK_INFO = 0x001,
	MACNV_OP_VK_DEV_CREATE = 0x002,
	MACNV_OP_VK_DEV_DESTROY = 0x003,
	MACNV_OP_VK_BO_ALLOC = 0x004,
	MACNV_OP_VK_BO_FREE = 0x005,
	MACNV_OP_VK_VM_BIND = 0x006,
	MACNV_OP_VK_CHAN_CREATE = 0x007,
	MACNV_OP_VK_CHAN_DESTROY = 0x008,
	MACNV_OP_VK_EXEC = 0x009,
	MACNV_OP_VK_SYNC_CREATE = 0x00A,
	MACNV_OP_VK_SYNC_DESTROY = 0x00B,
	MACNV_OP_VK_SYNC_WAIT = 0x00C,
	MACNV_OP_VK_SYNC_SIGNAL = 0x00D,
	MACNV_OP_VK_SYNC_QUERY = 0x00E,
	MACNV_OP_VK_TIMESTAMP = 0x00F,

	/* Daemon telemetry & introspection */
	MACNV_OP_TELEMETRY = 0x010,
	MACNV_OP_POWER_GET = 0x011,
	MACNV_OP_POWER_SET = 0x012,

	/* Vulkan external memory (0x013..0x014): OPAQUE_FD export/import of VRAM BOs */
	MACNV_OP_VK_BO_EXPORT = 0x013,
	MACNV_OP_VK_BO_IMPORT = 0x014,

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
	char daemon_version[16]; /* macnvd version (e.g. "0.3.3"); empty on <= 0.3.2 daemons */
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
#define MACNV_CUDA_MAX_MODULE_BYTES MACNV_SLAB_MAX_ALLOC_BYTES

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
	char daemon_version[16]; /* macnvd version (e.g. "0.3.3"); empty on <= 0.3.2 daemons */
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

/*
 * Inline mode (no MACNV_FLAG_HAS_FDS): followed by `nbytes` bytes of raw cubin ELF
 * (1..MACNV_CUDA_MAX_CHUNK_BYTES).
 * FD-backed mode (MACNV_FLAG_HAS_FDS with 1 regular-file SCM_RIGHTS fd): payload is this
 * struct alone (no trailing bytes) and the daemon reads `nbytes` (1..MACNV_CUDA_MAX_MODULE_BYTES)
 * from offset 0 of the attached fd.
 */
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
/* Vulkan payloads (0x001..0x00F)                                            */
/* ------------------------------------------------------------------------- */

/*
 * Every object a Vulkan client names (VM, BO, channel, sync) is a non-zero 32-bit id of that
 * connection; another connection's ids are unknown to it. A VM (VK_DEV_CREATE) owns a 16 KiB
 * semaphore page of sem_slot_count 64-bit slots, at GPU address sem_va + 8 * slot in that VM. The
 * page lives in one of the connection's shared slabs, whose fd comes with the reply
 * (MACNV_FLAG_HAS_SLAB_FDS) the first time the connection is sent that slab, so the client can
 * read semaphore values without a request. The slab is mappable read-write: a client writing
 * the page directly changes only its own VM's semaphores - the channels' own fences and every
 * other connection's pages are elsewhere - but such writes bypass VK_SYNC_SIGNAL's rule that a
 * value is never lowered. A sync object (VK_SYNC_CREATE) is one slot of one VM's page.
 *
 * Lifetimes, each enforced with -MACNV_LX_EBUSY: a VM is destroyed only once it holds no
 * channel, sync, BO or queued bind; a BO is freed only while no range of its VM maps it and no
 * queued bind names it; a sync is destroyed only while no pending wait, queued bind or queued
 * exec names it. Every resource of a connection is released when it disconnects.
 *
 * Only VK_EXEC may be sent with MACNV_FLAG_NOREPLY. When a VK_EXEC with resolved signals
 * fails to queue or submit, or a queued VK_VM_BIND fails, every still-unsatisfied pending
 * VK_SYNC_WAIT naming one of its signals receives that error, as does the request if a reply
 * is owed. If neither reports the error, the connection latches it (first error wins). The
 * next arriving VK_EXEC, VK_SYNC_WAIT or VK_SYNC_QUERY that expects a reply reports it instead
 * of running. Any other Vulkan op sent with NOREPLY is not run and latches -EINVAL.
 *
 * The daemon never waits on the GPU for one client, so some requests are answered later than
 * requests sent after them on the same connection: a VK_SYNC_WAIT not yet satisfied, a
 * VK_VM_BIND queued behind the VM's earlier binds, a VK_EXEC queued for room on its channel's
 * ring, and a VK_CHAN_DESTROY of a channel with work in flight. Replies on one connection may
 * therefore arrive out of request order; a client with more than one request in flight must
 * match each reply to its request by req_id.
 *
 * Per-connection limits (exceeding one is -MACNV_LX_ENOSPC; a request over a per-request limit
 * is -MACNV_LX_EINVAL):
 */
#define MACNV_VK_MAX_VMS 16u
#define MACNV_VK_MAX_BOS 65536u
#define MACNV_VK_MAX_CHANS 64u
#define MACNV_VK_MAX_SYNCS 4096u
#define MACNV_VK_MAX_PENDING_WAITS 64u
#define MACNV_VK_MAX_PENDING_BINDS 256u
#define MACNV_VK_MAX_QUEUED_EXECS 256u /* VK_EXECs waiting for ring room, over every channel */
#define MACNV_VK_MAX_EXPORTS 4096u     /* live exported OPAQUE_FD handles across the daemon */
/* Per-request limits */
#define MACNV_VK_MAX_BIND_OPS 4096u
#define MACNV_VK_MAX_PUSHES 4096u
#define MACNV_VK_MAX_SYNC_OPS 256u /* waits, and signals, of one VK_VM_BIND or VK_EXEC */
#define MACNV_VK_MAX_WAIT_ENTRIES 256u

#define MACNV_VK_SEM_PAGE_BYTES 16384u
#define MACNV_VK_PAGE_BYTES 4096u /* VK_VM_BIND granularity */
#define MACNV_VK_NO_SLAB 0xffffffffu
#define MACNV_VK_TIMEOUT_INFINITE UINT64_MAX

/* VK_BO_ALLOC flags: exactly one placement, plus optional placement modifiers */
#define MACNV_VK_BO_VRAM (1u << 0) /* video memory, GPU-only */
#define MACNV_VK_BO_GART (1u << 1) /* host memory in a client-mappable slab */
#define MACNV_VK_BO_GART_UNCACHED                                                                  \
	(1u << 2) /* GART modifier: map uncached (VOL=1), e.g. PBDMA events */
#define MACNV_VK_BO_GART_MIRRORED                                                                  \
	(1u << 3) /* GART modifier: 1:1 VRAM mirror at va + MACNV_VK_MIRROR_VA_OFFSET */

/* Reserved VA sub-range for mirrored Upload GART ([128, 160) GiB -> [192, 224) GiB VRAM). */
#define MACNV_VK_MIRROR_VA_START (128ull << 30)
#define MACNV_VK_MIRROR_VA_END (160ull << 30)
#define MACNV_VK_MIRROR_VA_OFFSET (64ull << 30)

/* VK_INFO capability flags */
#define MACNV_VK_CAP_MIRROR_SYNC (1u << 0) /* daemon supports GART_MIRRORED & PUSH_MIRROR_SYNC */
#define MACNV_VK_CAP_MIRROR_WRITE_RANGE                                                            \
	(1u << 1) /* daemon supports PUSH_MIRROR_WRITE_RANGE per-page epochs */

/* VK_VM_BIND op kinds */
#define MACNV_VK_BIND_MAP 1u        /* map [bo_offset, bo_offset + range) of bo_id at va */
#define MACNV_VK_BIND_UNMAP 2u      /* leave the range unmapped (faulting) */
#define MACNV_VK_BIND_MAP_SPARSE 3u /* sparse: reads return zero, writes are dropped */

/* Uncompressed MAP kinds. MMU v3 uses generic for depth/stencil too. */
#define MACNV_VK_PTE_KIND_PITCH 0x00u
#define MACNV_VK_PTE_KIND_Z16 0x01u
#define MACNV_VK_PTE_KIND_S8 0x02u
#define MACNV_VK_PTE_KIND_S8Z24 0x03u
#define MACNV_VK_PTE_KIND_ZF32_X24S8 0x04u
#define MACNV_VK_PTE_KIND_Z24S8 0x05u
#define MACNV_VK_PTE_KIND_GENERIC 0x06u

/* VK_CHAN_CREATE engine bits */
#define MACNV_VK_ENGINE_COPY (1u << 0)
#define MACNV_VK_ENGINE_2D (1u << 1)
#define MACNV_VK_ENGINE_3D (1u << 2)
#define MACNV_VK_ENGINE_M2MF (1u << 3)
#define MACNV_VK_ENGINE_COMPUTE (1u << 4)
#define MACNV_VK_ENGINE_ALL 0x1fu

/* VK_EXEC push flags */
#define MACNV_VK_PUSH_NO_PREFETCH (1u << 0)
#define MACNV_VK_PUSH_MIRROR_SYNC (1u << 1)  /* sync mirrored Upload GART before pushes */
#define MACNV_VK_PUSH_MIRROR_DRAIN (1u << 2) /* wait channel idle before scanning mirrors */
#define MACNV_VK_PUSH_MIRROR_RANGE (1u << 3) /* pseudo-push: [va, va+size_bytes) scan scope */
#define MACNV_VK_PUSH_MIRROR_WRITE_RANGE                                                           \
	(1u << 4) /* pseudo-push: [va, va+size_bytes) GPU write invalidation */

/* VK_SYNC_WAIT flags: without WAIT_ANY every entry must be reached */
#define MACNV_VK_WAIT_ANY (1u << 0)

struct macnv_vk_info_resp {
	uint16_t pci_vendor_id;
	uint16_t pci_device_id;
	uint8_t pci_revision_id;
	uint8_t reserved0[3];
	uint32_t architecture;
	uint32_t implementation;
	uint32_t chipset;
	uint32_t class_gpfifo;
	uint32_t class_3d;
	uint32_t class_compute;
	uint32_t class_copy;
	uint32_t class_2d;
	uint32_t class_i2m;
	uint32_t gpc_count;
	uint32_t tpc_count; /* enabled TPCs */
	uint32_t mp_per_tpc;
	uint32_t max_warps_per_sm;
	uint32_t sm_version; /* e.g. 0x806 for sm_86 */
	uint32_t max_push;   /* pushes one VK_EXEC may carry on this device */
	uint32_t sem_slots;  /* semaphore slots per VM */
	uint32_t caps;       /* MACNV_VK_CAP_* */
	uint32_t reserved1;
	uint64_t vram_total_bytes;
	uint64_t vram_free_bytes;
	uint64_t va_start; /* the client's range of every VM: [va_start, va_end) */
	uint64_t va_end;
	uint64_t sem_va;           /* GPU address of semaphore slot 0 in every VM */
	uint64_t gart_total_bytes; /* per-client DART-backed GTT ceiling (0 = unknown/legacy) */
	uint64_t gart_free_bytes;  /* live free bytes within gart_total_bytes */
	char daemon_version[16];   /* macnvd version (e.g. "0.3.3"); empty on <= 0.3.2 daemons */
	char chip_name[16];        /* e.g. "GA102" */
	char device_name[128];     /* marketing name */
};

struct macnv_vk_dev_create_req {
	uint32_t flags; /* 0 */
	uint32_t reserved;
};

/*
 * VK_DEV_CREATE reply. When the connection has not yet been sent the semaphore page's slab, the
 * reply carries HAS_SLAB_FDS with a one-entry Slab Bundle (sem_slab_id) and its fd.
 */
struct macnv_vk_dev_create_resp {
	uint32_t vm_id;
	uint32_t sem_slot_count;
	uint32_t sem_slab_id;
	uint32_t reserved;
	uint64_t va_start;
	uint64_t va_end;
	uint64_t sem_va;
	uint64_t sem_slab_offset; /* the page's byte offset in its slab */
	uint64_t sem_size;        /* MACNV_VK_SEM_PAGE_BYTES */
};

/*
 * VK_DEV_DESTROY, VK_BO_FREE, VK_CHAN_DESTROY, VK_SYNC_DESTROY and VK_SYNC_QUERY. VK_CHAN_DESTROY
 * takes the id at once, but while the channel's work (queued execs included) is still running
 * its reply comes only once that work retired, or after a bounded drain time, when the channel
 * is closed regardless; queued execs not yet submitted by then fail with -MACNV_LX_ECANCELED.
 * The channel holds its VM until then.
 */
struct macnv_vk_id_req {
	uint32_t id;
	uint32_t reserved;
};

/* VK_CHAN_CREATE reply */
struct macnv_vk_id_resp {
	uint32_t id;
	uint32_t reserved;
};

/* size is rounded up to the placement's granularity; align is 0 or a power of two */
struct macnv_vk_bo_alloc_req {
	uint32_t vm_id; /* the BO is mapped only into this VM */
	uint32_t flags; /* MACNV_VK_BO_VRAM or MACNV_VK_BO_GART */
	uint64_t size;
	uint64_t align;
};

/*
 * VK_BO_ALLOC reply. A GART BO lives at slab_offset in slab slab_id (slab_total_size bytes); the
 * first reply naming a slab the connection was not yet sent carries HAS_SLAB_FDS with that slab's
 * fd. VRAM BOs have slab_id MACNV_VK_NO_SLAB and zero slab fields.
 */
struct macnv_vk_bo_alloc_resp {
	uint32_t bo_id;
	uint32_t slab_id;
	uint64_t actual_size;
	uint64_t slab_offset;
	uint64_t slab_total_size;
};

/*
 * VK_BO_EXPORT takes struct macnv_vk_id_req (bo_id) and replies with MACNV_FLAG_HAS_FDS
 * carrying one opaque POSIX fd (empty payload). Only VRAM BOs may be exported.
 *
 * VK_BO_IMPORT carries MACNV_FLAG_HAS_FDS with one exported fd and this request struct, and
 * replies with struct macnv_vk_bo_alloc_resp (slab_id = MACNV_VK_NO_SLAB) for the new handle
 * in vm_id backed by the same physical VRAM BO.
 */
struct macnv_vk_bo_import_req {
	uint32_t vm_id;
	uint32_t flags; /* 0 */
};

/*
 * VK_VM_BIND: this header, then ops[nops], waits[nwaits], signals[nsignals]. Every op is checked
 * (ids, BO ownership and bounds, address range, syncs) before the first one runs, so a request
 * refused for its arguments changes nothing. The ops then run in order; a later failure - of the
 * driver, or a resource limit (-MACNV_LX_ENOMEM, -MACNV_LX_ENOSPC) - stops the bind there and
 * leaves the earlier ops applied. The signals are set (never lowered) once every op succeeded.
 *
 * With no waits and no bind of the VM still queued, the ops run before the reply and the reply
 * reports them. Without waits but behind a queued bind, the request is queued (strict FIFO per
 * VM) and its reply comes once its ops ran, reporting them. With waits, it is validated, queued
 * and answered at once; it runs once every wait is reached, and a failure then is reported as
 * for a NOREPLY VK_EXEC.
 */
struct macnv_vk_vm_bind_req {
	uint32_t vm_id;
	uint32_t nops;     /* 0..MACNV_VK_MAX_BIND_OPS */
	uint32_t nwaits;   /* 0..MACNV_VK_MAX_SYNC_OPS */
	uint32_t nsignals; /* 0..MACNV_VK_MAX_SYNC_OPS */
};

/* va, range and bo_offset are MACNV_VK_PAGE_BYTES aligned; UNMAP and MAP_SPARSE leave bo_id,
 * bo_offset and pte_kind zero. */
struct macnv_vk_bind_op {
	uint32_t op; /* MACNV_VK_BIND_* */
	uint32_t bo_id;
	uint64_t va;
	uint64_t range;
	uint64_t bo_offset;
	uint8_t pte_kind; /* MACNV_VK_PTE_KIND_* */
	uint8_t reserved[7];
};

/* A wait (value reached: slot >= value) or a signal (slot set to value) on a sync object */
struct macnv_vk_sync_op {
	uint32_t sync_id;
	uint32_t reserved;
	uint64_t value;
};

struct macnv_vk_chan_create_req {
	uint32_t vm_id;
	uint32_t engine_mask; /* MACNV_VK_ENGINE_* */
};

/*
 * VK_EXEC: this header, then pushes[npushes], waits[nwaits], signals[nsignals]. The GPU waits for
 * every wait, runs the pushbuffers in order and then releases every signal. Waits and signals
 * name syncs of the channel's VM. When the channel's ring has no room yet - or execs sent to it
 * earlier are still queued - the exec is queued on the channel (FIFO) and submitted once earlier
 * work retires; its reply, if one is owed, comes then and says how the submit went.
 * A reported channel fault fails queued execs with -MACNV_LX_EIO. Without a fault report,
 * a stalled channel can wait indefinitely for room, just like one awaiting a host signal.
 * For bounded waits, send NOREPLY and use a timed VK_SYNC_WAIT on the exec's signal.
 */
struct macnv_vk_exec_req {
	uint32_t chan_id;
	uint32_t npushes;  /* 0..MACNV_VK_MAX_PUSHES */
	uint32_t nwaits;   /* 0..MACNV_VK_MAX_SYNC_OPS */
	uint32_t nsignals; /* 0..MACNV_VK_MAX_SYNC_OPS */
};

struct macnv_vk_push {
	uint64_t va;         /* 4-byte aligned, in the channel's VM */
	uint32_t size_bytes; /* non-zero multiple of 4 */
	uint32_t flags;      /* MACNV_VK_PUSH_* */
};

struct macnv_vk_sync_create_req {
	uint32_t vm_id;
	uint32_t flags; /* 0 */
	uint64_t initial_value;
};

struct macnv_vk_sync_create_resp {
	uint32_t sync_id;
	uint32_t sem_slot;
	uint64_t sem_offset; /* byte offset of the slot in its VM's semaphore page */
};

/*
 * VK_SYNC_WAIT: this header, then entries[count] (sync_id, value to reach). The reply is 0 once
 * the entries are reached (any one with MACNV_VK_WAIT_ANY, else all), or -MACNV_LX_ETIME after
 * timeout_ns (relative; 0 polls once, MACNV_VK_TIMEOUT_INFINITE never times out), or the error
 * of work sent without a reply that was to signal one of its entries and failed (see above).
 * The daemon keeps serving every connection meanwhile; waits that become due together are
 * answered in the order they arrived.
 */
struct macnv_vk_sync_wait_req {
	uint32_t count; /* 1..MACNV_VK_MAX_WAIT_ENTRIES */
	uint32_t flags; /* MACNV_VK_WAIT_ANY or 0 */
	uint64_t timeout_ns;
};

/* VK_SYNC_SIGNAL: the slot becomes max(slot, value); pending waits and binds it satisfies run. */
struct macnv_vk_sync_signal_req {
	uint32_t sync_id;
	uint32_t reserved;
	uint64_t value;
};

struct macnv_vk_sync_query_resp {
	uint64_t value;
};

struct macnv_vk_timestamp_resp {
	uint64_t ptimer_ns;
};

MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_info_resp) == 296,
                    "macnv_vk_info_resp must be 296 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_dev_create_req) == 8,
                    "macnv_vk_dev_create_req must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_dev_create_resp) == 56,
                    "macnv_vk_dev_create_resp must be 56 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_id_req) == 8, "macnv_vk_id_req must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_id_resp) == 8, "macnv_vk_id_resp must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_bo_alloc_req) == 24,
                    "macnv_vk_bo_alloc_req must be 24 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_bo_alloc_resp) == 32,
                    "macnv_vk_bo_alloc_resp must be 32 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_bo_import_req) == 8,
                    "macnv_vk_bo_import_req must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_vm_bind_req) == 16,
                    "macnv_vk_vm_bind_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_bind_op) == 40, "macnv_vk_bind_op must be 40 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_sync_op) == 16, "macnv_vk_sync_op must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_chan_create_req) == 8,
                    "macnv_vk_chan_create_req must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_exec_req) == 16, "macnv_vk_exec_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_push) == 16, "macnv_vk_push must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_sync_create_req) == 16,
                    "macnv_vk_sync_create_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_sync_create_resp) == 16,
                    "macnv_vk_sync_create_resp must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_sync_wait_req) == 16,
                    "macnv_vk_sync_wait_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_sync_signal_req) == 16,
                    "macnv_vk_sync_signal_req must be 16 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_sync_query_resp) == 8,
                    "macnv_vk_sync_query_resp must be 8 bytes");
MACNV_STATIC_ASSERT(sizeof(struct macnv_vk_timestamp_resp) == 8,
                    "macnv_vk_timestamp_resp must be 8 bytes");

/*
 * Views of a validated variable-length request: the header copied out and the arrays pointing
 * into the payload. The payload must be 8-byte aligned (a macnv_wire_recv() buffer is).
 */
struct macnv_vk_vm_bind_view {
	struct macnv_vk_vm_bind_req hdr;
	const struct macnv_vk_bind_op *ops;
	const struct macnv_vk_sync_op *waits;
	const struct macnv_vk_sync_op *signals;
};

struct macnv_vk_exec_view {
	struct macnv_vk_exec_req hdr;
	const struct macnv_vk_push *pushes;
	const struct macnv_vk_sync_op *waits;
	const struct macnv_vk_sync_op *signals;
};

struct macnv_vk_sync_wait_view {
	struct macnv_vk_sync_wait_req hdr;
	const struct macnv_vk_sync_op *entries;
};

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

/* Map an exported slab without passing its lifetime to forked children on Darwin.
 * Returns MAP_FAILED on failure. The caller retains ownership of the descriptor. */
void *macnv_wire_map_slab(int fd, size_t size);

/* One bounded connection and VK_INFO exchange for discovery and budget queries. */
int macnv_wire_vk_info(const char *sock_path, struct macnv_vk_info_resp *info);

/*
 * Same exchange over a caller-owned persistent connection with a 300 ms deadline. `*fd_inout` < 0
 * (or fd_inout == NULL) connects fresh; a stale reused fd is closed and retried once on a new
 * connection. Any failure, including timeout, closes the fd and leaves *fd_inout == -1; on success
 * the fd stays cached in *fd_inout (closed instead when fd_inout is NULL).
 */
int macnv_wire_vk_info_cached(const char *sock_path, int *fd_inout,
                              struct macnv_vk_info_resp *info);

/*
 * Compare a daemon-reported version string against client_version (NULL or "" uses the compiled-in
 * libmacnv_wire version). Returns 0 when they match (or when daemon_version is empty in a local
 * "0.1.0-dev" build); otherwise returns 1 and writes a diagnostic message into msg when non-NULL.
 */
int macnv_wire_check_version_match(const char *client_version, const char *daemon_version,
                                   char *msg, size_t msg_sz);

/*
 * Log a one-time warning to stderr if daemon_version does not match the compiled-in library
 * version. Safe to call on every client connect / info exchange.
 */
void macnv_wire_warn_daemon_version(const char *client_label, const char *daemon_version);

/*
 * Synchronous request/reply. `flags` must not contain NOREPLY or HAS_SLAB_FDS. On return 0 the
 * daemon's status is in *status_out (0 or -MACNV_LX_*) and the reply payload, if requested via
 * resp_out/resp_len_out, is a malloc()ed buffer (NULL when empty). Replies whose op or req_id
 * differ from the request, or that carry fds, are protocol errors (slab-returning ops must use
 * macnv_wire_send()/macnv_wire_recv() directly). It and macnv_wire_call_slab() suit a
 * connection with no other request in flight: with a deferred Vulkan reply outstanding, read
 * replies with macnv_wire_recv() and match them by req_id.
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

/*
 * Synchronous request/reply whose reply payload is exactly resp_len bytes and may carry one slab
 * (MACNV_FLAG_HAS_SLAB_FDS with a one-entry Slab Bundle): VK_DEV_CREATE, VK_BO_ALLOC and
 * SLAB_ALLOC. On return 0 the daemon's status is in *status_out; with status 0, *resp is filled
 * and, when a slab came with the reply, *slab_fd_out is its FD_CLOEXEC fd (owned by the caller)
 * and *desc_out its descriptor, else *slab_fd_out is -1 and *desc_out zeroed.
 */
int macnv_wire_call_slab(int fd, uint16_t op, uint32_t req_id, const void *req, uint32_t req_len,
                         void *resp, uint32_t resp_len, int *slab_fd_out,
                         struct macnv_slab_desc *desc_out, int32_t *status_out);

/*
 * Validate a VK_VM_BIND, VK_EXEC or VK_SYNC_WAIT payload: exact length for its counts (checked
 * without overflow), counts within the per-request limits, zero reserved fields, known flags and
 * op kinds, page-aligned non-empty non-wrapping bind ranges, non-zero ids and push sizes that
 * are non-zero multiples of 4. Returns 0 and fills *out, or -MACNV_LX_EINVAL. Whether the ids
 * name live objects is the daemon's to check.
 */
int macnv_wire_vk_parse_vm_bind(const void *payload, uint32_t len,
                                struct macnv_vk_vm_bind_view *out);
int macnv_wire_vk_parse_exec(const void *payload, uint32_t len, struct macnv_vk_exec_view *out);
int macnv_wire_vk_parse_sync_wait(const void *payload, uint32_t len,
                                  struct macnv_vk_sync_wait_view *out);

/*
 * Build a VK_VM_BIND, VK_EXEC or VK_SYNC_WAIT payload from its header (whose counts size the
 * arrays) and arrays; only payloads the matching parser accepts are built. *out_buf is
 * malloc()ed and owned by the caller.
 */
int macnv_wire_vk_pack_vm_bind(const struct macnv_vk_vm_bind_req *hdr,
                               const struct macnv_vk_bind_op *ops,
                               const struct macnv_vk_sync_op *waits,
                               const struct macnv_vk_sync_op *signals, uint8_t **out_buf,
                               uint32_t *out_len);
int macnv_wire_vk_pack_exec(const struct macnv_vk_exec_req *hdr, const struct macnv_vk_push *pushes,
                            const struct macnv_vk_sync_op *waits,
                            const struct macnv_vk_sync_op *signals, uint8_t **out_buf,
                            uint32_t *out_len);
int macnv_wire_vk_pack_sync_wait(const struct macnv_vk_sync_wait_req *hdr,
                                 const struct macnv_vk_sync_op *entries, uint8_t **out_buf,
                                 uint32_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_WIRE_H */
