/*
 * libcuda.c — macnv Phase 1 CUDA Driver API shim over Wire v3.
 *
 * SPDX-License-Identifier: MIT
 *
 * Zero dependency on src/tinynv/; communicates strictly with macnvd via
 * libmacnv_wire (macnv_wire_connect / macnv_wire_call / macnv_wire_send_noreply).
 */
#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv/cuda_driver.h"
#include "macnv/discover.h"
#include "macnv/wire.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach/vm_inherit.h>
#endif

/* ------------------------------------------------------------------------- */
/* Internal handle types & global state                                      */
/* ------------------------------------------------------------------------- */

struct CUctx_st {
	CUdevice dev;
	unsigned int flags;
	int refcount;
	bool is_primary;
};

struct CUmod_st {
	uint64_t handle;
};

struct CUfunc_st {
	uint64_t kernel_id;
	struct macnv_cuda_get_kernel_resp meta;
	int max_dyn_smem;
	bool has_max_dyn_smem;
};

struct CUstream_st {
	uint64_t handle;
	CUstreamCaptureStatus capture_status;
};

struct CUevent_st {
	uint64_t handle;
};

struct macnv_graph_ref {
	uint64_t handle;
	int refcount;
};

struct CUgraph_st {
	struct macnv_graph_ref *ref;
};

struct CUgraphExec_st {
	struct macnv_graph_ref *ref;
};

#define CTX_STACK_MAX 64u
#define MEMSET32_CHUNK_EL (256u * 1024u) /* 1 MiB host staging buffer */
#define MACNV_DRIVER_VER 12040           /* CUDA 12.4 */

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static bool g_initialized = false;
static bool g_conn_lost = false;
static int g_fd = -1;
static uint32_t g_next_req_id = 1u;
static struct macnv_cuda_info_resp g_info;

struct macnv_slab_map_entry {
	bool mapped;
	void *base;
	size_t size;
};

struct macnv_host_alloc_entry {
	void *cpu_ptr;
	uint64_t handle;
	uint64_t devptr;
	size_t size;
	uint32_t slab_id;
	bool is_slab;
};

static struct macnv_slab_map_entry g_slab_maps[MACNV_MAX_WIRE_SLABS];
static struct macnv_host_alloc_entry *g_host_allocs = NULL;
static size_t g_host_alloc_count = 0;
static size_t g_host_alloc_cap = 0;

/*
 * Drop every slab mapping and forget the allocations living in them. Slab handles, ids and fds
 * belong to one daemon session: after a reconnect the daemon numbers them afresh, and may hand
 * the same slabs to another client once this process no longer maps them.
 *
 * With keep_reservation, each mapping is replaced in place by an inaccessible anonymous one: the
 * shared slab pages are released at once, while the address range stays reserved so a stale
 * pointer faults instead of silently aliasing a slab mapped later at the same address.
 */
static void slab_maps_drop_locked(bool keep_reservation)
{
	size_t w = 0;

	for (size_t i = 0; i < g_host_alloc_count; ++i) {
		if (!g_host_allocs[i].is_slab)
			g_host_allocs[w++] = g_host_allocs[i];
	}
	g_host_alloc_count = w;
	for (uint32_t i = 0; i < MACNV_MAX_WIRE_SLABS; ++i) {
		struct macnv_slab_map_entry *sm = &g_slab_maps[i];

		if (sm->mapped && sm->base && sm->size > 0) {
			void *p = MAP_FAILED;

			if (keep_reservation)
				p = mmap(sm->base, sm->size, PROT_NONE,
				         MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
			if (p == MAP_FAILED)
				munmap(sm->base, sm->size);
		}
		sm->mapped = false;
		sm->base = NULL;
		sm->size = 0;
	}
}

/* Caller holds g_mu. Ends the daemon session and revokes every slab mapping in place. */
static void disconnect_locked(void)
{
	if (g_fd >= 0) {
		close(g_fd);
		g_fd = -1;
	}
	g_conn_lost = true;
	slab_maps_drop_locked(true);
}

static void host_alloc_cleanup_all_locked(void)
{
	slab_maps_drop_locked(false);
	for (size_t i = 0; i < g_host_alloc_count; ++i)
		free(g_host_allocs[i].cpu_ptr);
	free(g_host_allocs);
	g_host_allocs = NULL;
	g_host_alloc_count = 0;
	g_host_alloc_cap = 0;
}

__attribute__((destructor)) static void libcuda_destructor(void)
{
	pthread_mutex_lock(&g_mu);
	host_alloc_cleanup_all_locked();
	if (g_fd >= 0) {
		close(g_fd);
		g_fd = -1;
	}
	pthread_mutex_unlock(&g_mu);
}

static inline bool is_default_stream(CUstream s)
{
	uintptr_t v = (uintptr_t)s;
	return v == 0u || v == 1u || v == 2u;
}

static inline uint64_t stream_wire_id(CUstream s)
{
	return is_default_stream(s) ? 0u : s->handle;
}

static inline bool stream_is_capturing(CUstream s)
{
	return !is_default_stream(s) && s->capture_status == CU_STREAM_CAPTURE_STATUS_ACTIVE;
}
static struct CUctx_st g_primary_ctx = {
	.dev = 0,
	.flags = 0,
	.refcount = 0,
	.is_primary = true,
};

static _Thread_local CUcontext g_ctx_stack[CTX_STACK_MAX];
static _Thread_local size_t g_ctx_depth = 0;

/* ------------------------------------------------------------------------- */
/* Helpers                                                                   */
/* ------------------------------------------------------------------------- */

static CUresult lx_to_cu(int32_t err)
{
	if (err == 0)
		return CUDA_SUCCESS;
	int32_t code = err < 0 ? -err : err;
	switch (code) {
	case MACNV_LX_EINVAL:
	case MACNV_LX_ERANGE:
	case MACNV_LX_EFAULT:
		return CUDA_ERROR_INVALID_VALUE;
	case MACNV_LX_ENOMEM:
	case MACNV_LX_ENOSPC:
		return CUDA_ERROR_OUT_OF_MEMORY;
	case MACNV_LX_ENOENT:
		return CUDA_ERROR_NOT_FOUND;
	case MACNV_LX_ENODEV:
	case MACNV_LX_ECONNREFUSED:
		return CUDA_ERROR_NO_DEVICE;
	case MACNV_LX_EOPNOTSUPP:
	case MACNV_LX_ENOSYS:
		return CUDA_ERROR_NOT_SUPPORTED;
	case MACNV_LX_ENOEXEC:
		return CUDA_ERROR_INVALID_IMAGE;
	case MACNV_LX_EAGAIN:
	case MACNV_LX_EBUSY:
		return CUDA_ERROR_NOT_READY;
	case MACNV_LX_EBADF:
		return CUDA_ERROR_INVALID_HANDLE;
	case MACNV_LX_EIO:
	case MACNV_LX_ETIMEDOUT:
		return CUDA_ERROR_LAUNCH_FAILED;
	default:
		return CUDA_ERROR_UNKNOWN;
	}
}

static void resolve_socket_path(char *out, size_t out_sz)
{
	const char *env = getenv("MACNV_SOCKET");
	if (env && env[0] != '\0') {
		snprintf(out, out_sz, "%s", env);
		return;
	}
	struct macnv_discovery disc;
	if (macnv_discover(&disc) == 0 && disc.socket_path[0] != '\0') {
		snprintf(out, out_sz, "%s", disc.socket_path);
		return;
	}
	snprintf(out, out_sz, "%s", MACNV_DEFAULT_SOCK_PATH);
}

/* Caller holds g_mu. */
static CUresult ensure_connected_locked(void)
{
	if (g_conn_lost)
		return CUDA_ERROR_DEINITIALIZED;
	if (g_fd >= 0)
		return CUDA_SUCCESS;
	char sock_path[MACNV_DISCOVER_PATH_MAX];
	resolve_socket_path(sock_path, sizeof(sock_path));
	int fd = -1;
	int rc = macnv_wire_connect(sock_path, &fd);
	if (rc != 0)
		return CUDA_ERROR_NO_DEVICE;
	/* A new connection is a new daemon session: nothing slab-backed carries over. */
	slab_maps_drop_locked(true);
	g_fd = fd;
	return CUDA_SUCCESS;
}

/* Caller holds g_mu. When status_out != NULL, stores non-zero daemon reply status separately
 * from transport errors (which leave *status_out == 0). */
static CUresult wire_call_status_locked(uint16_t op, const void *req, uint32_t req_len,
                                        uint8_t **resp_out, uint32_t *resp_len_out,
                                        int32_t *status_out)
{
	if (status_out)
		*status_out = 0;
	CUresult cr = ensure_connected_locked();
	if (cr != CUDA_SUCCESS)
		return cr;
	uint32_t req_id = g_next_req_id++;
	int32_t status = 0;
	int rc = macnv_wire_call(g_fd, op, 0u, req_id, req, req_len, resp_out, resp_len_out,
	                         &status);
	if (rc != 0) {
		disconnect_locked();
		return lx_to_cu(rc);
	}
	if (status != 0) {
		if (resp_out && *resp_out) {
			free(*resp_out);
			*resp_out = NULL;
		}
		if (resp_len_out)
			*resp_len_out = 0;
		if (status_out)
			*status_out = status;
		return lx_to_cu(status);
	}
	return CUDA_SUCCESS;
}

/* Caller holds g_mu. */
static CUresult wire_call_locked(uint16_t op, const void *req, uint32_t req_len, uint8_t **resp_out,
                                 uint32_t *resp_len_out)
{
	return wire_call_status_locked(op, req, req_len, resp_out, resp_len_out, NULL);
}

/* Caller holds g_mu. Sends one raw SCM_RIGHTS fd with MACNV_FLAG_HAS_FDS. */
static CUresult wire_call_fd_locked(uint16_t op, const void *req, uint32_t req_len, int send_fd,
                                    uint8_t **resp_out, uint32_t *resp_len_out, int32_t *status_out)
{
	if (resp_out)
		*resp_out = NULL;
	if (resp_len_out)
		*resp_len_out = 0;
	if (status_out)
		*status_out = 0;

	CUresult cr = ensure_connected_locked();
	if (cr != CUDA_SUCCESS)
		return cr;
	uint32_t req_id = g_next_req_id++;
	struct macnv_msg_hdr hdr = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = op,
		.flags = MACNV_FLAG_HAS_FDS,
		.req_id = req_id,
		.payload_len = req_len,
		.status = 0,
	};
	int rc = macnv_wire_send(g_fd, &hdr, req, &send_fd, 1u);
	if (rc != 0) {
		disconnect_locked();
		return lx_to_cu(rc);
	}

	struct macnv_msg_hdr rh;
	uint8_t *payload = NULL;
	rc = macnv_wire_recv(g_fd, &rh, &payload, NULL, NULL, 0u);
	if (rc != 0) {
		disconnect_locked();
		return lx_to_cu(rc);
	}
	if (rh.op != op || rh.req_id != req_id) {
		free(payload);
		disconnect_locked();
		return lx_to_cu(-MACNV_LX_EPROTO);
	}
	if (rh.status != 0) {
		free(payload);
		if (status_out)
			*status_out = rh.status;
		return lx_to_cu(rh.status);
	}
	if (resp_out) {
		*resp_out = payload;
		if (resp_len_out)
			*resp_len_out = rh.payload_len;
	} else {
		free(payload);
	}
	return CUDA_SUCCESS;
}

/* Caller holds g_mu. */
static CUresult wire_noreply_locked(uint16_t op, const void *req, uint32_t req_len)
{
	CUresult cr = ensure_connected_locked();
	if (cr != CUDA_SUCCESS)
		return cr;
	uint32_t req_id = g_next_req_id++;
	int rc = macnv_wire_send_noreply(g_fd, op, req_id, req, req_len);
	if (rc != 0) {
		disconnect_locked();
		return lx_to_cu(rc);
	}
	return CUDA_SUCCESS;
}

static CUresult require_init(void)
{
	pthread_mutex_lock(&g_mu);
	bool ok = g_initialized;
	pthread_mutex_unlock(&g_mu);
	return ok ? CUDA_SUCCESS : CUDA_ERROR_NOT_INITIALIZED;
}

static uint16_t rd_le16(const uint8_t *p)
{
	return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd_le32(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
	       ((uint32_t)p[3] << 24);
}

static uint64_t rd_le64(const uint8_t *p)
{
	return (uint64_t)rd_le32(p) | ((uint64_t)rd_le32(p + 4) << 32);
}

/*
 * Determine byte length of an in-memory ELF64 cubin image.
 * Returns 0 if the header is invalid or exceeds MACNV_CUDA_MAX_MODULE_BYTES.
 */
static size_t elf64_image_size(const uint8_t *img)
{
	if (img[0] != 0x7fu || img[1] != 'E' || img[2] != 'L' || img[3] != 'F')
		return 0;
	if (img[4] != 2u || img[5] != 1u) /* ELFCLASS64, ELFDATA2LSB */
		return 0;

	uint64_t phoff = rd_le64(img + 32);
	uint64_t shoff = rd_le64(img + 40);
	uint16_t phentsize = rd_le16(img + 54);
	uint16_t phnum = rd_le16(img + 56);
	uint16_t shentsize = rd_le16(img + 58);
	uint16_t shnum = rd_le16(img + 60);

	uint64_t max_end = 64u; /* sizeof(Elf64_Ehdr) */

	if (phoff > 0 && phnum > 0) {
		if (phentsize < 56u)
			return 0;
		uint64_t table_end = phoff + (uint64_t)phentsize * (uint64_t)phnum;
		if (table_end < phoff || table_end > MACNV_CUDA_MAX_MODULE_BYTES)
			return 0;
		if (table_end > max_end)
			max_end = table_end;
		for (uint16_t i = 0; i < phnum; ++i) {
			const uint8_t *ph = img + phoff + (uint64_t)i * (uint64_t)phentsize;
			uint64_t p_offset = rd_le64(ph + 8);
			uint64_t p_filesz = rd_le64(ph + 32);
			uint64_t end = p_offset + p_filesz;
			if (end < p_offset || end > MACNV_CUDA_MAX_MODULE_BYTES)
				return 0;
			if (end > max_end)
				max_end = end;
		}
	}

	if (shoff > 0 && shnum > 0) {
		if (shentsize < 64u)
			return 0;
		uint64_t table_end = shoff + (uint64_t)shentsize * (uint64_t)shnum;
		if (table_end < shoff || table_end > MACNV_CUDA_MAX_MODULE_BYTES)
			return 0;
		if (table_end > max_end)
			max_end = table_end;
		for (uint16_t i = 0; i < shnum; ++i) {
			const uint8_t *sh = img + shoff + (uint64_t)i * (uint64_t)shentsize;
			uint32_t sh_type = rd_le32(sh + 4);
			uint64_t sh_offset = rd_le64(sh + 24);
			uint64_t sh_size = rd_le64(sh + 32);
			if (sh_type == 8u) /* SHT_NOBITS */
				continue;
			uint64_t end = sh_offset + sh_size;
			if (end < sh_offset || end > MACNV_CUDA_MAX_MODULE_BYTES)
				return 0;
			if (end > max_end)
				max_end = end;
		}
	}

	return (size_t)max_end;
}

static CUresult module_wrap_handle(CUmodule *module, uint8_t *resp, uint32_t resp_len)
{
	if (!resp || resp_len < sizeof(struct macnv_cuda_handle_resp)) {
		free(resp);
		return CUDA_ERROR_UNKNOWN;
	}
	struct macnv_cuda_handle_resp hresp;
	memcpy(&hresp, resp, sizeof(hresp));
	free(resp);

	struct CUmod_st *mod = (struct CUmod_st *)calloc(1, sizeof(*mod));
	if (!mod)
		return CUDA_ERROR_OUT_OF_MEMORY;
	mod->handle = hresp.handle;
	*module = mod;
	return CUDA_SUCCESS;
}

static CUresult module_load_status_to_cu(int32_t status)
{
	int32_t code = status < 0 ? -status : status;
	if (code == MACNV_LX_EINVAL || code == MACNV_LX_EIO || code == MACNV_LX_ENOEXEC)
		return CUDA_ERROR_INVALID_IMAGE;
	return lx_to_cu(status);
}

static CUresult module_load_fd(CUmodule *module, int fd, size_t nbytes)
{
	struct macnv_cuda_module_load_req hdr = {.nbytes = (uint64_t)nbytes};
	uint8_t *resp = NULL;
	uint32_t resp_len = 0;
	int32_t status = 0;

	pthread_mutex_lock(&g_mu);
	CUresult cr = wire_call_fd_locked(MACNV_OP_CUDA_MODULE_LOAD, &hdr, (uint32_t)sizeof(hdr),
	                                  fd, &resp, &resp_len, &status);
	pthread_mutex_unlock(&g_mu);
	if (status != 0)
		return module_load_status_to_cu(status);
	if (cr != CUDA_SUCCESS)
		return cr;
	return module_wrap_handle(module, resp, resp_len);
}

static CUresult create_unlinked_module_fd(const uint8_t *bytes, size_t nbytes, int *fd_out)
{
	char tmpl[1024];
	int fd = -1;
	const char *tmp = getenv("TMPDIR");
	if (tmp && tmp[0] == '/') {
		size_t tlen = strlen(tmp);
		while (tlen > 1u && tmp[tlen - 1u] == '/')
			tlen--;
		if (tlen < sizeof(tmpl) - 32u) {
			int n = snprintf(tmpl, sizeof(tmpl), "%.*s/macnv-cubin-XXXXXX", (int)tlen,
			                 tmp);
			if (n > 0 && (size_t)n < sizeof(tmpl))
				fd = mkostemp(tmpl, O_CLOEXEC);
		}
	}
	if (fd < 0) {
		snprintf(tmpl, sizeof(tmpl), "/tmp/macnv-cubin-XXXXXX");
		fd = mkostemp(tmpl, O_CLOEXEC);
	}
	if (fd < 0)
		return CUDA_ERROR_OUT_OF_MEMORY;

	(void)unlink(tmpl);

	size_t off = 0;
	while (off < nbytes) {
		ssize_t w = write(fd, bytes + off, nbytes - off);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			int err = errno;
			close(fd);
			return (err == ENOSPC || err == EDQUOT) ? CUDA_ERROR_OUT_OF_MEMORY
			                                        : CUDA_ERROR_UNKNOWN;
		}
		if (w == 0) {
			close(fd);
			return CUDA_ERROR_UNKNOWN;
		}
		off += (size_t)w;
	}
	*fd_out = fd;
	return CUDA_SUCCESS;
}

static CUresult module_load_bytes(CUmodule *module, const uint8_t *bytes, size_t nbytes)
{
	if (!module || !bytes || nbytes < 4u)
		return CUDA_ERROR_INVALID_VALUE;
	if (bytes[0] != 0x7fu || bytes[1] != 'E' || bytes[2] != 'L' || bytes[3] != 'F')
		return CUDA_ERROR_NOT_SUPPORTED;
	if (nbytes > MACNV_CUDA_MAX_MODULE_BYTES)
		return CUDA_ERROR_INVALID_IMAGE;

	if (nbytes > MACNV_CUDA_MAX_CHUNK_BYTES) {
		int tmp_fd = -1;
		CUresult cr = create_unlinked_module_fd(bytes, nbytes, &tmp_fd);
		if (cr != CUDA_SUCCESS)
			return cr;
		cr = module_load_fd(module, tmp_fd, nbytes);
		close(tmp_fd);
		return cr;
	}

	size_t req_len = sizeof(struct macnv_cuda_module_load_req) + nbytes;
	uint8_t *req_buf = (uint8_t *)malloc(req_len);
	if (!req_buf)
		return CUDA_ERROR_OUT_OF_MEMORY;

	struct macnv_cuda_module_load_req hdr = {.nbytes = (uint64_t)nbytes};
	memcpy(req_buf, &hdr, sizeof(hdr));
	memcpy(req_buf + sizeof(hdr), bytes, nbytes);

	uint8_t *resp = NULL;
	uint32_t resp_len = 0;
	int32_t status = 0;

	pthread_mutex_lock(&g_mu);
	CUresult cr = wire_call_status_locked(MACNV_OP_CUDA_MODULE_LOAD, req_buf, (uint32_t)req_len,
	                                      &resp, &resp_len, &status);
	pthread_mutex_unlock(&g_mu);
	free(req_buf);

	if (status != 0)
		return module_load_status_to_cu(status);
	if (cr != CUDA_SUCCESS)
		return cr;
	return module_wrap_handle(module, resp, resp_len);
}

static CUresult graph_ref_release(struct macnv_graph_ref *ref)
{
	if (!ref)
		return CUDA_ERROR_INVALID_HANDLE;
	pthread_mutex_lock(&g_mu);
	ref->refcount--;
	bool do_destroy = (ref->refcount <= 0);
	uint64_t handle = ref->handle;
	CUresult cr = CUDA_SUCCESS;
	if (do_destroy) {
		struct macnv_cuda_handle_req req = {.handle = handle};
		cr = wire_call_locked(MACNV_OP_CUDA_GRAPH_DESTROY, &req, (uint32_t)sizeof(req),
		                      NULL, NULL);
	}
	pthread_mutex_unlock(&g_mu);
	if (do_destroy)
		free(ref);
	return cr;
}

/* ------------------------------------------------------------------------- */
/* Initialization & Device Management                                        */
/* ------------------------------------------------------------------------- */

CUresult cuInit(unsigned int Flags)
{
	if (Flags != 0u)
		return CUDA_ERROR_INVALID_VALUE;

	pthread_mutex_lock(&g_mu);
	g_conn_lost = false;
	uint8_t *resp = NULL;
	uint32_t resp_len = 0;
	CUresult cr = wire_call_locked(MACNV_OP_CUDA_INFO, NULL, 0u, &resp, &resp_len);
	if (cr != CUDA_SUCCESS) {
		pthread_mutex_unlock(&g_mu);
		return cr;
	}
	if (!resp || resp_len < sizeof(struct macnv_cuda_info_resp)) {
		free(resp);
		pthread_mutex_unlock(&g_mu);
		return CUDA_ERROR_UNKNOWN;
	}
	memcpy(&g_info, resp, sizeof(g_info));
	g_info.daemon_version[sizeof(g_info.daemon_version) - 1u] = '\0';
	g_info.name[sizeof(g_info.name) - 1u] = '\0';
	free(resp);
	macnv_wire_warn_daemon_version("CUDA client", g_info.daemon_version);
	g_initialized = true;
	pthread_mutex_unlock(&g_mu);
	return CUDA_SUCCESS;
}

CUresult cuDriverGetVersion(int *driverVersion)
{
	if (!driverVersion)
		return CUDA_ERROR_INVALID_VALUE;
	*driverVersion = MACNV_DRIVER_VER;
	return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int *count)
{
	if (!count)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	*count = 1;
	return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal)
{
	if (!device)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (ordinal != 0)
		return CUDA_ERROR_INVALID_DEVICE;
	*device = 0;
	return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char *name, int len, CUdevice dev)
{
	if (!name || len <= 0)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (dev != 0)
		return CUDA_ERROR_INVALID_DEVICE;
	pthread_mutex_lock(&g_mu);
	snprintf(name, (size_t)len, "%s", g_info.name);
	pthread_mutex_unlock(&g_mu);
	return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev)
{
	if (!pi)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (dev != 0)
		return CUDA_ERROR_INVALID_DEVICE;

	pthread_mutex_lock(&g_mu);
	struct macnv_cuda_info_resp info = g_info;
	pthread_mutex_unlock(&g_mu);

	switch (attrib) {
	case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
		*pi = (int)info.max_threads_per_block;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:
	case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:
		*pi = 1024;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:
		*pi = 64;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:
		*pi = 2147483647;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:
	case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:
		*pi = 65535;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:
		*pi = (int)info.max_shared_per_block;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN:
		*pi = (int)(info.max_shared_per_sm ? info.max_shared_per_sm
		                                   : info.max_shared_per_block);
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR:
		*pi = (int)info.max_shared_per_sm;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY:
		*pi = 65536;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_WARP_SIZE:
		*pi = (int)(info.warp_size ? info.warp_size : 32u);
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:
		*pi = 65536;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_CLOCK_RATE:
	case CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE:
	case CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH:
	case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:
		return CUDA_ERROR_NOT_SUPPORTED;
	case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:
		*pi = (int)info.sm_count;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_INTEGRATED:
	case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:
	case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY:
	case CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH:
		*pi = 0;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_COMPUTE_MODE:
		*pi = 0; /* default */
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:
	case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:
	case CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT:
		*pi = 1;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID:
	case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID:
	case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID:
		*pi = 0;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR:
		*pi = 1536;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:
		*pi = (int)info.cc_major;
		return CUDA_SUCCESS;
	case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:
		*pi = (int)info.cc_minor;
		return CUDA_SUCCESS;
	default:
		return CUDA_ERROR_INVALID_VALUE;
	}
}

CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev)
{
	if (!bytes)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (dev != 0)
		return CUDA_ERROR_INVALID_DEVICE;
	pthread_mutex_lock(&g_mu);
	*bytes = (size_t)g_info.total_mem;
	pthread_mutex_unlock(&g_mu);
	return CUDA_SUCCESS;
}

CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev)
{
	if (!pciBusId || len <= 0)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (dev != 0)
		return CUDA_ERROR_INVALID_DEVICE;
	snprintf(pciBusId, (size_t)len, "0000:00:00.0");
	return CUDA_SUCCESS;
}

static int parse_pci_bus_id(const char *s, unsigned long *domain, unsigned long *bus,
                            unsigned long *dev, unsigned long *func)
{
	if (!s || !s[0])
		return -1;
	/* Accept [domain:]bus:device[.func] with hex fields. */
	unsigned long parts[3] = {0ul, 0ul, 0ul};
	int nparts = 0;
	const char *p = s;
	while (nparts < 3) {
		if (!isxdigit((unsigned char)*p))
			return -1;
		char *end = NULL;
		errno = 0;
		unsigned long v = strtoul(p, &end, 16);
		if (errno != 0 || end == p)
			return -1;
		parts[nparts++] = v;
		p = end;
		if (*p == ':') {
			if (nparts == 3)
				return -1;
			++p;
		} else {
			break;
		}
	}
	if (nparts < 2)
		return -1;
	unsigned long fn = 0ul;
	if (*p == '.') {
		++p;
		if (!isxdigit((unsigned char)*p))
			return -1;
		char *end = NULL;
		errno = 0;
		fn = strtoul(p, &end, 16);
		if (errno != 0 || end == p)
			return -1;
		p = end;
	}
	if (*p != '\0')
		return -1;
	if (nparts == 3) {
		*domain = parts[0];
		*bus = parts[1];
		*dev = parts[2];
	} else {
		*domain = 0ul;
		*bus = parts[0];
		*dev = parts[1];
	}
	*func = fn;
	return 0;
}

CUresult cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId)
{
	if (!dev || !pciBusId)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	unsigned long domain = 0ul, bus = 0ul, slot = 0ul, func = 0ul;
	if (parse_pci_bus_id(pciBusId, &domain, &bus, &slot, &func) != 0)
		return CUDA_ERROR_INVALID_VALUE;
	if (domain != 0ul || bus != 0ul || slot != 0ul || func != 0ul)
		return CUDA_ERROR_INVALID_DEVICE;
	*dev = 0;
	return CUDA_SUCCESS;
}

CUresult cuDeviceCanAccessPeer(int *canAccessPeer, CUdevice dev, CUdevice peerDev)
{
	if (!canAccessPeer)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (dev != 0 || peerDev != 0)
		return CUDA_ERROR_INVALID_DEVICE;
	*canAccessPeer = 0;
	return CUDA_SUCCESS;
}

/* ------------------------------------------------------------------------- */
/* Context Management                                                        */
/* ------------------------------------------------------------------------- */

CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev)
{
	if (!pctx)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (dev != 0)
		return CUDA_ERROR_INVALID_DEVICE;
	pthread_mutex_lock(&g_mu);
	g_primary_ctx.refcount++;
	*pctx = &g_primary_ctx;
	pthread_mutex_unlock(&g_mu);
	return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRelease(CUdevice dev)
{
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (dev != 0)
		return CUDA_ERROR_INVALID_DEVICE;
	pthread_mutex_lock(&g_mu);
	if (g_primary_ctx.refcount > 0)
		g_primary_ctx.refcount--;
	pthread_mutex_unlock(&g_mu);
	return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active)
{
	if (!flags || !active)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (dev != 0)
		return CUDA_ERROR_INVALID_DEVICE;
	pthread_mutex_lock(&g_mu);
	*flags = g_primary_ctx.flags;
	*active = g_primary_ctx.refcount > 0 ? 1 : 0;
	pthread_mutex_unlock(&g_mu);
	return CUDA_SUCCESS;
}

CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev)
{
	if (!pctx)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (dev != 0)
		return CUDA_ERROR_INVALID_DEVICE;
	if (g_ctx_depth >= CTX_STACK_MAX)
		return CUDA_ERROR_OUT_OF_MEMORY;

	struct CUctx_st *ctx = (struct CUctx_st *)calloc(1, sizeof(*ctx));
	if (!ctx)
		return CUDA_ERROR_OUT_OF_MEMORY;
	ctx->dev = dev;
	ctx->flags = flags;
	ctx->refcount = 1;
	ctx->is_primary = false;

	g_ctx_stack[g_ctx_depth++] = ctx;
	*pctx = ctx;
	return CUDA_SUCCESS;
}

CUresult cuCtxDestroy_v2(CUcontext ctx)
{
	if (!ctx || ctx->is_primary)
		return CUDA_ERROR_INVALID_CONTEXT;
	if (g_ctx_depth > 0 && g_ctx_stack[g_ctx_depth - 1u] == ctx)
		g_ctx_depth--;
	free(ctx);
	return CUDA_SUCCESS;
}

CUresult cuCtxSetCurrent(CUcontext ctx)
{
	if (!ctx) {
		if (g_ctx_depth > 0)
			g_ctx_depth--;
		return CUDA_SUCCESS;
	}
	if (g_ctx_depth == 0) {
		g_ctx_stack[g_ctx_depth++] = ctx;
	} else {
		g_ctx_stack[g_ctx_depth - 1u] = ctx;
	}
	return CUDA_SUCCESS;
}

CUresult cuCtxGetCurrent(CUcontext *pctx)
{
	if (!pctx)
		return CUDA_ERROR_INVALID_VALUE;
	*pctx = g_ctx_depth > 0 ? g_ctx_stack[g_ctx_depth - 1u] : NULL;
	return CUDA_SUCCESS;
}

CUresult cuCtxPushCurrent_v2(CUcontext ctx)
{
	if (!ctx)
		return CUDA_ERROR_INVALID_CONTEXT;
	if (g_ctx_depth >= CTX_STACK_MAX)
		return CUDA_ERROR_OUT_OF_MEMORY;
	g_ctx_stack[g_ctx_depth++] = ctx;
	return CUDA_SUCCESS;
}

CUresult cuCtxPopCurrent_v2(CUcontext *pctx)
{
	CUcontext popped = NULL;
	if (g_ctx_depth > 0)
		popped = g_ctx_stack[--g_ctx_depth];
	if (pctx)
		*pctx = popped;
	return CUDA_SUCCESS;
}

CUresult cuCtxSynchronize(void)
{
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	return cuStreamSynchronize(NULL);
}

CUresult cuCtxGetDevice(CUdevice *device)
{
	if (!device)
		return CUDA_ERROR_INVALID_VALUE;
	if (g_ctx_depth == 0 || !g_ctx_stack[g_ctx_depth - 1u])
		return CUDA_ERROR_INVALID_CONTEXT;
	*device = g_ctx_stack[g_ctx_depth - 1u]->dev;
	return CUDA_SUCCESS;
}

/* ------------------------------------------------------------------------- */
/* Memory Management                                                         */
/* ------------------------------------------------------------------------- */

CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize)
{
	if (!dptr || bytesize == 0)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_malloc_req req = {.nbytes = (uint64_t)bytesize};
	uint8_t *resp = NULL;
	uint32_t resp_len = 0;

	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_MALLOC, &req, (uint32_t)sizeof(req), &resp, &resp_len);
	pthread_mutex_unlock(&g_mu);
	if (cr != CUDA_SUCCESS)
		return cr;
	if (!resp || resp_len < sizeof(struct macnv_cuda_malloc_resp)) {
		free(resp);
		return CUDA_ERROR_UNKNOWN;
	}
	struct macnv_cuda_malloc_resp mresp;
	memcpy(&mresp, resp, sizeof(mresp));
	free(resp);
	*dptr = mresp.devptr;
	return CUDA_SUCCESS;
}

CUresult cuMemFree_v2(CUdeviceptr dptr)
{
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (dptr == 0)
		return CUDA_SUCCESS;

	struct macnv_cuda_free_req req = {.devptr = dptr};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_FREE, &req, (uint32_t)sizeof(req), NULL, NULL);
	pthread_mutex_unlock(&g_mu);
	return cr;
}

CUresult cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes)
{
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	uint8_t *resp = NULL;
	uint32_t resp_len = 0;

	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_MEM_INFO, NULL, 0u, &resp, &resp_len);
	pthread_mutex_unlock(&g_mu);
	if (cr != CUDA_SUCCESS)
		return cr;
	if (!resp || resp_len < sizeof(struct macnv_cuda_mem_info_resp)) {
		free(resp);
		return CUDA_ERROR_UNKNOWN;
	}
	struct macnv_cuda_mem_info_resp mresp;
	memcpy(&mresp, resp, sizeof(mresp));
	free(resp);
	if (free_bytes)
		*free_bytes = (size_t)mresp.free_bytes;
	if (total_bytes)
		*total_bytes = (size_t)mresp.total_bytes;
	return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount,
                              CUstream hStream)
{
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (stream_is_capturing(hStream))
		return CUDA_ERROR_NOT_SUPPORTED;
	if (ByteCount == 0)
		return CUDA_SUCCESS;
	if (!dstDevice || !srcHost)
		return CUDA_ERROR_INVALID_VALUE;

	uint64_t stream_id = stream_wire_id(hStream);
	const uint8_t *src = (const uint8_t *)srcHost;
	size_t offset = 0;

	size_t buf_cap =
		sizeof(struct macnv_cuda_memcpy_htod_req) +
		(ByteCount < MACNV_CUDA_MAX_CHUNK_BYTES ? ByteCount : MACNV_CUDA_MAX_CHUNK_BYTES);
	uint8_t *req_buf = (uint8_t *)malloc(buf_cap);
	if (!req_buf)
		return CUDA_ERROR_OUT_OF_MEMORY;

	while (offset < ByteCount) {
		size_t chunk = ByteCount - offset;
		if (chunk > MACNV_CUDA_MAX_CHUNK_BYTES)
			chunk = MACNV_CUDA_MAX_CHUNK_BYTES;

		struct macnv_cuda_memcpy_htod_req hdr = {
			.stream_id = stream_id,
			.dst_devptr = dstDevice + offset,
			.nbytes = (uint64_t)chunk,
		};
		memcpy(req_buf, &hdr, sizeof(hdr));
		memcpy(req_buf + sizeof(hdr), src + offset, chunk);

		pthread_mutex_lock(&g_mu);
		cr = wire_call_locked(MACNV_OP_CUDA_MEMCPY_HTOD, req_buf,
		                      (uint32_t)(sizeof(hdr) + chunk), NULL, NULL);
		pthread_mutex_unlock(&g_mu);
		if (cr != CUDA_SUCCESS) {
			free(req_buf);
			return cr;
		}
		offset += chunk;
	}

	free(req_buf);
	return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount)
{
	return cuMemcpyHtoDAsync_v2(dstDevice, srcHost, ByteCount, NULL);
}

CUresult cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount,
                              CUstream hStream)
{
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (stream_is_capturing(hStream))
		return CUDA_ERROR_NOT_SUPPORTED;
	if (ByteCount == 0)
		return CUDA_SUCCESS;
	if (!dstHost || !srcDevice)
		return CUDA_ERROR_INVALID_VALUE;

	uint64_t stream_id = stream_wire_id(hStream);
	uint8_t *dst = (uint8_t *)dstHost;
	size_t offset = 0;

	while (offset < ByteCount) {
		size_t chunk = ByteCount - offset;
		if (chunk > MACNV_CUDA_MAX_CHUNK_BYTES)
			chunk = MACNV_CUDA_MAX_CHUNK_BYTES;

		struct macnv_cuda_memcpy_dtoh_req req = {
			.stream_id = stream_id,
			.src_devptr = srcDevice + offset,
			.nbytes = (uint64_t)chunk,
		};
		uint8_t *resp = NULL;
		uint32_t resp_len = 0;

		pthread_mutex_lock(&g_mu);
		cr = wire_call_locked(MACNV_OP_CUDA_MEMCPY_DTOH, &req, (uint32_t)sizeof(req), &resp,
		                      &resp_len);
		pthread_mutex_unlock(&g_mu);
		if (cr != CUDA_SUCCESS)
			return cr;
		if (!resp || resp_len != (uint32_t)chunk) {
			free(resp);
			return CUDA_ERROR_UNKNOWN;
		}
		memcpy(dst + offset, resp, chunk);
		free(resp);
		offset += chunk;
	}

	return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount)
{
	return cuMemcpyDtoHAsync_v2(dstHost, srcDevice, ByteCount, NULL);
}

CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount,
                              CUstream hStream)
{
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (stream_is_capturing(hStream))
		return CUDA_ERROR_NOT_SUPPORTED;
	if (ByteCount == 0)
		return CUDA_SUCCESS;
	if (!dstDevice || !srcDevice)
		return CUDA_ERROR_INVALID_VALUE;

	struct macnv_cuda_memcpy_dtod_req req = {
		.stream_id = stream_wire_id(hStream),
		.dst_devptr = dstDevice,
		.src_devptr = srcDevice,
		.nbytes = (uint64_t)ByteCount,
	};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_MEMCPY_DTOD, &req, (uint32_t)sizeof(req), NULL, NULL);
	pthread_mutex_unlock(&g_mu);
	return cr;
}

CUresult cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount)
{
	return cuMemcpyDtoDAsync_v2(dstDevice, srcDevice, ByteCount, NULL);
}

CUresult cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream)
{
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (stream_is_capturing(hStream))
		return CUDA_ERROR_NOT_SUPPORTED;
	if (N == 0)
		return CUDA_SUCCESS;
	if (!dstDevice)
		return CUDA_ERROR_INVALID_VALUE;

	struct macnv_cuda_memset_req req = {
		.stream_id = stream_wire_id(hStream),
		.dst_devptr = dstDevice,
		.nbytes = (uint64_t)N,
		.value = (uint32_t)uc,
		.reserved = 0u,
	};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_MEMSET, &req, (uint32_t)sizeof(req), NULL, NULL);
	pthread_mutex_unlock(&g_mu);
	return cr;
}

CUresult cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N)
{
	return cuMemsetD8Async(dstDevice, uc, N, NULL);
}

CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream)
{
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (N == 0)
		return CUDA_SUCCESS;
	if (!dstDevice)
		return CUDA_ERROR_INVALID_VALUE;
	if (N > SIZE_MAX / 4u)
		return CUDA_ERROR_INVALID_VALUE;

	uint8_t b0 = (uint8_t)(ui & 0xffu);
	uint8_t b1 = (uint8_t)((ui >> 8) & 0xffu);
	uint8_t b2 = (uint8_t)((ui >> 16) & 0xffu);
	uint8_t b3 = (uint8_t)((ui >> 24) & 0xffu);
	if (b0 == b1 && b1 == b2 && b2 == b3)
		return cuMemsetD8Async(dstDevice, b0, N * 4u, hStream);

	size_t chunk_el = N < MEMSET32_CHUNK_EL ? N : MEMSET32_CHUNK_EL;
	uint32_t *staging = (uint32_t *)malloc(chunk_el * sizeof(uint32_t));
	if (!staging)
		return CUDA_ERROR_OUT_OF_MEMORY;
	for (size_t i = 0; i < chunk_el; ++i)
		staging[i] = (uint32_t)ui;

	size_t done = 0;
	while (done < N) {
		size_t cur = N - done;
		if (cur > chunk_el)
			cur = chunk_el;
		cr = cuMemcpyHtoDAsync_v2(dstDevice + done * 4u, staging, cur * 4u, hStream);
		if (cr != CUDA_SUCCESS) {
			free(staging);
			return cr;
		}
		done += cur;
	}
	free(staging);
	return CUDA_SUCCESS;
}

CUresult cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N)
{
	return cuMemsetD32Async(dstDevice, ui, N, NULL);
}

static CUresult host_alloc_record_locked(void *cpu_ptr, uint64_t handle, uint64_t devptr,
                                         size_t size, uint32_t slab_id, bool is_slab)
{
	if (g_host_alloc_count == g_host_alloc_cap) {
		size_t cap = g_host_alloc_cap ? g_host_alloc_cap * 2u : 16u;
		struct macnv_host_alloc_entry *grown = (struct macnv_host_alloc_entry *)realloc(
			g_host_allocs, cap * sizeof(*grown));
		if (!grown)
			return CUDA_ERROR_OUT_OF_MEMORY;
		g_host_allocs = grown;
		g_host_alloc_cap = cap;
	}
	g_host_allocs[g_host_alloc_count++] = (struct macnv_host_alloc_entry){
		.cpu_ptr = cpu_ptr,
		.handle = handle,
		.devptr = devptr,
		.size = size,
		.slab_id = slab_id,
		.is_slab = is_slab,
	};
	return CUDA_SUCCESS;
}

CUresult cuMemHostAlloc(void **pp, size_t bytesize, unsigned int Flags)
{
	if (!pp)
		return CUDA_ERROR_INVALID_VALUE;
	*pp = NULL;

	size_t req_bytes = bytesize ? bytesize : 1u;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	pthread_mutex_lock(&g_mu);
	cr = ensure_connected_locked();
	if (cr != CUDA_SUCCESS) {
		pthread_mutex_unlock(&g_mu);
		return cr;
	}

	uint32_t req_id = g_next_req_id++;
	struct macnv_slab_alloc_resp resp;
	int slab_fd = -1;
	uint64_t slab_total = 0;
	int32_t status = 0;
	int rc = macnv_wire_slab_alloc(g_fd, req_id, (uint64_t)req_bytes, Flags, &resp, &slab_fd,
	                               &slab_total, &status);
	if (rc != 0) {
		disconnect_locked();
		pthread_mutex_unlock(&g_mu);
		return lx_to_cu(rc);
	}

	bool no_slabs = status == -MACNV_LX_EOPNOTSUPP || status == -MACNV_LX_ENOSYS ||
	                status == -MACNV_LX_ENOTTY;
	if (no_slabs || status == -MACNV_LX_ENOMEM) {
		/* Without DEVICEMAP the caller only needs host memory: fall back to pageable. */
		if (Flags & CU_MEMHOSTALLOC_DEVICEMAP) {
			pthread_mutex_unlock(&g_mu);
			return no_slabs ? CUDA_ERROR_NOT_SUPPORTED : CUDA_ERROR_OUT_OF_MEMORY;
		}
		void *ptr = NULL;
		int prc = posix_memalign(&ptr, 16384u, req_bytes);
		if (prc != 0 || !ptr) {
			pthread_mutex_unlock(&g_mu);
			return CUDA_ERROR_OUT_OF_MEMORY;
		}
		cr = host_alloc_record_locked(ptr, 0u, 0u, req_bytes, 0u, false);
		if (cr != CUDA_SUCCESS) {
			free(ptr);
			pthread_mutex_unlock(&g_mu);
			return cr;
		}
		*pp = ptr;
		pthread_mutex_unlock(&g_mu);
		return CUDA_SUCCESS;
	}

	if (status != 0) {
		pthread_mutex_unlock(&g_mu);
		return lx_to_cu(status);
	}

	if (resp.slab_id >= MACNV_MAX_WIRE_SLABS) {
		if (slab_fd >= 0)
			close(slab_fd);
		int32_t ignore_st = 0;
		(void)macnv_wire_slab_free(g_fd, g_next_req_id++, resp.handle, &ignore_st);
		pthread_mutex_unlock(&g_mu);
		return CUDA_ERROR_UNKNOWN;
	}

	if (slab_fd >= 0) {
		if (!g_slab_maps[resp.slab_id].mapped) {
			void *base = MAP_FAILED;
			if (slab_total != 0 && slab_total <= (uint64_t)SIZE_MAX)
				base = mmap(NULL, (size_t)slab_total, PROT_READ | PROT_WRITE,
				            MAP_SHARED, slab_fd, 0);
#ifdef __APPLE__
			/*
			 * The daemon reclaims the slab once this process exits, so a fork()ed child
			 * must never inherit the mapping: it would outlive that point.
			 */
			if (base != MAP_FAILED &&
			    minherit(base, (size_t)slab_total, VM_INHERIT_NONE) != 0) {
				munmap(base, (size_t)slab_total);
				base = MAP_FAILED;
			}
#endif
			close(slab_fd);
			if (base == MAP_FAILED) {
				/*
				 * The daemon already counts this slab's fd as delivered. Free the
				 * allocation and end the session so neither side keeps a stale
				 * delivery record; the next cuInit starts a fresh one.
				 */
				int32_t ignore_st = 0;
				(void)macnv_wire_slab_free(g_fd, g_next_req_id++, resp.handle,
				                           &ignore_st);
				disconnect_locked();
				pthread_mutex_unlock(&g_mu);
				return CUDA_ERROR_OUT_OF_MEMORY;
			}
			g_slab_maps[resp.slab_id].mapped = true;
			g_slab_maps[resp.slab_id].base = base;
			g_slab_maps[resp.slab_id].size = (size_t)slab_total;
		} else {
			close(slab_fd);
		}
	}

	struct macnv_slab_map_entry *sm = &g_slab_maps[resp.slab_id];
	if (!sm->mapped || !sm->base || resp.alloc_size == 0 ||
	    resp.slab_offset > (uint64_t)sm->size ||
	    resp.alloc_size > (uint64_t)sm->size - resp.slab_offset) {
		int32_t ignore_st = 0;
		(void)macnv_wire_slab_free(g_fd, g_next_req_id++, resp.handle, &ignore_st);
		pthread_mutex_unlock(&g_mu);
		return CUDA_ERROR_UNKNOWN;
	}

	void *cpu_ptr = (uint8_t *)sm->base + (size_t)resp.slab_offset;
	cr = host_alloc_record_locked(cpu_ptr, resp.handle, resp.devptr, (size_t)resp.alloc_size,
	                              resp.slab_id, true);
	if (cr != CUDA_SUCCESS) {
		int32_t ignore_st = 0;
		(void)macnv_wire_slab_free(g_fd, g_next_req_id++, resp.handle, &ignore_st);
		pthread_mutex_unlock(&g_mu);
		return cr;
	}
	*pp = cpu_ptr;
	pthread_mutex_unlock(&g_mu);
	return CUDA_SUCCESS;
}

CUresult cuMemFreeHost(void *p)
{
	if (!p)
		return CUDA_SUCCESS;

	pthread_mutex_lock(&g_mu);
	size_t idx = g_host_alloc_count;
	for (size_t i = 0; i < g_host_alloc_count; ++i) {
		if (g_host_allocs[i].cpu_ptr == p) {
			idx = i;
			break;
		}
	}
	if (idx == g_host_alloc_count) {
		pthread_mutex_unlock(&g_mu);
		return CUDA_ERROR_INVALID_VALUE;
	}

	struct macnv_host_alloc_entry ent = g_host_allocs[idx];
	g_host_allocs[idx] = g_host_allocs[--g_host_alloc_count];

	if (!ent.is_slab) {
		pthread_mutex_unlock(&g_mu);
		free(ent.cpu_ptr);
		return CUDA_SUCCESS;
	}

	CUresult cr = CUDA_SUCCESS;
	if (g_fd >= 0 && !g_conn_lost) {
		int32_t status = 0;
		int rc = macnv_wire_slab_free(g_fd, g_next_req_id++, ent.handle, &status);
		if (rc != 0) {
			disconnect_locked();
			cr = lx_to_cu(rc);
		} else if (status != 0) {
			cr = lx_to_cu(status);
		}
	}
	pthread_mutex_unlock(&g_mu);
	return cr;
}

CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr *pdptr, void *p, unsigned int Flags)
{
	if (!pdptr || !p || Flags != 0u)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	pthread_mutex_lock(&g_mu);
	uintptr_t addr = (uintptr_t)p;
	for (size_t i = 0; i < g_host_alloc_count; ++i) {
		const struct macnv_host_alloc_entry *e = &g_host_allocs[i];
		uintptr_t base = (uintptr_t)e->cpu_ptr;
		if (addr >= base && (addr - base) < e->size) {
			if (!e->is_slab || e->devptr == 0u) {
				pthread_mutex_unlock(&g_mu);
				return CUDA_ERROR_NOT_SUPPORTED;
			}
			*pdptr = (CUdeviceptr)(e->devptr + (uint64_t)(addr - base));
			pthread_mutex_unlock(&g_mu);
			return CUDA_SUCCESS;
		}
	}
	pthread_mutex_unlock(&g_mu);
	return CUDA_ERROR_INVALID_VALUE;
}

/* ------------------------------------------------------------------------- */
/* Module & Kernel Management                                                */
/* ------------------------------------------------------------------------- */

CUresult cuModuleLoad(CUmodule *module, const char *fname)
{
	if (!module || !fname || !fname[0])
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	int fd = open(fname, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return CUDA_ERROR_NOT_FOUND;
	struct stat st;
	if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 4 ||
	    (uint64_t)st.st_size > MACNV_CUDA_MAX_MODULE_BYTES) {
		close(fd);
		return CUDA_ERROR_INVALID_IMAGE;
	}
	size_t nbytes = (size_t)st.st_size;
	uint8_t magic[4];
	size_t mgot = 0;
	while (mgot < sizeof(magic)) {
		ssize_t r = pread(fd, magic + mgot, sizeof(magic) - mgot, (off_t)mgot);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			close(fd);
			return CUDA_ERROR_INVALID_IMAGE;
		}
		if (r == 0) {
			close(fd);
			return CUDA_ERROR_INVALID_IMAGE;
		}
		mgot += (size_t)r;
	}
	if (magic[0] != 0x7fu || magic[1] != 'E' || magic[2] != 'L' || magic[3] != 'F') {
		close(fd);
		return CUDA_ERROR_NOT_SUPPORTED;
	}

	if (nbytes > MACNV_CUDA_MAX_CHUNK_BYTES) {
		cr = module_load_fd(module, fd, nbytes);
		close(fd);
		return cr;
	}

	uint8_t *buf = (uint8_t *)malloc(nbytes);
	if (!buf) {
		close(fd);
		return CUDA_ERROR_OUT_OF_MEMORY;
	}
	size_t got = 0;
	while (got < nbytes) {
		ssize_t r = read(fd, buf + got, nbytes - got);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			free(buf);
			close(fd);
			return CUDA_ERROR_INVALID_IMAGE;
		}
		if (r == 0) {
			free(buf);
			close(fd);
			return CUDA_ERROR_INVALID_IMAGE;
		}
		got += (size_t)r;
	}
	close(fd);

	cr = module_load_bytes(module, buf, nbytes);
	free(buf);
	return cr;
}

CUresult cuModuleLoadData(CUmodule *module, const void *image)
{
	if (!module || !image)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	const uint8_t *img = (const uint8_t *)image;
	if (img[0] != 0x7fu || img[1] != 'E' || img[2] != 'L' || img[3] != 'F')
		return CUDA_ERROR_NOT_SUPPORTED;

	size_t nbytes = elf64_image_size(img);
	if (nbytes == 0)
		return CUDA_ERROR_INVALID_IMAGE;

	return module_load_bytes(module, img, nbytes);
}

CUresult cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions,
                            CUjit_option *options, void **optionValues)
{
	(void)numOptions;
	(void)options;
	(void)optionValues;
	return cuModuleLoadData(module, image);
}

CUresult cuModuleUnload(CUmodule hmod)
{
	if (!hmod)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_handle_req req = {.handle = hmod->handle};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_MODULE_UNLOAD, &req, (uint32_t)sizeof(req), NULL, NULL);
	pthread_mutex_unlock(&g_mu);
	free(hmod);
	return cr;
}

CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name)
{
	if (!hfunc || !hmod || !name || !name[0])
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	size_t name_len = strlen(name);
	if (name_len > 4096u)
		return CUDA_ERROR_INVALID_VALUE;

	size_t req_len = sizeof(struct macnv_cuda_get_kernel_req) + name_len;
	uint8_t *req_buf = (uint8_t *)malloc(req_len);
	if (!req_buf)
		return CUDA_ERROR_OUT_OF_MEMORY;

	struct macnv_cuda_get_kernel_req hdr = {
		.module_id = hmod->handle,
		.name_len = (uint32_t)name_len,
		.reserved = 0u,
	};
	memcpy(req_buf, &hdr, sizeof(hdr));
	memcpy(req_buf + sizeof(hdr), name, name_len);

	uint8_t *resp = NULL;
	uint32_t resp_len = 0;

	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_GET_KERNEL, req_buf, (uint32_t)req_len, &resp,
	                      &resp_len);
	pthread_mutex_unlock(&g_mu);
	free(req_buf);
	if (cr != CUDA_SUCCESS)
		return cr;

	if (!resp || resp_len < sizeof(struct macnv_cuda_get_kernel_resp)) {
		free(resp);
		return CUDA_ERROR_UNKNOWN;
	}

	struct CUfunc_st *fn = (struct CUfunc_st *)calloc(1, sizeof(*fn));
	if (!fn) {
		free(resp);
		return CUDA_ERROR_OUT_OF_MEMORY;
	}
	memcpy(&fn->meta, resp, sizeof(fn->meta));
	free(resp);

	if (fn->meta.num_params > MACNV_CUDA_MAX_KERNEL_PARAMS) {
		free(fn);
		return CUDA_ERROR_UNKNOWN;
	}
	fn->kernel_id = fn->meta.kernel_id;
	*hfunc = fn;
	return CUDA_SUCCESS;
}

CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name)
{
	if (!hmod || !name || !name[0])
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	size_t name_len = strlen(name);
	if (name_len > 4096u)
		return CUDA_ERROR_INVALID_VALUE;

	size_t req_len = sizeof(struct macnv_cuda_get_global_req) + name_len;
	uint8_t *req_buf = (uint8_t *)malloc(req_len);
	if (!req_buf)
		return CUDA_ERROR_OUT_OF_MEMORY;

	struct macnv_cuda_get_global_req hdr = {
		.module_id = hmod->handle,
		.name_len = (uint32_t)name_len,
		.reserved = 0u,
	};
	memcpy(req_buf, &hdr, sizeof(hdr));
	memcpy(req_buf + sizeof(hdr), name, name_len);

	uint8_t *resp = NULL;
	uint32_t resp_len = 0;

	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_GET_GLOBAL, req_buf, (uint32_t)req_len, &resp,
	                      &resp_len);
	pthread_mutex_unlock(&g_mu);
	free(req_buf);
	if (cr != CUDA_SUCCESS)
		return cr;

	if (!resp || resp_len < sizeof(struct macnv_cuda_get_global_resp)) {
		free(resp);
		return CUDA_ERROR_UNKNOWN;
	}
	struct macnv_cuda_get_global_resp gresp;
	memcpy(&gresp, resp, sizeof(gresp));
	free(resp);

	if (dptr)
		*dptr = gresp.devptr;
	if (bytes)
		*bytes = (size_t)gresp.nbytes;
	return CUDA_SUCCESS;
}

CUresult cuFuncGetAttribute(int *pi, CUfunction_attribute attrib, CUfunction hfunc)
{
	if (!pi || !hfunc)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	pthread_mutex_lock(&g_mu);
	struct macnv_cuda_info_resp info = g_info;
	pthread_mutex_unlock(&g_mu);

	switch (attrib) {
	case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
		*pi = (int)(hfunc->meta.max_threads ? hfunc->meta.max_threads
		                                    : info.max_threads_per_block);
		return CUDA_SUCCESS;
	case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
		*pi = (int)hfunc->meta.static_smem;
		return CUDA_SUCCESS;
	case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
	case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
	case CU_FUNC_ATTRIBUTE_CACHE_MODE_CA:
		*pi = 0;
		return CUDA_SUCCESS;
	case CU_FUNC_ATTRIBUTE_NUM_REGS:
		*pi = (int)hfunc->meta.regs;
		return CUDA_SUCCESS;
	case CU_FUNC_ATTRIBUTE_PTX_VERSION:
	case CU_FUNC_ATTRIBUTE_BINARY_VERSION:
		*pi = (int)(info.cc_major * 10u + info.cc_minor);
		return CUDA_SUCCESS;
	case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
		*pi = hfunc->has_max_dyn_smem ? hfunc->max_dyn_smem
		                              : (int)info.max_shared_per_block;
		return CUDA_SUCCESS;
	case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
		*pi = -1;
		return CUDA_SUCCESS;
	default:
		return CUDA_ERROR_INVALID_VALUE;
	}
}

CUresult cuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute attrib, int value)
{
	if (!hfunc)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	if (attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
		pthread_mutex_lock(&g_mu);
		int limit = (int)(g_info.max_shared_per_sm ? g_info.max_shared_per_sm
		                                           : g_info.max_shared_per_block);
		pthread_mutex_unlock(&g_mu);
		if (value < 0 || (limit > 0 && value > limit))
			return CUDA_ERROR_INVALID_VALUE;
		hfunc->max_dyn_smem = value;
		hfunc->has_max_dyn_smem = true;
		return CUDA_SUCCESS;
	}
	if (attrib == CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT) {
		if (value < -1 || value > 100)
			return CUDA_ERROR_INVALID_VALUE;
		return CUDA_SUCCESS;
	}
	return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *numBlocks, CUfunction func,
                                                              int blockSize, size_t dynamicSMemSize,
                                                              unsigned int flags)
{
	(void)flags;
	if (!numBlocks || !func || blockSize <= 0)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	pthread_mutex_lock(&g_mu);
	uint32_t max_tpb = g_info.max_threads_per_block ? g_info.max_threads_per_block : 1024u;
	uint32_t max_sm_shm = g_info.max_shared_per_sm ? g_info.max_shared_per_sm : 65536u;
	pthread_mutex_unlock(&g_mu);

	if (func->meta.max_threads && func->meta.max_threads < max_tpb)
		max_tpb = func->meta.max_threads;
	if ((uint32_t)blockSize > max_tpb) {
		*numBlocks = 0;
		return CUDA_SUCCESS;
	}

	int by_threads = (int)(1536u / (uint32_t)blockSize);
	if (by_threads < 1)
		by_threads = 1;

	size_t smem_per_block = (size_t)func->meta.static_smem + dynamicSMemSize;
	int by_smem = smem_per_block > 0 ? (int)(max_sm_shm / smem_per_block) : by_threads;
	if (by_smem < 0)
		by_smem = 0;

	*numBlocks = by_threads < by_smem ? by_threads : by_smem;
	return CUDA_SUCCESS;
}

CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
                        unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
                        unsigned int blockDimZ, unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra)
{
	if (!f)
		return CUDA_ERROR_INVALID_HANDLE;
	if (gridDimX == 0 || gridDimY == 0 || gridDimZ == 0 || blockDimX == 0 || blockDimY == 0 ||
	    blockDimZ == 0)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	const uint8_t *extra_buf = NULL;
	size_t params_len = 0;

	if (extra) {
		for (size_t i = 0; extra[i] != CU_LAUNCH_PARAM_END;) {
			if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) {
				extra_buf = (const uint8_t *)extra[i + 1u];
				i += 2u;
			} else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) {
				const size_t *szp = (const size_t *)extra[i + 1u];
				if (!szp)
					return CUDA_ERROR_INVALID_VALUE;
				params_len = *szp;
				i += 2u;
			} else {
				return CUDA_ERROR_INVALID_VALUE;
			}
		}
		if (params_len > 0 && !extra_buf)
			return CUDA_ERROR_INVALID_VALUE;
	} else if (f->meta.num_params > 0) {
		if (!kernelParams)
			return CUDA_ERROR_INVALID_VALUE;
		for (uint32_t i = 0; i < f->meta.num_params; ++i) {
			size_t end =
				(size_t)f->meta.params[i].offset + (size_t)f->meta.params[i].size;
			if (end > params_len)
				params_len = end;
		}
	}

	if (params_len > 65536u)
		return CUDA_ERROR_INVALID_VALUE;
	size_t req_len = sizeof(struct macnv_cuda_launch_req) + params_len;
	uint8_t *req_buf = (uint8_t *)calloc(1, req_len);
	if (!req_buf)
		return CUDA_ERROR_OUT_OF_MEMORY;

	struct macnv_cuda_launch_req hdr = {
		.stream_id = stream_wire_id(hStream),
		.kernel_id = f->kernel_id,
		.gx = gridDimX,
		.gy = gridDimY,
		.gz = gridDimZ,
		.bx = blockDimX,
		.by = blockDimY,
		.bz = blockDimZ,
		.dyn_smem = sharedMemBytes,
		.params_len = (uint32_t)params_len,
	};
	memcpy(req_buf, &hdr, sizeof(hdr));

	if (extra_buf && params_len > 0) {
		memcpy(req_buf + sizeof(hdr), extra_buf, params_len);
	} else if (kernelParams && f->meta.num_params > 0) {
		uint8_t *dst = req_buf + sizeof(hdr);
		for (uint32_t i = 0; i < f->meta.num_params; ++i) {
			if (!kernelParams[i] && f->meta.params[i].size > 0) {
				free(req_buf);
				return CUDA_ERROR_INVALID_VALUE;
			}
			if (f->meta.params[i].size > 0)
				memcpy(dst + f->meta.params[i].offset, kernelParams[i],
				       f->meta.params[i].size);
		}
	}

	pthread_mutex_lock(&g_mu);
	cr = wire_noreply_locked(MACNV_OP_CUDA_LAUNCH, req_buf, (uint32_t)req_len);
	pthread_mutex_unlock(&g_mu);
	free(req_buf);
	return cr;
}

CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **kernelParams,
                          void **extra)
{
	if (!config)
		return CUDA_ERROR_INVALID_VALUE;
	/* Launch attributes (e.g. programmatic stream serialization) are scheduling hints;
	 * ignoring them preserves strict in-order execution. */
	return cuLaunchKernel(f, config->gridDimX, config->gridDimY, config->gridDimZ,
	                      config->blockDimX, config->blockDimY, config->blockDimZ,
	                      config->sharedMemBytes, config->hStream, kernelParams, extra);
}
CUresult cuLaunchCooperativeKernel(CUfunction f, unsigned int gridDimX, unsigned int gridDimY,
                                   unsigned int gridDimZ, unsigned int blockDimX,
                                   unsigned int blockDimY, unsigned int blockDimZ,
                                   unsigned int sharedMemBytes, CUstream hStream,
                                   void **kernelParams)
{
	(void)f;
	(void)gridDimX;
	(void)gridDimY;
	(void)gridDimZ;
	(void)blockDimX;
	(void)blockDimY;
	(void)blockDimZ;
	(void)sharedMemBytes;
	(void)hStream;
	(void)kernelParams;
	return CUDA_ERROR_NOT_SUPPORTED;
}

/* ------------------------------------------------------------------------- */
/* Stream Management                                                         */
/* ------------------------------------------------------------------------- */

CUresult cuStreamCreate(CUstream *phStream, unsigned int Flags)
{
	if (!phStream)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_create_req req = {.flags = Flags, .reserved = 0u};
	uint8_t *resp = NULL;
	uint32_t resp_len = 0;

	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_STREAM_CREATE, &req, (uint32_t)sizeof(req), &resp,
	                      &resp_len);
	pthread_mutex_unlock(&g_mu);
	if (cr != CUDA_SUCCESS)
		return cr;
	if (!resp || resp_len < sizeof(struct macnv_cuda_handle_resp)) {
		free(resp);
		return CUDA_ERROR_UNKNOWN;
	}
	struct macnv_cuda_handle_resp hresp;
	memcpy(&hresp, resp, sizeof(hresp));
	free(resp);

	struct CUstream_st *st = (struct CUstream_st *)calloc(1, sizeof(*st));
	if (!st)
		return CUDA_ERROR_OUT_OF_MEMORY;
	st->handle = hresp.handle;
	st->capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
	*phStream = st;
	return CUDA_SUCCESS;
}

CUresult cuStreamDestroy_v2(CUstream hStream)
{
	if (is_default_stream(hStream))
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_handle_req req = {.handle = hStream->handle};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_STREAM_DESTROY, &req, (uint32_t)sizeof(req), NULL,
	                      NULL);
	pthread_mutex_unlock(&g_mu);
	free(hStream);
	return cr;
}

CUresult cuStreamSynchronize(CUstream hStream)
{
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_handle_req req = {.handle = stream_wire_id(hStream)};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_STREAM_SYNC, &req, (uint32_t)sizeof(req), NULL, NULL);
	pthread_mutex_unlock(&g_mu);
	return cr;
}

CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags)
{
	(void)Flags;
	if (!hEvent)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_stream_wait_event_req req = {
		.stream_id = stream_wire_id(hStream),
		.event_id = hEvent->handle,
	};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_STREAM_WAIT_EVENT, &req, (uint32_t)sizeof(req), NULL,
	                      NULL);
	pthread_mutex_unlock(&g_mu);
	return cr;
}

CUresult cuStreamBeginCapture_v2(CUstream hStream, CUstreamCaptureMode mode)
{
	if (!hStream)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_graph_begin_req req = {
		.stream_id = hStream->handle,
		.mode = (uint32_t)mode,
		.reserved = 0u,
	};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_GRAPH_BEGIN, &req, (uint32_t)sizeof(req), NULL, NULL);
	pthread_mutex_unlock(&g_mu);
	if (cr == CUDA_SUCCESS)
		hStream->capture_status = CU_STREAM_CAPTURE_STATUS_ACTIVE;
	return cr;
}

CUresult cuStreamEndCapture(CUstream hStream, CUgraph *phGraph)
{
	if (!hStream || !phGraph)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_handle_req req = {.handle = hStream->handle};
	uint8_t *resp = NULL;
	uint32_t resp_len = 0;

	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_GRAPH_END, &req, (uint32_t)sizeof(req), &resp,
	                      &resp_len);
	pthread_mutex_unlock(&g_mu);
	hStream->capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
	if (cr != CUDA_SUCCESS)
		return cr;
	if (!resp || resp_len < sizeof(struct macnv_cuda_handle_resp)) {
		free(resp);
		return CUDA_ERROR_UNKNOWN;
	}
	struct macnv_cuda_handle_resp hresp;
	memcpy(&hresp, resp, sizeof(hresp));
	free(resp);

	struct macnv_graph_ref *ref = (struct macnv_graph_ref *)calloc(1, sizeof(*ref));
	struct CUgraph_st *g = (struct CUgraph_st *)calloc(1, sizeof(*g));
	if (!ref || !g) {
		free(ref);
		free(g);
		return CUDA_ERROR_OUT_OF_MEMORY;
	}
	ref->handle = hresp.handle;
	ref->refcount = 1;
	g->ref = ref;
	*phGraph = g;
	return CUDA_SUCCESS;
}

CUresult cuStreamIsCapturing(CUstream hStream, CUstreamCaptureStatus *captureStatus)
{
	if (!captureStatus)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	*captureStatus = hStream ? hStream->capture_status : CU_STREAM_CAPTURE_STATUS_NONE;
	return CUDA_SUCCESS;
}

/* ------------------------------------------------------------------------- */
/* Event Management                                                          */
/* ------------------------------------------------------------------------- */

CUresult cuEventCreate(CUevent *phEvent, unsigned int Flags)
{
	if (!phEvent)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_create_req req = {.flags = Flags, .reserved = 0u};
	uint8_t *resp = NULL;
	uint32_t resp_len = 0;

	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_EVENT_CREATE, &req, (uint32_t)sizeof(req), &resp,
	                      &resp_len);
	pthread_mutex_unlock(&g_mu);
	if (cr != CUDA_SUCCESS)
		return cr;
	if (!resp || resp_len < sizeof(struct macnv_cuda_handle_resp)) {
		free(resp);
		return CUDA_ERROR_UNKNOWN;
	}
	struct macnv_cuda_handle_resp hresp;
	memcpy(&hresp, resp, sizeof(hresp));
	free(resp);

	struct CUevent_st *ev = (struct CUevent_st *)calloc(1, sizeof(*ev));
	if (!ev)
		return CUDA_ERROR_OUT_OF_MEMORY;
	ev->handle = hresp.handle;
	*phEvent = ev;
	return CUDA_SUCCESS;
}

CUresult cuEventDestroy_v2(CUevent hEvent)
{
	if (!hEvent)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_handle_req req = {.handle = hEvent->handle};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_EVENT_DESTROY, &req, (uint32_t)sizeof(req), NULL, NULL);
	pthread_mutex_unlock(&g_mu);
	free(hEvent);
	return cr;
}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream)
{
	if (!hEvent)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_event_record_req req = {
		.event_id = hEvent->handle,
		.stream_id = hStream ? hStream->handle : 0u,
	};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_EVENT_RECORD, &req, (uint32_t)sizeof(req), NULL, NULL);
	pthread_mutex_unlock(&g_mu);
	return cr;
}

CUresult cuEventSynchronize(CUevent hEvent)
{
	if (!hEvent)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_handle_req req = {.handle = hEvent->handle};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_EVENT_SYNC, &req, (uint32_t)sizeof(req), NULL, NULL);
	pthread_mutex_unlock(&g_mu);
	return cr;
}

CUresult cuEventQuery(CUevent hEvent)
{
	if (!hEvent)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_handle_req req = {.handle = hEvent->handle};
	uint8_t *resp = NULL;
	uint32_t resp_len = 0;

	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_EVENT_QUERY, &req, (uint32_t)sizeof(req), &resp,
	                      &resp_len);
	pthread_mutex_unlock(&g_mu);
	if (cr != CUDA_SUCCESS)
		return cr;
	if (!resp || resp_len < sizeof(struct macnv_cuda_event_query_resp)) {
		free(resp);
		return CUDA_ERROR_UNKNOWN;
	}
	struct macnv_cuda_event_query_resp qresp;
	memcpy(&qresp, resp, sizeof(qresp));
	free(resp);
	return qresp.ready ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
}

CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd)
{
	if (!pMilliseconds)
		return CUDA_ERROR_INVALID_VALUE;
	if (!hStart || !hEnd)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_event_elapsed_req req = {
		.start_event_id = hStart->handle,
		.end_event_id = hEnd->handle,
	};
	uint8_t *resp = NULL;
	uint32_t resp_len = 0;

	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_EVENT_ELAPSED, &req, (uint32_t)sizeof(req), &resp,
	                      &resp_len);
	pthread_mutex_unlock(&g_mu);
	if (cr != CUDA_SUCCESS)
		return cr;
	if (!resp || resp_len < sizeof(struct macnv_cuda_event_elapsed_resp)) {
		free(resp);
		return CUDA_ERROR_UNKNOWN;
	}
	struct macnv_cuda_event_elapsed_resp eresp;
	memcpy(&eresp, resp, sizeof(eresp));
	free(resp);

	int64_t signed_ns = (int64_t)eresp.elapsed_ns;
	*pMilliseconds = (float)((double)signed_ns / 1e6);
	return CUDA_SUCCESS;
}

/* ------------------------------------------------------------------------- */
/* Graph Management                                                          */
/* ------------------------------------------------------------------------- */

CUresult cuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph, CUgraphNode *phErrorNode,
                            char *logBuffer, size_t bufferSize)
{
	if (phErrorNode)
		*phErrorNode = NULL;
	if (logBuffer && bufferSize > 0)
		logBuffer[0] = '\0';
	return cuGraphInstantiateWithFlags(phGraphExec, hGraph, 0ull);
}

CUresult cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec, CUgraph hGraph,
                                     unsigned long long flags)
{
	(void)flags;
	if (!phGraphExec || !hGraph || !hGraph->ref)
		return CUDA_ERROR_INVALID_VALUE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct CUgraphExec_st *exec = (struct CUgraphExec_st *)calloc(1, sizeof(*exec));
	if (!exec)
		return CUDA_ERROR_OUT_OF_MEMORY;

	pthread_mutex_lock(&g_mu);
	hGraph->ref->refcount++;
	exec->ref = hGraph->ref;
	pthread_mutex_unlock(&g_mu);

	*phGraphExec = exec;
	return CUDA_SUCCESS;
}

CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream)
{
	if (!hGraphExec || !hGraphExec->ref)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;

	struct macnv_cuda_graph_launch_req req = {
		.graph_id = hGraphExec->ref->handle,
		.stream_id = hStream ? hStream->handle : 0u,
	};
	pthread_mutex_lock(&g_mu);
	cr = wire_call_locked(MACNV_OP_CUDA_GRAPH_LAUNCH, &req, (uint32_t)sizeof(req), NULL, NULL);
	pthread_mutex_unlock(&g_mu);
	return cr;
}

CUresult cuGraphExecUpdate(CUgraphExec hGraphExec, CUgraph hGraph, CUgraphNode *hErrorNode_out,
                           CUgraphExecUpdateResult *updateResult_out)
{
	(void)hGraphExec;
	(void)hGraph;
	if (hErrorNode_out)
		*hErrorNode_out = NULL;
	if (updateResult_out)
		*updateResult_out = CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED;
	return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuGraphDestroy(CUgraph hGraph)
{
	if (!hGraph)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	struct macnv_graph_ref *ref = hGraph->ref;
	free(hGraph);
	return graph_ref_release(ref);
}

CUresult cuGraphExecDestroy(CUgraphExec hGraphExec)
{
	if (!hGraphExec)
		return CUDA_ERROR_INVALID_HANDLE;
	CUresult cr = require_init();
	if (cr != CUDA_SUCCESS)
		return cr;
	struct macnv_graph_ref *ref = hGraphExec->ref;
	free(hGraphExec);
	return graph_ref_release(ref);
}

/* ------------------------------------------------------------------------- */
/* Error Handling                                                            */
/* ------------------------------------------------------------------------- */

CUresult cuGetErrorName(CUresult error, const char **pStr)
{
	if (!pStr)
		return CUDA_ERROR_INVALID_VALUE;
	switch (error) {
	case CUDA_SUCCESS:
		*pStr = "CUDA_SUCCESS";
		return CUDA_SUCCESS;
	case CUDA_ERROR_INVALID_VALUE:
		*pStr = "CUDA_ERROR_INVALID_VALUE";
		return CUDA_SUCCESS;
	case CUDA_ERROR_OUT_OF_MEMORY:
		*pStr = "CUDA_ERROR_OUT_OF_MEMORY";
		return CUDA_SUCCESS;
	case CUDA_ERROR_NOT_INITIALIZED:
		*pStr = "CUDA_ERROR_NOT_INITIALIZED";
		return CUDA_SUCCESS;
	case CUDA_ERROR_DEINITIALIZED:
		*pStr = "CUDA_ERROR_DEINITIALIZED";
		return CUDA_SUCCESS;
	case CUDA_ERROR_NO_DEVICE:
		*pStr = "CUDA_ERROR_NO_DEVICE";
		return CUDA_SUCCESS;
	case CUDA_ERROR_INVALID_DEVICE:
		*pStr = "CUDA_ERROR_INVALID_DEVICE";
		return CUDA_SUCCESS;
	case CUDA_ERROR_INVALID_IMAGE:
		*pStr = "CUDA_ERROR_INVALID_IMAGE";
		return CUDA_SUCCESS;
	case CUDA_ERROR_INVALID_CONTEXT:
		*pStr = "CUDA_ERROR_INVALID_CONTEXT";
		return CUDA_SUCCESS;
	case CUDA_ERROR_INVALID_HANDLE:
		*pStr = "CUDA_ERROR_INVALID_HANDLE";
		return CUDA_SUCCESS;
	case CUDA_ERROR_NOT_FOUND:
		*pStr = "CUDA_ERROR_NOT_FOUND";
		return CUDA_SUCCESS;
	case CUDA_ERROR_NOT_READY:
		*pStr = "CUDA_ERROR_NOT_READY";
		return CUDA_SUCCESS;
	case CUDA_ERROR_LAUNCH_FAILED:
		*pStr = "CUDA_ERROR_LAUNCH_FAILED";
		return CUDA_SUCCESS;
	case CUDA_ERROR_NOT_SUPPORTED:
		*pStr = "CUDA_ERROR_NOT_SUPPORTED";
		return CUDA_SUCCESS;
	case CUDA_ERROR_UNKNOWN:
		*pStr = "CUDA_ERROR_UNKNOWN";
		return CUDA_SUCCESS;
	default:
		*pStr = "CUDA_ERROR_UNKNOWN";
		return CUDA_ERROR_INVALID_VALUE;
	}
}

CUresult cuGetErrorString(CUresult error, const char **pStr)
{
	if (!pStr)
		return CUDA_ERROR_INVALID_VALUE;
	switch (error) {
	case CUDA_SUCCESS:
		*pStr = "no error";
		return CUDA_SUCCESS;
	case CUDA_ERROR_INVALID_VALUE:
		*pStr = "invalid argument";
		return CUDA_SUCCESS;
	case CUDA_ERROR_OUT_OF_MEMORY:
		*pStr = "out of memory";
		return CUDA_SUCCESS;
	case CUDA_ERROR_NOT_INITIALIZED:
		*pStr = "initialization error";
		return CUDA_SUCCESS;
	case CUDA_ERROR_DEINITIALIZED:
		*pStr = "driver shutting down";
		return CUDA_SUCCESS;
	case CUDA_ERROR_NO_DEVICE:
		*pStr = "no CUDA-capable device is detected";
		return CUDA_SUCCESS;
	case CUDA_ERROR_INVALID_DEVICE:
		*pStr = "invalid device ordinal";
		return CUDA_SUCCESS;
	case CUDA_ERROR_INVALID_IMAGE:
		*pStr = "device kernel image is invalid";
		return CUDA_SUCCESS;
	case CUDA_ERROR_INVALID_CONTEXT:
		*pStr = "invalid device context";
		return CUDA_SUCCESS;
	case CUDA_ERROR_INVALID_HANDLE:
		*pStr = "invalid resource handle";
		return CUDA_SUCCESS;
	case CUDA_ERROR_NOT_FOUND:
		*pStr = "named symbol not found";
		return CUDA_SUCCESS;
	case CUDA_ERROR_NOT_READY:
		*pStr = "device not ready";
		return CUDA_SUCCESS;
	case CUDA_ERROR_LAUNCH_FAILED:
		*pStr = "unspecified launch failure";
		return CUDA_SUCCESS;
	case CUDA_ERROR_NOT_SUPPORTED:
		*pStr = "operation not supported";
		return CUDA_SUCCESS;
	case CUDA_ERROR_UNKNOWN:
		*pStr = "unknown error";
		return CUDA_SUCCESS;
	default:
		*pStr = "unknown error";
		return CUDA_ERROR_INVALID_VALUE;
	}
}
