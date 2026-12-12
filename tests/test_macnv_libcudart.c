/*
 * test_macnv_libcudart.c — Standalone ASan/UBSan unit tests for macnv Phase 2
 * libcudart (fatbin parsing, cubin kernel enumeration, Itanium demangling &
 * canonical matching, deferred registration, runtime launch/memory/2D/streams/
 * events/graphs/attributes/occupancy/TLS errors) against an in-process mock
 * AF_UNIX Wire v3 server.
 *
 * SPDX-License-Identifier: MIT
 */
#define _POSIX_C_SOURCE 200809L

#include "macnv/cuda_runtime.h"
#include "macnv/wire.h"
#include "cudart_fatbin.h"

#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Synthetic ELF64 cubin and NVIDIA fatbin builders                          */
/* ------------------------------------------------------------------------- */

static void wr16(uint8_t *p, uint16_t v)
{
	memcpy(p, &v, sizeof(v));
}

static void wr32(uint8_t *p, uint32_t v)
{
	memcpy(p, &v, sizeof(v));
}

static void wr64(uint8_t *p, uint64_t v)
{
	memcpy(p, &v, sizeof(v));
}

static uint16_t rd16_t(const uint8_t *p)
{
	uint16_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static uint32_t rd32_t(const uint8_t *p)
{
	uint32_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static uint64_t rd64_t(const uint8_t *p)
{
	uint64_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

struct test_buf {
	uint8_t *data;
	size_t len;
};

static struct test_buf build_synthetic_cubin(const char *const *kernels, size_t nkern,
                                             uint32_t marker_byte)
{
	/* Build .shstrtab: "\0.shstrtab\0.text.<k0>\0..." */
	size_t str_cap = 16u;
	for (size_t i = 0; i < nkern; ++i)
		str_cap += strlen(".text.") + strlen(kernels[i]) + 1u;

	uint8_t *strtab = (uint8_t *)calloc(1, str_cap);
	uint32_t *k_noff = (uint32_t *)calloc(nkern ? nkern : 1u, sizeof(uint32_t));
	assert(strtab && k_noff);

	size_t spos = 1u; /* index 0 is "" */
	uint32_t shstr_off = (uint32_t)spos;
	memcpy(strtab + spos, ".shstrtab", 10u);
	spos += 10u;

	for (size_t i = 0; i < nkern; ++i) {
		k_noff[i] = (uint32_t)spos;
		size_t plen = strlen(".text.") + strlen(kernels[i]) + 1u;
		memcpy(strtab + spos, ".text.", 6u);
		memcpy(strtab + spos + 6u, kernels[i], strlen(kernels[i]) + 1u);
		spos += plen;
	}

	size_t strtab_aligned = (spos + 7u) & ~7u;
	uint16_t shnum = (uint16_t)(2u + nkern);
	uint64_t shoff = 64u + strtab_aligned;
	size_t total = (size_t)shoff + (size_t)shnum * 64u;

	uint8_t *buf = (uint8_t *)calloc(1, total);
	assert(buf);

	/* ELF64 header */
	buf[0] = 0x7fu;
	buf[1] = 'E';
	buf[2] = 'L';
	buf[3] = 'F';
	buf[4] = 2u; /* ELFCLASS64 */
	buf[5] = 1u; /* ELFDATA2LSB */
	buf[6] = 1u; /* EV_CURRENT */
	buf[7] = (uint8_t)marker_byte;
	wr16(buf + 16u, 2u);   /* ET_EXEC */
	wr16(buf + 18u, 190u); /* EM_CUDA */
	wr32(buf + 20u, 1u);
	wr64(buf + 40u, shoff);
	wr16(buf + 52u, 64u);
	wr16(buf + 58u, 64u);
	wr16(buf + 60u, shnum);
	wr16(buf + 62u, 1u); /* shstrndx = 1 */

	memcpy(buf + 64u, strtab, spos);

	/* Section 1: .shstrtab */
	uint8_t *sh1 = buf + shoff + 64u;
	wr32(sh1 + 0u, shstr_off);
	wr32(sh1 + 4u, 3u); /* SHT_STRTAB */
	wr64(sh1 + 24u, 64u);
	wr64(sh1 + 32u, (uint64_t)spos);

	/* Sections 2..: .text.<kernel> */
	for (size_t i = 0; i < nkern; ++i) {
		uint8_t *sh = buf + shoff + (2u + i) * 64u;
		wr32(sh + 0u, k_noff[i]);
		wr32(sh + 4u, 1u); /* SHT_PROGBITS */
		wr64(sh + 24u, 0u);
		wr64(sh + 32u, 0u);
	}

	free(strtab);
	free(k_noff);
	return (struct test_buf){.data = buf, .len = total};
}

struct fatbin_rec_spec {
	uint16_t kind;
	uint32_t arch;
	uint32_t flags;
	const uint8_t *payload;
	size_t payload_len;
};

static struct test_buf build_fatbin_container(const struct fatbin_rec_spec *recs, size_t nrecs)
{
	size_t payload_total = 0u;
	for (size_t i = 0; i < nrecs; ++i)
		payload_total += 64u + recs[i].payload_len;

	size_t total = 16u + payload_total;
	uint8_t *buf = (uint8_t *)calloc(1, total);
	assert(buf);

	wr32(buf + 0u, 0xba55ed50u);
	wr16(buf + 4u, 1u);
	wr16(buf + 6u, 16u);
	wr64(buf + 8u, (uint64_t)payload_total);

	size_t off = 16u;
	for (size_t i = 0; i < nrecs; ++i) {
		uint8_t *r = buf + off;
		wr16(r + 0u, recs[i].kind);
		wr16(r + 2u, 0x0101u);
		wr32(r + 4u, 64u);
		wr64(r + 8u, (uint64_t)recs[i].payload_len);
		wr32(r + 16u, (uint32_t)recs[i].payload_len);
		wr32(r + 28u, recs[i].arch);
		wr32(r + 40u, recs[i].flags);
		if (recs[i].payload_len > 0u)
			memcpy(r + 64u, recs[i].payload, recs[i].payload_len);
		off += 64u + recs[i].payload_len;
	}

	return (struct test_buf){.data = buf, .len = total};
}

struct test_fat_wrapper {
	uint32_t magic;
	uint32_t version;
	const void *data;
	void *filename;
};

/* ------------------------------------------------------------------------- */
/* In-process mock AF_UNIX Wire v3 server                                    */
/* ------------------------------------------------------------------------- */

#define MAX_MOCK_ALLOCS 64u
#define MAX_MOCK_KERNELS 32u
#define COPY2D_KID 0xC092D001ULL

struct mock_alloc {
	uint64_t devptr;
	size_t size;
	uint8_t *buf;
	bool in_use;
};

struct mock_kernel_entry {
	uint64_t module_id;
	uint64_t kernel_id;
	char name[512];
};

struct mock_server {
	int listen_fd;
	char sock_path[108];
	pthread_t tid;
	pthread_mutex_t mu;
	struct mock_alloc allocs[MAX_MOCK_ALLOCS];
	struct mock_kernel_entry kernels[MAX_MOCK_KERNELS];
	size_t nkernels;
	uint64_t next_devptr;
	uint64_t next_handle;
	uint64_t next_kernel_id;
	uint64_t total_vram;

	/* Observed telemetry */
	uint32_t info_calls;
	uint32_t module_load_calls;
	uint32_t module_unload_calls;
	uint8_t last_loaded_marker;
	uint32_t dtod_calls;
	uint32_t htod_calls;
	uint32_t dtoh_calls;
	uint32_t launch_calls;
	uint32_t copy2d_launch_calls;
	uint32_t graph_destroy_calls;

	bool event_ready;
	int32_t event_elapsed_status;
	int64_t event_elapsed_ns;

	uint64_t global_devptr;
	uint8_t global_buf[256];
	struct macnv_cuda_launch_req last_launch;
	uint8_t last_launch_params[256];
	uint32_t last_launch_params_len;
};

static struct mock_alloc *find_alloc(struct mock_server *s, uint64_t ptr, size_t len, size_t *off)
{
	for (size_t i = 0; i < MAX_MOCK_ALLOCS; ++i) {
		if (!s->allocs[i].in_use)
			continue;
		if (ptr >= s->allocs[i].devptr &&
		    ptr - s->allocs[i].devptr + len <= s->allocs[i].size) {
			*off = (size_t)(ptr - s->allocs[i].devptr);
			return &s->allocs[i];
		}
	}
	return NULL;
}

static void register_cubin_kernels_in_mock(struct mock_server *s, uint64_t mod_id,
                                           const uint8_t *elf, size_t len)
{
	if (len < 64u || elf[0] != 0x7fu || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F')
		return;
	uint64_t shoff = rd64_t(elf + 40u);
	uint16_t shentsize = rd16_t(elf + 58u);
	uint16_t shnum = rd16_t(elf + 60u);
	uint16_t shstrndx = rd16_t(elf + 62u);
	if (shoff + (uint64_t)shnum * shentsize > len || shstrndx >= shnum)
		return;
	uint64_t stroff = rd64_t(elf + shoff + (uint64_t)shstrndx * shentsize + 24u);
	uint64_t strsz = rd64_t(elf + shoff + (uint64_t)shstrndx * shentsize + 32u);
	if (stroff + strsz > len)
		return;
	const char *strtab = (const char *)(elf + stroff);

	for (uint16_t i = 0; i < shnum; ++i) {
		const uint8_t *sh = elf + shoff + (uint64_t)i * shentsize;
		uint32_t nm = rd32_t(sh + 0u);
		uint32_t tp = rd32_t(sh + 4u);
		if (tp != 1u || nm >= strsz)
			continue;
		const char *sname = strtab + nm;
		if (strncmp(sname, ".text.", 6u) != 0 || sname[6] == '\0')
			continue;
		if (s->nkernels < MAX_MOCK_KERNELS) {
			struct mock_kernel_entry *ke = &s->kernels[s->nkernels++];
			ke->module_id = mod_id;
			ke->kernel_id = (strcmp(sname + 6u, "tinycudart_copy2d") == 0)
			                        ? COPY2D_KID
			                        : s->next_kernel_id++;
			snprintf(ke->name, sizeof(ke->name), "%s", sname + 6u);
		}
	}
}

static void exec_mock_copy2d(struct mock_server *s, const uint8_t *params, uint32_t plen)
{
	if (plen != 52u)
		return;
	uint64_t src_p = rd64_t(params + 0u);
	uint64_t dst_p = rd64_t(params + 8u);
	int64_t spitch = (int64_t)rd64_t(params + 16u);
	int64_t dpitch = (int64_t)rd64_t(params + 24u);
	int64_t width = (int64_t)rd64_t(params + 32u);
	int64_t height = (int64_t)rd64_t(params + 40u);

	for (int64_t r = 0; r < height; ++r) {
		uint64_t sa = src_p + (uint64_t)r * (uint64_t)spitch;
		uint64_t da = dst_p + (uint64_t)r * (uint64_t)dpitch;
		size_t soff = 0u, doff = 0u;
		struct mock_alloc *as = find_alloc(s, sa, (size_t)width, &soff);
		struct mock_alloc *ad = find_alloc(s, da, (size_t)width, &doff);
		assert(as && ad);
		memcpy(ad->buf + doff, as->buf + soff, (size_t)width);
	}
}

static int send_reply(int fd, uint16_t op, uint32_t req_id, int32_t status, const void *payload,
                      uint32_t payload_len)
{
	struct macnv_msg_hdr hdr = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = op,
		.flags = 0u,
		.req_id = req_id,
		.payload_len = payload_len,
		.status = status,
	};
	return macnv_wire_send(fd, &hdr, payload, NULL, 0u);
}

static void *mock_server_thread(void *arg)
{
	struct mock_server *s = (struct mock_server *)arg;
	int cfd = accept(s->listen_fd, NULL, NULL);
	if (cfd < 0)
		return NULL;

	for (;;) {
		struct macnv_msg_hdr hdr;
		uint8_t *payload = NULL;
		int rc = macnv_wire_recv(cfd, &hdr, &payload, NULL, NULL, 0u);
		if (rc != 0)
			break;

		pthread_mutex_lock(&s->mu);
		switch (hdr.op) {
		case MACNV_OP_CUDA_INFO: {
			s->info_calls++;
			struct macnv_cuda_info_resp resp;
			memset(&resp, 0, sizeof(resp));
			resp.vendor_id = 0x10deu;
			resp.device_id = 0x2684u;
			resp.cc_major = 8u;
			resp.cc_minor = 9u;
			resp.sm_count = 128u;
			resp.warp_size = 32u;
			resp.max_threads_per_block = 1024u;
			resp.max_shared_per_block = 49152u;
			resp.max_shared_per_sm = 102400u;
			resp.total_mem = s->total_vram;
			snprintf(resp.name, sizeof(resp.name), "Mock RTX 4090");
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_MEM_INFO: {
			uint64_t used = 0u;
			for (size_t i = 0; i < MAX_MOCK_ALLOCS; ++i) {
				if (s->allocs[i].in_use)
					used += s->allocs[i].size;
			}
			struct macnv_cuda_mem_info_resp resp = {
				.free_bytes = s->total_vram > used ? (s->total_vram - used) : 0u,
				.total_bytes = s->total_vram,
			};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_MALLOC: {
			struct macnv_cuda_malloc_req req;
			memcpy(&req, payload, sizeof(req));
			int slot = -1;
			for (int i = 0; i < (int)MAX_MOCK_ALLOCS; ++i) {
				if (!s->allocs[i].in_use) {
					slot = i;
					break;
				}
			}
			if (slot < 0) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_ENOMEM, NULL, 0u);
				break;
			}
			uint8_t *buf = (uint8_t *)calloc(1, (size_t)req.nbytes);
			if (!buf) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_ENOMEM, NULL, 0u);
				break;
			}
			uint64_t dp = s->next_devptr;
			s->next_devptr += ((req.nbytes + 0xffffull) & ~0xffffull);
			s->allocs[slot].devptr = dp;
			s->allocs[slot].size = (size_t)req.nbytes;
			s->allocs[slot].buf = buf;
			s->allocs[slot].in_use = true;
			struct macnv_cuda_malloc_resp resp = {.devptr = dp};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_FREE: {
			struct macnv_cuda_free_req req;
			memcpy(&req, payload, sizeof(req));
			for (size_t i = 0; i < MAX_MOCK_ALLOCS; ++i) {
				if (s->allocs[i].in_use && s->allocs[i].devptr == req.devptr) {
					free(s->allocs[i].buf);
					s->allocs[i].buf = NULL;
					s->allocs[i].in_use = false;
					break;
				}
			}
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		}
		case MACNV_OP_CUDA_MEMCPY_HTOD: {
			s->htod_calls++;
			struct macnv_cuda_memcpy_htod_req req;
			memcpy(&req, payload, sizeof(req));
			if (req.dst_devptr >= s->global_devptr &&
			    req.dst_devptr - s->global_devptr + req.nbytes <=
			            sizeof(s->global_buf)) {
				size_t off = (size_t)(req.dst_devptr - s->global_devptr);
				memcpy(s->global_buf + off, payload + sizeof(req),
				       (size_t)req.nbytes);
				send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
				break;
			}
			size_t off = 0;
			struct mock_alloc *a =
				find_alloc(s, req.dst_devptr, (size_t)req.nbytes, &off);
			if (!a) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL, 0u);
				break;
			}
			memcpy(a->buf + off, payload + sizeof(req), (size_t)req.nbytes);
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		}
		case MACNV_OP_CUDA_MEMCPY_DTOH: {
			s->dtoh_calls++;
			struct macnv_cuda_memcpy_dtoh_req req;
			memcpy(&req, payload, sizeof(req));
			if (req.src_devptr >= s->global_devptr &&
			    req.src_devptr - s->global_devptr + req.nbytes <=
			            sizeof(s->global_buf)) {
				size_t off = (size_t)(req.src_devptr - s->global_devptr);
				send_reply(cfd, hdr.op, hdr.req_id, 0, s->global_buf + off,
				           (uint32_t)req.nbytes);
				break;
			}
			size_t off = 0;
			struct mock_alloc *a =
				find_alloc(s, req.src_devptr, (size_t)req.nbytes, &off);
			if (!a) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL, 0u);
				break;
			}
			send_reply(cfd, hdr.op, hdr.req_id, 0, a->buf + off, (uint32_t)req.nbytes);
			break;
		}
		case MACNV_OP_CUDA_MEMCPY_DTOD: {
			s->dtod_calls++;
			struct macnv_cuda_memcpy_dtod_req req;
			memcpy(&req, payload, sizeof(req));
			size_t doff = 0, soff = 0;
			struct mock_alloc *ad =
				find_alloc(s, req.dst_devptr, (size_t)req.nbytes, &doff);
			struct mock_alloc *as =
				find_alloc(s, req.src_devptr, (size_t)req.nbytes, &soff);
			if (!ad || !as) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL, 0u);
				break;
			}
			memmove(ad->buf + doff, as->buf + soff, (size_t)req.nbytes);
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		}
		case MACNV_OP_CUDA_MEMSET: {
			struct macnv_cuda_memset_req req;
			memcpy(&req, payload, sizeof(req));
			size_t off = 0;
			struct mock_alloc *a =
				find_alloc(s, req.dst_devptr, (size_t)req.nbytes, &off);
			if (!a) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_EINVAL, NULL, 0u);
				break;
			}
			memset(a->buf + off, (int)(req.value & 0xffu), (size_t)req.nbytes);
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		}
		case MACNV_OP_CUDA_MODULE_LOAD: {
			s->module_load_calls++;
			struct macnv_cuda_module_load_req req;
			memcpy(&req, payload, sizeof(req));
			const uint8_t *elf = payload + sizeof(req);
			if (req.nbytes >= 8u)
				s->last_loaded_marker = elf[7];
			uint64_t mod_id = s->next_handle++;
			register_cubin_kernels_in_mock(s, mod_id, elf, (size_t)req.nbytes);
			struct macnv_cuda_handle_resp resp = {.handle = mod_id};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_MODULE_UNLOAD: {
			s->module_unload_calls++;
			struct macnv_cuda_handle_req req;
			memcpy(&req, payload, sizeof(req));
			size_t w = 0u;
			for (size_t i = 0; i < s->nkernels; ++i) {
				if (s->kernels[i].module_id != req.handle)
					s->kernels[w++] = s->kernels[i];
			}
			s->nkernels = w;
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		}
		case MACNV_OP_CUDA_GET_KERNEL: {
			struct macnv_cuda_get_kernel_req req;
			memcpy(&req, payload, sizeof(req));
			char kname[512];
			size_t nlen = req.name_len < sizeof(kname) - 1u ? req.name_len
			                                                : sizeof(kname) - 1u;
			memcpy(kname, payload + sizeof(req), nlen);
			kname[nlen] = '\0';

			uint64_t found_kid = 0u;
			for (size_t i = 0; i < s->nkernels; ++i) {
				if (s->kernels[i].module_id == req.module_id &&
				    strcmp(s->kernels[i].name, kname) == 0) {
					found_kid = s->kernels[i].kernel_id;
					break;
				}
			}
			if (found_kid == 0u) {
				send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_ENOENT, NULL, 0u);
				break;
			}

			struct macnv_cuda_get_kernel_resp resp;
			memset(&resp, 0, sizeof(resp));
			resp.kernel_id = found_kid;
			resp.num_params = 3u;
			resp.param_base = 0x160u;
			resp.static_smem = 1024u;
			resp.regs = 32u;
			resp.max_threads = 512u;
			resp.params[0].offset = 0u;
			resp.params[0].size = 8u;
			resp.params[1].offset = 8u;
			resp.params[1].size = 4u;
			resp.params[2].offset = 12u;
			resp.params[2].size = 4u;
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_GET_GLOBAL: {
			struct macnv_cuda_get_global_resp resp = {
				.devptr = s->global_devptr,
				.nbytes = sizeof(s->global_buf),
			};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_LAUNCH: {
			assert((hdr.flags & MACNV_FLAG_NOREPLY) != 0u);
			memcpy(&s->last_launch, payload, sizeof(s->last_launch));
			s->last_launch_params_len = s->last_launch.params_len;
			if (s->last_launch_params_len <= sizeof(s->last_launch_params))
				memcpy(s->last_launch_params, payload + sizeof(s->last_launch),
				       s->last_launch_params_len);
			s->launch_calls++;
			if (s->last_launch.kernel_id == COPY2D_KID) {
				s->copy2d_launch_calls++;
				exec_mock_copy2d(s, payload + sizeof(s->last_launch),
				                 s->last_launch.params_len);
			}
			break;
		}
		case MACNV_OP_CUDA_STREAM_DESTROY:
		case MACNV_OP_CUDA_STREAM_SYNC:
		case MACNV_OP_CUDA_STREAM_WAIT_EVENT:
		case MACNV_OP_CUDA_EVENT_DESTROY:
		case MACNV_OP_CUDA_EVENT_RECORD:
		case MACNV_OP_CUDA_GRAPH_BEGIN:
		case MACNV_OP_CUDA_GRAPH_LAUNCH:
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		case MACNV_OP_CUDA_EVENT_SYNC:
			s->event_ready = true;
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		case MACNV_OP_CUDA_EVENT_QUERY: {
			struct macnv_cuda_event_query_resp resp = {
				.ready = s->event_ready ? 1u : 0u,
				.reserved = 0u,
			};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_EVENT_ELAPSED: {
			if (s->event_elapsed_status != 0) {
				send_reply(cfd, hdr.op, hdr.req_id, s->event_elapsed_status, NULL,
				           0u);
			} else {
				struct macnv_cuda_event_elapsed_resp resp = {
					.elapsed_ns = (uint64_t)s->event_elapsed_ns,
				};
				send_reply(cfd, hdr.op, hdr.req_id, 0, &resp,
				           (uint32_t)sizeof(resp));
			}
			break;
		}
		case MACNV_OP_CUDA_STREAM_CREATE:
		case MACNV_OP_CUDA_EVENT_CREATE:
		case MACNV_OP_CUDA_GRAPH_END: {
			struct macnv_cuda_handle_resp resp = {.handle = s->next_handle++};
			send_reply(cfd, hdr.op, hdr.req_id, 0, &resp, (uint32_t)sizeof(resp));
			break;
		}
		case MACNV_OP_CUDA_GRAPH_DESTROY:
			s->graph_destroy_calls++;
			send_reply(cfd, hdr.op, hdr.req_id, 0, NULL, 0u);
			break;
		default:
			send_reply(cfd, hdr.op, hdr.req_id, -MACNV_LX_ENOSYS, NULL, 0u);
			break;
		}
		pthread_mutex_unlock(&s->mu);
		free(payload);
	}

	close(cfd);
	return NULL;
}

static void start_mock_server(struct mock_server *s)
{
	memset(s, 0, sizeof(*s));
	pthread_mutex_init(&s->mu, NULL);
	s->next_devptr = 0x100000000ull;
	s->global_devptr = 0xCAFE0000ull;
	s->next_handle = 100ull;
	s->next_kernel_id = 0xBEEF0001ull;
	s->total_vram = 24ull * 1024ull * 1024ull * 1024ull;
	s->event_ready = true;

	snprintf(s->sock_path, sizeof(s->sock_path), "/tmp/test_macnv_libcudart_%d.sock",
	         (int)getpid());
	unlink(s->sock_path);

	s->listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
	assert(s->listen_fd >= 0);

	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", s->sock_path);
	assert(bind(s->listen_fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
	assert(listen(s->listen_fd, 4) == 0);

	assert(setenv("MACNV_SOCKET", s->sock_path, 1) == 0);
	assert(pthread_create(&s->tid, NULL, mock_server_thread, s) == 0);
}

static void stop_mock_server(struct mock_server *s)
{
	close(s->listen_fd);
	unlink(s->sock_path);
	pthread_mutex_lock(&s->mu);
	for (size_t i = 0; i < MAX_MOCK_ALLOCS; ++i) {
		if (s->allocs[i].in_use) {
			free(s->allocs[i].buf);
			s->allocs[i].buf = NULL;
			s->allocs[i].in_use = false;
		}
	}
	pthread_mutex_unlock(&s->mu);
	pthread_mutex_destroy(&s->mu);
}

/* ------------------------------------------------------------------------- */
/* Pure offline unit tests: fatbin, ELF cubin parser, demangling             */
/* ------------------------------------------------------------------------- */

static void test_fatbin_and_cubin_parser(void)
{
	const char *k80[] = {"kern_sm80"};
	const char *k86[] = {"kern_sm86", "extra_kernel"};
	const char *k90[] = {"kern_sm90"};

	struct test_buf c80 = build_synthetic_cubin(k80, 1u, 80u);
	struct test_buf c86 = build_synthetic_cubin(k86, 2u, 86u);
	struct test_buf c90 = build_synthetic_cubin(k90, 1u, 90u);
	const uint8_t *ptx = (const uint8_t *)".ptx";

	struct fatbin_rec_spec recs[4] = {
		{.kind = 1u, .arch = 80u, .flags = 0u, .payload = ptx, .payload_len = 4u},
		{.kind = 2u, .arch = 80u, .flags = 0u, .payload = c80.data, .payload_len = c80.len},
		{.kind = 2u, .arch = 86u, .flags = 0u, .payload = c86.data, .payload_len = c86.len},
		{.kind = 2u, .arch = 90u, .flags = 0u, .payload = c90.data, .payload_len = c90.len},
	};
	struct test_buf fat = build_fatbin_container(recs, 4u);
	struct test_fat_wrapper wrap = {
		.magic = 0x466243b1u,
		.version = 1u,
		.data = fat.data,
		.filename = NULL,
	};

	const void *out = NULL;
	size_t out_len = 0u;

	/* Exact match */
	assert(macnv_fatbin_extract_cubin(&wrap, 86u, &out, &out_len) == 0);
	assert(out_len == c86.len && ((const uint8_t *)out)[7] == 86u);

	/* Compatible same-major fallback: sm_89 -> sm_86 */
	assert(macnv_fatbin_extract_cubin(&wrap, 89u, &out, &out_len) == 0);
	assert(out_len == c86.len && ((const uint8_t *)out)[7] == 86u);

	/* Incompatible sm_75 on multi-arch [80, 86, 90] -> -ENOENT */
	assert(macnv_fatbin_extract_cubin(&wrap, 75u, &out, &out_len) == -ENOENT);

	/* Single-arch fallback when target_sm == 0 or different sm */
	struct fatbin_rec_spec single_rec[1] = {
		{.kind = 2u, .arch = 86u, .flags = 0u, .payload = c86.data, .payload_len = c86.len},
	};
	struct test_buf single_fat = build_fatbin_container(single_rec, 1u);
	struct test_fat_wrapper swrap = {
		.magic = 0x466243b1u, .version = 1u, .data = single_fat.data, .filename = NULL};
	assert(macnv_fatbin_extract_cubin(&swrap, 0u, &out, &out_len) == 0);
	assert(out_len == c86.len);
	assert(macnv_fatbin_extract_cubin(&swrap, 120u, &out, &out_len) == 0);
	assert(out_len == c86.len);

	/* Compressed record rejection (LZ4 = 0x2000, ZSTD = 0x8000) */
	struct fatbin_rec_spec comp_rec[1] = {single_rec[0]};
	comp_rec[0].flags = 0x2000u;
	struct test_buf comp_fat = build_fatbin_container(comp_rec, 1u);
	assert(macnv_fatbin_extract_cubin(comp_fat.data, 86u, &out, &out_len) == -ENOTSUP);

	/* ELF64 .text.<kernel> enumeration & bounds checking */
	char **names = NULL;
	size_t count = 0u;
	assert(macnv_cubin_list_kernels(c86.data, c86.len, &names, &count) == 0);
	assert(count == 2u);
	assert(strcmp(names[0], "kern_sm86") == 0);
	assert(strcmp(names[1], "extra_kernel") == 0);
	macnv_cubin_free_kernel_list(names, count);

	/* Truncated cubin must fail cleanly without OOB read */
	assert(macnv_cubin_list_kernels(c86.data, c86.len - 10u, &names, &count) == -EINVAL);
	assert(macnv_cubin_list_kernels(c86.data, 16u, &names, &count) == -EINVAL);

	free(comp_fat.data);
	free(single_fat.data);
	free(fat.data);
	free(c80.data);
	free(c86.data);
	free(c90.data);
}

static void test_demangle_and_canonical_matching(void)
{
	char *cands[] = {
		"plain_kernel",
		"_Z6simplei",
		"_ZL10static_fn_b",
		"_Z9add_itemsPlm",
		"_Z3bazILl128EEvv",
		"_Z3quxILm3EEvv",
		"_ZN32_INTERNAL_1a2b3c4d_foo_cu_9988776helperEv",
	};
	size_t ncands = sizeof(cands) / sizeof(cands[0]);

	/* Exact match */
	assert(strcmp(macnv_match_kernel_name("plain_kernel", cands, ncands), "plain_kernel") == 0);

	/* _ZL -> _Z toggle */
	assert(strcmp(macnv_match_kernel_name("_ZL6simplei", cands, ncands), "_Z6simplei") == 0);

	/* _Z -> _ZL toggle */
	assert(strcmp(macnv_match_kernel_name("_Z10static_fn_b", cands, ncands),
	              "_ZL10static_fn_b") == 0);

	/* long long / unsigned long long -> long / unsigned long */
	assert(strcmp(macnv_match_kernel_name("_Z9add_itemsPxy", cands, ncands),
	              "_Z9add_itemsPlm") == 0);

	/* Integer literal suffixes ll / ull -> l / ul */
	assert(strcmp(macnv_match_kernel_name("_Z3bazILx128EEvv", cands, ncands),
	              "_Z3bazILl128EEvv") == 0);
	assert(strcmp(macnv_match_kernel_name("_Z3quxILy3EEvv", cands, ncands), "_Z3quxILm3EEvv") ==
	       0);

	/* _INTERNAL_<hex>_...:: collapsing */
	assert(strcmp(macnv_match_kernel_name("_Z6helperv", cands, ncands),
	              "_ZN32_INTERNAL_1a2b3c4d_foo_cu_9988776helperEv") == 0);

	/* Non-existent kernel returns NULL */
	assert(macnv_match_kernel_name("_Z12doesNotExistv", cands, ncands) == NULL);
}

/* ------------------------------------------------------------------------- */
/* Deferred registration + launches + symbols                                */
/* ------------------------------------------------------------------------- */

static int host_stub_exact = 0;
static int host_stub_zl = 0;
static int host_stub_canon = 0;
static int host_stub_classic = 0;
static int host_stub_ex = 0;
static int host_stub_unreg = 0;
static int host_var_global = 0;

static void test_deferred_registration_and_launches(struct mock_server *s)
{
	/* Device cubin uses _Z names with long/long-style mangling */
	const char *knames[] = {
		"exact_kern", "_Z6zltesti", "_Z9canon_addPl", "_Z12classic_kernPii", "_Z7ex_kerni",
	};
	struct test_buf cubin86 = build_synthetic_cubin(knames, 5u, 86u);
	struct test_buf cubin75 = build_synthetic_cubin(knames, 1u, 75u);

	/* kind, arch, flags, payload, payload_len */
	struct fatbin_rec_spec recs[2] = {
		{2u, 75u, 0u, cubin75.data, cubin75.len},
		{2u, 86u, 0u, cubin86.data, cubin86.len},
	};
	struct test_buf fat = build_fatbin_container(recs, 2u);
	struct test_fat_wrapper wrap = {
		.magic = 0x466243b1u, .version = 1u, .data = fat.data, .filename = NULL};

	/* Static-constructor-style registration MUST NOT trigger cuInit or module load */
	void **fb_handle = __cudaRegisterFatBinary(&wrap);
	assert(fb_handle != NULL);
	__cudaRegisterFunction(fb_handle, (const char *)&host_stub_exact, NULL, "exact_kern", -1,
	                       NULL, NULL, NULL, NULL, NULL);
	__cudaRegisterFunction(fb_handle, (const char *)&host_stub_zl, NULL, "_ZL6zltesti", -1,
	                       NULL, NULL, NULL, NULL, NULL);
	__cudaRegisterFunction(fb_handle, (const char *)&host_stub_canon, NULL, "_Z9canon_addPx",
	                       -1, NULL, NULL, NULL, NULL, NULL);
	__cudaRegisterFunction(fb_handle, (const char *)&host_stub_classic, NULL,
	                       "_Z12classic_kernPii", -1, NULL, NULL, NULL, NULL, NULL);
	__cudaRegisterFunction(fb_handle, (const char *)&host_stub_ex, NULL, "_Z7ex_kerni", -1,
	                       NULL, NULL, NULL, NULL, NULL);
	__cudaRegisterVar(fb_handle, (char *)&host_var_global, NULL, "g_const_sym", 0, 256u, 1, 0);
	__cudaRegisterFatBinaryEnd(fb_handle);

	pthread_mutex_lock(&s->mu);
	assert(s->info_calls == 0u);
	assert(s->module_load_calls == 0u);
	pthread_mutex_unlock(&s->mu);

	/* First runtime call triggers lazy init, still no module load */
	int dev_count = 0;
	assert(cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count == 1);
	pthread_mutex_lock(&s->mu);
	assert(s->info_calls == 1u);
	assert(s->module_load_calls == 0u);
	pthread_mutex_unlock(&s->mu);

	/* First launch triggers lazy module load (picks sm_86 cubin for sm_89 device!) */
	uint64_t arg_ptr = 0x100020000ull;
	uint32_t arg_n = 1024u;
	float arg_alpha = 1.5f;
	void *kparams[3] = {&arg_ptr, &arg_n, &arg_alpha};

	assert(cudaLaunchKernel(&host_stub_exact, (dim3){4, 1, 1}, (dim3){128, 1, 1}, kparams, 0u,
	                        NULL) == cudaSuccess);
	assert(cudaDeviceSynchronize() == cudaSuccess);

	pthread_mutex_lock(&s->mu);
	assert(s->module_load_calls == 1u);
	assert(s->last_loaded_marker == 86u);
	assert(s->launch_calls == 1u);
	assert(s->last_launch.gx == 4u && s->last_launch.bx == 128u);
	assert(s->last_launch_params_len == 16u);
	pthread_mutex_unlock(&s->mu);

	/* Launch via _ZL -> _Z toggle and via canonical demangler (_Z9canon_addPx -> Pl) */
	assert(cudaLaunchKernel(&host_stub_zl, (dim3){2, 1, 1}, (dim3){64, 1, 1}, kparams, 0u,
	                        cudaStreamLegacy) == cudaSuccess);
	assert(cudaLaunchKernel(&host_stub_canon, (dim3){3, 1, 1}, (dim3){64, 1, 1}, kparams, 0u,
	                        cudaStreamPerThread) == cudaSuccess);
	assert(cudaDeviceSynchronize() == cudaSuccess);

	/* __cudaPushCallConfiguration / __cudaPopCallConfiguration flow */
	assert(__cudaPushCallConfiguration((dim3){5, 2, 1}, (dim3){32, 1, 1}, 256u, NULL) == 0u);
	dim3 pop_g = {0, 0, 0}, pop_b = {0, 0, 0};
	size_t pop_smem = 0u;
	cudaStream_t pop_st = (cudaStream_t)(uintptr_t)0xdeadbeefu;
	assert(__cudaPopCallConfiguration(&pop_g, &pop_b, &pop_smem, &pop_st) == cudaSuccess);
	assert(pop_g.x == 5u && pop_g.y == 2u && pop_b.x == 32u && pop_smem == 256u &&
	       pop_st == NULL);
	assert(__cudaPopCallConfiguration(&pop_g, &pop_b, &pop_smem, &pop_st) ==
	       cudaErrorInvalidConfiguration);
	assert(cudaGetLastError() == cudaErrorInvalidConfiguration);

	/* Classic ABI: cudaConfigureCall + cudaSetupArgument + cudaLaunch */
	assert(cudaConfigureCall((dim3){7, 1, 1}, (dim3){256, 1, 1}, 512u, NULL) == cudaSuccess);
	uint64_t c_ptr = 0x200030000ull;
	uint32_t c_cnt = 99u;
	assert(cudaSetupArgument(&c_ptr, sizeof(c_ptr), 0u) == cudaSuccess);
	assert(cudaSetupArgument(&c_cnt, sizeof(c_cnt), 8u) == cudaSuccess);
	assert(cudaLaunch(&host_stub_classic) == cudaSuccess);
	assert(cudaDeviceSynchronize() == cudaSuccess);

	pthread_mutex_lock(&s->mu);
	assert(s->last_launch.gx == 7u && s->last_launch.bx == 256u &&
	       s->last_launch.dyn_smem == 512u);
	assert(s->last_launch_params_len == 12u);
	uint64_t got_cptr = 0u;
	uint32_t got_ccnt = 0u;
	memcpy(&got_cptr, s->last_launch_params + 0u, 8u);
	memcpy(&got_ccnt, s->last_launch_params + 8u, 4u);
	assert(got_cptr == c_ptr && got_ccnt == c_cnt);
	pthread_mutex_unlock(&s->mu);

	/* cudaLaunchKernelExC */
	cudaLaunchConfig_t lcfg = {
		.gridDim = {8, 1, 1},
		.blockDim = {64, 1, 1},
		.dynamicSmemBytes = 128u,
		.stream = NULL,
		.attrs = NULL,
		.numAttrs = 0u,
	};
	assert(cudaLaunchKernelExC(&lcfg, &host_stub_ex, kparams) == cudaSuccess);
	assert(cudaDeviceSynchronize() == cudaSuccess);

	/* Unregistered kernel -> cudaErrorInvalidDeviceFunction */
	assert(cudaLaunchKernel(&host_stub_unreg, (dim3){1, 1, 1}, (dim3){1, 1, 1}, NULL, 0u,
	                        NULL) == cudaErrorInvalidDeviceFunction);
	assert(cudaGetLastError() == cudaErrorInvalidDeviceFunction);

	/* Device symbol copy: cudaMemcpyToSymbol / Async / FromSymbol */
	uint32_t sym_in[8] = {10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u};
	uint32_t sym_out[8] = {0};
	assert(cudaMemcpyToSymbol(&host_var_global, sym_in, sizeof(sym_in), 16u,
	                          cudaMemcpyHostToDevice) == cudaSuccess);
	assert(cudaMemcpyFromSymbol(sym_out, &host_var_global, sizeof(sym_out), 16u,
	                            cudaMemcpyDeviceToHost) == cudaSuccess);
	assert(memcmp(sym_in, sym_out, sizeof(sym_in)) == 0);

	uint32_t sym_async = 0xDEADBEEFu;
	assert(cudaMemcpyToSymbolAsync(&host_var_global, &sym_async, sizeof(sym_async), 0u,
	                               cudaMemcpyHostToDevice, NULL) == cudaSuccess);
	assert(cudaDeviceSynchronize() == cudaSuccess);
	uint32_t sym_async_out = 0u;
	assert(cudaMemcpyFromSymbol(&sym_async_out, &host_var_global, sizeof(sym_async_out), 0u,
	                            cudaMemcpyDeviceToHost) == cudaSuccess);
	assert(sym_async_out == sym_async);

	/* Attributes & occupancy */
	cudaFuncAttributes fattr;
	assert(cudaFuncGetAttributes(&fattr, &host_stub_exact) == cudaSuccess);
	assert(fattr.numRegs == 32 && fattr.sharedSizeBytes == 1024u &&
	       fattr.maxThreadsPerBlock == 512);
	assert(cudaFuncSetAttribute(&host_stub_exact, cudaFuncAttributeMaxDynamicSharedMemorySize,
	                            32768) == cudaSuccess);
	assert(cudaFuncGetAttributes(&fattr, &host_stub_exact) == cudaSuccess);
	assert(fattr.maxDynamicSharedSizeBytes == 32768);

	int blocks = 0;
	assert(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, &host_stub_exact, 256, 0u) ==
	               cudaSuccess &&
	       blocks >= 1);
	assert(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&blocks, &host_stub_exact,
	                                                              256, 0u, 0u) == cudaSuccess &&
	       blocks >= 1);

	/* Unregister fatbin unloads module and invalidates its functions */
	__cudaUnregisterFatBinary(fb_handle);
	assert(cudaLaunchKernel(&host_stub_exact, (dim3){1, 1, 1}, (dim3){1, 1, 1}, kparams, 0u,
	                        NULL) == cudaErrorInvalidDeviceFunction);
	assert(cudaGetLastError() == cudaErrorInvalidDeviceFunction);

	free(fat.data);
	free(cubin86.data);
	free(cubin75.data);
}

/* ------------------------------------------------------------------------- */
/* Memory, Memset, Memcpy2D (contiguous, row-wise fallback, copy2d cubin)    */
/* ------------------------------------------------------------------------- */

static void test_memory_and_memcpy2d(struct mock_server *s)
{
	size_t free_b0 = 0u, total_b0 = 0u;
	assert(cudaMemGetInfo(&free_b0, &total_b0) == cudaSuccess);
	assert(total_b0 == s->total_vram && free_b0 <= total_b0);

	void *d_a = NULL, *d_b = NULL, *d_zero = (void *)0x1234;
	assert(cudaMalloc(&d_zero, 0u) == cudaSuccess && d_zero == NULL);
	assert(cudaFree(NULL) == cudaSuccess);

	assert(cudaMalloc(&d_a, 4096u) == cudaSuccess && d_a != NULL);
	assert(cudaMalloc(&d_b, 4096u) == cudaSuccess && d_b != NULL);

	size_t free_b1 = 0u, total_b1 = 0u;
	assert(cudaMemGetInfo(&free_b1, &total_b1) == cudaSuccess);
	assert(free_b1 == free_b0 - 8192u);

	/* Host allocs & unsupported host registration */
	void *hp = NULL;
	assert(cudaMallocHost(&hp, 1024u) == cudaSuccess && hp != NULL);
	assert(cudaHostRegister(hp, 1024u, 0u) == cudaErrorNotSupported);
	assert(cudaGetLastError() == cudaErrorNotSupported);
	assert(cudaHostUnregister(hp) == cudaSuccess);
	void *dp_host = NULL;
	assert(cudaHostGetDevicePointer(&dp_host, hp, 0u) == cudaErrorNotSupported);
	assert(cudaGetLastError() == cudaErrorNotSupported);
	assert(cudaMallocManaged(&dp_host, 64u, 0u) == cudaErrorNotSupported);
	assert(cudaGetLastError() == cudaErrorNotSupported);

	/* Memset + MemcpyDefault (H2D, D2D, D2H, H2H) */
	assert(cudaMemset(d_a, 0x3Cu, 256u) == cudaSuccess);
	assert(cudaMemcpy(d_b, d_a, 256u, cudaMemcpyDefault) == cudaSuccess);
	uint8_t h_chk[256];
	assert(cudaMemcpy(h_chk, d_b, 256u, cudaMemcpyDefault) == cudaSuccess);
	for (size_t i = 0; i < 256u; ++i)
		assert(h_chk[i] == 0x3Cu);

	uint8_t h_dst[64];
	memset(h_dst, 0, sizeof(h_dst));
	assert(cudaMemcpy(h_dst, h_chk, 64u, cudaMemcpyDefault) == cudaSuccess);
	assert(h_dst[0] == 0x3Cu && h_dst[63] == 0x3Cu);

	/* Contiguous D2D fast-path -> single DTOD call */
	pthread_mutex_lock(&s->mu);
	s->dtod_calls = 0u;
	pthread_mutex_unlock(&s->mu);
	assert(cudaMemcpy2DAsync(d_b, 64u, d_a, 64u, 64u, 16u, cudaMemcpyDeviceToDevice, NULL) ==
	       cudaSuccess);
	assert(cudaDeviceSynchronize() == cudaSuccess);
	pthread_mutex_lock(&s->mu);
	assert(s->dtod_calls == 1u);
	pthread_mutex_unlock(&s->mu);

	/* Strided H2D -> D2D (row-wise fallback without copy2d cubin) -> Strided D2H */
	uint8_t h_src2d[8u * 32u];
	uint8_t h_out2d[8u * 48u];
	for (size_t r = 0; r < 8u; ++r) {
		for (size_t c = 0; c < 32u; ++c)
			h_src2d[r * 32u + c] = (uint8_t)(r * 31u + c + 1u);
	}
	assert(cudaMemset(d_a, 0u, 4096u) == cudaSuccess);
	assert(cudaMemset(d_b, 0u, 4096u) == cudaSuccess);
	assert(cudaMemcpy2D(d_a, 48u, h_src2d, 32u, 20u, 8u, cudaMemcpyHostToDevice) ==
	       cudaSuccess);

	pthread_mutex_lock(&s->mu);
	s->dtod_calls = 0u;
	pthread_mutex_unlock(&s->mu);
	assert(cudaMemcpy2DAsync(d_b, 64u, d_a, 48u, 20u, 8u, cudaMemcpyDeviceToDevice, NULL) ==
	       cudaSuccess);
	assert(cudaDeviceSynchronize() == cudaSuccess);
	pthread_mutex_lock(&s->mu);
	assert(s->dtod_calls == 8u); /* row-wise fallback when copy2d cubin absent */
	pthread_mutex_unlock(&s->mu);

	memset(h_out2d, 0, sizeof(h_out2d));
	assert(cudaMemcpy2D(h_out2d, 48u, d_b, 64u, 20u, 8u, cudaMemcpyDeviceToHost) ==
	       cudaSuccess);
	for (size_t r = 0; r < 8u; ++r) {
		assert(memcmp(h_out2d + r * 48u, h_src2d + r * 32u, 20u) == 0);
		assert(h_out2d[r * 48u + 20u] == 0u);
	}

	/* Now install a dynamic copy2d.sm_89.cubin in MACNV_KERNEL_DIR and reset device */
	char kdir[256];
	snprintf(kdir, sizeof(kdir), "/tmp/macnv_kdir_%d", (int)getpid());
	mkdir(kdir, 0755);
	char kpath[320];
	snprintf(kpath, sizeof(kpath), "%s/copy2d.sm_89.cubin", kdir);
	const char *c2d_names[] = {"tinycudart_copy2d"};
	struct test_buf c2d_cubin = build_synthetic_cubin(c2d_names, 1u, 89u);
	FILE *fp = fopen(kpath, "wb");
	assert(fp != NULL);
	assert(fwrite(c2d_cubin.data, 1u, c2d_cubin.len, fp) == c2d_cubin.len);
	fclose(fp);
	assert(setenv("MACNV_KERNEL_DIR", kdir, 1) == 0);

	assert(cudaDeviceReset() == cudaSuccess);
	assert(cudaMalloc(&d_a, 4096u) == cudaSuccess);
	assert(cudaMalloc(&d_b, 4096u) == cudaSuccess);

	/* Verify vec=16, vec=8, vec=4, vec=1 via copy2d kernel launch + byte check */
	const size_t widths[4] = {16u, 24u, 20u, 19u};
	const int32_t exp_vecs[4] = {16, 8, 4, 1};
	for (size_t wi = 0; wi < 4u; ++wi) {
		size_t w = widths[wi];
		size_t spitch = 32u;
		size_t dpitch = 48u;
		if (w == 24u) {
			spitch = 40u;
			dpitch = 56u;
		} else if (w == 20u) {
			spitch = 36u;
			dpitch = 52u;
		} else if (w == 19u) {
			spitch = 35u;
			dpitch = 51u;
		}
		uint8_t sbuf[6u * 64u];
		uint8_t dbuf[6u * 64u];
		for (size_t r = 0; r < 6u; ++r) {
			for (size_t c = 0; c < w; ++c)
				sbuf[r * spitch + c] = (uint8_t)(0x40u + r * 7u + c + wi);
		}
		assert(cudaMemcpy2D(d_a, spitch, sbuf, spitch, w, 6u, cudaMemcpyHostToDevice) ==
		       cudaSuccess);
		assert(cudaMemset(d_b, 0u, 4096u) == cudaSuccess);

		pthread_mutex_lock(&s->mu);
		s->copy2d_launch_calls = 0u;
		pthread_mutex_unlock(&s->mu);

		assert(cudaMemcpy2DAsync(d_b, dpitch, d_a, spitch, w, 6u, cudaMemcpyDeviceToDevice,
		                         NULL) == cudaSuccess);
		assert(cudaDeviceSynchronize() == cudaSuccess);

		pthread_mutex_lock(&s->mu);
		assert(s->copy2d_launch_calls == 1u);
		assert(s->last_launch_params_len == 52u);
		int32_t got_vec = (int32_t)rd32_t(s->last_launch_params + 48u);
		assert(got_vec == exp_vecs[wi]);
		pthread_mutex_unlock(&s->mu);

		memset(dbuf, 0, sizeof(dbuf));
		assert(cudaMemcpy2D(dbuf, dpitch, d_b, dpitch, w, 6u, cudaMemcpyDeviceToHost) ==
		       cudaSuccess);
		for (size_t r = 0; r < 6u; ++r)
			assert(memcmp(dbuf + r * dpitch, sbuf + r * spitch, w) == 0);
	}

	/* Verify chunking at > 65535 rows (70000 rows -> 2 kernel launches) */
	void *d_tall_s = NULL, *d_tall_d = NULL;
	assert(cudaMalloc(&d_tall_s, 70000u * 32u) == cudaSuccess);
	assert(cudaMalloc(&d_tall_d, 70000u * 32u) == cudaSuccess);
	pthread_mutex_lock(&s->mu);
	s->copy2d_launch_calls = 0u;
	pthread_mutex_unlock(&s->mu);
	assert(cudaMemcpy2DAsync(d_tall_d, 32u, d_tall_s, 32u, 16u, 70000u,
	                         cudaMemcpyDeviceToDevice, NULL) == cudaSuccess);
	assert(cudaDeviceSynchronize() == cudaSuccess);
	pthread_mutex_lock(&s->mu);
	assert(s->copy2d_launch_calls == 2u);
	assert(s->last_launch.gy == (70000u - 65535u));
	pthread_mutex_unlock(&s->mu);

	assert(cudaFree(d_tall_s) == cudaSuccess);
	assert(cudaFree(d_tall_d) == cudaSuccess);
	assert(cudaFree(d_a) == cudaSuccess);
	assert(cudaFree(d_b) == cudaSuccess);
	assert(cudaFreeHost(hp) == cudaSuccess);

	unlink(kpath);
	rmdir(kdir);
	unsetenv("MACNV_KERNEL_DIR");
	free(c2d_cubin.data);
}

/* ------------------------------------------------------------------------- */
/* Streams, Events, Graphs, Device Queries, Thread-local Errors              */
/* ------------------------------------------------------------------------- */

static void test_streams_events_graphs_device(struct mock_server *s)
{
	cudaStream_t st = NULL;
	assert(cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, 0) == cudaSuccess &&
	       st != NULL);
	assert(cudaStreamDestroy(NULL) == cudaErrorInvalidResourceHandle);
	assert(cudaGetLastError() == cudaErrorInvalidResourceHandle);

	cudaEvent_t ev1 = NULL, ev2 = NULL;
	assert(cudaEventCreate(&ev1) == cudaSuccess && ev1 != NULL);
	assert(cudaEventCreateWithFlags(&ev2, cudaEventDisableTiming) == cudaSuccess &&
	       ev2 != NULL);

	pthread_mutex_lock(&s->mu);
	s->event_ready = false;
	pthread_mutex_unlock(&s->mu);

	assert(cudaEventRecord(ev1, st) == cudaSuccess);
	assert(cudaEventQuery(ev1) == cudaErrorNotReady);
	assert(cudaStreamQuery(st) == cudaErrorNotReady);
	assert(cudaStreamWaitEvent(st, ev1, 0u) == cudaSuccess);
	assert(cudaEventSynchronize(ev1) == cudaSuccess);
	assert(cudaEventQuery(ev1) == cudaSuccess);
	assert(cudaStreamQuery(st) == cudaSuccess);
	/* cudaErrorNotReady from cudaEventQuery/cudaStreamQuery must not poison cudaGetLastError */
	assert(cudaGetLastError() == cudaSuccess);

	/* Elapsed time: positive, negative, not-ready, disabled/invalid */
	float ms = 0.0f;
	pthread_mutex_lock(&s->mu);
	s->event_elapsed_status = 0;
	s->event_elapsed_ns = 3500000; /* 3.5 ms */
	pthread_mutex_unlock(&s->mu);
	assert(cudaEventElapsedTime(&ms, ev1, ev2) == cudaSuccess);
	assert(ms > 3.49f && ms < 3.51f);

	pthread_mutex_lock(&s->mu);
	s->event_elapsed_ns = -1500000; /* -1.5 ms */
	pthread_mutex_unlock(&s->mu);
	assert(cudaEventElapsedTime(&ms, ev2, ev1) == cudaSuccess);
	assert(ms < -1.49f && ms > -1.51f);

	pthread_mutex_lock(&s->mu);
	s->event_elapsed_status = -MACNV_LX_EAGAIN;
	pthread_mutex_unlock(&s->mu);
	assert(cudaEventElapsedTime(&ms, ev1, ev2) == cudaErrorNotReady);

	pthread_mutex_lock(&s->mu);
	s->event_elapsed_status = -MACNV_LX_EBADF;
	pthread_mutex_unlock(&s->mu);
	assert(cudaEventElapsedTime(&ms, ev1, ev2) == cudaErrorInvalidResourceHandle);

	pthread_mutex_lock(&s->mu);
	s->event_elapsed_status = 0;
	pthread_mutex_unlock(&s->mu);
	assert(cudaGetLastError() == cudaErrorInvalidResourceHandle);

	/* Graphs */
	cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
	unsigned long long cid = 123ull;
	assert(cudaStreamIsCapturing(st, &cap) == cudaSuccess &&
	       cap == cudaStreamCaptureStatusNone);
	assert(cudaStreamBeginCapture(NULL, cudaStreamCaptureModeGlobal) ==
	       cudaErrorStreamCaptureUnsupported);
	assert(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess);
	assert(cudaStreamGetCaptureInfo(st, &cap, &cid) == cudaSuccess &&
	       cap == cudaStreamCaptureStatusActive && cid != 0ull);
	const cudaGraphNode_t *deps = NULL;
	size_t ndeps = 99u;
	cudaGraph_t cg = NULL;
	assert(cudaStreamGetCaptureInfo_v2(st, &cap, &cid, &cg, &deps, &ndeps) == cudaSuccess &&
	       cap == cudaStreamCaptureStatusActive && ndeps == 0u);
	assert(cudaStreamQuery(st) == cudaErrorStreamCaptureUnsupported);

	cudaGraph_t g = NULL;
	cudaGraphExec_t ge = NULL;
	assert(cudaStreamEndCapture(st, &g) == cudaSuccess && g != NULL);
	assert(cudaGraphInstantiateWithFlags(&ge, g, 0ull) == cudaSuccess && ge != NULL);
	assert(cudaGraphLaunch(ge, st) == cudaSuccess);
	assert(cudaStreamSynchronize(st) == cudaSuccess);

	cudaGraphExecUpdateResult ures = cudaGraphExecUpdateSuccess;
	assert(cudaGraphExecUpdate(ge, g, NULL, &ures) == cudaErrorNotSupported);
	assert(ures == cudaGraphExecUpdateErrorNotSupported);

	assert(cudaGraphDestroy(g) == cudaSuccess);
	assert(cudaGraphExecDestroy(ge) == cudaSuccess);
	pthread_mutex_lock(&s->mu);
	assert(s->graph_destroy_calls == 1u);
	pthread_mutex_unlock(&s->mu);

	assert(cudaEventDestroy(ev1) == cudaSuccess);
	assert(cudaEventDestroy(ev2) == cudaSuccess);
	assert(cudaStreamDestroy(st) == cudaSuccess);

	/* Device attributes, properties, versions */
	int dev = -1, ver = 0, attr = 0;
	assert(cudaGetDevice(&dev) == cudaSuccess && dev == 0);
	assert(cudaSetDevice(1) == cudaErrorInvalidDevice);
	assert(cudaSetDevice(0) == cudaSuccess);
	assert(cudaDriverGetVersion(&ver) == cudaSuccess && ver >= 12000);
	assert(cudaRuntimeGetVersion(&ver) == cudaSuccess && ver >= 12000);
	assert(cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
	       attr == 8);
	assert(cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess &&
	       attr == 9);
	assert(cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess &&
	       attr == 128);
	assert(cudaDeviceGetAttribute(&attr, cudaDevAttrMaxBlocksPerMultiprocessor, 0) ==
	               cudaSuccess &&
	       attr == 32);

	cudaDeviceProp prop;
	assert(cudaGetDeviceProperties_v2(&prop, 0) == cudaSuccess);
	assert(strcmp(prop.name, "Mock RTX 4090") == 0);
	assert(prop.major == 8 && prop.minor == 9 && prop.multiProcessorCount == 128);
	assert(prop.totalGlobalMem == s->total_vram);

	char bus[32];
	assert(cudaDeviceGetPCIBusId(bus, (int)sizeof(bus), 0) == cudaSuccess && strlen(bus) > 0);
	int dev_by_pci = -1;
	assert(cudaDeviceGetByPCIBusId(&dev_by_pci, bus) == cudaSuccess && dev_by_pci == 0);
	assert(cudaDeviceGetByPCIBusId(&dev_by_pci, "0000:02:00.0") == cudaErrorInvalidDevice);
	assert(cudaDeviceGetByPCIBusId(&dev_by_pci, "invalid") == cudaErrorInvalidValue);
	assert(cudaDeviceGetByPCIBusId(NULL, bus) == cudaErrorInvalidValue);
	/* Preserve expected TLS last-error state for test_tls_error_state(). */
	assert(cudaSetDevice(5) == cudaErrorInvalidDevice);
	int peer = -1;
	assert(cudaDeviceCanAccessPeer(&peer, 0, 0) == cudaSuccess && peer == 0);
}

static void *tls_error_worker(void *arg)
{
	(void)arg;
	assert(cudaPeekAtLastError() == cudaSuccess);
	assert(cudaSetDevice(5) == cudaErrorInvalidDevice);
	assert(cudaPeekAtLastError() == cudaErrorInvalidDevice);
	assert(cudaGetLastError() == cudaErrorInvalidDevice);
	assert(cudaPeekAtLastError() == cudaSuccess);
	return NULL;
}

static void test_tls_error_state(void)
{
	assert(cudaGetLastError() == cudaErrorInvalidDevice); /* from earlier test_streams_... */
	assert(cudaPeekAtLastError() == cudaSuccess);

	assert(cudaMalloc(NULL, 16u) == cudaErrorInvalidValue);
	assert(cudaPeekAtLastError() == cudaErrorInvalidValue);

	/* Spawn worker thread while main thread has pending cudaErrorInvalidValue */
	pthread_t t;
	assert(pthread_create(&t, NULL, tls_error_worker, NULL) == 0);
	pthread_join(t, NULL);

	/* Main thread's TLS error must be untouched */
	assert(cudaPeekAtLastError() == cudaErrorInvalidValue);
	assert(cudaGetLastError() == cudaErrorInvalidValue);
	assert(cudaGetLastError() == cudaSuccess);

	assert(strcmp(cudaGetErrorName(cudaErrorNotReady), "cudaErrorNotReady") == 0);
	assert(strcmp(cudaGetErrorString(cudaSuccess), "no error") == 0);
}

int main(void)
{
	test_fatbin_and_cubin_parser();
	test_demangle_and_canonical_matching();

	struct mock_server srv;
	start_mock_server(&srv);

	test_deferred_registration_and_launches(&srv);
	test_memory_and_memcpy2d(&srv);
	test_streams_events_graphs_device(&srv);
	test_tls_error_state();

	assert(cudaDeviceReset() == cudaSuccess);
	stop_mock_server(&srv);
	printf("test_macnv_libcudart: PASS\n");
	return 0;
}
