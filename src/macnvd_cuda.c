/*
 * macnv: macnvd_cuda.c
 *
 * NVIDIA / libtinynv daemon backend for the macnv Wire v2 CUDA opcodes (0x100..0x11A), per-client
 * isolated resource tables, NOREPLY async error latching, telemetry and read-only power queries.
 *
 * Every resource a client can name (modules, kernels, streams, events, graphs) is an opaque
 * 64-bit id that is unique across the whole device and resolved only in the owning client's
 * table, so one client can never address another client's objects. Device pointers are GPU
 * virtual addresses; every copy and memset is range-checked against the client's own allocations
 * (and the module globals it resolved). Driver handles never reach the wire.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnvd_cuda.h"
#include "macnvd_power.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MACNV_CUDA_MAX_KERNEL_NAME_LEN 4096u
#define MACNV_CUDA_MAX_LAUNCH_PARAMS (64u * 1024u)
#define MACNV_TELEMETRY_VERSION 1u

/* ------------------------------------------------------------------------- */
/* Types                                                                     */
/* ------------------------------------------------------------------------- */

/* One owned object. Meaning of the fields per table is listed on struct macnv_client. */
struct hrec {
	uint64_t id;
	void *drv;
	uint64_t aux;
	uint64_t aux2;
};

struct htab {
	struct hrec *recs;
	size_t n;
	size_t cap;
};

struct macnv_client {
	struct macnvd_cuda_device *dev;
	uint64_t client_id;   /* device-unique, never 0: the owner of this client's pinned slabs */
	void *default_stream; /* created on first use of stream id 0 */
	int32_t latched_err;  /* first failed NOREPLY op, delivered at the next sync point */

	struct htab allocs;  /* id = devptr, aux = nbytes */
	struct htab globals; /* id = devptr, aux = nbytes, aux2 = module id (no driver resource) */
	struct htab modules; /* id = module id, drv = driver module */
	struct htab kernels; /* id = kernel id, drv = driver kernel, aux = module id */
	struct htab streams; /* id = stream id, drv = driver stream */
	struct htab events;  /* id = event id, drv = driver event */
	struct htab graphs;  /* id = graph id, drv = driver graph, aux = capture stream id */
	struct htab slabs;   /* id = handle, drv = driver handle, aux = devptr, aux2 = alloc_size */
	uint32_t sent_slab_mask;
};

struct macnvd_cuda_device {
	const struct macnvd_ops *ops;
	pthread_mutex_t lock;
	struct macnv_cuda_info_resp info;
	char chip_name[64];
	void *internal_stream; /* owns graph teardown when a graph's stream is gone */
	struct macnv_client *capture_client;
	uint64_t capture_stream_id;
	uint64_t next_id; /* device-wide: ids never repeat across clients */
	uint32_t nclients;
	uint64_t start_ms;
	struct macnvd_power *power;
};

union rbuf {
	struct macnv_cuda_info_resp info;
	struct macnv_cuda_mem_info_resp mem_info;
	struct macnv_cuda_malloc_resp malloc_resp;
	struct macnv_cuda_handle_resp handle;
	struct macnv_cuda_get_kernel_resp kernel;
	struct macnv_cuda_get_global_resp global;
	struct macnv_cuda_event_query_resp query;
	struct macnv_cuda_event_elapsed_resp elapsed;
};

/* One request being served, under the device lock. */
struct req {
	struct macnvd_cuda_device *dev;
	struct macnv_client *c;
	const struct macnvd_ops *ops;
	const struct macnv_msg_hdr *hdr;
	const uint8_t *in;
	uint32_t in_len;
	union rbuf buf;
	const void *out;
	uint32_t out_len;
	void *out_heap; /* owned by the caller of dispatch() when non-NULL */
};

/* ------------------------------------------------------------------------- */
/* Handle tables                                                             */
/* ------------------------------------------------------------------------- */

static int tab_reserve(struct htab *t)
{
	size_t cap;
	void *p;

	if (t->n < t->cap)
		return 0;
	cap = t->cap ? t->cap * 2u : 8u;
	if (cap > SIZE_MAX / sizeof(*t->recs))
		return -MACNV_LX_ENOMEM;
	p = realloc(t->recs, cap * sizeof(*t->recs));
	if (!p)
		return -MACNV_LX_ENOMEM;
	t->recs = p;
	t->cap = cap;
	return 0;
}

/* Caller reserved room with tab_reserve(). */
static void tab_push(struct htab *t, uint64_t id, void *drv, uint64_t aux, uint64_t aux2)
{
	t->recs[t->n++] = (struct hrec){.id = id, .drv = drv, .aux = aux, .aux2 = aux2};
}

static struct hrec *tab_find(const struct htab *t, uint64_t id)
{
	for (size_t i = 0; i < t->n; i++) {
		if (t->recs[i].id == id)
			return &t->recs[i];
	}
	return NULL;
}

static void tab_del(struct htab *t, struct hrec *rec)
{
	*rec = t->recs[--t->n];
}

static bool tab_span_contains(const struct htab *t, uint64_t addr, uint64_t span)
{
	for (size_t i = 0; i < t->n; i++) {
		uint64_t base = t->recs[i].id;
		uint64_t len = t->recs[i].aux;

		if (addr >= base && addr - base <= len && span <= len - (addr - base))
			return true;
	}
	return false;
}

static bool slab_span_contains(const struct htab *t, uint64_t addr, uint64_t span)
{
	for (size_t i = 0; i < t->n; i++) {
		uint64_t base = t->recs[i].aux;
		uint64_t len = t->recs[i].aux2;

		if (base != 0 && addr >= base && addr - base <= len && span <= len - (addr - base))
			return true;
	}
	return false;
}

static bool client_owns_span(const struct macnv_client *c, uint64_t addr, uint64_t span)
{
	if (span == 0)
		return true;
	return tab_span_contains(&c->allocs, addr, span) ||
	       tab_span_contains(&c->globals, addr, span) ||
	       slab_span_contains(&c->slabs, addr, span);
}

/* Drop every kernel and global that belongs to a module. */
static void purge_module(struct macnv_client *c, uint64_t module_id)
{
	const struct macnvd_ops *ops = c->dev->ops;
	size_t w = 0;

	for (size_t i = 0; i < c->kernels.n; i++) {
		if (c->kernels.recs[i].aux == module_id) {
			if (ops->kernel_release && c->kernels.recs[i].drv)
				ops->kernel_release(ops->ctx, c->kernels.recs[i].drv);
		} else {
			c->kernels.recs[w++] = c->kernels.recs[i];
		}
	}
	c->kernels.n = w;

	w = 0;
	for (size_t i = 0; i < c->globals.n; i++) {
		if (c->globals.recs[i].aux2 != module_id)
			c->globals.recs[w++] = c->globals.recs[i];
	}
	c->globals.n = w;
}

/* Stream id 0 is the client's default stream, created on first use. */
static int resolve_stream(struct req *r, uint64_t id, void **out)
{
	struct macnv_client *c = r->c;

	if (id == 0) {
		if (!c->default_stream) {
			int rc = r->ops->stream_create(r->ops->ctx, 0, &c->default_stream);

			if (rc != 0) {
				c->default_stream = NULL;
				return rc;
			}
		}
		*out = c->default_stream;
		return 0;
	}
	struct hrec *s = tab_find(&c->streams, id);

	if (!s)
		return -MACNV_LX_EINVAL;
	*out = s->drv;
	return 0;
}

static int resolve_event(struct req *r, uint64_t id, void **out)
{
	struct hrec *e = tab_find(&r->c->events, id);

	if (!e)
		return -MACNV_LX_EINVAL;
	*out = e->drv;
	return 0;
}

/*
 * Sync points report an error latched by an earlier failed NOREPLY op instead of their own
 * outcome (first error wins) and clear the latch. NOREPLY requests never consume it.
 */
static int take_latch(struct req *r, int rc)
{
	int32_t latched;

	if (r->hdr->flags & MACNV_FLAG_NOREPLY)
		return rc;
	latched = r->c->latched_err;
	r->c->latched_err = 0;
	return latched != 0 ? latched : rc;
}

static void set_out(struct req *r, const void *data, size_t len)
{
	r->out = data;
	r->out_len = (uint32_t)len;
}

static int load_exact(const struct req *r, void *dst, size_t sz)
{
	if (r->in_len != sz)
		return -MACNV_LX_EINVAL;
	memcpy(dst, r->in, sz);
	return 0;
}

/* Fixed header of `sz` bytes followed by a tail the caller length-checks. */
static int load_prefix(const struct req *r, void *dst, size_t sz, const uint8_t **tail,
                       uint32_t *tail_len)
{
	if (r->in_len < sz)
		return -MACNV_LX_EINVAL;
	memcpy(dst, r->in, sz);
	*tail = r->in + sz;
	*tail_len = r->in_len - (uint32_t)sz;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Device lifecycle                                                          */
/* ------------------------------------------------------------------------- */

static uint64_t now_ms(void)
{
	struct timespec ts;

	if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
		return 0;
	return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u;
}

int macnvd_cuda_create(const struct macnvd_ops *ops, const struct macnvd_cuda_config *cfg,
                       struct macnvd_cuda_device **out)
{
	static const struct macnvd_cuda_config empty_cfg;
	struct macnvd_cuda_device *dev;
	struct macnv_cuda_info_resp props;
	int rc;

	if (!out)
		return -MACNV_LX_EINVAL;
	*out = NULL;
	if (!ops || !ops->init || !ops->get_props || !ops->mem_info || !ops->malloc_dev ||
	    !ops->free_dev || !ops->memcpy_htod || !ops->memcpy_dtoh || !ops->memcpy_dtod ||
	    !ops->memset_dev || !ops->module_load || !ops->module_unload || !ops->get_kernel ||
	    !ops->launch || !ops->stream_create || !ops->stream_destroy || !ops->stream_sync ||
	    !ops->event_create || !ops->event_destroy || !ops->event_record || !ops->event_sync)
		return -MACNV_LX_EINVAL;

	dev = calloc(1, sizeof(*dev));
	if (!dev)
		return -MACNV_LX_ENOMEM;
	dev->ops = ops;
	dev->next_id = 1;
	dev->start_ms = now_ms();
	pthread_mutex_init(&dev->lock, NULL);

	rc = ops->init(ops->ctx, cfg ? cfg : &empty_cfg, &dev->info, dev->chip_name,
	               sizeof(dev->chip_name));
	if (rc != 0)
		goto fail_nohw;
	dev->chip_name[sizeof(dev->chip_name) - 1] = '\0';

	memset(&props, 0, sizeof(props));
	rc = ops->get_props(ops->ctx, &props);
	if (rc != 0)
		goto fail;
	/* The PCI identity comes from init (selector); props only fill what init left unset. */
	if (props.vendor_id == 0)
		props.vendor_id = dev->info.vendor_id;
	if (props.device_id == 0)
		props.device_id = dev->info.device_id;
	if (props.revision_id == 0)
		props.revision_id = dev->info.revision_id;
	dev->info = props;
	dev->info.name[sizeof(dev->info.name) - 1] = '\0';

	rc = ops->stream_create(ops->ctx, 0, &dev->internal_stream);
	if (rc != 0) {
		dev->internal_stream = NULL;
		goto fail;
	}

	*out = dev;
	return 0;

fail:
	if (ops->shutdown)
		ops->shutdown(ops->ctx);
fail_nohw:
	pthread_mutex_destroy(&dev->lock);
	free(dev);
	return rc;
}

void macnvd_cuda_destroy(struct macnvd_cuda_device *dev)
{
	if (!dev)
		return;
	pthread_mutex_lock(&dev->lock);
	if (dev->internal_stream) {
		(void)dev->ops->stream_destroy(dev->ops->ctx, dev->internal_stream);
		dev->internal_stream = NULL;
	}
	if (dev->ops->shutdown)
		dev->ops->shutdown(dev->ops->ctx);
	pthread_mutex_unlock(&dev->lock);
	pthread_mutex_destroy(&dev->lock);
	free(dev);
}

int macnvd_cuda_get_info(struct macnvd_cuda_device *dev, struct macnv_cuda_info_resp *out)
{
	if (!dev || !out)
		return -MACNV_LX_EINVAL;
	pthread_mutex_lock(&dev->lock);
	*out = dev->info;
	pthread_mutex_unlock(&dev->lock);
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Client teardown                                                           */
/* ------------------------------------------------------------------------- */

void macnvd_cuda_client_destroy(struct macnv_client *c)
{
	struct macnvd_cuda_device *dev;
	const struct macnvd_ops *ops;

	if (!c)
		return;
	dev = c->dev;
	ops = dev->ops;

	pthread_mutex_lock(&dev->lock);

	/* Abort any active capture owned by this client so the device is never wedged in rec mode. */
	if (dev->capture_client == c) {
		struct hrec *csr = dev->capture_stream_id
		                           ? tab_find(&c->streams, dev->capture_stream_id)
		                           : NULL;
		void *cst = csr ? csr->drv
		                : (c->default_stream ? c->default_stream : dev->internal_stream);
		if (ops->graph_end && ops->graph_destroy && cst) {
			void *dropped = NULL;
			if (ops->graph_end(ops->ctx, cst, &dropped) == 0 && dropped)
				(void)ops->graph_destroy(ops->ctx, cst, dropped);
		}
		dev->capture_client = NULL;
		dev->capture_stream_id = 0;
	}

	/* Drain: nothing may still be executing when its resources go away. */
	if (c->default_stream)
		(void)ops->stream_sync(ops->ctx, c->default_stream);
	for (size_t i = 0; i < c->streams.n; i++)
		(void)ops->stream_sync(ops->ctx, c->streams.recs[i].drv);

	/* Graphs (on their capture stream while it lives), then events, then streams. */
	for (size_t i = 0; i < c->graphs.n; i++) {
		struct hrec *g = &c->graphs.recs[i];
		struct hrec *sr = g->aux ? tab_find(&c->streams, g->aux) : NULL;
		void *st = sr ? sr->drv
		              : (c->default_stream ? c->default_stream : dev->internal_stream);

		if (ops->graph_destroy && g->drv)
			(void)ops->graph_destroy(ops->ctx, st, g->drv);
	}
	for (size_t i = 0; i < c->events.n; i++)
		(void)ops->event_destroy(ops->ctx, c->events.recs[i].drv);
	for (size_t i = 0; i < c->streams.n; i++)
		(void)ops->stream_destroy(ops->ctx, c->streams.recs[i].drv);
	if (c->default_stream)
		(void)ops->stream_destroy(ops->ctx, c->default_stream);

	/* Kernels before the modules that own them, then memory. */
	if (ops->kernel_release) {
		for (size_t i = 0; i < c->kernels.n; i++) {
			if (c->kernels.recs[i].drv)
				ops->kernel_release(ops->ctx, c->kernels.recs[i].drv);
		}
	}
	for (size_t i = 0; i < c->modules.n; i++)
		(void)ops->module_unload(ops->ctx, c->modules.recs[i].drv);
	for (size_t i = 0; i < c->allocs.n; i++)
		(void)ops->free_dev(ops->ctx, c->allocs.recs[i].id);
	if (ops->slab_free) {
		for (size_t i = 0; i < c->slabs.n; i++)
			(void)ops->slab_free(ops->ctx, c->slabs.recs[i].drv);
		c->slabs.n = 0;
	}
	if (ops->slab_release_owner)
		ops->slab_release_owner(ops->ctx, c->client_id);

	dev->nclients--;
	pthread_mutex_unlock(&dev->lock);

	free(c->allocs.recs);
	free(c->globals.recs);
	free(c->modules.recs);
	free(c->kernels.recs);
	free(c->streams.recs);
	free(c->events.recs);
	free(c->graphs.recs);
	free(c->slabs.recs);
	free(c);
}

/* ------------------------------------------------------------------------- */
/* CUDA ops (all run under the device lock)                                  */
/* ------------------------------------------------------------------------- */

static int op_info(struct req *r)
{
	if (r->in_len != 0)
		return -MACNV_LX_EINVAL;
	r->buf.info = r->dev->info;
	set_out(r, &r->buf.info, sizeof(r->buf.info));
	return 0;
}

static int op_mem_info(struct req *r)
{
	if (r->in_len != 0)
		return -MACNV_LX_EINVAL;
	memset(&r->buf.mem_info, 0, sizeof(r->buf.mem_info));
	int rc = r->ops->mem_info(r->ops->ctx, &r->buf.mem_info.free_bytes,
	                          &r->buf.mem_info.total_bytes);

	set_out(r, &r->buf.mem_info, sizeof(r->buf.mem_info));
	return rc;
}

static int op_malloc(struct req *r)
{
	struct macnv_cuda_malloc_req q;
	uint64_t dp = 0;
	int rc = load_exact(r, &q, sizeof(q));
	size_t sz;

	if (rc != 0)
		return rc;
	sz = q.nbytes ? (size_t)q.nbytes : 1u;
	if (q.nbytes != 0 && (uint64_t)sz != q.nbytes)
		return -MACNV_LX_EINVAL;
	rc = tab_reserve(&r->c->allocs);
	if (rc != 0)
		return rc;
	rc = r->ops->malloc_dev(r->ops->ctx, sz, &dp);
	if (rc != 0)
		return rc;
	tab_push(&r->c->allocs, dp, NULL, sz, 0);
	r->buf.malloc_resp.devptr = dp;
	set_out(r, &r->buf.malloc_resp, sizeof(r->buf.malloc_resp));
	return 0;
}

static int op_free(struct req *r)
{
	struct macnv_cuda_free_req q;
	int rc = load_exact(r, &q, sizeof(q));
	struct hrec *a;

	if (rc != 0 || q.devptr == 0)
		return rc;
	a = tab_find(&r->c->allocs, q.devptr);
	if (!a)
		return -MACNV_LX_EINVAL;
	rc = r->ops->free_dev(r->ops->ctx, q.devptr);
	if (rc == 0)
		tab_del(&r->c->allocs, a);
	return rc;
}

static int op_memcpy_htod(struct req *r)
{
	struct macnv_cuda_memcpy_htod_req q;
	const uint8_t *data;
	uint32_t data_len;
	void *stream = NULL;
	int rc = load_prefix(r, &q, sizeof(q), &data, &data_len);

	if (rc != 0)
		return rc;
	if (q.nbytes > MACNV_CUDA_MAX_CHUNK_BYTES || data_len != q.nbytes)
		return -MACNV_LX_EINVAL;
	if (r->dev->capture_client == r->c && r->dev->capture_stream_id == q.stream_id)
		return -MACNV_LX_EOPNOTSUPP;
	rc = resolve_stream(r, q.stream_id, &stream);
	if (rc == 0 && !client_owns_span(r->c, q.dst_devptr, q.nbytes))
		rc = -MACNV_LX_EINVAL;
	if (rc == 0 && q.nbytes > 0)
		rc = r->ops->memcpy_htod(r->ops->ctx, stream, q.dst_devptr, data, (size_t)q.nbytes);
	return rc;
}

static int op_memcpy_dtoh(struct req *r)
{
	struct macnv_cuda_memcpy_dtoh_req q;
	void *stream = NULL;
	uint8_t *tmp = NULL;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	if (q.nbytes > MACNV_CUDA_MAX_CHUNK_BYTES)
		return -MACNV_LX_EINVAL;
	rc = resolve_stream(r, q.stream_id, &stream);
	if (r->dev->capture_client == r->c && r->dev->capture_stream_id == q.stream_id)
		return -MACNV_LX_EOPNOTSUPP;
	if (rc == 0 && !client_owns_span(r->c, q.src_devptr, q.nbytes))
		rc = -MACNV_LX_EINVAL;
	if (rc == 0 && q.nbytes > 0) {
		tmp = malloc((size_t)q.nbytes);
		if (!tmp)
			rc = -MACNV_LX_ENOMEM;
		else
			rc = r->ops->memcpy_dtoh(r->ops->ctx, stream, tmp, q.src_devptr,
			                         (size_t)q.nbytes);
	}
	rc = take_latch(r, rc);
	if (rc != 0) {
		free(tmp);
		return rc;
	}
	r->out_heap = tmp;
	set_out(r, tmp, (size_t)q.nbytes);
	return 0;
}

static int op_memcpy_dtod(struct req *r)
{
	struct macnv_cuda_memcpy_dtod_req q;
	void *stream = NULL;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	if (r->dev->capture_client == r->c && r->dev->capture_stream_id == q.stream_id)
		return -MACNV_LX_EOPNOTSUPP;
	rc = resolve_stream(r, q.stream_id, &stream);
	if (rc == 0 && (!client_owns_span(r->c, q.dst_devptr, q.nbytes) ||
	                !client_owns_span(r->c, q.src_devptr, q.nbytes)))
		rc = -MACNV_LX_EINVAL;
	if (rc == 0 && q.nbytes > 0)
		rc = r->ops->memcpy_dtod(r->ops->ctx, stream, q.dst_devptr, q.src_devptr,
		                         (size_t)q.nbytes);
	return rc;
}

static int op_memset(struct req *r)
{
	struct macnv_cuda_memset_req q;
	void *stream = NULL;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	if (r->dev->capture_client == r->c && r->dev->capture_stream_id == q.stream_id)
		return -MACNV_LX_EOPNOTSUPP;
	rc = resolve_stream(r, q.stream_id, &stream);
	if (rc == 0 && !client_owns_span(r->c, q.dst_devptr, q.nbytes))
		rc = -MACNV_LX_EINVAL;
	if (rc == 0 && q.nbytes > 0)
		rc = r->ops->memset_dev(r->ops->ctx, stream, q.dst_devptr, q.value,
		                        (size_t)q.nbytes);
	return rc;
}

static int op_module_load(struct req *r)
{
	struct macnv_cuda_module_load_req q;
	const uint8_t *image;
	uint32_t image_len;
	void *drv = NULL;
	int rc = load_prefix(r, &q, sizeof(q), &image, &image_len);

	if (rc != 0)
		return rc;
	if (q.nbytes == 0 || q.nbytes > MACNV_CUDA_MAX_CHUNK_BYTES || image_len != q.nbytes)
		return -MACNV_LX_EINVAL;
	rc = tab_reserve(&r->c->modules);
	if (rc != 0)
		return rc;
	rc = r->ops->module_load(r->ops->ctx, image, (size_t)q.nbytes, &drv);
	if (rc != 0)
		return rc;
	r->buf.handle.handle = r->dev->next_id++;
	tab_push(&r->c->modules, r->buf.handle.handle, drv, 0, 0);
	set_out(r, &r->buf.handle, sizeof(r->buf.handle));
	return 0;
}

static int op_module_unload(struct req *r)
{
	struct macnv_cuda_handle_req q;
	int rc = load_exact(r, &q, sizeof(q));
	struct hrec *m;

	if (rc != 0)
		return rc;
	m = tab_find(&r->c->modules, q.handle);
	if (!m)
		return -MACNV_LX_EINVAL;
	rc = r->ops->module_unload(r->ops->ctx, m->drv);
	if (rc == 0) {
		purge_module(r->c, q.handle);
		tab_del(&r->c->modules, m);
	}
	return rc;
}

/* A kernel or global name is `len` raw bytes on the wire; return it NUL-terminated in `out`. */
static int copy_name(const uint8_t *src, uint32_t len, uint32_t tail_len,
                     char out[MACNV_CUDA_MAX_KERNEL_NAME_LEN + 1u])
{
	if (len == 0 || len > MACNV_CUDA_MAX_KERNEL_NAME_LEN || tail_len != len)
		return -MACNV_LX_EINVAL;
	if (memchr(src, '\0', len) != NULL)
		return -MACNV_LX_EINVAL;
	memcpy(out, src, len);
	out[len] = '\0';
	return 0;
}

static int op_get_kernel(struct req *r)
{
	struct macnv_cuda_get_kernel_req q;
	const uint8_t *name_bytes;
	uint32_t tail_len;
	char name[MACNV_CUDA_MAX_KERNEL_NAME_LEN + 1u];
	void *drv = NULL;
	struct hrec *m;
	int rc = load_prefix(r, &q, sizeof(q), &name_bytes, &tail_len);

	if (rc != 0)
		return rc;
	rc = copy_name(name_bytes, q.name_len, tail_len, name);
	if (rc != 0)
		return rc;
	m = tab_find(&r->c->modules, q.module_id);
	if (!m)
		return -MACNV_LX_EINVAL;
	rc = tab_reserve(&r->c->kernels);
	if (rc != 0)
		return rc;

	memset(&r->buf.kernel, 0, sizeof(r->buf.kernel));
	rc = r->ops->get_kernel(r->ops->ctx, m->drv, name, &drv, &r->buf.kernel);
	if (rc != 0)
		return rc;
	if (r->buf.kernel.num_params > MACNV_CUDA_MAX_KERNEL_PARAMS) {
		if (r->ops->kernel_release && drv)
			r->ops->kernel_release(r->ops->ctx, drv);
		return -MACNV_LX_EINVAL;
	}
	r->buf.kernel.kernel_id = r->dev->next_id++;
	tab_push(&r->c->kernels, r->buf.kernel.kernel_id, drv, q.module_id, 0);
	set_out(r, &r->buf.kernel, sizeof(r->buf.kernel));
	return 0;
}

static int op_get_global(struct req *r)
{
	struct macnv_cuda_get_global_req q;
	const uint8_t *name_bytes;
	uint32_t tail_len;
	char name[MACNV_CUDA_MAX_KERNEL_NAME_LEN + 1u];
	uint64_t devptr = 0, nbytes = 0;
	struct hrec *m;
	int rc = load_prefix(r, &q, sizeof(q), &name_bytes, &tail_len);

	if (rc != 0)
		return rc;
	rc = copy_name(name_bytes, q.name_len, tail_len, name);
	if (rc != 0)
		return rc;
	m = tab_find(&r->c->modules, q.module_id);
	if (!m)
		return -MACNV_LX_EINVAL;
	if (!r->ops->get_global)
		return -MACNV_LX_EOPNOTSUPP;
	rc = tab_reserve(&r->c->globals);
	if (rc != 0)
		return rc;
	rc = r->ops->get_global(r->ops->ctx, m->drv, name, &devptr, &nbytes);
	if (rc != 0)
		return rc;
	if (!tab_find(&r->c->globals, devptr))
		tab_push(&r->c->globals, devptr, NULL, nbytes, q.module_id);
	r->buf.global.devptr = devptr;
	r->buf.global.nbytes = nbytes;
	set_out(r, &r->buf.global, sizeof(r->buf.global));
	return 0;
}

static int op_launch(struct req *r)
{
	struct macnv_cuda_launch_req q;
	const uint8_t *params;
	uint32_t params_len;
	void *stream = NULL;
	struct hrec *k;
	int rc = load_prefix(r, &q, sizeof(q), &params, &params_len);

	if (rc != 0)
		return rc;
	if (q.params_len > MACNV_CUDA_MAX_LAUNCH_PARAMS || params_len != q.params_len ||
	    q.gx == 0 || q.gy == 0 || q.gz == 0 || q.bx == 0 || q.by == 0 || q.bz == 0)
		return -MACNV_LX_EINVAL;
	k = tab_find(&r->c->kernels, q.kernel_id);
	if (!k)
		return -MACNV_LX_EINVAL;
	if (r->dev->capture_client != NULL &&
	    (r->dev->capture_client != r->c || r->dev->capture_stream_id != q.stream_id))
		return -MACNV_LX_EBUSY;
	rc = resolve_stream(r, q.stream_id, &stream);
	if (rc != 0)
		return rc;
	return r->ops->launch(r->ops->ctx, stream, k->drv, q.gx, q.gy, q.gz, q.bx, q.by, q.bz,
	                      q.dyn_smem, q.params_len ? params : NULL, q.params_len);
}

static int op_stream_create(struct req *r)
{
	struct macnv_cuda_create_req q;
	void *drv = NULL;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	rc = tab_reserve(&r->c->streams);
	if (rc != 0)
		return rc;
	rc = r->ops->stream_create(r->ops->ctx, q.flags, &drv);
	if (rc != 0)
		return rc;
	r->buf.handle.handle = r->dev->next_id++;
	tab_push(&r->c->streams, r->buf.handle.handle, drv, 0, 0);
	set_out(r, &r->buf.handle, sizeof(r->buf.handle));
	return 0;
}

static int op_stream_destroy(struct req *r)
{
	struct macnv_cuda_handle_req q;
	int rc = load_exact(r, &q, sizeof(q));
	struct hrec *s;

	if (rc != 0)
		return rc;
	s = tab_find(&r->c->streams, q.handle);
	if (!s)
		return -MACNV_LX_EINVAL;
	if (r->dev->capture_client == r->c && r->dev->capture_stream_id == q.handle) {
		if (r->ops->graph_end && r->ops->graph_destroy) {
			void *dropped = NULL;
			if (r->ops->graph_end(r->ops->ctx, s->drv, &dropped) == 0 && dropped)
				(void)r->ops->graph_destroy(r->ops->ctx, s->drv, dropped);
		}
		r->dev->capture_client = NULL;
		r->dev->capture_stream_id = 0;
	}
	(void)r->ops->stream_sync(r->ops->ctx, s->drv);
	rc = r->ops->stream_destroy(r->ops->ctx, s->drv);
	if (rc == 0)
		tab_del(&r->c->streams, s);
	return rc;
}

static int op_stream_sync(struct req *r)
{
	struct macnv_cuda_handle_req q;
	void *stream = NULL;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	rc = resolve_stream(r, q.handle, &stream);
	if (rc == 0)
		rc = r->ops->stream_sync(r->ops->ctx, stream);
	return take_latch(r, rc);
}

static int op_stream_wait_event(struct req *r)
{
	struct macnv_cuda_stream_wait_event_req q;
	void *stream = NULL, *event = NULL;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	rc = resolve_stream(r, q.stream_id, &stream);
	if (rc == 0)
		rc = resolve_event(r, q.event_id, &event);
	if (rc == 0)
		rc = r->ops->stream_wait_event
		             ? r->ops->stream_wait_event(r->ops->ctx, stream, event)
		             : -MACNV_LX_EOPNOTSUPP;
	return rc;
}

static int op_event_create(struct req *r)
{
	struct macnv_cuda_create_req q;
	void *drv = NULL;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	rc = tab_reserve(&r->c->events);
	if (rc != 0)
		return rc;
	rc = r->ops->event_create(r->ops->ctx, q.flags, &drv);
	if (rc != 0)
		return rc;
	r->buf.handle.handle = r->dev->next_id++;
	tab_push(&r->c->events, r->buf.handle.handle, drv, 0, 0);
	set_out(r, &r->buf.handle, sizeof(r->buf.handle));
	return 0;
}

static int op_event_destroy(struct req *r)
{
	struct macnv_cuda_handle_req q;
	int rc = load_exact(r, &q, sizeof(q));
	struct hrec *e;

	if (rc != 0)
		return rc;
	e = tab_find(&r->c->events, q.handle);
	if (!e)
		return -MACNV_LX_EINVAL;
	rc = r->ops->event_destroy(r->ops->ctx, e->drv);
	if (rc == 0)
		tab_del(&r->c->events, e);
	return rc;
}

static int op_event_record(struct req *r)
{
	struct macnv_cuda_event_record_req q;
	void *stream = NULL, *event = NULL;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	rc = resolve_event(r, q.event_id, &event);
	if (rc == 0)
		rc = resolve_stream(r, q.stream_id, &stream);
	if (rc == 0)
		rc = r->ops->event_record(r->ops->ctx, event, stream);
	return rc;
}

static int op_event_sync(struct req *r)
{
	struct macnv_cuda_handle_req q;
	void *event = NULL;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	rc = resolve_event(r, q.handle, &event);
	if (rc == 0)
		rc = r->ops->event_sync(r->ops->ctx, event);
	return take_latch(r, rc);
}

static int op_event_query(struct req *r)
{
	struct macnv_cuda_handle_req q;
	void *event = NULL;
	int complete = 0;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	rc = resolve_event(r, q.handle, &event);
	if (rc != 0)
		return rc;
	if (!r->ops->event_query)
		return -MACNV_LX_EOPNOTSUPP;
	rc = r->ops->event_query(r->ops->ctx, event, &complete);
	if (rc != 0)
		return rc;
	memset(&r->buf.query, 0, sizeof(r->buf.query));
	r->buf.query.ready = complete ? 1u : 0u;
	set_out(r, &r->buf.query, sizeof(r->buf.query));
	return 0;
}

static int op_event_elapsed(struct req *r)
{
	struct macnv_cuda_event_elapsed_req q;
	void *start = NULL, *end = NULL;
	uint64_t ns = 0;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	rc = resolve_event(r, q.start_event_id, &start);
	if (rc == 0)
		rc = resolve_event(r, q.end_event_id, &end);
	if (rc != 0)
		return rc;
	if (!r->ops->event_elapsed)
		return -MACNV_LX_EOPNOTSUPP;
	rc = r->ops->event_elapsed(r->ops->ctx, start, end, &ns);
	if (rc != 0)
		return rc;
	r->buf.elapsed.elapsed_ns = ns;
	set_out(r, &r->buf.elapsed, sizeof(r->buf.elapsed));
	return 0;
}

static bool graphs_supported(const struct macnvd_ops *ops)
{
	return ops->graph_begin && ops->graph_end && ops->graph_launch && ops->graph_destroy;
}

static int op_graph_begin(struct req *r)
{
	struct macnv_cuda_graph_begin_req q;
	void *stream = NULL;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	if (!graphs_supported(r->ops))
		return -MACNV_LX_EOPNOTSUPP;
	if (r->dev->capture_client != NULL)
		return -MACNV_LX_EBUSY;
	rc = resolve_stream(r, q.stream_id, &stream);
	if (rc != 0)
		return rc;
	rc = r->ops->graph_begin(r->ops->ctx, stream, q.mode);
	if (rc == 0) {
		r->dev->capture_client = r->c;
		r->dev->capture_stream_id = q.stream_id;
	}
	return rc;
}

/* GRAPH_END carries the capture stream id as its single handle. */
static int op_graph_end(struct req *r)
{
	struct macnv_cuda_handle_req q;
	void *stream = NULL, *drv = NULL;
	int rc = load_exact(r, &q, sizeof(q));
	int latched;

	if (rc != 0)
		return rc;
	if (!graphs_supported(r->ops))
		return -MACNV_LX_EOPNOTSUPP;
	if (r->dev->capture_client != r->c || r->dev->capture_stream_id != q.handle)
		return -MACNV_LX_EINVAL;
	rc = resolve_stream(r, q.handle, &stream);
	if (rc == 0)
		rc = tab_reserve(&r->c->graphs);
	if (rc != 0)
		return rc;

	rc = r->ops->graph_end(r->ops->ctx, stream, &drv);
	r->dev->capture_client = NULL;
	r->dev->capture_stream_id = 0;
	latched = take_latch(r, 0);
	if (rc != 0)
		return latched != 0 ? latched : rc;
	if (latched != 0) {
		/* An earlier async failure invalidates the capture: report it, keep nothing. */
		(void)r->ops->graph_destroy(r->ops->ctx, stream, drv);
		return latched;
	}
	r->buf.handle.handle = r->dev->next_id++;
	tab_push(&r->c->graphs, r->buf.handle.handle, drv, q.handle, 0);
	set_out(r, &r->buf.handle, sizeof(r->buf.handle));
	return 0;
}

static int op_graph_launch(struct req *r)
{
	struct macnv_cuda_graph_launch_req q;
	void *stream = NULL;
	struct hrec *g;
	int rc = load_exact(r, &q, sizeof(q));

	if (rc != 0)
		return rc;
	if (r->dev->capture_client != NULL)
		return -MACNV_LX_EBUSY;
	g = tab_find(&r->c->graphs, q.graph_id);
	if (!g)
		return -MACNV_LX_EINVAL;
	rc = resolve_stream(r, q.stream_id, &stream);
	if (rc != 0)
		return rc;
	if (!r->ops->graph_launch)
		return -MACNV_LX_EOPNOTSUPP;
	return r->ops->graph_launch(r->ops->ctx, stream, g->drv);
}

static int op_graph_destroy(struct req *r)
{
	struct macnv_cuda_handle_req q;
	int rc = load_exact(r, &q, sizeof(q));
	struct hrec *g, *sr;
	void *st;

	if (rc != 0)
		return rc;
	g = tab_find(&r->c->graphs, q.handle);
	if (!g)
		return -MACNV_LX_EINVAL;
	if (!r->ops->graph_destroy)
		return -MACNV_LX_EOPNOTSUPP;
	sr = g->aux ? tab_find(&r->c->streams, g->aux) : NULL;
	st = sr ? sr->drv : (r->c->default_stream ? r->c->default_stream : r->dev->internal_stream);
	rc = r->ops->graph_destroy(r->ops->ctx, st, g->drv);
	if (rc == 0)
		tab_del(&r->c->graphs, g);
	return rc;
}

static int dispatch_cuda(struct req *r)
{
	switch (r->hdr->op) {
	case MACNV_OP_CUDA_INFO:
		return op_info(r);
	case MACNV_OP_CUDA_MEM_INFO:
		return op_mem_info(r);
	case MACNV_OP_CUDA_MALLOC:
		return op_malloc(r);
	case MACNV_OP_CUDA_FREE:
		return op_free(r);
	case MACNV_OP_CUDA_MEMCPY_HTOD:
		return op_memcpy_htod(r);
	case MACNV_OP_CUDA_MEMCPY_DTOH:
		return op_memcpy_dtoh(r);
	case MACNV_OP_CUDA_MEMCPY_DTOD:
		return op_memcpy_dtod(r);
	case MACNV_OP_CUDA_MEMSET:
		return op_memset(r);
	case MACNV_OP_CUDA_MODULE_LOAD:
		return op_module_load(r);
	case MACNV_OP_CUDA_MODULE_UNLOAD:
		return op_module_unload(r);
	case MACNV_OP_CUDA_GET_KERNEL:
		return op_get_kernel(r);
	case MACNV_OP_CUDA_GET_GLOBAL:
		return op_get_global(r);
	case MACNV_OP_CUDA_LAUNCH:
		return op_launch(r);
	case MACNV_OP_CUDA_STREAM_CREATE:
		return op_stream_create(r);
	case MACNV_OP_CUDA_STREAM_DESTROY:
		return op_stream_destroy(r);
	case MACNV_OP_CUDA_STREAM_SYNC:
		return op_stream_sync(r);
	case MACNV_OP_CUDA_STREAM_WAIT_EVENT:
		return op_stream_wait_event(r);
	case MACNV_OP_CUDA_EVENT_CREATE:
		return op_event_create(r);
	case MACNV_OP_CUDA_EVENT_DESTROY:
		return op_event_destroy(r);
	case MACNV_OP_CUDA_EVENT_RECORD:
		return op_event_record(r);
	case MACNV_OP_CUDA_EVENT_SYNC:
		return op_event_sync(r);
	case MACNV_OP_CUDA_EVENT_QUERY:
		return op_event_query(r);
	case MACNV_OP_CUDA_EVENT_ELAPSED:
		return op_event_elapsed(r);
	case MACNV_OP_CUDA_GRAPH_BEGIN:
		return op_graph_begin(r);
	case MACNV_OP_CUDA_GRAPH_END:
		return op_graph_end(r);
	case MACNV_OP_CUDA_GRAPH_LAUNCH:
		return op_graph_launch(r);
	case MACNV_OP_CUDA_GRAPH_DESTROY:
		return op_graph_destroy(r);
	default:
		return -MACNV_LX_ENOTTY;
	}
}

/* ------------------------------------------------------------------------- */
/* Telemetry & read-only power                                               */
/* ------------------------------------------------------------------------- */

static int32_t millicelsius(double c)
{
	return (int32_t)(c * 1000.0 + (c >= 0.0 ? 0.5 : -0.5));
}

void macnvd_cuda_fill_telemetry(struct macnvd_cuda_device *dev, uint32_t active_clients,
                                uint64_t uptime_ms, struct macnv_telemetry_resp *out)
{
	const struct macnvd_ops *ops;
	uint64_t free_b = 0, total_b = 0;

	if (!dev || !out)
		return;
	memset(out, 0, sizeof(*out));

	pthread_mutex_lock(&dev->lock);
	ops = dev->ops;

	out->version = MACNV_TELEMETRY_VERSION;
	out->pci_vendor_id = dev->info.vendor_id;
	out->pci_device_id = dev->info.device_id;
	out->pci_revision_id = dev->info.revision_id;
	out->cc_major = dev->info.cc_major;
	out->cc_minor = dev->info.cc_minor;
	out->sm_count = dev->info.sm_count;
	if (dev->info.cc_major != 0)
		snprintf(out->sm_arch, sizeof(out->sm_arch), "sm_%u%u", dev->info.cc_major,
		         dev->info.cc_minor);
	snprintf(out->chip_name, sizeof(out->chip_name), "%s", dev->chip_name);
	if (dev->info.name[0])
		snprintf(out->gpu_name, sizeof(out->gpu_name), "%s", dev->info.name);
	else
		snprintf(out->gpu_name, sizeof(out->gpu_name), "NVIDIA GPU (%04x:%04x)",
		         (unsigned)dev->info.vendor_id, (unsigned)dev->info.device_id);

	if (ops->sensors) {
		struct macnv_driver_sensors s;

		memset(&s, 0, sizeof(s));
		if (ops->sensors(ops->ctx, &s) == 0) {
			if (s.gpu_temp_ok) {
				out->gpu_temp_mc = millicelsius(s.gpu_temp_c);
				out->sensor_valid_mask |= MACNV_SENSOR_TEMP_VALID;
			}
			if (s.mem_temp_ok) {
				out->mem_temp_mc = millicelsius(s.mem_temp_c);
				out->sensor_valid_mask |= MACNV_SENSOR_MEM_TEMP_VALID;
			}
			if (s.power_ok) {
				out->gpu_power_mw = s.gpu_power_mw;
				out->mem_power_mw = s.mem_power_mw;
				out->sensor_valid_mask |= MACNV_SENSOR_POWER_VALID;
				/* tinynv has one flag for both; memory power 0 means unreported. */
				if (s.mem_power_mw != 0)
					out->sensor_valid_mask |= MACNV_SENSOR_MEM_POWER_VALID;
			}
			if (s.limit_ok) {
				out->power_limit_mw = s.power_limit_mw;
				out->sensor_valid_mask |= MACNV_SENSOR_POWER_LIMIT_VALID;
			}
			if (s.clock_ok) {
				out->graphics_mhz = s.graphics_mhz;
				out->memory_mhz = s.memory_mhz;
				out->sm_mhz = s.sm_mhz;
				out->sensor_valid_mask |= MACNV_SENSOR_CLOCKS_VALID;
			}
			if (s.util_ok) {
				out->gpu_busy_pct = s.gpu_busy_pct;
				out->mem_busy_pct = s.mem_busy_pct;
				out->sensor_valid_mask |= MACNV_SENSOR_BUSY_VALID;
			}
			if (s.pstate_ok) {
				out->pstate = s.pstate;
				out->sensor_valid_mask |= MACNV_SENSOR_PSTATE_VALID;
			}
			if (s.throttle_ok) {
				out->throttle_mask = s.throttle;
				out->sensor_valid_mask |= MACNV_SENSOR_THROTTLE_VALID;
			}
		}
	}

	if (ops->mem_info(ops->ctx, &free_b, &total_b) == 0 && total_b > 0) {
		out->vram_total_bytes = total_b;
		out->vram_free_bytes = free_b <= total_b ? free_b : total_b;
		out->sensor_valid_mask |= MACNV_SENSOR_VRAM_VALID;
	}
	if (ops->slab_info) {
		uint64_t pool_b = 0, used_b = 0;
		uint32_t nslabs = 0;

		if (ops->slab_info(ops->ctx, &pool_b, &used_b, &nslabs) == 0) {
			out->slab_pool_bytes = pool_b;
			out->slab_used_bytes = used_b;
		}
	}
	pthread_mutex_unlock(&dev->lock);

	out->active_clients = active_clients;
	out->uptime_ms = uptime_ms;
}

void macnvd_cuda_set_power(struct macnvd_cuda_device *dev, struct macnvd_power *power)
{
	if (!dev)
		return;
	pthread_mutex_lock(&dev->lock);
	dev->power = power;
	pthread_mutex_unlock(&dev->lock);
}

int32_t macnvd_cuda_power_get(struct macnvd_cuda_device *dev, struct macnv_power_state_resp *out)
{
	int32_t rc = 0;

	if (!dev || !out)
		return -MACNV_LX_EINVAL;
	memset(out, 0, sizeof(*out));

	pthread_mutex_lock(&dev->lock);
	if (dev->power) {
		rc = macnvd_power_get_state(dev->power, out);
	} else if (dev->ops->power_get) {
		rc = dev->ops->power_get(dev->ops->ctx, out);
	} else if (dev->ops->sensors) {
		struct macnv_driver_sensors s;

		memset(&s, 0, sizeof(s));
		if (dev->ops->sensors(dev->ops->ctx, &s) == 0) {
			if (s.power_ok) {
				out->power_now_mw = s.gpu_power_mw;
				out->caps_mask |= MACNV_POWER_CAP_POWER_NOW;
			}
			if (s.limit_ok) {
				/* Read-only: min = max = default = now. */
				out->power_limit_current_mw = s.power_limit_mw;
				out->power_limit_default_mw = s.power_limit_mw;
				out->power_limit_min_mw = s.power_limit_mw;
				out->power_limit_max_mw = s.power_limit_mw;
				out->caps_mask |= MACNV_POWER_CAP_POWER_LIMIT;
				out->source_mask |= MACNV_POWER_SRC_BOOT_DEFAULT;
			}
		}
	}
	pthread_mutex_unlock(&dev->lock);
	return rc;
}

int32_t macnvd_cuda_power_set(struct macnvd_cuda_device *dev, const struct macnv_power_set_req *req,
                              struct macnv_power_state_resp *out)
{
	int32_t rc = -MACNV_LX_EOPNOTSUPP;

	if (!dev || !req || !out)
		return -MACNV_LX_EINVAL;
	memset(out, 0, sizeof(*out));

	pthread_mutex_lock(&dev->lock);
	if (dev->power)
		rc = macnvd_power_apply_set(dev->power, req, out);
	else if (dev->ops->power_set)
		rc = dev->ops->power_set(dev->ops->ctx, req, out);
	pthread_mutex_unlock(&dev->lock);
	return rc;
}

/* ------------------------------------------------------------------------- */
/* Request entry point                                                       */
/* ------------------------------------------------------------------------- */

/*
 * Complete a request: send the reply, or for NOREPLY requests latch a failure on the client so the
 * next replying sync point reports it. Failed replies carry no payload.
 */
static void finish(int peer_fd, struct macnv_client *c, const struct macnv_msg_hdr *hdr,
                   int32_t status, const void *payload, uint32_t payload_len)
{
	struct macnv_msg_hdr rep;

	if (hdr->flags & MACNV_FLAG_NOREPLY) {
		if (status != 0 && c && c->latched_err == 0)
			c->latched_err = status;
		return;
	}
	memset(&rep, 0, sizeof(rep));
	rep.magic = MACNV_WIRE_MAGIC;
	rep.version = MACNV_WIRE_VERSION;
	rep.op = hdr->op;
	rep.req_id = hdr->req_id;
	rep.status = status;
	if (status == 0 && payload_len > 0 && payload) {
		rep.payload_len = payload_len;
	} else {
		payload = NULL;
	}
	(void)macnv_wire_send(peer_fd, &rep, payload, NULL, 0);
}

static bool is_cuda_op(uint16_t op)
{
	return op >= MACNV_OP_CUDA_INFO && op <= MACNV_OP_CUDA_GRAPH_DESTROY;
}

/* The connection's client, created on first use with a device-unique id. Caller holds dev->lock. */
static struct macnv_client *client_get_locked(struct macnvd_cuda_device *dev,
                                              struct macnv_client **slot)
{
	struct macnv_client *c = *slot;

	if (c)
		return c;
	c = calloc(1, sizeof(*c));
	if (!c)
		return NULL;
	c->dev = dev;
	c->client_id = dev->next_id++;
	dev->nclients++;
	*slot = c;
	return c;
}

static void handle_cuda(struct macnvd_cuda_device *dev, int peer_fd,
                        struct macnv_client **client_slot, const struct macnv_msg_hdr *hdr,
                        const uint8_t *payload)
{
	struct req r;
	struct macnv_client *c;
	int32_t status;

	pthread_mutex_lock(&dev->lock);
	c = client_get_locked(dev, client_slot);
	if (!c) {
		pthread_mutex_unlock(&dev->lock);
		finish(peer_fd, NULL, hdr, -MACNV_LX_ENOMEM, NULL, 0);
		return;
	}

	memset(&r, 0, sizeof(r));
	r.dev = dev;
	r.c = c;
	r.ops = dev->ops;
	r.hdr = hdr;
	r.in = payload;
	r.in_len = hdr->payload_len;
	status = dispatch_cuda(&r);
	pthread_mutex_unlock(&dev->lock);

	finish(peer_fd, c, hdr, status, r.out, r.out_len);
	free(r.out_heap);
}

/* Drop a just-created slab allocation whose reply never reached the client. */
static void slab_rollback(struct macnvd_cuda_device *dev, struct macnv_client *c, uint64_t handle)
{
	pthread_mutex_lock(&dev->lock);
	struct hrec *rec = tab_find(&c->slabs, handle);
	if (rec) {
		void *drv = rec->drv;

		tab_del(&c->slabs, rec);
		(void)dev->ops->slab_free(dev->ops->ctx, drv);
	}
	pthread_mutex_unlock(&dev->lock);
}

/*
 * SLAB_ALLOC. The first allocation from a slab carries the slab's fd; c->sent_slab_mask records
 * delivery and is set only after that reply was sent, so a lost reply is rolled back and the next
 * allocation from the slab carries the fd again. Slabs stay bound to their client for the whole
 * connection (macnvd_ops.slab_alloc), so a delivered fd stays valid for that client.
 */
static void handle_slab_alloc(struct macnvd_cuda_device *dev, int peer_fd,
                              struct macnv_client **client_slot, const struct macnv_msg_hdr *hdr,
                              const uint8_t *payload)
{
	struct macnv_slab_alloc_req q;
	struct macnv_driver_slab_alloc sa;
	struct macnv_slab_alloc_resp resp;
	struct macnv_client *c;
	int32_t rc;
	bool send_fd = false;

	/* The reply carries state the client must apply: fire-and-forget is refused. */
	if ((hdr->flags & MACNV_FLAG_NOREPLY) || hdr->payload_len != sizeof(q) || !payload) {
		finish(peer_fd, *client_slot, hdr, -MACNV_LX_EINVAL, NULL, 0);
		return;
	}
	memcpy(&q, payload, sizeof(q));
	if (q.nbytes == 0 || q.reserved != 0) {
		finish(peer_fd, *client_slot, hdr, -MACNV_LX_EINVAL, NULL, 0);
		return;
	}
	if (q.nbytes > MACNV_SLAB_MAX_ALLOC_BYTES) {
		finish(peer_fd, *client_slot, hdr, -MACNV_LX_ENOMEM, NULL, 0);
		return;
	}

	memset(&sa, 0, sizeof(sa));
	sa.shm_fd = -1;
	memset(&resp, 0, sizeof(resp));
	pthread_mutex_lock(&dev->lock);
	if (!dev->ops->slab_alloc || !dev->ops->slab_free) {
		pthread_mutex_unlock(&dev->lock);
		finish(peer_fd, *client_slot, hdr, -MACNV_LX_EOPNOTSUPP, NULL, 0);
		return;
	}
	c = client_get_locked(dev, client_slot);
	if (!c) {
		pthread_mutex_unlock(&dev->lock);
		finish(peer_fd, NULL, hdr, -MACNV_LX_ENOMEM, NULL, 0);
		return;
	}
	rc = tab_reserve(&c->slabs);
	if (rc == 0)
		rc = dev->ops->slab_alloc(dev->ops->ctx, c->client_id, (size_t)q.nbytes, q.flags,
		                          &sa);
	if (rc == 0 && (sa.slab_id >= MACNV_MAX_WIRE_SLABS || sa.alloc_size == 0 || sa.shm_fd < 0 ||
	                sa.slab_total_size == 0)) {
		(void)dev->ops->slab_free(dev->ops->ctx, sa.drv_handle);
		rc = -MACNV_LX_EIO;
	}
	if (rc == 0) {
		resp.handle = dev->next_id++;
		resp.slab_id = sa.slab_id;
		resp.slab_offset = sa.slab_offset;
		resp.alloc_size = sa.alloc_size;
		resp.devptr = sa.devptr;
		tab_push(&c->slabs, resp.handle, sa.drv_handle, sa.devptr, sa.alloc_size);
		send_fd = (c->sent_slab_mask & (1u << sa.slab_id)) == 0;
	}
	pthread_mutex_unlock(&dev->lock);

	if (rc != 0 || !send_fd) {
		finish(peer_fd, c, hdr, rc, &resp, sizeof(resp));
		return;
	}

	struct macnv_slab_desc desc = {
		.slab_id = resp.slab_id,
		.reserved = 0,
		.slab_size = sa.slab_total_size,
	};
	uint8_t *wire = NULL;
	uint32_t wlen = 0;
	rc = macnv_wire_pack_slab_bundle(&desc, 1u, &resp, (uint32_t)sizeof(resp), &wire, &wlen);
	if (rc != 0) {
		slab_rollback(dev, c, resp.handle);
		finish(peer_fd, c, hdr, rc, NULL, 0);
		return;
	}
	struct macnv_msg_hdr rep;
	memset(&rep, 0, sizeof(rep));
	rep.magic = MACNV_WIRE_MAGIC;
	rep.version = MACNV_WIRE_VERSION;
	rep.op = hdr->op;
	rep.flags = MACNV_FLAG_HAS_SLAB_FDS;
	rep.req_id = hdr->req_id;
	rep.payload_len = wlen;
	rep.status = 0;
	int shm_fd = sa.shm_fd; /* owned by the driver's pool for the device's lifetime */
	rc = macnv_wire_send(peer_fd, &rep, wire, &shm_fd, 1u);
	free(wire);
	if (rc != 0) {
		slab_rollback(dev, c, resp.handle);
		return;
	}
	pthread_mutex_lock(&dev->lock);
	c->sent_slab_mask |= 1u << resp.slab_id;
	pthread_mutex_unlock(&dev->lock);
}

/*
 * SLAB_FREE. The record is forgotten before slab_free runs: the driver consumes the handle even
 * when it fails, so neither a retry nor disconnect teardown may ever see it again.
 */
static void handle_slab_free(struct macnvd_cuda_device *dev, int peer_fd,
                             struct macnv_client **client_slot, const struct macnv_msg_hdr *hdr,
                             const uint8_t *payload)
{
	struct macnv_slab_free_req q;
	struct macnv_client *c;
	int32_t rc;

	if ((hdr->flags & MACNV_FLAG_NOREPLY) || hdr->payload_len != sizeof(q) || !payload) {
		finish(peer_fd, *client_slot, hdr, -MACNV_LX_EINVAL, NULL, 0);
		return;
	}
	memcpy(&q, payload, sizeof(q));
	pthread_mutex_lock(&dev->lock);
	if (!dev->ops->slab_free) {
		rc = -MACNV_LX_EOPNOTSUPP;
	} else {
		c = *client_slot;
		struct hrec *rec = c ? tab_find(&c->slabs, q.handle) : NULL;
		if (!rec) {
			rc = -MACNV_LX_EINVAL;
		} else {
			void *drv = rec->drv;

			tab_del(&c->slabs, rec);
			rc = dev->ops->slab_free(dev->ops->ctx, drv);
		}
	}
	pthread_mutex_unlock(&dev->lock);
	finish(peer_fd, *client_slot, hdr, rc, NULL, 0);
}

void macnvd_cuda_handle(struct macnvd_cuda_device *dev, int peer_fd,
                        struct macnv_client **client_slot, const struct macnv_msg_hdr *hdr,
                        const uint8_t *payload)
{
	if (!dev || !client_slot || !hdr)
		return;

	if (is_cuda_op(hdr->op)) {
		handle_cuda(dev, peer_fd, client_slot, hdr, payload);
		return;
	}

	switch (hdr->op) {
	case MACNV_OP_PING:
		finish(peer_fd, *client_slot, hdr, 0, NULL, 0);
		return;

	case MACNV_OP_TELEMETRY: {
		struct macnv_telemetry_resp t;
		uint32_t active;
		uint64_t now;

		if (hdr->payload_len != 0) {
			finish(peer_fd, *client_slot, hdr, -MACNV_LX_EINVAL, NULL, 0);
			return;
		}
		pthread_mutex_lock(&dev->lock);
		/* The querying connection is not counted. */
		active = dev->nclients - (*client_slot ? 1u : 0u);
		now = now_ms();
		pthread_mutex_unlock(&dev->lock);
		macnvd_cuda_fill_telemetry(dev, active,
		                           now >= dev->start_ms ? now - dev->start_ms : 0, &t);
		finish(peer_fd, *client_slot, hdr, 0, &t, sizeof(t));
		return;
	}

	case MACNV_OP_POWER_GET: {
		struct macnv_power_state_resp p;
		int32_t rc;

		if (hdr->payload_len != 0) {
			finish(peer_fd, *client_slot, hdr, -MACNV_LX_EINVAL, NULL, 0);
			return;
		}
		rc = macnvd_cuda_power_get(dev, &p);
		finish(peer_fd, *client_slot, hdr, rc, &p, sizeof(p));
		return;
	}

	case MACNV_OP_POWER_SET: {
		struct macnv_power_set_req q;
		struct macnv_power_state_resp p;
		int32_t rc;

		if (hdr->payload_len != sizeof(q) || !payload) {
			finish(peer_fd, *client_slot, hdr, -MACNV_LX_EINVAL, NULL, 0);
			return;
		}
		memcpy(&q, payload, sizeof(q));
		rc = macnvd_cuda_power_set(dev, &q, &p);
		finish(peer_fd, *client_slot, hdr, rc, &p, sizeof(p));
		return;
	}

	case MACNV_OP_SLAB_ALLOC:
		handle_slab_alloc(dev, peer_fd, client_slot, hdr, payload);
		return;

	case MACNV_OP_SLAB_FREE:
		handle_slab_free(dev, peer_fd, client_slot, hdr, payload);
		return;

	case MACNV_OP_SLAB_INFO: {
		struct macnv_slab_info_resp resp;
		int32_t rc;

		if ((hdr->flags & MACNV_FLAG_NOREPLY) || hdr->payload_len != 0) {
			finish(peer_fd, *client_slot, hdr, -MACNV_LX_EINVAL, NULL, 0);
			return;
		}
		memset(&resp, 0, sizeof(resp));
		pthread_mutex_lock(&dev->lock);
		if (!dev->ops->slab_info)
			rc = -MACNV_LX_EOPNOTSUPP;
		else
			rc = dev->ops->slab_info(dev->ops->ctx, &resp.pool_bytes, &resp.used_bytes,
			                         &resp.nslabs);
		pthread_mutex_unlock(&dev->lock);
		finish(peer_fd, *client_slot, hdr, rc, &resp, sizeof(resp));
		return;
	}
	default:
		finish(peer_fd, *client_slot, hdr, -MACNV_LX_ENOTTY, NULL, 0);
		return;
	}
}
