/*
 * macnv_metal_ring.c — Pure-C11 cross-GPU N-slot FIFO handoff ring.
 *
 * SPDX-License-Identifier: MIT
 *
 * Zero Metal, CUDA, or macnvd dependencies; see include/macnv/metal_ring.h.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv/metal_ring.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>

#define RING_PAGE_MASK ((size_t)(MACNV_METAL_PAGE_SIZE - 1u))

struct macnv_metal_ring_slot_entry {
	enum macnv_metal_slot_state state;
	size_t byte_offset;
	size_t payload_bytes;
	uint64_t seq;
	uint64_t tag;
	uint32_t direction;
};

struct macnv_metal_ring {
	pthread_mutex_t mu;
	pthread_cond_t not_full;
	pthread_cond_t not_empty;

	uint32_t slot_count;
	size_t slot_stride;
	size_t arena_size;

	struct macnv_metal_ring_ops ops;
	void *ops_ctx;

	uint32_t write_head;
	uint32_t read_head;
	uint64_t next_seq;

	uint64_t publishes;
	uint64_t releases;
	uint64_t bytes_published;
	uint64_t write_stalls;
	uint64_t read_stalls;
	uint64_t sync_errors;
	uint64_t resets;

	struct macnv_metal_ring_slot_entry slots[MACNV_METAL_RING_MAX_SLOTS];
};

void macnv_metal_barrier_publish(void)
{
#if defined(__aarch64__)
	__asm__ volatile("dmb oshst" ::: "memory");
#elif defined(__x86_64__)
	atomic_thread_fence(memory_order_seq_cst);
#else
	atomic_thread_fence(memory_order_release);
#endif
}

void macnv_metal_barrier_acquire(void)
{
#if defined(__aarch64__)
	__asm__ volatile("dmb oshld" ::: "memory");
#elif defined(__x86_64__)
	atomic_thread_fence(memory_order_seq_cst);
#else
	atomic_thread_fence(memory_order_acquire);
#endif
}

#define RING_NSEC_PER_SEC 1000000000ULL
/* Cap relative waits at ten years so neither time_t nor Darwin's ns conversion overflows. */
#define RING_MAX_WAIT_NS (315360000ULL * RING_NSEC_PER_SEC)

static int monotonic_now_ns(uint64_t *out)
{
	struct timespec now;
	if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
		return -errno;
	*out = (uint64_t)now.tv_sec * RING_NSEC_PER_SEC + (uint64_t)now.tv_nsec;
	return 0;
}

/*
 * Ring waits time out against CLOCK_MONOTONIC so wall-clock steps never shorten or stretch
 * them: Darwin waits relative to the remaining monotonic time, elsewhere the condition
 * variables are bound to CLOCK_MONOTONIC.
 */
static int cond_init_monotonic(pthread_cond_t *cv)
{
#if defined(__APPLE__)
	return pthread_cond_init(cv, NULL);
#else
	pthread_condattr_t attr;
	int rc = pthread_condattr_init(&attr);
	if (rc != 0)
		return rc;
	rc = pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
	if (rc == 0)
		rc = pthread_cond_init(cv, &attr);
	pthread_condattr_destroy(&attr);
	return rc;
#endif
}

/* One wait until the monotonic deadline. Returns a pthread error code (ETIMEDOUT once past). */
static int cond_wait_until(pthread_cond_t *cv, pthread_mutex_t *mu, uint64_t deadline_ns)
{
	uint64_t now;
	int rc = monotonic_now_ns(&now);
	if (rc != 0)
		return -rc;
	if (now >= deadline_ns)
		return ETIMEDOUT;
#if defined(__APPLE__)
	uint64_t rem = deadline_ns - now;
	struct timespec rel = {
		.tv_sec = (time_t)(rem / RING_NSEC_PER_SEC),
		.tv_nsec = (long)(rem % RING_NSEC_PER_SEC),
	};
	return pthread_cond_timedwait_relative_np(cv, mu, &rel);
#else
	struct timespec abs = {
		.tv_sec = (time_t)(deadline_ns / RING_NSEC_PER_SEC),
		.tv_nsec = (long)(deadline_ns % RING_NSEC_PER_SEC),
	};
	return pthread_cond_timedwait(cv, mu, &abs);
#endif
}

/*
 * Wait (with ring->mu held) until the slot at *head reaches `want`. *head is re-read on
 * every wakeup because a concurrent reset rewinds it.
 */
static int wait_head_state(struct macnv_metal_ring *ring, pthread_cond_t *cv, const uint32_t *head,
                           enum macnv_metal_slot_state want, uint64_t timeout_ns)
{
	if (ring->slots[*head].state == want)
		return 0;
	if (timeout_ns == 0u)
		return -EAGAIN;

	if (timeout_ns == UINT64_MAX) {
		while (ring->slots[*head].state != want)
			pthread_cond_wait(cv, &ring->mu);
		return 0;
	}

	if (timeout_ns > RING_MAX_WAIT_NS)
		timeout_ns = RING_MAX_WAIT_NS;
	uint64_t now;
	int rc = monotonic_now_ns(&now);
	if (rc != 0)
		return rc;
	const uint64_t deadline = now + timeout_ns;

	while (ring->slots[*head].state != want) {
		rc = cond_wait_until(cv, &ring->mu, deadline);
		if (ring->slots[*head].state == want)
			break;
		if (rc == ETIMEDOUT)
			return -ETIMEDOUT;
		if (rc != 0 && rc != EINTR)
			return -rc;
	}
	return 0;
}

static void clear_slot(struct macnv_metal_ring_slot_entry *entry)
{
	entry->payload_bytes = 0u;
	entry->seq = 0u;
	entry->tag = 0u;
	entry->direction = 0u;
}

static void fill_out_slot(const struct macnv_metal_ring *ring, uint32_t idx,
                          struct macnv_metal_ring_slot *out_slot)
{
	const struct macnv_metal_ring_slot_entry *entry = &ring->slots[idx];
	out_slot->slot_index = idx;
	out_slot->byte_offset = entry->byte_offset;
	out_slot->capacity = ring->slot_stride;
	out_slot->payload_bytes = entry->payload_bytes;
	out_slot->seq = entry->seq;
	out_slot->tag = entry->tag;
	out_slot->direction = entry->direction;
}

int macnv_metal_ring_create(uint32_t slot_count, size_t slot_stride, size_t arena_size,
                            const struct macnv_metal_ring_ops *ops, void *ops_ctx,
                            macnv_metal_ring_t **out_ring)
{
	if (!out_ring)
		return -EINVAL;
	*out_ring = NULL;

	if (slot_count < 1u || slot_count > MACNV_METAL_RING_MAX_SLOTS)
		return -EINVAL;
	if (slot_stride == 0u || (slot_stride & RING_PAGE_MASK) != 0u)
		return -EINVAL;
	if (slot_stride > arena_size / (size_t)slot_count)
		return -EINVAL;

	struct macnv_metal_ring *ring = calloc(1u, sizeof(*ring));
	if (!ring)
		return -ENOMEM;

	int rc = pthread_mutex_init(&ring->mu, NULL);
	if (rc != 0)
		goto err_free;
	rc = cond_init_monotonic(&ring->not_full);
	if (rc != 0)
		goto err_mutex;
	rc = cond_init_monotonic(&ring->not_empty);
	if (rc != 0)
		goto err_not_full;

	ring->slot_count = slot_count;
	ring->slot_stride = slot_stride;
	ring->arena_size = arena_size;
	for (uint32_t i = 0u; i < slot_count; i++) {
		ring->slots[i].state = MACNV_METAL_SLOT_FREE;
		ring->slots[i].byte_offset = (size_t)i * slot_stride;
	}

	if (ops) {
		ring->ops = *ops;
		ring->ops_ctx = ops_ctx;
		if (ring->ops.retain) {
			rc = ring->ops.retain(ops_ctx);
			if (rc != 0) {
				pthread_cond_destroy(&ring->not_empty);
				pthread_cond_destroy(&ring->not_full);
				pthread_mutex_destroy(&ring->mu);
				free(ring);
				return rc;
			}
		}
	}

	*out_ring = ring;
	return 0;

err_not_full:
	pthread_cond_destroy(&ring->not_full);
err_mutex:
	pthread_mutex_destroy(&ring->mu);
err_free:
	free(ring);
	return -rc;
}

int macnv_metal_ring_destroy(macnv_metal_ring_t *ring)
{
	if (!ring)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);
	for (uint32_t i = 0u; i < ring->slot_count; i++) {
		if (ring->slots[i].state != MACNV_METAL_SLOT_FREE) {
			pthread_mutex_unlock(&ring->mu);
			return -EBUSY;
		}
	}
	pthread_mutex_unlock(&ring->mu);

	pthread_cond_destroy(&ring->not_empty);
	pthread_cond_destroy(&ring->not_full);
	pthread_mutex_destroy(&ring->mu);

	if (ring->ops.release)
		ring->ops.release(ring->ops_ctx);

	free(ring);
	return 0;
}

int macnv_metal_ring_reset(macnv_metal_ring_t *ring)
{
	if (!ring)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);
	for (uint32_t i = 0u; i < ring->slot_count; i++) {
		ring->slots[i].state = MACNV_METAL_SLOT_FREE;
		clear_slot(&ring->slots[i]);
	}
	ring->write_head = 0u;
	ring->read_head = 0u;
	ring->resets++;

	pthread_cond_broadcast(&ring->not_full);
	pthread_cond_broadcast(&ring->not_empty);
	pthread_mutex_unlock(&ring->mu);
	return 0;
}

int macnv_metal_ring_acquire_write(macnv_metal_ring_t *ring, uint64_t timeout_ns,
                                   struct macnv_metal_ring_slot *out_slot)
{
	if (!ring || !out_slot)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);
	int rc = wait_head_state(ring, &ring->not_full, &ring->write_head, MACNV_METAL_SLOT_FREE,
	                         timeout_ns);
	if (rc != 0) {
		if (rc == -EAGAIN || rc == -ETIMEDOUT)
			ring->write_stalls++;
		pthread_mutex_unlock(&ring->mu);
		return rc;
	}

	uint32_t idx = ring->write_head;
	ring->slots[idx].state = MACNV_METAL_SLOT_PRODUCER_WRITING;
	clear_slot(&ring->slots[idx]);
	ring->write_head = (idx + 1u) % ring->slot_count;
	fill_out_slot(ring, idx, out_slot);

	pthread_mutex_unlock(&ring->mu);
	return 0;
}

int macnv_metal_ring_publish(macnv_metal_ring_t *ring, uint32_t slot_index, size_t payload_bytes,
                             uint32_t direction, uint64_t tag)
{
	if (!ring || slot_index >= ring->slot_count || payload_bytes > ring->slot_stride)
		return -EINVAL;
	if (direction != MACNV_METAL_DIR_METAL_TO_NV && direction != MACNV_METAL_DIR_NV_TO_METAL)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);
	if (ring->slots[slot_index].state != MACNV_METAL_SLOT_PRODUCER_WRITING) {
		pthread_mutex_unlock(&ring->mu);
		return -EINVAL;
	}
	size_t byte_offset = ring->slots[slot_index].byte_offset;
	pthread_mutex_unlock(&ring->mu);

	/* Sync outside the lock so staged copies never block the peer thread. */
	if (ring->ops.sync) {
		int rc = ring->ops.sync(ring->ops_ctx, direction, byte_offset, payload_bytes);
		if (rc != 0) {
			pthread_mutex_lock(&ring->mu);
			ring->sync_errors++;
			pthread_mutex_unlock(&ring->mu);
			return rc;
		}
	}

	macnv_metal_barrier_publish();

	pthread_mutex_lock(&ring->mu);
	struct macnv_metal_ring_slot_entry *entry = &ring->slots[slot_index];
	if (entry->state != MACNV_METAL_SLOT_PRODUCER_WRITING) {
		/* A reset raced with this publish. */
		pthread_mutex_unlock(&ring->mu);
		return -EINVAL;
	}

	entry->seq = ++ring->next_seq;
	entry->payload_bytes = payload_bytes;
	entry->direction = direction;
	entry->tag = tag;
	entry->state = MACNV_METAL_SLOT_READY;
	ring->publishes++;
	ring->bytes_published += payload_bytes;

	pthread_cond_broadcast(&ring->not_empty);
	pthread_mutex_unlock(&ring->mu);
	return 0;
}

int macnv_metal_ring_acquire_read(macnv_metal_ring_t *ring, uint64_t timeout_ns,
                                  struct macnv_metal_ring_slot *out_slot)
{
	if (!ring || !out_slot)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);
	int rc = wait_head_state(ring, &ring->not_empty, &ring->read_head, MACNV_METAL_SLOT_READY,
	                         timeout_ns);
	if (rc != 0) {
		if (rc == -EAGAIN || rc == -ETIMEDOUT)
			ring->read_stalls++;
		pthread_mutex_unlock(&ring->mu);
		return rc;
	}

	uint32_t idx = ring->read_head;
	ring->slots[idx].state = MACNV_METAL_SLOT_CONSUMER_READING;
	ring->read_head = (idx + 1u) % ring->slot_count;
	fill_out_slot(ring, idx, out_slot);
	pthread_mutex_unlock(&ring->mu);

	macnv_metal_barrier_acquire();
	return 0;
}

int macnv_metal_ring_release_read(macnv_metal_ring_t *ring, uint32_t slot_index)
{
	if (!ring || slot_index >= ring->slot_count)
		return -EINVAL;

	pthread_mutex_lock(&ring->mu);
	if (ring->slots[slot_index].state != MACNV_METAL_SLOT_CONSUMER_READING) {
		pthread_mutex_unlock(&ring->mu);
		return -EINVAL;
	}

	ring->slots[slot_index].state = MACNV_METAL_SLOT_FREE;
	clear_slot(&ring->slots[slot_index]);
	ring->releases++;

	pthread_cond_broadcast(&ring->not_full);
	pthread_mutex_unlock(&ring->mu);
	return 0;
}

int macnv_metal_ring_get_stats(macnv_metal_ring_t *ring, struct macnv_metal_ring_stats *out_stats)
{
	if (!ring || !out_stats)
		return -EINVAL;

	struct macnv_metal_ring_stats st = {
		.slot_count = ring->slot_count,
		.slot_stride = ring->slot_stride,
		.arena_size = ring->arena_size,
	};

	pthread_mutex_lock(&ring->mu);
	for (uint32_t i = 0u; i < ring->slot_count; i++) {
		switch (ring->slots[i].state) {
		case MACNV_METAL_SLOT_FREE:
			st.free_slots++;
			break;
		case MACNV_METAL_SLOT_PRODUCER_WRITING:
			st.writing_slots++;
			break;
		case MACNV_METAL_SLOT_READY:
			st.ready_slots++;
			break;
		case MACNV_METAL_SLOT_CONSUMER_READING:
			st.reading_slots++;
			break;
		}
	}
	st.last_seq = ring->next_seq;
	st.publishes = ring->publishes;
	st.releases = ring->releases;
	st.bytes_published = ring->bytes_published;
	st.write_stalls = ring->write_stalls;
	st.read_stalls = ring->read_stalls;
	st.sync_errors = ring->sync_errors;
	st.resets = ring->resets;
	pthread_mutex_unlock(&ring->mu);

	*out_stats = st;
	return 0;
}
