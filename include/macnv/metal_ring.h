/*
 * macnv/metal_ring.h — Pure-C11 cross-GPU N-slot FIFO handoff ring.
 *
 * SPDX-License-Identifier: MIT
 *
 * A bounded FIFO of fixed-stride slots carved out of one shared arena (typically a
 * 16 KiB-aligned macnv slab wrapped as a zero-copy MTLBuffer). A producer (Metal or the
 * NVIDIA GPU) claims a slot, fills it, and publishes it; a consumer acquires slots in strict
 * publish order and releases them back to the producer.
 *
 * Publish runs an ARM64 outer-shareable store barrier (dmb oshst) after the optional
 * buffer sync hook; acquire runs the matching load barrier (dmb oshld). Buffer ownership
 * and coherence are injected through struct macnv_metal_ring_ops so the ring has zero
 * Metal, CUDA, or macnvd dependencies and runs standalone under ASan/UBSan/TSan.
 */
#ifndef MACNV_METAL_RING_H
#define MACNV_METAL_RING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Apple Silicon page size; slot strides and wrapped buffers are multiples of it. */
#define MACNV_METAL_PAGE_SIZE (16384ULL)
#define MACNV_METAL_RING_MAX_SLOTS (64u)

/* Handoff directions passed to macnv_metal_ring_publish() and ops->sync. */
#define MACNV_METAL_DIR_METAL_TO_NV (0u)
#define MACNV_METAL_DIR_NV_TO_METAL (1u)

typedef struct macnv_metal_ring macnv_metal_ring_t;

enum macnv_metal_slot_state {
	MACNV_METAL_SLOT_FREE = 0,
	MACNV_METAL_SLOT_PRODUCER_WRITING = 1,
	MACNV_METAL_SLOT_READY = 2,
	MACNV_METAL_SLOT_CONSUMER_READING = 3,
};

struct macnv_metal_ring_slot {
	uint32_t slot_index;
	size_t byte_offset;   /* 16 KiB-aligned offset inside the backing arena */
	size_t capacity;      /* slot stride in bytes */
	size_t payload_bytes; /* valid bytes published by the producer */
	uint64_t seq;         /* monotonic publish sequence number (first publish is 1) */
	uint64_t tag;         /* caller-defined metadata (layer, step, token position) */
	uint32_t direction;   /* MACNV_METAL_DIR_* (meaningful once published) */
};

/*
 * Point-in-time snapshot. Slot-state counts reflect the moment of the call; the event
 * counters are cumulative since create and survive macnv_metal_ring_reset().
 */
struct macnv_metal_ring_stats {
	uint32_t slot_count;
	uint32_t free_slots;
	uint32_t writing_slots;
	uint32_t ready_slots;
	uint32_t reading_slots;
	size_t slot_stride;
	size_t arena_size;
	uint64_t last_seq;        /* seq of the most recent successful publish (0 if none) */
	uint64_t publishes;       /* successful macnv_metal_ring_publish() calls */
	uint64_t releases;        /* successful macnv_metal_ring_release_read() calls */
	uint64_t bytes_published; /* sum of payload_bytes over successful publishes */
	uint64_t write_stalls;    /* acquire_write returned -EAGAIN or -ETIMEDOUT */
	uint64_t read_stalls;     /* acquire_read returned -EAGAIN or -ETIMEDOUT */
	uint64_t sync_errors;     /* ops->sync failures surfaced by publish */
	uint64_t resets;          /* macnv_metal_ring_reset() calls */
};

/*
 * Injected buffer hooks. retain() is called once on create (non-zero aborts create and is
 * returned), release() once on successful destroy, and sync() on every publish with the
 * slot's direction, byte offset, and payload size. Any hook may be NULL.
 */
struct macnv_metal_ring_ops {
	int (*retain)(void *ctx);
	void (*release)(void *ctx);
	int (*sync)(void *ctx, uint32_t direction, size_t offset, size_t bytes);
};

/* ARM64 outer-shareable publish/acquire barriers (C11 fences off ARM64). */
void macnv_metal_barrier_publish(void);
void macnv_metal_barrier_acquire(void);

/*
 * Create a ring of `slot_count` (1..MACNV_METAL_RING_MAX_SLOTS) slots of `slot_stride`
 * bytes (non-zero multiple of MACNV_METAL_PAGE_SIZE) inside an arena of `arena_size`
 * bytes. Slot i starts at byte offset i * slot_stride.
 *
 * Returns 0 or a negative errno (-EINVAL, -ENOMEM, or the ops->retain error).
 */
int macnv_metal_ring_create(uint32_t slot_count, size_t slot_stride, size_t arena_size,
                            const struct macnv_metal_ring_ops *ops, void *ops_ctx,
                            macnv_metal_ring_t **out_ring);

/*
 * Destroy a ring and call ops->release. Returns -EBUSY (freeing nothing, not calling
 * release) while any slot is not FREE; call macnv_metal_ring_reset() first once both GPUs
 * are idle to abandon in-flight slots.
 */
int macnv_metal_ring_destroy(macnv_metal_ring_t *ring);

/* Return every slot to FREE and rewind both heads (caller guarantees both GPUs are idle). */
int macnv_metal_ring_reset(macnv_metal_ring_t *ring);

/*
 * Producer: claim the next slot in FIFO order (FREE -> PRODUCER_WRITING).
 * timeout_ns == 0 returns -EAGAIN when full; UINT64_MAX waits indefinitely; anything
 * else returns -ETIMEDOUT once the timeout elapses.
 */
int macnv_metal_ring_acquire_write(macnv_metal_ring_t *ring, uint64_t timeout_ns,
                                   struct macnv_metal_ring_slot *out_slot);

/*
 * Producer: validate payload_bytes <= stride and direction, run ops->sync outside the
 * ring lock, run the publish barrier, then PRODUCER_WRITING -> READY. When ops->sync
 * fails its error is returned and the slot stays PRODUCER_WRITING so publish may be retried.
 */
int macnv_metal_ring_publish(macnv_metal_ring_t *ring, uint32_t slot_index, size_t payload_bytes,
                             uint32_t direction, uint64_t tag);

/*
 * Consumer: wait for the next slot in publish order (READY -> CONSUMER_READING), then run
 * the acquire barrier. Timeout semantics match macnv_metal_ring_acquire_write().
 */
int macnv_metal_ring_acquire_read(macnv_metal_ring_t *ring, uint64_t timeout_ns,
                                  struct macnv_metal_ring_slot *out_slot);

/* Consumer: CONSUMER_READING -> FREE and wake waiting producers. */
int macnv_metal_ring_release_read(macnv_metal_ring_t *ring, uint32_t slot_index);

int macnv_metal_ring_get_stats(macnv_metal_ring_t *ring, struct macnv_metal_ring_stats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_METAL_RING_H */
