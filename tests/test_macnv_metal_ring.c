/*
 * macnv metal ring tests: argument validation and overflow guards, FIFO ordering and
 * wrap-around, timeouts, reset (including waking blocked waiters), destroy -EBUSY guard,
 * ops retain/release/sync direction+offset, stats, and a 2-thread 100k-handoff stress.
 *
 * Pure C11 with no Metal or CUDA dependencies; clean under ASan/UBSan and TSan.
 * Link with -pthread on platforms that need it.
 */

#include "macnv/metal_ring.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PAGE ((size_t)MACNV_METAL_PAGE_SIZE)

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
			return 1;                                                                  \
		}                                                                                  \
	} while (0)

struct mock_ops_ctx {
	int retain_rc;
	int retain_calls;
	int release_calls;
	int sync_calls;
	int sync_fail_once_rc;
	uint32_t last_sync_dir;
	size_t last_sync_offset;
	size_t last_sync_bytes;
};

static int mock_retain(void *ctx)
{
	struct mock_ops_ctx *m = ctx;
	m->retain_calls++;
	return m->retain_rc;
}

static void mock_release(void *ctx)
{
	struct mock_ops_ctx *m = ctx;
	m->release_calls++;
}

static int mock_sync(void *ctx, uint32_t direction, size_t offset, size_t bytes)
{
	struct mock_ops_ctx *m = ctx;
	m->sync_calls++;
	m->last_sync_dir = direction;
	m->last_sync_offset = offset;
	m->last_sync_bytes = bytes;
	if (m->sync_fail_once_rc != 0) {
		int rc = m->sync_fail_once_rc;
		m->sync_fail_once_rc = 0;
		return rc;
	}
	return 0;
}

static const struct macnv_metal_ring_ops k_mock_ops = {
	.retain = mock_retain,
	.release = mock_release,
	.sync = mock_sync,
};

static uint64_t monotonic_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void sleep_ms(unsigned ms)
{
	struct timespec ts = {.tv_sec = (time_t)(ms / 1000u),
	                      .tv_nsec = (long)(ms % 1000u) * 1000000L};
	nanosleep(&ts, NULL);
}

static int test_validation_and_overflow(void)
{
	macnv_metal_ring_t *ring = NULL;
	struct macnv_metal_ring_slot slot;
	struct macnv_metal_ring_stats st;

	CHECK(macnv_metal_ring_create(1u, PAGE, PAGE, NULL, NULL, NULL) == -EINVAL);

	/* slot_count out of range */
	CHECK(macnv_metal_ring_create(0u, PAGE, PAGE, NULL, NULL, &ring) == -EINVAL);
	CHECK(ring == NULL);
	CHECK(macnv_metal_ring_create(MACNV_METAL_RING_MAX_SLOTS + 1u, PAGE,
	                              (size_t)(MACNV_METAL_RING_MAX_SLOTS + 1u) * PAGE, NULL, NULL,
	                              &ring) == -EINVAL);
	CHECK(ring == NULL);

	/* stride zero or not a multiple of 16 KiB */
	CHECK(macnv_metal_ring_create(1u, 0u, PAGE, NULL, NULL, &ring) == -EINVAL);
	CHECK(macnv_metal_ring_create(1u, 1u, PAGE, NULL, NULL, &ring) == -EINVAL);
	CHECK(macnv_metal_ring_create(1u, 4096u, PAGE, NULL, NULL, &ring) == -EINVAL);
	CHECK(macnv_metal_ring_create(1u, PAGE + 4096u, 2u * PAGE, NULL, NULL, &ring) == -EINVAL);

	/* slot_count * stride exceeds the arena */
	CHECK(macnv_metal_ring_create(4u, PAGE, 0u, NULL, NULL, &ring) == -EINVAL);
	CHECK(macnv_metal_ring_create(4u, PAGE, 3u * PAGE, NULL, NULL, &ring) == -EINVAL);
	CHECK(macnv_metal_ring_create(4u, PAGE, 4u * PAGE - 1u, NULL, NULL, &ring) == -EINVAL);

	/* slot_count * stride would overflow size_t */
	size_t half = (SIZE_MAX / 2u) & ~(PAGE - 1u);
	CHECK(macnv_metal_ring_create(4u, half, SIZE_MAX, NULL, NULL, &ring) == -EINVAL);
	size_t over = ((SIZE_MAX / MACNV_METAL_RING_MAX_SLOTS) + PAGE) & ~(PAGE - 1u);
	CHECK(macnv_metal_ring_create(MACNV_METAL_RING_MAX_SLOTS, over, SIZE_MAX, NULL, NULL,
	                              &ring) == -EINVAL);
	CHECK(ring == NULL);

	/* NULL ring / out-pointer checks */
	CHECK(macnv_metal_ring_destroy(NULL) == -EINVAL);
	CHECK(macnv_metal_ring_reset(NULL) == -EINVAL);
	CHECK(macnv_metal_ring_acquire_write(NULL, 0u, &slot) == -EINVAL);
	CHECK(macnv_metal_ring_acquire_read(NULL, 0u, &slot) == -EINVAL);
	CHECK(macnv_metal_ring_publish(NULL, 0u, 0u, MACNV_METAL_DIR_METAL_TO_NV, 0u) == -EINVAL);
	CHECK(macnv_metal_ring_release_read(NULL, 0u) == -EINVAL);
	CHECK(macnv_metal_ring_get_stats(NULL, &st) == -EINVAL);

	/* Max-slot boundary succeeds */
	CHECK(macnv_metal_ring_create(MACNV_METAL_RING_MAX_SLOTS, PAGE,
	                              (size_t)MACNV_METAL_RING_MAX_SLOTS * PAGE, NULL, NULL,
	                              &ring) == 0);
	CHECK(ring != NULL);
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, NULL) == -EINVAL);
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, NULL) == -EINVAL);
	CHECK(macnv_metal_ring_get_stats(ring, NULL) == -EINVAL);
	CHECK(macnv_metal_ring_get_stats(ring, &st) == 0);
	CHECK(st.slot_count == MACNV_METAL_RING_MAX_SLOTS);
	CHECK(st.free_slots == MACNV_METAL_RING_MAX_SLOTS);
	CHECK(st.slot_stride == PAGE);
	CHECK(st.arena_size == (size_t)MACNV_METAL_RING_MAX_SLOTS * PAGE);
	CHECK(macnv_metal_ring_destroy(ring) == 0);
	return 0;
}

static int test_single_slot_ping_pong(void)
{
	struct mock_ops_ctx mctx;
	memset(&mctx, 0, sizeof(mctx));

	macnv_metal_ring_t *ring = NULL;
	CHECK(macnv_metal_ring_create(1u, PAGE, PAGE, &k_mock_ops, &mctx, &ring) == 0);
	CHECK(mctx.retain_calls == 1 && mctx.release_calls == 0);

	struct macnv_metal_ring_slot wslot, rslot, dummy;
	memset(&wslot, 0xAA, sizeof(wslot));
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &wslot) == 0);
	CHECK(wslot.slot_index == 0u && wslot.byte_offset == 0u && wslot.capacity == PAGE);
	CHECK(wslot.payload_bytes == 0u && wslot.seq == 0u && wslot.tag == 0u);

	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &dummy) == -EAGAIN);
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &dummy) == -EAGAIN);

	CHECK(macnv_metal_ring_publish(ring, 0u, 4096u, MACNV_METAL_DIR_METAL_TO_NV,
	                               0x1122334455667788ULL) == 0);
	CHECK(mctx.sync_calls == 1);
	CHECK(mctx.last_sync_dir == MACNV_METAL_DIR_METAL_TO_NV);
	CHECK(mctx.last_sync_offset == 0u && mctx.last_sync_bytes == 4096u);

	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &rslot) == 0);
	CHECK(rslot.slot_index == 0u && rslot.payload_bytes == 4096u && rslot.seq == 1u);
	CHECK(rslot.tag == 0x1122334455667788ULL);
	CHECK(rslot.direction == MACNV_METAL_DIR_METAL_TO_NV);

	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &dummy) == -EAGAIN);
	CHECK(macnv_metal_ring_release_read(ring, 0u) == 0);

	/* Round 2: NV -> Metal, full-capacity payload */
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &wslot) == 0);
	CHECK(macnv_metal_ring_publish(ring, 0u, PAGE, MACNV_METAL_DIR_NV_TO_METAL, 42u) == 0);
	CHECK(mctx.sync_calls == 2 && mctx.last_sync_dir == MACNV_METAL_DIR_NV_TO_METAL);
	CHECK(mctx.last_sync_bytes == PAGE);
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &rslot) == 0);
	CHECK(rslot.seq == 2u && rslot.tag == 42u && rslot.payload_bytes == PAGE);
	CHECK(rslot.direction == MACNV_METAL_DIR_NV_TO_METAL);
	CHECK(macnv_metal_ring_release_read(ring, 0u) == 0);

	CHECK(macnv_metal_ring_destroy(ring) == 0);
	CHECK(mctx.release_calls == 1);
	return 0;
}

static int test_fifo_bounds_and_states(void)
{
	enum { N = 4 };
	const size_t stride = 2u * PAGE;
	struct mock_ops_ctx mctx;
	memset(&mctx, 0, sizeof(mctx));
	macnv_metal_ring_t *ring = NULL;

	CHECK(macnv_metal_ring_create(N, stride, (size_t)N * stride, &k_mock_ops, &mctx, &ring) ==
	      0);

	struct macnv_metal_ring_slot w[N], r[N], extra;
	for (uint32_t i = 0u; i < N; i++) {
		CHECK(macnv_metal_ring_acquire_write(ring, 0u, &w[i]) == 0);
		CHECK(w[i].slot_index == i && w[i].byte_offset == (size_t)i * stride);
		CHECK(w[i].capacity == stride);
	}
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &extra) == -EAGAIN);

	/* Bounds and direction validation (never reaches ops->sync) */
	CHECK(macnv_metal_ring_publish(ring, 0u, stride + 1u, MACNV_METAL_DIR_METAL_TO_NV, 1u) ==
	      -EINVAL);
	CHECK(macnv_metal_ring_publish(ring, 0u, 1024u, 2u, 1u) == -EINVAL);
	CHECK(macnv_metal_ring_publish(ring, 0u, 1024u, UINT32_MAX, 1u) == -EINVAL);
	CHECK(macnv_metal_ring_publish(ring, N, 1024u, MACNV_METAL_DIR_METAL_TO_NV, 1u) == -EINVAL);
	CHECK(macnv_metal_ring_release_read(ring, N) == -EINVAL);
	CHECK(macnv_metal_ring_release_read(ring, 0u) == -EINVAL); /* PRODUCER_WRITING */
	CHECK(mctx.sync_calls == 0);

	/* Sync receives each slot's own direction and byte offset */
	for (uint32_t i = 0u; i < N; i++) {
		uint32_t dir = (i & 1u) ? MACNV_METAL_DIR_NV_TO_METAL : MACNV_METAL_DIR_METAL_TO_NV;
		CHECK(macnv_metal_ring_publish(ring, i, (size_t)(i + 1u) * 1024u, dir, 100u + i) ==
		      0);
		CHECK(mctx.last_sync_dir == dir);
		CHECK(mctx.last_sync_offset == (size_t)i * stride);
		CHECK(mctx.last_sync_bytes == (size_t)(i + 1u) * 1024u);
	}
	CHECK(mctx.sync_calls == N);

	/* READY slots cannot be published or released */
	CHECK(macnv_metal_ring_publish(ring, 0u, 1024u, MACNV_METAL_DIR_METAL_TO_NV, 0u) ==
	      -EINVAL);
	CHECK(macnv_metal_ring_release_read(ring, 0u) == -EINVAL);

	struct macnv_metal_ring_stats st;
	CHECK(macnv_metal_ring_get_stats(ring, &st) == 0);
	CHECK(st.ready_slots == N && st.free_slots == 0u && st.writing_slots == 0u);
	CHECK(st.publishes == N && st.last_seq == N);
	CHECK(st.bytes_published == (1u + 2u + 3u + 4u) * 1024u);
	CHECK(st.write_stalls == 1u);

	for (uint32_t i = 0u; i < N; i++) {
		uint32_t dir = (i & 1u) ? MACNV_METAL_DIR_NV_TO_METAL : MACNV_METAL_DIR_METAL_TO_NV;
		CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r[i]) == 0);
		CHECK(r[i].slot_index == i && r[i].byte_offset == (size_t)i * stride);
		CHECK(r[i].payload_bytes == (size_t)(i + 1u) * 1024u);
		CHECK(r[i].seq == (uint64_t)(i + 1u) && r[i].tag == 100u + i);
		CHECK(r[i].direction == dir);
	}
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &extra) == -EAGAIN);
	CHECK(macnv_metal_ring_publish(ring, 0u, 1024u, MACNV_METAL_DIR_METAL_TO_NV, 0u) ==
	      -EINVAL); /* CONSUMER_READING */

	CHECK(macnv_metal_ring_get_stats(ring, &st) == 0);
	CHECK(st.reading_slots == N && st.read_stalls == 1u);

	for (uint32_t i = 0u; i < N; i++)
		CHECK(macnv_metal_ring_release_read(ring, i) == 0);
	CHECK(macnv_metal_ring_release_read(ring, 0u) == -EINVAL); /* FREE */
	CHECK(macnv_metal_ring_publish(ring, 0u, 1024u, MACNV_METAL_DIR_METAL_TO_NV, 0u) ==
	      -EINVAL);

	/* A later slot published first must not leapfrog the read head */
	struct macnv_metal_ring_slot a0, a1, r0, r1;
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &a0) == 0);
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &a1) == 0);
	CHECK(a0.slot_index == 0u && a1.slot_index == 1u);
	CHECK(macnv_metal_ring_publish(ring, 1u, 512u, MACNV_METAL_DIR_METAL_TO_NV, 201u) == 0);
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r0) == -EAGAIN);
	CHECK(macnv_metal_ring_publish(ring, 0u, 256u, MACNV_METAL_DIR_METAL_TO_NV, 200u) == 0);
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r0) == 0);
	CHECK(r0.slot_index == 0u && r0.tag == 200u && r0.payload_bytes == 256u);
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r1) == 0);
	CHECK(r1.slot_index == 1u && r1.tag == 201u && r1.payload_bytes == 512u);
	/* seq follows publish order, not slot order */
	CHECK(r1.seq + 1u == r0.seq);
	CHECK(macnv_metal_ring_release_read(ring, 1u) == 0); /* release order is free-form */
	CHECK(macnv_metal_ring_release_read(ring, 0u) == 0);

	CHECK(macnv_metal_ring_get_stats(ring, &st) == 0);
	CHECK(st.free_slots == N && st.publishes == N + 2u && st.releases == N + 2u);

	CHECK(macnv_metal_ring_destroy(ring) == 0);
	CHECK(mctx.release_calls == 1);
	return 0;
}

static int test_wrap_around_many_laps(void)
{
	const uint32_t n = MACNV_METAL_RING_MAX_SLOTS;
	const uint32_t laps = 5u;
	macnv_metal_ring_t *ring = NULL;
	CHECK(macnv_metal_ring_create(n, PAGE, (size_t)n * PAGE + PAGE, NULL, NULL, &ring) == 0);

	/* Keep the ring half full while cycling so both heads wrap repeatedly. */
	const uint32_t depth = n / 2u + 3u;
	uint64_t produced = 0u, consumed = 0u;
	const uint64_t total = (uint64_t)n * laps;
	struct macnv_metal_ring_slot s;

	while (consumed < total) {
		while (produced < total && produced - consumed < depth) {
			CHECK(macnv_metal_ring_acquire_write(ring, 0u, &s) == 0);
			CHECK(s.slot_index == (uint32_t)(produced % n));
			CHECK(s.byte_offset == (size_t)(produced % n) * PAGE);
			uint32_t dir = (uint32_t)(produced & 1u);
			CHECK(macnv_metal_ring_publish(ring, s.slot_index,
			                               (size_t)(produced % PAGE), dir,
			                               produced) == 0);
			produced++;
		}
		CHECK(macnv_metal_ring_acquire_read(ring, 0u, &s) == 0);
		CHECK(s.slot_index == (uint32_t)(consumed % n));
		CHECK(s.seq == consumed + 1u && s.tag == consumed);
		CHECK(s.direction == (uint32_t)(consumed & 1u));
		CHECK(s.payload_bytes == (size_t)(consumed % PAGE));
		CHECK(macnv_metal_ring_release_read(ring, s.slot_index) == 0);
		consumed++;
	}

	struct macnv_metal_ring_stats st;
	CHECK(macnv_metal_ring_get_stats(ring, &st) == 0);
	CHECK(st.publishes == total && st.releases == total && st.last_seq == total);
	CHECK(st.free_slots == n);
	CHECK(macnv_metal_ring_destroy(ring) == 0);
	return 0;
}

static int test_timeout_behavior(void)
{
	macnv_metal_ring_t *ring = NULL;
	struct macnv_metal_ring_slot slot;
	const uint64_t wait_ns = 5000000ULL; /* 5 ms */
	const uint64_t min_ns = 4000000ULL;

	CHECK(macnv_metal_ring_create(2u, PAGE, 2u * PAGE, NULL, NULL, &ring) == 0);

	uint64_t t0 = monotonic_ns();
	CHECK(macnv_metal_ring_acquire_read(ring, wait_ns, &slot) == -ETIMEDOUT);
	CHECK(monotonic_ns() - t0 >= min_ns);

	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &slot) == 0);
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &slot) == 0);

	t0 = monotonic_ns();
	CHECK(macnv_metal_ring_acquire_write(ring, wait_ns, &slot) == -ETIMEDOUT);
	CHECK(monotonic_ns() - t0 >= min_ns);

	/* Non-blocking probes on a full/empty ring count as stalls too. */
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &slot) == -EAGAIN);
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &slot) == -EAGAIN);

	struct macnv_metal_ring_stats st;
	CHECK(macnv_metal_ring_get_stats(ring, &st) == 0);
	CHECK(st.read_stalls == 2u && st.write_stalls == 2u && st.writing_slots == 2u);

	CHECK(macnv_metal_ring_reset(ring) == 0);
	CHECK(macnv_metal_ring_destroy(ring) == 0);
	return 0;
}

struct waiter_ctx {
	macnv_metal_ring_t *ring;
	uint64_t timeout_ns;
	bool reader;
	atomic_int started;
	int rc;
	struct macnv_metal_ring_slot slot;
};

static void *waiter_thread(void *arg)
{
	struct waiter_ctx *w = arg;
	atomic_store(&w->started, 1);
	w->rc = w->reader ? macnv_metal_ring_acquire_read(w->ring, w->timeout_ns, &w->slot)
	                  : macnv_metal_ring_acquire_write(w->ring, w->timeout_ns, &w->slot);
	return NULL;
}

static int test_blocking_waiters_wake(void)
{
	macnv_metal_ring_t *ring = NULL;
	CHECK(macnv_metal_ring_create(2u, PAGE, 2u * PAGE, NULL, NULL, &ring) == 0);

	/* Indefinite reader wakes on publish. */
	struct waiter_ctx rw;
	memset(&rw, 0, sizeof(rw));
	rw.ring = ring;
	rw.timeout_ns = UINT64_MAX;
	rw.reader = true;
	pthread_t th;
	CHECK(pthread_create(&th, NULL, waiter_thread, &rw) == 0);
	while (!atomic_load(&rw.started))
		sleep_ms(1u);
	sleep_ms(10u);

	struct macnv_metal_ring_slot s;
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &s) == 0);
	CHECK(macnv_metal_ring_publish(ring, s.slot_index, 64u, MACNV_METAL_DIR_NV_TO_METAL, 7u) ==
	      0);
	CHECK(pthread_join(th, NULL) == 0);
	CHECK(rw.rc == 0 && rw.slot.tag == 7u && rw.slot.direction == MACNV_METAL_DIR_NV_TO_METAL);
	CHECK(macnv_metal_ring_release_read(ring, rw.slot.slot_index) == 0);

	/* Timed writer on a full ring wakes on release_read. */
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &s) == 0);
	CHECK(macnv_metal_ring_publish(ring, s.slot_index, 64u, MACNV_METAL_DIR_METAL_TO_NV, 8u) ==
	      0);
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &s) == 0);

	struct waiter_ctx ww;
	memset(&ww, 0, sizeof(ww));
	ww.ring = ring;
	ww.timeout_ns = 5000000000ULL;
	CHECK(pthread_create(&th, NULL, waiter_thread, &ww) == 0);
	while (!atomic_load(&ww.started))
		sleep_ms(1u);
	sleep_ms(10u);

	struct macnv_metal_ring_slot r;
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r) == 0);
	CHECK(r.tag == 8u);
	CHECK(macnv_metal_ring_release_read(ring, r.slot_index) == 0);
	CHECK(pthread_join(th, NULL) == 0);
	CHECK(ww.rc == 0 && ww.slot.slot_index == r.slot_index);

	/* Indefinite writer on a full ring wakes on reset and claims slot 0. */
	struct waiter_ctx rst;
	memset(&rst, 0, sizeof(rst));
	rst.ring = ring;
	rst.timeout_ns = UINT64_MAX;
	CHECK(pthread_create(&th, NULL, waiter_thread, &rst) == 0);
	while (!atomic_load(&rst.started))
		sleep_ms(1u);
	sleep_ms(10u);
	CHECK(macnv_metal_ring_reset(ring) == 0);
	CHECK(pthread_join(th, NULL) == 0);
	CHECK(rst.rc == 0 && rst.slot.slot_index == 0u);

	CHECK(macnv_metal_ring_reset(ring) == 0);
	CHECK(macnv_metal_ring_destroy(ring) == 0);
	return 0;
}

static int test_destroy_busy_and_reset(void)
{
	struct mock_ops_ctx mctx;
	memset(&mctx, 0, sizeof(mctx));

	/* ops->retain failure rolls back without calling release */
	mctx.retain_rc = -EIO;
	macnv_metal_ring_t *ring = NULL;
	CHECK(macnv_metal_ring_create(2u, PAGE, 2u * PAGE, &k_mock_ops, &mctx, &ring) == -EIO);
	CHECK(ring == NULL && mctx.retain_calls == 1 && mctx.release_calls == 0);

	memset(&mctx, 0, sizeof(mctx));
	CHECK(macnv_metal_ring_create(2u, PAGE, 2u * PAGE, &k_mock_ops, &mctx, &ring) == 0);
	CHECK(mctx.retain_calls == 1);

	struct macnv_metal_ring_slot w, r;
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &w) == 0);
	CHECK(macnv_metal_ring_destroy(ring) == -EBUSY); /* PRODUCER_WRITING */
	CHECK(macnv_metal_ring_publish(ring, w.slot_index, 64u, MACNV_METAL_DIR_METAL_TO_NV, 1u) ==
	      0);
	CHECK(macnv_metal_ring_destroy(ring) == -EBUSY); /* READY */
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r) == 0);
	CHECK(macnv_metal_ring_destroy(ring) == -EBUSY); /* CONSUMER_READING */
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &w) == 0);
	CHECK(w.slot_index == 1u);
	CHECK(macnv_metal_ring_destroy(ring) == -EBUSY);
	CHECK(mctx.release_calls == 0);

	CHECK(macnv_metal_ring_reset(ring) == 0);

	/* Both heads rewound; seq keeps counting across reset. */
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &w) == 0);
	CHECK(w.slot_index == 0u);
	CHECK(macnv_metal_ring_publish(ring, 0u, 32u, MACNV_METAL_DIR_NV_TO_METAL, 9u) == 0);
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r) == 0);
	CHECK(r.slot_index == 0u && r.seq == 2u && r.tag == 9u);

	struct macnv_metal_ring_stats st;
	CHECK(macnv_metal_ring_get_stats(ring, &st) == 0);
	CHECK(st.resets == 1u && st.publishes == 2u && st.reading_slots == 1u);
	CHECK(st.free_slots == 1u);

	CHECK(macnv_metal_ring_reset(ring) == 0);
	CHECK(macnv_metal_ring_get_stats(ring, &st) == 0);
	CHECK(st.resets == 2u && st.free_slots == 2u && st.publishes == 2u);

	/* A release_read after reset has nothing to release. */
	CHECK(macnv_metal_ring_release_read(ring, r.slot_index) == -EINVAL);

	CHECK(macnv_metal_ring_destroy(ring) == 0);
	CHECK(mctx.release_calls == 1);

	/* Rings without ops (or with partial ops) create and destroy cleanly. */
	struct macnv_metal_ring_ops sync_only = {.sync = mock_sync};
	memset(&mctx, 0, sizeof(mctx));
	CHECK(macnv_metal_ring_create(1u, PAGE, PAGE, &sync_only, &mctx, &ring) == 0);
	CHECK(macnv_metal_ring_destroy(ring) == 0);
	CHECK(mctx.retain_calls == 0 && mctx.release_calls == 0);
	return 0;
}

static int test_sync_failure_keeps_writer_ownership(void)
{
	struct mock_ops_ctx mctx;
	memset(&mctx, 0, sizeof(mctx));
	mctx.sync_fail_once_rc = -EIO;

	macnv_metal_ring_t *ring = NULL;
	CHECK(macnv_metal_ring_create(2u, PAGE, 2u * PAGE, &k_mock_ops, &mctx, &ring) == 0);

	struct macnv_metal_ring_slot w, r;
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &w) == 0);
	CHECK(macnv_metal_ring_publish(ring, 0u, 2048u, MACNV_METAL_DIR_METAL_TO_NV, 0xCAFEu) ==
	      -EIO);
	CHECK(mctx.sync_calls == 1);

	/* Still PRODUCER_WRITING: neither readable nor destroyable */
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r) == -EAGAIN);
	CHECK(macnv_metal_ring_destroy(ring) == -EBUSY);

	struct macnv_metal_ring_stats st;
	CHECK(macnv_metal_ring_get_stats(ring, &st) == 0);
	CHECK(st.sync_errors == 1u && st.publishes == 0u && st.writing_slots == 1u);

	CHECK(macnv_metal_ring_publish(ring, 0u, 2048u, MACNV_METAL_DIR_METAL_TO_NV, 0xCAFEu) == 0);
	CHECK(mctx.sync_calls == 2);
	CHECK(macnv_metal_ring_acquire_read(ring, 0u, &r) == 0);
	CHECK(r.seq == 1u && r.tag == 0xCAFEu && r.payload_bytes == 2048u);
	CHECK(macnv_metal_ring_release_read(ring, r.slot_index) == 0);

	/* Reset recovers from an unretried sync failure. */
	mctx.sync_fail_once_rc = -EIO;
	CHECK(macnv_metal_ring_acquire_write(ring, 0u, &w) == 0);
	CHECK(macnv_metal_ring_publish(ring, w.slot_index, 128u, MACNV_METAL_DIR_NV_TO_METAL, 1u) ==
	      -EIO);
	CHECK(macnv_metal_ring_reset(ring) == 0);
	CHECK(macnv_metal_ring_destroy(ring) == 0);
	CHECK(mctx.release_calls == 1);
	return 0;
}

#define STRESS_HANDOFFS 100000u
#define STRESS_SLOTS 4u
#define STRESS_WORDS 8u

struct stress_ctx {
	macnv_metal_ring_t *ring;
	uint8_t *arena;
	atomic_uint_fast64_t sync_count;
	atomic_uint_fast64_t sync_dir_errors;
	int prod_err;
	int cons_err;
};

static int stress_sync(void *ctx, uint32_t direction, size_t offset, size_t bytes)
{
	struct stress_ctx *sc = ctx;
	atomic_fetch_add_explicit(&sc->sync_count, 1u, memory_order_relaxed);
	if (direction > MACNV_METAL_DIR_NV_TO_METAL || offset % PAGE != 0u || bytes != PAGE)
		atomic_fetch_add_explicit(&sc->sync_dir_errors, 1u, memory_order_relaxed);
	return 0;
}

static uint64_t stress_word(uint64_t iter, uint32_t slot_idx, uint32_t w)
{
	uint64_t x = (iter + 1u) * 0x9E3779B97F4A7C15ULL;
	x ^= ((uint64_t)slot_idx << 48) | ((uint64_t)w << 32) | 0xA5A55A5AULL;
	x ^= x >> 30;
	x *= 0xBF58476D1CE4E5B9ULL;
	x ^= x >> 27;
	return x;
}

static void *stress_producer(void *arg)
{
	struct stress_ctx *sc = arg;
	for (uint64_t iter = 0u; iter < STRESS_HANDOFFS; iter++) {
		struct macnv_metal_ring_slot s;
		int rc = macnv_metal_ring_acquire_write(sc->ring, 5000000000ULL, &s);
		if (rc != 0) {
			sc->prod_err = rc;
			return NULL;
		}
		uint64_t *words = (uint64_t *)(sc->arena + s.byte_offset);
		for (uint32_t w = 0u; w < STRESS_WORDS; w++)
			words[w] = stress_word(iter, s.slot_index, w);
		/* Stamp the last word of the slot to verify stride bounds. */
		words[PAGE / sizeof(uint64_t) - 1u] = stress_word(iter, s.slot_index, 0xFFFFu);

		uint32_t dir = (uint32_t)(iter & 1u);
		rc = macnv_metal_ring_publish(sc->ring, s.slot_index, PAGE, dir,
		                              (iter << 8) | s.slot_index);
		if (rc != 0) {
			sc->prod_err = rc;
			return NULL;
		}
	}
	return NULL;
}

static void *stress_consumer(void *arg)
{
	struct stress_ctx *sc = arg;
	for (uint64_t iter = 0u; iter < STRESS_HANDOFFS; iter++) {
		struct macnv_metal_ring_slot s;
		int rc = macnv_metal_ring_acquire_read(sc->ring, 5000000000ULL, &s);
		if (rc != 0) {
			sc->cons_err = rc;
			return NULL;
		}
		uint32_t exp_slot = (uint32_t)(iter % STRESS_SLOTS);
		if (s.slot_index != exp_slot || s.byte_offset != (size_t)exp_slot * PAGE ||
		    s.capacity != PAGE || s.payload_bytes != PAGE || s.seq != iter + 1u ||
		    s.tag != ((iter << 8) | exp_slot) || s.direction != (uint32_t)(iter & 1u)) {
			fprintf(stderr, "consumer metadata mismatch iter=%llu\n",
			        (unsigned long long)iter);
			sc->cons_err = -EPROTO;
			return NULL;
		}
		const uint64_t *words = (const uint64_t *)(sc->arena + s.byte_offset);
		for (uint32_t w = 0u; w < STRESS_WORDS; w++) {
			if (words[w] != stress_word(iter, s.slot_index, w)) {
				sc->cons_err = -EILSEQ;
				return NULL;
			}
		}
		if (words[PAGE / sizeof(uint64_t) - 1u] !=
		    stress_word(iter, s.slot_index, 0xFFFFu)) {
			sc->cons_err = -EILSEQ;
			return NULL;
		}
		rc = macnv_metal_ring_release_read(sc->ring, s.slot_index);
		if (rc != 0) {
			sc->cons_err = rc;
			return NULL;
		}
	}
	return NULL;
}

static int test_two_thread_stress_100k(void)
{
	const size_t arena_size = (size_t)STRESS_SLOTS * PAGE;
	uint8_t *arena = calloc(1u, arena_size);
	CHECK(arena != NULL);

	struct stress_ctx sc;
	memset(&sc, 0, sizeof(sc));
	sc.arena = arena;
	atomic_init(&sc.sync_count, 0u);
	atomic_init(&sc.sync_dir_errors, 0u);

	struct macnv_metal_ring_ops ops = {.sync = stress_sync};
	CHECK(macnv_metal_ring_create(STRESS_SLOTS, PAGE, arena_size, &ops, &sc, &sc.ring) == 0);

	pthread_t prod, cons;
	CHECK(pthread_create(&prod, NULL, stress_producer, &sc) == 0);
	CHECK(pthread_create(&cons, NULL, stress_consumer, &sc) == 0);
	CHECK(pthread_join(prod, NULL) == 0);
	CHECK(pthread_join(cons, NULL) == 0);

	CHECK(sc.prod_err == 0 && sc.cons_err == 0);
	CHECK(atomic_load(&sc.sync_count) == STRESS_HANDOFFS);
	CHECK(atomic_load(&sc.sync_dir_errors) == 0u);

	struct macnv_metal_ring_stats st;
	CHECK(macnv_metal_ring_get_stats(sc.ring, &st) == 0);
	CHECK(st.publishes == STRESS_HANDOFFS && st.releases == STRESS_HANDOFFS);
	CHECK(st.bytes_published == (uint64_t)STRESS_HANDOFFS * PAGE);
	CHECK(st.free_slots == STRESS_SLOTS);

	CHECK(macnv_metal_ring_destroy(sc.ring) == 0);
	free(arena);
	return 0;
}

int main(void)
{
	static const struct {
		const char *name;
		int (*fn)(void);
	} suites[] = {
		{"validation_and_overflow", test_validation_and_overflow},
		{"single_slot_ping_pong", test_single_slot_ping_pong},
		{"fifo_bounds_and_states", test_fifo_bounds_and_states},
		{"wrap_around_many_laps", test_wrap_around_many_laps},
		{"timeout_behavior", test_timeout_behavior},
		{"blocking_waiters_wake", test_blocking_waiters_wake},
		{"destroy_busy_and_reset", test_destroy_busy_and_reset},
		{"sync_failure_keeps_writer_ownership", test_sync_failure_keeps_writer_ownership},
		{"two_thread_stress_100k", test_two_thread_stress_100k},
	};
	const size_t n = sizeof(suites) / sizeof(suites[0]);

	size_t failed = 0u;
	for (size_t i = 0u; i < n; i++) {
		int rc = suites[i].fn();
		printf("[%s] %s\n", rc == 0 ? "PASS" : "FAIL", suites[i].name);
		if (rc != 0)
			failed++;
	}
	printf("macnv_metal_ring: %zu/%zu suites passed\n", n - failed, n);
	return failed == 0u ? 0 : 1;
}
