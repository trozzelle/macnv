/*
 * macnv: macnvd_vk.h
 *
 * Daemon backend for the Wire v3 Vulkan opcodes (0x001..0x00F): per-connection VMs, BOs,
 * channels and sync objects, NOREPLY error latching for VK_EXEC, VK_VM_BIND requests queued
 * behind GPU or CPU semaphore waits, and VK_SYNC_WAIT replies deferred until the semaphores are
 * reached or the wait times out, so one waiting client never stalls the daemon's poll loop.
 *
 * The backend reaches the GPU only through struct macnvd_vk_ops, so the whole protocol layer
 * runs offline against a mock (tests/test_macnvd_vk.c); the production adapter is
 * macnvd_tinynv_vk_ops() in macnvd_tinynv.h.
 *
 * A Vulkan client is one connection, the same connection as its macnvd_cuda client: host memory
 * it may map (a VM's semaphore page, GART BOs) is allocated under that client's owner id and
 * peer process, a slab's fd goes out at most once per connection whichever backend sends it,
 * and the slabs are retained after disconnect until the peer process exits, exactly as for
 * MACNV_OP_SLAB_ALLOC. Destroy a connection's Vulkan client before its CUDA client.
 *
 * Not thread-safe: every call is made from the daemon's single poll loop.
 */
#ifndef MACNVD_VK_H
#define MACNVD_VK_H

#include "macnv/wire.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct macnvd_vk_device;
struct macnvd_vk_client;
struct macnvd_cuda_device;
struct macnv_client;

/* Host memory exported to one client: a slice of a slab whose fd the client may map. */
struct macnvd_vk_mem {
	void *drv;                /* driver handle, consumed by gart_free / gart_forget */
	uint32_t slab_id;         /* < MACNV_MAX_WIRE_SLABS */
	int shm_fd;               /* the slab's fd, owned by the driver */
	uint64_t slab_total_size; /* bytes */
	uint64_t slab_offset;     /* the slice's offset in the slab */
	uint64_t size;            /* the slice's bytes */
};

/* A semaphore wait or signal on one slot of a VM's semaphore page. */
struct macnvd_vk_sem_op {
	uint32_t slot;
	uint32_t reserved;
	uint64_t value;
};

/*
 * Driver operations. Every callback returns 0 or a negated Linux errno (-MACNV_LX_*); every one
 * is required. Driver handles (void *) never leave the daemon. -MACNV_LX_EINVAL from a map,
 * unmap or sparse call means nothing was changed; any other failure may have changed part of
 * the range.
 */
struct macnvd_vk_ops {
	void *ctx;
	int (*get_info)(void *ctx, struct macnv_vk_info_resp *out);
	int (*timestamp)(void *ctx, uint64_t *ns_out);

	/*
	 * A VM whose semaphore page (MACNV_VK_SEM_PAGE_BYTES, cleared) is host memory of owner_id /
	 * peer_pid, described in *sem_out. vm_destroy always consumes the VM: 0 means everything it
	 * mapped is unreachable by the GPU and its page is released; otherwise the driver keeps the
	 * page (never reused) and whatever the VM mapped may still be reached.
	 */
	int (*vm_create)(void *ctx, uint64_t owner_id, int32_t peer_pid, void **vm_out,
	                 struct macnvd_vk_mem *sem_out);
	int (*vm_destroy)(void *ctx, void *vm);
	int (*sem_alloc)(void *ctx, void *vm, uint64_t initial, uint32_t *slot_out);
	int (*sem_free)(void *ctx, void *vm, uint32_t slot);
	int (*sem_read)(void *ctx, void *vm, uint32_t slot, uint64_t *value_out);
	int (*sem_write)(void *ctx, void *vm, uint32_t slot, uint64_t value);

	/* Video memory, cleared. vram_free consumes the BO even when it fails. vram_forget gives up
	 * a BO a VM that could not be torn down may still map: its memory is never reused. */
	int (*vram_alloc)(void *ctx, uint64_t size, uint64_t align, void **bo_out,
	                  uint64_t *size_out);
	int (*vram_free)(void *ctx, void *bo);
	void (*vram_forget)(void *ctx, void *bo);

	/* Host memory of owner_id / peer_pid, cleared. gart_free consumes out->drv and returns the
	 * memory to its pool; gart_forget consumes it and never reuses the memory. */
	int (*gart_alloc)(void *ctx, uint64_t owner_id, int32_t peer_pid, uint64_t size,
	                  struct macnvd_vk_mem *out);
	int (*gart_free)(void *ctx, void *drv);
	void (*gart_forget)(void *ctx, void *drv);

	int (*map_vram)(void *ctx, void *vm, uint64_t va, uint64_t size, void *bo,
	                uint64_t bo_offset, uint8_t pte_kind);
	int (*map_gart)(void *ctx, void *vm, uint64_t va, uint64_t size, void *drv, uint64_t offset,
	                uint8_t pte_kind);
	int (*map_sparse)(void *ctx, void *vm, uint64_t va, uint64_t size);
	int (*unmap)(void *ctx, void *vm, uint64_t va, uint64_t size);

	/* chan_destroy drains the channel (bounded) and always consumes it; non-zero means it was
	 * not freed and keeps its VM from being torn down. */
	int (*chan_create)(void *ctx, void *vm, uint32_t engine_mask, void **chan_out);
	int (*chan_destroy)(void *ctx, void *chan);
	int (*submit)(void *ctx, void *chan, const struct macnvd_vk_sem_op *waits, uint32_t nwaits,
	              const struct macnv_vk_push *pushes, uint32_t npushes,
	              const struct macnvd_vk_sem_op *signals, uint32_t nsignals);
};

/*
 * Create the backend over a running CUDA device (whose clients the Vulkan clients share). ops
 * and cuda must outlive it. Returns 0 or a negated Linux errno.
 */
int macnvd_vk_create(const struct macnvd_vk_ops *ops, struct macnvd_cuda_device *cuda,
                     struct macnvd_vk_device **out);

/* Every client must already have been destroyed. */
void macnvd_vk_destroy(struct macnvd_vk_device *vk);

/*
 * Serve one Vulkan request (0x001..0x00F) from the connection peer_fd. *cuda_slot is the
 * connection's CUDA client, created (peer process unknown) when NULL; *slot is its Vulkan
 * client, created on first use. Replies go to peer_fd with macnv_wire_send(), except a
 * VK_SYNC_WAIT that is not yet satisfied, which macnvd_vk_tick() answers later.
 */
void macnvd_vk_handle(struct macnvd_vk_device *vk, int peer_fd, struct macnv_client **cuda_slot,
                      struct macnvd_vk_client **slot, const struct macnv_msg_hdr *hdr,
                      const uint8_t *payload);

/*
 * Run every queued VK_VM_BIND whose waits are reached (in order, per VM), then answer every
 * pending VK_SYNC_WAIT that is satisfied (0) or past its deadline (-MACNV_LX_ETIME). now_ns is
 * macnvd_vk_now_ns() time. A client whose deferred reply could not be sent is marked broken.
 */
void macnvd_vk_tick(struct macnvd_vk_device *vk, uint64_t now_ns);

/* The poll() timeout the daemon may sleep for: -1 with nothing pending, 0 when something is
 * already due, else 1 ms (semaphores the GPU releases are polled). */
int macnvd_vk_poll_timeout_ms(struct macnvd_vk_device *vk);

uint64_t macnvd_vk_now_ns(void);

/* Whether a deferred reply to this client failed to send: drop the connection. */
bool macnvd_vk_client_broken(const struct macnvd_vk_client *c);

/*
 * Release everything a client owns (crash-safe disconnect cleanup), in reverse order: pending
 * waits and queued binds are cancelled, channels drained and destroyed, syncs and VMs
 * destroyed, then BOs freed. Memory a VM that could not be torn down may still reach is never
 * reused. Call before the connection's macnvd_cuda_client_destroy().
 */
void macnvd_vk_client_destroy(struct macnvd_vk_client *c);

#ifdef __cplusplus
}
#endif

#endif /* MACNVD_VK_H */
