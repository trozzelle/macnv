/*
 * macnv: macnvd_tinynv.h
 *
 * Production driver adapter: binds struct macnvd_ops (macnvd_cuda.h) and struct macnvd_vk_ops
 * (macnvd_vk.h) to libtinynv over a TinyGPU.app connection opened through the NVIDIA-safe device
 * selector.
 */
#ifndef MACNVD_TINYNV_H
#define MACNVD_TINYNV_H

#include "macnvd_cuda.h"
#include "macnvd_power.h"
#include "macnvd_vk.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The libtinynv-backed driver operations. libtinynv drives a single process-wide device, so
 * the returned table (and its state) is a singleton: create at most one macnvd_cuda_device from
 * it at a time.
 */
const struct macnvd_ops *macnvd_tinynv_ops(void);

/*
 * The libtinynv-backed Vulkan operations, over the device macnvd_tinynv_ops() brought up: use
 * them only while that macnvd_cuda_device exists. Host memory a client may map (semaphore pages,
 * GART BOs) comes from the same client-exportable slab pool as MACNV_OP_SLAB_ALLOC.
 */
const struct macnvd_vk_ops *macnvd_tinynv_vk_ops(void);

/* Read-only RUSD power hardware backend for macnvd_power. */
const struct macnv_power_hw_ops *macnvd_tinynv_power_hw_ops(void);

#ifdef __cplusplus
}
#endif

#endif /* MACNVD_TINYNV_H */
