/*
 * macnv: macnvd_tinynv.h
 *
 * Production driver adapter: binds struct macnvd_ops (macnvd_cuda.h) to libtinynv over a
 * TinyGPU.app connection opened through the NVIDIA-safe device selector.
 */
#ifndef MACNVD_TINYNV_H
#define MACNVD_TINYNV_H

#include "macnvd_cuda.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The libtinynv-backed driver operations. libtinynv drives a single process-wide device, so
 * the returned table (and its state) is a singleton: create at most one macnvd_cuda_device from
 * it at a time.
 */
const struct macnvd_ops *macnvd_tinynv_ops(void);

#ifdef __cplusplus
}
#endif

#endif /* MACNVD_TINYNV_H */
