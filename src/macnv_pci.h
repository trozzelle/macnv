/*
 * macnv: macnv_pci.h
 *
 * TinyGPU.app PCI backend for libtinynv that talks to a device chosen by the
 * NVIDIA-safe selector (tinygpu_select.h). Every request is addressed to the
 * selected device, so multi-device TinyGPU servers are driven correctly.
 */
#ifndef MACNV_PCI_H
#define MACNV_PCI_H

#include "tinygpu_select.h"
#include "tinynv_pci.h"

#include <stdbool.h>

struct macnv_slab_pool;
struct macnv_slab_pool_config;

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Attach to the TinyGPU server at sock_path. NULL or empty starts a private
 * server (MACNV_TINYGPU_APP names a bundle or executable) owned by the PCI
 * backend until close. Select an NVIDIA GPU per device_spec (NULL means auto)
 * and fill *pci_out. selected_out may be NULL.
 *
 * Returns 0 or a negative errno (-EINVAL for a bad device_spec, -ENODEV when no
 * matching GPU is attached, -EIO on transport failure). Failures also record a
 * message for tinynv_last_error().
 */
int macnv_pci_open_tinygpu(const char *sock_path, const char *device_spec,
                           struct macnv_tinygpu_selected *selected_out, tinynv_pci_t *pci_out);

/*
 * Same, over an already connected TinyGPU socket. On success pci_out owns
 * sock_fd (released by pci_out->close); on failure the caller keeps it.
 */
int macnv_pci_open_tinygpu_fd(int sock_fd, const char *device_spec,
                              struct macnv_tinygpu_selected *selected_out, tinynv_pci_t *pci_out);

/*
 * Same as above, additionally creating persistent macnv_slab_pools over TinyGPU's
 * CMD_MAP_SYSMEM_FD. Either config may be NULL to skip that pool.
 *
 * internal_cfg: the daemon-private pool that serves every libtinynv DMA allocation (GSP
 * queues, boot memory, sensors, copy staging). Its slabs and fds never leave the daemon. With
 * NULL, libtinynv DMA uses one TinyGPU mapping per allocation.
 *
 * client_cfg: the client-exportable pool for MACNV_OP_SLAB_* pinned host memory. It shares no
 * slab with the internal pool, so clients can never map daemon DMA memory and exhausting it
 * never starves libtinynv.
 *
 * Pool creation failures return the adapter's error (-EIO on transport failure, -ENOSPC when
 * the server's mapping budget is exhausted, -ENOMEM otherwise).
 */
int macnv_pci_open_tinygpu_with_slabs(const char *sock_path, const char *device_spec,
                                      const struct macnv_slab_pool_config *internal_cfg,
                                      const struct macnv_slab_pool_config *client_cfg,
                                      struct macnv_tinygpu_selected *selected_out,
                                      tinynv_pci_t *pci_out);

int macnv_pci_open_tinygpu_fd_with_slabs(int sock_fd, const char *device_spec,
                                         const struct macnv_slab_pool_config *internal_cfg,
                                         const struct macnv_slab_pool_config *client_cfg,
                                         struct macnv_tinygpu_selected *selected_out,
                                         tinynv_pci_t *pci_out);

/* Private daemon mode only, under the GPU lock and before opening the GPU.
 * The setter copies the path (NULL disables recording) and returns a negative
 * errno on failure. Keep the lock until the backend closes. */
int macnv_pci_set_server_record_path(const char *path);
void macnv_pci_reap_stale_server(const char *path);

/* Install before opening the GPU. Only one-shot tools also use this for stop signals. */
void macnv_pci_install_crash_handlers(bool include_stop);

/* Fatal signal handlers only: stop the private server without waiting or freeing memory. */
void macnv_pci_crash_cleanup_async_safe(void);

/* Pools owned by an open TinyGPU backend (NULL when not created or not a TinyGPU backend). */
struct macnv_slab_pool *macnv_pci_get_internal_slab_pool(const tinynv_pci_t *pci);
struct macnv_slab_pool *macnv_pci_get_client_slab_pool(const tinynv_pci_t *pci);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_PCI_H */
