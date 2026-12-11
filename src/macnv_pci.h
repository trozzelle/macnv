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

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Connect to the TinyGPU server at sock_path, select an NVIDIA GPU per
 * device_spec (see macnv_parse_device_selector; NULL means auto), and fill
 * *pci_out. selected_out may be NULL.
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

#ifdef __cplusplus
}
#endif

#endif /* MACNV_PCI_H */
