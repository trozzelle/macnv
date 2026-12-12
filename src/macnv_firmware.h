#ifndef MACNV_FIRMWARE_H
#define MACNV_FIRMWARE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct macnv_fw_entry {
	const char *chip_dir;
	const char *name;
	const char *sha256;
};

int macnv_firmware_resolve(const char *explicit_dir, const char *exe_path, char *out_root,
                           size_t out_root_sz);

int macnv_firmware_verify_chip(const char *fw_root, const char *chip_dir, char *err_buf,
                               size_t err_sz);

const struct macnv_fw_entry *macnv_firmware_manifest(size_t *count_out);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_FIRMWARE_H */
