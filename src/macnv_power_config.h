/*
 * macnv_power_config.h
 *
 * Pure C11 persistence for the daemon's saved power settings
 * (~/.config/macnv/power.json, JSON schema_version 1):
 *
 *   {
 *     "schema_version": 1,
 *     "power_limit_mw": 250000,
 *     "allow_over_default": true,
 *     "fan_pwm_pct": 60
 *   }
 *
 * "schema_version" is mandatory; every other key is optional. Unknown or duplicate keys, values
 * of the wrong type, numbers with signs/fractions/exponents/leading zeros, fan_pwm_pct above 100
 * and trailing garbage are rejected with -EINVAL.
 *
 * Every function returns 0 on success or a negative host errno (-ENOENT, -EINVAL, -ELOOP,
 * -EFBIG, -ENOSPC, ...). Saves are atomic (tmp file + fsync + rename), files are created 0600,
 * and symlinks at the target path are refused on both load and save.
 */
#ifndef MACNV_POWER_CONFIG_H
#define MACNV_POWER_CONFIG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "macnv/wire.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Upper bound on the size of a power.json that load will accept. */
#define MACNV_POWER_CONFIG_MAX_BYTES 16384u

struct macnv_power_config {
	uint32_t present_mask; /* MACNV_POWER_FIELD_* bits that carry a value */
	bool allow_over_default;
	uint32_t power_limit_mw;
	uint32_t fan_pwm_pct; /* 0..100 */
};

/* Zero all fields (nothing present). */
void macnv_power_config_init(struct macnv_power_config *cfg);

/*
 * Resolve the config path: $MACNV_POWER_CONFIG, else $XDG_CONFIG_HOME/macnv/power.json, else
 * $HOME/.config/macnv/power.json (empty variables are skipped). -ENOENT when no variable yields
 * a base, -ENOSPC when the path does not fit (out is then "").
 */
int macnv_power_config_default_path(char *out, size_t out_size);

/* Strictly parse json[0..len); *out is written only on success. */
int macnv_power_config_parse(const char *json, size_t len, struct macnv_power_config *out);

/*
 * Render deterministic JSON (NUL-terminated) for the fields present in cfg->present_mask.
 * *written_out (optional) receives the length excluding the NUL. -EINVAL for unknown
 * present_mask bits or fan_pwm_pct above 100, -ENOSPC when out is too small.
 */
int macnv_power_config_format(const struct macnv_power_config *cfg, char *out, size_t out_size,
                              size_t *written_out);

/* Read and parse a regular file of at most MACNV_POWER_CONFIG_MAX_BYTES; symlinks yield -ELOOP. */
int macnv_power_config_load(const char *path, struct macnv_power_config *out);

/*
 * Atomically persist cfg to path (missing parent directories are created). An empty present_mask
 * removes the file; a missing file is not an error. A symlink at path yields -ELOOP and is left
 * untouched.
 */
int macnv_power_config_save(const char *path, const struct macnv_power_config *cfg);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_POWER_CONFIG_H */
