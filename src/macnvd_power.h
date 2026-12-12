/*
 * macnvd_power.h
 *
 * Daemon power manager: owns the GPU power limit and fan PWM behind an injectable hardware-ops
 * table, so validation, source tracking and persistence are testable offline.
 *
 * Public operations return 0 or a negated Linux wire errno (-MACNV_LX_*).
 */
#ifndef MACNVD_POWER_H
#define MACNVD_POWER_H

#include <stdbool.h>
#include <stdint.h>

#include "macnv/wire.h"

#ifdef __cplusplus
extern "C" {
#endif

/* set_fan_pwm() argument that hands the fan back to firmware automatic control. */
#define MACNVD_POWER_FAN_PWM_AUTO UINT32_MAX

struct macnv_power_limits_hw {
	bool readable; /* current/default/min/max are valid */
	bool writable; /* set_power_limit() may be called */
	uint32_t current_mw;
	uint32_t default_mw;
	uint32_t min_mw;
	uint32_t max_mw;
};

/*
 * Hardware backend. Every callback returns 0 on success or a negated Linux wire errno
 * (-MACNV_LX_*) on failure; any other nonzero value is treated as -MACNV_LX_EIO.
 *
 * get_power_now, get_power_limits and get_fan are mandatory. set_power_limit and set_fan_pwm may
 * be NULL when the hardware cannot be controlled. get_fan reports RPM and PWM independently
 * through *rpm_ok / *pwm_ok. set_fan_pwm receives 0..100 or MACNVD_POWER_FAN_PWM_AUTO.
 */
struct macnv_power_hw_ops {
	int (*get_power_now)(void *ctx, uint32_t *mw_out);
	int (*get_power_limits)(void *ctx, struct macnv_power_limits_hw *out);
	int (*set_power_limit)(void *ctx, uint32_t mw);
	int (*get_fan)(void *ctx, bool *rpm_ok, uint32_t *rpm, bool *pwm_ok, uint32_t *pwm_pct);
	int (*set_fan_pwm)(void *ctx, uint32_t pwm_pct);
};

struct macnvd_power;

/*
 * config_path NULL or "" disables persistence. When load_config is true and persistence is
 * enabled, an existing power.json becomes the saved configuration (a missing file is normal; an
 * unreadable or corrupt one is ignored with a stderr warning). control_enabled false
 * (--no-power-control) makes the manager telemetry-only: startup replay and POWER_SET never touch
 * hardware or power.json. Returns NULL on allocation failure or when a mandatory op is missing.
 */
struct macnvd_power *macnvd_power_create(const struct macnv_power_hw_ops *ops, void *hw_ctx,
                                         const char *config_path, bool load_config,
                                         bool control_enabled);
void macnvd_power_destroy(struct macnvd_power *mgr);

/*
 * Startup replay: applies the saved configuration resiliently (unsupported or out-of-range fields
 * are skipped with a stderr warning), then, if has_cli_limit, applies cli_limit_mw as an override
 * without touching power.json. A CLI limit above the hardware default requires
 * allow_over_default. No-op when power control is disabled.
 */
void macnvd_power_apply_startup(struct macnvd_power *mgr, bool has_cli_limit, uint32_t cli_limit_mw,
                                bool allow_over_default);

/*
 * Live read-only snapshot; succeeds even when control is disabled or sensors are missing
 * (missing sensors clear their caps_mask bits). persist_err reports the most recent save attempt.
 */
int32_t macnvd_power_get_state(struct macnvd_power *mgr, struct macnv_power_state_resp *out);

/*
 * Validates the whole request against live hardware limits before any write:
 *   -MACNV_LX_EOPNOTSUPP  control disabled, or a targeted field is not readable/writable
 *   -MACNV_LX_EINVAL      empty/unknown/overlapping masks, unknown flags, nonzero reserved
 *   -MACNV_LX_ERANGE      power limit outside [min, max] or fan PWM above 100
 *   -MACNV_LX_EPERM       power limit above default without ALLOW_OVER_DEFAULT
 * A reset_mask of MACNV_POWER_FIELD_ALL skips fields the hardware cannot control. On success *out
 * is a fresh snapshot; with MACNV_POWER_SET_FLAG_PERSIST a save failure is reported in
 * out->persist_err (persistence disabled reports -MACNV_LX_ENOENT) while the call still returns 0.
 */
int32_t macnvd_power_apply_set(struct macnvd_power *mgr, const struct macnv_power_set_req *req,
                               struct macnv_power_state_resp *out);

#ifdef __cplusplus
}
#endif

#endif /* MACNVD_POWER_H */
