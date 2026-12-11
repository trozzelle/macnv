/*
 * macnvd_power.c
 *
 * Daemon power manager. Pure policy: all hardware access goes through struct
 * macnv_power_hw_ops, so this file links into offline tests.
 *
 * Every controllable field (MACNV_POWER_FIELD_*) is driven by at most one source at a time:
 * the saved config replayed at startup, the --power-limit CLI override, or a live POWER_SET.
 * A field reset returns it to the hardware boot default; source_mask reports BOOT_DEFAULT when
 * no field is driven by any other source.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnvd_power.h"
#include "macnv_power_config.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Linux asm-generic ELOOP; wire.h has no MACNV_LX_ELOOP yet. */
#ifndef MACNV_LX_ELOOP
#define MACNV_LX_ELOOP 40
#endif

#define FAN_PWM_MAX_PCT 100u

struct macnvd_power {
	pthread_mutex_t lock;
	const struct macnv_power_hw_ops *ops;
	void *hw_ctx;
	char *config_path;
	bool config_enabled;
	bool control_enabled;
	struct macnv_power_config saved_cfg; /* mirrors power.json on disk */
	uint32_t saved_fields;               /* fields replayed from power.json */
	uint32_t cli_fields;                 /* fields set by the CLI override */
	uint32_t live_fields;                /* fields set by POWER_SET */
	int32_t persist_err;                 /* result of the most recent save attempt */
};

/* Live hardware view used for validation; st carries the wire-visible facts. */
struct hw_view {
	struct macnv_power_state_resp st;
	bool limit_writable;
	bool fan_writable;
};

/* ------------------------------------------------------------------------- */
/* Errno helpers                                                             */
/* ------------------------------------------------------------------------- */

static int32_t hw_err(int r)
{
	return (r < 0 && r > -4096) ? (int32_t)r : -MACNV_LX_EIO;
}

/* Negated Linux errno for a negative host errno from macnv_power_config_save(). */
static int32_t persist_errno(int host_rc)
{
	static const struct {
		int host;
		int32_t lx;
	} k_map[] = {
		{EPERM, MACNV_LX_EPERM},     {ENOENT, MACNV_LX_ENOENT},
		{EIO, MACNV_LX_EIO},         {ENOMEM, MACNV_LX_ENOMEM},
		{EACCES, MACNV_LX_EACCES},   {EBUSY, MACNV_LX_EBUSY},
		{EEXIST, MACNV_LX_EEXIST},   {EXDEV, MACNV_LX_EXDEV},
		{ENOTDIR, MACNV_LX_ENOTDIR}, {EISDIR, MACNV_LX_EISDIR},
		{EINVAL, MACNV_LX_EINVAL},   {ENFILE, MACNV_LX_ENFILE},
		{EMFILE, MACNV_LX_EMFILE},   {EFBIG, MACNV_LX_EFBIG},
		{ENOSPC, MACNV_LX_ENOSPC},   {EROFS, MACNV_LX_EROFS},
		{EMLINK, MACNV_LX_EMLINK},   {ENAMETOOLONG, MACNV_LX_ENAMETOOLONG},
		{ELOOP, MACNV_LX_ELOOP},     {EDQUOT, MACNV_LX_EDQUOT},
	};

	for (size_t i = 0; i < sizeof(k_map) / sizeof(k_map[0]); i++) {
		if (k_map[i].host == -host_rc)
			return -k_map[i].lx;
	}
	return -MACNV_LX_EIO;
}

/* ------------------------------------------------------------------------- */
/* Hardware snapshot                                                         */
/* ------------------------------------------------------------------------- */

static void read_hw_locked(const struct macnvd_power *m, struct hw_view *hw)
{
	const struct macnv_power_hw_ops *ops = m->ops;
	struct macnv_power_limits_hw lim;
	bool rpm_ok = false, pwm_ok = false;
	uint32_t v = 0, rpm = 0, pwm = 0;

	memset(hw, 0, sizeof(*hw));

	if (ops->get_power_now(m->hw_ctx, &v) == 0) {
		hw->st.power_now_mw = v;
		hw->st.caps_mask |= MACNV_POWER_CAP_POWER_NOW;
	}

	memset(&lim, 0, sizeof(lim));
	if (ops->get_power_limits(m->hw_ctx, &lim) == 0 && lim.readable) {
		hw->st.power_limit_current_mw = lim.current_mw;
		hw->st.power_limit_default_mw = lim.default_mw;
		hw->st.power_limit_min_mw = lim.min_mw;
		hw->st.power_limit_max_mw = lim.max_mw;
		hw->st.caps_mask |= MACNV_POWER_CAP_POWER_LIMIT;
		hw->limit_writable = lim.writable && ops->set_power_limit != NULL;
	}

	if (ops->get_fan(m->hw_ctx, &rpm_ok, &rpm, &pwm_ok, &pwm) == 0) {
		if (rpm_ok) {
			hw->st.fan_rpm = rpm;
			hw->st.caps_mask |= MACNV_POWER_CAP_FAN_RPM;
		}
		if (pwm_ok) {
			hw->st.fan_pwm_pct = pwm > FAN_PWM_MAX_PCT ? FAN_PWM_MAX_PCT : pwm;
			hw->st.caps_mask |= MACNV_POWER_CAP_FAN_PWM;
			hw->fan_writable = ops->set_fan_pwm != NULL;
		}
	}
}

static uint32_t source_mask_locked(const struct macnvd_power *m)
{
	uint32_t s = 0;

	if (m->saved_fields)
		s |= MACNV_POWER_SRC_SAVED_CONFIG;
	if (m->cli_fields)
		s |= MACNV_POWER_SRC_CLI_OVERRIDE;
	if (m->live_fields)
		s |= MACNV_POWER_SRC_LIVE_RPC;
	return s ? s : MACNV_POWER_SRC_BOOT_DEFAULT;
}

static void fill_state_locked(const struct macnvd_power *m, struct macnv_power_state_resp *out)
{
	struct hw_view hw;

	read_hw_locked(m, &hw);
	*out = hw.st;
	out->source_mask = source_mask_locked(m);
	out->persisted_mask = m->saved_cfg.present_mask;
	out->persist_err = m->persist_err;
	/* A path that does not fit is reported as "" rather than truncated. */
	if (m->config_enabled && strlen(m->config_path) < sizeof(out->config_path))
		memcpy(out->config_path, m->config_path, strlen(m->config_path) + 1);
}

/* ------------------------------------------------------------------------- */
/* Lifecycle                                                                 */
/* ------------------------------------------------------------------------- */

struct macnvd_power *macnvd_power_create(const struct macnv_power_hw_ops *ops, void *hw_ctx,
                                         const char *config_path, bool load_config,
                                         bool control_enabled)
{
	struct macnvd_power *m;

	if (!ops || !ops->get_power_now || !ops->get_power_limits || !ops->get_fan)
		return NULL;

	m = calloc(1, sizeof(*m));
	if (!m)
		return NULL;
	if (pthread_mutex_init(&m->lock, NULL) != 0) {
		free(m);
		return NULL;
	}
	m->ops = ops;
	m->hw_ctx = hw_ctx;
	m->control_enabled = control_enabled;
	macnv_power_config_init(&m->saved_cfg);

	if (config_path && config_path[0] != '\0') {
		m->config_path = strdup(config_path);
		if (!m->config_path) {
			pthread_mutex_destroy(&m->lock);
			free(m);
			return NULL;
		}
		m->config_enabled = true;
		if (load_config) {
			struct macnv_power_config cfg;
			int r = macnv_power_config_load(m->config_path, &cfg);

			if (r == 0)
				m->saved_cfg = cfg;
			else if (r != -ENOENT)
				fprintf(stderr, "macnvd: power: ignoring unreadable %s (%s)\n",
				        m->config_path, strerror(-r));
		}
	}
	return m;
}

void macnvd_power_destroy(struct macnvd_power *m)
{
	if (!m)
		return;
	pthread_mutex_destroy(&m->lock);
	free(m->config_path);
	free(m);
}

/* ------------------------------------------------------------------------- */
/* Startup replay                                                            */
/* ------------------------------------------------------------------------- */

/* Shared startup check for a power limit from power.json or the CLI; logs why it is skipped. */
static bool startup_limit_ok(const struct hw_view *hw, const char *what, uint32_t mw,
                             bool allow_over_default)
{
	const struct macnv_power_state_resp *st = &hw->st;

	if (!hw->limit_writable) {
		fprintf(stderr, "macnvd: power: skipping %s: power limit not controllable\n", what);
		return false;
	}
	if (mw < st->power_limit_min_mw || mw > st->power_limit_max_mw) {
		fprintf(stderr, "macnvd: power: skipping %s=%u mW: outside [%u, %u]\n", what,
		        (unsigned)mw, (unsigned)st->power_limit_min_mw,
		        (unsigned)st->power_limit_max_mw);
		return false;
	}
	if (mw > st->power_limit_default_mw && !allow_over_default) {
		fprintf(stderr,
		        "macnvd: power: skipping %s=%u mW: above default %u without "
		        "allow_over_default\n",
		        what, (unsigned)mw, (unsigned)st->power_limit_default_mw);
		return false;
	}
	return true;
}

void macnvd_power_apply_startup(struct macnvd_power *m, bool has_cli_limit, uint32_t cli_limit_mw,
                                bool allow_over_default)
{
	const struct macnv_power_config *cfg;
	struct hw_view hw;
	int r;

	if (!m)
		return;
	pthread_mutex_lock(&m->lock);
	cfg = &m->saved_cfg;

	if (!m->control_enabled) {
		if (cfg->present_mask || has_cli_limit)
			fprintf(stderr, "macnvd: power: control disabled; not applying saved or "
			                "command-line power settings\n");
		pthread_mutex_unlock(&m->lock);
		return;
	}
	read_hw_locked(m, &hw);

	if ((cfg->present_mask & MACNV_POWER_FIELD_POWER_LIMIT) &&
	    startup_limit_ok(&hw, "saved power_limit_mw", cfg->power_limit_mw,
	                     cfg->allow_over_default)) {
		r = m->ops->set_power_limit(m->hw_ctx, cfg->power_limit_mw);
		if (r == 0)
			m->saved_fields |= MACNV_POWER_FIELD_POWER_LIMIT;
		else
			fprintf(stderr,
			        "macnvd: power: failed to apply saved power_limit_mw=%u (%d)\n",
			        (unsigned)cfg->power_limit_mw, r);
	}
	if (cfg->present_mask & MACNV_POWER_FIELD_FAN_PWM) {
		if (!hw.fan_writable) {
			fprintf(stderr, "macnvd: power: skipping saved fan_pwm_pct: fan not "
			                "controllable\n");
		} else if ((r = m->ops->set_fan_pwm(m->hw_ctx, cfg->fan_pwm_pct)) != 0) {
			fprintf(stderr,
			        "macnvd: power: failed to apply saved fan_pwm_pct=%u (%d)\n",
			        (unsigned)cfg->fan_pwm_pct, r);
		} else {
			m->saved_fields |= MACNV_POWER_FIELD_FAN_PWM;
		}
	}

	if (has_cli_limit &&
	    startup_limit_ok(&hw, "--power-limit", cli_limit_mw, allow_over_default)) {
		r = m->ops->set_power_limit(m->hw_ctx, cli_limit_mw);
		if (r == 0) {
			m->cli_fields |= MACNV_POWER_FIELD_POWER_LIMIT;
			m->saved_fields &= ~MACNV_POWER_FIELD_POWER_LIMIT;
		} else {
			fprintf(stderr, "macnvd: power: failed to apply --power-limit %u (%d)\n",
			        (unsigned)cli_limit_mw, r);
		}
	}
	pthread_mutex_unlock(&m->lock);
}

/* ------------------------------------------------------------------------- */
/* POWER_SET                                                                 */
/* ------------------------------------------------------------------------- */

static bool field_writable(const struct hw_view *hw, uint32_t field)
{
	return field == MACNV_POWER_FIELD_POWER_LIMIT ? hw->limit_writable : hw->fan_writable;
}

/* Request shape only; independent of hardware. */
static int32_t validate_shape(const struct macnv_power_set_req *req)
{
	uint32_t set = req->set_mask, reset = req->reset_mask;

	if ((set == 0 && reset == 0) || (set & reset) != 0 ||
	    ((set | reset) & ~MACNV_POWER_FIELD_ALL) != 0)
		return -MACNV_LX_EINVAL;
	if (req->flags & ~(MACNV_POWER_SET_FLAG_PERSIST | MACNV_POWER_SET_FLAG_ALLOW_OVER_DEFAULT))
		return -MACNV_LX_EINVAL;
	for (size_t i = 0; i < sizeof(req->reserved) / sizeof(req->reserved[0]); i++) {
		if (req->reserved[i] != 0)
			return -MACNV_LX_EINVAL;
	}
	return 0;
}

static int32_t validate_against_hw(const struct macnv_power_set_req *req, const struct hw_view *hw,
                                   uint32_t *reset_eff_out)
{
	const struct macnv_power_state_resp *st = &hw->st;
	uint32_t set = req->set_mask;
	uint32_t reset = req->reset_mask;
	uint32_t reset_eff = 0;
	bool lenient = reset == MACNV_POWER_FIELD_ALL; /* bulk reset skips missing controls */

	if (set & MACNV_POWER_FIELD_POWER_LIMIT) {
		uint32_t mw = req->power_limit_mw;

		if (!hw->limit_writable)
			return -MACNV_LX_EOPNOTSUPP;
		if (mw < st->power_limit_min_mw || mw > st->power_limit_max_mw)
			return -MACNV_LX_ERANGE;
		if (mw > st->power_limit_default_mw &&
		    !(req->flags & MACNV_POWER_SET_FLAG_ALLOW_OVER_DEFAULT))
			return -MACNV_LX_EPERM;
	}
	if (set & MACNV_POWER_FIELD_FAN_PWM) {
		if (!hw->fan_writable)
			return -MACNV_LX_EOPNOTSUPP;
		if (req->fan_pwm_pct > FAN_PWM_MAX_PCT)
			return -MACNV_LX_ERANGE;
	}
	for (uint32_t bit = MACNV_POWER_FIELD_POWER_LIMIT; bit & MACNV_POWER_FIELD_ALL; bit <<= 1) {
		if (!(reset & bit))
			continue;
		if (field_writable(hw, bit))
			reset_eff |= bit;
		else if (!lenient)
			return -MACNV_LX_EOPNOTSUPP;
	}
	if (set == 0 && reset_eff == 0)
		return -MACNV_LX_EOPNOTSUPP;
	*reset_eff_out = reset_eff;
	return 0;
}

static int32_t write_hw_locked(struct macnvd_power *m, const struct macnv_power_set_req *req,
                               const struct hw_view *hw, uint32_t reset_eff)
{
	const struct macnv_power_hw_ops *ops = m->ops;
	bool limit_written = false;
	int r;

	if (req->set_mask & MACNV_POWER_FIELD_POWER_LIMIT) {
		if ((r = ops->set_power_limit(m->hw_ctx, req->power_limit_mw)) != 0)
			return hw_err(r);
		limit_written = true;
	} else if (reset_eff & MACNV_POWER_FIELD_POWER_LIMIT) {
		if ((r = ops->set_power_limit(m->hw_ctx, hw->st.power_limit_default_mw)) != 0)
			return hw_err(r);
		limit_written = true;
	}

	r = 0;
	if (req->set_mask & MACNV_POWER_FIELD_FAN_PWM)
		r = ops->set_fan_pwm(m->hw_ctx, req->fan_pwm_pct);
	else if (reset_eff & MACNV_POWER_FIELD_FAN_PWM)
		r = ops->set_fan_pwm(m->hw_ctx, MACNVD_POWER_FAN_PWM_AUTO);
	if (r != 0) {
		/* Keep the request all-or-nothing: undo the power limit already written. */
		if (limit_written &&
		    ops->set_power_limit(m->hw_ctx, hw->st.power_limit_current_mw) != 0)
			fprintf(stderr, "macnvd: power: failed to restore power limit %u mW\n",
			        (unsigned)hw->st.power_limit_current_mw);
		return hw_err(r);
	}
	return 0;
}

/* Update the on-disk mirror for a successfully applied request. */
static void cfg_apply_request(struct macnv_power_config *cfg, const struct macnv_power_set_req *req,
                              uint32_t default_mw)
{
	cfg->present_mask &= ~req->reset_mask;
	if (req->reset_mask & MACNV_POWER_FIELD_POWER_LIMIT) {
		cfg->power_limit_mw = 0;
		cfg->allow_over_default = false;
	}
	if (req->reset_mask & MACNV_POWER_FIELD_FAN_PWM)
		cfg->fan_pwm_pct = 0;

	if (req->set_mask & MACNV_POWER_FIELD_POWER_LIMIT) {
		cfg->power_limit_mw = req->power_limit_mw;
		cfg->allow_over_default = req->power_limit_mw > default_mw;
	}
	if (req->set_mask & MACNV_POWER_FIELD_FAN_PWM)
		cfg->fan_pwm_pct = req->fan_pwm_pct;
	cfg->present_mask |= req->set_mask;
}

static void persist_locked(struct macnvd_power *m, const struct macnv_power_set_req *req,
                           uint32_t default_mw)
{
	struct macnv_power_config next;
	int r;

	if (!m->config_enabled) {
		m->persist_err = -MACNV_LX_ENOENT;
		return;
	}
	next = m->saved_cfg;
	cfg_apply_request(&next, req, default_mw);
	r = macnv_power_config_save(m->config_path, &next);
	if (r == 0) {
		m->saved_cfg = next;
		m->persist_err = 0;
		return;
	}
	m->persist_err = persist_errno(r);
	fprintf(stderr, "macnvd: power: failed to persist %s (%s)\n", m->config_path, strerror(-r));
}

static int32_t apply_locked(struct macnvd_power *m, const struct macnv_power_set_req *req,
                            struct macnv_power_state_resp *out)
{
	struct hw_view hw;
	uint32_t reset_eff = 0;
	uint32_t touched = req->set_mask | req->reset_mask;
	int32_t r;

	read_hw_locked(m, &hw);
	if ((r = validate_against_hw(req, &hw, &reset_eff)) != 0)
		return r;
	if ((r = write_hw_locked(m, req, &hw, reset_eff)) != 0)
		return r;

	m->saved_fields &= ~touched;
	m->cli_fields &= ~touched;
	m->live_fields = (m->live_fields & ~touched) | req->set_mask;

	if (req->flags & MACNV_POWER_SET_FLAG_PERSIST)
		persist_locked(m, req, hw.st.power_limit_default_mw);

	fill_state_locked(m, out);
	return 0;
}

int32_t macnvd_power_get_state(struct macnvd_power *m, struct macnv_power_state_resp *out)
{
	if (!m || !out)
		return -MACNV_LX_EINVAL;
	pthread_mutex_lock(&m->lock);
	fill_state_locked(m, out);
	pthread_mutex_unlock(&m->lock);
	return 0;
}

int32_t macnvd_power_apply_set(struct macnvd_power *m, const struct macnv_power_set_req *req,
                               struct macnv_power_state_resp *out)
{
	int32_t r;

	if (!m || !req || !out)
		return -MACNV_LX_EINVAL;
	memset(out, 0, sizeof(*out));
	if (!m->control_enabled)
		return -MACNV_LX_EOPNOTSUPP;
	if ((r = validate_shape(req)) != 0)
		return r;
	pthread_mutex_lock(&m->lock);
	r = apply_locked(m, req, out);
	pthread_mutex_unlock(&m->lock);
	return r;
}
