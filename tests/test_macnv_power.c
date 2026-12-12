/*
 * macnv power tests: power.json parse/format/load/save (symlink refusal, empty-mask delete,
 * default path resolution) and the daemon power manager against a fake hardware backend
 * (read-only fallback, --no-power-control, bounds, ALLOW_OVER_DEFAULT, live set + persist,
 * startup replay, CLI override and reset).
 *
 * Link with -pthread on platforms that need it.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv_power_config.h"
#include "macnvd_power.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_fail;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);   \
			g_fail++;                                                                  \
		}                                                                                  \
	} while (0)

#define CHECK_RC(expr, want)                                                                       \
	do {                                                                                       \
		long got_ = (long)(expr);                                                          \
		long want_ = (long)(want);                                                         \
		if (got_ != want_) {                                                               \
			fprintf(stderr, "%s:%d: %s = %ld, want %ld\n", __FILE__, __LINE__, #expr,  \
			        got_, want_);                                                      \
			g_fail++;                                                                  \
		}                                                                                  \
	} while (0)

/* ------------------------------------------------------------------------- */
/* Filesystem helpers                                                        */
/* ------------------------------------------------------------------------- */

static char g_tmpdir[256];

static void make_tmpdir(void)
{
	snprintf(g_tmpdir, sizeof(g_tmpdir), "/tmp/macnv_power_test.XXXXXX");
	if (!mkdtemp(g_tmpdir)) {
		perror("mkdtemp");
		exit(2);
	}
}

static int rm_entry(const char *path, const struct stat *st, int flag, struct FTW *ftw)
{
	(void)st;
	(void)flag;
	(void)ftw;
	return remove(path);
}

static void remove_tmpdir(void)
{
	(void)nftw(g_tmpdir, rm_entry, 16, FTW_DEPTH | FTW_PHYS);
}

static void tmp_path(char *out, size_t out_size, const char *name)
{
	snprintf(out, out_size, "%s/%s", g_tmpdir, name);
}

static void write_file(const char *path, const char *data, size_t len)
{
	FILE *f = fopen(path, "wb");

	if (!f) {
		perror(path);
		exit(2);
	}
	if (len && fwrite(data, 1, len, f) != len) {
		perror(path);
		exit(2);
	}
	fclose(f);
}

/* Reads up to cap-1 bytes and NUL-terminates; returns the length or -1. */
static long read_file(const char *path, char *buf, size_t cap)
{
	FILE *f = fopen(path, "rb");
	size_t n;

	if (!f)
		return -1;
	n = fread(buf, 1, cap - 1, f);
	fclose(f);
	buf[n] = '\0';
	return (long)n;
}

static bool path_exists(const char *path)
{
	struct stat st;

	return lstat(path, &st) == 0;
}

/* Count directory entries whose name contains ".tmp." (leftover atomic-save temp files). */
static int count_tmp_leftovers(const char *dir)
{
	DIR *d = opendir(dir);
	struct dirent *e;
	int n = 0;

	if (!d)
		return -1;
	while ((e = readdir(d)) != NULL)
		if (strstr(e->d_name, ".tmp."))
			n++;
	closedir(d);
	return n;
}

static void write_str(const char *path, const char *s)
{
	write_file(path, s, strlen(s));
}

static bool cfg_equal(const struct macnv_power_config *a, const struct macnv_power_config *b)
{
	return a->present_mask == b->present_mask &&
	       a->allow_over_default == b->allow_over_default &&
	       a->power_limit_mw == b->power_limit_mw && a->fan_pwm_pct == b->fan_pwm_pct;
}

static int parse_str(const char *s, struct macnv_power_config *out)
{
	return macnv_power_config_parse(s, strlen(s), out);
}

/* ------------------------------------------------------------------------- */
/* power_config: parse / format                                              */
/* ------------------------------------------------------------------------- */

static void test_config_parse_valid(void)
{
	struct macnv_power_config cfg;

	CHECK_RC(parse_str("{\"schema_version\":1}", &cfg), 0);
	CHECK(cfg.present_mask == 0 && !cfg.allow_over_default && cfg.power_limit_mw == 0 &&
	      cfg.fan_pwm_pct == 0);

	CHECK_RC(parse_str(" \r\n\t{ \"fan_pwm_pct\" : 100 ,\n \"power_limit_mw\":250000,"
	                   "\"allow_over_default\": true, \"schema_version\": 1 }\n\t ",
	                   &cfg),
	         0);
	CHECK(cfg.present_mask == MACNV_POWER_FIELD_ALL);
	CHECK(cfg.allow_over_default);
	CHECK(cfg.power_limit_mw == 250000u);
	CHECK(cfg.fan_pwm_pct == 100u);

	CHECK_RC(parse_str("{\"schema_version\":1,\"power_limit_mw\":0,\"fan_pwm_pct\":0,"
	                   "\"allow_over_default\":false}",
	                   &cfg),
	         0);
	CHECK(cfg.present_mask == MACNV_POWER_FIELD_ALL && !cfg.allow_over_default);

	CHECK_RC(parse_str("{\"schema_version\":1,\"power_limit_mw\":4294967295}", &cfg), 0);
	CHECK(cfg.power_limit_mw == UINT32_MAX &&
	      cfg.present_mask == MACNV_POWER_FIELD_POWER_LIMIT);

	/* allow_over_default carries no field bit */
	CHECK_RC(parse_str("{\"allow_over_default\":true,\"schema_version\":1}", &cfg), 0);
	CHECK(cfg.present_mask == 0 && cfg.allow_over_default);
}

static void test_config_parse_reject(void)
{
	static const char *const bad[] = {
		"",
		"   ",
		"{",
		"}",
		"[]",
		"null",
		"{}",
		"{\"power_limit_mw\":1}",
		"{\"schema_version\":2}",
		"{\"schema_version\":0}",
		"{\"schema_version\":\"1\"}",
		"{\"schema_version\":1.0}",
		"{\"schema_version\":1,}",
		"{\"schema_version\":1 \"fan_pwm_pct\":1}",
		"{\"schema_version\":1,\"bogus\":1}",
		"{\"schema_version\":1,\"Power_limit_mw\":1}",
		"{\"schema_version\":1,\"schema_version\":1}",
		"{\"schema_version\":1,\"power_limit_mw\":1,\"power_limit_mw\":2}",
		"{\"schema_version\":1,\"allow_over_default\":true,\"allow_over_default\":true}",
		"{\"schema_version\":1,\"power_limit_mw\":\"250000\"}",
		"{\"schema_version\":1,\"power_limit_mw\":true}",
		"{\"schema_version\":1,\"power_limit_mw\":null}",
		"{\"schema_version\":1,\"power_limit_mw\":-1}",
		"{\"schema_version\":1,\"power_limit_mw\":+1}",
		"{\"schema_version\":1,\"power_limit_mw\":1.5}",
		"{\"schema_version\":1,\"power_limit_mw\":1e3}",
		"{\"schema_version\":1,\"power_limit_mw\":01}",
		"{\"schema_version\":1,\"power_limit_mw\":4294967296}",
		"{\"schema_version\":1,\"power_limit_mw\":99999999999999999999}",
		"{\"schema_version\":1,\"power_limit_mw\":[1]}",
		"{\"schema_version\":1,\"power_limit_mw\":{}}",
		"{\"schema_version\":1,\"fan_pwm_pct\":101}",
		"{\"schema_version\":1,\"allow_over_default\":1}",
		"{\"schema_version\":1,\"allow_over_default\":\"true\"}",
		"{\"schema_version\":1,\"allow_over_default\":tru}",
		"{\"schema_version\":1,\"allow_over_default\":True}",
		"{\"schema_version\":1} x",
		"{\"schema_version\":1}{}",
		"{\"schema_version\":1}\n}",
		"{\"schema\\u005fversion\":1}",
		"{'schema_version':1}",
		"{schema_version:1}",
		"{\"schema_version\" 1}",
		"{\"schema_version\":1",
		"{\"schema_version",
		"{\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\":1,\"schema_version\":1}",
	};
	struct macnv_power_config cfg;

	for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
		cfg.present_mask = 0xdeadbeefu;
		if (parse_str(bad[i], &cfg) != -EINVAL) {
			fprintf(stderr, "accepted bad json #%zu: %s\n", i, bad[i]);
			g_fail++;
		}
		CHECK(cfg.present_mask == 0xdeadbeefu); /* output untouched on failure */
	}

	/* Embedded NUL and length bounds: only json[0..len) is read. */
	{
		static const char nul[] = "{\"schema_version\":1}\0garbage";

		CHECK_RC(macnv_power_config_parse(nul, sizeof(nul) - 1, &cfg), -EINVAL);
		CHECK_RC(macnv_power_config_parse(nul, strlen(nul), &cfg), 0);
		CHECK_RC(macnv_power_config_parse(nul, strlen(nul) - 1, &cfg), -EINVAL);
	}
	CHECK_RC(macnv_power_config_parse(NULL, 0, &cfg), -EINVAL);
	CHECK_RC(macnv_power_config_parse("{}", 2, NULL), -EINVAL);
}

static void test_config_format(void)
{
	struct macnv_power_config cfg, back;
	char buf[512];
	size_t len = 0;

	macnv_power_config_init(&cfg);
	CHECK_RC(macnv_power_config_format(&cfg, buf, sizeof(buf), &len), 0);
	CHECK(strcmp(buf, "{\n  \"schema_version\": 1\n}\n") == 0);
	CHECK(len == strlen(buf));

	cfg.present_mask = MACNV_POWER_FIELD_ALL;
	cfg.power_limit_mw = 275000;
	cfg.allow_over_default = true;
	cfg.fan_pwm_pct = 55;
	CHECK_RC(macnv_power_config_format(&cfg, buf, sizeof(buf), &len), 0);
	CHECK(strcmp(buf, "{\n  \"schema_version\": 1,\n  \"power_limit_mw\": 275000,\n"
	                  "  \"allow_over_default\": true,\n  \"fan_pwm_pct\": 55\n}\n") == 0);
	CHECK(len == strlen(buf));
	CHECK_RC(macnv_power_config_parse(buf, len, &back), 0);
	CHECK(cfg_equal(&cfg, &back));

	/* Values outside present_mask are not rendered. */
	cfg.present_mask = MACNV_POWER_FIELD_FAN_PWM;
	CHECK_RC(macnv_power_config_format(&cfg, buf, sizeof(buf), NULL), 0);
	CHECK(strstr(buf, "power_limit_mw") == NULL);
	CHECK_RC(macnv_power_config_parse(buf, strlen(buf), &back), 0);
	CHECK(back.present_mask == MACNV_POWER_FIELD_FAN_PWM && back.fan_pwm_pct == 55u);

	cfg.present_mask = 1u << 7;
	CHECK_RC(macnv_power_config_format(&cfg, buf, sizeof(buf), NULL), -EINVAL);
	cfg.present_mask = MACNV_POWER_FIELD_FAN_PWM;
	cfg.fan_pwm_pct = 101;
	CHECK_RC(macnv_power_config_format(&cfg, buf, sizeof(buf), NULL), -EINVAL);
	cfg.fan_pwm_pct = 10;
	CHECK_RC(macnv_power_config_format(&cfg, buf, 8, NULL), -ENOSPC);
	CHECK(buf[0] == '\0');
	CHECK_RC(macnv_power_config_format(&cfg, buf, 0, NULL), -EINVAL);
	CHECK_RC(macnv_power_config_format(NULL, buf, sizeof(buf), NULL), -EINVAL);
}

/* ------------------------------------------------------------------------- */
/* power_config: load / save                                                 */
/* ------------------------------------------------------------------------- */

static void test_config_load_save(void)
{
	struct macnv_power_config cfg, back;
	char path[512], dir[512], target[512], link[512], buf[1024];
	struct stat st;

	snprintf(dir, sizeof(dir), "%s/nested/macnv", g_tmpdir);
	snprintf(path, sizeof(path), "%s/power.json", dir);

	CHECK_RC(macnv_power_config_load(path, &back), -ENOENT);

	macnv_power_config_init(&cfg);
	cfg.present_mask = MACNV_POWER_FIELD_ALL;
	cfg.power_limit_mw = 180000;
	cfg.allow_over_default = false;
	cfg.fan_pwm_pct = 33;
	CHECK_RC(macnv_power_config_save(path, &cfg), 0); /* creates parent directories */
	CHECK(stat(path, &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 0777) == 0600);
	CHECK(stat(dir, &st) == 0 && (st.st_mode & 0777) == 0700);
	CHECK_RC(macnv_power_config_load(path, &back), 0);
	CHECK(cfg_equal(&cfg, &back));

	/* Overwrite in place: still 0600, contents replaced, no temp files left behind. */
	cfg.present_mask = MACNV_POWER_FIELD_POWER_LIMIT;
	cfg.power_limit_mw = 320000;
	cfg.allow_over_default = true;
	CHECK_RC(macnv_power_config_save(path, &cfg), 0);
	CHECK(stat(path, &st) == 0 && (st.st_mode & 0777) == 0600);
	CHECK_RC(macnv_power_config_load(path, &back), 0);
	CHECK(back.present_mask == MACNV_POWER_FIELD_POWER_LIMIT &&
	      back.power_limit_mw == 320000u && back.allow_over_default);
	CHECK(count_tmp_leftovers(dir) == 0);

	/* Empty present_mask deletes the file; a second delete of a missing file is fine. */
	macnv_power_config_init(&cfg);
	CHECK_RC(macnv_power_config_save(path, &cfg), 0);
	CHECK(!path_exists(path));
	CHECK_RC(macnv_power_config_save(path, &cfg), 0);
	CHECK_RC(macnv_power_config_load(path, &back), -ENOENT);

	/* Symlinks are refused on load and save, including the delete path. */
	tmp_path(target, sizeof(target), "real.json");
	tmp_path(link, sizeof(link), "link.json");
	write_str(target, "{\"schema_version\":1,\"fan_pwm_pct\":5}");
	CHECK(symlink(target, link) == 0);
	CHECK_RC(macnv_power_config_load(link, &back), -ELOOP);
	cfg.present_mask = MACNV_POWER_FIELD_FAN_PWM;
	cfg.fan_pwm_pct = 90;
	CHECK_RC(macnv_power_config_save(link, &cfg), -ELOOP);
	macnv_power_config_init(&cfg);
	CHECK_RC(macnv_power_config_save(link, &cfg), -ELOOP);
	CHECK(path_exists(link));
	CHECK_RC(read_file(target, buf, sizeof(buf)), 36);
	CHECK(strcmp(buf, "{\"schema_version\":1,\"fan_pwm_pct\":5}") == 0);
	CHECK_RC(macnv_power_config_load(target, &back), 0);
	CHECK(back.fan_pwm_pct == 5u);
	/* Dangling symlinks too. */
	CHECK(unlink(target) == 0);
	CHECK_RC(macnv_power_config_load(link, &back), -ELOOP);
	cfg.present_mask = MACNV_POWER_FIELD_FAN_PWM;
	CHECK_RC(macnv_power_config_save(link, &cfg), -ELOOP);
	CHECK(!path_exists(target));

	/* Size bound: exactly MAX_BYTES of valid JSON loads; one byte more is -EFBIG. */
	{
		char *big = malloc(MACNV_POWER_CONFIG_MAX_BYTES + 1u);
		size_t head = strlen("{\"schema_version\":1}");

		CHECK(big != NULL);
		if (big) {
			memcpy(big, "{\"schema_version\":1}", head);
			memset(big + head, ' ', MACNV_POWER_CONFIG_MAX_BYTES + 1u - head);
			tmp_path(target, sizeof(target), "big.json");
			write_file(target, big, MACNV_POWER_CONFIG_MAX_BYTES);
			CHECK_RC(macnv_power_config_load(target, &back), 0);
			write_file(target, big, MACNV_POWER_CONFIG_MAX_BYTES + 1u);
			CHECK_RC(macnv_power_config_load(target, &back), -EFBIG);
			free(big);
		}
	}

	/* Non-regular files and corrupt contents. */
	CHECK_RC(macnv_power_config_load(g_tmpdir, &back), -EINVAL);
	tmp_path(target, sizeof(target), "corrupt.json");
	write_str(target, "{\"schema_version\":1,\"x\":1}");
	CHECK_RC(macnv_power_config_load(target, &back), -EINVAL);
	write_str(target, "");
	CHECK_RC(macnv_power_config_load(target, &back), -EINVAL);

	/* Invalid configs never reach disk. */
	cfg.present_mask = MACNV_POWER_FIELD_FAN_PWM;
	cfg.fan_pwm_pct = 150;
	tmp_path(target, sizeof(target), "never.json");
	CHECK_RC(macnv_power_config_save(target, &cfg), -EINVAL);
	CHECK(!path_exists(target));
	CHECK_RC(macnv_power_config_save("", &cfg), -EINVAL);
	CHECK_RC(macnv_power_config_load("", &back), -EINVAL);
}

/* ------------------------------------------------------------------------- */
/* power_config: default path                                               */
/* ------------------------------------------------------------------------- */

struct saved_env {
	const char *name;
	char *value;
};

static void env_save(struct saved_env *e, const char *name)
{
	const char *v = getenv(name);

	e->name = name;
	e->value = v ? strdup(v) : NULL;
}

static void env_restore(struct saved_env *e)
{
	if (e->value)
		setenv(e->name, e->value, 1);
	else
		unsetenv(e->name);
	free(e->value);
}

static void test_config_default_path(void)
{
	struct saved_env env[3];
	char out[256], small[8];

	env_save(&env[0], "MACNV_POWER_CONFIG");
	env_save(&env[1], "XDG_CONFIG_HOME");
	env_save(&env[2], "HOME");

	setenv("MACNV_POWER_CONFIG", "/etc/macnv/custom.json", 1);
	setenv("XDG_CONFIG_HOME", "/xdg", 1);
	setenv("HOME", "/home/u", 1);
	CHECK_RC(macnv_power_config_default_path(out, sizeof(out)), 0);
	CHECK(strcmp(out, "/etc/macnv/custom.json") == 0);

	setenv("MACNV_POWER_CONFIG", "", 1);
	CHECK_RC(macnv_power_config_default_path(out, sizeof(out)), 0);
	CHECK(strcmp(out, "/xdg/macnv/power.json") == 0);

	unsetenv("MACNV_POWER_CONFIG");
	setenv("XDG_CONFIG_HOME", "", 1);
	CHECK_RC(macnv_power_config_default_path(out, sizeof(out)), 0);
	CHECK(strcmp(out, "/home/u/.config/macnv/power.json") == 0);

	CHECK_RC(macnv_power_config_default_path(small, sizeof(small)), -ENOSPC);
	CHECK(small[0] == '\0');

	unsetenv("XDG_CONFIG_HOME");
	unsetenv("HOME");
	CHECK_RC(macnv_power_config_default_path(out, sizeof(out)), -ENOENT);
	CHECK_RC(macnv_power_config_default_path(NULL, 16), -EINVAL);
	CHECK_RC(macnv_power_config_default_path(out, 0), -EINVAL);

	for (int i = 0; i < 3; i++)
		env_restore(&env[i]);
}

/* ------------------------------------------------------------------------- */
/* Fake hardware                                                             */
/* ------------------------------------------------------------------------- */

#define BOOT_LIMIT_MW 200000u
#define MIN_LIMIT_MW 100000u
#define MAX_LIMIT_MW 300000u
#define BOOT_PWM_PCT 40u

struct fake_hw {
	int now_rc;
	uint32_t now_mw;
	int limits_rc;
	struct macnv_power_limits_hw lim;
	int fan_rc;
	bool rpm_ok, pwm_ok;
	uint32_t rpm, pwm;
	bool fan_auto;
	int set_limit_rc;
	int set_fan_rc;
	unsigned set_limit_calls;
	unsigned set_fan_calls;
};

static void fake_init(struct fake_hw *hw)
{
	memset(hw, 0, sizeof(*hw));
	hw->now_mw = 123456;
	hw->lim.readable = true;
	hw->lim.writable = true;
	hw->lim.current_mw = BOOT_LIMIT_MW;
	hw->lim.default_mw = BOOT_LIMIT_MW;
	hw->lim.min_mw = MIN_LIMIT_MW;
	hw->lim.max_mw = MAX_LIMIT_MW;
	hw->rpm_ok = true;
	hw->pwm_ok = true;
	hw->rpm = 1500;
	hw->pwm = BOOT_PWM_PCT;
	hw->fan_auto = true;
}

static int fake_get_power_now(void *ctx, uint32_t *mw_out)
{
	struct fake_hw *hw = ctx;

	if (hw->now_rc)
		return hw->now_rc;
	*mw_out = hw->now_mw;
	return 0;
}

static int fake_get_power_limits(void *ctx, struct macnv_power_limits_hw *out)
{
	struct fake_hw *hw = ctx;

	if (hw->limits_rc)
		return hw->limits_rc;
	*out = hw->lim;
	return 0;
}

static int fake_set_power_limit(void *ctx, uint32_t mw)
{
	struct fake_hw *hw = ctx;

	hw->set_limit_calls++;
	if (hw->set_limit_rc)
		return hw->set_limit_rc;
	hw->lim.current_mw = mw;
	return 0;
}

static int fake_get_fan(void *ctx, bool *rpm_ok, uint32_t *rpm, bool *pwm_ok, uint32_t *pwm_pct)
{
	struct fake_hw *hw = ctx;

	if (hw->fan_rc)
		return hw->fan_rc;
	*rpm_ok = hw->rpm_ok;
	*rpm = hw->rpm;
	*pwm_ok = hw->pwm_ok;
	*pwm_pct = hw->pwm;
	return 0;
}

static int fake_set_fan_pwm(void *ctx, uint32_t pwm_pct)
{
	struct fake_hw *hw = ctx;

	hw->set_fan_calls++;
	if (hw->set_fan_rc)
		return hw->set_fan_rc;
	if (pwm_pct == MACNVD_POWER_FAN_PWM_AUTO) {
		hw->fan_auto = true;
		hw->pwm = BOOT_PWM_PCT;
	} else {
		hw->fan_auto = false;
		hw->pwm = pwm_pct;
	}
	return 0;
}

static const struct macnv_power_hw_ops k_fake_ops = {
	.get_power_now = fake_get_power_now,
	.get_power_limits = fake_get_power_limits,
	.set_power_limit = fake_set_power_limit,
	.get_fan = fake_get_fan,
	.set_fan_pwm = fake_set_fan_pwm,
};

static const struct macnv_power_hw_ops k_readonly_ops = {
	.get_power_now = fake_get_power_now,
	.get_power_limits = fake_get_power_limits,
	.get_fan = fake_get_fan,
};

static struct macnv_power_set_req make_req(uint32_t set, uint32_t reset, uint32_t flags,
                                           uint32_t mw, uint32_t pwm)
{
	struct macnv_power_set_req r;

	memset(&r, 0, sizeof(r));
	r.set_mask = set;
	r.reset_mask = reset;
	r.flags = flags;
	r.power_limit_mw = mw;
	r.fan_pwm_pct = pwm;
	return r;
}

static int32_t do_set(struct macnvd_power *m, uint32_t set, uint32_t reset, uint32_t flags,
                      uint32_t mw, uint32_t pwm, struct macnv_power_state_resp *out)
{
	struct macnv_power_set_req r = make_req(set, reset, flags, mw, pwm);

	return macnvd_power_apply_set(m, &r, out);
}

#define ALL_CAPS                                                                                   \
	(MACNV_POWER_CAP_POWER_LIMIT | MACNV_POWER_CAP_POWER_NOW | MACNV_POWER_CAP_FAN_RPM |       \
	 MACNV_POWER_CAP_FAN_PWM)

/* ------------------------------------------------------------------------- */
/* macnvd_power                                                              */
/* ------------------------------------------------------------------------- */

static void test_power_create(void)
{
	struct macnv_power_hw_ops ops = k_fake_ops;
	struct fake_hw hw;
	struct macnvd_power *m;

	fake_init(&hw);
	CHECK(macnvd_power_create(NULL, &hw, NULL, false, true) == NULL);
	ops.get_fan = NULL;
	CHECK(macnvd_power_create(&ops, &hw, NULL, false, true) == NULL);
	ops = k_fake_ops;
	ops.get_power_now = NULL;
	CHECK(macnvd_power_create(&ops, &hw, NULL, false, true) == NULL);
	ops = k_fake_ops;
	ops.get_power_limits = NULL;
	CHECK(macnvd_power_create(&ops, &hw, NULL, false, true) == NULL);

	m = macnvd_power_create(&k_fake_ops, &hw, "", true, true);
	CHECK(m != NULL);
	CHECK_RC(macnvd_power_get_state(m, NULL), -MACNV_LX_EINVAL);
	CHECK_RC(macnvd_power_get_state(NULL, NULL), -MACNV_LX_EINVAL);
	CHECK_RC(macnvd_power_apply_set(m, NULL, NULL), -MACNV_LX_EINVAL);
	macnvd_power_apply_startup(NULL, true, 1, true);
	macnvd_power_destroy(m);
	macnvd_power_destroy(NULL);
}

static void test_power_get_state(void)
{
	struct fake_hw hw;
	struct macnv_power_state_resp st;
	struct macnvd_power *m;
	char path[512];

	fake_init(&hw);
	tmp_path(path, sizeof(path), "state/power.json");
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	memset(&st, 0xa5, sizeof(st));
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.caps_mask == ALL_CAPS);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	CHECK(st.persisted_mask == 0 && st.persist_err == 0);
	CHECK(st.power_now_mw == 123456u);
	CHECK(st.power_limit_current_mw == BOOT_LIMIT_MW &&
	      st.power_limit_default_mw == BOOT_LIMIT_MW);
	CHECK(st.power_limit_min_mw == MIN_LIMIT_MW && st.power_limit_max_mw == MAX_LIMIT_MW);
	CHECK(st.fan_rpm == 1500u && st.fan_pwm_pct == BOOT_PWM_PCT);
	CHECK(st.reserved0 == 0 && st.reserved_tail[0] == 0 && st.reserved_tail[3] == 0);
	CHECK(strcmp(st.config_path, path) == 0);

	/* Out-of-range hardware PWM is clamped to 100%. */
	hw.pwm = 255;
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.fan_pwm_pct == 100u);
	macnvd_power_destroy(m);

	/* No config path: config_path is "". */
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, NULL, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.config_path[0] == '\0');
	macnvd_power_destroy(m);

	/* A path longer than the wire field is reported as "" instead of truncated. */
	{
		char long_path[400];

		memset(long_path, 'a', sizeof(long_path) - 1);
		long_path[0] = '/';
		long_path[sizeof(long_path) - 1] = '\0';
		m = macnvd_power_create(&k_fake_ops, &hw, long_path, false, true);
		CHECK(m != NULL);
		if (!m)
			return;
		CHECK_RC(macnvd_power_get_state(m, &st), 0);
		CHECK(st.config_path[0] == '\0');
		macnvd_power_destroy(m);
	}
}

static void test_power_readonly_fallback(void)
{
	struct fake_hw hw;
	struct macnv_power_state_resp st;
	struct macnvd_power *m;

	/* Hardware reports limits readable but not writable. */
	fake_init(&hw);
	hw.lim.writable = false;
	m = macnvd_power_create(&k_fake_ops, &hw, NULL, false, true);
	CHECK(m != NULL);
	if (!m)
		return;
	macnvd_power_apply_startup(m, true, 150000, false);
	CHECK(hw.set_limit_calls == 0);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.caps_mask == ALL_CAPS);
	CHECK(st.power_limit_current_mw == BOOT_LIMIT_MW);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	CHECK_RC(do_set(m, MACNV_POWER_FIELD_POWER_LIMIT, 0, 0, 150000, 0, &st),
	         -MACNV_LX_EOPNOTSUPP);
	CHECK_RC(do_set(m, 0, MACNV_POWER_FIELD_POWER_LIMIT, 0, 0, 0, &st), -MACNV_LX_EOPNOTSUPP);
	CHECK(hw.set_limit_calls == 0);
	/* The fan stays controllable; a bulk reset skips the read-only limit. */
	CHECK_RC(do_set(m, MACNV_POWER_FIELD_FAN_PWM, 0, 0, 0, 80, &st), 0);
	CHECK(hw.pwm == 80u && st.fan_pwm_pct == 80u && st.source_mask == MACNV_POWER_SRC_LIVE_RPC);
	CHECK_RC(do_set(m, 0, MACNV_POWER_FIELD_ALL, 0, 0, 0, &st), 0);
	CHECK(hw.fan_auto && hw.set_limit_calls == 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	macnvd_power_destroy(m);

	/* Backend without setters: everything is read-only telemetry. */
	fake_init(&hw);
	m = macnvd_power_create(&k_readonly_ops, &hw, NULL, false, true);
	CHECK(m != NULL);
	if (!m)
		return;
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.caps_mask == ALL_CAPS && st.fan_rpm == 1500u);
	CHECK_RC(do_set(m, MACNV_POWER_FIELD_POWER_LIMIT, 0, 0, 150000, 0, &st),
	         -MACNV_LX_EOPNOTSUPP);
	CHECK_RC(do_set(m, MACNV_POWER_FIELD_FAN_PWM, 0, 0, 0, 50, &st), -MACNV_LX_EOPNOTSUPP);
	CHECK_RC(do_set(m, 0, MACNV_POWER_FIELD_ALL, 0, 0, 0, &st), -MACNV_LX_EOPNOTSUPP);
	CHECK_RC(do_set(m, 0, MACNV_POWER_FIELD_FAN_PWM, 0, 0, 0, &st), -MACNV_LX_EOPNOTSUPP);
	macnvd_power_destroy(m);

	/* Missing sensors clear their caps; get_state still succeeds. */
	fake_init(&hw);
	hw.now_rc = -MACNV_LX_EIO;
	hw.lim.readable = false;
	hw.fan_rc = -MACNV_LX_ENODEV;
	m = macnvd_power_create(&k_fake_ops, &hw, NULL, false, true);
	CHECK(m != NULL);
	if (!m)
		return;
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.caps_mask == 0 && st.power_now_mw == 0 && st.power_limit_max_mw == 0);
	CHECK(st.fan_rpm == 0 && st.fan_pwm_pct == 0);
	CHECK_RC(do_set(m, MACNV_POWER_FIELD_POWER_LIMIT, 0, 0, 150000, 0, &st),
	         -MACNV_LX_EOPNOTSUPP);
	CHECK_RC(do_set(m, MACNV_POWER_FIELD_FAN_PWM, 0, 0, 0, 50, &st), -MACNV_LX_EOPNOTSUPP);
	hw.lim.readable = true;
	hw.limits_rc = -MACNV_LX_EBUSY;
	hw.fan_rc = 0;
	hw.rpm_ok = false;
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.caps_mask == MACNV_POWER_CAP_FAN_PWM);
	macnvd_power_destroy(m);
}

static void test_power_no_control(void)
{
	struct fake_hw hw;
	struct macnv_power_state_resp st;
	struct macnv_power_config cfg;
	struct macnvd_power *m;
	char path[512], before[1024], after[1024];
	long before_len;

	tmp_path(path, sizeof(path), "noctl.json");
	macnv_power_config_init(&cfg);
	cfg.present_mask = MACNV_POWER_FIELD_ALL;
	cfg.power_limit_mw = 150000;
	cfg.fan_pwm_pct = 70;
	CHECK_RC(macnv_power_config_save(path, &cfg), 0);
	before_len = read_file(path, before, sizeof(before));
	CHECK(before_len > 0);

	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, false);
	CHECK(m != NULL);
	if (!m)
		return;
	macnvd_power_apply_startup(m, true, 120000, true);
	CHECK(hw.set_limit_calls == 0 && hw.set_fan_calls == 0);

	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.caps_mask == ALL_CAPS && st.power_now_mw == 123456u);
	CHECK(st.power_limit_current_mw == BOOT_LIMIT_MW && st.fan_pwm_pct == BOOT_PWM_PCT);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	CHECK(st.persisted_mask == MACNV_POWER_FIELD_ALL);
	CHECK(strcmp(st.config_path, path) == 0);

	CHECK_RC(do_set(m, MACNV_POWER_FIELD_POWER_LIMIT, 0, MACNV_POWER_SET_FLAG_PERSIST, 150000,
	                0, &st),
	         -MACNV_LX_EOPNOTSUPP);
	CHECK_RC(do_set(m, 0, MACNV_POWER_FIELD_ALL, MACNV_POWER_SET_FLAG_PERSIST, 0, 0, &st),
	         -MACNV_LX_EOPNOTSUPP);
	CHECK_RC(do_set(m, MACNV_POWER_FIELD_FAN_PWM, 0, 0, 0, 10, &st), -MACNV_LX_EOPNOTSUPP);
	CHECK(hw.set_limit_calls == 0 && hw.set_fan_calls == 0);
	CHECK_RC(read_file(path, after, sizeof(after)), before_len);
	CHECK(strcmp(before, after) == 0);

	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT && st.persist_err == 0);
	macnvd_power_destroy(m);
}

static void test_power_validation(void)
{
	struct fake_hw hw;
	struct macnv_power_state_resp st;
	struct macnv_power_set_req req;
	struct macnvd_power *m;
	const uint32_t P = MACNV_POWER_FIELD_POWER_LIMIT;
	const uint32_t F = MACNV_POWER_FIELD_FAN_PWM;

	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, NULL, false, true);
	CHECK(m != NULL);
	if (!m)
		return;

	CHECK_RC(do_set(m, 0, 0, 0, 0, 0, &st), -MACNV_LX_EINVAL);
	CHECK_RC(do_set(m, 1u << 2, 0, 0, 0, 0, &st), -MACNV_LX_EINVAL);
	CHECK_RC(do_set(m, P | (1u << 31), 0, 0, 150000, 0, &st), -MACNV_LX_EINVAL);
	CHECK_RC(do_set(m, 0, 1u << 5, 0, 0, 0, &st), -MACNV_LX_EINVAL);
	CHECK_RC(do_set(m, P, P, 0, 150000, 0, &st), -MACNV_LX_EINVAL);
	CHECK_RC(do_set(m, P | F, F, 0, 150000, 10, &st), -MACNV_LX_EINVAL);
	CHECK_RC(do_set(m, P, 0, 1u << 2, 150000, 0, &st), -MACNV_LX_EINVAL);
	CHECK_RC(do_set(m, P, 0, 0x80000000u, 150000, 0, &st), -MACNV_LX_EINVAL);
	for (int i = 0; i < 3; i++) {
		req = make_req(P, 0, 0, 150000, 0);
		req.reserved[i] = 1;
		CHECK_RC(macnvd_power_apply_set(m, &req, &st), -MACNV_LX_EINVAL);
	}

	/* Bounds */
	CHECK_RC(do_set(m, P, 0, 0, MIN_LIMIT_MW - 1, 0, &st), -MACNV_LX_ERANGE);
	CHECK_RC(do_set(m, P, 0, MACNV_POWER_SET_FLAG_ALLOW_OVER_DEFAULT, MAX_LIMIT_MW + 1, 0, &st),
	         -MACNV_LX_ERANGE);
	CHECK_RC(do_set(m, P, 0, 0, 0, 0, &st), -MACNV_LX_ERANGE);
	CHECK_RC(do_set(m, P, 0, 0, UINT32_MAX, 0, &st), -MACNV_LX_ERANGE);
	CHECK_RC(do_set(m, F, 0, 0, 0, 101, &st), -MACNV_LX_ERANGE);
	CHECK_RC(do_set(m, F, 0, 0, 0, MACNVD_POWER_FAN_PWM_AUTO, &st), -MACNV_LX_ERANGE);
	/* Over default needs ALLOW_OVER_DEFAULT; the check runs before any write. */
	CHECK_RC(do_set(m, P, 0, 0, BOOT_LIMIT_MW + 1, 0, &st), -MACNV_LX_EPERM);
	CHECK_RC(do_set(m, P | F, 0, MACNV_POWER_SET_FLAG_PERSIST, MAX_LIMIT_MW, 20, &st),
	         -MACNV_LX_EPERM);
	/* A valid field cannot sneak through next to an invalid one. */
	CHECK_RC(do_set(m, P | F, 0, 0, 150000, 101, &st), -MACNV_LX_ERANGE);
	CHECK(hw.set_limit_calls == 0 && hw.set_fan_calls == 0);

	CHECK_RC(do_set(m, P, 0, 0, MIN_LIMIT_MW, 0, &st), 0);
	CHECK(hw.lim.current_mw == MIN_LIMIT_MW && st.power_limit_current_mw == MIN_LIMIT_MW);
	CHECK_RC(do_set(m, P, 0, 0, BOOT_LIMIT_MW, 0, &st), 0);
	CHECK(hw.lim.current_mw == BOOT_LIMIT_MW);
	CHECK_RC(do_set(m, P, 0, MACNV_POWER_SET_FLAG_ALLOW_OVER_DEFAULT, MAX_LIMIT_MW, 0, &st), 0);
	CHECK(hw.lim.current_mw == MAX_LIMIT_MW && st.power_limit_current_mw == MAX_LIMIT_MW);
	CHECK_RC(do_set(m, P, 0, MACNV_POWER_SET_FLAG_ALLOW_OVER_DEFAULT, 150000, 0, &st), 0);
	CHECK_RC(do_set(m, F, 0, 0, 0, 0, &st), 0);
	CHECK(hw.pwm == 0 && !hw.fan_auto);
	CHECK_RC(do_set(m, F, 0, 0, 0, 100, &st), 0);
	CHECK(hw.pwm == 100u);
	CHECK(st.source_mask == MACNV_POWER_SRC_LIVE_RPC && st.persisted_mask == 0);
	macnvd_power_destroy(m);
}

static void test_power_hw_failure(void)
{
	struct fake_hw hw;
	struct macnv_power_state_resp st;
	struct macnvd_power *m;
	const uint32_t P = MACNV_POWER_FIELD_POWER_LIMIT;
	const uint32_t F = MACNV_POWER_FIELD_FAN_PWM;

	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, NULL, false, true);
	CHECK(m != NULL);
	if (!m)
		return;

	hw.set_limit_rc = -MACNV_LX_EBUSY;
	CHECK_RC(do_set(m, P, 0, 0, 150000, 0, &st), -MACNV_LX_EBUSY);
	hw.set_limit_rc = 7; /* nonstandard backend result */
	CHECK_RC(do_set(m, P, 0, 0, 150000, 0, &st), -MACNV_LX_EIO);
	hw.set_limit_rc = -100000;
	CHECK_RC(do_set(m, P, 0, 0, 150000, 0, &st), -MACNV_LX_EIO);
	hw.set_limit_rc = 0;
	CHECK(hw.lim.current_mw == BOOT_LIMIT_MW);

	/* A fan failure after the limit write rolls the limit back. */
	hw.set_fan_rc = -MACNV_LX_ETIMEDOUT;
	CHECK_RC(do_set(m, P | F, 0, 0, 150000, 30, &st), -MACNV_LX_ETIMEDOUT);
	CHECK(hw.lim.current_mw == BOOT_LIMIT_MW);
	CHECK(hw.set_limit_calls == 5);
	hw.set_fan_rc = 0;

	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	macnvd_power_destroy(m);
}

static void test_power_lifecycle(void)
{
	struct fake_hw hw;
	struct macnv_power_state_resp st;
	struct macnv_power_config cfg;
	struct macnvd_power *m;
	char path[512], before[1024], after[1024];
	const uint32_t P = MACNV_POWER_FIELD_POWER_LIMIT;
	const uint32_t F = MACNV_POWER_FIELD_FAN_PWM;
	const uint32_t PERSIST = MACNV_POWER_SET_FLAG_PERSIST;
	const uint32_t OVER = MACNV_POWER_SET_FLAG_ALLOW_OVER_DEFAULT;

	tmp_path(path, sizeof(path), "cfgdir/macnv/power.json");

	/* Boot 1: no saved config; live set with persist. */
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	macnvd_power_apply_startup(m, false, 0, false);
	CHECK(hw.set_limit_calls == 0 && hw.set_fan_calls == 0);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT && st.persisted_mask == 0);

	/* Live set without persist leaves the disk alone. */
	CHECK_RC(do_set(m, F, 0, 0, 0, 25, &st), 0);
	CHECK(!path_exists(path) && st.persisted_mask == 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_LIVE_RPC);

	CHECK_RC(do_set(m, P | F, 0, PERSIST | OVER, 250000, 70, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_LIVE_RPC);
	CHECK(st.persisted_mask == MACNV_POWER_FIELD_ALL && st.persist_err == 0);
	CHECK(st.power_limit_current_mw == 250000u && st.fan_pwm_pct == 70u);
	CHECK_RC(macnv_power_config_load(path, &cfg), 0);
	CHECK(cfg.present_mask == MACNV_POWER_FIELD_ALL && cfg.power_limit_mw == 250000u &&
	      cfg.allow_over_default && cfg.fan_pwm_pct == 70u);
	macnvd_power_destroy(m);

	/* Boot 2: startup replays the saved config. */
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	CHECK(st.persisted_mask == MACNV_POWER_FIELD_ALL);
	macnvd_power_apply_startup(m, false, 0, false);
	CHECK(hw.lim.current_mw == 250000u && hw.pwm == 70u && !hw.fan_auto);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_SAVED_CONFIG);
	macnvd_power_destroy(m);

	/* load_config=false ignores the file entirely. */
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, path, false, true);
	CHECK(m != NULL);
	if (!m)
		return;
	macnvd_power_apply_startup(m, false, 0, false);
	CHECK(hw.set_limit_calls == 0 && hw.set_fan_calls == 0);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.persisted_mask == 0 && st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	macnvd_power_destroy(m);

	/* Boot 3: the CLI override wins over the saved limit without touching power.json. */
	CHECK(read_file(path, before, sizeof(before)) > 0);
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	macnvd_power_apply_startup(m, true, 150000, false);
	CHECK(hw.lim.current_mw == 150000u && hw.pwm == 70u);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == (MACNV_POWER_SRC_SAVED_CONFIG | MACNV_POWER_SRC_CLI_OVERRIDE));
	CHECK(st.persisted_mask == MACNV_POWER_FIELD_ALL);
	CHECK(read_file(path, after, sizeof(after)) > 0 && strcmp(before, after) == 0);

	/* A live limit replaces the CLI override; the saved fan remains. */
	CHECK_RC(do_set(m, P, 0, 0, 160000, 0, &st), 0);
	CHECK(st.source_mask == (MACNV_POWER_SRC_SAVED_CONFIG | MACNV_POWER_SRC_LIVE_RPC));

	/* Reset the limit with persist: back to default, dropped from disk. */
	CHECK_RC(do_set(m, 0, P, PERSIST, 0, 0, &st), 0);
	CHECK(hw.lim.current_mw == BOOT_LIMIT_MW && st.power_limit_current_mw == BOOT_LIMIT_MW);
	CHECK(st.source_mask == MACNV_POWER_SRC_SAVED_CONFIG);
	CHECK(st.persisted_mask == F && st.persist_err == 0);
	CHECK_RC(macnv_power_config_load(path, &cfg), 0);
	CHECK(cfg.present_mask == F && !cfg.allow_over_default && cfg.fan_pwm_pct == 70u);

	/* Reset everything with persist: boot defaults and power.json removed. */
	CHECK_RC(do_set(m, 0, MACNV_POWER_FIELD_ALL, PERSIST, 0, 0, &st), 0);
	CHECK(hw.fan_auto && st.fan_pwm_pct == BOOT_PWM_PCT);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	CHECK(st.persisted_mask == 0 && st.persist_err == 0);
	CHECK(!path_exists(path));
	macnvd_power_destroy(m);

	/* CLI above default needs allow_over_default; then it applies. */
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	macnvd_power_apply_startup(m, true, 260000, false);
	CHECK(hw.set_limit_calls == 0);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	macnvd_power_apply_startup(m, true, 260000, true);
	CHECK(hw.lim.current_mw == 260000u);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_CLI_OVERRIDE);
	/* CLI outside [min, max] is ignored. */
	macnvd_power_apply_startup(m, true, MAX_LIMIT_MW + 1, true);
	CHECK(hw.lim.current_mw == 260000u && hw.set_limit_calls == 1);
	/* Persisting a limit at or below default clears allow_over_default. */
	CHECK_RC(do_set(m, P, 0, PERSIST, 180000, 0, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_LIVE_RPC);
	CHECK_RC(macnv_power_config_load(path, &cfg), 0);
	CHECK(cfg.present_mask == P && cfg.power_limit_mw == 180000u && !cfg.allow_over_default);
	macnvd_power_destroy(m);
}

static void test_power_startup_skips(void)
{
	struct fake_hw hw;
	struct macnv_power_state_resp st;
	struct macnvd_power *m;
	char path[512];

	tmp_path(path, sizeof(path), "skips.json");

	/* Hand-edited over-default limit without allow_over_default is skipped. */
	write_str(path, "{\"schema_version\":1,\"power_limit_mw\":250000}");
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	macnvd_power_apply_startup(m, false, 0, false);
	CHECK(hw.set_limit_calls == 0);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT && st.persisted_mask == 1u);
	macnvd_power_destroy(m);

	/* Saved limit outside this GPU's range, fan without a controller: both skipped. */
	write_str(path, "{\"schema_version\":1,\"power_limit_mw\":50000,\"fan_pwm_pct\":10}");
	fake_init(&hw);
	hw.pwm_ok = false;
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	macnvd_power_apply_startup(m, false, 0, false);
	CHECK(hw.set_limit_calls == 0 && hw.set_fan_calls == 0);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	CHECK(st.persisted_mask == MACNV_POWER_FIELD_ALL);
	macnvd_power_destroy(m);

	/* Backend refusing the replay write leaves the boot default in place. */
	write_str(path, "{\"schema_version\":1,\"power_limit_mw\":150000}");
	fake_init(&hw);
	hw.set_limit_rc = -MACNV_LX_EIO;
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	macnvd_power_apply_startup(m, false, 0, false);
	CHECK(hw.set_limit_calls == 1);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	macnvd_power_destroy(m);

	/* A corrupt power.json is ignored at create. */
	write_str(path, "{\"schema_version\":1,\"power_limit_mw\":");
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	macnvd_power_apply_startup(m, false, 0, false);
	CHECK(hw.set_limit_calls == 0);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.persisted_mask == 0 && st.source_mask == MACNV_POWER_SRC_BOOT_DEFAULT);
	macnvd_power_destroy(m);
}

static void test_power_persist_errors(void)
{
	struct fake_hw hw;
	struct macnv_power_state_resp st;
	struct macnvd_power *m;
	char blocker[512], path[512], target[512], link[512];
	const uint32_t P = MACNV_POWER_FIELD_POWER_LIMIT;
	const uint32_t PERSIST = MACNV_POWER_SET_FLAG_PERSIST;

	/* Parent "directory" is a regular file: save fails with ENOTDIR, hardware still set. */
	tmp_path(blocker, sizeof(blocker), "blocker");
	write_str(blocker, "x");
	snprintf(path, sizeof(path), "%s/power.json", blocker);
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, path, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	CHECK_RC(do_set(m, P, 0, PERSIST, 150000, 0, &st), 0);
	CHECK(st.persist_err == -MACNV_LX_ENOTDIR);
	CHECK(st.persisted_mask == 0 && st.power_limit_current_mw == 150000u);
	CHECK(st.source_mask == MACNV_POWER_SRC_LIVE_RPC);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.persist_err == -MACNV_LX_ENOTDIR); /* sticky until the next save attempt */

	/* Recovery: once the parent can be created, the next persist succeeds and clears it. */
	CHECK(unlink(blocker) == 0);
	CHECK_RC(do_set(m, P, 0, PERSIST, 160000, 0, &st), 0);
	CHECK(st.persist_err == 0 && st.persisted_mask == P);
	CHECK_RC(macnvd_power_get_state(m, &st), 0);
	CHECK(st.persist_err == 0);
	macnvd_power_destroy(m);

	/* Symlink at the config path: refused, reported as Linux ELOOP (40). */
	tmp_path(target, sizeof(target), "persist_target.json");
	tmp_path(link, sizeof(link), "persist_link.json");
	CHECK(symlink(target, link) == 0);
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, link, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	CHECK_RC(do_set(m, P, 0, PERSIST, 150000, 0, &st), 0);
	CHECK(st.persist_err == -40);
	CHECK(!path_exists(target));
	macnvd_power_destroy(m);

	/* No config path: persistence is unavailable. */
	fake_init(&hw);
	m = macnvd_power_create(&k_fake_ops, &hw, NULL, true, true);
	CHECK(m != NULL);
	if (!m)
		return;
	CHECK_RC(do_set(m, P, 0, PERSIST, 150000, 0, &st), 0);
	CHECK(st.persist_err == -MACNV_LX_ENOENT && st.persisted_mask == 0);
	CHECK(hw.lim.current_mw == 150000u);
	macnvd_power_destroy(m);
}

int main(void)
{
	make_tmpdir();

	test_config_parse_valid();
	test_config_parse_reject();
	test_config_format();
	test_config_load_save();
	test_config_default_path();

	test_power_create();
	test_power_get_state();
	test_power_readonly_fallback();
	test_power_no_control();
	test_power_validation();
	test_power_hw_failure();
	test_power_lifecycle();
	test_power_startup_skips();
	test_power_persist_errors();

	remove_tmpdir();
	if (g_fail) {
		fprintf(stderr, "test_macnv_power: %d failure(s)\n", g_fail);
		return 1;
	}
	printf("test_macnv_power: all tests passed\n");
	return 0;
}
