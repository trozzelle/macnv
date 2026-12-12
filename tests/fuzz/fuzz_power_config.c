/*
 * libFuzzer harness for the power.json parser.
 *
 * Every input is handed to macnv_power_config_parse(). Anything the parser accepts must format,
 * the rendered JSON must parse back to the identical configuration, and formatting that result
 * must reproduce the same bytes.
 *
 * Build with:  cc -std=c11 -g -fsanitize=fuzzer,address,undefined -Iinclude -Isrc \
 *                 tests/fuzz/fuzz_power_config.c src/macnv_power_config.c
 * Without libFuzzer, -DMACNV_FUZZ_STANDALONE adds a main() that replays the files named on the
 * command line.
 */

#if !defined(__APPLE__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "macnv_power_config.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_FORMAT_BYTES 512u

static bool cfg_equal(const struct macnv_power_config *a, const struct macnv_power_config *b)
{
	return a->present_mask == b->present_mask &&
	       a->allow_over_default == b->allow_over_default &&
	       a->power_limit_mw == b->power_limit_mw && a->fan_pwm_pct == b->fan_pwm_pct;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
	struct macnv_power_config cfg, back;
	char out[FUZZ_FORMAT_BYTES], out2[FUZZ_FORMAT_BYTES];
	size_t len = 0, len2 = 0;

	if (size > MACNV_POWER_CONFIG_MAX_BYTES)
		return 0; /* load never hands the parser more than this */
	if (macnv_power_config_parse((const char *)data, size, &cfg) != 0)
		return 0;

	if ((cfg.present_mask & ~MACNV_POWER_FIELD_ALL) != 0 || cfg.fan_pwm_pct > 100u)
		abort();
	if (macnv_power_config_format(&cfg, out, sizeof(out), &len) != 0)
		abort(); /* anything parse accepts must format */
	if (len != strlen(out))
		abort();
	if (macnv_power_config_parse(out, len, &back) != 0 || !cfg_equal(&cfg, &back))
		abort();
	if (macnv_power_config_format(&back, out2, sizeof(out2), &len2) != 0 || len2 != len ||
	    memcmp(out, out2, len) != 0)
		abort();
	return 0;
}

#ifdef MACNV_FUZZ_STANDALONE
static const char k_seed_full[] =
	"{\"schema_version\":1,\"power_limit_mw\":250000,\"allow_over_default\":true,"
	"\"fan_pwm_pct\":60}";
static const char *const k_seeds[] = {
	"{\"schema_version\":1}",
	k_seed_full,
	" { \"fan_pwm_pct\" : 100 , \"schema_version\" : 1 } ",
	"{\"allow_over_default\":false,\"schema_version\":1,\"power_limit_mw\":4294967295}",
	"{\"schema_version\":1,\"power_limit_mw\":0}",
};

/* Deterministic byte-level mutations of the seeds, plus pure noise. */
static void run_builtin_corpus(void)
{
	uint32_t rng = 0x9e3779b9u;
	uint8_t buf[256];

	for (size_t s = 0; s < sizeof(k_seeds) / sizeof(k_seeds[0]); s++)
		(void)LLVMFuzzerTestOneInput((const uint8_t *)k_seeds[s], strlen(k_seeds[s]));

	for (int iter = 0; iter < 4096; iter++) {
		const char *seed = k_seeds[(size_t)iter % (sizeof(k_seeds) / sizeof(k_seeds[0]))];
		size_t len = strlen(seed);
		int nmut;

		memcpy(buf, seed, len);
		rng = rng * 1664525u + 1013904223u;
		nmut = 1 + (int)((rng >> 28) & 3u);
		for (int k = 0; k < nmut; k++) {
			size_t pos;

			rng = rng * 1664525u + 1013904223u;
			pos = (size_t)(rng >> 8) % (len + 1);
			switch ((rng >> 4) & 3u) {
			case 0: /* overwrite */
				if (pos < len)
					buf[pos] = (uint8_t)(rng >> 24);
				break;
			case 1: /* delete */
				if (pos < len) {
					memmove(buf + pos, buf + pos + 1, len - pos - 1);
					len--;
				}
				break;
			case 2: /* insert a JSON-ish byte */
				if (len < sizeof(buf)) {
					static const char k_alpha[] =
						"{}[]:,\" 0123456789-+.etrufalsn\\";

					memmove(buf + pos + 1, buf + pos, len - pos);
					buf[pos] = (uint8_t)
						k_alpha[(rng >> 24) % (sizeof(k_alpha) - 1)];
					len++;
				}
				break;
			default: /* truncate */
				len = pos;
				break;
			}
		}
		(void)LLVMFuzzerTestOneInput(buf, len);
	}

	for (int iter = 0; iter < 512; iter++) {
		size_t len;

		rng = rng * 1664525u + 1013904223u;
		len = (size_t)(rng % sizeof(buf));
		for (size_t j = 0; j < len; j++) {
			rng = rng * 1664525u + 1013904223u;
			buf[j] = (uint8_t)(rng >> 24);
		}
		(void)LLVMFuzzerTestOneInput(buf, len);
	}
}

int main(int argc, char **argv)
{
	int files_run = 0;

	for (int i = 1; i < argc; i++) {
		if (argv[i][0] == '-')
			continue; /* ignore libFuzzer flags (-max_total_time, -runs, etc.) */
		FILE *f = fopen(argv[i], "rb");
		if (!f) {
			perror(argv[i]);
			return 2;
		}
		uint8_t *buf = (uint8_t *)malloc(MACNV_POWER_CONFIG_MAX_BYTES + 1u);
		size_t n = buf ? fread(buf, 1, MACNV_POWER_CONFIG_MAX_BYTES + 1u, f) : 0;
		fclose(f);
		if (buf)
			(void)LLVMFuzzerTestOneInput(buf, n);
		free(buf);
		files_run++;
	}
	if (files_run == 0)
		run_builtin_corpus();
	return 0;
}
#endif
