/*
 * libFuzzer harness for the macnv CLI RFC 8259 JSON parser and serializers.
 *
 * Every successful parse must survive a compact stringify/reparse round trip whose output is
 * byte-identical on a second stringify; the Python-compatible writer and the key-order
 * preserving parser are exercised on the same input.
 *
 * Build with:  clang++ -std=c++20 -g -fsanitize=fuzzer,address,undefined -Isrc \
 *                 tests/fuzz/fuzz_cli_json.cpp src/cli/json.cpp
 * Without libFuzzer, -DMACNV_FUZZ_STANDALONE adds a main() that replays the files named on the
 * command line, or a built-in deterministic corpus when none are given.
 */

#include "cli/json.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
	if (size > 65536u)
		return 0;

	std::string_view input(reinterpret_cast<const char *>(data), size);
	macnv::cli::JsonValue val;
	std::string err;
	if (macnv::cli::json_parse(input, val, &err) == 0) {
		const std::string compact = macnv::cli::json_stringify(val);
		/* The parser admits only well-formed UTF-8 without NUL, so its output is too. */
		if (!macnv::cli::is_valid_utf8(compact) || compact.find('\0') != std::string::npos)
			std::abort();
		macnv::cli::JsonValue reparsed;
		if (macnv::cli::json_parse(compact, reparsed, &err) != 0)
			std::abort();
		if (macnv::cli::json_stringify(reparsed) != compact)
			std::abort();

		(void)macnv::cli::json_dumps_python(val);
		macnv::cli::JsonDumpsOptions opts;
		opts.indent = 2;
		opts.compact = true;
		(void)macnv::cli::json_dumps_python(val, opts);
	}

	macnv::cli::JsonValue ordered;
	macnv::cli::JsonParseOptions parse_opts;
	parse_opts.preserve_key_order = true;
	if (macnv::cli::json_parse(input, ordered, nullptr, parse_opts) == 0)
		(void)macnv::cli::json_dumps_python(ordered);
	return 0;
}

#ifdef MACNV_FUZZ_STANDALONE
int main(int argc, char **argv)
{
	int files_run = 0;
	for (int i = 1; i < argc; i++) {
		if (argv[i][0] == '-')
			continue; /* ignore libFuzzer flags (-max_total_time, -runs, etc.) */
		FILE *f = std::fopen(argv[i], "rb");
		if (!f) {
			std::perror(argv[i]);
			return 2;
		}
		std::vector<uint8_t> buf(65536u + 1u);
		const size_t n = std::fread(buf.data(), 1u, buf.size(), f);
		std::fclose(f);
		(void)LLVMFuzzerTestOneInput(buf.data(), n);
		files_run++;
	}
	if (files_run == 0) {
		/* Built-in deterministic corpus: seeds plus byte-level mutations of each seed. */
		static const char *const k_seeds[] = {
			"{}",
			"[]",
			"null",
			"{\"a\":[1,2.5,-3e10,true,false,null],\"b\":{\"c\":\"\\u00e9\\n\"}}",
			"[\"\\ud83d\\ude00\",1e308,-0,9223372036854775807,-9223372036854775808]",
			"{\"version\":1,\"active\":[{\"id\":\"job_0001\",\"devices\":[\"cuda\"]}]}",
			"[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]]",
			"{\"k\":\"\\ud800\"}",
			"[1,]",
			"{\"a\" 1}",
		};
		uint32_t rng = 0x51a7f00du;
		for (const char *seed : k_seeds) {
			const std::string s(seed);
			(void)LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t *>(s.data()),
			                             s.size());
			for (int iter = 0; iter < 256; iter++) {
				std::string m = s;
				rng = rng * 1664525u + 1013904223u;
				const size_t edits = 1u + (rng >> 28);
				for (size_t e = 0; e < edits && !m.empty(); e++) {
					rng = rng * 1664525u + 1013904223u;
					m[(rng >> 8) % m.size()] = static_cast<char>(rng >> 24);
				}
				(void)LLVMFuzzerTestOneInput(
					reinterpret_cast<const uint8_t *>(m.data()), m.size());
			}
		}
	}
	return 0;
}
#endif
