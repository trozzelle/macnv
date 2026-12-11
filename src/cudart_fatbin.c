/*
 * cudart_fatbin.c — Fatbin container parser, ELF64 cubin kernel enumerator,
 * and canonical kernel name matcher.
 *
 * SPDX-License-Identifier: MIT
 */
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "cudart_fatbin.h"

#include <ctype.h>
#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FATBIN_WRAPPER_MAGIC 0x466243b1u
#define FATBIN_CONTAINER_MAGIC 0xba55ed50u
#define FATBIN_CONTAINER_HDR 16u
#define FATBIN_RECORD_MIN_HDR 64u
#define FATBIN_KIND_ELF 2u
#define FATBIN_COMPRESS_MASK 0xF000u

#define ELF_HDR_SIZE 64u
#define ELF_CLASS_64 2u
#define ELF_DATA_LSB 1u
#define ELF_SHT_PROGBITS 1u
#define ELF_SHT_NOBITS 8u

struct fatbin_wrapper {
	uint32_t magic;
	uint32_t version;
	const void *data;
	void *filename_or_fatbins;
};

struct cubin_cand {
	const void *ptr;
	size_t len;
	uint32_t arch;
};

static uint16_t rd16(const uint8_t *p)
{
	uint16_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static uint32_t rd32(const uint8_t *p)
{
	uint32_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static uint64_t rd64(const uint8_t *p)
{
	uint64_t v;
	memcpy(&v, p, sizeof(v));
	return v;
}

static bool is_elf64_le(const uint8_t *p, size_t len)
{
	return len >= ELF_HDR_SIZE && p[0] == 0x7fu && p[1] == 'E' && p[2] == 'L' && p[3] == 'F' &&
	       p[4] == ELF_CLASS_64 && p[5] == ELF_DATA_LSB;
}

static size_t raw_elf64_image_size(const uint8_t *e)
{
	if (!is_elf64_le(e, ELF_HDR_SIZE))
		return 0u;
	uint64_t shoff = rd64(e + 40u);
	uint16_t shentsize = rd16(e + 58u);
	uint16_t shnum = rd16(e + 60u);

	if (shnum == 0u || shoff == 0u)
		return ELF_HDR_SIZE;
	if (shentsize < ELF_HDR_SIZE)
		return 0u;
	if ((uint64_t)shnum > (UINT64_MAX - shoff) / (uint64_t)shentsize)
		return 0u;

	uint64_t max_end = shoff + (uint64_t)shnum * (uint64_t)shentsize;
	for (uint16_t i = 0; i < shnum; ++i) {
		const uint8_t *sh = e + shoff + (uint64_t)i * (uint64_t)shentsize;
		uint32_t sh_type = rd32(sh + 4u);
		uint64_t sh_off = rd64(sh + 24u);
		uint64_t sh_size = rd64(sh + 32u);
		if (sh_type == ELF_SHT_NOBITS)
			continue;
		if (sh_off > UINT64_MAX - sh_size)
			return 0u;
		if (sh_off + sh_size > max_end)
			max_end = sh_off + sh_size;
	}
	if (max_end > (uint64_t)SIZE_MAX)
		return 0u;
	return (size_t)max_end;
}

int macnv_fatbin_extract_cubin(const void *fatCubin, uint32_t target_sm, const void **cubin_out,
                               size_t *cubin_len_out)
{
	if (!fatCubin || !cubin_out || !cubin_len_out)
		return -EINVAL;
	*cubin_out = NULL;
	*cubin_len_out = 0u;

	const uint8_t *base = (const uint8_t *)fatCubin;
	uint32_t magic0 = rd32(base);
	if (magic0 == FATBIN_WRAPPER_MAGIC) {
		struct fatbin_wrapper w;
		memcpy(&w, base, sizeof(w));
		if ((w.version != 1u && w.version != 2u) || !w.data)
			return -EINVAL;
		base = (const uint8_t *)w.data;
	}

	/* Direct raw ELF64 cubin */
	if (is_elf64_le(base, ELF_HDR_SIZE)) {
		size_t elf_len = raw_elf64_image_size(base);
		if (elf_len < ELF_HDR_SIZE)
			return -EINVAL;
		*cubin_out = base;
		*cubin_len_out = elf_len;
		return 0;
	}

	uint32_t fat_magic = rd32(base);
	if (fat_magic != FATBIN_CONTAINER_MAGIC)
		return -EINVAL;

	uint16_t fat_ver = rd16(base + 4u);
	uint16_t fat_hdr_sz = rd16(base + 6u);
	uint64_t fat_payload = rd64(base + 8u);
	if (fat_ver < 1u || fat_hdr_sz < FATBIN_CONTAINER_HDR)
		return -EINVAL;
	if (fat_payload > (uint64_t)SIZE_MAX - (uint64_t)fat_hdr_sz)
		return -EINVAL;

	size_t off = (size_t)fat_hdr_sz;
	size_t end = (size_t)fat_hdr_sz + (size_t)fat_payload;

	struct cubin_cand *cands = NULL;
	size_t ncands = 0u;
	size_t cands_cap = 0u;
	bool saw_compressed = false;
	int err = 0;

	while (off + FATBIN_RECORD_MIN_HDR <= end) {
		const uint8_t *rec = base + off;
		uint16_t kind = rd16(rec + 0u);
		uint32_t ehs = rd32(rec + 4u);
		uint64_t stride = rd64(rec + 8u);
		uint32_t cs = rd32(rec + 16u);
		uint32_t arch = rd32(rec + 28u);
		uint32_t flags = rd32(rec + 40u);

		if (ehs < FATBIN_RECORD_MIN_HDR || (size_t)ehs > end - off ||
		    stride > (uint64_t)(end - off - (size_t)ehs)) {
			err = -EINVAL;
			break;
		}

		if (kind == FATBIN_KIND_ELF) {
			if ((flags & FATBIN_COMPRESS_MASK) != 0u) {
				saw_compressed = true;
			} else {
				size_t elen = (cs > 0u && (uint64_t)cs <= stride) ? (size_t)cs
				                                                  : (size_t)stride;
				const uint8_t *payload = rec + ehs;
				if (is_elf64_le(payload, elen)) {
					if (ncands == cands_cap) {
						size_t new_cap = cands_cap ? cands_cap * 2u : 8u;
						struct cubin_cand *nc =
							(struct cubin_cand *)realloc(
								cands, new_cap * sizeof(*nc));
						if (!nc) {
							err = -ENOMEM;
							break;
						}
						cands = nc;
						cands_cap = new_cap;
					}
					cands[ncands].ptr = payload;
					cands[ncands].len = elen;
					cands[ncands].arch = arch;
					ncands++;
				}
			}
		}

		off += (size_t)ehs + (size_t)stride;
	}

	if (err == 0 && off != end)
		err = -EINVAL;

	if (err != 0) {
		free(cands);
		return err;
	}

	if (ncands == 0u) {
		free(cands);
		return saw_compressed ? -ENOTSUP : -ENOENT;
	}

	ssize_t chosen = -1;
	if (target_sm == 0u) {
		chosen = 0;
	} else {
		for (size_t i = 0; i < ncands; ++i) {
			if (cands[i].arch == target_sm) {
				chosen = (ssize_t)i;
				break;
			}
		}
		if (chosen < 0) {
			uint32_t target_major = target_sm / 10u;
			uint32_t best_arch = 0u;
			for (size_t i = 0; i < ncands; ++i) {
				uint32_t a = cands[i].arch;
				if (a / 10u == target_major && a <= target_sm && a >= best_arch) {
					best_arch = a;
					chosen = (ssize_t)i;
				}
			}
		}
		if (chosen < 0 && ncands == 1u)
			chosen = 0;
	}

	if (chosen < 0) {
		free(cands);
		return saw_compressed ? -ENOTSUP : -ENOENT;
	}

	*cubin_out = cands[(size_t)chosen].ptr;
	*cubin_len_out = cands[(size_t)chosen].len;
	free(cands);
	return 0;
}

int macnv_cubin_list_kernels(const void *cubin, size_t len, char ***names_out, size_t *count_out)
{
	if (!cubin || !names_out || !count_out)
		return -EINVAL;
	*names_out = NULL;
	*count_out = 0u;

	const uint8_t *e = (const uint8_t *)cubin;
	if (!is_elf64_le(e, len))
		return -EINVAL;

	uint64_t shoff = rd64(e + 40u);
	uint16_t shentsize = rd16(e + 58u);
	uint16_t shnum = rd16(e + 60u);
	uint16_t shstrndx = rd16(e + 62u);

	if (shnum == 0u)
		return 0;
	if (shentsize < ELF_HDR_SIZE)
		return -EINVAL;
	if (shoff > len || (uint64_t)shnum > (len - shoff) / (uint64_t)shentsize)
		return -EINVAL;
	if (shstrndx >= shnum)
		return -EINVAL;

	const uint8_t *str_sh = e + shoff + (uint64_t)shstrndx * (uint64_t)shentsize;
	uint64_t stroff = rd64(str_sh + 24u);
	uint64_t strsz = rd64(str_sh + 32u);
	if (stroff > len || strsz > len - stroff)
		return -EINVAL;

	const char *strtab = (const char *)(e + stroff);
	char **names = (char **)calloc(shnum, sizeof(char *));
	if (!names)
		return -ENOMEM;

	size_t count = 0u;
	for (uint16_t i = 0; i < shnum; ++i) {
		const uint8_t *sh = e + shoff + (uint64_t)i * (uint64_t)shentsize;
		uint32_t sh_name = rd32(sh + 0u);
		uint32_t sh_type = rd32(sh + 4u);

		if (sh_type != ELF_SHT_PROGBITS)
			continue;
		if ((uint64_t)sh_name >= strsz)
			continue;

		const char *s = strtab + sh_name;
		size_t rem = (size_t)(strsz - (uint64_t)sh_name);
		if (!memchr(s, '\0', rem))
			continue;
		if (strncmp(s, ".text.", 6u) != 0 || s[6] == '\0')
			continue;

		char *dup = strdup(s + 6u);
		if (!dup) {
			macnv_cubin_free_kernel_list(names, count);
			return -ENOMEM;
		}
		names[count++] = dup;
	}

	if (count == 0u) {
		free(names);
		names = NULL;
	}
	*names_out = names;
	*count_out = count;
	return 0;
}

void macnv_cubin_free_kernel_list(char **names, size_t count)
{
	if (!names)
		return;
	for (size_t i = 0; i < count; ++i)
		free(names[i]);
	free(names);
}

static bool is_ident_char(char c)
{
	unsigned char uc = (unsigned char)c;
	return isalnum(uc) || uc == '_';
}

char *macnv_canonicalize_kernel_name(const char *mangled)
{
	char *d = macnv_demangle_itanium(mangled);
	if (!d)
		return NULL;

	size_t dlen = strlen(d);
	char *out = (char *)malloc(dlen + 1u);
	if (!out) {
		free(d);
		return NULL;
	}

	char *o = out;
	const char *p = d;
	while (*p != '\0') {
		if (strncmp(p, "_INTERNAL_", 10u) == 0 && (p == d || !is_ident_char(p[-1]))) {
			const char *q = p;
			while (*q != '\0' && is_ident_char(*q))
				q++;
			if (q[0] == ':' && q[1] == ':') {
				p = q + 2;
				continue;
			}
		}

		if (strncmp(p, "long long", 9u) == 0 && (p == d || !is_ident_char(p[-1])) &&
		    !is_ident_char(p[9])) {
			memcpy(o, "long", 4u);
			o += 4;
			p += 9;
			continue;
		}

		if (isdigit((unsigned char)*p) && (p == d || !is_ident_char(p[-1]))) {
			while (isdigit((unsigned char)*p))
				*o++ = *p++;
			if (*p == 'u' || *p == 'U')
				*o++ = *p++;
			if (p[0] == 'l' && p[1] == 'l' && !is_ident_char(p[2])) {
				*o++ = 'l';
				p += 2;
			}
			continue;
		}

		*o++ = *p++;
	}

	*o = '\0';
	free(d);
	return out;
}

const char *macnv_match_kernel_name(const char *requested, char *const *candidates, size_t count)
{
	if (!requested || !requested[0] || !candidates || count == 0u)
		return NULL;

	/* 1. Exact match */
	for (size_t i = 0; i < count; ++i) {
		if (candidates[i] && strcmp(requested, candidates[i]) == 0)
			return candidates[i];
	}

	/* 2. _ZL <-> _Z internal-linkage toggle */
	size_t rlen = strlen(requested);
	if (strncmp(requested, "_ZL", 3u) == 0) {
		char *alt = (char *)malloc(rlen);
		if (alt) {
			alt[0] = '_';
			alt[1] = 'Z';
			memcpy(alt + 2, requested + 3, rlen - 3u + 1u);
			for (size_t i = 0; i < count; ++i) {
				if (candidates[i] && strcmp(alt, candidates[i]) == 0) {
					free(alt);
					return candidates[i];
				}
			}
			free(alt);
		}
	} else if (strncmp(requested, "_Z", 2u) == 0) {
		char *alt = (char *)malloc(rlen + 2u);
		if (alt) {
			alt[0] = '_';
			alt[1] = 'Z';
			alt[2] = 'L';
			memcpy(alt + 3, requested + 2, rlen - 2u + 1u);
			for (size_t i = 0; i < count; ++i) {
				if (candidates[i] && strcmp(alt, candidates[i]) == 0) {
					free(alt);
					return candidates[i];
				}
			}
			free(alt);
		}
	}

	/* 3. Canonicalized demangled match */
	char *req_canon = macnv_canonicalize_kernel_name(requested);
	if (!req_canon)
		return NULL;

	const char *matched = NULL;
	for (size_t i = 0; i < count; ++i) {
		if (!candidates[i])
			continue;
		char *cand_canon = macnv_canonicalize_kernel_name(candidates[i]);
		if (cand_canon) {
			bool eq = (strcmp(req_canon, cand_canon) == 0);
			free(cand_canon);
			if (eq) {
				matched = candidates[i];
				break;
			}
		}
	}

	free(req_canon);
	return matched;
}
