/*
 * cudart_fatbin.h — Fatbin extraction, ELF64 cubin kernel enumeration, and
 * Itanium C++ name demangling/canonicalization for macnv libcudart.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef MACNV_CUDART_FATBIN_H
#define MACNV_CUDART_FATBIN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Extract an uncompressed ELF64 cubin from a fatbin wrapper (0x466243b1),
 * raw fatbin container (0xba55ed50), or raw ELF64 cubin.
 *
 * Selection priority for multi-arch fatbins:
 *   1. Exact arch == target_sm
 *   2. Highest arch in same major generation (arch / 10 == target_sm / 10 && arch <= target_sm)
 *   3. Sole ELF entry when target_sm == 0 or single-arch fatbin
 *
 * Returns 0 on success, -ENOTSUP if only compressed records exist, -ENOENT if
 * no compatible cubin was found, or -EINVAL on malformed inputs.
 */
int macnv_fatbin_extract_cubin(const void *fatCubin, uint32_t target_sm, const void **cubin_out,
                               size_t *cubin_len_out);

/*
 * Enumerate kernel names from SHT_PROGBITS sections named ".text.<kernel>"
 * inside a bounded ELF64 cubin buffer.
 *
 * Caller frees the returned array with macnv_cubin_free_kernel_list().
 */
int macnv_cubin_list_kernels(const void *cubin, size_t len, char ***names_out, size_t *count_out);
void macnv_cubin_free_kernel_list(char **names, size_t count);

/*
 * Demangle an Itanium C++ mangled symbol (implemented in cudart_demangle.cpp).
 * Returns a malloc'd string owned by the caller, or NULL if invalid.
 */
char *macnv_demangle_itanium(const char *mangled);

/*
 * Demangle and canonicalize a mangled kernel name for host/device matching
 * (collapsing _INTERNAL_<hex>_...:: namespaces, `long long` -> `long`, and
 * integer literal suffixes `ll`/`ull` -> `l`/`ul`).
 * Returns a malloc'd string owned by the caller, or NULL if demangling fails.
 */
char *macnv_canonicalize_kernel_name(const char *mangled);

/*
 * Match `requested` against `candidates[0..count-1]` using:
 *   1. Exact string match
 *   2. _ZL <-> _Z internal-linkage toggle
 *   3. Canonicalized demangled match
 *
 * Returns a pointer to the matching element in `candidates`, or NULL if none.
 */
const char *macnv_match_kernel_name(const char *requested, char *const *candidates, size_t count);

#ifdef __cplusplus
}
#endif

#endif /* MACNV_CUDART_FATBIN_H */
