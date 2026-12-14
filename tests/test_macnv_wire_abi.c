/*
 * Cross-architecture Wire v3 ABI pin for every payload an x86_64 (Rosetta 2)
 * client shares with the native arm64 macnvd daemon.
 *
 * SPDX-License-Identifier: MIT
 *
 * Every size, alignment, and field offset below is checked at compile time with
 * _Static_assert. Compiling this file for both -arch arm64 and -arch x86_64
 * verifies both architectures match the golden table; main() also prints the
 * full table so the Makefile can diff arm64 and x86_64 stdout byte-for-byte
 * wherever Rosetta 2 is installed.
 */
#include "macnv/wire.h"

#include <stdalign.h>
#include <stddef.h>
#include <stdio.h>

#define ABI_WIRE_TYPES(T)                                                                          \
	T(struct macnv_msg_hdr, 24, 4)                                                             \
	T(struct macnv_slab_bundle_hdr, 8, 4)                                                      \
	T(struct macnv_slab_desc, 16, 8)                                                           \
	T(struct macnv_telemetry_resp, 344, 8)                                                     \
	T(struct macnv_power_state_resp, 336, 8)                                                   \
	T(struct macnv_power_set_req, 32, 4)                                                       \
	T(struct macnv_cuda_info_resp, 320, 8)                                                     \
	T(struct macnv_cuda_mem_info_resp, 16, 8)                                                  \
	T(struct macnv_cuda_malloc_req, 8, 8)                                                      \
	T(struct macnv_cuda_malloc_resp, 8, 8)                                                     \
	T(struct macnv_cuda_free_req, 8, 8)                                                        \
	T(struct macnv_cuda_handle_req, 8, 8)                                                      \
	T(struct macnv_cuda_handle_resp, 8, 8)                                                     \
	T(struct macnv_cuda_create_req, 8, 4)                                                      \
	T(struct macnv_cuda_memcpy_htod_req, 24, 8)                                                \
	T(struct macnv_cuda_memcpy_dtoh_req, 24, 8)                                                \
	T(struct macnv_cuda_memcpy_dtod_req, 32, 8)                                                \
	T(struct macnv_cuda_memset_req, 32, 8)                                                     \
	T(struct macnv_cuda_module_load_req, 8, 8)                                                 \
	T(struct macnv_cuda_get_kernel_req, 16, 8)                                                 \
	T(struct macnv_cuda_param_desc, 4, 2)                                                      \
	T(struct macnv_cuda_get_kernel_resp, 288, 8)                                               \
	T(struct macnv_cuda_get_global_req, 16, 8)                                                 \
	T(struct macnv_cuda_get_global_resp, 16, 8)                                                \
	T(struct macnv_cuda_launch_req, 48, 8)                                                     \
	T(struct macnv_cuda_stream_wait_event_req, 16, 8)                                          \
	T(struct macnv_cuda_event_record_req, 16, 8)                                               \
	T(struct macnv_cuda_event_query_resp, 8, 4)                                                \
	T(struct macnv_cuda_event_elapsed_req, 16, 8)                                              \
	T(struct macnv_cuda_event_elapsed_resp, 8, 8)                                              \
	T(struct macnv_cuda_graph_begin_req, 16, 8)                                                \
	T(struct macnv_cuda_graph_launch_req, 16, 8)                                               \
	T(struct macnv_slab_alloc_req, 16, 8)                                                      \
	T(struct macnv_slab_alloc_resp, 40, 8)                                                     \
	T(struct macnv_slab_free_req, 8, 8)                                                        \
	T(struct macnv_slab_info_resp, 40, 8)                                                      \
	T(struct macnv_vk_info_resp, 296, 8)                                                       \
	T(struct macnv_vk_dev_create_req, 8, 4)                                                    \
	T(struct macnv_vk_dev_create_resp, 56, 8)                                                  \
	T(struct macnv_vk_id_req, 8, 4)                                                            \
	T(struct macnv_vk_id_resp, 8, 4)                                                           \
	T(struct macnv_vk_bo_alloc_req, 24, 8)                                                     \
	T(struct macnv_vk_bo_alloc_resp, 32, 8)                                                    \
	T(struct macnv_vk_bo_import_req, 8, 4)                                                     \
	T(struct macnv_vk_vm_bind_req, 16, 4)                                                      \
	T(struct macnv_vk_bind_op, 40, 8)                                                          \
	T(struct macnv_vk_sync_op, 16, 8)                                                          \
	T(struct macnv_vk_chan_create_req, 8, 4)                                                   \
	T(struct macnv_vk_exec_req, 16, 4)                                                         \
	T(struct macnv_vk_push, 16, 8)                                                             \
	T(struct macnv_vk_sync_create_req, 16, 8)                                                  \
	T(struct macnv_vk_sync_create_resp, 16, 8)                                                 \
	T(struct macnv_vk_sync_wait_req, 16, 8)                                                    \
	T(struct macnv_vk_sync_signal_req, 16, 8)                                                  \
	T(struct macnv_vk_sync_query_resp, 8, 8)                                                   \
	T(struct macnv_vk_timestamp_resp, 8, 8)

#define ABI_WIRE_FIELDS(F)                                                                         \
	F(struct macnv_msg_hdr, magic, 0)                                                          \
	F(struct macnv_msg_hdr, version, 4)                                                        \
	F(struct macnv_msg_hdr, op, 6)                                                             \
	F(struct macnv_msg_hdr, flags, 8)                                                          \
	F(struct macnv_msg_hdr, req_id, 12)                                                        \
	F(struct macnv_msg_hdr, payload_len, 16)                                                   \
	F(struct macnv_msg_hdr, status, 20)                                                        \
	F(struct macnv_slab_bundle_hdr, nslab_fds, 0)                                              \
	F(struct macnv_slab_bundle_hdr, reserved, 4)                                               \
	F(struct macnv_slab_desc, slab_id, 0)                                                      \
	F(struct macnv_slab_desc, reserved, 4)                                                     \
	F(struct macnv_slab_desc, slab_size, 8)                                                    \
	F(struct macnv_slab_alloc_resp, handle, 0)                                                 \
	F(struct macnv_slab_alloc_resp, slab_id, 8)                                                \
	F(struct macnv_slab_alloc_resp, slab_offset, 16)                                           \
	F(struct macnv_slab_alloc_resp, alloc_size, 24)                                            \
	F(struct macnv_slab_alloc_resp, devptr, 32)                                                \
	F(struct macnv_telemetry_resp, daemon_version, 328)                                        \
	F(struct macnv_cuda_info_resp, daemon_version, 48)                                         \
	F(struct macnv_vk_info_resp, pci_vendor_id, 0)                                             \
	F(struct macnv_vk_info_resp, pci_device_id, 2)                                             \
	F(struct macnv_vk_info_resp, pci_revision_id, 4)                                           \
	F(struct macnv_vk_info_resp, architecture, 8)                                              \
	F(struct macnv_vk_info_resp, class_3d, 24)                                                 \
	F(struct macnv_vk_info_resp, sm_version, 60)                                               \
	F(struct macnv_vk_info_resp, sem_slots, 68)                                                \
	F(struct macnv_vk_info_resp, vram_total_bytes, 80)                                         \
	F(struct macnv_vk_info_resp, vram_free_bytes, 88)                                          \
	F(struct macnv_vk_info_resp, va_start, 96)                                                 \
	F(struct macnv_vk_info_resp, va_end, 104)                                                  \
	F(struct macnv_vk_info_resp, sem_va, 112)                                                  \
	F(struct macnv_vk_info_resp, gart_total_bytes, 120)                                        \
	F(struct macnv_vk_info_resp, gart_free_bytes, 128)                                         \
	F(struct macnv_vk_info_resp, daemon_version, 136)                                          \
	F(struct macnv_vk_info_resp, chip_name, 152)                                               \
	F(struct macnv_vk_info_resp, device_name, 168)                                             \
	F(struct macnv_vk_dev_create_resp, vm_id, 0)                                               \
	F(struct macnv_vk_dev_create_resp, sem_slab_id, 8)                                         \
	F(struct macnv_vk_dev_create_resp, va_start, 16)                                           \
	F(struct macnv_vk_dev_create_resp, sem_slab_offset, 40)                                    \
	F(struct macnv_vk_dev_create_resp, sem_size, 48)                                           \
	F(struct macnv_vk_bo_alloc_req, vm_id, 0)                                                  \
	F(struct macnv_vk_bo_alloc_req, flags, 4)                                                  \
	F(struct macnv_vk_bo_alloc_req, size, 8)                                                   \
	F(struct macnv_vk_bo_alloc_req, align, 16)                                                 \
	F(struct macnv_vk_bo_alloc_resp, bo_id, 0)                                                 \
	F(struct macnv_vk_bo_alloc_resp, slab_id, 4)                                               \
	F(struct macnv_vk_bo_alloc_resp, actual_size, 8)                                           \
	F(struct macnv_vk_bo_alloc_resp, slab_offset, 16)                                          \
	F(struct macnv_vk_bo_alloc_resp, slab_total_size, 24)                                      \
	F(struct macnv_vk_bo_import_req, vm_id, 0)                                                 \
	F(struct macnv_vk_bo_import_req, flags, 4)                                                 \
	F(struct macnv_vk_bind_op, op, 0)                                                          \
	F(struct macnv_vk_bind_op, bo_id, 4)                                                       \
	F(struct macnv_vk_bind_op, va, 8)                                                          \
	F(struct macnv_vk_bind_op, range, 16)                                                      \
	F(struct macnv_vk_bind_op, bo_offset, 24)                                                  \
	F(struct macnv_vk_bind_op, pte_kind, 32)                                                   \
	F(struct macnv_vk_sync_op, sync_id, 0)                                                     \
	F(struct macnv_vk_sync_op, value, 8)                                                       \
	F(struct macnv_vk_push, va, 0)                                                             \
	F(struct macnv_vk_push, size_bytes, 8)                                                     \
	F(struct macnv_vk_push, flags, 12)                                                         \
	F(struct macnv_vk_sync_create_req, vm_id, 0)                                               \
	F(struct macnv_vk_sync_create_req, initial_value, 8)                                       \
	F(struct macnv_vk_sync_create_resp, sync_id, 0)                                            \
	F(struct macnv_vk_sync_create_resp, sem_slot, 4)                                           \
	F(struct macnv_vk_sync_create_resp, sem_offset, 8)                                         \
	F(struct macnv_vk_sync_wait_req, count, 0)                                                 \
	F(struct macnv_vk_sync_wait_req, flags, 4)                                                 \
	F(struct macnv_vk_sync_wait_req, timeout_ns, 8)                                            \
	F(struct macnv_vk_sync_signal_req, sync_id, 0)                                             \
	F(struct macnv_vk_sync_signal_req, value, 8)

#define CHECK_TYPE(type, sz, al)                                                                   \
	_Static_assert(sizeof(type) == (sz), #type " size mismatch");                              \
	_Static_assert(alignof(type) == (al), #type " align mismatch");

#define CHECK_FIELD(type, field, off)                                                              \
	_Static_assert(offsetof(type, field) == (off), #type "." #field " offset mismatch");

ABI_WIRE_TYPES(CHECK_TYPE)
ABI_WIRE_FIELDS(CHECK_FIELD)

int main(void)
{
	printf("magic=%#x version=%u max_wire_slabs=%u\n", MACNV_WIRE_MAGIC, MACNV_WIRE_VERSION,
	       MACNV_MAX_WIRE_SLABS);
#define PRINT_TYPE(type, sz, al)                                                                   \
	printf("type %s size=%zu align=%zu\n", #type, sizeof(type), alignof(type));
#define PRINT_FIELD(type, field, off)                                                              \
	printf("field %s.%s offset=%zu\n", #type, #field, offsetof(type, field));
	ABI_WIRE_TYPES(PRINT_TYPE)
	ABI_WIRE_FIELDS(PRINT_FIELD)
	return 0;
}
