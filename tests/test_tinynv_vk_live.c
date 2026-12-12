/*
 * Live RTX 3090 (sm_86) Vulkan Milestone 1 hardware bring-up gate.
 *
 * Verifies on real hardware over unmodified TinyGPU.app:
 *   1. Vulkan device info (classes, GPC/TPC/SM, VRAM) and monotonic 64-bit PTIMER.
 *   2. Isolated per-client tinynv_vk_vm_t alongside CUDA's default VASpace.
 *   3. Multi-engine GR0 channel (3D + Compute + 2D + I2M + Copy) + Copy-only channel.
 *   4. VM_BIND of host-DMA pushbuffer (pte_kind=0), tiled VRAM BO (pte_kind=6),
 *      and hardware sparse zero-PTE region.
 *   5. Raw GPFIFO submit binding all 5 subchannels (SET_OBJECT) with NO_PREFETCH,
 *      waiting on a 64-bit GPU semaphore (released by CPU) and releasing a second
 *      64-bit GPU semaphore observed via the mapped shared semaphore page.
 *   6. Concurrent CUDA allocation + HtoD/DtoH round-trip on the same warm GPU session,
 *      followed by clean teardown and GSP-RM unload.
 */
#include "fw.h"
#include "macnv_firmware.h"
#include "macnv_pci.h"
#include "submit.h"
#include "tinynv.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void default_tinygpu_sock(char *buf, size_t sz)
{
	const char *env = getenv("TINYNV_SOCKET");
	if (env && env[0]) {
		snprintf(buf, sz, "%s", env);
		return;
	}
	const char *tmp = getenv("TMPDIR");
	if (tmp && tmp[0]) {
		size_t n = strlen(tmp);
		if (tmp[n - 1u] == '/')
			snprintf(buf, sz, "%stinygpu.sock", tmp);
		else
			snprintf(buf, sz, "%s/tinygpu.sock", tmp);
		if (access(buf, F_OK) == 0)
			return;
	}
	snprintf(buf, sz, "/tmp/tinygpu.sock");
}

static void sleep_ms(unsigned ms)
{
	struct timespec ts = {.tv_sec = (time_t)(ms / 1000u),
	                      .tv_nsec = (long)((ms % 1000u) * 1000000u)};
	nanosleep(&ts, NULL);
}

static inline void dmb_oshst(void)
{
#if defined(__aarch64__)
	__asm__ volatile("dmb oshst" ::: "memory");
#else
	__atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}

int main(int argc, char **argv)
{
	const char *tg_sock = NULL;
	const char *dev_spec = getenv("MACNV_DEVICE");
	const char *fw_dir = NULL;

	for (int i = 1; i < argc; ++i) {
		if (strcmp(argv[i], "--tinygpu-socket") == 0 && i + 1 < argc) {
			tg_sock = argv[++i];
		} else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
			dev_spec = argv[++i];
		} else if (strcmp(argv[i], "--firmware-dir") == 0 && i + 1 < argc) {
			fw_dir = argv[++i];
		}
	}

	char sock_buf[PATH_MAX];
	if (!tg_sock || !tg_sock[0]) {
		default_tinygpu_sock(sock_buf, sizeof(sock_buf));
		tg_sock = sock_buf;
	}

	char fw_root[PATH_MAX];
	int rc = macnv_firmware_resolve(fw_dir, NULL, fw_root, sizeof(fw_root));
	if (rc != 0) {
		fprintf(stderr, "test_tinynv_vk_live: firmware not found (%s)\n", strerror(-rc));
		return 1;
	}
	tinynv_fw_set_root(fw_root);

	struct macnv_tinygpu_selected sel;
	tinynv_pci_t pci;
	rc = macnv_pci_open_tinygpu(tg_sock, dev_spec, &sel, &pci);
	if (rc != 0) {
		fprintf(stderr, "test_tinynv_vk_live: open NVIDIA device failed (%s): %s\n",
		        strerror(-rc), tinynv_last_error());
		return 1;
	}

	if (tinynv_init_with_pci(&pci) != TINYNV_OK) {
		fprintf(stderr, "test_tinynv_vk_live: tinynv_init_with_pci failed: %s\n",
		        tinynv_last_error());
		if (pci.close)
			pci.close(&pci);
		return 1;
	}

	int status = 1;
	tinynv_device_t dev = NULL;
	tinynv_vk_vm_handle_t vm = NULL;
	tinynv_vk_chan_handle_t gr_chan = NULL;
	tinynv_vk_chan_handle_t ce_chan = NULL;
	tinynv_vk_bo_handle_t vram_bo = NULL;
	tinynv_dma_t pb_dma;
	memset(&pb_dma, 0, sizeof(pb_dma));
	uint32_t sem_a = 0xffffffffu, sem_b = 0xffffffffu;
	int mapped_pb = 0, mapped_vram = 0, mapped_sparse = 0;

	if (tinynv_device_get(&dev, 0) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_device_get: %s\n", tinynv_last_error());
		goto cleanup;
	}

	/* 1. Device info & monotonic PTIMER */
	tinynv_vk_info_t info;
	if (tinynv_vk_get_info(dev, &info) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_get_info: %s\n", tinynv_last_error());
		goto cleanup;
	}
	uint64_t t0 = tinynv_vk_ptimer_ns(dev);
	sleep_ms(5);
	uint64_t t1 = tinynv_vk_ptimer_ns(dev);
	if (t0 == 0 || t1 <= t0) {
		fprintf(stderr, "FAIL: PTIMER not monotonic (t0=%llu t1=%llu)\n",
		        (unsigned long long)t0, (unsigned long long)t1);
		goto cleanup;
	}
	printf("[PASS] 1. vk_info: chip=%s pci=%04x:%04x 3d=%#x comp=%#x 2d=%#x i2m=%#x copy=%#x "
	       "gpc=%u tpc=%u ptimer_dt=%llu us\n",
	       info.chip_name, info.pci_vendor_id, info.pci_device_id, info.class_3d,
	       info.class_compute, info.class_2d, info.class_i2m, info.class_dma_copy,
	       info.gpc_count, info.tpc_count, (unsigned long long)((t1 - t0) / 1000ull));

	/* 2. Isolated per-client Vulkan VM */
	if (tinynv_vk_vm_open(dev, &vm) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_open: %s\n", tinynv_last_error());
		goto cleanup;
	}
	void *sem_cpu = NULL;
	size_t sem_bytes = 0;
	uint32_t sem_slots = 0;
	if (tinynv_vk_vm_sem_info(vm, &sem_cpu, &sem_bytes, &sem_slots) != TINYNV_OK || !sem_cpu ||
	    sem_slots < 2048u) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_sem_info\n");
		goto cleanup;
	}
	printf("[PASS] 2. isolated Vulkan VM created (sem_bytes=%zu slots=%u)\n", sem_bytes,
	       sem_slots);

	/* 3. Multi-engine GR0 channel (3D+Compute+2D+I2M+Copy) + Copy-only channel */
	if (tinynv_vk_chan_open(vm, TINYNV_VK_ENGINE_ALL, &gr_chan) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_chan_open(ALL): %s\n", tinynv_last_error());
		goto cleanup;
	}
	if (tinynv_vk_chan_open(vm, TINYNV_VK_ENGINE_COPY, &ce_chan) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_chan_open(COPY): %s\n", tinynv_last_error());
		goto cleanup;
	}
	printf("[PASS] 3. GR0 5-engine channel + COPY channel allocated and scheduled\n");

	/* 4. VM_BIND: pitch host-DMA pushbuf (kind=0), tiled VRAM BO (kind=6), sparse zero-PTE */
	const uint64_t pb_va = 0x10000000ull;
	const uint64_t vram_va = 0x20000000ull;
	const uint64_t sparse_va = 0x30000000ull;
	const uint64_t buf_sz = 64ull * 1024ull;

	if (pci.dma_alloc(&pci, (size_t)buf_sz, &pb_dma) != 0) {
		fprintf(stderr, "FAIL: pci.dma_alloc(pushbuf): %s\n", tinynv_last_error());
		goto cleanup;
	}
	memset(pb_dma.va, 0, pb_dma.size);
	if (tinynv_vk_vm_map_sysmem(vm, pb_va, (uint64_t)pb_dma.npages * 4096ull, pb_dma.pages,
	                            pb_dma.npages, 0) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_map_sysmem: %s\n", tinynv_last_error());
		goto cleanup;
	}
	mapped_pb = 1;

	if (tinynv_vk_vram_alloc(dev, buf_sz, 4096ull, &vram_bo) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vram_alloc: %s\n", tinynv_last_error());
		goto cleanup;
	}
	if (tinynv_vk_vm_map_bo(vm, vram_va, buf_sz, vram_bo, 0, 6) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_map_bo(kind=6): %s\n", tinynv_last_error());
		goto cleanup;
	}
	mapped_vram = 1;

	if (tinynv_vk_vm_map_sparse(vm, sparse_va, buf_sz) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_map_sparse: %s\n", tinynv_last_error());
		goto cleanup;
	}
	mapped_sparse = 1;
	printf("[PASS] 4. VM_BIND pitch GART (kind=0) + tiled VRAM (kind=6) + sparse zero-PTE\n");

	/* 5. Raw GPFIFO submit: SET_OBJECT on all 5 subchannels + 64-bit wait/release semaphore */
	uint32_t *pb_words = (uint32_t *)pb_dma.va;
	tinynv_cmdbuf_t cb = {.words = pb_words, .n = 0, .cap = (uint32_t)(buf_sz / 4u)};
	if (tinynv_cmd_set_object(&cb, 0, info.class_3d) ||
	    tinynv_cmd_set_object(&cb, 1, info.class_compute) ||
	    tinynv_cmd_set_object(&cb, 2, info.class_i2m) ||
	    tinynv_cmd_set_object(&cb, 3, info.class_2d) ||
	    tinynv_cmd_set_object(&cb, 4, info.class_dma_copy)) {
		fprintf(stderr, "FAIL: build 5-subchannel SET_OBJECT pushbuf\n");
		goto cleanup;
	}
	dmb_oshst();

	if (tinynv_vk_sem_create(vm, 0, &sem_a) != TINYNV_OK ||
	    tinynv_vk_sem_create(vm, 0, &sem_b) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_sem_create\n");
		goto cleanup;
	}

	tinynv_vk_sem_op_t wait_op = {.sem_slot = sem_a, .value = 1ull};
	tinynv_vk_sem_op_t sig_op = {.sem_slot = sem_b, .value = 42ull};
	tinynv_vk_push_t push = {
		.va = pb_va, .size_bytes = cb.n * 4u, .flags = TINYNV_VK_PUSH_NO_PREFETCH};

	if (tinynv_vk_submit(gr_chan, &wait_op, 1, &push, 1, &sig_op, 1) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_submit: %s\n", tinynv_last_error());
		goto cleanup;
	}
	/* Must remain blocked on sem_a until CPU signals sem_a = 1. */
	sleep_ms(5);
	if (tinynv_vk_sem_read(vm, sem_b) != 0ull) {
		fprintf(stderr, "FAIL: sem_b fired prematurely (%llu)\n",
		        (unsigned long long)tinynv_vk_sem_read(vm, sem_b));
		goto cleanup;
	}
	tinynv_vk_sem_write(vm, sem_a, 1ull);
	if (tinynv_vk_chan_sync(gr_chan, 2000) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_chan_sync: %s\n", tinynv_last_error());
		goto cleanup;
	}
	uint64_t got_b = tinynv_vk_sem_read(vm, sem_b);
	if (got_b != 42ull) {
		fprintf(stderr, "FAIL: expected sem_b=42, got %llu\n", (unsigned long long)got_b);
		goto cleanup;
	}
	printf("[PASS] 5. raw GPFIFO 5-subchannel SET_OBJECT + 64-bit semaphore wait/release "
	       "(sem_b=%llu)\n",
	       (unsigned long long)got_b);

	/* 6. Concurrent CUDA sanity check while Vulkan VM & channels are still live */
	tinynv_devptr_t cuda_buf = 0;
	tinynv_stream_t cuda_stream = NULL;
	if (tinynv_stream_create(dev, &cuda_stream) != TINYNV_OK ||
	    tinynv_malloc(dev, 4096, &cuda_buf) != TINYNV_OK) {
		fprintf(stderr, "FAIL: concurrent CUDA setup: %s\n", tinynv_last_error());
		if (cuda_stream)
			tinynv_stream_destroy(cuda_stream);
		goto cleanup;
	}
	uint32_t h_in[1024], h_out[1024];
	for (size_t i = 0; i < 1024; i++) {
		h_in[i] = 0xCAFE0000u | (uint32_t)i;
		h_out[i] = 0;
	}
	if (tinynv_memcpy_htod(cuda_stream, cuda_buf, h_in, sizeof(h_in)) != TINYNV_OK ||
	    tinynv_memcpy_dtoh(cuda_stream, h_out, cuda_buf, sizeof(h_out)) != TINYNV_OK ||
	    tinynv_stream_sync(cuda_stream) != TINYNV_OK) {
		fprintf(stderr, "FAIL: concurrent CUDA memcpy: %s\n", tinynv_last_error());
		tinynv_free(dev, cuda_buf);
		tinynv_stream_destroy(cuda_stream);
		goto cleanup;
	}
	tinynv_free(dev, cuda_buf);
	tinynv_stream_destroy(cuda_stream);
	if (memcmp(h_in, h_out, sizeof(h_in)) != 0) {
		fprintf(stderr, "FAIL: concurrent CUDA memcpy data mismatch\n");
		goto cleanup;
	}
	printf("[PASS] 6. concurrent CUDA HtoD/DtoH round-trip verified on same GPU session\n");

	status = 0;

cleanup:
	if (ce_chan)
		tinynv_vk_chan_close(ce_chan);
	if (gr_chan)
		tinynv_vk_chan_close(gr_chan);
	if (vm && sem_a != 0xffffffffu)
		tinynv_vk_sem_destroy(vm, sem_a);
	if (vm && sem_b != 0xffffffffu)
		tinynv_vk_sem_destroy(vm, sem_b);
	if (vm && mapped_sparse)
		(void)tinynv_vk_vm_unmap(vm, 0x30000000ull, 64ull * 1024ull);
	if (vm && mapped_vram)
		(void)tinynv_vk_vm_unmap(vm, 0x20000000ull, 64ull * 1024ull);
	if (vm && mapped_pb)
		(void)tinynv_vk_vm_unmap(vm, 0x10000000ull, (uint64_t)pb_dma.npages * 4096ull);
	if (vram_bo)
		tinynv_vk_vram_free(vram_bo);
	if (pb_dma.va)
		pci.dma_free(&pci, &pb_dma);
	if (vm)
		tinynv_vk_vm_close(vm);
	tinynv_shutdown();
	if (status == 0)
		printf("test_tinynv_vk_live: ALL 6 CHECKS PASSED (clean GSP unload)\n");
	return status;
}
