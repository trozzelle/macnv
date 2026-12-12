/*
 * Live RTX 3090 (sm_86) Vulkan Milestone 1 hardware bring-up gate.
 *
 * Verifies on real hardware over unmodified TinyGPU.app:
 *   1. Vulkan device info (classes, GPC/enabled TPC/SM, VRAM) and monotonic 64-bit PTIMER.
 *   2. Isolated per-client tinynv_vk_vm_t alongside CUDA's default VASpace.
 *   3. Multi-engine GR0 channel (3D + Compute + 2D + I2M + Copy) + Copy-only channel.
 *   4. VM_BIND of host-DMA pushbuffer and readback buffers (pte_kind=0), generic VRAM BO
 *      (pte_kind=6) and a hardware sparse region; handle lifetimes are enforced.
 *   5. Raw GPFIFO submit binding all 5 subchannels (SET_OBJECT) with NO_PREFETCH,
 *      waiting on a 64-bit GPU semaphore (released by CPU) and releasing a second
 *      64-bit GPU semaphore observed via the mapped shared semaphore page.
 *   6. A new VRAM BO reads as zero: the COPY channel copies it into host memory.
 *   7. Real engine work in the VM: the GR channel's compute class uploads a pattern into the VRAM
 *      BO (inline DMA, which needs the channel's GR context and the VM's global context buffers),
 *      and the COPY channel - gated on a semaphore the GR channel releases - copies it back.
 *   8. Freed VRAM that held the pattern comes back zeroed when the same pages are reallocated.
 *   9. Sparse written above the leaves (dual-PDE and PDE entries) reads as zero through the
 *      copy engine.
 *  10. Concurrent CUDA allocation + HtoD/DtoH round-trip on the same warm GPU session,
 *      followed by clean teardown and GSP-RM unload.
 */
#include "fw.h"
#include "macnv_firmware.h"
#include "macnv_pci.h"
#include "submit.h"
#include "tinynv.h"
#include "vk.h"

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

static inline void dmb_oshld(void)
{
#if defined(__aarch64__)
	__asm__ volatile("dmb oshld" ::: "memory");
#else
	__atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
}

static uint64_t sem_value(tinynv_vk_vm_handle_t vm, uint32_t slot)
{
	uint64_t v = 0;
	if (tinynv_vk_sem_read(vm, slot, &v) != TINYNV_OK)
		return UINT64_MAX;
	return v;
}

/* The copy engine releases its own semaphore once its writes are flushed; poll it from the CPU. */
static int wait_sem(tinynv_vk_vm_handle_t vm, uint32_t slot, uint64_t want, unsigned timeout_ms)
{
	for (unsigned waited = 0; waited <= timeout_ms; waited++) {
		uint64_t v = sem_value(vm, slot);
		if (v != UINT64_MAX && v >= want)
			return 0;
		sleep_ms(1);
	}
	return -1;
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
	tinynv_dma_t pb_dma, rb_dma;
	memset(&pb_dma, 0, sizeof(pb_dma));
	memset(&rb_dma, 0, sizeof(rb_dma));
	uint32_t sem_a = 0xffffffffu, sem_b = 0xffffffffu, sem_c = 0xffffffffu, sem_d = 0xffffffffu;
	int mapped_pb = 0, mapped_rb = 0, mapped_vram = 0, mapped_sparse = 0, mapped_hi_sparse = 0;

	const uint64_t pb_va = 0x10000000ull;
	const uint64_t vram_va = 0x20000000ull;
	const uint64_t sparse_va = 0x30000000ull;
	const uint64_t rb_va = 0x40000000ull;
	const uint64_t sparse2m_va = 0x60000000ull; /* 4 MiB: two whole dual-PDE entries */
	const uint64_t sparse1g_va = 0x80000000ull; /* 1 GiB: two whole 512 MiB PDE entries */
	const uint64_t buf_sz = 64ull * 1024ull;
	const uint32_t pattern_bytes = 4096u;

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
	/* every supported die has more than one TPC per GPC, so a TPC count at or below the GPC
	 * count is a GPC count reported under the wrong name */
	if (info.struct_size != sizeof(info) || info.tpc_count <= info.gpc_count || !info.sem_va ||
	    !info.sem_slots) {
		fprintf(stderr,
		        "FAIL: vk_info struct_size=%u gpc=%u tpc=%u sem_va=%#llx sem_slots=%u\n",
		        info.struct_size, info.gpc_count, info.tpc_count,
		        (unsigned long long)info.sem_va, info.sem_slots);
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
	       "gpc=%u tpc=%u (enabled) struct_size=%u ptimer_dt=%llu us\n",
	       info.chip_name, info.pci_vendor_id, info.pci_device_id, info.class_3d,
	       info.class_compute, info.class_2d, info.class_i2m, info.class_dma_copy,
	       info.gpc_count, info.tpc_count, info.struct_size,
	       (unsigned long long)((t1 - t0) / 1000ull));

	/* 2. Isolated per-client Vulkan VM */
	if (tinynv_vk_vm_open(dev, &vm) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_open: %s\n", tinynv_last_error());
		goto cleanup;
	}
	void *sem_cpu = NULL;
	size_t sem_bytes = 0;
	uint32_t sem_slots = 0;
	if (tinynv_vk_vm_sem_info(vm, &sem_cpu, &sem_bytes, &sem_slots) != TINYNV_OK || !sem_cpu ||
	    sem_slots != info.sem_slots || sem_bytes < (size_t)sem_slots * 8u) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_sem_info\n");
		goto cleanup;
	}
	printf("[PASS] 2. isolated Vulkan VM created (sem_bytes=%zu client slots=%u)\n", sem_bytes,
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
	if (tinynv_vk_vm_close(vm) != TINYNV_ERR_INVALID) {
		fprintf(stderr,
		        "FAIL: tinynv_vk_vm_close did not refuse a VM with open channels\n");
		vm = NULL;
		goto cleanup;
	}
	printf("[PASS] 3. GR0 5-engine channel + COPY channel allocated and scheduled "
	       "(VM close refused while they are open)\n");

	/* 4. VM_BIND: pitch host-DMA pushbuf + readback (kind=0), generic VRAM BO (kind=6), sparse */
	if (pci.dma_alloc(&pci, (size_t)buf_sz, &pb_dma) != 0 ||
	    pci.dma_alloc(&pci, (size_t)buf_sz, &rb_dma) != 0) {
		fprintf(stderr, "FAIL: pci.dma_alloc: %s\n", tinynv_last_error());
		goto cleanup;
	}
	memset(pb_dma.va, 0, pb_dma.size);
	memset(rb_dma.va, 0xa5, rb_dma.size);
	dmb_oshst();
	if (tinynv_vk_vm_map_sysmem(vm, pb_va, (uint64_t)pb_dma.npages * 4096ull, pb_dma.pages,
	                            pb_dma.npages, 0) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_map_sysmem(pushbuf): %s\n",
		        tinynv_last_error());
		goto cleanup;
	}
	mapped_pb = 1;
	if (tinynv_vk_vm_map_sysmem(vm, rb_va, (uint64_t)rb_dma.npages * 4096ull, rb_dma.pages,
	                            rb_dma.npages, 0) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_map_sysmem(readback): %s\n",
		        tinynv_last_error());
		goto cleanup;
	}
	mapped_rb = 1;

	if (tinynv_vk_vram_alloc(dev, buf_sz, 4096ull, &vram_bo) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vram_alloc: %s\n", tinynv_last_error());
		goto cleanup;
	}
	if (tinynv_vk_vm_map_bo(vm, vram_va, buf_sz, vram_bo, 0, 6) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_map_bo(kind=6): %s\n", tinynv_last_error());
		goto cleanup;
	}
	mapped_vram = 1;
	if (tinynv_vk_vram_free(vram_bo) != TINYNV_ERR_INVALID) {
		fprintf(stderr, "FAIL: tinynv_vk_vram_free did not refuse a mapped BO\n");
		vram_bo = NULL;
		goto cleanup;
	}
	if (tinynv_vk_vm_map_bo(vm, vram_va, buf_sz, vram_bo, 0, 0x16) != TINYNV_ERR_INVALID) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_map_bo accepted page kind 0x16\n");
		goto cleanup;
	}

	if (tinynv_vk_vm_map_sparse(vm, sparse_va, buf_sz) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_vm_map_sparse: %s\n", tinynv_last_error());
		goto cleanup;
	}
	mapped_sparse = 1;
	printf("[PASS] 4. VM_BIND pitch GART (kind=0) + generic VRAM (kind=6) + sparse; "
	       "mapped BO free and kind 0x16 refused\n");

	/* 5. Raw GPFIFO submit: SET_OBJECT on all 5 subchannels + 64-bit wait/release semaphore */
	uint32_t *pb_words = (uint32_t *)pb_dma.va;
	tinynv_cmdbuf_t cb = {.words = pb_words, .n = 0, .cap = 2048u};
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
	    tinynv_vk_sem_create(vm, 0, &sem_b) != TINYNV_OK ||
	    tinynv_vk_sem_create(vm, 0, &sem_c) != TINYNV_OK ||
	    tinynv_vk_sem_create(vm, 0, &sem_d) != TINYNV_OK) {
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
	if (sem_value(vm, sem_b) != 0ull) {
		fprintf(stderr, "FAIL: sem_b fired prematurely (%llu)\n",
		        (unsigned long long)sem_value(vm, sem_b));
		goto cleanup;
	}
	if (tinynv_vk_sem_write(vm, sem_a, 1ull) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_sem_write: %s\n", tinynv_last_error());
		goto cleanup;
	}
	if (tinynv_vk_chan_sync(gr_chan, 2000) != TINYNV_OK) {
		fprintf(stderr, "FAIL: tinynv_vk_chan_sync: %s\n", tinynv_last_error());
		goto cleanup;
	}
	uint64_t got_b = sem_value(vm, sem_b);
	if (got_b != 42ull) {
		fprintf(stderr, "FAIL: expected sem_b=42, got %llu\n", (unsigned long long)got_b);
		goto cleanup;
	}
	printf("[PASS] 5. raw GPFIFO 5-subchannel SET_OBJECT + 64-bit semaphore wait/release "
	       "(sem_b=%llu)\n",
	       (unsigned long long)got_b);

	/* 6. COPY channel: the fresh VRAM BO, copied into a readback buffer full of 0xa5, is zero. */
	const uint64_t sem_d_va = info.sem_va + (uint64_t)sem_d * 8ull;
	const uint32_t ce_pb_off = 8192u;
	tinynv_cmdbuf_t ccb = {.words = pb_words + ce_pb_off / 4u, .n = 0, .cap = 1024u};
	if (tinynv_cmd_set_object(&ccb, 4, info.class_dma_copy) ||
	    tinynv_cmd_copy(&ccb, rb_va, vram_va, buf_sz) ||
	    tinynv_cmd_copy_release(&ccb, sem_d_va, 1u)) {
		fprintf(stderr, "FAIL: build COPY pushbuf\n");
		goto cleanup;
	}
	dmb_oshst();
	tinynv_vk_push_t ce_push = {.va = pb_va + ce_pb_off, .size_bytes = ccb.n * 4u, .flags = 0};
	if (tinynv_vk_submit(ce_chan, NULL, 0, &ce_push, 1, NULL, 0) != TINYNV_OK ||
	    tinynv_vk_chan_sync(ce_chan, 2000) != TINYNV_OK || wait_sem(vm, sem_d, 1, 2000)) {
		fprintf(stderr, "FAIL: COPY channel readback of the new BO: %s (sem_d=%llu)\n",
		        tinynv_last_error(), (unsigned long long)sem_value(vm, sem_d));
		goto cleanup;
	}
	dmb_oshld();
	const uint8_t *rb = (const uint8_t *)rb_dma.va;
	for (uint64_t i = 0; i < buf_sz; i++) {
		if (rb[i] != 0) {
			fprintf(stderr, "FAIL: new VRAM BO byte %llu reads %#x, not 0\n",
			        (unsigned long long)i, rb[i]);
			goto cleanup;
		}
	}
	printf("[PASS] 6. new VRAM BO reads as zero (COPY channel DMA into host memory, %llu "
	       "bytes)\n",
	       (unsigned long long)buf_sz);

	/* 7. GR inline upload into the BO, then COPY - gated on the GR channel's semaphore - back out. */
	uint8_t pattern[4096];
	for (uint32_t i = 0; i < pattern_bytes; i++)
		pattern[i] = (uint8_t)((i * 131u + 7u) ^ (i >> 8));
	const uint32_t gr_pb_off = 16384u, ce2_pb_off = 32768u;
	tinynv_cmdbuf_t gcb = {.words = pb_words + gr_pb_off / 4u, .n = 0, .cap = 2048u};
	if (tinynv_cmd_inline_upload(&gcb, vram_va, pattern, pattern_bytes)) {
		fprintf(stderr, "FAIL: build GR inline upload pushbuf: %s\n", tinynv_last_error());
		goto cleanup;
	}
	tinynv_cmdbuf_t c2 = {.words = pb_words + ce2_pb_off / 4u, .n = 0, .cap = 1024u};
	if (tinynv_cmd_copy(&c2, rb_va, vram_va, pattern_bytes) ||
	    tinynv_cmd_copy_release(&c2, sem_d_va, 2u)) {
		fprintf(stderr, "FAIL: build COPY readback pushbuf\n");
		goto cleanup;
	}
	dmb_oshst();
	tinynv_vk_sem_op_t wait_c = {.sem_slot = sem_c, .value = 1ull};
	tinynv_vk_sem_op_t sig_c = {.sem_slot = sem_c, .value = 1ull};
	tinynv_vk_push_t c2_push = {.va = pb_va + ce2_pb_off, .size_bytes = c2.n * 4u, .flags = 0};
	tinynv_vk_push_t g_push = {.va = pb_va + gr_pb_off, .size_bytes = gcb.n * 4u, .flags = 0};
	/* the copy is queued first and must hold until the GR channel releases sem_c */
	if (tinynv_vk_submit(ce_chan, &wait_c, 1, &c2_push, 1, NULL, 0) != TINYNV_OK) {
		fprintf(stderr, "FAIL: submit gated COPY: %s\n", tinynv_last_error());
		goto cleanup;
	}
	sleep_ms(5);
	if (sem_value(vm, sem_d) != 1ull) {
		fprintf(stderr, "FAIL: gated COPY ran before its semaphore (sem_d=%llu)\n",
		        (unsigned long long)sem_value(vm, sem_d));
		goto cleanup;
	}
	if (tinynv_vk_submit(gr_chan, NULL, 0, &g_push, 1, &sig_c, 1) != TINYNV_OK) {
		fprintf(stderr, "FAIL: submit GR inline upload: %s\n", tinynv_last_error());
		goto cleanup;
	}
	if (tinynv_vk_chan_sync(gr_chan, 2000) != TINYNV_OK) {
		fprintf(stderr, "FAIL: GR channel sync after inline upload: %s\n",
		        tinynv_last_error());
		goto cleanup;
	}
	if (tinynv_vk_chan_sync(ce_chan, 2000) != TINYNV_OK || wait_sem(vm, sem_d, 2, 2000)) {
		fprintf(stderr, "FAIL: COPY channel readback after GR upload: %s (sem_d=%llu)\n",
		        tinynv_last_error(), (unsigned long long)sem_value(vm, sem_d));
		goto cleanup;
	}
	dmb_oshld();
	if (memcmp(rb, pattern, pattern_bytes) != 0) {
		for (uint32_t i = 0; i < pattern_bytes; i++)
			if (rb[i] != pattern[i]) {
				fprintf(stderr, "FAIL: readback byte %u is %#x, uploaded %#x\n", i,
				        rb[i], pattern[i]);
				break;
			}
		goto cleanup;
	}
	for (uint64_t i = pattern_bytes; i < buf_sz; i++) {
		if (rb[i] != 0) {
			fprintf(stderr, "FAIL: readback byte %llu past the upload is %#x, not 0\n",
			        (unsigned long long)i, rb[i]);
			goto cleanup;
		}
	}
	printf("[PASS] 7. GR compute inline DMA wrote %u bytes into the VRAM BO; COPY channel "
	       "(gated on GR semaphore) read back an exact match\n",
	       pattern_bytes);

	/* 8. Freed VRAM comes back zeroed: free the BO holding the pattern, allocate again - the
	 * allocator hands back the same pages - and read it through the COPY channel. */
	uint8_t *rbw = (uint8_t *)rb_dma.va;
	const uint64_t old_paddr = vram_bo->ranges[0].paddr;
	if (tinynv_vk_vm_unmap(vm, vram_va, buf_sz) != TINYNV_OK) {
		fprintf(stderr, "FAIL: unmap VRAM BO: %s\n", tinynv_last_error());
		goto cleanup;
	}
	mapped_vram = 0;
	if (tinynv_vk_vram_free(vram_bo) != TINYNV_OK) {
		fprintf(stderr, "FAIL: free unmapped VRAM BO: %s\n", tinynv_last_error());
		goto cleanup;
	}
	vram_bo = NULL;
	if (tinynv_vk_vram_alloc(dev, buf_sz, 4096ull, &vram_bo) != TINYNV_OK ||
	    tinynv_vk_vm_map_bo(vm, vram_va, buf_sz, vram_bo, 0, 6) != TINYNV_OK) {
		fprintf(stderr, "FAIL: reallocate VRAM BO: %s\n", tinynv_last_error());
		goto cleanup;
	}
	mapped_vram = 1;
	if (vram_bo->ranges[0].paddr != old_paddr) {
		fprintf(stderr,
		        "FAIL: reallocation got %#llx, not the freed %#llx: nothing proven\n",
		        (unsigned long long)vram_bo->ranges[0].paddr,
		        (unsigned long long)old_paddr);
		goto cleanup;
	}
	memset(rbw, 0xa5, (size_t)buf_sz);
	const uint32_t ce3_pb_off = 40960u;
	tinynv_cmdbuf_t c3 = {.words = pb_words + ce3_pb_off / 4u, .n = 0, .cap = 1024u};
	if (tinynv_cmd_copy(&c3, rb_va, vram_va, buf_sz) ||
	    tinynv_cmd_copy_release(&c3, sem_d_va, 3u)) {
		fprintf(stderr, "FAIL: build COPY reuse pushbuf\n");
		goto cleanup;
	}
	dmb_oshst();
	tinynv_vk_push_t c3_push = {.va = pb_va + ce3_pb_off, .size_bytes = c3.n * 4u, .flags = 0};
	if (tinynv_vk_submit(ce_chan, NULL, 0, &c3_push, 1, NULL, 0) != TINYNV_OK ||
	    tinynv_vk_chan_sync(ce_chan, 2000) != TINYNV_OK || wait_sem(vm, sem_d, 3, 2000)) {
		fprintf(stderr, "FAIL: COPY readback of the reallocated BO: %s\n",
		        tinynv_last_error());
		goto cleanup;
	}
	dmb_oshld();
	for (uint64_t i = 0; i < buf_sz; i++) {
		if (rb[i] != 0) {
			fprintf(stderr, "FAIL: reallocated VRAM byte %llu still reads %#x\n",
			        (unsigned long long)i, rb[i]);
			goto cleanup;
		}
	}
	printf("[PASS] 8. freed VRAM holding the pattern is zero when the same pages (%#llx) come "
	       "back\n",
	       (unsigned long long)old_paddr);

	/* 9. Sparse above the leaves reads as zero: dual-PDE entries and 512 MiB PDE entries. */
	if (tinynv_vk_vm_map_sparse(vm, sparse2m_va, 4ull << 20) != TINYNV_OK ||
	    tinynv_vk_vm_map_sparse(vm, sparse1g_va, 1ull << 30) != TINYNV_OK) {
		fprintf(stderr, "FAIL: high-level sparse map: %s\n", tinynv_last_error());
		goto cleanup;
	}
	mapped_hi_sparse = 1;
	tinynv_mm_t *vmm = &vm->gpu->mm;
	int lv2m = -1, lv1g = -1;
	if (tinynv_pt_lookup(vmm, vm->root_page_table, sparse2m_va + (2ull << 20), &lv2m, NULL) !=
	            TINYNV_PT_SPARSE ||
	    lv2m != vmm->levels - 2 ||
	    tinynv_pt_lookup(vmm, vm->root_page_table, sparse1g_va + (700ull << 20), &lv1g, NULL) !=
	            TINYNV_PT_SPARSE ||
	    lv1g != vmm->levels - 3) {
		fprintf(stderr, "FAIL: sparse not encoded above the leaves (levels %d and %d)\n",
		        lv2m, lv1g);
		goto cleanup;
	}
	memset(rbw, 0xa5, (size_t)buf_sz);
	const uint32_t ce4_pb_off = 49152u;
	tinynv_cmdbuf_t c4 = {.words = pb_words + ce4_pb_off / 4u, .n = 0, .cap = 1024u};
	if (tinynv_cmd_copy(&c4, rb_va, sparse2m_va + (2ull << 20) + 0x10000ull, buf_sz / 2) ||
	    tinynv_cmd_copy(&c4, rb_va + buf_sz / 2, sparse1g_va + (700ull << 20), buf_sz / 2) ||
	    tinynv_cmd_copy_release(&c4, sem_d_va, 4u)) {
		fprintf(stderr, "FAIL: build COPY sparse pushbuf\n");
		goto cleanup;
	}
	dmb_oshst();
	tinynv_vk_push_t c4_push = {.va = pb_va + ce4_pb_off, .size_bytes = c4.n * 4u, .flags = 0};
	if (tinynv_vk_submit(ce_chan, NULL, 0, &c4_push, 1, NULL, 0) != TINYNV_OK ||
	    tinynv_vk_chan_sync(ce_chan, 2000) != TINYNV_OK || wait_sem(vm, sem_d, 4, 2000)) {
		fprintf(stderr, "FAIL: COPY read of high-level sparse: %s (sem_d=%llu)\n",
		        tinynv_last_error(), (unsigned long long)sem_value(vm, sem_d));
		goto cleanup;
	}
	dmb_oshld();
	for (uint64_t i = 0; i < buf_sz; i++) {
		if (rb[i] != 0) {
			fprintf(stderr, "FAIL: high-level sparse byte %llu reads %#x, not 0\n",
			        (unsigned long long)i, rb[i]);
			goto cleanup;
		}
	}
	printf("[PASS] 9. sparse dual-PDE (level %d) and PDE (level %d) entries read as zero "
	       "through "
	       "the copy engine (VM holds %llu page tables)\n",
	       lv2m, lv1g, (unsigned long long)vm->pt_budget.tables);

	/* 10. Concurrent CUDA sanity check while Vulkan VM & channels are still live */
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
	printf("[PASS] 10. concurrent CUDA HtoD/DtoH round-trip verified on same GPU session\n");

	status = 0;

cleanup:;
	/* Teardown in lifetime order; every step must succeed. */
	int teardown_ok = 1;
#define TEARDOWN(call)                                                                             \
	do {                                                                                       \
		tinynv_status_t st_ = (call);                                                      \
		if (st_ != TINYNV_OK) {                                                            \
			fprintf(stderr, "FAIL: %s: %s (%s)\n", #call, tinynv_status_str(st_),      \
			        tinynv_last_error());                                              \
			teardown_ok = 0;                                                           \
		}                                                                                  \
	} while (0)
	if (ce_chan)
		TEARDOWN(tinynv_vk_chan_close(ce_chan));
	if (gr_chan)
		TEARDOWN(tinynv_vk_chan_close(gr_chan));
	const uint32_t sems[] = {sem_a, sem_b, sem_c, sem_d};
	for (size_t i = 0; vm && i < sizeof(sems) / sizeof(*sems); i++)
		if (sems[i] != 0xffffffffu)
			TEARDOWN(tinynv_vk_sem_destroy(vm, sems[i]));
	if (vm && mapped_sparse)
		TEARDOWN(tinynv_vk_vm_unmap(vm, sparse_va, buf_sz));
	if (vm && mapped_hi_sparse) {
		TEARDOWN(tinynv_vk_vm_unmap(vm, sparse2m_va, 4ull << 20));
		TEARDOWN(tinynv_vk_vm_unmap(vm, sparse1g_va, 1ull << 30));
	}
	if (vm && mapped_vram)
		TEARDOWN(tinynv_vk_vm_unmap(vm, vram_va, buf_sz));
	if (vm && mapped_rb)
		TEARDOWN(tinynv_vk_vm_unmap(vm, rb_va, (uint64_t)rb_dma.npages * 4096ull));
	if (vm && mapped_pb)
		TEARDOWN(tinynv_vk_vm_unmap(vm, pb_va, (uint64_t)pb_dma.npages * 4096ull));
	if (vram_bo)
		TEARDOWN(tinynv_vk_vram_free(vram_bo));
	if (pb_dma.va)
		pci.dma_free(&pci, &pb_dma);
	if (rb_dma.va)
		pci.dma_free(&pci, &rb_dma);
	if (vm)
		TEARDOWN(tinynv_vk_vm_close(vm));
#undef TEARDOWN
	tinynv_shutdown();
	if (!teardown_ok)
		status = 1;
	if (status == 0)
		printf("test_tinynv_vk_live: ALL 10 CHECKS PASSED (clean GSP unload)\n");
	return status;
}
