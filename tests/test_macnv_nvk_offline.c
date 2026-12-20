// SPDX-License-Identifier: MIT
#define MVK_SLAB_BYTES (256u << 20)
#include "macnv/wire.h"
#include "macnvd_server.h"
#include "macnvd_vk_mock.h"
#include <fcntl.h>
#include <assert.h>
#include <mach-o/dyld.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/event.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <vulkan/vulkan.h>

static int presenter_mapped(const char *stage)
{
	uint32_t count = _dyld_image_count();
	for (uint32_t i = 0; i < count; i++) {
		const char *path = _dyld_get_image_name(i);
		if (!path)
			continue;
		const char *base = strrchr(path, '/');
		if (strcmp(base ? base + 1 : path, "libmacnv_wsi_metal.dylib") == 0) {
			fprintf(stderr, "Metal presenter loaded during %s\n", stage);
			return 1;
		}
	}
	return 0;
}

static int check_surface_extensions(PFN_vkGetInstanceProcAddr gipa)
{
	PFN_vkEnumerateInstanceExtensionProperties enumerate =
		(PFN_vkEnumerateInstanceExtensionProperties)gipa(
			NULL, "vkEnumerateInstanceExtensionProperties");
	uint32_t count = 0;
	if (!enumerate || enumerate(NULL, &count, NULL) != VK_SUCCESS || !count)
		return 1;
	VkExtensionProperties *props = calloc(count, sizeof(*props));
	if (!props)
		return 1;
	int failed = enumerate(NULL, &count, props) != VK_SUCCESS;
	if (!failed) {
		const char *required[] = {"VK_KHR_surface", "VK_EXT_metal_surface",
		                          "VK_MVK_macos_surface"};
		for (size_t i = 0; i < sizeof(required) / sizeof(required[0]); i++) {
			uint32_t j = 0;
			while (j < count && strcmp(props[j].extensionName, required[i]) != 0)
				j++;
			if (j == count) {
				fprintf(stderr, "Missing instance extension %s\n", required[i]);
				failed = 1;
			}
		}
	}
	free(props);
	return failed || presenter_mapped("vkEnumerateInstanceExtensionProperties");
}

static int probe(PFN_vkGetInstanceProcAddr gipa, int loader, int stalled)
{
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                   .pApplicationInfo = &app};
	PFN_vkCreateInstance create = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	if (!create)
		return 1;
	VkInstance instance;
	uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	VkResult result = create(&info, NULL, &instance);
	if (result != VK_SUCCESS) {
		fprintf(stderr, "vkCreateInstance: %d\n", result);
		return 1;
	}
	PFN_vkEnumeratePhysicalDevices enumerate =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");
	if (!enumerate || !destroy)
		return 1;
	if (presenter_mapped("vkCreateInstance")) {
		destroy(instance, NULL);
		return 1;
	}
	uint32_t count = UINT32_MAX;
	uint64_t before = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	result = enumerate(instance, &count, NULL);
	uint64_t end = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	int mapped = presenter_mapped("vkEnumeratePhysicalDevices");
	destroy(instance, NULL);
	if (mapped)
		return 1;
	printf("%s: %.3f ms total, %.3f ms enumeration: ", loader ? "loader" : "ICD",
	       (double)(end - start) / 1e6, (double)(end - before) / 1e6);
	/* Khronos loader 1.4.363 reports an initialization error if *all* ICDs
	 * return zero devices. Check the exact ICD count independently above it. */
	if (loader && result == VK_ERROR_INITIALIZATION_FAILED) {
		puts("VK_ERROR_INITIALIZATION_FAILED (no usable GPUs)");
	} else {
		printf("result %d, %u devices\n", result, count);
		if (result != VK_SUCCESS || count != 0)
			return 1;
	}
	if (stalled)
		return end - start >= 750000000;
	return end - start >= 50000000 || (!loader && end - before >= 1000000);
}

static int child_failed(pid_t pid)
{
	int status;
	return pid < 0 || waitpid(pid, &status, 0) != pid || !WIFEXITED(status) ||
	       WEXITSTATUS(status);
}

static int fork_mapping(void)
{
	FILE *file = tmpfile();
	size_t size = (size_t)getpagesize();
	if (!file || ftruncate(fileno(file), (off_t)size))
		return 1;
	void *map = macnv_wire_map_slab(fileno(file), size);
	fclose(file);
	if (map == MAP_FAILED)
		return 1;
	memset(map, 0xab, size);
	/* A kernel copy from an unmapped address fails without crashing the child. */
	int fds[2];
	if (pipe(fds))
		return 1;
	pid_t child = fork();
	if (child == 0)
		_exit(write(fds[1], map, 1) != -1 || errno != EFAULT);
	close(fds[1]);
	close(fds[0]);
	int failed = child_failed(child);
	munmap(map, size);
	if (!failed)
		puts("[PASS] slab mapping absent after fork");
	return failed;
}

/* Query the device-local (VRAM) or the system-memory (GART) heap. */
static uint64_t heap_budget(PFN_vkGetInstanceProcAddr gipa, VkInstance instance,
                            VkPhysicalDevice device, int device_local, uint64_t *size)
{
	PFN_vkGetPhysicalDeviceMemoryProperties2 query =
		(PFN_vkGetPhysicalDeviceMemoryProperties2)gipa(
			instance, "vkGetPhysicalDeviceMemoryProperties2");
	assert(query);
	VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
	VkPhysicalDeviceMemoryProperties2 props = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &budget};
	query(device, &props);
	for (uint32_t i = 0; i < props.memoryProperties.memoryHeapCount; i++) {
		const VkMemoryHeap *heap = &props.memoryProperties.memoryHeaps[i];
		if (!!(heap->flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != device_local)
			continue;
		if (size)
			*size = heap->size;
		return budget.heapBudget[i];
	}
	return 0;
}

static uint64_t vram_budget(PFN_vkGetInstanceProcAddr gipa, VkInstance instance,
                            VkPhysicalDevice device)
{
	return heap_budget(gipa, instance, device, 1, NULL);
}

/* Leave the request unanswered until the ICD's deadline closes the socket. */
static int silent_peer(PFN_vkGetInstanceProcAddr gipa, VkInstance instance, VkPhysicalDevice device,
                       uint64_t expected)
{
	struct sockaddr_un addr = {.sun_family = AF_UNIX};
	const char *path = getenv("MACNV_SOCKET");
	if (!path || strlcpy(addr.sun_path, path, sizeof(addr.sun_path)) >= sizeof(addr.sun_path))
		return 1;
	int listener = socket(AF_UNIX, SOCK_STREAM, 0);
	if (listener < 0 || bind(listener, (struct sockaddr *)&addr, sizeof(addr)))
		return 1;
	int failed = listen(listener, 1) != 0;
	if (!failed) {
		pid_t child = fork();
		if (child == 0) {
			alarm(2);
			int fd = accept(listener, NULL, NULL);
			struct macnv_msg_hdr h;
			if (fd < 0 || recv(fd, &h, sizeof(h), MSG_WAITALL) != sizeof(h) ||
			    h.op != MACNV_OP_VK_INFO)
				_exit(1);
			/* The client must give up first. */
			_exit(read(fd, &h, 1) != 0);
		}
		if (child < 0)
			failed = 1;
		else if (!device)
			failed = probe(gipa, 0, 1);
		else {
			uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
			uint64_t budget = vram_budget(gipa, instance, device);
			double ms = (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC) - start) / 1e6;
			printf("Silent budget: %.3f ms, %llu bytes (last good %llu)\n", ms, budget,
			       expected);
			failed = ms < 250 || ms >= 750 || budget != expected;
		}
		failed |= child_failed(child);
	}
	close(listener);
	unlink(path);
	return failed;
}

static int entered[2];
static atomic_uint info_calls;
static atomic_uint free_gib = 18;
static atomic_uint gart_free_mib = 1024;
static atomic_uint sm_override = 0;
static atomic_uint vram_total_gib_override = 0;

static int gpu_info(void *ctx, int32_t peer_pid, struct macnv_vk_info_resp *info)
{
	atomic_fetch_add(&info_calls, 1);
	mvk_get_info(ctx, peer_pid, info);
	info->chipset = 0x172;
	info->max_warps_per_sm = 48;
	const uint32_t sm_ov = atomic_load(&sm_override);
	if (sm_ov != 0)
		info->sm_version = sm_ov;
	const uint32_t tot_ov = atomic_load(&vram_total_gib_override);
	if (tot_ov != 0)
		info->vram_total_bytes = (uint64_t)tot_ov << 30;
	info->vram_free_bytes = (uint64_t)atomic_load(&free_gib) << 30;
	info->gart_free_bytes = (uint64_t)atomic_load(&gart_free_mib) << 20;
	return 0;
}

static atomic_bool slow_sync_armed = true;

static int slow_sync(void *ctx, void *stream)
{
	(void)ctx;
	(void)stream;
	/* Teardown also drains the default stream. Only stall the armed request. */
	if (atomic_exchange(&slow_sync_armed, false)) {
		assert(write(entered[1], "s", 1) == 1);
		usleep(500000);
	}
	return 0;
}

static void *serve(void *srv)
{
	assert(macnvd_server_run(srv) == 0);
	return NULL;
}

static int busy_cuda(PFN_vkGetInstanceProcAddr gipa)
{
	struct macnvd_ops ops = g_mcu_ops;
	ops.stream_sync = slow_sync;
	struct macnvd_cuda_device *cuda;
	assert(macnvd_cuda_create(&ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	struct macnvd_vk_device *vk;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);
	int stop[2];
	assert(pipe(stop) == 0 && pipe(entered) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	PFN_vkCreateInstance create = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance;
	assert(create(&ci, NULL, &instance) == VK_SUCCESS);
	PFN_vkEnumeratePhysicalDevices enumerate =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");
	uint32_t count = 1;
	VkPhysicalDevice device;
	assert(enumerate(instance, &count, &device) == VK_SUCCESS && count == 1);
	VkInstance newcomer;
	assert(create(&ci, NULL, &newcomer) == VK_SUCCESS);
	/* Idle daemon: the budget follows 1024 MiB free of the 1536 MiB GART. */
	uint64_t gart_size = 0;
	unsigned before = atomic_load(&info_calls);
	uint64_t gart_budget = heap_budget(gipa, instance, device, 0, &gart_size);
	/* One Vulkan query samples both heaps in a single VK_INFO exchange. */
	assert(atomic_load(&info_calls) == before + 1);
	/* The busy daemon snapshots both before stalling in the CUDA sync. */
	atomic_store(&free_gib, 10);
	atomic_store(&gart_free_mib, 512);
	/* poll() signals the start of the sync, not its end. Expire the 1 ms sample first. */
	usleep(2000);
	int fd;
	assert(macnv_wire_connect(path, &fd) == 0);
	struct macnv_cuda_handle_req req = {0};
	struct macnv_msg_hdr hdr = {.magic = MACNV_WIRE_MAGIC,
	                            .version = MACNV_WIRE_VERSION,
	                            .op = MACNV_OP_CUDA_STREAM_SYNC,
	                            .req_id = 1,
	                            .payload_len = sizeof(req)};
	assert(macnv_wire_send(fd, &hdr, &req, NULL, 0) == 0);
	struct pollfd ready = {.fd = entered[0], .events = POLLIN};
	assert(poll(&ready, 1, 2000) == 1);
	VkPhysicalDevice discovered = VK_NULL_HANDLE;
	count = 1;
	uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	VkResult result = enumerate(newcomer, &count, &discovered);
	uint64_t budget = vram_budget(gipa, instance, device);
	uint64_t gart_budget_low = heap_budget(gipa, instance, device, 0, NULL);
	double ms = (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC) - start) / 1e6;
	printf("GART heap %llu MiB, budget %llu -> %llu MiB\n", gart_size >> 20, gart_budget >> 20,
	       gart_budget_low >> 20);
	printf("500 ms CUDA sync: %.3f ms enumeration + budget, result %d, %u devices, %llu "
	       "bytes\n",
	       ms, result, count, budget);
	int failed = result != VK_SUCCESS || count != 1 || ms >= 300 || budget < (8ull << 30) ||
	             budget > (10ull << 30);
	/* The sysmem heap is the daemon's GART bound, not host RAM, and its budget
	 * tracks the daemon's free GART: 1024 MiB free (90%), then 512 MiB free. */
	failed |= gart_size != (1536ull << 20) || gart_budget != (921ull << 20) ||
	          gart_budget_low != (460ull << 20);
	/* Shutdown must drain the accepted CUDA request before destroying its client. */
	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	uint8_t *payload;
	assert(macnv_wire_recv(fd, &hdr, &payload, NULL, NULL, 0) == 0);
	assert(!hdr.status && hdr.op == MACNV_OP_CUDA_STREAM_SYNC && !payload);
	close(fd);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	for (int i = 0; i < 2; i++) {
		close(entered[i]);
		close(stop[i]);
	}
	/* Without a server the new device only has its discovery sample. The
	 * older device must use the newer sample instead of its initial 18 GiB. */
	if (result == VK_SUCCESS && count == 1) {
		PFN_vkGetPhysicalDeviceProperties props = (PFN_vkGetPhysicalDeviceProperties)gipa(
			newcomer, "vkGetPhysicalDeviceProperties");
		VkPhysicalDeviceProperties p;
		props(discovered, &p);
		failed |= p.vendorID != 0x10de || p.deviceID != 0x2204 ||
		          vram_budget(gipa, newcomer, discovered) != budget;
	}
	destroy(newcomer, NULL);
	/* Draining the 500 ms sync takes us past the 1 ms cache window. */
	failed |= silent_peer(gipa, instance, device, budget);
	destroy(instance, NULL);
	return failed;
}

static atomic_uint last_exec_npushes;
static atomic_uint last_exec_last_push_bytes;
static atomic_uint last_exec_push0_bytes;
static atomic_uint last_exec_push0_flags;
static atomic_uint last_exec_push1_flags;
static atomic_uint last_exec_push2_flags;
static atomic_uint last_exec_nsignals;
static atomic_uint last_exec_bad_push_va;
static atomic_uint fault_next_mirror_submit;
static atomic_bool pause_gpu_retire;
static atomic_bool capture_push_words_enabled;

struct captured_gart_map {
	uint64_t va;
	uint64_t size;
	const uint8_t *cpu;
};

#define MAX_CAPTURED_GART_MAPS 128u
#define MAX_CAPTURED_PUSH_DWORDS 4096u
#define MAX_CAPTURED_MIRROR_COPIES 128u
static struct captured_gart_map captured_gart_maps[MAX_CAPTURED_GART_MAPS];
static uint32_t captured_gart_map_count;
static uint32_t captured_push_words[MAX_CAPTURED_PUSH_DWORDS];
static uint32_t captured_push_nwords;
static struct macnvd_vk_mirror_copy last_mirror_copies[MAX_CAPTURED_MIRROR_COPIES];
static atomic_uint last_mirror_copy_count;
static atomic_uint_least64_t last_mirror_copy_bytes;

static bool captured_mirror_covers(uint64_t va)
{
	const uint32_t n = atomic_load(&last_mirror_copy_count);
	const uint32_t cap = n < MAX_CAPTURED_MIRROR_COPIES ? n : MAX_CAPTURED_MIRROR_COPIES;
	for (uint32_t i = 0; i < cap; i++) {
		const uint64_t start = last_mirror_copies[i].src_va;
		const uint64_t len = last_mirror_copies[i].size_bytes;
		if (va >= start && va - start < len)
			return true;
	}
	return false;
}

static void record_captured_gart(uint64_t va, uint64_t size, const uint8_t *cpu)
{
	for (uint32_t i = 0; i < captured_gart_map_count; i++) {
		if (captured_gart_maps[i].va == va) {
			captured_gart_maps[i].size = size;
			captured_gart_maps[i].cpu = cpu;
			return;
		}
	}
	if (captured_gart_map_count < MAX_CAPTURED_GART_MAPS) {
		captured_gart_maps[captured_gart_map_count++] =
			(struct captured_gart_map){.va = va, .size = size, .cpu = cpu};
	}
}

static const uint8_t *lookup_captured_gart(uint64_t va, uint32_t size)
{
	for (uint32_t i = 0; i < captured_gart_map_count; i++) {
		const struct captured_gart_map *m = &captured_gart_maps[i];
		if (va >= m->va && size <= m->size && va - m->va <= m->size - size)
			return m->cpu + (va - m->va);
	}
	return NULL;
}

static bool mvk_chan_idle_fault_aware(void *ctx, void *p)
{
	struct mvk_chan *ch = p;

	(void)ctx;
	if (g_mvk.gpu_auto && !atomic_load(&pause_gpu_retire) && !ch->faulted)
		mvk_gpu_retire();
	return ch->inflight == 0;
}

static bool mvk_chan_fence_fault_aware(void *ctx, void *p, uint64_t *submitted_out,
                                       uint64_t *work_done_out, uint64_t *retired_out)
{
	struct mvk_chan *ch = p;

	(void)ctx;
	if (g_mvk.disable_chan_fence)
		return false;
	if (g_mvk.gpu_auto && !atomic_load(&pause_gpu_retire) && !ch->faulted)
		mvk_gpu_retire();
	if (submitted_out)
		*submitted_out = ch->submitted_seq;
	if (work_done_out)
		*work_done_out = ch->work_done_seq;
	if (retired_out)
		*retired_out = ch->retired_seq;
	return true;
}

static int mvk_submit_mirrors_retire_after(void *ctx, void *p, const struct macnvd_vk_sem_op *waits,
                                           uint32_t nwaits,
                                           const struct macnvd_vk_mirror_copy *mirrors,
                                           uint32_t nmirrors, const struct macnv_vk_push *pushes,
                                           uint32_t npushes, const struct macnvd_vk_sem_op *signals,
                                           uint32_t nsignals)
{
	atomic_store(&last_exec_nsignals, nsignals);
	{
		uint64_t total_b = 0;
		const uint32_t cap = nmirrors < MAX_CAPTURED_MIRROR_COPIES
		                             ? nmirrors
		                             : MAX_CAPTURED_MIRROR_COPIES;
		for (uint32_t i = 0; i < nmirrors; i++) {
			total_b += mirrors[i].size_bytes;
			if (i < cap)
				last_mirror_copies[i] = mirrors[i];
		}
		atomic_store(&last_mirror_copy_bytes, total_b);
		atomic_store(&last_mirror_copy_count, nmirrors);
	}
	if (npushes > 0 && pushes) {
		atomic_store(&last_exec_npushes, npushes);
		atomic_store(&last_exec_last_push_bytes, pushes[npushes - 1].size_bytes);
		atomic_store(&last_exec_push0_bytes, pushes[0].size_bytes);
		atomic_store(&last_exec_push0_flags, pushes[0].flags);
		atomic_store(&last_exec_push1_flags, npushes > 1 ? pushes[1].flags : 0u);
		atomic_store(&last_exec_push2_flags, npushes > 2 ? pushes[2].flags : 0u);
		uint32_t bad = 0;
		for (uint32_t i = 0; i < npushes; i++) {
			if (pushes[i].va == 0 || pushes[i].va >= (1ull << 48))
				bad++;
		}
		atomic_store(&last_exec_bad_push_va, bad);
		if (atomic_load(&capture_push_words_enabled)) {
			for (uint32_t i = 0; i < npushes; i++) {
				const uint8_t *src =
					lookup_captured_gart(pushes[i].va, pushes[i].size_bytes);
				const uint32_t ndw = pushes[i].size_bytes / 4u;
				if (src && captured_push_nwords + ndw <= MAX_CAPTURED_PUSH_DWORDS) {
					memcpy(&captured_push_words[captured_push_nwords], src,
					       ndw * 4u);
					captured_push_nwords += ndw;
				}
			}
		}
	}
	int rc = mvk_submit_mirrors(ctx, p, waits, nwaits, mirrors, nmirrors, pushes, npushes,
	                            signals, nsignals);
	if (rc == 0) {
		if (nmirrors > 0 && atomic_exchange(&fault_next_mirror_submit, 0u)) {
			((struct mvk_chan *)p)->faulted = true;
			atomic_store(&pause_gpu_retire, true);
		} else if (!atomic_load(&pause_gpu_retire)) {
			mvk_gpu_retire();
		}
	}
	return rc;
}

/* Minimal NOP compute shader (layout(local_size_x=1) in; void main() {}) for shader CBs. */
static const uint32_t nop_comp_spv[] = {
	0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000au, 0x00000000u, 0x00020011u, 0x00000001u,
	0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
	0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u,
	0x00060010u, 0x00000004u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u,
	0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00040047u,
	0x00000009u, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
	0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000007u,
	0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x00000008u, 0x00000001u, 0x0006002cu,
	0x00000007u, 0x00000009u, 0x00000008u, 0x00000008u, 0x00000008u, 0x00050036u, 0x00000002u,
	0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x000100fdu, 0x00010038u,
};

static int mvk_submit_retire_after(void *ctx, void *p, const struct macnvd_vk_sem_op *waits,
                                   uint32_t nwaits, const struct macnv_vk_push *pushes,
                                   uint32_t npushes, const struct macnvd_vk_sem_op *signals,
                                   uint32_t nsignals)
{
	return mvk_submit_mirrors_retire_after(ctx, p, waits, nwaits, NULL, 0, pushes, npushes,
	                                       signals, nsignals);
}

/* Sockets open in this process, client and in-process daemon ends alike. */
static uint64_t open_sockets(bool *is_sock, int max)
{
	uint64_t n = 0;
	for (int fd = 0; fd < max; fd++) {
		struct stat st;
		is_sock[fd] = fstat(fd, &st) == 0 && S_ISSOCK(st.st_mode);
		n += is_sock[fd];
	}
	return n;
}

#define MARKER_SECS 4242
#define MAX_SCAN_FDS 1024

static bool has_marker(int fd)
{
	struct timeval tv;
	socklen_t len = sizeof(tv);
	return getsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, &len) == 0 && tv.tv_sec == MARKER_SECS;
}

struct queued_alloc {
	PFN_vkAllocateMemory alloc;
	VkDevice dev;
	VkMemoryAllocateInfo info;
	VkDeviceMemory mem;
	VkResult result;
	atomic_bool done;
};

static void *queued_alloc_thread(void *arg)
{
	struct queued_alloc *q = arg;
	q->result = q->alloc(q->dev, &q->info, NULL, &q->mem);
	atomic_store(&q->done, true);
	return NULL;
}

/*
 * VK_EXT_memory_budget must use its own persistent VK_INFO connection. With a VkDevice open and a
 * Vulkan request queued on the device connection behind a long CUDA sync, a budget query must not
 * wait for that request, and repeated queries must keep the same connection.
 */
static int test_budget_independent_of_device_connection(PFN_vkGetInstanceProcAddr gipa)
{
	int failed = 0;
	unsetenv("NVK_MACNV_MIRROR");
	atomic_store(&sm_override, 0);
	atomic_store(&vram_total_gib_override, 0);
	atomic_store(&free_gib, 18);
	mvk_init();
	g_mvk.gpu_auto = 1;
	atomic_store(&slow_sync_armed, false);
	atomic_store(&pause_gpu_retire, false);
	atomic_store(&fault_next_mirror_submit, 0u);
	atomic_store(&capture_push_words_enabled, false);

	struct macnvd_ops ops = g_mcu_ops;
	ops.stream_sync = slow_sync;
	struct macnvd_cuda_device *cuda;
	assert(macnvd_cuda_create(&ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);
	int stop[2];
	assert(pipe(stop) == 0 && pipe(entered) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	PFN_vkCreateInstance create = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance;
	assert(create(&ci, NULL, &instance) == VK_SUCCESS);
	PFN_vkEnumeratePhysicalDevices enumerate =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
		(PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
			instance, "vkGetPhysicalDeviceMemoryProperties");
	uint32_t count = 1;
	VkPhysicalDevice pdev;
	assert(enumerate(instance, &count, &pdev) == VK_SUCCESS && count == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");

	VkPhysicalDeviceMemoryProperties mp;
	get_mem_props(pdev, &mp);
	uint32_t type = UINT32_MAX;
	for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; i++)
		if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
			type = i;
	assert(type != UINT32_MAX);

	/* The first budget query opens the persistent info connection. */
	bool before[MAX_SCAN_FDS], after[MAX_SCAN_FDS];
	uint64_t socks_before = open_sockets(before, MAX_SCAN_FDS);
	usleep(2000);
	uint64_t idle = vram_budget(gipa, instance, pdev);
	uint64_t socks_first = open_sockets(after, MAX_SCAN_FDS);
	/* One client end plus its daemon peer. */
	if (idle < (16ull << 30) || socks_first != socks_before + 2) {
		fprintf(stderr,
		        "Expected idle budget >= 16 GiB and one new connection (%llu, "
		        "%llu->%llu)\n",
		        idle >> 30, socks_before, socks_first);
		failed = 1;
	}
	/* Tag the new endpoints: a reconnect would replace them with untagged sockets. */
	int tagged = 0;
	for (int fd = 0; fd < MAX_SCAN_FDS; fd++) {
		if (!after[fd] || before[fd])
			continue;
		struct timeval tv = {.tv_sec = MARKER_SECS};
		assert(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0);
		tagged++;
	}
	if (tagged != 2) {
		fprintf(stderr, "Expected two tagged budget sockets, got %d\n", tagged);
		failed = 1;
	}

	/* Park a Vulkan request on the device connection behind a 500 ms CUDA sync. */
	atomic_store(&free_gib, 10);
	usleep(2000);
	atomic_store(&slow_sync_armed, true);
	int fd;
	assert(macnv_wire_connect(path, &fd) == 0);
	struct macnv_cuda_handle_req req = {0};
	struct macnv_msg_hdr hdr = {.magic = MACNV_WIRE_MAGIC,
	                            .version = MACNV_WIRE_VERSION,
	                            .op = MACNV_OP_CUDA_STREAM_SYNC,
	                            .req_id = 1,
	                            .payload_len = sizeof(req)};
	assert(macnv_wire_send(fd, &hdr, &req, NULL, 0) == 0);
	struct pollfd ready = {.fd = entered[0], .events = POLLIN};
	assert(poll(&ready, 1, 2000) == 1);

	struct queued_alloc q = {
		.alloc = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory"),
		.dev = dev,
		.info = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                 .allocationSize = 64u << 20,
	                 .memoryTypeIndex = type},
	};
	pthread_t alloc_thread;
	assert(pthread_create(&alloc_thread, NULL, queued_alloc_thread, &q) == 0);
	usleep(50000);
	if (atomic_load(&q.done)) {
		fprintf(stderr, "Expected a Vulkan request queued behind the CUDA sync\n");
		failed = 1;
	}

	bool unused[MAX_SCAN_FDS];
	const uint64_t socks_busy = open_sockets(unused, MAX_SCAN_FDS);
	uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	uint64_t budget = 0;
	for (int i = 0; i < 5; i++) {
		usleep(2000); /* expire the 1 ms sample */
		budget = vram_budget(gipa, instance, pdev);
		if (budget < (8ull << 30) || budget > (10ull << 30)) {
			fprintf(stderr, "Busy budget %llu MiB outside the 10 GiB snapshot\n",
			        budget >> 20);
			failed = 1;
		}
	}
	double ms = (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC) - start) / 1e6;
	printf("Queued device request + 500 ms CUDA sync: 5 budget queries in %.3f ms\n", ms);
	if (ms >= 200) {
		fprintf(stderr, "Budget queries waited behind the device connection (%.3f ms)\n",
		        ms);
		failed = 1;
	}
	if (atomic_load(&q.done)) {
		fprintf(stderr, "Vulkan request finished before the CUDA sync ended\n");
		failed = 1;
	}

	/* Same two endpoints, no additional ones: the connection was reused. */
	int still_tagged = 0;
	uint64_t socks_after = open_sockets(after, MAX_SCAN_FDS);
	for (int i = 0; i < MAX_SCAN_FDS; i++)
		still_tagged += after[i] && !before[i] && has_marker(i);
	if (still_tagged != 2 || socks_after != socks_busy) {
		fprintf(stderr, "Budget queries reconnected (tagged %d, sockets %llu->%llu)\n",
		        still_tagged, socks_busy, socks_after);
		failed = 1;
	}

	assert(pthread_join(alloc_thread, NULL) == 0);
	if (q.result != VK_SUCCESS) {
		fprintf(stderr, "Queued vkAllocateMemory failed (%d)\n", q.result);
		failed = 1;
	} else {
		free_mem(dev, q.mem, NULL);
	}
	uint8_t *payload;
	assert(macnv_wire_recv(fd, &hdr, &payload, NULL, NULL, 0) == 0);
	assert(!hdr.status && hdr.op == MACNV_OP_CUDA_STREAM_SYNC && !payload);
	close(fd);

	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);
	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	for (int i = 0; i < 2; i++) {
		close(entered[i]);
		close(stop[i]);
	}
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after budget connection test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	printf("VK_EXT_memory_budget dedicated connection offline: %s\n", failed ? "FAIL" : "PASS");
	return failed;
}

static int test_external_memory_fd(PFN_vkGetInstanceProcAddr gipa)
{
	mvk_init();
	g_mvk.gpu_auto = 1;
	struct macnvd_cuda_device *cuda;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	int failed = 0;
	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkEnumerateDeviceExtensionProperties enum_exts =
		(PFN_vkEnumerateDeviceExtensionProperties)gipa(
			instance, "vkEnumerateDeviceExtensionProperties");
	PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
		(PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
			instance, "vkGetPhysicalDeviceMemoryProperties");
	PFN_vkGetPhysicalDeviceExternalBufferProperties get_ext_buf =
		(PFN_vkGetPhysicalDeviceExternalBufferProperties)gipa(
			instance, "vkGetPhysicalDeviceExternalBufferProperties");
	PFN_vkGetPhysicalDeviceImageFormatProperties2 get_img_fmt2 =
		(PFN_vkGetPhysicalDeviceImageFormatProperties2)gipa(
			instance, "vkGetPhysicalDeviceImageFormatProperties2");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	/* 1. Check device extensions: OPAQUE_FD on, DMA_BUF off. */
	uint32_t ext_count = 0;
	assert(enum_exts(pdev, NULL, &ext_count, NULL) == VK_SUCCESS && ext_count > 0);
	VkExtensionProperties *exts = calloc(ext_count, sizeof(*exts));
	assert(exts != NULL);
	assert(enum_exts(pdev, NULL, &ext_count, exts) == VK_SUCCESS);
	int has_ext_mem_fd = 0, has_dma_buf = 0, has_calibrated = 0;
	for (uint32_t i = 0; i < ext_count; i++) {
		if (strcmp(exts[i].extensionName, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) ==
		            0 ||
		    strcmp(exts[i].extensionName, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) == 0)
			has_calibrated = 1;
		if (strcmp(exts[i].extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0)
			has_ext_mem_fd = 1;
		if (strcmp(exts[i].extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) ==
		    0)
			has_dma_buf = 1;
	}
	free(exts);
	if (!has_ext_mem_fd || has_dma_buf) {
		fprintf(stderr, "Unexpected external memory extensions: fd=%d dma_buf=%d\n",
		        has_ext_mem_fd, has_dma_buf);
		failed = 1;
	}
	/* Calibrated timestamps need a device clock domain the macnv backend cannot
	 * provide, so neither extension may be advertised. */
	if (has_calibrated) {
		fprintf(stderr, "Calibrated timestamps extension unexpectedly advertised\n");
		failed = 1;
	}

	/* 2. Check external buffer and image format properties. */
	VkPhysicalDeviceExternalBufferInfo ebi = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
	};
	VkExternalBufferProperties ebp = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
	get_ext_buf(pdev, &ebi, &ebp);
	const VkExternalMemoryFeatureFlags want_feat = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
	                                               VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
	if ((ebp.externalMemoryProperties.externalMemoryFeatures & want_feat) != want_feat ||
	    ebp.externalMemoryProperties.compatibleHandleTypes !=
	            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) {
		fprintf(stderr, "Unexpected OPAQUE_FD buffer props: feat=%#x compat=%#x\n",
		        ebp.externalMemoryProperties.externalMemoryFeatures,
		        ebp.externalMemoryProperties.compatibleHandleTypes);
		failed = 1;
	}
	ebi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
	memset(&ebp, 0, sizeof(ebp));
	ebp.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
	get_ext_buf(pdev, &ebi, &ebp);
	if (ebp.externalMemoryProperties.externalMemoryFeatures != 0) {
		fprintf(stderr, "DMA_BUF buffer unexpectedly supported: %#x\n",
		        ebp.externalMemoryProperties.externalMemoryFeatures);
		failed = 1;
	}

	for (int t = 0; t < 2; t++) {
		VkPhysicalDeviceExternalImageFormatInfo eifi = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
			.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
		};
		VkPhysicalDeviceImageFormatInfo2 ifi = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
			.pNext = &eifi,
			.format = VK_FORMAT_R8G8B8A8_UNORM,
			.type = VK_IMAGE_TYPE_2D,
			.tiling = t == 0 ? VK_IMAGE_TILING_OPTIMAL : VK_IMAGE_TILING_LINEAR,
			.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
		};
		VkExternalImageFormatProperties eifp = {
			.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
		};
		VkImageFormatProperties2 ifp = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
			.pNext = &eifp,
		};
		VkResult r = get_img_fmt2(pdev, &ifi, &ifp);
		if (r != VK_SUCCESS ||
		    (eifp.externalMemoryProperties.externalMemoryFeatures & want_feat) !=
		            want_feat ||
		    eifp.externalMemoryProperties.compatibleHandleTypes !=
		            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT) {
			fprintf(stderr, "Image OPAQUE_FD query failed (tiling=%d r=%d feat=%#x)\n",
			        t, r, eifp.externalMemoryProperties.externalMemoryFeatures);
			failed = 1;
		}
		eifi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
		if (get_img_fmt2(pdev, &ifi, &ifp) != VK_ERROR_FORMAT_NOT_SUPPORTED) {
			fprintf(stderr, "Image DMA_BUF query unexpectedly succeeded (tiling=%d)\n",
			        t);
			failed = 1;
		}
		eifi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
		ifi.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
		if (get_img_fmt2(pdev, &ifi, &ifp) != VK_ERROR_FORMAT_NOT_SUPPORTED) {
			fprintf(stderr,
			        "Image HOST_TRANSFER+OPAQUE_FD query unexpectedly succeeded "
			        "(tiling=%d)\n",
			        t);
			failed = 1;
		}
	}

	/* 3. Create two logical devices (exporter A, importer B) with VK_KHR_external_memory_fd. */
	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	const char *dev_exts[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
		.enabledExtensionCount = 1,
		.ppEnabledExtensionNames = dev_exts,
	};
	VkDevice dev_a = VK_NULL_HANDLE, dev_b = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev_a) == VK_SUCCESS);
	assert(create_dev(pdev, &dci, NULL, &dev_b) == VK_SUCCESS);

	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev_a, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev_a, "vkFreeMemory");
	PFN_vkGetMemoryFdKHR get_mem_fd = (PFN_vkGetMemoryFdKHR)gdpa(dev_a, "vkGetMemoryFdKHR");
	PFN_vkGetMemoryFdPropertiesKHR get_mem_fd_props =
		(PFN_vkGetMemoryFdPropertiesKHR)gdpa(dev_a, "vkGetMemoryFdPropertiesKHR");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev_a, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev_a, "vkDestroyBuffer");
	PFN_vkGetBufferMemoryRequirements get_buf_reqs =
		(PFN_vkGetBufferMemoryRequirements)gdpa(dev_a, "vkGetBufferMemoryRequirements");
	PFN_vkGetBufferMemoryRequirements2 get_buf_reqs2 =
		(PFN_vkGetBufferMemoryRequirements2)gdpa(dev_a, "vkGetBufferMemoryRequirements2");
	PFN_vkGetDeviceBufferMemoryRequirements get_dev_buf_reqs =
		(PFN_vkGetDeviceBufferMemoryRequirements)gdpa(
			dev_a, "vkGetDeviceBufferMemoryRequirements");
	PFN_vkCreateImage create_img = (PFN_vkCreateImage)gdpa(dev_a, "vkCreateImage");
	PFN_vkDestroyImage destroy_img = (PFN_vkDestroyImage)gdpa(dev_a, "vkDestroyImage");
	PFN_vkGetImageMemoryRequirements2 get_img_reqs2 =
		(PFN_vkGetImageMemoryRequirements2)gdpa(dev_a, "vkGetImageMemoryRequirements2");
	PFN_vkGetDeviceImageMemoryRequirements get_dev_img_reqs =
		(PFN_vkGetDeviceImageMemoryRequirements)gdpa(dev_a,
	                                                     "vkGetDeviceImageMemoryRequirements");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev_a, "vkDestroyDevice");
	assert(alloc_mem && free_mem && get_mem_fd && get_mem_fd_props && create_buf &&
	       destroy_buf && get_buf_reqs && get_buf_reqs2 && get_dev_buf_reqs && create_img &&
	       destroy_img && get_img_reqs2 && get_dev_img_reqs && destroy_dev);

	VkPhysicalDeviceMemoryProperties mp;
	get_mem_props(pdev, &mp);
	uint32_t vram_type = UINT32_MAX, gart_type = UINT32_MAX;
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
		VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
		if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
		    !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && vram_type == UINT32_MAX)
			vram_type = i;
		if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && gart_type == UINT32_MAX)
			gart_type = i;
	}
	assert(vram_type != UINT32_MAX && gart_type != UINT32_MAX);

	/* 3b. External OPAQUE_FD buffer/image memoryTypeBits exclude GART and keep VRAM. */
	VkExternalMemoryBufferCreateInfo ext_bci = {
		.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
	};
	VkBufferCreateInfo bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.pNext = &ext_bci,
		.size = 65536,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	};
	VkBuffer ext_buf = VK_NULL_HANDLE;
	assert(create_buf(dev_a, &bci, NULL, &ext_buf) == VK_SUCCESS);
	VkMemoryRequirements buf_req = {0};
	get_buf_reqs(dev_a, ext_buf, &buf_req);
	VkBufferMemoryRequirementsInfo2 bmri2 = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
		.buffer = ext_buf,
	};
	VkMemoryRequirements2 buf_req2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
	get_buf_reqs2(dev_a, &bmri2, &buf_req2);
	VkDeviceBufferMemoryRequirements dbmr = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS,
		.pCreateInfo = &bci,
	};
	VkMemoryRequirements2 dev_buf_req2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
	get_dev_buf_reqs(dev_a, &dbmr, &dev_buf_req2);
	const uint32_t vram_bit = 1u << vram_type;
	const uint32_t gart_bit = 1u << gart_type;
	if ((buf_req.memoryTypeBits & gart_bit) || !(buf_req.memoryTypeBits & vram_bit) ||
	    (buf_req2.memoryRequirements.memoryTypeBits & gart_bit) ||
	    !(buf_req2.memoryRequirements.memoryTypeBits & vram_bit) ||
	    (dev_buf_req2.memoryRequirements.memoryTypeBits & gart_bit) ||
	    !(dev_buf_req2.memoryRequirements.memoryTypeBits & vram_bit)) {
		fprintf(stderr, "External buffer memoryTypeBits unexpected: %#x / %#x / %#x\n",
		        buf_req.memoryTypeBits, buf_req2.memoryRequirements.memoryTypeBits,
		        dev_buf_req2.memoryRequirements.memoryTypeBits);
		failed = 1;
	}
	destroy_buf(dev_a, ext_buf, NULL);

	VkExternalMemoryImageCreateInfo ext_ici = {
		.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
	};
	VkImageCreateInfo ici = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.pNext = &ext_ici,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_UNORM,
		.extent = {64, 64, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
	};
	VkImage ext_img = VK_NULL_HANDLE;
	assert(create_img(dev_a, &ici, NULL, &ext_img) == VK_SUCCESS);
	VkImageMemoryRequirementsInfo2 imri2 = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
		.image = ext_img,
	};
	VkMemoryRequirements2 img_req2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
	get_img_reqs2(dev_a, &imri2, &img_req2);
	VkDeviceImageMemoryRequirements dimr = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
		.pCreateInfo = &ici,
	};
	VkMemoryRequirements2 dev_img_req2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
	get_dev_img_reqs(dev_a, &dimr, &dev_img_req2);
	if ((img_req2.memoryRequirements.memoryTypeBits & gart_bit) ||
	    !(img_req2.memoryRequirements.memoryTypeBits & vram_bit) ||
	    (dev_img_req2.memoryRequirements.memoryTypeBits & gart_bit) ||
	    !(dev_img_req2.memoryRequirements.memoryTypeBits & vram_bit)) {
		fprintf(stderr, "External image memoryTypeBits unexpected: %#x / %#x\n",
		        img_req2.memoryRequirements.memoryTypeBits,
		        dev_img_req2.memoryRequirements.memoryTypeBits);
		failed = 1;
	}
	destroy_img(dev_a, ext_img, NULL);

	/* 4. Reject GART export and DMA_BUF export at vkAllocateMemory. */
	VkExportMemoryAllocateInfo bad_exp = {
		.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
	};
	VkMemoryAllocateInfo bad_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bad_exp,
		.allocationSize = 65536,
		.memoryTypeIndex = gart_type,
	};
	VkDeviceMemory tmp_mem = VK_NULL_HANDLE;
	if (alloc_mem(dev_a, &bad_ai, NULL, &tmp_mem) != VK_ERROR_INVALID_EXTERNAL_HANDLE) {
		fprintf(stderr, "GART OPAQUE_FD export unexpectedly succeeded\n");
		failed = 1;
	}
	bad_exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
	bad_ai.memoryTypeIndex = vram_type;
	if (alloc_mem(dev_a, &bad_ai, NULL, &tmp_mem) != VK_ERROR_INVALID_EXTERNAL_HANDLE) {
		fprintf(stderr, "VRAM DMA_BUF export unexpectedly succeeded\n");
		failed = 1;
	}

	/* 5. Allocate exportable VRAM on dev_a and export OPAQUE_FD. */
	VkExportMemoryAllocateInfo exp_ai = {
		.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
	};
	VkMemoryAllocateInfo ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &exp_ai,
		.allocationSize = 65536,
		.memoryTypeIndex = vram_type,
	};
	VkDeviceMemory mem_a = VK_NULL_HANDLE;
	assert(alloc_mem(dev_a, &ai, NULL, &mem_a) == VK_SUCCESS);

	int fd1 = -1;
	VkMemoryGetFdInfoKHR gfi = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
		.memory = mem_a,
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
	};
	assert(get_mem_fd(dev_a, &gfi, &fd1) == VK_SUCCESS && fd1 >= 0);

	/* DMA_BUF export and GetMemoryFdPropertiesKHR are rejected cleanly. */
	int bad_fd = -1;
	gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
	if (get_mem_fd(dev_a, &gfi, &bad_fd) != VK_ERROR_FEATURE_NOT_PRESENT)
		failed = 1;
	VkMemoryFdPropertiesKHR fdp = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
	if (get_mem_fd_props(dev_b, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, fd1, &fdp) !=
	    VK_ERROR_INVALID_EXTERNAL_HANDLE)
		failed = 1;
	if (get_mem_fd_props(dev_b, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd1, &fdp) !=
	    VK_ERROR_INVALID_EXTERNAL_HANDLE)
		failed = 1;

	/* 6. Failed imports on dev_b must not close fd1 or lose dev_b. */
	VkImportMemoryFdInfoKHR im_info = {
		.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
		.fd = fd1,
	};
	VkMemoryAllocateInfo im_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &im_info,
		.allocationSize = 65536,
		.memoryTypeIndex = gart_type,
	};
	if (alloc_mem(dev_b, &im_ai, NULL, &tmp_mem) != VK_ERROR_INVALID_EXTERNAL_HANDLE ||
	    fcntl(fd1, F_GETFD) < 0) {
		fprintf(stderr, "Host-visible import check failed\n");
		failed = 1;
	}
	im_ai.memoryTypeIndex = vram_type;
	im_ai.allocationSize = 131072;
	if (alloc_mem(dev_b, &im_ai, NULL, &tmp_mem) != VK_ERROR_INVALID_EXTERNAL_HANDLE ||
	    fcntl(fd1, F_GETFD) < 0) {
		fprintf(stderr, "Oversized import check failed\n");
		failed = 1;
	}
	im_ai.allocationSize = 65536;
	im_info.fd = -1;
	if (alloc_mem(dev_b, &im_ai, NULL, &tmp_mem) != VK_ERROR_INVALID_EXTERNAL_HANDLE)
		failed = 1;
	int bogus[2];
	assert(socketpair(AF_UNIX, SOCK_STREAM, 0, bogus) == 0);
	assert(send(bogus[0], "BOGUS", 5, 0) == 5);
	im_info.fd = bogus[1];
	if (alloc_mem(dev_b, &im_ai, NULL, &tmp_mem) != VK_ERROR_INVALID_EXTERNAL_HANDLE ||
	    fcntl(bogus[1], F_GETFD) < 0)
		failed = 1;
	close(bogus[0]);
	close(bogus[1]);

	/* Non-socket fds (pipe, kqueue) are rejected without losing dev_b's connection. */
	int pipe_fds[2];
	assert(pipe(pipe_fds) == 0);
	im_info.fd = pipe_fds[0];
	if (alloc_mem(dev_b, &im_ai, NULL, &tmp_mem) != VK_ERROR_INVALID_EXTERNAL_HANDLE ||
	    fcntl(pipe_fds[0], F_GETFD) < 0) {
		fprintf(stderr, "Pipe fd import check failed\n");
		failed = 1;
	}
	close(pipe_fds[0]);
	close(pipe_fds[1]);
	int kq_fd = kqueue();
	assert(kq_fd >= 0);
	im_info.fd = kq_fd;
	if (alloc_mem(dev_b, &im_ai, NULL, &tmp_mem) != VK_ERROR_INVALID_EXTERNAL_HANDLE ||
	    fcntl(kq_fd, F_GETFD) < 0) {
		fprintf(stderr, "Kqueue fd import check failed\n");
		failed = 1;
	}
	close(kq_fd);

	/* 7. Import into dev_b (takes ownership of fd1), destroy exporter dev_a first, re-export. */
	int fd1_dup = dup(fd1);
	assert(fd1_dup >= 0);
	im_info.fd = fd1;
	VkDeviceMemory mem_b = VK_NULL_HANDLE;
	assert(alloc_mem(dev_b, &im_ai, NULL, &mem_b) == VK_SUCCESS);
	if (fcntl(fd1, F_GETFD) != -1 || errno != EBADF) {
		fprintf(stderr, "Successful import did not close fd1\n");
		failed = 1;
	}

	free_mem(dev_a, mem_a, NULL);
	destroy_dev(dev_a, NULL);

	int fd2 = -1;
	gfi.memory = mem_b;
	gfi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
	assert(get_mem_fd(dev_b, &gfi, &fd2) == VK_SUCCESS && fd2 >= 0);
	close(fd2);

	im_info.fd = fd1_dup;
	VkDeviceMemory mem_b2 = VK_NULL_HANDLE;
	assert(alloc_mem(dev_b, &im_ai, NULL, &mem_b2) == VK_SUCCESS);
	if (fcntl(fd1_dup, F_GETFD) != -1 || errno != EBADF)
		failed = 1;

	free_mem(dev_b, mem_b2, NULL);
	free_mem(dev_b, mem_b, NULL);
	destroy_dev(dev_b, NULL);
	destroy_inst(instance, NULL);

	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after external memory test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	printf("VK_KHR_external_memory_fd offline end-to-end: %s\n", failed ? "FAIL" : "PASS");
	return failed;
}

static int test_gart_chunk_premap_and_exec_pipeline(PFN_vkGetInstanceProcAddr gipa)
{
	mvk_init();
	g_mvk.gpu_auto = 1;

	struct macnvd_cuda_device *cuda;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	int failed = 0;
	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
		(PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
			instance, "vkGetPhysicalDeviceMemoryProperties");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	const VkPhysicalDeviceVulkan12Features vk12 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.bufferDeviceAddress = VK_TRUE,
		.timelineSemaphore = VK_TRUE,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &vk12,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
	PFN_vkBindBufferMemory bind_buf = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
	PFN_vkGetBufferDeviceAddress get_bda =
		(PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddress");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkResetFences reset_fences = (PFN_vkResetFences)gdpa(dev, "vkResetFences");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkQueueWaitIdle queue_wait_idle = (PFN_vkQueueWaitIdle)gdpa(dev, "vkQueueWaitIdle");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");
	assert(get_queue && alloc_mem && free_mem && create_buf && destroy_buf && bind_buf &&
	       get_bda && create_fence && destroy_fence && reset_fences && wait_fences &&
	       queue_submit && queue_wait_idle && destroy_dev);

	VkPhysicalDeviceMemoryProperties mp;
	get_mem_props(pdev, &mp);
	uint32_t gart_type = UINT32_MAX;
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
		if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
			gart_type = i;
			break;
		}
	}
	assert(gart_type != UINT32_MAX);

	/* 1. Suballocating 16 separate 64 KiB HOST_VISIBLE buffers from a single 16 MiB chunk
	 * must not issue per-allocation map_gart/unmap VM binds. */
	const int map_gart_before = mvk_count("map_gart");
	const int unmap_before = mvk_count("unmap");
	VkDeviceMemory mems[16];
	VkBuffer bufs[16];
	VkDeviceAddress addrs[16];
	for (int i = 0; i < 16; i++) {
		VkMemoryAllocateFlagsInfo mafi = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
			.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
		};
		VkMemoryAllocateInfo mai = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
			.pNext = &mafi,
			.allocationSize = 65536,
			.memoryTypeIndex = gart_type,
		};
		assert(alloc_mem(dev, &mai, NULL, &mems[i]) == VK_SUCCESS);
		VkBufferUsageFlags bda_usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
		bda_usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
		VkBufferCreateInfo bci = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = 65536,
			.usage = bda_usage,
		};
		assert(create_buf(dev, &bci, NULL, &bufs[i]) == VK_SUCCESS);
		assert(bind_buf(dev, bufs[i], mems[i], 0) == VK_SUCCESS);
		VkBufferDeviceAddressInfo bdai = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
			.buffer = bufs[i],
		};
		addrs[i] = get_bda(dev, &bdai);
		if (!addrs[i] || (addrs[i] & 0xffffull) != 0) {
			fprintf(stderr, "Bad sub-VA address %#llx for buffer %d\n",
			        (unsigned long long)addrs[i], i);
			failed = 1;
		}
		for (int j = 0; j < i; j++) {
			if (addrs[i] == addrs[j]) {
				fprintf(stderr, "Duplicate sub-VA address %#llx (%d vs %d)\n",
				        (unsigned long long)addrs[i], i, j);
				failed = 1;
			}
		}
	}
	for (int i = 0; i < 16; i++) {
		destroy_buf(dev, bufs[i], NULL);
		free_mem(dev, mems[i], NULL);
	}
	const int map_gart_delta = mvk_count("map_gart") - map_gart_before;
	const int unmap_delta = mvk_count("unmap") - unmap_before;
	if (map_gart_delta > 1 || unmap_delta > 0) {
		fprintf(stderr,
		        "GART chunk pre-mapping regression: map_gart_delta=%d unmap_delta=%d\n",
		        map_gart_delta, unmap_delta);
		failed = 1;
	}

	/* 2. Pipelined NOREPLY VK_EXEC across >64 consecutive submits + sync boundary + fence wait. */
	VkQueue queue = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &queue);
	VkFence fence = VK_NULL_HANDLE;
	VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	assert(create_fence(dev, &fci, NULL, &fence) == VK_SUCCESS);
	for (int i = 0; i < 70; i++) {
		VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
		assert(queue_submit(queue, 1, &si, (i == 69) ? fence : VK_NULL_HANDLE) ==
		       VK_SUCCESS);
	}
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_wait_idle(queue) == VK_SUCCESS);
	destroy_fence(dev, fence, NULL);

	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);

	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after GART/exec pipeline test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	printf("GART chunk pre-map & NOREPLY VK_EXEC offline: %s\n", failed ? "FAIL" : "PASS");
	return failed;
}

enum noreply_wait_probe {
	NOREPLY_PROBE_SHORT_WAIT,
	NOREPLY_PROBE_ZERO_WAIT,
	NOREPLY_PROBE_FENCE_STATUS,
};

static int test_noreply_exec_loss_case(PFN_vkGetInstanceProcAddr gipa, int submit_err,
                                       enum noreply_wait_probe probe_mode, bool test_multi_zero)
{
	mvk_init();
	g_mvk.gpu_auto = 1;

	struct macnvd_cuda_device *cuda;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	int failed = 0;
	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	const VkPhysicalDeviceVulkan12Features vk12 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.timelineSemaphore = VK_TRUE,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &vk12,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkGetFenceStatus get_fence_status = (PFN_vkGetFenceStatus)gdpa(dev, "vkGetFenceStatus");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkQueueWaitIdle queue_wait_idle = (PFN_vkQueueWaitIdle)gdpa(dev, "vkQueueWaitIdle");
	PFN_vkDeviceWaitIdle device_wait_idle = (PFN_vkDeviceWaitIdle)gdpa(dev, "vkDeviceWaitIdle");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");
	assert(get_queue && create_fence && destroy_fence && wait_fences && get_fence_status &&
	       queue_submit && queue_wait_idle && device_wait_idle && destroy_dev);

	VkQueue queue = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &queue);
	assert(queue_wait_idle(queue) == VK_SUCCESS);

	const VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	if (test_multi_zero) {
		enum { MULTI_FENCE_COUNT = MACNV_VK_MAX_WAIT_ENTRIES + 4 };
		VkFence multi[MULTI_FENCE_COUNT];
		for (uint32_t i = 0; i < MULTI_FENCE_COUNT; i++)
			assert(create_fence(dev, &fci, NULL, &multi[i]) == VK_SUCCESS);
		const VkResult r_all = wait_fences(dev, MULTI_FENCE_COUNT, multi, VK_TRUE, 0);
		const VkResult r_any = wait_fences(dev, MULTI_FENCE_COUNT, multi, VK_FALSE, 0);
		if (r_all != VK_TIMEOUT || r_any != VK_TIMEOUT) {
			fprintf(stderr, "Zero-timeout >MAX_WAIT_ENTRIES wait failed: %d / %d\n",
			        r_all, r_any);
			failed = 1;
		}
		for (uint32_t i = 0; i < MULTI_FENCE_COUNT; i++)
			destroy_fence(dev, multi[i], NULL);
	}

	VkFence fence = VK_NULL_HANDLE;
	assert(create_fence(dev, &fci, NULL, &fence) == VK_SUCCESS);

	g_mvk.fail_submit = submit_err;
	const VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
	assert(queue_submit(queue, 1, &si, fence) == VK_SUCCESS);

	VkResult first = VK_SUCCESS;
	if (probe_mode == NOREPLY_PROBE_SHORT_WAIT)
		first = wait_fences(dev, 1, &fence, VK_TRUE, 100000ull);
	else if (probe_mode == NOREPLY_PROBE_ZERO_WAIT)
		first = wait_fences(dev, 1, &fence, VK_TRUE, 0);
	else
		first = get_fence_status(dev, fence);

	if (first != VK_ERROR_DEVICE_LOST) {
		fprintf(stderr, "Expected VK_ERROR_DEVICE_LOST for err=%d mode=%d, got %d\n",
		        submit_err, (int)probe_mode, first);
		failed = 1;
	}
	if (g_mvk.fail_submit != 0) {
		fprintf(stderr, "fail_submit=%d was not consumed by NOREPLY submit\n",
		        g_mvk.fail_submit);
		failed = 1;
	}

	const uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	const VkResult second_wait = wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull);
	const VkResult idle_q = queue_wait_idle(queue);
	const VkResult idle_d = device_wait_idle(dev);
	const uint64_t elapsed = clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0;
	if (second_wait != VK_ERROR_DEVICE_LOST || idle_q != VK_ERROR_DEVICE_LOST ||
	    idle_d != VK_ERROR_DEVICE_LOST || elapsed >= 500000000ull) {
		fprintf(stderr,
		        "Device loss not sticky (err=%d mode=%d): wait=%d q=%d d=%d dt=%llu ns\n",
		        submit_err, (int)probe_mode, second_wait, idle_q, idle_d,
		        (unsigned long long)elapsed);
		failed = 1;
	}

	destroy_fence(dev, fence, NULL);
	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);

	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after NOREPLY loss test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	return failed;
}

static int test_noreply_exec_device_loss(PFN_vkGetInstanceProcAddr gipa)
{
	const int errs[] = {-MACNV_LX_ENOSPC, -MACNV_LX_EIO};
	const enum noreply_wait_probe modes[] = {
		NOREPLY_PROBE_SHORT_WAIT,
		NOREPLY_PROBE_ZERO_WAIT,
		NOREPLY_PROBE_FENCE_STATUS,
	};
	int failed = 0;
	bool checked_multi = false;
	for (size_t i = 0; i < sizeof(errs) / sizeof(errs[0]); i++) {
		for (size_t j = 0; j < sizeof(modes) / sizeof(modes[0]); j++) {
			failed |= test_noreply_exec_loss_case(gipa, errs[i], modes[j],
			                                      !checked_multi);
			checked_multi = true;
		}
	}
	printf("NOREPLY VK_EXEC device loss offline: %s\n", failed ? "FAIL" : "PASS");
	return failed;
}

/* Verify that when bar_size_B == 0:
 *  - dev->images (TIC) and dev->samplers (TSC) allocate VRAM;
 *  - VkDescriptorPool stays in L2-cached GART so vkUpdateDescriptorSets needs no CE submit;
 *  - VkEvent (event_heap) maps via MACNV_VK_BO_GART_UNCACHED (VOL=1);
 *  - VkQueryPool allocates host-mapped uncached GART with zero GPU submits on host reset/readback;
 *  - command buffer upload chunks allocate VRAM shadow BOs and prepend upload copies cleanly. */
static int test_vram_descriptors_and_uncached_events(PFN_vkGetInstanceProcAddr gipa)
{
	mvk_init();
	g_mvk.gpu_auto = 1;

	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	int failed = 0;
	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
		(PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
			instance, "vkGetPhysicalDeviceMemoryProperties");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	/* Device init allocates dev->images (TIC) and dev->samplers (TSC) in VRAM
	 * (both pitch <= 1 MiB, sharing a pre-mapped 16 MiB pitch VRAM chunk; zero_page is
	 * host-mapped and falls back to GART when bar_size_B == 0). */
	if (g_mvk.live_vram < 1) {
		fprintf(stderr, "Expected >= 1 VRAM BO after device init (TIC/TSC), got %d\n",
		        g_mvk.live_vram);
		failed = 1;
	}

	PFN_vkCreateDescriptorSetLayout create_dsl =
		(PFN_vkCreateDescriptorSetLayout)gdpa(dev, "vkCreateDescriptorSetLayout");
	PFN_vkDestroyDescriptorSetLayout destroy_dsl =
		(PFN_vkDestroyDescriptorSetLayout)gdpa(dev, "vkDestroyDescriptorSetLayout");
	PFN_vkCreateDescriptorPool create_dp =
		(PFN_vkCreateDescriptorPool)gdpa(dev, "vkCreateDescriptorPool");
	PFN_vkDestroyDescriptorPool destroy_dp =
		(PFN_vkDestroyDescriptorPool)gdpa(dev, "vkDestroyDescriptorPool");
	PFN_vkAllocateDescriptorSets alloc_ds =
		(PFN_vkAllocateDescriptorSets)gdpa(dev, "vkAllocateDescriptorSets");
	PFN_vkUpdateDescriptorSets update_ds =
		(PFN_vkUpdateDescriptorSets)gdpa(dev, "vkUpdateDescriptorSets");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
	PFN_vkBindBufferMemory bind_buf = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
	PFN_vkCreateSampler create_sampler = (PFN_vkCreateSampler)gdpa(dev, "vkCreateSampler");
	PFN_vkDestroySampler destroy_sampler = (PFN_vkDestroySampler)gdpa(dev, "vkDestroySampler");
	PFN_vkCreateEvent create_event = (PFN_vkCreateEvent)gdpa(dev, "vkCreateEvent");
	PFN_vkDestroyEvent destroy_event = (PFN_vkDestroyEvent)gdpa(dev, "vkDestroyEvent");
	PFN_vkCreateQueryPool create_qp = (PFN_vkCreateQueryPool)gdpa(dev, "vkCreateQueryPool");
	PFN_vkDestroyQueryPool destroy_qp = (PFN_vkDestroyQueryPool)gdpa(dev, "vkDestroyQueryPool");
	PFN_vkResetQueryPool reset_qp = (PFN_vkResetQueryPool)gdpa(dev, "vkResetQueryPool");
	PFN_vkGetQueryPoolResults get_qp_results =
		(PFN_vkGetQueryPoolResults)gdpa(dev, "vkGetQueryPoolResults");
	PFN_vkCreateCommandPool create_cp =
		(PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
	PFN_vkDestroyCommandPool destroy_cp =
		(PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
	PFN_vkResetCommandPool reset_cp = (PFN_vkResetCommandPool)gdpa(dev, "vkResetCommandPool");
	PFN_vkAllocateCommandBuffers alloc_cb =
		(PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
	PFN_vkBeginCommandBuffer begin_cb =
		(PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
	PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
	PFN_vkCmdUpdateBuffer cmd_update_buf =
		(PFN_vkCmdUpdateBuffer)gdpa(dev, "vkCmdUpdateBuffer");
	PFN_vkCmdExecuteCommands cmd_exec_cmds =
		(PFN_vkCmdExecuteCommands)gdpa(dev, "vkCmdExecuteCommands");
	PFN_vkCmdWriteTimestamp cmd_write_ts =
		(PFN_vkCmdWriteTimestamp)gdpa(dev, "vkCmdWriteTimestamp");
	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkQueueWaitIdle queue_wait_idle = (PFN_vkQueueWaitIdle)gdpa(dev, "vkQueueWaitIdle");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");
	assert(create_dsl && destroy_dsl && create_dp && destroy_dp && alloc_ds && update_ds &&
	       create_buf && destroy_buf && alloc_mem && free_mem && bind_buf && create_sampler &&
	       destroy_sampler && create_event && destroy_event && create_qp && destroy_qp &&
	       reset_qp && get_qp_results && create_cp && destroy_cp && reset_cp && alloc_cb &&
	       begin_cb && end_cb && cmd_update_buf && cmd_exec_cmds && cmd_write_ts && get_queue &&
	       queue_submit && queue_wait_idle && destroy_dev);

	/* VkDescriptorPool uses isolated mirrored Upload GART chunks (16 MiB, 128 KiB scan blocks)
	 * so frequent vkUpdateDescriptorSets writes need no CE upload-queue submits while MME and
	 * shader descriptor reads hit VRAM instead of PCIe. */
	const int vram_before_dp = g_mvk.live_vram;
	VkDescriptorPoolSize dps = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                            .descriptorCount = 8};
	VkDescriptorPoolCreateInfo dpci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 4,
		.poolSizeCount = 1,
		.pPoolSizes = &dps,
	};
	VkDescriptorPool dp = VK_NULL_HANDLE;
	assert(create_dp(dev, &dpci, NULL, &dp) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_dp + 1) {
		fprintf(stderr,
		        "VkDescriptorPool should allocate one mirrored RO chunk (vram %d->%d)\n",
		        vram_before_dp, g_mvk.live_vram);
		failed = 1;
	}

	/* Allocate two sets, update one with sparse non-contiguous writes, and copy into the
	 * second. Avoid nested array-of-struct initializers so clang-format agrees across
	 * versions. */
	VkDescriptorSetLayoutBinding bindings[3];
	memset(bindings, 0, sizeof(bindings));
	for (uint32_t i = 0; i < 3; i++) {
		bindings[i].binding = i;
		bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		bindings[i].descriptorCount = 1;
		bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	}
	VkDescriptorSetLayoutCreateInfo dslci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 3,
		.pBindings = bindings,
	};
	VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
	assert(create_dsl(dev, &dslci, NULL, &dsl) == VK_SUCCESS);

	VkDescriptorSetLayout layouts[2] = {dsl, dsl};
	VkDescriptorSet sets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	VkDescriptorSetAllocateInfo dsai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = dp,
		.descriptorSetCount = 2,
		.pSetLayouts = layouts,
	};
	assert(alloc_ds(dev, &dsai, sets) == VK_SUCCESS);

	VkPhysicalDeviceMemoryProperties mp;
	get_mem_props(pdev, &mp);
	uint32_t gart_type = UINT32_MAX;
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
		if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
			gart_type = i;
			break;
		}
	}
	assert(gart_type != UINT32_MAX);

	VkBuffer buf = VK_NULL_HANDLE;
	VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                          .size = 4096,
	                          .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
	assert(create_buf(dev, &bci, NULL, &buf) == VK_SUCCESS);
	VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                            .allocationSize = 4096,
	                            .memoryTypeIndex = gart_type};
	VkDeviceMemory bmem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &mai, NULL, &bmem) == VK_SUCCESS);
	assert(bind_buf(dev, buf, bmem, 0) == VK_SUCCESS);

	VkDescriptorBufferInfo dbi = {.buffer = buf, .offset = 0, .range = 4096};
	VkWriteDescriptorSet writes[2];
	memset(writes, 0, sizeof(writes));
	writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[0].dstSet = sets[0];
	writes[0].dstBinding = 0;
	writes[0].descriptorCount = 1;
	writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writes[0].pBufferInfo = &dbi;
	writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	writes[1].dstSet = sets[0];
	writes[1].dstBinding = 2;
	writes[1].descriptorCount = 1;
	writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	writes[1].pBufferInfo = &dbi;
	VkCopyDescriptorSet copy = {
		.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
		.srcSet = sets[0],
		.srcBinding = 0,
		.dstSet = sets[1],
		.dstBinding = 0,
		.descriptorCount = 1,
	};
	const int submits_before_ds = g_mvk.submits;
	update_ds(dev, 2, writes, 1, &copy);
	if (g_mvk.submits != submits_before_ds) {
		fprintf(stderr, "vkUpdateDescriptorSets unexpectedly triggered %d GPU submit(s)\n",
		        g_mvk.submits - submits_before_ds);
		failed = 1;
	}

	/* Sampler creation/destruction exercises VRAM TSC table upload + clear. */
	VkSamplerCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
	VkSampler sampler = VK_NULL_HANDLE;
	assert(create_sampler(dev, &sci, NULL, &sampler) == VK_SUCCESS);
	destroy_sampler(dev, sampler, NULL);

	/* VkEvent must map via MACNV_VK_BO_GART_UNCACHED (VOL=1). When MIRROR_SYNC is active,
	 * device init already pre-maps a 1 MiB uncached chunk for mirror_gpu_write_flag (+ its
	 * fixed alias VA), so event_heap reuses that mapped VOL=1 chunk without a new map_gart
	 * RPC or any VRAM / cached-GART chunk allocation. */
	const int vram_before_ev = g_mvk.live_vram;
	const int gart_before_ev = g_mvk.live_gart;
	const int uncached_before_ev = g_mvk.map_gart_uncached_count;
	VkEventCreateInfo eci = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
	VkEvent ev = VK_NULL_HANDLE;
	assert(create_event(dev, &eci, NULL, &ev) == VK_SUCCESS);
	if (g_mvk.map_gart_uncached_count == 0 || g_mvk.live_vram != vram_before_ev ||
	    g_mvk.live_gart != gart_before_ev ||
	    (uncached_before_ev == 0 && g_mvk.map_gart_uncached_count <= uncached_before_ev)) {
		fprintf(stderr,
		        "Expected uncached GART mapping for VkEvent (unc=%d->%d "
		        "vram=%d->%d gart=%d->%d)\n",
		        uncached_before_ev, g_mvk.map_gart_uncached_count, vram_before_ev,
		        g_mvk.live_vram, gart_before_ev, g_mvk.live_gart);
		failed = 1;
	}

	/* VkQueryPool must allocate in host-mapped uncached GART when bar_size_B == 0 so
	 * host create(RESET_BIT), vkResetQueryPool, and vkGetQueryPoolResults perform zero
	 * GPU submits (avoiding blocking copy-engine round-trips in DXVK/DX11). */
	VkDevice dev2 = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev2) == VK_SUCCESS);
	/* Verify VK_EXT_memory_budget succeeds while a VkDevice is open. */
	usleep(2000);
	const uint64_t active_budget = vram_budget(gipa, instance, pdev);
	if (active_budget == 0) {
		fprintf(stderr, "Expected non-zero VRAM budget with an open VkDevice\n");
		failed = 1;
	}
	const int vram_before_qp = g_mvk.live_vram;
	const int submits_before_qp = g_mvk.submits;
	VkQueryPoolCreateInfo qpci = {
		.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
		.queryType = VK_QUERY_TYPE_TIMESTAMP,
		.queryCount = 4,
	};
	VkQueryPool qp = VK_NULL_HANDLE;
	assert(create_qp(dev2, &qpci, NULL, &qp) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_qp) {
		fprintf(stderr, "Unexpected VRAM allocation for VkQueryPool (vram %d -> %d)\n",
		        vram_before_qp, g_mvk.live_vram);
		failed = 1;
	}
	reset_qp(dev2, qp, 0, 4);
	uint64_t qres[4] = {0};
	if (get_qp_results(dev2, qp, 0, 0, sizeof(qres), qres, sizeof(uint64_t),
	                   VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
		fprintf(stderr, "Expected VK_SUCCESS for zero-count vkGetQueryPoolResults\n");
		failed = 1;
	}
	VkResult qr = get_qp_results(dev2, qp, 0, 4, sizeof(qres), qres, sizeof(uint64_t),
	                             VK_QUERY_RESULT_64_BIT);
	if (qr != VK_NOT_READY) {
		fprintf(stderr, "Expected VK_NOT_READY for unexecuted query pool, got %d\n", qr);
		failed = 1;
	}
	if (g_mvk.submits != submits_before_qp) {
		fprintf(stderr, "Expected 0 GPU submits for timestamp query host ops, got %d\n",
		        g_mvk.submits - submits_before_qp);
		failed = 1;
	}

	/* Also verify VK_QUERY_TYPE_OCCLUSION (SEPARATE layout) with
	 * VK_QUERY_POOL_CREATE_RESET_BIT_KHR: uncached GART allocation, zero GPU submits on
	 * create/reset/readback, and VK_NOT_READY readback. */
	const int vram_before_occ = g_mvk.live_vram;
	const int submits_before_occ = g_mvk.submits;
	VkQueryPoolCreateInfo occ_qpci = {
		.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
		.flags = VK_QUERY_POOL_CREATE_RESET_BIT_KHR,
		.queryType = VK_QUERY_TYPE_OCCLUSION,
		.queryCount = 4,
	};
	VkQueryPool occ_qp = VK_NULL_HANDLE;
	assert(create_qp(dev2, &occ_qpci, NULL, &occ_qp) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_occ) {
		fprintf(stderr, "Unexpected VRAM allocation for occlusion VkQueryPool (%d -> %d)\n",
		        vram_before_occ, g_mvk.live_vram);
		failed = 1;
	}
	reset_qp(dev2, occ_qp, 0, 4);
	VkResult occ_qr = get_qp_results(dev2, occ_qp, 0, 4, sizeof(qres), qres, sizeof(uint64_t),
	                                 VK_QUERY_RESULT_64_BIT);
	if (occ_qr != VK_NOT_READY) {
		fprintf(stderr, "Expected VK_NOT_READY for unexecuted occlusion pool, got %d\n",
		        occ_qr);
		failed = 1;
	}
	if (g_mvk.submits != submits_before_occ) {
		fprintf(stderr,
		        "Expected 0 GPU submits for host occlusion query pool ops, got %d\n",
		        g_mvk.submits - submits_before_occ);
		failed = 1;
	}

	/* Also verify pipeline statistics query pool with pipelineStatistics == 0. */
	const int submits_before_stat0 = g_mvk.submits;
	VkQueryPoolCreateInfo stat0_qpci = {
		.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
		.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
		.queryCount = 2,
		.pipelineStatistics = 0,
	};
	VkQueryPool stat0_qp = VK_NULL_HANDLE;
	assert(create_qp(dev2, &stat0_qpci, NULL, &stat0_qp) == VK_SUCCESS);
	reset_qp(dev2, stat0_qp, 0, 2);
	VkResult stat0_qr =
		get_qp_results(dev2, stat0_qp, 0, 2, sizeof(qres), qres, sizeof(uint64_t),
	                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
	if (stat0_qr != VK_NOT_READY) {
		fprintf(stderr, "Expected VK_NOT_READY for 0-stat pipeline query pool, got %d\n",
		        stat0_qr);
		failed = 1;
	}
	if (g_mvk.submits != submits_before_stat0) {
		fprintf(stderr, "Expected 0 GPU submits for 0-stat pipeline query pool, got %d\n",
		        g_mvk.submits - submits_before_stat0);
		failed = 1;
	}

	/* Command buffer upload chunks allocate a VRAM shadow BO when bar_size_B == 0 and
	 * prepend an NV90B5 copy preamble in vkEndCommandBuffer. */
	VkCommandPoolCreateInfo cpci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = 0,
	};
	VkCommandPool cp = VK_NULL_HANDLE;
	assert(create_cp(dev, &cpci, NULL, &cp) == VK_SUCCESS);
	VkCommandBufferAllocateInfo cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	VkCommandBuffer cb = VK_NULL_HANDLE;
	assert(alloc_cb(dev, &cbai, &cb) == VK_SUCCESS);
	VkCommandPool sec_cp = VK_NULL_HANDLE;
	assert(create_cp(dev, &cpci, NULL, &sec_cp) == VK_SUCCESS);
	VkCommandBufferAllocateInfo sec_cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = sec_cp,
		.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
		.commandBufferCount = 1,
	};
	VkCommandBuffer sec_cb = VK_NULL_HANDLE;
	assert(alloc_cb(dev, &sec_cbai, &sec_cb) == VK_SUCCESS);
	VkCommandBufferBeginInfo cbbi = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	};
	VkQueue q = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &q);
	VkSubmitInfo empty_si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
	assert(queue_submit(q, 1, &empty_si, VK_NULL_HANDLE) == VK_SUCCESS);
	assert(queue_wait_idle(q) == VK_SUCCESS);

	uint32_t payload[1024];
	memset(payload, 0x5a, sizeof(payload));
	const int vram_before_cb = g_mvk.live_vram;
	assert(begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_update_buf(cb, buf, 0, sizeof(payload), payload);
	assert(end_cb(cb) == VK_SUCCESS);
	/* 64 KiB cmd->upload VRAM shadow suballocates from the existing 16 MiB pitch VRAM chunk. */
	if (g_mvk.live_vram != vram_before_cb) {
		fprintf(stderr, "Expected cmd->upload VRAM shadow to reuse VRAM chunk (%d -> %d)\n",
		        vram_before_cb, g_mvk.live_vram);
		failed = 1;
	}
	atomic_store(&last_exec_npushes, 0);
	atomic_store(&last_exec_last_push_bytes, 0);
	VkSubmitInfo pri_si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cb,
	};
	assert(queue_submit(q, 1, &pri_si, VK_NULL_HANDLE) == VK_SUCCESS);
	assert(queue_wait_idle(q) == VK_SUCCESS);
	/* Hoisted submit-level VRAM copy preamble (0) + primary body (1). */
	if (atomic_load(&last_exec_npushes) != 2u ||
	    atomic_load(&last_exec_last_push_bytes) == 0u) {
		fprintf(stderr, "Primary CB upload preamble mismatch: npushes=%u last_sz=%u\n",
		        atomic_load(&last_exec_npushes), atomic_load(&last_exec_last_push_bytes));
		failed = 1;
	}
	assert(reset_cp(dev, cp, 0) == VK_SUCCESS);

	/* Secondary command buffer cmd->upload executed via vkCmdExecuteCommands: verify VRAM
	 * shadow suballocation, subchannel/last_hdr_dw preservation across the copy preamble, and
	 * primary submission with a trailing timestamp write. */
	VkQueryPool dev_ts_qp = VK_NULL_HANDLE;
	assert(create_qp(dev, &qpci, NULL, &dev_ts_qp) == VK_SUCCESS);
	VkCommandBufferInheritanceInfo sec_inh = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
	};
	VkCommandBufferBeginInfo sec_cbbi = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.pInheritanceInfo = &sec_inh,
	};
	const int vram_before_sec = g_mvk.live_vram;
	assert(begin_cb(sec_cb, &sec_cbbi) == VK_SUCCESS);
	cmd_update_buf(sec_cb, buf, 0, sizeof(payload), payload);
	assert(end_cb(sec_cb) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_sec) {
		fprintf(stderr,
		        "Expected secondary cmd->upload VRAM shadow to reuse VRAM chunk (%d -> "
		        "%d)\n",
		        vram_before_sec, g_mvk.live_vram);
		failed = 1;
	}
	assert(begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_exec_cmds(cb, 1, &sec_cb);
	cmd_write_ts(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, dev_ts_qp, 0);
	assert(end_cb(cb) == VK_SUCCESS);
	atomic_store(&last_exec_npushes, 0);
	atomic_store(&last_exec_last_push_bytes, 0);
	VkSubmitInfo cb_si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cb,
	};
	assert(queue_submit(q, 1, &cb_si, VK_NULL_HANDLE) == VK_SUCCESS);
	assert(queue_wait_idle(q) == VK_SUCCESS);
	/* Hoisted submit-level VRAM copy preamble (0), primary begin (1), secondary body (2), and
	 * trailing primary timestamp (3). */
	const uint32_t exec_npushes = atomic_load(&last_exec_npushes);
	const uint32_t exec_last_sz = atomic_load(&last_exec_last_push_bytes);
	if (exec_npushes != 4u || exec_last_sz == 0u) {
		fprintf(stderr, "Secondary CB upload/exec push mismatch: npushes=%u last_sz=%u\n",
		        exec_npushes, exec_last_sz);
		failed = 1;
	}
	assert(reset_cp(dev, cp, 0) == VK_SUCCESS);
	assert(begin_cb(cb, &cbbi) == VK_SUCCESS);
	assert(end_cb(cb) == VK_SUCCESS);
	destroy_cp(dev, sec_cp, NULL);
	destroy_cp(dev, cp, NULL);
	destroy_qp(dev, dev_ts_qp, NULL);

	destroy_qp(dev2, stat0_qp, NULL);
	destroy_qp(dev2, occ_qp, NULL);
	destroy_qp(dev2, qp, NULL);
	destroy_dev(dev2, NULL);
	destroy_event(dev, ev, NULL);
	destroy_dp(dev, dp, NULL);
	destroy_dsl(dev, dsl, NULL);
	destroy_buf(dev, buf, NULL);
	free_mem(dev, bmem, NULL);
	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);

	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after VRAM descriptor test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	printf("VRAM descriptors & uncached events/queries offline: %s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

struct wsi_mem_alloc_info_mesa_test {
	VkStructureType sType;
	const void *pNext;
	bool implicit_sync;
};

static uint32_t query_ssbo_align(PFN_vkGetInstanceProcAddr gipa, const char *engine_name)
{
	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .pApplicationName = "test_macnv_nvk_offline",
	                               .pEngineName = engine_name,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance inst = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &inst) == VK_SUCCESS);
	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(inst, "vkEnumeratePhysicalDevices");
	PFN_vkGetPhysicalDeviceProperties get_props =
		(PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
	PFN_vkDestroyInstance destroy_inst = (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");
	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(inst, &pcount, &pdev) == VK_SUCCESS && pcount == 1);
	VkPhysicalDeviceProperties props;
	get_props(pdev, &props);
	destroy_inst(inst, NULL);
	return (uint32_t)props.limits.minStorageBufferOffsetAlignment;
}

/* Verify Vulkan memory/submit optimizations and relocatable drirc lookup:
 *  - 2 MiB VRAM VA co-alignment for >= 2 MiB allocations;
 *  - VOL=1 uncached GART for host-visible WSI presentation staging buffers;
 *  - Hoisted submit-level vram_copies batching, >= 4 KiB VRAM pushbuffer promotion (including
 *    promoted secondary CBs), PBDMA no_prefetch on the first push after the preamble, and
 *    folded push_stream timeline signal (single VK_EXEC RPC per submit);
 *  - Relocatable drirc.d lookup via dladdr() for engine="vkd3d" (nvk_ssbo_align_4b=true) while
 *    still honoring explicit DRIRC_CONFIGDIR overrides. */
static int test_vram_pushbuf_huge_va_wsi_and_drirc(PFN_vkGetInstanceProcAddr gipa)
{
	mvk_init();
	g_mvk.gpu_auto = 1;

	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	int failed = 0;

	/* 1. Relocatable drirc.d lookup (engine="vkd3d" -> minStorageBufferOffsetAlignment == 4)
	 * and DRIRC_CONFIGDIR override precedence. */
	const char *prev_drirc = getenv("DRIRC_CONFIGDIR");
	char *saved_drirc = prev_drirc ? strdup(prev_drirc) : NULL;
	unsetenv("DRIRC_CONFIGDIR");
	const uint32_t vkd3d_align = query_ssbo_align(gipa, "vkd3d");
	const uint32_t other_align = query_ssbo_align(gipa, "macnv-test");
	setenv("DRIRC_CONFIGDIR", "/nonexistent", 1);
	const uint32_t override_align = query_ssbo_align(gipa, "vkd3d");
	if (saved_drirc) {
		setenv("DRIRC_CONFIGDIR", saved_drirc, 1);
		free(saved_drirc);
	} else {
		unsetenv("DRIRC_CONFIGDIR");
	}
	if (vkd3d_align != 4u || other_align != 16u || override_align != 16u) {
		fprintf(stderr,
		        "Relocatable drirc.d mismatch: vkd3d=%u (want 4) other=%u (want 16) "
		        "override=%u (want 16)\n",
		        vkd3d_align, other_align, override_align);
		failed = 1;
	}

	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
		(PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
			instance, "vkGetPhysicalDeviceMemoryProperties");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	const VkPhysicalDeviceVulkan12Features vk12 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.bufferDeviceAddress = VK_TRUE,
		.timelineSemaphore = VK_TRUE,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &vk12,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
	PFN_vkBindBufferMemory bind_buf = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
	PFN_vkGetBufferDeviceAddress get_bda =
		(PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddress");
	PFN_vkCreateCommandPool create_cp =
		(PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
	PFN_vkDestroyCommandPool destroy_cp =
		(PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
	PFN_vkAllocateCommandBuffers alloc_cb =
		(PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
	PFN_vkBeginCommandBuffer begin_cb =
		(PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
	PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
	PFN_vkCmdUpdateBuffer cmd_update_buf =
		(PFN_vkCmdUpdateBuffer)gdpa(dev, "vkCmdUpdateBuffer");
	PFN_vkCmdFillBuffer cmd_fill_buf = (PFN_vkCmdFillBuffer)gdpa(dev, "vkCmdFillBuffer");
	PFN_vkCmdExecuteCommands cmd_exec_cmds =
		(PFN_vkCmdExecuteCommands)gdpa(dev, "vkCmdExecuteCommands");
	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkResetFences reset_fences = (PFN_vkResetFences)gdpa(dev, "vkResetFences");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkQueueWaitIdle queue_wait_idle = (PFN_vkQueueWaitIdle)gdpa(dev, "vkQueueWaitIdle");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");
	assert(alloc_mem && free_mem && create_buf && destroy_buf && bind_buf && get_bda &&
	       create_cp && destroy_cp && alloc_cb && begin_cb && end_cb && cmd_update_buf &&
	       cmd_fill_buf && cmd_exec_cmds && get_queue && create_fence && destroy_fence &&
	       reset_fences && wait_fences && queue_submit && queue_wait_idle && destroy_dev);

	VkPhysicalDeviceMemoryProperties mp;
	get_mem_props(pdev, &mp);
	uint32_t vram_type = UINT32_MAX;
	uint32_t gart_type = UINT32_MAX;
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
		if (vram_type == UINT32_MAX &&
		    (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
			vram_type = i;
		if (gart_type == UINT32_MAX &&
		    !(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
		    (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
			gart_type = i;
	}
	assert(vram_type != UINT32_MAX && gart_type != UINT32_MAX);

	/* 2. >= 2 MiB VRAM allocation receives a 2 MiB-aligned GPU VA. */
	const VkMemoryAllocateFlagsInfo bda_flags = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	const VkMemoryAllocateInfo vram_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_flags,
		.allocationSize = 2ull << 20,
		.memoryTypeIndex = vram_type,
	};
	VkDeviceMemory vram_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &vram_ai, NULL, &vram_mem) == VK_SUCCESS);
	const VkBufferCreateInfo vram_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 2ull << 20,
		.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkBuffer vram_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &vram_bci, NULL, &vram_buf) == VK_SUCCESS);
	assert(bind_buf(dev, vram_buf, vram_mem, 0) == VK_SUCCESS);
	const VkBufferDeviceAddressInfo bdai = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
		.buffer = vram_buf,
	};
	const VkDeviceAddress vram_va = get_bda(dev, &bdai);
	if (vram_va == 0 || (vram_va & ((2ull << 20) - 1)) != 0) {
		fprintf(stderr, "2 MiB VRAM allocation VA %#llx is not 2 MiB aligned\n",
		        (unsigned long long)vram_va);
		failed = 1;
	}

	/* 3. Host-visible WSI presentation staging buffer maps as VOL=1 uncached GART
	 * with 2 MiB VA alignment for >= 2 MiB chunks, while DEVICE_LOCAL + WSI stays VRAM
	 * and ordinary host-visible allocations remain L2-cached GART (with 2 MiB VA
	 * alignment for >= 2 MiB chunks). */
	const int vram_before_wsi = g_mvk.live_vram;
	const int gart_before_wsi = g_mvk.live_gart;
	const int unc_before = g_mvk.map_gart_uncached_count;
	const struct wsi_mem_alloc_info_mesa_test wsi_ai = {
		.sType =
			(VkStructureType)1000001003, /* VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA */
		.pNext = NULL,
		.implicit_sync = false,
	};
	const VkMemoryAllocateInfo vram_wsi_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &wsi_ai,
		.allocationSize = 65536,
		.memoryTypeIndex = vram_type,
	};
	VkDeviceMemory vram_wsi_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &vram_wsi_ai, NULL, &vram_wsi_mem) == VK_SUCCESS);
	/* 64 KiB DEVICE_LOCAL + WSI stays in the 16 MiB pitch VRAM chunk (never uncached GART). */
	if (g_mvk.live_vram != vram_before_wsi || g_mvk.live_gart != gart_before_wsi ||
	    g_mvk.map_gart_uncached_count != unc_before) {
		fprintf(stderr,
		        "DEVICE_LOCAL + WSI_MEMORY_ALLOCATE_INFO_MESA mismatch: "
		        "vram=%d->%d gart=%d->%d unc=%d->%d\n",
		        vram_before_wsi, g_mvk.live_vram, gart_before_wsi, g_mvk.live_gart,
		        unc_before, g_mvk.map_gart_uncached_count);
		failed = 1;
	}
	free_mem(dev, vram_wsi_mem, NULL);

	const VkMemoryAllocateInfo unc_small_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &wsi_ai,
		.allocationSize = 65536,
		.memoryTypeIndex = gart_type,
	};
	VkDeviceMemory unc_small_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &unc_small_ai, NULL, &unc_small_mem) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_wsi ||
	    (unc_before > 0 && g_mvk.live_gart != gart_before_wsi)) {
		fprintf(stderr,
		        "64 KiB WSI staging did not reuse uncached VOL=1 chunk (vram=%d->%d "
		        "gart=%d->%d)\n",
		        vram_before_wsi, g_mvk.live_vram, gart_before_wsi, g_mvk.live_gart);
		failed = 1;
	}

	const VkMemoryAllocateFlagsInfo gart_bda_wsi_flags = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.pNext = &wsi_ai,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	const VkMemoryAllocateInfo gart_wsi_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &gart_bda_wsi_flags,
		.allocationSize = 2ull << 20,
		.memoryTypeIndex = gart_type,
	};
	VkDeviceMemory wsi_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &gart_wsi_ai, NULL, &wsi_mem) == VK_SUCCESS);
	const VkBufferCreateInfo gart_wsi_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 2ull << 20,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkBuffer wsi_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &gart_wsi_bci, NULL, &wsi_buf) == VK_SUCCESS);
	assert(bind_buf(dev, wsi_buf, wsi_mem, 0) == VK_SUCCESS);
	const VkBufferDeviceAddressInfo wsi_bdai = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
		.buffer = wsi_buf,
	};
	const VkDeviceAddress wsi_va = get_bda(dev, &wsi_bdai);
	if (wsi_va == 0 || (wsi_va & ((2ull << 20) - 1)) != 0) {
		fprintf(stderr, "2 MiB WSI GART allocation VA %#llx is not 2 MiB aligned\n",
		        (unsigned long long)wsi_va);
		failed = 1;
	}
	const int unc_after_wsi = g_mvk.map_gart_uncached_count;

	const VkMemoryAllocateInfo gart_reg_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = 65536,
		.memoryTypeIndex = gart_type,
	};
	VkDeviceMemory reg_gart_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &gart_reg_ai, NULL, &reg_gart_mem) == VK_SUCCESS);
	const VkMemoryAllocateInfo gart_big_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_flags,
		.allocationSize = 18ull << 20,
		.memoryTypeIndex = gart_type,
	};
	VkDeviceMemory big_gart_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &gart_big_ai, NULL, &big_gart_mem) == VK_SUCCESS);
	const VkBufferCreateInfo big_gart_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 18ull << 20,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkBuffer big_gart_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &big_gart_bci, NULL, &big_gart_buf) == VK_SUCCESS);
	assert(bind_buf(dev, big_gart_buf, big_gart_mem, 0) == VK_SUCCESS);
	const VkBufferDeviceAddressInfo big_gart_bdai = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
		.buffer = big_gart_buf,
	};
	const VkDeviceAddress big_gart_va = get_bda(dev, &big_gart_bdai);
	if (big_gart_va == 0 || (big_gart_va & ((2ull << 20) - 1)) != 0) {
		fprintf(stderr, "18 MiB cached GART allocation VA %#llx is not 2 MiB aligned\n",
		        (unsigned long long)big_gart_va);
		failed = 1;
	}
	const int expected_wsi_maps = unc_before > 0 ? 1 : 2;
	if (unc_after_wsi != unc_before + expected_wsi_maps ||
	    g_mvk.map_gart_uncached_count != unc_after_wsi) {
		fprintf(stderr, "WSI uncached GART mismatch: before=%d after_wsi=%d after_reg=%d\n",
		        unc_before, unc_after_wsi, g_mvk.map_gart_uncached_count);
		failed = 1;
	}
	destroy_buf(dev, big_gart_buf, NULL);
	free_mem(dev, big_gart_mem, NULL);
	free_mem(dev, reg_gart_mem, NULL);
	destroy_buf(dev, wsi_buf, NULL);
	free_mem(dev, wsi_mem, NULL);
	free_mem(dev, unc_small_mem, NULL);

	/* 4. Hoisted submit-level vram_copies + >= 4 KiB VRAM pushbuffer promotion (primary +
	 * secondary CB) + no_prefetch + folded push_stream.sync into submit->signals. */
	const VkCommandPoolCreateInfo cpci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = 0,
	};
	VkCommandPool cp = VK_NULL_HANDLE;
	VkCommandPool sec_cp = VK_NULL_HANDLE;
	assert(create_cp(dev, &cpci, NULL, &cp) == VK_SUCCESS);
	assert(create_cp(dev, &cpci, NULL, &sec_cp) == VK_SUCCESS);
	VkCommandBuffer cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	const VkCommandBufferAllocateInfo cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 2,
	};
	assert(alloc_cb(dev, &cbai, cbs) == VK_SUCCESS);
	VkCommandBuffer sec_cb = VK_NULL_HANDLE;
	const VkCommandBufferAllocateInfo sec_cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = sec_cp,
		.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
		.commandBufferCount = 1,
	};
	assert(alloc_cb(dev, &sec_cbai, &sec_cb) == VK_SUCCESS);

	const VkCommandBufferBeginInfo cbbi = {.sType =
	                                               VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	const VkCommandBufferInheritanceInfo inh = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
	};
	const VkCommandBufferBeginInfo sec_cbbi = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.pInheritanceInfo = &inh,
	};
	uint32_t small_data[1024];
	memset(small_data, 0x3c, sizeof(small_data));

	/* Warm up queue state (TIC/TSC/SLM and dev->upload) with a minimal CB submit so the
	 * measured submit below isolates our hoisted preamble + folded push_stream signal. */
	VkQueue q = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &q);
	assert(begin_cb(cbs[0], &cbbi) == VK_SUCCESS);
	assert(end_cb(cbs[0]) == VK_SUCCESS);
	const VkSubmitInfo warm_si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cbs[0],
	};
	assert(queue_submit(q, 1, &warm_si, VK_NULL_HANDLE) == VK_SUCCESS);
	assert(queue_wait_idle(q) == VK_SUCCESS);

	/* Small CB (< 4 KiB pushbuffer) with upload: upload shadow suballocates from the existing
	 * 16 MiB pitch VRAM chunk (no new daemon VRAM BO). */
	const int vram_before_small = g_mvk.live_vram;
	assert(begin_cb(cbs[0], &cbbi) == VK_SUCCESS);
	cmd_update_buf(cbs[0], vram_buf, 0, sizeof(small_data), small_data);
	assert(end_cb(cbs[0]) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_small) {
		fprintf(stderr, "Expected small CB upload shadow to reuse VRAM chunk (%d -> %d)\n",
		        vram_before_small, g_mvk.live_vram);
		failed = 1;
	}
	/* The upload shadow must actually be a VRAM copy: submitting the CB alone emits a hoisted
	 * VRAM copy preamble (push 0) ahead of the CB body (push 1). */
	atomic_store(&last_exec_npushes, 0);
	const VkSubmitInfo small_si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cbs[0],
	};
	assert(queue_submit(q, 1, &small_si, VK_NULL_HANDLE) == VK_SUCCESS);
	assert(queue_wait_idle(q) == VK_SUCCESS);
	if (atomic_load(&last_exec_npushes) != 2u) {
		fprintf(stderr,
		        "Small CB upload shadow was not a VRAM copy: npushes=%u (want 2: preamble "
		        "+ "
		        "body)\n",
		        atomic_load(&last_exec_npushes));
		failed = 1;
	}

	/* Large secondary CB (>= 4 KiB pushbuffer): promotes pushbuf to VRAM (suballocated from
	 * the 16 MiB pitch VRAM chunk; promotion verified by NO_PREFETCH + preamble below). */
	const int vram_before_sec = g_mvk.live_vram;
	assert(begin_cb(sec_cb, &sec_cbbi) == VK_SUCCESS);
	for (uint32_t i = 0; i < 400; i++)
		cmd_fill_buf(sec_cb, vram_buf, (VkDeviceSize)i * 16u, 16u, i);
	assert(end_cb(sec_cb) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_sec) {
		fprintf(stderr,
		        "Expected >= 4 KiB secondary CB pushbuf shadow to reuse VRAM chunk (%d -> "
		        "%d)\n",
		        vram_before_sec, g_mvk.live_vram);
		failed = 1;
	}

	/* Large primary CB (>= 4 KiB pushbuffer) executing promoted secondary CB + upload. */
	const int vram_before_big = g_mvk.live_vram;
	assert(begin_cb(cbs[1], &cbbi) == VK_SUCCESS);
	for (uint32_t i = 0; i < 400; i++)
		cmd_fill_buf(cbs[1], vram_buf, (VkDeviceSize)(i + 512) * 16u, 16u, i);
	cmd_exec_cmds(cbs[1], 1, &sec_cb);
	cmd_update_buf(cbs[1], vram_buf, 65536, sizeof(small_data), small_data);
	assert(end_cb(cbs[1]) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_big) {
		fprintf(stderr,
		        "Expected >= 4 KiB primary CB pushbuf shadow to reuse VRAM chunk (%d -> "
		        "%d)\n",
		        vram_before_big, g_mvk.live_vram);
		failed = 1;
	}

	const VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	VkFence fence = VK_NULL_HANDLE;
	assert(create_fence(dev, &fci, NULL, &fence) == VK_SUCCESS);

	const VkSubmitInfo si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 2,
		.pCommandBuffers = cbs,
	};
	/* First submit flushes any lazy meta/upload state; second submit exercises steady-state
	 * re-submission with a single folded VK_EXEC RPC. */
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);

	atomic_store(&last_exec_npushes, 0);
	atomic_store(&last_exec_push1_flags, 0);
	atomic_store(&last_exec_nsignals, 0);
	atomic_store(&last_exec_bad_push_va, 0);
	const int submits_before = g_mvk.submits;
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const int submits_delta = g_mvk.submits - submits_before;
	const uint32_t push1_flags = atomic_load(&last_exec_push1_flags);
	const uint32_t nsignals = atomic_load(&last_exec_nsignals);
	const uint32_t bad_va = atomic_load(&last_exec_bad_push_va);
	if (submits_delta != 1 || !(push1_flags & MACNV_VK_PUSH_NO_PREFETCH) || nsignals < 3u ||
	    bad_va != 0u) {
		fprintf(stderr,
		        "VRAM pushbuf submit mismatch: submits_delta=%d (want 1) push1_flags=%#x "
		        "(want NO_PREFETCH) nsignals=%u (want >=3) bad_va=%u (want 0)\n",
		        submits_delta, push1_flags, nsignals, bad_va);
		failed = 1;
	}

	/* 5. Multi-batch > 1024 vram_copies submit: execute one secondary CB carrying 32 x 64 KiB
	 * uploads 33 times (1,056 upload copies) alongside a >= 4 KiB primary pushbuffer so
	 * nvk_queue_submit_vram_copies() splits the preamble into 2 batches (1024 + remaining)
	 * while folding everything into one MACNV_OP_VK_EXEC RPC. */
	VkCommandPool mb_cp = VK_NULL_HANDLE;
	assert(create_cp(dev, &cpci, NULL, &mb_cp) == VK_SUCCESS);
	VkCommandBuffer mb_prim_cb = VK_NULL_HANDLE;
	const VkCommandBufferAllocateInfo mb_prim_cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = mb_cp,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	assert(alloc_cb(dev, &mb_prim_cbai, &mb_prim_cb) == VK_SUCCESS);
	VkCommandBuffer mb_sec_cb = VK_NULL_HANDLE;
	const VkCommandBufferAllocateInfo mb_sec_cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = mb_cp,
		.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
		.commandBufferCount = 1,
	};
	assert(alloc_cb(dev, &mb_sec_cbai, &mb_sec_cb) == VK_SUCCESS);
	uint32_t *chunk64k = malloc(65536u);
	assert(chunk64k != NULL);
	memset(chunk64k, 0x5a, 65536u);
	assert(begin_cb(mb_sec_cb, &sec_cbbi) == VK_SUCCESS);
	for (uint32_t i = 0; i < 32u; i++)
		cmd_update_buf(mb_sec_cb, vram_buf, (VkDeviceSize)i * 65536u, 65536u, chunk64k);
	assert(end_cb(mb_sec_cb) == VK_SUCCESS);
	free(chunk64k);

	assert(begin_cb(mb_prim_cb, &cbbi) == VK_SUCCESS);
	for (uint32_t i = 0; i < 400u; i++)
		cmd_fill_buf(mb_prim_cb, vram_buf, (VkDeviceSize)i * 16u, 16u, i);
	for (uint32_t i = 0; i < 33u; i++)
		cmd_exec_cmds(mb_prim_cb, 1, &mb_sec_cb);
	assert(end_cb(mb_prim_cb) == VK_SUCCESS);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_npushes, 0);
	atomic_store(&last_exec_push0_bytes, 0);
	atomic_store(&last_exec_push2_flags, 0);
	atomic_store(&last_exec_nsignals, 0);
	atomic_store(&last_exec_bad_push_va, 0);
	const int mb_submits_before = g_mvk.submits;
	const VkSubmitInfo mb_si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &mb_prim_cb,
	};
	assert(queue_submit(q, 1, &mb_si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const int mb_submits_delta = g_mvk.submits - mb_submits_before;
	const uint32_t mb_npushes = atomic_load(&last_exec_npushes);
	const uint32_t mb_push0_bytes = atomic_load(&last_exec_push0_bytes);
	const uint32_t mb_push2_flags = atomic_load(&last_exec_push2_flags);
	const uint32_t mb_nsignals = atomic_load(&last_exec_nsignals);
	const uint32_t mb_bad_va = atomic_load(&last_exec_bad_push_va);
	if (mb_submits_delta != 1 || mb_npushes < 36u || mb_push0_bytes < 1024u * 10u * 4u ||
	    mb_push0_bytes > 1024u * 11u * 4u || !(mb_push2_flags & MACNV_VK_PUSH_NO_PREFETCH) ||
	    mb_nsignals < 2u || mb_bad_va != 0u) {
		fprintf(stderr,
		        "Multi-batch vram_copies mismatch: submits=%d (want 1) npushes=%u "
		        "(want >=36) push0_bytes=%u push2_flags=%#x (want NO_PREFETCH) "
		        "nsignals=%u (want >=2) bad_va=%u\n",
		        mb_submits_delta, mb_npushes, mb_push0_bytes, mb_push2_flags, mb_nsignals,
		        mb_bad_va);
		failed = 1;
	}
	destroy_cp(dev, mb_cp, NULL);

	destroy_fence(dev, fence, NULL);
	destroy_cp(dev, sec_cp, NULL);
	destroy_cp(dev, cp, NULL);
	destroy_buf(dev, vram_buf, NULL);
	free_mem(dev, vram_mem, NULL);
	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);

	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after VRAM pushbuf/drirc test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	printf("VRAM pushbuf, 2 MiB VA, uncached WSI & relocatable drirc offline: %s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

/* Verify NVK_MACNV_VRAM_PUSHBUF=0 opt-out in an isolated forked child before
 * the parent dlopen()s the ICD so no worker threads exist across fork() and
 * each process gets its own cached env lookup. */
static int test_vram_pushbuf_opt_out(const char *icd_path)
{
	const char *path = getenv("MACNV_SOCKET");
	if (!path)
		return 1;
	pid_t child = fork();
	if (child < 0)
		return 1;
	if (child > 0) {
		int failed = child_failed(child);
		(void)unlink(path);
		printf("NVK_MACNV_VRAM_PUSHBUF=0 opt-out offline: %s\n", failed ? "FAIL" : "PASS");
		return failed;
	}

	setenv("NVK_MACNV_VRAM_PUSHBUF", "0", 1);
	void *handle = dlopen(icd_path, RTLD_NOW | RTLD_LOCAL);
	if (!handle)
		_exit(1);
	PFN_vkGetInstanceProcAddr gipa =
		(PFN_vkGetInstanceProcAddr)dlsym(handle, "vk_icdGetInstanceProcAddr");
	if (!gipa)
		_exit(1);

	mvk_init();
	g_mvk.gpu_auto = 1;
	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	int failed = 0;
	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkCreateCommandPool create_cp =
		(PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
	PFN_vkDestroyCommandPool destroy_cp =
		(PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
	PFN_vkAllocateCommandBuffers alloc_cb =
		(PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
	PFN_vkBeginCommandBuffer begin_cb =
		(PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
	PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
	PFN_vkCmdPipelineBarrier cmd_barrier =
		(PFN_vkCmdPipelineBarrier)gdpa(dev, "vkCmdPipelineBarrier");
	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkQueueWaitIdle queue_wait_idle = (PFN_vkQueueWaitIdle)gdpa(dev, "vkQueueWaitIdle");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");
	assert(create_cp && destroy_cp && alloc_cb && begin_cb && end_cb && cmd_barrier &&
	       get_queue && create_fence && destroy_fence && queue_submit && wait_fences &&
	       queue_wait_idle && destroy_dev);

	const VkCommandPoolCreateInfo cpci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = 0,
	};
	VkCommandPool cp = VK_NULL_HANDLE;
	assert(create_cp(dev, &cpci, NULL, &cp) == VK_SUCCESS);
	VkCommandBuffer cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	const VkCommandBufferAllocateInfo cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 2,
	};
	assert(alloc_cb(dev, &cbai, cbs) == VK_SUCCESS);

	const VkCommandBufferBeginInfo cbbi = {.sType =
	                                               VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	VkQueue q = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &q);
	assert(begin_cb(cbs[0], &cbbi) == VK_SUCCESS);
	assert(end_cb(cbs[0]) == VK_SUCCESS);
	const VkSubmitInfo warm_si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cbs[0],
	};
	assert(queue_submit(q, 1, &warm_si, VK_NULL_HANDLE) == VK_SUCCESS);
	assert(queue_wait_idle(q) == VK_SUCCESS);

	const VkMemoryBarrier mem_bar = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
	};
	const int vram_before = g_mvk.live_vram;
	assert(begin_cb(cbs[1], &cbbi) == VK_SUCCESS);
	for (uint32_t i = 0; i < 1024u; i++) {
		cmd_barrier(cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mem_bar, 0, NULL, 0, NULL);
	}
	assert(end_cb(cbs[1]) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before) {
		fprintf(stderr, "NVK_MACNV_VRAM_PUSHBUF=0 unexpectedly allocated VRAM: %d -> %d\n",
		        vram_before, g_mvk.live_vram);
		failed = 1;
	}

	const VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	VkFence fence = VK_NULL_HANDLE;
	assert(create_fence(dev, &fci, NULL, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_npushes, 0);
	atomic_store(&last_exec_push0_bytes, 0);
	atomic_store(&last_exec_push0_flags, 0);
	const VkSubmitInfo si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cbs[1],
	};
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t npushes = atomic_load(&last_exec_npushes);
	const uint32_t push0_bytes = atomic_load(&last_exec_push0_bytes);
	const uint32_t push0_flags = atomic_load(&last_exec_push0_flags);
	if (npushes != 1u || push0_bytes < 4096u ||
	    (push0_flags & MACNV_VK_PUSH_NO_PREFETCH) != 0u) {
		fprintf(stderr,
		        "NVK_MACNV_VRAM_PUSHBUF=0 submit mismatch: npushes=%u (want 1) "
		        "push0_bytes=%u (want >=4096) push0_flags=%#x (want no NO_PREFETCH)\n",
		        npushes, push0_bytes, push0_flags);
		failed = 1;
	}

	destroy_fence(dev, fence, NULL);
	destroy_cp(dev, cp, NULL);
	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);

	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0)
		failed = 1;
	mvk_fini();
	dlclose(handle);
	_exit(failed);
}

/* Verify Phase 2 split mirrored Upload GART [128, 160) GiB vs unmirrored Readback GART
 * [160, 192) GiB, canonical BDA, unmirrored VOL=1 WSI staging on Type 1, MIRROR_SYNC dirty-page
 * submission, MIRROR_DRAIN after GPU writes to mirrored GART, and legacy caps==0 fallback. */
static int test_mirrored_gart_split_heaps_and_flags(PFN_vkGetInstanceProcAddr gipa)
{
	int failed = 0;

	/* Part A: Daemon advertises MACNV_VK_CAP_MIRROR_SYNC only (legacy reader-drain mode). */
	mvk_init();
	g_mvk.gpu_auto = 1;
	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	vk_ops.chan_fence = NULL;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
		(PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
			instance, "vkGetPhysicalDeviceMemoryProperties");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	VkPhysicalDeviceMemoryProperties mp;
	get_mem_props(pdev, &mp);
	if (mp.memoryTypeCount != 3u ||
	    mp.memoryTypes[0].propertyFlags != VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ||
	    mp.memoryTypes[1].propertyFlags !=
	            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ||
	    mp.memoryTypes[2].propertyFlags !=
	            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
	             VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
		fprintf(stderr, "Unexpected split memory types (count=%u): %#x, %#x, %#x\n",
		        mp.memoryTypeCount,
		        mp.memoryTypeCount > 0 ? mp.memoryTypes[0].propertyFlags : 0u,
		        mp.memoryTypeCount > 1 ? mp.memoryTypes[1].propertyFlags : 0u,
		        mp.memoryTypeCount > 2 ? mp.memoryTypes[2].propertyFlags : 0u);
		failed = 1;
	}

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	VkPhysicalDeviceVulkan12Features vk12_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.descriptorBindingStorageTexelBufferUpdateAfterBind = VK_TRUE,
		.bufferDeviceAddress = VK_TRUE,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &vk12_feat,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
	PFN_vkMapMemory map_mem = (PFN_vkMapMemory)gdpa(dev, "vkMapMemory");
	PFN_vkUnmapMemory unmap_mem = (PFN_vkUnmapMemory)gdpa(dev, "vkUnmapMemory");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
	PFN_vkBindBufferMemory bind_buf = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
	PFN_vkGetBufferDeviceAddress get_bda =
		(PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddress");
	PFN_vkCreateCommandPool create_cp =
		(PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
	PFN_vkDestroyCommandPool destroy_cp =
		(PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
	PFN_vkAllocateCommandBuffers alloc_cb =
		(PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
	PFN_vkBeginCommandBuffer begin_cb =
		(PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
	PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
	PFN_vkCmdUpdateBuffer cmd_update_buf =
		(PFN_vkCmdUpdateBuffer)gdpa(dev, "vkCmdUpdateBuffer");
	PFN_vkCmdPipelineBarrier cmd_barrier =
		(PFN_vkCmdPipelineBarrier)gdpa(dev, "vkCmdPipelineBarrier");
	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkResetFences reset_fences = (PFN_vkResetFences)gdpa(dev, "vkResetFences");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");

	/* Type 1 (Upload GART) lands in [128, 160) GiB with twin VRAM BO + canonical BDA. */
	const int vram_before_t1 = g_mvk.live_vram;
	const VkMemoryAllocateFlagsInfo bda_fl = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	const VkMemoryAllocateInfo t1_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_fl,
		.allocationSize = 65536,
		.memoryTypeIndex = 1,
	};
	VkDeviceMemory t1_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &t1_ai, NULL, &t1_mem) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_t1 + 1) {
		fprintf(stderr, "Type 1 mirrored chunk did not allocate twin VRAM BO (%d->%d)\n",
		        vram_before_t1, g_mvk.live_vram);
		failed = 1;
	}
	const VkBufferCreateInfo bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 65536,
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
	                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkBuffer t1_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &bci, NULL, &t1_buf) == VK_SUCCESS);
	assert(bind_buf(dev, t1_buf, t1_mem, 0) == VK_SUCCESS);
	VkBufferDeviceAddressInfo bdai = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                  .buffer = t1_buf};
	const VkDeviceAddress t1_va = get_bda(dev, &bdai);
	if (t1_va < MACNV_VK_MIRROR_VA_START || t1_va >= MACNV_VK_MIRROR_VA_END) {
		fprintf(stderr, "Type 1 BDA %#llx outside mirrored [128, 160) GiB range\n",
		        (unsigned long long)t1_va);
		failed = 1;
	}

	/* Type 2 (Readback GART) lands in [160, 192) GiB with zero twin VRAM allocation. */
	const int vram_before_t2 = g_mvk.live_vram;
	const VkMemoryAllocateInfo t2_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_fl,
		.allocationSize = 65536,
		.memoryTypeIndex = 2,
	};
	VkDeviceMemory t2_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &t2_ai, NULL, &t2_mem) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_t2) {
		fprintf(stderr, "Type 2 Readback GART unexpectedly allocated VRAM (%d->%d)\n",
		        vram_before_t2, g_mvk.live_vram);
		failed = 1;
	}
	VkBuffer t2_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &bci, NULL, &t2_buf) == VK_SUCCESS);
	assert(bind_buf(dev, t2_buf, t2_mem, 0) == VK_SUCCESS);
	bdai.buffer = t2_buf;
	const VkDeviceAddress t2_va = get_bda(dev, &bdai);
	if (t2_va < MACNV_VK_MIRROR_VA_END ||
	    t2_va >= MACNV_VK_MIRROR_VA_START + MACNV_VK_MIRROR_VA_OFFSET) {
		fprintf(stderr, "Type 2 BDA %#llx outside unmirrored [160, 192) GiB range\n",
		        (unsigned long long)t2_va);
		failed = 1;
	}

	/* WSI presentation staging on Type 1 must clear NVKMD_MEM_MIRRORED and use VOL=1 uncached
	 * (64 KiB reuses the pre-mapped 1 MiB uncached chunk; 2 MiB opens a fresh uncached chunk). */
	const int vram_before_wsi = g_mvk.live_vram;
	const int gart_before_wsi = g_mvk.live_gart;
	const int unc_before_wsi = g_mvk.map_gart_uncached_count;
	const struct wsi_mem_alloc_info_mesa_test wsi_ai = {
		.sType = (VkStructureType)1000001003,
		.pNext = NULL,
		.implicit_sync = false,
	};
	const VkMemoryAllocateInfo t1_wsi_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &wsi_ai,
		.allocationSize = 2ull << 20,
		.memoryTypeIndex = 1,
	};
	VkDeviceMemory t1_wsi_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &t1_wsi_ai, NULL, &t1_wsi_mem) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_wsi || g_mvk.live_gart != gart_before_wsi + 1 ||
	    g_mvk.map_gart_uncached_count != unc_before_wsi + 1) {
		fprintf(stderr,
		        "Type 1 WSI staging did not stay unmirrored VOL=1 (vram=%d->%d "
		        "gart=%d->%d unc=%d->%d)\n",
		        vram_before_wsi, g_mvk.live_vram, gart_before_wsi, g_mvk.live_gart,
		        unc_before_wsi, g_mvk.map_gart_uncached_count);
		failed = 1;
	}
	free_mem(dev, t1_wsi_mem, NULL);

	PFN_vkCreateShaderModule create_sm =
		(PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
	PFN_vkDestroyShaderModule destroy_sm =
		(PFN_vkDestroyShaderModule)gdpa(dev, "vkDestroyShaderModule");
	PFN_vkCreatePipelineLayout create_pl =
		(PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
	PFN_vkDestroyPipelineLayout destroy_pl =
		(PFN_vkDestroyPipelineLayout)gdpa(dev, "vkDestroyPipelineLayout");
	PFN_vkCreateComputePipelines create_cp_pipe =
		(PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
	PFN_vkDestroyPipeline destroy_pipe = (PFN_vkDestroyPipeline)gdpa(dev, "vkDestroyPipeline");
	PFN_vkCmdBindPipeline cmd_bind_pipe = (PFN_vkCmdBindPipeline)gdpa(dev, "vkCmdBindPipeline");
	PFN_vkCmdDispatchIndirect cmd_dispatch_indirect =
		(PFN_vkCmdDispatchIndirect)gdpa(dev, "vkCmdDispatchIndirect");

	VkShaderModule sm = VK_NULL_HANDLE;
	const VkShaderModuleCreateInfo smci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
	                                       .codeSize = sizeof(nop_comp_spv),
	                                       .pCode = nop_comp_spv};
	assert(create_sm(dev, &smci, NULL, &sm) == VK_SUCCESS);
	VkPipelineLayout pl = VK_NULL_HANDLE;
	const VkPipelineLayoutCreateInfo plci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	assert(create_pl(dev, &plci, NULL, &pl) == VK_SUCCESS);
	VkPipeline comp_pipe = VK_NULL_HANDLE;
	const VkComputePipelineCreateInfo pipe_ci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = sm,
	                  .pName = "main"},
		.layout = pl,
	};
	assert(create_cp_pipe(dev, VK_NULL_HANDLE, 1, &pipe_ci, NULL, &comp_pipe) == VK_SUCCESS);

	/* Write into Type 1 memory. */
	void *t1_map = NULL;
	assert(map_mem(dev, t1_mem, 0, 65536, 0, &t1_map) == VK_SUCCESS);
	((uint32_t *)t1_map)[0] = 1u;
	((uint32_t *)t1_map)[1] = 1u;
	((uint32_t *)t1_map)[2] = 1u;

	const VkCommandPoolCreateInfo cpci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = 0,
	};
	VkCommandPool cp = VK_NULL_HANDLE;
	assert(create_cp(dev, &cpci, NULL, &cp) == VK_SUCCESS);
	VkCommandBuffer cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	const VkCommandBufferAllocateInfo cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 2,
	};
	assert(alloc_cb(dev, &cbai, cbs) == VK_SUCCESS);
	const VkCommandBufferBeginInfo cbbi = {.sType =
	                                               VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	const VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
	                            .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
	                            .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT};

	/* cbs[0]: pure transfer (vkCmdUpdateBuffer to Type 1), NO shader work -> skips MIRROR_SYNC,
	 * sets dev->mirror_dirty_from_gpu for the next shader submit. */
	assert(begin_cb(cbs[0], &cbbi) == VK_SUCCESS);
	uint32_t upd[4] = {1, 2, 3, 4};
	cmd_update_buf(cbs[0], t1_buf, 4096, sizeof(upd), upd);
	assert(end_cb(cbs[0]) == VK_SUCCESS);

	/* cbs[1]: shader work referencing Type 1 via DispatchIndirect -> triggers MIRROR_SYNC
	 * (+ MIRROR_DRAIN when preceded by GPU write) and emits scoped MIRROR_RANGE. */
	assert(begin_cb(cbs[1], &cbbi) == VK_SUCCESS);
	cmd_barrier(cbs[1], VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1,
	            &mb, 0, NULL, 0, NULL);
	cmd_bind_pipe(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_dispatch_indirect(cbs[1], t1_buf, 0);
	assert(end_cb(cbs[1]) == VK_SUCCESS);

	VkQueue q = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &q);
	VkFence fence = VK_NULL_HANDLE;
	const VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	assert(create_fence(dev, &fci, NULL, &fence) == VK_SUCCESS);

	/* 1. Shader submit (cbs[1]) after CPU write -> MIRROR_SYNC + dirty page 0 synced. */
	const uint32_t msub_before = g_mvk.total_mirror_submits;
	atomic_store(&last_exec_push0_flags, 0);
	const VkSubmitInfo si_sh = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                            .commandBufferCount = 1,
	                            .pCommandBuffers = &cbs[1]};
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_SYNC) ||
	    (atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    g_mvk.total_mirror_submits != msub_before + 1u || g_mvk.last_nmirrors != 1u ||
	    g_mvk.last_mirrors[0].src_va != t1_va || g_mvk.last_mirrors[0].size_bytes != 4096u) {
		fprintf(stderr,
		        "First mirrored shader submit mismatch: flags=%#x msubs=%u->%u nmirrors=%u "
		        "src=%#llx (want %#llx) sz=%u\n",
		        atomic_load(&last_exec_push0_flags), msub_before,
		        g_mvk.total_mirror_submits, g_mvk.last_nmirrors,
		        (unsigned long long)g_mvk.last_mirrors[0].src_va, (unsigned long long)t1_va,
		        g_mvk.last_mirrors[0].size_bytes);
		failed = 1;
	}

	/* 2. Pure transfer submit (cbs[0]) -> must NOT carry MIRROR_SYNC (skips CPU diff). */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const uint32_t msub_before_xfer = g_mvk.total_mirror_submits;
	atomic_store(&last_exec_push0_flags, 0);
	const VkSubmitInfo si_xfer = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                              .commandBufferCount = 1,
	                              .pCommandBuffers = &cbs[0]};
	assert(queue_submit(q, 1, &si_xfer, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if ((atomic_load(&last_exec_push0_flags) &
	     (MACNV_VK_PUSH_MIRROR_SYNC | MACNV_VK_PUSH_MIRROR_DRAIN)) ||
	    g_mvk.total_mirror_submits != msub_before_xfer) {
		fprintf(stderr,
		        "Pure transfer submit unexpectedly ran MIRROR_SYNC: flags=%#x "
		        "msubs=%u->%u\n",
		        atomic_load(&last_exec_push0_flags), msub_before_xfer,
		        g_mvk.total_mirror_submits);
		failed = 1;
	}

	/* 3. Shader submit (cbs[1]) following GPU write -> must carry MIRROR_DRAIN. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN)) {
		fprintf(stderr, "Expected MACNV_VK_PUSH_MIRROR_DRAIN after GPU write, got %#x\n",
		        atomic_load(&last_exec_push0_flags));
		failed = 1;
	}

	/* 4. VERTEX_INPUT + VERTEX_ATTRIBUTE_READ barrier (nvk_barrier_invalidates == 0) must
	 * still emit mirror-sync DMAs when referencing a mirrored Upload GART buffer. Compare an
	 * identical barrier on unmirrored t2_buf vs mirrored t1_buf via the main pushbuf bytes. */
	PFN_vkCmdDispatch cmd_dispatch = (PFN_vkCmdDispatch)gdpa(dev, "vkCmdDispatch");
	assert(cmd_dispatch != NULL);
	VkCommandBuffer cbs_extra[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	assert(alloc_cb(dev, &cbai, cbs_extra) == VK_SUCCESS);
	assert(begin_cb(cbs_extra[0], &cbbi) == VK_SUCCESS);
	const VkBufferMemoryBarrier vb_bar_t2 = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
		.buffer = t2_buf,
		.offset = 0,
		.size = 4096,
	};
	cmd_barrier(cbs_extra[0], VK_PIPELINE_STAGE_TRANSFER_BIT,
	            VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, NULL, 1, &vb_bar_t2, 0, NULL);
	cmd_bind_pipe(cbs_extra[0], VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_dispatch(cbs_extra[0], 1, 1, 1);
	assert(end_cb(cbs_extra[0]) == VK_SUCCESS);

	assert(begin_cb(cbs_extra[1], &cbbi) == VK_SUCCESS);
	const VkBufferMemoryBarrier vb_bar_t1 = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
		.buffer = t1_buf,
		.offset = 0,
		.size = 4096,
	};
	cmd_barrier(cbs_extra[1], VK_PIPELINE_STAGE_TRANSFER_BIT,
	            VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, NULL, 1, &vb_bar_t1, 0, NULL);
	cmd_bind_pipe(cbs_extra[1], VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_dispatch(cbs_extra[1], 1, 1, 1);
	assert(end_cb(cbs_extra[1]) == VK_SUCCESS);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const VkSubmitInfo si_base = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                              .commandBufferCount = 1,
	                              .pCommandBuffers = &cbs_extra[0]};
	assert(queue_submit(q, 1, &si_base, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t bare_bytes = atomic_load(&last_exec_last_push_bytes);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const VkSubmitInfo si_vb = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                            .commandBufferCount = 1,
	                            .pCommandBuffers = &cbs_extra[1]};
	assert(queue_submit(q, 1, &si_vb, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t vb_bytes = atomic_load(&last_exec_last_push_bytes);
	if (vb_bytes <= bare_bytes) {
		fprintf(stderr, "Expected VERTEX_INPUT barrier to emit mirror sync (%u <= %u)\n",
		        vb_bytes, bare_bytes);
		failed = 1;
	}

	/* si_vb set writes_mirrored_gart (via synced_unconditional), arming mirror_dirty_gen.
	 * si_base binds NO mirrored memory (nrange == 0), so it MUST skip MIRROR_DRAIN and leave
	 * the drain armed for the next submit touching mirrored memory (si_sh). Then a second
	 * clean si_sh must NOT re-arm MIRROR_DRAIN. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_base, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) {
		fprintf(stderr, "Empty-range submit unexpectedly emitted MIRROR_DRAIN\n");
		failed = 1;
	}
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN)) {
		fprintf(stderr, "Mirrored submit after empty-range skip lost armed MIRROR_DRAIN\n");
		failed = 1;
	}
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) {
		fprintf(stderr, "Read-only submit unexpectedly re-armed MIRROR_DRAIN\n");
		failed = 1;
	}

	/* Fix 4: Sparse & capture-replay buffers must NOT advertise Type 1 (mirrored UPLOAD)
	 * memory, because they reserve VAs outside [128, 160) GiB. */
	PFN_vkGetBufferMemoryRequirements get_buf_reqs =
		(PFN_vkGetBufferMemoryRequirements)gdpa(dev, "vkGetBufferMemoryRequirements");
	PFN_vkGetDeviceBufferMemoryRequirements get_dev_buf_reqs =
		(PFN_vkGetDeviceBufferMemoryRequirements)gdpa(
			dev, "vkGetDeviceBufferMemoryRequirements");
	assert(get_buf_reqs && get_dev_buf_reqs);
	const VkBufferCreateFlags incompat_flags[3] = {
		VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
		VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT,
		VK_BUFFER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT,
	};
	for (size_t fi = 0; fi < 3; fi++) {
		const VkBufferCreateInfo ibci = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.flags = incompat_flags[fi],
			.size = 65536,
			.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
		                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		};
		VkBuffer ibuf = VK_NULL_HANDLE;
		assert(create_buf(dev, &ibci, NULL, &ibuf) == VK_SUCCESS);
		VkMemoryRequirements breq = {0};
		get_buf_reqs(dev, ibuf, &breq);
		const VkDeviceBufferMemoryRequirements dbmi = {
			.sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS,
			.pCreateInfo = &ibci,
		};
		VkMemoryRequirements2 dreq2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
		get_dev_buf_reqs(dev, &dbmi, &dreq2);
		if ((breq.memoryTypeBits & (1u << 1)) != 0 ||
		    (dreq2.memoryRequirements.memoryTypeBits & (1u << 1)) != 0 ||
		    (breq.memoryTypeBits & ((1u << 0) | (1u << 2))) != ((1u << 0) | (1u << 2))) {
			fprintf(stderr,
			        "Sparse/replay buffer (flags=%#x) advertised mirrored Type 1: "
			        "buf=%#x dev=%#x\n",
			        incompat_flags[fi], breq.memoryTypeBits,
			        dreq2.memoryRequirements.memoryTypeBits);
			failed = 1;
		}
		destroy_buf(dev, ibuf, NULL);
	}

	/* Fix 4b: VkImage memory requirements must exclude mirrored Type 1 (Upload GART)
	 * across optimal, linear, sparse, HOST_TRANSFER_BIT, and D32_SFLOAT_S8_UINT images
	 * while preserving valid non-mirrored memory types (including HOST_VISIBLE Type 2
	 * for VK_IMAGE_USAGE_HOST_TRANSFER_BIT). */
	PFN_vkCreateImage create_img = (PFN_vkCreateImage)gdpa(dev, "vkCreateImage");
	PFN_vkDestroyImage destroy_img = (PFN_vkDestroyImage)gdpa(dev, "vkDestroyImage");
	PFN_vkBindImageMemory bind_img = (PFN_vkBindImageMemory)gdpa(dev, "vkBindImageMemory");
	PFN_vkGetImageMemoryRequirements get_img_reqs =
		(PFN_vkGetImageMemoryRequirements)gdpa(dev, "vkGetImageMemoryRequirements");
	PFN_vkGetDeviceImageMemoryRequirements get_dev_img_reqs =
		(PFN_vkGetDeviceImageMemoryRequirements)gdpa(dev,
	                                                     "vkGetDeviceImageMemoryRequirements");
	assert(create_img && destroy_img && bind_img && get_img_reqs && get_dev_img_reqs);
	const struct {
		const char *label;
		VkImageCreateFlags flags;
		VkFormat format;
		VkImageTiling tiling;
		VkImageUsageFlags usage;
		uint32_t want_bits;
		bool bind_test;
	} img_cases[] = {
		{"optimal", 0, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
	         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	         (1u << 0) | (1u << 2), true},
		{"linear", 0, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_LINEAR,
	         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	         (1u << 0) | (1u << 2), false},
		{"sparse-optimal", VK_IMAGE_CREATE_SPARSE_BINDING_BIT, VK_FORMAT_R8G8B8A8_UNORM,
	         VK_IMAGE_TILING_OPTIMAL,
	         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	         (1u << 0) | (1u << 2), false},
		{"sparse-linear", VK_IMAGE_CREATE_SPARSE_BINDING_BIT, VK_FORMAT_R8G8B8A8_UNORM,
	         VK_IMAGE_TILING_LINEAR,
	         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	         (1u << 0) | (1u << 2), false},
		{"host-transfer-optimal", 0, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_TILING_OPTIMAL,
	         VK_IMAGE_USAGE_HOST_TRANSFER_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, (1u << 2), true},
		{"d32-s8-optimal", 0, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_TILING_OPTIMAL,
	         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, (1u << 0) | (1u << 2), true},
	};
	for (size_t ii = 0; ii < sizeof(img_cases) / sizeof(img_cases[0]); ii++) {
		const VkImageCreateInfo ici = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
			.flags = img_cases[ii].flags,
			.imageType = VK_IMAGE_TYPE_2D,
			.format = img_cases[ii].format,
			.extent = {64, 64, 1},
			.mipLevels = 1,
			.arrayLayers = 1,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.tiling = img_cases[ii].tiling,
			.usage = img_cases[ii].usage,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		};
		VkImage img = VK_NULL_HANDLE;
		assert(create_img(dev, &ici, NULL, &img) == VK_SUCCESS);
		VkMemoryRequirements ireq = {0};
		get_img_reqs(dev, img, &ireq);
		const VkDeviceImageMemoryRequirements dimi = {
			.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
			.pCreateInfo = &ici,
		};
		VkMemoryRequirements2 direq2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
		get_dev_img_reqs(dev, &dimi, &direq2);
		if ((ireq.memoryTypeBits & (1u << 1)) != 0 ||
		    (direq2.memoryRequirements.memoryTypeBits & (1u << 1)) != 0 ||
		    ireq.memoryTypeBits != img_cases[ii].want_bits ||
		    direq2.memoryRequirements.memoryTypeBits != img_cases[ii].want_bits) {
			fprintf(stderr,
			        "Image %s memoryTypeBits mismatch: img=%#x dev=%#x want=%#x\n",
			        img_cases[ii].label, ireq.memoryTypeBits,
			        direq2.memoryRequirements.memoryTypeBits, img_cases[ii].want_bits);
			failed = 1;
		}
		if (img_cases[ii].bind_test && ireq.memoryTypeBits != 0) {
			const uint32_t mt = (uint32_t)__builtin_ctz(ireq.memoryTypeBits);
			const VkMemoryAllocateInfo iai = {
				.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
				.allocationSize = ireq.size,
				.memoryTypeIndex = mt,
			};
			VkDeviceMemory imem = VK_NULL_HANDLE;
			assert(alloc_mem(dev, &iai, NULL, &imem) == VK_SUCCESS);
			if (bind_img(dev, img, imem, 0) != VK_SUCCESS) {
				fprintf(stderr, "vkBindImageMemory failed for %s (mt=%u)\n",
				        img_cases[ii].label, mt);
				failed = 1;
			}
			free_mem(dev, imem, NULL);
		}
		destroy_img(dev, img, NULL);
	}

	/* 5. Creating a STORAGE_TEXEL_BUFFER view in mirrored Upload GART marks
	 * dev->has_mirrored_storage_texel_buf so descriptor-using shader submits arm
	 * MIRROR_DRAIN on the next submit while descriptor-less submits stay unaffected. */
	PFN_vkCreateBufferView create_bv = (PFN_vkCreateBufferView)gdpa(dev, "vkCreateBufferView");
	PFN_vkDestroyBufferView destroy_bv =
		(PFN_vkDestroyBufferView)gdpa(dev, "vkDestroyBufferView");
	PFN_vkCreateDescriptorSetLayout create_dsl =
		(PFN_vkCreateDescriptorSetLayout)gdpa(dev, "vkCreateDescriptorSetLayout");
	PFN_vkDestroyDescriptorSetLayout destroy_dsl =
		(PFN_vkDestroyDescriptorSetLayout)gdpa(dev, "vkDestroyDescriptorSetLayout");
	PFN_vkCreateDescriptorPool create_dp =
		(PFN_vkCreateDescriptorPool)gdpa(dev, "vkCreateDescriptorPool");
	PFN_vkDestroyDescriptorPool destroy_dp =
		(PFN_vkDestroyDescriptorPool)gdpa(dev, "vkDestroyDescriptorPool");
	PFN_vkAllocateDescriptorSets alloc_ds =
		(PFN_vkAllocateDescriptorSets)gdpa(dev, "vkAllocateDescriptorSets");
	PFN_vkCmdBindDescriptorSets cmd_bind_ds =
		(PFN_vkCmdBindDescriptorSets)gdpa(dev, "vkCmdBindDescriptorSets");
	PFN_vkUpdateDescriptorSets update_ds =
		(PFN_vkUpdateDescriptorSets)gdpa(dev, "vkUpdateDescriptorSets");
	assert(create_bv && destroy_bv && create_dsl && destroy_dsl && create_dp && destroy_dp &&
	       alloc_ds && cmd_bind_ds && update_ds);

	/* Fix 5: Creating a STORAGE_TEXEL_BUFFER view on canonical (unmirrored Type 2) memory
	 * must NOT permanently latch dev->has_mirrored_storage_texel_buf. */
	const VkBufferCreateInfo canon_stb_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 4096,
		.usage = VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
	                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	};
	VkBuffer canon_stb_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &canon_stb_bci, NULL, &canon_stb_buf) == VK_SUCCESS);
	assert(bind_buf(dev, canon_stb_buf, t2_mem, 0) == VK_SUCCESS);
	const VkBufferViewCreateInfo canon_bvci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
		.buffer = canon_stb_buf,
		.format = VK_FORMAT_R32_UINT,
		.offset = 0,
		.range = 4096,
	};
	VkBufferView canon_bv = VK_NULL_HANDLE;
	assert(create_bv(dev, &canon_bvci, NULL, &canon_bv) == VK_SUCCESS);

	const VkBufferCreateInfo stb_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 4096,
		.usage = VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
	                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	};
	VkBuffer stb_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &stb_bci, NULL, &stb_buf) == VK_SUCCESS);
	assert(bind_buf(dev, stb_buf, t1_mem, 0) == VK_SUCCESS);
	const VkBufferViewCreateInfo stb_bvci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
		.buffer = stb_buf,
		.format = VK_FORMAT_R32_UINT,
		.offset = 0,
		.range = 4096,
	};
	VkBufferView stb_bv = VK_NULL_HANDLE;

	const VkDescriptorSetLayoutBinding stb_bind = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	const VkDescriptorBindingFlags stb_bflags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
	const VkDescriptorSetLayoutBindingFlagsCreateInfo stb_bfci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
		.bindingCount = 1,
		.pBindingFlags = &stb_bflags,
	};
	const VkDescriptorSetLayoutCreateInfo stb_dslci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.pNext = &stb_bfci,
		.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
		.bindingCount = 1,
		.pBindings = &stb_bind,
	};
	VkDescriptorSetLayout stb_dsl = VK_NULL_HANDLE;
	assert(create_dsl(dev, &stb_dslci, NULL, &stb_dsl) == VK_SUCCESS);
	const VkDescriptorPoolSize stb_dps = {.type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
	                                      .descriptorCount = 1};
	const VkDescriptorPoolCreateInfo stb_dpci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
		.maxSets = 1,
		.poolSizeCount = 1,
		.pPoolSizes = &stb_dps,
	};
	VkDescriptorPool stb_dp = VK_NULL_HANDLE;
	assert(create_dp(dev, &stb_dpci, NULL, &stb_dp) == VK_SUCCESS);
	const VkDescriptorSetAllocateInfo stb_dsai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = stb_dp,
		.descriptorSetCount = 1,
		.pSetLayouts = &stb_dsl,
	};
	VkDescriptorSet stb_ds = VK_NULL_HANDLE;
	assert(alloc_ds(dev, &stb_dsai, &stb_ds) == VK_SUCCESS);
	const VkPipelineLayoutCreateInfo stb_plci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &stb_dsl,
	};
	VkPipelineLayout stb_pl = VK_NULL_HANDLE;
	assert(create_pl(dev, &stb_plci, NULL, &stb_pl) == VK_SUCCESS);
	const VkComputePipelineCreateInfo stb_pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = sm,
	                  .pName = "main"},
		.layout = stb_pl,
	};
	VkPipeline stb_pipe = VK_NULL_HANDLE;
	assert(create_cp_pipe(dev, VK_NULL_HANDLE, 1, &stb_pci, NULL, &stb_pipe) == VK_SUCCESS);

	VkCommandBuffer cb_desc = VK_NULL_HANDLE;
	const VkCommandBufferAllocateInfo desc_cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	assert(alloc_cb(dev, &desc_cbai, &cb_desc) == VK_SUCCESS);
	assert(begin_cb(cb_desc, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb_desc, VK_PIPELINE_BIND_POINT_COMPUTE, stb_pipe);
	cmd_bind_ds(cb_desc, VK_PIPELINE_BIND_POINT_COMPUTE, stb_pl, 0, 1, &stb_ds, 0, NULL);
	cmd_dispatch(cb_desc, 1, 1, 1);
	assert(end_cb(cb_desc) == VK_SUCCESS);

	/* Descriptor-using submit after ONLY canonical STORAGE_TEXEL_BUFFER creation: no DRAIN! */
	const VkSubmitInfo si_desc = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                              .commandBufferCount = 1,
	                              .pCommandBuffers = &cb_desc};
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_desc, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) {
		fprintf(stderr, "Canonical STORAGE_TEXEL_BUFFER latched mirrored drain!\n");
		failed = 1;
	}
	destroy_bv(dev, canon_bv, NULL);
	destroy_buf(dev, canon_stb_buf, NULL);

	/* Uniform-only UNIFORM_TEXEL_BUFFER view AND a dual-usage (UTB | STB) buffer narrowed
	 * via VkBufferUsageFlags2CreateInfo to UNIFORM_TEXEL_BUFFER_BIT must NOT latch
	 * dev->has_mirrored_storage_texel_buf or arm MIRROR_DRAIN. */
	const VkBufferCreateInfo utb_only_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 4096,
		.usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
	};
	VkBuffer utb_only_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &utb_only_bci, NULL, &utb_only_buf) == VK_SUCCESS);
	assert(bind_buf(dev, utb_only_buf, t1_mem, 0) == VK_SUCCESS);
	const VkBufferViewCreateInfo utb_only_bvci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
		.buffer = utb_only_buf,
		.format = VK_FORMAT_R32_UINT,
		.offset = 0,
		.range = 4096,
	};
	VkBufferView utb_only_bv = VK_NULL_HANDLE;
	assert(create_bv(dev, &utb_only_bvci, NULL, &utb_only_bv) == VK_SUCCESS);

	const VkBufferCreateInfo dual_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 4096,
		.usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
	                 VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
	};
	VkBuffer dual_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &dual_bci, NULL, &dual_buf) == VK_SUCCESS);
	assert(bind_buf(dev, dual_buf, t1_mem, 0) == VK_SUCCESS);
	const VkBufferUsageFlags2CreateInfo dual_utb_usage2 = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO,
		.usage = VK_BUFFER_USAGE_2_UNIFORM_TEXEL_BUFFER_BIT,
	};
	const VkBufferViewCreateInfo dual_bvci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
		.pNext = &dual_utb_usage2,
		.buffer = dual_buf,
		.format = VK_FORMAT_R32_UINT,
		.offset = 0,
		.range = 4096,
	};
	VkBufferView dual_bv = VK_NULL_HANDLE;
	assert(create_bv(dev, &dual_bvci, NULL, &dual_bv) == VK_SUCCESS);
	const VkDescriptorSetLayoutBinding utb_bind = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	const VkDescriptorSetLayoutCreateInfo utb_dslci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &utb_bind,
	};
	VkDescriptorSetLayout utb_dsl = VK_NULL_HANDLE;
	assert(create_dsl(dev, &utb_dslci, NULL, &utb_dsl) == VK_SUCCESS);
	const VkDescriptorPoolSize utb_dps = {.type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
	                                      .descriptorCount = 1};
	const VkDescriptorPoolCreateInfo utb_dpci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 1,
		.pPoolSizes = &utb_dps,
	};
	VkDescriptorPool utb_dp = VK_NULL_HANDLE;
	assert(create_dp(dev, &utb_dpci, NULL, &utb_dp) == VK_SUCCESS);
	const VkDescriptorSetAllocateInfo utb_dsai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = utb_dp,
		.descriptorSetCount = 1,
		.pSetLayouts = &utb_dsl,
	};
	VkDescriptorSet utb_ds = VK_NULL_HANDLE;
	assert(alloc_ds(dev, &utb_dsai, &utb_ds) == VK_SUCCESS);
	const VkPipelineLayoutCreateInfo utb_plci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &utb_dsl,
	};
	VkPipelineLayout utb_pl = VK_NULL_HANDLE;
	assert(create_pl(dev, &utb_plci, NULL, &utb_pl) == VK_SUCCESS);
	const VkComputePipelineCreateInfo utb_pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = sm,
	                  .pName = "main"},
		.layout = utb_pl,
	};
	VkPipeline utb_pipe = VK_NULL_HANDLE;
	assert(create_cp_pipe(dev, VK_NULL_HANDLE, 1, &utb_pci, NULL, &utb_pipe) == VK_SUCCESS);
	VkCommandBuffer cb_utb_desc = VK_NULL_HANDLE;
	assert(alloc_cb(dev, &desc_cbai, &cb_utb_desc) == VK_SUCCESS);
	assert(begin_cb(cb_utb_desc, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb_utb_desc, VK_PIPELINE_BIND_POINT_COMPUTE, utb_pipe);
	cmd_bind_ds(cb_utb_desc, VK_PIPELINE_BIND_POINT_COMPUTE, utb_pl, 0, 1, &utb_ds, 0, NULL);
	cmd_dispatch(cb_utb_desc, 1, 1, 1);
	assert(end_cb(cb_utb_desc) == VK_SUCCESS);
	const VkSubmitInfo si_utb_desc = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                  .commandBufferCount = 1,
	                                  .pCommandBuffers = &cb_utb_desc};

	const VkWriteDescriptorSet utb_only_w = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = utb_ds,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
		.pTexelBufferView = &utb_only_bv,
	};
	update_ds(dev, 1, &utb_only_w, 0, NULL);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_utb_desc, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) {
		fprintf(stderr, "Uniform-only UTB view unexpectedly latched MIRROR_DRAIN\n");
		failed = 1;
	}

	const VkWriteDescriptorSet utb_w = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = utb_ds,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
		.pTexelBufferView = &dual_bv,
	};
	update_ds(dev, 1, &utb_w, 0, NULL);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_utb_desc, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) {
		fprintf(stderr, "Dual-usage UTB view narrowed via UsageFlags2 unexpectedly latched "
		                "MIRROR_DRAIN\n");
		failed = 1;
	}

	/* Creating a STORAGE_TEXEL_BUFFER view in mirrored Upload GART latches immediately at
	 * vkCreateBufferView (even before vkUpdateDescriptorSets / UPDATE_AFTER_BIND).
	 * Descriptor-less submits stay unaffected, while descriptor-using submits arm drain. */
	assert(create_bv(dev, &stb_bvci, NULL, &stb_bv) == VK_SUCCESS);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) {
		fprintf(stderr, "Descriptor-less submit unexpectedly triggered MIRROR_DRAIN\n");
		failed = 1;
	}

	/* Non-mutable UNIFORM_TEXEL_BUFFER submit stays unaffected by an unrelated
	 * STORAGE_TEXEL_BUFFER view, while an UPDATE_AFTER_BIND submit BEFORE binding
	 * stb_bv already sees the eager latch! */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_utb_desc, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) {
		fprintf(stderr, "Non-mutable UTB submit unexpectedly triggered MIRROR_DRAIN\n");
		failed = 1;
	}

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_desc, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN)) {
		fprintf(stderr, "Expected MIRROR_DRAIN from eager latch at vkCreateBufferView\n");
		failed = 1;
	}

	destroy_pipe(dev, utb_pipe, NULL);
	destroy_pl(dev, utb_pl, NULL);
	destroy_dp(dev, utb_dp, NULL);
	destroy_dsl(dev, utb_dsl, NULL);
	destroy_bv(dev, dual_bv, NULL);
	destroy_buf(dev, dual_buf, NULL);
	destroy_bv(dev, utb_only_bv, NULL);
	destroy_buf(dev, utb_only_buf, NULL);

	/* Also verify bound stb_bv as STORAGE_TEXEL_BUFFER continues to arm drain. */
	const VkWriteDescriptorSet stb_w = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = stb_ds,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
		.pTexelBufferView = &stb_bv,
	};
	update_ds(dev, 1, &stb_w, 0, NULL);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_desc, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_sh, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN)) {
		fprintf(stderr, "Expected MIRROR_DRAIN after descriptor submit with "
		                "STORAGE_TEXEL_BUFFER\n");
		failed = 1;
	}

	/* 6. Sibling primary CB[0] (untracked mirrored STORAGE_TEXEL_BUFFER write) + CB[1]
	 * (global VkMemoryBarrier with no pBufferMemoryBarriers) in ONE vkQueueSubmit must emit
	 * an inline CE mirror sync push between CB[0] and CB[1]. Compare against CB_clean
	 * (descriptor-less compute dispatch) + CB[1]. */
	VkCommandBuffer sib_cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	assert(alloc_cb(dev, &cbai, sib_cbs) == VK_SUCCESS);
	assert(begin_cb(sib_cbs[0], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(sib_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_dispatch(sib_cbs[0], 1, 1, 1);
	assert(end_cb(sib_cbs[0]) == VK_SUCCESS);
	assert(begin_cb(sib_cbs[1], &cbbi) == VK_SUCCESS);
	const VkMemoryBarrier gbar = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
	};
	cmd_barrier(sib_cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &gbar, 0, NULL, 0, NULL);
	assert(end_cb(sib_cbs[1]) == VK_SUCCESS);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	VkCommandBuffer sib_clean[2] = {sib_cbs[0], sib_cbs[1]};
	const VkSubmitInfo si_sib_clean = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                   .commandBufferCount = 2,
	                                   .pCommandBuffers = sib_clean};
	atomic_store(&last_exec_npushes, 0);
	assert(queue_submit(q, 1, &si_sib_clean, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t sib_clean_pushes = atomic_load(&last_exec_npushes);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	VkCommandBuffer sib_dirty[2] = {cb_desc, sib_cbs[1]};
	const VkSubmitInfo si_sib_dirty = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                   .commandBufferCount = 2,
	                                   .pCommandBuffers = sib_dirty};
	atomic_store(&last_exec_npushes, 0);
	assert(queue_submit(q, 1, &si_sib_dirty, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t sib_dirty_pushes = atomic_load(&last_exec_npushes);
	if (sib_dirty_pushes <= sib_clean_pushes) {
		fprintf(stderr,
		        "Expected sibling primary CB[0]->CB[1] inline mirror sync push (%u <= "
		        "%u)\n",
		        sib_dirty_pushes, sib_clean_pushes);
		failed = 1;
	}

	/* 7. Mirrored chunk pinning: an unrelated > 16 MiB mirrored chunk collected by
	 * nvk_cmd_invalidate_deps must remain mapped while the CB is live (even after
	 * vkDestroyBuffer + vkFreeMemory before submit) and be reclaimed on CB reset.
	 * Likewise, queue push-stream mirror sync pins must be reclaimed once retired. */
	PFN_vkResetCommandBuffer reset_cb =
		(PFN_vkResetCommandBuffer)gdpa(dev, "vkResetCommandBuffer");
	PFN_vkQueueWaitIdle queue_wait_idle = (PFN_vkQueueWaitIdle)gdpa(dev, "vkQueueWaitIdle");
	PFN_vkCmdExecuteCommands cmd_exec_cmds =
		(PFN_vkCmdExecuteCommands)gdpa(dev, "vkCmdExecuteCommands");
	assert(reset_cb && queue_wait_idle && cmd_exec_cmds);

	/* Warm up pin_cb QMD/push pool allocations and reclaim queue pins before baseline counts. */
	VkCommandBuffer pin_cb = VK_NULL_HANDLE;
	assert(alloc_cb(dev, &desc_cbai, &pin_cb) == VK_SUCCESS);
	assert(begin_cb(pin_cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(pin_cb, VK_PIPELINE_BIND_POINT_COMPUTE, stb_pipe);
	cmd_bind_ds(pin_cb, VK_PIPELINE_BIND_POINT_COMPUTE, stb_pl, 0, 1, &stb_ds, 0, NULL);
	cmd_dispatch(pin_cb, 1, 1, 1);
	assert(end_cb(pin_cb) == VK_SUCCESS);
	assert(reset_cb(pin_cb, 0) == VK_SUCCESS);
	assert(queue_wait_idle(q) == VK_SUCCESS);
	const int vram_before_pin = g_mvk.live_vram;
	const int gart_before_pin = g_mvk.live_gart;

	const VkBufferCreateInfo pin_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 20ull << 20,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	};
	const VkMemoryAllocateInfo pin_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = 20ull << 20,
		.memoryTypeIndex = 1,
	};
	VkDeviceMemory pin_mem = VK_NULL_HANDLE;
	VkBuffer pin_buf = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &pin_ai, NULL, &pin_mem) == VK_SUCCESS);
	assert(create_buf(dev, &pin_bci, NULL, &pin_buf) == VK_SUCCESS);
	assert(bind_buf(dev, pin_buf, pin_mem, 0) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_pin + 1 || g_mvk.live_gart != gart_before_pin + 1) {
		fprintf(stderr,
		        "Expected 20 MiB mirrored chunk (+1 vram/gart), got %d->%d / %d->%d\n",
		        vram_before_pin, g_mvk.live_vram, gart_before_pin, g_mvk.live_gart);
		failed = 1;
	}

	assert(begin_cb(pin_cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(pin_cb, VK_PIPELINE_BIND_POINT_COMPUTE, stb_pipe);
	cmd_bind_ds(pin_cb, VK_PIPELINE_BIND_POINT_COMPUTE, stb_pl, 0, 1, &stb_ds, 0, NULL);
	cmd_dispatch(pin_cb, 1, 1, 1);
	cmd_barrier(pin_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &gbar, 0, NULL, 0, NULL);
	assert(end_cb(pin_cb) == VK_SUCCESS);

	/* Free unrelated 20 MiB buffer BEFORE submitting pin_cb: chunk must stay pinned! */
	destroy_buf(dev, pin_buf, NULL);
	free_mem(dev, pin_mem, NULL);
	if (g_mvk.live_vram != vram_before_pin + 1 || g_mvk.live_gart != gart_before_pin + 1) {
		fprintf(stderr, "Unrelated mirrored chunk unmapped while pinned by CB (%d/%d)\n",
		        g_mvk.live_vram - vram_before_pin, g_mvk.live_gart - gart_before_pin);
		failed = 1;
	}

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const VkSubmitInfo si_pin = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                             .commandBufferCount = 1,
	                             .pCommandBuffers = &pin_cb};
	assert(queue_submit(q, 1, &si_pin, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_pin + 1 || g_mvk.live_gart != gart_before_pin + 1) {
		fprintf(stderr, "Pinned mirrored chunk released before CB reset (%d/%d)\n",
		        g_mvk.live_vram - vram_before_pin, g_mvk.live_gart - gart_before_pin);
		failed = 1;
	}

	/* Resetting pin_cb must drop the pin and immediately reclaim the 20 MiB chunk. */
	assert(reset_cb(pin_cb, 0) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_pin || g_mvk.live_gart != gart_before_pin) {
		fprintf(stderr, "Pinned mirrored chunk leaked after CB reset (%d/%d)\n",
		        g_mvk.live_vram - vram_before_pin, g_mvk.live_gart - gart_before_pin);
		failed = 1;
	}

	/* Queue push-stream mirror sync pin reclamation on retire + vkQueueWaitIdle. */
	assert(alloc_mem(dev, &pin_ai, NULL, &pin_mem) == VK_SUCCESS);
	assert(create_buf(dev, &pin_bci, NULL, &pin_buf) == VK_SUCCESS);
	assert(bind_buf(dev, pin_buf, pin_mem, 0) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_sib_dirty, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	destroy_buf(dev, pin_buf, NULL);
	free_mem(dev, pin_mem, NULL);
	assert(queue_wait_idle(q) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_pin || g_mvk.live_gart != gart_before_pin) {
		fprintf(stderr, "Queue mirror sync pin leaked after queue idle (%d/%d)\n",
		        g_mvk.live_vram - vram_before_pin, g_mvk.live_gart - gart_before_pin);
		failed = 1;
	}

	/* 8. Primary-to-secondary and secondary-to-secondary mirror sync in vkCmdExecuteCommands. */
	VkCommandBuffer sec_cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	const VkCommandBufferAllocateInfo sec_cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
		.commandBufferCount = 2,
	};
	assert(alloc_cb(dev, &sec_cbai, sec_cbs) == VK_SUCCESS);
	const VkCommandBufferInheritanceInfo sec_inh = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
	};
	const VkCommandBufferBeginInfo sec_bi = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
		.pInheritanceInfo = &sec_inh,
	};
	assert(begin_cb(sec_cbs[0], &sec_bi) == VK_SUCCESS);
	cmd_bind_pipe(sec_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, stb_pipe);
	cmd_bind_ds(sec_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, stb_pl, 0, 1, &stb_ds, 0, NULL);
	cmd_dispatch(sec_cbs[0], 1, 1, 1);
	assert(end_cb(sec_cbs[0]) == VK_SUCCESS);
	assert(begin_cb(sec_cbs[1], &sec_bi) == VK_SUCCESS);
	cmd_barrier(sec_cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &gbar, 0, NULL, 0, NULL);
	cmd_bind_pipe(sec_cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_dispatch(sec_cbs[1], 1, 1, 1);
	assert(end_cb(sec_cbs[1]) == VK_SUCCESS);

	VkCommandBuffer exec_cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	assert(alloc_cb(dev, &cbai, exec_cbs) == VK_SUCCESS);
	/* Control: primary runs descriptor-less dispatch -> vkCmdExecuteCommands(sec_cbs[1]) */
	assert(begin_cb(exec_cbs[0], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(exec_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_dispatch(exec_cbs[0], 1, 1, 1);
	cmd_exec_cmds(exec_cbs[0], 1, &sec_cbs[1]);
	assert(end_cb(exec_cbs[0]) == VK_SUCCESS);
	/* Primary-to-secondary: primary runs stb_ds dispatch -> vkCmdExecuteCommands(sec_cbs[1]) */
	assert(begin_cb(exec_cbs[1], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(exec_cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, stb_pipe);
	cmd_bind_ds(exec_cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, stb_pl, 0, 1, &stb_ds, 0, NULL);
	cmd_dispatch(exec_cbs[1], 1, 1, 1);
	cmd_exec_cmds(exec_cbs[1], 1, &sec_cbs[1]);
	assert(end_cb(exec_cbs[1]) == VK_SUCCESS);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const VkSubmitInfo si_p2s_clean = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                   .commandBufferCount = 1,
	                                   .pCommandBuffers = &exec_cbs[0]};
	assert(queue_submit(q, 1, &si_p2s_clean, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t p2s_clean_pushes = atomic_load(&last_exec_npushes);
	const uint32_t p2s_clean_bytes = atomic_load(&last_exec_last_push_bytes);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const VkSubmitInfo si_p2s_dirty = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                   .commandBufferCount = 1,
	                                   .pCommandBuffers = &exec_cbs[1]};
	assert(queue_submit(q, 1, &si_p2s_dirty, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	/* Secondary-to-secondary: sec_cbs[0] (stb_ds dispatch) -> sec_cbs[1] (barrier + dispatch) */
	assert(reset_cb(exec_cbs[0], 0) == VK_SUCCESS);
	assert(begin_cb(exec_cbs[0], &cbbi) == VK_SUCCESS);
	cmd_exec_cmds(exec_cbs[0], 2, sec_cbs);
	assert(end_cb(exec_cbs[0]) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_p2s_clean, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t s2s_dirty_pushes = atomic_load(&last_exec_npushes);
	if (s2s_dirty_pushes <= p2s_clean_pushes + 1u || p2s_clean_bytes == 0) {
		fprintf(stderr,
		        "Expected secondary-to-secondary inline mirror sync push (%u <= %u + 1)\n",
		        s2s_dirty_pushes, p2s_clean_pushes);
		failed = 1;
	}

	destroy_pipe(dev, stb_pipe, NULL);
	destroy_pl(dev, stb_pl, NULL);
	destroy_dsl(dev, stb_dsl, NULL);
	destroy_bv(dev, stb_bv, NULL);
	destroy_buf(dev, stb_buf, NULL);

	/* Fix 7b: When free VRAM is below the daemon's headroom reserve (24 GiB / 8 = 3 GiB),
	 * Type 1 allocation falls back cleanly to unmirrored [160, 192) GiB GART. Keep stb_dp
	 * alive across the check so OOM idle-chunk reclamation does not free its RO chunk. */
	atomic_store(&free_gib, 1);
	const int vram_before_oom_fb = g_mvk.live_vram;
	const VkMemoryAllocateInfo fb_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_fl,
		.allocationSize = 20ull << 20,
		.memoryTypeIndex = 1,
	};
	VkDeviceMemory fb_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &fb_ai, NULL, &fb_mem) == VK_SUCCESS);
	VkBuffer fb_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &bci, NULL, &fb_buf) == VK_SUCCESS);
	assert(bind_buf(dev, fb_buf, fb_mem, 0) == VK_SUCCESS);
	bdai.buffer = fb_buf;
	const VkDeviceAddress fb_va = get_bda(dev, &bdai);
	if (g_mvk.live_vram != vram_before_oom_fb || fb_va < MACNV_VK_MIRROR_VA_END ||
	    fb_va >= MACNV_VK_MIRROR_VA_START + MACNV_VK_MIRROR_VA_OFFSET) {
		fprintf(stderr, "VRAM headroom fallback mismatch: vram=%d->%d fb_va=%#llx\n",
		        vram_before_oom_fb, g_mvk.live_vram, (unsigned long long)fb_va);
		failed = 1;
	}
	destroy_buf(dev, fb_buf, NULL);
	free_mem(dev, fb_mem, NULL);
	atomic_store(&free_gib, 18);
	destroy_dp(dev, stb_dp, NULL);

	unmap_mem(dev, t1_mem);
	destroy_fence(dev, fence, NULL);
	destroy_cp(dev, cp, NULL);
	destroy_pipe(dev, comp_pipe, NULL);
	destroy_pl(dev, pl, NULL);
	destroy_sm(dev, sm, NULL);
	destroy_buf(dev, t2_buf, NULL);
	free_mem(dev, t2_mem, NULL);
	destroy_buf(dev, t1_buf, NULL);
	free_mem(dev, t1_mem, NULL);
	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);

	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after mirrored GART test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();

	/* Part B: Legacy daemon (submit_mirrors == NULL, caps == 0) exposes 2 memory types only. */
	mvk_init();
	g_mvk.gpu_auto = 1;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);
	assert(pipe(stop) == 0);
	cfg.stop_pipe_rd_fd = stop[0];
	cfg.vk = vk;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);
	pcount = 1;
	pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);
	memset(&mp, 0, sizeof(mp));
	get_mem_props(pdev, &mp);
	if (mp.memoryTypeCount != 2u ||
	    mp.memoryTypes[1].propertyFlags !=
	            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
	             VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
		fprintf(stderr, "Legacy daemon fallback mismatch: count=%u type1=%#x\n",
		        mp.memoryTypeCount,
		        mp.memoryTypeCount > 1 ? mp.memoryTypes[1].propertyFlags : 0u);
		failed = 1;
	}
	PFN_vkCreateDevice create_dev_b = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa_b =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	VkDevice dev_b = VK_NULL_HANDLE;
	const float prio_b = 1.0f;
	const VkDeviceQueueCreateInfo qci_b = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio_b,
	};
	const VkDeviceCreateInfo dci_b = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci_b,
	};
	assert(create_dev_b(pdev, &dci_b, NULL, &dev_b) == VK_SUCCESS);
	PFN_vkCreateEvent create_ev_b = (PFN_vkCreateEvent)gdpa_b(dev_b, "vkCreateEvent");
	PFN_vkDestroyEvent destroy_ev_b = (PFN_vkDestroyEvent)gdpa_b(dev_b, "vkDestroyEvent");
	PFN_vkDestroyDevice destroy_dev_b = (PFN_vkDestroyDevice)gdpa_b(dev_b, "vkDestroyDevice");
	const int unc_before_b = g_mvk.map_gart_uncached_count;
	const VkEventCreateInfo eci_b = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
	VkEvent ev_b = VK_NULL_HANDLE;
	assert(create_ev_b(dev_b, &eci_b, NULL, &ev_b) == VK_SUCCESS);
	if (g_mvk.map_gart_uncached_count <= unc_before_b) {
		fprintf(stderr, "Legacy VkEvent did not map uncached GART (%d -> %d)\n",
		        unc_before_b, g_mvk.map_gart_uncached_count);
		failed = 1;
	}
	destroy_ev_b(dev_b, ev_b, NULL);
	destroy_dev_b(dev_b, NULL);
	destroy_inst(instance, NULL);
	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	mvk_fini();

	printf("Mirrored Upload GART split heaps, flags & legacy fallback offline: %s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

/* Verify NVK_MACNV_MIRROR env + sm_86 >= 12 GiB default gating in an isolated forked child. */
static int test_mirrored_gart_gating_case(const char *icd_path, const char *env_val,
                                          uint32_t sm_ver, uint32_t vram_gib, uint32_t want_types,
                                          const char *label)
{
	const char *path = getenv("MACNV_SOCKET");
	if (!path)
		return 1;
	pid_t child = fork();
	if (child < 0)
		return 1;
	if (child > 0) {
		int failed = child_failed(child);
		(void)unlink(path);
		printf("%s offline: %s\n", label, failed ? "FAIL" : "PASS");
		return failed;
	}

	if (env_val)
		setenv("NVK_MACNV_MIRROR", env_val, 1);
	else
		unsetenv("NVK_MACNV_MIRROR");
	atomic_store(&sm_override, sm_ver);
	atomic_store(&vram_total_gib_override, vram_gib);
	atomic_store(&free_gib, vram_gib > 2u ? vram_gib - 2u : vram_gib);

	void *handle = dlopen(icd_path, RTLD_NOW | RTLD_LOCAL);
	if (!handle)
		_exit(1);
	PFN_vkGetInstanceProcAddr gipa =
		(PFN_vkGetInstanceProcAddr)dlsym(handle, "vk_icdGetInstanceProcAddr");
	if (!gipa)
		_exit(1);

	mvk_init();
	g_mvk.gpu_auto = 1;
	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	int failed = 0;
	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);
	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
		(PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
			instance, "vkGetPhysicalDeviceMemoryProperties");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");
	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);
	VkPhysicalDeviceMemoryProperties mp;
	get_mem_props(pdev, &mp);
	if (mp.memoryTypeCount != want_types) {
		fprintf(stderr, "%s expected %u memory types, got %u\n", label, want_types,
		        mp.memoryTypeCount);
		failed = 1;
	}
	destroy_inst(instance, NULL);

	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	mvk_fini();
	dlclose(handle);
	_exit(failed);
}

static int test_mirrored_gart_opt_out(const char *icd_path)
{
	return test_mirrored_gart_gating_case(icd_path, "0", 0x806, 24u, 2u,
	                                      "NVK_MACNV_MIRROR=0") ||
	       test_mirrored_gart_gating_case(icd_path, NULL, 0x809, 24u, 2u,
	                                      "sm_89 default-off") ||
	       test_mirrored_gart_gating_case(icd_path, NULL, 0x806, 8u, 2u,
	                                      "sm_86 8 GiB default-off") ||
	       test_mirrored_gart_gating_case(icd_path, "1", 0x809, 8u, 3u,
	                                      "NVK_MACNV_MIRROR=1 override");
}

/* Verify mirrored chunk cleanup when a GPU channel faults while holding a daemon mirror pin:
 *  Case 1: vkFreeMemory on a >16 MiB mirrored chunk before vkDestroyDevice hits -EIO on
 *          UNMAP; the chunk is deferred and reclaimed cleanly during vkDestroyDevice.
 *  Case 2: nvk_queue_destroy destroys exec_ctx (MACNV_OP_VK_CHAN_DESTROY) before reclaiming
 *          queue->mirror_pins so pinned mirrored chunks unmap and free cleanly.
 * Both run with VkInstance kept alive and assert zero leaked BOs/VMs immediately after
 * vkDestroyDevice. */
static int run_faulted_mirror_device_case(PFN_vkGetInstanceProcAddr gipa, VkInstance instance,
                                          VkPhysicalDevice pdev, bool queue_pin_case)
{
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
	PFN_vkMapMemory map_mem = (PFN_vkMapMemory)gdpa(dev, "vkMapMemory");
	PFN_vkUnmapMemory unmap_mem = (PFN_vkUnmapMemory)gdpa(dev, "vkUnmapMemory");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
	PFN_vkBindBufferMemory bind_buf = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
	PFN_vkCreateShaderModule create_sm =
		(PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
	PFN_vkDestroyShaderModule destroy_sm =
		(PFN_vkDestroyShaderModule)gdpa(dev, "vkDestroyShaderModule");
	PFN_vkCreatePipelineLayout create_pl =
		(PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
	PFN_vkDestroyPipelineLayout destroy_pl =
		(PFN_vkDestroyPipelineLayout)gdpa(dev, "vkDestroyPipelineLayout");
	PFN_vkCreateComputePipelines create_cp_pipe =
		(PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
	PFN_vkDestroyPipeline destroy_pipe = (PFN_vkDestroyPipeline)gdpa(dev, "vkDestroyPipeline");
	PFN_vkCreateCommandPool create_cp =
		(PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
	PFN_vkDestroyCommandPool destroy_cp =
		(PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
	PFN_vkAllocateCommandBuffers alloc_cb =
		(PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
	PFN_vkBeginCommandBuffer begin_cb =
		(PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
	PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
	PFN_vkCmdBindPipeline cmd_bind_pipe = (PFN_vkCmdBindPipeline)gdpa(dev, "vkCmdBindPipeline");
	PFN_vkCmdDispatchIndirect cmd_dispatch_indirect =
		(PFN_vkCmdDispatchIndirect)gdpa(dev, "vkCmdDispatchIndirect");
	PFN_vkCmdUpdateBuffer cmd_update_buf =
		(PFN_vkCmdUpdateBuffer)gdpa(dev, "vkCmdUpdateBuffer");
	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");

	int failed = 0;
	const VkDeviceSize big_size = 20ull << 20;
	const VkMemoryAllocateInfo big_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = big_size,
		.memoryTypeIndex = 1,
	};
	const int vram_before_big = g_mvk.live_vram;
	const int gart_before_big = g_mvk.live_gart;
	VkDeviceMemory big_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &big_ai, NULL, &big_mem) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_before_big + 1 || g_mvk.live_gart != gart_before_big + 1) {
		fprintf(stderr,
		        "Expected 20 MiB mirrored chunk (+1 vram/gart), got %d->%d / %d->%d\n",
		        vram_before_big, g_mvk.live_vram, gart_before_big, g_mvk.live_gart);
		failed = 1;
	}

	const VkBufferCreateInfo big_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = big_size,
		.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	};
	VkBuffer big_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &big_bci, NULL, &big_buf) == VK_SUCCESS);
	assert(bind_buf(dev, big_buf, big_mem, 0) == VK_SUCCESS);

	void *big_map = NULL;
	assert(map_mem(dev, big_mem, 0, 4096, 0, &big_map) == VK_SUCCESS);
	((uint32_t *)big_map)[0] = 1u;
	((uint32_t *)big_map)[1] = 1u;
	((uint32_t *)big_map)[2] = 1u;
	unmap_mem(dev, big_mem);

	VkDeviceMemory small_mem = VK_NULL_HANDLE;
	VkBuffer small_buf = VK_NULL_HANDLE;
	if (queue_pin_case) {
		const VkMemoryAllocateInfo small_ai = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
			.allocationSize = 65536,
			.memoryTypeIndex = 1,
		};
		assert(alloc_mem(dev, &small_ai, NULL, &small_mem) == VK_SUCCESS);
		const VkBufferCreateInfo small_bci = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = 65536,
			.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		};
		assert(create_buf(dev, &small_bci, NULL, &small_buf) == VK_SUCCESS);
		assert(bind_buf(dev, small_buf, small_mem, 0) == VK_SUCCESS);
	}

	VkShaderModule sm = VK_NULL_HANDLE;
	const VkShaderModuleCreateInfo smci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
	                                       .codeSize = sizeof(nop_comp_spv),
	                                       .pCode = nop_comp_spv};
	assert(create_sm(dev, &smci, NULL, &sm) == VK_SUCCESS);
	VkPipelineLayout pl = VK_NULL_HANDLE;
	const VkPipelineLayoutCreateInfo plci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	assert(create_pl(dev, &plci, NULL, &pl) == VK_SUCCESS);
	VkPipeline comp_pipe = VK_NULL_HANDLE;
	const VkComputePipelineCreateInfo pipe_ci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = sm,
	                  .pName = "main"},
		.layout = pl,
	};
	assert(create_cp_pipe(dev, VK_NULL_HANDLE, 1, &pipe_ci, NULL, &comp_pipe) == VK_SUCCESS);

	const VkCommandPoolCreateInfo cpci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = 0,
	};
	VkCommandPool cp = VK_NULL_HANDLE;
	assert(create_cp(dev, &cpci, NULL, &cp) == VK_SUCCESS);
	VkCommandBuffer cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	const VkCommandBufferAllocateInfo cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = queue_pin_case ? 2u : 1u,
	};
	assert(alloc_cb(dev, &cbai, cbs) == VK_SUCCESS);
	const VkCommandBufferBeginInfo cbbi = {.sType =
	                                               VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	if (queue_pin_case) {
		uint32_t upd[4] = {1, 2, 3, 4};
		assert(begin_cb(cbs[0], &cbbi) == VK_SUCCESS);
		cmd_update_buf(cbs[0], small_buf, 0, sizeof(upd), upd);
		assert(end_cb(cbs[0]) == VK_SUCCESS);
	}
	VkCommandBuffer shader_cb = queue_pin_case ? cbs[1] : cbs[0];
	assert(begin_cb(shader_cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(shader_cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_dispatch_indirect(shader_cb, big_buf, 0);
	assert(end_cb(shader_cb) == VK_SUCCESS);

	VkQueue q = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &q);
	VkFence fence = VK_NULL_HANDLE;
	const VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	assert(create_fence(dev, &fci, NULL, &fence) == VK_SUCCESS);

	atomic_store(&pause_gpu_retire, false);
	atomic_store(&fault_next_mirror_submit, 1u);
	const VkSubmitInfo si = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = queue_pin_case ? 2u : 1u,
		.pCommandBuffers = cbs,
	};
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	const VkResult wres = wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull);
	if (wres != VK_ERROR_DEVICE_LOST) {
		fprintf(stderr, "Faulted channel wait expected VK_ERROR_DEVICE_LOST, got %d\n",
		        wres);
		failed = 1;
	}

	/* Free the >16 MiB allocation before vkDestroyDevice while the faulted channel still
	 * holds mirror_refs > 0. In Case 1 this triggers destroy_chunk_unlocked -> -EIO ->
	 * deferred_chunks; in Case 2 the chunk remains pinned on queue->mirror_pins until
	 * nvk_queue_destroy tears down exec_ctx. */
	const int vram_before_free = g_mvk.live_vram;
	const int gart_before_free = g_mvk.live_gart;
	destroy_buf(dev, big_buf, NULL);
	free_mem(dev, big_mem, NULL);
	if (g_mvk.live_vram != vram_before_free || g_mvk.live_gart != gart_before_free) {
		fprintf(stderr,
		        "Mirrored chunk freed prematurely while channel holds mirror_refs "
		        "(vram=%d->%d gart=%d->%d)\n",
		        vram_before_free, g_mvk.live_vram, gart_before_free, g_mvk.live_gart);
		failed = 1;
	}
	if (queue_pin_case) {
		destroy_buf(dev, small_buf, NULL);
		free_mem(dev, small_mem, NULL);
	}

	destroy_fence(dev, fence, NULL);
	destroy_cp(dev, cp, NULL);
	destroy_pipe(dev, comp_pipe, NULL);
	destroy_pl(dev, pl, NULL);
	destroy_sm(dev, sm, NULL);
	destroy_dev(dev, NULL);
	atomic_store(&pause_gpu_retire, false);

	/* VkInstance is still alive; MACNV_OP_VK_DEV_DESTROY must have succeeded with zero
	 * leaked BOs, channels, syncs, or VMs. */
	if (mvk_live_total() != 0 || g_mvk.kept_sem_pages != 0 || g_mvk.order_violations != 0) {
		fprintf(stderr,
		        "Leaked resources after vkDestroyDevice (queue_pin=%d): total=%d "
		        "(vm=%d vram=%d gart=%d ch=%d sem=%d kept=%d ord=%d)\n",
		        queue_pin_case, mvk_live_total(), g_mvk.live_vms, g_mvk.live_vram,
		        g_mvk.live_gart, g_mvk.live_chans, g_mvk.live_sems, g_mvk.kept_sem_pages,
		        g_mvk.order_violations);
		failed = 1;
	}
	return failed;
}

static int test_faulted_channel_mirrored_chunk_cleanup(PFN_vkGetInstanceProcAddr gipa)
{
	mvk_init();
	g_mvk.gpu_auto = 1;
	atomic_store(&pause_gpu_retire, false);
	atomic_store(&fault_next_mirror_submit, 0u);
	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.chan_idle = mvk_chan_idle_fault_aware;
	vk_ops.chan_fence = mvk_chan_fence_fault_aware;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");
	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	int failed = run_faulted_mirror_device_case(gipa, instance, pdev, false) ||
	             run_faulted_mirror_device_case(gipa, instance, pdev, true);

	destroy_inst(instance, NULL);
	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	mvk_fini();
	printf("Faulted channel mirrored chunk cleanup offline: %s\n", failed ? "FAIL" : "PASS");
	return failed;
}

static uint32_t *captured_gpu_write_flag;
static pthread_mutex_t captured_stats_lock = PTHREAD_MUTEX_INITIALIZER;
static struct macnvd_vk_device *captured_stats_vk;
static struct macnvd_vk_mirror_stats captured_stats_snapshot;

static int gpu_info_with_stats(void *ctx, int32_t peer_pid, struct macnv_vk_info_resp *info)
{
	int rc = gpu_info(ctx, peer_pid, info);
	if (rc == 0 && captured_stats_vk != NULL) {
		struct macnvd_vk_mirror_stats snap = {0};
		macnvd_vk_get_mirror_stats(captured_stats_vk, &snap);
		pthread_mutex_lock(&captured_stats_lock);
		captured_stats_snapshot = snap;
		pthread_mutex_unlock(&captured_stats_lock);
	}
	return rc;
}

static void offline_get_mirror_stats(const char *sock_path, struct macnvd_vk_mirror_stats *out)
{
	int fd = -1;
	assert(macnv_wire_connect(sock_path, &fd) == 0);
	struct macnv_msg_hdr hdr = {
		.magic = MACNV_WIRE_MAGIC,
		.version = MACNV_WIRE_VERSION,
		.op = MACNV_OP_VK_INFO,
		.req_id = 1,
		.payload_len = 0,
	};
	assert(macnv_wire_send(fd, &hdr, NULL, NULL, 0) == 0);
	uint8_t *payload = NULL;
	assert(macnv_wire_recv(fd, &hdr, &payload, NULL, NULL, 0) == 0);
	assert(hdr.status == 0);
	free(payload);
	close(fd);
	pthread_mutex_lock(&captured_stats_lock);
	*out = captured_stats_snapshot;
	pthread_mutex_unlock(&captured_stats_lock);
}

static int mvk_map_gart_capture_flag(void *ctx, void *vm, uint64_t va, uint64_t size, void *drv,
                                     uint64_t off, uint8_t kind, bool uncached)
{
	if (drv != NULL) {
		const struct mvk_gart *g = drv;
		const uint8_t *cpu = g_mvk.slabs[g->slab].base + g->off + off;
		if (va == 0x2fffff0000ull)
			captured_gpu_write_flag = (uint32_t *)cpu;
		record_captured_gart(va, size, cpu);
	}
	return mvk_map_gart(ctx, vm, va, size, drv, off, kind, uncached);
}

/* Isolated offline checks for:
 *  1) VRAM/unmirrored atomicAdd shader with *mirror_gpu_write_flag == 0 triggers 0 drains /
 *     0 whole scans, while injecting *mirror_gpu_write_flag = 1 triggers exactly 1 drain,
 *     followed by 0 drains on the next clean submit.
 *  2) 100-frame UE5-proxy hot-path invariant: 32 MiB mirrored Upload GART + VRAM SSBO,
 *     16 KiB/frame UBO update + VRAM atomicAdd + UAV barrier + UBO read -> 0 whole_scans,
 *     0 drain_execs, exact copied_bytes, and no redundant submit-end resync push. */
static int test_mirrored_atomic_and_ue5_proxy(PFN_vkGetInstanceProcAddr gipa)
{
	static const uint32_t atom_comp_spv[] = {
		0x07230203u, 0x00010000u, 0x0008000bu, 0x00000014u, 0x00000000u, 0x00020011u,
		0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
		0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u,
		0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000004u, 0x00000011u,
		0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001ccu,
		0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u,
		0x00667542u, 0x00040006u, 0x00000008u, 0x00000000u, 0x00000077u, 0x00030005u,
		0x0000000au, 0x00000000u, 0x00040047u, 0x00000007u, 0x00000006u, 0x00000004u,
		0x00030047u, 0x00000008u, 0x00000003u, 0x00050048u, 0x00000008u, 0x00000000u,
		0x00000023u, 0x00000000u, 0x00040047u, 0x0000000au, 0x00000021u, 0x00000000u,
		0x00040047u, 0x0000000au, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000013u,
		0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
		0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x0003001du,
		0x00000007u, 0x00000006u, 0x0003001eu, 0x00000008u, 0x00000007u, 0x00040020u,
		0x00000009u, 0x00000002u, 0x00000008u, 0x0004003bu, 0x00000009u, 0x0000000au,
		0x00000002u, 0x00040015u, 0x0000000bu, 0x00000020u, 0x00000001u, 0x0004002bu,
		0x0000000bu, 0x0000000cu, 0x00000000u, 0x00040020u, 0x0000000du, 0x00000002u,
		0x00000006u, 0x0004002bu, 0x00000006u, 0x0000000fu, 0x00000001u, 0x0004002bu,
		0x00000006u, 0x00000010u, 0x00000000u, 0x00040017u, 0x00000012u, 0x00000006u,
		0x00000003u, 0x0006002cu, 0x00000012u, 0x00000013u, 0x0000000fu, 0x0000000fu,
		0x0000000fu, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
		0x000200f8u, 0x00000005u, 0x00060041u, 0x0000000du, 0x0000000eu, 0x0000000au,
		0x0000000cu, 0x0000000cu, 0x000700eau, 0x00000006u, 0x00000011u, 0x0000000eu,
		0x0000000fu, 0x00000010u, 0x0000000fu, 0x000100fdu, 0x00010038u,
	};
	static const uint32_t store_comp_spv[] = {
		0x07230203u, 0x00010000u, 0x0008000bu, 0x00000013u, 0x00000000u, 0x00020011u,
		0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
		0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u,
		0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000004u, 0x00000011u,
		0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001ccu,
		0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u,
		0x00667542u, 0x00040006u, 0x00000008u, 0x00000000u, 0x00000077u, 0x00030005u,
		0x0000000au, 0x00000000u, 0x00040047u, 0x00000007u, 0x00000006u, 0x00000004u,
		0x00030047u, 0x00000008u, 0x00000003u, 0x00050048u, 0x00000008u, 0x00000000u,
		0x00000023u, 0x00000000u, 0x00040047u, 0x0000000au, 0x00000021u, 0x00000000u,
		0x00040047u, 0x0000000au, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000012u,
		0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u,
		0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x0003001du,
		0x00000007u, 0x00000006u, 0x0003001eu, 0x00000008u, 0x00000007u, 0x00040020u,
		0x00000009u, 0x00000002u, 0x00000008u, 0x0004003bu, 0x00000009u, 0x0000000au,
		0x00000002u, 0x00040015u, 0x0000000bu, 0x00000020u, 0x00000001u, 0x0004002bu,
		0x0000000bu, 0x0000000cu, 0x00000000u, 0x0004002bu, 0x00000006u, 0x0000000du,
		0x0000002au, 0x00040020u, 0x0000000eu, 0x00000002u, 0x00000006u, 0x00040017u,
		0x00000010u, 0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x00000011u,
		0x00000001u, 0x0006002cu, 0x00000010u, 0x00000012u, 0x00000011u, 0x00000011u,
		0x00000011u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
		0x000200f8u, 0x00000005u, 0x00060041u, 0x0000000eu, 0x0000000fu, 0x0000000au,
		0x0000000cu, 0x0000000cu, 0x0003003eu, 0x0000000fu, 0x0000000du, 0x000100fdu,
		0x00010038u,
	};
	static const uint32_t ubo_read_spv[] = {
		0x07230203u, 0x00010000u, 0x0008000bu, 0x00000019u, 0x00000000u, 0x00020011u,
		0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
		0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0005000fu, 0x00000005u,
		0x00000004u, 0x6e69616du, 0x00000000u, 0x00060010u, 0x00000004u, 0x00000011u,
		0x00000001u, 0x00000001u, 0x00000001u, 0x00030003u, 0x00000002u, 0x000001c2u,
		0x00040005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x00030005u, 0x00000008u,
		0x0074754fu, 0x00040006u, 0x00000008u, 0x00000000u, 0x0000006fu, 0x00030005u,
		0x0000000au, 0x00000000u, 0x00030005u, 0x0000000eu, 0x006f6255u, 0x00040006u,
		0x0000000eu, 0x00000000u, 0x00000076u, 0x00030005u, 0x00000010u, 0x00000000u,
		0x00040047u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000008u,
		0x00000003u, 0x00040048u, 0x00000008u, 0x00000000u, 0x00000019u, 0x00050048u,
		0x00000008u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x0000000au,
		0x00000019u, 0x00040047u, 0x0000000au, 0x00000021u, 0x00000001u, 0x00040047u,
		0x0000000au, 0x00000022u, 0x00000000u, 0x00030047u, 0x0000000eu, 0x00000002u,
		0x00050048u, 0x0000000eu, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u,
		0x00000010u, 0x00000021u, 0x00000000u, 0x00040047u, 0x00000010u, 0x00000022u,
		0x00000000u, 0x00040047u, 0x00000018u, 0x0000000bu, 0x00000019u, 0x00020013u,
		0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u,
		0x00000020u, 0x00000000u, 0x0003001du, 0x00000007u, 0x00000006u, 0x0003001eu,
		0x00000008u, 0x00000007u, 0x00040020u, 0x00000009u, 0x00000002u, 0x00000008u,
		0x0004003bu, 0x00000009u, 0x0000000au, 0x00000002u, 0x00040015u, 0x0000000bu,
		0x00000020u, 0x00000001u, 0x0004002bu, 0x0000000bu, 0x0000000cu, 0x00000000u,
		0x00040017u, 0x0000000du, 0x00000006u, 0x00000004u, 0x0003001eu, 0x0000000eu,
		0x0000000du, 0x00040020u, 0x0000000fu, 0x00000002u, 0x0000000eu, 0x0004003bu,
		0x0000000fu, 0x00000010u, 0x00000002u, 0x0004002bu, 0x00000006u, 0x00000011u,
		0x00000000u, 0x00040020u, 0x00000012u, 0x00000002u, 0x00000006u, 0x00040017u,
		0x00000016u, 0x00000006u, 0x00000003u, 0x0004002bu, 0x00000006u, 0x00000017u,
		0x00000001u, 0x0006002cu, 0x00000016u, 0x00000018u, 0x00000017u, 0x00000017u,
		0x00000017u, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u,
		0x000200f8u, 0x00000005u, 0x00060041u, 0x00000012u, 0x00000013u, 0x00000010u,
		0x0000000cu, 0x00000011u, 0x0004003du, 0x00000006u, 0x00000014u, 0x00000013u,
		0x00060041u, 0x00000012u, 0x00000015u, 0x0000000au, 0x0000000cu, 0x0000000cu,
		0x0003003eu, 0x00000015u, 0x00000014u, 0x000100fdu, 0x00010038u,
	};

	unsetenv("NVK_MACNV_MIRROR");
	atomic_store(&sm_override, 0);
	atomic_store(&vram_total_gib_override, 0);
	atomic_store(&free_gib, 18);
	mvk_init();
	g_mvk.gpu_auto = 1;
	atomic_store(&pause_gpu_retire, false);
	atomic_store(&fault_next_mirror_submit, 0u);
	captured_gpu_write_flag = NULL;
	captured_stats_vk = NULL;
	memset(&captured_stats_snapshot, 0, sizeof(captured_stats_snapshot));
	captured_gart_map_count = 0;
	captured_push_nwords = 0;
	atomic_store(&capture_push_words_enabled, false);

	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info_with_stats;
	vk_ops.map_gart = mvk_map_gart_capture_flag;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);
	captured_stats_vk = vk;

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");
	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	VkPhysicalDeviceVulkan13Features v13_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		.pipelineCreationCacheControl = VK_TRUE,
		.synchronization2 = VK_TRUE,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &v13_feat,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
	PFN_vkMapMemory map_mem = (PFN_vkMapMemory)gdpa(dev, "vkMapMemory");
	PFN_vkUnmapMemory unmap_mem = (PFN_vkUnmapMemory)gdpa(dev, "vkUnmapMemory");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
	PFN_vkBindBufferMemory bind_buf = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
	PFN_vkCreateDescriptorSetLayout create_dsl =
		(PFN_vkCreateDescriptorSetLayout)gdpa(dev, "vkCreateDescriptorSetLayout");
	PFN_vkDestroyDescriptorSetLayout destroy_dsl =
		(PFN_vkDestroyDescriptorSetLayout)gdpa(dev, "vkDestroyDescriptorSetLayout");
	PFN_vkCreateDescriptorPool create_dp =
		(PFN_vkCreateDescriptorPool)gdpa(dev, "vkCreateDescriptorPool");
	PFN_vkDestroyDescriptorPool destroy_dp =
		(PFN_vkDestroyDescriptorPool)gdpa(dev, "vkDestroyDescriptorPool");
	PFN_vkAllocateDescriptorSets alloc_ds =
		(PFN_vkAllocateDescriptorSets)gdpa(dev, "vkAllocateDescriptorSets");
	PFN_vkUpdateDescriptorSets update_ds =
		(PFN_vkUpdateDescriptorSets)gdpa(dev, "vkUpdateDescriptorSets");
	PFN_vkCreateShaderModule create_sm =
		(PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
	PFN_vkDestroyShaderModule destroy_sm =
		(PFN_vkDestroyShaderModule)gdpa(dev, "vkDestroyShaderModule");
	PFN_vkCreatePipelineLayout create_pl =
		(PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
	PFN_vkDestroyPipelineLayout destroy_pl =
		(PFN_vkDestroyPipelineLayout)gdpa(dev, "vkDestroyPipelineLayout");
	PFN_vkCreateComputePipelines create_cp_pipe =
		(PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
	PFN_vkDestroyPipeline destroy_pipe = (PFN_vkDestroyPipeline)gdpa(dev, "vkDestroyPipeline");
	PFN_vkCreateCommandPool create_cp =
		(PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
	PFN_vkDestroyCommandPool destroy_cp =
		(PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
	PFN_vkAllocateCommandBuffers alloc_cb =
		(PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
	PFN_vkBeginCommandBuffer begin_cb =
		(PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
	PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
	PFN_vkCmdBindPipeline cmd_bind_pipe = (PFN_vkCmdBindPipeline)gdpa(dev, "vkCmdBindPipeline");
	PFN_vkCmdBindDescriptorSets cmd_bind_ds =
		(PFN_vkCmdBindDescriptorSets)gdpa(dev, "vkCmdBindDescriptorSets");
	PFN_vkCmdDispatch cmd_dispatch = (PFN_vkCmdDispatch)gdpa(dev, "vkCmdDispatch");
	PFN_vkCmdPipelineBarrier cmd_barrier =
		(PFN_vkCmdPipelineBarrier)gdpa(dev, "vkCmdPipelineBarrier");
	PFN_vkCmdPipelineBarrier2 cmd_barrier2 =
		(PFN_vkCmdPipelineBarrier2)gdpa(dev, "vkCmdPipelineBarrier2");
	PFN_vkCmdFillBuffer cmd_fill = (PFN_vkCmdFillBuffer)gdpa(dev, "vkCmdFillBuffer");
	assert(cmd_barrier2 != NULL && cmd_fill != NULL);
	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkResetFences reset_fences = (PFN_vkResetFences)gdpa(dev, "vkResetFences");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");

	int failed = 0;
	if (!captured_gpu_write_flag) {
		fprintf(stderr, "Failed to capture mirror_gpu_write_flag mapping\n");
		failed = 1;
	}

	VkQueue q = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &q);
	VkFence fence = VK_NULL_HANDLE;
	const VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	assert(create_fence(dev, &fci, NULL, &fence) == VK_SUCCESS);

	const VkDeviceSize ubo_size = 32ull << 20;
	const VkMemoryAllocateInfo ubo_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = ubo_size,
		.memoryTypeIndex = 1,
	};
	VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &ubo_ai, NULL, &ubo_mem) == VK_SUCCESS);
	uint8_t *ubo_map = NULL;
	assert(map_mem(dev, ubo_mem, 0, ubo_size, 0, (void **)&ubo_map) == VK_SUCCESS);
	memset(ubo_map, 0, ubo_size);

	const VkBufferCreateInfo ubo_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = ubo_size,
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	};
	VkBuffer ubo_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &ubo_bci, NULL, &ubo_buf) == VK_SUCCESS);
	assert(bind_buf(dev, ubo_buf, ubo_mem, 0) == VK_SUCCESS);

	const VkMemoryAllocateInfo vram_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = 4096,
		.memoryTypeIndex = 0,
	};
	VkDeviceMemory vram_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &vram_ai, NULL, &vram_mem) == VK_SUCCESS);
	const VkBufferCreateInfo ssbo_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 4096,
		.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	};
	VkBuffer vram_buf = VK_NULL_HANDLE, out_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &ssbo_bci, NULL, &vram_buf) == VK_SUCCESS);
	assert(bind_buf(dev, vram_buf, vram_mem, 0) == VK_SUCCESS);
	VkDeviceMemory out_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &vram_ai, NULL, &out_mem) == VK_SUCCESS);
	assert(create_buf(dev, &ssbo_bci, NULL, &out_buf) == VK_SUCCESS);
	assert(bind_buf(dev, out_buf, out_mem, 0) == VK_SUCCESS);

	const VkDescriptorSetLayoutBinding ssbo_bind = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	const VkDescriptorSetLayoutCreateInfo ssbo_dslci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &ssbo_bind,
	};
	VkDescriptorSetLayout ssbo_dsl = VK_NULL_HANDLE;
	assert(create_dsl(dev, &ssbo_dslci, NULL, &ssbo_dsl) == VK_SUCCESS);

	const VkDescriptorSetLayoutBinding ubo_binds[2] = {
		{.binding = 0,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
		{.binding = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
	};
	const VkDescriptorSetLayoutCreateInfo ubo_dslci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 2,
		.pBindings = ubo_binds,
	};
	VkDescriptorSetLayout ubo_dsl = VK_NULL_HANDLE;
	assert(create_dsl(dev, &ubo_dslci, NULL, &ubo_dsl) == VK_SUCCESS);

	const VkDescriptorPoolSize dp_sizes[2] = {
		{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2},
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1},
	};
	const VkDescriptorPoolCreateInfo dpci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 2,
		.poolSizeCount = 2,
		.pPoolSizes = dp_sizes,
	};
	VkDescriptorPool dp = VK_NULL_HANDLE;
	assert(create_dp(dev, &dpci, NULL, &dp) == VK_SUCCESS);
	VkDescriptorSet ssbo_ds = VK_NULL_HANDLE, ubo_ds = VK_NULL_HANDLE;
	const VkDescriptorSetAllocateInfo ssbo_dsai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = dp,
		.descriptorSetCount = 1,
		.pSetLayouts = &ssbo_dsl,
	};
	const VkDescriptorSetAllocateInfo ubo_dsai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = dp,
		.descriptorSetCount = 1,
		.pSetLayouts = &ubo_dsl,
	};
	assert(alloc_ds(dev, &ssbo_dsai, &ssbo_ds) == VK_SUCCESS);
	assert(alloc_ds(dev, &ubo_dsai, &ubo_ds) == VK_SUCCESS);

	const VkDescriptorBufferInfo dbi_vram = {.buffer = vram_buf, .offset = 0, .range = 4096};
	const VkDescriptorBufferInfo dbi_ubo = {.buffer = ubo_buf, .offset = 0, .range = 16384};
	const VkDescriptorBufferInfo dbi_out = {.buffer = out_buf, .offset = 0, .range = 4096};
	const VkWriteDescriptorSet d_writes[3] = {
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = ssbo_ds,
	         .dstBinding = 0,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .pBufferInfo = &dbi_vram},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = ubo_ds,
	         .dstBinding = 0,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .pBufferInfo = &dbi_ubo},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = ubo_ds,
	         .dstBinding = 1,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .pBufferInfo = &dbi_out},
	};
	update_ds(dev, 3, d_writes, 0, NULL);

	const VkPipelineLayoutCreateInfo ssbo_plci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &ssbo_dsl,
	};
	const VkPipelineLayoutCreateInfo ubo_plci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &ubo_dsl,
	};
	VkPipelineLayout ssbo_pl = VK_NULL_HANDLE, ubo_pl = VK_NULL_HANDLE;
	assert(create_pl(dev, &ssbo_plci, NULL, &ssbo_pl) == VK_SUCCESS);
	assert(create_pl(dev, &ubo_plci, NULL, &ubo_pl) == VK_SUCCESS);

	VkShaderModule atom_sm = VK_NULL_HANDLE, store_sm = VK_NULL_HANDLE, ubo_sm = VK_NULL_HANDLE;
	const VkShaderModuleCreateInfo atom_smci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = sizeof(atom_comp_spv),
		.pCode = atom_comp_spv,
	};
	const VkShaderModuleCreateInfo store_smci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = sizeof(store_comp_spv),
		.pCode = store_comp_spv,
	};
	const VkShaderModuleCreateInfo ubo_smci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = sizeof(ubo_read_spv),
		.pCode = ubo_read_spv,
	};
	assert(create_sm(dev, &atom_smci, NULL, &atom_sm) == VK_SUCCESS);
	assert(create_sm(dev, &store_smci, NULL, &store_sm) == VK_SUCCESS);
	assert(create_sm(dev, &ubo_smci, NULL, &ubo_sm) == VK_SUCCESS);

	VkPipeline atom_pipe = VK_NULL_HANDLE, store_pipe = VK_NULL_HANDLE,
		   ubo_pipe = VK_NULL_HANDLE;
	const VkComputePipelineCreateInfo atom_pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = atom_sm,
	                  .pName = "main"},
		.layout = ssbo_pl,
	};
	const VkComputePipelineCreateInfo store_pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = store_sm,
	                  .pName = "main"},
		.layout = ssbo_pl,
	};
	const VkComputePipelineCreateInfo ubo_pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = ubo_sm,
	                  .pName = "main"},
		.layout = ubo_pl,
	};
	assert(create_cp_pipe(dev, VK_NULL_HANDLE, 1, &atom_pci, NULL, &atom_pipe) == VK_SUCCESS);
	assert(create_cp_pipe(dev, VK_NULL_HANDLE, 1, &store_pci, NULL, &store_pipe) == VK_SUCCESS);
	assert(create_cp_pipe(dev, VK_NULL_HANDLE, 1, &ubo_pci, NULL, &ubo_pipe) == VK_SUCCESS);

	const VkCommandPoolCreateInfo cpci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = 0,
	};
	VkCommandPool cp = VK_NULL_HANDLE;
	assert(create_cp(dev, &cpci, NULL, &cp) == VK_SUCCESS);
	VkCommandBuffer cbs[5] = {0};
	const VkCommandBufferAllocateInfo cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 5,
	};
	assert(alloc_cb(dev, &cbai, cbs) == VK_SUCCESS);
	const VkCommandBufferBeginInfo cbbi = {.sType =
	                                               VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

	/* cbs[0]: pure store on VRAM SSBO. */
	assert(begin_cb(cbs[0], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, store_pipe);
	cmd_bind_ds(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_pl, 0, 1, &ssbo_ds, 0, NULL);
	cmd_dispatch(cbs[0], 1, 1, 1);
	assert(end_cb(cbs[0]) == VK_SUCCESS);

	/* cbs[1]: atomicAdd on VRAM SSBO (no intra-CB barrier -> submit-end predicated sync). */
	assert(begin_cb(cbs[1], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, atom_pipe);
	cmd_bind_ds(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_pl, 0, 1, &ssbo_ds, 0, NULL);
	cmd_dispatch(cbs[1], 1, 1, 1);
	assert(end_cb(cbs[1]) == VK_SUCCESS);

	/* cbs[2]: UBO reader dispatch. */
	assert(begin_cb(cbs[2], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[2], VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pipe);
	cmd_bind_ds(cbs[2], VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pl, 0, 1, &ubo_ds, 0, NULL);
	cmd_dispatch(cbs[2], 1, 1, 1);
	assert(end_cb(cbs[2]) == VK_SUCCESS);

	/* cbs[3]: atomicAdd on VRAM SSBO + UBO reader WITHOUT barrier (has submit-end push). */
	assert(begin_cb(cbs[3], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[3], VK_PIPELINE_BIND_POINT_COMPUTE, atom_pipe);
	cmd_bind_ds(cbs[3], VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_pl, 0, 1, &ssbo_ds, 0, NULL);
	cmd_dispatch(cbs[3], 1, 1, 1);
	cmd_bind_pipe(cbs[3], VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pipe);
	cmd_bind_ds(cbs[3], VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pl, 0, 1, &ubo_ds, 0, NULL);
	cmd_dispatch(cbs[3], 1, 1, 1);
	assert(end_cb(cbs[3]) == VK_SUCCESS);

	/* cbs[4]: UE5-proxy CB: VRAM atomicAdd + UAV barrier + UBO reader (clears pending). */
	assert(begin_cb(cbs[4], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[4], VK_PIPELINE_BIND_POINT_COMPUTE, atom_pipe);
	cmd_bind_ds(cbs[4], VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_pl, 0, 1, &ssbo_ds, 0, NULL);
	cmd_dispatch(cbs[4], 1, 1, 1);
	const VkMemoryBarrier uav_bar = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT,
	};
	cmd_barrier(cbs[4], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &uav_bar, 0, NULL, 0, NULL);
	cmd_bind_pipe(cbs[4], VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pipe);
	cmd_bind_ds(cbs[4], VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pl, 0, 1, &ubo_ds, 0, NULL);
	cmd_dispatch(cbs[4], 1, 1, 1);
	assert(end_cb(cbs[4]) == VK_SUCCESS);

	/* 1. Isolated VRAM atomicAdd with *mirror_gpu_write_flag == 0 -> 0 drains, 0 whole scans. */
	const VkSubmitInfo si_store = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                               .commandBufferCount = 1,
	                               .pCommandBuffers = &cbs[0]};
	const VkSubmitInfo si_atom = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                              .commandBufferCount = 1,
	                              .pCommandBuffers = &cbs[1]};
	const VkSubmitInfo si_ubo = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                             .commandBufferCount = 1,
	                             .pCommandBuffers = &cbs[2]};
	const VkSubmitInfo si_no_bar = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                .commandBufferCount = 1,
	                                .pCommandBuffers = &cbs[3]};
	const VkSubmitInfo si_frame = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                               .commandBufferCount = 1,
	                               .pCommandBuffers = &cbs[4]};

	/* Warm up initial zero sync for the 32 MiB BO. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_ubo, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_npushes, 0);
	assert(queue_submit(q, 1, &si_store, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t store_npushes = atomic_load(&last_exec_npushes);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_npushes, 0);
	assert(queue_submit(q, 1, &si_atom, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t atom_npushes = atomic_load(&last_exec_npushes);
	if (atom_npushes <= store_npushes) {
		fprintf(stderr, "atomicAdd shader did not emit predicated CE resync (%u <= %u)\n",
		        atom_npushes, store_npushes);
		failed = 1;
	}

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_ubo, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats st0 = {0};
	offline_get_mirror_stats(path, &st0);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    st0.drain_execs != 0 || st0.whole_scans != 0) {
		fprintf(stderr,
		        "VRAM atomicAdd falsely triggered drain/whole_scan: flags=%#x "
		        "drain_execs=%llu whole_scans=%llu\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)st0.drain_execs,
		        (unsigned long long)st0.whole_scans);
		failed = 1;
	}

	/* Inject *mirror_gpu_write_flag = 1 -> triggers exactly 1 drain, then 0 drains next. */
	if (captured_gpu_write_flag)
		__atomic_store_n(captured_gpu_write_flag, 1u, __ATOMIC_RELEASE);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_ubo, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats st1 = {0};
	offline_get_mirror_stats(path, &st1);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    st1.drain_execs != 1u || st1.whole_scans != 1u || st1.drain_ranged_scans != 1u ||
	    st1.drain_whole_scans != 0u ||
	    (captured_gpu_write_flag &&
	     __atomic_load_n(captured_gpu_write_flag, __ATOMIC_ACQUIRE) != 0u)) {
		fprintf(stderr,
		        "Injected mirror_gpu_write_flag did not trigger single ranged drain: "
		        "flags=%#x drain_execs=%llu whole_scans=%llu drain_ranged=%llu "
		        "drain_whole=%llu flag=%u\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)st1.drain_execs,
		        (unsigned long long)st1.whole_scans,
		        (unsigned long long)st1.drain_ranged_scans,
		        (unsigned long long)st1.drain_whole_scans,
		        captured_gpu_write_flag ? *captured_gpu_write_flag : 0u);
		failed = 1;
	}

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_ubo, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats st2 = {0};
	offline_get_mirror_stats(path, &st2);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    st2.drain_execs != 1u || st2.whole_scans != 1u || st2.drain_ranged_scans != 1u ||
	    st2.drain_whole_scans != 0u) {
		fprintf(stderr,
		        "Subsequent clean submit drained unexpectedly: flags=%#x "
		        "drain_execs=%llu whole_scans=%llu drain_ranged=%llu drain_whole=%llu\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)st2.drain_execs,
		        (unsigned long long)st2.whole_scans,
		        (unsigned long long)st2.drain_ranged_scans,
		        (unsigned long long)st2.drain_whole_scans);
		failed = 1;
	}

	/* 2. Verify intra-CB barrier clears pending_non_comm_atomic (no submit-end resync push). */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_npushes, 0);
	assert(queue_submit(q, 1, &si_no_bar, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t no_bar_npushes = atomic_load(&last_exec_npushes);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_npushes, 0);
	assert(queue_submit(q, 1, &si_frame, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint32_t bar_npushes = atomic_load(&last_exec_npushes);
	if (bar_npushes >= no_bar_npushes) {
		fprintf(stderr,
		        "Intra-CB barrier failed to suppress redundant submit-end resync "
		        "(bar=%u >= no_bar=%u)\n",
		        bar_npushes, no_bar_npushes);
		failed = 1;
	}

	/* 3. 100-frame UE5-proxy hot-path invariant: 16 KiB/frame dirty -> 0 whole_scans,
	 *    0 drain_execs, exact copied_bytes = 100 * 16 KiB. */
	struct macnvd_vk_mirror_stats base = {0}, end = {0};
	offline_get_mirror_stats(path, &base);
	for (uint32_t f = 0; f < 100u; f++) {
		memset(ubo_map, (int)(0x21u + f), 16384u);
		assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
		atomic_store(&last_exec_npushes, 0);
		assert(queue_submit(q, 1, &si_frame, fence) == VK_SUCCESS);
		assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
		if (atomic_load(&last_exec_npushes) != bar_npushes) {
			fprintf(stderr, "Frame %u emitted unexpected extra push (%u != %u)\n", f,
			        atomic_load(&last_exec_npushes), bar_npushes);
			failed = 1;
			break;
		}
	}
	offline_get_mirror_stats(path, &end);
	if (end.whole_scans != base.whole_scans || end.drain_execs != base.drain_execs ||
	    end.copied_bytes != base.copied_bytes + 100ull * 16384ull) {
		fprintf(stderr,
		        "UE5-proxy 100-frame invariant mismatch: whole_scans=%llu->%llu "
		        "drain_execs=%llu->%llu copied_bytes=%llu->%llu (want +%llu)\n",
		        (unsigned long long)base.whole_scans, (unsigned long long)end.whole_scans,
		        (unsigned long long)base.drain_execs, (unsigned long long)end.drain_execs,
		        (unsigned long long)base.copied_bytes, (unsigned long long)end.copied_bytes,
		        100ull * 16384ull);
		failed = 1;
	}

	/* 4. Split barriers after atom_pipe must preserve remaining post-mirror-sync engine/cache
	 *    invalidations across compute -> 3D -> descriptor_buffer barriers without emitting a
	 *    second NV90B5 copy sequence or post-CE WFI. */
	VkCommandBuffer extra_cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	const VkCommandBufferAllocateInfo extra_cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 2,
	};
	assert(alloc_cb(dev, &extra_cbai, extra_cbs) == VK_SUCCESS);

	assert(begin_cb(extra_cbs[0], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(extra_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, atom_pipe);
	cmd_bind_ds(extra_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_pl, 0, 1, &ssbo_ds, 0, NULL);
	cmd_dispatch(extra_cbs[0], 1, 1, 1);
	const VkMemoryBarrier2 split_b1 = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
		.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
	};
	const VkDependencyInfo split_dep1 = {
		.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.memoryBarrierCount = 1,
		.pMemoryBarriers = &split_b1,
	};
	cmd_barrier2(extra_cbs[0], &split_dep1);
	const VkMemoryBarrier2 split_b2 = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
		.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
	};
	const VkDependencyInfo split_dep2 = {
		.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.memoryBarrierCount = 1,
		.pMemoryBarriers = &split_b2,
	};
	cmd_barrier2(extra_cbs[0], &split_dep2);
	const VkMemoryBarrier2 split_b3 = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
		.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		.dstAccessMask = VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT,
	};
	const VkDependencyInfo split_dep3 = {
		.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.memoryBarrierCount = 1,
		.pMemoryBarriers = &split_b3,
	};
	cmd_barrier2(extra_cbs[0], &split_dep3);
	assert(end_cb(extra_cbs[0]) == VK_SUCCESS);

	captured_push_nwords = 0;
	atomic_store(&capture_push_words_enabled, true);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const VkSubmitInfo si_split = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &extra_cbs[0],
	};
	assert(queue_submit(q, 1, &si_split, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	atomic_store(&capture_push_words_enabled, false);

	uint32_t split_pred_count = 0, split_comp_inval = 0, split_3d_const_inval = 0;
	uint32_t split_3d_tic = 0, split_3d_tsc = 0;
	int32_t first_comp_inval_dw = -1, late_ce_after_comp = 0;
	for (uint32_t wi = 0; wi < captured_push_nwords;) {
		const uint32_t hdr = captured_push_words[wi];
		const uint32_t sec_op = (hdr >> 29) & 0x7u;
		const uint32_t cnt_or_data = (hdr >> 16) & 0x1fffu;
		const uint32_t subc = (hdr >> 13) & 0x7u;
		const uint32_t mthd = (hdr & 0xfffu) << 2;
		uint32_t step = 1u;
		if (sec_op == 1u || sec_op == 3u || sec_op == 5u)
			step += cnt_or_data;
		if (sec_op == 4u) {
			if (split_pred_count > 0u && subc == 1u && mthd == 0x1698u &&
			    cnt_or_data == 0x1010u) {
				split_comp_inval++;
				if (first_comp_inval_dw < 0)
					first_comp_inval_dw = (int32_t)wi;
			}
			if (subc == 0u && mthd == 0x0da4u && cnt_or_data == 0x1010u &&
			    first_comp_inval_dw >= 0) {
				split_3d_const_inval++;
			}
			if (subc == 0u && mthd == 0x1428u && first_comp_inval_dw >= 0)
				split_3d_tic++;
			if (subc == 0u && mthd == 0x1424u && first_comp_inval_dw >= 0)
				split_3d_tsc++;
			if (subc == 4u && (mthd == 0x0050u || mthd == 0x0300u) &&
			    first_comp_inval_dw >= 0) {
				late_ce_after_comp++;
			}
		} else if (sec_op == 1u) {
			if (subc == 4u && mthd == 0x0254u && cnt_or_data == 3u &&
			    wi + 3u < captured_push_nwords && captured_push_words[wi + 3u] == 4u) {
				split_pred_count++;
			}
			if (subc == 4u && mthd == 0x0300u && first_comp_inval_dw >= 0)
				late_ce_after_comp++;
		}
		wi += step;
	}
	if (split_pred_count != 1u || split_comp_inval != 1u || split_3d_const_inval < 1u ||
	    split_3d_tic != 1u || split_3d_tsc != 1u || late_ce_after_comp != 0) {
		fprintf(stderr,
		        "Split barrier pushbuffer mismatch: pred=%u comp=%u 3d_const=%u "
		        "tic=%u tsc=%u late_ce=%d (nwords=%u)\n",
		        split_pred_count, split_comp_inval, split_3d_const_inval, split_3d_tic,
		        split_3d_tsc, late_ce_after_comp, captured_push_nwords);
		failed = 1;
	}

	/* 5. Unconditional sync_all_mirrored after atom_pipe + vkCmdWaitEvents2(HOST_WRITE) must
	 *    emit both pre-DMA SUBC_NV90B5 SET_REFERENCE WFI and 4-byte CE zero-copy to
	 *    NVK_MIRROR_NON_COMM_FLAG_VA (0x3800000000). */
	PFN_vkCreateEvent create_event = (PFN_vkCreateEvent)gdpa(dev, "vkCreateEvent");
	PFN_vkDestroyEvent destroy_event = (PFN_vkDestroyEvent)gdpa(dev, "vkDestroyEvent");
	PFN_vkSetEvent set_event = (PFN_vkSetEvent)gdpa(dev, "vkSetEvent");
	PFN_vkCmdWaitEvents2 cmd_wait_events2 = (PFN_vkCmdWaitEvents2)gdpa(dev, "vkCmdWaitEvents2");
	assert(create_event && destroy_event && set_event && cmd_wait_events2);
	VkEvent uncond_ev = VK_NULL_HANDLE;
	assert(create_event(dev, &(VkEventCreateInfo){.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO},
	                    NULL, &uncond_ev) == VK_SUCCESS);
	assert(set_event(dev, uncond_ev) == VK_SUCCESS);
	assert(begin_cb(extra_cbs[1], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(extra_cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, atom_pipe);
	cmd_bind_ds(extra_cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_pl, 0, 1, &ssbo_ds, 0, NULL);
	cmd_dispatch(extra_cbs[1], 1, 1, 1);
	const VkMemoryBarrier2 uncond_b = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
		.srcStageMask =
			VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
	};
	const VkDependencyInfo uncond_dep = {
		.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.memoryBarrierCount = 1,
		.pMemoryBarriers = &uncond_b,
	};
	cmd_wait_events2(extra_cbs[1], 1, &uncond_ev, &uncond_dep);
	cmd_bind_pipe(extra_cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pipe);
	cmd_bind_ds(extra_cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pl, 0, 1, &ubo_ds, 0, NULL);
	cmd_dispatch(extra_cbs[1], 1, 1, 1);
	assert(end_cb(extra_cbs[1]) == VK_SUCCESS);

	captured_push_nwords = 0;
	atomic_store(&capture_push_words_enabled, true);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const VkSubmitInfo si_uncond = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &extra_cbs[1],
	};
	assert(queue_submit(q, 1, &si_uncond, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	atomic_store(&capture_push_words_enabled, false);
	destroy_event(dev, uncond_ev, NULL);

	int32_t pre_wfi_dw = -1, flag_zero_copy_dw = -1, post_wfi_dw = -1;
	uint32_t uncond_render_enable = 0;
	for (uint32_t wi = 0; wi < captured_push_nwords;) {
		const uint32_t hdr = captured_push_words[wi];
		const uint32_t sec_op = (hdr >> 29) & 0x7u;
		const uint32_t cnt_or_data = (hdr >> 16) & 0x1fffu;
		const uint32_t subc = (hdr >> 13) & 0x7u;
		const uint32_t mthd = (hdr & 0xfffu) << 2;
		uint32_t step = 1u;
		if (sec_op == 1u || sec_op == 3u || sec_op == 5u)
			step += cnt_or_data;
		if (sec_op == 4u && subc == 4u && mthd == 0x0050u) {
			if (pre_wfi_dw < 0)
				pre_wfi_dw = (int32_t)wi;
			else if (flag_zero_copy_dw >= 0 && post_wfi_dw < 0)
				post_wfi_dw = (int32_t)wi;
		} else if (sec_op == 1u && subc == 4u && (mthd == 0x0254u || mthd == 0x025cu)) {
			uncond_render_enable++;
		} else if (sec_op == 1u && subc == 4u && mthd == 0x0400u && cnt_or_data == 8u &&
		           wi + 8u < captured_push_nwords) {
			const uint32_t out_hi = captured_push_words[wi + 3u];
			const uint32_t out_lo = captured_push_words[wi + 4u];
			const uint32_t len = captured_push_words[wi + 7u];
			const uint32_t lines = captured_push_words[wi + 8u];
			if (pre_wfi_dw >= 0 && out_hi == 0x38u && out_lo == 0u && len == 4u &&
			    lines == 1u) {
				flag_zero_copy_dw = (int32_t)wi;
			}
		}
		wi += step;
	}
	if (uncond_render_enable != 0 || pre_wfi_dw < 0 || flag_zero_copy_dw <= pre_wfi_dw ||
	    post_wfi_dw <= flag_zero_copy_dw) {
		fprintf(stderr,
		        "Unconditional mirror sync pushbuffer mismatch: render_en=%u pre_wfi=%d "
		        "flag_zero=%d post_wfi=%d (nwords=%u)\n",
		        uncond_render_enable, pre_wfi_dw, flag_zero_copy_dw, post_wfi_dw,
		        captured_push_nwords);
		failed = 1;
	}

	/* 6. Split availability -> visibility dependency chain:
	 *    atom_pipe -> (SHADER_STORAGE_WRITE -> NONE) -> (NONE -> UNIFORM_READ) -> ubo_pipe.
	 *    Barrier 1 must emit predicated CE copy; Barrier 2 must emit CONSTANT inval. */
	VkCommandBuffer avail_vis_cb = VK_NULL_HANDLE;
	const VkCommandBufferAllocateInfo av_cbai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	assert(alloc_cb(dev, &av_cbai, &avail_vis_cb) == VK_SUCCESS);
	assert(begin_cb(avail_vis_cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(avail_vis_cb, VK_PIPELINE_BIND_POINT_COMPUTE, atom_pipe);
	cmd_bind_ds(avail_vis_cb, VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_pl, 0, 1, &ssbo_ds, 0, NULL);
	cmd_dispatch(avail_vis_cb, 1, 1, 1);
	const VkMemoryBarrier2 avail_b = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
		.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_NONE,
		.dstAccessMask = VK_ACCESS_2_NONE,
	};
	const VkDependencyInfo avail_dep = {
		.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.memoryBarrierCount = 1,
		.pMemoryBarriers = &avail_b,
	};
	cmd_barrier2(avail_vis_cb, &avail_dep);
	const VkMemoryBarrier2 vis_b = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
		.srcStageMask = VK_PIPELINE_STAGE_2_NONE,
		.srcAccessMask = VK_ACCESS_2_NONE,
		.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
	};
	const VkDependencyInfo vis_dep = {
		.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.memoryBarrierCount = 1,
		.pMemoryBarriers = &vis_b,
	};
	cmd_barrier2(avail_vis_cb, &vis_dep);
	cmd_bind_pipe(avail_vis_cb, VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pipe);
	cmd_bind_ds(avail_vis_cb, VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pl, 0, 1, &ubo_ds, 0, NULL);
	cmd_dispatch(avail_vis_cb, 1, 1, 1);
	assert(end_cb(avail_vis_cb) == VK_SUCCESS);

	captured_push_nwords = 0;
	atomic_store(&capture_push_words_enabled, true);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const VkSubmitInfo si_av = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &avail_vis_cb,
	};
	assert(queue_submit(q, 1, &si_av, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	atomic_store(&capture_push_words_enabled, false);

	uint32_t av_pred = 0, av_const_inval = 0, av_late_ce = 0;
	int32_t av_pred_dw = -1, av_const_dw = -1;
	for (uint32_t wi = 0; wi < captured_push_nwords;) {
		const uint32_t hdr = captured_push_words[wi];
		const uint32_t sec_op = (hdr >> 29) & 0x7u;
		const uint32_t cnt_or_data = (hdr >> 16) & 0x1fffu;
		const uint32_t subc = (hdr >> 13) & 0x7u;
		const uint32_t mthd = (hdr & 0xfffu) << 2;
		uint32_t step = 1u;
		if (sec_op == 1u || sec_op == 3u || sec_op == 5u)
			step += cnt_or_data;
		if (sec_op == 1u && subc == 4u && mthd == 0x0254u && cnt_or_data == 3u &&
		    wi + 3u < captured_push_nwords && captured_push_words[wi + 3u] == 4u) {
			av_pred++;
			if (av_pred_dw < 0)
				av_pred_dw = (int32_t)wi;
		} else if (av_pred_dw >= 0 && sec_op == 4u && subc == 1u && mthd == 0x1698u &&
		           cnt_or_data == 0x1010u) {
			av_const_inval++;
			if (av_const_dw < 0)
				av_const_dw = (int32_t)wi;
		} else if (av_const_dw >= 0 && subc == 4u &&
		           ((sec_op == 4u && mthd == 0x0300u) ||
		            (sec_op == 1u && mthd == 0x0300u))) {
			av_late_ce++;
		}
		wi += step;
	}
	if (av_pred != 1u || av_const_inval < 1u || av_pred_dw < 0 || av_const_dw <= av_pred_dw ||
	    av_late_ce != 0) {
		fprintf(stderr,
		        "Split avail->vis pushbuffer mismatch: pred=%u const=%u pred_dw=%d "
		        "const_dw=%d late_ce=%u (nwords=%u)\n",
		        av_pred, av_const_inval, av_pred_dw, av_const_dw, av_late_ce,
		        captured_push_nwords);
		failed = 1;
	}

	/* 7. Cross-CB pending_mirror_inval flush across vkCmdExecuteCommands, a 2-CB
	 *    vkQueueSubmit, and pipelined 1-CB submits. */
	VkCommandBuffer cross_pri = VK_NULL_HANDLE, cross_sec = VK_NULL_HANDLE;
	VkCommandBuffer cross_pair[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	const VkCommandBufferAllocateInfo sec_alloc = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = cp,
		.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
		.commandBufferCount = 1,
	};
	assert(alloc_cb(dev, &av_cbai, &cross_pri) == VK_SUCCESS);
	assert(alloc_cb(dev, &sec_alloc, &cross_sec) == VK_SUCCESS);
	assert(alloc_cb(dev, &extra_cbai, cross_pair) == VK_SUCCESS);

	const VkCommandBufferInheritanceInfo inh = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
	};
	const VkCommandBufferBeginInfo sec_cbbi = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.pInheritanceInfo = &inh,
	};
	assert(begin_cb(cross_sec, &sec_cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cross_sec, VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pipe);
	cmd_bind_ds(cross_sec, VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pl, 0, 1, &ubo_ds, 0, NULL);
	cmd_dispatch(cross_sec, 1, 1, 1);
	assert(end_cb(cross_sec) == VK_SUCCESS);

	PFN_vkCmdExecuteCommands cmd_exec_cmds =
		(PFN_vkCmdExecuteCommands)gdpa(dev, "vkCmdExecuteCommands");
	assert(cmd_exec_cmds != NULL);
	assert(begin_cb(cross_pri, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cross_pri, VK_PIPELINE_BIND_POINT_COMPUTE, atom_pipe);
	cmd_bind_ds(cross_pri, VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_pl, 0, 1, &ssbo_ds, 0, NULL);
	cmd_dispatch(cross_pri, 1, 1, 1);
	cmd_barrier2(cross_pri, &avail_dep);
	cmd_exec_cmds(cross_pri, 1, &cross_sec);
	assert(end_cb(cross_pri) == VK_SUCCESS);

	captured_push_nwords = 0;
	atomic_store(&capture_push_words_enabled, true);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const VkSubmitInfo si_exec_inval = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cross_pri,
	};
	assert(queue_submit(q, 1, &si_exec_inval, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	atomic_store(&capture_push_words_enabled, false);

	uint32_t exec_pred = 0, exec_const = 0, exec_late_ce = 0;
	int32_t exec_pred_dw = -1, exec_const_dw = -1;
	for (uint32_t wi = 0; wi < captured_push_nwords;) {
		const uint32_t hdr = captured_push_words[wi];
		const uint32_t sec_op = (hdr >> 29) & 0x7u;
		const uint32_t cnt_or_data = (hdr >> 16) & 0x1fffu;
		const uint32_t subc = (hdr >> 13) & 0x7u;
		const uint32_t mthd = (hdr & 0xfffu) << 2;
		uint32_t step = 1u;
		if (sec_op == 1u || sec_op == 3u || sec_op == 5u)
			step += cnt_or_data;
		if (sec_op == 1u && subc == 4u && mthd == 0x0254u && cnt_or_data == 3u &&
		    wi + 3u < captured_push_nwords && captured_push_words[wi + 3u] == 4u) {
			exec_pred++;
			if (exec_pred_dw < 0)
				exec_pred_dw = (int32_t)wi;
		} else if (exec_pred_dw >= 0 && sec_op == 4u && subc == 1u && mthd == 0x1698u &&
		           cnt_or_data == 0x1010u) {
			exec_const++;
			if (exec_const_dw < 0)
				exec_const_dw = (int32_t)wi;
		} else if (exec_const_dw >= 0 && subc == 4u &&
		           ((sec_op == 4u && mthd == 0x0300u) ||
		            (sec_op == 1u && mthd == 0x0300u))) {
			exec_late_ce++;
		}
		wi += step;
	}
	if (exec_pred != 1u || exec_const < 1u || exec_pred_dw < 0 ||
	    exec_const_dw <= exec_pred_dw || exec_late_ce != 0) {
		fprintf(stderr,
		        "vkCmdExecuteCommands pending_mirror_inval flush mismatch: pred=%u "
		        "const=%u pred_dw=%d const_dw=%d late_ce=%u\n",
		        exec_pred, exec_const, exec_pred_dw, exec_const_dw, exec_late_ce);
		failed = 1;
	}

	/* 2-CB vkQueueSubmit: cross_pair[0] arms pending_mirror_inval via avail_dep,
	 * cross_pair[1] runs ubo_pipe without a barrier -> queue push_stream flushes inval. */
	assert(begin_cb(cross_pair[0], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cross_pair[0], VK_PIPELINE_BIND_POINT_COMPUTE, atom_pipe);
	cmd_bind_ds(cross_pair[0], VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_pl, 0, 1, &ssbo_ds, 0,
	            NULL);
	cmd_dispatch(cross_pair[0], 1, 1, 1);
	cmd_barrier2(cross_pair[0], &avail_dep);
	assert(end_cb(cross_pair[0]) == VK_SUCCESS);

	assert(begin_cb(cross_pair[1], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cross_pair[1], VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pipe);
	cmd_bind_ds(cross_pair[1], VK_PIPELINE_BIND_POINT_COMPUTE, ubo_pl, 0, 1, &ubo_ds, 0, NULL);
	cmd_dispatch(cross_pair[1], 1, 1, 1);
	assert(end_cb(cross_pair[1]) == VK_SUCCESS);

	captured_push_nwords = 0;
	atomic_store(&capture_push_words_enabled, true);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	const VkSubmitInfo si_pair = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 2,
		.pCommandBuffers = cross_pair,
	};
	assert(queue_submit(q, 1, &si_pair, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	atomic_store(&capture_push_words_enabled, false);

	uint32_t pair_pred = 0, pair_const = 0, pair_late_ce = 0;
	int32_t pair_pred_dw = -1, pair_const_dw = -1;
	for (uint32_t wi = 0; wi < captured_push_nwords;) {
		const uint32_t hdr = captured_push_words[wi];
		const uint32_t sec_op = (hdr >> 29) & 0x7u;
		const uint32_t cnt_or_data = (hdr >> 16) & 0x1fffu;
		const uint32_t subc = (hdr >> 13) & 0x7u;
		const uint32_t mthd = (hdr & 0xfffu) << 2;
		uint32_t step = 1u;
		if (sec_op == 1u || sec_op == 3u || sec_op == 5u)
			step += cnt_or_data;
		if (sec_op == 1u && subc == 4u && mthd == 0x0254u && cnt_or_data == 3u &&
		    wi + 3u < captured_push_nwords && captured_push_words[wi + 3u] == 4u) {
			pair_pred++;
			if (pair_pred_dw < 0)
				pair_pred_dw = (int32_t)wi;
		} else if (pair_pred_dw >= 0 && sec_op == 4u && subc == 1u && mthd == 0x1698u &&
		           cnt_or_data == 0x1010u) {
			pair_const++;
			if (pair_const_dw < 0)
				pair_const_dw = (int32_t)wi;
		} else if (pair_const_dw >= 0 && subc == 4u &&
		           ((sec_op == 4u && mthd == 0x0300u) ||
		            (sec_op == 1u && mthd == 0x0300u))) {
			pair_late_ce++;
		}
		wi += step;
	}
	if (pair_pred != 1u || pair_const < 1u || pair_pred_dw < 0 ||
	    pair_const_dw <= pair_pred_dw || pair_late_ce != 0) {
		fprintf(stderr,
		        "2-CB submit pending_mirror_inval flush mismatch: pred=%u const=%u "
		        "pred_dw=%d const_dw=%d late_ce=%u\n",
		        pair_pred, pair_const, pair_pred_dw, pair_const_dw, pair_late_ce);
		failed = 1;
	}

	/* Pipelined 1-CB submits: cross_pair[0] flushes remaining pending_mirror_inval at
	 * EndCommandBuffer (after predicated CE sync) so cross_pair[1] runs cleanly with zero
	 * extra queue pushbuffers. */
	const VkSubmitInfo si_pipe_a = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cross_pair[0],
	};
	const VkSubmitInfo si_pipe_b = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cross_pair[1],
	};
	captured_push_nwords = 0;
	atomic_store(&capture_push_words_enabled, true);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_pipe_a, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	atomic_store(&capture_push_words_enabled, false);

	uint32_t pipea_pred = 0, pipea_const = 0;
	int32_t pipea_pred_dw = -1, pipea_const_dw = -1;
	for (uint32_t wi = 0; wi < captured_push_nwords;) {
		const uint32_t hdr = captured_push_words[wi];
		const uint32_t sec_op = (hdr >> 29) & 0x7u;
		const uint32_t cnt_or_data = (hdr >> 16) & 0x1fffu;
		const uint32_t subc = (hdr >> 13) & 0x7u;
		const uint32_t mthd = (hdr & 0xfffu) << 2;
		uint32_t step = 1u;
		if (sec_op == 1u || sec_op == 3u || sec_op == 5u)
			step += cnt_or_data;
		if (sec_op == 1u && subc == 4u && mthd == 0x0254u && cnt_or_data == 3u &&
		    wi + 3u < captured_push_nwords && captured_push_words[wi + 3u] == 4u) {
			pipea_pred++;
			if (pipea_pred_dw < 0)
				pipea_pred_dw = (int32_t)wi;
		} else if (pipea_pred_dw >= 0 && sec_op == 4u && subc == 1u && mthd == 0x1698u &&
		           cnt_or_data == 0x1010u) {
			pipea_const++;
			if (pipea_const_dw < 0)
				pipea_const_dw = (int32_t)wi;
		}
		wi += step;
	}

	captured_push_nwords = 0;
	atomic_store(&capture_push_words_enabled, true);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_pipe_b, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	atomic_store(&capture_push_words_enabled, false);

	uint32_t pipeb_pred = 0;
	for (uint32_t wi = 0; wi < captured_push_nwords;) {
		const uint32_t hdr = captured_push_words[wi];
		const uint32_t sec_op = (hdr >> 29) & 0x7u;
		const uint32_t cnt_or_data = (hdr >> 16) & 0x1fffu;
		const uint32_t subc = (hdr >> 13) & 0x7u;
		const uint32_t mthd = (hdr & 0xfffu) << 2;
		uint32_t step = 1u;
		if (sec_op == 1u || sec_op == 3u || sec_op == 5u)
			step += cnt_or_data;
		if (sec_op == 1u && subc == 4u && mthd == 0x0254u && cnt_or_data == 3u &&
		    wi + 3u < captured_push_nwords && captured_push_words[wi + 3u] == 4u)
			pipeb_pred++;
		wi += step;
	}
	if (pipea_pred != 1u || pipea_const < 1u || pipea_const_dw <= pipea_pred_dw ||
	    pipeb_pred != 0u) {
		fprintf(stderr,
		        "Pipelined submit pending_mirror_inval flush mismatch: a_pred=%u "
		        "a_const=%u b_pred=%u\n",
		        pipea_pred, pipea_const, pipeb_pred);
		failed = 1;
	}

	/* 8. Zero-queue (VK_KHR_maintenance9) pipeline compile + VkPipelineCache serialize ->
	 *    normal 1-queue device deserialize (FAIL_ON_PIPELINE_COMPILE_REQUIRED) & run. */
	VkPhysicalDeviceMaintenance9FeaturesKHR m9_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR,
		.maintenance9 = VK_TRUE,
	};
	const char *m9_ext = VK_KHR_MAINTENANCE_9_EXTENSION_NAME;
	const VkDeviceCreateInfo zero_dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &m9_feat,
		.queueCreateInfoCount = 0,
		.pQueueCreateInfos = NULL,
		.enabledExtensionCount = 1,
		.ppEnabledExtensionNames = &m9_ext,
	};
	VkDevice zero_dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &zero_dci, NULL, &zero_dev) == VK_SUCCESS);

	PFN_vkCreatePipelineCache z_create_pc =
		(PFN_vkCreatePipelineCache)gdpa(zero_dev, "vkCreatePipelineCache");
	PFN_vkDestroyPipelineCache z_destroy_pc =
		(PFN_vkDestroyPipelineCache)gdpa(zero_dev, "vkDestroyPipelineCache");
	PFN_vkGetPipelineCacheData z_get_pc_data =
		(PFN_vkGetPipelineCacheData)gdpa(zero_dev, "vkGetPipelineCacheData");
	PFN_vkCreateShaderModule z_create_sm =
		(PFN_vkCreateShaderModule)gdpa(zero_dev, "vkCreateShaderModule");
	PFN_vkDestroyShaderModule z_destroy_sm =
		(PFN_vkDestroyShaderModule)gdpa(zero_dev, "vkDestroyShaderModule");
	PFN_vkCreateDescriptorSetLayout z_create_dsl =
		(PFN_vkCreateDescriptorSetLayout)gdpa(zero_dev, "vkCreateDescriptorSetLayout");
	PFN_vkDestroyDescriptorSetLayout z_destroy_dsl =
		(PFN_vkDestroyDescriptorSetLayout)gdpa(zero_dev, "vkDestroyDescriptorSetLayout");
	PFN_vkCreatePipelineLayout z_create_pl =
		(PFN_vkCreatePipelineLayout)gdpa(zero_dev, "vkCreatePipelineLayout");
	PFN_vkDestroyPipelineLayout z_destroy_pl =
		(PFN_vkDestroyPipelineLayout)gdpa(zero_dev, "vkDestroyPipelineLayout");
	PFN_vkCreateComputePipelines z_create_cp_pipe =
		(PFN_vkCreateComputePipelines)gdpa(zero_dev, "vkCreateComputePipelines");
	PFN_vkDestroyPipeline z_destroy_pipe =
		(PFN_vkDestroyPipeline)gdpa(zero_dev, "vkDestroyPipeline");
	PFN_vkDestroyDevice z_destroy_dev = (PFN_vkDestroyDevice)gdpa(zero_dev, "vkDestroyDevice");
	assert(z_create_pc && z_destroy_pc && z_get_pc_data && z_create_sm && z_destroy_sm &&
	       z_create_dsl && z_destroy_dsl && z_create_pl && z_destroy_pl && z_create_cp_pipe &&
	       z_destroy_pipe && z_destroy_dev);

	VkPipelineCache zcache = VK_NULL_HANDLE;
	const VkPipelineCacheCreateInfo zpc_ci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
	};
	assert(z_create_pc(zero_dev, &zpc_ci, NULL, &zcache) == VK_SUCCESS);
	VkDescriptorSetLayout z_dsl = VK_NULL_HANDLE;
	assert(z_create_dsl(zero_dev, &ssbo_dslci, NULL, &z_dsl) == VK_SUCCESS);
	const VkPipelineLayoutCreateInfo z_plci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &z_dsl,
	};
	VkPipelineLayout z_pl = VK_NULL_HANDLE;
	assert(z_create_pl(zero_dev, &z_plci, NULL, &z_pl) == VK_SUCCESS);

	VkShaderModule z_store_sm = VK_NULL_HANDLE, z_atom_sm = VK_NULL_HANDLE;
	const VkShaderModuleCreateInfo z_store_smci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = sizeof(store_comp_spv),
		.pCode = store_comp_spv,
	};
	const VkShaderModuleCreateInfo z_atom_smci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = sizeof(atom_comp_spv),
		.pCode = atom_comp_spv,
	};
	assert(z_create_sm(zero_dev, &z_store_smci, NULL, &z_store_sm) == VK_SUCCESS);
	assert(z_create_sm(zero_dev, &z_atom_smci, NULL, &z_atom_sm) == VK_SUCCESS);

	const VkComputePipelineCreateInfo z_store_pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = z_store_sm,
	                  .pName = "main"},
		.layout = z_pl,
	};
	const VkComputePipelineCreateInfo z_atom_pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = z_atom_sm,
	                  .pName = "main"},
		.layout = z_pl,
	};
	VkPipeline z_store_pipe = VK_NULL_HANDLE, z_atom_pipe = VK_NULL_HANDLE;
	assert(z_create_cp_pipe(zero_dev, zcache, 1, &z_store_pci, NULL, &z_store_pipe) ==
	       VK_SUCCESS);
	assert(z_create_cp_pipe(zero_dev, zcache, 1, &z_atom_pci, NULL, &z_atom_pipe) ==
	       VK_SUCCESS);

	size_t zblob_size = 0;
	assert(z_get_pc_data(zero_dev, zcache, &zblob_size, NULL) == VK_SUCCESS);
	assert(zblob_size > 0);
	uint8_t *zblob = malloc(zblob_size);
	assert(zblob != NULL);
	assert(z_get_pc_data(zero_dev, zcache, &zblob_size, zblob) == VK_SUCCESS);

	z_destroy_pipe(zero_dev, z_atom_pipe, NULL);
	z_destroy_pipe(zero_dev, z_store_pipe, NULL);
	z_destroy_sm(zero_dev, z_atom_sm, NULL);
	z_destroy_sm(zero_dev, z_store_sm, NULL);
	z_destroy_pl(zero_dev, z_pl, NULL);
	z_destroy_dsl(zero_dev, z_dsl, NULL);
	z_destroy_pc(zero_dev, zcache, NULL);
	z_destroy_dev(zero_dev, NULL);

	/* Also compile identical pipelines on dev into a fresh cache and verify the serialized
	 * cache data matches zero_dev byte-for-byte (same fixed-VA flag store lowering). */
	PFN_vkCreatePipelineCache create_pc =
		(PFN_vkCreatePipelineCache)gdpa(dev, "vkCreatePipelineCache");
	PFN_vkDestroyPipelineCache destroy_pc =
		(PFN_vkDestroyPipelineCache)gdpa(dev, "vkDestroyPipelineCache");
	PFN_vkGetPipelineCacheData get_pc_data =
		(PFN_vkGetPipelineCacheData)gdpa(dev, "vkGetPipelineCacheData");
	assert(create_pc && destroy_pc && get_pc_data);

	VkPipelineCache ncache = VK_NULL_HANDLE;
	assert(create_pc(dev, &zpc_ci, NULL, &ncache) == VK_SUCCESS);
	const VkComputePipelineCreateInfo n_store_pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = store_sm,
	                  .pName = "main"},
		.layout = ssbo_pl,
	};
	const VkComputePipelineCreateInfo n_atom_pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = atom_sm,
	                  .pName = "main"},
		.layout = ssbo_pl,
	};
	VkPipeline n_store_pipe = VK_NULL_HANDLE, n_atom_pipe = VK_NULL_HANDLE;
	assert(create_cp_pipe(dev, ncache, 1, &n_store_pci, NULL, &n_store_pipe) == VK_SUCCESS);
	assert(create_cp_pipe(dev, ncache, 1, &n_atom_pci, NULL, &n_atom_pipe) == VK_SUCCESS);
	size_t nblob_size = 0;
	assert(get_pc_data(dev, ncache, &nblob_size, NULL) == VK_SUCCESS);
	uint8_t *nblob = malloc(nblob_size);
	assert(nblob != NULL);
	assert(get_pc_data(dev, ncache, &nblob_size, nblob) == VK_SUCCESS);
	if (zblob_size != nblob_size || memcmp(zblob, nblob, zblob_size) != 0) {
		fprintf(stderr,
		        "Zero-queue VkPipelineCache mismatch vs 1-queue device (z=%zu n=%zu)\n",
		        zblob_size, nblob_size);
		failed = 1;
	}
	free(nblob);
	destroy_pipe(dev, n_atom_pipe, NULL);
	destroy_pipe(dev, n_store_pipe, NULL);
	destroy_pc(dev, ncache, NULL);

	/* Deserialize zblob on 1-queue dev with FAIL_ON_PIPELINE_COMPILE_REQUIRED and run. */
	const VkPipelineCacheCreateInfo dpc_ci = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
		.initialDataSize = zblob_size,
		.pInitialData = zblob,
	};
	VkPipelineCache dcache = VK_NULL_HANDLE;
	assert(create_pc(dev, &dpc_ci, NULL, &dcache) == VK_SUCCESS);
	const VkComputePipelineCreateInfo d_atom_pci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = atom_sm,
	                  .pName = "main"},
		.layout = ssbo_pl,
	};
	VkPipeline d_atom_pipe = VK_NULL_HANDLE;
	assert(create_cp_pipe(dev, dcache, 1, &d_atom_pci, NULL, &d_atom_pipe) == VK_SUCCESS);

	VkCommandBuffer z_cb = VK_NULL_HANDLE;
	assert(alloc_cb(dev, &av_cbai, &z_cb) == VK_SUCCESS);
	assert(begin_cb(z_cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(z_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d_atom_pipe);
	cmd_bind_ds(z_cb, VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_pl, 0, 1, &ssbo_ds, 0, NULL);
	cmd_dispatch(z_cb, 1, 1, 1);
	assert(end_cb(z_cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_npushes, 0);
	const VkSubmitInfo si_z = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &z_cb,
	};
	assert(queue_submit(q, 1, &si_z, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	if (atomic_load(&last_exec_npushes) <= store_npushes) {
		fprintf(stderr,
		        "Zero-queue cached atomic shader lost predicated CE sync (%u <= %u)\n",
		        atomic_load(&last_exec_npushes), store_npushes);
		failed = 1;
	}
	destroy_pipe(dev, d_atom_pipe, NULL);
	destroy_pc(dev, dcache, NULL);
	free(zblob);

	destroy_fence(dev, fence, NULL);
	destroy_cp(dev, cp, NULL);
	destroy_pipe(dev, ubo_pipe, NULL);
	destroy_pipe(dev, store_pipe, NULL);
	destroy_pipe(dev, atom_pipe, NULL);
	destroy_sm(dev, ubo_sm, NULL);
	destroy_sm(dev, store_sm, NULL);
	destroy_sm(dev, atom_sm, NULL);
	destroy_pl(dev, ubo_pl, NULL);
	destroy_pl(dev, ssbo_pl, NULL);
	destroy_dp(dev, dp, NULL);
	destroy_dsl(dev, ubo_dsl, NULL);
	destroy_dsl(dev, ssbo_dsl, NULL);
	destroy_buf(dev, out_buf, NULL);
	free_mem(dev, out_mem, NULL);
	destroy_buf(dev, vram_buf, NULL);
	free_mem(dev, vram_mem, NULL);
	unmap_mem(dev, ubo_mem);
	destroy_buf(dev, ubo_buf, NULL);
	free_mem(dev, ubo_mem, NULL);
	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);

	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after UE5-proxy offline test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	printf("Mirrored atomic non-false-drain & UE5-proxy 100-frame offline: %s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

static atomic_int gart_alloc_limit = 0;
static atomic_bool unmap_inject_ebusy = false;

static int mvk_gart_alloc_capped(void *ctx, uint64_t owner, int32_t pid, uint64_t size,
                                 struct macnvd_vk_mem *out)
{
	int lim = atomic_load(&gart_alloc_limit);
	if (lim > 0 && g_mvk.live_gart >= lim)
		return -MACNV_LX_ENOMEM;
	return mvk_gart_alloc(ctx, owner, pid, size, out);
}

static int mvk_unmap_maybe_ebusy(void *ctx, void *vm, uint64_t va, uint64_t size)
{
	if (atomic_load(&unmap_inject_ebusy) && va >= 0x2000000000ull && va < 0x2800000000ull)
		return -MACNV_LX_EBUSY;
	return mvk_unmap(ctx, vm, va, size);
}

static int test_gart_oom_reclaim_and_deferred_sweep(PFN_vkGetInstanceProcAddr gipa)
{
	int failed = 0;
	mvk_init();
	g_mvk.gpu_auto = 1;
	atomic_store(&gart_alloc_limit, 0);
	atomic_store(&unmap_inject_ebusy, false);

	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	atomic_store(&pause_gpu_retire, false);
	atomic_store(&fault_next_mirror_submit, 0u);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	vk_ops.gart_alloc = mvk_gart_alloc_capped;
	vk_ops.unmap = mvk_unmap_maybe_ebusy;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
		(PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
			instance, "vkGetPhysicalDeviceMemoryProperties");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gipa(instance, "vkDestroyDevice");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");
	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gipa(instance, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gipa(instance, "vkFreeMemory");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	VkPhysicalDeviceMemoryProperties mp;
	get_mem_props(pdev, &mp);
	uint32_t mirrored_type = UINT32_MAX, cached_type = UINT32_MAX;
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
		VkMemoryPropertyFlags pf = mp.memoryTypes[i].propertyFlags;
		if (pf ==
		    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
			mirrored_type = i;
		if (pf ==
		    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
		     VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
			cached_type = i;
	}
	assert(mirrored_type != UINT32_MAX && cached_type != UINT32_MAX);

	float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
	                                     .queueFamilyIndex = 0,
	                                     .queueCount = 1,
	                                     .pQueuePriorities = &prio};
	const VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
	                                .queueCreateInfoCount = 1,
	                                .pQueueCreateInfos = &qci};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	/* 1) Empty retained singleton chunk must be evicted under GART OOM so a larger
	 *    allocation succeeds instead of returning VK_ERROR_OUT_OF_DEVICE_MEMORY.
	 *    Use mirrored_type for the empty singleton since dev->chunks already holds
	 *    live internal device allocations from vkCreateDevice. */
	const int base_gart = g_mvk.live_gart;
	VkDeviceMemory small_mir = VK_NULL_HANDLE;
	const VkMemoryAllocateInfo ai_small_mir = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = 64u * 1024u,
		.memoryTypeIndex = mirrored_type,
	};
	const VkMemoryAllocateInfo ai_small_cached = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = 64u * 1024u,
		.memoryTypeIndex = cached_type,
	};
	assert(alloc_mem(dev, &ai_small_mir, NULL, &small_mir) == VK_SUCCESS);
	free_mem(dev, small_mir, NULL);
	/* Singleton 16 MiB mirrored chunk stays retained while under no pressure. */
	if (g_mvk.live_gart != base_gart + 1) {
		fprintf(stderr,
		        "Expected retained mirrored singleton chunk (live_gart=%d base=%d)\n",
		        g_mvk.live_gart, base_gart);
		failed = 1;
	}

	/* Cap live GART BOs at current count: allocating a 20 MiB mirrored BO must evict the
	 * idle mirrored singleton first and succeed on retry. */
	atomic_store(&gart_alloc_limit, g_mvk.live_gart);
	VkDeviceMemory big_mir = VK_NULL_HANDLE;
	const VkMemoryAllocateInfo ai_big_mir = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = 20u * 1024u * 1024u,
		.memoryTypeIndex = mirrored_type,
	};
	VkResult r = alloc_mem(dev, &ai_big_mir, NULL, &big_mir);
	if (r != VK_SUCCESS) {
		fprintf(stderr, "Idle singleton eviction on OOM failed (rc=%d, live_gart=%d)\n",
		        (int)r, g_mvk.live_gart);
		failed = 1;
	}

	/* 2) Deferred mirrored chunk (unmap returned -EBUSY) must be swept under OOM pressure
	 *    once the pin clears, allowing a subsequent allocation at the cap to succeed. */
	atomic_store(&unmap_inject_ebusy, true);
	if (big_mir != VK_NULL_HANDLE)
		free_mem(dev, big_mir, NULL);
	big_mir = VK_NULL_HANDLE;
	if (g_mvk.live_gart != base_gart + 1) {
		fprintf(stderr, "Expected deferred mirrored chunk to stay live on -EBUSY (%d)\n",
		        g_mvk.live_gart);
		failed = 1;
	}
	atomic_store(&unmap_inject_ebusy, false);
	r = alloc_mem(dev, &ai_big_mir, NULL, &big_mir);
	if (r != VK_SUCCESS) {
		fprintf(stderr, "Deferred chunk sweep on OOM failed (rc=%d, live_gart=%d)\n",
		        (int)r, g_mvk.live_gart);
		failed = 1;
	}

	/* 3) Deferred mirrored chunk must also be swept proactively on a subsequent free_mem
	 *    (before vkDestroyDevice). */
	atomic_store(&gart_alloc_limit, 0);
	VkDeviceMemory small_c2 = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &ai_small_cached, NULL, &small_c2) == VK_SUCCESS);
	atomic_store(&unmap_inject_ebusy, true);
	if (big_mir != VK_NULL_HANDLE)
		free_mem(dev, big_mir, NULL);
	big_mir = VK_NULL_HANDLE;
	const int live_with_deferred = g_mvk.live_gart;
	atomic_store(&unmap_inject_ebusy, false);
	free_mem(dev, small_c2, NULL);
	if (g_mvk.live_gart != live_with_deferred - 1) {
		fprintf(stderr,
		        "Expected free_mem to sweep deferred chunk (live_gart=%d expected=%d)\n",
		        g_mvk.live_gart, live_with_deferred - 1);
		failed = 1;
	}

	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);
	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after GART OOM reclaim test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	printf("GART OOM singleton reclaim & deferred sweep offline: %s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

static void dirty_pages(uint8_t *base, uint64_t size, uint32_t stamp)
{
	for (uint64_t off = 0; off < size; off += 4096u)
		*(uint32_t *)(base + off) = stamp;
}

static int test_mirror_range_narrowing(PFN_vkGetInstanceProcAddr gipa)
{
	const char *saved_mir_edb = getenv("NVK_MACNV_MIRROR_EDB");
	char *saved_mir_edb_copy = saved_mir_edb ? strdup(saved_mir_edb) : NULL;
	setenv("NVK_MACNV_MIRROR_EDB", "1", 1);
	/* These tests exercise EDB desc_mask marking, which only the legacy mirror path does. */
	const char *saved_edb_gart = getenv("NVK_MACNV_EDB_GART");
	char *saved_edb_gart_copy = saved_edb_gart ? strdup(saved_edb_gart) : NULL;
	setenv("NVK_MACNV_EDB_GART", "0", 1);

	int failed = 0;
	mvk_init();
	g_mvk.gpu_auto = 1;
	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkGetPhysicalDeviceProperties2 get_props2 = (PFN_vkGetPhysicalDeviceProperties2)gipa(
		instance, "vkGetPhysicalDeviceProperties2");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	VkPhysicalDeviceDescriptorBufferPropertiesEXT db_props = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT,
	};
	VkPhysicalDeviceProperties2 props2 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
		.pNext = &db_props,
	};
	get_props2(pdev, &props2);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	VkPhysicalDeviceDescriptorBufferFeaturesEXT db_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
		.descriptorBuffer = VK_TRUE,
	};
	VkPhysicalDeviceVulkan12Features vk12_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.pNext = &db_feat,
		.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE,
		.bufferDeviceAddress = VK_TRUE,
	};
	const char *dev_exts[] = {VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &vk12_feat,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
		.enabledExtensionCount = 1,
		.ppEnabledExtensionNames = dev_exts,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
	PFN_vkMapMemory map_mem = (PFN_vkMapMemory)gdpa(dev, "vkMapMemory");
	PFN_vkUnmapMemory unmap_mem = (PFN_vkUnmapMemory)gdpa(dev, "vkUnmapMemory");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
	PFN_vkBindBufferMemory bind_buf = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
	PFN_vkGetBufferDeviceAddress get_bda =
		(PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddress");
	PFN_vkCreateDescriptorSetLayout create_dsl =
		(PFN_vkCreateDescriptorSetLayout)gdpa(dev, "vkCreateDescriptorSetLayout");
	PFN_vkDestroyDescriptorSetLayout destroy_dsl =
		(PFN_vkDestroyDescriptorSetLayout)gdpa(dev, "vkDestroyDescriptorSetLayout");
	PFN_vkCreateDescriptorPool create_dp =
		(PFN_vkCreateDescriptorPool)gdpa(dev, "vkCreateDescriptorPool");
	PFN_vkDestroyDescriptorPool destroy_dp =
		(PFN_vkDestroyDescriptorPool)gdpa(dev, "vkDestroyDescriptorPool");
	PFN_vkAllocateDescriptorSets alloc_ds =
		(PFN_vkAllocateDescriptorSets)gdpa(dev, "vkAllocateDescriptorSets");
	PFN_vkUpdateDescriptorSets update_ds =
		(PFN_vkUpdateDescriptorSets)gdpa(dev, "vkUpdateDescriptorSets");
	PFN_vkCreateShaderModule create_sm =
		(PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
	PFN_vkDestroyShaderModule destroy_sm =
		(PFN_vkDestroyShaderModule)gdpa(dev, "vkDestroyShaderModule");
	PFN_vkCreatePipelineLayout create_pl =
		(PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
	PFN_vkDestroyPipelineLayout destroy_pl =
		(PFN_vkDestroyPipelineLayout)gdpa(dev, "vkDestroyPipelineLayout");
	PFN_vkCreateComputePipelines create_cp_pipe =
		(PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
	PFN_vkDestroyPipeline destroy_pipe = (PFN_vkDestroyPipeline)gdpa(dev, "vkDestroyPipeline");
	PFN_vkCreateCommandPool create_cp =
		(PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
	PFN_vkDestroyCommandPool destroy_cp =
		(PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
	PFN_vkAllocateCommandBuffers alloc_cb =
		(PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
	PFN_vkBeginCommandBuffer begin_cb =
		(PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
	PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
	PFN_vkResetCommandBuffer reset_cb =
		(PFN_vkResetCommandBuffer)gdpa(dev, "vkResetCommandBuffer");
	PFN_vkCmdBindPipeline cmd_bind_pipe = (PFN_vkCmdBindPipeline)gdpa(dev, "vkCmdBindPipeline");
	PFN_vkCmdBindDescriptorSets cmd_bind_ds =
		(PFN_vkCmdBindDescriptorSets)gdpa(dev, "vkCmdBindDescriptorSets");
	PFN_vkCmdPushDescriptorSet cmd_push_ds =
		(PFN_vkCmdPushDescriptorSet)gdpa(dev, "vkCmdPushDescriptorSet");
	PFN_vkCmdDispatch cmd_dispatch = (PFN_vkCmdDispatch)gdpa(dev, "vkCmdDispatch");
	PFN_vkGetDescriptorEXT get_desc_ext =
		(PFN_vkGetDescriptorEXT)gdpa(dev, "vkGetDescriptorEXT");
	PFN_vkCmdBindDescriptorBuffersEXT cmd_bind_db =
		(PFN_vkCmdBindDescriptorBuffersEXT)gdpa(dev, "vkCmdBindDescriptorBuffersEXT");
	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkResetFences reset_fences = (PFN_vkResetFences)gdpa(dev, "vkResetFences");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");
	assert(cmd_push_ds && get_desc_ext && cmd_bind_db);

	/* Allocate a 16 MiB mirrored buffer (type 1) and a 64 KiB VRAM buffer (type 0). */
	const uint64_t mir_size = 16ull << 20;
	const VkMemoryAllocateFlagsInfo bda_fl = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	const VkMemoryAllocateInfo mir_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_fl,
		.allocationSize = mir_size,
		.memoryTypeIndex = 1,
	};
	VkDeviceMemory mir_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &mir_ai, NULL, &mir_mem) == VK_SUCCESS);
	void *mir_map = NULL;
	assert(map_mem(dev, mir_mem, 0, mir_size, 0, &mir_map) == VK_SUCCESS);
	const VkBufferCreateInfo mir_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = mir_size,
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkBuffer mir_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &mir_bci, NULL, &mir_buf) == VK_SUCCESS);
	assert(bind_buf(dev, mir_buf, mir_mem, 0) == VK_SUCCESS);
	const VkDeviceAddress mir_va = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = mir_buf});
	assert(mir_va >= MACNV_VK_MIRROR_VA_START && mir_va < MACNV_VK_MIRROR_VA_END);

	const VkMemoryAllocateInfo vram_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = 65536,
		.memoryTypeIndex = 0,
	};
	VkDeviceMemory vram_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &vram_ai, NULL, &vram_mem) == VK_SUCCESS);
	const VkBufferCreateInfo vram_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 65536,
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	};
	VkBuffer vram_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &vram_bci, NULL, &vram_buf) == VK_SUCCESS);
	assert(bind_buf(dev, vram_buf, vram_mem, 0) == VK_SUCCESS);

	/* Descriptor set layouts: push, dynamic UBO, static UBO, and UPDATE_AFTER_BIND UBO. */
	const VkDescriptorSetLayoutBinding b_ubo = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	const VkDescriptorSetLayoutBinding b_dyn_ubo = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	VkDescriptorSetLayout dsl_push = VK_NULL_HANDLE, dsl_dyn = VK_NULL_HANDLE,
			      dsl_static = VK_NULL_HANDLE, dsl_uab = VK_NULL_HANDLE;
	assert(create_dsl(dev,
	                  &(VkDescriptorSetLayoutCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				  .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
				  .bindingCount = 1,
				  .pBindings = &b_ubo},
	                  NULL, &dsl_push) == VK_SUCCESS);
	assert(create_dsl(dev,
	                  &(VkDescriptorSetLayoutCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				  .bindingCount = 1,
				  .pBindings = &b_dyn_ubo},
	                  NULL, &dsl_dyn) == VK_SUCCESS);
	assert(create_dsl(dev,
	                  &(VkDescriptorSetLayoutCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				  .bindingCount = 1,
				  .pBindings = &b_ubo},
	                  NULL, &dsl_static) == VK_SUCCESS);
	const VkDescriptorBindingFlags uab_flag = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
	const VkDescriptorSetLayoutBindingFlagsCreateInfo uab_flags_ci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
		.bindingCount = 1,
		.pBindingFlags = &uab_flag,
	};
	assert(create_dsl(
		       dev,
		       &(VkDescriptorSetLayoutCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			       .pNext = &uab_flags_ci,
			       .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
			       .bindingCount = 1,
			       .pBindings = &b_ubo},
		       NULL, &dsl_uab) == VK_SUCCESS);

	const VkDescriptorPoolSize dp_sizes[] = {
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 8},
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 4},
	};
	VkDescriptorPool dp = VK_NULL_HANDLE;
	assert(create_dp(dev,
	                 &(VkDescriptorPoolCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
				 .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
				 .maxSets = 8,
				 .poolSizeCount = 2,
				 .pPoolSizes = dp_sizes},
	                 NULL, &dp) == VK_SUCCESS);

	VkDescriptorSet dyn_set = VK_NULL_HANDLE, set_a = VK_NULL_HANDLE, set_b = VK_NULL_HANDLE,
			uab_set = VK_NULL_HANDLE;
	const VkDescriptorSetLayout alloc_layouts[4] = {dsl_dyn, dsl_static, dsl_static, dsl_uab};
	VkDescriptorSet alloc_sets[4] = {0};
	assert(alloc_ds(dev,
	                &(VkDescriptorSetAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = dp,
				.descriptorSetCount = 4,
				.pSetLayouts = alloc_layouts},
	                alloc_sets) == VK_SUCCESS);
	dyn_set = alloc_sets[0];
	set_a = alloc_sets[1];
	set_b = alloc_sets[2];
	uab_set = alloc_sets[3];

	/* Shader module + pipeline layouts + compute pipelines. */
	VkShaderModule sm = VK_NULL_HANDLE;
	assert(create_sm(dev,
	                 &(VkShaderModuleCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
				 .codeSize = sizeof(nop_comp_spv),
				 .pCode = nop_comp_spv},
	                 NULL, &sm) == VK_SUCCESS);
	VkPipelineLayout pl_push = VK_NULL_HANDLE, pl_dyn = VK_NULL_HANDLE,
			 pl_static = VK_NULL_HANDLE, pl_uab = VK_NULL_HANDLE,
			 pl_empty = VK_NULL_HANDLE;
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				 .setLayoutCount = 1,
				 .pSetLayouts = &dsl_push},
	                 NULL, &pl_push) == VK_SUCCESS);
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				 .setLayoutCount = 1,
				 .pSetLayouts = &dsl_dyn},
	                 NULL, &pl_dyn) == VK_SUCCESS);
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				 .setLayoutCount = 1,
				 .pSetLayouts = &dsl_static},
	                 NULL, &pl_static) == VK_SUCCESS);
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				 .setLayoutCount = 1,
				 .pSetLayouts = &dsl_uab},
	                 NULL, &pl_uab) == VK_SUCCESS);
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO},
	                 NULL, &pl_empty) == VK_SUCCESS);

	VkPipeline comp_pipe = VK_NULL_HANDLE;
	const VkComputePipelineCreateInfo pipe_ci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = sm,
	                  .pName = "main"},
		.layout = pl_empty,
	};
	assert(create_cp_pipe(dev, VK_NULL_HANDLE, 1, &pipe_ci, NULL, &comp_pipe) == VK_SUCCESS);

	VkCommandPool cp = VK_NULL_HANDLE;
	assert(create_cp(dev,
	                 &(VkCommandPoolCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
				 .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
				 .queueFamilyIndex = 0},
	                 NULL, &cp) == VK_SUCCESS);
	VkCommandBuffer cb = VK_NULL_HANDLE;
	assert(alloc_cb(dev,
	                &(VkCommandBufferAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
				.commandPool = cp,
				.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
				.commandBufferCount = 1},
	                &cb) == VK_SUCCESS);
	VkQueue q = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &q);
	VkFence fence = VK_NULL_HANDLE;
	assert(create_fence(dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
	                    NULL, &fence) == VK_SUCCESS);

	const VkCommandBufferBeginInfo cbbi = {.sType =
	                                               VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	const VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                         .commandBufferCount = 1,
	                         .pCommandBuffers = &cb};
	uint32_t stamp = 1u;

	/* 1. Push descriptor narrowing: 4 KiB @ offset 0, then 4 KiB @ offset 8 MiB. */
	const VkDescriptorBufferInfo push_bi0 = {.buffer = mir_buf, .offset = 0, .range = 4096};
	const VkWriteDescriptorSet push_w0 = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &push_bi0,
	};
	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_push_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_push, 0, 1, &push_w0);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t push0_bytes = atomic_load(&last_mirror_copy_bytes);
	if (push0_bytes == 0 || push0_bytes > 262144u || !captured_mirror_covers(mir_va) ||
	    captured_mirror_covers(mir_va + (8ull << 20))) {
		fprintf(stderr, "Push desc @0 narrowing failed: bytes=%llu cov0=%d cov8M=%d\n",
		        (unsigned long long)push0_bytes, captured_mirror_covers(mir_va),
		        captured_mirror_covers(mir_va + (8ull << 20)));
		failed = 1;
	}

	const VkDescriptorBufferInfo push_bi8 = {
		.buffer = mir_buf, .offset = 8ull << 20, .range = 4096};
	const VkWriteDescriptorSet push_w8 = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &push_bi8,
	};
	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_push_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_push, 0, 1, &push_w8);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t push8_bytes = atomic_load(&last_mirror_copy_bytes);
	if (push8_bytes == 0 || push8_bytes > 262144u ||
	    !captured_mirror_covers(mir_va + (8ull << 20)) || captured_mirror_covers(mir_va)) {
		fprintf(stderr, "Push desc @8M narrowing failed: bytes=%llu cov0=%d cov8M=%d\n",
		        (unsigned long long)push8_bytes, captured_mirror_covers(mir_va),
		        captured_mirror_covers(mir_va + (8ull << 20)));
		failed = 1;
	}

	/* 2. Dynamic UBO narrowing: offset 0, then dynamicOffset 8 MiB. */
	const VkDescriptorBufferInfo dyn_bi = {.buffer = mir_buf, .offset = 0, .range = 4096};
	const VkWriteDescriptorSet dyn_w = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = dyn_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		.pBufferInfo = &dyn_bi,
	};
	update_ds(dev, 1, &dyn_w, 0, NULL);

	uint32_t dyn_off = 0u;
	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_dyn, 0, 1, &dyn_set, 1, &dyn_off);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t dyn0_bytes = atomic_load(&last_mirror_copy_bytes);
	if (dyn0_bytes == 0 || dyn0_bytes > 262144u || !captured_mirror_covers(mir_va) ||
	    captured_mirror_covers(mir_va + (8ull << 20))) {
		fprintf(stderr, "Dynamic UBO @0 narrowing failed: bytes=%llu cov0=%d cov8M=%d\n",
		        (unsigned long long)dyn0_bytes, captured_mirror_covers(mir_va),
		        captured_mirror_covers(mir_va + (8ull << 20)));
		failed = 1;
	}

	dyn_off = 8u << 20;
	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_dyn, 0, 1, &dyn_set, 1, &dyn_off);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t dyn8_bytes = atomic_load(&last_mirror_copy_bytes);
	if (dyn8_bytes == 0 || dyn8_bytes > 262144u ||
	    !captured_mirror_covers(mir_va + (8ull << 20)) || captured_mirror_covers(mir_va)) {
		fprintf(stderr, "Dynamic UBO @8M narrowing failed: bytes=%llu cov0=%d cov8M=%d\n",
		        (unsigned long long)dyn8_bytes, captured_mirror_covers(mir_va),
		        captured_mirror_covers(mir_va + (8ull << 20)));
		failed = 1;
	}

	/* 3. Non-mutable VkDescriptorSet isolation, overwrite, and VRAM-only skip. */
	const VkDescriptorBufferInfo set_a_bi0 = {.buffer = mir_buf, .offset = 0, .range = 4096};
	const VkDescriptorBufferInfo set_b_bi = {.buffer = vram_buf, .offset = 0, .range = 4096};
	const VkWriteDescriptorSet init_sets_w[2] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = set_a,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &set_a_bi0,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = set_b,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &set_b_bi,
		},
	};
	update_ds(dev, 2, init_sets_w, 0, NULL);

	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_static, 0, 1, &set_a, 0, NULL);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t seta0_bytes = atomic_load(&last_mirror_copy_bytes);
	if (seta0_bytes == 0 || seta0_bytes > 262144u || !captured_mirror_covers(mir_va) ||
	    captured_mirror_covers(mir_va + (8ull << 20))) {
		fprintf(stderr, "Static set A @0 failed: bytes=%llu cov0=%d cov8M=%d\n",
		        (unsigned long long)seta0_bytes, captured_mirror_covers(mir_va),
		        captured_mirror_covers(mir_va + (8ull << 20)));
		failed = 1;
	}

	const VkDescriptorBufferInfo set_a_bi8 = {
		.buffer = mir_buf, .offset = 8ull << 20, .range = 4096};
	const VkWriteDescriptorSet set_a_w8 = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = set_a,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &set_a_bi8,
	};
	update_ds(dev, 1, &set_a_w8, 0, NULL);
	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_static, 0, 1, &set_a, 0, NULL);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t seta8_bytes = atomic_load(&last_mirror_copy_bytes);
	if (seta8_bytes == 0 || seta8_bytes > 262144u ||
	    !captured_mirror_covers(mir_va + (8ull << 20)) || captured_mirror_covers(mir_va)) {
		fprintf(stderr, "Static set A overwrite @8M failed: bytes=%llu cov0=%d cov8M=%d\n",
		        (unsigned long long)seta8_bytes, captured_mirror_covers(mir_va),
		        captured_mirror_covers(mir_va + (8ull << 20)));
		failed = 1;
	}

	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	atomic_store(&last_exec_push0_flags, 0);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_static, 0, 1, &set_b, 0, NULL);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t setb_bytes = atomic_load(&last_mirror_copy_bytes);
	if (setb_bytes != 0 || atomic_load(&last_mirror_copy_count) != 0 ||
	    captured_mirror_covers(mir_va) || captured_mirror_covers(mir_va + (8ull << 20))) {
		fprintf(stderr,
		        "VRAM-only set B unexpectedly covered app mirror: bytes=%llu count=%u "
		        "cov0=%d cov8M=%d flags=%#x\n",
		        (unsigned long long)setb_bytes, atomic_load(&last_mirror_copy_count),
		        captured_mirror_covers(mir_va),
		        captured_mirror_covers(mir_va + (8ull << 20)),
		        atomic_load(&last_exec_push0_flags));
		failed = 1;
	}

	/* vkCopyDescriptorSets from set A (@8M) -> set B must propagate mirror tracking. */
	const VkCopyDescriptorSet copy_a_to_b = {
		.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
		.srcSet = set_a,
		.srcBinding = 0,
		.srcArrayElement = 0,
		.dstSet = set_b,
		.dstBinding = 0,
		.dstArrayElement = 0,
		.descriptorCount = 1,
	};
	update_ds(dev, 0, NULL, 1, &copy_a_to_b);
	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_static, 0, 1, &set_b, 0, NULL);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t copyb_bytes = atomic_load(&last_mirror_copy_bytes);
	if (copyb_bytes == 0 || copyb_bytes > 262144u ||
	    !captured_mirror_covers(mir_va + (8ull << 20)) || captured_mirror_covers(mir_va)) {
		fprintf(stderr, "Copied set B @8M failed: bytes=%llu cov0=%d cov8M=%d\n",
		        (unsigned long long)copyb_bytes, captured_mirror_covers(mir_va),
		        captured_mirror_covers(mir_va + (8ull << 20)));
		failed = 1;
	}

	/* 4. UPDATE_AFTER_BIND soundness: bind BEFORE update, update BEFORE submit. */
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_uab, 0, 1, &uab_set, 0, NULL);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);

	const VkDescriptorBufferInfo uab_bi12 = {
		.buffer = mir_buf, .offset = 12ull << 20, .range = 4096};
	const VkWriteDescriptorSet uab_w12 = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = uab_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &uab_bi12,
	};
	update_ds(dev, 1, &uab_w12, 0, NULL);
	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t uab12_bytes = atomic_load(&last_mirror_copy_bytes);
	if (uab12_bytes == 0 || uab12_bytes > 262144u ||
	    !captured_mirror_covers(mir_va + (12ull << 20))) {
		fprintf(stderr, "UPDATE_AFTER_BIND @12M failed: bytes=%llu cov12M=%d\n",
		        (unsigned long long)uab12_bytes,
		        captured_mirror_covers(mir_va + (12ull << 20)));
		failed = 1;
	}

	/* 5. VK_EXT_descriptor_buffer isolation + exact sizing.
	 * Allocate a 64 KiB descriptor buffer and a 4 MiB peer buffer in a second 16 MiB
	 * mirrored chunk; verify binding the descriptor buffer scans the 64 KiB descriptor
	 * buffer (128 KiB block) + vkGetDescriptorEXT's 4 MiB UBO + UAB's 12 MiB UBO,
	 * does NOT scan the peer buffer, and a subsequent push-descriptor submit stays
	 * isolated from desc_mask. */
	const uint64_t desc_buf_sz = 65536u;
	const uint64_t peer_buf_sz = 4ull << 20;
	VkDeviceMemory desc_mem = VK_NULL_HANDLE, peer_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev,
	                 &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                         .pNext = &bda_fl,
	                                         .allocationSize = desc_buf_sz,
	                                         .memoryTypeIndex = 1},
	                 NULL, &desc_mem) == VK_SUCCESS);
	assert(alloc_mem(dev,
	                 &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                         .pNext = &bda_fl,
	                                         .allocationSize = peer_buf_sz,
	                                         .memoryTypeIndex = 1},
	                 NULL, &peer_mem) == VK_SUCCESS);
	void *desc_map = NULL, *peer_map = NULL;
	assert(map_mem(dev, desc_mem, 0, desc_buf_sz, 0, &desc_map) == VK_SUCCESS);
	assert(map_mem(dev, peer_mem, 0, peer_buf_sz, 0, &peer_map) == VK_SUCCESS);

	VkBuffer desc_buf = VK_NULL_HANDLE, peer_buf = VK_NULL_HANDLE;
	assert(create_buf(dev,
	                  &(VkBufferCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
				  .size = desc_buf_sz,
				  .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
	                                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
	                  NULL, &desc_buf) == VK_SUCCESS);
	assert(bind_buf(dev, desc_buf, desc_mem, 0) == VK_SUCCESS);
	assert(create_buf(dev,
	                  &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                                        .size = peer_buf_sz,
	                                        .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
	                                                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
	                  NULL, &peer_buf) == VK_SUCCESS);
	assert(bind_buf(dev, peer_buf, peer_mem, 0) == VK_SUCCESS);

	const VkDeviceAddress desc_buf_va = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = desc_buf});
	const VkDeviceAddress peer_buf_va = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = peer_buf});
	assert(desc_buf_va >= MACNV_VK_MIRROR_VA_START && desc_buf_va < MACNV_VK_MIRROR_VA_END);
	assert(peer_buf_va >= MACNV_VK_MIRROR_VA_START && peer_buf_va < MACNV_VK_MIRROR_VA_END);

	const VkDescriptorAddressInfoEXT edb_ubo_addr = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
		.address = mir_va + (4ull << 20),
		.range = 4096,
	};
	const VkDescriptorGetInfoEXT edb_get = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.data.pUniformBuffer = &edb_ubo_addr,
	};
	get_desc_ext(dev, &edb_get, db_props.uniformBufferDescriptorSize, desc_map);

	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	dirty_pages((uint8_t *)desc_map, desc_buf_sz, stamp++);
	dirty_pages((uint8_t *)peer_map, peer_buf_sz, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	const VkDescriptorBufferBindingInfoEXT dbbi = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
		.address = desc_buf_va,
		.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
	};
	cmd_bind_db(cb, 1, &dbbi);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t edb_bytes = atomic_load(&last_mirror_copy_bytes);
	const uint64_t peer_tail_va = peer_buf_va + (2ull << 20);
	if (edb_bytes == 0 || edb_bytes > 524288u ||
	    !captured_mirror_covers(mir_va + (4ull << 20)) ||
	    !captured_mirror_covers(desc_buf_va) || captured_mirror_covers(peer_tail_va)) {
		fprintf(stderr,
		        "Descriptor buffer sizing/desc_mask failed: bytes=%llu cov4M=%d "
		        "covDB=%d covPeer=%d\n",
		        (unsigned long long)edb_bytes,
		        captured_mirror_covers(mir_va + (4ull << 20)),
		        captured_mirror_covers(desc_buf_va), captured_mirror_covers(peer_tail_va));
		failed = 1;
	}

	/* Push-descriptor submit after EDB must NOT pull in EDB/UAB desc_mask. */
	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_push_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_push, 0, 1, &push_w0);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t push_iso_bytes = atomic_load(&last_mirror_copy_bytes);
	if (push_iso_bytes == 0 || push_iso_bytes > 262144u || !captured_mirror_covers(mir_va) ||
	    captured_mirror_covers(mir_va + (4ull << 20)) ||
	    captured_mirror_covers(mir_va + (12ull << 20))) {
		fprintf(stderr,
		        "Push desc isolation from desc_mask failed: bytes=%llu cov0=%d "
		        "cov4M=%d cov12M=%d\n",
		        (unsigned long long)push_iso_bytes, captured_mirror_covers(mir_va),
		        captured_mirror_covers(mir_va + (4ull << 20)),
		        captured_mirror_covers(mir_va + (12ull << 20)));
		failed = 1;
	}

	/* 6. Idle-chunk desc_mask clear: free all mirrored allocations so the single retained
	 * idle chunk drops to 0 users (clearing its desc_mask), then reallocate and verify
	 * stale 4 MiB / 12 MiB desc_mask bits are gone. */
	unmap_mem(dev, desc_mem);
	unmap_mem(dev, peer_mem);
	unmap_mem(dev, mir_mem);
	destroy_buf(dev, desc_buf, NULL);
	destroy_buf(dev, peer_buf, NULL);
	destroy_buf(dev, mir_buf, NULL);
	free_mem(dev, desc_mem, NULL);
	free_mem(dev, peer_mem, NULL);
	free_mem(dev, mir_mem, NULL);

	VkDeviceMemory mir_mem2 = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &mir_ai, NULL, &mir_mem2) == VK_SUCCESS);
	void *mir_map2 = NULL;
	assert(map_mem(dev, mir_mem2, 0, mir_size, 0, &mir_map2) == VK_SUCCESS);
	VkBuffer mir_buf2 = VK_NULL_HANDLE;
	assert(create_buf(dev, &mir_bci, NULL, &mir_buf2) == VK_SUCCESS);
	assert(bind_buf(dev, mir_buf2, mir_mem2, 0) == VK_SUCCESS);
	const VkDeviceAddress mir_va2 = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = mir_buf2});
	assert(mir_va2 >= MACNV_VK_MIRROR_VA_START && mir_va2 < MACNV_VK_MIRROR_VA_END);
	if (mir_va2 != mir_va) {
		fprintf(stderr,
		        "Expected retained idle mirrored chunk reuse (mir_va2=%#llx != %#llx)\n",
		        (unsigned long long)mir_va2, (unsigned long long)mir_va);
		failed = 1;
	}

	const VkDescriptorBufferInfo uab_bi0 = {.buffer = mir_buf2, .offset = 0, .range = 4096};
	const VkWriteDescriptorSet uab_w0 = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = uab_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &uab_bi0,
	};
	update_ds(dev, 1, &uab_w0, 0, NULL);
	dirty_pages((uint8_t *)mir_map2, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_uab, 0, 1, &uab_set, 0, NULL);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t idle_clear_bytes = atomic_load(&last_mirror_copy_bytes);
	if (idle_clear_bytes == 0 || idle_clear_bytes > 262144u ||
	    !captured_mirror_covers(mir_va2) || captured_mirror_covers(mir_va2 + (4ull << 20)) ||
	    captured_mirror_covers(mir_va2 + (12ull << 20))) {
		fprintf(stderr,
		        "Idle-chunk desc_mask clear failed: bytes=%llu cov0=%d cov4M=%d "
		        "cov12M=%d\n",
		        (unsigned long long)idle_clear_bytes, captured_mirror_covers(mir_va2),
		        captured_mirror_covers(mir_va2 + (4ull << 20)),
		        captured_mirror_covers(mir_va2 + (12ull << 20)));
		failed = 1;
	}

	printf("Mirror range narrowing offline: push0=%lluB push8M=%lluB dyn0=%lluB dyn8M=%lluB "
	       "setA0=%lluB setA8M=%lluB setB_vram=%lluB copyB8M=%lluB uab12M=%lluB edb=%lluB "
	       "pushIso=%lluB idleClear=%lluB: %s\n",
	       (unsigned long long)push0_bytes, (unsigned long long)push8_bytes,
	       (unsigned long long)dyn0_bytes, (unsigned long long)dyn8_bytes,
	       (unsigned long long)seta0_bytes, (unsigned long long)seta8_bytes,
	       (unsigned long long)setb_bytes, (unsigned long long)copyb_bytes,
	       (unsigned long long)uab12_bytes, (unsigned long long)edb_bytes,
	       (unsigned long long)push_iso_bytes, (unsigned long long)idle_clear_bytes,
	       failed ? "FAIL" : "PASS");

	unmap_mem(dev, mir_mem2);
	destroy_buf(dev, mir_buf2, NULL);
	free_mem(dev, mir_mem2, NULL);
	destroy_buf(dev, vram_buf, NULL);
	free_mem(dev, vram_mem, NULL);
	destroy_fence(dev, fence, NULL);
	destroy_cp(dev, cp, NULL);
	destroy_pipe(dev, comp_pipe, NULL);
	destroy_pl(dev, pl_empty, NULL);
	destroy_pl(dev, pl_uab, NULL);
	destroy_pl(dev, pl_static, NULL);
	destroy_pl(dev, pl_dyn, NULL);
	destroy_pl(dev, pl_push, NULL);
	destroy_sm(dev, sm, NULL);
	destroy_dp(dev, dp, NULL);
	destroy_dsl(dev, dsl_uab, NULL);
	destroy_dsl(dev, dsl_static, NULL);
	destroy_dsl(dev, dsl_dyn, NULL);
	destroy_dsl(dev, dsl_push, NULL);
	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);
	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after mirror range narrowing test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	if (saved_mir_edb_copy) {
		setenv("NVK_MACNV_MIRROR_EDB", saved_mir_edb_copy, 1);
		free(saved_mir_edb_copy);
	} else {
		unsetenv("NVK_MACNV_MIRROR_EDB");
	}
	if (saved_edb_gart_copy) {
		setenv("NVK_MACNV_EDB_GART", saved_edb_gart_copy, 1);
		free(saved_edb_gart_copy);
	} else {
		unsetenv("NVK_MACNV_EDB_GART");
	}
	return failed;
}

static int test_mirror_range_narrowing_edge_cases(PFN_vkGetInstanceProcAddr gipa)
{
	const char *saved_mir_edb = getenv("NVK_MACNV_MIRROR_EDB");
	char *saved_mir_edb_copy = saved_mir_edb ? strdup(saved_mir_edb) : NULL;
	setenv("NVK_MACNV_MIRROR_EDB", "1", 1);
	/* These tests exercise EDB desc_mask marking, which only the legacy mirror path does. */
	const char *saved_edb_gart = getenv("NVK_MACNV_EDB_GART");
	char *saved_edb_gart_copy = saved_edb_gart ? strdup(saved_edb_gart) : NULL;
	setenv("NVK_MACNV_EDB_GART", "0", 1);

	int failed = 0;
	mvk_init();
	g_mvk.gpu_auto = 1;
	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	VkPhysicalDeviceDescriptorBufferFeaturesEXT db_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
		.descriptorBuffer = VK_TRUE,
	};
	VkPhysicalDeviceVulkan12Features vk12_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.pNext = &db_feat,
		.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE,
		.bufferDeviceAddress = VK_TRUE,
	};
	const char *dev_exts[] = {
		VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME,
		VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &vk12_feat,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
		.enabledExtensionCount = 2,
		.ppEnabledExtensionNames = dev_exts,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
	PFN_vkMapMemory map_mem = (PFN_vkMapMemory)gdpa(dev, "vkMapMemory");
	PFN_vkUnmapMemory unmap_mem = (PFN_vkUnmapMemory)gdpa(dev, "vkUnmapMemory");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
	PFN_vkBindBufferMemory bind_buf = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
	PFN_vkGetBufferDeviceAddress get_bda =
		(PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddress");
	PFN_vkCreateDescriptorSetLayout create_dsl =
		(PFN_vkCreateDescriptorSetLayout)gdpa(dev, "vkCreateDescriptorSetLayout");
	PFN_vkDestroyDescriptorSetLayout destroy_dsl =
		(PFN_vkDestroyDescriptorSetLayout)gdpa(dev, "vkDestroyDescriptorSetLayout");
	PFN_vkCreateDescriptorPool create_dp =
		(PFN_vkCreateDescriptorPool)gdpa(dev, "vkCreateDescriptorPool");
	PFN_vkDestroyDescriptorPool destroy_dp =
		(PFN_vkDestroyDescriptorPool)gdpa(dev, "vkDestroyDescriptorPool");
	PFN_vkAllocateDescriptorSets alloc_ds =
		(PFN_vkAllocateDescriptorSets)gdpa(dev, "vkAllocateDescriptorSets");
	PFN_vkUpdateDescriptorSets update_ds =
		(PFN_vkUpdateDescriptorSets)gdpa(dev, "vkUpdateDescriptorSets");
	PFN_vkCreateDescriptorUpdateTemplate create_dut =
		(PFN_vkCreateDescriptorUpdateTemplate)gdpa(dev, "vkCreateDescriptorUpdateTemplate");
	PFN_vkDestroyDescriptorUpdateTemplate destroy_dut =
		(PFN_vkDestroyDescriptorUpdateTemplate)gdpa(dev,
	                                                    "vkDestroyDescriptorUpdateTemplate");
	PFN_vkCreateShaderModule create_sm =
		(PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
	PFN_vkDestroyShaderModule destroy_sm =
		(PFN_vkDestroyShaderModule)gdpa(dev, "vkDestroyShaderModule");
	PFN_vkCreatePipelineLayout create_pl =
		(PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
	PFN_vkDestroyPipelineLayout destroy_pl =
		(PFN_vkDestroyPipelineLayout)gdpa(dev, "vkDestroyPipelineLayout");
	PFN_vkCreateComputePipelines create_cp_pipe =
		(PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
	PFN_vkDestroyPipeline destroy_pipe = (PFN_vkDestroyPipeline)gdpa(dev, "vkDestroyPipeline");
	PFN_vkCreateCommandPool create_cp =
		(PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
	PFN_vkDestroyCommandPool destroy_cp =
		(PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
	PFN_vkAllocateCommandBuffers alloc_cb =
		(PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
	PFN_vkBeginCommandBuffer begin_cb =
		(PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
	PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
	PFN_vkResetCommandBuffer reset_cb =
		(PFN_vkResetCommandBuffer)gdpa(dev, "vkResetCommandBuffer");
	PFN_vkCmdBindPipeline cmd_bind_pipe = (PFN_vkCmdBindPipeline)gdpa(dev, "vkCmdBindPipeline");
	PFN_vkCmdBindDescriptorSets cmd_bind_ds =
		(PFN_vkCmdBindDescriptorSets)gdpa(dev, "vkCmdBindDescriptorSets");
	PFN_vkCmdPushDescriptorSetWithTemplateKHR cmd_push_ds_tmpl =
		(PFN_vkCmdPushDescriptorSetWithTemplateKHR)gdpa(
			dev, "vkCmdPushDescriptorSetWithTemplateKHR");
	PFN_vkCmdBindDescriptorBuffersEXT cmd_bind_db =
		(PFN_vkCmdBindDescriptorBuffersEXT)gdpa(dev, "vkCmdBindDescriptorBuffersEXT");
	PFN_vkCmdDispatch cmd_dispatch = (PFN_vkCmdDispatch)gdpa(dev, "vkCmdDispatch");
	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkResetFences reset_fences = (PFN_vkResetFences)gdpa(dev, "vkResetFences");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");
	assert(create_dut && destroy_dut && cmd_push_ds_tmpl && cmd_bind_db);

	/* 16 MiB mirrored memory (type 1) and 64 KiB VRAM buffer (type 0). */
	const uint64_t mir_size = 16ull << 20;
	const VkMemoryAllocateFlagsInfo bda_fl = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	const VkMemoryAllocateInfo mir_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_fl,
		.allocationSize = mir_size,
		.memoryTypeIndex = 1,
	};
	VkDeviceMemory mir_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &mir_ai, NULL, &mir_mem) == VK_SUCCESS);
	void *mir_map = NULL;
	assert(map_mem(dev, mir_mem, 0, mir_size, 0, &mir_map) == VK_SUCCESS);

	const VkBufferCreateInfo mir_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = mir_size,
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkBuffer mir_buf = VK_NULL_HANDLE;
	assert(create_buf(dev, &mir_bci, NULL, &mir_buf) == VK_SUCCESS);
	assert(bind_buf(dev, mir_buf, mir_mem, 0) == VK_SUCCESS);
	const VkDeviceAddress mir_va = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = mir_buf});
	assert(mir_va >= MACNV_VK_MIRROR_VA_START && mir_va < MACNV_VK_MIRROR_VA_END);

	/* 64 KiB buffer placed at [4 MiB + 64 KiB, 4 MiB + 128 KiB), flush against the end
	 * of 128 KiB block 32 so an unclamped 64 KiB range + 32 KiB dynamicOffset spills
	 * into block 33 (4 MiB + 128 KiB). */
	const uint64_t dyn_tail_off = (4ull << 20) + 65536u;
	const uint64_t dyn_tail_sz = 65536u;
	VkBuffer dyn_tail_buf = VK_NULL_HANDLE;
	assert(create_buf(dev,
	                  &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                                        .size = dyn_tail_sz,
	                                        .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT},
	                  NULL, &dyn_tail_buf) == VK_SUCCESS);
	assert(bind_buf(dev, dyn_tail_buf, mir_mem, dyn_tail_off) == VK_SUCCESS);

	VkDeviceMemory vram_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev,
	                 &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                         .allocationSize = 65536,
	                                         .memoryTypeIndex = 0},
	                 NULL, &vram_mem) == VK_SUCCESS);
	VkBuffer vram_buf = VK_NULL_HANDLE;
	assert(create_buf(dev,
	                  &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                                        .size = 65536,
	                                        .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
	                                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT},
	                  NULL, &vram_buf) == VK_SUCCESS);
	assert(bind_buf(dev, vram_buf, vram_mem, 0) == VK_SUCCESS);

	/* Descriptor set layouts. */
	const VkDescriptorSetLayoutBinding b_dyn_ubo = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	const VkDescriptorSetLayoutBinding b_ubo = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	const VkDescriptorSetLayoutBinding b_static2[2] = {
		{.binding = 0,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
		{.binding = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
	};
	const VkDescriptorSetLayoutBinding b_big_ssbo = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.descriptorCount = 66,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	const VkDescriptorBindingFlags uab_flag = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
	const VkDescriptorSetLayoutBindingFlagsCreateInfo uab_flags_ci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
		.bindingCount = 1,
		.pBindingFlags = &uab_flag,
	};

	VkDescriptorSetLayout dsl_dyn = VK_NULL_HANDLE, dsl_uab = VK_NULL_HANDLE,
			      dsl_static2 = VK_NULL_HANDLE, dsl_push = VK_NULL_HANDLE,
			      dsl_big = VK_NULL_HANDLE;
	assert(create_dsl(dev,
	                  &(VkDescriptorSetLayoutCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				  .bindingCount = 1,
				  .pBindings = &b_dyn_ubo},
	                  NULL, &dsl_dyn) == VK_SUCCESS);
	assert(create_dsl(
		       dev,
		       &(VkDescriptorSetLayoutCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			       .pNext = &uab_flags_ci,
			       .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
			       .bindingCount = 1,
			       .pBindings = &b_ubo},
		       NULL, &dsl_uab) == VK_SUCCESS);
	assert(create_dsl(dev,
	                  &(VkDescriptorSetLayoutCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				  .bindingCount = 2,
				  .pBindings = b_static2},
	                  NULL, &dsl_static2) == VK_SUCCESS);
	assert(create_dsl(dev,
	                  &(VkDescriptorSetLayoutCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				  .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
				  .bindingCount = 1,
				  .pBindings = &b_ubo},
	                  NULL, &dsl_push) == VK_SUCCESS);
	assert(create_dsl(dev,
	                  &(VkDescriptorSetLayoutCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				  .bindingCount = 1,
				  .pBindings = &b_big_ssbo},
	                  NULL, &dsl_big) == VK_SUCCESS);

	const VkDescriptorPoolSize dp_sizes[] = {
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 8},
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 4},
		{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 68},
	};
	VkDescriptorPool dp = VK_NULL_HANDLE;
	assert(create_dp(dev,
	                 &(VkDescriptorPoolCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
				 .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
				 .maxSets = 8,
				 .poolSizeCount = 3,
				 .pPoolSizes = dp_sizes},
	                 NULL, &dp) == VK_SUCCESS);

	const VkDescriptorSetLayout alloc_layouts[4] = {dsl_dyn, dsl_uab, dsl_static2, dsl_big};
	VkDescriptorSet alloc_sets[4] = {0};
	assert(alloc_ds(dev,
	                &(VkDescriptorSetAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = dp,
				.descriptorSetCount = 4,
				.pSetLayouts = alloc_layouts},
	                alloc_sets) == VK_SUCCESS);
	VkDescriptorSet dyn_set = alloc_sets[0];
	VkDescriptorSet uab_set = alloc_sets[1];
	VkDescriptorSet static_dst = alloc_sets[2];
	VkDescriptorSet big_set = alloc_sets[3];

	VkShaderModule sm = VK_NULL_HANDLE;
	assert(create_sm(dev,
	                 &(VkShaderModuleCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
				 .codeSize = sizeof(nop_comp_spv),
				 .pCode = nop_comp_spv},
	                 NULL, &sm) == VK_SUCCESS);
	VkPipelineLayout pl_dyn = VK_NULL_HANDLE, pl_static2 = VK_NULL_HANDLE,
			 pl_push = VK_NULL_HANDLE, pl_big = VK_NULL_HANDLE,
			 pl_empty = VK_NULL_HANDLE;
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				 .setLayoutCount = 1,
				 .pSetLayouts = &dsl_dyn},
	                 NULL, &pl_dyn) == VK_SUCCESS);
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				 .setLayoutCount = 1,
				 .pSetLayouts = &dsl_static2},
	                 NULL, &pl_static2) == VK_SUCCESS);
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				 .setLayoutCount = 1,
				 .pSetLayouts = &dsl_push},
	                 NULL, &pl_push) == VK_SUCCESS);
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				 .setLayoutCount = 1,
				 .pSetLayouts = &dsl_big},
	                 NULL, &pl_big) == VK_SUCCESS);
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO},
	                 NULL, &pl_empty) == VK_SUCCESS);

	const VkDescriptorUpdateTemplateEntry push_tmpl_entry = {
		.dstBinding = 0,
		.dstArrayElement = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.offset = 0,
		.stride = sizeof(VkDescriptorBufferInfo),
	};
	VkDescriptorUpdateTemplate push_tmpl = VK_NULL_HANDLE;
	assert(create_dut(dev,
	                  &(VkDescriptorUpdateTemplateCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
				  .descriptorUpdateEntryCount = 1,
				  .pDescriptorUpdateEntries = &push_tmpl_entry,
				  .templateType =
					  VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR,
				  .descriptorSetLayout = dsl_push,
				  .pipelineBindPoint = VK_PIPELINE_BIND_POINT_COMPUTE,
				  .pipelineLayout = pl_push,
				  .set = 0},
	                  NULL, &push_tmpl) == VK_SUCCESS);

	VkPipeline comp_pipe = VK_NULL_HANDLE;
	const VkComputePipelineCreateInfo pipe_ci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = sm,
	                  .pName = "main"},
		.layout = pl_empty,
	};
	assert(create_cp_pipe(dev, VK_NULL_HANDLE, 1, &pipe_ci, NULL, &comp_pipe) == VK_SUCCESS);

	VkCommandPool cp = VK_NULL_HANDLE;
	assert(create_cp(dev,
	                 &(VkCommandPoolCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
				 .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
				 .queueFamilyIndex = 0},
	                 NULL, &cp) == VK_SUCCESS);
	VkCommandBuffer cb = VK_NULL_HANDLE;
	assert(alloc_cb(dev,
	                &(VkCommandBufferAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
				.commandPool = cp,
				.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
				.commandBufferCount = 1},
	                &cb) == VK_SUCCESS);
	VkQueue q = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &q);
	VkFence fence = VK_NULL_HANDLE;
	assert(create_fence(dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
	                    NULL, &fence) == VK_SUCCESS);

	const VkCommandBufferBeginInfo cbbi = {.sType =
	                                               VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	const VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                         .commandBufferCount = 1,
	                         .pCommandBuffers = &cb};
	uint32_t stamp = 100u;

	/* (c) VK_WHOLE_SIZE on UNIFORM_BUFFER_DYNAMIC with nonzero dynamicOffset clamps
	 * accurately to buf_end without spilling into block 33 (4 MiB + 128 KiB). */
	const VkDescriptorBufferInfo dyn_whole_bi = {
		.buffer = dyn_tail_buf, .offset = 0, .range = VK_WHOLE_SIZE};
	const VkWriteDescriptorSet dyn_whole_w = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = dyn_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		.pBufferInfo = &dyn_whole_bi,
	};
	update_ds(dev, 1, &dyn_whole_w, 0, NULL);

	const uint32_t dyn_off = 32768u;
	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_dyn, 0, 1, &dyn_set, 1, &dyn_off);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t dyn_whole_bytes = atomic_load(&last_mirror_copy_bytes);
	if (dyn_whole_bytes == 0 || dyn_whole_bytes > 131072u ||
	    !captured_mirror_covers(mir_va + dyn_tail_off + dyn_off) ||
	    captured_mirror_covers(mir_va + (4ull << 20) + 131072u) ||
	    captured_mirror_covers(mir_va)) {
		fprintf(stderr,
		        "Dynamic UBO VK_WHOLE_SIZE clamp failed: bytes=%llu covTail=%d "
		        "covNextBlk=%d cov0=%d\n",
		        (unsigned long long)dyn_whole_bytes,
		        captured_mirror_covers(mir_va + dyn_tail_off + dyn_off),
		        captured_mirror_covers(mir_va + (4ull << 20) + 131072u),
		        captured_mirror_covers(mir_va));
		failed = 1;
	}

	/* (b) vkCopyDescriptorSets from a mutable (UPDATE_AFTER_BIND) set into a non-mutable
	 * set promotes the destination cleanly, preserving existing destination entries and
	 * scanning the copied UAB range. */
	const VkDescriptorBufferInfo uab_bi12 = {
		.buffer = mir_buf, .offset = 12ull << 20, .range = 4096};
	const VkDescriptorBufferInfo dst_bi1 = {
		.buffer = mir_buf, .offset = 1ull << 20, .range = 4096};
	const VkDescriptorBufferInfo vram_bi = {.buffer = vram_buf, .offset = 0, .range = 4096};
	const VkWriteDescriptorSet copy_setup_w[3] = {
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = uab_set,
	         .dstBinding = 0,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .pBufferInfo = &uab_bi12},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = static_dst,
	         .dstBinding = 0,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .pBufferInfo = &dst_bi1},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = static_dst,
	         .dstBinding = 1,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .pBufferInfo = &vram_bi},
	};
	update_ds(dev, 3, copy_setup_w, 0, NULL);

	const VkCopyDescriptorSet copy_uab_to_static = {
		.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
		.srcSet = uab_set,
		.srcBinding = 0,
		.srcArrayElement = 0,
		.dstSet = static_dst,
		.dstBinding = 1,
		.dstArrayElement = 0,
		.descriptorCount = 1,
	};
	update_ds(dev, 0, NULL, 1, &copy_uab_to_static);

	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_static2, 0, 1, &static_dst, 0, NULL);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t copy_uab_bytes = atomic_load(&last_mirror_copy_bytes);
	if (copy_uab_bytes == 0 || copy_uab_bytes > 524288u ||
	    !captured_mirror_covers(mir_va + (1ull << 20)) ||
	    !captured_mirror_covers(mir_va + (12ull << 20)) ||
	    captured_mirror_covers(mir_va + (14ull << 20))) {
		fprintf(stderr,
		        "UAB->static copy promotion failed: bytes=%llu cov1M=%d cov12M=%d "
		        "cov14M=%d\n",
		        (unsigned long long)copy_uab_bytes,
		        captured_mirror_covers(mir_va + (1ull << 20)),
		        captured_mirror_covers(mir_va + (12ull << 20)),
		        captured_mirror_covers(mir_va + (14ull << 20)));
		failed = 1;
	}

	/* (d) vkCmdPushDescriptorSetWithTemplateKHR narrows to the pushed slice without
	 * setting uses_global_desc (must not pull in the 1 MiB / 12 MiB desc_mask bits). */
	const VkDescriptorBufferInfo push_tmpl_bi = {
		.buffer = mir_buf, .offset = 6ull << 20, .range = 4096};
	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_push_ds_tmpl(cb, push_tmpl, pl_push, 0, &push_tmpl_bi);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t tmpl_push_bytes = atomic_load(&last_mirror_copy_bytes);
	if (tmpl_push_bytes == 0 || tmpl_push_bytes > 131072u ||
	    !captured_mirror_covers(mir_va + (6ull << 20)) ||
	    captured_mirror_covers(mir_va + (1ull << 20)) ||
	    captured_mirror_covers(mir_va + (12ull << 20)) || captured_mirror_covers(mir_va)) {
		fprintf(stderr,
		        "Push desc template narrowing failed: bytes=%llu cov6M=%d cov1M=%d "
		        "cov12M=%d cov0=%d\n",
		        (unsigned long long)tmpl_push_bytes,
		        captured_mirror_covers(mir_va + (6ull << 20)),
		        captured_mirror_covers(mir_va + (1ull << 20)),
		        captured_mirror_covers(mir_va + (12ull << 20)),
		        captured_mirror_covers(mir_va));
		failed = 1;
	}

	/* (a) >64-entry non-mutable VkDescriptorSet promotion to global desc_mask:
	 * entries 0..63 are flushed on the 65th write (index 64) and not lost, and
	 * post-promotion writes (index 65) also mark desc_mask. */
	VkDescriptorBufferInfo big_bis[66];
	big_bis[0] = (VkDescriptorBufferInfo){.buffer = mir_buf, .offset = 0, .range = 4096};
	for (uint32_t i = 1; i < 64u; i++) {
		big_bis[i] = (VkDescriptorBufferInfo){.buffer = mir_buf,
		                                      .offset = (2ull << 20) + (uint64_t)i * 4096u,
		                                      .range = 4096};
	}
	big_bis[64] =
		(VkDescriptorBufferInfo){.buffer = mir_buf, .offset = 8ull << 20, .range = 4096};
	big_bis[65] =
		(VkDescriptorBufferInfo){.buffer = mir_buf, .offset = 10ull << 20, .range = 4096};
	const VkWriteDescriptorSet big_w = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = big_set,
		.dstBinding = 0,
		.dstArrayElement = 0,
		.descriptorCount = 66,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.pBufferInfo = big_bis,
	};
	update_ds(dev, 1, &big_w, 0, NULL);

	dirty_pages((uint8_t *)mir_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_ds(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_big, 0, 1, &big_set, 0, NULL);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t big_promo_bytes = atomic_load(&last_mirror_copy_bytes);
	if (big_promo_bytes == 0 || big_promo_bytes >= (2ull << 20) ||
	    !captured_mirror_covers(mir_va) ||
	    !captured_mirror_covers(mir_va + (2ull << 20) + 4096u) ||
	    !captured_mirror_covers(mir_va + (8ull << 20)) ||
	    !captured_mirror_covers(mir_va + (10ull << 20)) ||
	    captured_mirror_covers(mir_va + (14ull << 20))) {
		fprintf(stderr,
		        ">64-entry set promotion failed: bytes=%llu cov0=%d cov2M=%d cov8M=%d "
		        "cov10M=%d cov14M=%d\n",
		        (unsigned long long)big_promo_bytes, captured_mirror_covers(mir_va),
		        captured_mirror_covers(mir_va + (2ull << 20) + 4096u),
		        captured_mirror_covers(mir_va + (8ull << 20)),
		        captured_mirror_covers(mir_va + (10ull << 20)),
		        captured_mirror_covers(mir_va + (14ull << 20)));
		failed = 1;
	}

	/* Overwriting an entry on a promoted set after eager mirror_entries free must be safe. */
	const VkWriteDescriptorSet big_clear_w = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = big_set,
		.dstBinding = 0,
		.dstArrayElement = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.pBufferInfo = &vram_bi,
	};
	update_ds(dev, 1, &big_clear_w, 0, NULL);

	/* (e) >64 simultaneous mirrored VK_EXT_descriptor_buffers with aliasing:
	 * fill all 64 tracking slots in a dedicated 16 MiB mirrored chunk, bind a 65th
	 * 12 MiB descriptor buffer aliasing the smaller 64 KiB tracked buffer at offset 0,
	 * verify full-chunk fallback while overflow > 0, and verify exact-size recovery
	 * after destroying the 65th buffer. */
	VkDeviceMemory db_ovf_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &mir_ai, NULL, &db_ovf_mem) == VK_SUCCESS);
	void *db_ovf_map = NULL;
	assert(map_mem(dev, db_ovf_mem, 0, mir_size, 0, &db_ovf_map) == VK_SUCCESS);

	VkBuffer tracked_dbs[64] = {0};
	for (uint32_t i = 0; i < 64u; i++) {
		const uint64_t sz = (i == 0u) ? 65536u : 4096u;
		const uint64_t off = (uint64_t)i * 4096u;
		assert(create_buf(
			       dev,
			       &(VkBufferCreateInfo){
				       .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
				       .size = sz,
				       .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
		                                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
			       NULL, &tracked_dbs[i]) == VK_SUCCESS);
		assert(bind_buf(dev, tracked_dbs[i], db_ovf_mem, off) == VK_SUCCESS);
	}
	const VkDeviceAddress db_ovf_va = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = tracked_dbs[0]});
	assert(db_ovf_va >= MACNV_VK_MIRROR_VA_START && db_ovf_va < MACNV_VK_MIRROR_VA_END);
	assert(db_ovf_va + mir_size <= mir_va || db_ovf_va >= mir_va + mir_size);

	const VkDescriptorBufferBindingInfoEXT ovf_dbbi = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
		.address = db_ovf_va,
		.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
	};

	/* Baseline at exactly 64 tracked descriptor buffers: exact 64 KiB (128 KiB block). */
	dirty_pages((uint8_t *)db_ovf_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_db(cb, 1, &ovf_dbbi);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t db64_bytes = atomic_load(&last_mirror_copy_bytes);
	if (db64_bytes == 0 || db64_bytes > 262144u || !captured_mirror_covers(db_ovf_va) ||
	    captured_mirror_covers(db_ovf_va + (8ull << 20))) {
		fprintf(stderr,
		        "64-entry descriptor buffer baseline failed: bytes=%llu cov0=%d cov8M=%d\n",
		        (unsigned long long)db64_bytes, captured_mirror_covers(db_ovf_va),
		        captured_mirror_covers(db_ovf_va + (8ull << 20)));
		failed = 1;
	}

	/* 65th descriptor buffer (12 MiB) aliasing tracked_dbs[0] (64 KiB) at offset 0. */
	VkBuffer alias_db_65 = VK_NULL_HANDLE;
	assert(create_buf(dev,
	                  &(VkBufferCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
				  .size = 12ull << 20,
				  .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
	                                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
	                  NULL, &alias_db_65) == VK_SUCCESS);
	assert(bind_buf(dev, alias_db_65, db_ovf_mem, 0) == VK_SUCCESS);

	dirty_pages((uint8_t *)db_ovf_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_db(cb, 1, &ovf_dbbi);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t db65_ovf_bytes = atomic_load(&last_mirror_copy_bytes);
	if (db65_ovf_bytes < mir_size || !captured_mirror_covers(db_ovf_va) ||
	    !captured_mirror_covers(db_ovf_va + (8ull << 20)) ||
	    !captured_mirror_covers(db_ovf_va + (15ull << 20))) {
		fprintf(stderr,
		        "65th aliased descriptor buffer overflow fallback failed: bytes=%llu "
		        "cov0=%d cov8M=%d cov15M=%d\n",
		        (unsigned long long)db65_ovf_bytes, captured_mirror_covers(db_ovf_va),
		        captured_mirror_covers(db_ovf_va + (8ull << 20)),
		        captured_mirror_covers(db_ovf_va + (15ull << 20)));
		failed = 1;
	}

	/* Destroy the 65th descriptor buffer and verify recovery to exact 64 KiB sizing. */
	destroy_buf(dev, alias_db_65, NULL);
	dirty_pages((uint8_t *)db_ovf_map, mir_size, stamp++);
	assert(reset_cb(cb, 0) == VK_SUCCESS && begin_cb(cb, &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cb, VK_PIPELINE_BIND_POINT_COMPUTE, comp_pipe);
	cmd_bind_db(cb, 1, &ovf_dbbi);
	cmd_dispatch(cb, 1, 1, 1);
	assert(end_cb(cb) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	const uint64_t db64_rec_bytes = atomic_load(&last_mirror_copy_bytes);
	if (db64_rec_bytes == 0 || db64_rec_bytes > 262144u || !captured_mirror_covers(db_ovf_va) ||
	    captured_mirror_covers(db_ovf_va + (8ull << 20)) ||
	    captured_mirror_covers(db_ovf_va + (15ull << 20))) {
		fprintf(stderr,
		        "Descriptor buffer overflow recovery failed: bytes=%llu cov0=%d "
		        "cov8M=%d cov15M=%d\n",
		        (unsigned long long)db64_rec_bytes, captured_mirror_covers(db_ovf_va),
		        captured_mirror_covers(db_ovf_va + (8ull << 20)),
		        captured_mirror_covers(db_ovf_va + (15ull << 20)));
		failed = 1;
	}

	printf("Mirror range narrowing edge cases offline: dynWhole=%lluB copyUab=%lluB "
	       "tmplPush=%lluB bigPromo=%lluB db64=%lluB db65Ovf=%lluB dbRec=%lluB: %s\n",
	       (unsigned long long)dyn_whole_bytes, (unsigned long long)copy_uab_bytes,
	       (unsigned long long)tmpl_push_bytes, (unsigned long long)big_promo_bytes,
	       (unsigned long long)db64_bytes, (unsigned long long)db65_ovf_bytes,
	       (unsigned long long)db64_rec_bytes, failed ? "FAIL" : "PASS");

	for (uint32_t i = 0; i < 64u; i++)
		destroy_buf(dev, tracked_dbs[i], NULL);
	unmap_mem(dev, db_ovf_mem);
	free_mem(dev, db_ovf_mem, NULL);
	destroy_buf(dev, dyn_tail_buf, NULL);
	destroy_buf(dev, mir_buf, NULL);
	unmap_mem(dev, mir_mem);
	free_mem(dev, mir_mem, NULL);
	destroy_buf(dev, vram_buf, NULL);
	free_mem(dev, vram_mem, NULL);
	destroy_fence(dev, fence, NULL);
	destroy_cp(dev, cp, NULL);
	destroy_pipe(dev, comp_pipe, NULL);
	destroy_dut(dev, push_tmpl, NULL);
	destroy_pl(dev, pl_empty, NULL);
	destroy_pl(dev, pl_big, NULL);
	destroy_pl(dev, pl_push, NULL);
	destroy_pl(dev, pl_static2, NULL);
	destroy_pl(dev, pl_dyn, NULL);
	destroy_sm(dev, sm, NULL);
	destroy_dp(dev, dp, NULL);
	destroy_dsl(dev, dsl_big, NULL);
	destroy_dsl(dev, dsl_push, NULL);
	destroy_dsl(dev, dsl_static2, NULL);
	destroy_dsl(dev, dsl_uab, NULL);
	destroy_dsl(dev, dsl_dyn, NULL);
	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);
	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr,
		        "Leaked mock resources after mirror range narrowing edge cases test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	if (saved_mir_edb_copy) {
		setenv("NVK_MACNV_MIRROR_EDB", saved_mir_edb_copy, 1);
		free(saved_mir_edb_copy);
	} else {
		unsetenv("NVK_MACNV_MIRROR_EDB");
	}
	if (saved_edb_gart_copy) {
		setenv("NVK_MACNV_EDB_GART", saved_edb_gart_copy, 1);
		free(saved_edb_gart_copy);
	} else {
		unsetenv("NVK_MACNV_EDB_GART");
	}
	return failed;
}

/* End-to-end offline check for ranged mirror drains, empty-range drain skipping, and lazy
 * per-page hash_valid invalidation across two separate mirrored Upload GART buffers A and B. */
static int test_mirror_ranged_drain_and_lazy_invalidation(PFN_vkGetInstanceProcAddr gipa)
{
	int failed = 0;
	mvk_init();
	g_mvk.gpu_auto = 1;
	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info_with_stats;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	vk_ops.chan_fence = NULL;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);
	captured_stats_vk = vk;

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	VkPhysicalDeviceVulkan12Features vk12_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.bufferDeviceAddress = VK_TRUE,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &vk12_feat,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
	PFN_vkBindBufferMemory bind_buf = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
	PFN_vkGetBufferDeviceAddress get_bda =
		(PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddress");
	PFN_vkCreateDescriptorSetLayout create_dsl =
		(PFN_vkCreateDescriptorSetLayout)gdpa(dev, "vkCreateDescriptorSetLayout");
	PFN_vkDestroyDescriptorSetLayout destroy_dsl =
		(PFN_vkDestroyDescriptorSetLayout)gdpa(dev, "vkDestroyDescriptorSetLayout");
	PFN_vkCreateDescriptorPool create_dp =
		(PFN_vkCreateDescriptorPool)gdpa(dev, "vkCreateDescriptorPool");
	PFN_vkDestroyDescriptorPool destroy_dp =
		(PFN_vkDestroyDescriptorPool)gdpa(dev, "vkDestroyDescriptorPool");
	PFN_vkAllocateDescriptorSets alloc_ds =
		(PFN_vkAllocateDescriptorSets)gdpa(dev, "vkAllocateDescriptorSets");
	PFN_vkUpdateDescriptorSets update_ds =
		(PFN_vkUpdateDescriptorSets)gdpa(dev, "vkUpdateDescriptorSets");
	PFN_vkCreateShaderModule create_sm =
		(PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
	PFN_vkDestroyShaderModule destroy_sm =
		(PFN_vkDestroyShaderModule)gdpa(dev, "vkDestroyShaderModule");
	PFN_vkCreatePipelineLayout create_pl =
		(PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
	PFN_vkDestroyPipelineLayout destroy_pl =
		(PFN_vkDestroyPipelineLayout)gdpa(dev, "vkDestroyPipelineLayout");
	PFN_vkCreateComputePipelines create_cp_pipe =
		(PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
	PFN_vkDestroyPipeline destroy_pipe = (PFN_vkDestroyPipeline)gdpa(dev, "vkDestroyPipeline");
	PFN_vkCreateCommandPool create_cp =
		(PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
	PFN_vkDestroyCommandPool destroy_cp =
		(PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
	PFN_vkAllocateCommandBuffers alloc_cb =
		(PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
	PFN_vkBeginCommandBuffer begin_cb =
		(PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
	PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
	PFN_vkCmdUpdateBuffer cmd_update_buf =
		(PFN_vkCmdUpdateBuffer)gdpa(dev, "vkCmdUpdateBuffer");
	PFN_vkCmdBindPipeline cmd_bind_pipe = (PFN_vkCmdBindPipeline)gdpa(dev, "vkCmdBindPipeline");
	PFN_vkCmdBindDescriptorSets cmd_bind_ds =
		(PFN_vkCmdBindDescriptorSets)gdpa(dev, "vkCmdBindDescriptorSets");
	PFN_vkCmdDispatch cmd_dispatch = (PFN_vkCmdDispatch)gdpa(dev, "vkCmdDispatch");
	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkResetFences reset_fences = (PFN_vkResetFences)gdpa(dev, "vkResetFences");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");

	/* Two separate 16 MiB mirrored Upload GART BOs so buf_a (256 KiB) and buf_b (256 KiB)
	 * live in distinct mirrored chunks and align exactly to 128 KiB block boundaries. */
	const uint64_t chunk_sz = 16ull << 20;
	const uint64_t buf_sz = 256ull << 10;
	const VkMemoryAllocateFlagsInfo bda_fl = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	const VkMemoryAllocateInfo mir_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_fl,
		.allocationSize = chunk_sz,
		.memoryTypeIndex = 1,
	};
	VkDeviceMemory mem_a = VK_NULL_HANDLE, mem_b = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &mir_ai, NULL, &mem_a) == VK_SUCCESS);
	assert(alloc_mem(dev, &mir_ai, NULL, &mem_b) == VK_SUCCESS);

	const VkBufferCreateInfo mir_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = buf_sz,
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkBuffer buf_a = VK_NULL_HANDLE, buf_b = VK_NULL_HANDLE;
	assert(create_buf(dev, &mir_bci, NULL, &buf_a) == VK_SUCCESS);
	assert(create_buf(dev, &mir_bci, NULL, &buf_b) == VK_SUCCESS);
	assert(bind_buf(dev, buf_a, mem_a, 0) == VK_SUCCESS);
	assert(bind_buf(dev, buf_b, mem_b, 0) == VK_SUCCESS);
	const VkDeviceAddress va_a = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = buf_a});
	const VkDeviceAddress va_b = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = buf_b});
	assert(va_a >= MACNV_VK_MIRROR_VA_START && va_a < MACNV_VK_MIRROR_VA_END);
	assert(va_b >= MACNV_VK_MIRROR_VA_START && va_b < MACNV_VK_MIRROR_VA_END);
	assert(va_a != va_b);

	const VkMemoryAllocateInfo vram_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = 65536,
		.memoryTypeIndex = 0,
	};
	VkDeviceMemory vram_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &vram_ai, NULL, &vram_mem) == VK_SUCCESS);
	VkBuffer vram_buf = VK_NULL_HANDLE;
	assert(create_buf(dev,
	                  &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                                        .size = 65536,
	                                        .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT},
	                  NULL, &vram_buf) == VK_SUCCESS);
	assert(bind_buf(dev, vram_buf, vram_mem, 0) == VK_SUCCESS);

	const VkDescriptorSetLayoutBinding ubo_bind = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
	assert(create_dsl(dev,
	                  &(VkDescriptorSetLayoutCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				  .bindingCount = 1,
				  .pBindings = &ubo_bind},
	                  NULL, &dsl) == VK_SUCCESS);

	const VkDescriptorPoolSize dp_sz = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 3,
	};
	VkDescriptorPool dp = VK_NULL_HANDLE;
	assert(create_dp(dev,
	                 &(VkDescriptorPoolCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
				 .maxSets = 3,
				 .poolSizeCount = 1,
				 .pPoolSizes = &dp_sz},
	                 NULL, &dp) == VK_SUCCESS);

	const VkDescriptorSetLayout dsls[3] = {dsl, dsl, dsl};
	VkDescriptorSet sets[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
	assert(alloc_ds(dev,
	                &(VkDescriptorSetAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = dp,
				.descriptorSetCount = 3,
				.pSetLayouts = dsls},
	                sets) == VK_SUCCESS);
	const VkDescriptorBufferInfo bi_a = {.buffer = buf_a, .offset = 0, .range = buf_sz};
	const VkDescriptorBufferInfo bi_b = {.buffer = buf_b, .offset = 0, .range = buf_sz};
	const VkDescriptorBufferInfo bi_v = {.buffer = vram_buf, .offset = 0, .range = 4096};
	const VkWriteDescriptorSet ws[3] = {
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = sets[0],
	         .dstBinding = 0,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .pBufferInfo = &bi_a},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = sets[1],
	         .dstBinding = 0,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .pBufferInfo = &bi_b},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = sets[2],
	         .dstBinding = 0,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .pBufferInfo = &bi_v},
	};
	update_ds(dev, 3, ws, 0, NULL);

	VkShaderModule sm = VK_NULL_HANDLE;
	assert(create_sm(dev,
	                 &(VkShaderModuleCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
				 .codeSize = sizeof(nop_comp_spv),
				 .pCode = nop_comp_spv},
	                 NULL, &sm) == VK_SUCCESS);
	VkPipelineLayout pl = VK_NULL_HANDLE;
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				 .setLayoutCount = 1,
				 .pSetLayouts = &dsl},
	                 NULL, &pl) == VK_SUCCESS);
	VkPipeline pipe = VK_NULL_HANDLE;
	assert(create_cp_pipe(
		       dev, VK_NULL_HANDLE, 1,
		       &(VkComputePipelineCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
			       .stage =
				       {.sType =
	                                        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                                .module = sm,
	                                .pName = "main"},
			       .layout = pl},
		       NULL, &pipe) == VK_SUCCESS);

	VkCommandPool cp = VK_NULL_HANDLE;
	assert(create_cp(dev,
	                 &(VkCommandPoolCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
				 .queueFamilyIndex = 0},
	                 NULL, &cp) == VK_SUCCESS);
	VkCommandBuffer cbs[4] = {0};
	assert(alloc_cb(dev,
	                &(VkCommandBufferAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
				.commandPool = cp,
				.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
				.commandBufferCount = 4},
	                cbs) == VK_SUCCESS);
	const VkCommandBufferBeginInfo cbbi = {.sType =
	                                               VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

	/* cbs[0]: pure transfer GPU write to buf_a (arms mirror_dirty_gen). */
	const uint32_t upd[4] = {11, 22, 33, 44};
	assert(begin_cb(cbs[0], &cbbi) == VK_SUCCESS);
	cmd_update_buf(cbs[0], buf_a, 0, sizeof(upd), upd);
	assert(end_cb(cbs[0]) == VK_SUCCESS);

	/* cbs[1]: shader referencing ONLY buf_a (mirrored). */
	assert(begin_cb(cbs[1], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	cmd_bind_ds(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sets[0], 0, NULL);
	cmd_dispatch(cbs[1], 1, 1, 1);
	assert(end_cb(cbs[1]) == VK_SUCCESS);

	/* cbs[2]: shader referencing ONLY buf_b (mirrored). */
	assert(begin_cb(cbs[2], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[2], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	cmd_bind_ds(cbs[2], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sets[1], 0, NULL);
	cmd_dispatch(cbs[2], 1, 1, 1);
	assert(end_cb(cbs[2]) == VK_SUCCESS);

	/* cbs[3]: shader referencing ONLY vram_buf (no mirrored memory -> nrange == 0). */
	assert(begin_cb(cbs[3], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[3], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	cmd_bind_ds(cbs[3], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sets[2], 0, NULL);
	cmd_dispatch(cbs[3], 1, 1, 1);
	assert(end_cb(cbs[3]) == VK_SUCCESS);

	VkQueue q = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &q);
	VkFence fence = VK_NULL_HANDLE;
	assert(create_fence(dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
	                    NULL, &fence) == VK_SUCCESS);

	const VkSubmitInfo si_gpu_wr = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                .commandBufferCount = 1,
	                                .pCommandBuffers = &cbs[0]};
	const VkSubmitInfo si_a = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                           .commandBufferCount = 1,
	                           .pCommandBuffers = &cbs[1]};
	const VkSubmitInfo si_b = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                           .commandBufferCount = 1,
	                           .pCommandBuffers = &cbs[2]};
	const VkSubmitInfo si_vram = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                              .commandBufferCount = 1,
	                              .pCommandBuffers = &cbs[3]};

	/* 1. Arm mirror_dirty_gen with a GPU write to mirrored GART. */
	assert(queue_submit(q, 1, &si_gpu_wr, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats s0 = {0};
	offline_get_mirror_stats(path, &s0);

	/* 2. Submit referencing ONLY vram_buf (plus its isolated RO descriptor pool block) must
	 * skip MIRROR_DRAIN and leave the drain armed for the next submit touching app mirror A. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_vram, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats s_vram = {0};
	offline_get_mirror_stats(path, &s_vram);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    s_vram.drain_execs != s0.drain_execs || s_vram.copied_bytes > s0.copied_bytes + 4096u ||
	    captured_mirror_covers(va_a) || captured_mirror_covers(va_b)) {
		fprintf(stderr,
		        "VRAM-only submit while drain armed unexpectedly drained: flags=%#x "
		        "drain_execs=%llu->%llu copied=%llu->%llu covA=%d covB=%d\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)s0.drain_execs,
		        (unsigned long long)s_vram.drain_execs, (unsigned long long)s0.copied_bytes,
		        (unsigned long long)s_vram.copied_bytes, captured_mirror_covers(va_a),
		        captured_mirror_covers(va_b));
		failed = 1;
	}

	/* 3. Submit referencing ONLY buf_a (plus its 128 KiB RO descriptor pool block) emits
	 * MIRROR_DRAIN + MIRROR_RANGE(A, dp), copying ONLY A + dp block (NOT buf_b or full VM). */
	const uint64_t dp_blk_sz = 128ull << 10;
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_a, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats s_a = {0};
	offline_get_mirror_stats(path, &s_a);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    s_a.drain_execs != s_vram.drain_execs + 1u ||
	    s_a.drain_ranged_scans != s_vram.drain_ranged_scans + 1u ||
	    s_a.drain_whole_scans != s_vram.drain_whole_scans ||
	    s_a.copied_bytes != s_vram.copied_bytes + buf_sz + dp_blk_sz ||
	    !captured_mirror_covers(va_a) || captured_mirror_covers(va_b)) {
		fprintf(stderr,
		        "Ranged drain on buf_a mismatch: flags=%#x drain=%llu->%llu "
		        "ranged=%llu->%llu whole=%llu->%llu copied=+%llu (want %llu) covA=%d "
		        "covB=%d\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)s_vram.drain_execs,
		        (unsigned long long)s_a.drain_execs,
		        (unsigned long long)s_vram.drain_ranged_scans,
		        (unsigned long long)s_a.drain_ranged_scans,
		        (unsigned long long)s_vram.drain_whole_scans,
		        (unsigned long long)s_a.drain_whole_scans,
		        (unsigned long long)(s_a.copied_bytes - s_vram.copied_bytes),
		        (unsigned long long)(buf_sz + dp_blk_sz), captured_mirror_covers(va_a),
		        captured_mirror_covers(va_b));
		failed = 1;
	}

	/* 4. Second submit touching buf_a with unchanged host bytes: non-drain, 0 bytes copied. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_a, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats s_a2 = {0};
	offline_get_mirror_stats(path, &s_a2);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    s_a2.copied_bytes != s_a.copied_bytes) {
		fprintf(stderr, "Clean repeat submit on buf_a unexpectedly copied: +%llu\n",
		        (unsigned long long)(s_a2.copied_bytes - s_a.copied_bytes));
		failed = 1;
	}

	/* 5. Subsequent non-drain submit touching buf_b with UNCHANGED (ABA) host bytes MUST
	 * still copy buf_b because the ranged drain lazily invalidated buf_b's hash_valid. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_b, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats s_b = {0};
	offline_get_mirror_stats(path, &s_b);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    s_b.drain_execs != s_a2.drain_execs || s_b.copied_bytes != s_a2.copied_bytes + buf_sz ||
	    !captured_mirror_covers(va_b) || captured_mirror_covers(va_a)) {
		fprintf(stderr,
		        "ABA diff scan on buf_b after ranged drain on buf_a failed: flags=%#x "
		        "copied=+%llu (want %llu) covA=%d covB=%d\n",
		        atomic_load(&last_exec_push0_flags),
		        (unsigned long long)(s_b.copied_bytes - s_a2.copied_bytes),
		        (unsigned long long)buf_sz, captured_mirror_covers(va_a),
		        captured_mirror_covers(va_b));
		failed = 1;
	}

	/* 6. Repeat submit touching buf_b with unchanged bytes copies 0 bytes (hash_valid == 1). */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_b, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats s_b2 = {0};
	offline_get_mirror_stats(path, &s_b2);
	if (s_b2.copied_bytes != s_b.copied_bytes) {
		fprintf(stderr, "Clean repeat submit on buf_b unexpectedly copied: +%llu\n",
		        (unsigned long long)(s_b2.copied_bytes - s_b.copied_bytes));
		failed = 1;
	}

	printf("Mirror ranged drain + lazy hash_valid offline: drainA=%lluB abaB=%lluB: %s\n",
	       (unsigned long long)(s_a.copied_bytes - s_vram.copied_bytes),
	       (unsigned long long)(s_b.copied_bytes - s_a2.copied_bytes),
	       failed ? "FAIL" : "PASS");

	captured_stats_vk = NULL;
	destroy_fence(dev, fence, NULL);
	destroy_cp(dev, cp, NULL);
	destroy_pipe(dev, pipe, NULL);
	destroy_pl(dev, pl, NULL);
	destroy_sm(dev, sm, NULL);
	destroy_dp(dev, dp, NULL);
	destroy_dsl(dev, dsl, NULL);
	destroy_buf(dev, vram_buf, NULL);
	free_mem(dev, vram_mem, NULL);
	destroy_buf(dev, buf_b, NULL);
	destroy_buf(dev, buf_a, NULL);
	free_mem(dev, mem_b, NULL);
	free_mem(dev, mem_a, NULL);
	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);
	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after ranged drain test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	return failed;
}

/* End-to-end offline verification of per-block GPU-dirty tracking under the mock GPU harness
 * (runtime GPU shader execution of vk-meta-copy-buffer, including mirror_gpu_write_flag
 * suppression, is verified on real hardware by Gate 2e in tests/test_macnv_nvk_live.c):
 *  1) vkCmdCopyBuffer writing buf_b does NOT drain a disjoint shader submit reading buf_a,
 *     DOES drain (with MIRROR_RANGE(buf_b) and ABA force-copy) when a shader reads buf_b,
 *     and clears gpu_dirty so a clean repeat read of buf_b does NOT drain.
 *  2) Two buffers at offset 0 and offset 256 KiB inside the SAME 16 MiB mirrored allocation
 *     preserve sub-BO 128 KiB block granularity (writing block 2 does not drain reads of
 *     block 0, and drains only block 2 when read).
 *  3) A single submit that both reads and writes already-dirty buf_b drains the prior write
 *     and preserves the new write via begin/end_mirror_gpu_dirty for the next read.
 *  4) Destroying a dirty buffer and reusing its retained idle singleton mirrored chunk
 *     preserves gpu_dirty so a subsequent read still triggers MIRROR_DRAIN. */
static int test_mirror_per_block_gpu_dirty_disjoint_and_overlap(PFN_vkGetInstanceProcAddr gipa)
{
	int failed = 0;
	mvk_init();
	g_mvk.gpu_auto = 1;
	struct macnvd_cuda_device *cuda = NULL;
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &cuda) == 0);
	struct macnvd_vk_ops vk_ops = g_mvk_ops;
	vk_ops.get_info = gpu_info_with_stats;
	vk_ops.submit = mvk_submit_retire_after;
	vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	vk_ops.chan_fence = NULL;
	struct macnvd_vk_device *vk = NULL;
	assert(macnvd_vk_create(&vk_ops, cuda, &vk) == 0);
	captured_stats_vk = vk;

	int stop[2];
	assert(pipe(stop) == 0);
	const char *path = getenv("MACNV_SOCKET");
	struct macnvd_server_config cfg = {.socket_path = path,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = stop[0],
	                                   .vk = vk};
	struct macnvd_server *srv = NULL;
	assert(macnvd_server_create(cuda, &cfg, &srv) == 0);
	pthread_t thread;
	assert(pthread_create(&thread, NULL, serve, srv) == 0);

	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	VkInstance instance = VK_NULL_HANDLE;
	assert(create_inst(&ci, NULL, &instance) == VK_SUCCESS);

	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(instance, "vkEnumeratePhysicalDevices");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(instance, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(instance, "vkGetDeviceProcAddr");
	PFN_vkDestroyInstance destroy_inst =
		(PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance");

	uint32_t pcount = 1;
	VkPhysicalDevice pdev = VK_NULL_HANDLE;
	assert(enum_pdevs(instance, &pcount, &pdev) == VK_SUCCESS && pcount == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = 0,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	VkPhysicalDeviceVulkan12Features vk12_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.bufferDeviceAddress = VK_TRUE,
	};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &vk12_feat,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qci,
	};
	VkDevice dev = VK_NULL_HANDLE;
	assert(create_dev(pdev, &dci, NULL, &dev) == VK_SUCCESS);

	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(dev, "vkFreeMemory");
	PFN_vkMapMemory map_mem = (PFN_vkMapMemory)gdpa(dev, "vkMapMemory");
	PFN_vkUnmapMemory unmap_mem = (PFN_vkUnmapMemory)gdpa(dev, "vkUnmapMemory");
	PFN_vkCreateBuffer create_buf = (PFN_vkCreateBuffer)gdpa(dev, "vkCreateBuffer");
	PFN_vkDestroyBuffer destroy_buf = (PFN_vkDestroyBuffer)gdpa(dev, "vkDestroyBuffer");
	PFN_vkBindBufferMemory bind_buf = (PFN_vkBindBufferMemory)gdpa(dev, "vkBindBufferMemory");
	PFN_vkGetBufferDeviceAddress get_bda =
		(PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddress");
	PFN_vkCreateDescriptorSetLayout create_dsl =
		(PFN_vkCreateDescriptorSetLayout)gdpa(dev, "vkCreateDescriptorSetLayout");
	PFN_vkDestroyDescriptorSetLayout destroy_dsl =
		(PFN_vkDestroyDescriptorSetLayout)gdpa(dev, "vkDestroyDescriptorSetLayout");
	PFN_vkCreateDescriptorPool create_dp =
		(PFN_vkCreateDescriptorPool)gdpa(dev, "vkCreateDescriptorPool");
	PFN_vkDestroyDescriptorPool destroy_dp =
		(PFN_vkDestroyDescriptorPool)gdpa(dev, "vkDestroyDescriptorPool");
	PFN_vkAllocateDescriptorSets alloc_ds =
		(PFN_vkAllocateDescriptorSets)gdpa(dev, "vkAllocateDescriptorSets");
	PFN_vkUpdateDescriptorSets update_ds =
		(PFN_vkUpdateDescriptorSets)gdpa(dev, "vkUpdateDescriptorSets");
	PFN_vkCreateShaderModule create_sm =
		(PFN_vkCreateShaderModule)gdpa(dev, "vkCreateShaderModule");
	PFN_vkDestroyShaderModule destroy_sm =
		(PFN_vkDestroyShaderModule)gdpa(dev, "vkDestroyShaderModule");
	PFN_vkCreatePipelineLayout create_pl =
		(PFN_vkCreatePipelineLayout)gdpa(dev, "vkCreatePipelineLayout");
	PFN_vkDestroyPipelineLayout destroy_pl =
		(PFN_vkDestroyPipelineLayout)gdpa(dev, "vkDestroyPipelineLayout");
	PFN_vkCreateComputePipelines create_cp_pipe =
		(PFN_vkCreateComputePipelines)gdpa(dev, "vkCreateComputePipelines");
	PFN_vkDestroyPipeline destroy_pipe = (PFN_vkDestroyPipeline)gdpa(dev, "vkDestroyPipeline");
	PFN_vkCreateCommandPool create_cp =
		(PFN_vkCreateCommandPool)gdpa(dev, "vkCreateCommandPool");
	PFN_vkDestroyCommandPool destroy_cp =
		(PFN_vkDestroyCommandPool)gdpa(dev, "vkDestroyCommandPool");
	PFN_vkAllocateCommandBuffers alloc_cb =
		(PFN_vkAllocateCommandBuffers)gdpa(dev, "vkAllocateCommandBuffers");
	PFN_vkBeginCommandBuffer begin_cb =
		(PFN_vkBeginCommandBuffer)gdpa(dev, "vkBeginCommandBuffer");
	PFN_vkEndCommandBuffer end_cb = (PFN_vkEndCommandBuffer)gdpa(dev, "vkEndCommandBuffer");
	PFN_vkCmdCopyBuffer cmd_copy_buf = (PFN_vkCmdCopyBuffer)gdpa(dev, "vkCmdCopyBuffer");
	PFN_vkCmdBindPipeline cmd_bind_pipe = (PFN_vkCmdBindPipeline)gdpa(dev, "vkCmdBindPipeline");
	PFN_vkCmdBindDescriptorSets cmd_bind_ds =
		(PFN_vkCmdBindDescriptorSets)gdpa(dev, "vkCmdBindDescriptorSets");
	PFN_vkCmdDispatch cmd_dispatch = (PFN_vkCmdDispatch)gdpa(dev, "vkCmdDispatch");
	PFN_vkGetDeviceQueue get_queue = (PFN_vkGetDeviceQueue)gdpa(dev, "vkGetDeviceQueue");
	PFN_vkCreateFence create_fence = (PFN_vkCreateFence)gdpa(dev, "vkCreateFence");
	PFN_vkDestroyFence destroy_fence = (PFN_vkDestroyFence)gdpa(dev, "vkDestroyFence");
	PFN_vkResetFences reset_fences = (PFN_vkResetFences)gdpa(dev, "vkResetFences");
	PFN_vkQueueSubmit queue_submit = (PFN_vkQueueSubmit)gdpa(dev, "vkQueueSubmit");
	PFN_vkWaitForFences wait_fences = (PFN_vkWaitForFences)gdpa(dev, "vkWaitForFences");
	PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)gdpa(dev, "vkDestroyDevice");

	/* Three 16 MiB mirrored Upload GART chunks:
	 *  - mem_a: buf_a (256 KiB at offset 0)
	 *  - mem_b: buf_b (256 KiB at offset 0)
	 *  - mem_c: buf_c0 (128 KiB at offset 0) and buf_c1 (128 KiB at offset 256 KiB, block 2) */
	const uint64_t chunk_sz = 16ull << 20;
	const uint64_t buf_sz = 256ull << 10;
	const uint64_t sub_sz = 128ull << 10;
	const uint64_t sub_off = 256ull << 10;
	const VkMemoryAllocateFlagsInfo bda_fl = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	const VkMemoryAllocateInfo mir_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_fl,
		.allocationSize = chunk_sz,
		.memoryTypeIndex = 1,
	};
	VkDeviceMemory mem_a = VK_NULL_HANDLE, mem_b = VK_NULL_HANDLE, mem_c = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &mir_ai, NULL, &mem_a) == VK_SUCCESS);
	assert(alloc_mem(dev, &mir_ai, NULL, &mem_b) == VK_SUCCESS);
	assert(alloc_mem(dev, &mir_ai, NULL, &mem_c) == VK_SUCCESS);

	const VkBufferCreateInfo mir_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = buf_sz,
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	const VkBufferCreateInfo sub_bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = sub_sz,
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkBuffer buf_a = VK_NULL_HANDLE, buf_b = VK_NULL_HANDLE;
	VkBuffer buf_c0 = VK_NULL_HANDLE, buf_c1 = VK_NULL_HANDLE;
	assert(create_buf(dev, &mir_bci, NULL, &buf_a) == VK_SUCCESS);
	assert(create_buf(dev, &mir_bci, NULL, &buf_b) == VK_SUCCESS);
	assert(create_buf(dev, &sub_bci, NULL, &buf_c0) == VK_SUCCESS);
	assert(create_buf(dev, &sub_bci, NULL, &buf_c1) == VK_SUCCESS);
	assert(bind_buf(dev, buf_a, mem_a, 0) == VK_SUCCESS);
	assert(bind_buf(dev, buf_b, mem_b, 0) == VK_SUCCESS);
	assert(bind_buf(dev, buf_c0, mem_c, 0) == VK_SUCCESS);
	assert(bind_buf(dev, buf_c1, mem_c, sub_off) == VK_SUCCESS);

	const VkDeviceAddress va_a = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = buf_a});
	const VkDeviceAddress va_b = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = buf_b});
	const VkDeviceAddress va_c0 = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = buf_c0});
	const VkDeviceAddress va_c1 = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = buf_c1});
	assert(va_a >= MACNV_VK_MIRROR_VA_START && va_a < MACNV_VK_MIRROR_VA_END);
	assert(va_b >= MACNV_VK_MIRROR_VA_START && va_b < MACNV_VK_MIRROR_VA_END);
	assert(va_c0 >= MACNV_VK_MIRROR_VA_START && va_c0 < MACNV_VK_MIRROR_VA_END);
	assert(va_c1 == va_c0 + sub_off);

	/* VRAM transfer source buffer for vkCmdCopyBuffer. */
	const VkMemoryAllocateInfo vram_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_fl,
		.allocationSize = buf_sz,
		.memoryTypeIndex = 0,
	};
	VkDeviceMemory src_mem = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &vram_ai, NULL, &src_mem) == VK_SUCCESS);
	VkBuffer src_buf = VK_NULL_HANDLE;
	assert(create_buf(dev,
	                  &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                                        .size = buf_sz,
	                                        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
	                                                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
	                  NULL, &src_buf) == VK_SUCCESS);
	assert(bind_buf(dev, src_buf, src_mem, 0) == VK_SUCCESS);

	const VkDescriptorSetLayoutBinding ubo_bind = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
	assert(create_dsl(dev,
	                  &(VkDescriptorSetLayoutCreateInfo){
				  .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
				  .bindingCount = 1,
				  .pBindings = &ubo_bind},
	                  NULL, &dsl) == VK_SUCCESS);

	const VkDescriptorPoolSize dp_sz = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 4,
	};
	VkDescriptorPool dp = VK_NULL_HANDLE;
	assert(create_dp(dev,
	                 &(VkDescriptorPoolCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
				 .maxSets = 4,
				 .poolSizeCount = 1,
				 .pPoolSizes = &dp_sz},
	                 NULL, &dp) == VK_SUCCESS);

	const VkDescriptorSetLayout dsls[4] = {dsl, dsl, dsl, dsl};
	VkDescriptorSet sets[4] = {0};
	assert(alloc_ds(dev,
	                &(VkDescriptorSetAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = dp,
				.descriptorSetCount = 4,
				.pSetLayouts = dsls},
	                sets) == VK_SUCCESS);
	const VkDescriptorBufferInfo bi[4] = {
		{.buffer = buf_a, .offset = 0, .range = buf_sz},
		{.buffer = buf_b, .offset = 0, .range = buf_sz},
		{.buffer = buf_c0, .offset = 0, .range = sub_sz},
		{.buffer = buf_c1, .offset = 0, .range = sub_sz},
	};
	VkWriteDescriptorSet ws[4] = {0};
	for (uint32_t i = 0; i < 4u; i++) {
		ws[i] = (VkWriteDescriptorSet){
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = sets[i],
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &bi[i],
		};
	}
	update_ds(dev, 4, ws, 0, NULL);

	VkShaderModule sm = VK_NULL_HANDLE;
	assert(create_sm(dev,
	                 &(VkShaderModuleCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
				 .codeSize = sizeof(nop_comp_spv),
				 .pCode = nop_comp_spv},
	                 NULL, &sm) == VK_SUCCESS);
	VkPipelineLayout pl = VK_NULL_HANDLE;
	assert(create_pl(dev,
	                 &(VkPipelineLayoutCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
				 .setLayoutCount = 1,
				 .pSetLayouts = &dsl},
	                 NULL, &pl) == VK_SUCCESS);
	VkPipeline pipe = VK_NULL_HANDLE;
	assert(create_cp_pipe(
		       dev, VK_NULL_HANDLE, 1,
		       &(VkComputePipelineCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
			       .stage =
				       {.sType =
	                                        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                                .module = sm,
	                                .pName = "main"},
			       .layout = pl},
		       NULL, &pipe) == VK_SUCCESS);

	VkCommandPool cp = VK_NULL_HANDLE;
	assert(create_cp(dev,
	                 &(VkCommandPoolCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
				 .queueFamilyIndex = 0},
	                 NULL, &cp) == VK_SUCCESS);
	VkCommandBuffer cbs[10] = {0};
	assert(alloc_cb(dev,
	                &(VkCommandBufferAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
				.commandPool = cp,
				.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
				.commandBufferCount = 10},
	                cbs) == VK_SUCCESS);
	const VkCommandBufferBeginInfo cbbi = {.sType =
	                                               VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

	/* cbs[0]: vkCmdCopyBuffer(src_buf -> buf_b) via tracked meta shader vk-meta-copy-buffer */
	const VkBufferCopy copy_b = {.srcOffset = 0, .dstOffset = 0, .size = buf_sz};
	assert(begin_cb(cbs[0], &cbbi) == VK_SUCCESS);
	cmd_copy_buf(cbs[0], src_buf, buf_b, 1, &copy_b);
	assert(end_cb(cbs[0]) == VK_SUCCESS);

	/* cbs[1..4]: shaders reading buf_a, buf_b, buf_c0, buf_c1 respectively */
	for (uint32_t i = 0; i < 4u; i++) {
		assert(begin_cb(cbs[1u + i], &cbbi) == VK_SUCCESS);
		cmd_bind_pipe(cbs[1u + i], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		cmd_bind_ds(cbs[1u + i], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sets[i], 0,
		            NULL);
		cmd_dispatch(cbs[1u + i], 1, 1, 1);
		assert(end_cb(cbs[1u + i]) == VK_SUCCESS);
	}

	/* cbs[5]: vkCmdCopyBuffer(src_buf -> buf_c1) writing ONLY block 2 of mem_c */
	const VkBufferCopy copy_c1 = {.srcOffset = 0, .dstOffset = 0, .size = sub_sz};
	assert(begin_cb(cbs[5], &cbbi) == VK_SUCCESS);
	cmd_copy_buf(cbs[5], src_buf, buf_c1, 1, &copy_c1);
	assert(end_cb(cbs[5]) == VK_SUCCESS);

	/* cbs[6]: same-submit read + write of buf_b */
	assert(begin_cb(cbs[6], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[6], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	cmd_bind_ds(cbs[6], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sets[1], 0, NULL);
	cmd_dispatch(cbs[6], 1, 1, 1);
	cmd_copy_buf(cbs[6], src_buf, buf_b, 1, &copy_b);
	assert(end_cb(cbs[6]) == VK_SUCCESS);

	VkQueue q = VK_NULL_HANDLE;
	get_queue(dev, 0, 0, &q);
	VkFence fence = VK_NULL_HANDLE;
	assert(create_fence(dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
	                    NULL, &fence) == VK_SUCCESS);

	const VkSubmitInfo si_copy_b = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                .commandBufferCount = 1,
	                                .pCommandBuffers = &cbs[0]};
	const VkSubmitInfo si_a = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                           .commandBufferCount = 1,
	                           .pCommandBuffers = &cbs[1]};
	const VkSubmitInfo si_b = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                           .commandBufferCount = 1,
	                           .pCommandBuffers = &cbs[2]};
	const VkSubmitInfo si_c0 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                            .commandBufferCount = 1,
	                            .pCommandBuffers = &cbs[3]};
	const VkSubmitInfo si_c1 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                            .commandBufferCount = 1,
	                            .pCommandBuffers = &cbs[4]};
	const VkSubmitInfo si_copy_c1 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                 .commandBufferCount = 1,
	                                 .pCommandBuffers = &cbs[5]};
	const VkSubmitInfo si_rw_b = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                              .commandBufferCount = 1,
	                              .pCommandBuffers = &cbs[6]};

	/* Warm up initial hashes on all four buffers. */
	void *map_b = NULL;
	assert(map_mem(dev, mem_b, 0, buf_sz, 0, &map_b) == VK_SUCCESS);
	memset(map_b, 0x5a, buf_sz);
	unmap_mem(dev, mem_b);
	const VkSubmitInfo *warmups[4] = {&si_a, &si_b, &si_c0, &si_c1};
	for (uint32_t i = 0; i < 4u; i++) {
		assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
		assert(queue_submit(q, 1, warmups[i], fence) == VK_SUCCESS);
		assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	}

	/* (a) Cross-BO disjoint vs overlapping per-block GPU-dirty tracking.
	 * Note: the mock GPU harness does not execute compiled shader instructions; live GPU
	 * execution of vk-meta-copy-buffer (including mirror_gpu_write_flag suppression) is
	 * verified by Gate 2e in tests/test_macnv_nvk_live.c. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_copy_b, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);

	struct macnvd_vk_mirror_stats s0 = {0};
	offline_get_mirror_stats(path, &s0);

	/* Reading ONLY buf_a (disjoint from buf_b) MUST skip MIRROR_DRAIN cleanly. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_a, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats s1 = {0};
	offline_get_mirror_stats(path, &s1);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    s1.drain_execs != s0.drain_execs || s1.copied_bytes != s0.copied_bytes) {
		fprintf(stderr,
		        "Disjoint read of buf_a after copy to buf_b drained: flags=%#x "
		        "drain=%llu->%llu copied=%llu->%llu\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)s0.drain_execs,
		        (unsigned long long)s1.drain_execs, (unsigned long long)s0.copied_bytes,
		        (unsigned long long)s1.copied_bytes);
		failed = 1;
	}

	/* CPU writes ABA bytes (identical 0x5a pattern matching prior daemon hash) to buf_b,
	 * then shader reads buf_b -> MUST emit MIRROR_DRAIN + MIRROR_RANGE(buf_b, dp) and copy
	 * buf_b + its 128 KiB RO descriptor pool block. */
	const uint64_t dp_blk_sz = 128ull << 10;
	assert(map_mem(dev, mem_b, 0, buf_sz, 0, &map_b) == VK_SUCCESS);
	memset(map_b, 0x5a, buf_sz);
	unmap_mem(dev, mem_b);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_b, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats s2 = {0};
	offline_get_mirror_stats(path, &s2);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    s2.drain_execs != s1.drain_execs + 1u ||
	    s2.drain_ranged_scans != s1.drain_ranged_scans + 1u ||
	    s2.drain_whole_scans != s1.drain_whole_scans ||
	    s2.copied_bytes != s1.copied_bytes + buf_sz + dp_blk_sz ||
	    !captured_mirror_covers(va_b) || captured_mirror_covers(va_a)) {
		fprintf(stderr,
		        "Overlapping read of buf_b after copy failed: flags=%#x drain=%llu->%llu "
		        "ranged=%llu->%llu whole=%llu->%llu copied=+%llu (want %llu) covB=%d "
		        "covA=%d\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)s1.drain_execs,
		        (unsigned long long)s2.drain_execs,
		        (unsigned long long)s1.drain_ranged_scans,
		        (unsigned long long)s2.drain_ranged_scans,
		        (unsigned long long)s1.drain_whole_scans,
		        (unsigned long long)s2.drain_whole_scans,
		        (unsigned long long)(s2.copied_bytes - s1.copied_bytes),
		        (unsigned long long)(buf_sz + dp_blk_sz), captured_mirror_covers(va_b),
		        captured_mirror_covers(va_a));
		failed = 1;
	}

	/* Second clean read of buf_b after drain: gpu_dirty cleared -> 0 drains, 0 bytes. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_b, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats s3 = {0};
	offline_get_mirror_stats(path, &s3);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    s3.drain_execs != s2.drain_execs || s3.copied_bytes != s2.copied_bytes) {
		fprintf(stderr,
		        "Repeat read of buf_b after drain failed: flags=%#x drain=%llu->%llu "
		        "copied=+%llu\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)s2.drain_execs,
		        (unsigned long long)s3.drain_execs,
		        (unsigned long long)(s3.copied_bytes - s2.copied_bytes));
		failed = 1;
	}

	/* (b) Sub-BO block granularity within the SAME 16 MiB mirrored allocation (mem_c):
	 *     copy into buf_c1 (offset 256 KiB, block 2) must NOT drain buf_c0 (offset 0, block 0),
	 *     and MUST drain + copy ONLY buf_c1 when buf_c1 is read. */
	/* First refresh buf_c0 & buf_c1 hashes after the drain on buf_b invalidated all BO hashes. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_c0, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_c1, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_copy_c1, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats sc0 = {0};
	offline_get_mirror_stats(path, &sc0);

	/* Reading buf_c0 (block 0 of mem_c) while block 2 is gpu_dirty -> ZERO drain! */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_c0, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats sc1 = {0};
	offline_get_mirror_stats(path, &sc1);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    sc1.drain_execs != sc0.drain_execs || sc1.copied_bytes != sc0.copied_bytes) {
		fprintf(stderr,
		        "Sub-BO disjoint read of buf_c0 after copy to buf_c1 drained: flags=%#x "
		        "drain=%llu->%llu copied=+%llu\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)sc0.drain_execs,
		        (unsigned long long)sc1.drain_execs,
		        (unsigned long long)(sc1.copied_bytes - sc0.copied_bytes));
		failed = 1;
	}

	/* Reading buf_c1 (block 2 of mem_c) -> MUST drain + copy ONLY buf_c1 (128 KiB). */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_c1, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats sc2 = {0};
	offline_get_mirror_stats(path, &sc2);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    sc2.drain_execs != sc1.drain_execs + 1u ||
	    sc2.drain_ranged_scans != sc1.drain_ranged_scans + 1u ||
	    sc2.drain_whole_scans != sc1.drain_whole_scans ||
	    sc2.copied_bytes != sc1.copied_bytes + sub_sz + dp_blk_sz ||
	    !captured_mirror_covers(va_c1) || captured_mirror_covers(va_c0)) {
		fprintf(stderr,
		        "Sub-BO overlapping read of buf_c1 failed: flags=%#x drain=%llu->%llu "
		        "ranged=%llu->%llu whole=%llu->%llu copied=+%llu (want %llu) covC1=%d "
		        "covC0=%d\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)sc1.drain_execs,
		        (unsigned long long)sc2.drain_execs,
		        (unsigned long long)sc1.drain_ranged_scans,
		        (unsigned long long)sc2.drain_ranged_scans,
		        (unsigned long long)sc1.drain_whole_scans,
		        (unsigned long long)sc2.drain_whole_scans,
		        (unsigned long long)(sc2.copied_bytes - sc1.copied_bytes),
		        (unsigned long long)(sub_sz + dp_blk_sz), captured_mirror_covers(va_c1),
		        captured_mirror_covers(va_c0));
		failed = 1;
	}

	/* Clean repeat read of buf_c1 -> 0 drains, 0 bytes. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_c1, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats sc3 = {0};
	offline_get_mirror_stats(path, &sc3);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    sc3.drain_execs != sc2.drain_execs || sc3.copied_bytes != sc2.copied_bytes) {
		fprintf(stderr,
		        "Sub-BO repeat read of buf_c1 failed: flags=%#x drain=%llu->%llu "
		        "copied=+%llu\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)sc2.drain_execs,
		        (unsigned long long)sc3.drain_execs,
		        (unsigned long long)(sc3.copied_bytes - sc2.copied_bytes));
		failed = 1;
	}

	/* (c) Same-submit read+write: reading already-dirty buf_b AND writing buf_b in one
	 *     submit must drain buf_b AND keep buf_b dirty for the next read. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_copy_b, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats srw0 = {0};
	offline_get_mirror_stats(path, &srw0);

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_rw_b, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats srw1 = {0};
	offline_get_mirror_stats(path, &srw1);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    srw1.drain_execs != srw0.drain_execs + 1u ||
	    srw1.drain_ranged_scans != srw0.drain_ranged_scans + 1u ||
	    srw1.drain_whole_scans != srw0.drain_whole_scans ||
	    srw1.copied_bytes != srw0.copied_bytes + buf_sz + dp_blk_sz ||
	    !captured_mirror_covers(va_b) || captured_mirror_covers(va_a)) {
		fprintf(stderr,
		        "Same-submit read+write on buf_b failed to drain: flags=%#x "
		        "drain=%llu->%llu ranged=%llu->%llu copied=+%llu (want %llu)\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)srw0.drain_execs,
		        (unsigned long long)srw1.drain_execs,
		        (unsigned long long)srw0.drain_ranged_scans,
		        (unsigned long long)srw1.drain_ranged_scans,
		        (unsigned long long)(srw1.copied_bytes - srw0.copied_bytes),
		        (unsigned long long)(buf_sz + dp_blk_sz));
		failed = 1;
	}

	/* Follow-up read of buf_b MUST still drain because si_rw_b wrote buf_b. */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_b, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats srw2 = {0};
	offline_get_mirror_stats(path, &srw2);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    srw2.drain_execs != srw1.drain_execs + 1u ||
	    srw2.drain_ranged_scans != srw1.drain_ranged_scans + 1u ||
	    srw2.drain_whole_scans != srw1.drain_whole_scans ||
	    srw2.copied_bytes != srw1.copied_bytes + buf_sz + dp_blk_sz ||
	    !captured_mirror_covers(va_b)) {
		fprintf(stderr,
		        "Post read+write follow-up read of buf_b missed drain: flags=%#x "
		        "drain=%llu->%llu ranged=%llu->%llu copied=+%llu (want %llu)\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)srw1.drain_execs,
		        (unsigned long long)srw2.drain_execs,
		        (unsigned long long)srw1.drain_ranged_scans,
		        (unsigned long long)srw2.drain_ranged_scans,
		        (unsigned long long)(srw2.copied_bytes - srw1.copied_bytes),
		        (unsigned long long)(buf_sz + dp_blk_sz));
		failed = 1;
	}

	/* Repeat read of buf_b is clean (inflight == 0 allowed clear_mirror_gpu_dirty). */
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_b, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats srw3 = {0};
	offline_get_mirror_stats(path, &srw3);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    srw3.drain_execs != srw2.drain_execs || srw3.copied_bytes != srw2.copied_bytes) {
		fprintf(stderr,
		        "Post read+write clean repeat read of buf_b failed: flags=%#x "
		        "drain=%llu->%llu copied=+%llu\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)srw2.drain_execs,
		        (unsigned long long)srw3.drain_execs,
		        (unsigned long long)(srw3.copied_bytes - srw2.copied_bytes));
		failed = 1;
	}

	/* (d) Retained idle singleton chunk reuse: free mem_c/mem_b/mem_a so one 16 MiB chunk
	 *     remains retained idle, suballocate buf_r, dirty it, free it (retaining the idle
	 *     singleton chunk), allocate buf_r2 reusing that chunk, and verify MIRROR_DRAIN. */
	destroy_buf(dev, buf_c1, NULL);
	destroy_buf(dev, buf_c0, NULL);
	destroy_buf(dev, buf_b, NULL);
	destroy_buf(dev, buf_a, NULL);
	free_mem(dev, mem_c, NULL);
	free_mem(dev, mem_b, NULL);
	free_mem(dev, mem_a, NULL);
	buf_c1 = buf_c0 = buf_b = buf_a = VK_NULL_HANDLE;
	mem_c = mem_b = mem_a = VK_NULL_HANDLE;

	const VkMemoryAllocateInfo sub_mir_ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_fl,
		.allocationSize = buf_sz,
		.memoryTypeIndex = 1,
	};
	VkDeviceMemory mem_r = VK_NULL_HANDLE;
	VkBuffer buf_r = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &sub_mir_ai, NULL, &mem_r) == VK_SUCCESS);
	assert(create_buf(dev, &mir_bci, NULL, &buf_r) == VK_SUCCESS);
	assert(bind_buf(dev, buf_r, mem_r, 0) == VK_SUCCESS);
	const VkDeviceAddress va_r = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = buf_r});
	assert(va_r >= MACNV_VK_MIRROR_VA_START && va_r < MACNV_VK_MIRROR_VA_END);

	const VkDescriptorPoolSize dp_r_sz = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 2,
	};
	VkDescriptorPool dp_r = VK_NULL_HANDLE;
	assert(create_dp(dev,
	                 &(VkDescriptorPoolCreateInfo){
				 .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
				 .maxSets = 2,
				 .poolSizeCount = 1,
				 .pPoolSizes = &dp_r_sz},
	                 NULL, &dp_r) == VK_SUCCESS);
	const VkDescriptorSetLayout dsls_r[2] = {dsl, dsl};
	VkDescriptorSet sets_r[2] = {0};
	assert(alloc_ds(dev,
	                &(VkDescriptorSetAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = dp_r,
				.descriptorSetCount = 2,
				.pSetLayouts = dsls_r},
	                sets_r) == VK_SUCCESS);
	const VkDescriptorBufferInfo bi_r = {.buffer = buf_r, .offset = 0, .range = buf_sz};
	const VkWriteDescriptorSet w_r = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = sets_r[0],
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &bi_r,
	};
	update_ds(dev, 1, &w_r, 0, NULL);

	/* Warm up buf_r hash, then dirty buf_r via vkCmdCopyBuffer. */
	assert(begin_cb(cbs[7], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[7], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	cmd_bind_ds(cbs[7], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sets_r[0], 0, NULL);
	cmd_dispatch(cbs[7], 1, 1, 1);
	assert(end_cb(cbs[7]) == VK_SUCCESS);
	assert(begin_cb(cbs[8], &cbbi) == VK_SUCCESS);
	cmd_copy_buf(cbs[8], src_buf, buf_r, 1, &copy_b);
	assert(end_cb(cbs[8]) == VK_SUCCESS);
	const VkSubmitInfo si_r_warm = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                .commandBufferCount = 1,
	                                .pCommandBuffers = &cbs[7]};
	const VkSubmitInfo si_r_copy = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                                .commandBufferCount = 1,
	                                .pCommandBuffers = &cbs[8]};
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_r_warm, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	assert(queue_submit(q, 1, &si_r_copy, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);

	/* Free buf_r + mem_r (singleton chunk retained idle), then allocate buf_r2 reusing it. */
	destroy_buf(dev, buf_r, NULL);
	free_mem(dev, mem_r, NULL);
	VkDeviceMemory mem_r2 = VK_NULL_HANDLE;
	VkBuffer buf_r2 = VK_NULL_HANDLE;
	assert(alloc_mem(dev, &sub_mir_ai, NULL, &mem_r2) == VK_SUCCESS);
	assert(create_buf(dev, &mir_bci, NULL, &buf_r2) == VK_SUCCESS);
	assert(bind_buf(dev, buf_r2, mem_r2, 0) == VK_SUCCESS);
	const VkDeviceAddress va_r2 = get_bda(
		dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = buf_r2});
	assert(va_r2 == va_r);

	const VkDescriptorBufferInfo bi_r2 = {.buffer = buf_r2, .offset = 0, .range = buf_sz};
	const VkWriteDescriptorSet w_r2 = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = sets_r[1],
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &bi_r2,
	};
	update_ds(dev, 1, &w_r2, 0, NULL);
	assert(begin_cb(cbs[9], &cbbi) == VK_SUCCESS);
	cmd_bind_pipe(cbs[9], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	cmd_bind_ds(cbs[9], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sets_r[1], 0, NULL);
	cmd_dispatch(cbs[9], 1, 1, 1);
	assert(end_cb(cbs[9]) == VK_SUCCESS);
	const VkSubmitInfo si_r2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                            .commandBufferCount = 1,
	                            .pCommandBuffers = &cbs[9]};

	struct macnvd_vk_mirror_stats sret0 = {0};
	offline_get_mirror_stats(path, &sret0);
	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_r2, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats sret1 = {0};
	offline_get_mirror_stats(path, &sret1);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    sret1.drain_execs != sret0.drain_execs + 1u ||
	    sret1.drain_ranged_scans != sret0.drain_ranged_scans + 1u ||
	    sret1.drain_whole_scans != sret0.drain_whole_scans ||
	    sret1.copied_bytes != sret0.copied_bytes + buf_sz + dp_blk_sz ||
	    !captured_mirror_covers(va_r2)) {
		fprintf(stderr,
		        "Retained idle singleton chunk reuse missed drain: flags=%#x "
		        "drain=%llu->%llu ranged=%llu->%llu copied=+%llu (want %llu)\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)sret0.drain_execs,
		        (unsigned long long)sret1.drain_execs,
		        (unsigned long long)sret0.drain_ranged_scans,
		        (unsigned long long)sret1.drain_ranged_scans,
		        (unsigned long long)(sret1.copied_bytes - sret0.copied_bytes),
		        (unsigned long long)(buf_sz + dp_blk_sz));
		failed = 1;
	}

	assert(reset_fences(dev, 1, &fence) == VK_SUCCESS);
	atomic_store(&last_exec_push0_flags, 0);
	assert(queue_submit(q, 1, &si_r2, fence) == VK_SUCCESS);
	assert(wait_fences(dev, 1, &fence, VK_TRUE, 5000000000ull) == VK_SUCCESS);
	struct macnvd_vk_mirror_stats sret2 = {0};
	offline_get_mirror_stats(path, &sret2);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    sret2.drain_execs != sret1.drain_execs || sret2.copied_bytes != sret1.copied_bytes) {
		fprintf(stderr,
		        "Retained chunk repeat read failed: flags=%#x drain=%llu->%llu "
		        "copied=+%llu\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)sret1.drain_execs,
		        (unsigned long long)sret2.drain_execs,
		        (unsigned long long)(sret2.copied_bytes - sret1.copied_bytes));
		failed = 1;
	}

	printf("Mirror per-block GPU-dirty disjoint & overlap offline: drainB=%lluB drainC1=%lluB "
	       "rwB=%lluB retained=%lluB: %s\n",
	       (unsigned long long)(s2.copied_bytes - s1.copied_bytes),
	       (unsigned long long)(sc2.copied_bytes - sc1.copied_bytes),
	       (unsigned long long)(srw2.copied_bytes - srw1.copied_bytes),
	       (unsigned long long)(sret1.copied_bytes - sret0.copied_bytes),
	       failed ? "FAIL" : "PASS");

	captured_stats_vk = NULL;
	destroy_fence(dev, fence, NULL);
	destroy_cp(dev, cp, NULL);
	destroy_pipe(dev, pipe, NULL);
	destroy_pl(dev, pl, NULL);
	destroy_sm(dev, sm, NULL);
	destroy_dp(dev, dp_r, NULL);
	destroy_dp(dev, dp, NULL);
	destroy_dsl(dev, dsl, NULL);
	destroy_buf(dev, buf_r2, NULL);
	free_mem(dev, mem_r2, NULL);
	destroy_buf(dev, src_buf, NULL);
	free_mem(dev, src_mem, NULL);
	destroy_dev(dev, NULL);
	destroy_inst(instance, NULL);
	assert(write(stop[1], "x", 1) == 1);
	assert(pthread_join(thread, NULL) == 0);
	close(stop[0]);
	close(stop[1]);
	macnvd_server_destroy(srv);
	macnvd_vk_destroy(vk);
	macnvd_cuda_destroy(cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after per-block gpu_dirty test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	return failed;
}

/*
 * Writer-declared mirror invalidation (MACNV_VK_CAP_MIRROR_WRITE_RANGE / MACNV_VK_PUSH_MIRROR_WRITE_RANGE).
 *
 * The in-process daemon strips pseudo-pushes before its mock hooks run, so these tests put a
 * frame-level tap (a unix-socket proxy built on macnv_wire_recv()/macnv_wire_send()) between the
 * ICD and the daemon. The tap records every VK_EXEC exactly as the ICD sent it (push flags,
 * pseudo-push ranges, NOREPLY) and can hold daemon replies back to freeze a submit between its
 * wire send and the rest of its bookkeeping.
 */
#define WR_PAGE 4096ull
#define WR_BUF_BYTES (4ull << 20)
#define WR_CHUNK_BYTES (16ull << 20)
#define WR_READ_BYTES (256u << 10)
#define WR_WAIT_NS 5000000000ull

struct wr_exec {
	bool noreply;
	uint32_t chan_id;
	uint32_t npushes;
	struct macnv_vk_push *pushes;
};

struct wr_range {
	uint64_t va;
	uint32_t size;
};

struct wr_tap {
	char path[256]; /* where the ICD connects */
	char real[256]; /* the daemon's socket */
	int listen_fd;
	pthread_t thread;
	atomic_bool stop;
	atomic_int pumps;
	atomic_bool hold_replies;
	pthread_mutex_t lock;
	struct wr_exec *execs;
	size_t nexecs;
	size_t cap;
};

struct wr_conn {
	struct wr_tap *tap;
	int cfd, sfd;
	atomic_int refs;
};

struct wr_pump {
	struct wr_conn *conn;
	bool c2s;
};

static void wr_tap_record(struct wr_tap *t, const struct macnv_msg_hdr *h, const uint8_t *payload)
{
	struct macnv_vk_exec_view v;

	if (h->op != MACNV_OP_VK_EXEC || !payload ||
	    macnv_wire_vk_parse_exec(payload, h->payload_len, &v) != 0)
		return;
	struct macnv_vk_push *copy = calloc(v.hdr.npushes ? v.hdr.npushes : 1u, sizeof(*copy));
	assert(copy);
	if (v.hdr.npushes)
		memcpy(copy, v.pushes, v.hdr.npushes * sizeof(*copy));
	pthread_mutex_lock(&t->lock);
	if (t->nexecs == t->cap) {
		t->cap = t->cap ? t->cap * 2u : 256u;
		t->execs = realloc(t->execs, t->cap * sizeof(*t->execs));
		assert(t->execs);
	}
	t->execs[t->nexecs++] = (struct wr_exec){
		.noreply = (h->flags & MACNV_FLAG_NOREPLY) != 0,
		.chan_id = v.hdr.chan_id,
		.npushes = v.hdr.npushes,
		.pushes = copy,
	};
	pthread_mutex_unlock(&t->lock);
}

static void *wr_pump_main(void *arg)
{
	struct wr_pump *p = arg;
	struct wr_conn *c = p->conn;
	struct wr_tap *t = c->tap;
	const int in = p->c2s ? c->cfd : c->sfd;
	const int out = p->c2s ? c->sfd : c->cfd;

	for (;;) {
		struct macnv_msg_hdr h;
		uint8_t *payload = NULL;
		int fds[MACNV_MAX_WIRE_SLABS];
		uint32_t nf = 0;

		if (macnv_wire_recv(in, &h, &payload, fds, &nf, MACNV_MAX_WIRE_SLABS) != 0)
			break;
		if (p->c2s) {
			wr_tap_record(t, &h, payload);
		} else {
			while (atomic_load(&t->hold_replies) && !atomic_load(&t->stop))
				usleep(500);
		}
		int rc = macnv_wire_send(out, &h, payload, nf ? fds : NULL, nf);
		for (uint32_t i = 0; i < nf; i++)
			close(fds[i]);
		free(payload);
		if (rc != 0)
			break;
	}
	shutdown(c->cfd, SHUT_RDWR);
	shutdown(c->sfd, SHUT_RDWR);
	if (atomic_fetch_sub(&c->refs, 1) == 1) {
		close(c->cfd);
		close(c->sfd);
		free(c);
	}
	free(p);
	atomic_fetch_sub(&t->pumps, 1);
	return NULL;
}

static void *wr_accept_main(void *arg)
{
	struct wr_tap *t = arg;

	while (!atomic_load(&t->stop)) {
		struct pollfd pf = {.fd = t->listen_fd, .events = POLLIN};
		if (poll(&pf, 1, 20) <= 0)
			continue;
		int cfd = accept(t->listen_fd, NULL, NULL);
		if (cfd < 0)
			continue;
		const int one = 1;
		(void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
		int sfd = -1;
		if (macnv_wire_connect(t->real, &sfd) != 0) {
			close(cfd);
			continue;
		}
		struct wr_conn *c = calloc(1, sizeof(*c));
		assert(c);
		c->tap = t;
		c->cfd = cfd;
		c->sfd = sfd;
		atomic_store(&c->refs, 2);
		for (int dir = 0; dir < 2; dir++) {
			struct wr_pump *p = calloc(1, sizeof(*p));
			assert(p);
			p->conn = c;
			p->c2s = dir == 0;
			atomic_fetch_add(&t->pumps, 1);
			pthread_t th;
			assert(pthread_create(&th, NULL, wr_pump_main, p) == 0);
			assert(pthread_detach(th) == 0);
		}
	}
	return NULL;
}

static int wr_tap_start(struct wr_tap *t, const char *path)
{
	struct sockaddr_un addr = {.sun_family = AF_UNIX};

	memset(t, 0, sizeof(*t));
	pthread_mutex_init(&t->lock, NULL);
	if (snprintf(t->path, sizeof(t->path), "%s", path) >= (int)sizeof(t->path) ||
	    snprintf(t->real, sizeof(t->real), "%s.real", path) >= (int)sizeof(t->real) ||
	    strlen(path) >= sizeof(addr.sun_path))
		return -1;
	memcpy(addr.sun_path, path, strlen(path) + 1u);
	unlink(path);
	t->listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (t->listen_fd < 0 || bind(t->listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
	    chmod(path, 0600) != 0 || listen(t->listen_fd, 64) != 0)
		return -1;
	return pthread_create(&t->thread, NULL, wr_accept_main, t);
}

/* Returns false (and leaks the tap) if a pump is still running: it would reference freed memory. */
static bool wr_tap_stop(struct wr_tap *t)
{
	atomic_store(&t->hold_replies, false);
	atomic_store(&t->stop, true);
	pthread_join(t->thread, NULL);
	close(t->listen_fd);
	unlink(t->path);
	for (int i = 0; i < 5000 && atomic_load(&t->pumps) != 0; i++)
		usleep(1000);
	if (atomic_load(&t->pumps) != 0)
		return false;
	for (size_t i = 0; i < t->nexecs; i++)
		free(t->execs[i].pushes);
	free(t->execs);
	pthread_mutex_destroy(&t->lock);
	return true;
}

static size_t wr_tap_mark(struct wr_tap *t)
{
	pthread_mutex_lock(&t->lock);
	const size_t n = t->nexecs;
	pthread_mutex_unlock(&t->lock);
	return n;
}

static bool wr_push_is_pseudo(uint32_t flags)
{
	return (flags & (MACNV_VK_PUSH_MIRROR_RANGE | MACNV_VK_PUSH_MIRROR_WRITE_RANGE)) != 0;
}

/*
 * Every exec since `from` that carries hardware pushes must begin with exactly `want` as its
 * MIRROR_WRITE_RANGE pseudo-pushes, and stay within `max_exec_pushes` (0 = unchecked). At least
 * `min_hw_execs` such execs must exist.
 */
static int wr_expect_ranges(struct wr_tap *t, const char *tag, size_t from,
                            const struct wr_range *want, uint32_t nwant, uint32_t min_hw_execs,
                            uint32_t max_exec_pushes)
{
	int failed = 0;
	uint32_t hw_execs = 0;

	pthread_mutex_lock(&t->lock);
	for (size_t i = from; i < t->nexecs; i++) {
		const struct wr_exec *e = &t->execs[i];
		uint32_t nw = 0, nhw = 0;
		bool bad = false;

		for (uint32_t p = 0; p < e->npushes; p++) {
			const struct macnv_vk_push *push = &e->pushes[p];
			if (push->flags == MACNV_VK_PUSH_MIRROR_WRITE_RANGE) {
				if (nhw != 0 || nw >= nwant || push->va != want[nw].va ||
				    push->size_bytes != want[nw].size)
					bad = true;
				nw++;
			} else if (!wr_push_is_pseudo(push->flags)) {
				nhw++;
			}
		}
		if (nhw == 0)
			continue;
		hw_execs++;
		if (bad || nw != nwant || (max_exec_pushes && e->npushes > max_exec_pushes)) {
			fprintf(stderr,
			        "%s: exec %zu (chan %u, %u pushes, %u hardware) carries %u write "
			        "ranges, want %u exact (ordered, before hardware pushes)%s\n",
			        tag, i, e->chan_id, e->npushes, nhw, nw, nwant,
			        bad ? " [mismatch]" : "");
			for (uint32_t p = 0, k = 0; p < e->npushes && k < 8u; p++) {
				if (e->pushes[p].flags == MACNV_VK_PUSH_MIRROR_WRITE_RANGE) {
					fprintf(stderr, "    got  va=%#llx size=%#x\n",
					        (unsigned long long)e->pushes[p].va,
					        e->pushes[p].size_bytes);
					k++;
				}
			}
			failed = 1;
		}
	}
	pthread_mutex_unlock(&t->lock);
	if (hw_execs < min_hw_execs) {
		fprintf(stderr, "%s: only %u hardware execs since mark, want >= %u\n", tag,
		        hw_execs, min_hw_execs);
		failed = 1;
	}
	return failed;
}

static int wr_expect_no_ranges(struct wr_tap *t, const char *tag, size_t from)
{
	int failed = 0;

	pthread_mutex_lock(&t->lock);
	for (size_t i = from; i < t->nexecs; i++) {
		for (uint32_t p = 0; p < t->execs[i].npushes; p++) {
			if (t->execs[i].pushes[p].flags & MACNV_VK_PUSH_MIRROR_WRITE_RANGE) {
				fprintf(stderr,
				        "%s: exec %zu carries a MIRROR_WRITE_RANGE (want none)\n",
				        tag, i);
				failed = 1;
				break;
			}
		}
	}
	pthread_mutex_unlock(&t->lock);
	return failed;
}

struct wr_exec_info {
	bool found, noreply, drain;
	size_t index;
};

/* First exec since `from` with a MIRROR_SYNC push, or with a MIRROR_WRITE_RANGE push. */
static struct wr_exec_info wr_find_exec(struct wr_tap *t, size_t from, bool want_write_range)
{
	struct wr_exec_info info = {0};

	pthread_mutex_lock(&t->lock);
	for (size_t i = from; i < t->nexecs && !info.found; i++) {
		const struct wr_exec *e = &t->execs[i];
		bool has_sync = false, has_drain = false, has_wr = false;
		for (uint32_t p = 0; p < e->npushes; p++) {
			has_sync |= (e->pushes[p].flags & MACNV_VK_PUSH_MIRROR_SYNC) != 0;
			has_drain |= (e->pushes[p].flags & MACNV_VK_PUSH_MIRROR_DRAIN) != 0;
			has_wr |= (e->pushes[p].flags & MACNV_VK_PUSH_MIRROR_WRITE_RANGE) != 0;
		}
		if (want_write_range ? has_wr : has_sync) {
			info = (struct wr_exec_info){.found = true,
			                             .noreply = e->noreply,
			                             .drain = has_drain,
			                             .index = i};
		}
	}
	pthread_mutex_unlock(&t->lock);
	return info;
}

static struct wr_exec_info wr_wait_exec(struct wr_tap *t, size_t from, bool want_write_range)
{
	for (int i = 0; i < 5000; i++) {
		struct wr_exec_info info = wr_find_exec(t, from, want_write_range);
		if (info.found)
			return info;
		usleep(1000);
	}
	return (struct wr_exec_info){0};
}

/* The first reader exec since `from` must exist and drain exactly when `want_drain`. */
static int wr_expect_reader(struct wr_tap *t, const char *tag, size_t from, bool want_drain)
{
	const struct wr_exec_info r = wr_find_exec(t, from, false);

	if (!r.found) {
		fprintf(stderr, "%s: no reader exec (MIRROR_SYNC) since mark\n", tag);
		return 1;
	}
	if (r.drain != want_drain) {
		fprintf(stderr, "%s: reader exec %zu %s MIRROR_DRAIN, want %s\n", tag, r.index,
		        r.drain ? "has" : "lacks", want_drain ? "one" : "none");
		return 1;
	}
	return 0;
}

/*
 * Single-queue workloads stay NOREPLY: replying is only allowed for a MIRROR_DRAIN packet or
 * after 64 consecutive NOREPLY packets on the channel (MACNV_EXEC_NOREPLY_MAX_STREAK).
 */
static int wr_expect_noreply_invariant(struct wr_tap *t, const char *tag)
{
	int failed = 0;
	uint32_t chans[8];
	uint32_t streak[8];
	uint32_t nchans = 0;

	pthread_mutex_lock(&t->lock);
	for (size_t i = 0; i < t->nexecs; i++) {
		const struct wr_exec *e = &t->execs[i];
		uint32_t c = 0;
		while (c < nchans && chans[c] != e->chan_id)
			c++;
		if (c == nchans) {
			assert(nchans < 8u);
			chans[nchans] = e->chan_id;
			streak[nchans++] = 0;
		}
		bool drain = false;
		for (uint32_t p = 0; p < e->npushes; p++)
			drain |= (e->pushes[p].flags & MACNV_VK_PUSH_MIRROR_DRAIN) != 0;
		const bool want_reply = drain || streak[c] >= 64u;
		if (e->noreply == want_reply) {
			fprintf(stderr,
			        "%s: exec %zu (chan %u) is %s, want %s (drain=%d streak=%u)\n", tag,
			        i, e->chan_id, e->noreply ? "NOREPLY" : "a reply request",
			        want_reply ? "a reply request" : "NOREPLY", drain, streak[c]);
			failed = 1;
		}
		streak[c] = e->noreply ? streak[c] + 1u : 0u;
	}
	pthread_mutex_unlock(&t->lock);
	return failed;
}

#define WR_FNS(X)                                                                                  \
	X(AllocateMemory)                                                                          \
	X(FreeMemory)                                                                              \
	X(CreateBuffer)                                                                            \
	X(DestroyBuffer)                                                                           \
	X(BindBufferMemory)                                                                        \
	X(GetBufferDeviceAddress)                                                                  \
	X(CreateDescriptorSetLayout)                                                               \
	X(DestroyDescriptorSetLayout)                                                              \
	X(CreateDescriptorPool)                                                                    \
	X(DestroyDescriptorPool)                                                                   \
	X(AllocateDescriptorSets)                                                                  \
	X(UpdateDescriptorSets)                                                                    \
	X(CreateShaderModule)                                                                      \
	X(DestroyShaderModule)                                                                     \
	X(CreatePipelineLayout)                                                                    \
	X(DestroyPipelineLayout)                                                                   \
	X(CreateComputePipelines)                                                                  \
	X(DestroyPipeline)                                                                         \
	X(CreateCommandPool)                                                                       \
	X(DestroyCommandPool)                                                                      \
	X(AllocateCommandBuffers)                                                                  \
	X(BeginCommandBuffer)                                                                      \
	X(EndCommandBuffer)                                                                        \
	X(CmdUpdateBuffer)                                                                         \
	X(CmdBindPipeline)                                                                         \
	X(CmdBindDescriptorSets)                                                                   \
	X(CmdDispatch)                                                                             \
	X(CmdExecuteCommands)                                                                      \
	X(CmdCopyImageToBuffer)                                                                    \
	X(CreateImage)                                                                             \
	X(DestroyImage)                                                                            \
	X(GetImageMemoryRequirements)                                                              \
	X(BindImageMemory)                                                                         \
	X(GetDeviceQueue2)                                                                         \
	X(CreateFence)                                                                             \
	X(DestroyFence)                                                                            \
	X(ResetFences)                                                                             \
	X(QueueSubmit)                                                                             \
	X(WaitForFences)                                                                           \
	X(DeviceWaitIdle)                                                                          \
	X(DestroyDevice)

struct wrfx_opts {
	bool legacy; /* daemon without chan_fence: no MACNV_VK_CAP_MIRROR_WRITE_RANGE */
	uint32_t max_push;
	bool two_queues;      /* a second queue on family 0 (distinguished by flags) */
	bool pausable;        /* the mock GPU only retires while pause_gpu_retire is clear */
	bool enable_desc_buf; /* enable VK_EXT_descriptor_buffer + push descriptors */
	bool vram_inject;     /* daemon fails >= 16 MiB VRAM allocs with vram_inject_err */
};

struct wrfx {
	struct wrfx_opts o;
	struct wr_tap *tap;
	struct macnvd_cuda_device *cuda;
	struct macnvd_vk_device *vk;
	struct macnvd_vk_ops vk_ops;
	struct macnvd_server *srv;
	pthread_t server_thread;
	int stop[2];
	VkInstance inst;
	VkPhysicalDevice pdev;
	VkDevice dev;
	PFN_vkDestroyInstance destroy_inst;
#define X(n) PFN_vk##n n;
	WR_FNS(X)
#undef X
	VkQueue q[2];
	VkFence fence[2];
	VkCommandPool cp;
	VkDeviceMemory mem, vmem;
	VkBuffer buf, vbuf;
	uint64_t va;
	VkDescriptorSetLayout dsl;
	VkDescriptorPool dp;
	VkDescriptorSet set;
	VkShaderModule sm;
	VkPipelineLayout pl;
	VkPipeline pipe;
};

static atomic_uint wr_max_push_override;

static int wr_gpu_info(void *ctx, int32_t peer_pid, struct macnv_vk_info_resp *info)
{
	int rc = gpu_info(ctx, peer_pid, info);
	const uint32_t max_push = atomic_load(&wr_max_push_override);

	if (rc == 0 && max_push != 0)
		info->max_push = max_push;
	return rc;
}

static bool wr_chan_idle(void *ctx, void *p)
{
	struct mvk_chan *ch = p;

	(void)ctx;
	if (!atomic_load(&pause_gpu_retire) && !ch->faulted)
		mvk_gpu_retire();
	return ch->inflight == 0;
}

static bool wr_chan_fence(void *ctx, void *p, uint64_t *submitted_out, uint64_t *work_done_out,
                          uint64_t *retired_out)
{
	struct mvk_chan *ch = p;

	(void)ctx;
	if (!atomic_load(&pause_gpu_retire) && !ch->faulted)
		mvk_gpu_retire();
	if (submitted_out)
		*submitted_out = ch->submitted_seq;
	if (work_done_out)
		*work_done_out = ch->work_done_seq;
	if (retired_out)
		*retired_out = ch->retired_seq;
	return true;
}

static uint32_t wr_data[16384];

/* Fails daemon-side VRAM BO allocations of >= 16 MiB (the pitch VRAM chunk size) with
 * -vram_inject_err; smaller (dedicated) allocations still succeed. */
static atomic_int vram_inject_err = 0;
static atomic_int vram_inject_hits = 0;

static int mvk_vram_alloc_injected(void *ctx, uint64_t size, uint64_t align, void **bo,
                                   uint64_t *sz)
{
	const int err = atomic_load(&vram_inject_err);

	if (err && size >= (16ull << 20)) {
		atomic_fetch_add(&vram_inject_hits, 1);
		return -err;
	}
	return mvk_vram_alloc(ctx, size, align, bo, sz);
}

static int wrfx_open(PFN_vkGetInstanceProcAddr gipa, const struct wrfx_opts *opts, struct wrfx *fx)
{
	memset(fx, 0, sizeof(*fx));
	fx->o = *opts;
	mvk_init();
	g_mvk.gpu_auto = opts->pausable ? 0 : 1;
	atomic_store(&pause_gpu_retire, false);
	atomic_store(&wr_max_push_override, opts->max_push);
	assert(macnvd_cuda_create(&g_mcu_ops, &(struct macnvd_cuda_config){0}, &fx->cuda) == 0);
	fx->vk_ops = g_mvk_ops;
	fx->vk_ops.get_info = wr_gpu_info;
	fx->vk_ops.submit = mvk_submit_retire_after;
	fx->vk_ops.submit_mirrors = mvk_submit_mirrors_retire_after;
	if (opts->vram_inject)
		fx->vk_ops.vram_alloc = mvk_vram_alloc_injected;
	if (opts->pausable) {
		fx->vk_ops.chan_idle = wr_chan_idle;
		fx->vk_ops.chan_fence = wr_chan_fence;
	}
	if (opts->legacy)
		fx->vk_ops.chan_fence = NULL;
	assert(macnvd_vk_create(&fx->vk_ops, fx->cuda, &fx->vk) == 0);

	const char *path = getenv("MACNV_SOCKET");
	fx->tap = calloc(1, sizeof(*fx->tap));
	assert(fx->tap && path);
	assert(wr_tap_start(fx->tap, path) == 0);
	assert(pipe(fx->stop) == 0);
	struct macnvd_server_config cfg = {.socket_path = fx->tap->real,
	                                   .lock_path = "",
	                                   .preacquired_lock_fd = -1,
	                                   .stop_pipe_rd_fd = fx->stop[0],
	                                   .vk = fx->vk};
	assert(macnvd_server_create(fx->cuda, &cfg, &fx->srv) == 0);
	assert(pthread_create(&fx->server_thread, NULL, serve, fx->srv) == 0);

	PFN_vkCreateInstance create_inst = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
	const VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                               .apiVersion = VK_API_VERSION_1_4};
	const VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	assert(create_inst(&ci, NULL, &fx->inst) == VK_SUCCESS);
	PFN_vkEnumeratePhysicalDevices enum_pdevs =
		(PFN_vkEnumeratePhysicalDevices)gipa(fx->inst, "vkEnumeratePhysicalDevices");
	PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)gipa(fx->inst, "vkCreateDevice");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(fx->inst, "vkGetDeviceProcAddr");
	fx->destroy_inst = (PFN_vkDestroyInstance)gipa(fx->inst, "vkDestroyInstance");
	uint32_t pcount = 1;
	assert(enum_pdevs(fx->inst, &pcount, &fx->pdev) == VK_SUCCESS && pcount == 1);

	const float prio = 1.0f;
	const VkDeviceQueueCreateInfo qci[2] = {
		{
			.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
			.queueFamilyIndex = 0,
			.queueCount = 1,
			.pQueuePriorities = &prio,
		},
		{
			/* Mesa keys queues by (family, index, flags), so this is a second queue on
			 * family 0 with its own exec channel, and makes mirror_multi_queue true. */
			.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
			.flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT,
			.queueFamilyIndex = 0,
			.queueCount = 1,
			.pQueuePriorities = &prio,
		},
	};
	VkPhysicalDeviceDescriptorBufferFeaturesEXT db_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
		.descriptorBuffer = VK_TRUE,
		.descriptorBufferPushDescriptors = VK_TRUE,
	};
	VkPhysicalDeviceVulkan13Features vk13_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		.pNext = opts->enable_desc_buf ? &db_feat : NULL,
		.pipelineCreationCacheControl = VK_TRUE,
	};
	VkPhysicalDeviceVulkan12Features vk12_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.pNext = &vk13_feat,
		.bufferDeviceAddress = VK_TRUE,
	};
	const char *const db_exts[] = {VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME};
	const VkDeviceCreateInfo dci = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &vk12_feat,
		.queueCreateInfoCount = opts->two_queues ? 2u : 1u,
		.pQueueCreateInfos = qci,
		.enabledExtensionCount = opts->enable_desc_buf ? 1u : 0u,
		.ppEnabledExtensionNames = opts->enable_desc_buf ? db_exts : NULL,
	};
	assert(create_dev(fx->pdev, &dci, NULL, &fx->dev) == VK_SUCCESS);
#define X(n) fx->n = (PFN_vk##n)gdpa(fx->dev, "vk" #n);
	WR_FNS(X)
#undef X
	fx->GetDeviceQueue2(fx->dev,
	                    &(VkDeviceQueueInfo2){.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2},
	                    &fx->q[0]);
	assert(fx->q[0] != VK_NULL_HANDLE);
	if (opts->two_queues) {
		fx->GetDeviceQueue2(
			fx->dev,
			&(VkDeviceQueueInfo2){.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2,
		                              .flags = VK_DEVICE_QUEUE_CREATE_PROTECTED_BIT},
			&fx->q[1]);
		assert(fx->q[1] != VK_NULL_HANDLE);
	}
	for (uint32_t i = 0; i < (opts->two_queues ? 2u : 1u); i++) {
		assert(fx->CreateFence(
			       fx->dev,
			       &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
			       NULL, &fx->fence[i]) == VK_SUCCESS);
	}

	/* A 16 MiB mirrored Upload GART chunk holding a 4 MiB buffer at offset 0, and a VRAM scratch. */
	const VkMemoryAllocateFlagsInfo bda_fl = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	assert(fx->AllocateMemory(
		       fx->dev,
		       &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                       .pNext = &bda_fl,
	                                       .allocationSize = WR_CHUNK_BYTES,
	                                       .memoryTypeIndex = 1},
		       NULL, &fx->mem) == VK_SUCCESS);
	assert(fx->CreateBuffer(
		       fx->dev,
		       &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                                     .size = WR_BUF_BYTES,
	                                     .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
	                                              VK_BUFFER_USAGE_TRANSFER_DST_BIT |
	                                              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
		       NULL, &fx->buf) == VK_SUCCESS);
	assert(fx->BindBufferMemory(fx->dev, fx->buf, fx->mem, 0) == VK_SUCCESS);
	fx->va = fx->GetBufferDeviceAddress(
		fx->dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = fx->buf});
	assert(fx->va >= MACNV_VK_MIRROR_VA_START && fx->va < MACNV_VK_MIRROR_VA_END &&
	       (fx->va % WR_PAGE) == 0);
	assert(fx->AllocateMemory(
		       fx->dev,
		       &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                       .allocationSize = 64u << 10,
	                                       .memoryTypeIndex = 0},
		       NULL, &fx->vmem) == VK_SUCCESS);
	assert(fx->CreateBuffer(fx->dev,
	                        &(VkBufferCreateInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                                              .size = 64u << 10,
	                                              .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT},
	                        NULL, &fx->vbuf) == VK_SUCCESS);
	assert(fx->BindBufferMemory(fx->dev, fx->vbuf, fx->vmem, 0) == VK_SUCCESS);

	/* Reader: a NOP compute dispatch with the mirrored buffer's first 256 KiB as a UBO. */
	const VkDescriptorSetLayoutBinding ubo_bind = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	};
	assert(fx->CreateDescriptorSetLayout(
		       fx->dev,
		       &(VkDescriptorSetLayoutCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			       .bindingCount = 1,
			       .pBindings = &ubo_bind},
		       NULL, &fx->dsl) == VK_SUCCESS);
	const VkDescriptorPoolSize dp_sz = {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	                                    .descriptorCount = 1};
	assert(fx->CreateDescriptorPool(
		       fx->dev,
		       &(VkDescriptorPoolCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			       .maxSets = 1,
			       .poolSizeCount = 1,
			       .pPoolSizes = &dp_sz},
		       NULL, &fx->dp) == VK_SUCCESS);
	assert(fx->AllocateDescriptorSets(
		       fx->dev,
		       &(VkDescriptorSetAllocateInfo){
			       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			       .descriptorPool = fx->dp,
			       .descriptorSetCount = 1,
			       .pSetLayouts = &fx->dsl},
		       &fx->set) == VK_SUCCESS);
	const VkDescriptorBufferInfo bi = {.buffer = fx->buf, .offset = 0, .range = WR_READ_BYTES};
	const VkWriteDescriptorSet ws = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = fx->set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &bi,
	};
	fx->UpdateDescriptorSets(fx->dev, 1, &ws, 0, NULL);
	assert(fx->CreateShaderModule(fx->dev,
	                              &(VkShaderModuleCreateInfo){
					      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
					      .codeSize = sizeof(nop_comp_spv),
					      .pCode = nop_comp_spv},
	                              NULL, &fx->sm) == VK_SUCCESS);
	assert(fx->CreatePipelineLayout(
		       fx->dev,
		       &(VkPipelineLayoutCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			       .setLayoutCount = 1,
			       .pSetLayouts = &fx->dsl},
		       NULL, &fx->pl) == VK_SUCCESS);
	assert(fx->CreateComputePipelines(
		       fx->dev, VK_NULL_HANDLE, 1,
		       &(VkComputePipelineCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
			       .stage =
				       {.sType =
	                                        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                                .module = fx->sm,
	                                .pName = "main"},
			       .layout = fx->pl},
		       NULL, &fx->pipe) == VK_SUCCESS);
	assert(fx->CreateCommandPool(fx->dev,
	                             &(VkCommandPoolCreateInfo){
					     .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
					     .queueFamilyIndex = 0},
	                             NULL, &fx->cp) == VK_SUCCESS);
	return 0;
}

static int wrfx_close(struct wrfx *fx)
{
	int failed = 0;

	fx->DeviceWaitIdle(fx->dev);
	fx->DestroyCommandPool(fx->dev, fx->cp, NULL);
	fx->DestroyPipeline(fx->dev, fx->pipe, NULL);
	fx->DestroyPipelineLayout(fx->dev, fx->pl, NULL);
	fx->DestroyShaderModule(fx->dev, fx->sm, NULL);
	fx->DestroyDescriptorPool(fx->dev, fx->dp, NULL);
	fx->DestroyDescriptorSetLayout(fx->dev, fx->dsl, NULL);
	fx->DestroyBuffer(fx->dev, fx->vbuf, NULL);
	fx->FreeMemory(fx->dev, fx->vmem, NULL);
	fx->DestroyBuffer(fx->dev, fx->buf, NULL);
	fx->FreeMemory(fx->dev, fx->mem, NULL);
	for (uint32_t i = 0; i < 2; i++) {
		if (fx->fence[i] != VK_NULL_HANDLE)
			fx->DestroyFence(fx->dev, fx->fence[i], NULL);
	}
	fx->DestroyDevice(fx->dev, NULL);
	fx->destroy_inst(fx->inst, NULL);
	assert(write(fx->stop[1], "x", 1) == 1);
	assert(pthread_join(fx->server_thread, NULL) == 0);
	close(fx->stop[0]);
	close(fx->stop[1]);
	if (!wr_tap_stop(fx->tap)) {
		fprintf(stderr, "wire tap still has live connections after teardown\n");
		failed = 1;
	} else {
		free(fx->tap);
	}
	macnvd_server_destroy(fx->srv);
	macnvd_vk_destroy(fx->vk);
	macnvd_cuda_destroy(fx->cuda);
	if (mvk_live_total() != 0) {
		fprintf(stderr, "Leaked mock resources after writer-declared test: %d\n",
		        mvk_live_total());
		failed = 1;
	}
	mvk_fini();
	atomic_store(&wr_max_push_override, 0);
	return failed;
}

struct wr_upd {
	uint64_t off;
	uint32_t len;
};

static void wr_cbs(struct wrfx *fx, VkCommandBufferLevel level, uint32_t n, VkCommandBuffer *out)
{
	assert(fx->AllocateCommandBuffers(
		       fx->dev,
		       &(VkCommandBufferAllocateInfo){
			       .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			       .commandPool = fx->cp,
			       .level = level,
			       .commandBufferCount = n},
		       out) == VK_SUCCESS);
}

static void wr_begin(struct wrfx *fx, VkCommandBuffer cb, bool secondary)
{
	const VkCommandBufferInheritanceInfo inh = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
	const VkCommandBufferBeginInfo bi = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.pInheritanceInfo = secondary ? &inh : NULL,
	};
	assert(fx->BeginCommandBuffer(cb, &bi) == VK_SUCCESS);
}

static void wr_updates(struct wrfx *fx, VkCommandBuffer cb, const struct wr_upd *u, uint32_t n)
{
	for (uint32_t i = 0; i < n; i++)
		fx->CmdUpdateBuffer(cb, fx->buf, u[i].off, u[i].len, wr_data);
}

static void wr_read(struct wrfx *fx, VkCommandBuffer cb)
{
	fx->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, fx->pipe);
	fx->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, fx->pl, 0, 1, &fx->set, 0,
	                          NULL);
	fx->CmdDispatch(cb, 1, 1, 1);
}

/* A recorded primary: `n` updates, optionally a reader dispatch first. */
static VkCommandBuffer wr_primary(struct wrfx *fx, const struct wr_upd *u, uint32_t n,
                                  bool read_first)
{
	VkCommandBuffer cb;

	wr_cbs(fx, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1, &cb);
	wr_begin(fx, cb, false);
	if (read_first)
		wr_read(fx, cb);
	wr_updates(fx, cb, u, n);
	assert(fx->EndCommandBuffer(cb) == VK_SUCCESS);
	return cb;
}

static VkCommandBuffer wr_reader(struct wrfx *fx)
{
	return wr_primary(fx, NULL, 0, true);
}

static VkResult wr_submit(struct wrfx *fx, uint32_t qi, const VkCommandBuffer *cbs, uint32_t n,
                          VkFence fence)
{
	const VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                         .commandBufferCount = n,
	                         .pCommandBuffers = cbs};
	return fx->QueueSubmit(fx->q[qi], 1, &si, fence);
}

/* Submit and wait. Returns true on success. */
static bool wr_run(struct wrfx *fx, uint32_t qi, const VkCommandBuffer *cbs, uint32_t n)
{
	assert(fx->ResetFences(fx->dev, 1, &fx->fence[qi]) == VK_SUCCESS);
	return wr_submit(fx, qi, cbs, n, fx->fence[qi]) == VK_SUCCESS &&
	       fx->WaitForFences(fx->dev, 1, &fx->fence[qi], VK_TRUE, WR_WAIT_NS) == VK_SUCCESS;
}

static struct wr_range wr_page_range(const struct wrfx *fx, uint64_t first_page, uint32_t pages)
{
	return (struct wr_range){.va = fx->va + first_page * WR_PAGE, .size = pages * WR_PAGE};
}

struct wr_async {
	struct wrfx *fx;
	uint32_t qi;
	const VkCommandBuffer *cbs;
	uint32_t n;
	VkFence fence;
	atomic_bool done;
	VkResult rc;
	pthread_t thread;
};

static void *wr_async_main(void *arg)
{
	struct wr_async *a = arg;

	a->rc = wr_submit(a->fx, a->qi, a->cbs, a->n, a->fence);
	atomic_store(&a->done, true);
	return NULL;
}

static void wr_async_start(struct wr_async *a, struct wrfx *fx, uint32_t qi,
                           const VkCommandBuffer *cbs, uint32_t n, VkFence fence)
{
	*a = (struct wr_async){.fx = fx, .qi = qi, .cbs = cbs, .n = n, .fence = fence};
	assert(pthread_create(&a->thread, NULL, wr_async_main, a) == 0);
}

/* Returns true if the submit returned in time; a stuck submit thread is detached. */
static bool wr_async_finish(struct wr_async *a)
{
	for (int i = 0; i < 10000 && !atomic_load(&a->done); i++)
		usleep(1000);
	if (!atomic_load(&a->done)) {
		pthread_detach(a->thread);
		return false;
	}
	pthread_join(a->thread, NULL);
	return a->rc == VK_SUCCESS;
}

/* Exact 4 KiB intervals, pure-transfer emission, the reader after a tracked write, and merging. */
static int wr_test_exact_ranges(struct wrfx *fx)
{
	int failed = 0;

	/* Consume the one-time queue state submit. */
	VkCommandBuffer warm = wr_reader(fx);
	assert(wr_run(fx, 0, &warm, 1));

	/* (a) vkCmdUpdateBuffer is a pure transfer submit: no shader work, so no MIRROR_SYNC. Four
	 * updates: page 1, pages 1-2 (merges with the first), page 16 and page 15 (bridge into one). */
	const struct wr_upd upd_a[] = {
		{0x1100, 0x40},
		{0x1f00, 0x200},
		{0x10000, 4},
		{0xf000, 0x1000},
	};
	const struct wr_range want_a[] = {wr_page_range(fx, 1, 2), wr_page_range(fx, 15, 2)};
	VkCommandBuffer cb = wr_primary(fx, upd_a, 4, false);
	size_t mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &cb, 1));
	failed |= wr_expect_ranges(fx->tap, "pure-transfer update", mark, want_a, 2, 1, 0);
	if (wr_find_exec(fx->tap, mark, false).found) {
		fprintf(stderr, "pure-transfer submit unexpectedly carries MIRROR_SYNC\n");
		failed = 1;
	}

	/* The reader after a declared write must not drain, and the declared write needs no reply. */
	cb = wr_reader(fx);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &cb, 1));
	failed |= wr_expect_no_ranges(fx->tap, "reader after tracked write", mark);
	failed |= wr_expect_reader(fx->tap, "reader after tracked write", mark, false);

	/* (b) 32 disjoint intervals fit exactly; the 33rd overflows into a whole-VM drain. */
	struct wr_upd upd_b[33];
	struct wr_range want_b[32];
	for (uint32_t i = 0; i < 33; i++)
		upd_b[i] = (struct wr_upd){.off = i * 2u * WR_PAGE + 4u, .len = 4};
	for (uint32_t i = 0; i < 32; i++)
		want_b[i] = wr_page_range(fx, i * 2u, 1);
	cb = wr_primary(fx, upd_b, 32, false);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &cb, 1));
	failed |= wr_expect_ranges(fx->tap, "32 intervals in one CB", mark, want_b, 32, 1, 0);
	cb = wr_reader(fx);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &cb, 1));
	failed |= wr_expect_reader(fx->tap, "reader after 32 intervals", mark, false);

	cb = wr_primary(fx, upd_b, 33, false);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &cb, 1));
	failed |= wr_expect_no_ranges(fx->tap, "33 intervals in one CB", mark);
	cb = wr_reader(fx);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &cb, 1));
	failed |= wr_expect_reader(fx->tap, "reader after 33-interval overflow", mark, true);

	/* (c) Four command buffers of 32 disjoint intervals each: 128 across the submit still fit. */
	VkCommandBuffer cbs[5];
	struct wr_range want_c[128];
	for (uint32_t k = 0; k < 5; k++) {
		struct wr_upd u[32];
		for (uint32_t i = 0; i < 32; i++)
			u[i] = (struct wr_upd){.off = (k * 64u + i * 2u) * WR_PAGE + 4u, .len = 4};
		cbs[k] = wr_primary(fx, u, 32, false);
	}
	for (uint32_t i = 0; i < 128; i++)
		want_c[i] = wr_page_range(fx, (i / 32u) * 64u + (i % 32u) * 2u, 1);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, cbs, 4));
	failed |= wr_expect_ranges(fx->tap, "128 intervals across 4 CBs", mark, want_c, 128, 1, 0);
	cb = wr_reader(fx);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &cb, 1));
	failed |= wr_expect_reader(fx->tap, "reader after 128 intervals", mark, false);

	/* ... but 160 across five CBs overflows the submit and falls back to the drain. */
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, cbs, 5));
	failed |= wr_expect_no_ranges(fx->tap, "160 intervals across 5 CBs", mark);
	cb = wr_reader(fx);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &cb, 1));
	failed |= wr_expect_reader(fx->tap, "reader after 160-interval overflow", mark, true);

	failed |= wr_expect_noreply_invariant(fx->tap, "exact ranges");
	return failed;
}

/* Secondary command buffers fold their intervals into the primary, and overflow there too. */
static int wr_test_secondary_merge(struct wrfx *fx)
{
	int failed = 0;
	VkCommandBuffer sec[3], prim;

	wr_cbs(fx, VK_COMMAND_BUFFER_LEVEL_SECONDARY, 3, sec);
	const struct wr_upd sec0[] = {{41u * WR_PAGE + 8u, 16}};
	const struct wr_upd sec1[] = {{43u * WR_PAGE, 0x1000}};
	struct wr_upd sec2[20];
	for (uint32_t i = 0; i < 20; i++)
		sec2[i] = (struct wr_upd){.off = (200u + i * 2u) * WR_PAGE + 4u, .len = 4};
	const struct wr_upd *su[3] = {sec0, sec1, sec2};
	const uint32_t sn[3] = {1, 1, 20};
	for (uint32_t i = 0; i < 3; i++) {
		wr_begin(fx, sec[i], true);
		wr_updates(fx, sec[i], su[i], sn[i]);
		assert(fx->EndCommandBuffer(sec[i]) == VK_SUCCESS);
	}

	/* Page 40 in the primary, 41 and 43 from secondaries: [40, 42) and [43, 44). */
	wr_cbs(fx, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1, &prim);
	wr_begin(fx, prim, false);
	const struct wr_upd p0[] = {{40u * WR_PAGE + 4u, 4}};
	wr_updates(fx, prim, p0, 1);
	fx->CmdExecuteCommands(prim, 2, sec);
	assert(fx->EndCommandBuffer(prim) == VK_SUCCESS);
	const struct wr_range want[] = {wr_page_range(fx, 40, 2), wr_page_range(fx, 43, 1)};
	size_t mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &prim, 1));
	failed |= wr_expect_ranges(fx->tap, "secondary merge", mark, want, 2, 1, 0);
	VkCommandBuffer rd = wr_reader(fx);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &rd, 1));
	failed |= wr_expect_reader(fx->tap, "reader after secondary merge", mark, false);

	/* 20 intervals in the primary plus 20 disjoint ones from sec2 exceed 32 on the merge. */
	VkCommandBuffer prim2;
	wr_cbs(fx, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1, &prim2);
	wr_begin(fx, prim2, false);
	struct wr_upd p1[20];
	for (uint32_t i = 0; i < 20; i++)
		p1[i] = (struct wr_upd){.off = (400u + i * 2u) * WR_PAGE + 4u, .len = 4};
	wr_updates(fx, prim2, p1, 20);
	fx->CmdExecuteCommands(prim2, 1, &sec[2]);
	assert(fx->EndCommandBuffer(prim2) == VK_SUCCESS);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &prim2, 1));
	failed |= wr_expect_no_ranges(fx->tap, "secondary merge overflow", mark);
	rd = wr_reader(fx);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &rd, 1));
	failed |= wr_expect_reader(fx->tap, "reader after secondary overflow", mark, true);

	failed |= wr_expect_noreply_invariant(fx->tap, "secondary merge");
	return failed;
}

/* Each vkCmdCopyImageToBuffer region declares only the bytes it writes, rounded to pages. */
static int wr_test_image_to_buffer_regions(struct wrfx *fx)
{
	int failed = 0;
	VkImage img = VK_NULL_HANDLE;
	VkDeviceMemory img_mem = VK_NULL_HANDLE;

	/* BC1 (4x4 blocks of 8 bytes) copies on the copy engine and needs block-exact sizing. */
	const VkImageCreateInfo ici = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
		.extent = {64, 64, 1},
		.mipLevels = 1,
		.arrayLayers = 2,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	assert(fx->CreateImage(fx->dev, &ici, NULL, &img) == VK_SUCCESS);
	VkMemoryRequirements req;
	fx->GetImageMemoryRequirements(fx->dev, img, &req);
	assert(req.memoryTypeBits & 1u);
	assert(fx->AllocateMemory(
		       fx->dev,
		       &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                       .allocationSize = req.size,
	                                       .memoryTypeIndex = 0},
		       NULL, &img_mem) == VK_SUCCESS);
	assert(fx->BindImageMemory(fx->dev, img, img_mem, 0) == VK_SUCCESS);

	const VkBufferImageCopy regions[2] = {
		{
			/* 16x8 texels = 4x2 blocks, tight rows of 32 B: 32 + 32 = 64 B at 0x2000. */
			.bufferOffset = 0x2000,
			.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
			.imageExtent = {16, 8, 1},
		},
		{
			/* 8x8 texels = 2x2 blocks over 2 layers; 64 B rows, 256 B layers:
			 * 256 + 64 + 16 = 336 B from 0x5ff8, crossing into the next page. */
			.bufferOffset = 0x5ff8,
			.bufferRowLength = 32,
			.bufferImageHeight = 16,
			.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
			.imageExtent = {8, 8, 1},
		},
	};
	VkCommandBuffer cb;
	wr_cbs(fx, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1, &cb);
	wr_begin(fx, cb, false);
	fx->CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, fx->buf, 2,
	                         regions);
	assert(fx->EndCommandBuffer(cb) == VK_SUCCESS);

	/* Not the whole 4 MiB buffer: the two regions' pages only. */
	const struct wr_range want[] = {wr_page_range(fx, 2, 1), wr_page_range(fx, 5, 2)};
	const size_t mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &cb, 1));
	failed |= wr_expect_ranges(fx->tap, "per-region copy image to buffer", mark, want, 2, 1, 0);

	VkCommandBuffer rd = wr_reader(fx);
	const size_t rmark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 0, &rd, 1));
	failed |= wr_expect_reader(fx->tap, "reader after copy image to buffer", rmark, false);

	fx->DestroyImage(fx->dev, img, NULL);
	fx->FreeMemory(fx->dev, img_mem, NULL);
	failed |= wr_expect_noreply_invariant(fx->tap, "copy image to buffer");
	return failed;
}

static int test_writer_declared_exact_ranges(PFN_vkGetInstanceProcAddr gipa)
{
	struct wrfx fx;
	int failed;

	wrfx_open(gipa, &(struct wrfx_opts){0}, &fx);
	failed = wr_test_exact_ranges(&fx);
	failed |= wr_test_secondary_merge(&fx);
	failed |= wr_test_image_to_buffer_regions(&fx);
	failed |= wrfx_close(&fx);
	printf("Writer-declared mirror write ranges (exact, secondary, image) offline: %s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

/* A request never carries more than max_push pushes, and every split carries the ranges. */
static int test_writer_declared_split_emission(PFN_vkGetInstanceProcAddr gipa)
{
	struct wrfx fx;
	int failed = 0;

	wrfx_open(gipa, &(struct wrfx_opts){.max_push = 128}, &fx);
	VkCommandBuffer warm = wr_reader(&fx);
	assert(wr_run(&fx, 0, &warm, 1));

	enum { NCB = 100 };
	VkCommandBuffer cbs[NCB];
	struct wr_upd u[32];
	struct wr_range want[32];
	for (uint32_t i = 0; i < 32; i++) {
		u[i] = (struct wr_upd){.off = i * 2u * WR_PAGE + 4u, .len = 4};
		want[i] = wr_page_range(&fx, i * 2u, 1);
	}
	for (uint32_t k = 0; k < NCB; k++)
		cbs[k] = wr_primary(&fx, u, 32, false);
	const size_t mark = wr_tap_mark(fx.tap);
	assert(wr_run(&fx, 0, cbs, NCB));
	/* 100 command-buffer pushes plus 32 ranges per request cannot fit one 128-push request. */
	failed |= wr_expect_ranges(fx.tap, "split submit (max_push 128)", mark, want, 32, 2, 128);

	VkCommandBuffer rd = wr_reader(&fx);
	const size_t rmark = wr_tap_mark(fx.tap);
	assert(wr_run(&fx, 0, &rd, 1));
	failed |= wr_expect_reader(fx.tap, "reader after split submit", rmark, false);
	failed |= wr_expect_noreply_invariant(fx.tap, "split submit");
	failed |= wrfx_close(&fx);
	printf("Writer-declared mirror write ranges split-safe emission offline: %s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

/* A daemon without MACNV_VK_CAP_MIRROR_WRITE_RANGE keeps the Step 8 reader-side drain. */
static int test_writer_declared_legacy_daemon(PFN_vkGetInstanceProcAddr gipa)
{
	struct wrfx fx;
	int failed = 0;

	wrfx_open(gipa, &(struct wrfx_opts){.legacy = true}, &fx);
	VkCommandBuffer cb = wr_reader(&fx);
	assert(wr_run(&fx, 0, &cb, 1));

	const struct wr_upd upd[] = {{0x1100, 0x40}, {0x1f00, 0x200}};
	cb = wr_primary(&fx, upd, 2, false);
	size_t mark = wr_tap_mark(fx.tap);
	assert(wr_run(&fx, 0, &cb, 1));
	failed |= wr_expect_no_ranges(fx.tap, "legacy daemon writer", mark);

	/* The reader overlaps the written block, so it drains exactly as before. */
	cb = wr_reader(&fx);
	mark = wr_tap_mark(fx.tap);
	assert(wr_run(&fx, 0, &cb, 1));
	failed |= wr_expect_reader(fx.tap, "legacy daemon reader", mark, true);
	failed |= wrfx_close(&fx);
	printf("Writer-declared mirror write ranges legacy daemon fallback offline: %s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

/*
 * Two queues on one device. Needs the pausable mock GPU:
 *  1. A reader on queue B must wait for its reply (not NOREPLY) while queue A's declared write is
 *     still unretired, and be NOREPLY again once it retires.
 *  2. The whole-VM generation bump of an untracked write must be visible before its signal
 *     packet is sent: with the writer's reply held, a sibling submit must already see it.
 */
static int wr_test_multi_queue_noreply(struct wrfx *fx)
{
	int failed = 0;
	VkCommandBuffer rd0 = wr_reader(fx), rd1 = wr_reader(fx);
	assert(wr_run(fx, 0, &rd0, 1));
	assert(wr_run(fx, 1, &rd1, 1));

	/* Queue A's tracked write stays in flight. */
	const struct wr_upd upd[] = {{0x3000, 0x40}};
	VkCommandBuffer w = wr_primary(fx, upd, 1, false);
	VkCommandBuffer nudge;
	wr_cbs(fx, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1, &nudge);
	wr_begin(fx, nudge, false);
	fx->CmdUpdateBuffer(nudge, fx->vbuf, 0, 64, wr_data);
	assert(fx->EndCommandBuffer(nudge) == VK_SUCCESS);

	atomic_store(&pause_gpu_retire, true);
	size_t mark = wr_tap_mark(fx->tap);
	VkFence fence_w;
	assert(fx->CreateFence(fx->dev,
	                       &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
	                       NULL, &fence_w) == VK_SUCCESS);
	assert(wr_submit(fx, 0, &w, 1, fence_w) == VK_SUCCESS);
	if (!wr_wait_exec(fx->tap, mark, true).found) {
		fprintf(stderr, "multi-queue: writer exec never reached the daemon\n");
		failed = 1;
	}

	VkCommandBuffer r = wr_reader(fx);
	struct wr_async ar;
	const size_t rmark = wr_tap_mark(fx->tap);
	assert(fx->ResetFences(fx->dev, 1, &fx->fence[1]) == VK_SUCCESS);
	wr_async_start(&ar, fx, 1, &r, 1, fx->fence[1]);
	const struct wr_exec_info gated = wr_wait_exec(fx->tap, rmark, false);
	if (!gated.found) {
		fprintf(stderr, "multi-queue: reader exec never reached the daemon\n");
		failed = 1;
	} else if (gated.noreply || gated.drain) {
		fprintf(stderr,
		        "multi-queue: reader beside an unretired sibling write is %s%s, want a "
		        "reply request without a drain\n",
		        gated.noreply ? "NOREPLY" : "a reply request",
		        gated.drain ? " + DRAIN" : "");
		failed = 1;
	}

	/* Let the GPU run: the nudge is a harmless VRAM-only submit whose hook retires everything. */
	atomic_store(&pause_gpu_retire, false);
	assert(fx->ResetFences(fx->dev, 1, &fx->fence[0]) == VK_SUCCESS);
	assert(wr_submit(fx, 0, &nudge, 1, fx->fence[0]) == VK_SUCCESS);
	if (!wr_async_finish(&ar)) {
		fprintf(stderr, "multi-queue: gated reader submit did not complete\n");
		return 1;
	}
	assert(fx->WaitForFences(fx->dev, 1, &fence_w, VK_TRUE, WR_WAIT_NS) == VK_SUCCESS);
	assert(fx->WaitForFences(fx->dev, 1, &fx->fence[0], VK_TRUE, WR_WAIT_NS) == VK_SUCCESS);
	assert(fx->WaitForFences(fx->dev, 1, &fx->fence[1], VK_TRUE, WR_WAIT_NS) == VK_SUCCESS);
	fx->DestroyFence(fx->dev, fence_w, NULL);

	/* Retired: the next reader on queue B streams NOREPLY again. */
	VkCommandBuffer r2 = wr_reader(fx);
	mark = wr_tap_mark(fx->tap);
	assert(wr_run(fx, 1, &r2, 1));
	const struct wr_exec_info again = wr_find_exec(fx->tap, mark, false);
	if (!again.found || !again.noreply || again.drain) {
		fprintf(stderr,
		        "multi-queue: reader after the sibling write retired: found=%d "
		        "noreply=%d drain=%d, want NOREPLY without drain\n",
		        again.found, again.noreply, again.drain);
		failed = 1;
	}

	/*
	 * Pre-signal generation bump. Catch both queues up first: the first run bumps the
	 * generation (untracked 33-interval write), queue B drains it.
	 */
	struct wr_upd many[33];
	for (uint32_t i = 0; i < 33; i++)
		many[i] = (struct wr_upd){.off = i * 2u * WR_PAGE + 4u, .len = 4};
	VkCommandBuffer ov = wr_primary(fx, many, 33, true);
	VkCommandBuffer ov2 = wr_primary(fx, many, 33, true);
	VkCommandBuffer rb = wr_reader(fx);
	assert(wr_run(fx, 0, &ov, 1));
	VkCommandBuffer catchup = wr_reader(fx);
	assert(wr_run(fx, 1, &catchup, 1));

	/* Queue A reads then overwrites untracked: its request drains, so it waits for the reply. */
	atomic_store(&fx->tap->hold_replies, true);
	mark = wr_tap_mark(fx->tap);
	struct wr_async aw;
	assert(fx->ResetFences(fx->dev, 1, &fx->fence[0]) == VK_SUCCESS);
	wr_async_start(&aw, fx, 0, &ov2, 1, fx->fence[0]);
	const struct wr_exec_info held = wr_wait_exec(fx->tap, mark, false);
	if (!held.found || held.noreply || !held.drain) {
		fprintf(stderr,
		        "ordering: untracked writer request found=%d noreply=%d drain=%d, "
		        "want a draining reply request\n",
		        held.found, held.noreply, held.drain);
		failed = 1;
	}
	/* Its reply is held, so everything after its send in submit_exec is still pending. */
	struct wr_async ab;
	const size_t bmark = wr_tap_mark(fx->tap);
	assert(fx->ResetFences(fx->dev, 1, &fx->fence[1]) == VK_SUCCESS);
	wr_async_start(&ab, fx, 1, &rb, 1, fx->fence[1]);
	const struct wr_exec_info seen = wr_wait_exec(fx->tap, bmark, false);
	atomic_store(&fx->tap->hold_replies, false);
	if (!seen.found || !seen.drain) {
		fprintf(stderr,
		        "ordering: sibling reader submitted while the untracked write's "
		        "packet was in flight found=%d drain=%d; the generation bump must precede "
		        "the "
		        "signal packet\n",
		        seen.found, seen.drain);
		failed = 1;
	}
	if (!wr_async_finish(&aw) || !wr_async_finish(&ab)) {
		fprintf(stderr, "ordering: submits did not complete after releasing replies\n");
		return 1;
	}
	assert(fx->WaitForFences(fx->dev, 1, &fx->fence[0], VK_TRUE, WR_WAIT_NS) == VK_SUCCESS);
	assert(fx->WaitForFences(fx->dev, 1, &fx->fence[1], VK_TRUE, WR_WAIT_NS) == VK_SUCCESS);
	return failed;
}

static int test_writer_declared_multi_queue(PFN_vkGetInstanceProcAddr gipa)
{
	struct wrfx fx;
	int failed;

	wrfx_open(gipa, &(struct wrfx_opts){.two_queues = true, .pausable = true}, &fx);
	failed = wr_test_multi_queue_noreply(&fx);
	failed |= wrfx_close(&fx);
	printf("Writer-declared mirror write ranges multi-queue NOREPLY & signal ordering offline: "
	       "%s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

static int check_edb_mem_reqs_mode(PFN_vkGetInstanceProcAddr gipa, bool expect_mirrored)
{
	struct wrfx fx;
	int failed = 0;

	wrfx_open(gipa, &(struct wrfx_opts){.enable_desc_buf = true}, &fx);

	PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
		(PFN_vkGetPhysicalDeviceMemoryProperties)gipa(
			fx.inst, "vkGetPhysicalDeviceMemoryProperties");
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(fx.inst, "vkGetDeviceProcAddr");
	PFN_vkGetBufferMemoryRequirements get_buf_reqs =
		(PFN_vkGetBufferMemoryRequirements)gdpa(fx.dev, "vkGetBufferMemoryRequirements");
	PFN_vkGetBufferMemoryRequirements2 get_buf_reqs2 =
		(PFN_vkGetBufferMemoryRequirements2)gdpa(fx.dev, "vkGetBufferMemoryRequirements2");
	PFN_vkGetDeviceBufferMemoryRequirements get_dev_buf_reqs =
		(PFN_vkGetDeviceBufferMemoryRequirements)gdpa(
			fx.dev, "vkGetDeviceBufferMemoryRequirements");
	assert(get_mem_props && get_buf_reqs && get_buf_reqs2 && get_dev_buf_reqs);

	VkPhysicalDeviceMemoryProperties mp;
	get_mem_props(fx.pdev, &mp);
	uint32_t mir_mask = 0, cached_mask = 0, local_mask = 0;
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
		const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
		if (f ==
		    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
			mir_mask |= (1u << i);
		else if ((f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
		               VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
		         (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
		          VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
			cached_mask |= (1u << i);
		else if (f == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
			local_mask |= (1u << i);
	}
	assert(mir_mask != 0 && cached_mask != 0 && local_mask != 0);

	/* Descriptor-buffer usages (legacy flags + usage2 extension). */
	const VkBufferUsageFlags2KHR db_usages[] = {
		VK_BUFFER_USAGE_2_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
			VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT_KHR,
		VK_BUFFER_USAGE_2_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT |
			VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT_KHR,
		VK_BUFFER_USAGE_2_PUSH_DESCRIPTORS_DESCRIPTOR_BUFFER_BIT_EXT |
			VK_BUFFER_USAGE_2_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
	};
	for (size_t u = 0; u < sizeof(db_usages) / sizeof(db_usages[0]); u++) {
		const VkBufferUsageFlags2CreateInfoKHR u2 = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR,
			.usage = db_usages[u],
		};
		const VkBufferCreateInfo bci = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.pNext = (u == 2) ? &u2 : NULL,
			.size = 1u << 20,
			.usage = (u == 2) ? 0u : (VkBufferUsageFlags)db_usages[u],
		};
		VkBuffer buf = VK_NULL_HANDLE;
		assert(fx.CreateBuffer(fx.dev, &bci, NULL, &buf) == VK_SUCCESS);

		VkMemoryRequirements r1 = {0};
		get_buf_reqs(fx.dev, buf, &r1);
		VkMemoryRequirements2 r2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
		get_buf_reqs2(fx.dev,
		              &(VkBufferMemoryRequirementsInfo2){
				      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
				      .buffer = buf},
		              &r2);
		VkMemoryRequirements2 r3 = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
		get_dev_buf_reqs(
			fx.dev,
			&(VkDeviceBufferMemoryRequirements){
				.sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS,
				.pCreateInfo = &bci},
			&r3);
		fx.DestroyBuffer(fx.dev, buf, NULL);

		const uint32_t masks[3] = {
			r1.memoryTypeBits,
			r2.memoryRequirements.memoryTypeBits,
			r3.memoryRequirements.memoryTypeBits,
		};
		for (int k = 0; k < 3; k++) {
			const bool has_mir = (masks[k] & mir_mask) != 0;
			if (has_mir != expect_mirrored || (masks[k] & cached_mask) == 0 ||
			    (masks[k] & local_mask) == 0) {
				fprintf(stderr,
				        "edb_mem_reqs mode=%d usage[%zu] query[%d] mask=0x%x "
				        "(mir=0x%x cached=0x%x local=0x%x)\n",
				        expect_mirrored, u, k, masks[k], mir_mask, cached_mask,
				        local_mask);
				failed = 1;
			}
		}
	}

	/* Ordinary upload/shader buffers must remain eligible for mirrored Upload GART. */
	const VkBufferCreateInfo upload_ci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 1u << 20,
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkMemoryRequirements2 ur = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
	get_dev_buf_reqs(fx.dev,
	                 &(VkDeviceBufferMemoryRequirements){
				 .sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS,
				 .pCreateInfo = &upload_ci},
	                 &ur);
	if ((ur.memoryRequirements.memoryTypeBits & mir_mask) == 0) {
		fprintf(stderr, "edb_mem_reqs: ordinary upload buffer lost mirrored bit (0x%x)\n",
		        ur.memoryRequirements.memoryTypeBits);
		failed = 1;
	}

	failed |= wrfx_close(&fx);
	return failed;
}

static int test_edb_unmirrored_memory_requirements(PFN_vkGetInstanceProcAddr gipa)
{
	const char *saved = getenv("NVK_MACNV_MIRROR_EDB");
	char *saved_copy = saved ? strdup(saved) : NULL;

	unsetenv("NVK_MACNV_MIRROR_EDB");
	int failed = check_edb_mem_reqs_mode(gipa, true);

	setenv("NVK_MACNV_MIRROR_EDB", "0", 1);
	failed |= check_edb_mem_reqs_mode(gipa, false);

	if (saved_copy) {
		setenv("NVK_MACNV_MIRROR_EDB", saved_copy, 1);
		free(saved_copy);
	} else {
		unsetenv("NVK_MACNV_MIRROR_EDB");
	}
	printf("EXT_descriptor_buffer unmirrored memory requirements offline: %s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

/* Minimal compute shader reading UBO (binding 0) + readonly SSBO (binding 1) and storing to SSBO
 * (binding 2). All three bindings have identical descriptor stride/offset across classic and
 * EXT_descriptor_buffer layouts, so VkPipelineCache isolation depends on hashing layout->flags. */
static const uint32_t edb_ssbo_read_comp_spv[] = {
	0x07230203, 0x00010000, 0x0008000b, 0x00000022, 0x00000000, 0x00020011, 0x00000001,
	0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
	0x00000000, 0x00000001, 0x0005000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000,
	0x00060010, 0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00030003,
	0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005,
	0x00000008, 0x0074754f, 0x00040006, 0x00000008, 0x00000000, 0x00000077, 0x00030005,
	0x0000000a, 0x0000006f, 0x00030005, 0x00000010, 0x006f6255, 0x00040006, 0x00000010,
	0x00000000, 0x00000076, 0x00030005, 0x00000012, 0x006f6275, 0x00030005, 0x00000018,
	0x00006f52, 0x00040006, 0x00000018, 0x00000000, 0x00000077, 0x00030005, 0x0000001a,
	0x00006f72, 0x00040047, 0x00000007, 0x00000006, 0x00000004, 0x00030047, 0x00000008,
	0x00000003, 0x00050048, 0x00000008, 0x00000000, 0x00000023, 0x00000000, 0x00040047,
	0x0000000a, 0x00000021, 0x00000002, 0x00040047, 0x0000000a, 0x00000022, 0x00000000,
	0x00040047, 0x0000000f, 0x00000006, 0x00000010, 0x00030047, 0x00000010, 0x00000002,
	0x00050048, 0x00000010, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000012,
	0x00000021, 0x00000000, 0x00040047, 0x00000012, 0x00000022, 0x00000000, 0x00040047,
	0x00000017, 0x00000006, 0x00000004, 0x00030047, 0x00000018, 0x00000003, 0x00040048,
	0x00000018, 0x00000000, 0x00000018, 0x00050048, 0x00000018, 0x00000000, 0x00000023,
	0x00000000, 0x00030047, 0x0000001a, 0x00000018, 0x00040047, 0x0000001a, 0x00000021,
	0x00000001, 0x00040047, 0x0000001a, 0x00000022, 0x00000000, 0x00040047, 0x00000021,
	0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
	0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x0003001d, 0x00000007, 0x00000006,
	0x0003001e, 0x00000008, 0x00000007, 0x00040020, 0x00000009, 0x00000002, 0x00000008,
	0x0004003b, 0x00000009, 0x0000000a, 0x00000002, 0x00040015, 0x0000000b, 0x00000020,
	0x00000001, 0x0004002b, 0x0000000b, 0x0000000c, 0x00000000, 0x00040017, 0x0000000d,
	0x00000006, 0x00000004, 0x0004002b, 0x00000006, 0x0000000e, 0x00000004, 0x0004001c,
	0x0000000f, 0x0000000d, 0x0000000e, 0x0003001e, 0x00000010, 0x0000000f, 0x00040020,
	0x00000011, 0x00000002, 0x00000010, 0x0004003b, 0x00000011, 0x00000012, 0x00000002,
	0x0004002b, 0x00000006, 0x00000013, 0x00000000, 0x00040020, 0x00000014, 0x00000002,
	0x00000006, 0x0003001d, 0x00000017, 0x00000006, 0x0003001e, 0x00000018, 0x00000017,
	0x00040020, 0x00000019, 0x00000002, 0x00000018, 0x0004003b, 0x00000019, 0x0000001a,
	0x00000002, 0x00040017, 0x0000001f, 0x00000006, 0x00000003, 0x0004002b, 0x00000006,
	0x00000020, 0x00000001, 0x0006002c, 0x0000001f, 0x00000021, 0x00000020, 0x00000020,
	0x00000020, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
	0x00000005, 0x00070041, 0x00000014, 0x00000015, 0x00000012, 0x0000000c, 0x0000000c,
	0x00000013, 0x0004003d, 0x00000006, 0x00000016, 0x00000015, 0x00060041, 0x00000014,
	0x0000001b, 0x0000001a, 0x0000000c, 0x0000000c, 0x0004003d, 0x00000006, 0x0000001c,
	0x0000001b, 0x00050080, 0x00000006, 0x0000001d, 0x00000016, 0x0000001c, 0x00060041,
	0x00000014, 0x0000001e, 0x0000000a, 0x0000000c, 0x0000000c, 0x0003003e, 0x0000001e,
	0x0000001d, 0x000100fd, 0x00010038,
};

/* vkGetDescriptorEXT for UBO, SSBO and uniform texel buffer descriptors pointing into a mirrored
 * GART buffer. With edb_gart (default) they carry the raw GART address and add no mirror scan
 * coverage; NVK_MACNV_EDB_GART=0 restores mirror addresses and desc_mask marking. Also verifies
 * real EXT_descriptor_buffer pipeline compilation, VkPipelineCache isolation from classic layouts,
 * and primary-CB SM cache invalidation for zero-mirror submits. */
static int check_edb_gart_mode(PFN_vkGetInstanceProcAddr gipa, bool edb_gart,
                               uint8_t cache_uuid_out[VK_UUID_SIZE], uint32_t *texel_index_out,
                               uint64_t *va_out)
{
	struct wrfx fx;
	int failed = 0;

	wrfx_open(gipa, &(struct wrfx_opts){.enable_desc_buf = true}, &fx);
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(fx.inst, "vkGetDeviceProcAddr");
	PFN_vkMapMemory map_mem = (PFN_vkMapMemory)gdpa(fx.dev, "vkMapMemory");
	PFN_vkGetDescriptorEXT get_desc =
		(PFN_vkGetDescriptorEXT)gdpa(fx.dev, "vkGetDescriptorEXT");
	PFN_vkGetDescriptorSetLayoutBindingOffsetEXT get_bind_off =
		(PFN_vkGetDescriptorSetLayoutBindingOffsetEXT)gdpa(
			fx.dev, "vkGetDescriptorSetLayoutBindingOffsetEXT");
	PFN_vkCmdBindDescriptorBuffersEXT bind_db =
		(PFN_vkCmdBindDescriptorBuffersEXT)gdpa(fx.dev, "vkCmdBindDescriptorBuffersEXT");
	PFN_vkCmdSetDescriptorBufferOffsetsEXT set_db_offs =
		(PFN_vkCmdSetDescriptorBufferOffsetsEXT)gdpa(fx.dev,
	                                                     "vkCmdSetDescriptorBufferOffsetsEXT");
	PFN_vkCreatePipelineCache create_pcache =
		(PFN_vkCreatePipelineCache)gdpa(fx.dev, "vkCreatePipelineCache");
	PFN_vkDestroyPipelineCache destroy_pcache =
		(PFN_vkDestroyPipelineCache)gdpa(fx.dev, "vkDestroyPipelineCache");
	assert(map_mem && get_desc && get_bind_off && bind_db && set_db_offs && create_pcache &&
	       destroy_pcache);

	VkPhysicalDeviceDescriptorBufferPropertiesEXT db_props = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT,
	};
	VkPhysicalDeviceProperties2 props2 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
		.pNext = &db_props,
	};
	((PFN_vkGetPhysicalDeviceProperties2)gipa(fx.inst, "vkGetPhysicalDeviceProperties2"))(
		fx.pdev, &props2);
	memcpy(cache_uuid_out, props2.properties.pipelineCacheUUID, VK_UUID_SIZE);
	*va_out = fx.va;

	/* A mirrored descriptor buffer; its own scan proves the mock saw this submit. */
	const uint64_t db_sz = 65536u;
	const VkMemoryAllocateFlagsInfo bda_fl = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	VkDeviceMemory db_mem = VK_NULL_HANDLE;
	assert(fx.AllocateMemory(
		       fx.dev,
		       &(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                       .pNext = &bda_fl,
	                                       .allocationSize = db_sz,
	                                       .memoryTypeIndex = 1},
		       NULL, &db_mem) == VK_SUCCESS);
	uint8_t *db_map = NULL, *data_map = NULL;
	assert(map_mem(fx.dev, db_mem, 0, db_sz, 0, (void **)&db_map) == VK_SUCCESS);
	assert(map_mem(fx.dev, fx.mem, 0, WR_CHUNK_BYTES, 0, (void **)&data_map) == VK_SUCCESS);
	VkBuffer db_buf = VK_NULL_HANDLE;
	assert(fx.CreateBuffer(fx.dev,
	                       &(VkBufferCreateInfo){
				       .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
				       .size = db_sz,
				       .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
	                                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
	                       NULL, &db_buf) == VK_SUCCESS);
	assert(fx.BindBufferMemory(fx.dev, db_buf, db_mem, 0) == VK_SUCCESS);
	const VkDeviceAddress db_va = fx.GetBufferDeviceAddress(
		fx.dev,
		&(VkBufferDeviceAddressInfo){.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                     .buffer = db_buf});

	/* UBO, SSBO and texel buffer referenced at 0, 1 MiB and 2 MiB of the mirrored buffer. */
	const uint64_t offs[3] = {0, 1ull << 20, 2ull << 20};
	const VkDescriptorAddressInfoEXT ai[3] = {
		{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
	         .address = fx.va + offs[0],
	         .range = 4096},
		{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
	         .address = fx.va + offs[1],
	         .range = 4096},
		{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
	         .address = fx.va + offs[2],
	         .range = 4096,
	         .format = VK_FORMAT_R32_SFLOAT},
	};
	const VkDescriptorGetInfoEXT gi[3] = {
		{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
	         .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .data.pUniformBuffer = &ai[0]},
		{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
	         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .data.pStorageBuffer = &ai[1]},
		{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
	         .type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
	         .data.pUniformTexelBuffer = &ai[2]},
	};
	get_desc(fx.dev, &gi[0], db_props.uniformBufferDescriptorSize, db_map);
	get_desc(fx.dev, &gi[1], db_props.storageBufferDescriptorSize, db_map + 256);
	get_desc(fx.dev, &gi[2], db_props.uniformTexelBufferDescriptorSize, db_map + 512);

	/* Turing+ bindless cbuf: base_addr_shift_4 is the low 45 bits of the first dword pair. */
	uint64_t cbuf_lo;
	memcpy(&cbuf_lo, db_map, sizeof(cbuf_lo));
	const uint64_t ubo_base = (cbuf_lo & ((1ull << 45) - 1)) << 4;
	const uint64_t want_base = fx.va + offs[0] + (edb_gart ? 0 : MACNV_VK_MIRROR_VA_OFFSET);
	if (ubo_base != want_base) {
		fprintf(stderr, "edb_gart=%d UBO descriptor base %#llx, want %#llx\n", edb_gart,
		        (unsigned long long)ubo_base, (unsigned long long)want_base);
		failed = 1;
	}

	/* SSBO descriptor: nvk_buffer_address { uint64_t base_addr; uint32_t size; uint32_t zero; } */
	struct {
		uint64_t base_addr;
		uint32_t size;
		uint32_t zero;
	} ssbo_raw;
	memcpy(&ssbo_raw, db_map + 256, sizeof(ssbo_raw));
	if (ssbo_raw.base_addr != fx.va + offs[1] || ssbo_raw.size != 4096u ||
	    ssbo_raw.zero != 0u) {
		fprintf(stderr,
		        "edb_gart=%d SSBO descriptor base=%#llx size=%u zero=%u, want "
		        "base=%#llx size=4096 zero=0\n",
		        edb_gart, (unsigned long long)ssbo_raw.base_addr, ssbo_raw.size,
		        ssbo_raw.zero, (unsigned long long)(fx.va + offs[1]));
		failed = 1;
	}

	/* Uniform texel buffer descriptor: nvk_edb_buffer_view_descriptor { index, offset_el,
	 * size_el, oob_alpha }. */
	struct {
		uint32_t index;
		uint32_t offset_el;
		uint32_t size_el;
		uint32_t oob_alpha;
	} utb_raw;
	memcpy(&utb_raw, db_map + 512, sizeof(utb_raw));
	if (utb_raw.index == 0u || utb_raw.size_el != 4096u / 4u) {
		fprintf(stderr,
		        "edb_gart=%d uniform texel descriptor index=%u size_el=%u, want "
		        "index!=0 size_el=1024\n",
		        edb_gart, utb_raw.index, utb_raw.size_el);
		failed = 1;
	}
	*texel_index_out = utb_raw.index;

	/* Verify VkPipelineCache non-collision between classic and descriptor-buffer layouts with
	 * identical bindings, and compile a real EXT_descriptor_buffer compute pipeline. */
	const VkDescriptorSetLayoutBinding cmp_bindings[3] = {
		{.binding = 0,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
		{.binding = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
		{.binding = 2,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
	};
	VkDescriptorSetLayout classic_dsl = VK_NULL_HANDLE, edb_dsl = VK_NULL_HANDLE;
	assert(fx.CreateDescriptorSetLayout(
		       fx.dev,
		       &(VkDescriptorSetLayoutCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			       .bindingCount = 3,
			       .pBindings = cmp_bindings},
		       NULL, &classic_dsl) == VK_SUCCESS);
	assert(fx.CreateDescriptorSetLayout(
		       fx.dev,
		       &(VkDescriptorSetLayoutCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			       .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
			       .bindingCount = 3,
			       .pBindings = cmp_bindings},
		       NULL, &edb_dsl) == VK_SUCCESS);
	VkPipelineLayout classic_pl = VK_NULL_HANDLE, edb_pl = VK_NULL_HANDLE;
	assert(fx.CreatePipelineLayout(
		       fx.dev,
		       &(VkPipelineLayoutCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			       .setLayoutCount = 1,
			       .pSetLayouts = &classic_dsl},
		       NULL, &classic_pl) == VK_SUCCESS);
	assert(fx.CreatePipelineLayout(
		       fx.dev,
		       &(VkPipelineLayoutCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			       .setLayoutCount = 1,
			       .pSetLayouts = &edb_dsl},
		       NULL, &edb_pl) == VK_SUCCESS);
	VkShaderModule edb_sm = VK_NULL_HANDLE;
	assert(fx.CreateShaderModule(fx.dev,
	                             &(VkShaderModuleCreateInfo){
					     .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
					     .codeSize = sizeof(edb_ssbo_read_comp_spv),
					     .pCode = edb_ssbo_read_comp_spv},
	                             NULL, &edb_sm) == VK_SUCCESS);
	VkPipelineCache pcache = VK_NULL_HANDLE;
	assert(create_pcache(fx.dev,
	                     &(VkPipelineCacheCreateInfo){
				     .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO},
	                     NULL, &pcache) == VK_SUCCESS);

	VkPipeline classic_pipe = VK_NULL_HANDLE, edb_pipe = VK_NULL_HANDLE,
		   edb_pipe_miss = VK_NULL_HANDLE, edb_pipe_hit = VK_NULL_HANDLE;
	VkComputePipelineCreateInfo cpci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = edb_sm,
	                  .pName = "main"},
		.layout = classic_pl,
	};
	assert(fx.CreateComputePipelines(fx.dev, pcache, 1, &cpci, NULL, &classic_pipe) ==
	       VK_SUCCESS);

	cpci.layout = edb_pl;
	cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
	             VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
	const VkResult miss_rc =
		fx.CreateComputePipelines(fx.dev, pcache, 1, &cpci, NULL, &edb_pipe_miss);
	if (miss_rc != VK_PIPELINE_COMPILE_REQUIRED || edb_pipe_miss != VK_NULL_HANDLE) {
		fprintf(stderr,
		        "edb_gart=%d VkPipelineCache collided between classic and descriptor-"
		        "buffer layouts: rc=%d pipe=%p\n",
		        edb_gart, (int)miss_rc, (void *)edb_pipe_miss);
		if (edb_pipe_miss != VK_NULL_HANDLE)
			fx.DestroyPipeline(fx.dev, edb_pipe_miss, NULL);
		failed = 1;
	}

	cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
	assert(fx.CreateComputePipelines(fx.dev, pcache, 1, &cpci, NULL, &edb_pipe) == VK_SUCCESS);

	cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT |
	             VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
	const VkResult hit_rc =
		fx.CreateComputePipelines(fx.dev, pcache, 1, &cpci, NULL, &edb_pipe_hit);
	if (hit_rc != VK_SUCCESS || edb_pipe_hit == VK_NULL_HANDLE) {
		fprintf(stderr,
		        "edb_gart=%d expected VkPipelineCache hit for EDB pipeline: rc=%d\n",
		        edb_gart, (int)hit_rc);
		failed = 1;
	}
	if (edb_pipe_hit != VK_NULL_HANDLE)
		fx.DestroyPipeline(fx.dev, edb_pipe_hit, NULL);

	/* Populate a descriptor set at db_map + 1024 for edb_pipe (using db_va + 4096 as the
	 * writable output SSBO so we do not add any extra mirrored-data coverage). */
	const VkDeviceSize set_base = 1024u;
	VkDeviceSize bind_off[3] = {0, 0, 0};
	for (uint32_t b = 0; b < 3; b++)
		get_bind_off(fx.dev, edb_dsl, b, &bind_off[b]);
	const VkDescriptorAddressInfoEXT out_ai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
		.address = db_va + 4096u,
		.range = 4096u,
	};
	const VkDescriptorGetInfoEXT out_gi = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
		.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.data.pStorageBuffer = &out_ai,
	};
	get_desc(fx.dev, &gi[0], db_props.uniformBufferDescriptorSize,
	         db_map + set_base + bind_off[0]);
	get_desc(fx.dev, &gi[1], db_props.storageBufferDescriptorSize,
	         db_map + set_base + bind_off[1]);
	get_desc(fx.dev, &out_gi, db_props.storageBufferDescriptorSize,
	         db_map + set_base + bind_off[2]);

	dirty_pages(data_map, WR_CHUNK_BYTES, 1);
	dirty_pages(db_map, db_sz, 2);
	VkCommandBuffer cb;
	wr_cbs(&fx, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1, &cb);
	wr_begin(&fx, cb, false);
	fx.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, edb_pipe);
	bind_db(cb, 1,
	        &(VkDescriptorBufferBindingInfoEXT){
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
			.address = db_va,
			.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT});
	const uint32_t buf_idx = 0;
	set_db_offs(cb, VK_PIPELINE_BIND_POINT_COMPUTE, edb_pl, 0, 1, &buf_idx, &set_base);
	fx.CmdDispatch(cb, 1, 1, 1);
	assert(fx.EndCommandBuffer(cb) == VK_SUCCESS);

	captured_push_nwords = 0;
	atomic_store(&capture_push_words_enabled, true);
	assert(wr_run(&fx, 0, &cb, 1));
	atomic_store(&capture_push_words_enabled, false);

	/* Primary CB begin on bar_size_B == 0 must emit SM GLOBAL_DATA|CONSTANT and
	 * TEXTURE_DATA_CACHE invalidations on both Compute and 3D engines. */
	bool saw_comp_sh = false, saw_comp_tex = false;
	bool saw_3d_sh = false, saw_3d_tex = false;
	for (uint32_t wi = 0; wi < captured_push_nwords;) {
		const uint32_t hdr = captured_push_words[wi];
		const uint32_t sec_op = (hdr >> 29) & 0x7u;
		const uint32_t cnt_or_data = (hdr >> 16) & 0x1fffu;
		const uint32_t subc = (hdr >> 13) & 0x7u;
		const uint32_t mthd = (hdr & 0xfffu) << 2;
		uint32_t step = 1u;
		if (sec_op == 1u || sec_op == 3u || sec_op == 5u)
			step += cnt_or_data;
		if (sec_op == 4u) {
			if (subc == 1u && mthd == 0x1698u && (cnt_or_data & 0x1010u) == 0x1010u)
				saw_comp_sh = true;
			if (subc == 1u && mthd == 0x1288u)
				saw_comp_tex = true;
			if (subc == 0u && mthd == 0x0da4u && (cnt_or_data & 0x1010u) == 0x1010u)
				saw_3d_sh = true;
			if (subc == 0u && mthd == 0x1288u)
				saw_3d_tex = true;
		}
		wi += step;
	}
	if (!saw_comp_sh || !saw_comp_tex || !saw_3d_sh || !saw_3d_tex) {
		fprintf(stderr,
		        "edb_gart=%d missing primary CB SM cache invalidation: comp_sh=%d "
		        "comp_tex=%d 3d_sh=%d 3d_tex=%d\n",
		        edb_gart, saw_comp_sh, saw_comp_tex, saw_3d_sh, saw_3d_tex);
		failed = 1;
	}

	const bool cov_db = captured_mirror_covers(db_va);
	bool cov[3];
	for (int i = 0; i < 3; i++)
		cov[i] = captured_mirror_covers(fx.va + offs[i]);
	if (!cov_db || cov[0] != !edb_gart || cov[1] != !edb_gart || cov[2] != !edb_gart) {
		fprintf(stderr,
		        "edb_gart=%d mirror coverage db=%d ubo=%d ssbo=%d texel=%d, want db=1 "
		        "others=%d\n",
		        edb_gart, cov_db, cov[0], cov[1], cov[2], !edb_gart);
		failed = 1;
	}

	fx.DestroyPipeline(fx.dev, edb_pipe, NULL);
	fx.DestroyPipeline(fx.dev, classic_pipe, NULL);
	destroy_pcache(fx.dev, pcache, NULL);
	fx.DestroyShaderModule(fx.dev, edb_sm, NULL);
	fx.DestroyPipelineLayout(fx.dev, edb_pl, NULL);
	fx.DestroyPipelineLayout(fx.dev, classic_pl, NULL);
	fx.DestroyDescriptorSetLayout(fx.dev, edb_dsl, NULL);
	fx.DestroyDescriptorSetLayout(fx.dev, classic_dsl, NULL);
	fx.DestroyBuffer(fx.dev, db_buf, NULL);
	fx.FreeMemory(fx.dev, db_mem, NULL);
	failed |= wrfx_close(&fx);
	return failed;
}

static int test_edb_gart_descriptors(PFN_vkGetInstanceProcAddr gipa)
{
	const char *saved_edb = getenv("NVK_MACNV_MIRROR_EDB");
	char *saved_edb_copy = saved_edb ? strdup(saved_edb) : NULL;
	const char *saved_gart = getenv("NVK_MACNV_EDB_GART");
	char *saved_gart_copy = saved_gart ? strdup(saved_gart) : NULL;
	const char *saved_cache = getenv("MESA_SHADER_CACHE_DISABLE");
	char *saved_cache_copy = saved_cache ? strdup(saved_cache) : NULL;

	uint8_t uuid_gart[VK_UUID_SIZE] = {0}, uuid_mirror[VK_UUID_SIZE] = {0};
	uint32_t texel_idx_gart = 0, texel_idx_mirror = 0;
	uint64_t va_gart = 0, va_mirror = 0;

	/* Disable the persistent disk cache so VkPipelineCache non-collision checks are
	 * deterministic across repeated offline test runs. */
	setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);
	setenv("NVK_MACNV_MIRROR_EDB", "1", 1);
	unsetenv("NVK_MACNV_EDB_GART");
	int failed = check_edb_gart_mode(gipa, true, uuid_gart, &texel_idx_gart, &va_gart);

	setenv("NVK_MACNV_EDB_GART", "0", 1);
	failed |= check_edb_gart_mode(gipa, false, uuid_mirror, &texel_idx_mirror, &va_mirror);

	if (memcmp(uuid_gart, uuid_mirror, VK_UUID_SIZE) == 0) {
		fprintf(stderr,
		        "pipelineCacheUUID identical across NVK_MACNV_EDB_GART default and 0\n");
		failed = 1;
	}
	if (texel_idx_gart == texel_idx_mirror ||
	    (va_gart == va_mirror && texel_idx_mirror != texel_idx_gart + 32u)) {
		fprintf(stderr,
		        "uniform texel TIC index did not shift to mirror chunk: gart=%u "
		        "mirror=%u (va_gart=%#llx va_mirror=%#llx)\n",
		        texel_idx_gart, texel_idx_mirror, (unsigned long long)va_gart,
		        (unsigned long long)va_mirror);
		failed = 1;
	}

	if (saved_edb_copy) {
		setenv("NVK_MACNV_MIRROR_EDB", saved_edb_copy, 1);
		free(saved_edb_copy);
	} else {
		unsetenv("NVK_MACNV_MIRROR_EDB");
	}
	if (saved_gart_copy) {
		setenv("NVK_MACNV_EDB_GART", saved_gart_copy, 1);
		free(saved_gart_copy);
	} else {
		unsetenv("NVK_MACNV_EDB_GART");
	}
	if (saved_cache_copy) {
		setenv("MESA_SHADER_CACHE_DISABLE", saved_cache_copy, 1);
		free(saved_cache_copy);
	} else {
		unsetenv("MESA_SHADER_CACHE_DISABLE");
	}
	printf("EXT_descriptor_buffer GART descriptors offline: %s\n", failed ? "FAIL" : "PASS");
	return failed;
}

/* Verify 16 MiB pitch VRAM chunk suballocation:
 * 1. Repeated 64 KiB DEVICE_LOCAL allocations/frees share a single pre-mapped 16 MiB VRAM chunk
 *    with zero per-allocation VK_BO_ALLOC / map_vram / unmap RPCs.
 * 2. Large (> 1 MiB, including 2 MiB huge-page aligned) DEVICE_LOCAL allocations stay dedicated
 *    and free immediately on vkFreeMemory.
 * 3. OPAQUE_FD exportable 64 KiB DEVICE_LOCAL allocations bypass suballocation so export succeeds. */
static int test_vram_chunk_suballoc_and_dedicated_paths(PFN_vkGetInstanceProcAddr gipa)
{
	struct wrfx fx;
	int failed = 0;

	atomic_store(&vram_inject_err, 0);
	atomic_store(&vram_inject_hits, 0);
	wrfx_open(gipa, &(struct wrfx_opts){.vram_inject = true}, &fx);
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(fx.inst, "vkGetDeviceProcAddr");
	PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)gdpa(fx.dev, "vkAllocateMemory");
	PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)gdpa(fx.dev, "vkFreeMemory");
	assert(gdpa && alloc_mem && free_mem);

	/* Warm one 64 KiB alloc so the 16 MiB pitch VRAM chunk exists, then run 64 alloc+free
	 * cycles and assert 0 additional VRAM BOs and 0 map_vram/unmap RPCs. */
	VkMemoryAllocateInfo mai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = 65536u,
		.memoryTypeIndex = 0u, /* DEVICE_LOCAL */
	};
	VkDeviceMemory warm = VK_NULL_HANDLE;
	if (alloc_mem(fx.dev, &mai, NULL, &warm) != VK_SUCCESS) {
		fprintf(stderr, "vram chunk suballoc: warm alloc failed\n");
		failed = 1;
	}
	free_mem(fx.dev, warm, NULL);

	const int vram_before = g_mvk.live_vram;
	g_mvk.nlog = 0;
	for (int i = 0; i < 64; i++) {
		VkDeviceMemory m = VK_NULL_HANDLE;
		if (alloc_mem(fx.dev, &mai, NULL, &m) != VK_SUCCESS) {
			fprintf(stderr, "vram chunk suballoc: iter %d alloc failed\n", i);
			failed = 1;
			break;
		}
		free_mem(fx.dev, m, NULL);
	}
	const int map_calls = mvk_count("map_vram");
	const int unmap_calls = mvk_count("unmap");
	if (g_mvk.live_vram != vram_before || map_calls != 0 || unmap_calls != 0) {
		fprintf(stderr,
		        "vram chunk suballoc: expected 0 churn (vram %d->%d map=%d unmap=%d)\n",
		        vram_before, g_mvk.live_vram, map_calls, unmap_calls);
		failed = 1;
	}

	/* Suballocation threshold boundary: exactly 1 MiB suballocates from the chunk (no new
	 * VRAM BO); 1 MiB + 64 KiB is dedicated and frees immediately. */
	VkMemoryAllocateInfo edge_mai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = 1ull << 20,
		.memoryTypeIndex = 0u,
	};
	VkDeviceMemory edge = VK_NULL_HANDLE;
	if (alloc_mem(fx.dev, &edge_mai, NULL, &edge) != VK_SUCCESS) {
		fprintf(stderr, "vram chunk suballoc: 1 MiB alloc failed\n");
		failed = 1;
	} else {
		if (g_mvk.live_vram != vram_before) {
			fprintf(stderr,
			        "vram chunk suballoc: 1 MiB must suballocate (vram %d->%d)\n",
			        vram_before, g_mvk.live_vram);
			failed = 1;
		}
		free_mem(fx.dev, edge, NULL);
	}
	edge_mai.allocationSize = (1ull << 20) + 65536u;
	if (alloc_mem(fx.dev, &edge_mai, NULL, &edge) != VK_SUCCESS) {
		fprintf(stderr, "vram chunk suballoc: 1 MiB + 64 KiB alloc failed\n");
		failed = 1;
	} else {
		if (g_mvk.live_vram != vram_before + 1) {
			fprintf(stderr,
			        "vram chunk suballoc: 1 MiB + 64 KiB must be dedicated (%d->%d)\n",
			        vram_before, g_mvk.live_vram);
			failed = 1;
		}
		free_mem(fx.dev, edge, NULL);
		if (g_mvk.live_vram != vram_before) {
			fprintf(stderr,
			        "vram chunk suballoc: 1 MiB + 64 KiB must free immediately (%d vs "
			        "%d)\n",
			        g_mvk.live_vram, vram_before);
			failed = 1;
		}
	}

	/* >= 2 MiB DEVICE_LOCAL allocations must stay dedicated (preserving 2 MiB VA alignment)
	 * and reclaim immediately on vkFreeMemory. */
	const VkMemoryAllocateFlagsInfo big_flags = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	VkMemoryAllocateInfo big_mai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &big_flags,
		.allocationSize = 2ull << 20,
		.memoryTypeIndex = 0u,
	};
	VkDeviceMemory big = VK_NULL_HANDLE;
	if (alloc_mem(fx.dev, &big_mai, NULL, &big) != VK_SUCCESS) {
		fprintf(stderr, "vram chunk suballoc: 2 MiB alloc failed\n");
		failed = 1;
	} else {
		if (g_mvk.live_vram != vram_before + 1) {
			fprintf(stderr,
			        "vram chunk suballoc: 2 MiB should allocate dedicated BO "
			        "(%d->%d)\n",
			        vram_before, g_mvk.live_vram);
			failed = 1;
		}
		const VkBufferCreateInfo big_bci = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = 2ull << 20,
			.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
		                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		};
		VkBuffer big_buf = VK_NULL_HANDLE;
		assert(fx.CreateBuffer(fx.dev, &big_bci, NULL, &big_buf) == VK_SUCCESS);
		assert(fx.BindBufferMemory(fx.dev, big_buf, big, 0) == VK_SUCCESS);
		const VkBufferDeviceAddressInfo big_bdai = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
			.buffer = big_buf,
		};
		const VkDeviceAddress big_va = fx.GetBufferDeviceAddress(fx.dev, &big_bdai);
		if (big_va == 0 || (big_va & ((2ull << 20) - 1)) != 0) {
			fprintf(stderr,
			        "vram chunk suballoc: 2 MiB VA %#llx is not 2 MiB aligned\n",
			        (unsigned long long)big_va);
			failed = 1;
		}
		fx.DestroyBuffer(fx.dev, big_buf, NULL);
		free_mem(fx.dev, big, NULL);
		if (g_mvk.live_vram != vram_before) {
			fprintf(stderr,
			        "vram chunk suballoc: 2 MiB should free immediately (%d vs %d)\n",
			        g_mvk.live_vram, vram_before);
			failed = 1;
		}
	}

	/* Exportable (OPAQUE_FD) 64 KiB DEVICE_LOCAL allocation must stay dedicated (allocates its
	 * own VRAM BO and frees it immediately on vkFreeMemory). */
	VkExportMemoryAllocateInfo emai = {
		.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
	};
	VkMemoryAllocateInfo exp_mai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &emai,
		.allocationSize = 65536u,
		.memoryTypeIndex = 0u,
	};
	VkDeviceMemory exp = VK_NULL_HANDLE;
	if (alloc_mem(fx.dev, &exp_mai, NULL, &exp) != VK_SUCCESS) {
		fprintf(stderr, "vram chunk suballoc: exportable alloc failed\n");
		failed = 1;
	} else {
		if (g_mvk.live_vram != vram_before + 1) {
			fprintf(stderr,
			        "vram chunk suballoc: exportable 64 KiB must be dedicated "
			        "(%d->%d)\n",
			        vram_before, g_mvk.live_vram);
			failed = 1;
		}
		free_mem(fx.dev, exp, NULL);
		if (g_mvk.live_vram != vram_before) {
			fprintf(stderr,
			        "vram chunk suballoc: exportable 64 KiB must free immediately "
			        "(%d)\n",
			        g_mvk.live_vram);
			failed = 1;
		}
	}

	/* Boundary hysteresis: fill the first pitch chunk with 64 KiB allocations until a second
	 * chunk is created, then free/re-allocate the lone user of the second chunk. The spare
	 * empty chunk must stay retained (no VRAM BO create/destroy or map/unmap RPCs). */
	enum { FILL_MAX = 512 };
	VkDeviceMemory fill[FILL_MAX];
	int nfill = 0;
	const int vram_pre_fill = g_mvk.live_vram;
	while (nfill < FILL_MAX && g_mvk.live_vram == vram_pre_fill) {
		if (alloc_mem(fx.dev, &mai, NULL, &fill[nfill]) != VK_SUCCESS) {
			fprintf(stderr, "vram chunk suballoc: fill alloc %d failed\n", nfill);
			failed = 1;
			break;
		}
		nfill++;
	}
	if (g_mvk.live_vram != vram_pre_fill + 1) {
		fprintf(stderr,
		        "vram chunk suballoc: expected a second chunk after %d allocs (%d->%d)\n",
		        nfill, vram_pre_fill, g_mvk.live_vram);
		failed = 1;
	} else {
		const int vram_two_chunks = g_mvk.live_vram;
		g_mvk.nlog = 0;
		for (int i = 0; i < 16; i++) {
			free_mem(fx.dev, fill[nfill - 1], NULL);
			if (alloc_mem(fx.dev, &mai, NULL, &fill[nfill - 1]) != VK_SUCCESS) {
				fprintf(stderr, "vram chunk suballoc: boundary realloc %d failed\n",
				        i);
				failed = 1;
				nfill--;
				break;
			}
		}
		if (g_mvk.live_vram != vram_two_chunks || mvk_count("map_vram") != 0 ||
		    mvk_count("unmap") != 0 || mvk_count("vram_free") != 0) {
			fprintf(stderr,
			        "vram chunk suballoc: boundary churn (vram %d->%d map=%d unmap=%d "
			        "free=%d)\n",
			        vram_two_chunks, g_mvk.live_vram, mvk_count("map_vram"),
			        mvk_count("unmap"), mvk_count("vram_free"));
			failed = 1;
		}
	}
	for (int i = 0; i < nfill; i++)
		free_mem(fx.dev, fill[i], NULL);

	/* Chunk allocation fails with -ENOMEM: NVK reclaims idle chunks and otherwise falls back
	 * to a dedicated 64 KiB VRAM BO, so every allocation still succeeds. */
	atomic_store(&vram_inject_hits, 0);
	atomic_store(&vram_inject_err, MACNV_LX_ENOMEM);
	const int vram_pre_oom = g_mvk.live_vram;
	nfill = 0;
	/* 20 x 1 MiB exceeds the free space left in the (at most two) existing chunks only when
	 * a new chunk is needed; keep going until the injection has been hit. */
	while (nfill < 64 && atomic_load(&vram_inject_hits) == 0) {
		VkMemoryAllocateInfo oom_mai = mai;
		oom_mai.allocationSize = 1ull << 20;
		if (alloc_mem(fx.dev, &oom_mai, NULL, &fill[nfill]) != VK_SUCCESS) {
			fprintf(stderr, "vram chunk suballoc: ENOMEM fallback alloc %d failed\n",
			        nfill);
			failed = 1;
			break;
		}
		nfill++;
	}
	if (atomic_load(&vram_inject_hits) == 0) {
		fprintf(stderr,
		        "vram chunk suballoc: ENOMEM injection never reached chunk alloc\n");
		failed = 1;
	} else if (g_mvk.live_vram != vram_pre_oom + 1) {
		fprintf(stderr,
		        "vram chunk suballoc: ENOMEM chunk alloc should fall back to one dedicated "
		        "BO (%d->%d)\n",
		        vram_pre_oom, g_mvk.live_vram);
		failed = 1;
	}
	for (int i = 0; i < nfill; i++)
		free_mem(fx.dev, fill[i], NULL);
	nfill = 0;

	/* A non-ENOMEM daemon error (-EIO) must surface to the caller with no dedicated-BO
	 * fallback. */
	atomic_store(&vram_inject_hits, 0);
	atomic_store(&vram_inject_err, MACNV_LX_EIO);
	const int vram_pre_eio = g_mvk.live_vram;
	VkResult eio_rc = VK_SUCCESS;
	while (nfill < 64 && eio_rc == VK_SUCCESS) {
		VkMemoryAllocateInfo eio_mai = mai;
		eio_mai.allocationSize = 1ull << 20;
		eio_rc = alloc_mem(fx.dev, &eio_mai, NULL, &fill[nfill]);
		if (eio_rc == VK_SUCCESS)
			nfill++;
	}
	if (eio_rc == VK_SUCCESS || atomic_load(&vram_inject_hits) == 0) {
		fprintf(stderr, "vram chunk suballoc: EIO chunk alloc must fail (rc=%d hits=%d)\n",
		        (int)eio_rc, atomic_load(&vram_inject_hits));
		failed = 1;
	} else if (g_mvk.live_vram != vram_pre_eio) {
		fprintf(stderr,
		        "vram chunk suballoc: EIO must not fall back to a dedicated BO (%d->%d)\n",
		        vram_pre_eio, g_mvk.live_vram);
		failed = 1;
	}
	atomic_store(&vram_inject_err, 0);
	for (int i = 0; i < nfill; i++)
		free_mem(fx.dev, fill[i], NULL);

	failed |= wrfx_close(&fx);
	printf("pitch VRAM 16 MiB chunk suballocation offline: %s\n", failed ? "FAIL" : "PASS");
	return failed;
}

/* Verify isolated RO mirrored chunks for VkDescriptorPool, NVK_MACNV_MIRROR_DESC_POOL=0 opt-out,
 * and per-slot bounding-span coalescing when scattered runs exceed max_ranges (128). */
static int test_mirrored_descriptor_pools_and_span_coalescing(PFN_vkGetInstanceProcAddr gipa)
{
	int failed = 0;
	const char *saved_dp = getenv("NVK_MACNV_MIRROR_DESC_POOL");
	char *saved_dp_copy = saved_dp ? strdup(saved_dp) : NULL;

	/* 1. Opt-out: NVK_MACNV_MIRROR_DESC_POOL=0 leaves VkDescriptorPool in unmirrored GART
	 *    (live_vram == 2: 1 pitch VRAM chunk for TIC/TSC/zero_page + 1 mirrored chunk for
	 *    fx.mem; creating an extra descriptor pool allocates no mirrored VRAM shadow). */
	setenv("NVK_MACNV_MIRROR_DESC_POOL", "0", 1);
	struct wrfx fx_off = {0};
	assert(wrfx_open(gipa, &(struct wrfx_opts){0}, &fx_off) == 0);
	const int vram_off_before = g_mvk.live_vram;
	const VkDescriptorPoolSize dps_off = {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	                                      .descriptorCount = 16};
	VkDescriptorPool dp_off = VK_NULL_HANDLE;
	assert(fx_off.CreateDescriptorPool(
		       fx_off.dev,
		       &(VkDescriptorPoolCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			       .maxSets = 8,
			       .poolSizeCount = 1,
			       .pPoolSizes = &dps_off},
		       NULL, &dp_off) == VK_SUCCESS);
	if (g_mvk.live_vram != vram_off_before) {
		fprintf(stderr, "NVK_MACNV_MIRROR_DESC_POOL=0 allocated mirrored VRAM (%d->%d)\n",
		        vram_off_before, g_mvk.live_vram);
		failed = 1;
	}
	fx_off.DestroyDescriptorPool(fx_off.dev, dp_off, NULL);
	failed |= wrfx_close(&fx_off);

	/* 2. Default ON: fx.mem (app mirrored chunk) and fx.dp (RO mirrored chunk) occupy
	 *    distinct chunks, and >128 scattered 128 KiB runs across 3 chunks coalesce into 3
	 *    bounding spans without falling back to full-VM scan. */
	unsetenv("NVK_MACNV_MIRROR_DESC_POOL");
	struct wrfx fx = {0};
	assert(wrfx_open(gipa, &(struct wrfx_opts){0}, &fx) == 0);
	if (g_mvk.live_vram < 3) {
		fprintf(stderr,
		        "Expected >=3 live VRAM BOs (pitch VRAM + app mirror + RO desc pool), "
		        "got %d\n",
		        g_mvk.live_vram);
		failed = 1;
	}

	const VkMemoryAllocateFlagsInfo bda_fl = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
		.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
	};
	const VkMemoryAllocateInfo mai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.pNext = &bda_fl,
		.allocationSize = 16ull << 20,
		.memoryTypeIndex = 1,
	};
	const VkBufferCreateInfo bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 16ull << 20,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
	                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
	                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	VkDeviceMemory mems[4] = {0};
	VkBuffer bufs[4] = {0};
	uint64_t vas[4] = {0};
	PFN_vkGetDeviceProcAddr gdpa =
		(PFN_vkGetDeviceProcAddr)gipa(fx.inst, "vkGetDeviceProcAddr");
	assert(gdpa);
	PFN_vkMapMemory map_mem = (PFN_vkMapMemory)gdpa(fx.dev, "vkMapMemory");
	PFN_vkUnmapMemory unmap_mem = (PFN_vkUnmapMemory)gdpa(fx.dev, "vkUnmapMemory");
	PFN_vkCmdBindVertexBuffers2 cmd_bind_vb2 =
		(PFN_vkCmdBindVertexBuffers2)gdpa(fx.dev, "vkCmdBindVertexBuffers2");
	PFN_vkCreateEvent create_event = (PFN_vkCreateEvent)gdpa(fx.dev, "vkCreateEvent");
	PFN_vkDestroyEvent destroy_event = (PFN_vkDestroyEvent)gdpa(fx.dev, "vkDestroyEvent");
	PFN_vkSetEvent set_event = (PFN_vkSetEvent)gdpa(fx.dev, "vkSetEvent");
	PFN_vkCmdWaitEvents2 cmd_wait_events2 =
		(PFN_vkCmdWaitEvents2)gdpa(fx.dev, "vkCmdWaitEvents2");
	assert(map_mem && unmap_mem && cmd_bind_vb2 && create_event && destroy_event && set_event &&
	       cmd_wait_events2);
	for (uint32_t i = 0; i < 4; i++) {
		assert(fx.AllocateMemory(fx.dev, &mai, NULL, &mems[i]) == VK_SUCCESS);
		assert(fx.CreateBuffer(fx.dev, &bci, NULL, &bufs[i]) == VK_SUCCESS);
		assert(fx.BindBufferMemory(fx.dev, bufs[i], mems[i], 0) == VK_SUCCESS);
		vas[i] = fx.GetBufferDeviceAddress(
			fx.dev, &(VkBufferDeviceAddressInfo){
					.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
					.buffer = bufs[i]});
		assert(vas[i] >= MACNV_VK_MIRROR_VA_START && vas[i] < MACNV_VK_MIRROR_VA_END);
		void *m = NULL;
		assert(map_mem(fx.dev, mems[i], 0, 16ull << 20, 0, &m) == VK_SUCCESS);
		memset(m, (int)(0x31u + i), 4096);
		memset((uint8_t *)m + 98ull * (128ull << 10), (int)(0x41u + i), 4096);
		unmap_mem(fx.dev, mems[i]);
	}

	VkCommandBuffer cbs[7] = {0};
	assert(fx.AllocateCommandBuffers(
		       fx.dev,
		       &(VkCommandBufferAllocateInfo){
			       .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			       .commandPool = fx.cp,
			       .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			       .commandBufferCount = 7},
		       cbs) == VK_SUCCESS);
	const VkCommandBufferBeginInfo cbbi = {.sType =
	                                               VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

	/* Mark 50 alternating 128 KiB blocks (even indices 0, 2, ..., 98) in each of
	 * bufs[0..2] -> 150 disjoint runs (> 128 max_ranges), coalescing cleanly to 3 spans. */
	assert(fx.BeginCommandBuffer(cbs[1], &cbbi) == VK_SUCCESS);
	for (uint32_t i = 0; i < 3; i++) {
		for (uint32_t b = 0; b < 50; b++) {
			const VkDeviceSize off = (VkDeviceSize)(b * 2u) * (128ull << 10);
			const VkDeviceSize sz = 4096;
			cmd_bind_vb2(cbs[1], 0, 1, &bufs[i], &off, &sz, NULL);
		}
	}
	fx.CmdBindPipeline(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, fx.pipe);
	fx.CmdDispatch(cbs[1], 1, 1, 1);
	assert(fx.EndCommandBuffer(cbs[1]) == VK_SUCCESS);

	struct macnvd_vk_mirror_stats st0 = {0}, st1 = {0};
	macnvd_vk_get_mirror_stats(fx.vk, &st0);
	atomic_store(&last_mirror_copy_count, 0);
	assert(wr_run(&fx, 0, &cbs[1], 1));
	macnvd_vk_get_mirror_stats(fx.vk, &st1);

	if (st1.diff_full_vm_scans != st0.diff_full_vm_scans ||
	    st1.diff_ranged_scans != st0.diff_ranged_scans + 1u ||
	    st1.overflow_whole_scans != st0.overflow_whole_scans) {
		fprintf(stderr,
		        "span coalescing failed: full_vm=%llu->%llu ranged=%llu->%llu "
		        "ovf=%llu->%llu\n",
		        (unsigned long long)st0.diff_full_vm_scans,
		        (unsigned long long)st1.diff_full_vm_scans,
		        (unsigned long long)st0.diff_ranged_scans,
		        (unsigned long long)st1.diff_ranged_scans,
		        (unsigned long long)st0.overflow_whole_scans,
		        (unsigned long long)st1.overflow_whole_scans);
		failed = 1;
	}
	for (uint32_t i = 0; i < 3; i++) {
		if (!captured_mirror_covers(vas[i]) ||
		    !captured_mirror_covers(vas[i] + 98ull * (128ull << 10))) {
			fprintf(stderr, "span coalescing missed slot %u bounds\n", i);
			failed = 1;
		}
	}
	if (captured_mirror_covers(vas[3])) {
		fprintf(stderr, "span coalescing unexpectedly covered untouched slot 3\n");
		failed = 1;
	}

	for (uint32_t i = 0; i < 4; i++) {
		fx.DestroyBuffer(fx.dev, bufs[i], NULL);
		fx.FreeMemory(fx.dev, mems[i], NULL);
	}

	/* 3. M1 & M2: Create a dedicated RO descriptor pool + VRAM-backed VkDescriptorSet,
	 *    run a HOST_WRITE vkCmdWaitEvents2 mirror sync (which also arms mirror_dirty_gen),
	 *    verify whole-chunk NV90B5 DMA copies exclude ro_mirrored_chunks, then verify a
	 *    VRAM-only dispatch binding the classic VkDescriptorSet skips MIRROR_DRAIN while
	 *    keeping mirror_dirty_gen armed for the next app-mirror submit. */
	const VkDescriptorPoolSize vram_dps = {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	                                       .descriptorCount = 1};
	VkDescriptorPool vram_dp = VK_NULL_HANDLE;
	assert(fx.CreateDescriptorPool(
		       fx.dev,
		       &(VkDescriptorPoolCreateInfo){
			       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			       .maxSets = 1,
			       .poolSizeCount = 1,
			       .pPoolSizes = &vram_dps},
		       NULL, &vram_dp) == VK_SUCCESS);
	VkDescriptorSet vram_set = VK_NULL_HANDLE;
	assert(fx.AllocateDescriptorSets(
		       fx.dev,
		       &(VkDescriptorSetAllocateInfo){
			       .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			       .descriptorPool = vram_dp,
			       .descriptorSetCount = 1,
			       .pSetLayouts = &fx.dsl},
		       &vram_set) == VK_SUCCESS);
	const VkDescriptorBufferInfo vram_bi = {.buffer = fx.vbuf, .offset = 0, .range = 4096};
	const VkWriteDescriptorSet vram_ws = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = vram_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &vram_bi,
	};
	fx.UpdateDescriptorSets(fx.dev, 1, &vram_ws, 0, NULL);

	VkEvent m1_ev = VK_NULL_HANDLE;
	assert(create_event(fx.dev,
	                    &(VkEventCreateInfo){.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO},
	                    NULL, &m1_ev) == VK_SUCCESS);
	assert(set_event(fx.dev, m1_ev) == VK_SUCCESS);

	assert(fx.BeginCommandBuffer(cbs[4], &cbbi) == VK_SUCCESS);
	const VkMemoryBarrier2 m1_b = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
		.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
		.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
	};
	const VkDependencyInfo m1_dep = {
		.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
		.memoryBarrierCount = 1,
		.pMemoryBarriers = &m1_b,
	};
	cmd_wait_events2(cbs[4], 1, &m1_ev, &m1_dep);
	assert(fx.EndCommandBuffer(cbs[4]) == VK_SUCCESS);

	assert(fx.BeginCommandBuffer(cbs[5], &cbbi) == VK_SUCCESS);
	fx.CmdBindPipeline(cbs[5], VK_PIPELINE_BIND_POINT_COMPUTE, fx.pipe);
	fx.CmdBindDescriptorSets(cbs[5], VK_PIPELINE_BIND_POINT_COMPUTE, fx.pl, 0, 1, &vram_set, 0,
	                         NULL);
	fx.CmdDispatch(cbs[5], 1, 1, 1);
	assert(fx.EndCommandBuffer(cbs[5]) == VK_SUCCESS);

	assert(fx.BeginCommandBuffer(cbs[6], &cbbi) == VK_SUCCESS);
	fx.CmdBindPipeline(cbs[6], VK_PIPELINE_BIND_POINT_COMPUTE, fx.pipe);
	fx.CmdBindDescriptorSets(cbs[6], VK_PIPELINE_BIND_POINT_COMPUTE, fx.pl, 0, 1, &fx.set, 0,
	                         NULL);
	fx.CmdDispatch(cbs[6], 1, 1, 1);
	assert(fx.EndCommandBuffer(cbs[6]) == VK_SUCCESS);

	captured_push_nwords = 0;
	atomic_store(&capture_push_words_enabled, true);
	assert(wr_run(&fx, 0, &cbs[4], 1));
	atomic_store(&capture_push_words_enabled, false);
	destroy_event(fx.dev, m1_ev, NULL);

	uint32_t whole_chunk_copies = 0;
	bool covered_fx_chunk = false;
	for (uint32_t wi = 0; wi < captured_push_nwords;) {
		const uint32_t hdr = captured_push_words[wi];
		const uint32_t sec_op = (hdr >> 29) & 0x7u;
		const uint32_t cnt_or_data = (hdr >> 16) & 0x1fffu;
		const uint32_t subc = (hdr >> 13) & 0x7u;
		const uint32_t mthd = (hdr & 0xfffu) << 2;
		uint32_t step = 1u;
		if (sec_op == 1u || sec_op == 3u || sec_op == 5u)
			step += cnt_or_data;
		if (sec_op == 1u && subc == 4u && mthd == 0x0400u && cnt_or_data == 8u &&
		    wi + 8u < captured_push_nwords) {
			const uint64_t src_va = ((uint64_t)captured_push_words[wi + 1u] << 32) |
			                        captured_push_words[wi + 2u];
			const uint32_t len = captured_push_words[wi + 7u];
			if (len == (16u << 20)) {
				whole_chunk_copies++;
				if (fx.va >= src_va && fx.va - src_va < (16ull << 20))
					covered_fx_chunk = true;
			}
		}
		wi += step;
	}
	if (whole_chunk_copies != 1u || !covered_fx_chunk) {
		fprintf(stderr,
		        "M1 collect_mirrored_ranges included RO descriptor chunks: "
		        "whole_chunk_copies=%u covered_fx=%d (nwords=%u)\n",
		        whole_chunk_copies, covered_fx_chunk, captured_push_nwords);
		failed = 1;
	}

	struct macnvd_vk_mirror_stats sm0 = {0}, sm1 = {0}, sm2 = {0};
	macnvd_vk_get_mirror_stats(fx.vk, &sm0);
	atomic_store(&last_exec_push0_flags, 0);
	assert(wr_run(&fx, 0, &cbs[5], 1));
	macnvd_vk_get_mirror_stats(fx.vk, &sm1);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    !(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_SYNC) ||
	    sm1.drain_execs != sm0.drain_execs) {
		fprintf(stderr,
		        "M2 VRAM-only classic VkDescriptorSet submit unexpectedly drained: "
		        "flags=%#x drain=%llu->%llu\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)sm0.drain_execs,
		        (unsigned long long)sm1.drain_execs);
		failed = 1;
	}

	atomic_store(&last_exec_push0_flags, 0);
	assert(wr_run(&fx, 0, &cbs[6], 1));
	macnvd_vk_get_mirror_stats(fx.vk, &sm2);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    sm2.drain_execs != sm1.drain_execs + 1u) {
		fprintf(stderr,
		        "M2 app-mirror submit after VRAM-only classic VkDescriptorSet missed "
		        "drain: flags=%#x drain=%llu->%llu\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)sm1.drain_execs,
		        (unsigned long long)sm2.drain_execs);
		failed = 1;
	}

	fx.DestroyDescriptorPool(fx.dev, vram_dp, NULL);
	failed |= wrfx_close(&fx);

	/* 4. H1 + stats coalescing: Legacy per-block gpu_dirty mode with dirty untouched slot 3
	 *    and out-of-span block 100 in slot 0. Coalescing 150 runs across bufs[0..2] blocks
	 *    0..98 must NOT trigger MIRROR_DRAIN, must preserve both gpu_dirty bits for later
	 *    reads, and must attribute coalesced cmd_mask gap bytes to cmd_B (desc_only_B=0). */
	const char *saved_ms = getenv("NVK_MACNV_MIRROR_STATS");
	char *saved_ms_copy = saved_ms ? strdup(saved_ms) : NULL;
	setenv("NVK_MACNV_MIRROR_STATS", "1", 1);
	struct wrfx fx_gd = {0};
	assert(wrfx_open(gipa, &(struct wrfx_opts){.legacy = true}, &fx_gd) == 0);
	PFN_vkGetDeviceProcAddr gdpa_gd =
		(PFN_vkGetDeviceProcAddr)gipa(fx_gd.inst, "vkGetDeviceProcAddr");
	assert(gdpa_gd);
	PFN_vkMapMemory map_mem_gd = (PFN_vkMapMemory)gdpa_gd(fx_gd.dev, "vkMapMemory");
	PFN_vkUnmapMemory unmap_mem_gd = (PFN_vkUnmapMemory)gdpa_gd(fx_gd.dev, "vkUnmapMemory");
	PFN_vkCmdCopyBuffer cmd_copy_gd =
		(PFN_vkCmdCopyBuffer)gdpa_gd(fx_gd.dev, "vkCmdCopyBuffer");
	PFN_vkCmdBindVertexBuffers2 cmd_vb2_gd =
		(PFN_vkCmdBindVertexBuffers2)gdpa_gd(fx_gd.dev, "vkCmdBindVertexBuffers2");
	assert(map_mem_gd && unmap_mem_gd && cmd_copy_gd && cmd_vb2_gd);

	VkDeviceMemory gd_mems[4] = {0};
	VkBuffer gd_bufs[4] = {0};
	uint64_t gd_vas[4] = {0};
	for (uint32_t i = 0; i < 4; i++) {
		assert(fx_gd.AllocateMemory(fx_gd.dev, &mai, NULL, &gd_mems[i]) == VK_SUCCESS);
		assert(fx_gd.CreateBuffer(fx_gd.dev, &bci, NULL, &gd_bufs[i]) == VK_SUCCESS);
		assert(fx_gd.BindBufferMemory(fx_gd.dev, gd_bufs[i], gd_mems[i], 0) == VK_SUCCESS);
		gd_vas[i] = fx_gd.GetBufferDeviceAddress(
			fx_gd.dev, &(VkBufferDeviceAddressInfo){
					   .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
					   .buffer = gd_bufs[i]});
		assert(gd_vas[i] >= MACNV_VK_MIRROR_VA_START && gd_vas[i] < MACNV_VK_MIRROR_VA_END);
		void *m = NULL;
		assert(map_mem_gd(fx_gd.dev, gd_mems[i], 0, 16ull << 20, 0, &m) == VK_SUCCESS);
		memset(m, (int)(0x61u + i), 4096);
		memset((uint8_t *)m + 98ull * (128ull << 10), (int)(0x71u + i), 4096);
		memset((uint8_t *)m + 100ull * (128ull << 10), (int)(0x81u + i), 4096);
		unmap_mem_gd(fx_gd.dev, gd_mems[i]);
	}

	VkCommandBuffer gd_cbs[4] = {0};
	assert(fx_gd.AllocateCommandBuffers(
		       fx_gd.dev,
		       &(VkCommandBufferAllocateInfo){
			       .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			       .commandPool = fx_gd.cp,
			       .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			       .commandBufferCount = 4},
		       gd_cbs) == VK_SUCCESS);

	assert(fx_gd.BeginCommandBuffer(gd_cbs[0], &cbbi) == VK_SUCCESS);
	cmd_copy_gd(gd_cbs[0], gd_bufs[1], gd_bufs[3], 1, &(VkBufferCopy){0, 0, 4096});
	cmd_copy_gd(gd_cbs[0], gd_bufs[1], gd_bufs[0], 1,
	            &(VkBufferCopy){0, 100ull * (128ull << 10), 4096});
	assert(fx_gd.EndCommandBuffer(gd_cbs[0]) == VK_SUCCESS);

	assert(fx_gd.BeginCommandBuffer(gd_cbs[1], &cbbi) == VK_SUCCESS);
	for (uint32_t i = 0; i < 3; i++) {
		for (uint32_t b = 0; b < 50; b++) {
			const VkDeviceSize off = (VkDeviceSize)(b * 2u) * (128ull << 10);
			const VkDeviceSize sz = 4096;
			cmd_vb2_gd(gd_cbs[1], 0, 1, &gd_bufs[i], &off, &sz, NULL);
		}
	}
	fx_gd.CmdBindPipeline(gd_cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, fx_gd.pipe);
	fx_gd.CmdDispatch(gd_cbs[1], 1, 1, 1);
	assert(fx_gd.EndCommandBuffer(gd_cbs[1]) == VK_SUCCESS);

	const VkDeviceSize gd_off0 = 0;
	const VkDeviceSize gd_off100 = 100ull * (128ull << 10);
	const VkDeviceSize gd_sz4k = 4096;
	assert(fx_gd.BeginCommandBuffer(gd_cbs[2], &cbbi) == VK_SUCCESS);
	cmd_vb2_gd(gd_cbs[2], 0, 1, &gd_bufs[3], &gd_off0, &gd_sz4k, NULL);
	fx_gd.CmdBindPipeline(gd_cbs[2], VK_PIPELINE_BIND_POINT_COMPUTE, fx_gd.pipe);
	fx_gd.CmdDispatch(gd_cbs[2], 1, 1, 1);
	assert(fx_gd.EndCommandBuffer(gd_cbs[2]) == VK_SUCCESS);

	assert(fx_gd.BeginCommandBuffer(gd_cbs[3], &cbbi) == VK_SUCCESS);
	cmd_vb2_gd(gd_cbs[3], 0, 1, &gd_bufs[0], &gd_off100, &gd_sz4k, NULL);
	fx_gd.CmdBindPipeline(gd_cbs[3], VK_PIPELINE_BIND_POINT_COMPUTE, fx_gd.pipe);
	fx_gd.CmdDispatch(gd_cbs[3], 1, 1, 1);
	assert(fx_gd.EndCommandBuffer(gd_cbs[3]) == VK_SUCCESS);

	assert(wr_run(&fx_gd, 0, &gd_cbs[0], 1));

	struct macnvd_vk_mirror_stats gd0 = {0}, gd1 = {0}, gd2 = {0}, gd3 = {0};
	macnvd_vk_get_mirror_stats(fx_gd.vk, &gd0);
	atomic_store(&last_exec_push0_flags, 0);
	atomic_store(&last_mirror_copy_count, 0);
	assert(wr_run(&fx_gd, 0, &gd_cbs[1], 1));
	macnvd_vk_get_mirror_stats(fx_gd.vk, &gd1);
	if ((atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    gd1.drain_execs != gd0.drain_execs ||
	    gd1.diff_full_vm_scans != gd0.diff_full_vm_scans ||
	    gd1.diff_ranged_scans != gd0.diff_ranged_scans + 1u ||
	    gd1.overflow_whole_scans != gd0.overflow_whole_scans ||
	    captured_mirror_covers(gd_vas[3])) {
		fprintf(stderr,
		        "H1 coalescing triggered false drain or covered slot 3: flags=%#x "
		        "drain=%llu->%llu full_vm=%llu->%llu ranged=%llu->%llu ovf=%llu->%llu "
		        "cov3=%d\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)gd0.drain_execs,
		        (unsigned long long)gd1.drain_execs,
		        (unsigned long long)gd0.diff_full_vm_scans,
		        (unsigned long long)gd1.diff_full_vm_scans,
		        (unsigned long long)gd0.diff_ranged_scans,
		        (unsigned long long)gd1.diff_ranged_scans,
		        (unsigned long long)gd0.overflow_whole_scans,
		        (unsigned long long)gd1.overflow_whole_scans,
		        captured_mirror_covers(gd_vas[3]));
		failed = 1;
	}

	atomic_store(&last_exec_push0_flags, 0);
	atomic_store(&last_mirror_copy_count, 0);
	assert(wr_run(&fx_gd, 0, &gd_cbs[2], 1));
	macnvd_vk_get_mirror_stats(fx_gd.vk, &gd2);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    gd2.drain_execs != gd1.drain_execs + 1u ||
	    gd2.drain_ranged_scans != gd1.drain_ranged_scans + 1u ||
	    !captured_mirror_covers(gd_vas[3])) {
		fprintf(stderr,
		        "H1 untouched slot 3 gpu_dirty lost after coalescing: flags=%#x "
		        "drain=%llu->%llu ranged=%llu->%llu cov3=%d\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)gd1.drain_execs,
		        (unsigned long long)gd2.drain_execs,
		        (unsigned long long)gd1.drain_ranged_scans,
		        (unsigned long long)gd2.drain_ranged_scans,
		        captured_mirror_covers(gd_vas[3]));
		failed = 1;
	}

	atomic_store(&last_exec_push0_flags, 0);
	atomic_store(&last_mirror_copy_count, 0);
	assert(wr_run(&fx_gd, 0, &gd_cbs[3], 1));
	macnvd_vk_get_mirror_stats(fx_gd.vk, &gd3);
	if (!(atomic_load(&last_exec_push0_flags) & MACNV_VK_PUSH_MIRROR_DRAIN) ||
	    gd3.drain_execs != gd2.drain_execs + 1u ||
	    gd3.drain_ranged_scans != gd2.drain_ranged_scans + 1u ||
	    !captured_mirror_covers(gd_vas[0] + 100ull * (128ull << 10))) {
		fprintf(stderr,
		        "H1 out-of-span block 100 gpu_dirty lost after coalescing: flags=%#x "
		        "drain=%llu->%llu ranged=%llu->%llu cov0_100=%d\n",
		        atomic_load(&last_exec_push0_flags), (unsigned long long)gd2.drain_execs,
		        (unsigned long long)gd3.drain_execs,
		        (unsigned long long)gd2.drain_ranged_scans,
		        (unsigned long long)gd3.drain_ranged_scans,
		        captured_mirror_covers(gd_vas[0] + 100ull * (128ull << 10)));
		failed = 1;
	}

	for (uint32_t i = 0; i < 4; i++) {
		fx_gd.DestroyBuffer(fx_gd.dev, gd_bufs[i], NULL);
		fx_gd.FreeMemory(fx_gd.dev, gd_mems[i], NULL);
	}
	int stats_pipe[2] = {-1, -1};
	int saved_stderr = -1;
	if (pipe(stats_pipe) == 0) {
		fflush(stderr);
		saved_stderr = dup(STDERR_FILENO);
		if (saved_stderr >= 0) {
			dup2(stats_pipe[1], STDERR_FILENO);
		}
		close(stats_pipe[1]);
		stats_pipe[1] = -1;
	}
	failed |= wrfx_close(&fx_gd);
	if (saved_stderr >= 0) {
		fflush(stderr);
		dup2(saved_stderr, STDERR_FILENO);
		close(saved_stderr);
		char stats_buf[4096];
		size_t stats_len = 0;
		ssize_t nr = 0;
		while (stats_len + 1 < sizeof(stats_buf) &&
		       (nr = read(stats_pipe[0], stats_buf + stats_len,
		                  sizeof(stats_buf) - 1 - stats_len)) > 0) {
			stats_len += (size_t)nr;
		}
		stats_buf[stats_len] = '\0';
		close(stats_pipe[0]);
		unsigned long long cmd_b = 0, desc_only_b = ~0ull, total_b = 0;
		const char *p = strstr(stats_buf, "cmd_B=");
		if (!p ||
		    sscanf(p, "cmd_B=%llu desc_only_B=%llu total_B=%llu", &cmd_b, &desc_only_b,
		           &total_b) != 3 ||
		    desc_only_b != 0 || cmd_b == 0 || cmd_b != total_b) {
			fprintf(stderr,
			        "coalesced cmd_only mirror stats misattributed gap bytes: "
			        "cmd_B=%llu desc_only_B=%llu total_B=%llu raw=%s\n",
			        cmd_b, desc_only_b, total_b, stats_buf);
			failed = 1;
		}
	} else if (stats_pipe[0] >= 0) {
		close(stats_pipe[0]);
	}
	if (saved_ms_copy) {
		setenv("NVK_MACNV_MIRROR_STATS", saved_ms_copy, 1);
		free(saved_ms_copy);
	} else {
		unsetenv("NVK_MACNV_MIRROR_STATS");
	}

	if (saved_dp_copy) {
		setenv("NVK_MACNV_MIRROR_DESC_POOL", saved_dp_copy, 1);
		free(saved_dp_copy);
	} else {
		unsetenv("NVK_MACNV_MIRROR_DESC_POOL");
	}
	printf("mirrored VkDescriptorPool RO chunks & span coalescing offline: %s\n",
	       failed ? "FAIL" : "PASS");
	return failed;
}

int main(int argc, char **argv)
{
	if (argc != 2)
		return 1;
	int opt_out_failed =
		test_vram_pushbuf_opt_out(argv[1]) || test_mirrored_gart_opt_out(argv[1]);
	void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
	if (!handle) {
		fprintf(stderr, "%s\n", dlerror());
		return 1;
	}
	PFN_vkGetInstanceProcAddr gipa =
		(PFN_vkGetInstanceProcAddr)dlsym(handle, "vk_icdGetInstanceProcAddr");
	int failed =
		opt_out_failed || !gipa || fork_mapping() || check_surface_extensions(gipa) ||
		probe(gipa, 0, 0) || probe(vkGetInstanceProcAddr, 1, 0) ||
		silent_peer(gipa, NULL, NULL, 0) || busy_cuda(gipa) ||
		test_budget_independent_of_device_connection(gipa) ||
		test_external_memory_fd(gipa) || test_gart_chunk_premap_and_exec_pipeline(gipa) ||
		test_noreply_exec_device_loss(gipa) ||
		test_vram_descriptors_and_uncached_events(gipa) ||
		test_vram_pushbuf_huge_va_wsi_and_drirc(gipa) ||
		test_mirrored_gart_split_heaps_and_flags(gipa) ||
		test_mirrored_atomic_and_ue5_proxy(gipa) ||
		test_faulted_channel_mirrored_chunk_cleanup(gipa) ||
		test_gart_oom_reclaim_and_deferred_sweep(gipa) ||
		test_mirror_range_narrowing(gipa) || test_mirror_range_narrowing_edge_cases(gipa) ||
		test_mirror_ranged_drain_and_lazy_invalidation(gipa) ||
		test_mirror_per_block_gpu_dirty_disjoint_and_overlap(gipa) ||
		test_writer_declared_exact_ranges(gipa) ||
		test_writer_declared_split_emission(gipa) ||
		test_writer_declared_legacy_daemon(gipa) ||
		test_writer_declared_multi_queue(gipa) ||
		test_edb_unmirrored_memory_requirements(gipa) || test_edb_gart_descriptors(gipa) ||
		test_vram_chunk_suballoc_and_dedicated_paths(gipa) ||
		test_mirrored_descriptor_pools_and_span_coalescing(gipa);
	dlclose(handle);
	return failed;
}
