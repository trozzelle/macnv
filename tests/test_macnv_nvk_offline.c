// SPDX-License-Identifier: MIT
#include "macnv/wire.h"
#include "macnvd_server.h"
#include "macnvd_vk_mock.h"
#include <assert.h>
#include <mach-o/dyld.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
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

static int gpu_info(void *ctx, int32_t peer_pid, struct macnv_vk_info_resp *info)
{
	atomic_fetch_add(&info_calls, 1);
	mvk_get_info(ctx, peer_pid, info);
	info->chipset = 0x172;
	info->max_warps_per_sm = 48;
	info->vram_free_bytes = (uint64_t)atomic_load(&free_gib) << 30;
	info->gart_free_bytes = (uint64_t)atomic_load(&gart_free_mib) << 20;
	return 0;
}

static int slow_sync(void *ctx, void *stream)
{
	(void)ctx;
	(void)stream;
	/* Teardown also drains the default stream. Only stall the request. */
	static int calls;
	if (calls++ == 0) {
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

int main(int argc, char **argv)
{
	if (argc != 2)
		return 1;
	void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
	if (!handle) {
		fprintf(stderr, "%s\n", dlerror());
		return 1;
	}
	PFN_vkGetInstanceProcAddr gipa =
		(PFN_vkGetInstanceProcAddr)dlsym(handle, "vk_icdGetInstanceProcAddr");
	int failed = !gipa || fork_mapping() || check_surface_extensions(gipa) ||
	             probe(gipa, 0, 0) || probe(vkGetInstanceProcAddr, 1, 0) ||
	             silent_peer(gipa, NULL, NULL, 0) || busy_cuda(gipa);
	dlclose(handle);
	return failed;
}
