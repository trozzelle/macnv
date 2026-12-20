/*
 * Live NVK gate. Run from the project root with only the macnv NVK ICD enabled.
 * NVK and libcuda inherit the same MACNV_SOCKET. The caller owns daemon startup,
 * vulkaninfo and the clean shutdown check.
 */
#include "macnv/cuda_driver.h"
#include "macnv/wire.h"

#include <vulkan/vulkan.h>

#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define FAIL(...)                                                                                  \
	do {                                                                                       \
		fprintf(stderr, "FAIL: " __VA_ARGS__);                                             \
		fputc('\n', stderr);                                                               \
		exit(EXIT_FAILURE);                                                                \
	} while (0)

/* Vulkan, CUDA and pthread calls here must all return zero on success. */
#define CHECK(expr)                                                                                \
	do {                                                                                       \
		int rc_ = (int)(expr);                                                             \
		if (rc_ != 0)                                                                      \
			FAIL("%s returned %d", #expr, rc_);                                        \
	} while (0)

enum {
	WORDS = 4096,
	COMPUTE_BYTES = WORDS * sizeof(uint32_t),
	SIDE = 128,
	DEPTH_OFFSET = COMPUTE_BYTES + SIDE * SIDE * 4,
	STENCIL_OFFSET = DEPTH_OFFSET + SIDE * SIDE * 4,
	STAGING_BYTES = STENCIL_OFFSET + SIDE * SIDE,
};
#define WAIT_NS UINT64_C(10000000000)

struct buffer {
	VkBuffer handle;
	VkDeviceMemory memory;
};

struct test {
	VkInstance instance;
	VkPhysicalDevice physical;
	uint32_t family;
	VkDevice device;
	VkPhysicalDeviceMemoryProperties memory;
	VkQueue queue;
	VkCommandPool pool;
	VkCommandBuffer cmd;
	struct buffer storage, staging;
	VkDescriptorSetLayout set_layout;
	VkDescriptorPool descriptors;
	VkPipelineLayout compute_layout, graphics_layout;
	VkPipeline compute, graphics;
	VkImage image;
	VkDeviceMemory image_memory;
	VkImageView view;
	VkImage depth;
	VkDeviceMemory depth_memory;
	VkImageView depth_view;
	VkRenderPass pass;
	VkFramebuffer framebuffer;
};

static void external_queries(VkPhysicalDevice physical)
{
	const VkExternalMemoryFeatureFlags want_feat = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
	                                               VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;

	VkPhysicalDeviceExternalBufferInfo buffer = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
	VkExternalBufferProperties props = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
	vkGetPhysicalDeviceExternalBufferProperties(physical, &buffer, &props);
	if ((props.externalMemoryProperties.externalMemoryFeatures & want_feat) != want_feat ||
	    props.externalMemoryProperties.compatibleHandleTypes !=
	            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
		FAIL("expected OPAQUE_FD buffer export/import support");

	buffer.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
	memset(&props, 0, sizeof(props));
	props.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
	vkGetPhysicalDeviceExternalBufferProperties(physical, &buffer, &props);
	if (props.externalMemoryProperties.externalMemoryFeatures != 0)
		FAIL("unexpected DMA-BUF external buffer features: %#x",
		     props.externalMemoryProperties.externalMemoryFeatures);

	const VkImageTiling tilings[] = {VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TILING_LINEAR};
	for (unsigned t = 0; t < 2; t++) {
		VkPhysicalDeviceExternalImageFormatInfo ext = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
			.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
		VkPhysicalDeviceImageFormatInfo2 image = {
			.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
			.pNext = &ext,
			.format = VK_FORMAT_R8G8B8A8_UNORM,
			.type = VK_IMAGE_TYPE_2D,
			.tiling = tilings[t],
			.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
		VkExternalImageFormatProperties eifp = {
			.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
		VkImageFormatProperties2 out = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, .pNext = &eifp};
		CHECK(vkGetPhysicalDeviceImageFormatProperties2(physical, &image, &out));
		if ((eifp.externalMemoryProperties.externalMemoryFeatures & want_feat) !=
		            want_feat ||
		    eifp.externalMemoryProperties.compatibleHandleTypes !=
		            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
			FAIL("expected OPAQUE_FD image support for tiling %u", t);
		ext.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
		if (vkGetPhysicalDeviceImageFormatProperties2(physical, &image, &out) !=
		    VK_ERROR_FORMAT_NOT_SUPPORTED)
			FAIL("unexpected DMA-BUF external image support for tiling %u", t);
	}
	puts("[PASS] external memory: OPAQUE_FD supported, DMA-BUF disabled");
}

static void external_memory_roundtrip(VkPhysicalDevice physical, uint32_t family,
                                      const VkPhysicalDeviceMemoryProperties *mp)
{
	uint32_t vram_type = UINT32_MAX, host_type = UINT32_MAX;
	for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
		const VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
		if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
		    !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && vram_type == UINT32_MAX)
			vram_type = i;
		if ((f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
		            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
		    host_type == UINT32_MAX)
			host_type = i;
	}
	if (vram_type == UINT32_MAX || host_type == UINT32_MAX)
		FAIL("missing VRAM or host memory type for external memory roundtrip");

	const float priority = 1.0f;
	const VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
	                                     .queueFamilyIndex = family,
	                                     .queueCount = 1,
	                                     .pQueuePriorities = &priority};
	const char *exts[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME};
	const VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
	                                .queueCreateInfoCount = 1,
	                                .pQueueCreateInfos = &qci,
	                                .enabledExtensionCount = 1,
	                                .ppEnabledExtensionNames = exts};
	VkDevice dev_a = VK_NULL_HANDLE, dev_b = VK_NULL_HANDLE;
	CHECK(vkCreateDevice(physical, &dci, NULL, &dev_a));
	CHECK(vkCreateDevice(physical, &dci, NULL, &dev_b));
	PFN_vkGetMemoryFdKHR get_fd =
		(PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(dev_a, "vkGetMemoryFdKHR");
	if (!get_fd)
		FAIL("vkGetMemoryFdKHR missing");

	const VkDeviceSize size = 65536;
	const uint32_t pattern = 0x5a3c1e77u;

	/* Exporter A: allocate exportable VRAM buffer, fill it on GPU, export OPAQUE_FD. */
	VkExternalMemoryBufferCreateInfo embci = {
		.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
		.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
	VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                          .pNext = &embci,
	                          .size = size,
	                          .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
	                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                          .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
	VkBuffer buf_a = VK_NULL_HANDLE;
	CHECK(vkCreateBuffer(dev_a, &bci, NULL, &buf_a));
	VkMemoryRequirements req_a;
	vkGetBufferMemoryRequirements(dev_a, buf_a, &req_a);
	VkExportMemoryAllocateInfo eai = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
	                                  .handleTypes =
	                                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
	VkMemoryAllocateInfo ai_a = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                             .pNext = &eai,
	                             .allocationSize = req_a.size,
	                             .memoryTypeIndex = vram_type};
	VkDeviceMemory mem_a = VK_NULL_HANDLE;
	CHECK(vkAllocateMemory(dev_a, &ai_a, NULL, &mem_a));
	CHECK(vkBindBufferMemory(dev_a, buf_a, mem_a, 0));

	VkQueue qa = VK_NULL_HANDLE;
	vkGetDeviceQueue(dev_a, family, 0, &qa);
	VkCommandPool pool_a = VK_NULL_HANDLE;
	VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
	                               .queueFamilyIndex = family};
	CHECK(vkCreateCommandPool(dev_a, &pci, NULL, &pool_a));
	VkCommandBuffer cmd_a = VK_NULL_HANDLE;
	VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                    .commandPool = pool_a,
	                                    .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	                                    .commandBufferCount = 1};
	CHECK(vkAllocateCommandBuffers(dev_a, &cbai, &cmd_a));
	VkCommandBufferBeginInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	                                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	CHECK(vkBeginCommandBuffer(cmd_a, &cbi));
	vkCmdFillBuffer(cmd_a, buf_a, 0, size, pattern);
	CHECK(vkEndCommandBuffer(cmd_a));
	VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                   .commandBufferCount = 1,
	                   .pCommandBuffers = &cmd_a};
	CHECK(vkQueueSubmit(qa, 1, &si, VK_NULL_HANDLE));
	CHECK(vkQueueWaitIdle(qa));

	int exp_fd = -1;
	VkMemoryGetFdInfoKHR gfi = {.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
	                            .memory = mem_a,
	                            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
	CHECK(get_fd(dev_a, &gfi, &exp_fd));
	if (exp_fd < 0)
		FAIL("vkGetMemoryFdKHR returned invalid fd %d", exp_fd);

	/* Importer B: import fd into VRAM, destroy exporter A completely, copy out to host. */
	VkBuffer buf_b = VK_NULL_HANDLE, stage_b = VK_NULL_HANDLE;
	CHECK(vkCreateBuffer(dev_b, &bci, NULL, &buf_b));
	VkImportMemoryFdInfoKHR imfi = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
	                                .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
	                                .fd = exp_fd};
	VkMemoryAllocateInfo ai_b = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                             .pNext = &imfi,
	                             .allocationSize = req_a.size,
	                             .memoryTypeIndex = vram_type};
	VkDeviceMemory mem_b = VK_NULL_HANDLE;
	CHECK(vkAllocateMemory(dev_b, &ai_b, NULL, &mem_b));
	CHECK(vkBindBufferMemory(dev_b, buf_b, mem_b, 0));

	/* Tear down exporter A while importer B still reads the shared VRAM BO. */
	vkDestroyCommandPool(dev_a, pool_a, NULL);
	vkDestroyBuffer(dev_a, buf_a, NULL);
	vkFreeMemory(dev_a, mem_a, NULL);
	vkDestroyDevice(dev_a, NULL);

	VkBufferCreateInfo sbci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                           .size = size,
	                           .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                           .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
	CHECK(vkCreateBuffer(dev_b, &sbci, NULL, &stage_b));
	VkMemoryRequirements sreq;
	vkGetBufferMemoryRequirements(dev_b, stage_b, &sreq);
	VkMemoryAllocateInfo sai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                            .allocationSize = sreq.size,
	                            .memoryTypeIndex = host_type};
	VkDeviceMemory smem = VK_NULL_HANDLE;
	CHECK(vkAllocateMemory(dev_b, &sai, NULL, &smem));
	CHECK(vkBindBufferMemory(dev_b, stage_b, smem, 0));

	VkQueue qb = VK_NULL_HANDLE;
	vkGetDeviceQueue(dev_b, family, 0, &qb);
	VkCommandPool pool_b = VK_NULL_HANDLE;
	CHECK(vkCreateCommandPool(dev_b, &pci, NULL, &pool_b));
	cbai.commandPool = pool_b;
	VkCommandBuffer cmd_b = VK_NULL_HANDLE;
	CHECK(vkAllocateCommandBuffers(dev_b, &cbai, &cmd_b));
	CHECK(vkBeginCommandBuffer(cmd_b, &cbi));
	VkBufferCopy copy = {.size = size};
	vkCmdCopyBuffer(cmd_b, buf_b, stage_b, 1, &copy);
	VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
	                      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
	                      .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
	vkCmdPipelineBarrier(cmd_b, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
	                     1, &mb, 0, NULL, 0, NULL);
	CHECK(vkEndCommandBuffer(cmd_b));
	si.pCommandBuffers = &cmd_b;
	CHECK(vkQueueSubmit(qb, 1, &si, VK_NULL_HANDLE));
	CHECK(vkQueueWaitIdle(qb));

	void *mapped = NULL;
	CHECK(vkMapMemory(dev_b, smem, 0, size, 0, &mapped));
	const uint32_t *words = (const uint32_t *)mapped;
	for (uint32_t i = 0; i < size / sizeof(uint32_t); i++) {
		if (words[i] != pattern)
			FAIL("external memory word %u: got %#x, expected %#x", i, words[i],
			     pattern);
	}
	vkUnmapMemory(dev_b, smem);
	vkDestroyCommandPool(dev_b, pool_b, NULL);
	vkDestroyBuffer(dev_b, stage_b, NULL);
	vkFreeMemory(dev_b, smem, NULL);
	vkDestroyBuffer(dev_b, buf_b, NULL);
	vkFreeMemory(dev_b, mem_b, NULL);
	vkDestroyDevice(dev_b, NULL);
	puts("[PASS] external memory: cross-device OPAQUE_FD VRAM export/import data verified");
}

/* Before CUDA starts there is exactly one connection to the test daemon. Shut
 * down only our client endpoint; the daemon remains available for reconnect. */
static void disconnect_devices(VkDevice first, VkDevice second)
{
	VkFence fence;
	VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	CHECK(vkCreateFence(first, &fi, NULL, &fence));
	VkSemaphore sem;
	VkSemaphoreTypeCreateInfo type = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
	                                  .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
	VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
	                            .pNext = &type};
	CHECK(vkCreateSemaphore(second, &si, NULL, &sem));
	uint64_t value;
	CHECK(vkGetSemaphoreCounterValue(second, sem, &value));
	if (vkGetFenceStatus(first, fence) != VK_NOT_READY)
		FAIL("new fence not pending");
	const char *path = getenv("MACNV_SOCKET");
	if (!path || !path[0])
		path = MACNV_DEFAULT_SOCK_PATH;
	int socket_fd = -1;
	int limit = getdtablesize();
	for (int fd = 0; fd < limit; fd++) {
		struct sockaddr_un peer = {0};
		socklen_t len = sizeof(peer);
		if (getpeername(fd, (struct sockaddr *)&peer, &len) == 0 &&
		    peer.sun_family == AF_UNIX &&
		    strncmp(peer.sun_path, path, sizeof(peer.sun_path)) == 0) {
			if (socket_fd != -1)
				FAIL("logical devices did not share a transport");
			socket_fd = fd;
		}
	}
	if (socket_fd < 0 || shutdown(socket_fd, SHUT_RDWR))
		FAIL("disconnecting NVK test transport");
	uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	for (;;) {
		VkResult f = vkGetFenceStatus(first, fence);
		VkResult s = vkGetSemaphoreCounterValue(second, sem, &value);
		if (f == VK_ERROR_DEVICE_LOST && s == VK_ERROR_DEVICE_LOST)
			break;
		if (clock_gettime_nsec_np(CLOCK_MONOTONIC) - start > 1000000000)
			FAIL("stale mapped-page polls after disconnect: fence=%d counter=%d", f, s);
	}
	vkDestroyFence(first, fence, NULL);
	vkDestroySemaphore(second, sem, NULL);
}

static void init_device(struct test *t)
{
	VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                         .pApplicationName = "test_macnv_nvk_live",
	                         .apiVersion = VK_API_VERSION_1_4};
	VkInstanceCreateInfo instance = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                                 .pApplicationInfo = &app};
	CHECK(vkCreateInstance(&instance, NULL, &t->instance));
	VkPhysicalDevice physical;
	uint32_t count = 1;
	CHECK(vkEnumeratePhysicalDevices(t->instance, &count, &physical));
	if (!count)
		FAIL("no Vulkan device; check the NVK ICD and MACNV_SOCKET");
	VkPhysicalDeviceDriverProperties driver = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
	VkPhysicalDeviceProperties2 props = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &driver};
	vkGetPhysicalDeviceProperties2(physical, &props);
	const VkPhysicalDeviceProperties *p = &props.properties;
	printf("live: %s (%04x:%04x), %s, Vulkan %u.%u.%u\n", p->deviceName, p->vendorID,
	       p->deviceID, driver.driverName, VK_API_VERSION_MAJOR(p->apiVersion),
	       VK_API_VERSION_MINOR(p->apiVersion), VK_API_VERSION_PATCH(p->apiVersion));
	if (driver.driverID != VK_DRIVER_ID_MESA_NVK || p->vendorID != 0x10de ||
	    p->deviceID != 0x2204 || p->apiVersion < VK_API_VERSION_1_4)
		FAIL("expected NVK Vulkan 1.4 on RTX 3090 (10de:2204)");
	external_queries(physical);
	vkGetPhysicalDeviceMemoryProperties(physical, &t->memory);
	for (uint32_t i = 0; i < t->memory.memoryTypeCount; i++) {
		const VkMemoryPropertyFlags flags = t->memory.memoryTypes[i].propertyFlags;
		if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
		    (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
			FAIL("unexpected host-visible VRAM (memory type %u)", i);
	}

	vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, NULL);
	VkQueueFamilyProperties *families = calloc(count, sizeof(*families));
	if (!families)
		FAIL("allocating queue family properties");
	vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families);
	const VkQueueFlags required =
		VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
	uint32_t family = 0;
	while (family < count && (families[family].queueFlags & required) != required)
		family++;
	free(families);
	if (family == count)
		FAIL("no graphics + compute queue");
	t->physical = physical;
	t->family = family;

	const float priority = 1.0f;
	VkDeviceQueueCreateInfo queue = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
	                                 .queueFamilyIndex = family,
	                                 .queueCount = 1,
	                                 .pQueuePriorities = &priority};
	VkPhysicalDeviceSynchronization2Features sync2 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
		.synchronization2 = VK_TRUE};
	VkPhysicalDeviceHostQueryResetFeatures host_query_reset = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES,
		.pNext = &sync2,
		.hostQueryReset = VK_TRUE};
	VkPhysicalDeviceTimelineSemaphoreFeatures timeline = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
		.pNext = &host_query_reset,
		.timelineSemaphore = VK_TRUE};
	VkPhysicalDeviceFeatures features = {.sparseBinding = VK_TRUE};
	VkDeviceCreateInfo device = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
	                             .pEnabledFeatures = &features,
	                             .pNext = &timeline,
	                             .queueCreateInfoCount = 1,
	                             .pQueueCreateInfos = &queue};
	for (int i = 0; i < 6; i++) {
		VkDevice cycle;
		CHECK(vkCreateDevice(physical, &device, NULL, &cycle));
		CHECK(vkDeviceWaitIdle(cycle));
		vkDestroyDevice(cycle, NULL);
	}
	puts("[PASS] six sequential device create/idle/destroy cycles");
	external_memory_roundtrip(physical, family, &t->memory);
	CHECK(vkCreateDevice(physical, &device, NULL, &t->device));
	VkDevice other;
	CHECK(vkCreateDevice(physical, &device, NULL, &other));
	CHECK(vkDeviceWaitIdle(other));
	disconnect_devices(t->device, other);
	vkDestroyDevice(t->device, NULL);
	CHECK(vkCreateDevice(physical, &device, NULL, &t->device));
	vkDestroyDevice(other, NULL);
	puts("[PASS] shared connection loss reached both fence and counter polls; reconnected");
	vkGetDeviceQueue(t->device, family, 0, &t->queue);
	VkCommandPoolCreateInfo pool = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
	                                .queueFamilyIndex = family};
	CHECK(vkCreateCommandPool(t->device, &pool, NULL, &t->pool));
	VkCommandBufferAllocateInfo cmd = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                   .commandPool = t->pool,
	                                   .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	                                   .commandBufferCount = 1};
	CHECK(vkAllocateCommandBuffers(t->device, &cmd, &t->cmd));
}

static VkDeviceMemory allocate(const struct test *t, VkMemoryRequirements req,
                               VkMemoryPropertyFlags flags)
{
	for (uint32_t i = 0; i < t->memory.memoryTypeCount; i++) {
		if (!(req.memoryTypeBits & (1u << i)) ||
		    (t->memory.memoryTypes[i].propertyFlags & flags) != flags)
			continue;
		VkMemoryAllocateInfo info = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		                             .allocationSize = req.size,
		                             .memoryTypeIndex = i};
		VkDeviceMemory memory;
		CHECK(vkAllocateMemory(t->device, &info, NULL, &memory));
		return memory;
	}
	FAIL("no compatible memory type: bits=%#x flags=%#x", req.memoryTypeBits, flags);
}

static struct buffer make_buffer(const struct test *t, VkDeviceSize size, VkBufferUsageFlags usage,
                                 VkMemoryPropertyFlags flags)
{
	struct buffer b;
	VkBufferCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                           .size = size,
	                           .usage = usage,
	                           .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
	CHECK(vkCreateBuffer(t->device, &info, NULL, &b.handle));
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(t->device, b.handle, &req);
	b.memory = allocate(t, req, flags);
	CHECK(vkBindBufferMemory(t->device, b.handle, b.memory, 0));
	return b;
}

static VkShaderModule load_shader(VkDevice device, const char *path)
{
	FILE *file = fopen(path, "rb");
	if (!file || fseek(file, 0, SEEK_END) != 0)
		FAIL("cannot open or seek %s", path);
	long bytes = ftell(file);
	if (bytes < 20 || bytes % 4 || fseek(file, 0, SEEK_SET) != 0)
		FAIL("invalid SPIR-V size for %s: %ld", path, bytes);
	uint32_t *code = malloc((size_t)bytes);
	if (!code || fread(code, 1, (size_t)bytes, file) != (size_t)bytes || fclose(file) != 0)
		FAIL("cannot read %s", path);
	if (code[0] != 0x07230203u)
		FAIL("invalid SPIR-V magic in %s", path);
	VkShaderModuleCreateInfo info = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
	                                 .codeSize = (size_t)bytes,
	                                 .pCode = code};
	VkShaderModule shader;
	CHECK(vkCreateShaderModule(device, &info, NULL, &shader));
	free(code);
	return shader;
}

static void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags writes,
                    VkPipelineStageFlags dst, VkAccessFlags access)
{
	VkMemoryBarrier memory = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
	                          .srcAccessMask = writes,
	                          .dstAccessMask = access};
	vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &memory, 0, NULL, 0, NULL);
}

static void record_compute(struct test *t)
{
	VkDevice dev = t->device;
	t->storage =
		make_buffer(t, COMPUTE_BYTES,
	                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
	                            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	VkDescriptorSetLayoutBinding binding = {.binding = 0,
	                                        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                                        .descriptorCount = 1,
	                                        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
	VkDescriptorSetLayoutCreateInfo set_layout = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &binding};
	CHECK(vkCreateDescriptorSetLayout(dev, &set_layout, NULL, &t->set_layout));
	VkDescriptorPoolSize size = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                             .descriptorCount = 1};
	VkDescriptorPoolCreateInfo pool = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
	                                   .maxSets = 1,
	                                   .poolSizeCount = 1,
	                                   .pPoolSizes = &size};
	CHECK(vkCreateDescriptorPool(dev, &pool, NULL, &t->descriptors));
	VkDescriptorSetAllocateInfo alloc = {.sType =
	                                             VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
	                                     .descriptorPool = t->descriptors,
	                                     .descriptorSetCount = 1,
	                                     .pSetLayouts = &t->set_layout};
	VkDescriptorSet set;
	CHECK(vkAllocateDescriptorSets(dev, &alloc, &set));
	VkDescriptorBufferInfo buf = {.buffer = t->storage.handle, .range = COMPUTE_BYTES};
	VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	                              .dstSet = set,
	                              .dstBinding = 0,
	                              .descriptorCount = 1,
	                              .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	                              .pBufferInfo = &buf};
	vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
	VkPipelineLayoutCreateInfo layout = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
	                                     .setLayoutCount = 1,
	                                     .pSetLayouts = &t->set_layout};
	CHECK(vkCreatePipelineLayout(dev, &layout, NULL, &t->compute_layout));
	VkComputePipelineCreateInfo pipeline = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = load_shader(dev, "build/nvk.comp.spv"),
	                  .pName = "main"},
		.layout = t->compute_layout};
	CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipeline, NULL, &t->compute));
	vkDestroyShaderModule(dev, pipeline.stage.module, NULL);

	/* Never accept stale output from an earlier run if the dispatch is dropped. */
	vkCmdFillBuffer(t->cmd, t->storage.handle, 0, COMPUTE_BYTES, 0);
	barrier(t->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
	vkCmdBindPipeline(t->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, t->compute);
	vkCmdBindDescriptorSets(t->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, t->compute_layout, 0, 1,
	                        &set, 0, NULL);
	vkCmdDispatch(t->cmd, WORDS / 64, 1, 1);
	barrier(t->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	VkBufferCopy copy = {.size = COMPUTE_BYTES};
	vkCmdCopyBuffer(t->cmd, t->storage.handle, t->staging.handle, 1, &copy);
}

static uint64_t free_vram(void)
{
	struct macnv_vk_info_resp info;
	CHECK(macnv_wire_vk_info(getenv("MACNV_SOCKET"), &info));
	return info.vram_free_bytes;
}

struct event_gate {
	VkDevice device;
	VkEvent event;
};

static void *release_event(void *arg)
{
	struct event_gate *gate = arg;
	/* Keep the GPU blocked until the idle or fence wait is underway. */
	usleep(20000);
	CHECK(vkSetEvent(gate->device, gate->event));
	return NULL;
}

static void sparse_idle(const struct test *t)
{
	VkDevice dev = t->device;
	VkBuffer buffer;
	VkBufferCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                           .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
	                           .size = 8u << 20,
	                           .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
	CHECK(vkCreateBuffer(dev, &info, NULL, &buffer));
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(dev, buffer, &req);
	VkDeviceMemory memory = allocate(t, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	struct event_gate gate = {.device = dev};
	VkEventCreateInfo event = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
	CHECK(vkCreateEvent(dev, &event, NULL, &gate.event));
	VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	CHECK(vkBeginCommandBuffer(t->cmd, &begin));
	vkCmdWaitEvents(t->cmd, 1, &gate.event, VK_PIPELINE_STAGE_HOST_BIT,
	                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, NULL, 0, NULL, 0, NULL);
	CHECK(vkEndCommandBuffer(t->cmd));
	VkSemaphore sem;
	VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
	CHECK(vkCreateSemaphore(dev, &si, NULL, &sem));
	VkFence fence;
	VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	CHECK(vkCreateFence(dev, &fi, NULL, &fence));
	VkSubmitInfo submit_info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                            .commandBufferCount = 1,
	                            .pCommandBuffers = &t->cmd,
	                            .signalSemaphoreCount = 1,
	                            .pSignalSemaphores = &sem};
	VkSparseMemoryBind range = {.size = req.size, .memory = memory};
	VkSparseBufferMemoryBindInfo bind = {.buffer = buffer, .bindCount = 1, .pBinds = &range};
	VkBindSparseInfo sparse = {.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
	                           .waitSemaphoreCount = 1,
	                           .pWaitSemaphores = &sem,
	                           .bufferBindCount = 1,
	                           .pBufferBinds = &bind};
	for (int i = 0; i < 3; i++) {
		/* Bind, rebind and finally unbind. No additional bind follows the free. */
		if (i == 2)
			range.memory = VK_NULL_HANDLE;
		CHECK(vkResetEvent(dev, gate.event));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(t->queue, 1, &submit_info, VK_NULL_HANDLE));
		CHECK(vkQueueBindSparse(t->queue, 1, &sparse, fence));
		if (vkGetFenceStatus(dev, fence) != VK_NOT_READY)
			FAIL("sparse bind completed with GPU gate closed");
		pthread_t worker;
		CHECK(pthread_create(&worker, NULL, release_event, &gate));
		if (i == 0)
			CHECK(vkQueueWaitIdle(t->queue));
		else if (i == 1)
			CHECK(vkDeviceWaitIdle(dev));
		else
			CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		CHECK(vkGetFenceStatus(dev, fence));
		CHECK(pthread_join(worker, NULL));
	}
	uint64_t before = free_vram();
	vkFreeMemory(dev, memory, NULL);
	if (free_vram() < before + req.size)
		FAIL("sparse BO still pinned after unbind fence and free");
	CHECK(vkResetCommandPool(dev, t->pool, 0));
	vkDestroyFence(dev, fence, NULL);
	vkDestroySemaphore(dev, sem, NULL);
	vkDestroyEvent(dev, gate.event, NULL);
	vkDestroyBuffer(dev, buffer, NULL);
	puts("[PASS] queue/device idle waited for delayed binds; unbind reclaimed 8 MiB");
}

static void depth_image(const struct test *t, uint32_t size, VkImage *image, VkDeviceMemory *memory)
{
	VkImageCreateInfo info = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
	                          .imageType = VK_IMAGE_TYPE_2D,
	                          .format = VK_FORMAT_D32_SFLOAT_S8_UINT,
	                          .extent = {size, size, 1},
	                          .mipLevels = 1,
	                          .arrayLayers = 1,
	                          .samples = VK_SAMPLE_COUNT_1_BIT,
	                          .tiling = VK_IMAGE_TILING_OPTIMAL,
	                          .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
	                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
	CHECK(vkCreateImage(t->device, &info, NULL, image));
	VkMemoryRequirements req;
	vkGetImageMemoryRequirements(t->device, *image, &req);
	*memory = allocate(t, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	CHECK(vkBindImageMemory(t->device, *image, *memory, 0));
	if (size == 1)
		printf("[PASS] 1x1 D32_SFLOAT_S8_UINT bound exact %" PRIu64 " bytes\n", req.size);
}

static void make_target(struct test *t)
{
	VkDevice dev = t->device;
	VkImageCreateInfo image = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
	                           .imageType = VK_IMAGE_TYPE_2D,
	                           .format = VK_FORMAT_R8G8B8A8_UNORM,
	                           .extent = {SIDE, SIDE, 1},
	                           .mipLevels = 1,
	                           .arrayLayers = 1,
	                           .samples = VK_SAMPLE_COUNT_1_BIT,
	                           .tiling = VK_IMAGE_TILING_OPTIMAL,
	                           .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
	                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
	                           .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	                           .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
	CHECK(vkCreateImage(dev, &image, NULL, &t->image));
	VkMemoryRequirements req;
	vkGetImageMemoryRequirements(dev, t->image, &req);
	t->image_memory = allocate(t, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	CHECK(vkBindImageMemory(dev, t->image, t->image_memory, 0));
	VkImageViewCreateInfo view = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
	                              .image = t->image,
	                              .viewType = VK_IMAGE_VIEW_TYPE_2D,
	                              .format = image.format,
	                              .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
	                                                   .levelCount = 1,
	                                                   .layerCount = 1}};
	CHECK(vkCreateImageView(dev, &view, NULL, &t->view));
	depth_image(t, SIDE, &t->depth, &t->depth_memory);
	view.image = t->depth;
	view.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
	view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
	CHECK(vkCreateImageView(dev, &view, NULL, &t->depth_view));
	VkAttachmentDescription color = {.format = image.format,
	                                 .samples = image.samples,
	                                 .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
	                                 .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
	                                 .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
	                                 .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
	                                 .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	                                 .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
	VkAttachmentDescription attachments[] = {color, color};
	attachments[1].format = view.format;
	attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkAttachmentReference depth = {.attachment = 1,
	                               .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
	VkAttachmentReference ref = {.attachment = 0,
	                             .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
	VkSubpassDescription subpass = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
	                                .pDepthStencilAttachment = &depth,
	                                .colorAttachmentCount = 1,
	                                .pColorAttachments = &ref};
	VkSubpassDependency dep = {.srcSubpass = 0,
	                           .dstSubpass = VK_SUBPASS_EXTERNAL,
	                           .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
	                                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
	                                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                           .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
	                           .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
	                                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
	                           .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
	VkRenderPassCreateInfo pass = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
	                               .attachmentCount = 2,
	                               .pAttachments = attachments,
	                               .subpassCount = 1,
	                               .pSubpasses = &subpass,
	                               .dependencyCount = 1,
	                               .pDependencies = &dep};
	CHECK(vkCreateRenderPass(dev, &pass, NULL, &t->pass));
	VkImageView views[] = {t->view, t->depth_view};
	VkFramebufferCreateInfo fb = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
	                              .renderPass = t->pass,
	                              .attachmentCount = 2,
	                              .pAttachments = views,
	                              .width = SIDE,
	                              .height = SIDE,
	                              .layers = 1};
	CHECK(vkCreateFramebuffer(dev, &fb, NULL, &t->framebuffer));
}

static void record_triangle(struct test *t)
{
	make_target(t);
	VkStencilOpState stencil = {.passOp = VK_STENCIL_OP_REPLACE,
	                            .compareOp = VK_COMPARE_OP_ALWAYS,
	                            .reference = 23,
	                            .writeMask = 0xff};
	VkPipelineDepthStencilStateCreateInfo depth = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
		.stencilTestEnable = VK_TRUE,
		.front = stencil,
		.back = stencil};
	VkDevice dev = t->device;
	VkPipelineShaderStageCreateInfo stages[] = {
		{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	         .stage = VK_SHADER_STAGE_VERTEX_BIT,
	         .module = load_shader(dev, "build/nvk.vert.spv"),
	         .pName = "main"},
		{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
	         .module = load_shader(dev, "build/nvk.frag.spv"),
	         .pName = "main"}};
	VkPipelineVertexInputStateCreateInfo input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
	VkPipelineInputAssemblyStateCreateInfo assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
	VkViewport viewport = {.width = SIDE, .height = SIDE, .maxDepth = 1.0f};
	VkRect2D area = {.extent = {SIDE, SIDE}};
	VkPipelineViewportStateCreateInfo vp = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.pViewports = &viewport,
		.scissorCount = 1,
		.pScissors = &area};
	VkPipelineRasterizationStateCreateInfo raster = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.lineWidth = 1.0f};
	VkPipelineMultisampleStateCreateInfo samples = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
	VkPipelineColorBlendAttachmentState attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
	                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
	VkPipelineColorBlendStateCreateInfo blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &attachment};
	VkPipelineLayoutCreateInfo layout = {.sType =
	                                             VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
	CHECK(vkCreatePipelineLayout(dev, &layout, NULL, &t->graphics_layout));
	VkGraphicsPipelineCreateInfo pipeline = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &input,
		.pInputAssemblyState = &assembly,
		.pViewportState = &vp,
		.pRasterizationState = &raster,
		.pMultisampleState = &samples,
		.pDepthStencilState = &depth,
		.pColorBlendState = &blend,
		.layout = t->graphics_layout,
		.renderPass = t->pass};
	CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pipeline, NULL, &t->graphics));
	vkDestroyShaderModule(dev, stages[0].module, NULL);
	vkDestroyShaderModule(dev, stages[1].module, NULL);

	VkClearValue clear[] = {{.color.float32 = {0, 0, 1, 1}}, {.depthStencil = {1, 42}}};
	VkRenderPassBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
	                               .renderPass = t->pass,
	                               .framebuffer = t->framebuffer,
	                               .renderArea = area,
	                               .clearValueCount = 2,
	                               .pClearValues = clear};
	vkCmdBeginRenderPass(t->cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
	/* Depth zero rejects the right half of the triangle (also at zero). */
	VkClearAttachment reject = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
	                            .clearValue.depthStencil = {0, 0}};
	VkClearRect right = {.rect = {{SIDE / 2, 0}, {SIDE / 2, SIDE}}, .layerCount = 1};
	vkCmdClearAttachments(t->cmd, 1, &reject, 1, &right);
	vkCmdBindPipeline(t->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, t->graphics);
	vkCmdDraw(t->cmd, 3, 1, 0, 0);
	vkCmdEndRenderPass(t->cmd);
	VkBufferImageCopy copy = {
		.bufferOffset = COMPUTE_BYTES,
		.imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
		.imageExtent = {SIDE, SIDE, 1}};
	vkCmdCopyImageToBuffer(t->cmd, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
	                       t->staging.handle, 1, &copy);
	copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
	copy.bufferOffset = DEPTH_OFFSET;
	vkCmdCopyImageToBuffer(t->cmd, t->depth, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
	                       t->staging.handle, 1, &copy);
	copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
	copy.bufferOffset = STENCIL_OFFSET;
	vkCmdCopyImageToBuffer(t->cmd, t->depth, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
	                       t->staging.handle, 1, &copy);
}

struct work {
	VkDevice device;
	VkSemaphore timeline;
	atomic_bool done;
};

static void check_counter(const struct work *w, uint64_t expected)
{
	uint64_t value;
	CHECK(vkGetSemaphoreCounterValue(w->device, w->timeline, &value));
	if (value != expected)
		FAIL("timeline reached %" PRIu64 ", expected %" PRIu64, value, expected);
}

static void *cuda_worker(void *arg)
{
	struct work *w = arg;
	CUdevice dev;
	CUcontext ctx;
	CUdeviceptr ptr;
	uint32_t src[4096], dst[4096];
	CHECK(cuInit(0));
	CHECK(cuDeviceGet(&dev, 0));
	CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
	CHECK(cuCtxSetCurrent(ctx));
	CHECK(cuMemAlloc_v2(&ptr, sizeof(src)));

	/* One full round trip while Vulkan is queued but gated. The second spans
	 * the host signal, and copies continue until the submission retires. */
	uint32_t round = 0;
	do {
		for (uint32_t i = 0; i < 4096; i++)
			src[i] = 0xc0de0000u ^ (round << 12) ^ i;
		memset(dst, 0, sizeof(dst));
		CHECK(cuMemcpyHtoD_v2(ptr, src, sizeof(src)));
		if (round == 1) {
			const uint64_t gate = 1;
			VkSemaphoreWaitInfo probe = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
			                             .semaphoreCount = 1,
			                             .pSemaphores = &w->timeline,
			                             .pValues = &gate};
			VkResult rc = vkWaitSemaphores(w->device, &probe, 10000000);
			if (rc != VK_TIMEOUT)
				FAIL("unsignalled timeline wait returned %d, expected timeout",
				     (int)rc);
			check_counter(w, 0);
			VkSemaphoreSignalInfo signal = {
				.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
				.semaphore = w->timeline,
				.value = gate};
			CHECK(vkSignalSemaphore(w->device, &signal));
		}
		CHECK(cuMemcpyDtoH_v2(dst, ptr, sizeof(dst)));
		if (memcmp(src, dst, sizeof(src)) != 0)
			FAIL("CUDA round trip %u corrupted data", round);
		round++;
	} while (round < 2 || !atomic_load(&w->done));
	CHECK(cuMemFree_v2(ptr));
	CHECK(cuDevicePrimaryCtxRelease(dev));
	printf("[PASS] %u concurrent CUDA round trips (%zu bytes each)\n", round, sizeof(src));
	return NULL;
}

static void submit(const struct test *t)
{
	struct work w = {.device = t->device, .done = false};
	VkSemaphoreTypeCreateInfo type = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
	                                  .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
	                                  .initialValue = 0};
	VkSemaphoreCreateInfo sem = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
	                             .pNext = &type};
	CHECK(vkCreateSemaphore(t->device, &sem, NULL, &w.timeline));
	VkFence fence;
	VkFenceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	CHECK(vkCreateFence(t->device, &info, NULL, &fence));
	const uint64_t gate = 1, finish = 2;
	VkTimelineSemaphoreSubmitInfo values = {
		.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
		.waitSemaphoreValueCount = 1,
		.pWaitSemaphoreValues = &gate,
		.signalSemaphoreValueCount = 1,
		.pSignalSemaphoreValues = &finish};
	const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
	VkSubmitInfo submit_info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                            .pNext = &values,
	                            .waitSemaphoreCount = 1,
	                            .pWaitSemaphores = &w.timeline,
	                            .pWaitDstStageMask = &stages,
	                            .commandBufferCount = 1,
	                            .pCommandBuffers = &t->cmd,
	                            .signalSemaphoreCount = 1,
	                            .pSignalSemaphores = &w.timeline};
	CHECK(vkQueueSubmit(t->queue, 1, &submit_info, fence));
	pthread_t thread;
	CHECK(pthread_create(&thread, NULL, cuda_worker, &w));
	VkSemaphoreWaitInfo wait = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
	                            .semaphoreCount = 1,
	                            .pSemaphores = &w.timeline,
	                            .pValues = &finish};
	CHECK(vkWaitSemaphores(t->device, &wait, WAIT_NS));
	check_counter(&w, finish);
	CHECK(vkWaitForFences(t->device, 1, &fence, VK_TRUE, WAIT_NS));
	atomic_store(&w.done, true);
	CHECK(pthread_join(thread, NULL));
	vkDestroyFence(t->device, fence, NULL);
	vkDestroySemaphore(t->device, w.timeline, NULL);
	puts("[PASS] timeline: host signal 1 -> GPU wait, work and signal 2 -> host wait");
}

static void verify(const uint32_t *words)
{
	for (uint32_t i = 0; i < WORDS; i++) {
		uint32_t want = i * 0x9e3779b9u + 0x01234567u;
		if (words[i] != want)
			FAIL("compute word %u: got %#x, expected %#x", i, words[i], want);
	}
	printf("[PASS] compute: %u device-local words copied back exactly\n", WORDS);

	/* Vertices in framebuffer coordinates: (16,16), (112,16), (64,112).
	 * No half-integer pixel center lies exactly on any of the three edges. */
	const uint8_t *pixels = (const uint8_t *)words + COMPUTE_BYTES;
	const uint8_t red[] = {255, 0, 0, 255}, blue[] = {0, 0, 255, 255};
	for (int y = 0; y < SIDE; y++) {
		for (int x = 0; x < SIDE; x++) {
			bool inside = y >= 16 && abs(2 * x + 1 - SIDE) + y < 112;
			const uint8_t *pixel = pixels + 4 * (y * SIDE + x);
			inside = inside && x < SIDE / 2;
			uint32_t depth = words[DEPTH_OFFSET / 4 + y * SIDE + x];
			uint8_t stencil = ((const uint8_t *)words)[STENCIL_OFFSET + y * SIDE + x];
			if (depth != (inside || x >= SIDE / 2 ? 0u : 0x3f800000u) ||
			    stencil != (inside ? 23 : 42))
				FAIL("D32/S8 (%d,%d): depth %#x, stencil %u", x, y, depth, stencil);
			if (memcmp(pixel, inside ? red : blue, 4) != 0)
				FAIL("RGBA8 (%d,%d): got (%u,%u,%u,%u), expected %s", x, y,
				     pixel[0], pixel[1], pixel[2], pixel[3],
				     inside ? "red" : "blue");
		}
	}
	printf("[PASS] graphics: all %dx%d optimal RGBA8 and D32/S8 clear and depth-tested "
	       "pixels\n",
	       SIDE, SIDE);
}

/* Stress L2-cached GART coherency (CPU->GPU->CPU across 32 rounds on the same mapped GART VAs)
 * and PBDMA-polled uncached VkQueryPool (vkCmdCopyQueryPoolResults with VK_QUERY_RESULT_WAIT_BIT). */
static void test_gart_l2_coherency_and_queries(const struct test *t)
{
	const VkDeviceSize bytes = 4096;
	const uint32_t nwords = (uint32_t)(bytes / sizeof(uint32_t));
	VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
	host_props |= VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	VkBufferUsageFlags mid_usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	mid_usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;

	struct buffer src = make_buffer(t, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props);
	struct buffer mid = make_buffer(t, bytes, mid_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	struct buffer dst = make_buffer(t, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props);
	struct buffer qres = make_buffer(t, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props);

	uint32_t *src_map = NULL, *dst_map = NULL;
	uint64_t *qres_map = NULL;
	CHECK(vkMapMemory(t->device, src.memory, 0, bytes, 0, (void **)&src_map));
	CHECK(vkMapMemory(t->device, dst.memory, 0, bytes, 0, (void **)&dst_map));
	CHECK(vkMapMemory(t->device, qres.memory, 0, 16, 0, (void **)&qres_map));

	VkQueryPoolCreateInfo qpci = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
	                              .queryType = VK_QUERY_TYPE_TIMESTAMP,
	                              .queryCount = 2};
	VkQueryPool qp = VK_NULL_HANDLE;
	CHECK(vkCreateQueryPool(t->device, &qpci, NULL, &qp));

	VkCommandBuffer cmd = VK_NULL_HANDLE;
	VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                    .commandPool = t->pool,
	                                    .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	                                    .commandBufferCount = 1};
	CHECK(vkAllocateCommandBuffers(t->device, &cbai, &cmd));

	VkFence fence = VK_NULL_HANDLE;
	VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	CHECK(vkCreateFence(t->device, &fci, NULL, &fence));

	for (uint32_t iter = 0; iter < 32; iter++) {
		const uint32_t seed = (iter + 1u) * 0x01010101u;
		for (uint32_t i = 0; i < nwords; i++) {
			src_map[i] = seed ^ (i * 0x9e3779b9u);
			dst_map[i] = 0xdeadbeefu;
		}
		qres_map[0] = 0;
		qres_map[1] = 0;

		CHECK(vkResetCommandBuffer(cmd, 0));
		VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		                               .flags =
		                                       VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
		CHECK(vkBeginCommandBuffer(cmd, &bi));
		vkCmdResetQueryPool(cmd, qp, 0, 2);
		vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
		VkBufferCopy copy = {.size = bytes};
		vkCmdCopyBuffer(cmd, src.handle, mid.handle, 1, &copy);
		barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
		vkCmdCopyBuffer(cmd, mid.handle, dst.handle, 1, &copy);
		vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
		VkQueryResultFlags qflags = VK_QUERY_RESULT_64_BIT;
		qflags |= VK_QUERY_RESULT_WAIT_BIT;
		vkCmdCopyQueryPoolResults(cmd, qp, 0, 2, qres.handle, 0, 8, qflags);
		barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cmd));

		CHECK(vkResetFences(t->device, 1, &fence));
		VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		                   .commandBufferCount = 1,
		                   .pCommandBuffers = &cmd};
		CHECK(vkQueueSubmit(t->queue, 1, &si, fence));
		CHECK(vkWaitForFences(t->device, 1, &fence, VK_TRUE, WAIT_NS));

		for (uint32_t i = 0; i < nwords; i++) {
			const uint32_t want = seed ^ (i * 0x9e3779b9u);
			if (dst_map[i] != want)
				FAIL("GART L2 coherency iter %u word %u: got %#x, expected %#x",
				     iter, i, dst_map[i], want);
		}
		if (qres_map[0] == 0 || qres_map[1] < qres_map[0])
			FAIL("query pool wait iter %u: bad timestamps %" PRIu64 " -> %" PRIu64,
			     iter, qres_map[0], qres_map[1]);
		uint64_t host_ts[2] = {0, 0};
		CHECK(vkGetQueryPoolResults(t->device, qp, 0, 2, sizeof(host_ts), host_ts,
		                            sizeof(uint64_t),
		                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
		if (host_ts[0] != qres_map[0] || host_ts[1] != qres_map[1])
			FAIL("host vkGetQueryPoolResults iter %u mismatch: %" PRIu64 "/%" PRIu64
			     " vs %" PRIu64 "/%" PRIu64,
			     iter, host_ts[0], host_ts[1], qres_map[0], qres_map[1]);
	}

	/* Verify host vkResetQueryPool + non-blocking VK_NOT_READY + GPU write + WAIT_BIT
	 * readback on uncached host-mapped GART. */
	vkResetQueryPool(t->device, qp, 0, 2);
	uint64_t reset_ts[2] = {0, 0};
	VkResult nr = vkGetQueryPoolResults(t->device, qp, 0, 2, sizeof(reset_ts), reset_ts,
	                                    sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
	if (nr != VK_NOT_READY)
		FAIL("expected VK_NOT_READY after host vkResetQueryPool, got %d", nr);

	/* The pool stays host-reset: the GPU only writes the timestamps. */
	CHECK(vkResetCommandBuffer(cmd, 0));
	VkCommandBufferBeginInfo post_bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	                                    .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	CHECK(vkBeginCommandBuffer(cmd, &post_bi));
	vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
	vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
	CHECK(vkEndCommandBuffer(cmd));
	CHECK(vkResetFences(t->device, 1, &fence));
	VkSubmitInfo post_si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                        .commandBufferCount = 1,
	                        .pCommandBuffers = &cmd};
	CHECK(vkQueueSubmit(t->queue, 1, &post_si, fence));
	CHECK(vkWaitForFences(t->device, 1, &fence, VK_TRUE, WAIT_NS));
	uint64_t post_ts[2] = {0, 0};
	CHECK(vkGetQueryPoolResults(t->device, qp, 0, 2, sizeof(post_ts), post_ts, sizeof(uint64_t),
	                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
	if (post_ts[0] == 0 || post_ts[1] < post_ts[0])
		FAIL("host-reset query pool timestamps invalid after GPU write: %" PRIu64
		     " -> %" PRIu64,
		     post_ts[0], post_ts[1]);

	vkDestroyFence(t->device, fence, NULL);
	vkFreeCommandBuffers(t->device, t->pool, 1, &cmd);
	vkDestroyQueryPool(t->device, qp, NULL);
	vkUnmapMemory(t->device, qres.memory);
	vkUnmapMemory(t->device, dst.memory);
	vkUnmapMemory(t->device, src.memory);
	vkDestroyBuffer(t->device, qres.handle, NULL);
	vkFreeMemory(t->device, qres.memory, NULL);
	vkDestroyBuffer(t->device, dst.handle, NULL);
	vkFreeMemory(t->device, dst.memory, NULL);
	vkDestroyBuffer(t->device, mid.handle, NULL);
	vkFreeMemory(t->device, mid.memory, NULL);
	vkDestroyBuffer(t->device, src.handle, NULL);
	vkFreeMemory(t->device, src.memory, NULL);
	puts("[PASS] GART L2 coherency (32 rounds) + uncached VkQueryPool WAIT_BIT");
}

/* Verify host-to-GPU vkCmdWaitEvents / vkCmdWaitEvents2 coherency on L2-cached GART.
 * Pre-warms GPU L2 with an initial pattern inside the same command buffer, signals
 * ev_prewarmed so the host knows both the submit preamble and the pre-warm copy have
 * retired, overwrites the same GART buffer on the CPU, then signals ev_host_ready.
 * Without L2_SYSMEM_INVALIDATE after the event acquire, the post-wait copy would read
 * stale L2 lines instead of the newly written CPU pattern. */
static void test_gart_l2_host_wait_event(const struct test *t)
{
	const VkDeviceSize bytes = 4096;
	const uint32_t nwords = (uint32_t)(bytes / sizeof(uint32_t));
	VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
	host_props |= VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

	struct buffer src = make_buffer(t, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props);
	struct buffer pre = make_buffer(t, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props);
	struct buffer post = make_buffer(t, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props);

	uint32_t *src_map = NULL, *pre_map = NULL, *post_map = NULL;
	CHECK(vkMapMemory(t->device, src.memory, 0, bytes, 0, (void **)&src_map));
	CHECK(vkMapMemory(t->device, pre.memory, 0, bytes, 0, (void **)&pre_map));
	CHECK(vkMapMemory(t->device, post.memory, 0, bytes, 0, (void **)&post_map));

	VkEventCreateInfo eci = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
	VkEvent ev_prewarmed = VK_NULL_HANDLE, ev_host_ready = VK_NULL_HANDLE;
	CHECK(vkCreateEvent(t->device, &eci, NULL, &ev_prewarmed));
	CHECK(vkCreateEvent(t->device, &eci, NULL, &ev_host_ready));

	VkCommandBuffer cmd = VK_NULL_HANDLE;
	VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                    .commandPool = t->pool,
	                                    .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	                                    .commandBufferCount = 1};
	CHECK(vkAllocateCommandBuffers(t->device, &cbai, &cmd));

	VkFence fence = VK_NULL_HANDLE;
	VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	CHECK(vkCreateFence(t->device, &fci, NULL, &fence));

	for (uint32_t pass = 0; pass < 3; pass++) {
		const uint32_t pat_before = 0x11111111u ^ (pass * 0x01020304u);
		const uint32_t pat_after = 0x22222222u ^ (pass * 0x05060708u);
		for (uint32_t i = 0; i < nwords; i++) {
			src_map[i] = pat_before;
			pre_map[i] = 0xdeadbeefu;
			post_map[i] = 0xdeadbeefu;
		}
		CHECK(vkResetEvent(t->device, ev_prewarmed));
		CHECK(vkResetEvent(t->device, ev_host_ready));
		CHECK(vkResetCommandBuffer(cmd, 0));

		VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		                               .flags =
		                                       VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
		CHECK(vkBeginCommandBuffer(cmd, &bi));
		VkBufferCopy copy = {.size = bytes};
		vkCmdCopyBuffer(cmd, src.handle, pre.handle, 1, &copy);
		vkCmdSetEvent(cmd, ev_prewarmed, VK_PIPELINE_STAGE_TRANSFER_BIT);
		if (pass == 0) {
			VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			                      .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
			                      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
			vkCmdWaitEvents(cmd, 1, &ev_host_ready, VK_PIPELINE_STAGE_HOST_BIT,
			                VK_PIPELINE_STAGE_TRANSFER_BIT, 1, &mb, 0, NULL, 0, NULL);
		} else if (pass == 1) {
			VkMemoryBarrier2 mb2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			                        .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
			                        .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
			                        .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
			                        .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT};
			VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			                        .memoryBarrierCount = 1,
			                        .pMemoryBarriers = &mb2};
			vkCmdWaitEvents2(cmd, 1, &ev_host_ready, &dep);
		} else {
			vkCmdWaitEvents(cmd, 1, &ev_host_ready, VK_PIPELINE_STAGE_HOST_BIT,
			                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, NULL, 0, NULL, 0, NULL);
		}
		vkCmdCopyBuffer(cmd, src.handle, post.handle, 1, &copy);
		barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cmd));

		CHECK(vkResetFences(t->device, 1, &fence));
		VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		                   .commandBufferCount = 1,
		                   .pCommandBuffers = &cmd};
		CHECK(vkQueueSubmit(t->queue, 1, &si, fence));

		uint64_t start_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC);
		for (;;) {
			VkResult ev_rc = vkGetEventStatus(t->device, ev_prewarmed);
			if (ev_rc == VK_EVENT_SET)
				break;
			if (ev_rc != VK_EVENT_RESET)
				FAIL("vkGetEventStatus(ev_prewarmed) returned %d", (int)ev_rc);
			if (clock_gettime_nsec_np(CLOCK_MONOTONIC) - start_ns > WAIT_NS)
				FAIL("timed out waiting for GPU pre-warm event on pass %u", pass);
			usleep(100);
		}

		for (uint32_t i = 0; i < nwords; i++)
			src_map[i] = pat_after;
		CHECK(vkSetEvent(t->device, ev_host_ready));
		CHECK(vkWaitForFences(t->device, 1, &fence, VK_TRUE, WAIT_NS));

		for (uint32_t i = 0; i < nwords; i++) {
			if (pre_map[i] != pat_before)
				FAIL("host wait event pass %u pre word %u: got %#x, expected %#x",
				     pass, i, pre_map[i], pat_before);
			if (post_map[i] != pat_after)
				FAIL("host wait event pass %u post word %u: got %#x, expected %#x",
				     pass, i, post_map[i], pat_after);
		}
	}

	vkDestroyFence(t->device, fence, NULL);
	vkFreeCommandBuffers(t->device, t->pool, 1, &cmd);
	vkDestroyEvent(t->device, ev_host_ready, NULL);
	vkDestroyEvent(t->device, ev_prewarmed, NULL);
	vkUnmapMemory(t->device, post.memory);
	vkUnmapMemory(t->device, pre.memory);
	vkUnmapMemory(t->device, src.memory);
	vkDestroyBuffer(t->device, post.handle, NULL);
	vkFreeMemory(t->device, post.memory, NULL);
	vkDestroyBuffer(t->device, pre.handle, NULL);
	vkFreeMemory(t->device, pre.memory, NULL);
	vkDestroyBuffer(t->device, src.handle, NULL);
	vkFreeMemory(t->device, src.memory, NULL);
	puts("[PASS] GART L2 host-to-GPU vkCmdWaitEvents/vkCmdWaitEvents2 coherency (3 passes)");
}

struct mirror_push_constants {
	uint32_t mode;
	uint32_t count;
	uint64_t bda_ro;
	uint64_t bda_rw;
};

static uint32_t find_mem_type_exact_or_fallback(const VkPhysicalDeviceMemoryProperties *mp,
                                                uint32_t bits, VkMemoryPropertyFlags want,
                                                VkMemoryPropertyFlags forbid)
{
	for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
		if (!(bits & (1u << i)))
			continue;
		const VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
		if ((f & want) == want && (f & forbid) == 0)
			return i;
	}
	for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
		if (!(bits & (1u << i)))
			continue;
		if ((mp->memoryTypes[i].propertyFlags & want) == want)
			return i;
	}
	FAIL("no compatible memory type: bits=%#x want=%#x", bits, want);
}

static struct buffer make_typed_buffer(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                                       VkDeviceSize size, VkBufferUsageFlags usage,
                                       VkMemoryPropertyFlags want, VkMemoryPropertyFlags forbid,
                                       bool bda)
{
	struct buffer b = {0};
	VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
	                          .size = size,
	                          .usage = usage,
	                          .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
	CHECK(vkCreateBuffer(dev, &bci, NULL, &b.handle));
	VkMemoryRequirements req;
	vkGetBufferMemoryRequirements(dev, b.handle, &req);
	VkMemoryAllocateFlagsInfo mafi = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
	                                  .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
	VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                            .pNext = bda ? &mafi : NULL,
	                            .allocationSize = req.size,
	                            .memoryTypeIndex = find_mem_type_exact_or_fallback(
					    mp, req.memoryTypeBits, want, forbid)};
	CHECK(vkAllocateMemory(dev, &mai, NULL, &b.memory));
	CHECK(vkBindBufferMemory(dev, b.handle, b.memory, 0));
	return b;
}

static void destroy_typed_buffer(VkDevice dev, struct buffer b)
{
	vkDestroyBuffer(dev, b.handle, NULL);
	vkFreeMemory(dev, b.memory, NULL);
}

/* All 7 mandatory live RTX 3090 correctness gates for Phase 2 mirrored Upload GART. */
static void test_mirrored_upload_gart_gates(const struct test *t)
{
	const float prio = 1.0f;
	VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
	                               .queueFamilyIndex = t->family,
	                               .queueCount = 1,
	                               .pQueuePriorities = &prio};
	VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
		.bufferDeviceAddress = VK_TRUE};
	VkPhysicalDeviceSynchronization2Features sync2_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
		.pNext = &bda_feat,
		.synchronization2 = VK_TRUE};
	VkPhysicalDeviceShaderAtomicFloatFeaturesEXT float_atom_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
		.pNext = &sync2_feat,
		.shaderBufferFloat32AtomicAdd = VK_TRUE};
	VkPhysicalDeviceTimelineSemaphoreFeatures tl_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
		.pNext = &float_atom_feat,
		.timelineSemaphore = VK_TRUE};
	const char *atomic_float_ext = VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME;
	VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
	                          .pNext = &tl_feat,
	                          .queueCreateInfoCount = 1,
	                          .pQueueCreateInfos = &qci,
	                          .enabledExtensionCount = 1,
	                          .ppEnabledExtensionNames = &atomic_float_ext};
	VkDevice dev = VK_NULL_HANDLE;
	CHECK(vkCreateDevice(t->physical, &dci, NULL, &dev));
	VkQueue q = VK_NULL_HANDLE;
	vkGetDeviceQueue(dev, t->family, 0, &q);

	const VkMemoryPropertyFlags upload_want =
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	const VkMemoryPropertyFlags upload_forbid = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
	const VkMemoryPropertyFlags readback_want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
	                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
	                                            VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

	/* Buffers for Gates 1-7 */
	struct buffer ubo_buf = make_typed_buffer(dev, &t->memory, 4096,
	                                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
	                                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT |
	                                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
	                                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	                                          upload_want, upload_forbid, true);
	const uint32_t gate5_pages = 3000u; /* 1500 disjoint even 4 KiB dirty pages */
	struct buffer ro_buf = make_typed_buffer(
		dev, &t->memory, (VkDeviceSize)gate5_pages * 4096ull,
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
			VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		upload_want, upload_forbid, true);
	struct buffer rw_buf = make_typed_buffer(dev, &t->memory, 4096,
	                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                                                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	                                         upload_want, upload_forbid, true);
	struct buffer bda_buf = make_typed_buffer(dev, &t->memory, 4096,
	                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                                                  VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
	                                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT |
	                                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	                                          upload_want, upload_forbid, true);
	struct buffer utb_buf =
		make_typed_buffer(dev, &t->memory, 4096, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
	                          upload_want, upload_forbid, false);
	struct buffer vram_src = make_typed_buffer(
		dev, &t->memory, 4096,
		VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
			VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, true);
	struct buffer out_buf = make_typed_buffer(dev, &t->memory, 16384,
	                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
	                                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                                          readback_want, 0, false);

	uint32_t *ubo_map = NULL, *ro_map = NULL, *rw_map = NULL, *bda_map = NULL, *utb_map = NULL,
		 *out_map = NULL;
	CHECK(vkMapMemory(dev, ubo_buf.memory, 0, 4096, 0, (void **)&ubo_map));
	CHECK(vkMapMemory(dev, ro_buf.memory, 0, (VkDeviceSize)gate5_pages * 4096ull, 0,
	                  (void **)&ro_map));
	CHECK(vkMapMemory(dev, rw_buf.memory, 0, 4096, 0, (void **)&rw_map));
	CHECK(vkMapMemory(dev, bda_buf.memory, 0, 4096, 0, (void **)&bda_map));
	CHECK(vkMapMemory(dev, utb_buf.memory, 0, 4096, 0, (void **)&utb_map));
	CHECK(vkMapMemory(dev, out_buf.memory, 0, 16384, 0, (void **)&out_map));

	const char *mirror_env = getenv("NVK_MACNV_MIRROR");
	if (mirror_env && strcmp(mirror_env, "1") == 0 && t->memory.memoryTypeCount != 3u)
		FAIL("NVK_MACNV_MIRROR=1 expected 3 memory types, got %u",
		     t->memory.memoryTypeCount);

	VkBufferDeviceAddressInfo ubo_bdai = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                      .buffer = ubo_buf.handle};
	const uint64_t ubo_addr = vkGetBufferDeviceAddress(dev, &ubo_bdai);
	if (!ubo_addr)
		FAIL("vkGetBufferDeviceAddress(ubo_buf) returned 0");
	if (t->memory.memoryTypeCount == 3u &&
	    (ubo_addr < MACNV_VK_MIRROR_VA_START || ubo_addr >= MACNV_VK_MIRROR_VA_END))
		FAIL("Type 1 ubo_buf BDA %#llx outside mirrored [128, 160) GiB window",
		     (unsigned long long)ubo_addr);
	VkBufferDeviceAddressInfo bdai = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                  .buffer = bda_buf.handle};
	const uint64_t bda_addr = vkGetBufferDeviceAddress(dev, &bdai);
	if (!bda_addr)
		FAIL("vkGetBufferDeviceAddress returned 0");
	if (t->memory.memoryTypeCount == 3u &&
	    (bda_addr < MACNV_VK_MIRROR_VA_START || bda_addr >= MACNV_VK_MIRROR_VA_END))
		FAIL("Type 1 BDA %#llx outside mirrored [128, 160) GiB window",
		     (unsigned long long)bda_addr);
	VkBufferDeviceAddressInfo vram_bdai = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = vram_src.handle};
	const uint64_t vram_va = vkGetBufferDeviceAddress(dev, &vram_bdai);
	if (!vram_va)
		FAIL("vkGetBufferDeviceAddress(vram_src) returned 0");

	VkBufferViewCreateInfo bvci = {.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
	                               .buffer = utb_buf.handle,
	                               .format = VK_FORMAT_R32_UINT,
	                               .offset = 0,
	                               .range = 4096};
	VkBufferView utb_view = VK_NULL_HANDLE;
	CHECK(vkCreateBufferView(dev, &bvci, NULL, &utb_view));

	VkDescriptorSetLayoutBinding bindings[5] = {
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
		{.binding = 3,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
		{.binding = 4,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
	};
	VkDescriptorSetLayoutCreateInfo dslci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 5,
		.pBindings = bindings};
	VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
	CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

	VkDescriptorPoolSize pool_sizes[3] = {
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 2},
		{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 7},
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, .descriptorCount = 1},
	};
	VkDescriptorPoolCreateInfo dpci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
	                                   .maxSets = 3,
	                                   .poolSizeCount = 3,
	                                   .pPoolSizes = pool_sizes};
	VkDescriptorPool dp = VK_NULL_HANDLE;
	CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
	VkDescriptorSetLayout dsl_triple[3] = {dsl, dsl, dsl};
	VkDescriptorSetAllocateInfo dsai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
	                                    .descriptorPool = dp,
	                                    .descriptorSetCount = 3,
	                                    .pSetLayouts = dsl_triple};
	VkDescriptorSet dsets[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
	CHECK(vkAllocateDescriptorSets(dev, &dsai, dsets));
	VkDescriptorSet dset = dsets[0];
	VkDescriptorSet dset_aba = dsets[1];
	VkDescriptorSet dset_s2 = dsets[2];

	VkDescriptorBufferInfo dbi_ubo = {.buffer = ubo_buf.handle, .range = 4096};
	VkDescriptorBufferInfo dbi_ro = {.buffer = ro_buf.handle,
	                                 .range = (VkDeviceSize)gate5_pages * 4096ull};
	VkDescriptorBufferInfo dbi_rw = {.buffer = rw_buf.handle, .range = 4096};
	VkDescriptorBufferInfo dbi_out = {.buffer = out_buf.handle, .range = 16384};
	VkWriteDescriptorSet writes[5] = {
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = dset,
	         .dstBinding = 0,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .pBufferInfo = &dbi_ubo},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = dset,
	         .dstBinding = 1,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .pBufferInfo = &dbi_ro},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = dset,
	         .dstBinding = 2,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .pBufferInfo = &dbi_rw},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = dset,
	         .dstBinding = 3,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
	         .pTexelBufferView = &utb_view},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = dset,
	         .dstBinding = 4,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .pBufferInfo = &dbi_out},
	};
	vkUpdateDescriptorSets(dev, 5, writes, 0, NULL);

	VkDescriptorBufferInfo dbi_bda_alias = {.buffer = bda_buf.handle, .range = 4096};
	VkWriteDescriptorSet aba_writes[3] = {
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = dset_aba,
	         .dstBinding = 0,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .pBufferInfo = &dbi_bda_alias},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = dset_aba,
	         .dstBinding = 1,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .pBufferInfo = &dbi_bda_alias},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = dset_aba,
	         .dstBinding = 4,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .pBufferInfo = &dbi_out},
	};
	vkUpdateDescriptorSets(dev, 3, aba_writes, 0, NULL);

	VkDescriptorBufferInfo dbi_out_s2 = {
		.buffer = out_buf.handle, .offset = 8192, .range = 4096};
	VkWriteDescriptorSet s2_writes[2] = {
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = dset_s2,
	         .dstBinding = 1,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .pBufferInfo = &dbi_ro},
		{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
	         .dstSet = dset_s2,
	         .dstBinding = 4,
	         .descriptorCount = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .pBufferInfo = &dbi_out_s2},
	};
	vkUpdateDescriptorSets(dev, 2, s2_writes, 0, NULL);

	VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
	                           .offset = 0,
	                           .size = sizeof(struct mirror_push_constants)};
	VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
	                                   .setLayoutCount = 1,
	                                   .pSetLayouts = &dsl,
	                                   .pushConstantRangeCount = 1,
	                                   .pPushConstantRanges = &pcr};
	VkPipelineLayout playout = VK_NULL_HANDLE;
	CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &playout));

	VkShaderModule smod = load_shader(dev, "build/nvk.mirror.comp.spv");
	VkComputePipelineCreateInfo cpci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = smod,
	                  .pName = "main"},
		.layout = playout};
	VkPipeline pipe = VK_NULL_HANDLE;
	CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));
	vkDestroyShaderModule(dev, smod, NULL);

	VkShaderModule cas_smod = load_shader(dev, "build/nvk.mirror_cas.comp.spv");
	VkComputePipelineCreateInfo cas_cpci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = cas_smod,
	                  .pName = "main"},
		.layout = playout};
	VkPipeline pipe_cas = VK_NULL_HANDLE;
	CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cas_cpci, NULL, &pipe_cas));
	vkDestroyShaderModule(dev, cas_smod, NULL);

	VkCommandPoolCreateInfo cmdpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
	                                  .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
	                                  .queueFamilyIndex = t->family};
	VkCommandPool cpool = VK_NULL_HANDLE;
	CHECK(vkCreateCommandPool(dev, &cmdpci, NULL, &cpool));
	VkCommandBuffer cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                    .commandPool = cpool,
	                                    .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	                                    .commandBufferCount = 2};
	CHECK(vkAllocateCommandBuffers(dev, &cbai, cbs));
	VkCommandBuffer sec_cb = VK_NULL_HANDLE;
	VkCommandBufferAllocateInfo scbai = {.sType =
	                                             VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                     .commandPool = cpool,
	                                     .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
	                                     .commandBufferCount = 1};
	CHECK(vkAllocateCommandBuffers(dev, &scbai, &sec_cb));

	VkFence fence = VK_NULL_HANDLE;
	VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	CHECK(vkCreateFence(dev, &fci, NULL, &fence));

	VkEvent ev_pre = VK_NULL_HANDLE, ev_go = VK_NULL_HANDLE;
	VkEventCreateInfo eci = {.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
	CHECK(vkCreateEvent(dev, &eci, NULL, &ev_pre));
	CHECK(vkCreateEvent(dev, &eci, NULL, &ev_go));

	const VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

	/* --- Gate 1: Post-submit HOST_COHERENT UBO update gated by vkSetEvent/vkCmdWaitEvents2 --- */
	for (uint32_t kind = 0; kind < 2; kind++) {
		const uint32_t v0 = 0x11000000u + kind;
		const uint32_t v1 = 0xaa000000u + kind;
		for (uint32_t i = 0; i < 4; i++)
			ubo_map[i] = v0 + i;
		memset(out_map, 0, 64);
		CHECK(vkResetEvent(dev, ev_pre));
		CHECK(vkResetEvent(dev, ev_go));
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &dset, 0, NULL);
		struct mirror_push_constants pc = {.mode = 0, .count = 4};
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc),
		                   &pc);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
		VkBufferCopy save_pre = {.srcOffset = 0, .dstOffset = 16, .size = 16};
		vkCmdCopyBuffer(cbs[0], out_buf.handle, out_buf.handle, 1, &save_pre);
		vkCmdSetEvent(cbs[0], ev_pre, VK_PIPELINE_STAGE_TRANSFER_BIT);
		if (kind == 0) {
			VkBufferMemoryBarrier2 bb = {
				.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
				.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
				.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
				.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
				.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
				.buffer = ubo_buf.handle,
				.offset = 0,
				.size = 4096};
			VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			                        .bufferMemoryBarrierCount = 1,
			                        .pBufferMemoryBarriers = &bb};
			vkCmdWaitEvents2(cbs[0], 1, &ev_go, &dep);
		} else {
			VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			                       .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
			                       .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
			                       .dstStageMask =
			                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			                       .dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT};
			VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			                        .memoryBarrierCount = 1,
			                        .pMemoryBarriers = &mb};
			vkCmdWaitEvents2(cbs[0], 1, &ev_go, &dep);
		}
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		                   .commandBufferCount = 1,
		                   .pCommandBuffers = &cbs[0]};
		CHECK(vkQueueSubmit(q, 1, &si, fence));
		uint64_t t0 = clock_gettime_nsec_np(CLOCK_MONOTONIC);
		while (vkGetEventStatus(dev, ev_pre) != VK_EVENT_SET) {
			if (clock_gettime_nsec_np(CLOCK_MONOTONIC) - t0 > WAIT_NS)
				FAIL("Gate 1 (kind=%u) timed out waiting for ev_pre", kind);
			usleep(100);
		}
		for (uint32_t i = 0; i < 4; i++)
			ubo_map[i] = v1 + i;
		CHECK(vkSetEvent(dev, ev_go));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4; i++) {
			if (out_map[4 + i] != v0 + i || out_map[i] != v1 + i)
				FAIL("Gate 1 (kind=%u) idx %u: pre=%#x (want %#x) post=%#x (want "
				     "%#x)",
				     kind, i, out_map[4 + i], v0 + i, out_map[i], v1 + i);
		}
	}
	puts("[PASS] mirror Gate 1: post-submit UBO update via vkSetEvent/vkCmdWaitEvents2");

	/* --- Gate 2: GPU transfer writes -> mirrored UBO/readonly SSBO (intra + pipelined + ABA) --- */
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdFillBuffer(cbs[0], vram_src.handle, 0, 16, 0x33445566u);
	barrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	VkBufferCopy cp_ubo = {.srcOffset = 0, .dstOffset = 0, .size = 16};
	vkCmdCopyBuffer(cbs[0], vram_src.handle, ubo_buf.handle, 1, &cp_ubo);
	uint32_t upd_val = 0x778899aau;
	vkCmdUpdateBuffer(cbs[0], ro_buf.handle, 0, 4, &upd_val);
	vkCmdFillBuffer(cbs[0], ro_buf.handle, 4096, 4096, 0x11223344u);
	barrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	        VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	struct mirror_push_constants pc2a = {.mode = 0, .count = 4};
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a), &pc2a);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	VkBufferCopy cp_save = {.srcOffset = 0, .dstOffset = 16, .size = 16};
	vkCmdCopyBuffer(cbs[0], out_buf.handle, out_buf.handle, 1, &cp_save);
	struct mirror_push_constants pc2b = {.mode = 1, .count = 2};
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2b), &pc2b);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetFences(dev, 1, &fence));
	VkSubmitInfo si2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                    .commandBufferCount = 1,
	                    .pCommandBuffers = &cbs[0]};
	CHECK(vkQueueSubmit(q, 1, &si2, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (out_map[4] != 0x33445566u || out_map[0] != 0x778899aau || out_map[1] != 0x11223344u)
		FAIL("Gate 2a intra-submit transfer mismatch: ubo=%#x ro0=%#x ro1=%#x", out_map[4],
		     out_map[0], out_map[1]);

	/* Gate 2b: pipelined NOREPLY across two submits + ABA overwrite back to old value */
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdFillBuffer(cbs[0], ubo_buf.handle, 0, 16, 0xdeadc0deu);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetCommandBuffer(cbs[1], 0));
	CHECK(vkBeginCommandBuffer(cbs[1], &bi));
	vkCmdBindPipeline(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(cbs[1], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a), &pc2a);
	vkCmdDispatch(cbs[1], 1, 1, 1);
	barrier(cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[1]));
	CHECK(vkResetFences(dev, 1, &fence));
	VkSubmitInfo si2_a = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                      .commandBufferCount = 1,
	                      .pCommandBuffers = &cbs[0]};
	VkSubmitInfo si2_b = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                      .commandBufferCount = 1,
	                      .pCommandBuffers = &cbs[1]};
	CHECK(vkQueueSubmit(q, 1, &si2_a, VK_NULL_HANDLE));
	CHECK(vkQueueSubmit(q, 1, &si2_b, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (out_map[0] != 0xdeadc0deu || ubo_map[0] != 0xdeadc0deu)
		FAIL("Gate 2b pipelined transfer mismatch: out=%#x host=%#x", out_map[0],
		     ubo_map[0]);
	/* ABA: CPU restores pre-fill value 0x33445566; next submit must NOT see stale 0xdeadc0de. */
	for (uint32_t i = 0; i < 4; i++)
		ubo_map[i] = 0x33445566u;
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_b, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (out_map[0] != 0x33445566u)
		FAIL("Gate 2b ABA mismatch: got %#x, expected 0x33445566", out_map[0]);

	/* Gate 2c: sibling primary CB[0] (non-teed transfer & cmpxchg/xchg) + CB[1] (global
	 * VkMemoryBarrier + UBO read from +64 GiB) in ONE vkQueueSubmit, plus same-CB CAS/xchg. */
	memset(ubo_map, 0, 16);
	memset(out_map, 0, 16);
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_b, fence)); /* baseline: +64 GiB UBO = {0,0,0,0} */
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (out_map[0] != 0u)
		FAIL("Gate 2c baseline mismatch: got %#x, expected 0", out_map[0]);

	/* Same-CB: cmpxchg/xchg shader -> global SHADER_WRITE barrier -> UBO read (+64 GiB). */
	struct mirror_push_constants pc_cas = {.mode = 0, .count = 64, .bda_rw = ubo_addr};
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cas);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_cas),
	                   &pc_cas);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_UNIFORM_READ_BIT);
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a), &pc2a);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (ubo_map[0] != 64u || out_map[0] != 64u || ubo_map[1] != 0x55aa1234u ||
	    out_map[1] != 0x55aa1234u || out_map[2] != ubo_map[2] ||
	    (out_map[2] & 0xffff0000u) != 0x22330000u)
		FAIL("Gate 2c same-CB cmpxchg/xchg mismatch: ubo={%u,%#x,%#x} out={%u,%#x,%#x}",
		     ubo_map[0], ubo_map[1], ubo_map[2], out_map[0], out_map[1], out_map[2]);

	/* Sibling primary CB[0] (cmpxchg/xchg) + CB[1] (global barrier + UBO read) in ONE submit. */
	memset(ubo_map, 0, 16);
	memset(out_map, 0, 16);
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_b, fence)); /* re-sync +64 GiB to 0 */
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cas);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_cas),
	                   &pc_cas);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetCommandBuffer(cbs[1], 0));
	CHECK(vkBeginCommandBuffer(cbs[1], &bi));
	barrier(cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_UNIFORM_READ_BIT);
	vkCmdBindPipeline(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(cbs[1], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a), &pc2a);
	vkCmdDispatch(cbs[1], 1, 1, 1);
	barrier(cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[1]));
	VkCommandBuffer sib_pair[2] = {cbs[0], cbs[1]};
	VkSubmitInfo si2_sib = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                        .commandBufferCount = 2,
	                        .pCommandBuffers = sib_pair};
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_sib, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (ubo_map[0] != 64u || out_map[0] != 64u || ubo_map[1] != 0x55aa1234u ||
	    out_map[1] != 0x55aa1234u || out_map[2] != ubo_map[2] ||
	    (out_map[2] & 0xffff0000u) != 0x22330000u)
		FAIL("Gate 2c sibling-CB cmpxchg/xchg mismatch: ubo={%u,%#x,%#x} out={%u,%#x,%#x}",
		     ubo_map[0], ubo_map[1], ubo_map[2], out_map[0], out_map[1], out_map[2]);

	/* Sibling primary CB[0] (vkCmdCopyBuffer to mirrored GART) + CB[1] (global barrier + UBO). */
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdFillBuffer(cbs[0], vram_src.handle, 0, 16, 0xfeedfaceu);
	barrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	vkCmdCopyBuffer(cbs[0], vram_src.handle, ubo_buf.handle, 1, &cp_ubo);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetCommandBuffer(cbs[1], 0));
	CHECK(vkBeginCommandBuffer(cbs[1], &bi));
	barrier(cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_UNIFORM_READ_BIT);
	vkCmdBindPipeline(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(cbs[1], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a), &pc2a);
	vkCmdDispatch(cbs[1], 1, 1, 1);
	barrier(cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[1]));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_sib, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (out_map[0] != 0xfeedfaceu || ubo_map[0] != 0xfeedfaceu)
		FAIL("Gate 2c sibling-CB copy mismatch: out=%#x ubo=%#x", out_map[0], ubo_map[0]);
	/* Mixed atomicAdd + atomicMax + float atomicAdd (fadd) on mirrored GART: canonical-only
	 * execution + CE resync must keep canonical GART and +64 GiB UBO mirror bit-identical. */
	memset(ubo_map, 0, 16);
	memset(out_map, 0, 16);
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_b, fence)); /* re-sync +64 GiB to 0 */
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	struct mirror_push_constants pc_mixed = {.mode = 1, .count = 64, .bda_rw = ubo_addr};
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cas);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_mixed),
	                   &pc_mixed);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_UNIFORM_READ_BIT);
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a), &pc2a);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (ubo_map[0] < 163u || out_map[0] != ubo_map[0] || ubo_map[1] == 0u ||
	    out_map[1] != ubo_map[1])
		FAIL("Gate 2c mixed atomicAdd+atomicMax+fadd mismatch: ubo={%u,%#x} out={%u,%#x}",
		     ubo_map[0], ubo_map[1], out_map[0], out_map[1]);

	puts("[PASS] mirror Gate 2: GPU transfer + mixed/CAS/fadd atomics + sibling primary CBs "
	     "(intra + pipelined + ABA)");

	/* --- Gate 3 & Gate 4: Writable SSBO/BDA atomics + stores on Type 1 -> CPU & BDA RO read --- */
	memset(rw_map, 0, 4096);
	memset(bda_map, 0, 4096);
	memset(out_map, 0, 4096);
	struct mirror_push_constants pc3_pre = {.mode = 5, .count = 65};

	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cas);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	struct mirror_push_constants pc3 = {.mode = 2, .count = 64, .bda_rw = bda_addr};
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3), &pc3);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	VkBufferMemoryBarrier2 bda_bar = {.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
	                                  .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
	                                  .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
	                                  .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
	                                                  VK_PIPELINE_STAGE_2_HOST_BIT,
	                                  .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT |
	                                                   VK_ACCESS_2_HOST_READ_BIT,
	                                  .buffer = bda_buf.handle,
	                                  .offset = 0,
	                                  .size = 4096};
	VkDependencyInfo dep34 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
	                          .bufferMemoryBarrierCount = 1,
	                          .pBufferMemoryBarriers = &bda_bar};
	vkCmdPipelineBarrier2(cbs[0], &dep34);
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	struct mirror_push_constants pc4 = {.mode = 3, .count = 65, .bda_ro = bda_addr};
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc4), &pc4);
	vkCmdDispatch(cbs[0], 2, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (rw_map[0] != 64u || bda_map[0] != 192u)
		FAIL("Gate 3 atomic mismatch: rw[0]=%u (want 64) bda[0]=%u (want 192)", rw_map[0],
		     bda_map[0]);
	for (uint32_t i = 0; i < 64u; i++) {
		if (rw_map[1 + i] != (i ^ 0xa5a50000u) || bda_map[1 + i] != (i ^ 0x5a5a0000u))
			FAIL("Gate 3 store mismatch at %u: rw=%#x bda=%#x", i, rw_map[1 + i],
			     bda_map[1 + i]);
	}
	if (out_map[0] != 192u)
		FAIL("Gate 4 BDA RO atomic read mismatch: got %u, want 192", out_map[0]);
	for (uint32_t i = 0; i < 64u; i++) {
		if (out_map[1 + i] != (i ^ 0x5a5a0000u))
			FAIL("Gate 4 BDA RO store alias mismatch at %u: got %#x, want %#x", i,
			     out_map[1 + i], i ^ 0x5a5a0000u);
	}

	/* Gate 3b: Establish a clean all-zero baseline (draining Gate 3's dirty/non-comm gen),
	 * then run pure store_global (pipe mode=2, NO global_atomic*, NO in-CB mirror barrier)
	 * before CPU restores zeros in bda_map. Only NVK_MIRROR_GPU_WRITE_FLAG_VA can arm
	 * MIRROR_DRAIN on the subsequent read so UBO/RoSsbo aliases see 0, not stale VRAM. */
	memset(rw_map, 0, 4096);
	memset(bda_map, 0, 4096);
	memset(out_map, 0xff, 65u * sizeof(uint32_t));
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset_aba, 0,
	                        NULL);
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3_pre),
	                   &pc3_pre);
	vkCmdDispatch(cbs[0], 2, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	for (uint32_t i = 0; i < 65u; i++) {
		if (out_map[i] != 0u)
			FAIL("Gate 3b pre-ABA zero check idx %u: got %#x, want 0", i, out_map[i]);
	}

	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3), &pc3);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (bda_map[1] != 0x5a5a0000u)
		FAIL("Gate 3b pure store_global mismatch: bda[1]=%#x, want 0x5a5a0000", bda_map[1]);

	memset(bda_map, 0, 4096);
	memset(out_map, 0xff, 65u * sizeof(uint32_t));
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset_aba, 0,
	                        NULL);
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc3_pre),
	                   &pc3_pre);
	vkCmdDispatch(cbs[0], 2, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	vkCmdCopyBuffer(cbs[0], out_buf.handle, out_buf.handle, 1, &cp_save);
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a), &pc2a);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	for (uint32_t i = 0; i < 4u; i++) {
		if (out_map[i] != 0u)
			FAIL("Gate 3b UBO alias ABA mismatch idx %u: got %#x, want 0", i,
			     out_map[i]);
	}
	for (uint32_t i = 4u; i < 65u; i++) {
		if (out_map[i] != 0u)
			FAIL("Gate 3b RoSsbo alias ABA mismatch idx %u: got %#x, want 0", i,
			     out_map[i]);
	}
	puts("[PASS] mirror Gates 3 & 4: writable SSBO/BDA atomics+stores, ABA & BDA RO aliasing");

	/* --- Gate 5: > 1,024 disjoint 4 KiB dirty runs in one submit (1,500 even pages) --- */
	memset(ro_map, 0, (size_t)gate5_pages * 4096u);
	for (uint32_t i = 0; i < 1500u; i++)
		ro_map[(size_t)(i * 2u) * 1024u] = 0xcafe0000u | i;
	memset(out_map, 0, 16384);
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	struct mirror_push_constants pc5 = {.mode = 1, .count = gate5_pages};
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc5), &pc5);
	vkCmdDispatch(cbs[0], (gate5_pages + 63u) / 64u, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	for (uint32_t i = 0; i < gate5_pages; i++) {
		const uint32_t want = (i & 1u) == 0u ? (0xcafe0000u | (i / 2u)) : 0u;
		if (out_map[i] != want)
			FAIL("Gate 5 page %u mismatch: got %#x, want %#x", i, out_map[i], want);
	}
	puts("[PASS] mirror Gate 5: 1,500 disjoint 4 KiB dirty runs in one submit");

	/* --- Gate 6: UNIFORM_TEXEL_BUFFER read across 4 rounds (L1 texture & TIC cache inval) --- */
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	struct mirror_push_constants pc6 = {.mode = 4, .count = 64};
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc6), &pc6);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	for (uint32_t round = 0; round < 4u; round++) {
		for (uint32_t i = 0; i < 64u; i++)
			utb_map[i] = ((round + 1u) << 16) | i;
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 64u; i++) {
			const uint32_t want = ((round + 1u) << 16) | i;
			if (out_map[i] != want)
				FAIL("Gate 6 UTB round %u idx %u: got %#x, want %#x", round, i,
				     out_map[i], want);
		}
	}
	puts("[PASS] mirror Gate 6: UNIFORM_TEXEL_BUFFER updated across 4 rounds");

	/* --- Gate 7: Secondary CB reuse + 16 MiB mirrored chunk teardown/reuse cycle --- */
	VkCommandBufferInheritanceInfo inh = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
	VkCommandBufferBeginInfo sbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	                                .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
	                                .pInheritanceInfo = &inh};
	CHECK(vkBeginCommandBuffer(sec_cb, &sbi));
	vkCmdBindPipeline(sec_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(sec_cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(sec_cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a), &pc2a);
	vkCmdDispatch(sec_cb, 1, 1, 1);
	CHECK(vkEndCommandBuffer(sec_cb));

	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdExecuteCommands(cbs[0], 1, &sec_cb);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	for (uint32_t r = 0; r < 3u; r++) {
		const uint32_t pat = 0x70000000u + r * 0x100u;
		for (uint32_t i = 0; i < 4u; i++)
			ubo_map[i] = pat + i;
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (out_map[i] != pat + i)
				FAIL("Gate 7 secondary CB round %u idx %u: got %#x, want %#x", r, i,
				     out_map[i], pat + i);
		}
	}
	for (uint32_t c = 0; c < 3u; c++) {
		struct buffer tmp = make_typed_buffer(dev, &t->memory, 16ull << 20,
		                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, upload_want,
		                                      upload_forbid, false);
		uint32_t *tm = NULL;
		CHECK(vkMapMemory(dev, tmp.memory, 0, 4096, 0, (void **)&tm));
		tm[0] = 0xbeef0000u + c;
		vkUnmapMemory(dev, tmp.memory);
		CHECK(vkResetCommandBuffer(cbs[1], 0));
		CHECK(vkBeginCommandBuffer(cbs[1], &bi));
		VkBufferCopy cp_tmp = {.size = 4};
		vkCmdCopyBuffer(cbs[1], tmp.handle, out_buf.handle, 1, &cp_tmp);
		barrier(cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[1]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_b, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		if (out_map[0] != 0xbeef0000u + c)
			FAIL("Gate 7 chunk cycle %u mismatch: got %#x, want %#x", c, out_map[0],
			     0xbeef0000u + c);
		destroy_typed_buffer(dev, tmp);
	}
	puts("[PASS] mirror Gate 7: secondary CB reuse & 16 MiB mirrored chunk teardown/reuse");

	/* --- Gate 8: Freeing an unrelated > 16 MiB mirrored buffer before CB submit (pinning) --- */
	struct buffer tmp_big =
		make_typed_buffer(dev, &t->memory, 20ull << 20, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                          upload_want, upload_forbid, false);
	memset(out_map, 0, 16);
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdFillBuffer(cbs[0], vram_src.handle, 0, 16, 0x1234abcdu);
	barrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	vkCmdCopyBuffer(cbs[0], vram_src.handle, ubo_buf.handle, 1, &cp_ubo);
	barrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_UNIFORM_READ_BIT);
	vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a), &pc2a);
	vkCmdDispatch(cbs[0], 1, 1, 1);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	/* Destroy unrelated 20 MiB mirrored buffer BEFORE submitting cbs[0]. */
	destroy_typed_buffer(dev, tmp_big);
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (out_map[0] != 0x1234abcdu || ubo_map[0] != 0x1234abcdu)
		FAIL("Gate 8 pinned chunk submit mismatch: out=%#x ubo=%#x", out_map[0],
		     ubo_map[0]);
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	puts("[PASS] mirror Gate 8: CB mirror chunk pinning across pre-submit free");

	/* --- Gate 9: Primary-to-secondary & secondary-to-secondary vkCmdExecuteCommands sync --- */
	VkCommandBuffer sec_wr = VK_NULL_HANDLE;
	CHECK(vkAllocateCommandBuffers(dev, &scbai, &sec_wr));
	CHECK(vkResetCommandBuffer(sec_cb, 0));
	CHECK(vkBeginCommandBuffer(sec_cb, &sbi));
	barrier(sec_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_UNIFORM_READ_BIT);
	vkCmdBindPipeline(sec_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(sec_cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdPushConstants(sec_cb, playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a), &pc2a);
	vkCmdDispatch(sec_cb, 1, 1, 1);
	CHECK(vkEndCommandBuffer(sec_cb));

	/* 9a: Primary writes mirrored UBO -> vkCmdExecuteCommands(sec_cb with global barrier) */
	memset(out_map, 0, 16);
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	vkCmdFillBuffer(cbs[0], vram_src.handle, 0, 16, 0x51525354u);
	barrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	vkCmdCopyBuffer(cbs[0], vram_src.handle, ubo_buf.handle, 1, &cp_ubo);
	vkCmdExecuteCommands(cbs[0], 1, &sec_cb);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (out_map[0] != 0x51525354u || ubo_map[0] != 0x51525354u)
		FAIL("Gate 9a primary->secondary mirror sync mismatch: out=%#x ubo=%#x", out_map[0],
		     ubo_map[0]);

	/* 9b: Secondary writes mirrored UBO -> secondary reads after global barrier */
	CHECK(vkBeginCommandBuffer(sec_wr, &sbi));
	vkCmdFillBuffer(sec_wr, vram_src.handle, 0, 16, 0x61626364u);
	barrier(sec_wr, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	vkCmdCopyBuffer(sec_wr, vram_src.handle, ubo_buf.handle, 1, &cp_ubo);
	CHECK(vkEndCommandBuffer(sec_wr));

	memset(out_map, 0, 16);
	CHECK(vkResetCommandBuffer(cbs[0], 0));
	CHECK(vkBeginCommandBuffer(cbs[0], &bi));
	VkCommandBuffer sec_pair[2] = {sec_wr, sec_cb};
	vkCmdExecuteCommands(cbs[0], 2, sec_pair);
	barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cbs[0]));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
	if (out_map[0] != 0x61626364u || ubo_map[0] != 0x61626364u)
		FAIL("Gate 9b secondary->secondary mirror sync mismatch: out=%#x ubo=%#x",
		     out_map[0], ubo_map[0]);
	vkFreeCommandBuffers(dev, cpool, 1, &sec_wr);
	puts("[PASS] mirror Gate 9: primary->secondary & secondary->secondary vkCmdExecuteCommands "
	     "sync");

	/* --- Gate 2d: Pipelined same-queue atomic X -> Y + padding, S2 pipelined, host Y -> X,
	 * S3 read --- */
	{
		VkFence fence_s1 = VK_NULL_HANDLE;
		CHECK(vkCreateFence(dev, &fci, NULL, &fence_s1));
		memset(ubo_map, 0, 16);
		memset(out_map, 0, 16);

		/* Baseline sync so +64 GiB and daemon hashes match X = 0. */
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &dset, 0, NULL);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a),
		                   &pc2a);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		if (out_map[0] != 0u)
			FAIL("Gate 2d baseline mismatch: got %#x, expected 0", out_map[0]);

		/* S1: atomic X -> Y on mirrored ubo_buf + compute padding (disjoint from S2). */
		struct mirror_push_constants pc2d_cas = {
			.mode = 0, .count = 64, .bda_rw = ubo_addr};
		struct mirror_push_constants pc2d_pad = {.mode = 5, .count = 2048};
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cas);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &dset, 0, NULL);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
		                   sizeof(pc2d_cas), &pc2d_cas);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
		                   sizeof(pc2d_pad), &pc2d_pad);
		for (uint32_t pad = 0; pad < 16u; pad++) {
			vkCmdDispatch(cbs[0], 32, 1, 1);
			if (pad + 1u < 16u)
				barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				        VK_ACCESS_SHADER_WRITE_BIT,
				        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				        VK_ACCESS_SHADER_WRITE_BIT);
		}
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));

		/* S2: pipelined read of ro_buf writing disjoint out_buf[8192..] without waiting on
		 * S1. */
		struct mirror_push_constants pc2d_s2 = {.mode = 5, .count = 64};
		CHECK(vkResetCommandBuffer(cbs[1], 0));
		CHECK(vkBeginCommandBuffer(cbs[1], &bi));
		vkCmdBindPipeline(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &dset_s2, 0, NULL);
		vkCmdPushConstants(cbs[1], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2d_s2),
		                   &pc2d_s2);
		vkCmdDispatch(cbs[1], 1, 1, 1);
		barrier(cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[1]));

		CHECK(vkResetFences(dev, 1, &fence_s1));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence_s1));
		CHECK(vkQueueSubmit(q, 1, &si2_b, fence));
		CHECK(vkWaitForFences(dev, 1, &fence_s1, VK_TRUE, WAIT_NS));
		if (ubo_map[0] != 64u || ubo_map[1] != 0x55aa1234u)
			FAIL("Gate 2d S1 atomic mismatch: ubo={%u,%#x}", ubo_map[0], ubo_map[1]);

		/* Host restores Y -> X while S2 may still be in flight / draining, then S3 reads. */
		memset(ubo_map, 0, 16);
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));

		memset(out_map, 0xdd, 16);
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &dset, 0, NULL);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a),
		                   &pc2a);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		if (out_map[0] != 0u || out_map[1] != 0u || out_map[2] != 0u)
			FAIL("Gate 2d ABA restore mismatch: out={%#x,%#x,%#x}", out_map[0],
			     out_map[1], out_map[2]);
		vkDestroyFence(dev, fence_s1, NULL);
		puts("[PASS] mirror Gate 2d: pipelined same-queue atomic hash-ABA");
	}

	/* --- Gate 2e: Live vk-meta-copy-buffer per-block gpu_dirty + disjoint read + ABA --- */
	{
		const VkDeviceSize e_buf_sz = 256ull << 10;
		struct buffer e_buf_a = make_typed_buffer(
			dev, &t->memory, e_buf_sz,
			VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
				VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
			upload_want, upload_forbid, true);
		struct buffer e_buf_b = make_typed_buffer(
			dev, &t->memory, e_buf_sz,
			VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
				VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
			upload_want, upload_forbid, true);
		uint32_t *e_map_a = NULL, *e_map_b = NULL;
		CHECK(vkMapMemory(dev, e_buf_a.memory, 0, 4096, 0, (void **)&e_map_a));
		CHECK(vkMapMemory(dev, e_buf_b.memory, 0, 4096, 0, (void **)&e_map_b));
		const uint64_t e_va_a = vkGetBufferDeviceAddress(
			dev, &(VkBufferDeviceAddressInfo){
				     .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
				     .buffer = e_buf_a.handle});
		const uint64_t e_va_b = vkGetBufferDeviceAddress(
			dev, &(VkBufferDeviceAddressInfo){
				     .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
				     .buffer = e_buf_b.handle});
		if (!e_va_a || !e_va_b || (e_va_a >> 17) == (e_va_b >> 17))
			FAIL("Gate 2e expected distinct 128 KiB blocks: va_a=%#llx va_b=%#llx",
			     (unsigned long long)e_va_a, (unsigned long long)e_va_b);
		if (t->memory.memoryTypeCount == 3u &&
		    (e_va_a < MACNV_VK_MIRROR_VA_START || e_va_a >= MACNV_VK_MIRROR_VA_END ||
		     e_va_b < MACNV_VK_MIRROR_VA_START || e_va_b >= MACNV_VK_MIRROR_VA_END))
			FAIL("Gate 2e buffers outside mirrored window: va_a=%#llx va_b=%#llx",
			     (unsigned long long)e_va_a, (unsigned long long)e_va_b);

		VkDescriptorPoolSize e_psizes[2] = {
			{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 2},
			{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2},
		};
		VkDescriptorPool e_dp = VK_NULL_HANDLE;
		CHECK(vkCreateDescriptorPool(
			dev,
			&(VkDescriptorPoolCreateInfo){
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
				.maxSets = 2,
				.poolSizeCount = 2,
				.pPoolSizes = e_psizes},
			NULL, &e_dp));
		VkDescriptorSetLayout e_dsls[2] = {dsl, dsl};
		VkDescriptorSet e_dsets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
		CHECK(vkAllocateDescriptorSets(
			dev,
			&(VkDescriptorSetAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = e_dp,
				.descriptorSetCount = 2,
				.pSetLayouts = e_dsls},
			e_dsets));
		VkDescriptorBufferInfo e_dbi_a = {.buffer = e_buf_a.handle, .range = 4096};
		VkDescriptorBufferInfo e_dbi_b = {.buffer = e_buf_b.handle, .range = 4096};
		VkWriteDescriptorSet e_writes[4] = {
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = e_dsets[0],
		         .dstBinding = 0,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		         .pBufferInfo = &e_dbi_a},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = e_dsets[0],
		         .dstBinding = 4,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		         .pBufferInfo = &dbi_out},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = e_dsets[1],
		         .dstBinding = 0,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		         .pBufferInfo = &e_dbi_b},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = e_dsets[1],
		         .dstBinding = 4,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		         .pBufferInfo = &dbi_out},
		};
		vkUpdateDescriptorSets(dev, 4, e_writes, 0, NULL);

		/* 1. Prime +64 GiB mirror and daemon hashes for e_buf_a and e_buf_b. */
		for (uint32_t i = 0; i < 4u; i++) {
			e_map_a[i] = 0x1a2b3c4du + i;
			e_map_b[i] = 0x55667788u + i;
		}
		for (uint32_t idx = 0; idx < 2u; idx++) {
			memset(out_map, 0, 16);
			CHECK(vkResetCommandBuffer(cbs[0], 0));
			CHECK(vkBeginCommandBuffer(cbs[0], &bi));
			vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
			vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0,
			                        1, &e_dsets[idx], 0, NULL);
			vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
			                   sizeof(pc2a), &pc2a);
			vkCmdDispatch(cbs[0], 1, 1, 1);
			barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			        VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
			        VK_ACCESS_HOST_READ_BIT);
			CHECK(vkEndCommandBuffer(cbs[0]));
			CHECK(vkResetFences(dev, 1, &fence));
			CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
			CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
			const uint32_t want = idx == 0u ? 0x1a2b3c4du : 0x55667788u;
			for (uint32_t i = 0; i < 4u; i++) {
				if (out_map[i] != want + i)
					FAIL("Gate 2e warmup idx=%u word=%u got=%#x want=%#x", idx,
					     i, out_map[i], want + i);
			}
		}

		/* 2. Copy VRAM -> e_buf_b via vkCmdCopyBuffer (runs vk-meta-copy-buffer). */
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdFillBuffer(cbs[0], vram_src.handle, 0, 16, 0xcafebabeu);
		barrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
		VkBufferCopy e_cp = {.srcOffset = 0, .dstOffset = 0, .size = 16};
		vkCmdCopyBuffer(cbs[0], vram_src.handle, e_buf_b.handle, 1, &e_cp);
		barrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (e_map_b[i] != 0xcafebabeu)
				FAIL("Gate 2e vkCmdCopyBuffer readback word=%u got=%#x want=%#x", i,
				     e_map_b[i], 0xcafebabeu);
		}

		/* 3. Disjoint UBO read of e_buf_a (must see e_buf_a and leave e_buf_b dirty). */
		memset(out_map, 0, 16);
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &e_dsets[0], 0, NULL);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a),
		                   &pc2a);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (out_map[i] != 0x1a2b3c4du + i)
				FAIL("Gate 2e disjoint e_buf_a read word=%u got=%#x want=%#x", i,
				     out_map[i], 0x1a2b3c4du + i);
		}

		/* 4. Overwrite e_buf_b on CPU with pre-copy ABA bytes and read via UBO. */
		for (uint32_t i = 0; i < 4u; i++)
			e_map_b[i] = 0x55667788u + i;
		memset(out_map, 0, 16);
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &e_dsets[1], 0, NULL);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a),
		                   &pc2a);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (out_map[i] != 0x55667788u + i)
				FAIL("Gate 2e ABA restore mismatch word=%u got=%#x want=%#x", i,
				     out_map[i], 0x55667788u + i);
		}

		vkDestroyDescriptorPool(dev, e_dp, NULL);
		vkUnmapMemory(dev, e_buf_b.memory);
		vkUnmapMemory(dev, e_buf_a.memory);
		destroy_typed_buffer(dev, e_buf_b);
		destroy_typed_buffer(dev, e_buf_a);
		puts("[PASS] mirror Gate 2e: vk-meta-copy-buffer per-block gpu_dirty disjoint read "
		     "+ ABA");
	}

	/* --- Gate 2f: Live writer-declared pipelined W + two pre-retirement reads (EP_COPIED_LIVE)
	 *     + post-retirement Hash-ABA + same-exec Read+Write + per-region copy_image_to_buffer --- */
	{
		const VkDeviceSize f_buf_sz = 2u * 4096u;
		struct buffer f_buf = make_typed_buffer(
			dev, &t->memory, f_buf_sz,
			VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
				VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
			upload_want, upload_forbid, true);
		struct buffer f_out2 = make_typed_buffer(dev, &t->memory, 4096u,
		                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		                                         readback_want, 0, false);
		uint32_t *f_map = NULL, *f_out2_map = NULL;
		CHECK(vkMapMemory(dev, f_buf.memory, 0, f_buf_sz, 0, (void **)&f_map));
		CHECK(vkMapMemory(dev, f_out2.memory, 0, 4096u, 0, (void **)&f_out2_map));

		VkDescriptorPoolSize f_psizes[2] = {
			{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 3},
			{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3},
		};
		VkDescriptorPool f_dp = VK_NULL_HANDLE;
		CHECK(vkCreateDescriptorPool(
			dev,
			&(VkDescriptorPoolCreateInfo){
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
				.maxSets = 3,
				.poolSizeCount = 2,
				.pPoolSizes = f_psizes},
			NULL, &f_dp));
		VkDescriptorSetLayout f_dsls[3] = {dsl, dsl, dsl};
		VkDescriptorSet f_dsets[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
		CHECK(vkAllocateDescriptorSets(
			dev,
			&(VkDescriptorSetAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
				.descriptorPool = f_dp,
				.descriptorSetCount = 3,
				.pSetLayouts = f_dsls},
			f_dsets));
		VkDescriptorBufferInfo f_dbi_p0 = {
			.buffer = f_buf.handle, .offset = 0, .range = 4096};
		VkDescriptorBufferInfo f_dbi_p1 = {
			.buffer = f_buf.handle, .offset = 4096, .range = 4096};
		VkDescriptorBufferInfo f_dbi_out1 = {.buffer = out_buf.handle, .range = 4096};
		VkDescriptorBufferInfo f_dbi_out2 = {.buffer = f_out2.handle, .range = 4096};
		VkWriteDescriptorSet f_writes[6] = {
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = f_dsets[0],
		         .dstBinding = 0,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		         .pBufferInfo = &f_dbi_p0},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = f_dsets[0],
		         .dstBinding = 4,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		         .pBufferInfo = &f_dbi_out1},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = f_dsets[1],
		         .dstBinding = 0,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		         .pBufferInfo = &f_dbi_p0},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = f_dsets[1],
		         .dstBinding = 4,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		         .pBufferInfo = &f_dbi_out2},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = f_dsets[2],
		         .dstBinding = 0,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		         .pBufferInfo = &f_dbi_p1},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = f_dsets[2],
		         .dstBinding = 4,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		         .pBufferInfo = &f_dbi_out1},
		};
		vkUpdateDescriptorSets(dev, 6, f_writes, 0, NULL);

		VkCommandBuffer f_cbs[4] = {0};
		CHECK(vkAllocateCommandBuffers(
			dev,
			&(VkCommandBufferAllocateInfo){
				.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
				.commandPool = cpool,
				.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
				.commandBufferCount = 4},
			f_cbs));

		VkSemaphoreTypeCreateInfo f_tci = {
			.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
			.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
			.initialValue = 0};
		VkSemaphore f_sem = VK_NULL_HANDLE;
		CHECK(vkCreateSemaphore(
			dev,
			&(VkSemaphoreCreateInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
		                                 .pNext = &f_tci},
			NULL, &f_sem));

		/* 1. Warm up page 0 with A = 0x13579bdfu + i (seals hash_valid=1). */
		memset(f_map, 0, f_buf_sz);
		for (uint32_t i = 0; i < 4u; i++)
			f_map[i] = 0x13579bdfu + i;
		memset(out_map, 0, 16);
		CHECK(vkBeginCommandBuffer(f_cbs[0], &bi));
		vkCmdBindPipeline(f_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(f_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &f_dsets[0], 0, NULL);
		vkCmdPushConstants(f_cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a),
		                   &pc2a);
		vkCmdDispatch(f_cbs[0], 1, 1, 1);
		barrier(f_cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(f_cbs[0]));
		VkSubmitInfo f_si0 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		                      .commandBufferCount = 1,
		                      .pCommandBuffers = &f_cbs[0]};
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &f_si0, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (out_map[i] != 0x13579bdfu + i)
				FAIL("Gate 2f warmup word=%u got=%#x want=%#x", i, out_map[i],
				     0x13579bdfu + i);
		}

		/* 2. Submit W (gated on timeline sem == 1 so W is genuinely IN FLIGHT!) followed
		 *    immediately by TWO pre-retirement pipelined reads R1 & R2 on the same queue! */
		CHECK(vkBeginCommandBuffer(f_cbs[1], &bi));
		vkCmdFillBuffer(f_cbs[1], vram_src.handle, 0, 16, 0xdeadbeefu);
		barrier(f_cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
		VkBufferCopy f_cp = {.srcOffset = 0, .dstOffset = 0, .size = 16};
		vkCmdCopyBuffer(f_cbs[1], vram_src.handle, f_buf.handle, 1, &f_cp);
		barrier(f_cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_UNIFORM_READ_BIT);
		CHECK(vkEndCommandBuffer(f_cbs[1]));

		CHECK(vkBeginCommandBuffer(f_cbs[2], &bi));
		vkCmdBindPipeline(f_cbs[2], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(f_cbs[2], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &f_dsets[0], 0, NULL);
		vkCmdPushConstants(f_cbs[2], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a),
		                   &pc2a);
		vkCmdDispatch(f_cbs[2], 1, 1, 1);
		barrier(f_cbs[2], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(f_cbs[2]));

		CHECK(vkBeginCommandBuffer(f_cbs[3], &bi));
		vkCmdBindPipeline(f_cbs[3], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(f_cbs[3], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &f_dsets[1], 0, NULL);
		vkCmdPushConstants(f_cbs[3], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a),
		                   &pc2a);
		vkCmdDispatch(f_cbs[3], 1, 1, 1);
		barrier(f_cbs[3], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(f_cbs[3]));

		memset(out_map, 0, 16);
		memset(f_out2_map, 0, 16);
		uint64_t wait_v = 1u;
		VkPipelineStageFlags wait_st = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
		VkTimelineSemaphoreSubmitInfo f_tsi = {
			.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
			.waitSemaphoreValueCount = 1,
			.pWaitSemaphoreValues = &wait_v};
		VkSubmitInfo f_si_w = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		                       .pNext = &f_tsi,
		                       .waitSemaphoreCount = 1,
		                       .pWaitSemaphores = &f_sem,
		                       .pWaitDstStageMask = &wait_st,
		                       .commandBufferCount = 1,
		                       .pCommandBuffers = &f_cbs[1]};
		VkSubmitInfo f_si_r1 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		                        .commandBufferCount = 1,
		                        .pCommandBuffers = &f_cbs[2]};
		VkSubmitInfo f_si_r2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		                        .commandBufferCount = 1,
		                        .pCommandBuffers = &f_cbs[3]};
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &f_si_w, VK_NULL_HANDLE));
		CHECK(vkQueueSubmit(q, 1, &f_si_r1, VK_NULL_HANDLE));
		CHECK(vkQueueSubmit(q, 1, &f_si_r2, fence));
		/* Release W now that both R1 & R2 have been queued while W was live! */
		CHECK(vkSignalSemaphore(
			dev,
			&(VkSemaphoreSignalInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
		                                 .semaphore = f_sem,
		                                 .value = 1u}));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (out_map[i] != 0xdeadbeefu || f_out2_map[i] != 0xdeadbeefu)
				FAIL("Gate 2f pipelined live read word=%u r1=%#x r2=%#x want=%#x",
				     i, out_map[i], f_out2_map[i], 0xdeadbeefu);
		}

		/* 3. Post-retirement Hash-ABA restore: CPU writes original A back to page 0 -> R3
		 *    must seal and observe A, NOT stale B! */
		for (uint32_t i = 0; i < 4u; i++)
			f_map[i] = 0x13579bdfu + i;
		memset(out_map, 0, 16);
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &f_si_r1, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (out_map[i] != 0x13579bdfu + i)
				FAIL("Gate 2f post-retire ABA restore word=%u got=%#x want=%#x", i,
				     out_map[i], 0x13579bdfu + i);
		}

		/* 4. Same-exec Read + Write (Step A -> Step B) + ABA restore. */
		CHECK(vkResetCommandBuffer(f_cbs[0], 0));
		CHECK(vkBeginCommandBuffer(f_cbs[0], &bi));
		vkCmdBindPipeline(f_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(f_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &f_dsets[0], 0, NULL);
		vkCmdPushConstants(f_cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a),
		                   &pc2a);
		vkCmdDispatch(f_cbs[0], 1, 1, 1);
		barrier(f_cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		        VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
		vkCmdFillBuffer(f_cbs[0], vram_src.handle, 0, 16, 0xfeedfaceu);
		barrier(f_cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
		vkCmdCopyBuffer(f_cbs[0], vram_src.handle, f_buf.handle, 1, &f_cp);
		barrier(f_cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(f_cbs[0]));
		memset(out_map, 0, 16);
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &f_si0, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (out_map[i] != 0x13579bdfu + i || f_map[i] != 0xfeedfaceu)
				FAIL("Gate 2f same-exec RW word=%u read=%#x written=%#x", i,
				     out_map[i], f_map[i]);
		}
		for (uint32_t i = 0; i < 4u; i++)
			f_map[i] = 0x13579bdfu + i;
		memset(out_map, 0, 16);
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &f_si_r1, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (out_map[i] != 0x13579bdfu + i)
				FAIL("Gate 2f same-exec RW ABA word=%u got=%#x want=%#x", i,
				     out_map[i], 0x13579bdfu + i);
		}

		/* 5. Per-region vkCmdCopyImageToBuffer into page 1 (offset 4096) + ABA restore. */
		VkImage f_img = VK_NULL_HANDLE;
		VkDeviceMemory f_img_mem = VK_NULL_HANDLE;
		CHECK(vkCreateImage(
			dev,
			&(VkImageCreateInfo){.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		                             .imageType = VK_IMAGE_TYPE_2D,
		                             .format = VK_FORMAT_R8G8B8A8_UNORM,
		                             .extent = {.width = 4, .height = 4, .depth = 1},
		                             .mipLevels = 1,
		                             .arrayLayers = 1,
		                             .samples = VK_SAMPLE_COUNT_1_BIT,
		                             .tiling = VK_IMAGE_TILING_OPTIMAL,
		                             .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
		                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT,
		                             .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED},
			NULL, &f_img));
		VkMemoryRequirements f_ireq = {0};
		vkGetImageMemoryRequirements(dev, f_img, &f_ireq);
		uint32_t f_imem_idx = find_mem_type_exact_or_fallback(
			&t->memory, f_ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
		CHECK(vkAllocateMemory(
			dev,
			&(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		                                .allocationSize = f_ireq.size,
		                                .memoryTypeIndex = f_imem_idx},
			NULL, &f_img_mem));
		CHECK(vkBindImageMemory(dev, f_img, f_img_mem, 0));

		/* Warm up page 1 with 0x2468ace0u + i. */
		uint32_t *f_p1 = f_map + 1024u;
		for (uint32_t i = 0; i < 4u; i++)
			f_p1[i] = 0x2468ace0u + i;
		CHECK(vkResetCommandBuffer(f_cbs[0], 0));
		CHECK(vkBeginCommandBuffer(f_cbs[0], &bi));
		vkCmdBindPipeline(f_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(f_cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &f_dsets[2], 0, NULL);
		vkCmdPushConstants(f_cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a),
		                   &pc2a);
		vkCmdDispatch(f_cbs[0], 1, 1, 1);
		barrier(f_cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(f_cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &f_si0, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));

		/* Clear image -> CopyImageToBuffer into page 1 (bufferOffset = 4096). */
		CHECK(vkResetCommandBuffer(f_cbs[1], 0));
		CHECK(vkBeginCommandBuffer(f_cbs[1], &bi));
		VkImageSubresourceRange f_isr = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1};
		VkImageMemoryBarrier f_imb1 = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		                               .srcAccessMask = 0,
		                               .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		                               .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		                               .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                               .image = f_img,
		                               .subresourceRange = f_isr};
		vkCmdPipelineBarrier(f_cbs[1], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
		                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
		                     &f_imb1);
		VkClearColorValue f_cc = {.float32 = {1.0f, 0.0f, 1.0f, 1.0f}};
		vkCmdClearColorImage(f_cbs[1], f_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &f_cc,
		                     1, &f_isr);
		VkImageMemoryBarrier f_imb2 = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		                               .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		                               .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
		                               .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                               .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                               .image = f_img,
		                               .subresourceRange = f_isr};
		vkCmdPipelineBarrier(f_cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT,
		                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
		                     &f_imb2);
		VkBufferImageCopy f_bic = {
			.bufferOffset = 4096u,
			.imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		                             .layerCount = 1},
			.imageExtent = {.width = 4, .height = 4, .depth = 1}};
		vkCmdCopyImageToBuffer(f_cbs[1], f_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                       f_buf.handle, 1, &f_bic);
		barrier(f_cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(f_cbs[1]));
		VkSubmitInfo f_si_cib = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		                         .commandBufferCount = 1,
		                         .pCommandBuffers = &f_cbs[1]};
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &f_si_cib, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		if (f_p1[0] != 0xffff00ffu)
			FAIL("Gate 2f copy_image_to_buffer word0 got=%#x want=0xffff00ff", f_p1[0]);

		/* Restore original page 1 bytes (ABA!) and read via UBO. */
		for (uint32_t i = 0; i < 4u; i++)
			f_p1[i] = 0x2468ace0u + i;
		memset(out_map, 0, 16);
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &f_si0, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (out_map[i] != 0x2468ace0u + i)
				FAIL("Gate 2f copy_image_to_buffer ABA word=%u got=%#x want=%#x", i,
				     out_map[i], 0x2468ace0u + i);
		}

		/* 6. Sub-page disjoint CPU/GPU sharing on page 0: GPU copies bytes [0..15], CPU writes
		 *    bytes [256..271] on the same 4 KiB page; shader reads both after W retires. */
		CHECK(vkResetCommandBuffer(f_cbs[1], 0));
		CHECK(vkBeginCommandBuffer(f_cbs[1], &bi));
		vkCmdFillBuffer(f_cbs[1], vram_src.handle, 0, 16, 0x22446688u);
		barrier(f_cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
		vkCmdCopyBuffer(f_cbs[1], vram_src.handle, f_buf.handle, 1, &f_cp);
		barrier(f_cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(f_cbs[1]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &f_si_cib, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++)
			f_map[64u + i] = 0x99887766u + i;
		/* Bind UBO at offset 256 (same 4 KiB page!) and offset 0 to verify both halves. */
		VkDescriptorBufferInfo f_dbi_sub = {
			.buffer = f_buf.handle, .offset = 256, .range = 256};
		VkWriteDescriptorSet f_wsub = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		                               .dstSet = f_dsets[1],
		                               .dstBinding = 0,
		                               .descriptorCount = 1,
		                               .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		                               .pBufferInfo = &f_dbi_sub};
		vkUpdateDescriptorSets(dev, 1, &f_wsub, 0, NULL);
		memset(out_map, 0, 16);
		memset(f_out2_map, 0, 16);
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &f_si_r1, VK_NULL_HANDLE));
		CHECK(vkQueueSubmit(q, 1, &f_si_r2, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < 4u; i++) {
			if (out_map[i] != 0x22446688u || f_out2_map[i] != 0x99887766u + i)
				FAIL("Gate 2f sub-page share word=%u gpu=%#x cpu=%#x", i,
				     out_map[i], f_out2_map[i]);
		}

		vkDestroyImage(dev, f_img, NULL);
		vkFreeMemory(dev, f_img_mem, NULL);
		vkDestroySemaphore(dev, f_sem, NULL);
		vkFreeCommandBuffers(dev, cpool, 4, f_cbs);
		vkDestroyDescriptorPool(dev, f_dp, NULL);
		vkUnmapMemory(dev, f_out2.memory);
		vkUnmapMemory(dev, f_buf.memory);
		destroy_typed_buffer(dev, f_out2);
		destroy_typed_buffer(dev, f_buf);
		puts("[PASS] mirror Gate 2f: writer-declared pipelined live reads, Hash-ABA, "
		     "same-exec RW, sub-page share & per-region copy_image_to_buffer");
	}

	/* --- Live GA102 SET_RENDER_ENABLE suppression canary --- */
	if (t->memory.memoryTypeCount == 3u) {
		struct buffer canary_buf =
			make_typed_buffer(dev, &t->memory, (16ull << 20) + 4096ull,
		                          VK_BUFFER_USAGE_TRANSFER_DST_BIT |
		                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		                          upload_want, upload_forbid, true);
		uint32_t *canary_map = NULL;
		CHECK(vkMapMemory(dev, canary_buf.memory, 0, 4096, 0, (void **)&canary_map));
		VkBufferDeviceAddressInfo cbdai = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
			.buffer = canary_buf.handle};
		const uint64_t canary_va = vkGetBufferDeviceAddress(dev, &cbdai);
		if (!canary_va)
			FAIL("vkGetBufferDeviceAddress(canary_buf) returned 0");
		if (canary_va < MACNV_VK_MIRROR_VA_START || canary_va >= MACNV_VK_MIRROR_VA_END)
			FAIL("canary_buf BDA %#llx outside mirrored [128, 160) GiB window",
			     (unsigned long long)canary_va);
		const uint64_t canary_mirror_va = canary_va + MACNV_VK_MIRROR_VA_OFFSET;

		/* Seed +64 GiB canary_buf = 0x11111111 via mirrored GART atomic + barrier. */
		canary_map[0] = 0x11111111u;
		bda_map[0] = 0u;
		bda_map[1] = 0u;
		memset(out_map, 0, 16);
		struct mirror_push_constants pc_fire = {.mode = 1, .count = 1, .bda_rw = bda_addr};
		struct mirror_push_constants pc_read_canary = {
			.mode = 3, .count = 1, .bda_ro = canary_mirror_va};
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cas);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &dset, 0, NULL);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_fire),
		                   &pc_fire);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT);
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
		                   sizeof(pc_read_canary), &pc_read_canary);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		if (out_map[0] != 0x11111111u)
			FAIL("canary seed mismatch: got %#x, expected 0x11111111", out_map[0]);

		/* Drain the gpu_write_flag from the seeding atomic before overwriting canary. */
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &dset, 0, NULL);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2a),
		                   &pc2a);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));

		/* CPU overwrites unreferenced canonical canary_buf; VRAM atomicAdd must suppress CE. */
		canary_map[0] = 0xDEADBEEFu;
		memset(out_map, 0, 16);
		struct mirror_push_constants pc_vram = {.mode = 1, .count = 1, .bda_rw = vram_va};
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cas);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &dset, 0, NULL);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_vram),
		                   &pc_vram);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT);
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
		                   sizeof(pc_read_canary), &pc_read_canary);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		if (out_map[0] != 0x11111111u)
			FAIL("SET_RENDER_ENABLE failed to suppress LAUNCH_DMA: read %#x, expected "
			     "0x11111111",
			     out_map[0]);

		/* Now atomic on mirrored GART must activate predication and copy 0xDEADBEEF. */
		memset(out_map, 0, 16);
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cas);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &dset, 0, NULL);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_fire),
		                   &pc_fire);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT);
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
		                   sizeof(pc_read_canary), &pc_read_canary);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		if (out_map[0] != 0xDEADBEEFu)
			FAIL("SET_RENDER_ENABLE failed to fire on mirrored atomic: read %#x, "
			     "expected 0xDEADBEEF",
			     out_map[0]);

		vkUnmapMemory(dev, canary_buf.memory);
		destroy_typed_buffer(dev, canary_buf);
		puts("[PASS] mirror canary: GA102 SET_RENDER_ENABLE suppression verified");
	}

	/* --- Live split availability -> visibility dependency chain check --- */
	{
		memset(rw_map, 0, 16);
		memset(ubo_map, 0, 16);
		memset(out_map, 0, 16);
		struct mirror_push_constants pc_av_atom = {
			.mode = 2, .count = 64, .bda_rw = ubo_addr};
		struct mirror_push_constants pc_av_ubo = {.mode = 0, .count = 4};
		CHECK(vkResetCommandBuffer(cbs[0], 0));
		CHECK(vkBeginCommandBuffer(cbs[0], &bi));
		barrier(cbs[0], VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
		        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cas);
		vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1,
		                        &dset, 0, NULL);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
		                   sizeof(pc_av_atom), &pc_av_atom);
		vkCmdDispatch(cbs[0], 1, 1, 1);

		VkMemoryBarrier2 avail = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
			.dstStageMask = VK_PIPELINE_STAGE_2_NONE,
			.dstAccessMask = VK_ACCESS_2_NONE,
		};
		VkDependencyInfo dep_avail = {
			.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			.memoryBarrierCount = 1,
			.pMemoryBarriers = &avail,
		};
		vkCmdPipelineBarrier2(cbs[0], &dep_avail);

		VkMemoryBarrier2 vis = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
			.srcStageMask = VK_PIPELINE_STAGE_2_NONE,
			.srcAccessMask = VK_ACCESS_2_NONE,
			.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
			.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT,
		};
		VkDependencyInfo dep_vis = {
			.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
			.memoryBarrierCount = 1,
			.pMemoryBarriers = &vis,
		};
		vkCmdPipelineBarrier2(cbs[0], &dep_vis);

		vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
		vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
		                   sizeof(pc_av_ubo), &pc_av_ubo);
		vkCmdDispatch(cbs[0], 1, 1, 1);
		barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
		        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
		CHECK(vkEndCommandBuffer(cbs[0]));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		if (out_map[0] != 192u || out_map[1] != 0x5a5a0000u)
			FAIL("split avail->vis mismatch: out={%u,%#x}, expected {192,0x5a5a0000}",
			     out_map[0], out_map[1]);
		puts("[PASS] mirror split availability->visibility chain: atomicAdd -> UBO read "
		     "verified");
	}

	/* --- Gate 10: UE5-proxy throughput gate (128 MiB mirrored Upload GART, 100 submits) --- */
	{
		const VkDeviceSize ue5_bytes = 128ull << 20;
		struct buffer ue5_buf = make_typed_buffer(
			dev, &t->memory, ue5_bytes,
			VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
				VK_BUFFER_USAGE_TRANSFER_DST_BIT |
				VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
			upload_want, upload_forbid, true);
		VkBufferDeviceAddressInfo ue5_bdai = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
			.buffer = ue5_buf.handle};
		const uint64_t ue5_va = vkGetBufferDeviceAddress(dev, &ue5_bdai);
		if (!ue5_va)
			FAIL("vkGetBufferDeviceAddress(ue5_buf) returned 0");
		if (t->memory.memoryTypeCount == 3u &&
		    (ue5_va < MACNV_VK_MIRROR_VA_START || ue5_va >= MACNV_VK_MIRROR_VA_END))
			FAIL("Gate 10 ue5_buf BDA %#llx outside mirrored [128, 160) GiB window",
			     (unsigned long long)ue5_va);
		uint32_t *ue5_map = NULL;
		CHECK(vkMapMemory(dev, ue5_buf.memory, 0, ue5_bytes, 0, (void **)&ue5_map));
		memset(ue5_map, 0, 4096);

		VkDescriptorPoolCreateInfo udpci = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.maxSets = 1,
			.poolSizeCount = 3,
			.pPoolSizes = pool_sizes};
		VkDescriptorPool ue5_dp = VK_NULL_HANDLE;
		CHECK(vkCreateDescriptorPool(dev, &udpci, NULL, &ue5_dp));
		VkDescriptorSetAllocateInfo udsai = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = ue5_dp,
			.descriptorSetCount = 1,
			.pSetLayouts = &dsl};
		VkDescriptorSet ue5_dset = VK_NULL_HANDLE;
		CHECK(vkAllocateDescriptorSets(dev, &udsai, &ue5_dset));
		VkDescriptorBufferInfo dbi_ue5 = {.buffer = ue5_buf.handle, .range = 4096};
		VkWriteDescriptorSet ue5_writes[5] = {
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = ue5_dset,
		         .dstBinding = 0,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		         .pBufferInfo = &dbi_ue5},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = ue5_dset,
		         .dstBinding = 1,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		         .pBufferInfo = &dbi_ro},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = ue5_dset,
		         .dstBinding = 2,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		         .pBufferInfo = &dbi_rw},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = ue5_dset,
		         .dstBinding = 3,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
		         .pTexelBufferView = &utb_view},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = ue5_dset,
		         .dstBinding = 4,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		         .pBufferInfo = &dbi_out},
		};
		vkUpdateDescriptorSets(dev, 5, ue5_writes, 0, NULL);

		const struct mirror_push_constants pc_vram = {
			.mode = 1, .count = 1, .bda_rw = vram_va};
		const struct mirror_push_constants pc_ubo = {.mode = 0, .count = 4};
		uint64_t t_start = 0;
		const uint32_t warmup = 3u;
		const uint32_t iters = 100u;
		for (uint32_t it = 0; it < warmup + iters; it++) {
			if (it == warmup)
				t_start = clock_gettime_nsec_np(CLOCK_MONOTONIC);
			const uint32_t val = 0x70000000u + it;
			for (uint32_t w = 0; w < 1024u; w++)
				ue5_map[w] = val + (w & 3u);
			CHECK(vkResetCommandBuffer(cbs[0], 0));
			CHECK(vkBeginCommandBuffer(cbs[0], &bi));
			vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe_cas);
			vkCmdBindDescriptorSets(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0,
			                        1, &ue5_dset, 0, NULL);
			vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
			                   sizeof(pc_vram), &pc_vram);
			vkCmdDispatch(cbs[0], 1, 1, 1);
			for (uint32_t b = 0; b < 3u; b++)
				barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				        VK_ACCESS_SHADER_WRITE_BIT,
				        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
			barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			        VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			        VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
			vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
			vkCmdPushConstants(cbs[0], playout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
			                   sizeof(pc_ubo), &pc_ubo);
			vkCmdDispatch(cbs[0], 1, 1, 1);
			barrier(cbs[0], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			        VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
			        VK_ACCESS_HOST_READ_BIT);
			CHECK(vkEndCommandBuffer(cbs[0]));
			CHECK(vkResetFences(dev, 1, &fence));
			CHECK(vkQueueSubmit(q, 1, &si2_a, fence));
			CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
			if (out_map[0] != val)
				FAIL("Gate 10 iter %u mismatch: out=%#x expected=%#x", it,
				     out_map[0], val);
		}
		const uint64_t elapsed_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC) - t_start;
		const double avg_ms = (double)elapsed_ns / ((double)iters * 1e6);
		if (t->memory.memoryTypeCount == 3u && avg_ms >= 2.0)
			FAIL("Gate 10 regression: 128 MiB UE5-proxy avg %.3f ms/submit (>= 2.0 ms)",
			     avg_ms);
		printf("[PASS] mirror Gate 10: 128 MiB UE5-proxy avg=%.3f ms/submit\n", avg_ms);

		vkDestroyDescriptorPool(dev, ue5_dp, NULL);
		vkUnmapMemory(dev, ue5_buf.memory);
		destroy_typed_buffer(dev, ue5_buf);
	}

	vkDestroyEvent(dev, ev_go, NULL);
	vkDestroyEvent(dev, ev_pre, NULL);
	vkDestroyFence(dev, fence, NULL);
	vkDestroyCommandPool(dev, cpool, NULL);
	vkDestroyPipeline(dev, pipe_cas, NULL);
	vkDestroyPipeline(dev, pipe, NULL);
	vkDestroyPipelineLayout(dev, playout, NULL);
	vkDestroyDescriptorPool(dev, dp, NULL);
	vkDestroyDescriptorSetLayout(dev, dsl, NULL);
	vkDestroyBufferView(dev, utb_view, NULL);
	vkUnmapMemory(dev, out_buf.memory);
	vkUnmapMemory(dev, utb_buf.memory);
	vkUnmapMemory(dev, bda_buf.memory);
	vkUnmapMemory(dev, rw_buf.memory);
	vkUnmapMemory(dev, ro_buf.memory);
	vkUnmapMemory(dev, ubo_buf.memory);
	destroy_typed_buffer(dev, out_buf);
	destroy_typed_buffer(dev, vram_src);
	destroy_typed_buffer(dev, utb_buf);
	destroy_typed_buffer(dev, bda_buf);
	destroy_typed_buffer(dev, rw_buf);
	destroy_typed_buffer(dev, ro_buf);
	destroy_typed_buffer(dev, ubo_buf);
	vkDestroyDevice(dev, NULL);
}

/*
 * Gate 11 shader, compiled with `glslangValidator -V`. Each invocation copies one word of the
 * uniform buffer, the read-only storage buffer and the uniform texel buffer (R32_UINT) into
 * three consecutive regions of the writable output buffer.
 *
 *   #version 450
 *   layout(local_size_x = 64) in;
 *   layout(set = 0, binding = 0, std140) uniform Ubo { uvec4 v[1024]; } ubo;
 *   layout(set = 0, binding = 1, std430) readonly buffer Ro { uint w[]; } ro;
 *   layout(set = 0, binding = 2) uniform usamplerBuffer utb;
 *   layout(set = 0, binding = 3, std430) buffer Out { uint w[]; } o;
 *   void main()
 *   {
 *       uint i = gl_GlobalInvocationID.x;
 *       o.w[i] = ubo.v[i >> 2][i & 3u];
 *       o.w[4096u + i] = ro.w[i];
 *       o.w[8192u + i] = texelFetch(utb, int(i)).x;
 *   }
 */
static const uint32_t edb_gate_spirv[] = {
	0x07230203, 0x00010000, 0x0008000b, 0x00000043, 0x00000000, 0x00020011, 0x00000001,
	0x00020011, 0x0000002e, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
	0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0006000f, 0x00000005, 0x00000004,
	0x6e69616d, 0x00000000, 0x0000000b, 0x00060010, 0x00000004, 0x00000011, 0x00000040,
	0x00000001, 0x00000001, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004,
	0x6e69616d, 0x00000000, 0x00030005, 0x00000008, 0x00000069, 0x00080005, 0x0000000b,
	0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044, 0x00030005,
	0x00000011, 0x0074754f, 0x00040006, 0x00000011, 0x00000000, 0x00000077, 0x00030005,
	0x00000013, 0x0000006f, 0x00030005, 0x0000001a, 0x006f6255, 0x00040006, 0x0000001a,
	0x00000000, 0x00000076, 0x00030005, 0x0000001c, 0x006f6275, 0x00030005, 0x0000002b,
	0x00006f52, 0x00040006, 0x0000002b, 0x00000000, 0x00000077, 0x00030005, 0x0000002d,
	0x00006f72, 0x00030005, 0x00000038, 0x00627475, 0x00040047, 0x0000000b, 0x0000000b,
	0x0000001c, 0x00040047, 0x00000010, 0x00000006, 0x00000004, 0x00030047, 0x00000011,
	0x00000003, 0x00050048, 0x00000011, 0x00000000, 0x00000023, 0x00000000, 0x00040047,
	0x00000013, 0x00000021, 0x00000003, 0x00040047, 0x00000013, 0x00000022, 0x00000000,
	0x00040047, 0x00000019, 0x00000006, 0x00000010, 0x00030047, 0x0000001a, 0x00000002,
	0x00050048, 0x0000001a, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000001c,
	0x00000021, 0x00000000, 0x00040047, 0x0000001c, 0x00000022, 0x00000000, 0x00040047,
	0x0000002a, 0x00000006, 0x00000004, 0x00030047, 0x0000002b, 0x00000003, 0x00040048,
	0x0000002b, 0x00000000, 0x00000018, 0x00050048, 0x0000002b, 0x00000000, 0x00000023,
	0x00000000, 0x00030047, 0x0000002d, 0x00000018, 0x00040047, 0x0000002d, 0x00000021,
	0x00000001, 0x00040047, 0x0000002d, 0x00000022, 0x00000000, 0x00040047, 0x00000038,
	0x00000021, 0x00000002, 0x00040047, 0x00000038, 0x00000022, 0x00000000, 0x00040047,
	0x00000042, 0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
	0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040020, 0x00000007,
	0x00000007, 0x00000006, 0x00040017, 0x00000009, 0x00000006, 0x00000003, 0x00040020,
	0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001,
	0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d, 0x00000001,
	0x00000006, 0x0003001d, 0x00000010, 0x00000006, 0x0003001e, 0x00000011, 0x00000010,
	0x00040020, 0x00000012, 0x00000002, 0x00000011, 0x0004003b, 0x00000012, 0x00000013,
	0x00000002, 0x00040015, 0x00000014, 0x00000020, 0x00000001, 0x0004002b, 0x00000014,
	0x00000015, 0x00000000, 0x00040017, 0x00000017, 0x00000006, 0x00000004, 0x0004002b,
	0x00000006, 0x00000018, 0x00000400, 0x0004001c, 0x00000019, 0x00000017, 0x00000018,
	0x0003001e, 0x0000001a, 0x00000019, 0x00040020, 0x0000001b, 0x00000002, 0x0000001a,
	0x0004003b, 0x0000001b, 0x0000001c, 0x00000002, 0x0004002b, 0x00000014, 0x0000001e,
	0x00000002, 0x0004002b, 0x00000006, 0x00000021, 0x00000003, 0x00040020, 0x00000023,
	0x00000002, 0x00000006, 0x0004002b, 0x00000006, 0x00000027, 0x00001000, 0x0003001d,
	0x0000002a, 0x00000006, 0x0003001e, 0x0000002b, 0x0000002a, 0x00040020, 0x0000002c,
	0x00000002, 0x0000002b, 0x0004003b, 0x0000002c, 0x0000002d, 0x00000002, 0x0004002b,
	0x00000006, 0x00000032, 0x00002000, 0x00090019, 0x00000035, 0x00000006, 0x00000005,
	0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x00000036,
	0x00000035, 0x00040020, 0x00000037, 0x00000000, 0x00000036, 0x0004003b, 0x00000037,
	0x00000038, 0x00000000, 0x0004002b, 0x00000006, 0x00000040, 0x00000040, 0x0004002b,
	0x00000006, 0x00000041, 0x00000001, 0x0006002c, 0x00000009, 0x00000042, 0x00000040,
	0x00000041, 0x00000041, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
	0x000200f8, 0x00000005, 0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x00050041,
	0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006, 0x0000000f,
	0x0000000e, 0x0003003e, 0x00000008, 0x0000000f, 0x0004003d, 0x00000006, 0x00000016,
	0x00000008, 0x0004003d, 0x00000006, 0x0000001d, 0x00000008, 0x000500c2, 0x00000006,
	0x0000001f, 0x0000001d, 0x0000001e, 0x0004003d, 0x00000006, 0x00000020, 0x00000008,
	0x000500c7, 0x00000006, 0x00000022, 0x00000020, 0x00000021, 0x00070041, 0x00000023,
	0x00000024, 0x0000001c, 0x00000015, 0x0000001f, 0x00000022, 0x0004003d, 0x00000006,
	0x00000025, 0x00000024, 0x00060041, 0x00000023, 0x00000026, 0x00000013, 0x00000015,
	0x00000016, 0x0003003e, 0x00000026, 0x00000025, 0x0004003d, 0x00000006, 0x00000028,
	0x00000008, 0x00050080, 0x00000006, 0x00000029, 0x00000027, 0x00000028, 0x0004003d,
	0x00000006, 0x0000002e, 0x00000008, 0x00060041, 0x00000023, 0x0000002f, 0x0000002d,
	0x00000015, 0x0000002e, 0x0004003d, 0x00000006, 0x00000030, 0x0000002f, 0x00060041,
	0x00000023, 0x00000031, 0x00000013, 0x00000015, 0x00000029, 0x0003003e, 0x00000031,
	0x00000030, 0x0004003d, 0x00000006, 0x00000033, 0x00000008, 0x00050080, 0x00000006,
	0x00000034, 0x00000032, 0x00000033, 0x0004003d, 0x00000036, 0x00000039, 0x00000038,
	0x0004003d, 0x00000006, 0x0000003a, 0x00000008, 0x0004007c, 0x00000014, 0x0000003b,
	0x0000003a, 0x00040064, 0x00000035, 0x0000003c, 0x00000039, 0x0005005f, 0x00000017,
	0x0000003d, 0x0000003c, 0x0000003b, 0x00050051, 0x00000006, 0x0000003e, 0x0000003d,
	0x00000000, 0x00060041, 0x00000023, 0x0000003f, 0x00000013, 0x00000015, 0x00000034,
	0x0003003e, 0x0000003f, 0x0000003e, 0x000100fd, 0x00010038,
};

/*
 * Gate 11 3D vertex shader, compiled with `glslangValidator -V` (fullscreen triangle).
 *
 *   #version 450
 *   void main()
 *   {
 *       vec2 p = vec2((gl_VertexIndex & 1) << 2, (gl_VertexIndex & 2) << 1) - 1.0;
 *       gl_Position = vec4(p, 0.0, 1.0);
 *   }
 */
static const uint32_t edb_gate_vert_spirv[] = {
	0x07230203, 0x00010000, 0x0008000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001,
	0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
	0x00000000, 0x00000001, 0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000,
	0x0000000c, 0x00000021, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004,
	0x6e69616d, 0x00000000, 0x00030005, 0x00000009, 0x00000070, 0x00060005, 0x0000000c,
	0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00060005, 0x0000001f, 0x505f6c67,
	0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x0000001f, 0x00000000, 0x505f6c67,
	0x7469736f, 0x006e6f69, 0x00070006, 0x0000001f, 0x00000001, 0x505f6c67, 0x746e696f,
	0x657a6953, 0x00000000, 0x00070006, 0x0000001f, 0x00000002, 0x435f6c67, 0x4470696c,
	0x61747369, 0x0065636e, 0x00070006, 0x0000001f, 0x00000003, 0x435f6c67, 0x446c6c75,
	0x61747369, 0x0065636e, 0x00030005, 0x00000021, 0x00000000, 0x00040047, 0x0000000c,
	0x0000000b, 0x0000002a, 0x00030047, 0x0000001f, 0x00000002, 0x00050048, 0x0000001f,
	0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000001f, 0x00000001, 0x0000000b,
	0x00000001, 0x00050048, 0x0000001f, 0x00000002, 0x0000000b, 0x00000003, 0x00050048,
	0x0000001f, 0x00000003, 0x0000000b, 0x00000004, 0x00020013, 0x00000002, 0x00030021,
	0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
	0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015,
	0x0000000a, 0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a,
	0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000e,
	0x00000001, 0x0004002b, 0x0000000a, 0x00000010, 0x00000002, 0x0004002b, 0x00000006,
	0x00000018, 0x3f800000, 0x00040017, 0x0000001b, 0x00000006, 0x00000004, 0x00040015,
	0x0000001c, 0x00000020, 0x00000000, 0x0004002b, 0x0000001c, 0x0000001d, 0x00000001,
	0x0004001c, 0x0000001e, 0x00000006, 0x0000001d, 0x0006001e, 0x0000001f, 0x0000001b,
	0x00000006, 0x0000001e, 0x0000001e, 0x00040020, 0x00000020, 0x00000003, 0x0000001f,
	0x0004003b, 0x00000020, 0x00000021, 0x00000003, 0x0004002b, 0x0000000a, 0x00000022,
	0x00000000, 0x0004002b, 0x00000006, 0x00000024, 0x00000000, 0x00040020, 0x00000028,
	0x00000003, 0x0000001b, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
	0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003d,
	0x0000000a, 0x0000000d, 0x0000000c, 0x000500c7, 0x0000000a, 0x0000000f, 0x0000000d,
	0x0000000e, 0x000500c4, 0x0000000a, 0x00000011, 0x0000000f, 0x00000010, 0x0004006f,
	0x00000006, 0x00000012, 0x00000011, 0x0004003d, 0x0000000a, 0x00000013, 0x0000000c,
	0x000500c7, 0x0000000a, 0x00000014, 0x00000013, 0x00000010, 0x000500c4, 0x0000000a,
	0x00000015, 0x00000014, 0x0000000e, 0x0004006f, 0x00000006, 0x00000016, 0x00000015,
	0x00050050, 0x00000007, 0x00000017, 0x00000012, 0x00000016, 0x00050050, 0x00000007,
	0x00000019, 0x00000018, 0x00000018, 0x00050083, 0x00000007, 0x0000001a, 0x00000017,
	0x00000019, 0x0003003e, 0x00000009, 0x0000001a, 0x0004003d, 0x00000007, 0x00000023,
	0x00000009, 0x00050051, 0x00000006, 0x00000025, 0x00000023, 0x00000000, 0x00050051,
	0x00000006, 0x00000026, 0x00000023, 0x00000001, 0x00070050, 0x0000001b, 0x00000027,
	0x00000025, 0x00000026, 0x00000024, 0x00000018, 0x00050041, 0x00000028, 0x00000029,
	0x00000021, 0x00000022, 0x0003003e, 0x00000029, 0x00000027, 0x000100fd, 0x00010038,
};

/*
 * Gate 11 3D fragment shader, compiled with `glslangValidator -V`. Each pixel of the 64x64
 * R32G32B32A32_UINT target reads UBO, readonly SSBO and uniform texel buffer at index i.
 *
 *   #version 450
 *   layout(set = 0, binding = 0, std140) uniform Ubo { uvec4 v[1024]; } ubo;
 *   layout(set = 0, binding = 1, std430) readonly buffer Ro { uint w[]; } ro;
 *   layout(set = 0, binding = 2) uniform usamplerBuffer utb;
 *   layout(location = 0) out uvec4 color;
 *   void main()
 *   {
 *       uint i = uint(gl_FragCoord.y) * 64u + uint(gl_FragCoord.x);
 *       color = uvec4(ubo.v[i >> 2][i & 3u],
 *                     ro.w[i],
 *                     texelFetch(utb, int(i)).x,
 *                     0u);
 *   }
 */
static const uint32_t edb_gate_frag_spirv[] = {
	0x07230203, 0x00010000, 0x0008000b, 0x0000003e, 0x00000000, 0x00020011, 0x00000001,
	0x00020011, 0x0000002e, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
	0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004, 0x00000004,
	0x6e69616d, 0x00000000, 0x0000000c, 0x0000001b, 0x00030010, 0x00000004, 0x00000007,
	0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000,
	0x00030005, 0x00000008, 0x00000069, 0x00060005, 0x0000000c, 0x465f6c67, 0x43676172,
	0x64726f6f, 0x00000000, 0x00040005, 0x0000001b, 0x6f6c6f63, 0x00000072, 0x00030005,
	0x0000001e, 0x006f6255, 0x00040006, 0x0000001e, 0x00000000, 0x00000076, 0x00030005,
	0x00000020, 0x006f6275, 0x00030005, 0x0000002d, 0x00006f52, 0x00040006, 0x0000002d,
	0x00000000, 0x00000077, 0x00030005, 0x0000002f, 0x00006f72, 0x00030005, 0x00000036,
	0x00627475, 0x00040047, 0x0000000c, 0x0000000b, 0x0000000f, 0x00040047, 0x0000001b,
	0x0000001e, 0x00000000, 0x00040047, 0x0000001d, 0x00000006, 0x00000010, 0x00030047,
	0x0000001e, 0x00000002, 0x00050048, 0x0000001e, 0x00000000, 0x00000023, 0x00000000,
	0x00040047, 0x00000020, 0x00000021, 0x00000000, 0x00040047, 0x00000020, 0x00000022,
	0x00000000, 0x00040047, 0x0000002c, 0x00000006, 0x00000004, 0x00030047, 0x0000002d,
	0x00000003, 0x00040048, 0x0000002d, 0x00000000, 0x00000018, 0x00050048, 0x0000002d,
	0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000002f, 0x00000018, 0x00040047,
	0x0000002f, 0x00000021, 0x00000001, 0x00040047, 0x0000002f, 0x00000022, 0x00000000,
	0x00040047, 0x00000036, 0x00000021, 0x00000002, 0x00040047, 0x00000036, 0x00000022,
	0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015,
	0x00000006, 0x00000020, 0x00000000, 0x00040020, 0x00000007, 0x00000007, 0x00000006,
	0x00030016, 0x00000009, 0x00000020, 0x00040017, 0x0000000a, 0x00000009, 0x00000004,
	0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c,
	0x00000001, 0x0004002b, 0x00000006, 0x0000000d, 0x00000001, 0x00040020, 0x0000000e,
	0x00000001, 0x00000009, 0x0004002b, 0x00000006, 0x00000012, 0x00000040, 0x0004002b,
	0x00000006, 0x00000014, 0x00000000, 0x00040017, 0x00000019, 0x00000006, 0x00000004,
	0x00040020, 0x0000001a, 0x00000003, 0x00000019, 0x0004003b, 0x0000001a, 0x0000001b,
	0x00000003, 0x0004002b, 0x00000006, 0x0000001c, 0x00000400, 0x0004001c, 0x0000001d,
	0x00000019, 0x0000001c, 0x0003001e, 0x0000001e, 0x0000001d, 0x00040020, 0x0000001f,
	0x00000002, 0x0000001e, 0x0004003b, 0x0000001f, 0x00000020, 0x00000002, 0x00040015,
	0x00000021, 0x00000020, 0x00000001, 0x0004002b, 0x00000021, 0x00000022, 0x00000000,
	0x0004002b, 0x00000021, 0x00000024, 0x00000002, 0x0004002b, 0x00000006, 0x00000027,
	0x00000003, 0x00040020, 0x00000029, 0x00000002, 0x00000006, 0x0003001d, 0x0000002c,
	0x00000006, 0x0003001e, 0x0000002d, 0x0000002c, 0x00040020, 0x0000002e, 0x00000002,
	0x0000002d, 0x0004003b, 0x0000002e, 0x0000002f, 0x00000002, 0x00090019, 0x00000033,
	0x00000006, 0x00000005, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000,
	0x0003001b, 0x00000034, 0x00000033, 0x00040020, 0x00000035, 0x00000000, 0x00000034,
	0x0004003b, 0x00000035, 0x00000036, 0x00000000, 0x00050036, 0x00000002, 0x00000004,
	0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000007, 0x00000008,
	0x00000007, 0x00050041, 0x0000000e, 0x0000000f, 0x0000000c, 0x0000000d, 0x0004003d,
	0x00000009, 0x00000010, 0x0000000f, 0x0004006d, 0x00000006, 0x00000011, 0x00000010,
	0x00050084, 0x00000006, 0x00000013, 0x00000011, 0x00000012, 0x00050041, 0x0000000e,
	0x00000015, 0x0000000c, 0x00000014, 0x0004003d, 0x00000009, 0x00000016, 0x00000015,
	0x0004006d, 0x00000006, 0x00000017, 0x00000016, 0x00050080, 0x00000006, 0x00000018,
	0x00000013, 0x00000017, 0x0003003e, 0x00000008, 0x00000018, 0x0004003d, 0x00000006,
	0x00000023, 0x00000008, 0x000500c2, 0x00000006, 0x00000025, 0x00000023, 0x00000024,
	0x0004003d, 0x00000006, 0x00000026, 0x00000008, 0x000500c7, 0x00000006, 0x00000028,
	0x00000026, 0x00000027, 0x00070041, 0x00000029, 0x0000002a, 0x00000020, 0x00000022,
	0x00000025, 0x00000028, 0x0004003d, 0x00000006, 0x0000002b, 0x0000002a, 0x0004003d,
	0x00000006, 0x00000030, 0x00000008, 0x00060041, 0x00000029, 0x00000031, 0x0000002f,
	0x00000022, 0x00000030, 0x0004003d, 0x00000006, 0x00000032, 0x00000031, 0x0004003d,
	0x00000034, 0x00000037, 0x00000036, 0x0004003d, 0x00000006, 0x00000038, 0x00000008,
	0x0004007c, 0x00000021, 0x00000039, 0x00000038, 0x00040064, 0x00000033, 0x0000003a,
	0x00000037, 0x0005005f, 0x00000019, 0x0000003b, 0x0000003a, 0x00000039, 0x00050051,
	0x00000006, 0x0000003c, 0x0000003b, 0x00000000, 0x00070050, 0x00000019, 0x0000003d,
	0x0000002b, 0x00000032, 0x0000003c, 0x00000014, 0x0003003e, 0x0000001b, 0x0000003d,
	0x000100fd, 0x00010038,
};

enum {
	EDB_GFX_SIDE = 64,
	EDB_WORDS = EDB_GFX_SIDE * EDB_GFX_SIDE,
	EDB_BYTES = EDB_WORDS * sizeof(uint32_t),
	EDB_SOURCES = 3,
	EDB_ROUNDS = 6,
	EDB_PARTIAL_ROUND = 4,
	EDB_BINDINGS = 4,
};

static uint32_t edb_pattern(uint32_t source, uint32_t round, uint32_t word)
{
	return (source << 28) | ((round + 1u) * 0x1000u + word);
}

/*
 * Gate 11 (single mode): VK_EXT_descriptor_buffer descriptors written once with
 * vkGetDescriptorEXT must keep reading current CPU data from mirrored upload memory across both
 * compute dispatches and 3D draws without any in-command-buffer SHADER_READ barrier.
 */
static void test_mirrored_edb_gate_once(void)
{
	const char *edb_gart = getenv("NVK_MACNV_EDB_GART");
	const char *mirror_env = getenv("NVK_MACNV_MIRROR");
	printf("mirror Gate 11: NVK_MACNV_EDB_GART=%s NVK_MACNV_MIRROR=%s\n",
	       edb_gart ? edb_gart : "(unset)", mirror_env ? mirror_env : "(unset)");

	VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                         .pApplicationName = "test_macnv_nvk_live",
	                         .apiVersion = VK_API_VERSION_1_4};
	VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                            .pApplicationInfo = &app};
	VkInstance inst = VK_NULL_HANDLE;
	CHECK(vkCreateInstance(&ici, NULL, &inst));
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	uint32_t pcount = 1;
	CHECK(vkEnumeratePhysicalDevices(inst, &pcount, &physical));
	if (!pcount)
		FAIL("Gate 11: no Vulkan physical device");
	VkPhysicalDeviceMemoryProperties mem_props = {0};
	vkGetPhysicalDeviceMemoryProperties(physical, &mem_props);

	uint32_t qcount = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(physical, &qcount, NULL);
	VkQueueFamilyProperties *qfamilies = calloc(qcount ? qcount : 1u, sizeof(*qfamilies));
	if (!qfamilies)
		FAIL("allocating queue family properties");
	vkGetPhysicalDeviceQueueFamilyProperties(physical, &qcount, qfamilies);
	const VkQueueFlags qreq = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
	uint32_t family = 0;
	while (family < qcount && (qfamilies[family].queueFlags & qreq) != qreq)
		family++;
	free(qfamilies);
	if (family == qcount)
		FAIL("Gate 11: no graphics + compute queue");

	uint32_t ext_count = 0;
	CHECK(vkEnumerateDeviceExtensionProperties(physical, NULL, &ext_count, NULL));
	VkExtensionProperties *exts = calloc(ext_count ? ext_count : 1u, sizeof(*exts));
	if (!exts)
		FAIL("allocating device extension properties");
	CHECK(vkEnumerateDeviceExtensionProperties(physical, NULL, &ext_count, exts));
	bool have_ext = false;
	for (uint32_t i = 0; i < ext_count; i++)
		if (strcmp(exts[i].extensionName, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME) == 0)
			have_ext = true;
	free(exts);
	if (!have_ext) {
		puts("[SKIP] mirror Gate 11: VK_EXT_descriptor_buffer is not exposed");
		vkDestroyInstance(inst, NULL);
		return;
	}
	VkPhysicalDeviceDescriptorBufferFeaturesEXT edb_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT};
	VkPhysicalDeviceFeatures2 feat2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
	                                   .pNext = &edb_feat};
	vkGetPhysicalDeviceFeatures2(physical, &feat2);
	if (!edb_feat.descriptorBuffer) {
		puts("[SKIP] mirror Gate 11: descriptorBuffer feature is unavailable");
		vkDestroyInstance(inst, NULL);
		return;
	}
	VkPhysicalDeviceDescriptorBufferPropertiesEXT edb_props = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT};
	VkPhysicalDeviceProperties2 props2 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &edb_props};
	vkGetPhysicalDeviceProperties2(physical, &props2);

	const float prio = 1.0f;
	VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
	                               .queueFamilyIndex = family,
	                               .queueCount = 1,
	                               .pQueuePriorities = &prio};
	VkPhysicalDeviceBufferDeviceAddressFeatures bda_feat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
		.bufferDeviceAddress = VK_TRUE};
	VkPhysicalDeviceDescriptorBufferFeaturesEXT edb_enable = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
		.pNext = &bda_feat,
		.descriptorBuffer = VK_TRUE};
	const char *dev_exts[] = {VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME};
	VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
	                          .pNext = &edb_enable,
	                          .queueCreateInfoCount = 1,
	                          .pQueueCreateInfos = &qci,
	                          .enabledExtensionCount = 1,
	                          .ppEnabledExtensionNames = dev_exts};
	VkDevice dev = VK_NULL_HANDLE;
	CHECK(vkCreateDevice(physical, &dci, NULL, &dev));
	VkQueue q = VK_NULL_HANDLE;
	vkGetDeviceQueue(dev, family, 0, &q);

	PFN_vkGetDescriptorEXT get_descriptor =
		(PFN_vkGetDescriptorEXT)vkGetDeviceProcAddr(dev, "vkGetDescriptorEXT");
	PFN_vkGetDescriptorSetLayoutSizeEXT get_layout_size =
		(PFN_vkGetDescriptorSetLayoutSizeEXT)vkGetDeviceProcAddr(
			dev, "vkGetDescriptorSetLayoutSizeEXT");
	PFN_vkGetDescriptorSetLayoutBindingOffsetEXT get_binding_offset =
		(PFN_vkGetDescriptorSetLayoutBindingOffsetEXT)vkGetDeviceProcAddr(
			dev, "vkGetDescriptorSetLayoutBindingOffsetEXT");
	PFN_vkCmdBindDescriptorBuffersEXT cmd_bind_buffers =
		(PFN_vkCmdBindDescriptorBuffersEXT)vkGetDeviceProcAddr(
			dev, "vkCmdBindDescriptorBuffersEXT");
	PFN_vkCmdSetDescriptorBufferOffsetsEXT cmd_set_offsets =
		(PFN_vkCmdSetDescriptorBufferOffsetsEXT)vkGetDeviceProcAddr(
			dev, "vkCmdSetDescriptorBufferOffsetsEXT");
	if (!get_descriptor || !get_layout_size || !get_binding_offset || !cmd_bind_buffers ||
	    !cmd_set_offsets)
		FAIL("VK_EXT_descriptor_buffer entry points are missing");

	const VkMemoryPropertyFlags upload_want =
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	const VkMemoryPropertyFlags upload_forbid =
		VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	const VkMemoryPropertyFlags readback_want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
	                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
	                                            VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

	/* Sources: mirrored upload memory (host visible, coherent, not device local). */
	const VkBufferUsageFlags src_usage[EDB_SOURCES] = {
		VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
		VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
			VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	};
	const char *src_name[EDB_SOURCES] = {"UBO", "SSBO", "UTB"};
	struct buffer src[EDB_SOURCES];
	uint32_t *src_map[EDB_SOURCES] = {NULL};
	uint64_t src_addr[EDB_SOURCES];
	for (uint32_t s = 0; s < EDB_SOURCES; s++) {
		src[s] = make_typed_buffer(dev, &mem_props, EDB_BYTES, src_usage[s], upload_want,
		                           upload_forbid, true);
		CHECK(vkMapMemory(dev, src[s].memory, 0, EDB_BYTES, 0, (void **)&src_map[s]));
		VkBufferDeviceAddressInfo bdai = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
			.buffer = src[s].handle};
		src_addr[s] = vkGetBufferDeviceAddress(dev, &bdai);
		if (!src_addr[s])
			FAIL("Gate 11 vkGetBufferDeviceAddress(%s) returned 0", src_name[s]);
		if (mem_props.memoryTypeCount == 3u && (src_addr[s] < MACNV_VK_MIRROR_VA_START ||
		                                        src_addr[s] >= MACNV_VK_MIRROR_VA_END))
			FAIL("Gate 11 %s BDA %#llx outside mirrored [128, 160) GiB window",
			     src_name[s], (unsigned long long)src_addr[s]);
	}

	/* Output in VRAM and a host-visible readback copy of it. */
	const VkDeviceSize out_bytes = (VkDeviceSize)EDB_SOURCES * EDB_BYTES;
	struct buffer out_buf = make_typed_buffer(dev, &mem_props, out_bytes,
	                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
	                                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT |
	                                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, true);
	VkBufferDeviceAddressInfo out_bdai = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
	                                      .buffer = out_buf.handle};
	const uint64_t out_addr = vkGetBufferDeviceAddress(dev, &out_bdai);
	if (!out_addr)
		FAIL("Gate 11 vkGetBufferDeviceAddress(out) returned 0");
	struct buffer rb_buf =
		make_typed_buffer(dev, &mem_props, out_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                          readback_want, 0, false);
	uint32_t *rb_map = NULL;
	CHECK(vkMapMemory(dev, rb_buf.memory, 0, out_bytes, 0, (void **)&rb_map));

	/* Set layout, descriptor buffer and pipelines (compute + 3D). */
	const VkShaderStageFlags read_stages =
		VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	VkDescriptorSetLayoutBinding bindings[EDB_BINDINGS] = {
		{.binding = 0,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = read_stages},
		{.binding = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = read_stages},
		{.binding = 2,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = read_stages},
		{.binding = 3,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
	};
	VkDescriptorSetLayoutCreateInfo dslci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
		.bindingCount = EDB_BINDINGS,
		.pBindings = bindings};
	VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
	CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
	VkDeviceSize layout_size = 0;
	get_layout_size(dev, dsl, &layout_size);
	const VkDeviceSize desc_bytes =
		layout_size > 4096 ? ((layout_size + 4095u) & ~4095ull) : 4096;
	struct buffer desc_buf =
		make_typed_buffer(dev, &mem_props, desc_bytes,
	                          VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
	                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
	                          upload_want, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
	uint8_t *desc_map = NULL;
	CHECK(vkMapMemory(dev, desc_buf.memory, 0, desc_bytes, 0, (void **)&desc_map));
	memset(desc_map, 0, (size_t)desc_bytes);
	VkBufferDeviceAddressInfo desc_bdai = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = desc_buf.handle};
	const uint64_t desc_addr = vkGetBufferDeviceAddress(dev, &desc_bdai);
	if (!desc_addr)
		FAIL("Gate 11 vkGetBufferDeviceAddress(descriptor buffer) returned 0");

	/* Descriptors are written exactly once; rounds below only change source memory. */
	VkDescriptorAddressInfoEXT ubo_ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
	                                     .address = src_addr[0],
	                                     .range = EDB_BYTES,
	                                     .format = VK_FORMAT_UNDEFINED};
	VkDescriptorAddressInfoEXT ssbo_ai = {.sType =
	                                              VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
	                                      .address = src_addr[1],
	                                      .range = EDB_BYTES,
	                                      .format = VK_FORMAT_UNDEFINED};
	VkDescriptorAddressInfoEXT utb_ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
	                                     .address = src_addr[2],
	                                     .range = EDB_BYTES,
	                                     .format = VK_FORMAT_R32_UINT};
	VkDescriptorAddressInfoEXT out_ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT,
	                                     .address = out_addr,
	                                     .range = out_bytes,
	                                     .format = VK_FORMAT_UNDEFINED};
	VkDescriptorGetInfoEXT get_info[EDB_BINDINGS] = {
		{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
	         .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .data = {.pUniformBuffer = &ubo_ai}},
		{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
	         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .data = {.pStorageBuffer = &ssbo_ai}},
		{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
	         .type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
	         .data = {.pUniformTexelBuffer = &utb_ai}},
		{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
	         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .data = {.pStorageBuffer = &out_ai}},
	};
	const size_t desc_size[EDB_BINDINGS] = {
		edb_props.uniformBufferDescriptorSize, edb_props.storageBufferDescriptorSize,
		edb_props.uniformTexelBufferDescriptorSize, edb_props.storageBufferDescriptorSize};
	for (uint32_t b = 0; b < EDB_BINDINGS; b++) {
		VkDeviceSize offset = 0;
		get_binding_offset(dev, dsl, b, &offset);
		if (!desc_size[b] || offset + desc_size[b] > desc_bytes)
			FAIL("Gate 11 binding %u descriptor size %zu at offset %llu exceeds %llu",
			     b, desc_size[b], (unsigned long long)offset,
			     (unsigned long long)desc_bytes);
		get_descriptor(dev, &get_info[b], desc_size[b], desc_map + offset);
	}

	VkPipelineLayoutCreateInfo plci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
	                                   .setLayoutCount = 1,
	                                   .pSetLayouts = &dsl};
	VkPipelineLayout playout = VK_NULL_HANDLE;
	CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &playout));
	VkShaderModuleCreateInfo smci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
	                                 .codeSize = sizeof(edb_gate_spirv),
	                                 .pCode = edb_gate_spirv};
	VkShaderModule smod = VK_NULL_HANDLE;
	CHECK(vkCreateShaderModule(dev, &smci, NULL, &smod));
	VkComputePipelineCreateInfo cpci = {
		.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
		.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                  .module = smod,
	                  .pName = "main"},
		.layout = playout};
	VkPipeline pipe = VK_NULL_HANDLE;
	CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));
	vkDestroyShaderModule(dev, smod, NULL);

	/* 3D draw target (64x64 R32G32B32A32_UINT), render pass, framebuffer and EDB pipeline. */
	VkImageCreateInfo gfx_ici = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
	                             .imageType = VK_IMAGE_TYPE_2D,
	                             .format = VK_FORMAT_R32G32B32A32_UINT,
	                             .extent = {EDB_GFX_SIDE, EDB_GFX_SIDE, 1},
	                             .mipLevels = 1,
	                             .arrayLayers = 1,
	                             .samples = VK_SAMPLE_COUNT_1_BIT,
	                             .tiling = VK_IMAGE_TILING_OPTIMAL,
	                             .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
	                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
	                             .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	                             .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
	VkImage gfx_img = VK_NULL_HANDLE;
	CHECK(vkCreateImage(dev, &gfx_ici, NULL, &gfx_img));
	VkMemoryRequirements gfx_ireq = {0};
	vkGetImageMemoryRequirements(dev, gfx_img, &gfx_ireq);
	uint32_t gfx_mtype = UINT32_MAX;
	for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
		if ((gfx_ireq.memoryTypeBits & (1u << i)) &&
		    (mem_props.memoryTypes[i].propertyFlags &
		     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
			gfx_mtype = i;
			break;
		}
	}
	if (gfx_mtype == UINT32_MAX)
		FAIL("Gate 11: no DEVICE_LOCAL memory type for 3D target");
	VkDeviceMemory gfx_imem = VK_NULL_HANDLE;
	VkMemoryAllocateInfo gfx_imai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                 .allocationSize = gfx_ireq.size,
	                                 .memoryTypeIndex = gfx_mtype};
	CHECK(vkAllocateMemory(dev, &gfx_imai, NULL, &gfx_imem));
	CHECK(vkBindImageMemory(dev, gfx_img, gfx_imem, 0));
	VkImageViewCreateInfo gfx_ivci = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = gfx_img,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = gfx_ici.format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1}};
	VkImageView gfx_view = VK_NULL_HANDLE;
	CHECK(vkCreateImageView(dev, &gfx_ivci, NULL, &gfx_view));

	VkAttachmentDescription gfx_att = {.format = gfx_ici.format,
	                                   .samples = VK_SAMPLE_COUNT_1_BIT,
	                                   .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
	                                   .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
	                                   .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
	                                   .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
	                                   .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	                                   .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
	VkAttachmentReference gfx_att_ref = {.attachment = 0,
	                                     .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
	VkSubpassDescription gfx_subpass = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
	                                    .colorAttachmentCount = 1,
	                                    .pColorAttachments = &gfx_att_ref};
	VkSubpassDependency gfx_dep = {.srcSubpass = 0,
	                               .dstSubpass = VK_SUBPASS_EXTERNAL,
	                               .srcStageMask =
	                                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
	                               .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
	                               .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
	                               .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
	VkRenderPassCreateInfo gfx_rpci = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
	                                   .attachmentCount = 1,
	                                   .pAttachments = &gfx_att,
	                                   .subpassCount = 1,
	                                   .pSubpasses = &gfx_subpass,
	                                   .dependencyCount = 1,
	                                   .pDependencies = &gfx_dep};
	VkRenderPass gfx_rp = VK_NULL_HANDLE;
	CHECK(vkCreateRenderPass(dev, &gfx_rpci, NULL, &gfx_rp));
	VkFramebufferCreateInfo gfx_fbci = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
	                                    .renderPass = gfx_rp,
	                                    .attachmentCount = 1,
	                                    .pAttachments = &gfx_view,
	                                    .width = EDB_GFX_SIDE,
	                                    .height = EDB_GFX_SIDE,
	                                    .layers = 1};
	VkFramebuffer gfx_fb = VK_NULL_HANDLE;
	CHECK(vkCreateFramebuffer(dev, &gfx_fbci, NULL, &gfx_fb));

	VkShaderModule vmod = VK_NULL_HANDLE, fmod = VK_NULL_HANDLE;
	VkShaderModuleCreateInfo vsmci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
	                                  .codeSize = sizeof(edb_gate_vert_spirv),
	                                  .pCode = edb_gate_vert_spirv};
	VkShaderModuleCreateInfo fsmci = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
	                                  .codeSize = sizeof(edb_gate_frag_spirv),
	                                  .pCode = edb_gate_frag_spirv};
	CHECK(vkCreateShaderModule(dev, &vsmci, NULL, &vmod));
	CHECK(vkCreateShaderModule(dev, &fsmci, NULL, &fmod));
	VkPipelineShaderStageCreateInfo gfx_stages[2] = {
		{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	         .stage = VK_SHADER_STAGE_VERTEX_BIT,
	         .module = vmod,
	         .pName = "main"},
		{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
	         .module = fmod,
	         .pName = "main"}};
	VkPipelineVertexInputStateCreateInfo gfx_vi = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
	VkPipelineInputAssemblyStateCreateInfo gfx_ia = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
	VkViewport gfx_vp = {
		.width = (float)EDB_GFX_SIDE, .height = (float)EDB_GFX_SIDE, .maxDepth = 1.0f};
	VkRect2D gfx_sc = {.extent = {EDB_GFX_SIDE, EDB_GFX_SIDE}};
	VkPipelineViewportStateCreateInfo gfx_vps = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.pViewports = &gfx_vp,
		.scissorCount = 1,
		.pScissors = &gfx_sc};
	VkPipelineRasterizationStateCreateInfo gfx_rs = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f};
	VkPipelineMultisampleStateCreateInfo gfx_ms = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
	VkPipelineColorBlendAttachmentState gfx_cba = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
	                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
	VkPipelineColorBlendStateCreateInfo gfx_cb = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &gfx_cba};
	VkGraphicsPipelineCreateInfo gpci = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
		.stageCount = 2,
		.pStages = gfx_stages,
		.pVertexInputState = &gfx_vi,
		.pInputAssemblyState = &gfx_ia,
		.pViewportState = &gfx_vps,
		.pRasterizationState = &gfx_rs,
		.pMultisampleState = &gfx_ms,
		.pColorBlendState = &gfx_cb,
		.layout = playout,
		.renderPass = gfx_rp,
		.subpass = 0};
	VkPipeline gfx_pipe = VK_NULL_HANDLE;
	CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &gfx_pipe));
	vkDestroyShaderModule(dev, fmod, NULL);
	vkDestroyShaderModule(dev, vmod, NULL);

	const VkDeviceSize gfx_rb_bytes = (VkDeviceSize)EDB_WORDS * 4u * sizeof(uint32_t);
	struct buffer gfx_rb_buf =
		make_typed_buffer(dev, &mem_props, gfx_rb_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                          readback_want, 0, false);
	uint32_t *gfx_rb_map = NULL;
	CHECK(vkMapMemory(dev, gfx_rb_buf.memory, 0, gfx_rb_bytes, 0, (void **)&gfx_rb_map));

	/* Two reusable primary command buffers (compute-only and 3D-only), neither with any
	 * SHADER_READ barrier so cross-submit SM GLOBAL_DATA/TEXTURE_DATA_CACHE invalidation is
	 * genuinely exercised. */
	VkCommandPoolCreateInfo cmdpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
	                                  .queueFamilyIndex = family};
	VkCommandPool cpool = VK_NULL_HANDLE;
	CHECK(vkCreateCommandPool(dev, &cmdpci, NULL, &cpool));
	VkCommandBuffer cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	VkCommandBufferAllocateInfo cbai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
	                                    .commandPool = cpool,
	                                    .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
	                                    .commandBufferCount = 2};
	CHECK(vkAllocateCommandBuffers(dev, &cbai, cbs));
	VkCommandBuffer cb = cbs[0];
	VkCommandBuffer cb_gfx = cbs[1];
	const VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	VkDescriptorBufferBindingInfoEXT bind_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
		.address = desc_addr,
		.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
	const uint32_t buffer_index = 0;
	const VkDeviceSize set_offset = 0;

	/* Compute CB: poison out_buf with a write-only barrier (no SHADER_READ invalidation). */
	CHECK(vkBeginCommandBuffer(cb, &bi));
	vkCmdFillBuffer(cb, out_buf.handle, 0, out_bytes, 0xdeadbeefu);
	barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	cmd_bind_buffers(cb, 1, &bind_info);
	cmd_set_offsets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &buffer_index,
	                &set_offset);
	vkCmdDispatch(cb, EDB_WORDS / 64, 1, 1);
	barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	VkBufferCopy rb_copy = {.size = out_bytes};
	vkCmdCopyBuffer(cb, out_buf.handle, rb_buf.handle, 1, &rb_copy);
	barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cb));

	/* 3D CB: clear target via LOAD_OP_CLEAR, fullscreen draw reading EDB sources, readback. */
	CHECK(vkBeginCommandBuffer(cb_gfx, &bi));
	VkClearValue gfx_clear = {
		.color = {.uint32 = {0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu}}};
	VkRenderPassBeginInfo rpbi = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
	                              .renderPass = gfx_rp,
	                              .framebuffer = gfx_fb,
	                              .renderArea = {.extent = {EDB_GFX_SIDE, EDB_GFX_SIDE}},
	                              .clearValueCount = 1,
	                              .pClearValues = &gfx_clear};
	vkCmdBeginRenderPass(cb_gfx, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(cb_gfx, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
	cmd_bind_buffers(cb_gfx, 1, &bind_info);
	cmd_set_offsets(cb_gfx, VK_PIPELINE_BIND_POINT_GRAPHICS, playout, 0, 1, &buffer_index,
	                &set_offset);
	vkCmdDraw(cb_gfx, 3, 1, 0, 0);
	vkCmdEndRenderPass(cb_gfx);
	VkBufferImageCopy img_copy = {
		.imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
		.imageExtent = {EDB_GFX_SIDE, EDB_GFX_SIDE, 1}};
	vkCmdCopyImageToBuffer(cb_gfx, gfx_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
	                       gfx_rb_buf.handle, 1, &img_copy);
	barrier(cb_gfx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cb_gfx));

	VkFence fence = VK_NULL_HANDLE;
	VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
	CHECK(vkCreateFence(dev, &fci, NULL, &fence));
	VkSubmitInfo si_comp = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                        .commandBufferCount = 1,
	                        .pCommandBuffers = &cb};
	VkSubmitInfo si_gfx = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                       .commandBufferCount = 1,
	                       .pCommandBuffers = &cb_gfx};

	static uint32_t expect[EDB_SOURCES][EDB_WORDS];
	for (uint32_t round = 0; round < EDB_ROUNDS; round++) {
		const bool partial = round == EDB_PARTIAL_ROUND;
		for (uint32_t s = 0; s < EDB_SOURCES; s++) {
			if (partial) {
				/* Only the middle word changes; the rest must keep the prior round. */
				const uint32_t mid = EDB_WORDS / 2;
				expect[s][mid] = edb_pattern(s, round, mid);
				src_map[s][mid] = expect[s][mid];
				continue;
			}
			for (uint32_t i = 0; i < EDB_WORDS; i++) {
				expect[s][i] = edb_pattern(s, round, i);
				src_map[s][i] = expect[s][i];
			}
		}
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si_comp, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t s = 0; s < EDB_SOURCES; s++)
			for (uint32_t i = 0; i < EDB_WORDS; i++) {
				const uint32_t got = rb_map[s * EDB_WORDS + i];
				if (got != expect[s][i])
					FAIL("Gate 11 compute (NVK_MACNV_EDB_GART=%s) %s round "
					     "%u%s idx %u: got %#x, want %#x",
					     edb_gart ? edb_gart : "(unset)", src_name[s], round,
					     partial ? " (partial)" : "", i, got, expect[s][i]);
			}
	}

	/* Separate 3D-only loop with distinct patterns so 3D SM GLOBAL_DATA / TEXTURE_DATA_CACHE
	 * invalidation is tested across back-to-back graphics submits without QMD uploads. */
	for (uint32_t round = 0; round < EDB_ROUNDS; round++) {
		const bool partial = round == EDB_PARTIAL_ROUND;
		const uint32_t pat_round = round + EDB_ROUNDS;
		for (uint32_t s = 0; s < EDB_SOURCES; s++) {
			if (partial) {
				const uint32_t mid = EDB_WORDS / 2;
				expect[s][mid] = edb_pattern(s, pat_round, mid);
				src_map[s][mid] = expect[s][mid];
				continue;
			}
			for (uint32_t i = 0; i < EDB_WORDS; i++) {
				expect[s][i] = edb_pattern(s, pat_round, i);
				src_map[s][i] = expect[s][i];
			}
		}
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si_gfx, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < EDB_WORDS; i++)
			for (uint32_t s = 0; s < EDB_SOURCES; s++) {
				const uint32_t got = gfx_rb_map[i * 4u + s];
				if (got != expect[s][i])
					FAIL("Gate 11 3D (NVK_MACNV_EDB_GART=%s) %s round %u%s "
					     "idx %u: got %#x, want %#x",
					     edb_gart ? edb_gart : "(unset)", src_name[s], round,
					     partial ? " (partial)" : "", i, got, expect[s][i]);
			}
	}
	printf("[PASS] mirror Gate 11: EXT_descriptor_buffer compute+3D UBO/SSBO/uniform-texel "
	       "reads track CPU writes (%u+%u rounds incl. partial, NVK_MACNV_EDB_GART=%s)\n",
	       (unsigned)EDB_ROUNDS, (unsigned)EDB_ROUNDS, edb_gart ? edb_gart : "(unset)");

	vkDestroyFence(dev, fence, NULL);
	vkDestroyCommandPool(dev, cpool, NULL);
	vkUnmapMemory(dev, gfx_rb_buf.memory);
	destroy_typed_buffer(dev, gfx_rb_buf);
	vkDestroyPipeline(dev, gfx_pipe, NULL);
	vkDestroyFramebuffer(dev, gfx_fb, NULL);
	vkDestroyRenderPass(dev, gfx_rp, NULL);
	vkDestroyImageView(dev, gfx_view, NULL);
	vkDestroyImage(dev, gfx_img, NULL);
	vkFreeMemory(dev, gfx_imem, NULL);
	vkDestroyPipeline(dev, pipe, NULL);
	vkDestroyPipelineLayout(dev, playout, NULL);
	vkDestroyDescriptorSetLayout(dev, dsl, NULL);
	vkUnmapMemory(dev, desc_buf.memory);
	destroy_typed_buffer(dev, desc_buf);
	vkUnmapMemory(dev, rb_buf.memory);
	destroy_typed_buffer(dev, rb_buf);
	destroy_typed_buffer(dev, out_buf);
	for (uint32_t s = 0; s < EDB_SOURCES; s++) {
		vkUnmapMemory(dev, src[s].memory);
		destroy_typed_buffer(dev, src[s]);
	}
	vkDestroyDevice(dev, NULL);
	vkDestroyInstance(inst, NULL);
}

/*
 * Gate 11 wrapper: when NVK_MACNV_EDB_GART is not explicitly pinned by the caller, exercise both
 * the default cached-GART mode and the NVK_MACNV_EDB_GART=0 mirror fallback. Must run after
 * destroy(&t) while the process is single-threaded so setenv/unsetenv is race-free.
 */
static void test_mirrored_edb_gate(void)
{
	if (getenv("NVK_MACNV_EDB_GART") != NULL) {
		test_mirrored_edb_gate_once();
		return;
	}
	test_mirrored_edb_gate_once();
	if (setenv("NVK_MACNV_EDB_GART", "0", 1) != 0)
		FAIL("setenv(NVK_MACNV_EDB_GART=0)");
	test_mirrored_edb_gate_once();
	unsetenv("NVK_MACNV_EDB_GART");
}

/*
 * Gate 12: classic VkDescriptorPool mirrored in isolated RO chunks. Reuses the Gate 11 compute
 * and 3D shaders (UBO via MME NVK_MME_BIND_CBUF_DESC + RO SSBO + uniform texel buffer) with a
 * single UPDATE_AFTER_BIND VkDescriptorSet whose bindings rotate between two distinct source banks
 * via vkUpdateDescriptorSets across recorded command buffers.
 */
static void test_mirrored_descriptor_pool_gate_once(void)
{
	const char *dp_env = getenv("NVK_MACNV_MIRROR_DESC_POOL");

	VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
	                         .apiVersion = VK_API_VERSION_1_3};
	VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
	                            .pApplicationInfo = &app};
	VkInstance inst = VK_NULL_HANDLE;
	CHECK(vkCreateInstance(&ici, NULL, &inst));

	uint32_t pcount = 0;
	CHECK(vkEnumeratePhysicalDevices(inst, &pcount, NULL));
	if (pcount == 0)
		FAIL("Gate 12: no physical devices");
	VkPhysicalDevice pdevs[8];
	if (pcount > 8)
		pcount = 8;
	CHECK(vkEnumeratePhysicalDevices(inst, &pcount, pdevs));
	VkPhysicalDevice phys = pdevs[0];

	VkPhysicalDeviceMemoryProperties mem_props = {0};
	vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

	uint32_t qcount = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, NULL);
	VkQueueFamilyProperties qprops[8];
	if (qcount > 8)
		qcount = 8;
	vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, qprops);
	uint32_t qfam = UINT32_MAX;
	for (uint32_t i = 0; i < qcount; i++) {
		if ((qprops[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
		    (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
			qfam = i;
			break;
		}
	}
	if (qfam == UINT32_MAX)
		FAIL("Gate 12: no graphics+compute queue family");

	VkPhysicalDeviceVulkan12Features feat12 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.descriptorIndexing = VK_TRUE,
		.descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE,
		.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE,
		.descriptorBindingUniformTexelBufferUpdateAfterBind = VK_TRUE,
	};
	float prio = 1.0f;
	VkDeviceQueueCreateInfo qci = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
	                               .queueFamilyIndex = qfam,
	                               .queueCount = 1,
	                               .pQueuePriorities = &prio};
	VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
	                          .pNext = &feat12,
	                          .queueCreateInfoCount = 1,
	                          .pQueueCreateInfos = &qci};
	VkDevice dev = VK_NULL_HANDLE;
	CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
	VkQueue q = VK_NULL_HANDLE;
	vkGetDeviceQueue(dev, qfam, 0, &q);

	const VkMemoryPropertyFlags upload_want =
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	const VkMemoryPropertyFlags readback_want =
		upload_want | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
	const VkBufferUsageFlags src_usage[EDB_SOURCES] = {
		VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
	};

	struct buffer bank[2][EDB_SOURCES];
	VkBufferView texel_views[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	uint32_t *bank_map[2][EDB_SOURCES];
	for (uint32_t b = 0; b < 2; b++) {
		for (uint32_t s = 0; s < EDB_SOURCES; s++) {
			bank[b][s] = make_typed_buffer(dev, &mem_props, EDB_BYTES, src_usage[s],
			                               upload_want,
			                               VK_MEMORY_PROPERTY_HOST_CACHED_BIT, false);
			CHECK(vkMapMemory(dev, bank[b][s].memory, 0, EDB_BYTES, 0,
			                  (void **)&bank_map[b][s]));
			for (uint32_t i = 0; i < EDB_WORDS; i++)
				bank_map[b][s][i] = edb_pattern(s, 100u + b, i);
		}
		VkBufferViewCreateInfo bvci = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
			.buffer = bank[b][2].handle,
			.format = VK_FORMAT_R32_UINT,
			.offset = 0,
			.range = EDB_BYTES,
		};
		CHECK(vkCreateBufferView(dev, &bvci, NULL, &texel_views[b]));
	}

	const VkDeviceSize out_bytes = EDB_SOURCES * EDB_BYTES;
	struct buffer out_buf = make_typed_buffer(dev, &mem_props, out_bytes,
	                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
	                                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
	                                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false);
	struct buffer rb_buf =
		make_typed_buffer(dev, &mem_props, out_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                          readback_want, 0, false);
	uint32_t *rb_map = NULL;
	CHECK(vkMapMemory(dev, rb_buf.memory, 0, out_bytes, 0, (void **)&rb_map));

	const VkShaderStageFlags read_stages =
		VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	VkDescriptorSetLayoutBinding bindings[EDB_BINDINGS] = {
		{.binding = 0,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = read_stages},
		{.binding = 1,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = read_stages},
		{.binding = 2,
	         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = read_stages},
		{.binding = 3,
	         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	         .descriptorCount = 1,
	         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
	};
	VkDescriptorBindingFlags bflags[EDB_BINDINGS] = {
		VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
		VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
		VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
		0,
	};
	VkDescriptorSetLayoutBindingFlagsCreateInfo bfci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
		.bindingCount = EDB_BINDINGS,
		.pBindingFlags = bflags,
	};
	VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
	CHECK(vkCreateDescriptorSetLayout(
		dev,
		&(VkDescriptorSetLayoutCreateInfo){
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.pNext = &bfci,
			.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
			.bindingCount = EDB_BINDINGS,
			.pBindings = bindings},
		NULL, &dsl));
	VkDescriptorPoolSize pool_sizes[3] = {
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 2},
		{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 4},
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, .descriptorCount = 2},
	};
	VkDescriptorPool dpool = VK_NULL_HANDLE;
	CHECK(vkCreateDescriptorPool(
		dev,
		&(VkDescriptorPoolCreateInfo){
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
			.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
			.maxSets = 2,
			.poolSizeCount = 3,
			.pPoolSizes = pool_sizes},
		NULL, &dpool));
	VkDescriptorSet dset = VK_NULL_HANDLE;
	CHECK(vkAllocateDescriptorSets(
		dev,
		&(VkDescriptorSetAllocateInfo){
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
			.descriptorPool = dpool,
			.descriptorSetCount = 1,
			.pSetLayouts = &dsl},
		&dset));

	VkPipelineLayout playout = VK_NULL_HANDLE;
	CHECK(vkCreatePipelineLayout(dev,
	                             &(VkPipelineLayoutCreateInfo){
					     .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
					     .setLayoutCount = 1,
					     .pSetLayouts = &dsl},
	                             NULL, &playout));

	VkShaderModule cs_mod = VK_NULL_HANDLE;
	CHECK(vkCreateShaderModule(
		dev,
		&(VkShaderModuleCreateInfo){.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
	                                    .codeSize = sizeof(edb_gate_spirv),
	                                    .pCode = edb_gate_spirv},
		NULL, &cs_mod));
	VkPipeline pipe = VK_NULL_HANDLE;
	CHECK(vkCreateComputePipelines(
		dev, VK_NULL_HANDLE, 1,
		&(VkComputePipelineCreateInfo){
			.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
			.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	                          .stage = VK_SHADER_STAGE_COMPUTE_BIT,
	                          .module = cs_mod,
	                          .pName = "main"},
			.layout = playout},
		NULL, &pipe));
	vkDestroyShaderModule(dev, cs_mod, NULL);

	/* 3D graphics pipeline exercising MME NVK_MME_BIND_CBUF_DESC on classic VkDescriptorPool. */
	const VkDeviceSize gfx_rb_bytes = (VkDeviceSize)EDB_WORDS * 4u * sizeof(uint32_t);
	VkImage gfx_img = VK_NULL_HANDLE;
	CHECK(vkCreateImage(dev,
	                    &(VkImageCreateInfo){.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
	                                         .imageType = VK_IMAGE_TYPE_2D,
	                                         .format = VK_FORMAT_R32G32B32A32_UINT,
	                                         .extent = {EDB_GFX_SIDE, EDB_GFX_SIDE, 1},
	                                         .mipLevels = 1,
	                                         .arrayLayers = 1,
	                                         .samples = VK_SAMPLE_COUNT_1_BIT,
	                                         .tiling = VK_IMAGE_TILING_OPTIMAL,
	                                         .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
	                                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
	                                         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED},
	                    NULL, &gfx_img));
	VkMemoryRequirements gfx_reqs = {0};
	vkGetImageMemoryRequirements(dev, gfx_img, &gfx_reqs);
	uint32_t gfx_mtype = UINT32_MAX;
	for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
		if ((gfx_reqs.memoryTypeBits & (1u << i)) &&
		    (mem_props.memoryTypes[i].propertyFlags &
		     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
			gfx_mtype = i;
			break;
		}
	}
	if (gfx_mtype == UINT32_MAX)
		FAIL("Gate 12: no DEVICE_LOCAL memory type for 3D target");
	VkDeviceMemory gfx_imem = VK_NULL_HANDLE;
	CHECK(vkAllocateMemory(
		dev,
		&(VkMemoryAllocateInfo){.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
	                                .allocationSize = gfx_reqs.size,
	                                .memoryTypeIndex = gfx_mtype},
		NULL, &gfx_imem));
	CHECK(vkBindImageMemory(dev, gfx_img, gfx_imem, 0));
	VkImageView gfx_view = VK_NULL_HANDLE;
	CHECK(vkCreateImageView(
		dev,
		&(VkImageViewCreateInfo){
			.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
			.image = gfx_img,
			.viewType = VK_IMAGE_VIEW_TYPE_2D,
			.format = VK_FORMAT_R32G32B32A32_UINT,
			.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
	                                     .levelCount = 1,
	                                     .layerCount = 1}},
		NULL, &gfx_view));
	VkAttachmentDescription gfx_att = {.format = VK_FORMAT_R32G32B32A32_UINT,
	                                   .samples = VK_SAMPLE_COUNT_1_BIT,
	                                   .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
	                                   .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
	                                   .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
	                                   .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
	                                   .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	                                   .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
	VkAttachmentReference gfx_ref = {.attachment = 0,
	                                 .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
	VkSubpassDescription gfx_sub = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
	                                .colorAttachmentCount = 1,
	                                .pColorAttachments = &gfx_ref};
	VkSubpassDependency gfx_dep = {
		.srcSubpass = 0,
		.dstSubpass = VK_SUBPASS_EXTERNAL,
		.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
		.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
	};
	VkRenderPass gfx_rp = VK_NULL_HANDLE;
	CHECK(vkCreateRenderPass(
		dev,
		&(VkRenderPassCreateInfo){.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
	                                  .attachmentCount = 1,
	                                  .pAttachments = &gfx_att,
	                                  .subpassCount = 1,
	                                  .pSubpasses = &gfx_sub,
	                                  .dependencyCount = 1,
	                                  .pDependencies = &gfx_dep},
		NULL, &gfx_rp));
	VkFramebuffer gfx_fb = VK_NULL_HANDLE;
	CHECK(vkCreateFramebuffer(
		dev,
		&(VkFramebufferCreateInfo){.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
	                                   .renderPass = gfx_rp,
	                                   .attachmentCount = 1,
	                                   .pAttachments = &gfx_view,
	                                   .width = EDB_GFX_SIDE,
	                                   .height = EDB_GFX_SIDE,
	                                   .layers = 1},
		NULL, &gfx_fb));
	VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
	CHECK(vkCreateShaderModule(
		dev,
		&(VkShaderModuleCreateInfo){.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
	                                    .codeSize = sizeof(edb_gate_vert_spirv),
	                                    .pCode = edb_gate_vert_spirv},
		NULL, &vs_mod));
	CHECK(vkCreateShaderModule(
		dev,
		&(VkShaderModuleCreateInfo){.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
	                                    .codeSize = sizeof(edb_gate_frag_spirv),
	                                    .pCode = edb_gate_frag_spirv},
		NULL, &fs_mod));
	VkPipelineShaderStageCreateInfo gfx_stages[2] = {
		{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	         .stage = VK_SHADER_STAGE_VERTEX_BIT,
	         .module = vs_mod,
	         .pName = "main"},
		{.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
	         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
	         .module = fs_mod,
	         .pName = "main"},
	};
	VkPipelineVertexInputStateCreateInfo gfx_vi = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
	VkPipelineInputAssemblyStateCreateInfo gfx_ia = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
	VkViewport gfx_vp = {
		.width = (float)EDB_GFX_SIDE, .height = (float)EDB_GFX_SIDE, .maxDepth = 1.0f};
	VkRect2D gfx_sc = {.extent = {EDB_GFX_SIDE, EDB_GFX_SIDE}};
	VkPipelineViewportStateCreateInfo gfx_vps = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.pViewports = &gfx_vp,
		.scissorCount = 1,
		.pScissors = &gfx_sc};
	VkPipelineRasterizationStateCreateInfo gfx_rs = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f};
	VkPipelineMultisampleStateCreateInfo gfx_ms = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
	VkPipelineColorBlendAttachmentState gfx_cba = {.colorWriteMask = 0xf};
	VkPipelineColorBlendStateCreateInfo gfx_cb = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &gfx_cba};
	VkPipeline gfx_pipe = VK_NULL_HANDLE;
	CHECK(vkCreateGraphicsPipelines(
		dev, VK_NULL_HANDLE, 1,
		&(VkGraphicsPipelineCreateInfo){
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.stageCount = 2,
			.pStages = gfx_stages,
			.pVertexInputState = &gfx_vi,
			.pInputAssemblyState = &gfx_ia,
			.pViewportState = &gfx_vps,
			.pRasterizationState = &gfx_rs,
			.pMultisampleState = &gfx_ms,
			.pColorBlendState = &gfx_cb,
			.layout = playout,
			.renderPass = gfx_rp},
		NULL, &gfx_pipe));
	vkDestroyShaderModule(dev, vs_mod, NULL);
	vkDestroyShaderModule(dev, fs_mod, NULL);

	struct buffer gfx_rb_buf =
		make_typed_buffer(dev, &mem_props, gfx_rb_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                          readback_want, 0, false);
	uint32_t *gfx_rb_map = NULL;
	CHECK(vkMapMemory(dev, gfx_rb_buf.memory, 0, gfx_rb_bytes, 0, (void **)&gfx_rb_map));

	VkCommandPool cpool = VK_NULL_HANDLE;
	CHECK(vkCreateCommandPool(
		dev,
		&(VkCommandPoolCreateInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
	                                   .queueFamilyIndex = qfam},
		NULL, &cpool));
	VkCommandBuffer cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
	CHECK(vkAllocateCommandBuffers(
		dev,
		&(VkCommandBufferAllocateInfo){
			.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = cpool,
			.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
			.commandBufferCount = 2},
		cbs));
	VkCommandBuffer cb = cbs[0], cb_gfx = cbs[1];
	const VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};

	/* Record compute and 3D CBs ONCE, then update dset in-place between submits via
	 * UPDATE_AFTER_BIND to verify mirrored VkDescriptorPool sync on every round. */
	CHECK(vkBeginCommandBuffer(cb, &bi));
	vkCmdFillBuffer(cb, out_buf.handle, 0, out_bytes, 0xdeadbeefu);
	barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0, NULL);
	vkCmdDispatch(cb, EDB_WORDS / 64, 1, 1);
	barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
	        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
	VkBufferCopy rb_copy = {.size = out_bytes};
	vkCmdCopyBuffer(cb, out_buf.handle, rb_buf.handle, 1, &rb_copy);
	barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cb));

	CHECK(vkBeginCommandBuffer(cb_gfx, &bi));
	VkClearValue gfx_clear = {
		.color = {.uint32 = {0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu}}};
	VkRenderPassBeginInfo rpbi = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
	                              .renderPass = gfx_rp,
	                              .framebuffer = gfx_fb,
	                              .renderArea = {.extent = {EDB_GFX_SIDE, EDB_GFX_SIDE}},
	                              .clearValueCount = 1,
	                              .pClearValues = &gfx_clear};
	vkCmdBeginRenderPass(cb_gfx, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(cb_gfx, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_pipe);
	vkCmdBindDescriptorSets(cb_gfx, VK_PIPELINE_BIND_POINT_GRAPHICS, playout, 0, 1, &dset, 0,
	                        NULL);
	vkCmdDraw(cb_gfx, 3, 1, 0, 0);
	vkCmdEndRenderPass(cb_gfx);
	VkBufferImageCopy img_copy = {
		.imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
		.imageExtent = {EDB_GFX_SIDE, EDB_GFX_SIDE, 1}};
	vkCmdCopyImageToBuffer(cb_gfx, gfx_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
	                       gfx_rb_buf.handle, 1, &img_copy);
	barrier(cb_gfx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(cb_gfx));

	VkFence fence = VK_NULL_HANDLE;
	CHECK(vkCreateFence(dev, &(VkFenceCreateInfo){.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO},
	                    NULL, &fence));
	VkSubmitInfo si_comp = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                        .commandBufferCount = 1,
	                        .pCommandBuffers = &cb};
	VkSubmitInfo si_gfx = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
	                       .commandBufferCount = 1,
	                       .pCommandBuffers = &cb_gfx};

	const VkDescriptorBufferInfo out_bi = {.buffer = out_buf.handle, .range = out_bytes};
	const VkWriteDescriptorSet w_out = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = dset,
		.dstBinding = 3,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		.pBufferInfo = &out_bi,
	};
	vkUpdateDescriptorSets(dev, 1, &w_out, 0, NULL);

	for (uint32_t round = 0; round < EDB_ROUNDS; round++) {
		const uint32_t b = round & 1u;
		for (uint32_t s = 0; s < EDB_SOURCES; s++)
			for (uint32_t i = 0; i < EDB_WORDS; i++)
				bank_map[b][s][i] = edb_pattern(s, 200u + round, i);

		VkDescriptorBufferInfo bi_ubo = {.buffer = bank[b][0].handle, .range = EDB_BYTES};
		VkDescriptorBufferInfo bi_ssbo = {.buffer = bank[b][1].handle, .range = EDB_BYTES};
		VkWriteDescriptorSet writes[3] = {
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = dset,
		         .dstBinding = 0,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		         .pBufferInfo = &bi_ubo},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = dset,
		         .dstBinding = 1,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		         .pBufferInfo = &bi_ssbo},
			{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		         .dstSet = dset,
		         .dstBinding = 2,
		         .descriptorCount = 1,
		         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
		         .pTexelBufferView = &texel_views[b]},
		};
		vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);

		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si_comp, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t s = 0; s < EDB_SOURCES; s++)
			for (uint32_t i = 0; i < EDB_WORDS; i++) {
				const uint32_t want = edb_pattern(s, 200u + round, i);
				const uint32_t got = rb_map[s * EDB_WORDS + i];
				if (got != want)
					FAIL("Gate 12 compute (NVK_MACNV_MIRROR_DESC_POOL=%s) "
					     "src=%u round=%u idx=%u: got %#x, want %#x",
					     dp_env ? dp_env : "(unset)", s, round, i, got, want);
			}

		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkQueueSubmit(q, 1, &si_gfx, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, WAIT_NS));
		for (uint32_t i = 0; i < EDB_WORDS; i++)
			for (uint32_t s = 0; s < EDB_SOURCES; s++) {
				const uint32_t want = edb_pattern(s, 200u + round, i);
				const uint32_t got = gfx_rb_map[i * 4u + s];
				if (got != want)
					FAIL("Gate 12 3D (NVK_MACNV_MIRROR_DESC_POOL=%s) "
					     "src=%u round=%u idx=%u: got %#x, want %#x",
					     dp_env ? dp_env : "(unset)", s, round, i, got, want);
			}
	}
	printf("[PASS] mirror Gate 12: classic VkDescriptorPool compute+3D UPDATE_AFTER_BIND "
	       "rebind (%u rounds, NVK_MACNV_MIRROR_DESC_POOL=%s)\n",
	       (unsigned)EDB_ROUNDS, dp_env ? dp_env : "(unset)");

	vkDestroyFence(dev, fence, NULL);
	vkDestroyCommandPool(dev, cpool, NULL);
	vkUnmapMemory(dev, gfx_rb_buf.memory);
	destroy_typed_buffer(dev, gfx_rb_buf);
	vkDestroyPipeline(dev, gfx_pipe, NULL);
	vkDestroyFramebuffer(dev, gfx_fb, NULL);
	vkDestroyRenderPass(dev, gfx_rp, NULL);
	vkDestroyImageView(dev, gfx_view, NULL);
	vkDestroyImage(dev, gfx_img, NULL);
	vkFreeMemory(dev, gfx_imem, NULL);
	vkDestroyPipeline(dev, pipe, NULL);
	vkDestroyPipelineLayout(dev, playout, NULL);
	vkDestroyDescriptorPool(dev, dpool, NULL);
	vkDestroyDescriptorSetLayout(dev, dsl, NULL);
	vkUnmapMemory(dev, rb_buf.memory);
	destroy_typed_buffer(dev, rb_buf);
	destroy_typed_buffer(dev, out_buf);
	for (uint32_t b = 0; b < 2; b++) {
		vkDestroyBufferView(dev, texel_views[b], NULL);
		for (uint32_t s = 0; s < EDB_SOURCES; s++) {
			vkUnmapMemory(dev, bank[b][s].memory);
			destroy_typed_buffer(dev, bank[b][s]);
		}
	}
	vkDestroyDevice(dev, NULL);
	vkDestroyInstance(inst, NULL);
}

static void test_mirrored_descriptor_pool_gate(void)
{
	if (getenv("NVK_MACNV_MIRROR_DESC_POOL") != NULL) {
		test_mirrored_descriptor_pool_gate_once();
		return;
	}
	test_mirrored_descriptor_pool_gate_once();
	if (setenv("NVK_MACNV_MIRROR_DESC_POOL", "0", 1) != 0)
		FAIL("setenv(NVK_MACNV_MIRROR_DESC_POOL=0)");
	test_mirrored_descriptor_pool_gate_once();
	unsetenv("NVK_MACNV_MIRROR_DESC_POOL");
}

static void destroy(const struct test *t)
{
	VkDevice dev = t->device;
	vkDestroyCommandPool(dev, t->pool, NULL);
	vkDestroyPipeline(dev, t->graphics, NULL);
	vkDestroyPipelineLayout(dev, t->graphics_layout, NULL);
	vkDestroyFramebuffer(dev, t->framebuffer, NULL);
	vkDestroyRenderPass(dev, t->pass, NULL);
	vkDestroyImageView(dev, t->view, NULL);
	vkDestroyImageView(dev, t->depth_view, NULL);
	vkDestroyImage(dev, t->depth, NULL);
	vkFreeMemory(dev, t->depth_memory, NULL);
	/* Release memory first: the tiled alias must pin the BO until its VA is gone. */
	vkFreeMemory(dev, t->image_memory, NULL);
	vkDestroyImage(dev, t->image, NULL);
	vkDestroyPipeline(dev, t->compute, NULL);
	vkDestroyPipelineLayout(dev, t->compute_layout, NULL);
	vkDestroyDescriptorPool(dev, t->descriptors, NULL);
	vkDestroyDescriptorSetLayout(dev, t->set_layout, NULL);
	vkDestroyBuffer(dev, t->storage.handle, NULL);
	vkFreeMemory(dev, t->storage.memory, NULL);
	vkDestroyBuffer(dev, t->staging.handle, NULL);
	vkFreeMemory(dev, t->staging.memory, NULL);
	vkDestroyDevice(dev, NULL);
	vkDestroyInstance(t->instance, NULL);
}

int main(void)
{
	/* Also bound socket calls, queue submission, thread join and teardown, none
	 * of which have explicit timeouts in the public APIs. */
	alarm(60);
	struct test t = {0};
	init_device(&t);
	sparse_idle(&t);
	VkImage tiny;
	VkDeviceMemory memory;
	depth_image(&t, 1, &tiny, &memory);
	vkDestroyImage(t.device, tiny, NULL);
	vkFreeMemory(t.device, memory, NULL);
	t.staging = make_buffer(&t, STAGING_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
	                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	void *mapped;
	CHECK(vkMapMemory(t.device, t.staging.memory, 0, STAGING_BYTES, 0, &mapped));
	memset(mapped, 0xa5, STAGING_BYTES);
	VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	                                  .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	CHECK(vkBeginCommandBuffer(t.cmd, &begin));
	record_compute(&t);
	record_triangle(&t);
	barrier(t.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
	        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
	CHECK(vkEndCommandBuffer(t.cmd));
	submit(&t);
	verify(mapped);
	vkUnmapMemory(t.device, t.staging.memory);
	test_gart_l2_coherency_and_queries(&t);
	test_gart_l2_host_wait_event(&t);
	test_mirrored_upload_gart_gates(&t);
	destroy(&t);
	test_mirrored_edb_gate();
	test_mirrored_descriptor_pool_gate();
	alarm(0);
	puts("test_macnv_nvk_live: PASS");
	return 0;
}
