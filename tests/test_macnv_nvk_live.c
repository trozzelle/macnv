/*
 * Live NVK gate. Run from the project root with only the macnv NVK ICD enabled.
 * NVK and libcuda inherit the same MACNV_SOCKET. The caller owns daemon startup,
 * vulkaninfo and the clean shutdown check.
 */
#include "macnv/cuda_driver.h"

#include <vulkan/vulkan.h>

#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
	STAGING_BYTES = COMPUTE_BYTES + SIDE * SIDE * 4,
};
#define WAIT_NS UINT64_C(10000000000)

struct buffer {
	VkBuffer handle;
	VkDeviceMemory memory;
};

struct test {
	VkInstance instance;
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
	VkRenderPass pass;
	VkFramebuffer framebuffer;
};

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
	const VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
	uint32_t family = 0;
	while (family < count && (families[family].queueFlags & required) != required)
		family++;
	free(families);
	if (family == count)
		FAIL("no graphics + compute queue");

	const float priority = 1.0f;
	VkDeviceQueueCreateInfo queue = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
	                                 .queueFamilyIndex = family,
	                                 .queueCount = 1,
	                                 .pQueuePriorities = &priority};
	VkPhysicalDeviceTimelineSemaphoreFeatures timeline = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
		.timelineSemaphore = VK_TRUE};
	VkDeviceCreateInfo device = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
	                             .pNext = &timeline,
	                             .queueCreateInfoCount = 1,
	                             .pQueueCreateInfos = &queue};
	CHECK(vkCreateDevice(physical, &device, NULL, &t->device));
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
	VkAttachmentDescription color = {.format = image.format,
	                                 .samples = image.samples,
	                                 .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
	                                 .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
	                                 .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
	                                 .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
	                                 .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	                                 .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
	VkAttachmentReference ref = {.attachment = 0,
	                             .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
	VkSubpassDescription subpass = {.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
	                                .colorAttachmentCount = 1,
	                                .pColorAttachments = &ref};
	VkSubpassDependency dep = {.srcSubpass = 0,
	                           .dstSubpass = VK_SUBPASS_EXTERNAL,
	                           .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
	                           .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
	                           .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
	                           .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
	VkRenderPassCreateInfo pass = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
	                               .attachmentCount = 1,
	                               .pAttachments = &color,
	                               .subpassCount = 1,
	                               .pSubpasses = &subpass,
	                               .dependencyCount = 1,
	                               .pDependencies = &dep};
	CHECK(vkCreateRenderPass(dev, &pass, NULL, &t->pass));
	VkFramebufferCreateInfo fb = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
	                              .renderPass = t->pass,
	                              .attachmentCount = 1,
	                              .pAttachments = &t->view,
	                              .width = SIDE,
	                              .height = SIDE,
	                              .layers = 1};
	CHECK(vkCreateFramebuffer(dev, &fb, NULL, &t->framebuffer));
}

static void record_triangle(struct test *t)
{
	make_target(t);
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
		.pColorBlendState = &blend,
		.layout = t->graphics_layout,
		.renderPass = t->pass};
	CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pipeline, NULL, &t->graphics));
	vkDestroyShaderModule(dev, stages[0].module, NULL);
	vkDestroyShaderModule(dev, stages[1].module, NULL);

	VkClearValue blue = {.color.float32 = {0, 0, 1, 1}};
	VkRenderPassBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
	                               .renderPass = t->pass,
	                               .framebuffer = t->framebuffer,
	                               .renderArea = area,
	                               .clearValueCount = 1,
	                               .pClearValues = &blue};
	vkCmdBeginRenderPass(t->cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(t->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, t->graphics);
	vkCmdDraw(t->cmd, 3, 1, 0, 0);
	vkCmdEndRenderPass(t->cmd);
	VkBufferImageCopy copy = {
		.bufferOffset = COMPUTE_BYTES,
		.imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1},
		.imageExtent = {SIDE, SIDE, 1}};
	vkCmdCopyImageToBuffer(t->cmd, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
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
			if (memcmp(pixel, inside ? red : blue, 4) != 0)
				FAIL("RGBA8 (%d,%d): got (%u,%u,%u,%u), expected %s", x, y,
				     pixel[0], pixel[1], pixel[2], pixel[3],
				     inside ? "red" : "blue");
		}
	}
	printf("[PASS] graphics: all %dx%d optimal-tiled RGBA8 triangle and clear pixels\n", SIDE,
	       SIDE);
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
	destroy(&t);
	alarm(0);
	puts("test_macnv_nvk_live: PASS");
	return 0;
}
