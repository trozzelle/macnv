// SPDX-License-Identifier: MIT
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <vulkan/vulkan.h>

static int probe(PFN_vkGetInstanceProcAddr gipa, int loader)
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
	uint32_t count = UINT32_MAX;
	uint64_t before = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	result = enumerate(instance, &count, NULL);
	uint64_t end = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	destroy(instance, NULL);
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
	return end - start >= 50000000 || (!loader && end - before >= 1000000);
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
	int failed = !gipa || probe(gipa, 0) || probe(vkGetInstanceProcAddr, 1);
	dlclose(handle);
	return failed;
}
