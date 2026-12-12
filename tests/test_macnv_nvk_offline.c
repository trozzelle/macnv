// SPDX-License-Identifier: MIT
#include "macnv/wire.h"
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

static int silent_peer(PFN_vkGetInstanceProcAddr gipa)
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
		failed = child < 0 || probe(gipa, 0, 1);
		failed |= child_failed(child);
	}
	close(listener);
	unlink(path);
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
	int failed = !gipa || fork_mapping() || probe(gipa, 0, 0) ||
	             probe(vkGetInstanceProcAddr, 1, 0) || silent_peer(gipa);
	dlclose(handle);
	return failed;
}
