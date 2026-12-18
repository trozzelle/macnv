CC ?= cc
CXX ?= c++
UNAME_S := $(shell uname -s)
PREFIX ?= $(HOME)/.local/macnv
VERSION ?= 0.1.0-dev
ifeq ($(origin BUILD_ID),undefined)
BUILD_ID := $(shell git rev-parse --short HEAD 2>/dev/null || echo dev)
endif
BUILD_DIR := build
ASAN_DIR := $(BUILD_DIR)/asan
FUZZ_DIR := $(BUILD_DIR)/fuzz
COV_DIR := $(BUILD_DIR)/cov
VERSION_STAMP := $(BUILD_DIR)/version.stamp

# VERSION and BUILD_ID are baked into C string literals: allow only [0-9A-Za-z._+-].
_VER_OK_CHARS := 0 1 2 3 4 5 6 7 8 9 a b c d e f g h i j k l m n o p q r s t u v w x y z A B C D E F G H I J K L M N O P Q R S T U V W X Y Z . _ + -
_COMMA := ,
_strip_ok = $(if $(2),$(call _strip_ok,$(subst $(firstword $(2)),,$(1)),$(wordlist 2,$(words $(2)),$(2))),$(1))
define _validate_token
$(if $(findstring $$,$(value $(1)))$(findstring $(_COMMA),$(value $(1))),$(error Invalid $(1): allowed characters are [0-9A-Za-z._+-]))$(if $(filter 1,$(words $($(1)))),,$(error Invalid $(1): must be a single non-empty token))$(if $(call _strip_ok,$($(1)),$(_VER_OK_CHARS)),$(error Invalid $(1) '$($(1))': allowed characters are [0-9A-Za-z._+-]))
endef
$(strip $(call _validate_token,VERSION))
$(strip $(call _validate_token,BUILD_ID))

COMMON_INC := -Iinclude -Isrc
TINYNV_INC := -Isrc/tinynv/include -Isrc/tinynv
DEPFLAGS := -MMD -MP

ifeq ($(UNAME_S),Darwin)
MACOS_MIN_VERSION ?= 15.0
MACOS_MIN_FLAG := -mmacosx-version-min=$(MACOS_MIN_VERSION)
MACOSX_DEPLOYMENT_TARGET := $(MACOS_MIN_VERSION)
export MACOSX_DEPLOYMENT_TARGET
LDFLAGS_HEADERPAD := -Wl,-headerpad_max_install_names
DYLIB_EXT := dylib
DYLIB_FLAG = -dynamiclib -install_name @rpath/$(1) $(MACOS_MIN_FLAG) $(LDFLAGS_HEADERPAD)
DYLIB_RPATH := -Wl,-rpath,@loader_path
BIN_RPATH := $(MACOS_MIN_FLAG) -Wl,-rpath,@executable_path/../lib -Wl,-rpath,@executable_path/../../lib -Wl,-rpath,@executable_path $(LDFLAGS_HEADERPAD)
CXX_STDLIB := -lc++
else
MACOS_MIN_FLAG :=
LDFLAGS_HEADERPAD :=
DYLIB_EXT := so
DYLIB_FLAG = -shared -Wl,-soname,$(1)
DYLIB_RPATH := -Wl,-rpath,'$$ORIGIN'
BIN_RPATH := -Wl,-rpath,'$$ORIGIN/../lib' -Wl,-rpath,'$$ORIGIN/../../lib' -Wl,-rpath,'$$ORIGIN'
CXX_STDLIB := -lstdc++
endif
LDFLAGS_BIN := $(MACOS_MIN_FLAG) $(LDFLAGS_HEADERPAD)

STRICT_C_WARN := -Wall -Wextra -Werror -Wshadow -Wformat=2 -Wundef -Wstrict-prototypes
CFLAGS_BASE := -std=c11 -O2 -g -fPIC $(MACOS_MIN_FLAG) $(DEPFLAGS)
CFLAGS_STRICT := $(CFLAGS_BASE) $(STRICT_C_WARN) $(COMMON_INC)
CXX_STD := -std=c++17
CXXFLAGS_STRICT = $(CXX_STD) -O2 -g -fPIC $(MACOS_MIN_FLAG) $(DEPFLAGS) -Wall -Wextra -Werror $(COMMON_INC)
CFLAGS_TINYNV := $(CFLAGS_BASE) -Wall -Wextra -Werror -Wno-unused-parameter $(TINYNV_INC)
ASAN_FLAGS := -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g
VERSION_DEFS := -DMACNV_VERSION='"$(VERSION)"' -DMACNV_BUILD_ID='"$(BUILD_ID)"'

# The macnv CLI is C++20 and receives the version/build identifiers.
CLI_FLAGS := -Wshadow -Wformat=2 -Wundef $(TINYNV_INC) $(VERSION_DEFS)
$(BUILD_DIR)/src/cli/%.o: CXX_STD := -std=c++20
$(ASAN_DIR)/src/cli/%.o: CXX_STD := -std=c++20
CLI_TEST_CXXFLAGS = -std=c++20 -O1 -g $(MACOS_MIN_FLAG) -Wall -Wextra -Werror $(CLI_FLAGS) $(COMMON_INC)

LLVM_DEMANGLE_LIB := $(firstword $(wildcard \
	/opt/homebrew/opt/llvm/lib/libLLVMDemangle.a \
	/opt/homebrew/opt/llvm@*/lib/libLLVMDemangle.a \
	/usr/local/opt/llvm/lib/libLLVMDemangle.a \
	/usr/local/opt/llvm@*/lib/libLLVMDemangle.a))
ifneq ($(LLVM_DEMANGLE_LIB),)
LLVM_DEMANGLE_ROOT := $(patsubst %/lib/libLLVMDemangle.a,%,$(LLVM_DEMANGLE_LIB))
DEMANGLE_CXXFLAGS := -DMACNV_USE_LLVM_DEMANGLE -I$(LLVM_DEMANGLE_ROOT)/include
DEMANGLE_LIBS := $(LLVM_DEMANGLE_LIB)
else
DEMANGLE_CXXFLAGS :=
DEMANGLE_LIBS :=
endif

TINYNV_SRCS := \
	src/tinynv/err.c \
	src/tinynv/build_id.c \
	src/tinynv/qmd.c \
	src/tinynv/image.c \
	src/tinynv/arena.c \
	src/tinynv/exec.c \
	src/tinynv/cubin.c \
	src/tinynv/sha256.c \
	src/tinynv/fw.c \
	src/tinynv/dev.c \
	src/tinynv/mmu.c \
	src/tinynv/tlsf.c \
	src/tinynv/pt.c \
	src/tinynv/gpu.c \
	src/tinynv/gsp.c \
	src/tinynv/flcn.c \
	src/tinynv/vbios.c \
	src/tinynv/submit.c \
	src/tinynv/vk.c \
	src/tinynv/tinynv.c \
	src/tinynv/pci_replay.c \
	src/tinynv/pci_tinygpu.c
ifeq ($(UNAME_S),Linux)
TINYNV_SRCS += src/tinynv/pci_sysfs.c
endif

TINYNV_OBJS := $(TINYNV_SRCS:%.c=$(BUILD_DIR)/%.o)
TINYNV_ASAN_OBJS := $(TINYNV_SRCS:%.c=$(ASAN_DIR)/%.o)

CLI_SRCS := $(sort $(wildcard src/cli/*.cpp))
CLI_LIB_SRCS := $(filter-out src/cli/macnv_main.cpp,$(CLI_SRCS))
CLI_OBJS := $(CLI_SRCS:%.cpp=$(BUILD_DIR)/%.o)
CLI_ASAN_LIB_OBJS := $(CLI_LIB_SRCS:%.cpp=$(ASAN_DIR)/%.o)
CLI_C_OBJS := $(BUILD_DIR)/src/macnv_wire.o $(BUILD_DIR)/src/macnv_firmware.o $(BUILD_DIR)/src/tinynv/sha256.o \
	$(BUILD_DIR)/src/macnvd_power.o $(BUILD_DIR)/src/macnv_power_config.o

LIBWIRE := $(BUILD_DIR)/libmacnv_wire.$(DYLIB_EXT)
LIBCUDA := $(BUILD_DIR)/libcuda.$(DYLIB_EXT)
LIBCUDART := $(BUILD_DIR)/libcudart.$(DYLIB_EXT)
LIBCUBLAS := $(BUILD_DIR)/libcublas.$(DYLIB_EXT)
ifeq ($(UNAME_S),Darwin)
LIBMETAL := $(BUILD_DIR)/libmacnv_metal.$(DYLIB_EXT)
LIBWSI_METAL := $(BUILD_DIR)/libmacnv_wsi_metal.$(DYLIB_EXT)
else
LIBMETAL :=
LIBWSI_METAL :=
endif
BIN_MACNVD := $(BUILD_DIR)/macnvd
BIN_PROBE := $(BUILD_DIR)/macnv-probe
BIN_STAT := $(BUILD_DIR)/macnv-stat
BIN_MACNV := $(BUILD_DIR)/macnv

ASAN_TESTS := \
	$(ASAN_DIR)/test_tinynv_init_pci \
	$(ASAN_DIR)/test_tinynv_vk \
	$(ASAN_DIR)/test_tinygpu_select \
	$(ASAN_DIR)/test_macnv_firmware \
	$(ASAN_DIR)/test_macnv_wire \
	$(ASAN_DIR)/test_macnv_discover \
	$(ASAN_DIR)/test_macnv_slab_pool \
	$(ASAN_DIR)/test_macnv_metal_ring \
	$(ASAN_DIR)/test_macnv_power \
	$(ASAN_DIR)/test_macnvd_gaming \
	$(ASAN_DIR)/test_macnvd_cuda \
	$(ASAN_DIR)/test_macnvd_vk \
	$(ASAN_DIR)/test_macnv_libcuda \
	$(ASAN_DIR)/test_macnv_libcudart \
	$(ASAN_DIR)/test_macnv_libcublas \
	$(ASAN_DIR)/test_macnv_pci_slab \
	$(ASAN_DIR)/test_macnv_slabs_e2e \
	$(ASAN_DIR)/test_macnvd_server \
	$(ASAN_DIR)/test_macnv_gpu_state \
	$(ASAN_DIR)/test_macnv_power_cli \
	$(ASAN_DIR)/test_macnv_gpu_cli \
	$(ASAN_DIR)/test_macnv_cli
ifeq ($(UNAME_S),Darwin)
ASAN_TESTS += $(ASAN_DIR)/test_macnv_metal_offline $(ASAN_DIR)/test_macnv_metal_adapters $(ASAN_DIR)/test_macnv_wsi_metal
endif

.PHONY: FORCE all macnv macnvd macnv-probe macnv-stat install install-prefix dist test test-asan test-asan-bins \
	test-macnv-install coverage fuzz lint lint-sh lint-py lint-ci lint-docs format format-check clean

all: $(BUILD_DIR)/libtinynv.a $(LIBWIRE) $(LIBCUDA) $(LIBCUDART) $(LIBCUBLAS) $(LIBMETAL) $(LIBWSI_METAL) $(BIN_MACNVD) $(BIN_PROBE) $(BIN_STAT)
macnv: $(BIN_MACNV)
macnvd: $(BIN_MACNVD)
macnv-probe: $(BIN_PROBE)
macnv-stat: $(BIN_STAT)

.PHONY: nvk nvk-universal test-nvk-offline test-nvk-live test-wire-abi \
	libmacnv_wire-x86_64 libmacnv_metal-x86_64 libmacnv_wsi_metal-x86_64
nvk:
	scripts/build-nvk.sh

nvk-universal:
	scripts/build-nvk.sh --universal

NVK_ICD = $(abspath $(BUILD_DIR)/nvk/install/share/vulkan/icd.d/nouveau_icd.json)
NVK_ENV = VK_DRIVER_FILES="$(NVK_ICD)" VK_ICD_FILENAMES="$(NVK_ICD)"

test-nvk-offline: $(BUILD_DIR)/test_macnv_nvk_offline
	bash tests/test_nvk_wsi_metal_offline.sh $(BUILD_DIR)/nvk/install/lib/libvulkan_nouveau.dylib

test-nvk-live: $(BUILD_DIR)/test_macnv_nvk_live
	$(NVK_ENV) vulkaninfo --summary
	$(NVK_ENV) $<

$(BUILD_DIR)/nvk.%.spv: tests/nvk.%
	@mkdir -p $(@D)
	glslangValidator -V -o $@ $<

NVK_TEST_SERVER := $(addprefix $(BUILD_DIR)/src/,macnvd_server.o macnvd_cuda.o macnvd_vk.o macnvd_power.o macnv_power_config.o)
$(BUILD_DIR)/test_macnv_nvk_offline: tests/test_macnv_nvk_offline.c $(LIBWIRE) $(NVK_TEST_SERVER)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(BIN_RPATH) $< $(NVK_TEST_SERVER) $$(pkg-config --cflags --libs vulkan) -L$(BUILD_DIR) -lmacnv_wire -lpthread -o $@

$(BUILD_DIR)/test_macnv_nvk_live: tests/test_macnv_nvk_live.c $(LIBCUDA) $(LIBWIRE) $(addprefix $(BUILD_DIR)/nvk.,comp.spv vert.spv frag.spv mirror.comp.spv mirror_cas.comp.spv)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(BIN_RPATH) $< $$(pkg-config --cflags --libs vulkan) -L$(BUILD_DIR) -lcuda -lmacnv_wire -lpthread -o $@

# Rebuild version-stamped objects whenever VERSION or BUILD_ID changes.
$(VERSION_STAMP): FORCE
	@mkdir -p $(@D)
	@if ! printf '%s\n%s\n' '$(VERSION)' '$(BUILD_ID)' | cmp -s - $@ 2>/dev/null; then \
		printf '%s\n%s\n' '$(VERSION)' '$(BUILD_ID)' > $@; \
	fi
FORCE:

$(BUILD_DIR)/src/macnvd.o $(BUILD_DIR)/src/macnvd_cuda.o $(BUILD_DIR)/src/macnvd_vk.o $(BUILD_DIR)/src/macnv_wire.o $(BUILD_DIR)/src/libcuda.o $(BUILD_DIR)/src/tinynv/build_id.o: $(VERSION_STAMP)
$(ASAN_DIR)/src/macnvd_cuda.o $(ASAN_DIR)/src/macnvd_vk.o $(ASAN_DIR)/src/macnv_wire.o $(ASAN_DIR)/src/libcuda.o $(ASAN_DIR)/src/tinynv/build_id.o: $(VERSION_STAMP)
$(BUILD_DIR)/src/cli/macnv_paths.o $(BUILD_DIR)/src/cli/macnv_sdk.o: $(VERSION_STAMP)
$(ASAN_DIR)/src/cli/macnv_paths.o $(ASAN_DIR)/src/cli/macnv_sdk.o: $(VERSION_STAMP)
$(BUILD_DIR)/src/tinynv/build_id.o: CFLAGS_TINYNV += -DTINYNV_BUILD_ID='"$(BUILD_ID)"'
$(ASAN_DIR)/src/tinynv/build_id.o: CFLAGS_TINYNV += -DTINYNV_BUILD_ID='"$(BUILD_ID)"'

$(BUILD_DIR)/src/tinynv/%.o: src/tinynv/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_TINYNV) -c $< -o $@

$(ASAN_DIR)/src/tinynv/%.o: src/tinynv/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_TINYNV) $(ASAN_FLAGS) -c $< -o $@

$(BUILD_DIR)/src/%.o: src/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(VERSION_DEFS) -c $< -o $@

$(ASAN_DIR)/src/%.o: src/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(VERSION_DEFS) $(ASAN_FLAGS) -c $< -o $@

$(BUILD_DIR)/src/cli/%.o: src/cli/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_STRICT) $(CLI_FLAGS) -c $< -o $@

$(ASAN_DIR)/src/cli/%.o: src/cli/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_STRICT) $(CLI_FLAGS) $(ASAN_FLAGS) -c $< -o $@

$(BUILD_DIR)/src/%.o: src/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_STRICT) $(DEMANGLE_CXXFLAGS) -c $< -o $@

$(ASAN_DIR)/src/%.o: src/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_STRICT) $(DEMANGLE_CXXFLAGS) $(ASAN_FLAGS) -c $< -o $@

$(BUILD_DIR)/src/%.o: src/%.mm
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_STRICT) -fno-objc-arc -x objective-c++ -c $< -o $@

$(ASAN_DIR)/src/%.o: src/%.mm
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_STRICT) -fno-objc-arc -x objective-c++ $(ASAN_FLAGS) -c $< -o $@

$(BUILD_DIR)/libtinynv.a: $(TINYNV_OBJS)
	@mkdir -p $(@D)
	ar rcs $@ $^

$(ASAN_DIR)/libtinynv.a: $(TINYNV_ASAN_OBJS)
	@mkdir -p $(@D)
	ar rcs $@ $^

$(LIBWIRE): $(BUILD_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(call DYLIB_FLAG,libmacnv_wire.$(DYLIB_EXT)) $< -o $@

$(LIBCUDA): $(BUILD_DIR)/src/libcuda.o $(LIBWIRE)
	@mkdir -p $(@D)
	$(CC) $(call DYLIB_FLAG,libcuda.$(DYLIB_EXT)) $(DYLIB_RPATH) $(BUILD_DIR)/src/libcuda.o -L$(BUILD_DIR) -lmacnv_wire -lpthread -o $@

$(LIBCUDART): $(BUILD_DIR)/src/libcudart.o $(BUILD_DIR)/src/cudart_fatbin.o $(BUILD_DIR)/src/cudart_demangle.o $(LIBCUDA)
	@mkdir -p $(@D)
	$(CC) $(call DYLIB_FLAG,libcudart.$(DYLIB_EXT)) $(DYLIB_RPATH) $(BUILD_DIR)/src/libcudart.o $(BUILD_DIR)/src/cudart_fatbin.o $(BUILD_DIR)/src/cudart_demangle.o $(DEMANGLE_LIBS) -L$(BUILD_DIR) -lcuda -lpthread $(CXX_STDLIB) -o $@

$(LIBCUBLAS): $(BUILD_DIR)/src/libcublas.o $(LIBCUDA)
	@mkdir -p $(@D)
	$(CC) $(call DYLIB_FLAG,libcublas.$(DYLIB_EXT)) $(DYLIB_RPATH) $(BUILD_DIR)/src/libcublas.o -L$(BUILD_DIR) -lcuda -lpthread -o $@

ifeq ($(UNAME_S),Darwin)
$(LIBMETAL): $(BUILD_DIR)/src/macnv_metal.o $(BUILD_DIR)/src/macnv_metal_ring.o
	@mkdir -p $(@D)
	$(CXX) $(call DYLIB_FLAG,libmacnv_metal.$(DYLIB_EXT)) $(DYLIB_RPATH) $^ -framework Metal -framework Foundation -lpthread -o $@

$(LIBWSI_METAL): $(BUILD_DIR)/src/wsi_metal/macnv_wsi_metal.o $(LIBMETAL)
	@mkdir -p $(@D)
	$(CXX) $(call DYLIB_FLAG,libmacnv_wsi_metal.$(DYLIB_EXT)) $(DYLIB_RPATH) $(BUILD_DIR)/src/wsi_metal/macnv_wsi_metal.o -L$(BUILD_DIR) -lmacnv_metal -framework Metal -framework QuartzCore -framework CoreGraphics -framework Foundation -lpthread -o $@

X86_DIR := $(BUILD_DIR)/x86_64
X86_ARCH := -arch x86_64
LIBWIRE_X86 := $(X86_DIR)/libmacnv_wire.$(DYLIB_EXT)
LIBMETAL_X86 := $(X86_DIR)/libmacnv_metal.$(DYLIB_EXT)
LIBWSI_METAL_X86 := $(X86_DIR)/libmacnv_wsi_metal.$(DYLIB_EXT)

$(X86_DIR)/src/macnv_wire.o: $(VERSION_STAMP)

$(X86_DIR)/src/%.o: src/%.c
	@mkdir -p $(@D)
	$(CC) $(X86_ARCH) $(CFLAGS_STRICT) $(TINYNV_INC) $(VERSION_DEFS) -c $< -o $@

$(X86_DIR)/src/%.o: src/%.mm
	@mkdir -p $(@D)
	$(CXX) $(X86_ARCH) $(CXXFLAGS_STRICT) -fno-objc-arc -x objective-c++ -c $< -o $@

# Staging compares slice timestamps. Link each x86_64 client after its native
# counterpart, even when both architectures are built in parallel.
$(LIBWIRE_X86): $(X86_DIR)/src/macnv_wire.o $(LIBWIRE)
	@mkdir -p $(@D)
	$(CC) $(X86_ARCH) $(call DYLIB_FLAG,libmacnv_wire.$(DYLIB_EXT)) $(DYLIB_RPATH) $< -o $@

$(LIBMETAL_X86): $(X86_DIR)/src/macnv_metal.o $(X86_DIR)/src/macnv_metal_ring.o $(LIBMETAL)
	@mkdir -p $(@D)
	$(CXX) $(X86_ARCH) $(call DYLIB_FLAG,libmacnv_metal.$(DYLIB_EXT)) $(DYLIB_RPATH) $(filter %.o,$^) -framework Metal -framework Foundation -lpthread -o $@

$(LIBWSI_METAL_X86): $(X86_DIR)/src/wsi_metal/macnv_wsi_metal.o $(LIBMETAL_X86) $(LIBWSI_METAL)
	@mkdir -p $(@D)
	$(CXX) $(X86_ARCH) $(call DYLIB_FLAG,libmacnv_wsi_metal.$(DYLIB_EXT)) $(DYLIB_RPATH) $(X86_DIR)/src/wsi_metal/macnv_wsi_metal.o -L$(X86_DIR) -lmacnv_metal -framework Metal -framework QuartzCore -framework CoreGraphics -framework Foundation -lpthread -o $@

libmacnv_wire-x86_64: $(LIBWIRE_X86)
libmacnv_metal-x86_64: $(LIBMETAL_X86)
libmacnv_wsi_metal-x86_64: $(LIBWSI_METAL_X86)

$(BUILD_DIR)/test_macnv_wire_abi_arm64: tests/test_macnv_wire_abi.c include/macnv/wire.h
	@mkdir -p $(@D)
	$(CC) -arch arm64 $(CFLAGS_STRICT) $< -o $@

$(BUILD_DIR)/test_macnv_wire_abi_x86_64: tests/test_macnv_wire_abi.c include/macnv/wire.h
	@mkdir -p $(@D)
	$(CC) -arch x86_64 $(CFLAGS_STRICT) $< -o $@

test-wire-abi: $(BUILD_DIR)/test_macnv_wire_abi_arm64 $(BUILD_DIR)/test_macnv_wire_abi_x86_64
	@echo "=== test-wire-abi (arm64 + x86_64) ==="
	@./$(BUILD_DIR)/test_macnv_wire_abi_arm64 > $(BUILD_DIR)/wire_abi_arm64.txt
	@if arch -x86_64 /usr/bin/true 2>/dev/null; then \
		arch -x86_64 ./$(BUILD_DIR)/test_macnv_wire_abi_x86_64 > $(BUILD_DIR)/wire_abi_x86_64.txt && \
		diff -u $(BUILD_DIR)/wire_abi_arm64.txt $(BUILD_DIR)/wire_abi_x86_64.txt && \
		echo "test-wire-abi: arm64 and x86_64 tables match identically"; \
	else \
		echo "test-wire-abi: arm64 runtime + x86_64 compile-time asserts PASS (Rosetta 2 unavailable)"; \
	fi
else
test-wire-abi:
	@echo "test-wire-abi: skipped on $(UNAME_S)"
endif

$(BIN_MACNVD): $(BUILD_DIR)/src/macnvd.o $(BUILD_DIR)/src/macnvd_server.o $(BUILD_DIR)/src/macnvd_cuda.o $(BUILD_DIR)/src/macnvd_vk.o $(BUILD_DIR)/src/macnvd_tinynv.o $(BUILD_DIR)/src/macnvd_gaming.o $(BUILD_DIR)/src/macnv_power_config.o $(BUILD_DIR)/src/macnvd_power.o $(BUILD_DIR)/src/tinygpu_select.o $(BUILD_DIR)/src/macnv_pci.o $(BUILD_DIR)/src/macnv_slab_pool.o $(BUILD_DIR)/src/macnv_firmware.o $(BUILD_DIR)/libtinynv.a $(LIBWIRE)
	@mkdir -p $(@D)
	$(CC) $(BIN_RPATH) $(filter %.o %.a,$^) -L$(BUILD_DIR) -lmacnv_wire -lpthread -o $@

$(BIN_PROBE): $(BUILD_DIR)/src/macnv_probe.o $(BUILD_DIR)/src/tinygpu_select.o $(BUILD_DIR)/src/macnv_pci.o $(BUILD_DIR)/src/macnv_slab_pool.o $(BUILD_DIR)/src/macnv_firmware.o $(BUILD_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(BIN_RPATH) $(filter %.o %.a,$^) -lpthread -o $@

$(BUILD_DIR)/test_tinynv_vk_live: tests/test_tinynv_vk_live.c $(BUILD_DIR)/src/tinygpu_select.o $(BUILD_DIR)/src/macnv_pci.o $(BUILD_DIR)/src/macnv_slab_pool.o $(BUILD_DIR)/src/macnv_firmware.o $(BUILD_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(BIN_RPATH) $(filter %.c %.o %.a,$^) -lpthread -o $@

# Live Vulkan daemon gate: a Wire v3 client of a running macnvd (see the test's header). It builds
# its pushbuffers with libtinynv's command encoders.
$(BUILD_DIR)/test_macnvd_vk_live: tests/test_macnvd_vk_live.c $(BUILD_DIR)/libtinynv.a $(LIBWIRE)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(BIN_RPATH) $< $(BUILD_DIR)/libtinynv.a -L$(BUILD_DIR) -lmacnv_wire -lpthread -o $@

$(BIN_STAT): $(BUILD_DIR)/src/macnv_stat.o $(LIBWIRE)
	@mkdir -p $(@D)
	$(CC) $(BIN_RPATH) $(BUILD_DIR)/src/macnv_stat.o -L$(BUILD_DIR) -lmacnv_wire -o $@

# The CLI links the Wire v3 client statically so `macnv doctor` still runs when a prefix's
# dylibs are missing or damaged.
$(BIN_MACNV): $(CLI_OBJS) $(CLI_C_OBJS)
	@mkdir -p $(@D)
	$(CXX) $(LDFLAGS_BIN) $^ -lpthread -o $@

$(BUILD_DIR)/test_macnv_cuda_live: tests/test_macnv_cuda_live.c $(LIBCUDA) $(LIBWIRE)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(BIN_RPATH) $< -L$(BUILD_DIR) -lcuda -lmacnv_wire -lm -o $@

$(BUILD_DIR)/test_macnv_phase2_live: tests/test_macnv_phase2_live.c $(LIBCUDART) $(LIBCUBLAS) $(LIBCUDA) $(LIBWIRE)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(BIN_RPATH) $< -L$(BUILD_DIR) -lcudart -lcublas -lcuda -lmacnv_wire -lm -o $@

ifeq ($(UNAME_S),Darwin)
$(BUILD_DIR)/test_macnv_phase3_live: tests/test_macnv_phase3_live.c $(LIBMETAL) $(LIBCUDART) $(LIBCUBLAS) $(LIBCUDA) $(LIBWIRE)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(BIN_RPATH) $< -L$(BUILD_DIR) -lmacnv_metal -lcudart -lcublas -lcuda -lmacnv_wire -lm -o $@
endif

# ---------------------------------------------------------------------------
# Offline ASan/UBSan unit tests
# ---------------------------------------------------------------------------

$(ASAN_DIR)/test_tinynv_init_pci: tests/test_tinynv_init_pci.c $(ASAN_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(ASAN_FLAGS) $< $(ASAN_DIR)/libtinynv.a -o $@

$(ASAN_DIR)/test_tinynv_vk: tests/test_tinynv_vk.c $(ASAN_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(ASAN_FLAGS) $< $(ASAN_DIR)/libtinynv.a -lpthread -o $@

$(ASAN_DIR)/test_tinygpu_select: tests/test_tinygpu_select.c $(ASAN_DIR)/src/tinygpu_select.o $(ASAN_DIR)/src/macnv_pci.o $(ASAN_DIR)/src/macnv_slab_pool.o $(ASAN_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_firmware: tests/test_macnv_firmware.c $(ASAN_DIR)/src/macnv_firmware.o $(ASAN_DIR)/src/tinynv/sha256.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -o $@

$(ASAN_DIR)/test_macnv_wire: tests/test_macnv_wire.c $(ASAN_DIR)/src/macnv_wire.o $(VERSION_STAMP)
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(VERSION_DEFS) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_discover: tests/test_macnv_discover.c include/macnv/discover.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $< -o $@

$(ASAN_DIR)/test_macnv_slab_pool: tests/test_macnv_slab_pool.c $(ASAN_DIR)/src/macnv_slab_pool.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_metal_ring: tests/test_macnv_metal_ring.c $(ASAN_DIR)/src/macnv_metal_ring.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

ifeq ($(UNAME_S),Darwin)
$(ASAN_DIR)/test_macnv_metal_offline: tests/test_macnv_metal_offline.c $(ASAN_DIR)/src/macnv_metal.o $(ASAN_DIR)/src/macnv_metal_ring.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) tests/test_macnv_metal_offline.c $(ASAN_DIR)/src/macnv_metal.o $(ASAN_DIR)/src/macnv_metal_ring.o -framework Metal -framework Foundation -lpthread $(CXX_STDLIB) -o $@

$(ASAN_DIR)/test_macnv_metal_adapters: tests/test_macnv_metal_adapters.c include/macnv/metal_cuda.h $(ASAN_DIR)/src/macnv_metal.o $(ASAN_DIR)/src/macnv_metal_ring.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o,$^) -framework Metal -framework Foundation -lpthread $(CXX_STDLIB) -o $@

$(ASAN_DIR)/test_macnv_wsi_metal: tests/test_macnv_wsi_metal.mm $(ASAN_DIR)/src/wsi_metal/macnv_wsi_metal.o $(ASAN_DIR)/src/macnv_metal.o $(ASAN_DIR)/src/macnv_metal_ring.o
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_STRICT) -fno-objc-arc $(ASAN_FLAGS) $(LDFLAGS_HEADERPAD) tests/test_macnv_wsi_metal.mm $(ASAN_DIR)/src/wsi_metal/macnv_wsi_metal.o $(ASAN_DIR)/src/macnv_metal.o $(ASAN_DIR)/src/macnv_metal_ring.o -framework Metal -framework QuartzCore -framework CoreGraphics -framework Foundation -lpthread -o $@
endif

$(ASAN_DIR)/test_macnv_power: tests/test_macnv_power.c $(ASAN_DIR)/src/macnv_power_config.o $(ASAN_DIR)/src/macnvd_power.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnvd_gaming: tests/test_macnvd_gaming.c $(ASAN_DIR)/src/macnvd_gaming.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -o $@

$(ASAN_DIR)/test_macnvd_cuda: tests/test_macnvd_cuda.c $(ASAN_DIR)/src/macnvd_cuda.o $(ASAN_DIR)/src/macnvd_power.o $(ASAN_DIR)/src/macnv_power_config.o $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnvd_vk: tests/test_macnvd_vk.c $(ASAN_DIR)/src/macnvd_vk.o $(ASAN_DIR)/src/macnvd_cuda.o $(ASAN_DIR)/src/macnvd_power.o $(ASAN_DIR)/src/macnv_power_config.o $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_libcuda: tests/test_macnv_libcuda.c $(ASAN_DIR)/src/libcuda.o $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_libcudart: tests/test_macnv_libcudart.c $(ASAN_DIR)/src/libcudart.o $(ASAN_DIR)/src/cudart_fatbin.o $(ASAN_DIR)/src/cudart_demangle.o $(ASAN_DIR)/src/libcuda.o $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) $(DEMANGLE_LIBS) -lpthread $(CXX_STDLIB) -o $@

$(ASAN_DIR)/test_macnv_libcublas: tests/test_macnv_libcublas.c $(ASAN_DIR)/src/libcublas.o $(ASAN_DIR)/src/libcuda.o $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnvd_server: tests/test_macnvd_server.c $(ASAN_DIR)/src/macnvd_server.o $(ASAN_DIR)/src/macnvd_cuda.o $(ASAN_DIR)/src/macnvd_vk.o $(ASAN_DIR)/src/macnvd_power.o $(ASAN_DIR)/src/macnv_power_config.o $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_pci_slab: tests/test_macnv_pci_slab.c $(ASAN_DIR)/src/tinygpu_select.o $(ASAN_DIR)/src/macnv_pci.o $(ASAN_DIR)/src/macnv_slab_pool.o $(ASAN_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_slabs_e2e: tests/test_macnv_slabs_e2e.c $(ASAN_DIR)/src/macnvd_server.o $(ASAN_DIR)/src/macnvd_cuda.o $(ASAN_DIR)/src/macnvd_vk.o $(ASAN_DIR)/src/macnvd_power.o $(ASAN_DIR)/src/macnv_power_config.o $(ASAN_DIR)/src/macnv_slab_pool.o $(ASAN_DIR)/src/libcudart.o $(ASAN_DIR)/src/cudart_fatbin.o $(ASAN_DIR)/src/cudart_demangle.o $(ASAN_DIR)/src/libcuda.o $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) $(DEMANGLE_LIBS) -lpthread $(CXX_STDLIB) -o $@

$(ASAN_DIR)/test_macnv_gpu_state: tests/test_macnv_gpu_state.cpp \
		$(addprefix $(ASAN_DIR)/src/cli/,json.o macnv_gpu.o macnv_gpu_state.o macnv_paths.o macnv_daemon_check.o macnv_service.o) \
		$(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CXX) $(CLI_TEST_CXXFLAGS) $(ASAN_FLAGS) $(filter %.cpp %.o,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_power_cli: tests/test_macnv_power_cli.cpp \
		$(addprefix $(ASAN_DIR)/src/cli/,json.o macnv_paths.o macnv_daemon_check.o macnv_power.o macnv_service.o) \
		$(ASAN_DIR)/src/macnvd_power.o $(ASAN_DIR)/src/macnv_power_config.o $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CXX) $(CLI_TEST_CXXFLAGS) $(ASAN_FLAGS) $(filter %.cpp %.o,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_gpu_cli: tests/test_macnv_gpu_cli.cpp \
		$(addprefix $(ASAN_DIR)/src/cli/,json.o macnv_gpu.o macnv_gpu_state.o macnv_paths.o macnv_daemon_check.o macnv_service.o) \
		$(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CXX) $(CLI_TEST_CXXFLAGS) $(ASAN_FLAGS) $(filter %.cpp %.o,$^) -lutil -lpthread -o $@

$(ASAN_DIR)/test_macnv_cli: tests/test_macnv_cli.cpp $(CLI_ASAN_LIB_OBJS) \
		$(ASAN_DIR)/src/macnv_wire.o $(ASAN_DIR)/src/macnv_firmware.o $(ASAN_DIR)/src/tinynv/sha256.o \
		$(ASAN_DIR)/src/macnvd_power.o $(ASAN_DIR)/src/macnv_power_config.o
	@mkdir -p $(@D)
	$(CXX) $(CLI_TEST_CXXFLAGS) $(ASAN_FLAGS) $(filter %.cpp %.o,$^) -lpthread -o $@

test-asan-bins: $(ASAN_TESTS)

test-asan: $(BIN_STAT) $(ASAN_TESTS) test-wire-abi
	@for t in $(ASAN_TESTS); do echo "=== $$t ==="; ./"$$t" || exit 1; done
	bash tests/test_macnv_nvcc.sh

test: test-asan

test-macnv-install:
	@bash tests/test_macnv_install.sh

# ---------------------------------------------------------------------------
# Staging, installation, and release archives
# ---------------------------------------------------------------------------

install:
	@bash scripts/install-prefix.sh --prefix "$(PREFIX)" --version "$(VERSION)"

install-prefix: all macnv
	@bash scripts/install-prefix.sh --prefix "$(PREFIX)" --version "$(VERSION)" --stage-existing --no-symlink --no-deps

dist: all macnv
	@bash scripts/install-prefix.sh --dist-dir $(BUILD_DIR)/dist --version "$(VERSION)" --stage-existing --no-deps

# ---------------------------------------------------------------------------
# Source coverage of the offline unit tests (llvm-cov)
# ---------------------------------------------------------------------------

COV_FLAGS := -fprofile-instr-generate -fcoverage-mapping
LLVM_PROFDATA ?= $(or $(shell xcrun --find llvm-profdata 2>/dev/null),$(shell command -v llvm-profdata 2>/dev/null),llvm-profdata)
LLVM_COV ?= $(or $(shell xcrun --find llvm-cov 2>/dev/null),$(shell command -v llvm-cov 2>/dev/null),llvm-cov)

coverage:
	@command -v "$(LLVM_PROFDATA)" >/dev/null 2>&1 || { echo "error: llvm-profdata not found" >&2; exit 1; }
	@command -v "$(LLVM_COV)" >/dev/null 2>&1 || { echo "error: llvm-cov not found" >&2; exit 1; }
	@rm -rf "$(COV_DIR)"
	@$(MAKE) --no-print-directory ASAN_DIR="$(COV_DIR)" ASAN_FLAGS="-O0 -g $(COV_FLAGS)" test-asan-bins
	@for bin in $(patsubst $(ASAN_DIR)/%,$(COV_DIR)/%,$(ASAN_TESTS)); do \
		echo "==> $$bin"; \
		LLVM_PROFILE_FILE="$(COV_DIR)/prof-%p-%m.profraw" ./$$bin || exit 1; \
	done
	@"$(LLVM_PROFDATA)" merge -sparse "$(COV_DIR)"/*.profraw -o "$(COV_DIR)/coverage.profdata"
	@objs=""; first=""; \
	for obj in $(patsubst $(ASAN_DIR)/%,$(COV_DIR)/%,$(ASAN_TESTS)); do \
		if [ -z "$$first" ]; then first="$$obj"; else objs="$$objs -object $$obj"; fi; \
	done; \
	"$(LLVM_COV)" report "$$first" $$objs \
		-instr-profile="$(COV_DIR)/coverage.profdata" \
		-ignore-filename-regex='(^|/)(tests|src/tinynv)/'

# ---------------------------------------------------------------------------
# Fuzzing (libFuzzer + ASan/UBSan; standalone replay when libFuzzer is unavailable)
# ---------------------------------------------------------------------------

FUZZ_SECONDS ?= 10
FUZZ_CC ?= $(or $(firstword $(wildcard /opt/homebrew/opt/llvm@22/bin/clang /opt/homebrew/opt/llvm/bin/clang /usr/local/opt/llvm@22/bin/clang /usr/local/opt/llvm/bin/clang)),clang)
FUZZ_CXX ?= $(or $(firstword $(wildcard /opt/homebrew/opt/llvm@22/bin/clang++ /opt/homebrew/opt/llvm/bin/clang++ /usr/local/opt/llvm@22/bin/clang++ /usr/local/opt/llvm/bin/clang++)),clang++)
FUZZ_OS_FLAGS := $(if $(filter Darwin,$(UNAME_S)),$(MACOS_MIN_FLAG),-D_GNU_SOURCE)
FUZZ_COMMON := $(FUZZ_OS_FLAGS) -O1 -g -fno-omit-frame-pointer $(COMMON_INC)
FUZZ_CFLAGS := -std=c11 $(STRICT_C_WARN) $(FUZZ_COMMON)
FUZZ_CXXFLAGS := -std=c++20 -Wall -Wextra -Werror -Wshadow -Wformat=2 -Wundef $(FUZZ_COMMON)
FUZZ_BINS := $(FUZZ_DIR)/fuzz_wire $(FUZZ_DIR)/fuzz_slab_pool $(FUZZ_DIR)/fuzz_power_config $(FUZZ_DIR)/fuzz_cli_json

# $(call fuzz_build,<compiler + flags>,<sources and libraries>)
# Builds a libFuzzer target, or a standalone ASan/UBSan replay binary (marked by
# <target>.standalone) when the compiler ships no libFuzzer runtime.
define fuzz_build
@mkdir -p $(@D)
@rm -f $@ $@.standalone
@if $(1) -fsanitize=fuzzer,address,undefined $(2) -o $@ 2>/dev/null; then \
	echo "built libFuzzer target $@"; \
else \
	$(1) -DMACNV_FUZZ_STANDALONE -fsanitize=address,undefined $(2) -o $@ && touch $@.standalone && \
	echo "built standalone ASan/UBSan fuzz target $@ (no libFuzzer in $(firstword $(1)))"; \
fi
endef

$(FUZZ_DIR)/fuzz_wire: tests/fuzz/fuzz_wire.c src/macnv_wire.c include/macnv/wire.h
	$(call fuzz_build,$(FUZZ_CC) $(FUZZ_CFLAGS),tests/fuzz/fuzz_wire.c src/macnv_wire.c -lpthread)

$(FUZZ_DIR)/fuzz_slab_pool: tests/fuzz/fuzz_slab_pool.c src/macnv_slab_pool.c src/macnv_slab_pool.h
	$(call fuzz_build,$(FUZZ_CC) $(FUZZ_CFLAGS),tests/fuzz/fuzz_slab_pool.c src/macnv_slab_pool.c -lpthread)

$(FUZZ_DIR)/fuzz_power_config: tests/fuzz/fuzz_power_config.c src/macnv_power_config.c src/macnv_power_config.h
	$(call fuzz_build,$(FUZZ_CC) $(FUZZ_CFLAGS),tests/fuzz/fuzz_power_config.c src/macnv_power_config.c -lpthread)

$(FUZZ_DIR)/fuzz_cli_json: tests/fuzz/fuzz_cli_json.cpp src/cli/json.cpp src/cli/json.h
	$(call fuzz_build,$(FUZZ_CXX) $(FUZZ_CXXFLAGS),tests/fuzz/fuzz_cli_json.cpp src/cli/json.cpp)

fuzz: $(FUZZ_BINS)
	@for bin in $(FUZZ_BINS); do \
		if [ -e "$$bin.standalone" ]; then \
			echo "==> $$bin (standalone replay corpus)"; \
			./$$bin || exit 1; \
		else \
			echo "==> $$bin (-max_total_time=$(FUZZ_SECONDS))"; \
			./$$bin -max_total_time=$(FUZZ_SECONDS) -artifact_prefix="$(FUZZ_DIR)/" -print_final_stats=1 || exit 1; \
		fi; \
	done

# ---------------------------------------------------------------------------
# Linting and formatting
# ---------------------------------------------------------------------------

SHELLCHECK ?= shellcheck
ACTIONLINT ?= actionlint
RUFF ?= ruff
LYCHEE ?= lychee
CLANG_FORMAT ?= $(or $(shell command -v clang-format 2>/dev/null),$(firstword $(wildcard /opt/homebrew/opt/llvm@22/bin/clang-format /opt/homebrew/opt/llvm/bin/clang-format /usr/local/opt/llvm@22/bin/clang-format /usr/local/opt/llvm/bin/clang-format)),clang-format)
GIT_CLANG_FORMAT ?= $(or $(shell command -v git-clang-format 2>/dev/null),$(firstword $(wildcard /opt/homebrew/opt/llvm@22/bin/git-clang-format /opt/homebrew/opt/llvm/bin/git-clang-format /usr/local/opt/llvm@22/bin/git-clang-format /usr/local/opt/llvm/bin/git-clang-format)),git-clang-format)
FORMAT_BASE ?=
FORMAT_ALL ?= 0

LINT_SH_FILES := install.sh $(sort $(wildcard scripts/*.sh tests/*.sh recipes/*/*.sh))
LINT_PY_FILES := share/macnv/python/macnv_discover.py $(wildcard recipes/gaming/bench*.py tests/test_gaming*.py)
# Vendored src/tinynv keeps its upstream formatting.
FORMAT_CPP_PATHSPEC := src include tests ':(exclude)src/tinynv'
FORMAT_CPP_EXTS := c,h,cpp,hpp,cc,mm,m
FORMAT_CPP_REGEX := \.(c|h|cpp|hpp|cc|mm|m)$$

# Resolve the git-clang-format base: FORMAT_BASE, else merge-base with origin/main or main.
format_base_sh = ref="$(FORMAT_BASE)"; if [ -z "$$ref" ]; then if git rev-parse --verify -q origin/main >/dev/null; then ref="origin/main"; elif git rev-parse --verify -q main >/dev/null; then ref="main"; else ref="HEAD~1"; fi; fi; base=$$(git merge-base HEAD "$$ref" 2>/dev/null || echo "$$ref")

lint-sh:
	@command -v "$(SHELLCHECK)" >/dev/null 2>&1 || { echo "error: shellcheck not found (brew install shellcheck)" >&2; exit 1; }
	@echo "==> shellcheck ($(words $(LINT_SH_FILES)) scripts)"
	@"$(SHELLCHECK)" $(LINT_SH_FILES)

lint-py:
	@command -v "$(RUFF)" >/dev/null 2>&1 || { echo "error: ruff not found (brew install ruff)" >&2; exit 1; }
	@echo "==> ruff ($(LINT_PY_FILES))"
	@"$(RUFF)" check $(LINT_PY_FILES)
	@"$(RUFF)" format --check $(LINT_PY_FILES)

lint-ci:
	@command -v "$(ACTIONLINT)" >/dev/null 2>&1 || { echo "error: actionlint not found (brew install actionlint)" >&2; exit 1; }
	@echo "==> actionlint"
	@"$(ACTIONLINT)"

lint-docs:
	@command -v "$(LYCHEE)" >/dev/null 2>&1 || { echo "error: lychee not found (brew install lychee)" >&2; exit 1; }
	@echo "==> lychee (markdown links)"
	@git ls-files -- '*.md' | xargs "$(LYCHEE)" --offline --no-progress --include-fragments

lint: lint-sh lint-py lint-ci lint-docs

format:
	@command -v "$(CLANG_FORMAT)" >/dev/null 2>&1 || { echo "error: clang-format not found (brew install llvm@22 or clang-format)" >&2; exit 1; }
	@if [ "$(FORMAT_ALL)" = "1" ]; then \
		files=$$(git ls-files -- $(FORMAT_CPP_PATHSPEC) | grep -E '$(FORMAT_CPP_REGEX)'); \
		[ -z "$$files" ] || printf '%s\n' "$$files" | xargs "$(CLANG_FORMAT)" -i; \
	else \
		command -v "$(GIT_CLANG_FORMAT)" >/dev/null 2>&1 || { echo "error: git-clang-format not found (brew install llvm@22 or clang-format)" >&2; exit 1; }; \
		$(format_base_sh); \
		if ! git rev-parse --verify -q "$$base^{commit}" >/dev/null; then \
			echo "==> git-clang-format skipped (base ref '$$base' unavailable)"; \
		else \
			rc=0; \
			"$(GIT_CLANG_FORMAT)" --binary "$(CLANG_FORMAT)" --force --extensions "$(FORMAT_CPP_EXTS)" "$$base" -- $(FORMAT_CPP_PATHSPEC) || rc=$$?; \
			[ $$rc -eq 0 ] || [ $$rc -eq 1 ] || exit $$rc; \
		fi; \
	fi
	@if command -v "$(RUFF)" >/dev/null 2>&1; then "$(RUFF)" format $(LINT_PY_FILES); fi

format-check:
	@command -v "$(CLANG_FORMAT)" >/dev/null 2>&1 || { echo "error: clang-format not found (brew install llvm@22 or clang-format)" >&2; exit 1; }
	@if [ "$(FORMAT_ALL)" = "1" ]; then \
		echo "==> clang-format --dry-run --Werror (all tracked C/C++/Objective-C++ files)"; \
		files=$$(git ls-files -- $(FORMAT_CPP_PATHSPEC) | grep -E '$(FORMAT_CPP_REGEX)'); \
		[ -z "$$files" ] || printf '%s\n' "$$files" | xargs "$(CLANG_FORMAT)" --dry-run --Werror; \
	else \
		command -v "$(GIT_CLANG_FORMAT)" >/dev/null 2>&1 || { echo "error: git-clang-format not found (brew install llvm@22 or clang-format)" >&2; exit 1; }; \
		$(format_base_sh); \
		if ! git rev-parse --verify -q "$$base^{commit}" >/dev/null; then \
			echo "==> git-clang-format skipped (base ref '$$base' unavailable)"; \
		else \
			echo "==> git-clang-format --diff $$base"; \
			out=$$("$(GIT_CLANG_FORMAT)" --binary "$(CLANG_FORMAT)" --diff --extensions "$(FORMAT_CPP_EXTS)" "$$base" -- $(FORMAT_CPP_PATHSPEC)); \
			rc=$$?; \
			if [ $$rc -ne 0 ] && [ $$rc -ne 1 ]; then printf '%s\n' "$$out"; exit $$rc; fi; \
			if printf '%s\n' "$$out" | grep -q '^diff --git '; then \
				printf '%s\n' "$$out"; \
				echo "error: C/C++ formatting mismatch; run 'make format' to fix" >&2; \
				exit 1; \
			fi; \
		fi; \
	fi
	@command -v "$(RUFF)" >/dev/null 2>&1 || { echo "error: ruff not found (brew install ruff)" >&2; exit 1; }
	@echo "==> ruff format --check ($(LINT_PY_FILES))"
	@"$(RUFF)" format --check $(LINT_PY_FILES)

clean:
	rm -rf $(BUILD_DIR)

-include $(shell find $(BUILD_DIR) -path '$(BUILD_DIR)/nvk' -prune -o -type f -name '*.d' -print 2>/dev/null)
