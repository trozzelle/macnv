CC ?= cc
CXX ?= c++
UNAME_S := $(shell uname -s)
PREFIX ?= $(HOME)/.local/macnv
VERSION ?= 0.1.0-dev
BUILD_DIR := build
ASAN_DIR := $(BUILD_DIR)/asan
FUZZ_DIR := $(BUILD_DIR)/fuzz

COMMON_INC := -Iinclude -Isrc
TINYNV_INC := -Isrc/tinynv/include -Isrc/tinynv
DEPFLAGS := -MMD -MP

CFLAGS_BASE := -std=c11 -O2 -g -fPIC $(DEPFLAGS)
CFLAGS_STRICT := $(CFLAGS_BASE) -Wall -Wextra -Werror -Wshadow -Wformat=2 -Wundef -Wstrict-prototypes $(COMMON_INC)
CXXFLAGS_STRICT := -std=c++17 -O2 -g -fPIC $(DEPFLAGS) -Wall -Wextra -Werror $(COMMON_INC)
CFLAGS_TINYNV := $(CFLAGS_BASE) -Wall -Wextra -Werror -Wno-unused-parameter $(TINYNV_INC)
ASAN_FLAGS := -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g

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

ifeq ($(UNAME_S),Darwin)
LDFLAGS_HEADERPAD := -Wl,-headerpad_max_install_names
DYLIB_EXT := dylib
DYLIB_FLAG = -dynamiclib -install_name @rpath/$(1) $(LDFLAGS_HEADERPAD)
BIN_RPATH := -Wl,-rpath,@executable_path/../lib -Wl,-rpath,@executable_path/../../lib -Wl,-rpath,@loader_path/../lib -Wl,-rpath,@loader_path $(LDFLAGS_HEADERPAD)
CXX_STDLIB := -lc++
else
LDFLAGS_HEADERPAD :=
DYLIB_EXT := so
DYLIB_FLAG = -shared -Wl,-soname,$(1)
BIN_RPATH := -Wl,-rpath,'$$ORIGIN/../lib' -Wl,-rpath,'$$ORIGIN/../../lib' -Wl,-rpath,'$$ORIGIN'
CXX_STDLIB := -lstdc++
endif
BUILD_ID := $(shell git rev-parse --short HEAD 2>/dev/null || echo nogit)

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
	src/tinynv/tinynv.c \
	src/tinynv/pci_replay.c \
	src/tinynv/pci_tinygpu.c
ifeq ($(UNAME_S),Linux)
TINYNV_SRCS += src/tinynv/pci_sysfs.c
endif

TINYNV_OBJS := $(TINYNV_SRCS:%.c=$(BUILD_DIR)/%.o)
TINYNV_ASAN_OBJS := $(TINYNV_SRCS:%.c=$(ASAN_DIR)/%.o)

LIBWIRE := $(BUILD_DIR)/libmacnv_wire.$(DYLIB_EXT)
LIBCUDA := $(BUILD_DIR)/libcuda.$(DYLIB_EXT)
LIBCUDART := $(BUILD_DIR)/libcudart.$(DYLIB_EXT)
LIBCUBLAS := $(BUILD_DIR)/libcublas.$(DYLIB_EXT)
ifeq ($(UNAME_S),Darwin)
LIBMETAL := $(BUILD_DIR)/libmacnv_metal.$(DYLIB_EXT)
else
LIBMETAL :=
endif
BIN_MACNVD := $(BUILD_DIR)/macnvd
BIN_PROBE := $(BUILD_DIR)/macnv-probe
BIN_STAT := $(BUILD_DIR)/macnv-stat

ASAN_TESTS := \
	$(ASAN_DIR)/test_tinynv_init_pci \
	$(ASAN_DIR)/test_tinygpu_select \
	$(ASAN_DIR)/test_macnv_firmware \
	$(ASAN_DIR)/test_macnv_wire \
	$(ASAN_DIR)/test_macnv_discover \
	$(ASAN_DIR)/test_macnv_slab_pool \
	$(ASAN_DIR)/test_macnv_metal_ring \
	$(ASAN_DIR)/test_macnv_power \
	$(ASAN_DIR)/test_macnvd_cuda \
	$(ASAN_DIR)/test_macnv_libcuda \
	$(ASAN_DIR)/test_macnv_libcudart \
	$(ASAN_DIR)/test_macnv_libcublas \
	$(ASAN_DIR)/test_macnv_pci_slab \
	$(ASAN_DIR)/test_macnv_slabs_e2e \
	$(ASAN_DIR)/test_macnvd_server
ifeq ($(UNAME_S),Darwin)
ASAN_TESTS += $(ASAN_DIR)/test_macnv_metal_offline
endif

.PHONY: all test test-asan fuzz lint format-check install-prefix clean

all: $(BUILD_DIR)/libtinynv.a $(LIBWIRE) $(LIBCUDA) $(LIBCUDART) $(LIBCUBLAS) $(LIBMETAL) $(BIN_MACNVD) $(BIN_PROBE) $(BIN_STAT)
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
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) -DMACNV_VERSION='"$(VERSION)"' -c $< -o $@

$(ASAN_DIR)/src/%.o: src/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) -DMACNV_VERSION='"$(VERSION)"' $(ASAN_FLAGS) -c $< -o $@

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
	$(CC) $(call DYLIB_FLAG,libcuda.$(DYLIB_EXT)) $(BIN_RPATH) $(BUILD_DIR)/src/libcuda.o -L$(BUILD_DIR) -lmacnv_wire -lpthread -o $@

$(LIBCUDART): $(BUILD_DIR)/src/libcudart.o $(BUILD_DIR)/src/cudart_fatbin.o $(BUILD_DIR)/src/cudart_demangle.o $(LIBCUDA)
	@mkdir -p $(@D)
	$(CC) $(call DYLIB_FLAG,libcudart.$(DYLIB_EXT)) $(BIN_RPATH) $(BUILD_DIR)/src/libcudart.o $(BUILD_DIR)/src/cudart_fatbin.o $(BUILD_DIR)/src/cudart_demangle.o $(DEMANGLE_LIBS) -L$(BUILD_DIR) -lcuda -lpthread $(CXX_STDLIB) -o $@

$(LIBCUBLAS): $(BUILD_DIR)/src/libcublas.o $(LIBCUDA)
	@mkdir -p $(@D)
	$(CC) $(call DYLIB_FLAG,libcublas.$(DYLIB_EXT)) $(BIN_RPATH) $(BUILD_DIR)/src/libcublas.o -L$(BUILD_DIR) -lcuda -lpthread -o $@

ifeq ($(UNAME_S),Darwin)
$(LIBMETAL): $(BUILD_DIR)/src/macnv_metal.o $(BUILD_DIR)/src/macnv_metal_ring.o
	@mkdir -p $(@D)
	$(CXX) $(call DYLIB_FLAG,libmacnv_metal.$(DYLIB_EXT)) $(BIN_RPATH) $^ -framework Metal -framework Foundation -lpthread -o $@
endif

$(BIN_MACNVD): $(BUILD_DIR)/src/macnvd.o $(BUILD_DIR)/src/macnvd_server.o $(BUILD_DIR)/src/macnvd_cuda.o $(BUILD_DIR)/src/macnvd_tinynv.o $(BUILD_DIR)/src/macnv_power_config.o $(BUILD_DIR)/src/macnvd_power.o $(BUILD_DIR)/src/tinygpu_select.o $(BUILD_DIR)/src/macnv_pci.o $(BUILD_DIR)/src/macnv_slab_pool.o $(BUILD_DIR)/src/macnv_firmware.o $(BUILD_DIR)/libtinynv.a $(LIBWIRE)
	@mkdir -p $(@D)
	$(CC) $(BIN_RPATH) $(filter %.o %.a,$^) -L$(BUILD_DIR) -lmacnv_wire -lpthread -o $@

$(BIN_PROBE): $(BUILD_DIR)/src/macnv_probe.o $(BUILD_DIR)/src/tinygpu_select.o $(BUILD_DIR)/src/macnv_pci.o $(BUILD_DIR)/src/macnv_slab_pool.o $(BUILD_DIR)/src/macnv_firmware.o $(BUILD_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(BIN_RPATH) $(filter %.o %.a,$^) -lpthread -o $@

$(BIN_STAT): $(BUILD_DIR)/src/macnv_stat.o $(LIBWIRE)
	@mkdir -p $(@D)
	$(CC) $(BIN_RPATH) $(BUILD_DIR)/src/macnv_stat.o -L$(BUILD_DIR) -lmacnv_wire -o $@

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

$(ASAN_DIR)/test_tinynv_init_pci: tests/test_tinynv_init_pci.c $(ASAN_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(ASAN_FLAGS) $< $(ASAN_DIR)/libtinynv.a -o $@

$(ASAN_DIR)/test_tinygpu_select: tests/test_tinygpu_select.c $(ASAN_DIR)/src/tinygpu_select.o $(ASAN_DIR)/src/macnv_pci.o $(ASAN_DIR)/src/macnv_slab_pool.o $(ASAN_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_firmware: tests/test_macnv_firmware.c $(ASAN_DIR)/src/macnv_firmware.o $(ASAN_DIR)/src/tinynv/sha256.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -o $@

$(ASAN_DIR)/test_macnv_wire: tests/test_macnv_wire.c $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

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
endif

$(ASAN_DIR)/test_macnv_power: tests/test_macnv_power.c $(ASAN_DIR)/src/macnv_power_config.o $(ASAN_DIR)/src/macnvd_power.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnvd_cuda: tests/test_macnvd_cuda.c $(ASAN_DIR)/src/macnvd_cuda.o $(ASAN_DIR)/src/macnvd_power.o $(ASAN_DIR)/src/macnv_power_config.o $(ASAN_DIR)/src/macnv_wire.o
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

$(ASAN_DIR)/test_macnvd_server: tests/test_macnvd_server.c $(ASAN_DIR)/src/macnvd_server.o $(ASAN_DIR)/src/macnvd_cuda.o $(ASAN_DIR)/src/macnvd_power.o $(ASAN_DIR)/src/macnv_power_config.o $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_pci_slab: tests/test_macnv_pci_slab.c $(ASAN_DIR)/src/tinygpu_select.o $(ASAN_DIR)/src/macnv_pci.o $(ASAN_DIR)/src/macnv_slab_pool.o $(ASAN_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) -lpthread -o $@

$(ASAN_DIR)/test_macnv_slabs_e2e: tests/test_macnv_slabs_e2e.c $(ASAN_DIR)/src/macnvd_server.o $(ASAN_DIR)/src/macnvd_cuda.o $(ASAN_DIR)/src/macnvd_power.o $(ASAN_DIR)/src/macnv_power_config.o $(ASAN_DIR)/src/macnv_slab_pool.o $(ASAN_DIR)/src/libcudart.o $(ASAN_DIR)/src/cudart_fatbin.o $(ASAN_DIR)/src/cudart_demangle.o $(ASAN_DIR)/src/libcuda.o $(ASAN_DIR)/src/macnv_wire.o
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(ASAN_FLAGS) $(filter %.c %.o %.a,$^) $(DEMANGLE_LIBS) -lpthread $(CXX_STDLIB) -o $@

$(FUZZ_DIR)/fuzz_wire: tests/fuzz/fuzz_wire.c src/macnv_wire.c
	@mkdir -p $(@D)
	@if $(CC) $(CFLAGS_STRICT) -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -O1 -g $(filter %.c,$^) -o $@ 2>/dev/null; then \
		echo "built libFuzzer target $@"; \
	else \
		$(CC) $(CFLAGS_STRICT) -DMACNV_FUZZ_STANDALONE $(ASAN_FLAGS) $(filter %.c,$^) -o $@; \
		echo "built standalone ASan fuzz target $@"; \
	fi

$(FUZZ_DIR)/fuzz_slab_pool: tests/fuzz/fuzz_slab_pool.c src/macnv_slab_pool.c
	@mkdir -p $(@D)
	@if $(CC) $(CFLAGS_STRICT) -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -O1 -g $(filter %.c,$^) -lpthread -o $@ 2>/dev/null; then \
		echo "built libFuzzer target $@"; \
	else \
		$(CC) $(CFLAGS_STRICT) -DMACNV_FUZZ_STANDALONE $(ASAN_FLAGS) $(filter %.c,$^) -lpthread -o $@; \
		echo "built standalone ASan fuzz target $@"; \
	fi

$(FUZZ_DIR)/fuzz_power_config: tests/fuzz/fuzz_power_config.c src/macnv_power_config.c
	@mkdir -p $(@D)
	@if $(CC) $(CFLAGS_STRICT) -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -O1 -g $(filter %.c,$^) -o $@ 2>/dev/null; then \
		echo "built libFuzzer target $@"; \
	else \
		$(CC) $(CFLAGS_STRICT) -DMACNV_FUZZ_STANDALONE $(ASAN_FLAGS) $(filter %.c,$^) -o $@; \
		echo "built standalone ASan fuzz target $@"; \
	fi

fuzz: $(FUZZ_DIR)/fuzz_wire $(FUZZ_DIR)/fuzz_slab_pool $(FUZZ_DIR)/fuzz_power_config
test-asan: $(BIN_STAT) $(ASAN_TESTS)
	@for t in $(ASAN_TESTS); do echo "=== $$t ==="; ./"$$t" || exit 1; done
	bash tests/test_macnv_nvcc.sh

lint:
	@if command -v shellcheck >/dev/null 2>&1; then find scripts tests -name '*.sh' -exec shellcheck {} +; fi
	@if command -v ruff >/dev/null 2>&1; then find share tests -name '*.py' -exec ruff check {} +; fi

format-check:
	@if command -v clang-format >/dev/null 2>&1; then \
		files="$$(find src include tests -maxdepth 2 \( -name '*.[ch]' -o -name '*.cpp' \) -not -path 'src/tinynv/*' 2>/dev/null)"; \
		if [ -n "$$files" ]; then clang-format --dry-run --Werror $$files; fi; \
	fi

install-prefix: all
	VERSION="$(VERSION)" BUILD_DIR="$(BUILD_DIR)" bash scripts/install-prefix.sh "$(PREFIX)"

clean:
	rm -rf $(BUILD_DIR)

-include $(shell find $(BUILD_DIR) -name '*.d' 2>/dev/null)
