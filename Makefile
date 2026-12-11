CC ?= cc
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
CFLAGS_TINYNV := $(CFLAGS_BASE) -Wall -Wextra -Werror -Wno-unused-parameter $(TINYNV_INC)
ASAN_FLAGS := -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g

ifeq ($(UNAME_S),Darwin)
LDFLAGS_HEADERPAD := -Wl,-headerpad_max_install_names
DYLIB_EXT := dylib
DYLIB_FLAG = -dynamiclib -install_name @rpath/$(1) $(LDFLAGS_HEADERPAD)
BIN_RPATH := -Wl,-rpath,@executable_path/../lib -Wl,-rpath,@loader_path/../lib $(LDFLAGS_HEADERPAD)
else
LDFLAGS_HEADERPAD :=
DYLIB_EXT := so
DYLIB_FLAG = -shared -Wl,-soname,$(1)
BIN_RPATH := -Wl,-rpath,'$$ORIGIN/../lib'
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

.PHONY: all test test-asan fuzz lint format-check install-prefix clean

all: $(BUILD_DIR)/libtinynv.a

$(BUILD_DIR)/src/tinynv/build_id.o: CFLAGS_TINYNV += -DTINYNV_BUILD_ID='"$(BUILD_ID)"'
$(ASAN_DIR)/src/tinynv/build_id.o: CFLAGS_TINYNV += -DTINYNV_BUILD_ID='"$(BUILD_ID)"'

$(BUILD_DIR)/src/tinynv/%.o: src/tinynv/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_TINYNV) -c $< -o $@

$(ASAN_DIR)/src/tinynv/%.o: src/tinynv/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_TINYNV) $(ASAN_FLAGS) -c $< -o $@

$(BUILD_DIR)/libtinynv.a: $(TINYNV_OBJS)
	@mkdir -p $(@D)
	ar rcs $@ $^

$(ASAN_DIR)/libtinynv.a: $(TINYNV_ASAN_OBJS)
	@mkdir -p $(@D)
	ar rcs $@ $^

$(ASAN_DIR)/test_tinynv_init_pci: tests/test_tinynv_init_pci.c $(ASAN_DIR)/libtinynv.a
	@mkdir -p $(@D)
	$(CC) $(CFLAGS_STRICT) $(TINYNV_INC) $(ASAN_FLAGS) $< $(ASAN_DIR)/libtinynv.a -o $@

test-asan: $(ASAN_DIR)/test_tinynv_init_pci
	./$(ASAN_DIR)/test_tinynv_init_pci

test: test-asan

fuzz:
	@echo "fuzz targets wired in Task 5"

lint:
	@if command -v shellcheck >/dev/null 2>&1; then find scripts tests -name '*.sh' -exec shellcheck {} +; fi
	@if command -v ruff >/dev/null 2>&1; then find share tests -name '*.py' -exec ruff check {} +; fi

format-check:
	@if command -v clang-format >/dev/null 2>&1; then \
		files="$$(find src include tests -maxdepth 2 -name '*.[ch]' -not -path 'src/tinynv/*' 2>/dev/null)"; \
		if [ -n "$$files" ]; then clang-format --dry-run --Werror $$files; fi; \
	fi

clean:
	rm -rf $(BUILD_DIR)

-include $(shell find $(BUILD_DIR) -name '*.d' 2>/dev/null)
