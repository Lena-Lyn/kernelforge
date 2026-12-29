# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Apple Silicon Metal 3.2 / Metal 4.0 build for KernelForge harness & probes.
# Zero hardcoded machine paths; requires Xcode Command Line Tools on macOS.

BUILD_DIR ?= build
SDK       := macosx
METAL_CC  := xcrun -sdk $(SDK) metal
METALLIB  := xcrun -sdk $(SDK) metallib
CXX       := xcrun -sdk $(SDK) clang++

# Auto-detect metal4.0 support; fall back cleanly to metal3.2 (or metal3.1).
METAL_STD ?= $(shell \
	printf 'kernel void kf_std_probe(device float* a [[buffer(0)]]) { a[0] = 0.0f; }\n' \
	| $(METAL_CC) -std=metal4.0 -x metal -c - -o /dev/null 2>/dev/null \
	&& echo metal4.0 || ( \
		printf 'kernel void kf_std_probe(device float* a [[buffer(0)]]) { a[0] = 0.0f; }\n' \
		| $(METAL_CC) -std=metal3.2 -x metal -c - -o /dev/null 2>/dev/null \
		&& echo metal3.2 || echo metal3.1 \
	))

METAL_FLAGS := -std=$(METAL_STD) -O3 -fno-fast-math
# Note: probes opt in to fast math selectively inside compute kernels when appropriate.
METAL_FAST_FLAGS := -std=$(METAL_STD) -O3 -ffast-math

OBJCXX_FLAGS := -std=c++20 -fobjc-arc -O3 -Wall -Wextra -Werror \
                -Iinclude -DKF_METAL_STD=\"$(METAL_STD)\"
LDFLAGS      := -framework Metal -framework Foundation -framework CoreFoundation -framework IOKit

METALLIBS := \
	$(BUILD_DIR)/kf_metal_selftest.metallib \
	$(BUILD_DIR)/probe_metal_bw.metallib \
	$(BUILD_DIR)/probe_metal_compute.metallib \
	$(BUILD_DIR)/probe_metal_quant_matvec.metallib

BINS := \
	$(BUILD_DIR)/kf_metal_selftest \
	$(BUILD_DIR)/probe_metal_caps \
	$(BUILD_DIR)/probe_metal_bw \
	$(BUILD_DIR)/probe_metal_compute \
	$(BUILD_DIR)/probe_metal_quant_matvec

.PHONY: all clean print-config

all: $(METALLIBS) $(BINS)

print-config:
	@echo "METAL_STD=$(METAL_STD)"
	@echo "BUILD_DIR=$(BUILD_DIR)"

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# --- Metal shader libraries (.metal -> .air -> .metallib) ---

$(BUILD_DIR)/kf_metal_selftest.air: src/kf_metal_selftest.metal | $(BUILD_DIR)
	$(METAL_CC) $(METAL_FLAGS) -c $< -o $@

$(BUILD_DIR)/kf_metal_selftest.metallib: $(BUILD_DIR)/kf_metal_selftest.air
	$(METALLIB) $< -o $@

$(BUILD_DIR)/probe_metal_bw.air: probes/probe_metal_bw.metal | $(BUILD_DIR)
	$(METAL_CC) $(METAL_FLAGS) -c $< -o $@

$(BUILD_DIR)/probe_metal_bw.metallib: $(BUILD_DIR)/probe_metal_bw.air
	$(METALLIB) $< -o $@

$(BUILD_DIR)/probe_metal_compute.air: probes/probe_metal_compute.metal | $(BUILD_DIR)
	$(METAL_CC) $(METAL_FAST_FLAGS) -c $< -o $@

$(BUILD_DIR)/probe_metal_compute.metallib: $(BUILD_DIR)/probe_metal_compute.air
	$(METALLIB) $< -o $@

$(BUILD_DIR)/probe_metal_quant_matvec.air: probes/probe_metal_quant_matvec.metal | $(BUILD_DIR)
	$(METAL_CC) $(METAL_FLAGS) -c $< -o $@

$(BUILD_DIR)/probe_metal_quant_matvec.metallib: $(BUILD_DIR)/probe_metal_quant_matvec.air
	$(METALLIB) $< -o $@

# --- Objective-C++20 host runners ---

$(BUILD_DIR)/kf_metal_selftest: src/kf_metal_selftest.mm include/kf_metal_harness.hpp | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/probe_metal_caps: probes/probe_metal_caps.mm include/kf_metal_harness.hpp | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/probe_metal_bw: probes/probe_metal_bw.mm include/kf_metal_harness.hpp | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/probe_metal_compute: probes/probe_metal_compute.mm include/kf_metal_harness.hpp | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/probe_metal_quant_matvec: probes/probe_metal_quant_matvec.mm include/kf_metal_harness.hpp | $(BUILD_DIR)
	$(CXX) $(OBJCXX_FLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)
