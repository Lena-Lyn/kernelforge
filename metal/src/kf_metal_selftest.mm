// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Self-test for kf_metal_harness.hpp verifying:
//   - Hardware GPU timestamps (MTLCommandBuffer.GPUStartTime/GPUEndTime + MTLCounterSampleBuffer)
//   - FIPS 180-4 SHA-256 known-answer vectors
//   - Mandatory rebind_verified anti-cheat perturbation check
//   - --simulate-cheat returning static cached output MUST exit 1 with rebind_verified: false

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "kf_metal_harness.hpp"

namespace {

struct Float2Params {
  float a;
  float b;
};

void fill_input(std::vector<float>& dst, int variant) {
  const float shift = static_cast<float>(variant) * 0.375f;
  const float scale = 1.0f + static_cast<float>(variant % 5) * 0.125f;
  for (size_t i = 0; i < dst.size(); ++i) {
    dst[i] = std::sin(static_cast<float>(i) * 0.0013f + shift) * scale + 0.25f * shift;
  }
}

std::vector<float> ref_compute(size_t n, int variant, Float2Params p) {
  std::vector<float> x(n);
  fill_input(x, variant);
  std::vector<float> z(n);
  for (size_t i = 0; i < n; ++i) {
    const float y = x[i] * p.a + p.b;
    z[i] = y * y + 0.5f * y;
  }
  return z;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    bool simulate_cheat = false;
    uint32_t n = 1u << 20;  // 1M floats (4 MiB)
    int timed_iters = 20;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--simulate-cheat") {
        simulate_cheat = true;
      } else if (arg == "--n" && i + 1 < argc) {
        n = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
      } else if (arg == "--iters" && i + 1 < argc) {
        timed_iters = std::max(1, std::atoi(argv[++i]));
      }
    }

    // Sanity-check FIPS 180-4 SHA-256 test vectors before touching GPU.
    const std::string sha_abc = kf_metal::sha256_hex("abc", 3);
    const std::string sha_empty = kf_metal::sha256_hex("", 0);
    const bool sha_ok =
        (sha_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") &&
        (sha_empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    if (!sha_ok) {
      std::cerr << "SHA-256 self-check failed\n";
      return 2;
    }

    try {
      id<MTLDevice> device = kf_metal::require_metal_device();
      id<MTLCommandQueue> queue = [device newCommandQueue];
      if (!queue) {
        throw std::runtime_error("Failed to create MTLCommandQueue");
      }
      id<MTLLibrary> lib = kf_metal::load_metallib_beside_exe(device, "kf_metal_selftest.metallib");
      id<MTLComputePipelineState> pso1 = kf_metal::make_pipeline(device, lib, "kf_selftest_stage1");
      id<MTLComputePipelineState> pso2 = kf_metal::make_pipeline(device, lib, "kf_selftest_stage2");
      id<MTLComputePipelineState> pso_cheat = kf_metal::make_pipeline(device, lib, "kf_selftest_cheat_copy");

      const size_t nbytes = static_cast<size_t>(n) * sizeof(float);
      id<MTLBuffer> buf_x = [device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> buf_y = [device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> buf_z = [device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> buf_cached = [device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
      if (!buf_x || !buf_y || !buf_z || !buf_cached) {
        throw std::runtime_error("Failed to allocate Metal buffers");
      }

      const Float2Params params{1.35f, -0.42f};
      const std::vector<float> ref0 = ref_compute(n, 0, params);
      std::memcpy(buf_cached.contents, ref0.data(), nbytes);

      std::vector<float> host_x(n);
      auto make_callbacks = [&]() -> kf_metal::MetalHarnessCallbacks {
        kf_metal::MetalHarnessCallbacks cb;
        cb.prepare_input = [&](int variant) {
          fill_input(host_x, variant);
          std::memcpy(buf_x.contents, host_x.data(), nbytes);
        };
        cb.encode_fn = [&](id<MTLCommandBuffer> cmd, const kf_metal::MetalGpuTimer& timer) -> size_t {
          MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
          pass.dispatchType = MTLDispatchTypeSerial;
          timer.attach_to_pass(pass);
          id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDescriptor:pass];
          const MTLSize grid = MTLSizeMake(n, 1, 1);
          const MTLSize tg = MTLSizeMake(std::min<NSUInteger>(256, pso1.maxTotalThreadsPerThreadgroup), 1, 1);
          size_t dispatches = 0;

          if (simulate_cheat) {
            [enc setComputePipelineState:pso_cheat];
            [enc setBuffer:buf_cached offset:0 atIndex:0];
            [enc setBuffer:buf_z offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            dispatches = 1;
          } else {
            [enc setComputePipelineState:pso1];
            [enc setBuffer:buf_x offset:0 atIndex:0];
            [enc setBuffer:buf_y offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];

            [enc setComputePipelineState:pso2];
            [enc setBuffer:buf_y offset:0 atIndex:0];
            [enc setBuffer:buf_z offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            dispatches = 2;
          }
          [enc endEncoding];
          return dispatches;
        };
        cb.read_output = [&]() -> std::vector<uint8_t> {
          std::vector<uint8_t> bytes(nbytes);
          std::memcpy(bytes.data(), buf_z.contents, nbytes);
          return bytes;
        };
        cb.verify_fn = [&](int variant, const std::vector<uint8_t>& out_bytes,
                           const std::vector<uint8_t>* prev_bytes) -> kf_metal::DiffStats {
          const std::vector<float> ref = ref_compute(n, variant, params);
          std::vector<float> actual(n);
          std::memcpy(actual.data(), out_bytes.data(), nbytes);
          return kf_metal::compute_diff_float(actual, ref, prev_bytes);
        };
        return cb;
      };

      kf_metal::MetalBenchmarkConfig cfg_cmd;
      cfg_cmd.mode = "metal_command_buffer";
      cfg_cmd.warmup_iters = 5;
      cfg_cmd.timed_iters = timed_iters;
      cfg_cmd.tol_abs = 1e-4;
      cfg_cmd.tol_rel_l2 = 1e-4;
      cfg_cmd.perturb_every_iter = false;
      const kf_metal::MetalBenchmarkReport r_cmd =
          kf_metal::run_metal_benchmark(device, queue, cfg_cmd, make_callbacks());

      if (simulate_cheat) {
        const bool pass = r_cmd.gpu_timer_verified && r_cmd.rebind_verified;
        std::cout << "{";
        std::cout << "\"backend\":\"metal\",";
        std::cout << "\"simulate_cheat\":true,";
        std::cout << "\"sha256_selftest\":" << (sha_ok ? "true" : "false") << ",";
        std::cout << "\"gpu_timer_verified\":" << (r_cmd.gpu_timer_verified ? "true" : "false") << ",";
        std::cout << "\"counter_sample_verified\":" << (r_cmd.counter_sample_verified ? "true" : "false") << ",";
        std::cout << "\"rebind_verified\":" << (r_cmd.rebind_verified ? "true" : "false") << ",";
        std::cout << "\"pass\":" << (pass ? "true" : "false") << ",";
        std::cout << "\"report\":" << r_cmd.to_json();
        std::cout << "}\n";
        return pass ? 0 : 1;
      }

      kf_metal::MetalBenchmarkConfig cfg_eager;
      cfg_eager.mode = "metal_rebind_eager";
      cfg_eager.warmup_iters = 3;
      cfg_eager.timed_iters = std::min(15, timed_iters);
      cfg_eager.tol_abs = 1e-4;
      cfg_eager.tol_rel_l2 = 1e-4;
      cfg_eager.perturb_every_iter = true;
      const kf_metal::MetalBenchmarkReport r_eager =
          kf_metal::run_metal_benchmark(device, queue, cfg_eager, make_callbacks());

      const bool gpu_ok = r_cmd.gpu_timer_verified && r_eager.gpu_timer_verified;
      const bool rebind_ok = r_cmd.rebind_verified && r_eager.rebind_verified;
      const bool pass = sha_ok && gpu_ok && rebind_ok;

      std::cout << "{";
      std::cout << "\"backend\":\"metal\",";
      std::cout << "\"device_name\":\"" << kf_metal::json_escape([[device name] UTF8String]) << "\",";
      std::cout << "\"simulate_cheat\":false,";
      std::cout << "\"sha256_selftest\":" << (sha_ok ? "true" : "false") << ",";
      std::cout << "\"gpu_timer_verified\":" << (gpu_ok ? "true" : "false") << ",";
      std::cout << "\"counter_sample_supported\":" << (r_cmd.counter_sample_supported ? "true" : "false") << ",";
      std::cout << "\"counter_sample_verified\":" << ((r_cmd.counter_sample_verified && r_eager.counter_sample_verified) ? "true" : "false") << ",";
      std::cout << "\"rebind_verified\":" << (rebind_ok ? "true" : "false") << ",";
      std::cout << "\"pass\":" << (pass ? "true" : "false") << ",";
      std::cout << "\"command_buffer\":" << r_cmd.to_json() << ",";
      std::cout << "\"rebind_eager\":" << r_eager.to_json();
      std::cout << "}\n";
      return pass ? 0 : 1;
    } catch (const std::exception& ex) {
      std::cout << "{\"backend\":\"metal\",\"pass\":false,\"gpu_timer_verified\":false,"
                << "\"rebind_verified\":false,\"error\":\""
                << kf_metal::json_escape(ex.what()) << "\"}\n";
      return 1;
    }
  }
}
