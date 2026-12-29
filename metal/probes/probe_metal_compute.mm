// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Measures Apple Silicon Metal 3.2/4.0 compute ceilings:
//   - simdgroup_multiply_accumulate TFLOPS (FP16->FP16, FP16->FP32, BF16->FP32, FP32->FP32)
//   - Vector FMA TFLOPS (FP32 float4, FP16 half4)
//   - 32 KB threadgroup memory read/write bandwidth
//   - threadgroup_barrier latency
//   - Command-buffer & encoder dispatch overhead

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "kf_metal_harness.hpp"

namespace {

struct ComputeParams {
  uint32_t iters;
  uint32_t stride;
  uint32_t reserved0;
  uint32_t reserved1;
};

struct MmaResult {
  std::string name;
  bool supported = false;
  uint32_t sgs_per_tg = 0;
  uint32_t num_tgs = 0;
  uint32_t iters = 0;
  double median_us = 0.0;
  double min_us = 0.0;
  double tflops = 0.0;
  double peak_tflops = 0.0;
  bool scaling_linear_ok = false;
  double scaling_ratio_2x = 0.0;
};

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    uint32_t num_tgs = 640;  // 80 cores * 8 TGs/core; overridden via --tgs if needed
    int timed_iters = 7;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--tgs" && i + 1 < argc) {
        num_tgs = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
      } else if (arg == "--iters" && i + 1 < argc) {
        timed_iters = std::max(3, std::atoi(argv[++i]));
      }
    }

    try {
      id<MTLDevice> dev = kf_metal::require_metal_device();
      id<MTLCommandQueue> queue = [dev newCommandQueue];
      if (!queue) throw std::runtime_error("Failed to create MTLCommandQueue");
      kf_metal::MetalGpuTimer timer(dev);
      id<MTLLibrary> lib = kf_metal::load_metallib_beside_exe(dev, "probe_metal_compute.metallib");

      // Input matrices (2 * 64 elements of 4 bytes max = 512 B).
      id<MTLBuffer> buf_a = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
      id<MTLBuffer> buf_b = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
      id<MTLBuffer> buf_out = [dev newBufferWithLength:(static_cast<size_t>(num_tgs) * 32ULL * 16ULL)
                                               options:MTLResourceStorageModeShared];
      if (!buf_a || !buf_b || !buf_out) {
        throw std::runtime_error("Failed to allocate compute probe buffers");
      }
      // Fill with non-trivial small finite bit patterns for FP32, FP16, and BF16.
      auto* fa = static_cast<float*>(buf_a.contents);
      auto* fb = static_cast<float*>(buf_b.contents);
      for (size_t i = 0; i < 1024; ++i) {
        fa[i] = 0.01f * static_cast<float>((i % 17) + 1);
        fb[i] = 0.01f * static_cast<float>(((i * 3) % 19) + 1);
      }

      auto run_kernel = [&](id<MTLComputePipelineState> pso, uint32_t tgs, uint32_t tg_threads,
                            uint32_t iters, bool bind_ab, bool use_flag_arg = false) -> kf_metal::StatSummary {
        ComputeParams params{iters, 0u, 0u, 0u};
        uint32_t flag = 1u;
        auto once = [&]() -> double {
          double us = 0.0;
          @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
            pass.dispatchType = MTLDispatchTypeSerial;
            timer.attach_to_pass(pass);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDescriptor:pass];
            [enc setComputePipelineState:pso];
            if (use_flag_arg) {
              [enc setBuffer:buf_out offset:0 atIndex:0];
              [enc setBytes:&flag length:sizeof(flag) atIndex:1];
            } else if (bind_ab) {
              [enc setBuffer:buf_a offset:0 atIndex:0];
              [enc setBuffer:buf_b offset:0 atIndex:1];
              [enc setBuffer:buf_out offset:0 atIndex:2];
              [enc setBytes:&params length:sizeof(params) atIndex:3];
            } else {
              [enc setBuffer:buf_out offset:0 atIndex:0];
              [enc setBytes:&params length:sizeof(params) atIndex:1];
            }
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(tgs) * tg_threads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
            [enc endEncoding];
            us = timer.commit_and_measure(cmd, timer.counter_sample_supported()).chosen_us;
          }
          return us;
        };
        for (int w = 0; w < 2; ++w) (void)once();
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(timed_iters));
        for (int k = 0; k < timed_iters; ++k) samples.push_back(once());
        return kf_metal::compute_stats(samples);
      };

      // Note: compile probe_metal_compute.metal uses -ffast-math for FMA throughput; verify 2x linear scaling!
      auto bench_mma = [&](const char* fn_name, const char* label, uint32_t sgs_per_tg, uint32_t base_iters) -> MmaResult {
        MmaResult r;
        r.name = label;
        r.sgs_per_tg = sgs_per_tg;
        r.num_tgs = num_tgs;
        r.iters = base_iters;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
        if (!fn) {
          r.supported = false;
          return r;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
          r.supported = false;
          return r;
        }
        r.supported = true;
        const uint32_t tg_threads = sgs_per_tg * 32u;
        // 8 independent 8x8x8 MMAs per loop iter => 8 * 2 * 512 = 8192 FLOPs per simdgroup per iter.
        const double flops = static_cast<double>(num_tgs) * sgs_per_tg * base_iters * 8.0 * 2.0 * 512.0;
        const auto s1 = run_kernel(pso, num_tgs, tg_threads, base_iters, true);
        const auto s2 = run_kernel(pso, num_tgs, tg_threads, base_iters * 2u, true);
        r.median_us = s1.median;
        r.min_us = s1.min_val;
        r.tflops = (s1.median > 0.0) ? (flops / (s1.median * 1.0e6)) : 0.0;
        r.peak_tflops = (s1.min_val > 0.0) ? (flops / (s1.min_val * 1.0e6)) : 0.0;
        r.scaling_ratio_2x = (s1.median > 0.0) ? (s2.median / s1.median) : 0.0;
        r.scaling_linear_ok = (r.scaling_ratio_2x >= 1.75 && r.scaling_ratio_2x <= 2.30);
        return r;
      };

      std::vector<MmaResult> mma_results;
      for (uint32_t sgs : std::vector<uint32_t>{4u, 8u, 16u}) {
        mma_results.push_back(bench_mma("sg_mma_fp16_acc16", "simdgroup_fp16_acc16", sgs, 512u));
        mma_results.push_back(bench_mma("sg_mma_fp16_acc32", "simdgroup_fp16_acc32", sgs, 512u));
        mma_results.push_back(bench_mma("sg_mma_bf16_acc32", "simdgroup_bf16_acc32", sgs, 512u));
        mma_results.push_back(bench_mma("sg_mma_fp32_acc32", "simdgroup_fp32_acc32", sgs, 256u));
      }

      // Peak vector FMA (8 chains * 4 lanes * 2 FLOPs = 64 FLOPs per thread per iter).
      auto bench_vec_fma = [&](const char* fn_name, uint32_t tg_threads, uint32_t iters) {
        id<MTLComputePipelineState> pso = kf_metal::make_pipeline(dev, lib, fn_name);
        ComputeParams params{iters, 0u, 0u, 0u};
        auto once = [&]() -> double {
          double us = 0.0;
          @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
            pass.dispatchType = MTLDispatchTypeSerial;
            timer.attach_to_pass(pass);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDescriptor:pass];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_a offset:0 atIndex:0];
            [enc setBuffer:buf_out offset:0 atIndex:1];
            [enc setBytes:&params length:sizeof(params) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(num_tgs) * tg_threads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
            [enc endEncoding];
            us = timer.commit_and_measure(cmd, timer.counter_sample_supported()).chosen_us;
          }
          return us;
        };
        for (int w = 0; w < 2; ++w) (void)once();
        std::vector<double> samples;
        for (int k = 0; k < timed_iters; ++k) samples.push_back(once());
        const auto s = kf_metal::compute_stats(samples);
        const double flops = static_cast<double>(num_tgs) * tg_threads * iters * 8.0 * 4.0 * 2.0;
        const double tflops = (s.median > 0.0) ? (flops / (s.median * 1.0e6)) : 0.0;
        return std::pair<double, double>{s.median, tflops};
      };
      const auto fma_fp32 = bench_vec_fma("vec_fma_fp32", 256u, 2048u);
      const auto fma_fp16 = bench_vec_fma("vec_fma_fp16", 256u, 2048u);

      // 32 KB threadgroup memory bandwidth (4 loads + 4 stores of uint4 = 8 * 16 = 128 B/thread/iter).
      id<MTLComputePipelineState> p_tg_bw = kf_metal::make_pipeline(dev, lib, "tg_mem_bw_u4");
      const uint32_t tg_bw_iters = 512u;
      const uint32_t tg_bw_threads = 256u;
      const auto tg_bw_stats = run_kernel(p_tg_bw, num_tgs, tg_bw_threads, tg_bw_iters, false);
      const double tg_bytes = static_cast<double>(num_tgs) * tg_bw_threads * tg_bw_iters * 8.0 * 16.0;
      const double tg_bw_gb_s = (tg_bw_stats.median > 0.0) ? (tg_bytes / (tg_bw_stats.median * 1.0e3)) : 0.0;

      // threadgroup_barrier latency (2 barriers per loop iter).
      id<MTLComputePipelineState> p_bar = kf_metal::make_pipeline(dev, lib, "tg_barrier_latency");
      const uint32_t bar_iters = 4096u;
      struct BarRow { uint32_t tg_size; double ns_per_barrier; };
      std::vector<BarRow> bar_rows;
      for (uint32_t tg : std::vector<uint32_t>{64u, 128u, 256u, 512u, 1024u}) {
        const auto s = run_kernel(p_bar, 1u, tg, bar_iters, false);
        const double ns = (s.median * 1000.0) / static_cast<double>(bar_iters * 2u);
        bar_rows.push_back(BarRow{tg, ns});
      }

      // Command-buffer & encoder dispatch overhead.
      id<MTLComputePipelineState> p_empty = kf_metal::make_pipeline(dev, lib, "empty_dispatch");
      uint32_t flag = 1u;
      const auto empty_single_gpu = run_kernel(p_empty, 1u, 32u, 1u, false, true);

      // 64 back-to-back empty dispatches inside ONE compute encoder (measures GPU dispatch cadence).
      constexpr int kBatchDispatches = 64;
      std::vector<double> encoder_batch_us;
      std::vector<double> cmdbuf_wall_us;
      for (int k = 0; k < 15; ++k) {
        @autoreleasepool {
          const NSTimeInterval w0 = [NSProcessInfo processInfo].systemUptime;
          id<MTLCommandBuffer> cmd = [queue commandBuffer];
          MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
          pass.dispatchType = MTLDispatchTypeSerial;
          timer.attach_to_pass(pass);
          id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDescriptor:pass];
          [enc setComputePipelineState:p_empty];
          [enc setBuffer:buf_out offset:0 atIndex:0];
          [enc setBytes:&flag length:sizeof(flag) atIndex:1];
          for (int d = 0; d < kBatchDispatches; ++d) {
            [enc dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
          [enc endEncoding];
          const auto gs = timer.commit_and_measure(cmd, timer.counter_sample_supported());
          const NSTimeInterval w1 = [NSProcessInfo processInfo].systemUptime;
          if (k >= 3) {
            encoder_batch_us.push_back(gs.chosen_us / static_cast<double>(kBatchDispatches));
            cmdbuf_wall_us.push_back((w1 - w0) * 1.0e6);
          }
        }
      }
      // Single command buffer commit->wait wall latency (for reference alongside GPU timer).
      std::vector<double> single_wall_us;
      for (int k = 0; k < 25; ++k) {
        @autoreleasepool {
          const NSTimeInterval w0 = [NSProcessInfo processInfo].systemUptime;
          id<MTLCommandBuffer> cmd = [queue commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
          [enc setComputePipelineState:p_empty];
          [enc setBuffer:buf_out offset:0 atIndex:0];
          [enc setBytes:&flag length:sizeof(flag) atIndex:1];
          [enc dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          [enc endEncoding];
          [cmd commit];
          [cmd waitUntilCompleted];
          const NSTimeInterval w1 = [NSProcessInfo processInfo].systemUptime;
          if (k >= 5) single_wall_us.push_back((w1 - w0) * 1.0e6);
        }
      }

      const auto enc_batch_st = kf_metal::compute_stats(encoder_batch_us);
      const auto single_wall_st = kf_metal::compute_stats(single_wall_us);

      // Compute peak TFLOPS per precision family.
      auto peak_for = [&](const std::string& name) -> double {
        double best = 0.0;
        for (const auto& m : mma_results) {
          if (m.supported && m.name == name) best = std::max(best, m.tflops);
        }
        return best;
      };

      std::cout << "{";
      std::cout << "\"probe\":\"probe_metal_compute\",";
      std::cout << "\"backend\":\"metal\",";
      std::cout << "\"device_name\":\"" << kf_metal::json_escape([[dev name] UTF8String]) << "\",";
      std::cout << "\"num_threadgroups\":" << num_tgs << ",";
      std::cout << "\"peak_simdgroup_fp16_acc16_tflops\":" << kf_metal::fmt_double(peak_for("simdgroup_fp16_acc16"), 2) << ",";
      std::cout << "\"peak_simdgroup_fp16_acc32_tflops\":" << kf_metal::fmt_double(peak_for("simdgroup_fp16_acc32"), 2) << ",";
      std::cout << "\"peak_simdgroup_bf16_acc32_tflops\":" << kf_metal::fmt_double(peak_for("simdgroup_bf16_acc32"), 2) << ",";
      std::cout << "\"peak_simdgroup_fp32_acc32_tflops\":" << kf_metal::fmt_double(peak_for("simdgroup_fp32_acc32"), 2) << ",";
      std::cout << "\"vec_fma_fp32_tflops\":" << kf_metal::fmt_double(fma_fp32.second, 2) << ",";
      std::cout << "\"vec_fma_fp16_tflops\":" << kf_metal::fmt_double(fma_fp16.second, 2) << ",";
      std::cout << "\"threadgroup_mem_bw_gb_s\":" << kf_metal::fmt_double(tg_bw_gb_s, 2) << ",";
      std::cout << "\"threadgroup_mem_bw_us\":" << kf_metal::fmt_double(tg_bw_stats.median, 3) << ",";
      std::cout << "\"dispatch_overhead\":{";
      std::cout << "\"single_empty_gpu_us\":" << kf_metal::fmt_double(empty_single_gpu.median, 3) << ",";
      std::cout << "\"single_empty_roundtrip_us\":" << kf_metal::fmt_double(single_wall_st.median, 3) << ",";
      std::cout << "\"in_encoder_per_dispatch_gpu_us\":" << kf_metal::fmt_double(enc_batch_st.median, 3);
      std::cout << "},";
      std::cout << "\"barrier_latency\":[";
      for (size_t i = 0; i < bar_rows.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << "{\"tg_size\":" << bar_rows[i].tg_size
                  << ",\"ns_per_barrier\":" << kf_metal::fmt_double(bar_rows[i].ns_per_barrier, 2) << "}";
      }
      std::cout << "],";
      std::cout << "\"simdgroup_mma\":[";
      for (size_t i = 0; i < mma_results.size(); ++i) {
        const auto& m = mma_results[i];
        if (i > 0) std::cout << ",";
        std::cout << "{";
        std::cout << "\"name\":\"" << m.name << "\",";
        std::cout << "\"supported\":" << (m.supported ? "true" : "false") << ",";
        std::cout << "\"sgs_per_tg\":" << m.sgs_per_tg << ",";
        std::cout << "\"num_tgs\":" << m.num_tgs << ",";
        std::cout << "\"iters\":" << m.iters << ",";
        std::cout << "\"median_us\":" << kf_metal::fmt_double(m.median_us, 3) << ",";
        std::cout << "\"min_us\":" << kf_metal::fmt_double(m.min_us, 3) << ",";
        std::cout << "\"tflops\":" << kf_metal::fmt_double(m.tflops, 2) << ",";
        std::cout << "\"peak_tflops\":" << kf_metal::fmt_double(m.peak_tflops, 2) << ",";
        std::cout << "\"scaling_ratio_2x\":" << kf_metal::fmt_double(m.scaling_ratio_2x, 3) << ",";
        std::cout << "\"scaling_linear_ok\":" << (m.scaling_linear_ok ? "true" : "false");
        std::cout << "}";
      }
      std::cout << "]}\n";
      return 0;
    } catch (const std::exception& ex) {
      std::cout << "{\"probe\":\"probe_metal_compute\",\"error\":\"" << kf_metal::json_escape(ex.what()) << "\"}\n";
      return 1;
    }
  }
}
