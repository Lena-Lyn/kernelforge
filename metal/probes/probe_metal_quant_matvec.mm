// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Standalone quantized Q4_0-style grouped matvec benchmark wrapped in kf_metal_harness.hpp:
//   - Shapes: (M=1, K=8192, N=8192) and (M=1, K=4096, N=14336)
//   - Variants: baseline_scalar vs coalesced_simd (AoS 18B) vs coalesced_simd_soa (16B-aligned uint4)
//   - Measures both warm-SLC (single slab) and cold-DRAM (rotating slabs > 512 MiB)
//   - Full anti-cheat rebind_verified + hardware GPU timestamps + exact FP64 reference verification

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

struct Q4Params {
  uint32_t K;
  uint32_t N;
  uint32_t groups_per_row;
  uint32_t reserved;
};

struct Q4Shape {
  const char* name;
  uint32_t K;
  uint32_t N;
};

void fill_q4_weights(std::vector<uint8_t>& aos,
                     std::vector<uint8_t>& soa_qs,
                     std::vector<uint16_t>& soa_scales,
                     uint32_t K,
                     uint32_t N,
                     uint32_t seed) {
  const uint32_t groups = K / 32u;
  const size_t total_groups = static_cast<size_t>(N) * groups;
  aos.resize(total_groups * 18ULL);
  soa_qs.resize(total_groups * 16ULL);
  soa_scales.resize(total_groups);

  uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(seed) * 0xbf58476d1ce4e5b9ULL);
  auto next_u32 = [&]() -> uint32_t {
    rng += 0x9e3779b97f4a7c15ULL;
    uint64_t z = rng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<uint32_t>(z ^ (z >> 31));
  };

  for (size_t g = 0; g < total_groups; ++g) {
    const float sc_f = 0.002f + static_cast<float>(next_u32() & 0xFFu) * 0.0001f;
    const _Float16 sc_h = static_cast<_Float16>(sc_f);
    uint16_t sc_bits = 0;
    std::memcpy(&sc_bits, &sc_h, sizeof(sc_bits));
    std::memcpy(&aos[g * 18ULL], &sc_bits, sizeof(sc_bits));
    soa_scales[g] = sc_bits;

    uint32_t r0 = next_u32(), r1 = next_u32(), r2 = next_u32(), r3 = next_u32();
    std::memcpy(&aos[g * 18ULL + 2ULL], &r0, 4);
    std::memcpy(&aos[g * 18ULL + 6ULL], &r1, 4);
    std::memcpy(&aos[g * 18ULL + 10ULL], &r2, 4);
    std::memcpy(&aos[g * 18ULL + 14ULL], &r3, 4);

    std::memcpy(&soa_qs[g * 16ULL], &r0, 4);
    std::memcpy(&soa_qs[g * 16ULL + 4ULL], &r1, 4);
    std::memcpy(&soa_qs[g * 16ULL + 8ULL], &r2, 4);
    std::memcpy(&soa_qs[g * 16ULL + 12ULL], &r3, 4);
  }
}

void fill_activation(std::vector<float>& x, int variant) {
  const float phase = static_cast<float>(variant) * 0.41f;
  const float amp = 0.7f + 0.13f * static_cast<float>(variant % 7);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = amp * std::sin(static_cast<float>(i) * 0.0173f + phase);
  }
}

std::vector<float> ref_q4_matvec(const std::vector<uint8_t>& aos,
                                 const std::vector<float>& x,
                                 uint32_t K,
                                 uint32_t N) {
  const uint32_t groups = K / 32u;
  std::vector<float> y(N, 0.0f);
  for (uint32_t row = 0; row < N; ++row) {
    double acc = 0.0;
    const size_t row_off = static_cast<size_t>(row) * groups * 18ULL;
    for (uint32_t g = 0; g < groups; ++g) {
      const size_t boff = row_off + static_cast<size_t>(g) * 18ULL;
      uint16_t sc_bits = 0;
      std::memcpy(&sc_bits, &aos[boff], 2);
      _Float16 sc_h = 0;
      std::memcpy(&sc_h, &sc_bits, 2);
      const double scale = static_cast<double>(sc_h);
      const uint32_t x_off = g * 32u;
      double local = 0.0;
      for (uint32_t j = 0; j < 16u; ++j) {
        const uint8_t b = aos[boff + 2ULL + j];
        const double q_lo = static_cast<double>(b & 0x0Fu) - 8.0;
        const double q_hi = static_cast<double>(b >> 4) - 8.0;
        local += q_lo * static_cast<double>(x[x_off + j]) +
                 q_hi * static_cast<double>(x[x_off + j + 16u]);
      }
      acc += local * scale;
    }
    y[row] = static_cast<float>(acc);
  }
  return y;
}

struct VariantResult {
  std::string shape;
  std::string kernel;
  std::string cache_mode;
  uint32_t K = 0;
  uint32_t N = 0;
  uint32_t tg_size = 0;
  size_t total_bytes = 0;
  double effective_gb_s = 0.0;
  double peak_effective_gb_s = 0.0;
  double pct_of_peak_bw = 0.0;
  kf_metal::MetalBenchmarkReport report;
};

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    double peak_bw_gb_s = 0.0;
    int timed_iters = 20;
    int warmup_iters = 5;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--peak-bw-gb-s" && i + 1 < argc) {
        peak_bw_gb_s = std::atof(argv[++i]);
      } else if (arg == "--iters" && i + 1 < argc) {
        timed_iters = std::max(5, std::atoi(argv[++i]));
      } else if (arg == "--warmup" && i + 1 < argc) {
        warmup_iters = std::max(1, std::atoi(argv[++i]));
      }
    }

    try {
      id<MTLDevice> dev = kf_metal::require_metal_device();
      id<MTLCommandQueue> queue = [dev newCommandQueue];
      if (!queue) throw std::runtime_error("Failed to create MTLCommandQueue");
      id<MTLLibrary> lib = kf_metal::load_metallib_beside_exe(dev, "probe_metal_quant_matvec.metallib");

      id<MTLComputePipelineState> p_base = kf_metal::make_pipeline(dev, lib, "q4_matvec_baseline_scalar");
      id<MTLComputePipelineState> p_r4 = kf_metal::make_pipeline(dev, lib, "q4_matvec_coalesced_simd_r4");
      id<MTLComputePipelineState> p_soa = kf_metal::make_pipeline(dev, lib, "q4_matvec_coalesced_simd_soa");

      const std::vector<Q4Shape> shapes = {
          {"M1_K8192_N8192", 8192u, 8192u},
          {"M1_K4096_N14336", 4096u, 14336u},
      };

      const uint64_t rec_ws = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
      std::vector<VariantResult> all_results;

      for (const auto& sh : shapes) {
        const uint32_t groups = sh.K / 32u;
        const size_t total_groups = static_cast<size_t>(sh.N) * groups;
        const size_t aos_bytes = total_groups * 18ULL;
        const size_t soa_qs_bytes = total_groups * 16ULL;
        const size_t soa_sc_bytes = total_groups * sizeof(uint16_t);
        const size_t x_bytes = static_cast<size_t>(sh.K) * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(sh.N) * sizeof(float);
        const size_t logical_bytes = aos_bytes + x_bytes + y_bytes;

        std::vector<uint8_t> h_aos, h_soa_qs;
        std::vector<uint16_t> h_soa_sc;
        fill_q4_weights(h_aos, h_soa_qs, h_soa_sc, sh.K, sh.N, sh.K + sh.N);

        // Allocate slab count for cold-DRAM sweep (> 768 MiB total so SLC is flushed).
        const size_t target_cold_bytes = 768ULL * 1024ULL * 1024ULL;
        size_t n_cold_slabs = std::max<size_t>(1, (target_cold_bytes + aos_bytes - 1) / aos_bytes);
        if (static_cast<uint64_t>(n_cold_slabs) * aos_bytes * 2ULL > rec_ws / 4ULL) {
          n_cold_slabs = 1;
        }
        std::vector<id<MTLBuffer>> cold_aos_bufs;
        std::vector<id<MTLBuffer>> cold_qs_bufs;
        std::vector<id<MTLBuffer>> cold_sc_bufs;
        cold_aos_bufs.reserve(n_cold_slabs);
        cold_qs_bufs.reserve(n_cold_slabs);
        cold_sc_bufs.reserve(n_cold_slabs);
        for (size_t s = 0; s < n_cold_slabs; ++s) {
          id<MTLBuffer> ba = [dev newBufferWithLength:aos_bytes options:MTLResourceStorageModeShared];
          id<MTLBuffer> bq = [dev newBufferWithLength:soa_qs_bytes options:MTLResourceStorageModeShared];
          id<MTLBuffer> bs = [dev newBufferWithLength:soa_sc_bytes options:MTLResourceStorageModeShared];
          if (!ba || !bq || !bs) throw std::runtime_error("Failed to allocate Q4 weight slab");
          std::memcpy(ba.contents, h_aos.data(), aos_bytes);
          std::memcpy(bq.contents, h_soa_qs.data(), soa_qs_bytes);
          std::memcpy(bs.contents, h_soa_sc.data(), soa_sc_bytes);
          cold_aos_bufs.push_back(ba);
          cold_qs_bufs.push_back(bq);
          cold_sc_bufs.push_back(bs);
        }

        id<MTLBuffer> buf_x = [dev newBufferWithLength:x_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];
        if (!buf_x || !buf_y) throw std::runtime_error("Failed to allocate Q4 activation/output buffers");

        // Precompute references for variant 0 and variant 1 for fast verification.
        std::vector<float> hx0(sh.K), hx1(sh.K);
        fill_activation(hx0, 0);
        fill_activation(hx1, 1);
        const std::vector<float> ref0 = ref_q4_matvec(h_aos, hx0, sh.K, sh.N);
        const std::vector<float> ref1 = ref_q4_matvec(h_aos, hx1, sh.K, sh.N);
        std::vector<float> h_tmp_x(sh.K);

        Q4Params params{sh.K, sh.N, groups, 0u};

        auto run_variant = [&](const std::string& kernel_name,
                               const std::string& cache_mode,
                               id<MTLComputePipelineState> pso,
                               bool is_soa,
                               uint32_t tg_size,
                               uint32_t rows_per_sg,
                               bool rotate_slabs) {
          size_t slab_idx = 0;
          kf_metal::MetalHarnessCallbacks cb;
          cb.prepare_input = [&](int variant) {
            fill_activation(h_tmp_x, variant);
            std::memcpy(buf_x.contents, h_tmp_x.data(), x_bytes);
          };
          cb.encode_fn = [&](id<MTLCommandBuffer> cmd, const kf_metal::MetalGpuTimer& timer) -> size_t {
            const size_t idx = rotate_slabs ? (slab_idx++ % n_cold_slabs) : 0ULL;
            MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
            pass.dispatchType = MTLDispatchTypeSerial;
            timer.attach_to_pass(pass);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDescriptor:pass];
            [enc setComputePipelineState:pso];
            const uint32_t eff_tg = std::min<uint32_t>(tg_size, static_cast<uint32_t>(pso.maxTotalThreadsPerThreadgroup));
            if (is_soa) {
              [enc setBuffer:cold_qs_bufs[idx] offset:0 atIndex:0];
              [enc setBuffer:cold_sc_bufs[idx] offset:0 atIndex:1];
              [enc setBuffer:buf_x offset:0 atIndex:2];
              [enc setBuffer:buf_y offset:0 atIndex:3];
              [enc setBytes:&params length:sizeof(params) atIndex:4];
            } else {
              [enc setBuffer:cold_aos_bufs[idx] offset:0 atIndex:0];
              [enc setBuffer:buf_x offset:0 atIndex:1];
              [enc setBuffer:buf_y offset:0 atIndex:2];
              [enc setBytes:&params length:sizeof(params) atIndex:3];
            }

            if (rows_per_sg == 0u) {
              // Scalar: 1 thread per output row.
              const uint32_t tgs = (sh.N + eff_tg - 1u) / eff_tg;
              [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(tgs) * eff_tg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(eff_tg, 1, 1)];
            } else {
              const uint32_t sgs_per_tg = eff_tg / 32u;
              const uint32_t rows_per_tg = sgs_per_tg * rows_per_sg;
              const uint32_t tgs = (sh.N + rows_per_tg - 1u) / rows_per_tg;
              [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(tgs) * eff_tg, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(eff_tg, 1, 1)];
            }
            [enc endEncoding];
            return 1u;
          };
          cb.read_output = [&]() -> std::vector<uint8_t> {
            std::vector<uint8_t> bytes(y_bytes);
            std::memcpy(bytes.data(), buf_y.contents, y_bytes);
            return bytes;
          };
          cb.verify_fn = [&](int variant, const std::vector<uint8_t>& out_bytes,
                             const std::vector<uint8_t>* prev_bytes) -> kf_metal::DiffStats {
            std::vector<float> actual(sh.N);
            std::memcpy(actual.data(), out_bytes.data(), y_bytes);
            const std::vector<float>& ref = (variant == 0) ? ref0 : ((variant == 1) ? ref1 : ref_q4_matvec(h_aos, h_tmp_x, sh.K, sh.N));
            return kf_metal::compute_diff_float(actual, ref, prev_bytes);
          };

          kf_metal::MetalBenchmarkConfig cfg;
          cfg.mode = "metal_command_buffer";
          cfg.warmup_iters = warmup_iters;
          cfg.timed_iters = timed_iters;
          cfg.tol_abs = 2e-3;
          cfg.tol_rel_l2 = 1e-4;
          cfg.perturb_every_iter = false;

          VariantResult vr;
          vr.shape = sh.name;
          vr.kernel = kernel_name;
          vr.cache_mode = cache_mode;
          vr.K = sh.K;
          vr.N = sh.N;
          vr.tg_size = tg_size;
          vr.total_bytes = logical_bytes;
          vr.report = kf_metal::run_metal_benchmark(dev, queue, cfg, cb);
          vr.effective_gb_s = (vr.report.median_us > 0.0)
                                  ? (static_cast<double>(logical_bytes) / (vr.report.median_us * 1.0e3))
                                  : 0.0;
          vr.peak_effective_gb_s = (vr.report.min_us > 0.0)
                                       ? (static_cast<double>(logical_bytes) / (vr.report.min_us * 1.0e3))
                                       : 0.0;
          vr.pct_of_peak_bw = (peak_bw_gb_s > 0.0) ? (vr.effective_gb_s / peak_bw_gb_s * 100.0) : 0.0;
          all_results.push_back(vr);
        };

        // Warm-SLC (single slab) measurements
        run_variant("baseline_scalar", "warm_slc", p_base, false, 128u, 0u, false);
        run_variant("coalesced_simd", "warm_slc", p_r4, false, 128u, 4u, false);
        run_variant("coalesced_simd", "warm_slc", p_r4, false, 256u, 4u, false);
        run_variant("coalesced_simd_soa", "warm_slc", p_soa, true, 128u, 4u, false);
        run_variant("coalesced_simd_soa", "warm_slc", p_soa, true, 256u, 4u, false);

        // Cold-DRAM (rotating weight slabs > 768 MiB) measurements
        if (n_cold_slabs > 1) {
          run_variant("baseline_scalar", "cold_dram", p_base, false, 128u, 0u, true);
          run_variant("coalesced_simd", "cold_dram", p_r4, false, 128u, 4u, true);
          run_variant("coalesced_simd", "cold_dram", p_r4, false, 256u, 4u, true);
          run_variant("coalesced_simd_soa", "cold_dram", p_soa, true, 128u, 4u, true);
          run_variant("coalesced_simd_soa", "cold_dram", p_soa, true, 256u, 4u, true);
        }
      }

      bool all_pass = true;
      for (const auto& r : all_results) {
        if (!r.report.rebind_verified || !r.report.gpu_timer_verified) {
          all_pass = false;
        }
      }

      std::cout << "{";
      std::cout << "\"probe\":\"probe_metal_quant_matvec\",";
      std::cout << "\"backend\":\"metal\",";
      std::cout << "\"device_name\":\"" << kf_metal::json_escape([[dev name] UTF8String]) << "\",";
      std::cout << "\"reference_peak_bw_gb_s\":" << kf_metal::fmt_double(peak_bw_gb_s, 2) << ",";
      std::cout << "\"all_verified\":" << (all_pass ? "true" : "false") << ",";
      std::cout << "\"results\":[";
      for (size_t i = 0; i < all_results.size(); ++i) {
        const auto& r = all_results[i];
        if (i > 0) std::cout << ",";
        std::cout << "{";
        std::cout << "\"shape\":\"" << r.shape << "\",";
        std::cout << "\"kernel\":\"" << r.kernel << "\",";
        std::cout << "\"cache_mode\":\"" << r.cache_mode << "\",";
        std::cout << "\"K\":" << r.K << ",";
        std::cout << "\"N\":" << r.N << ",";
        std::cout << "\"tg_size\":" << r.tg_size << ",";
        std::cout << "\"total_bytes\":" << r.total_bytes << ",";
        std::cout << "\"median_us\":" << kf_metal::fmt_double(r.report.median_us, 3) << ",";
        std::cout << "\"min_us\":" << kf_metal::fmt_double(r.report.min_us, 3) << ",";
        std::cout << "\"effective_gb_s\":" << kf_metal::fmt_double(r.effective_gb_s, 2) << ",";
        std::cout << "\"peak_effective_gb_s\":" << kf_metal::fmt_double(r.peak_effective_gb_s, 2) << ",";
        std::cout << "\"pct_of_peak_bw\":" << kf_metal::fmt_double(r.pct_of_peak_bw, 2) << ",";
        std::cout << "\"rebind_verified\":" << (r.report.rebind_verified ? "true" : "false") << ",";
        std::cout << "\"gpu_timer_verified\":" << (r.report.gpu_timer_verified ? "true" : "false") << ",";
        std::cout << "\"counter_sample_verified\":" << (r.report.counter_sample_verified ? "true" : "false") << ",";
        std::cout << "\"timer_source\":\"" << kf_metal::json_escape(r.report.timer_source) << "\",";
        std::cout << "\"max_abs_err\":" << kf_metal::fmt_double(r.report.max_abs_err, 8) << ",";
        std::cout << "\"rel_l2\":" << kf_metal::fmt_double(r.report.rel_l2, 8) << ",";
        std::cout << "\"bytes_changed\":" << r.report.bytes_changed << ",";
        std::cout << "\"output_sha256\":\"" << r.report.output_sha256 << "\"";
        if (!r.report.error_message.empty()) {
          std::cout << ",\"error_message\":\"" << kf_metal::json_escape(r.report.error_message) << "\"";
        }
        std::cout << "}";
      }
      std::cout << "]}\n";
      return all_pass ? 0 : 1;
    } catch (const std::exception& ex) {
      std::cout << "{\"probe\":\"probe_metal_quant_matvec\",\"all_verified\":false,\"error\":\""
                << kf_metal::json_escape(ex.what()) << "\"}\n";
      return 1;
    }
  }
}
