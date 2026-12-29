// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Sweeps Apple Silicon Unified Memory read / copy / triad bandwidth across
// sizes (1..512 MiB exposing the SLC cliff vs LPDDR5X main memory),
// vector widths (float, float2, float4, uint4_unroll4, uint4_unroll8),
// threadgroup sizes (128, 256, 512, 1024), and access layouts.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "kf_metal_harness.hpp"

namespace {

struct BwParams {
  uint32_t n_elem;
  uint32_t repeats;
  uint32_t stride;
  uint32_t reserved;
};

struct SweepRow {
  std::string op;
  uint32_t buffer_mib = 0;
  uint32_t footprint_mib = 0;
  std::string vector;
  uint32_t tg_size = 0;
  std::string layout;
  uint32_t repeats = 1;
  double median_us = 0.0;
  double min_us = 0.0;
  double gb_s = 0.0;
  double peak_gb_s = 0.0;
};

struct BestSummary {
  double gb_s = 0.0;
  uint32_t buffer_mib = 0;
  uint32_t tg_size = 0;
  std::string vector;
};

double bytes_moved(const std::string& op, size_t buf_bytes, uint32_t repeats) {
  const double mult = (op == "read") ? 1.0 : ((op == "copy") ? 2.0 : 3.0);
  return mult * static_cast<double>(buf_bytes) * static_cast<double>(repeats);
}

uint32_t choose_repeats(size_t buf_bytes, const std::string& op) {
  const size_t mb = buf_bytes / (1024ULL * 1024ULL);
  const uint32_t factor = (op == "read") ? 1u : 1u;
  if (mb <= 1) return 64u * factor;
  if (mb <= 4) return 32u * factor;
  if (mb <= 16) return 12u * factor;
  if (mb <= 32) return 8u * factor;
  if (mb <= 64) return 4u * factor;
  if (mb <= 128) return 2u * factor;
  return 1u;
}

std::string row_to_json(const SweepRow& r) {
  std::ostringstream os;
  os << "{";
  os << "\"op\":\"" << r.op << "\",";
  os << "\"buffer_mib\":" << r.buffer_mib << ",";
  os << "\"footprint_mib\":" << r.footprint_mib << ",";
  os << "\"vector\":\"" << r.vector << "\",";
  os << "\"tg_size\":" << r.tg_size << ",";
  os << "\"layout\":\"" << r.layout << "\",";
  os << "\"repeats\":" << r.repeats << ",";
  os << "\"median_us\":" << kf_metal::fmt_double(r.median_us, 3) << ",";
  os << "\"min_us\":" << kf_metal::fmt_double(r.min_us, 3) << ",";
  os << "\"gb_s\":" << kf_metal::fmt_double(r.gb_s, 2) << ",";
  os << "\"peak_gb_s\":" << kf_metal::fmt_double(r.peak_gb_s, 2);
  os << "}";
  return os.str();
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    int timed_iters = 5;
    int warmup_iters = 2;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--iters" && i + 1 < argc) {
        timed_iters = std::max(3, std::atoi(argv[++i]));
      } else if (arg == "--warmup" && i + 1 < argc) {
        warmup_iters = std::max(1, std::atoi(argv[++i]));
      } else if (arg == "--quick") {
        quick = true;
      }
    }

    try {
      id<MTLDevice> dev = kf_metal::require_metal_device();
      id<MTLCommandQueue> queue = [dev newCommandQueue];
      if (!queue) throw std::runtime_error("Failed to create MTLCommandQueue");
      kf_metal::MetalGpuTimer timer(dev);
      id<MTLLibrary> lib = kf_metal::load_metallib_beside_exe(dev, "probe_metal_bw.metallib");

      struct VecSpec {
        const char* name;
        size_t elem_bytes;
        uint32_t unroll;
        id<MTLComputePipelineState> p_read;
        id<MTLComputePipelineState> p_copy;
        id<MTLComputePipelineState> p_triad;
      };

      std::vector<VecSpec> vecs = {
          {"float", 4, 1, kf_metal::make_pipeline(dev, lib, "bw_read_f1"),
           kf_metal::make_pipeline(dev, lib, "bw_copy_f1"),
           kf_metal::make_pipeline(dev, lib, "bw_triad_f1")},
          {"float2", 8, 1, kf_metal::make_pipeline(dev, lib, "bw_read_f2"),
           kf_metal::make_pipeline(dev, lib, "bw_copy_f2"),
           kf_metal::make_pipeline(dev, lib, "bw_triad_f2")},
          {"float4", 16, 1, kf_metal::make_pipeline(dev, lib, "bw_read_f4"),
           kf_metal::make_pipeline(dev, lib, "bw_copy_f4"),
           kf_metal::make_pipeline(dev, lib, "bw_triad_f4")},
          {"uint4_unroll4", 16, 4, kf_metal::make_pipeline(dev, lib, "bw_read_u4_u4"),
           kf_metal::make_pipeline(dev, lib, "bw_copy_u4_u4"),
           kf_metal::make_pipeline(dev, lib, "bw_triad_u4_u4")},
          {"uint4_unroll8", 16, 8, kf_metal::make_pipeline(dev, lib, "bw_read_u4_u8"),
           kf_metal::make_pipeline(dev, lib, "bw_copy_u4_u8"),
           kf_metal::make_pipeline(dev, lib, "bw_triad_u4_u8")},
      };

      id<MTLComputePipelineState> p_read_single = kf_metal::make_pipeline(dev, lib, "bw_read_f4_single");
      id<MTLComputePipelineState> p_read_strided = kf_metal::make_pipeline(dev, lib, "bw_read_f4_strided");
      id<MTLComputePipelineState> p_copy_single = kf_metal::make_pipeline(dev, lib, "bw_copy_f4_single");
      id<MTLComputePipelineState> p_copy_strided = kf_metal::make_pipeline(dev, lib, "bw_copy_f4_strided");

      const std::vector<uint32_t> all_sizes_mib =
          quick ? std::vector<uint32_t>{4, 32, 128, 256}
                : std::vector<uint32_t>{1, 4, 16, 32, 64, 128, 256, 512};
      const std::vector<uint32_t> tg_sizes =
          quick ? std::vector<uint32_t>{128, 256}
                : std::vector<uint32_t>{128, 256, 512, 1024};

      const uint64_t rec_ws = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
      const uint64_t max_buf = static_cast<uint64_t>(dev.maxBufferLength);
      uint32_t max_mib = all_sizes_mib.back();
      while (max_mib > 16 && (static_cast<uint64_t>(max_mib) * 1024ULL * 1024ULL * 3ULL > rec_ws / 2ULL ||
                              static_cast<uint64_t>(max_mib) * 1024ULL * 1024ULL > max_buf)) {
        max_mib /= 2;
      }
      std::vector<uint32_t> sizes_mib;
      for (uint32_t m : all_sizes_mib) {
        if (m <= max_mib) sizes_mib.push_back(m);
      }

      const size_t max_bytes = static_cast<size_t>(sizes_mib.back()) * 1024ULL * 1024ULL;
      id<MTLBuffer> buf_a = [dev newBufferWithLength:max_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> buf_b = [dev newBufferWithLength:max_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> buf_c = [dev newBufferWithLength:max_bytes options:MTLResourceStorageModeShared];
      constexpr size_t kMaxGridThreads = 65536ULL * 1024ULL;
      constexpr size_t kSinkBytes = 65536ULL * sizeof(uint32_t);
      id<MTLBuffer> buf_sink = [dev newBufferWithLength:kSinkBytes options:MTLResourceStorageModeShared];
      if (!buf_a || !buf_b || !buf_c || !buf_sink) {
        throw std::runtime_error("Failed to allocate bandwidth sweep buffers");
      }

      // Initialize buffers with deterministic non-zero data so pages are physically faulted in.
      auto* pa = static_cast<uint32_t*>(buf_a.contents);
      auto* pb = static_cast<uint32_t*>(buf_b.contents);
      auto* pc = static_cast<uint32_t*>(buf_c.contents);
      const size_t n_u32 = max_bytes / sizeof(uint32_t);
      for (size_t i = 0; i < n_u32; ++i) {
        const uint32_t v = static_cast<uint32_t>((i * 2654435761ULL) >> 8);
        pa[i] = v | 1u;
        pb[i] = (v ^ 0x5a5a5a5au) | 1u;
        pc[i] = 0u;
      }

      // Cap persistent grid threads so threadgroup count saturates even 80+ core chips cleanly
      // without overflowing the sink buffer.
      auto launch_bench = [&](id<MTLComputePipelineState> pso,
                              const std::string& op,
                              size_t buf_bytes,
                              uint32_t elem_bytes,
                              uint32_t tg_size,
                              uint32_t repeats,
                              uint32_t stride,
                              bool single_pass,
                              const std::string& vec_name,
                              const std::string& layout) -> SweepRow {
        const uint32_t n_elem = static_cast<uint32_t>(buf_bytes / elem_bytes);
        const uint32_t eff_tg = std::min<uint32_t>(tg_size, static_cast<uint32_t>(pso.maxTotalThreadsPerThreadgroup));
        uint32_t num_tgs = 0;
        if (single_pass) {
          num_tgs = (n_elem + eff_tg - 1u) / eff_tg;
          // Limit single-pass sink indexing via clamp on sink size if huge.
        } else {
          // Grid-stride persistent wave sizing: target 2048..16384 TGs capped to element count.
          const uint32_t max_useful_tgs = std::max<uint32_t>(1u, (n_elem + eff_tg - 1u) / eff_tg);
          const uint32_t target_threads = std::min<uint32_t>(static_cast<uint32_t>(kMaxGridThreads), 1048576u);
          num_tgs = std::min<uint32_t>(max_useful_tgs, std::max<uint32_t>(1u, target_threads / eff_tg));
          num_tgs = std::min<uint32_t>(num_tgs, 32768u);
        }
        // Keep sink writes strictly within buf_sink (65536 elements).
        const uint32_t sink_cap = static_cast<uint32_t>(kSinkBytes / sizeof(uint32_t));
        if (op == "read" && num_tgs > sink_cap) {
          num_tgs = sink_cap;
        }
        const uint32_t total_threads = num_tgs * eff_tg;
        BwParams params{n_elem, repeats, stride, 0u};

        auto run_once = [&]() -> double {
          double us = 0.0;
          @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
            pass.dispatchType = MTLDispatchTypeSerial;
            timer.attach_to_pass(pass);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDescriptor:pass];
            [enc setComputePipelineState:pso];
            if (op == "read") {
              [enc setBuffer:buf_a offset:0 atIndex:0];
              [enc setBuffer:buf_sink offset:0 atIndex:1];
              [enc setBytes:&params length:sizeof(params) atIndex:2];
            } else if (op == "copy") {
              [enc setBuffer:buf_a offset:0 atIndex:0];
              [enc setBuffer:buf_b offset:0 atIndex:1];
              [enc setBytes:&params length:sizeof(params) atIndex:2];
            } else {
              [enc setBuffer:buf_a offset:0 atIndex:0];
              [enc setBuffer:buf_b offset:0 atIndex:1];
              [enc setBuffer:buf_c offset:0 atIndex:2];
              [enc setBytes:&params length:sizeof(params) atIndex:3];
            }
            [enc dispatchThreads:MTLSizeMake(total_threads, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(eff_tg, 1, 1)];
            [enc endEncoding];
            const kf_metal::MetalGpuSample s = timer.commit_and_measure(cmd, timer.counter_sample_supported());
            us = s.chosen_us;
          }
          return us;
        };

        for (int w = 0; w < warmup_iters; ++w) (void)run_once();
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(timed_iters));
        for (int it = 0; it < timed_iters; ++it) samples.push_back(run_once());

        const kf_metal::StatSummary st = kf_metal::compute_stats(samples);
        const double total_b = bytes_moved(op, buf_bytes, repeats);
        const uint32_t mib = static_cast<uint32_t>(buf_bytes / (1024ULL * 1024ULL));
        const uint32_t mult = (op == "read") ? 1u : ((op == "copy") ? 2u : 3u);
        SweepRow row;
        row.op = op;
        row.buffer_mib = mib;
        row.footprint_mib = mib * mult;
        row.vector = vec_name;
        row.tg_size = eff_tg;
        row.layout = layout;
        row.repeats = repeats;
        row.median_us = st.median;
        row.min_us = st.min_val;
        row.gb_s = (st.median > 0.0) ? (total_b / (st.median * 1.0e3)) : 0.0;
        row.peak_gb_s = (st.min_val > 0.0) ? (total_b / (st.min_val * 1.0e3)) : 0.0;
        return row;
      };

      std::vector<SweepRow> rows;
      std::vector<SweepRow> layout_rows;
      BestSummary best_read_any, best_copy_any, best_triad_any;
      BestSummary best_read_dram, best_copy_dram, best_triad_dram;

      auto update_best = [](BestSummary& b, const SweepRow& r) {
        if (r.gb_s > b.gb_s) {
          b.gb_s = r.gb_s;
          b.buffer_mib = r.buffer_mib;
          b.tg_size = r.tg_size;
          b.vector = r.vector;
        }
      };

      // Note: full 3D sweep across size × vector × tg_size for read, copy, triad.
      // For small sizes (1..4 MiB), keep timed iterations compact; for large sizes (256..512 MiB), 1 repeat suffices.
      for (uint32_t mib : sizes_mib) {
        const size_t buf_bytes = static_cast<size_t>(mib) * 1024ULL * 1024ULL;
        const bool is_dram = (mib >= 256);
        for (const auto& vs : vecs) {
          for (uint32_t tg : tg_sizes) {
            const uint32_t rep_r = choose_repeats(buf_bytes, "read");
            SweepRow rr = launch_bench(vs.p_read, "read", buf_bytes, static_cast<uint32_t>(vs.elem_bytes),
                                       tg, rep_r, 1u, false, vs.name, "coalesced");
            rows.push_back(rr);
            update_best(best_read_any, rr);
            if (is_dram) update_best(best_read_dram, rr);

            const uint32_t rep_c = choose_repeats(buf_bytes, "copy");
            SweepRow rc = launch_bench(vs.p_copy, "copy", buf_bytes, static_cast<uint32_t>(vs.elem_bytes),
                                       tg, rep_c, 1u, false, vs.name, "coalesced");
            rows.push_back(rc);
            update_best(best_copy_any, rc);
            if (is_dram) update_best(best_copy_dram, rc);

            const uint32_t rep_t = choose_repeats(buf_bytes, "triad");
            SweepRow rt = launch_bench(vs.p_triad, "triad", buf_bytes, static_cast<uint32_t>(vs.elem_bytes),
                                       tg, rep_t, 1u, false, vs.name, "coalesced");
            rows.push_back(rt);
            update_best(best_triad_any, rt);
            if (is_dram) update_best(best_triad_dram, rt);
          }
        }
      }

      // Layout comparison at SLC-resident, mid, and DRAM-resident sizes (float4, tg=256).
      const auto& f4 = vecs[2];
      for (uint32_t mib : std::vector<uint32_t>{4u, 64u, 256u}) {
        if (mib > max_mib) continue;
        const size_t buf_bytes = static_cast<size_t>(mib) * 1024ULL * 1024ULL;
        const uint32_t rep = choose_repeats(buf_bytes, "read");
        // Single-pass has repeats=1 (or cap buffer size <= sink_cap * 256) — repeat via multiple iters.
        layout_rows.push_back(launch_bench(f4.p_read, "read", buf_bytes, 16u, 256u, rep, 1u, false, "float4", "coalesced_grid_stride"));
        if (mib <= 64u) {
          layout_rows.push_back(launch_bench(p_read_single, "read", buf_bytes, 16u, 256u, 1u, 1u, true, "float4", "naive_single_pass"));
        }
        layout_rows.push_back(launch_bench(p_read_strided, "read", buf_bytes, 16u, 256u, rep, 16u, false, "float4", "strided_256b"));

        layout_rows.push_back(launch_bench(f4.p_copy, "copy", buf_bytes, 16u, 256u, rep, 1u, false, "float4", "coalesced_grid_stride"));
        layout_rows.push_back(launch_bench(p_copy_single, "copy", buf_bytes, 16u, 256u, 1u, 1u, true, "float4", "naive_single_pass"));
        layout_rows.push_back(launch_bench(p_copy_strided, "copy", buf_bytes, 16u, 256u, rep, 16u, false, "float4", "strided_256b"));
      }

      // Compute best read/copy/triad curve by buffer size & detect SLC cliff (>10% drop from small-buffer peak).
      std::vector<std::pair<uint32_t, double>> read_curve;
      std::vector<std::pair<uint32_t, double>> copy_curve;
      std::vector<std::pair<uint32_t, double>> triad_curve;
      for (uint32_t mib : sizes_mib) {
        double br = 0.0, bc = 0.0, bt = 0.0;
        for (const auto& r : rows) {
          if (r.buffer_mib != mib) continue;
          if (r.op == "read") br = std::max(br, r.gb_s);
          else if (r.op == "copy") bc = std::max(bc, r.gb_s);
          else if (r.op == "triad") bt = std::max(bt, r.gb_s);
        }
        read_curve.emplace_back(mib, br);
        copy_curve.emplace_back(mib, bc);
        triad_curve.emplace_back(mib, bt);
      }

      size_t peak_idx = 0;
      double small_peak_read = 0.0;
      for (size_t i = 0; i < read_curve.size(); ++i) {
        if (read_curve[i].second > small_peak_read) {
          small_peak_read = read_curve[i].second;
          peak_idx = i;
        }
      }
      uint32_t cliff_from_mib = 0, cliff_to_mib = 0;
      double cliff_drop_pct = 0.0;
      for (size_t i = peak_idx + 1; i < read_curve.size(); ++i) {
        if (small_peak_read > 0.0 && read_curve[i].second < small_peak_read * 0.90) {
          cliff_from_mib = read_curve[i - 1].first;
          cliff_to_mib = read_curve[i].first;
          cliff_drop_pct = (1.0 - read_curve[i].second / small_peak_read) * 100.0;
          break;
        }
      }

      auto emit_best = [](const BestSummary& b) {
        std::ostringstream os;
        os << "{\"gb_s\":" << kf_metal::fmt_double(b.gb_s, 2)
           << ",\"buffer_mib\":" << b.buffer_mib
           << ",\"tg_size\":" << b.tg_size
           << ",\"vector\":\"" << b.vector << "\"}";
        return os.str();
      };

      auto emit_curve = [](const std::vector<std::pair<uint32_t, double>>& c) {
        std::ostringstream os;
        os << "[";
        for (size_t i = 0; i < c.size(); ++i) {
          if (i > 0) os << ",";
          os << "{\"buffer_mib\":" << c[i].first << ",\"gb_s\":" << kf_metal::fmt_double(c[i].second, 2) << "}";
        }
        os << "]";
        return os.str();
      };

      std::cout << "{";
      std::cout << "\"probe\":\"probe_metal_bw\",";
      std::cout << "\"backend\":\"metal\",";
      std::cout << "\"device_name\":\"" << kf_metal::json_escape([[dev name] UTF8String]) << "\",";
      std::cout << "\"counter_sample_supported\":" << (timer.counter_sample_supported() ? "true" : "false") << ",";
      std::cout << "\"peak_read_gb_s\":" << kf_metal::fmt_double(best_read_any.gb_s, 2) << ",";
      std::cout << "\"peak_copy_gb_s\":" << kf_metal::fmt_double(best_copy_any.gb_s, 2) << ",";
      std::cout << "\"peak_triad_gb_s\":" << kf_metal::fmt_double(best_triad_any.gb_s, 2) << ",";
      std::cout << "\"peak_dram_read_gb_s\":" << kf_metal::fmt_double(best_read_dram.gb_s, 2) << ",";
      std::cout << "\"peak_dram_copy_gb_s\":" << kf_metal::fmt_double(best_copy_dram.gb_s, 2) << ",";
      std::cout << "\"peak_dram_triad_gb_s\":" << kf_metal::fmt_double(best_triad_dram.gb_s, 2) << ",";
      std::cout << "\"best_configs\":{";
      std::cout << "\"read_any\":" << emit_best(best_read_any) << ",";
      std::cout << "\"copy_any\":" << emit_best(best_copy_any) << ",";
      std::cout << "\"triad_any\":" << emit_best(best_triad_any) << ",";
      std::cout << "\"read_dram\":" << emit_best(best_read_dram) << ",";
      std::cout << "\"copy_dram\":" << emit_best(best_copy_dram) << ",";
      std::cout << "\"triad_dram\":" << emit_best(best_triad_dram);
      std::cout << "},";
      std::cout << "\"slc_cliff\":{";
      std::cout << "\"detected\":" << (cliff_to_mib > 0 ? "true" : "false") << ",";
      std::cout << "\"last_high_bw_mib\":" << cliff_from_mib << ",";
      std::cout << "\"first_drop_mib\":" << cliff_to_mib << ",";
      std::cout << "\"drop_pct_from_small_peak\":" << kf_metal::fmt_double(cliff_drop_pct, 2);
      std::cout << "},";
      std::cout << "\"curves\":{";
      std::cout << "\"read\":" << emit_curve(read_curve) << ",";
      std::cout << "\"copy\":" << emit_curve(copy_curve) << ",";
      std::cout << "\"triad\":" << emit_curve(triad_curve);
      std::cout << "},";
      std::cout << "\"layout_comparison\":[";
      for (size_t i = 0; i < layout_rows.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << row_to_json(layout_rows[i]);
      }
      std::cout << "],";
      std::cout << "\"results\":[";
      for (size_t i = 0; i < rows.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << row_to_json(rows[i]);
      }
      std::cout << "]}\n";
      return 0;
    } catch (const std::exception& ex) {
      std::cout << "{\"probe\":\"probe_metal_bw\",\"error\":\"" << kf_metal::json_escape(ex.what()) << "\"}\n";
      return 1;
    }
  }
}
