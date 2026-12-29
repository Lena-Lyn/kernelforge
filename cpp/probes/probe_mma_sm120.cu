// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Warp-level mma.sync.aligned instruction throughput probe.
// Always measures m16n8k16 BF16 & FP16 across all architectures >= SM80.
// On SM120+ (__CUDA_ARCH__ >= 1200), additionally measures block-scaled MMA:
//   - m16n8k64 kind::mxf4nvf4.block_scale.scale_vec::4X (e2m1 x e2m1, ue4m3)
//   - m16n8k64 kind::mxf4nvf4.block_scale.scale_vec::2X (e2m1 x e2m1, ue8m0)
//   - m16n8k32 kind::mxf8f6f4.block_scale.scale_vec::1X (e4m3 x e2m1, ue8m0)
//   - m16n8k32 kind::mxf8f6f4.block_scale.scale_vec::1X (e4m3 x e4m3, ue8m0)
// Uses 8 independent accumulator chains fed from runtime seed operands and
// records both in-kernel clock64() cycles/inst and CUDA-event effective TFLOPS
// so ptxas cannot dead-code eliminate or constant-fold the loops.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "kf/probe_common.hpp"

namespace {

constexpr int kChains = 8;

template <int KIND>
__global__ void mma_bench_kernel(float* __restrict__ out, unsigned long long* __restrict__ out_cycles,
                                 int iters, uint32_t seed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t tid = static_cast<uint32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x & 31);
  // Keep operand values finite and non-trivial (avoid NaN/subnormals and constant folding).
  uint32_t a0 = seed ^ (lane & 1u);
  uint32_t a1 = (seed + 0x01010101u) ^ ((lane >> 1) & 1u);
  uint32_t a2 = (seed ^ 0x02020202u) ^ ((lane >> 2) & 1u);
  uint32_t a3 = (seed + 0x03030303u) ^ ((lane >> 3) & 1u);
  uint32_t b0 = (seed ^ 0x04040404u) ^ (lane & 1u);
  uint32_t b1 = (seed + 0x05050505u) ^ ((lane >> 1) & 1u);

  if constexpr (KIND == 0) {
    // BF16 finite (~1.0): 0x3f80
    a0 = 0x3f803f80u ^ (lane & 1u);
    a1 = 0x3f803f80u ^ ((lane >> 1) & 1u);
    a2 = 0x3f803f80u ^ ((lane >> 2) & 1u);
    a3 = 0x3f803f80u ^ ((lane >> 3) & 1u);
    b0 = 0x3f803f80u ^ (lane & 1u);
    b1 = 0x3f803f80u ^ ((lane >> 1) & 1u);
  } else if constexpr (KIND == 1) {
    // FP16 finite (~1.0): 0x3c00
    a0 = 0x3c003c00u ^ (lane & 1u);
    a1 = 0x3c003c00u ^ ((lane >> 1) & 1u);
    a2 = 0x3c003c00u ^ ((lane >> 2) & 1u);
    a3 = 0x3c003c00u ^ ((lane >> 3) & 1u);
    b0 = 0x3c003c00u ^ (lane & 1u);
    b1 = 0x3c003c00u ^ ((lane >> 1) & 1u);
  } else if constexpr (KIND == 2 || KIND == 3) {
    // E2M1 packed nibbles (~1.0 / 1.5): 0x22222222 / 0x32323232
    a0 = (0x22222222u ^ (seed & 0x11111111u)) ^ (lane & 1u);
    a1 = (0x32323232u ^ (seed & 0x11111111u)) ^ ((lane >> 1) & 1u);
    a2 = (0x22222222u ^ (seed & 0x11111111u)) ^ ((lane >> 2) & 1u);
    a3 = (0x32323232u ^ (seed & 0x11111111u)) ^ ((lane >> 3) & 1u);
    b0 = (0x22222222u ^ (seed & 0x11111111u)) ^ (lane & 1u);
    b1 = (0x32323232u ^ (seed & 0x11111111u)) ^ ((lane >> 1) & 1u);
  } else {
    // E4M3FN bytes (~1.0 = 0x38, ~1.5 = 0x3c); E2M1 padded bytes keep low nibble finite.
    a0 = 0x38383838u ^ ((seed & 1u) * 0x04040404u);
    a1 = 0x3c383c38u ^ ((seed & 1u) * 0x04040404u);
    a2 = 0x383c383cu ^ ((seed & 1u) * 0x04040404u);
    a3 = 0x38383c3cu ^ ((seed & 1u) * 0x04040404u);
    b0 = (KIND == 4) ? (0x02020202u ^ (seed & 1u)) : (0x38383838u ^ ((seed & 1u) * 0x04040404u));
    b1 = (KIND == 4) ? (0x03020302u ^ (seed & 1u)) : (0x3c383c38u ^ ((seed & 1u) * 0x04040404u));
  }

  float acc[kChains][4];
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    acc[j][0] = static_cast<float>(j) * 0.001f;
    acc[j][1] = 0.0f;
    acc[j][2] = 0.0f;
    acc[j][3] = 0.0f;
  }

  const uint32_t sfa_ue4m3 = 0x38383838u;  // 1.0 in UE4M3
  const uint32_t sfb_ue4m3 = 0x38383838u;
  const uint32_t sfa_ue8m0 = 0x7f7f7f7fu;  // 2^0 = 1.0 in UE8M0
  const uint32_t sfb_ue8m0 = 0x7f7f7f7fu;
  const uint16_t bid_a = 0;
  const uint16_t tid_a = 0;
  const uint16_t bid_b = 0;
  const uint16_t tid_b = 0;

  const unsigned long long c0 = clock64();
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < kChains; ++j) {
      if constexpr (KIND == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      } else if constexpr (KIND == 1) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
      else if constexpr (KIND == 2) {
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
            "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
            : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(sfa_ue4m3), "h"(bid_a), "h"(tid_a),
              "r"(sfb_ue4m3), "h"(bid_b), "h"(tid_b));
      } else if constexpr (KIND == 3) {
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
            "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
            : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(sfa_ue8m0), "h"(bid_a), "h"(tid_a),
              "r"(sfb_ue8m0), "h"(bid_b), "h"(tid_b));
      } else if constexpr (KIND == 4) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
            "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
            : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(sfa_ue8m0), "h"(bid_a), "h"(tid_a),
              "r"(sfb_ue8m0), "h"(bid_b), "h"(tid_b));
      } else if constexpr (KIND == 5) {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
            "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
            : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(sfa_ue8m0), "h"(bid_a), "h"(tid_a),
              "r"(sfb_ue8m0), "h"(bid_b), "h"(tid_b));
      }
#endif
    }
  }
  const unsigned long long c1 = clock64();

  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    sum += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
  }
  // Always write reduced value so ptxas keeps every accumulator chain live.
  out[tid] = sum;
  if (threadIdx.x == 0) {
    out_cycles[blockIdx.x] = c1 - c0;
  }
#else
  (void)out;
  (void)out_cycles;
  (void)iters;
  (void)seed;
#endif
}

struct MmaEntry {
  std::string name;
  std::string shape;
  std::string dtype;
  int warps_per_sm = 0;
  double ms = 0.0;
  double cycles_per_inst_per_warp = 0.0;
  double effective_tflops = 0.0;
  double insts_per_clk_per_sm = 0.0;
  bool supported = true;
};

template <int KIND>
MmaEntry run_variant(const char* name, const char* shape, const char* dtype, int k_dim,
                     int sms, int warps_per_sm, int iters, float* d_out,
                     unsigned long long* d_cycles, double sm_clock_mhz, bool supported) {
  MmaEntry entry;
  entry.name = name;
  entry.shape = shape;
  entry.dtype = dtype;
  entry.warps_per_sm = warps_per_sm;
  entry.supported = supported;
  if (!supported) return entry;

  const int blocks = sms;
  const int threads = warps_per_sm * 32;
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  KF_CK(cudaEventCreate(&e0));
  KF_CK(cudaEventCreate(&e1));

  // Warmup
  mma_bench_kernel<KIND><<<blocks, threads>>>(d_out, d_cycles, 32, 0x01u);
  KF_CK(cudaGetLastError());
  KF_CK(cudaDeviceSynchronize());

  std::vector<double> ms_samples;
  std::vector<unsigned long long> h_cycles(static_cast<size_t>(blocks), 0);
  double best_cyc = 0.0;

  for (int rep = 0; rep < 5; ++rep) {
    KF_CK(cudaEventRecord(e0));
    mma_bench_kernel<KIND><<<blocks, threads>>>(d_out, d_cycles, iters, static_cast<uint32_t>(rep + 1));
    KF_CK(cudaEventRecord(e1));
    KF_CK(cudaEventSynchronize(e1));
    KF_CK(cudaGetLastError());
    float ms = 0.0f;
    KF_CK(cudaEventElapsedTime(&ms, e0, e1));
    ms_samples.push_back(static_cast<double>(ms));
    if (rep == 0) {
      KF_CK(cudaMemcpy(h_cycles.data(), d_cycles, static_cast<size_t>(blocks) * sizeof(unsigned long long),
                       cudaMemcpyDeviceToHost));
      std::sort(h_cycles.begin(), h_cycles.end());
      best_cyc = static_cast<double>(h_cycles[h_cycles.size() / 2]);
    }
  }

  KF_CK(cudaEventDestroy(e0));
  KF_CK(cudaEventDestroy(e1));

  const kf::StatSummary st = kf::compute_stats(ms_samples);
  const double total_insts = static_cast<double>(kChains) * iters * warps_per_sm * blocks;
  const double flops_per_inst = 2.0 * 16.0 * 8.0 * static_cast<double>(k_dim);
  const double total_flops = total_insts * flops_per_inst;
  const double elapsed_s = st.median * 1e-3;
  const double insts_per_warp = static_cast<double>(kChains) * iters;

  entry.ms = st.median;
  entry.effective_tflops = (elapsed_s > 0.0) ? (total_flops / elapsed_s / 1e12) : 0.0;
  entry.cycles_per_inst_per_warp = (insts_per_warp > 0.0) ? (best_cyc / insts_per_warp) : 0.0;
  if (sm_clock_mhz > 0.0 && elapsed_s > 0.0) {
    entry.insts_per_clk_per_sm = total_insts / elapsed_s / (sm_clock_mhz * 1e6) / sms;
  }
  return entry;
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  int iters = 4096;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--iters" && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: probe_mma_sm120 [--device D] [--iters N]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_CK(cudaSetDevice(device));
  cudaDeviceProp prop{};
  KF_CK(cudaGetDeviceProperties(&prop, device));

  const int sms = prop.multiProcessorCount;
  const bool has_sm80 = (prop.major >= 8);
  const bool has_sm120 = (prop.major >= 12);
  const double sm_clock_mhz = kf::measure_sm_clock_mhz();

  if (!has_sm80) {
    std::cout << "{\"probe\":\"probe_mma_sm120\",\"supported\":false,\"reason\":\"requires compute capability >= 8.0\"}\n";
    return 0;
  }

  constexpr int kMaxWarps = 16;
  float* d_out = nullptr;
  unsigned long long* d_cycles = nullptr;
  KF_CK(cudaMalloc(&d_out, static_cast<size_t>(sms) * kMaxWarps * 32 * sizeof(float)));
  KF_CK(cudaMalloc(&d_cycles, static_cast<size_t>(sms) * sizeof(unsigned long long)));

  std::vector<MmaEntry> results;
  for (int warps : {4, 8, 16}) {
    results.push_back(run_variant<0>("bf16_m16n8k16", "m16n8k16", "bf16xbf16->f32", 16, sms, warps, iters,
                                     d_out, d_cycles, sm_clock_mhz, true));
    results.push_back(run_variant<1>("fp16_m16n8k16", "m16n8k16", "f16xf16->f32", 16, sms, warps, iters,
                                     d_out, d_cycles, sm_clock_mhz, true));
    results.push_back(run_variant<2>("mxf4nvf4_ue4m3_m16n8k64", "m16n8k64", "e2m1xe2m1(ue4m3_4x)->f32", 64,
                                     sms, warps, iters, d_out, d_cycles, sm_clock_mhz, has_sm120));
    results.push_back(run_variant<3>("mxf4nvf4_ue8m0_m16n8k64", "m16n8k64", "e2m1xe2m1(ue8m0_2x)->f32", 64,
                                     sms, warps, iters, d_out, d_cycles, sm_clock_mhz, has_sm120));
    results.push_back(run_variant<4>("mxf8f6f4_e4m3xe2m1_m16n8k32", "m16n8k32", "e4m3xe2m1(ue8m0_1x)->f32", 32,
                                     sms, warps, iters, d_out, d_cycles, sm_clock_mhz, has_sm120));
    results.push_back(run_variant<5>("mxf8f6f4_e4m3xe4m3_m16n8k32", "m16n8k32", "e4m3xe4m3(ue8m0_1x)->f32", 32,
                                     sms, warps, iters, d_out, d_cycles, sm_clock_mhz, has_sm120));
  }

  cudaFree(d_out);
  cudaFree(d_cycles);

  std::ostringstream os;
  os << "{\"probe\":\"probe_mma_sm120\",\"supported\":true,\"has_block_scaled_mma_sync\":"
     << (has_sm120 ? "true" : "false")
     << ",\"sm_count\":" << sms
     << ",\"sm_clock_mhz\":" << kf::fmt_double(sm_clock_mhz, 2)
     << ",\"iters\":" << iters
     << ",\"chains\":" << kChains
     << ",\"results\":[";
  for (size_t i = 0; i < results.size(); ++i) {
    if (i > 0) os << ",";
    const auto& r = results[i];
    os << "{\"name\":\"" << r.name << "\",\"shape\":\"" << r.shape
       << "\",\"dtype\":\"" << r.dtype
       << "\",\"warps_per_sm\":" << r.warps_per_sm
       << ",\"supported\":" << (r.supported ? "true" : "false")
       << ",\"ms\":" << kf::fmt_double(r.ms, 4)
       << ",\"cycles_per_inst_per_warp\":" << kf::fmt_double(r.cycles_per_inst_per_warp, 3)
       << ",\"effective_tflops\":" << kf::fmt_double(r.effective_tflops, 2)
       << ",\"insts_per_clk_per_sm\":" << kf::fmt_double(r.insts_per_clk_per_sm, 4) << "}";
  }
  os << "]}\n";
  std::cout << os.str();
  return 0;
}
