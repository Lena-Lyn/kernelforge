// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Standalone warp/CTA primitive dependent-chain latency probe (clock64).
// Adapted from NVlabs/kda skills/sm100-hardware/scripts/op_latency.{cu,py}
// (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0).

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

constexpr int kRep = 64;

__global__ void k_lat(unsigned long long* out, int* gbuf, int seed) {
  __shared__ int sm[1024];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  for (int i = tid; i < 1024; i += blockDim.x) sm[i] = (i * 7 + seed) & 1023;
  __syncthreads();

  unsigned long long t[13];
  int x = lane + seed;
  float f = static_cast<float>(x);
  unsigned long long u = static_cast<unsigned long long>(x);

  // 0: shfl chain
  t[0] = clock64();
#pragma unroll 1
  for (int i = 0; i < kRep; ++i) x = __shfl_sync(0xffffffffu, x, (x + 1) & 31);
  t[1] = clock64();

  // 1: redux max chain (SM80+)
#pragma unroll 1
  for (int i = 0; i < kRep; ++i) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    x = static_cast<int>(__reduce_max_sync(0xffffffffu, static_cast<unsigned>(x + lane))) & 1023;
#else
    x = __shfl_xor_sync(0xffffffffu, x, 16) & 1023;
#endif
  }
  t[2] = clock64();

  // 2: smem load chain
#pragma unroll 1
  for (int i = 0; i < kRep; ++i) x = sm[x & 1023];
  t[3] = clock64();

  // 3: syncthreads + smem load
#pragma unroll 1
  for (int i = 0; i < kRep; ++i) {
    __syncthreads();
    x += sm[(x + i) & 1023];
  }
  t[4] = clock64();

  // 4: ballot + popc chain
#pragma unroll 1
  for (int i = 0; i < kRep; ++i) {
    x = __popc(__ballot_sync(0xffffffffu, ((x >> (lane & 7)) & 1) != 0)) + x;
  }
  t[5] = clock64();

  // 5: smem atomic (lane 0) + shfl
#pragma unroll 1
  for (int i = 0; i < kRep; ++i) {
    int v = 0;
    if (lane == 0) v = atomicAdd(&sm[x & 255], 1);
    x = __shfl_sync(0xffffffffu, v, 0) + x;
  }
  t[6] = clock64();

  // 6: fp32 dependent fma chain
#pragma unroll 1
  for (int i = 0; i < kRep; ++i) f = fmaf(f, 1.0001f, 0.5f);
  t[7] = clock64();

  // 7: 64-bit shfl xor reduction (5 steps)
#pragma unroll 1
  for (int i = 0; i < kRep / 8; ++i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) u += __shfl_xor_sync(0xffffffffu, u, o);
  }
  t[8] = clock64();

  // 8: global atomic acq_rel.gpu (lane 0)
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    int old = 0;
    if (lane == 0) {
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
                   : "=r"(old) : "l"(gbuf + (x & 15)), "r"(1) : "memory");
    }
    x = __shfl_sync(0xffffffffu, old, 0) & 1023;
  }
  t[9] = clock64();

  // 9: global relaxed atomic (lane 0)
#pragma unroll 1
  for (int i = 0; i < 8; ++i) {
    int old = 0;
    if (lane == 0) old = atomicAdd(gbuf + 16 + (x & 15), 1);
    x = __shfl_sync(0xffffffffu, old, 0) & 1023;
  }
  t[10] = clock64();

  // 10: global load L2 hit via ld.cg
#pragma unroll 1
  for (int i = 0; i < 8; ++i) x = __ldcg(gbuf + 64 + (x & 63)) & 1023;
  t[11] = clock64();

  // 11: expf chain
#pragma unroll 1
  for (int i = 0; i < kRep; ++i) f = expf(f * 1e-3f);
  t[12] = clock64();

  if (tid == 0) {
    for (int i = 0; i < 12; ++i) out[blockIdx.x * 16 + i] = t[i + 1] - t[i];
    out[blockIdx.x * 16 + 15] = static_cast<unsigned long long>(x) + static_cast<unsigned long long>(f) + u;
  }
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: op_latency [--device D]\n");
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
  const double sm_clock_mhz = kf::measure_sm_clock_mhz();

  const char* names[12] = {
      "shfl", "redux.max", "lds", "bar.sync+lds", "ballot+popc", "atoms_lane0+shfl",
      "ffma", "shfl64_xor_x5", "atom.acq_rel.gpu", "atom.relaxed.gpu", "ld.cg_l2", "expf",
  };
  const int reps[12] = {kRep, kRep, kRep, kRep, kRep, kRep, kRep, kRep / 8, 8, 8, 8, kRep};

  int* d_gbuf = nullptr;
  KF_CK(cudaMalloc(&d_gbuf, 1024 * sizeof(int)));
  KF_CK(cudaMemset(d_gbuf, 0, 1024 * sizeof(int)));

  const std::vector<std::pair<int, int>> configs = {{1, 32}, {1, 256}, {sms, 256}};
  std::ostringstream os;
  os << "{\"probe\":\"op_latency\",\"supported\":true,\"sm_count\":" << sms
     << ",\"sm_clock_mhz\":" << kf::fmt_double(sm_clock_mhz, 2)
     << ",\"results\":[";
  bool first = true;

  for (const auto& [grid, nt] : configs) {
    unsigned long long* d_out = nullptr;
    const size_t nwords = static_cast<size_t>(grid) * 16u;
    KF_CK(cudaMalloc(&d_out, nwords * sizeof(unsigned long long)));
    std::vector<unsigned long long> h_out(nwords, 0);

    std::vector<std::vector<double>> per_op(12);
    for (int it = 0; it < 5; ++it) {
      KF_CK(cudaMemset(d_out, 0, nwords * sizeof(unsigned long long)));
      k_lat<<<grid, nt>>>(d_out, d_gbuf, it + 1);
      KF_CK(cudaGetLastError());
      KF_CK(cudaDeviceSynchronize());
      if (it == 0) continue;  // warmup
      KF_CK(cudaMemcpy(h_out.data(), d_out, nwords * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
      for (int op = 0; op < 12; ++op) {
        std::vector<double> cta_vals(static_cast<size_t>(grid));
        for (int b = 0; b < grid; ++b) {
          cta_vals[static_cast<size_t>(b)] =
              static_cast<double>(h_out[static_cast<size_t>(b) * 16u + static_cast<size_t>(op)]) /
              static_cast<double>(reps[op]);
        }
        per_op[static_cast<size_t>(op)].push_back(kf::compute_stats(cta_vals).median);
      }
    }
    cudaFree(d_out);

    for (int op = 0; op < 12; ++op) {
      const double med = kf::compute_stats(per_op[static_cast<size_t>(op)]).median;
      if (!first) os << ",";
      first = false;
      os << "{\"grid\":" << grid
         << ",\"threads\":" << nt
         << ",\"op\":\"" << names[op]
         << "\",\"cycles_per_op\":" << kf::fmt_double(med, 2) << "}";
    }
  }

  os << "]}\n";
  cudaFree(d_gbuf);
  std::cout << os.str();
  return 0;
}
