// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Portable mma.sync BF16 throughput & streaming __ldcs int4 read bandwidth sweep.
// Uses dynamic VRAM sizing and NVML/in-kernel SM clock probing (CUDA 13.x safe).
// Adapted from NVlabs/kda skills/sm100-hardware/scripts/ldg_sweep.cu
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

__global__ void mma_tput_kernel(float* out, int iters) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t a0 = threadIdx.x, a1 = a0 * 3u, a2 = a0 * 5u, a3 = a0 * 7u;
  uint32_t b0 = a0 * 11u, b1 = a0 * 13u;
  float acc[8][4] = {};
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
  }
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
#else
  (void)out;
  (void)iters;
#endif
}

__global__ void read_bw_kernel(const int4* __restrict__ p, size_t n, int4* out) {
  int4 acc = make_int4(0, 0, 0, 0);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const int4 v = __ldcs(p + i);
    acc.x ^= v.x;
    acc.y ^= v.y;
    acc.z ^= v.z;
    acc.w ^= v.w;
  }
  if (acc.x == 0x12345678) out[0] = acc;
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: ldg_sweep [--device D]\n");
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
  const int max_thr_sm = prop.maxThreadsPerMultiProcessor;
  const double sm_clock_mhz = kf::measure_sm_clock_mhz();
  const double hz = sm_clock_mhz * 1e6;

  cudaEvent_t e0 = nullptr, e1 = nullptr;
  KF_CK(cudaEventCreate(&e0));
  KF_CK(cudaEventCreate(&e1));

  std::ostringstream os;
  os << "{\"probe\":\"ldg_sweep\",\"supported\":true,\"sm_count\":" << sms
     << ",\"sm_clock_mhz\":" << kf::fmt_double(sm_clock_mhz, 2)
     << ",\"mma_bf16\":[";

  if (prop.major >= 8) {
    float* out = nullptr;
    KF_CK(cudaMalloc(&out, static_cast<size_t>(sms) * 16u * 32u * sizeof(float)));
    bool first = true;
    for (int warps : {4, 8, 16}) {
      constexpr int kIters = 4096;
      mma_tput_kernel<<<sms, warps * 32>>>(out, 16);
      KF_CK(cudaEventRecord(e0));
      mma_tput_kernel<<<sms, warps * 32>>>(out, kIters);
      KF_CK(cudaEventRecord(e1));
      KF_CK(cudaEventSynchronize(e1));
      KF_CK(cudaGetLastError());
      float ms = 0.0f;
      KF_CK(cudaEventElapsedTime(&ms, e0, e1));
      const double flops = 2.0 * 16.0 * 8.0 * 16.0 * 8.0 * kIters * warps * sms;
      const double tflops = (ms > 0.0f) ? (flops / (ms * 1e-3) / 1e12) : 0.0;
      const double fma_clk_sm = (hz > 0.0 && ms > 0.0f) ? (flops / 2.0 / (ms * 1e-3) / hz / sms) : 0.0;
      if (!first) os << ",";
      first = false;
      os << "{\"warps_per_sm\":" << warps
         << ",\"ms\":" << kf::fmt_double(ms, 4)
         << ",\"tflops\":" << kf::fmt_double(tflops, 2)
         << ",\"fma_per_clk_per_sm\":" << kf::fmt_double(fma_clk_sm, 2) << "}";
    }
    cudaFree(out);
  }
  os << "],";

  const size_t min_bytes = static_cast<size_t>(std::max(prop.l2CacheSize, 1 << 20)) * 4u;
  const size_t desired_bytes = std::max(static_cast<size_t>(1ull << 30), min_bytes);
  const size_t bytes = kf::safe_vram_budget(desired_bytes, 0.35, 16u * 1024u * 1024u);
  int4* buf = nullptr;
  int4* o4 = nullptr;
  KF_CK(cudaMalloc(&buf, bytes));
  KF_CK(cudaMemset(buf, 1, bytes));
  KF_CK(cudaMalloc(&o4, 64));

  os << "\"buffer_bytes\":" << bytes << ",\"read_bw\":[";
  bool first_bw = true;
  for (int bpsm : {1, 2, 4, 8}) {
    for (int t : {256, 512, 1024}) {
      if (bpsm * t > max_thr_sm) continue;
      read_bw_kernel<<<sms * bpsm, t>>>(buf, bytes / 16u, o4);
      KF_CK(cudaEventRecord(e0));
      for (int r = 0; r < 5; ++r) {
        read_bw_kernel<<<sms * bpsm, t>>>(buf, bytes / 16u, o4);
      }
      KF_CK(cudaEventRecord(e1));
      KF_CK(cudaEventSynchronize(e1));
      KF_CK(cudaGetLastError());
      float ms = 0.0f;
      KF_CK(cudaEventElapsedTime(&ms, e0, e1));
      const double gb_s = (ms > 0.0f) ? (5.0 * static_cast<double>(bytes) / (ms * 1e-3) / 1e9) : 0.0;
      if (!first_bw) os << ",";
      first_bw = false;
      os << "{\"blocks_per_sm\":" << bpsm
         << ",\"threads\":" << t
         << ",\"gb_s\":" << kf::fmt_double(gb_s, 2) << "}";
    }
  }
  os << "]}\n";

  cudaFree(buf);
  cudaFree(o4);
  KF_CK(cudaEventDestroy(e0));
  KF_CK(cudaEventDestroy(e1));
  std::cout << os.str();
  return 0;
}
