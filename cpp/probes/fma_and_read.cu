// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// FP64/FP32 FMA throughput, FP64 exp rate, and streaming __ldcs float4 read BW.
// Uses NVML/in-kernel SM clock probing and dynamic VRAM budgeting (CUDA 13.x safe).
// Adapted from NVlabs/kda skills/sm100-hardware/scripts/fma_and_read.cu
// (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

#include <cuda_runtime.h>

#include "kf/probe_common.hpp"

namespace {

__global__ void fp64_fma_kernel(double* out, int iters, double a, double b) {
  double x0 = threadIdx.x, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3;
  double x4 = x0 + 4, x5 = x0 + 5, x6 = x0 + 6, x7 = x0 + 7;
  for (int i = 0; i < iters; ++i) {
    x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b);
    x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b);
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}

__global__ void fp32_fma_kernel(float* out, int iters, float a, float b) {
  float x0 = static_cast<float>(threadIdx.x), x1 = x0 + 1.0f, x2 = x0 + 2.0f, x3 = x0 + 3.0f;
  float x4 = x0 + 4.0f, x5 = x0 + 5.0f, x6 = x0 + 6.0f, x7 = x0 + 7.0f;
  for (int i = 0; i < iters; ++i) {
    x0 = fmaf(x0, a, b); x1 = fmaf(x1, a, b); x2 = fmaf(x2, a, b); x3 = fmaf(x3, a, b);
    x4 = fmaf(x4, a, b); x5 = fmaf(x5, a, b); x6 = fmaf(x6, a, b); x7 = fmaf(x7, a, b);
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}

__global__ void fp64_exp_kernel(double* out, int iters, double a) {
  double x = -static_cast<double>(threadIdx.x) * 1e-3;
  double s = 0.0;
  for (int i = 0; i < iters; ++i) {
    s += exp(x);
    x -= a;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

__global__ void read_bw_kernel(const float4* __restrict__ in, float* out, size_t n4) {
  float acc = 0.0f;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) {
    const float4 v = __ldcs(in + i);
    acc += v.x + v.y + v.z + v.w;
  }
  if (acc == 1234.5f) out[0] = acc;
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: fma_and_read [--device D]\n");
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

  const int blocks = sms * 8;
  const int threads = 256;
  const size_t elem_count = static_cast<size_t>(blocks) * static_cast<size_t>(threads);
  double* d_out = nullptr;
  float* f_out = nullptr;
  KF_CK(cudaMalloc(&d_out, elem_count * sizeof(double)));
  KF_CK(cudaMalloc(&f_out, elem_count * sizeof(float)));

  cudaEvent_t e0 = nullptr, e1 = nullptr;
  KF_CK(cudaEventCreate(&e0));
  KF_CK(cudaEventCreate(&e1));

  auto time_ms = [&](auto&& launch) -> double {
    launch();
    KF_CK(cudaGetLastError());
    KF_CK(cudaEventRecord(e0));
    launch();
    KF_CK(cudaEventRecord(e1));
    KF_CK(cudaEventSynchronize(e1));
    KF_CK(cudaGetLastError());
    float ms = 0.0f;
    KF_CK(cudaEventElapsedTime(&ms, e0, e1));
    return static_cast<double>(ms);
  };

  const int iters = 4096;
  const double flops = 2.0 * 8.0 * iters * static_cast<double>(blocks) * threads;
  const double ms_fp64 = time_ms([&] { fp64_fma_kernel<<<blocks, threads>>>(d_out, iters, 1.0000001, 1e-9); });
  const double ms_fp32 = time_ms([&] { fp32_fma_kernel<<<blocks, threads>>>(f_out, iters, 1.0000001f, 1e-9f); });

  const int it2 = 256;
  const double ms_exp = time_ms([&] { fp64_exp_kernel<<<blocks, threads>>>(d_out, it2, 1e-4); });
  double sample_sum = 0.0;
  KF_CK(cudaMemcpy(&sample_sum, d_out + 1, sizeof(double), cudaMemcpyDeviceToHost));
  const bool exp_finite = std::isfinite(sample_sum);
  const double nexp = static_cast<double>(it2) * static_cast<double>(blocks) * threads;

  const size_t min_bytes = static_cast<size_t>(std::max(prop.l2CacheSize, 1 << 20)) * 4u;
  const size_t bytes = kf::safe_vram_budget(std::max(static_cast<size_t>(1ull << 30), min_bytes),
                                            0.35, 16u * 1024u * 1024u);
  float4* buf = nullptr;
  KF_CK(cudaMalloc(&buf, bytes));
  KF_CK(cudaMemset(buf, 0, bytes));

  std::ostringstream os;
  os << "{\"probe\":\"fma_and_read\",\"supported\":true,\"sm_count\":" << sms
     << ",\"sm_clock_mhz\":" << kf::fmt_double(sm_clock_mhz, 2)
     << ",\"fp64_fma_tflops\":" << kf::fmt_double(flops / ms_fp64 / 1e9, 3)
     << ",\"fp64_dfma_per_clk_per_sm\":" << kf::fmt_double(hz > 0.0 ? flops / 2.0 / (ms_fp64 * 1e-3) / sms / hz : 0.0, 3)
     << ",\"fp32_fma_tflops\":" << kf::fmt_double(flops / ms_fp32 / 1e9, 3)
     << ",\"fp32_ffma_per_clk_per_sm\":" << kf::fmt_double(hz > 0.0 ? flops / 2.0 / (ms_fp32 * 1e-3) / sms / hz : 0.0, 3)
     << ",\"fp64_gexp_s\":" << kf::fmt_double(nexp / ms_exp / 1e6, 3)
     << ",\"fp64_exp_per_clk_per_sm\":" << kf::fmt_double(hz > 0.0 ? nexp / (ms_exp * 1e-3) / sms / hz : 0.0, 4)
     << ",\"fp64_exp_finite\":" << (exp_finite ? "true" : "false")
     << ",\"buffer_bytes\":" << bytes
     << ",\"read_bw\":[";

  bool first = true;
  for (int bpsm = 1; bpsm <= 8; bpsm *= 2) {
    if (bpsm * 1024 > max_thr_sm) continue;
    const double ms_bw = time_ms([&] { read_bw_kernel<<<sms * bpsm, 1024>>>(buf, f_out, bytes / 16u); });
    if (!first) os << ",";
    first = false;
    os << "{\"blocks_per_sm\":" << bpsm
       << ",\"threads\":1024"
       << ",\"gb_s\":" << kf::fmt_double(static_cast<double>(bytes) / ms_bw / 1e6, 2) << "}";
  }
  os << "]}\n";

  cudaFree(buf);
  cudaFree(d_out);
  cudaFree(f_out);
  KF_CK(cudaEventDestroy(e0));
  KF_CK(cudaEventDestroy(e1));
  std::cout << os.str();
  return exp_finite ? 0 : 1;
}
