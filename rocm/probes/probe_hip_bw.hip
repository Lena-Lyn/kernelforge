// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// AMD ROCm / HIP memory bandwidth sweep probe.
// Sweeps read / copy / triad kernels across working sets 1..512 MiB (exposing
// Infinity Cache / L3 cliffs vs HBM3e or LPDDR5X unified memory bandwidth)
// crossed with vector widths (float, float2, float4, uint4).

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "kf_hip_harness.hpp"

namespace {

template <typename VecT>
__device__ __forceinline__ float vec_reduce(const VecT& v);

template <>
__device__ __forceinline__ float vec_reduce<float>(const float& v) {
  return v;
}

template <>
__device__ __forceinline__ float vec_reduce<float2>(const float2& v) {
  return v.x + v.y;
}

template <>
__device__ __forceinline__ float vec_reduce<float4>(const float4& v) {
  return (v.x + v.y) + (v.z + v.w);
}

template <>
__device__ __forceinline__ float vec_reduce<uint4>(const uint4& v) {
  const uint32_t mixed = (v.x ^ v.y) ^ (v.z ^ v.w);
  return static_cast<float>(mixed & 0x00ffffffu) * (1.0f / 16777216.0f);
}

template <typename VecT>
__device__ __forceinline__ VecT vec_triad(const VecT& a, const VecT& b, float scalar);

template <>
__device__ __forceinline__ float vec_triad<float>(const float& a, const float& b, float s) {
  return a + s * b;
}

template <>
__device__ __forceinline__ float2 vec_triad<float2>(const float2& a, const float2& b, float s) {
  return make_float2(a.x + s * b.x, a.y + s * b.y);
}

template <>
__device__ __forceinline__ float4 vec_triad<float4>(const float4& a, const float4& b, float s) {
  return make_float4(a.x + s * b.x, a.y + s * b.y, a.z + s * b.z, a.w + s * b.w);
}

template <>
__device__ __forceinline__ uint4 vec_triad<uint4>(const uint4& a, const uint4& b, float s) {
  const uint32_t k = static_cast<uint32_t>(s);
  return make_uint4(a.x + k * b.x, a.y + k * b.y, a.z + k * b.z, a.w + k * b.w);
}

template <typename VecT>
__global__ void bw_read_kernel(const VecT* __restrict__ src, float* __restrict__ sink, size_t n_vec) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  float acc = 0.0f;
  for (; idx < n_vec; idx += stride) {
    acc += vec_reduce(src[idx]);
  }
  if (acc == 123456.789f) {
    sink[blockIdx.x] = acc;
  }
}

template <typename VecT>
__global__ void bw_copy_kernel(const VecT* __restrict__ src, VecT* __restrict__ dst, size_t n_vec) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (; idx < n_vec; idx += stride) {
    dst[idx] = src[idx];
  }
}

template <typename VecT>
__global__ void bw_triad_kernel(const VecT* __restrict__ a, const VecT* __restrict__ b,
                                VecT* __restrict__ out, float scalar, size_t n_vec) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (; idx < n_vec; idx += stride) {
    out[idx] = vec_triad(a[idx], b[idx], scalar);
  }
}

struct BwEntry {
  size_t size_mib = 0;
  std::string op;
  std::string vec_type;
  double median_us = 0.0;
  double gb_s = 0.0;
};

template <typename VecT>
void run_vec_sweep(size_t size_mib, size_t byte_len, int blocks, int threads, int warmup, int iters,
                   void* d_a, void* d_b, void* d_c, float* d_sink,
                   kf::HipHardwareTimer& timer, hipStream_t stream,
                   std::vector<BwEntry>& results, const char* vec_name) {
  const size_t n_vec = byte_len / sizeof(VecT);
  const auto* a = static_cast<const VecT*>(d_a);
  const auto* b = static_cast<const VecT*>(d_b);
  auto* c = static_cast<VecT*>(d_c);

  auto measure = [&](const char* op_name, double bytes_moved, const auto& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    KF_HIP_CK(hipStreamSynchronize(stream));
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
      const kf::HipTimingSpan span = timer.measure_span(stream, fn);
      samples.push_back(span.span_us);
    }
    const kf::StatSummary st = kf::compute_stats(samples);
    const double gb_s = (st.median > 0.0) ? (bytes_moved / (st.median * 1e-6) / 1e9) : 0.0;
    results.push_back(BwEntry{size_mib, op_name, vec_name, st.median, gb_s});
  };

  measure("read", static_cast<double>(byte_len), [&] {
    hipLaunchKernelGGL((bw_read_kernel<VecT>), dim3(blocks), dim3(threads), 0, stream, a, d_sink, n_vec);
  });
  measure("copy", static_cast<double>(byte_len) * 2.0, [&] {
    hipLaunchKernelGGL((bw_copy_kernel<VecT>), dim3(blocks), dim3(threads), 0, stream, a, c, n_vec);
  });
  measure("triad", static_cast<double>(byte_len) * 3.0, [&] {
    hipLaunchKernelGGL((bw_triad_kernel<VecT>), dim3(blocks), dim3(threads), 0, stream, a, b, c, 2.0f, n_vec);
  });
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  int warmup = 5;
  int iters = 15;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--iters" && i + 1 < argc) {
      iters = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: probe_hip_bw [--device D] [--iters N]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_HIP_CK(hipSetDevice(device));
  hipDeviceProp_t prop{};
  KF_HIP_CK(hipGetDeviceProperties(&prop, device));

  size_t free_bytes = 0;
  size_t total_bytes = 0;
  KF_HIP_CK(hipMemGetInfo(&free_bytes, &total_bytes));

  constexpr std::array<size_t, 10> kSizesMib = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512};
  const size_t max_buf_bytes = static_cast<size_t>(static_cast<double>(free_bytes) * 0.22);
  size_t alloc_mib = 0;
  for (size_t s : kSizesMib) {
    if (s * 1024ULL * 1024ULL <= max_buf_bytes) {
      alloc_mib = s;
    }
  }
  if (alloc_mib == 0) {
    std::cout << "{\"probe\":\"probe_hip_bw\",\"supported\":false,\"reason\":\"insufficient free device memory\"}\n";
    return 0;
  }

  const size_t alloc_bytes = alloc_mib * 1024ULL * 1024ULL;
  void* d_a = nullptr;
  void* d_b = nullptr;
  void* d_c = nullptr;
  float* d_sink = nullptr;
  const int threads = 256;
  const int blocks = std::max(1, prop.multiProcessorCount * 8);

  KF_HIP_CK(hipMalloc(&d_a, alloc_bytes));
  KF_HIP_CK(hipMalloc(&d_b, alloc_bytes));
  KF_HIP_CK(hipMalloc(&d_c, alloc_bytes));
  KF_HIP_CK(hipMalloc(&d_sink, static_cast<size_t>(blocks) * sizeof(float)));
  KF_HIP_CK(hipMemset(d_a, 0x3c, alloc_bytes));
  KF_HIP_CK(hipMemset(d_b, 0x3d, alloc_bytes));
  KF_HIP_CK(hipMemset(d_c, 0x00, alloc_bytes));
  KF_HIP_CK(hipMemset(d_sink, 0, static_cast<size_t>(blocks) * sizeof(float)));

  hipStream_t stream = nullptr;
  KF_HIP_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  kf::HipHardwareTimer timer(/*require_profiler=*/false);

  std::vector<BwEntry> results;
  for (size_t s : kSizesMib) {
    if (s > alloc_mib) continue;
    const size_t byte_len = s * 1024ULL * 1024ULL;
    run_vec_sweep<float>(s, byte_len, blocks, threads, warmup, iters, d_a, d_b, d_c, d_sink, timer, stream, results, "float");
    run_vec_sweep<float2>(s, byte_len, blocks, threads, warmup, iters, d_a, d_b, d_c, d_sink, timer, stream, results, "float2");
    run_vec_sweep<float4>(s, byte_len, blocks, threads, warmup, iters, d_a, d_b, d_c, d_sink, timer, stream, results, "float4");
    run_vec_sweep<uint4>(s, byte_len, blocks, threads, warmup, iters, d_a, d_b, d_c, d_sink, timer, stream, results, "uint4");
  }

  double peak_gb_s = 0.0;
  double large_dram_gb_s = 0.0;
  for (const auto& r : results) {
    peak_gb_s = std::max(peak_gb_s, r.gb_s);
    if (r.size_mib == alloc_mib) {
      large_dram_gb_s = std::max(large_dram_gb_s, r.gb_s);
    }
  }

  (void)hipStreamDestroy(stream);
  (void)hipFree(d_a);
  (void)hipFree(d_b);
  (void)hipFree(d_c);
  (void)hipFree(d_sink);

  std::ostringstream os;
  os << "{\"probe\":\"probe_hip_bw\",\"supported\":true"
     << ",\"timing_source\":\"" << kf::json_escape(timer.timing_source()) << "\""
     << ",\"max_size_mib\":" << alloc_mib
     << ",\"cu_count\":" << prop.multiProcessorCount
     << ",\"is_unified_memory_apu\":" << (prop.integrated != 0 ? "true" : "false")
     << ",\"peak_bw_gb_s\":" << kf::fmt_double(peak_gb_s, 2)
     << ",\"large_working_set_bw_gb_s\":" << kf::fmt_double(large_dram_gb_s, 2)
     << ",\"results\":[";
  for (size_t i = 0; i < results.size(); ++i) {
    if (i > 0) os << ",";
    const auto& r = results[i];
    os << "{\"size_mib\":" << r.size_mib
       << ",\"op\":\"" << r.op << "\""
       << ",\"vec_type\":\"" << r.vec_type << "\""
       << ",\"median_us\":" << kf::fmt_double(r.median_us, 3)
       << ",\"gb_s\":" << kf::fmt_double(r.gb_s, 2) << "}";
  }
  os << "]}\n";
  std::cout << os.str();
  return 0;
}
