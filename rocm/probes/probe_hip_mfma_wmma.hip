// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// AMD ROCm / HIP Matrix Core (MFMA / WMMA) + FP16/BF16/FP32 fallback throughput probe.
//   - CDNA (gfx90a, gfx942, gfx950): __builtin_amdgcn_mfma_* (Wave64)
//   - RDNA3 / RDNA3.5 / RDNA4 (gfx1100, gfx1151, gfx1201): __builtin_amdgcn_wmma_* (Wave32)
//   - Portable FP16/BF16/FP32 VALU FMA fallback across all HIP targets
// Uses 8 independent accumulator chains seeded at runtime with live global output
// writes so LLVM/AMDGPU cannot dead-code eliminate or constant-fold the loops.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "kf_hip_harness.hpp"

namespace {

constexpr int kChains = 8;

using fp32x4_t = float __attribute__((ext_vector_type(4)));
using fp32x8_t = float __attribute__((ext_vector_type(8)));
using fp16x4_t = _Float16 __attribute__((ext_vector_type(4)));
using fp16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using i16x4_t = short __attribute__((ext_vector_type(4)));
using i16x8_t = short __attribute__((ext_vector_type(8)));

#if defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
#define KF_HAS_CDNA_MFMA 1
#else
#define KF_HAS_CDNA_MFMA 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define KF_HAS_RDNA3_WMMA 1
#else
#define KF_HAS_RDNA3_WMMA 0
#endif

#if defined(__gfx1200__) || defined(__gfx1201__)
#define KF_HAS_RDNA4_WMMA 1
#else
#define KF_HAS_RDNA4_WMMA 0
#endif

__global__ void valu_fp32_fma_kernel(float* __restrict__ out, int iters, uint32_t seed) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const float base = 1.0f + static_cast<float>(seed & 7u) * 0.0001f;
  const float mul = 0.9999f;
  float acc[kChains];
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    acc[j] = base + static_cast<float>(j) * 0.001f;
  }
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < kChains; ++j) {
      acc[j] = __builtin_fmaf(acc[j], mul, 0.00001f);
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kChains; ++j) sum += acc[j];
  out[tid] = sum;
}

__global__ void valu_fp16x2_fma_kernel(float* __restrict__ out, int iters, uint32_t seed) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const _Float16 h_base = static_cast<_Float16>(1.0f + static_cast<float>(seed & 7u) * 0.001f);
  const __half2 mul = __floats2half2_rn(0.9995f, 0.9995f);
  const __half2 add = __floats2half2_rn(0.0001f, 0.0002f);
  __half2 acc[kChains];
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    const float init = static_cast<float>(h_base) + static_cast<float>(j) * 0.01f;
    acc[j] = __floats2half2_rn(init, init + 0.001f);
  }
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < kChains; ++j) {
      acc[j] = __hfma2(acc[j], mul, add);
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    const float2 f = __half22float2(acc[j]);
    sum += f.x + f.y;
  }
  out[tid] = sum;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
  return static_cast<uint16_t>(__float_as_uint(f) >> 16);
}

__global__ void valu_bf16_fallback_kernel(float* __restrict__ out, int iters, uint32_t seed) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint16_t a_bits = static_cast<uint16_t>(0x3f80u ^ (seed & 1u));
  const uint16_t b_bits = 0x3f7eu;
  const float a = bf16_bits_to_f32(a_bits);
  const float b = bf16_bits_to_f32(b_bits);
  float acc[kChains];
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    acc[j] = static_cast<float>(j) * 0.01f + bf16_bits_to_f32(f32_to_bf16_bits(a));
  }
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < kChains; ++j) {
      acc[j] = __builtin_fmaf(acc[j], b, a * 0.0001f);
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kChains; ++j) sum += acc[j];
  out[tid] = sum;
}

#if KF_HAS_CDNA_MFMA
__global__ void mfma_fp16_16x16x16_kernel(float* __restrict__ out, int iters, uint32_t seed) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const _Float16 v = static_cast<_Float16>(1.0f + static_cast<float>(seed & 3u) * 0.01f);
  const fp16x4_t a = {v, v, v, v};
  const fp16x4_t b = {v, v, v, v};
  fp32x4_t acc[kChains];
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    acc[j] = {static_cast<float>(j) * 0.001f, 0.0f, 0.0f, 0.0f};
  }
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < kChains; ++j) {
      acc[j] = __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, acc[j], 0, 0, 0);
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    sum += (acc[j][0] + acc[j][1]) + (acc[j][2] + acc[j][3]);
  }
  out[tid] = sum;
}

__global__ void mfma_bf16_16x16x16_kernel(float* __restrict__ out, int iters, uint32_t seed) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const short bf1 = static_cast<short>(0x3f80u ^ (seed & 1u));
  const i16x4_t a = {bf1, bf1, bf1, bf1};
  const i16x4_t b = {bf1, bf1, bf1, bf1};
  fp32x4_t acc[kChains];
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    acc[j] = {static_cast<float>(j) * 0.001f, 0.0f, 0.0f, 0.0f};
  }
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < kChains; ++j) {
      acc[j] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, acc[j], 0, 0, 0);
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    sum += (acc[j][0] + acc[j][1]) + (acc[j][2] + acc[j][3]);
  }
  out[tid] = sum;
}
#endif

#if (defined(__gfx942__) || defined(__gfx950__)) && defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8)
#define KF_HAS_MFMA_FP8 1
__global__ void mfma_fp8_16x16x32_kernel(float* __restrict__ out, int iters, uint32_t seed) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t a = static_cast<int64_t>(0x3838383838383838ULL ^ (seed & 1u));
  const int64_t b = static_cast<int64_t>(0x3838383838383838ULL);
  fp32x4_t acc[kChains];
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    acc[j] = {static_cast<float>(j) * 0.001f, 0.0f, 0.0f, 0.0f};
  }
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < kChains; ++j) {
      acc[j] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, acc[j], 0, 0, 0);
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    sum += (acc[j][0] + acc[j][1]) + (acc[j][2] + acc[j][3]);
  }
  out[tid] = sum;
}
#endif
#endif
#ifndef KF_HAS_MFMA_FP8
#define KF_HAS_MFMA_FP8 0
#endif

#if KF_HAS_RDNA3_WMMA || KF_HAS_RDNA4_WMMA
#define KF_HAS_ANY_WMMA 1
__global__ void wmma_fp16_16x16x16_kernel(float* __restrict__ out, int iters, uint32_t seed) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const _Float16 v = static_cast<_Float16>(1.0f + static_cast<float>(seed & 3u) * 0.01f);
  const fp16x8_t a = {v, v, v, v, v, v, v, v};
  const fp16x8_t b = {v, v, v, v, v, v, v, v};
  fp32x8_t acc[kChains];
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    acc[j] = {static_cast<float>(j) * 0.001f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  }
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < kChains; ++j) {
#if KF_HAS_RDNA4_WMMA && __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
      acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[j]);
#elif __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
      acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[j]);
#else
      acc[j][0] = __builtin_fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]), acc[j][0]);
#endif
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    for (int k = 0; k < 8; ++k) sum += acc[j][k];
  }
  out[tid] = sum;
}

__global__ void wmma_bf16_16x16x16_kernel(float* __restrict__ out, int iters, uint32_t seed) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const short bf1 = static_cast<short>(0x3f80u ^ (seed & 1u));
  const i16x8_t a = {bf1, bf1, bf1, bf1, bf1, bf1, bf1, bf1};
  const i16x8_t b = {bf1, bf1, bf1, bf1, bf1, bf1, bf1, bf1};
  fp32x8_t acc[kChains];
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    acc[j] = {static_cast<float>(j) * 0.001f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  }
#pragma unroll 1
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < kChains; ++j) {
#if KF_HAS_RDNA4_WMMA && __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12)
      acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc[j]);
#elif __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32)
      acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[j]);
#else
      acc[j][0] = __builtin_fmaf(bf16_bits_to_f32(static_cast<uint16_t>(a[0])),
                                 bf16_bits_to_f32(static_cast<uint16_t>(b[0])), acc[j][0]);
#endif
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kChains; ++j) {
    for (int k = 0; k < 8; ++k) sum += acc[j][k];
  }
  out[tid] = sum;
}
#else
#define KF_HAS_ANY_WMMA 0
#endif

struct ComputeEntry {
  std::string name;
  std::string isa;
  std::string shape;
  std::string dtype;
  bool supported = false;
  double median_us = 0.0;
  double effective_tflops = 0.0;
};

template <typename LaunchFn>
ComputeEntry measure_compute(const char* name, const char* isa, const char* shape, const char* dtype,
                             double total_flops, int warmup, int rep_count,
                             kf::HipHardwareTimer& timer, hipStream_t stream,
                             LaunchFn&& launch_fn) {
  ComputeEntry entry;
  entry.name = name;
  entry.isa = isa;
  entry.shape = shape;
  entry.dtype = dtype;
  entry.supported = true;

  for (int i = 0; i < warmup; ++i) launch_fn(static_cast<uint32_t>(i));
  KF_HIP_CK(hipStreamSynchronize(stream));

  std::vector<double> samples;
  samples.reserve(static_cast<size_t>(rep_count));
  for (int r = 0; r < rep_count; ++r) {
    const kf::HipTimingSpan span = timer.measure_span(stream, [&] {
      launch_fn(static_cast<uint32_t>(r + 1));
    });
    samples.push_back(span.span_us);
  }
  const kf::StatSummary st = kf::compute_stats(samples);
  entry.median_us = st.median;
  entry.effective_tflops = (st.median > 0.0) ? (total_flops / (st.median * 1e-6) / 1e12) : 0.0;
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
      iters = std::max(1, std::atoi(argv[++i]));
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: probe_hip_mfma_wmma [--device D] [--iters N]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_HIP_CK(hipSetDevice(device));
  hipDeviceProp_t prop{};
  KF_HIP_CK(hipGetDeviceProperties(&prop, device));

  const int cus = prop.multiProcessorCount;
  const int wave_size = prop.warpSize;
  const int waves_per_block = 4;
  const int threads = waves_per_block * wave_size;
  const int blocks = std::max(1, cus * 2);
  const size_t total_threads = static_cast<size_t>(blocks) * threads;
  const double total_waves = static_cast<double>(blocks) * waves_per_block;

  float* d_out = nullptr;
  KF_HIP_CK(hipMalloc(&d_out, total_threads * sizeof(float)));
  KF_HIP_CK(hipMemset(d_out, 0, total_threads * sizeof(float)));

  hipStream_t stream = nullptr;
  KF_HIP_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  kf::HipHardwareTimer timer(/*require_profiler=*/false);

  std::vector<ComputeEntry> results;

  const double valu_f32_flops = 2.0 * static_cast<double>(total_threads) * kChains * iters;
  results.push_back(measure_compute(
      "valu_fp32_fma", "valu", "scalar", "f32", valu_f32_flops, 3, 5, timer, stream,
      [&](uint32_t seed) {
        hipLaunchKernelGGL(valu_fp32_fma_kernel, dim3(blocks), dim3(threads), 0, stream, d_out, iters, seed);
      }));

  const double valu_f16_flops = 4.0 * static_cast<double>(total_threads) * kChains * iters;
  results.push_back(measure_compute(
      "valu_fp16x2_fma", "valu", "vec2", "f16", valu_f16_flops, 3, 5, timer, stream,
      [&](uint32_t seed) {
        hipLaunchKernelGGL(valu_fp16x2_fma_kernel, dim3(blocks), dim3(threads), 0, stream, d_out, iters, seed);
      }));

  results.push_back(measure_compute(
      "valu_bf16_fallback_fma", "valu", "scalar_fallback", "bf16", valu_f32_flops, 3, 5, timer, stream,
      [&](uint32_t seed) {
        hipLaunchKernelGGL(valu_bf16_fallback_kernel, dim3(blocks), dim3(threads), 0, stream, d_out, iters, seed);
      }));

#if KF_HAS_CDNA_MFMA
  const double mfma16_flops = 2.0 * 16.0 * 16.0 * 16.0 * total_waves * kChains * iters;
  results.push_back(measure_compute(
      "mfma_f32_16x16x16_f16", "mfma", "16x16x16", "f16xf16->f32", mfma16_flops, 3, 5, timer, stream,
      [&](uint32_t seed) {
        hipLaunchKernelGGL(mfma_fp16_16x16x16_kernel, dim3(blocks), dim3(threads), 0, stream, d_out, iters, seed);
      }));
  results.push_back(measure_compute(
      "mfma_f32_16x16x16_bf16", "mfma", "16x16x16", "bf16xbf16->f32", mfma16_flops, 3, 5, timer, stream,
      [&](uint32_t seed) {
        hipLaunchKernelGGL(mfma_bf16_16x16x16_kernel, dim3(blocks), dim3(threads), 0, stream, d_out, iters, seed);
      }));
#else
  results.push_back(ComputeEntry{"mfma_f32_16x16x16_f16", "mfma", "16x16x16", "f16xf16->f32", false, 0.0, 0.0});
  results.push_back(ComputeEntry{"mfma_f32_16x16x16_bf16", "mfma", "16x16x16", "bf16xbf16->f32", false, 0.0, 0.0});
#endif

#if KF_HAS_MFMA_FP8
  const double mfma_fp8_flops = 2.0 * 16.0 * 16.0 * 32.0 * total_waves * kChains * iters;
  results.push_back(measure_compute(
      "mfma_f32_16x16x32_fp8", "mfma", "16x16x32", "fp8xfp8->f32", mfma_fp8_flops, 3, 5, timer, stream,
      [&](uint32_t seed) {
        hipLaunchKernelGGL(mfma_fp8_16x16x32_kernel, dim3(blocks), dim3(threads), 0, stream, d_out, iters, seed);
      }));
#else
  results.push_back(ComputeEntry{"mfma_f32_16x16x32_fp8", "mfma", "16x16x32", "fp8xfp8->f32", false, 0.0, 0.0});
#endif

#if KF_HAS_ANY_WMMA
  const double wmma16_flops = 2.0 * 16.0 * 16.0 * 16.0 * total_waves * kChains * iters;
  results.push_back(measure_compute(
      "wmma_f32_16x16x16_f16", "wmma", "16x16x16", "f16xf16->f32", wmma16_flops, 3, 5, timer, stream,
      [&](uint32_t seed) {
        hipLaunchKernelGGL(wmma_fp16_16x16x16_kernel, dim3(blocks), dim3(threads), 0, stream, d_out, iters, seed);
      }));
  results.push_back(measure_compute(
      "wmma_f32_16x16x16_bf16", "wmma", "16x16x16", "bf16xbf16->f32", wmma16_flops, 3, 5, timer, stream,
      [&](uint32_t seed) {
        hipLaunchKernelGGL(wmma_bf16_16x16x16_kernel, dim3(blocks), dim3(threads), 0, stream, d_out, iters, seed);
      }));
#else
  results.push_back(ComputeEntry{"wmma_f32_16x16x16_f16", "wmma", "16x16x16", "f16xf16->f32", false, 0.0, 0.0});
  results.push_back(ComputeEntry{"wmma_f32_16x16x16_bf16", "wmma", "16x16x16", "bf16xbf16->f32", false, 0.0, 0.0});
#endif

  (void)hipStreamDestroy(stream);
  (void)hipFree(d_out);

  std::ostringstream os;
  os << "{\"probe\":\"probe_hip_mfma_wmma\",\"supported\":true"
     << ",\"gcn_arch_name\":\"" << kf::json_escape(prop.gcnArchName) << "\""
     << ",\"timing_source\":\"" << kf::json_escape(timer.timing_source()) << "\""
     << ",\"cu_count\":" << cus
     << ",\"warp_size\":" << wave_size
     << ",\"chains\":" << kChains
     << ",\"iters\":" << iters
     << ",\"has_mfma\":" << (KF_HAS_CDNA_MFMA ? "true" : "false")
     << ",\"has_wmma\":" << (KF_HAS_ANY_WMMA ? "true" : "false")
     << ",\"results\":[";
  for (size_t i = 0; i < results.size(); ++i) {
    if (i > 0) os << ",";
    const auto& r = results[i];
    os << "{\"name\":\"" << r.name << "\""
       << ",\"isa\":\"" << r.isa << "\""
       << ",\"shape\":\"" << r.shape << "\""
       << ",\"dtype\":\"" << r.dtype << "\""
       << ",\"supported\":" << (r.supported ? "true" : "false")
       << ",\"median_us\":" << kf::fmt_double(r.median_us, 3)
       << ",\"effective_tflops\":" << kf::fmt_double(r.effective_tflops, 2) << "}";
  }
  os << "]}\n";
  std::cout << os.str();
  return 0;
}
