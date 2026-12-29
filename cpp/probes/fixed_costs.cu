// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Standalone CUPTI-timed fixed kernel launch cost probe (cold vs warm L2).
// Adapted from NVlabs/kda skills/sm100-hardware/scripts/fixed_costs.{cu,py}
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

#include "kf/cupti_timer.hpp"
#include "kf/probe_common.hpp"

namespace {

__global__ void k_empty() {}

__global__ void k_param(int* out, int v) {
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = v;
}

template <int N>
__global__ void k_code(int* out, int v) {
  uint32_t a = threadIdx.x, b = a + 1u, c = a + 2u, d = a + 3u;
#pragma unroll
  for (int i = 0; i < N / 4; ++i) {
    asm volatile("add.u32 %0, %0, 7;" : "+r"(a));
    asm volatile("add.u32 %0, %0, 11;" : "+r"(b));
    asm volatile("add.u32 %0, %0, 13;" : "+r"(c));
    asm volatile("add.u32 %0, %0, 17;" : "+r"(d));
  }
  if ((a ^ b ^ c ^ d) == 0x7fffffffu && v == 12345) out[0] = 1;
}

template <int N>
__global__ void k_load_then_code(const int* in, int* out) {
  int x = in[blockIdx.x * 32];
  uint32_t a = threadIdx.x, b = a + 1u;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    asm volatile("add.u32 %0, %0, 7;" : "+r"(a));
    asm volatile("add.u32 %0, %0, 11;" : "+r"(b));
  }
  if (threadIdx.x == 0) out[blockIdx.x] = x + static_cast<int>((a ^ b) == 0x7fffffffu);
}

template <int K>
__global__ void k_chain(const int64_t* in, int64_t* out) {
  int64_t i = blockIdx.x;
#pragma unroll 1
  for (int k = 0; k < K; ++k) {
    int64_t v = 0;
    asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(in + i * 4096 + k * 16));
    i = v;
  }
  if (threadIdx.x == 0) out[blockIdx.x] = i;
}

void launch_case(int which, int grid, int block, const void* in, void* out, cudaStream_t s) {
  switch (which) {
    case 0: k_empty<<<grid, block, 0, s>>>(); break;
    case 1: k_param<<<grid, block, 0, s>>>(static_cast<int*>(out), 5); break;
    case 2: k_code<256><<<grid, block, 0, s>>>(static_cast<int*>(out), 5); break;
    case 3: k_code<1024><<<grid, block, 0, s>>>(static_cast<int*>(out), 5); break;
    case 4: k_code<4096><<<grid, block, 0, s>>>(static_cast<int*>(out), 5); break;
    case 5: k_load_then_code<16><<<grid, block, 0, s>>>(static_cast<const int*>(in), static_cast<int*>(out)); break;
    case 6: k_load_then_code<1024><<<grid, block, 0, s>>>(static_cast<const int*>(in), static_cast<int*>(out)); break;
    case 7: k_chain<1><<<grid, block, 0, s>>>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out)); break;
    case 8: k_chain<2><<<grid, block, 0, s>>>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out)); break;
    case 9: k_chain<3><<<grid, block, 0, s>>>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out)); break;
    case 10: k_chain<4><<<grid, block, 0, s>>>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out)); break;
    default: break;
  }
}

double bench_graph_cupti(kf::CuptiActivityTimer& timer, cudaStream_t stream,
                         int which, int grid, int block,
                         const void* d_in, void* d_out,
                         void* d_l2_flush, size_t l2_flush_bytes,
                         bool cold_l2, int iters) {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;

  // Warmup eager before capture.
  for (int i = 0; i < 3; ++i) launch_case(which, grid, block, d_in, d_out, stream);
  KF_CK(cudaGetLastError());
  KF_CK(cudaStreamSynchronize(stream));

  KF_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  launch_case(which, grid, block, d_in, d_out, stream);
  KF_CK(cudaStreamEndCapture(stream, &graph));
  KF_CK(cudaGraphInstantiate(&graph_exec, graph, 0));

  for (int i = 0; i < 5; ++i) KF_CK(cudaGraphLaunch(graph_exec, stream));
  KF_CK(cudaStreamSynchronize(stream));

  std::vector<double> samples;
  samples.reserve(static_cast<size_t>(iters));
  for (int i = 0; i < iters; ++i) {
    if (cold_l2 && l2_flush_bytes > 0) {
      KF_CK(cudaMemsetAsync(d_l2_flush, i & 0xff, l2_flush_bytes, stream));
      KF_CK(cudaStreamSynchronize(stream));
    } else {
      // Warm L2 directly with one untimed replay before opening the CUPTI window.
      KF_CK(cudaGraphLaunch(graph_exec, stream));
      KF_CK(cudaStreamSynchronize(stream));
    }
    const kf::ActivitySpan span = timer.measure_span(stream, [&] {
      KF_CK(cudaGraphLaunch(graph_exec, stream));
    });
    samples.push_back(span.span_us);
  }

  KF_CK(cudaGraphExecDestroy(graph_exec));
  KF_CK(cudaGraphDestroy(graph));
  return kf::compute_stats(samples).median;
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  int iters = 25;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--iters" && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: fixed_costs [--device D] [--iters N]\n");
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
  const size_t l2_bytes = static_cast<size_t>(std::max(prop.l2CacheSize, 1 << 20));
  const size_t flush_bytes = kf::safe_vram_budget(l2_bytes * 2u, 0.15, 4096);

  const std::vector<std::pair<int, int>> grids = {
      {1, 32},
      {std::min(48, sms), 128},
      {sms, 128},
  };
  const int max_grid = sms;
  const size_t in_count = static_cast<size_t>(max_grid + 1) * 4096u;
  std::vector<int64_t> h_in(in_count);
  for (size_t i = 0; i < in_count; ++i) h_in[i] = static_cast<int64_t>(i / 4096u);

  int64_t* d_in = nullptr;
  int64_t* d_out = nullptr;
  void* d_flush = nullptr;
  KF_CK(cudaMalloc(&d_in, in_count * sizeof(int64_t)));
  KF_CK(cudaMalloc(&d_out, (1u << 20) * sizeof(int64_t)));
  KF_CK(cudaMalloc(&d_flush, flush_bytes));
  KF_CK(cudaMemcpy(d_in, h_in.data(), in_count * sizeof(int64_t), cudaMemcpyHostToDevice));
  KF_CK(cudaMemset(d_out, 0, (1u << 20) * sizeof(int64_t)));

  const char* names[11] = {
      "empty",        "param_store",     "code_4kb",     "code_16kb",
      "code_64kb",    "load_then_16b",   "load_then_16kb", "chain1",
      "chain2",       "chain3",          "chain4",
  };

  cudaStream_t stream = nullptr;
  KF_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  try {
    kf::CuptiActivityTimer timer(kf::CuptiActivityMode::ConcurrentKernel);
    timer.enable();

    std::ostringstream os;
    os << "{\"probe\":\"fixed_costs\",\"supported\":true,\"cupti_verified\":true"
       << ",\"sm_count\":" << sms
       << ",\"l2_flush_bytes\":" << flush_bytes
       << ",\"iters\":" << iters
       << ",\"results\":[";
    bool first = true;
    for (const auto& [grid, block] : grids) {
      for (int w = 0; w < 11; ++w) {
        const double cold_us = bench_graph_cupti(timer, stream, w, grid, block, d_in, d_out,
                                                 d_flush, flush_bytes, true, iters);
        const double warm_us = bench_graph_cupti(timer, stream, w, grid, block, d_in, d_out,
                                                 d_flush, flush_bytes, false, iters);
        if (!first) os << ",";
        first = false;
        os << "{\"case\":\"" << names[w]
           << "\",\"grid\":" << grid
           << ",\"block\":" << block
           << ",\"cold_us\":" << kf::fmt_double(cold_us, 4)
           << ",\"warm_us\":" << kf::fmt_double(warm_us, 4)
           << ",\"delta_cold_minus_warm_us\":" << kf::fmt_double(cold_us - warm_us, 4) << "}";
      }
    }
    os << "]}\n";
    timer.disable();
    std::cout << os.str();
  } catch (const kf::CuptiError& ex) {
    std::fprintf(stderr, "CUPTI fatal error in fixed_costs: %s\n", ex.what());
    cudaStreamDestroy(stream);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_flush);
    return 3;
  }

  KF_CK(cudaStreamDestroy(stream));
  cudaFree(d_in);
  cudaFree(d_out);
  cudaFree(d_flush);
  return 0;
}
