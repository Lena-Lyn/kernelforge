// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Positive control for PDL (Programmatic Dependent Launch) early-consumption
// race detection on SM90+ (sm_90a, sm_100a, sm_103a, sm_120a), Linux & Windows.
// Adapted from NVlabs/kda engine/skills/engine-checklist/tools/pdl_race_control.cu
// (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0).

#include <cmath>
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__global__ void producer_kernel(const float* __restrict__ src, float* __restrict__ buf, int n,
                                unsigned long long delay_cycles) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) {
    buf[i] = __int_as_float(0x7fffffff);  // qNaN sentinel
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const unsigned long long t0 = clock64();
  while (clock64() - t0 < delay_cycles) {
    __nanosleep(100);
  }
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) {
    buf[i] = src[i];
  }
}

template <bool WAIT>
__global__ void consumer_kernel(const float* __restrict__ buf, float* __restrict__ out, int n) {
  if constexpr (WAIT) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) {
    out[i] = buf[i];
  }
}
#else
__global__ void producer_kernel(const float* __restrict__, float* __restrict__, int, unsigned long long) {}
template <bool WAIT>
__global__ void consumer_kernel(const float* __restrict__, float* __restrict__, int) {}
#endif

template <class K, class... Args>
void launch_pdl(K kernel, cudaStream_t stream, int grid, int block, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  KF_CK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

struct RunCounts {
  long nan_errors = 0;
  long other_errors = 0;
  long total() const { return nan_errors + other_errors; }
};

template <bool WAIT>
RunCounts run_variant(int n, unsigned long long delay, int replays, const float* d_src,
                      float* d_buf, float* d_out) {
  cudaStream_t stream = nullptr;
  KF_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;

  KF_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  launch_pdl(producer_kernel, stream, 1, 256, d_src, d_buf, n, delay);
  launch_pdl(consumer_kernel<WAIT>, stream, 4, 256, static_cast<const float*>(d_buf), d_out, n);
  KF_CK(cudaStreamEndCapture(stream, &graph));
  KF_CK(cudaGraphInstantiate(&graph_exec, graph, 0));

  std::vector<float> host(static_cast<size_t>(n));
  RunCounts counts;
  for (int r = 0; r < replays; ++r) {
    KF_CK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(n) * sizeof(float), stream));
    KF_CK(cudaGraphLaunch(graph_exec, stream));
    KF_CK(cudaStreamSynchronize(stream));
    KF_CK(cudaMemcpy(host.data(), d_out, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
      const float v = host[static_cast<size_t>(i)];
      if (std::isnan(v)) {
        ++counts.nan_errors;
      } else if (v != static_cast<float>(i % 1000)) {
        ++counts.other_errors;
      }
    }
  }

  KF_CK(cudaGraphExecDestroy(graph_exec));
  KF_CK(cudaGraphDestroy(graph));
  KF_CK(cudaStreamDestroy(stream));
  return counts;
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  int n_elems = 4096;
  unsigned long long delay_cycles = 5000000ULL;
  int replays = 100;

  int pos = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n_elems = std::atoi(argv[++i]);
    } else if (arg == "--delay" && i + 1 < argc) {
      delay_cycles = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--replays" && i + 1 < argc) {
      replays = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: pdl_race_control [n_elems=4096] [delay_cycles=5000000] [replays=100] [--device D]\n");
      return 0;
    } else if (!arg.empty() && arg[0] != '-') {
      if (pos == 0) n_elems = std::atoi(arg.c_str());
      else if (pos == 1) delay_cycles = std::strtoull(arg.c_str(), nullptr, 10);
      else if (pos == 2) replays = std::atoi(arg.c_str());
      ++pos;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_CK(cudaSetDevice(device));
  cudaDeviceProp prop{};
  KF_CK(cudaGetDeviceProperties(&prop, device));

  if (prop.major < 9) {
    std::cout << "{\"probe\":\"pdl_race_control\",\"supported\":false,\"good_errors\":0,\"broken_errors\":0,\"pass\":false,\"reason\":\"requires compute capability >= 9.0\"}\n";
    return 0;
  }

  std::vector<float> init_src(static_cast<size_t>(n_elems));
  for (int i = 0; i < n_elems; ++i) init_src[static_cast<size_t>(i)] = static_cast<float>(i % 1000);

  float* d_src = nullptr;
  float* d_buf = nullptr;
  float* d_out = nullptr;
  const size_t nbytes = static_cast<size_t>(n_elems) * sizeof(float);
  KF_CK(cudaMalloc(&d_src, nbytes));
  KF_CK(cudaMalloc(&d_buf, nbytes));
  KF_CK(cudaMalloc(&d_out, nbytes));
  KF_CK(cudaMemcpy(d_src, init_src.data(), nbytes, cudaMemcpyHostToDevice));

  const RunCounts good = run_variant<true>(n_elems, delay_cycles, replays, d_src, d_buf, d_out);
  const RunCounts broken = run_variant<false>(n_elems, delay_cycles, replays, d_src, d_buf, d_out);
  const bool pass = (good.total() == 0 && broken.total() > 0);

  std::ostringstream os;
  os << "{\"probe\":\"pdl_race_control\",\"supported\":true"
     << ",\"n_elems\":" << n_elems
     << ",\"delay_cycles\":" << delay_cycles
     << ",\"replays\":" << replays
     << ",\"good_errors\":" << good.total()
     << ",\"good_nan\":" << good.nan_errors
     << ",\"good_other\":" << good.other_errors
     << ",\"broken_errors\":" << broken.total()
     << ",\"broken_nan\":" << broken.nan_errors
     << ",\"broken_other\":" << broken.other_errors
     << ",\"pass\":" << (pass ? "true" : "false") << "}\n";
  std::cout << os.str();

  cudaFree(d_src);
  cudaFree(d_buf);
  cudaFree(d_out);
  return pass ? 0 : 1;
}
