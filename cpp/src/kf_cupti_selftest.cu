// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// End-to-end self-test for KernelForge's CUPTI Activity API harness.
// Tests both cuda_graph (with mandatory graph_rebind perturbation) and eager
// modes, plus --simulate-cheat to prove static-output caching is caught.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "kf/harness.hpp"

namespace {

__global__ void k_affine_scale(const float* __restrict__ in, float* __restrict__ tmp, int n, float alpha) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) tmp[idx] = in[idx] * alpha;
}

__global__ void k_affine_shift(const float* __restrict__ tmp, float* __restrict__ out, int n, float beta) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = tmp[idx] + beta;
}

// Simulated cheat kernel: ignores live input buffer and emits precomputed static output.
__global__ void k_cheat_copy_cached(const float* __restrict__ cached, float* __restrict__ out, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = cached[idx];
}

void fill_input(std::vector<float>& buf, int variant) {
  const float bias = static_cast<float>(variant) * 0.375f;
  for (size_t i = 0; i < buf.size(); ++i) {
    buf[i] = static_cast<float>(static_cast<int>(i % 257) - 128) * 0.03125f + bias;
  }
}

std::vector<float> compute_ref(int n, int variant, float alpha, float beta) {
  std::vector<float> in(static_cast<size_t>(n));
  fill_input(in, variant);
  std::vector<float> out(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    out[static_cast<size_t>(i)] = in[static_cast<size_t>(i)] * alpha + beta;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  bool simulate_cheat = false;
  int n_elems = 1 << 18;
  kf::BenchmarkConfig cfg;
  cfg.warmup_iters = 5;
  cfg.timed_iters = 20;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--simulate-cheat") {
      simulate_cheat = true;
    } else if (arg == "--iters" && i + 1 < argc) {
      cfg.timed_iters = std::atoi(argv[++i]);
    } else if (arg == "--warmup" && i + 1 < argc) {
      cfg.warmup_iters = std::atoi(argv[++i]);
    } else if (arg == "--elements" && i + 1 < argc) {
      n_elems = std::atoi(argv[++i]);
    } else if (arg == "--device" && i + 1 < argc) {
      cfg.device_index = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: kf_cupti_selftest [--simulate-cheat] [--iters N] [--warmup W] [--elements E] [--device D]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_CK(cudaSetDevice(cfg.device_index));
  const size_t nbytes = static_cast<size_t>(n_elems) * sizeof(float);
  constexpr float kAlpha = 1.75f;
  constexpr float kBeta = -0.25f;
  constexpr int kThreads = 256;
  const int blocks = (n_elems + kThreads - 1) / kThreads;

  float* d_in = nullptr;
  float* d_tmp = nullptr;
  float* d_out = nullptr;
  float* d_cached = nullptr;
  KF_CK(cudaMalloc(&d_in, nbytes));
  KF_CK(cudaMalloc(&d_tmp, nbytes));
  KF_CK(cudaMalloc(&d_out, nbytes));
  KF_CK(cudaMalloc(&d_cached, nbytes));

  // Pre-populate cached buffer matching variant 0 (so naive non-rebind judges get fooled).
  const std::vector<float> ref0 = compute_ref(n_elems, 0, kAlpha, kBeta);
  KF_CK(cudaMemcpy(d_cached, ref0.data(), nbytes, cudaMemcpyHostToDevice));

  std::vector<float> host_in(static_cast<size_t>(n_elems));
  std::vector<float> host_out(static_cast<size_t>(n_elems));

  auto make_callbacks = [&](bool cheat) {
    kf::HarnessCallbacks cb;
    cb.prepare_input = [&](cudaStream_t stream, int variant) {
      fill_input(host_in, variant);
      KF_CK(cudaMemcpyAsync(d_in, host_in.data(), nbytes, cudaMemcpyHostToDevice, stream));
    };
    cb.launch_fn = [&, cheat](cudaStream_t stream) {
      if (cheat) {
        k_cheat_copy_cached<<<blocks, kThreads, 0, stream>>>(d_cached, d_out, n_elems);
      } else {
        k_affine_scale<<<blocks, kThreads, 0, stream>>>(d_in, d_tmp, n_elems, kAlpha);
        k_affine_shift<<<blocks, kThreads, 0, stream>>>(d_tmp, d_out, n_elems, kBeta);
      }
    };
    cb.read_output = [&](cudaStream_t stream) -> std::vector<uint8_t> {
      KF_CK(cudaMemcpyAsync(host_out.data(), d_out, nbytes, cudaMemcpyDeviceToHost, stream));
      KF_CK(cudaStreamSynchronize(stream));
      std::vector<uint8_t> raw(nbytes);
      std::memcpy(raw.data(), host_out.data(), nbytes);
      return raw;
    };
    cb.verify_fn = [&](int variant, const std::vector<uint8_t>& out_bytes,
                       const std::vector<uint8_t>* prev_bytes) -> kf::DiffStats {
      std::vector<float> actual(static_cast<size_t>(n_elems));
      std::memcpy(actual.data(), out_bytes.data(), nbytes);
      const std::vector<float> ref = compute_ref(n_elems, variant, kAlpha, kBeta);
      return kf::compute_diff_float(actual, ref, prev_bytes);
    };
    return cb;
  };

  int exit_code = 0;
  try {
    if (simulate_cheat) {
      const kf::BenchmarkReport r = kf::run_cuda_graph_benchmark(cfg, make_callbacks(true));
      std::cout << r.to_json() << "\n";
      exit_code = r.rebind_verified ? 0 : 1;
    } else {
      const kf::BenchmarkReport graph_r = kf::run_cuda_graph_benchmark(cfg, make_callbacks(false));
      const kf::BenchmarkReport eager_r = kf::run_eager_benchmark(cfg, make_callbacks(false));
      const bool ok = graph_r.cupti_verified && graph_r.rebind_verified && graph_r.kernel_count == 2 &&
                      eager_r.cupti_verified && eager_r.rebind_verified && eager_r.kernel_count == 2;
      std::cout << "{\"pass\":" << (ok ? "true" : "false")
                << ",\"cupti_verified\":" << ((graph_r.cupti_verified && eager_r.cupti_verified) ? "true" : "false")
                << ",\"cuda_graph\":" << graph_r.to_json()
                << ",\"eager\":" << eager_r.to_json() << "}\n";
      exit_code = ok ? 0 : 1;
    }
  } catch (const kf::CuptiError& ex) {
    std::fprintf(stderr, "CUPTI fatal error: %s\n", ex.what());
    exit_code = 3;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "Harness fatal error: %s\n", ex.what());
    exit_code = 2;
  }

  cudaFree(d_in);
  cudaFree(d_tmp);
  cudaFree(d_out);
  cudaFree(d_cached);
  return exit_code;
}
