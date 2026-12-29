// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Per-launch overhead probe: eager vs CUDA graph, plain vs pre-queued blocker,
// comparing CUDA-event time against in-kernel %globaltimer period.
// Adapted from NVlabs/kda skills/sm100-hardware/scripts/launch_cost.cu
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

constexpr int kLaunches = 200;

__global__ void spin_ts_kernel(unsigned long long* ts, int* ctr, long long cycles) {
  const uint64_t t0 = kf::gtimer_ns();
  const long long c0 = clock64();
  while (clock64() - c0 < cycles) {
  }
  const uint64_t t1 = kf::gtimer_ns();
  if (threadIdx.x == 0) {
    const int s = atomicAdd(ctr, 1) % kLaunches;
    ts[2 * s] = static_cast<unsigned long long>(t0);
    ts[2 * s + 1] = static_cast<unsigned long long>(t1);
  }
}

__global__ void blocker_kernel(long long cycles) {
  const long long c0 = clock64();
  while (clock64() - c0 < cycles) {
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
      std::printf("Usage: launch_cost [--device D]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_CK(cudaSetDevice(device));
  const double mhz = kf::measure_sm_clock_mhz();
  unsigned long long* d_ts = nullptr;
  int* d_ctr = nullptr;
  KF_CK(cudaMalloc(&d_ts, static_cast<size_t>(2 * kLaunches) * sizeof(unsigned long long)));
  KF_CK(cudaMalloc(&d_ctr, sizeof(int)));

  cudaStream_t stream = nullptr;
  KF_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  KF_CK(cudaEventCreate(&e0));
  KF_CK(cudaEventCreate(&e1));

  const long long blk_cycles = static_cast<long long>(50e-3 * std::max(mhz, 1000.0) * 1e6);
  std::ostringstream os;
  os << "{\"probe\":\"launch_cost\",\"supported\":true,\"launches_per_batch\":" << kLaunches
     << ",\"sm_clock_mhz\":" << kf::fmt_double(mhz, 2)
     << ",\"results\":[";
  bool first = true;

  for (long long cyc : {0LL, 20000LL}) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    KF_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < kLaunches; ++i) {
      spin_ts_kernel<<<1, 32, 0, stream>>>(d_ts, d_ctr, cyc);
    }
    KF_CK(cudaStreamEndCapture(stream, &graph));
    KF_CK(cudaGraphInstantiate(&graph_exec, graph, 0));

    for (int is_graph = 0; is_graph <= 1; ++is_graph) {
      for (int use_blk = 0; use_blk <= 1; ++use_blk) {
        std::vector<double> ev_us, gpu_us, dur_us;
        std::vector<unsigned long long> h_ts(static_cast<size_t>(2 * kLaunches));
        for (int r = 0; r < 7; ++r) {
          KF_CK(cudaMemset(d_ctr, 0, sizeof(int)));
          KF_CK(cudaDeviceSynchronize());
          if (use_blk) blocker_kernel<<<1, 1, 0, stream>>>(blk_cycles);
          KF_CK(cudaEventRecord(e0, stream));
          if (is_graph) {
            KF_CK(cudaGraphLaunch(graph_exec, stream));
          } else {
            for (int i = 0; i < kLaunches; ++i) {
              spin_ts_kernel<<<1, 32, 0, stream>>>(d_ts, d_ctr, cyc);
            }
          }
          KF_CK(cudaEventRecord(e1, stream));
          KF_CK(cudaEventSynchronize(e1));
          float ms = 0.0f;
          KF_CK(cudaEventElapsedTime(&ms, e0, e1));
          KF_CK(cudaMemcpy(h_ts.data(), d_ts, h_ts.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));

          unsigned long long tmin = ~0ULL;
          unsigned long long tmax = 0ULL;
          double sum_dur = 0.0;
          for (int i = 0; i < kLaunches; ++i) {
            const unsigned long long s = h_ts[static_cast<size_t>(2 * i)];
            const unsigned long long e = h_ts[static_cast<size_t>(2 * i + 1)];
            tmin = std::min(tmin, s);
            tmax = std::max(tmax, e);
            sum_dur += (e >= s) ? static_cast<double>(e - s) : 0.0;
          }
          ev_us.push_back(static_cast<double>(ms) * 1e3 / kLaunches);
          gpu_us.push_back((tmax >= tmin ? static_cast<double>(tmax - tmin) : 0.0) * 1e-3 / kLaunches);
          dur_us.push_back(sum_dur * 1e-3 / kLaunches);
        }

        const kf::StatSummary sa = kf::compute_stats(ev_us);
        const kf::StatSummary sb = kf::compute_stats(gpu_us);
        const kf::StatSummary sc = kf::compute_stats(dur_us);

        if (!first) os << ",";
        first = false;
        os << "{\"spin_cycles\":" << cyc
           << ",\"mode\":\"" << (is_graph ? "graph" : "eager") << "\""
           << ",\"blocker\":" << (use_blk ? "true" : "false")
           << ",\"events_median_us\":" << kf::fmt_double(sa.median, 3)
           << ",\"events_min_us\":" << kf::fmt_double(sa.min_val, 3)
           << ",\"events_max_us\":" << kf::fmt_double(sa.max_val, 3)
           << ",\"gpu_period_median_us\":" << kf::fmt_double(sb.median, 3)
           << ",\"gpu_period_min_us\":" << kf::fmt_double(sb.min_val, 3)
           << ",\"gpu_period_max_us\":" << kf::fmt_double(sb.max_val, 3)
           << ",\"in_kernel_median_us\":" << kf::fmt_double(sc.median, 3) << "}";
      }
    }

    KF_CK(cudaGraphExecDestroy(graph_exec));
    KF_CK(cudaGraphDestroy(graph));
  }

  os << "]}\n";
  KF_CK(cudaEventDestroy(e0));
  KF_CK(cudaEventDestroy(e1));
  KF_CK(cudaStreamDestroy(stream));
  cudaFree(d_ts);
  cudaFree(d_ctr);
  std::cout << os.str();
  return 0;
}
