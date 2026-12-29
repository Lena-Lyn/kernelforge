// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Cluster barrier, remote mbarrier arrival, and GPU-scope atomic latency probe.
// Dynamically skips cluster sizes unsupported by the active GPU (e.g. SM120 vs SM100).
// Adapted from NVlabs/kda skills/sm100-hardware/scripts/cluster_sync_latency.{cu,py}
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__global__ void k_sync(int mode, unsigned long long* out, int* gcnt, int* gdata) {
  __shared__ __align__(8) unsigned long long mbar;
  __shared__ int data[64];
  __shared__ int flag;
  const int tid = threadIdx.x;
  const uint32_t rank = kf::cluster_ctarank();
  const uint32_t ncta = kf::cluster_nctarank();
  if (tid == 0) {
    if (ncta > 1) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                   ::"r"(kf::smem_u32(&mbar)), "r"(static_cast<int>(ncta) - 1));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    flag = 0;
  }
  kf::cluster_sync_rel_acq();
  const long long t0 = clock64();
  while (clock64() - t0 < 20000) {
  }
  __syncthreads();
  const unsigned long long ts = clock64();
  if (mode == 0) {
    if (rank != 0 && tid < 32) {
      asm volatile("st.shared::cluster.u32 [%0], %1;"
                   ::"r"(kf::mapa_shared_cluster(kf::smem_u32(&data[rank]), 0)), "r"(1) : "memory");
    }
    kf::cluster_sync_rel_acq();
  } else if (mode == 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  } else if (mode == 2) {
    if (rank != 0 && tid < 32) {
      asm volatile("st.shared::cluster.u32 [%0], %1;"
                   ::"r"(kf::mapa_shared_cluster(kf::smem_u32(&data[rank]), 0)), "r"(1) : "memory");
    }
    asm volatile("fence.acq_rel.cluster;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  } else if (mode == 3) {
    if (rank != 0) {
      if (tid == 0) {
        asm volatile("st.shared::cluster.u32 [%0], %1;"
                     ::"r"(kf::mapa_shared_cluster(kf::smem_u32(&data[rank]), 0)), "r"(1) : "memory");
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                     ::"r"(kf::mapa_shared_cluster(kf::smem_u32(&mbar), 0)) : "memory");
      }
    } else {
      uint32_t done = 0;
      while (!done) {
        asm volatile(
            "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\t"
            "selp.u32 %0, 1, 0, p;\n\t}"
            : "=r"(done) : "r"(kf::smem_u32(&mbar)), "r"(0) : "memory");
      }
    }
  } else if (mode == 4) {
    if (tid == 0) {
      int old = 0;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
                   : "=r"(old) : "l"(gcnt + (blockIdx.x / ncta)), "r"(1) : "memory");
      flag = old;
    }
    __syncthreads();
  } else if (mode == 5) {
    if (tid == 0) {
      gdata[blockIdx.x] = 1;
      __threadfence();
      flag = atomicAdd(gcnt + 4096 + (blockIdx.x / ncta), 1);
    }
    __syncthreads();
  } else if (mode == 6) {
    if (tid == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;"
                   ::"l"(gcnt + 8192 + (blockIdx.x / ncta)), "r"(1) : "memory");
    }
    __syncthreads();
  } else if (mode == 7) {
    if (tid == 0) {
      gdata[blockIdx.x] = 1;
      flag = atomicAdd(gcnt + 12288 + (blockIdx.x / ncta), 1);
    }
    __syncthreads();
  }
  const unsigned long long te = clock64();
  if (tid == 0) out[blockIdx.x] = te - ts;
  (void)flag;
}
#else
__global__ void k_sync(int, unsigned long long*, int*, int*) {}
#endif

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: cluster_sync_latency [--device D]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_CK(cudaSetDevice(device));
  cudaDeviceProp prop{};
  KF_CK(cudaGetDeviceProperties(&prop, device));

  if (prop.major < 9) {
    std::cout << "{\"probe\":\"cluster_sync_latency\",\"supported\":false,\"reason\":\"requires compute capability >= 9.0\",\"results\":[]}\n";
    return 0;
  }

  const int sms = prop.multiProcessorCount;
  const double sm_clock_mhz = kf::measure_sm_clock_mhz();
  cudaFuncSetAttribute(k_sync, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaGetLastError();

  int* d_cnt = nullptr;
  int* d_gdata = nullptr;
  KF_CK(cudaMalloc(&d_cnt, (1u << 16) * sizeof(int)));
  KF_CK(cudaMalloc(&d_gdata, (1u << 16) * sizeof(int)));

  cudaStream_t stream = nullptr;
  KF_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  const char* names[8] = {
      "cluster_bar_rel_acq", "cluster_bar_relaxed", "fence_cluster_bar_relaxed", "mbarrier_remote_arrive",
      "global_atom_acq_rel", "store_threadfence_atom", "red_release_fire", "store_atom_relaxed",
  };

  std::ostringstream os;
  os << "{\"probe\":\"cluster_sync_latency\",\"supported\":true,\"sm_count\":" << sms
     << ",\"sm_clock_mhz\":" << kf::fmt_double(sm_clock_mhz, 2)
     << ",\"results\":[";
  bool first = true;

  for (int cl : {16, 8, 4, 2, 1}) {
    cudaLaunchConfig_t qcfg = {};
    qcfg.gridDim = dim3(cl);
    qcfg.blockDim = dim3(256);
    qcfg.dynamicSmemBytes = 0;
    cudaLaunchAttribute qattr[1];
    qattr[0].id = cudaLaunchAttributeClusterDimension;
    qattr[0].val.clusterDim.x = cl;
    qattr[0].val.clusterDim.y = 1;
    qattr[0].val.clusterDim.z = 1;
    qcfg.attrs = qattr;
    qcfg.numAttrs = 1;

    int max_clusters = 0;
    const cudaError_t qerr = cudaOccupancyMaxActiveClusters(&max_clusters, k_sync, &qcfg);
    if (qerr != cudaSuccess || max_clusters <= 0) {
      cudaGetLastError();
      continue;
    }

    const int target_grid = std::max(cl, (sms / cl) * cl);
    const int grid = std::min(target_grid, max_clusters * cl);
    unsigned long long* d_out = nullptr;
    KF_CK(cudaMalloc(&d_out, static_cast<size_t>(grid) * sizeof(unsigned long long)));
    std::vector<unsigned long long> h_out(static_cast<size_t>(grid));

    for (int mode = 0; mode < 8; ++mode) {
      if (cl == 1 && mode < 4) continue;
      std::vector<double> meds, maxs;
      for (int it = 0; it < 5; ++it) {
        KF_CK(cudaMemsetAsync(d_cnt, 0, (1u << 16) * sizeof(int), stream));
        cudaLaunchConfig_t cfg = qcfg;
        cfg.gridDim = dim3(grid);
        cfg.stream = stream;
        const cudaError_t lerr = cudaLaunchKernelEx(&cfg, k_sync, mode, d_out, d_cnt, d_gdata);
        if (lerr != cudaSuccess) {
          cudaGetLastError();
          meds.clear();
          break;
        }
        KF_CK(cudaStreamSynchronize(stream));
        KF_CK(cudaMemcpy(h_out.data(), d_out, static_cast<size_t>(grid) * sizeof(unsigned long long),
                         cudaMemcpyDeviceToHost));
        std::vector<double> samples;
        const int step = (mode == 3) ? cl : 1;
        for (int idx = 0; idx < grid; idx += step) {
          samples.push_back(static_cast<double>(h_out[static_cast<size_t>(idx)]));
        }
        const kf::StatSummary st = kf::compute_stats(samples);
        meds.push_back(st.median);
        maxs.push_back(st.max_val);
      }
      if (meds.empty()) continue;
      if (!first) os << ",";
      first = false;
      os << "{\"cluster_size\":" << cl
         << ",\"grid\":" << grid
         << ",\"mechanism\":\"" << names[mode]
         << "\",\"median_cycles\":" << kf::fmt_double(kf::compute_stats(meds).median, 1)
         << ",\"max_cycles\":" << kf::fmt_double(kf::compute_stats(maxs).median, 1) << "}";
    }
    cudaFree(d_out);
  }

  os << "]}\n";
  KF_CK(cudaStreamDestroy(stream));
  cudaFree(d_cnt);
  cudaFree(d_gdata);
  std::cout << os.str();
  return 0;
}
