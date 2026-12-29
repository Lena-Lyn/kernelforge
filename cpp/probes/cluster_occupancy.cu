// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Cluster occupancy probe across sizes 1..16 and dynamic shared-memory tiers
// capped to <= 90% of device opt-in shared memory (never assumes 225 KB).
// Adapted from NVlabs/kda skills/sm100-hardware/scripts/cluster_occupancy.cu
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

__global__ void dummy_kernel(int* p) {
  if (p) p[blockIdx.x] = 1;
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: cluster_occupancy [--device D]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_CK(cudaSetDevice(device));
  cudaDeviceProp prop{};
  KF_CK(cudaGetDeviceProperties(&prop, device));

  const size_t max_smem = kf::safe_max_smem_bytes(device, 0.90, 1024);
  const bool supports_clusters = (prop.major >= 9);

  std::vector<size_t> smem_tiers = {0};
  if (49152 <= max_smem) smem_tiers.push_back(49152);
  if (max_smem > 0 && smem_tiers.back() != max_smem) smem_tiers.push_back(max_smem);

  std::ostringstream os;
  os << "{\"probe\":\"cluster_occupancy\",\"supported\":" << (supports_clusters ? "true" : "false")
     << ",\"device_name\":\"" << kf::json_escape(prop.name)
     << "\",\"sm_count\":" << prop.multiProcessorCount
     << ",\"smem_per_block_optin_bytes\":" << prop.sharedMemPerBlockOptin
     << ",\"l2_cache_bytes\":" << prop.l2CacheSize
     << ",\"results\":[";

  bool first = true;
  if (supports_clusters) {
    cudaFuncSetAttribute(dummy_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaGetLastError();

    for (size_t smem : smem_tiers) {
      KF_CK(cudaFuncSetAttribute(dummy_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem)));
      for (int S = 1; S <= 16; ++S) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(S * 64);
        cfg.blockDim = dim3(160);
        cfg.dynamicSmemBytes = smem;
        cudaLaunchAttribute a[1];
        a[0].id = cudaLaunchAttributeClusterDimension;
        a[0].val.clusterDim.x = S;
        a[0].val.clusterDim.y = 1;
        a[0].val.clusterDim.z = 1;
        cfg.attrs = a;
        cfg.numAttrs = 1;

        int n = 0;
        const cudaError_t e = cudaOccupancyMaxActiveClusters(&n, dummy_kernel, &cfg);
        const bool ok = (e == cudaSuccess && n > 0);
        const char* err_msg = (e == cudaSuccess) ? "" : cudaGetErrorString(e);
        if (e != cudaSuccess) cudaGetLastError();

        if (!first) os << ",";
        first = false;
        os << "{\"smem_bytes\":" << smem
           << ",\"cluster_size\":" << S
           << ",\"max_active_clusters\":" << (ok ? n : 0)
           << ",\"max_active_ctas\":" << (ok ? (n * S) : 0)
           << ",\"supported\":" << (ok ? "true" : "false")
           << ",\"error\":\"" << kf::json_escape(err_msg) << "\"}";
      }
    }
  }

  os << "]}\n";
  std::cout << os.str();
  return 0;
}
