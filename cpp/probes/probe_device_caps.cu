// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Multi-architecture CUDA device capability probe.
// Emits canonical structured JSON describing compute capability, SM/SMEM/L2
// limits, clocks (via NVML / in-kernel probe, compatible with CUDA 13.x),
// peak memory bandwidth, and ISA feature flags.

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

#include <cuda_runtime.h>

#include "kf/probe_common.hpp"

namespace {

std::string compute_arch_code(int major, int minor) {
  std::ostringstream os;
  os << major << minor;
  if (major >= 9) os << 'a';
  return os.str();
}

std::string compute_arch_family(int major, int minor) {
  std::ostringstream os;
  os << "sm" << major << minor;
  return os.str();
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: probe_device_caps [--device D]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_CK(cudaSetDevice(device));

  cudaDeviceProp prop{};
  KF_CK(cudaGetDeviceProperties(&prop, device));

  int rt_ver = 0;
  int drv_ver = 0;
  KF_CK(cudaRuntimeGetVersion(&rt_ver));
  KF_CK(cudaDriverGetVersion(&drv_ver));

  int smem_per_sm = 0;
  int smem_optin = 0;
  int regs_per_sm = 0;
  int max_threads_per_sm = 0;
  int bus_width_bits = 0;
  int coop_launch = 0;
  int cluster_launch = 0;

  KF_CK(cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
  KF_CK(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  KF_CK(cudaDeviceGetAttribute(&regs_per_sm, cudaDevAttrMaxRegistersPerMultiprocessor, device));
  KF_CK(cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device));
  KF_CK(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device));
  KF_CK(cudaDeviceGetAttribute(&coop_launch, cudaDevAttrCooperativeLaunch, device));
#ifdef cudaDevAttrClusterLaunch
  if (cudaDeviceGetAttribute(&cluster_launch, cudaDevAttrClusterLaunch, device) != cudaSuccess) {
    cudaGetLastError();
    cluster_launch = (prop.major >= 9) ? 1 : 0;
  }
#else
  cluster_launch = (prop.major >= 9) ? 1 : 0;
#endif

  const kf::GpuClockInfo clocks = kf::query_gpu_clocks(device, /*allow_kernel_fallback=*/true);
  const double effective_mem_mhz =
      (clocks.max_mem_clock_mhz > 0.0) ? clocks.max_mem_clock_mhz : clocks.mem_clock_mhz;
  const double peak_mem_bw_gb_s =
      (effective_mem_mhz > 0.0 && bus_width_bits > 0)
          ? (2.0 * (effective_mem_mhz * 1e6) * (static_cast<double>(bus_width_bits) / 8.0) / 1e9)
          : 0.0;

  const bool has_tmem = (prop.major == 10);
  const bool has_tcgen05 = (prop.major == 10);
  const bool has_wgmma = (prop.major == 9);
  const bool has_block_scaled_mma_sync = (prop.major == 12);

  std::ostringstream cc;
  cc << prop.major << "." << prop.minor;

  std::ostringstream out;
  out << "{";
  out << "\"device_index\":" << device << ",";
  out << "\"device_name\":\"" << kf::json_escape(prop.name) << "\",";
  out << "\"compute_cap\":\"" << cc.str() << "\",";
  out << "\"arch_code\":\"" << compute_arch_code(prop.major, prop.minor) << "\",";
  out << "\"arch_family\":\"" << compute_arch_family(prop.major, prop.minor) << "\",";
  out << "\"sm_count\":" << prop.multiProcessorCount << ",";
  out << "\"smem_per_sm_bytes\":" << smem_per_sm << ",";
  out << "\"smem_per_block_optin_bytes\":" << smem_optin << ",";
  out << "\"l2_cache_bytes\":" << prop.l2CacheSize << ",";
  out << "\"regs_per_sm\":" << regs_per_sm << ",";
  out << "\"max_threads_per_sm\":" << max_threads_per_sm << ",";
  out << "\"warp_size\":" << prop.warpSize << ",";
  out << "\"mem_bus_width_bits\":" << bus_width_bits << ",";
  out << "\"mem_total_bytes\":" << static_cast<unsigned long long>(prop.totalGlobalMem) << ",";
  out << "\"sm_clock_mhz\":" << kf::fmt_double(clocks.sm_clock_mhz, 2) << ",";
  out << "\"max_sm_clock_mhz\":" << kf::fmt_double(clocks.max_sm_clock_mhz, 2) << ",";
  out << "\"mem_clock_mhz\":" << kf::fmt_double(clocks.mem_clock_mhz, 2) << ",";
  out << "\"max_mem_clock_mhz\":" << kf::fmt_double(clocks.max_mem_clock_mhz, 2) << ",";
  out << "\"peak_mem_bw_gb_s\":" << kf::fmt_double(peak_mem_bw_gb_s, 2) << ",";
  out << "\"cooperative_launch\":" << (coop_launch ? "true" : "false") << ",";
  out << "\"cluster_launch\":" << (cluster_launch ? "true" : "false") << ",";
  out << "\"has_tmem\":" << (has_tmem ? "true" : "false") << ",";
  out << "\"has_tcgen05\":" << (has_tcgen05 ? "true" : "false") << ",";
  out << "\"has_wgmma\":" << (has_wgmma ? "true" : "false") << ",";
  out << "\"has_block_scaled_mma_sync\":" << (has_block_scaled_mma_sync ? "true" : "false") << ",";
  out << "\"cuda_runtime_version\":" << rt_ver << ",";
  out << "\"cuda_driver_version\":" << drv_ver << ",";
  out << "\"clock_source\":\""
      << (clocks.from_nvml ? "nvml" : (clocks.from_kernel_probe ? "kernel_probe" : "cuda_attr"))
      << "\"";
  out << "}\n";

  std::cout << out.str();
  return 0;
}
