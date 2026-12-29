// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// AMD ROCm / HIP device capability probe.
// Queries hipGetDeviceProperties, classifies CDNA3/CDNA4/RDNA3/RDNA4/Strix Halo APU,
// detects unified-memory APUs (integrated flag), MFMA vs WMMA availability,
// wavefront size (Wave64 vs Wave32), LDS, L2, and theoretical peak bandwidth.

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

#include <hip/hip_runtime.h>

#include "kf_hip_harness.hpp"

namespace {

std::string strip_gfx_features(const std::string& gcn_arch_name) {
  const size_t colon = gcn_arch_name.find(':');
  return (colon == std::string::npos) ? gcn_arch_name : gcn_arch_name.substr(0, colon);
}

struct ArchClassification {
  std::string arch_family;
  bool has_mfma = false;
  bool has_wmma = false;
  bool is_apu_unified = false;
};

ArchClassification classify_arch(const std::string& gfx, int integrated) {
  ArchClassification c;
  c.is_apu_unified = (integrated != 0);
  if (gfx.rfind("gfx950", 0) == 0 || gfx.rfind("gfx95", 0) == 0) {
    c.arch_family = "cdna4";
    c.has_mfma = true;
  } else if (gfx.rfind("gfx942", 0) == 0 || gfx.rfind("gfx94", 0) == 0) {
    c.arch_family = "cdna3";
    c.has_mfma = true;
  } else if (gfx.rfind("gfx90a", 0) == 0 || gfx.rfind("gfx908", 0) == 0) {
    c.arch_family = "cdna2";
    c.has_mfma = true;
  } else if (gfx.rfind("gfx1151", 0) == 0 || gfx.rfind("gfx1150", 0) == 0 || gfx.rfind("gfx115", 0) == 0) {
    c.arch_family = "rdna3_5_apu";
    c.has_wmma = true;
    c.is_apu_unified = true;
  } else if (gfx.rfind("gfx120", 0) == 0 || gfx.rfind("gfx12", 0) == 0) {
    c.arch_family = "rdna4";
    c.has_wmma = true;
  } else if (gfx.rfind("gfx110", 0) == 0 || gfx.rfind("gfx11", 0) == 0) {
    c.arch_family = "rdna3";
    c.has_wmma = true;
  } else {
    c.arch_family = "rocm_generic";
  }
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: probe_hip_caps [--device D]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_HIP_CK(hipSetDevice(device));

  hipDeviceProp_t prop{};
  KF_HIP_CK(hipGetDeviceProperties(&prop, device));

  int rt_ver = 0;
  int drv_ver = 0;
  KF_HIP_CK(hipRuntimeGetVersion(&rt_ver));
  KF_HIP_CK(hipDriverGetVersion(&drv_ver));

  const std::string full_gcn = prop.gcnArchName;
  const std::string gfx = strip_gfx_features(full_gcn);
  const ArchClassification cls = classify_arch(gfx, prop.integrated);

  const double gfx_clock_mhz = (prop.clockRate > 0) ? (static_cast<double>(prop.clockRate) / 1000.0) : 0.0;
  const double mem_clock_mhz = (prop.memoryClockRate > 0) ? (static_cast<double>(prop.memoryClockRate) / 1000.0) : 0.0;
  const double peak_mem_bw_gb_s =
      (mem_clock_mhz > 0.0 && prop.memoryBusWidth > 0)
          ? (2.0 * (mem_clock_mhz * 1e6) * (static_cast<double>(prop.memoryBusWidth) / 8.0) / 1e9)
          : 0.0;

  std::ostringstream out;
  out << "{";
  out << "\"backend\":\"rocm\",";
  out << "\"device_index\":" << device << ",";
  out << "\"device_name\":\"" << kf::json_escape(prop.name) << "\",";
  out << "\"gcn_arch_name\":\"" << kf::json_escape(full_gcn) << "\",";
  out << "\"gfx_arch\":\"" << kf::json_escape(gfx) << "\",";
  out << "\"arch_family\":\"" << kf::json_escape(cls.arch_family) << "\",";
  out << "\"cu_count\":" << prop.multiProcessorCount << ",";
  out << "\"warp_size\":" << prop.warpSize << ",";
  out << "\"lds_per_block_bytes\":" << prop.sharedMemPerBlock << ",";
  out << "\"l2_cache_bytes\":" << prop.l2CacheSize << ",";
  out << "\"regs_per_block\":" << prop.regsPerBlock << ",";
  out << "\"max_threads_per_block\":" << prop.maxThreadsPerBlock << ",";
  out << "\"max_threads_per_cu\":" << prop.maxThreadsPerMultiProcessor << ",";
  out << "\"mem_bus_width_bits\":" << prop.memoryBusWidth << ",";
  out << "\"mem_total_bytes\":" << static_cast<unsigned long long>(prop.totalGlobalMem) << ",";
  out << "\"gfx_clock_mhz\":" << kf::fmt_double(gfx_clock_mhz, 2) << ",";
  out << "\"mem_clock_mhz\":" << kf::fmt_double(mem_clock_mhz, 2) << ",";
  out << "\"peak_mem_bw_gb_s\":" << kf::fmt_double(peak_mem_bw_gb_s, 2) << ",";
  out << "\"managed_memory\":" << (prop.managedMemory != 0 ? "true" : "false") << ",";
  out << "\"integrated\":" << (prop.integrated != 0 ? "true" : "false") << ",";
  out << "\"is_unified_memory_apu\":" << (cls.is_apu_unified ? "true" : "false") << ",";
  out << "\"has_mfma\":" << (cls.has_mfma ? "true" : "false") << ",";
  out << "\"has_wmma\":" << (cls.has_wmma ? "true" : "false") << ",";
  out << "\"hip_runtime_version\":" << rt_ver << ",";
  out << "\"hip_driver_version\":" << drv_ver;
  out << "}\n";

  std::cout << out.str();
  return 0;
}
