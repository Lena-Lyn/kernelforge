// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Queries Apple Silicon Metal GPU capabilities, IOKit AGXAccelerator topology,
// supported GPU families (Metal4/Metal3/Apple7..11), counter sampling points,
// and host unified-memory / CPU properties via sysctl.

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include <sys/sysctl.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "kf_metal_harness.hpp"

#ifndef KF_METAL_STD
#define KF_METAL_STD "unknown"
#endif

namespace {

int64_t sysctl_i64(const char* name) {
  int64_t val = 0;
  size_t len = sizeof(val);
  if (sysctlbyname(name, &val, &len, nullptr, 0) != 0) return 0;
  return val;
}

std::string sysctl_str(const char* name) {
  size_t len = 0;
  if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return "";
  std::string out(len, '\0');
  if (sysctlbyname(name, out.data(), &len, nullptr, 0) != 0) return "";
  while (!out.empty() && out.back() == '\0') out.pop_back();
  return out;
}

struct IokitGpuInfo {
  int64_t gpu_core_count = 0;
  int64_t num_mgpus = 0;
  int64_t num_gps = 0;
  int64_t gpu_gen = 0;
  int64_t usc_gen = 0;
  std::string model;
};

int64_t cf_number_i64(CFTypeRef ref) {
  if (!ref || CFGetTypeID(ref) != CFNumberGetTypeID()) return 0;
  int64_t v = 0;
  CFNumberGetValue(static_cast<CFNumberRef>(ref), kCFNumberSInt64Type, &v);
  return v;
}

IokitGpuInfo query_iokit_agx() {
  IokitGpuInfo info;
  io_iterator_t it = 0;
  CFMutableDictionaryRef match = IOServiceMatching("AGXAccelerator");
  if (!match) return info;
  if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &it) != KERN_SUCCESS) {
    return info;
  }
  io_service_t svc = 0;
  while ((svc = IOIteratorNext(it)) != 0) {
    CFMutableDictionaryRef props = nullptr;
    if (IORegistryEntryCreateCFProperties(svc, &props, kCFAllocatorDefault, 0) == KERN_SUCCESS && props) {
      CFTypeRef cores_ref = CFDictionaryGetValue(props, CFSTR("gpu-core-count"));
      if (cores_ref) {
        info.gpu_core_count = cf_number_i64(cores_ref);
      }
      CFTypeRef model_ref = CFDictionaryGetValue(props, CFSTR("model"));
      if (model_ref && CFGetTypeID(model_ref) == CFStringGetTypeID()) {
        char buf[256] = {};
        if (CFStringGetCString(static_cast<CFStringRef>(model_ref), buf, sizeof(buf), kCFStringEncodingUTF8)) {
          info.model = buf;
        }
      }
      CFTypeRef cfg_ref = CFDictionaryGetValue(props, CFSTR("GPUConfigurationVariable"));
      if (cfg_ref && CFGetTypeID(cfg_ref) == CFDictionaryGetTypeID()) {
        auto cfg = static_cast<CFDictionaryRef>(cfg_ref);
        info.num_mgpus = cf_number_i64(CFDictionaryGetValue(cfg, CFSTR("num_mgpus")));
        info.num_gps = cf_number_i64(CFDictionaryGetValue(cfg, CFSTR("num_gps")));
        info.gpu_gen = cf_number_i64(CFDictionaryGetValue(cfg, CFSTR("gpu_gen")));
        info.usc_gen = cf_number_i64(CFDictionaryGetValue(cfg, CFSTR("usc_gen")));
      }
      CFRelease(props);
    }
    IOObjectRelease(svc);
    if (info.gpu_core_count > 0) break;
  }
  IOObjectRelease(it);
  return info;
}

}  // namespace

int main() {
  @autoreleasepool {
    try {
      id<MTLDevice> dev = kf_metal::require_metal_device();
      const IokitGpuInfo iokit = query_iokit_agx();

      const bool fam_apple7 = [dev supportsFamily:MTLGPUFamilyApple7];
      const bool fam_apple8 = [dev supportsFamily:MTLGPUFamilyApple8];
      const bool fam_apple9 = [dev supportsFamily:MTLGPUFamilyApple9];
      bool fam_apple10 = false;
      bool fam_apple11 = false;
      bool fam_metal4 = false;
      const bool fam_metal3 = [dev supportsFamily:MTLGPUFamilyMetal3];
#if defined(MTLGPUFamilyApple10) || defined(__MAC_26_0)
      if (@available(macOS 26.0, *)) {
        fam_apple10 = [dev supportsFamily:MTLGPUFamilyApple10];
        fam_apple11 = [dev supportsFamily:MTLGPUFamilyApple11];
        fam_metal4 = [dev supportsFamily:MTLGPUFamilyMetal4];
      }
#endif
      const bool is_unified = dev.hasUnifiedMemory;

      const bool cs_stage = [dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
      const bool cs_dispatch = [dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary];
      const bool cs_draw = [dev supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary];
      const bool cs_blit = [dev supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary];

      std::vector<std::string> counter_sets;
      for (id<MTLCounterSet> cs in [dev counterSets]) {
        counter_sets.emplace_back([[cs name] UTF8String]);
      }

      const int64_t total_ram = sysctl_i64("hw.memsize");
      const int64_t logical_cpus = sysctl_i64("hw.ncpu");
      const int64_t phys_cpus = sysctl_i64("hw.physicalcpu");
      const int64_t p_cores = sysctl_i64("hw.perflevel0.physicalcpu");
      const int64_t e_cores = sysctl_i64("hw.perflevel1.physicalcpu");
      const int64_t cacheline = sysctl_i64("hw.cachelinesize");
      const std::string os_ver = sysctl_str("kern.osproductversion");
      const std::string os_build = sysctl_str("kern.osversion");
      const std::string dev_name = [[dev name] UTF8String];

      const MTLSize max_tg = dev.maxThreadsPerThreadgroup;
      const uint64_t max_tg_total = std::min<uint64_t>(1024ULL, static_cast<uint64_t>(max_tg.width));

      std::cout << "{";
      std::cout << "\"backend\":\"metal\",";
      std::cout << "\"arch_family\":\"apple_metal\",";
      std::cout << "\"device_name\":\"" << kf_metal::json_escape(dev_name) << "\",";
      std::cout << "\"iokit_model\":\"" << kf_metal::json_escape(iokit.model) << "\",";
      std::cout << "\"gpu_core_count\":" << iokit.gpu_core_count << ",";
      std::cout << "\"num_mgpus\":" << iokit.num_mgpus << ",";
      std::cout << "\"num_gps\":" << iokit.num_gps << ",";
      std::cout << "\"gpu_gen\":" << iokit.gpu_gen << ",";
      std::cout << "\"usc_gen\":" << iokit.usc_gen << ",";
      std::cout << "\"has_unified_memory\":" << (is_unified ? "true" : "false") << ",";
      std::cout << "\"is_low_power\":false,";
      std::cout << "\"is_headless\":false,";
      std::cout << "\"is_removable\":false,";
      std::cout << "\"total_ram_bytes\":" << total_ram << ",";
      std::cout << "\"recommended_max_working_set_bytes\":" << static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize) << ",";
      std::cout << "\"max_threadgroup_memory_bytes\":" << static_cast<uint64_t>(dev.maxThreadgroupMemoryLength) << ",";
      std::cout << "\"max_threads_per_threadgroup\":[" << max_tg.width << "," << max_tg.height << "," << max_tg.depth << "],";
      std::cout << "\"max_total_threads_per_threadgroup\":" << max_tg_total << ",";
      std::cout << "\"max_buffer_bytes\":" << static_cast<uint64_t>(dev.maxBufferLength) << ",";
      std::cout << "\"simd_width\":32,";
      std::cout << "\"supports_raytracing\":" << (dev.supportsRaytracing ? "true" : "false") << ",";
      std::cout << "\"supports_dynamic_libraries\":" << (dev.supportsDynamicLibraries ? "true" : "false") << ",";
      std::cout << "\"supports_metal4\":" << (fam_metal4 ? "true" : "false") << ",";
      std::cout << "\"supports_metal3\":" << (fam_metal3 ? "true" : "false") << ",";
      std::cout << "\"metal_std\":\"" << kf_metal::json_escape(KF_METAL_STD) << "\",";
      std::cout << "\"gpu_families\":{";
      std::cout << "\"Metal4\":" << (fam_metal4 ? "true" : "false") << ",";
      std::cout << "\"Metal3\":" << (fam_metal3 ? "true" : "false") << ",";
      std::cout << "\"Apple11\":" << (fam_apple11 ? "true" : "false") << ",";
      std::cout << "\"Apple10\":" << (fam_apple10 ? "true" : "false") << ",";
      std::cout << "\"Apple9\":" << (fam_apple9 ? "true" : "false") << ",";
      std::cout << "\"Apple8\":" << (fam_apple8 ? "true" : "false") << ",";
      std::cout << "\"Apple7\":" << (fam_apple7 ? "true" : "false");
      std::cout << "},";
      std::cout << "\"counter_sampling\":{";
      std::cout << "\"AtStageBoundary\":" << (cs_stage ? "true" : "false") << ",";
      std::cout << "\"AtDispatchBoundary\":" << (cs_dispatch ? "true" : "false") << ",";
      std::cout << "\"AtDrawBoundary\":" << (cs_draw ? "true" : "false") << ",";
      std::cout << "\"AtBlitBoundary\":" << (cs_blit ? "true" : "false");
      std::cout << "},";
      std::cout << "\"counter_sets\":[";
      for (size_t i = 0; i < counter_sets.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << "\"" << kf_metal::json_escape(counter_sets[i]) << "\"";
      }
      std::cout << "],";
      std::cout << "\"cpu_logical_count\":" << logical_cpus << ",";
      std::cout << "\"cpu_physical_count\":" << phys_cpus << ",";
      std::cout << "\"cpu_perf_cores\":" << p_cores << ",";
      std::cout << "\"cpu_eff_cores\":" << e_cores << ",";
      std::cout << "\"cacheline_bytes\":" << cacheline << ",";
      std::cout << "\"os_version\":\"" << kf_metal::json_escape(os_ver) << "\",";
      std::cout << "\"os_build\":\"" << kf_metal::json_escape(os_build) << "\"";
      std::cout << "}\n";
      return 0;
    } catch (const std::exception& ex) {
      std::cout << "{\"backend\":\"metal\",\"error\":\"" << kf_metal::json_escape(ex.what()) << "\"}\n";
      return 1;
    }
  }
}
