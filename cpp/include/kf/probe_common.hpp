// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Cross-OS probe helper utilities (JSON escaping, NVML/kernel clock query,
// dynamic shared-memory sizing, and portable PTX wrappers without TMEM/tcgen05).
// Portions adapted from NVlabs/kda skills/sm100-hardware/scripts/micro.cuh
// (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define KF_CK(expr)                                                                         \
  do {                                                                                      \
    const cudaError_t kf_err_ = (expr);                                                     \
    if (kf_err_ != cudaSuccess) {                                                           \
      std::fprintf(stderr, "CUDA error %s (%d) at %s:%d in %s\n",                           \
                   cudaGetErrorString(kf_err_), static_cast<int>(kf_err_), __FILE__,        \
                   __LINE__, #expr);                                                        \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

#define KF_DEVI __device__ __forceinline__

namespace kf {

inline std::string json_escape(const std::string& input) {
  std::string out;
  out.reserve(input.size() + 8);
  for (unsigned char c : input) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

inline std::string fmt_double(double v, int precision = 6) {
  if (!std::isfinite(v)) return "null";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*f", precision, v);
  return std::string(buf);
}

struct StatSummary {
  double median = 0.0;
  double mean = 0.0;
  double p95 = 0.0;
  double iqr = 0.0;
  double min_val = 0.0;
  double max_val = 0.0;
};

inline double percentile_sorted(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0.0;
  if (sorted.size() == 1) return sorted.front();
  const double idx = p * static_cast<double>(sorted.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  const double frac = idx - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline StatSummary compute_stats(std::vector<double> samples) {
  StatSummary s;
  if (samples.empty()) return s;
  std::sort(samples.begin(), samples.end());
  double sum = 0.0;
  for (double v : samples) sum += v;
  s.mean = sum / static_cast<double>(samples.size());
  s.min_val = samples.front();
  s.max_val = samples.back();
  s.median = percentile_sorted(samples, 0.50);
  s.p95 = percentile_sorted(samples, 0.95);
  s.iqr = percentile_sorted(samples, 0.75) - percentile_sorted(samples, 0.25);
  return s;
}

inline size_t align_down(size_t value, size_t alignment) {
  if (alignment == 0) return value;
  return (value / alignment) * alignment;
}

inline size_t safe_max_smem_bytes(int device = 0, double fraction = 0.90, size_t alignment = 1024) {
  int optin = 0;
  KF_CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  if (optin <= 0) {
    KF_CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlock, device));
  }
  const double capped = static_cast<double>(optin) * std::clamp(fraction, 0.1, 0.95);
  return align_down(static_cast<size_t>(capped), alignment);
}

inline size_t safe_vram_budget(size_t desired_bytes, double max_free_fraction, size_t alignment = 1024) {
  size_t free_bytes = 0, total_bytes = 0;
  KF_CK(cudaMemGetInfo(&free_bytes, &total_bytes));
  const size_t cap = align_down(static_cast<size_t>(static_cast<double>(free_bytes) * max_free_fraction), alignment);
  return align_down(std::min(desired_bytes, cap), alignment);
}

// ---------------------------------------------------------------------------
// Device PTX helpers (portable SM80+; no tcgen05/TMEM/cta_group::2)
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)
KF_DEVI uint64_t gtimer_ns() {
  uint64_t t = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

KF_DEVI uint32_t smid_u32() {
  uint32_t r = 0;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
  return r;
}

KF_DEVI uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

KF_DEVI bool elect_one() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t p = 0;
  asm volatile("{\n\t.reg .pred P;\n\telect.sync _|P, 0xffffffff;\n\tselp.b32 %0, 1, 0, P;\n}" : "=r"(p));
  return p != 0;
#else
  return (threadIdx.x & 31) == 0;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
KF_DEVI void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

KF_DEVI void fence_barrier_init_cluster() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

KF_DEVI void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

KF_DEVI void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}

KF_DEVI void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000; @!p bra W_%=; }"
      ::"r"(smem_u32(bar)), "r"(parity)
      : "memory");
}

KF_DEVI void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

KF_DEVI void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}

KF_DEVI uint32_t cluster_ctarank() {
  uint32_t r = 0;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

KF_DEVI uint32_t cluster_nctarank() {
  uint32_t r = 0;
  asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(r));
  return r;
}

KF_DEVI uint32_t mapa_shared_cluster(uint32_t addr, uint32_t rank) {
  uint32_t out = 0;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(addr), "r"(rank));
  return out;
}

KF_DEVI void cluster_sync_rel_acq() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
#endif

// ---------------------------------------------------------------------------
// Clock probing (NVML dynamic load + in-kernel SM clock measurement)
// Avoids deprecated/removed cudaDeviceProp::clockRate on CUDA 13.x.
// ---------------------------------------------------------------------------
__global__ void kf_clk_probe_kernel(double* out_mhz, long long spin_cycles) {
  const long long c0 = clock64();
  const uint64_t t0 = gtimer_ns();
  while (clock64() - c0 < spin_cycles) {
  }
  const long long c1 = clock64();
  const uint64_t t1 = gtimer_ns();
  if (threadIdx.x == 0 && blockIdx.x == 0 && t1 > t0) {
    *out_mhz = static_cast<double>(c1 - c0) * 1000.0 / static_cast<double>(t1 - t0);
  }
}

inline double measure_sm_clock_mhz(long long spin_cycles = 4000000LL) {
  double* d_mhz = nullptr;
  double h_mhz = 0.0;
  if (cudaMalloc(&d_mhz, sizeof(double)) != cudaSuccess) return 0.0;
  kf_clk_probe_kernel<<<1, 32>>>(d_mhz, spin_cycles);
  if (cudaMemcpy(&h_mhz, d_mhz, sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) {
    h_mhz = 0.0;
  }
  cudaFree(d_mhz);
  return std::isfinite(h_mhz) ? h_mhz : 0.0;
}
#else
inline double measure_sm_clock_mhz(long long /*spin_cycles*/ = 4000000LL) {
  return 0.0;
}
#endif

struct GpuClockInfo {
  double sm_clock_mhz = 0.0;
  double mem_clock_mhz = 0.0;
  double max_sm_clock_mhz = 0.0;
  double max_mem_clock_mhz = 0.0;
  bool from_nvml = false;
  bool from_kernel_probe = false;
};

inline GpuClockInfo query_gpu_clocks(int device = 0, bool allow_kernel_fallback = true) {
  GpuClockInfo info;

  // Dynamic NVML lookup (no hard link dependency on libnvidia-ml / nvml.lib)
  using nvmlDevice_t = struct nvmlDevice_st*;
  using nvmlReturn_t = int;
  constexpr nvmlReturn_t kNvmlSuccess = 0;
  constexpr int kNvmlClockSm = 1;
  constexpr int kNvmlClockMem = 2;

  using FnInit = nvmlReturn_t (*)();
  using FnShutdown = nvmlReturn_t (*)();
  using FnGetByPci = nvmlReturn_t (*)(const char*, nvmlDevice_t*);
  using FnGetByIdx = nvmlReturn_t (*)(unsigned int, nvmlDevice_t*);
  using FnGetClock = nvmlReturn_t (*)(nvmlDevice_t, int, unsigned int*);

  char pci_bus_id[64] = {};
  const bool have_pci = (cudaDeviceGetPCIBusId(pci_bus_id, static_cast<int>(sizeof(pci_bus_id)), device) == cudaSuccess);

#ifdef _WIN32
  HMODULE mod = LoadLibraryA("nvml.dll");
  auto load_sym = [&](const char* name) -> void* {
    return mod ? reinterpret_cast<void*>(GetProcAddress(mod, name)) : nullptr;
  };
  auto close_mod = [&]() {
    if (mod) FreeLibrary(mod);
  };
#else
  void* mod = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
  if (!mod) mod = dlopen("libnvidia-ml.so", RTLD_LAZY);
  auto load_sym = [&](const char* name) -> void* { return mod ? dlsym(mod, name) : nullptr; };
  auto close_mod = [&]() {
    if (mod) dlclose(mod);
  };
#endif

  if (mod) {
    auto fn_init = reinterpret_cast<FnInit>(load_sym("nvmlInit_v2"));
    auto fn_shutdown = reinterpret_cast<FnShutdown>(load_sym("nvmlShutdown"));
    auto fn_by_pci = reinterpret_cast<FnGetByPci>(load_sym("nvmlDeviceGetHandleByPciBusId_v2"));
    auto fn_by_idx = reinterpret_cast<FnGetByIdx>(load_sym("nvmlDeviceGetHandleByIndex_v2"));
    auto fn_clk = reinterpret_cast<FnGetClock>(load_sym("nvmlDeviceGetClockInfo"));
    auto fn_max_clk = reinterpret_cast<FnGetClock>(load_sym("nvmlDeviceGetMaxClockInfo"));

    if (fn_init && fn_shutdown && fn_clk && fn_init() == kNvmlSuccess) {
      nvmlDevice_t nv_dev = nullptr;
      nvmlReturn_t rc = -1;
      if (have_pci && fn_by_pci) {
        rc = fn_by_pci(pci_bus_id, &nv_dev);
      }
      if (rc != kNvmlSuccess && fn_by_idx) {
        rc = fn_by_idx(static_cast<unsigned int>(device), &nv_dev);
      }
      if (rc == kNvmlSuccess && nv_dev) {
        unsigned int sm = 0, mem = 0, max_sm = 0, max_mem = 0;
        if (fn_clk(nv_dev, kNvmlClockSm, &sm) == kNvmlSuccess && sm > 0) {
          info.sm_clock_mhz = static_cast<double>(sm);
          info.from_nvml = true;
        }
        if (fn_clk(nv_dev, kNvmlClockMem, &mem) == kNvmlSuccess && mem > 0) {
          info.mem_clock_mhz = static_cast<double>(mem);
          info.from_nvml = true;
        }
        if (fn_max_clk) {
          if (fn_max_clk(nv_dev, kNvmlClockSm, &max_sm) == kNvmlSuccess && max_sm > 0) {
            info.max_sm_clock_mhz = static_cast<double>(max_sm);
          }
          if (fn_max_clk(nv_dev, kNvmlClockMem, &max_mem) == kNvmlSuccess && max_mem > 0) {
            info.max_mem_clock_mhz = static_cast<double>(max_mem);
          }
        }
      }
      fn_shutdown();
    }
    close_mod();
  }

#if CUDART_VERSION < 13000
  if (info.sm_clock_mhz <= 0.0) {
    int khz = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, device) == cudaSuccess && khz > 0) {
      info.max_sm_clock_mhz = static_cast<double>(khz) / 1000.0;
      info.sm_clock_mhz = info.max_sm_clock_mhz;
    }
  }
  if (info.mem_clock_mhz <= 0.0) {
    int khz = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, device) == cudaSuccess && khz > 0) {
      info.max_mem_clock_mhz = static_cast<double>(khz) / 1000.0;
      info.mem_clock_mhz = info.max_mem_clock_mhz;
    }
  }
#endif

  if (allow_kernel_fallback && info.sm_clock_mhz <= 0.0) {
    const double probed = measure_sm_clock_mhz();
    if (probed > 0.0) {
      info.sm_clock_mhz = probed;
      info.from_kernel_probe = true;
    }
  }
  return info;
}

}  // namespace kf
