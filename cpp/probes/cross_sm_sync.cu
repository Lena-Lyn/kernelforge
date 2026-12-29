// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Cross-SM flag ping-pong, software grid barrier, and publish-then-consume probe.
// Dynamically sizes dynamic shared memory to <= 90% of device opt-in limit
// (so 99 KB SM120 launches cleanly without exceeding limits).
// Adapted from NVlabs/kda skills/sm100-hardware/scripts/cross_sm_sync.cu
// (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>

#include "kf/probe_common.hpp"

namespace {

__device__ __forceinline__ unsigned ld_relaxed(const unsigned* p) {
  unsigned v = 0;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v = 0;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release(unsigned* p, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_relaxed(unsigned* p, unsigned v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_release(unsigned* p, unsigned v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__global__ void pingpong_kernel(unsigned* flag, int n, int peer, int mode, long long* out, unsigned* sm) {
  extern __shared__ char dummy[];
  if (threadIdx.x) return;
  if (blockIdx.x == 0) sm[0] = kf::smid_u32();
  if (blockIdx.x == peer) sm[1] = kf::smid_u32();
  if (blockIdx.x != 0 && blockIdx.x != peer) return;
  const bool me0 = (blockIdx.x == 0);
  const long long t0 = clock64();
  for (int i = 0; i < n; ++i) {
    const unsigned want = me0 ? static_cast<unsigned>(2 * i) : static_cast<unsigned>(2 * i + 1);
    if (mode == 0) {
      while (ld_relaxed(flag) != want) {
      }
      st_relaxed(flag, want + 1);
    } else {
      while (ld_acquire(flag) != want) {
      }
      st_release(flag, want + 1);
    }
  }
  const long long t1 = clock64();
  if (me0) out[0] = (t1 - t0) / n;
  (void)dummy;
}

__global__ void gbar_kernel(unsigned* cnt, int mode, unsigned long long* tarr,
                            unsigned long long* trel, unsigned* sm) {
  extern __shared__ char dummy[];
  if (threadIdx.x) return;
  const unsigned G = gridDim.x;
  sm[blockIdx.x] = kf::smid_u32();
  const unsigned base = ld_relaxed(cnt);
  const unsigned target = (base / G + 1u) * G;
  const uint64_t t = kf::gtimer_ns();
  while (kf::gtimer_ns() - t < 2000ULL) {
  }
  tarr[blockIdx.x] = static_cast<unsigned long long>(kf::gtimer_ns());
  if (mode == 0) {
    red_relaxed(cnt, 1u);
    while (ld_relaxed(cnt) < target) {
    }
  } else {
    red_release(cnt, 1u);
    while (ld_acquire(cnt) < target) {
    }
  }
  trel[blockIdx.x] = static_cast<unsigned long long>(kf::gtimer_ns());
  (void)dummy;
}

__global__ void publish_kernel(unsigned* cnt, unsigned* data, int words, int mode, unsigned epoch,
                               unsigned long long* tw, unsigned long long* tr, unsigned* sink) {
  extern __shared__ char dummy[];
  const unsigned G = gridDim.x;
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  __shared__ unsigned base_s;
  if (tid == 0) base_s = ld_relaxed(cnt);
  __syncthreads();
  const unsigned target = (base_s / G + 1u) * G;
  if (tid == 0) {
    const uint64_t t = kf::gtimer_ns();
    while (kf::gtimer_ns() - t < 2000ULL) {
    }
  }
  __syncthreads();
  if (tid == 0) tw[blockIdx.x] = static_cast<unsigned long long>(kf::gtimer_ns());
  unsigned* mine = data + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(words);
  if (mode == 0) {
    for (int i = tid; i < words; i += nt) mine[i] = blockIdx.x * 7u + static_cast<unsigned>(i);
    __syncthreads();
    if (tid == 0) {
      red_release(cnt, 1u);
      while (ld_acquire(cnt) < target) {
      }
    }
    __syncthreads();
    unsigned acc = 0;
    for (int i = tid; i < words * static_cast<int>(G); i += nt) acc += __ldcg(data + i);
    if (acc == 0xdeadbeefu) sink[0] = acc;
  } else {
    for (int i = tid; i < words; i += nt) {
      st_relaxed(mine + i, (epoch << 16) | ((blockIdx.x * 7u + static_cast<unsigned>(i)) & 0xffffu));
    }
    unsigned acc = 0;
    for (int i = tid; i < words * static_cast<int>(G); i += nt) {
      unsigned v = 0;
      do {
        v = ld_relaxed(data + i);
      } while ((v >> 16) != epoch);
      acc += v & 0xffffu;
    }
    if (acc == 0xdeadbeefu) sink[0] = acc;
    __syncthreads();
    if (tid == 0) red_relaxed(cnt, 1u);
  }
  __syncthreads();
  if (tid == 0) tr[blockIdx.x] = static_cast<unsigned long long>(kf::gtimer_ns());
  (void)dummy;
}

template <class... KArgs>
void launch_coop(void (*k)(KArgs...), int grid, int block, size_t smem, std::type_identity_t<KArgs>... args) {
  void* params[] = {const_cast<void*>(static_cast<const void*>(&args))...};
  KF_CK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(k), dim3(grid), dim3(block), params, smem, nullptr));
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: cross_sm_sync [--device D]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_CK(cudaSetDevice(device));
  cudaDeviceProp prop{};
  KF_CK(cudaGetDeviceProperties(&prop, device));
  int coop_ok = 0;
  KF_CK(cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, device));
  if (!coop_ok) {
    std::cout << "{\"probe\":\"cross_sm_sync\",\"supported\":false,\"reason\":\"cooperative launch unsupported\"}\n";
    return 0;
  }

  const int nsm = prop.multiProcessorCount;
  const size_t smem = kf::safe_max_smem_bytes(device, 0.90, 1024);
  KF_CK(cudaFuncSetAttribute(pingpong_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  KF_CK(cudaFuncSetAttribute(gbar_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  KF_CK(cudaFuncSetAttribute(publish_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));

  int per_sm_pp = 0, per_sm_gb = 0, per_sm_pub = 0;
  KF_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_pp, pingpong_kernel, 32, smem));
  KF_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_gb, gbar_kernel, 32, smem));
  KF_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_pub, publish_kernel, 256, smem));

  const int max_grid = nsm * std::min({per_sm_pp, per_sm_gb, per_sm_pub});
  if (max_grid < 2) {
    std::cout << "{\"probe\":\"cross_sm_sync\",\"supported\":false,\"reason\":\"fewer than 2 co-resident CTAs\"}\n";
    return 0;
  }

  const size_t data_bytes = kf::safe_vram_budget(64ull << 20, 0.25, 4096);
  unsigned *flag = nullptr, *sm = nullptr, *cnt = nullptr, *data = nullptr, *sink = nullptr;
  long long* out = nullptr;
  unsigned long long *ta = nullptr, *tr = nullptr;
  KF_CK(cudaMalloc(&flag, 4096));
  KF_CK(cudaMalloc(&sm, static_cast<size_t>(std::max(1024, max_grid)) * sizeof(unsigned)));
  KF_CK(cudaMalloc(&cnt, 4096));
  KF_CK(cudaMalloc(&out, 64));
  KF_CK(cudaMalloc(&ta, static_cast<size_t>(std::max(1024, max_grid)) * sizeof(unsigned long long)));
  KF_CK(cudaMalloc(&tr, static_cast<size_t>(std::max(1024, max_grid)) * sizeof(unsigned long long)));
  KF_CK(cudaMalloc(&sink, 64));
  KF_CK(cudaMalloc(&data, data_bytes));
  KF_CK(cudaMemset(data, 0, data_bytes));

  const int pp_grid = std::min(nsm, max_grid);
  std::vector<int> grid_sizes;
  if (nsm / 2 >= 2 && nsm / 2 <= max_grid) grid_sizes.push_back(std::min(132, nsm / 2));
  if (pp_grid >= 2 && (grid_sizes.empty() || grid_sizes.back() != pp_grid)) grid_sizes.push_back(pp_grid);

  std::ostringstream os;
  os << "{\"probe\":\"cross_sm_sync\",\"supported\":true,\"sm_count\":" << nsm
     << ",\"dynamic_smem_bytes\":" << smem
     << ",\"blocks_per_sm\":" << per_sm_pub
     << ",\"pingpong\":[";
  bool first_pp = true;
  for (int mode = 0; mode < 2; ++mode) {
    for (int peer : {1, 2, 8, 40, 76, 100, 151}) {
      if (peer >= pp_grid) continue;
      KF_CK(cudaMemset(flag, 0, sizeof(unsigned)));
      launch_coop(pingpong_kernel, pp_grid, 32, smem, flag, 2000, peer, mode, out, sm);
      KF_CK(cudaDeviceSynchronize());
      long long r = 0;
      unsigned s[2] = {0, 0};
      KF_CK(cudaMemcpy(&r, out, sizeof(long long), cudaMemcpyDeviceToHost));
      KF_CK(cudaMemcpy(s, sm, sizeof(s), cudaMemcpyDeviceToHost));
      if (!first_pp) os << ",";
      first_pp = false;
      os << "{\"mode\":\"" << (mode ? "rel_acq" : "relaxed")
         << "\",\"peer_block\":" << peer
         << ",\"sm0\":" << s[0] << ",\"sm1\":" << s[1]
         << ",\"round_trip_cycles\":" << r << "}";
    }
  }
  os << "],\"grid_barrier\":[";
  bool first_gb = true;
  for (int G : grid_sizes) {
    for (int mode = 0; mode < 2; ++mode) {
      KF_CK(cudaMemset(cnt, 0, sizeof(unsigned)));
      std::vector<double> lat;
      double last_first_rel = 0.0;
      std::vector<unsigned long long> a(static_cast<size_t>(G)), r(static_cast<size_t>(G));
      for (int it = 0; it < 20; ++it) {
        launch_coop(gbar_kernel, G, 32, smem, cnt, mode, ta, tr, sm);
        KF_CK(cudaDeviceSynchronize());
        KF_CK(cudaMemcpy(a.data(), ta, static_cast<size_t>(G) * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        KF_CK(cudaMemcpy(r.data(), tr, static_cast<size_t>(G) * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        const unsigned long long amax = *std::max_element(a.begin(), a.end());
        const unsigned long long rmax = *std::max_element(r.begin(), r.end());
        const unsigned long long rmin = *std::min_element(r.begin(), r.end());
        if (it >= 2) lat.push_back(static_cast<double>(rmax - amax));
        if (it == 19) last_first_rel = static_cast<double>(static_cast<long long>(rmin - amax));
      }
      const kf::StatSummary st = kf::compute_stats(lat);
      if (!first_gb) os << ",";
      first_gb = false;
      os << "{\"grid\":" << G
         << ",\"mode\":\"" << (mode ? "rel_acq" : "relaxed")
         << "\",\"median_ns\":" << kf::fmt_double(st.median, 1)
         << ",\"min_ns\":" << kf::fmt_double(st.min_val, 1)
         << ",\"first_release_ns\":" << kf::fmt_double(last_first_rel, 1) << "}";
    }
  }
  os << "],\"publish\":[";
  bool first_pub = true;
  for (int G : grid_sizes) {
    for (int words : {64, 512, 2048}) {
      if (static_cast<size_t>(G) * static_cast<size_t>(words) * sizeof(unsigned) > data_bytes) continue;
      for (int mode = 0; mode < 2; ++mode) {
        KF_CK(cudaMemset(cnt, 0, sizeof(unsigned)));
        KF_CK(cudaMemset(data, 0, data_bytes));
        std::vector<double> lat;
        std::vector<unsigned long long> a(static_cast<size_t>(G)), r(static_cast<size_t>(G));
        for (int it = 0; it < 20; ++it) {
          launch_coop(publish_kernel, G, 256, smem, cnt, data, words, mode, static_cast<unsigned>(it + 1), ta, tr, sink);
          KF_CK(cudaDeviceSynchronize());
          KF_CK(cudaMemcpy(a.data(), ta, static_cast<size_t>(G) * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
          KF_CK(cudaMemcpy(r.data(), tr, static_cast<size_t>(G) * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
          const unsigned long long amax = *std::max_element(a.begin(), a.end());
          const unsigned long long rmax = *std::max_element(r.begin(), r.end());
          if (it >= 2) lat.push_back(static_cast<double>(rmax - amax));
        }
        const kf::StatSummary st = kf::compute_stats(lat);
        if (!first_pub) os << ",";
        first_pub = false;
        os << "{\"grid\":" << G
           << ",\"words_per_cta\":" << words
           << ",\"total_kb\":" << kf::fmt_double(static_cast<double>(G) * words * 4.0 / 1024.0, 1)
           << ",\"mode\":\"" << (mode ? "tagged" : "flag")
           << "\",\"median_ns\":" << kf::fmt_double(st.median, 1)
           << ",\"min_ns\":" << kf::fmt_double(st.min_val, 1) << "}";
      }
    }
  }
  os << "]}\n";

  cudaFree(flag);
  cudaFree(sm);
  cudaFree(cnt);
  cudaFree(out);
  cudaFree(ta);
  cudaFree(tr);
  cudaFree(sink);
  cudaFree(data);
  std::cout << os.str();
  return 0;
}
