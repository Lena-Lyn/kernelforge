// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Portable TMA bulk & 2-D tensor-map streaming bandwidth sweep with negative
// controls (wrong tile, swapped tiles, omitted tile).
// Dynamically caps per-CTA shared memory to <= 90% of device opt-in limit and
// buffer sizes to safe free-VRAM fractions so 99 KB SM120 never fails launch.
// Adapted from NVlabs/kda skills/sm100-hardware/scripts/tma_sweep.cu
// (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, Apache-2.0).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "kf/probe_common.hpp"

namespace {

constexpr int kRowBytes = 8192;

__host__ __device__ __forceinline__ uint32_t fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return h;
}

struct Ring {
  const char* src;
  uint32_t copy_bytes;
  int stages;
  uint32_t ntiles;
  int contig;
  int bug;
  int swz;
  uint32_t inner;
  uint32_t* errs;
  unsigned long long* tm;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
KF_DEVI void tensor_g2s(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      ::"r"(kf::smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y),
        "r"(kf::smem_u32(bar))
      : "memory");
}

KF_DEVI uint32_t word_at(bool tensor, uint32_t t, uint32_t copy_bytes, uint32_t o,
                         int swz, uint32_t inner) {
  if (!tensor) return static_cast<uint32_t>((static_cast<uint64_t>(t) * copy_bytes + o) / 4u);
  const uint32_t rows = copy_bytes / inner;
  const uint32_t tpr = static_cast<uint32_t>(kRowBytes) / inner;
  const uint32_t x = (t % tpr) * inner;
  const uint32_t y = (t / tpr) * rows;
  const uint32_t l = swz ? (o ^ (((o >> 7) & ((1u << swz) - 1u)) << 4)) : o;
  return static_cast<uint32_t>((static_cast<uint64_t>(y + l / inner) * kRowBytes + x + l % inner) / 4u);
}

template <bool TENSOR, bool READ, bool ELECT, bool CHECK>
__global__ void __launch_bounds__(160, 1) tma_ring_kernel(const CUtensorMap* tmap, Ring g) {
  extern __shared__ __align__(1024) char smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + static_cast<size_t>(g.stages) * g.copy_bytes);
  uint64_t* empty = full + g.stages;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  uint64_t t0 = 0;
  long long c0 = 0;
  if (threadIdx.x == 0) {
    t0 = kf::gtimer_ns();
    c0 = clock64();
    for (int s = 0; s < g.stages; ++s) {
      kf::mbar_init(&full[s], 1);
      kf::mbar_init(&empty[s], 4);
    }
    kf::fence_barrier_init_cluster();
  }
  __syncthreads();

  const uint32_t G = gridDim.x;
  uint32_t first = 0, step = 1, my = 0;
  if (g.contig) {
    const uint32_t per = (g.ntiles + G - 1u) / G;
    first = blockIdx.x * per;
    step = 1u;
    my = first < g.ntiles ? min(g.ntiles - first, per) : 0u;
  } else {
    first = blockIdx.x;
    step = G;
    my = (first < g.ntiles) ? ((g.ntiles - first + G - 1u) / G) : 0u;
  }
  if (CHECK && g.bug == 3 && blockIdx.x == 0 && my > 0u) --my;

  const uint32_t box_rows = g.copy_bytes / g.inner;
  const uint32_t tpr = static_cast<uint32_t>(kRowBytes) / g.inner;
  uint32_t acc = 0, bad = 0;

  if (warp == (READ ? 4 : 0)) {
    if (ELECT || lane == 0) {
      uint32_t s = 0, ph = 0, t = first;
      const char* src = g.src + static_cast<size_t>(first) * g.copy_bytes;
      const size_t gstep = static_cast<size_t>(step) * g.copy_bytes;
      uint32_t tx = first % tpr, ty = first / tpr;
      const uint32_t sx = step % tpr, sy = step / tpr;
      for (uint32_t j = 0; j < my; ++j) {
        if (j >= static_cast<uint32_t>(g.stages)) kf::mbar_wait(READ ? &empty[s] : &full[s], ph ^ 1u);
        uint32_t ts = t;
        const char* sp = src;
        if (CHECK && blockIdx.x == 0 && g.bug) {
          if (g.bug == 1 && j == 2) ts = t + step;
          if (g.bug == 2 && j < 2) ts = (j == 0) ? (t + step) : (t - step);
          sp = g.src + static_cast<size_t>(ts) * g.copy_bytes;
        }
        if (!ELECT || kf::elect_one()) {
          kf::mbar_arrive_expect_tx(&full[s], g.copy_bytes);
          char* dst = smem + static_cast<size_t>(s) * g.copy_bytes;
          if (TENSOR) {
            tensor_g2s(dst, tmap,
                       static_cast<int>(((CHECK && ts != t) ? ts % tpr : tx) * g.inner),
                       static_cast<int>(((CHECK && ts != t) ? ts / tpr : ty) * box_rows),
                       &full[s]);
          } else {
            kf::bulk_g2s(dst, sp, g.copy_bytes, &full[s]);
          }
        }
        if (ELECT) __syncwarp();
        t += step;
        src += gstep;
        tx += sx;
        ty += sy;
        if (tx >= tpr) {
          tx -= tpr;
          ++ty;
        }
        if (++s == static_cast<uint32_t>(g.stages)) {
          s = 0;
          ph ^= 1u;
        }
      }
      if (!READ) {
        const uint32_t start_j = (my > static_cast<uint32_t>(g.stages)) ? (my - static_cast<uint32_t>(g.stages)) : 0u;
        for (uint32_t j = start_j; j < my; ++j) {
          kf::mbar_wait(&full[j % static_cast<uint32_t>(g.stages)], (j / static_cast<uint32_t>(g.stages)) & 1u);
        }
      }
    }
  } else if (READ) {
    uint32_t s = 0, ph = 0, t = first;
    const uint32_t n16 = g.copy_bytes / 16u;
    for (uint32_t j = 0; j < my; ++j) {
      kf::mbar_wait(&full[s], ph);
      const uint4* p = reinterpret_cast<const uint4*>(smem + static_cast<size_t>(s) * g.copy_bytes);
      for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < n16; i += 128u) {
        const uint4 v = p[i];
        if (CHECK) {
          const uint32_t w = word_at(TENSOR, t, g.copy_bytes, i * 16u, g.swz, g.inner);
          bad += static_cast<uint32_t>(v.x != fmix32(w)) +
                 static_cast<uint32_t>(v.y != fmix32(w + 1u)) +
                 static_cast<uint32_t>(v.z != fmix32(w + 2u)) +
                 static_cast<uint32_t>(v.w != fmix32(w + 3u));
        } else {
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      }
      kf::fence_proxy_async_smem();
      __syncwarp();
      if (lane == 0) kf::mbar_arrive(&empty[s]);
      t += step;
      if (++s == static_cast<uint32_t>(g.stages)) {
        s = 0;
        ph ^= 1u;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint64_t t1 = kf::gtimer_ns();
    const long long c1 = clock64();
    atomicMin(&g.tm[0], static_cast<unsigned long long>(t0));
    atomicMax(&g.tm[1], static_cast<unsigned long long>(t1));
    if (blockIdx.x == 0) {
      g.tm[2] = static_cast<unsigned long long>(c1 - c0);
      g.tm[3] = static_cast<unsigned long long>(t1 - t0);
    }
    if (CHECK) atomicAdd(&g.errs[2], my);
  }
  if (CHECK && bad) atomicAdd(g.errs, bad);
  if (!CHECK && acc == 0x9e3779b9u) g.errs[1] = acc;
}
#else
template <bool TENSOR, bool READ, bool ELECT, bool CHECK>
__global__ void tma_ring_kernel(const CUtensorMap*, Ring) {}
#endif

__global__ void fill_kernel(uint32_t* p, size_t n) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    p[i] = fmix32(static_cast<uint32_t>(i));
  }
}

__global__ void flush_read_kernel(const uint4* p, size_t n, uint32_t* out) {
  uint32_t acc = 0;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    acc ^= p[i].x;
  }
  if (acc == 0x12345678u) out[1] = acc;
}

__global__ void reset_kernel(unsigned long long* tm, uint32_t* errs) {
  tm[0] = ~0ULL;
  tm[1] = 0ULL;
  errs[0] = 0u;
  errs[2] = 0u;
}

using EncodeTiledFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                   const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                   const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                   CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiledFn g_encode_tiled = nullptr;

CUtensorMap make_map(char* base, size_t bytes, uint32_t copy_bytes, int swz = 3, uint32_t inner = 128) {
  CUtensorMap m;
  std::memset(&m, 0, sizeof(m));
  cuuint64_t dims[2] = {static_cast<cuuint64_t>(kRowBytes), static_cast<cuuint64_t>(bytes / kRowBytes)};
  cuuint64_t strides[1] = {static_cast<cuuint64_t>(kRowBytes)};
  cuuint32_t box[2] = {inner, copy_bytes / inner};
  const CUtensorMapSwizzle sw[4] = {
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_SWIZZLE_32B,
      CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_SWIZZLE_128B,
  };
  cuuint32_t es[2] = {1, 1};
  const CUresult r = g_encode_tiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, sw[swz],
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuTensorMapEncodeTiled failed: %d (copy=%u inner=%u)\n",
                 static_cast<int>(r), copy_bytes, inner);
    std::exit(1);
  }
  return m;
}

using RingKernelFn = void (*)(const CUtensorMap*, Ring);

RingKernelFn pick_kernel(bool tensor, bool read, bool elect, bool check) {
  if (tensor) {
    if (check) return tma_ring_kernel<true, true, true, true>;
    if (read) return tma_ring_kernel<true, true, true, false>;
    return elect ? tma_ring_kernel<true, false, true, false> : tma_ring_kernel<true, false, false, false>;
  }
  if (check) return tma_ring_kernel<false, true, true, true>;
  if (read) return tma_ring_kernel<false, true, true, false>;
  return elect ? tma_ring_kernel<false, false, true, false> : tma_ring_kernel<false, false, false, false>;
}

struct Ctx {
  int nsm = 0;
  size_t max_smem = 0;
  char* src = nullptr;
  size_t src_bytes = 0;
  uint4* flush = nullptr;
  size_t flush_bytes = 0;
  uint32_t* errs = nullptr;
  unsigned long long* tm = nullptr;
  uint32_t* scratch = nullptr;
  CUtensorMap* d_tmap = nullptr;
};

double launch_one(Ctx& c, RingKernelFn k, const CUtensorMap& m, Ring g, int grid, bool read,
                  size_t smem, size_t bytes, double* mhz, uint32_t* errs) {
  KF_CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  KF_CK(cudaMemcpy(c.d_tmap, &m, sizeof(m), cudaMemcpyHostToDevice));
  if (c.flush_bytes > 0) {
    flush_read_kernel<<<c.nsm * 4, 512>>>(c.flush, c.flush_bytes / 16u, c.scratch);
  }
  reset_kernel<<<1, 1>>>(c.tm, c.errs);
  k<<<grid, read ? 160 : 32, smem>>>(c.d_tmap, g);
  KF_CK(cudaGetLastError());
  KF_CK(cudaDeviceSynchronize());
  unsigned long long tm[4] = {};
  KF_CK(cudaMemcpy(tm, c.tm, sizeof(tm), cudaMemcpyDeviceToHost));
  KF_CK(cudaMemcpy(errs, c.errs, 12, cudaMemcpyDeviceToHost));
  *mhz = (tm[3] > 0) ? (static_cast<double>(tm[2]) / static_cast<double>(tm[3]) * 1e3) : 0.0;
  return (tm[1] > tm[0]) ? (static_cast<double>(bytes) / static_cast<double>(tm[1] - tm[0]) / 1e3) : 0.0;
}

bool emit_run(std::ostringstream& os, bool& first, Ctx& c, const char* form, const char* cons,
              const char* order, const char* issue, int cps, uint32_t copy, uint32_t inflight,
              size_t bytes, int swz = 3, uint32_t inner = 128) {
  const int stages = static_cast<int>(inflight / static_cast<uint32_t>(cps) / copy);
  if (stages < 2) return true;
  const size_t smem = static_cast<size_t>(stages) * copy + 2u * static_cast<size_t>(stages) * sizeof(uint64_t);
  // Enforce <= 90% of device opt-in shared memory per CTA.
  if (smem > c.max_smem) return true;
  if (bytes > c.src_bytes || (bytes % copy) != 0 || (bytes % kRowBytes) != 0) return true;

  const bool tensor = (std::strcmp(form, "tensor") == 0);
  const bool rd = (std::strcmp(cons, "read") == 0);
  const bool el = (std::strcmp(issue, "elect") == 0);
  const int grid = c.nsm * cps;

  CUtensorMap m;
  std::memset(&m, 0, sizeof(m));
  if (tensor) m = make_map(c.src, bytes, copy, swz, inner);

  Ring g{c.src, copy, stages, static_cast<uint32_t>(bytes / copy),
         std::strcmp(order, "blk") == 0 ? 1 : 0, 0, swz, inner, c.errs, c.tm};
  double mhz = 0.0, x = 0.0;
  uint32_t errs[3] = {0, 0, 0};
  launch_one(c, pick_kernel(tensor, true, true, true), m, g, grid, true, smem, bytes, &x, errs);
  const uint32_t want_tiles = static_cast<uint32_t>(bytes / copy);
  const bool bad = (errs[0] != 0 || errs[2] != want_tiles);

  std::vector<double> tbs;
  for (int rep = 0; rep < 8; ++rep) {
    uint32_t e[3] = {0, 0, 0};
    const double tb = launch_one(c, pick_kernel(tensor, rd, el, false), m, g, grid, rd, smem, bytes, &x, e);
    if (rep == 0) continue;
    tbs.push_back(tb);
    mhz += x / 7.0;
  }
  const kf::StatSummary st = kf::compute_stats(tbs);
  static const char* swn[4] = {"none", "32B", "64B", "128B"};

  if (!first) os << ",";
  first = false;
  os << "{\"form\":\"" << form
     << "\",\"cons\":\"" << cons
     << "\",\"order\":\"" << order
     << "\",\"issue\":\"" << issue
     << "\",\"cps\":" << cps
     << ",\"copy_bytes\":" << copy
     << ",\"stages\":" << stages
     << ",\"inflight_bytes\":" << inflight
     << ",\"total_bytes\":" << bytes
     << ",\"smem_bytes\":" << smem
     << ",\"best_tb_s\":" << kf::fmt_double(st.max_val, 3)
     << ",\"med_tb_s\":" << kf::fmt_double(st.median, 3)
     << ",\"sm_clock_mhz\":" << kf::fmt_double(mhz, 1)
     << ",\"copies_per_us_per_sm\":" << kf::fmt_double(st.median * 1e6 / copy / c.nsm, 2)
     << ",\"check\":\"" << (bad ? "FAIL" : "PASS") << "\"";
  if (tensor) {
    os << ",\"box_bytes\":" << inner << ",\"swizzle\":\"" << swn[swz] << "\"";
  }
  os << "}";
  return !bad;
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  std::string part = "all";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--device" && i + 1 < argc) {
      device = std::atoi(argv[++i]);
    } else if (arg == "--part" && i + 1 < argc) {
      part = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      std::printf("Usage: tma_sweep [grid|issue|length|order|swizzle|all] [--device D]\n");
      return 0;
    } else if (!arg.empty() && arg[0] != '-') {
      part = arg;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }

  KF_CK(cudaSetDevice(device));
  cudaDeviceProp prop{};
  KF_CK(cudaGetDeviceProperties(&prop, device));

  if (prop.major < 9) {
    std::cout << "{\"probe\":\"tma_sweep\",\"supported\":false,\"reason\":\"requires compute capability >= 9.0\",\"controls\":[],\"results\":[]}\n";
    return 0;
  }

  cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
  KF_CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",
                                         reinterpret_cast<void**>(&g_encode_tiled),
                                         12000, cudaEnableDefault, &q));
#else
  KF_CK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",
                                reinterpret_cast<void**>(&g_encode_tiled),
                                cudaEnableDefault, &q));
#endif
  if (!g_encode_tiled) {
    std::cout << "{\"probe\":\"tma_sweep\",\"supported\":false,\"reason\":\"cuTensorMapEncodeTiled unavailable\"}\n";
    return 1;
  }

  Ctx c;
  c.nsm = prop.multiProcessorCount;
  c.max_smem = kf::safe_max_smem_bytes(device, 0.90, 1024);
  c.src_bytes = kf::safe_vram_budget(2ull << 30, 0.40, 16u * 1024u * 1024u);
  const size_t desired_flush = std::max<size_t>(static_cast<size_t>(prop.l2CacheSize) * 2u, 64ull << 20);
  c.flush_bytes = kf::safe_vram_budget(desired_flush, 0.15, 16u * 1024u * 1024u);

  if (c.src_bytes < (64ull << 20) || c.max_smem < 32768u) {
    std::cout << "{\"probe\":\"tma_sweep\",\"supported\":false,\"reason\":\"insufficient free VRAM or shared memory\"}\n";
    return 0;
  }

  KF_CK(cudaMalloc(&c.src, c.src_bytes));
  if (c.flush_bytes > 0) KF_CK(cudaMalloc(&c.flush, c.flush_bytes));
  KF_CK(cudaMalloc(&c.errs, 64));
  KF_CK(cudaMalloc(&c.tm, 64));
  KF_CK(cudaMalloc(&c.scratch, 64));
  KF_CK(cudaMalloc(&c.d_tmap, sizeof(CUtensorMap)));
  fill_kernel<<<c.nsm * 8, 512>>>(reinterpret_cast<uint32_t*>(c.src), c.src_bytes / 4u);
  if (c.flush_bytes > 0) KF_CK(cudaMemset(c.flush, 1, c.flush_bytes));
  KF_CK(cudaDeviceSynchronize());

  std::ostringstream os;
  os << "{\"probe\":\"tma_sweep\",\"supported\":true,\"sm_count\":" << c.nsm
     << ",\"max_smem_cap_bytes\":" << c.max_smem
     << ",\"src_bytes\":" << c.src_bytes
     << ",\"flush_bytes\":" << c.flush_bytes
     << ",\"controls\":[";

  bool all_controls_ok = true;
  bool first_ctrl = true;
  const size_t ctrl_bytes = std::min(c.src_bytes, static_cast<size_t>(256ull << 20));
  const uint32_t ctrl_copy = 16384u;
  const int ctrl_stages = std::max(2, std::min(4, static_cast<int>((c.max_smem - 256u) / ctrl_copy)));
  const size_t ctrl_smem = static_cast<size_t>(ctrl_stages) * ctrl_copy + 16u * static_cast<size_t>(ctrl_stages);

  for (const char* form : {"bulk", "tensor"}) {
    for (int bug : {1, 2, 3}) {
      const bool tensor = (std::strcmp(form, "tensor") == 0);
      CUtensorMap m;
      std::memset(&m, 0, sizeof(m));
      if (tensor) m = make_map(c.src, ctrl_bytes, ctrl_copy);
      Ring g{c.src, ctrl_copy, ctrl_stages, static_cast<uint32_t>(ctrl_bytes / ctrl_copy),
             0, bug, 3, 128, c.errs, c.tm};
      double x = 0.0;
      uint32_t errs[3] = {0, 0, 0};
      launch_one(c, pick_kernel(tensor, true, true, true), m, g, c.nsm, true, ctrl_smem, ctrl_bytes, &x, errs);
      const uint32_t want = static_cast<uint32_t>(ctrl_bytes / ctrl_copy);
      const bool caught = (errs[0] != 0 || errs[2] != want);
      all_controls_ok = all_controls_ok && caught;
      if (!first_ctrl) os << ",";
      first_ctrl = false;
      os << "{\"form\":\"" << form
         << "\",\"bug\":\"" << (bug == 1 ? "wrong_tile" : bug == 2 ? "swapped_tiles" : "omitted_tile")
         << "\",\"mismatched_words\":" << errs[0]
         << ",\"tiles_checked\":" << errs[2]
         << ",\"tiles_expected\":" << want
         << ",\"caught\":" << (caught ? "true" : "false") << "}";
    }
  }
  os << "],\"controls_ok\":" << (all_controls_ok ? "true" : "false") << ",\"results\":[";

  bool first_res = true;
  bool all_checks_ok = true;
  const uint32_t KB = 1024u;
  const size_t bench_bytes = std::min(c.src_bytes, static_cast<size_t>(2ull << 30));

  if (all_controls_ok) {
    if (part == "grid" || part == "all") {
      for (const char* form : {"bulk", "tensor"}) {
        for (const char* cons : {"none", "read"}) {
          for (uint32_t copy : {1 * KB, 2 * KB, 4 * KB, 8 * KB, 16 * KB, 32 * KB}) {
            for (uint32_t f : {16 * KB, 32 * KB, 64 * KB, 80 * KB, 96 * KB, 128 * KB, 192 * KB}) {
              if (f / copy >= 2) {
                all_checks_ok &= emit_run(os, first_res, c, form, cons, "ilv", "elect", 1, copy, f, bench_bytes);
              }
            }
          }
        }
      }
    }
    if (part == "issue" || part == "all") {
      const uint32_t inflight_cap = (c.max_smem >= 128 * KB + 256) ? (128 * KB) : (64 * KB);
      for (const char* form : {"bulk", "tensor"}) {
        for (uint32_t copy : {1 * KB, 2 * KB, 4 * KB, 8 * KB, 16 * KB}) {
          all_checks_ok &= emit_run(os, first_res, c, form, "none", "ilv", "lane0", 1, copy, inflight_cap, bench_bytes);
          for (int cps : {1, 2, 4}) {
            all_checks_ok &= emit_run(os, first_res, c, form, "none", "ilv", "elect", cps, copy, inflight_cap, bench_bytes);
          }
          for (int cps : {2, 4}) {
            all_checks_ok &= emit_run(os, first_res, c, form, "read", "ilv", "elect", cps, copy, inflight_cap, bench_bytes);
          }
        }
      }
    }
    if (part == "length" || part == "all") {
      const uint32_t inflight_cap = (c.max_smem >= 128 * KB + 256) ? (128 * KB) : (64 * KB);
      for (const char* form : {"bulk", "tensor"}) {
        for (size_t mb : {32, 128, 512, 2048}) {
          const size_t sz = mb << 20;
          if (sz <= c.src_bytes) {
            all_checks_ok &= emit_run(os, first_res, c, form, "read", "ilv", "elect", 1, 16 * KB, inflight_cap, sz);
          }
        }
      }
    }
    if (part == "order" || part == "all") {
      const uint32_t inflight_cap = (c.max_smem >= 128 * KB + 256) ? (128 * KB) : (64 * KB);
      for (const char* form : {"bulk", "tensor"}) {
        for (uint32_t copy : {4 * KB, 16 * KB}) {
          for (const char* order : {"ilv", "blk"}) {
            all_checks_ok &= emit_run(os, first_res, c, form, "read", order, "elect", 1, copy, inflight_cap, bench_bytes);
          }
        }
      }
    }
    if (part == "swizzle" || part == "all") {
      const uint32_t inflight_cap = (c.max_smem >= 128 * KB + 256) ? (128 * KB) : (64 * KB);
      const struct { int swz; uint32_t inner; } variants[] = {
          {0, 128}, {0, 64}, {0, 32}, {1, 32}, {2, 64}, {3, 128},
      };
      for (const char* cons : {"none", "read"}) {
        for (const char* order : {"ilv", "blk"}) {
          for (const auto& v : variants) {
            all_checks_ok &= emit_run(os, first_res, c, "tensor", cons, order, "elect",
                                      1, 8 * KB, inflight_cap, bench_bytes, v.swz, v.inner);
          }
        }
      }
    }
  }

  os << "]}\n";
  std::cout << os.str();

  cudaFree(c.src);
  if (c.flush) cudaFree(c.flush);
  cudaFree(c.errs);
  cudaFree(c.tm);
  cudaFree(c.scratch);
  cudaFree(c.d_tmap);
  if (!all_controls_ok) return 3;
  return all_checks_ok ? 0 : 2;
}
