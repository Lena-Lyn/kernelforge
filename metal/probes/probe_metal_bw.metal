// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Unified Memory bandwidth sweep kernels: read / copy / triad across
// vector widths (float, float2, float4, uint4_unroll4, uint4_unroll8)
// and layout comparisons (coalesced grid-stride vs naive single-pass vs strided 256B).

#include <metal_stdlib>
using namespace metal;

struct BwParams {
  uint n_elem;      // Number of elements of the kernel's vector type
  uint repeats;     // Inner-loop repeats for small SLC-resident sizes
  uint stride;      // Stride multiplier for layout comparisons
  uint reserved;
};

inline void write_sink_f(device float* sink, float val, uint lid, uint tgid) {
  const float s = simd_sum(val);
  if (lid == 0u) {
    sink[tgid] = s;
  }
}

inline void write_sink_u(device uint* sink, uint val, uint lid, uint tgid) {
  const uint s = simd_xor(val);
  if (lid == 0u) {
    sink[tgid] = s;
  }
}

// --- READ ---
kernel void bw_read_f1(device const float* src [[buffer(0)]],
                       device float* sink [[buffer(1)]],
                       constant BwParams& p [[buffer(2)]],
                       uint gid [[thread_position_in_grid]],
                       uint grid [[threads_per_grid]],
                       uint lid [[thread_position_in_threadgroup]],
                       uint tgid [[threadgroup_position_in_grid]]) {
  float acc = 0.0f;
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < p.n_elem; i += grid) {
      acc += src[i];
    }
  }
  write_sink_f(sink, acc, lid, tgid);
}

kernel void bw_read_f2(device const float2* src [[buffer(0)]],
                       device float* sink [[buffer(1)]],
                       constant BwParams& p [[buffer(2)]],
                       uint gid [[thread_position_in_grid]],
                       uint grid [[threads_per_grid]],
                       uint lid [[thread_position_in_threadgroup]],
                       uint tgid [[threadgroup_position_in_grid]]) {
  float2 acc = float2(0.0f);
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < p.n_elem; i += grid) {
      acc += src[i];
    }
  }
  write_sink_f(sink, acc.x + acc.y, lid, tgid);
}

kernel void bw_read_f4(device const float4* src [[buffer(0)]],
                       device float* sink [[buffer(1)]],
                       constant BwParams& p [[buffer(2)]],
                       uint gid [[thread_position_in_grid]],
                       uint grid [[threads_per_grid]],
                       uint lid [[thread_position_in_threadgroup]],
                       uint tgid [[threadgroup_position_in_grid]]) {
  float4 acc = float4(0.0f);
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < p.n_elem; i += grid) {
      acc += src[i];
    }
  }
  write_sink_f(sink, acc.x + acc.y + acc.z + acc.w, lid, tgid);
}

kernel void bw_read_u4_u4(device const uint4* src [[buffer(0)]],
                          device uint* sink [[buffer(1)]],
                          constant BwParams& p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]],
                          uint grid [[threads_per_grid]],
                          uint lid [[thread_position_in_threadgroup]],
                          uint tgid [[threadgroup_position_in_grid]]) {
  uint4 a0 = uint4(0u), a1 = uint4(0u), a2 = uint4(0u), a3 = uint4(0u);
  const uint step = grid * 4u;
  for (uint r = 0; r < p.repeats; ++r) {
    uint i = gid;
    for (; i + 3u * grid < p.n_elem; i += step) {
      a0 ^= src[i];
      a1 ^= src[i + grid];
      a2 ^= src[i + 2u * grid];
      a3 ^= src[i + 3u * grid];
    }
    for (; i < p.n_elem; i += grid) {
      a0 ^= src[i];
    }
  }
  const uint4 combined = (a0 ^ a1) ^ (a2 ^ a3);
  write_sink_u(sink, combined.x ^ combined.y ^ combined.z ^ combined.w, lid, tgid);
}

kernel void bw_read_u4_u8(device const uint4* src [[buffer(0)]],
                          device uint* sink [[buffer(1)]],
                          constant BwParams& p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]],
                          uint grid [[threads_per_grid]],
                          uint lid [[thread_position_in_threadgroup]],
                          uint tgid [[threadgroup_position_in_grid]]) {
  uint4 a0 = uint4(0u), a1 = uint4(0u), a2 = uint4(0u), a3 = uint4(0u);
  uint4 a4 = uint4(0u), a5 = uint4(0u), a6 = uint4(0u), a7 = uint4(0u);
  const uint step = grid * 8u;
  for (uint r = 0; r < p.repeats; ++r) {
    uint i = gid;
    for (; i + 7u * grid < p.n_elem; i += step) {
      a0 ^= src[i];
      a1 ^= src[i + grid];
      a2 ^= src[i + 2u * grid];
      a3 ^= src[i + 3u * grid];
      a4 ^= src[i + 4u * grid];
      a5 ^= src[i + 5u * grid];
      a6 ^= src[i + 6u * grid];
      a7 ^= src[i + 7u * grid];
    }
    for (; i < p.n_elem; i += grid) {
      a0 ^= src[i];
    }
  }
  const uint4 c0 = (a0 ^ a1) ^ (a2 ^ a3);
  const uint4 c1 = (a4 ^ a5) ^ (a6 ^ a7);
  const uint4 combined = c0 ^ c1;
  write_sink_u(sink, combined.x ^ combined.y ^ combined.z ^ combined.w, lid, tgid);
}

// --- COPY ---
kernel void bw_copy_f1(device const float* src [[buffer(0)]],
                       device float* dst [[buffer(1)]],
                       constant BwParams& p [[buffer(2)]],
                       uint gid [[thread_position_in_grid]],
                       uint grid [[threads_per_grid]]) {
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < p.n_elem; i += grid) {
      dst[i] = src[i];
    }
  }
}

kernel void bw_copy_f2(device const float2* src [[buffer(0)]],
                       device float2* dst [[buffer(1)]],
                       constant BwParams& p [[buffer(2)]],
                       uint gid [[thread_position_in_grid]],
                       uint grid [[threads_per_grid]]) {
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < p.n_elem; i += grid) {
      dst[i] = src[i];
    }
  }
}

kernel void bw_copy_f4(device const float4* src [[buffer(0)]],
                       device float4* dst [[buffer(1)]],
                       constant BwParams& p [[buffer(2)]],
                       uint gid [[thread_position_in_grid]],
                       uint grid [[threads_per_grid]]) {
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < p.n_elem; i += grid) {
      dst[i] = src[i];
    }
  }
}

kernel void bw_copy_u4_u4(device const uint4* src [[buffer(0)]],
                          device uint4* dst [[buffer(1)]],
                          constant BwParams& p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]],
                          uint grid [[threads_per_grid]]) {
  const uint step = grid * 4u;
  for (uint r = 0; r < p.repeats; ++r) {
    uint i = gid;
    for (; i + 3u * grid < p.n_elem; i += step) {
      const uint4 v0 = src[i];
      const uint4 v1 = src[i + grid];
      const uint4 v2 = src[i + 2u * grid];
      const uint4 v3 = src[i + 3u * grid];
      dst[i] = v0;
      dst[i + grid] = v1;
      dst[i + 2u * grid] = v2;
      dst[i + 3u * grid] = v3;
    }
    for (; i < p.n_elem; i += grid) {
      dst[i] = src[i];
    }
  }
}

kernel void bw_copy_u4_u8(device const uint4* src [[buffer(0)]],
                          device uint4* dst [[buffer(1)]],
                          constant BwParams& p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]],
                          uint grid [[threads_per_grid]]) {
  const uint step = grid * 8u;
  for (uint r = 0; r < p.repeats; ++r) {
    uint i = gid;
    for (; i + 7u * grid < p.n_elem; i += step) {
      const uint4 v0 = src[i];
      const uint4 v1 = src[i + grid];
      const uint4 v2 = src[i + 2u * grid];
      const uint4 v3 = src[i + 3u * grid];
      const uint4 v4 = src[i + 4u * grid];
      const uint4 v5 = src[i + 5u * grid];
      const uint4 v6 = src[i + 6u * grid];
      const uint4 v7 = src[i + 7u * grid];
      dst[i] = v0;
      dst[i + grid] = v1;
      dst[i + 2u * grid] = v2;
      dst[i + 3u * grid] = v3;
      dst[i + 4u * grid] = v4;
      dst[i + 5u * grid] = v5;
      dst[i + 6u * grid] = v6;
      dst[i + 7u * grid] = v7;
    }
    for (; i < p.n_elem; i += grid) {
      dst[i] = src[i];
    }
  }
}

// --- TRIAD: c[i] = a[i] + s * b[i] ---
kernel void bw_triad_f1(device const float* a [[buffer(0)]],
                        device const float* b [[buffer(1)]],
                        device float* c [[buffer(2)]],
                        constant BwParams& p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]],
                        uint grid [[threads_per_grid]]) {
  const float s = 1.0001f;
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < p.n_elem; i += grid) {
      c[i] = a[i] + s * b[i];
    }
  }
}

kernel void bw_triad_f2(device const float2* a [[buffer(0)]],
                        device const float2* b [[buffer(1)]],
                        device float2* c [[buffer(2)]],
                        constant BwParams& p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]],
                        uint grid [[threads_per_grid]]) {
  const float s = 1.0001f;
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < p.n_elem; i += grid) {
      c[i] = a[i] + s * b[i];
    }
  }
}

kernel void bw_triad_f4(device const float4* a [[buffer(0)]],
                        device const float4* b [[buffer(1)]],
                        device float4* c [[buffer(2)]],
                        constant BwParams& p [[buffer(3)]],
                        uint gid [[thread_position_in_grid]],
                        uint grid [[threads_per_grid]]) {
  const float s = 1.0001f;
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < p.n_elem; i += grid) {
      c[i] = a[i] + s * b[i];
    }
  }
}

kernel void bw_triad_u4_u4(device const uint4* a [[buffer(0)]],
                           device const uint4* b [[buffer(1)]],
                           device uint4* c [[buffer(2)]],
                           constant BwParams& p [[buffer(3)]],
                           uint gid [[thread_position_in_grid]],
                           uint grid [[threads_per_grid]]) {
  const uint step = grid * 4u;
  for (uint r = 0; r < p.repeats; ++r) {
    uint i = gid;
    for (; i + 3u * grid < p.n_elem; i += step) {
      const uint4 v0 = a[i] + (b[i] * 3u);
      const uint4 v1 = a[i + grid] + (b[i + grid] * 3u);
      const uint4 v2 = a[i + 2u * grid] + (b[i + 2u * grid] * 3u);
      const uint4 v3 = a[i + 3u * grid] + (b[i + 3u * grid] * 3u);
      c[i] = v0;
      c[i + grid] = v1;
      c[i + 2u * grid] = v2;
      c[i + 3u * grid] = v3;
    }
    for (; i < p.n_elem; i += grid) {
      c[i] = a[i] + (b[i] * 3u);
    }
  }
}

kernel void bw_triad_u4_u8(device const uint4* a [[buffer(0)]],
                           device const uint4* b [[buffer(1)]],
                           device uint4* c [[buffer(2)]],
                           constant BwParams& p [[buffer(3)]],
                           uint gid [[thread_position_in_grid]],
                           uint grid [[threads_per_grid]]) {
  const uint step = grid * 8u;
  for (uint r = 0; r < p.repeats; ++r) {
    uint i = gid;
    for (; i + 7u * grid < p.n_elem; i += step) {
      const uint4 v0 = a[i] + (b[i] * 3u);
      const uint4 v1 = a[i + grid] + (b[i + grid] * 3u);
      const uint4 v2 = a[i + 2u * grid] + (b[i + 2u * grid] * 3u);
      const uint4 v3 = a[i + 3u * grid] + (b[i + 3u * grid] * 3u);
      const uint4 v4 = a[i + 4u * grid] + (b[i + 4u * grid] * 3u);
      const uint4 v5 = a[i + 5u * grid] + (b[i + 5u * grid] * 3u);
      const uint4 v6 = a[i + 6u * grid] + (b[i + 6u * grid] * 3u);
      const uint4 v7 = a[i + 7u * grid] + (b[i + 7u * grid] * 3u);
      c[i] = v0;
      c[i + grid] = v1;
      c[i + 2u * grid] = v2;
      c[i + 3u * grid] = v3;
      c[i + 4u * grid] = v4;
      c[i + 5u * grid] = v5;
      c[i + 6u * grid] = v6;
      c[i + 7u * grid] = v7;
    }
    for (; i < p.n_elem; i += grid) {
      c[i] = a[i] + (b[i] * 3u);
    }
  }
}

// --- Layout comparison kernels ---
// Naive single-pass: 1 float4 per thread (full buffer grid, no persistent stride loop).
kernel void bw_read_f4_single(device const float4* src [[buffer(0)]],
                              device float* sink [[buffer(1)]],
                              constant BwParams& p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]],
                              uint lid [[thread_position_in_threadgroup]],
                              uint tgid [[threadgroup_position_in_grid]]) {
  float4 acc = float4(0.0f);
  if (gid < p.n_elem) {
    acc = src[gid];
  }
  write_sink_f(sink, acc.x + acc.y + acc.z + acc.w, lid, tgid);
}

// Strided uncoalesced read (stride in float4 units, e.g. 16 = 256B separation across adjacent lanes).
kernel void bw_read_f4_strided(device const float4* src [[buffer(0)]],
                               device float* sink [[buffer(1)]],
                               constant BwParams& p [[buffer(2)]],
                               uint gid [[thread_position_in_grid]],
                               uint grid [[threads_per_grid]],
                               uint lid [[thread_position_in_threadgroup]],
                               uint tgid [[threadgroup_position_in_grid]]) {
  float4 acc = float4(0.0f);
  const uint n = p.n_elem;
  const uint stride = p.stride;
  const uint tiles = (n + stride - 1u) / stride;
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < n; i += grid) {
      // Permutation mapping adjacent threads to distinct stride-separated cache lines.
      const uint tile_idx = i % tiles;
      const uint offset_in_tile = i / tiles;
      const uint idx = tile_idx * stride + offset_in_tile;
      if (idx < n) {
        acc += src[idx];
      }
    }
  }
  write_sink_f(sink, acc.x + acc.y + acc.z + acc.w, lid, tgid);
}

// Threadgroup-tiled bank-friendly read (coalesced vector loads into contiguous order).
kernel void bw_copy_f4_single(device const float4* src [[buffer(0)]],
                              device float4* dst [[buffer(1)]],
                              constant BwParams& p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
  if (gid < p.n_elem) {
    dst[gid] = src[gid];
  }
}

kernel void bw_copy_f4_strided(device const float4* src [[buffer(0)]],
                               device float4* dst [[buffer(1)]],
                               constant BwParams& p [[buffer(2)]],
                               uint gid [[thread_position_in_grid]],
                               uint grid [[threads_per_grid]]) {
  const uint n = p.n_elem;
  const uint stride = p.stride;
  const uint tiles = (n + stride - 1u) / stride;
  for (uint r = 0; r < p.repeats; ++r) {
    for (uint i = gid; i < n; i += grid) {
      const uint tile_idx = i % tiles;
      const uint offset_in_tile = i / tiles;
      const uint idx = tile_idx * stride + offset_in_tile;
      if (idx < n) {
        dst[idx] = src[idx];
      }
    }
  }
}
