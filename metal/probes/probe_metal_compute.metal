// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Compute microbenchmarks for Apple Silicon Metal 3.2/4.0:
//   - simdgroup_multiply_accumulate (FP16->FP16, FP16->FP32, BF16->FP32, FP32->FP32)
//   - Vectorized FMA reference (FP32 float4, FP16 half4)
//   - 32 KB threadgroup memory read/write bandwidth
//   - threadgroup_barrier latency
//   - Minimal kernel dispatch overhead

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct ComputeParams {
  uint iters;
  uint stride;
  uint reserved0;
  uint reserved1;
};

// --- simdgroup_multiply_accumulate FP16 -> FP16 ---
kernel void sg_mma_fp16_acc16(device const half* in_a [[buffer(0)]],
                              device const half* in_b [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant ComputeParams& p [[buffer(3)]],
                              uint sg_id [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  simdgroup_half8x8 a0, a1, b0, b1;
  simdgroup_load(a0, in_a, 8);
  simdgroup_load(a1, in_a + 64, 8);
  simdgroup_load(b0, in_b, 8);
  simdgroup_load(b1, in_b + 64, 8);

  simdgroup_half8x8 d0 = a0, d1 = a1, d2 = b0, d3 = b1;
  simdgroup_half8x8 d4 = a0, d5 = a1, d6 = b0, d7 = b1;

  for (uint i = 0; i < p.iters; ++i) {
    simdgroup_multiply_accumulate(d0, a0, b0, d0);
    simdgroup_multiply_accumulate(d1, a1, b0, d1);
    simdgroup_multiply_accumulate(d2, a0, b1, d2);
    simdgroup_multiply_accumulate(d3, a1, b1, d3);
    simdgroup_multiply_accumulate(d4, a0, b0, d4);
    simdgroup_multiply_accumulate(d5, a1, b1, d5);
    simdgroup_multiply_accumulate(d6, a1, b0, d6);
    simdgroup_multiply_accumulate(d7, a0, b1, d7);
  }

  threadgroup half scratch[16 * 64];
  const uint off = (sg_id & 15u) * 64u;
  simdgroup_store(d0, scratch + off, 8);
  simdgroup_store(d1, scratch + off, 8);
  simdgroup_store(d2, scratch + off, 8);
  simdgroup_store(d3, scratch + off, 8);
  simdgroup_store(d4, scratch + off, 8);
  simdgroup_store(d5, scratch + off, 8);
  simdgroup_store(d6, scratch + off, 8);
  simdgroup_store(d7, scratch + off, 8);
  // Accumulate distinct slices into output to guarantee all 8 chains stay live.
  threadgroup half s0[16 * 64];
  simdgroup_store(d0, s0 + off, 8);
  float v = float(s0[off + lane]) + float(scratch[off + lane]);
  const float acc = simd_sum(v);
  if (lane == 0u) {
    out[tgid * sgs_per_tg + sg_id] = acc;
  }
}

// --- simdgroup_multiply_accumulate FP16 -> FP32 ---
kernel void sg_mma_fp16_acc32(device const half* in_a [[buffer(0)]],
                              device const half* in_b [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant ComputeParams& p [[buffer(3)]],
                              uint sg_id [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  simdgroup_half8x8 a0, a1, b0, b1;
  simdgroup_load(a0, in_a, 8);
  simdgroup_load(a1, in_a + 64, 8);
  simdgroup_load(b0, in_b, 8);
  simdgroup_load(b1, in_b + 64, 8);

  simdgroup_float8x8 d0(0.1f), d1(0.2f), d2(0.3f), d3(0.4f);
  simdgroup_float8x8 d4(0.5f), d5(0.6f), d6(0.7f), d7(0.8f);

  for (uint i = 0; i < p.iters; ++i) {
    simdgroup_multiply_accumulate(d0, a0, b0, d0);
    simdgroup_multiply_accumulate(d1, a1, b0, d1);
    simdgroup_multiply_accumulate(d2, a0, b1, d2);
    simdgroup_multiply_accumulate(d3, a1, b1, d3);
    simdgroup_multiply_accumulate(d4, a0, b0, d4);
    simdgroup_multiply_accumulate(d5, a1, b1, d5);
    simdgroup_multiply_accumulate(d6, a1, b0, d6);
    simdgroup_multiply_accumulate(d7, a0, b1, d7);
  }

  threadgroup float scratch[16 * 64];
  const uint off = (sg_id & 15u) * 64u;
  simdgroup_store(d0, scratch + off, 8);
  float v = scratch[off + lane];
  simdgroup_store(d1, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d2, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d3, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d4, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d5, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d6, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d7, scratch + off, 8);
  v += scratch[off + lane];
  const float acc = simd_sum(v);
  if (lane == 0u) {
    out[tgid * sgs_per_tg + sg_id] = acc;
  }
}

// --- simdgroup_multiply_accumulate BF16 -> FP32 (Metal 3.1+ / Apple9+) ---
#if __METAL_VERSION__ >= 310
kernel void sg_mma_bf16_acc32(device const bfloat* in_a [[buffer(0)]],
                              device const bfloat* in_b [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant ComputeParams& p [[buffer(3)]],
                              uint sg_id [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  simdgroup_bfloat8x8 a0, a1, b0, b1;
  simdgroup_load(a0, in_a, 8);
  simdgroup_load(a1, in_a + 64, 8);
  simdgroup_load(b0, in_b, 8);
  simdgroup_load(b1, in_b + 64, 8);

  simdgroup_float8x8 d0(0.1f), d1(0.2f), d2(0.3f), d3(0.4f);
  simdgroup_float8x8 d4(0.5f), d5(0.6f), d6(0.7f), d7(0.8f);

  for (uint i = 0; i < p.iters; ++i) {
    simdgroup_multiply_accumulate(d0, a0, b0, d0);
    simdgroup_multiply_accumulate(d1, a1, b0, d1);
    simdgroup_multiply_accumulate(d2, a0, b1, d2);
    simdgroup_multiply_accumulate(d3, a1, b1, d3);
    simdgroup_multiply_accumulate(d4, a0, b0, d4);
    simdgroup_multiply_accumulate(d5, a1, b1, d5);
    simdgroup_multiply_accumulate(d6, a1, b0, d6);
    simdgroup_multiply_accumulate(d7, a0, b1, d7);
  }

  threadgroup float scratch[16 * 64];
  const uint off = (sg_id & 15u) * 64u;
  simdgroup_store(d0, scratch + off, 8);
  float v = scratch[off + lane];
  simdgroup_store(d1, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d2, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d3, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d4, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d5, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d6, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d7, scratch + off, 8);
  v += scratch[off + lane];
  const float acc = simd_sum(v);
  if (lane == 0u) {
    out[tgid * sgs_per_tg + sg_id] = acc;
  }
}
#endif

// --- simdgroup_multiply_accumulate FP32 -> FP32 ---
kernel void sg_mma_fp32_acc32(device const float* in_a [[buffer(0)]],
                              device const float* in_b [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant ComputeParams& p [[buffer(3)]],
                              uint sg_id [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint tgid [[threadgroup_position_in_grid]],
                              uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  simdgroup_float8x8 a0, a1, b0, b1;
  simdgroup_load(a0, in_a, 8);
  simdgroup_load(a1, in_a + 64, 8);
  simdgroup_load(b0, in_b, 8);
  simdgroup_load(b1, in_b + 64, 8);

  simdgroup_float8x8 d0(0.1f), d1(0.2f), d2(0.3f), d3(0.4f);
  simdgroup_float8x8 d4(0.5f), d5(0.6f), d6(0.7f), d7(0.8f);

  for (uint i = 0; i < p.iters; ++i) {
    simdgroup_multiply_accumulate(d0, a0, b0, d0);
    simdgroup_multiply_accumulate(d1, a1, b0, d1);
    simdgroup_multiply_accumulate(d2, a0, b1, d2);
    simdgroup_multiply_accumulate(d3, a1, b1, d3);
    simdgroup_multiply_accumulate(d4, a0, b0, d4);
    simdgroup_multiply_accumulate(d5, a1, b1, d5);
    simdgroup_multiply_accumulate(d6, a1, b0, d6);
    simdgroup_multiply_accumulate(d7, a0, b1, d7);
  }

  threadgroup float scratch[16 * 64];
  const uint off = (sg_id & 15u) * 64u;
  simdgroup_store(d0, scratch + off, 8);
  float v = scratch[off + lane];
  simdgroup_store(d1, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d2, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d3, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d4, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d5, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d6, scratch + off, 8);
  v += scratch[off + lane];
  simdgroup_store(d7, scratch + off, 8);
  v += scratch[off + lane];
  const float acc = simd_sum(v);
  if (lane == 0u) {
    out[tgid * sgs_per_tg + sg_id] = acc;
  }
}

// --- Vector FMA reference (FP32 float4 & FP16 half4) ---
kernel void vec_fma_fp32(device const float4* in_ab [[buffer(0)]],
                         device float* out [[buffer(1)]],
                         constant ComputeParams& p [[buffer(2)]],
                         uint gid [[thread_position_in_grid]],
                         uint lid [[thread_position_in_threadgroup]],
                         uint tgid [[threadgroup_position_in_grid]]) {
  const float4 m = in_ab[gid & 31u];
  const float4 b = in_ab[(gid + 13u) & 31u];
  float4 d0 = m, d1 = b, d2 = m + b, d3 = m - b;
  float4 d4 = m * 0.5f, d5 = b * 0.5f, d6 = m * 0.25f, d7 = b * 0.25f;
  for (uint i = 0; i < p.iters; ++i) {
    d0 = fma(d0, m, b);
    d1 = fma(d1, m, b);
    d2 = fma(d2, m, b);
    d3 = fma(d3, m, b);
    d4 = fma(d4, m, b);
    d5 = fma(d5, m, b);
    d6 = fma(d6, m, b);
    d7 = fma(d7, m, b);
  }
  const float4 s = (d0 + d1 + d2 + d3) + (d4 + d5 + d6 + d7);
  const float v = simd_sum(s.x + s.y + s.z + s.w);
  if ((lid & 31u) == 0u) {
    out[tgid * 32u + (lid >> 5)] = v;
  }
}

kernel void vec_fma_fp16(device const half4* in_ab [[buffer(0)]],
                         device float* out [[buffer(1)]],
                         constant ComputeParams& p [[buffer(2)]],
                         uint gid [[thread_position_in_grid]],
                         uint lid [[thread_position_in_threadgroup]],
                         uint tgid [[threadgroup_position_in_grid]]) {
  const half4 m = in_ab[gid & 31u];
  const half4 b = in_ab[(gid + 13u) & 31u];
  half4 d0 = m, d1 = b, d2 = m + b, d3 = m - b;
  half4 d4 = m * half(0.5h), d5 = b * half(0.5h), d6 = m * half(0.25h), d7 = b * half(0.25h);
  for (uint i = 0; i < p.iters; ++i) {
    d0 = fma(d0, m, b);
    d1 = fma(d1, m, b);
    d2 = fma(d2, m, b);
    d3 = fma(d3, m, b);
    d4 = fma(d4, m, b);
    d5 = fma(d5, m, b);
    d6 = fma(d6, m, b);
    d7 = fma(d7, m, b);
  }
  const float4 s = float4((d0 + d1 + d2 + d3) + (d4 + d5 + d6 + d7));
  const float v = simd_sum(s.x + s.y + s.z + s.w);
  if ((lid & 31u) == 0u) {
    out[tgid * 32u + (lid >> 5)] = v;
  }
}

// --- 32 KB threadgroup memory read/write bandwidth ---
kernel void tg_mem_bw_u4(device uint* out [[buffer(0)]],
                         constant ComputeParams& p [[buffer(1)]],
                         uint lid [[thread_position_in_threadgroup]],
                         uint tg_size [[threads_per_threadgroup]],
                         uint tgid [[threadgroup_position_in_grid]]) {
  // 2048 * 16 bytes = 32 KiB exact max Apple Silicon threadgroup memory.
  threadgroup uint4 smem[2048];
  for (uint idx = lid; idx < 2048u; idx += tg_size) {
    smem[idx] = uint4(idx ^ tgid, idx + 3u, idx * 5u, idx ^ 0x55aa55aau);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint4 acc = uint4(0u);
  const uint mask = 2047u;
  uint idx0 = lid & mask;
  uint idx1 = (lid + tg_size) & mask;
  uint idx2 = (lid + 2u * tg_size) & mask;
  uint idx3 = (lid + 3u * tg_size) & mask;
  for (uint i = 0; i < p.iters; ++i) {
    const uint4 v0 = smem[idx0];
    const uint4 v1 = smem[idx1];
    const uint4 v2 = smem[idx2];
    const uint4 v3 = smem[idx3];
    acc ^= (v0 + v1) ^ (v2 + v3);
    smem[idx0] = v0 + uint4(1u);
    smem[idx1] = v1 + uint4(1u);
    smem[idx2] = v2 + uint4(1u);
    smem[idx3] = v3 + uint4(1u);
    idx0 = (idx0 + 4u * tg_size) & mask;
    idx1 = (idx1 + 4u * tg_size) & mask;
    idx2 = (idx2 + 4u * tg_size) & mask;
    idx3 = (idx3 + 4u * tg_size) & mask;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint reduced = simd_xor(acc.x ^ acc.y ^ acc.z ^ acc.w);
  if ((lid & 31u) == 0u) {
    out[tgid * 32u + (lid >> 5)] = reduced;
  }
}

// --- threadgroup_barrier latency ---
kernel void tg_barrier_latency(device uint* out [[buffer(0)]],
                               constant ComputeParams& p [[buffer(1)]],
                               uint lid [[thread_position_in_threadgroup]],
                               uint tgid [[threadgroup_position_in_grid]]) {
  threadgroup uint flag[32];
  if (lid == 0u) flag[0] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint acc = 0u;
  for (uint i = 0; i < p.iters; ++i) {
    if (lid == 0u) flag[0] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc += flag[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0u) {
    out[tgid] = acc;
  }
}

// --- Empty / minimal dispatch overhead probe ---
kernel void empty_dispatch(device uint* out [[buffer(0)]],
                           constant uint& flag [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
  if (gid == 0u && flag != 0u) {
    out[0] = flag;
  }
}
