// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Quantized Q4_0-style grouped matvec (group_size=32, 18 B/block: half scale + 16 uchar qs):
//   - baseline_scalar: 1 thread per output row, narrow scalar byte dequant
//   - coalesced_simd:  1 SIMD group (32 threads) cooperatively reduces 4 output rows
//                      with aligned ushort/float4 loads and simd_sum reduction
//   - coalesced_simd_soa: split 16B-aligned uint4 qs + half scale reference ceiling

#include <metal_stdlib>
using namespace metal;

struct Q4Params {
  uint K;
  uint N;
  uint groups_per_row;
  uint reserved;
};

struct Q4Block {
  half scale;
  uchar qs[16];
};

// Naive scalar baseline: 1 thread computes 1 entire row byte-by-byte.
kernel void q4_matvec_baseline_scalar(device const uchar* weights [[buffer(0)]],
                                      device const float* x [[buffer(1)]],
                                      device float* y [[buffer(2)]],
                                      constant Q4Params& p [[buffer(3)]],
                                      uint gid [[thread_position_in_grid]]) {
  if (gid >= p.N) return;
  const uint groups = p.groups_per_row;
  const ulong row_byte_off = static_cast<ulong>(gid) * static_cast<ulong>(groups) * 18ULL;
  device const uchar* row_ptr = weights + row_byte_off;

  float acc = 0.0f;
  for (uint g = 0; g < groups; ++g) {
    device const Q4Block* blk = reinterpret_cast<device const Q4Block*>(row_ptr + g * 18u);
    const float scale = float(blk->scale);
    const uint x_off = g * 32u;
    float local_sum = 0.0f;
    for (uint j = 0; j < 16u; ++j) {
      const uchar b = blk->qs[j];
      const float q_lo = float(b & 0x0Fu) - 8.0f;
      const float q_hi = float(b >> 4) - 8.0f;
      local_sum += q_lo * x[x_off + j] + q_hi * x[x_off + j + 16u];
    }
    acc += local_sum * scale;
  }
  y[gid] = acc;
}

// Fast exact Q4_0 8-nibble (1 uint = 4 bytes) dot product using FP16 bit-or dequant + FP32 FMA.
// xh02 and xh13 must be pre-scaled by 1/16 (0.0625f).
__attribute__((always_inline))
inline float dot_q4_u32(const uint q32,
                        const float2 xl02, const float2 xl13,
                        const float2 xh02, const float2 xh13) {
  const half2 ql02 = as_type<half2>((q32 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  const half2 qh02 = as_type<half2>((q32 & 0x00F000F0u) | 0x64006400u) - half2(1152.0h);
  const uint q32_s8 = q32 >> 8;
  const half2 ql13 = as_type<half2>((q32_s8 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  const half2 qh13 = as_type<half2>((q32_s8 & 0x00F000F0u) | 0x64006400u) - half2(1152.0h);

  float2 s = float2(ql02) * xl02;
  s = fma(float2(ql13), xl13, s);
  s = fma(float2(qh02), xh02, s);
  s = fma(float2(qh13), xh13, s);
  return s.x + s.y;
}

// Fallback 16-byte block helper when groups_per_row is not divisible by 8.
__attribute__((always_inline))
inline float dot_q4_block_sub4(device const Q4Block* blk,
                               const uint sub,
                               const float2 xl02, const float2 xl13,
                               const float2 xh02, const float2 xh13) {
  const float scale = float(blk->scale);
  device const ushort* q16 = reinterpret_cast<device const ushort*>(blk->qs) + sub * 2u;
  const uint q32 = uint(q16[0]) | (uint(q16[1]) << 16);
  return dot_q4_u32(q32, xl02, xl13, xh02, xh13) * scale;
}

// Coalesced multi-row SIMD-group kernel (ROWS_PER_SG = 4) over exact 18B Q4_0 layout.
// 4 lanes cooperatively process each Q4Block (8 blocks = 144B = 36 uints per step):
//   - Coalesced 32-lane uint loads + simd_shuffle eliminate 18B unaligned ushort stalls
//   - Coalesced float4 loads of x[] (only 8 floats in regs vs 32), reused across 4 rows
kernel void q4_matvec_coalesced_simd_r4(device const uchar* weights [[buffer(0)]],
                                        device const float* x [[buffer(1)]],
                                        device float* y [[buffer(2)]],
                                        constant Q4Params& p [[buffer(3)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint sg_id [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  constexpr uint ROWS = 4u;
  const uint row0 = (tgid * sgs_per_tg + sg_id) * ROWS;
  if (row0 >= p.N) return;

  const uint groups = p.groups_per_row;
  const uint blk = lane >> 2;
  const uint sub = lane & 3u;
  device const float4* x_f4 = reinterpret_cast<device const float4*>(x);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  if ((groups & 7u) == 0u && row0 + 3u < p.N) {
    const ulong row_u32_stride = (static_cast<ulong>(groups) * 9ULL) >> 1;  // groups * 18 / 4
    device const uint* w0 = reinterpret_cast<device const uint*>(weights) + static_cast<ulong>(row0) * row_u32_stride;
    device const uint* w1 = w0 + row_u32_stride;
    device const uint* w2 = w1 + row_u32_stride;
    device const uint* w3 = w2 + row_u32_stride;

    const uint sc_widx = (blk * 9u) >> 1;
    const uint q_widx = sc_widx + 1u + sub;
    const bool is_odd = (blk & 1u) != 0u;
    const bool is_sub0 = (sub == 0u);

    const uint chunks = groups >> 3;
    for (uint c = 0u; c < chunks; ++c) {
      const uint g = c * 8u + blk;
      const uint x_base = g * 8u + sub;
      const float4 xl = x_f4[x_base];
      const float4 xh = x_f4[x_base + 4u];
      const float2 xl02 = float2(xl.x, xl.z);
      const float2 xl13 = float2(xl.y, xl.w);
      const float2 xh02 = float2(xh.x, xh.z) * 0.0625f;
      const float2 xh13 = float2(xh.y, xh.w) * 0.0625f;

      const uint w_off = c * 36u;
      const uint wb0 = w0[w_off + q_widx];
      const uint ws0 = w0[w_off + sc_widx];
      const uint wb1 = w1[w_off + q_widx];
      const uint ws1 = w1[w_off + sc_widx];
      const uint wb2 = w2[w_off + q_widx];
      const uint ws2 = w2[w_off + sc_widx];
      const uint wb3 = w3[w_off + q_widx];
      const uint ws3 = w3[w_off + sc_widx];

      {
        const uint prev = simd_shuffle_up(wb0, 1u);
        const uint wa = is_sub0 ? ws0 : prev;
        const uint q32 = is_odd ? wb0 : ((wa >> 16) | (wb0 << 16));
        const float sc = float(as_type<half>(ushort(is_odd ? (ws0 >> 16) : (ws0 & 0xFFFFu))));
        acc0 = fma(dot_q4_u32(q32, xl02, xl13, xh02, xh13), sc, acc0);
      }
      {
        const uint prev = simd_shuffle_up(wb1, 1u);
        const uint wa = is_sub0 ? ws1 : prev;
        const uint q32 = is_odd ? wb1 : ((wa >> 16) | (wb1 << 16));
        const float sc = float(as_type<half>(ushort(is_odd ? (ws1 >> 16) : (ws1 & 0xFFFFu))));
        acc1 = fma(dot_q4_u32(q32, xl02, xl13, xh02, xh13), sc, acc1);
      }
      {
        const uint prev = simd_shuffle_up(wb2, 1u);
        const uint wa = is_sub0 ? ws2 : prev;
        const uint q32 = is_odd ? wb2 : ((wa >> 16) | (wb2 << 16));
        const float sc = float(as_type<half>(ushort(is_odd ? (ws2 >> 16) : (ws2 & 0xFFFFu))));
        acc2 = fma(dot_q4_u32(q32, xl02, xl13, xh02, xh13), sc, acc2);
      }
      {
        const uint prev = simd_shuffle_up(wb3, 1u);
        const uint wa = is_sub0 ? ws3 : prev;
        const uint q32 = is_odd ? wb3 : ((wa >> 16) | (wb3 << 16));
        const float sc = float(as_type<half>(ushort(is_odd ? (ws3 >> 16) : (ws3 & 0xFFFFu))));
        acc3 = fma(dot_q4_u32(q32, xl02, xl13, xh02, xh13), sc, acc3);
      }
    }
  } else {
    const ulong row_stride = static_cast<ulong>(groups) * 18ULL;
    device const uchar* wp0 = weights + static_cast<ulong>(row0) * row_stride;
    device const uchar* wp1 = wp0 + row_stride;
    device const uchar* wp2 = wp1 + row_stride;
    device const uchar* wp3 = wp2 + row_stride;

    for (uint g = blk; g < groups; g += 8u) {
      const uint x_base = g * 8u + sub;
      const float4 xl = x_f4[x_base];
      const float4 xh = x_f4[x_base + 4u];
      const float2 xl02 = float2(xl.x, xl.z);
      const float2 xl13 = float2(xl.y, xl.w);
      const float2 xh02 = float2(xh.x, xh.z) * 0.0625f;
      const float2 xh13 = float2(xh.y, xh.w) * 0.0625f;

      const ulong boff = static_cast<ulong>(g) * 18ULL;
      acc0 += dot_q4_block_sub4(reinterpret_cast<device const Q4Block*>(wp0 + boff), sub, xl02, xl13, xh02, xh13);
      if (row0 + 1u < p.N) {
        acc1 += dot_q4_block_sub4(reinterpret_cast<device const Q4Block*>(wp1 + boff), sub, xl02, xl13, xh02, xh13);
      }
      if (row0 + 2u < p.N) {
        acc2 += dot_q4_block_sub4(reinterpret_cast<device const Q4Block*>(wp2 + boff), sub, xl02, xl13, xh02, xh13);
      }
      if (row0 + 3u < p.N) {
        acc3 += dot_q4_block_sub4(reinterpret_cast<device const Q4Block*>(wp3 + boff), sub, xl02, xl13, xh02, xh13);
      }
    }
  }

  acc0 = simd_sum(acc0);
  acc1 = simd_sum(acc1);
  acc2 = simd_sum(acc2);
  acc3 = simd_sum(acc3);

  if (lane == 0u) {
    y[row0] = acc0;
    if (row0 + 1u < p.N) y[row0 + 1u] = acc1;
    if (row0 + 2u < p.N) y[row0 + 2u] = acc2;
    if (row0 + 3u < p.N) y[row0 + 3u] = acc3;
  }
}

kernel void q4_matvec_coalesced_simd_soa(device const uint4* qs [[buffer(0)]],
                                         device const half* scales [[buffer(1)]],
                                         device const float* x [[buffer(2)]],
                                         device float* y [[buffer(3)]],
                                         constant Q4Params& p [[buffer(4)]],
                                         uint tgid [[threadgroup_position_in_grid]],
                                         uint sg_id [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sgs_per_tg [[simdgroups_per_threadgroup]]) {
  constexpr uint ROWS = 4u;
  const uint row0 = (tgid * sgs_per_tg + sg_id) * ROWS;
  if (row0 >= p.N) return;

  const uint groups = p.groups_per_row;
  const uint blk = lane >> 2;
  const uint sub = lane & 3u;

  device const uint* qs_u32 = reinterpret_cast<device const uint*>(qs);
  device const float4* x_f4 = reinterpret_cast<device const float4*>(x);

  const ulong off0 = static_cast<ulong>(row0) * groups;
  const ulong off1 = off0 + groups;
  const ulong off2 = off1 + groups;
  const ulong off3 = off2 + groups;

  device const uint* q0 = qs_u32 + off0 * 4ULL;
  device const uint* q1 = qs_u32 + off1 * 4ULL;
  device const uint* q2 = qs_u32 + off2 * 4ULL;
  device const uint* q3 = qs_u32 + off3 * 4ULL;

  device const half* s0 = scales + off0;
  device const half* s1 = scales + off1;
  device const half* s2 = scales + off2;
  device const half* s3 = scales + off3;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  if (row0 + 3u < p.N) {
    for (uint g_base = 0u; g_base < groups; g_base += 8u) {
      const uint g = g_base + blk;
      if (g >= groups) break;
      const uint x_base = g * 8u + sub;
      const float4 xl = x_f4[x_base];
      const float4 xh = x_f4[x_base + 4u];
      const float2 xl02 = float2(xl.x, xl.z);
      const float2 xl13 = float2(xl.y, xl.w);
      const float2 xh02 = float2(xh.x, xh.z) * 0.0625f;
      const float2 xh13 = float2(xh.y, xh.w) * 0.0625f;

      const uint q_off = g_base * 4u + lane;
      const uint v0 = q0[q_off];
      const float sc0 = float(s0[g]);
      const uint v1 = q1[q_off];
      const float sc1 = float(s1[g]);
      const uint v2 = q2[q_off];
      const float sc2 = float(s2[g]);
      const uint v3 = q3[q_off];
      const float sc3 = float(s3[g]);

      acc0 = fma(dot_q4_u32(v0, xl02, xl13, xh02, xh13), sc0, acc0);
      acc1 = fma(dot_q4_u32(v1, xl02, xl13, xh02, xh13), sc1, acc1);
      acc2 = fma(dot_q4_u32(v2, xl02, xl13, xh02, xh13), sc2, acc2);
      acc3 = fma(dot_q4_u32(v3, xl02, xl13, xh02, xh13), sc3, acc3);
    }
  } else {
    for (uint g = blk; g < groups; g += 8u) {
      const uint x_base = g * 8u + sub;
      const float4 xl = x_f4[x_base];
      const float4 xh = x_f4[x_base + 4u];
      const float2 xl02 = float2(xl.x, xl.z);
      const float2 xl13 = float2(xl.y, xl.w);
      const float2 xh02 = float2(xh.x, xh.z) * 0.0625f;
      const float2 xh13 = float2(xh.y, xh.w) * 0.0625f;

      const uint q_off = g * 4u + sub;
      acc0 = fma(dot_q4_u32(q0[q_off], xl02, xl13, xh02, xh13), float(s0[g]), acc0);
      if (row0 + 1u < p.N) acc1 = fma(dot_q4_u32(q1[q_off], xl02, xl13, xh02, xh13), float(s1[g]), acc1);
      if (row0 + 2u < p.N) acc2 = fma(dot_q4_u32(q2[q_off], xl02, xl13, xh02, xh13), float(s2[g]), acc2);
    }
  }

  acc0 = simd_sum(acc0);
  acc1 = simd_sum(acc1);
  acc2 = simd_sum(acc2);
  acc3 = simd_sum(acc3);

  if (lane == 0u) {
    y[row0] = acc0;
    if (row0 + 1u < p.N) y[row0 + 1u] = acc1;
    if (row0 + 2u < p.N) y[row0 + 2u] = acc2;
    if (row0 + 3u < p.N) y[row0 + 3u] = acc3;
  }
}
