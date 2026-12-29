// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

kernel void kf_selftest_stage1(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant float2& params [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  y[gid] = x[gid] * params.x + params.y;
}

kernel void kf_selftest_stage2(
    device const float* y [[buffer(0)]],
    device float* z [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  const float v = y[gid];
  z[gid] = v * v + 0.5f * v;
}

kernel void kf_selftest_cheat_copy(
    device const float* cached [[buffer(0)]],
    device float* z [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  z[gid] = cached[gid];
}
