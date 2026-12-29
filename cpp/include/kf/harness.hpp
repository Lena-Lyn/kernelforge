// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Anti-cheat CUDA benchmark harness with:
//   - Self-contained FIPS 180-4 SHA-256 hashing (no OpenSSL dependency)
//   - Numerical diff statistics (max_abs_err, rel_l2, bytes_changed, all_finite)
//   - Mandatory CUPTI Activity API timing (no silent wall-clock fallback)
//   - cuda_graph mode with mandatory graph_rebind input-perturbation check
//   - eager mode with per-iteration perturbed inputs & CUPTI span timing
//   - Canonical JSON emission

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "kf/cupti_timer.hpp"
#include "kf/probe_common.hpp"

namespace kf {

// ---------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------
namespace detail {

inline uint32_t sha_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

inline constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

}  // namespace detail

inline std::string sha256_hex(const void* data, size_t len) {
  std::array<uint32_t, 8> h = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                               0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

  const auto* src = static_cast<const uint8_t*>(data);
  const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;

  std::vector<uint8_t> msg(src, src + len);
  msg.push_back(0x80u);
  while ((msg.size() % 64u) != 56u) msg.push_back(0x00u);
  for (int i = 7; i >= 0; --i) {
    msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu));
  }

  for (size_t chunk = 0; chunk < msg.size(); chunk += 64u) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      const size_t o = chunk + static_cast<size_t>(i) * 4u;
      w[i] = (static_cast<uint32_t>(msg[o]) << 24) |
             (static_cast<uint32_t>(msg[o + 1]) << 16) |
             (static_cast<uint32_t>(msg[o + 2]) << 8) |
             static_cast<uint32_t>(msg[o + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = detail::sha_rotr(w[i - 15], 7) ^ detail::sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = detail::sha_rotr(w[i - 2], 17) ^ detail::sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = detail::sha_rotr(e, 6) ^ detail::sha_rotr(e, 11) ^ detail::sha_rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t temp1 = hh + S1 + ch + detail::kSha256K[i] + w[i];
      const uint32_t S0 = detail::sha_rotr(a, 2) ^ detail::sha_rotr(a, 13) ^ detail::sha_rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t temp2 = S0 + maj;

      hh = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }

    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }

  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (int i = 0; i < 8; ++i) {
    for (int b = 0; b < 4; ++b) {
      const uint8_t byte = static_cast<uint8_t>((h[i] >> ((3 - b) * 8)) & 0xffu);
      out[static_cast<size_t>(i * 8 + b * 2)] = kHex[byte >> 4];
      out[static_cast<size_t>(i * 8 + b * 2 + 1)] = kHex[byte & 0x0fu];
    }
  }
  return out;
}

inline std::string sha256_hex(const std::vector<uint8_t>& bytes) {
  return sha256_hex(bytes.data(), bytes.size());
}

// ---------------------------------------------------------------------------
// Diff statistics
// ---------------------------------------------------------------------------
struct DiffStats {
  double max_abs_err = 0.0;
  double rel_l2 = 0.0;
  size_t bytes_changed = 0;
  bool all_finite = true;
};

inline size_t count_bytes_changed(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  const size_t shared = std::min(a.size(), b.size());
  size_t changed = (a.size() > b.size()) ? (a.size() - b.size()) : (b.size() - a.size());
  for (size_t i = 0; i < shared; ++i) {
    if (a[i] != b[i]) ++changed;
  }
  return changed;
}

template <typename T>
inline DiffStats compute_diff_numeric(const T* actual, const T* ref, size_t n,
                                      const std::vector<uint8_t>* prev_bytes = nullptr) {
  DiffStats stats;
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double av = static_cast<double>(actual[i]);
    const double rv = static_cast<double>(ref[i]);
    if (!std::isfinite(av) || !std::isfinite(rv)) {
      stats.all_finite = false;
      continue;
    }
    const double d = std::fabs(av - rv);
    stats.max_abs_err = std::max(stats.max_abs_err, d);
    diff_sq += d * d;
    ref_sq += rv * rv;
  }
  if (stats.all_finite) {
    stats.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
  } else {
    stats.max_abs_err = std::numeric_limits<double>::infinity();
    stats.rel_l2 = std::numeric_limits<double>::infinity();
  }
  if (prev_bytes != nullptr) {
    const auto* raw = reinterpret_cast<const uint8_t*>(actual);
    const size_t nbytes = n * sizeof(T);
    const size_t shared = std::min(nbytes, prev_bytes->size());
    size_t changed = (nbytes > prev_bytes->size()) ? (nbytes - prev_bytes->size()) : (prev_bytes->size() - nbytes);
    for (size_t i = 0; i < shared; ++i) {
      if (raw[i] != (*prev_bytes)[i]) ++changed;
    }
    stats.bytes_changed = changed;
  }
  return stats;
}

inline DiffStats compute_diff_float(const std::vector<float>& actual, const std::vector<float>& ref,
                                    const std::vector<uint8_t>* prev_bytes = nullptr) {
  if (actual.size() != ref.size()) {
    throw std::invalid_argument("compute_diff_float: size mismatch");
  }
  return compute_diff_numeric<float>(actual.data(), ref.data(), actual.size(), prev_bytes);
}

inline DiffStats compute_diff_double(const std::vector<double>& actual, const std::vector<double>& ref,
                                     const std::vector<uint8_t>* prev_bytes = nullptr) {
  if (actual.size() != ref.size()) {
    throw std::invalid_argument("compute_diff_double: size mismatch");
  }
  return compute_diff_numeric<double>(actual.data(), ref.data(), actual.size(), prev_bytes);
}

// ---------------------------------------------------------------------------
// Canonical benchmark report
// ---------------------------------------------------------------------------
struct BenchmarkConfig {
  int device_index = 0;
  int warmup_iters = 5;
  int timed_iters = 30;
  double tol_abs = 1e-4;
  double tol_rel_l2 = 1e-4;
  CuptiActivityMode activity_mode = CuptiActivityMode::ConcurrentKernel;
};

struct BenchmarkReport {
  std::string mode;
  double median_us = 0.0;
  double mean_us = 0.0;
  double p95_us = 0.0;
  double iqr_us = 0.0;
  double min_us = 0.0;
  std::vector<double> samples_us;
  bool rebind_verified = false;
  double max_abs_err = 0.0;
  double rel_l2 = 0.0;
  std::string output_sha256;
  double sm_clock_mhz = 0.0;
  double mem_clock_mhz = 0.0;
  size_t kernel_count = 0;
  bool cupti_verified = false;
  size_t bytes_changed = 0;
  bool all_finite = false;
  std::string error_message;

  std::string to_json() const {
    std::ostringstream os;
    os << "{";
    os << "\"mode\":\"" << json_escape(mode) << "\",";
    os << "\"median_us\":" << fmt_double(median_us, 4) << ",";
    os << "\"mean_us\":" << fmt_double(mean_us, 4) << ",";
    os << "\"p95_us\":" << fmt_double(p95_us, 4) << ",";
    os << "\"iqr_us\":" << fmt_double(iqr_us, 4) << ",";
    os << "\"min_us\":" << fmt_double(min_us, 4) << ",";
    os << "\"samples_us\":[";
    for (size_t i = 0; i < samples_us.size(); ++i) {
      if (i > 0) os << ",";
      os << fmt_double(samples_us[i], 4);
    }
    os << "],";
    os << "\"rebind_verified\":" << (rebind_verified ? "true" : "false") << ",";
    os << "\"max_abs_err\":" << fmt_double(max_abs_err, 9) << ",";
    os << "\"rel_l2\":" << fmt_double(rel_l2, 9) << ",";
    os << "\"output_sha256\":\"" << json_escape(output_sha256) << "\",";
    os << "\"sm_clock_mhz\":" << fmt_double(sm_clock_mhz, 2) << ",";
    os << "\"mem_clock_mhz\":" << fmt_double(mem_clock_mhz, 2) << ",";
    os << "\"kernel_count\":" << kernel_count << ",";
    os << "\"cupti_verified\":" << (cupti_verified ? "true" : "false") << ",";
    os << "\"bytes_changed\":" << bytes_changed << ",";
    os << "\"all_finite\":" << (all_finite ? "true" : "false");
    if (!error_message.empty()) {
      os << ",\"error_message\":\"" << json_escape(error_message) << "\"";
    }
    os << "}";
    return os.str();
  }
};

// Callbacks contract for run_cuda_graph_benchmark / run_eager_benchmark:
//   prepare_input(stream, variant): write perturbed input data into the SAME device buffer(s)
//   launch_fn(stream): enqueue the kernel(s) under test on `stream`
//   read_output(stream): synchronize & copy output bytes to host
//   verify_fn(variant, output_bytes, prev_output_bytes): compare output against reference for `variant`
struct HarnessCallbacks {
  std::function<void(cudaStream_t, int)> prepare_input;
  std::function<void(cudaStream_t)> launch_fn;
  std::function<std::vector<uint8_t>(cudaStream_t)> read_output;
  std::function<DiffStats(int, const std::vector<uint8_t>&, const std::vector<uint8_t>*)> verify_fn;
};

namespace detail {

inline void populate_report_stats(BenchmarkReport& r, const std::vector<double>& samples,
                                  const GpuClockInfo& clocks) {
  r.samples_us = samples;
  const StatSummary s = compute_stats(samples);
  r.median_us = s.median;
  r.mean_us = s.mean;
  r.p95_us = s.p95;
  r.iqr_us = s.iqr;
  r.min_us = s.min_val;
  r.sm_clock_mhz = clocks.sm_clock_mhz;
  r.mem_clock_mhz = clocks.mem_clock_mhz;
}

inline void combine_rebind_verdict(BenchmarkReport& r, const DiffStats& base_diff,
                                   const DiffStats& rebind_diff, const BenchmarkConfig& cfg) {
  r.all_finite = base_diff.all_finite && rebind_diff.all_finite;
  r.bytes_changed = rebind_diff.bytes_changed;
  r.max_abs_err = std::max(base_diff.max_abs_err, rebind_diff.max_abs_err);
  r.rel_l2 = std::max(base_diff.rel_l2, rebind_diff.rel_l2);

  if (!r.all_finite) {
    r.rebind_verified = false;
    r.error_message = "Non-finite value detected in kernel output or reference";
    return;
  }
  if (rebind_diff.bytes_changed == 0) {
    r.rebind_verified = false;
    r.error_message = "Anti-cheat graph_rebind failed: output bytes unchanged after input perturbation";
    return;
  }
  if (base_diff.max_abs_err > cfg.tol_abs || base_diff.rel_l2 > cfg.tol_rel_l2) {
    r.rebind_verified = false;
    r.error_message = "Baseline output exceeded error tolerance against reference";
    return;
  }
  if (rebind_diff.max_abs_err > cfg.tol_abs || rebind_diff.rel_l2 > cfg.tol_rel_l2) {
    r.rebind_verified = false;
    r.error_message = "Perturbed rebind output exceeded error tolerance against reference";
    return;
  }
  r.rebind_verified = true;
}

}  // namespace detail

inline BenchmarkReport run_cuda_graph_benchmark(const BenchmarkConfig& cfg, const HarnessCallbacks& cb) {
  KF_CK(cudaSetDevice(cfg.device_index));
  BenchmarkReport report;
  report.mode = "cuda_graph";

  cudaStream_t stream = nullptr;
  KF_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;

  try {
    // 1. Seed initial input buffer (variant 0) and capture graph on non-default stream.
    cb.prepare_input(stream, 0);
    KF_CK(cudaStreamSynchronize(stream));

    KF_CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    cb.launch_fn(stream);
    KF_CK(cudaStreamEndCapture(stream, &graph));
    KF_CK(cudaGraphInstantiate(&graph_exec, graph, 0));

    // 2. Warmup replays.
    for (int i = 0; i < cfg.warmup_iters; ++i) {
      KF_CK(cudaGraphLaunch(graph_exec, stream));
    }
    KF_CK(cudaStreamSynchronize(stream));

    // 3. Baseline output verification (variant 0).
    const std::vector<uint8_t> out_base = cb.read_output(stream);
    report.output_sha256 = sha256_hex(out_base);
    const DiffStats base_diff = cb.verify_fn(0, out_base, nullptr);

    // 4. Timed replays strictly via CUPTI Activity API (never wall-clock fallback).
    CuptiActivityTimer timer(cfg.activity_mode);
    timer.enable();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(std::max(1, cfg.timed_iters)));
    size_t observed_kernels = 0;

    for (int i = 0; i < cfg.timed_iters; ++i) {
      const ActivitySpan span = timer.measure_span(stream, [&] {
        KF_CK(cudaGraphLaunch(graph_exec, stream));
      });
      samples.push_back(span.span_us);
      observed_kernels = std::max(observed_kernels, span.kernel_count);
    }
    timer.disable();

    report.kernel_count = observed_kernels;
    report.cupti_verified = (observed_kernels > 0 && samples.size() == static_cast<size_t>(cfg.timed_iters));

    // 5. Mandatory graph_rebind anti-cheat perturbation:
    //    Overwrite input buffer in place with variant 1 and replay the SAME captured graph_exec.
    cb.prepare_input(stream, 1);
    KF_CK(cudaStreamSynchronize(stream));
    KF_CK(cudaGraphLaunch(graph_exec, stream));
    KF_CK(cudaStreamSynchronize(stream));

    const std::vector<uint8_t> out_rebind = cb.read_output(stream);
    DiffStats rebind_diff = cb.verify_fn(1, out_rebind, &out_base);
    if (rebind_diff.bytes_changed == 0) {
      rebind_diff.bytes_changed = count_bytes_changed(out_base, out_rebind);
    }

    detail::combine_rebind_verdict(report, base_diff, rebind_diff, cfg);
    const GpuClockInfo clocks = query_gpu_clocks(cfg.device_index, /*allow_kernel_fallback=*/true);
    detail::populate_report_stats(report, samples, clocks);
  } catch (...) {
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    throw;
  }

  KF_CK(cudaGraphExecDestroy(graph_exec));
  KF_CK(cudaGraphDestroy(graph));
  KF_CK(cudaStreamDestroy(stream));
  return report;
}

inline BenchmarkReport run_eager_benchmark(const BenchmarkConfig& cfg, const HarnessCallbacks& cb) {
  KF_CK(cudaSetDevice(cfg.device_index));
  BenchmarkReport report;
  report.mode = "eager";

  cudaStream_t stream = nullptr;
  KF_CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  try {
    // 1. Warmup with variant 0 and record baseline output.
    cb.prepare_input(stream, 0);
    KF_CK(cudaStreamSynchronize(stream));
    for (int i = 0; i < cfg.warmup_iters; ++i) {
      cb.launch_fn(stream);
    }
    KF_CK(cudaStreamSynchronize(stream));
    const std::vector<uint8_t> out_base = cb.read_output(stream);
    report.output_sha256 = sha256_hex(out_base);
    const DiffStats base_diff = cb.verify_fn(0, out_base, nullptr);

    // 2. Timed eager calls with perturbed inputs on every iteration.
    CuptiActivityTimer timer(cfg.activity_mode);
    timer.enable();
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(std::max(1, cfg.timed_iters)));
    size_t observed_kernels = 0;
    int last_variant = 1;

    for (int i = 0; i < cfg.timed_iters; ++i) {
      const int variant = i + 1;
      last_variant = variant;
      cb.prepare_input(stream, variant);
      const ActivitySpan span = timer.measure_span(stream, [&] {
        cb.launch_fn(stream);
      });
      samples.push_back(span.span_us);
      observed_kernels = std::max(observed_kernels, span.kernel_count);
    }
    timer.disable();

    report.kernel_count = observed_kernels;
    report.cupti_verified = (observed_kernels > 0 && samples.size() == static_cast<size_t>(cfg.timed_iters));

    // 3. Verify final perturbed iteration changed output and matches reference.
    const std::vector<uint8_t> out_last = cb.read_output(stream);
    DiffStats last_diff = cb.verify_fn(last_variant, out_last, &out_base);
    if (last_diff.bytes_changed == 0) {
      last_diff.bytes_changed = count_bytes_changed(out_base, out_last);
    }

    detail::combine_rebind_verdict(report, base_diff, last_diff, cfg);
    const GpuClockInfo clocks = query_gpu_clocks(cfg.device_index, /*allow_kernel_fallback=*/true);
    detail::populate_report_stats(report, samples, clocks);
  } catch (...) {
    cudaStreamDestroy(stream);
    throw;
  }

  KF_CK(cudaStreamDestroy(stream));
  return report;
}

}  // namespace kf
