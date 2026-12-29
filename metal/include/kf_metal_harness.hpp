// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Anti-cheat Apple Silicon Metal benchmark harness with:
//   - Self-contained FIPS 180-4 SHA-256 hashing (no OpenSSL dependency)
//   - Numerical diff statistics (max_abs_err, rel_l2, bytes_changed, all_finite)
//   - Mandatory hardware GPU timestamps via MTLCommandBuffer.GPUStartTime/GPUEndTime
//     AND MTLCounterSampleBuffer (stage-boundary timestamp sampling when supported).
//     Fails loudly if neither hardware GPU timer produces valid positive deltas;
//     zero silent host wall-clock fallback.
//   - Mandatory rebind_verified anti-cheat perturbation check
//   - Canonical JSON emission aligned with cpp/include/kf/harness.hpp

#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mach-o/dyld.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace kf_metal {

// ---------------------------------------------------------------------------
// Formatting & statistics helpers
// ---------------------------------------------------------------------------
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
// Metal device & metallib utilities
// ---------------------------------------------------------------------------
inline std::string executable_dir() {
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string buf(size, '\0');
  if (_NSGetExecutablePath(buf.data(), &size) != 0) {
    throw std::runtime_error("Failed to query executable path via _NSGetExecutablePath");
  }
  NSString* full = [NSString stringWithUTF8String:buf.c_str()];
  NSString* dir = [[full stringByStandardizingPath] stringByDeletingLastPathComponent];
  return std::string([dir UTF8String]);
}

inline id<MTLDevice> require_metal_device() {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  if (!dev) {
    throw std::runtime_error("No Metal GPU device available on this system");
  }
  return dev;
}

inline id<MTLLibrary> load_metallib_beside_exe(id<MTLDevice> device, const char* filename) {
  const char* env_dir = std::getenv("KF_METALLIB_DIR");
  std::vector<std::string> candidates;
  if (env_dir && env_dir[0] != '\0') {
    candidates.emplace_back(std::string(env_dir) + "/" + filename);
  }
  candidates.emplace_back(executable_dir() + "/" + filename);
  candidates.emplace_back(filename);

  NSError* last_err = nil;
  for (const auto& path : candidates) {
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    if (![[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
      continue;
    }
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    id<MTLLibrary> lib = [device newLibraryWithURL:url error:&last_err];
    if (lib) {
      return lib;
    }
  }
  std::string msg = std::string("Failed to load Metal library '") + filename + "'";
  if (last_err) {
    msg += ": ";
    msg += [[last_err localizedDescription] UTF8String];
  }
  throw std::runtime_error(msg);
}

inline id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> lib, const char* fn_name) {
  NSString* ns_name = [NSString stringWithUTF8String:fn_name];
  id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
  if (!fn) {
    throw std::runtime_error(std::string("Metal function not found in metallib: ") + fn_name);
  }
  NSError* err = nil;
  id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    std::string msg = std::string("Failed to build compute pipeline for ") + fn_name;
    if (err) {
      msg += ": ";
      msg += [[err localizedDescription] UTF8String];
    }
    throw std::runtime_error(msg);
  }
  return pso;
}

// ---------------------------------------------------------------------------
// Hardware GPU Timer (MTLCommandBuffer.GPUStartTime/GPUEndTime +
// MTLCounterSampleBuffer at StageBoundary when supported)
// Strictly NO host wall-clock fallback.
// ---------------------------------------------------------------------------
struct MetalGpuSample {
  double cmdbuf_us = 0.0;
  double counter_us = 0.0;
  bool cmdbuf_valid = false;
  bool counter_valid = false;
  double chosen_us = 0.0;
};

class MetalGpuTimer {
 public:
  explicit MetalGpuTimer(id<MTLDevice> device) : device_(device) {
    stage_boundary_supported_ = [device_ supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
    id<MTLCounterSet> ts_set = nil;
    for (id<MTLCounterSet> cs in [device_ counterSets]) {
      if ([[cs name] isEqualToString:MTLCommonCounterSetTimestamp]) {
        ts_set = cs;
        break;
      }
    }
    if (stage_boundary_supported_ && ts_set != nil) {
      MTLCounterSampleBufferDescriptor* desc = [[MTLCounterSampleBufferDescriptor alloc] init];
      desc.counterSet = ts_set;
      desc.label = @"kf_metal_stage_timestamps";
      desc.storageMode = MTLStorageModeShared;
      desc.sampleCount = 2;
      NSError* err = nil;
      sample_buf_ = [device_ newCounterSampleBufferWithDescriptor:desc error:&err];
      if (!sample_buf_) {
        sample_buf_error_ = err ? [[err localizedDescription] UTF8String] : "newCounterSampleBuffer returned nil";
      } else {
        calibrate_gpu_tick_period_ns();
      }
    }
  }

  bool counter_sample_supported() const { return sample_buf_ != nil; }
  double ns_per_gpu_tick() const { return ns_per_tick_; }
  const std::string& counter_sample_error() const { return sample_buf_error_; }

  void attach_to_pass(MTLComputePassDescriptor* pass_desc) const {
    if (!sample_buf_) return;
    pass_desc.sampleBufferAttachments[0].sampleBuffer = sample_buf_;
    pass_desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
    pass_desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
  }

  // Execute & synchronize command buffer, extracting both hardware GPU timers.
  // Throws std::runtime_error if neither GPU timer yields a valid positive duration.
  MetalGpuSample commit_and_measure(id<MTLCommandBuffer> cmd_buf, bool used_counter_pass) const {
    MTLTimestamp cpu_a = 0, gpu_a = 0;
    if (sample_buf_ && used_counter_pass) {
      [device_ sampleTimestamps:&cpu_a gpuTimestamp:&gpu_a];
    }

    [cmd_buf commit];
    [cmd_buf waitUntilCompleted];

    if (cmd_buf.status != MTLCommandBufferStatusCompleted) {
      std::string msg = "Metal command buffer did not complete cleanly";
      if (cmd_buf.error) {
        msg += ": ";
        msg += [[cmd_buf.error localizedDescription] UTF8String];
      }
      throw std::runtime_error(msg);
    }

    MetalGpuSample out;
    const double t0 = cmd_buf.GPUStartTime;
    const double t1 = cmd_buf.GPUEndTime;
    if (std::isfinite(t0) && std::isfinite(t1) && t0 > 0.0 && t1 > t0) {
      out.cmdbuf_us = (t1 - t0) * 1.0e6;
      out.cmdbuf_valid = true;
    }

    if (sample_buf_ && used_counter_pass) {
      NSData* resolved = [sample_buf_ resolveCounterRange:NSMakeRange(0, 2)];
      if (resolved && resolved.length >= 2 * sizeof(MTLCounterResultTimestamp)) {
        const auto* ts = static_cast<const MTLCounterResultTimestamp*>(resolved.bytes);
        const uint64_t g0 = ts[0].timestamp;
        const uint64_t g1 = ts[1].timestamp;
        if (g0 != MTLCounterErrorValue && g1 != MTLCounterErrorValue && g1 > g0) {
          // Refine tick->ns rate if we have a valid bracket
          MTLTimestamp cpu_b = 0, gpu_b = 0;
          [device_ sampleTimestamps:&cpu_b gpuTimestamp:&gpu_b];
          double scale_ns_per_tick = ns_per_tick_;
          if (cpu_b > cpu_a && gpu_b > gpu_a && (cpu_b - cpu_a) > 1000ULL) {
            const double live_rate = static_cast<double>(cpu_b - cpu_a) / static_cast<double>(gpu_b - gpu_a);
            if (std::isfinite(live_rate) && live_rate > 0.01 && live_rate < 10000.0) {
              scale_ns_per_tick = live_rate;
            }
          }
          if (scale_ns_per_tick > 0.0) {
            const double us = (static_cast<double>(g1 - g0) * scale_ns_per_tick) * 1.0e-3;
            if (std::isfinite(us) && us > 0.0) {
              out.counter_us = us;
              out.counter_valid = true;
            }
          }
        }
      }
    }

    if (out.cmdbuf_valid && out.counter_valid) {
      // Prefer stage-boundary counter sample for compute-encoder isolation when positive.
      out.chosen_us = out.counter_us;
      return out;
    }
    if (out.counter_valid) {
      out.chosen_us = out.counter_us;
      return out;
    }
    if (out.cmdbuf_valid) {
      out.chosen_us = out.cmdbuf_us;
      return out;
    }
    throw std::runtime_error(
        "Hardware GPU timing unavailable: neither MTLCommandBuffer.GPUStartTime/GPUEndTime "
        "nor MTLCounterSampleBuffer produced a valid positive GPU duration (no wall-clock fallback allowed).");
  }

  // Convenience helper returning cmdbuf GPU time for encoders without counter attachments.
  double commit_and_measure_cmdbuf_us(id<MTLCommandBuffer> cmd_buf) const {
    return commit_and_measure(cmd_buf, /*used_counter_pass=*/false).cmdbuf_us;
  }

 private:
  void calibrate_gpu_tick_period_ns() {
    MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
    [device_ sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
    // Brief busy spin on CPU just to measure counter tick ratio (NOT kernel timing).
    const NSTimeInterval target = [NSProcessInfo processInfo].systemUptime + 0.005;
    while ([NSProcessInfo processInfo].systemUptime < target) {
    }
    [device_ sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
    if (cpu1 > cpu0 && gpu1 > gpu0) {
      const double rate = static_cast<double>(cpu1 - cpu0) / static_cast<double>(gpu1 - gpu0);
      if (std::isfinite(rate) && rate > 0.01 && rate < 10000.0) {
        ns_per_tick_ = rate;
      }
    }
  }

  id<MTLDevice> device_ = nil;
  id<MTLCounterSampleBuffer> sample_buf_ = nil;
  bool stage_boundary_supported_ = false;
  double ns_per_tick_ = 0.0;
  std::string sample_buf_error_;
};

// ---------------------------------------------------------------------------
// Canonical benchmark configuration & report
// ---------------------------------------------------------------------------
struct MetalBenchmarkConfig {
  std::string mode = "metal_command_buffer";
  int warmup_iters = 5;
  int timed_iters = 30;
  double tol_abs = 1e-4;
  double tol_rel_l2 = 1e-4;
  // When true, each timed iteration rotates/prepares input variant (eager rebind mode).
  bool perturb_every_iter = false;
};

struct MetalBenchmarkReport {
  std::string backend = "metal";
  std::string mode;
  double median_us = 0.0;
  double mean_us = 0.0;
  double p95_us = 0.0;
  double iqr_us = 0.0;
  double min_us = 0.0;
  double median_cmdbuf_us = 0.0;
  double median_counter_us = 0.0;
  std::vector<double> samples_us;
  bool rebind_verified = false;
  double max_abs_err = 0.0;
  double rel_l2 = 0.0;
  std::string output_sha256;
  double sm_clock_mhz = 0.0;
  double mem_clock_mhz = 0.0;
  size_t kernel_count = 0;
  bool gpu_timer_verified = false;
  bool counter_sample_supported = false;
  bool counter_sample_verified = false;
  std::string timer_source;
  size_t bytes_changed = 0;
  bool all_finite = false;
  std::string error_message;

  std::string to_json() const {
    std::ostringstream os;
    os << "{";
    os << "\"backend\":\"" << json_escape(backend) << "\",";
    os << "\"mode\":\"" << json_escape(mode) << "\",";
    os << "\"median_us\":" << fmt_double(median_us, 4) << ",";
    os << "\"mean_us\":" << fmt_double(mean_us, 4) << ",";
    os << "\"p95_us\":" << fmt_double(p95_us, 4) << ",";
    os << "\"iqr_us\":" << fmt_double(iqr_us, 4) << ",";
    os << "\"min_us\":" << fmt_double(min_us, 4) << ",";
    os << "\"median_cmdbuf_us\":" << fmt_double(median_cmdbuf_us, 4) << ",";
    os << "\"median_counter_us\":" << fmt_double(median_counter_us, 4) << ",";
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
    os << "\"gpu_timer_verified\":" << (gpu_timer_verified ? "true" : "false") << ",";
    os << "\"counter_sample_supported\":" << (counter_sample_supported ? "true" : "false") << ",";
    os << "\"counter_sample_verified\":" << (counter_sample_verified ? "true" : "false") << ",";
    os << "\"timer_source\":\"" << json_escape(timer_source) << "\",";
    os << "\"bytes_changed\":" << bytes_changed << ",";
    os << "\"all_finite\":" << (all_finite ? "true" : "false");
    if (!error_message.empty()) {
      os << ",\"error_message\":\"" << json_escape(error_message) << "\"";
    }
    os << "}";
    return os.str();
  }
};

// Callbacks contract for run_metal_benchmark:
//   prepare_input(variant): write perturbed input data into the SAME MTLBuffer(s)
//   encode_fn(cmd_buf, timer): encode compute work onto cmd_buf (attaching timer if counter-sampled);
//                              returns number of kernel dispatches encoded.
//   read_output(): copy output MTLBuffer bytes into a host vector
//   verify_fn(variant, out_bytes, prev_bytes): compare output against reference for `variant`
struct MetalHarnessCallbacks {
  std::function<void(int)> prepare_input;
  std::function<size_t(id<MTLCommandBuffer>, const MetalGpuTimer&)> encode_fn;
  std::function<std::vector<uint8_t>()> read_output;
  std::function<DiffStats(int, const std::vector<uint8_t>&, const std::vector<uint8_t>*)> verify_fn;
};

inline void combine_rebind_verdict(MetalBenchmarkReport& r, const DiffStats& base_diff,
                                   const DiffStats& rebind_diff, const MetalBenchmarkConfig& cfg) {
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
    r.error_message = "Anti-cheat rebind check failed: output bytes unchanged after input perturbation";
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

inline MetalBenchmarkReport run_metal_benchmark(id<MTLDevice> device,
                                                id<MTLCommandQueue> queue,
                                                const MetalBenchmarkConfig& cfg,
                                                const MetalHarnessCallbacks& cb) {
  MetalBenchmarkReport report;
  report.mode = cfg.mode;
  MetalGpuTimer timer(device);
  report.counter_sample_supported = timer.counter_sample_supported();

  // 1. Seed variant 0 and warm up.
  cb.prepare_input(0);
  for (int i = 0; i < cfg.warmup_iters; ++i) {
    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      (void)cb.encode_fn(cmd, timer);
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error("Metal warmup command buffer failed");
      }
    }
  }

  // 2. Verify baseline output (variant 0).
  const std::vector<uint8_t> out_base = cb.read_output();
  report.output_sha256 = sha256_hex(out_base);
  const DiffStats base_diff = cb.verify_fn(0, out_base, nullptr);

  // 3. Timed runs strictly using hardware GPU timers.
  std::vector<double> chosen_samples;
  std::vector<double> cmdbuf_samples;
  std::vector<double> counter_samples;
  chosen_samples.reserve(static_cast<size_t>(std::max(1, cfg.timed_iters)));
  size_t max_kernels = 0;
  size_t cmdbuf_valid_cnt = 0;
  size_t counter_valid_cnt = 0;
  int last_variant = 0;

  for (int i = 0; i < cfg.timed_iters; ++i) {
    @autoreleasepool {
      if (cfg.perturb_every_iter) {
        last_variant = i + 1;
        cb.prepare_input(last_variant);
      }
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      const size_t n_dispatches = cb.encode_fn(cmd, timer);
      max_kernels = std::max(max_kernels, n_dispatches);
      const MetalGpuSample sample = timer.commit_and_measure(cmd, timer.counter_sample_supported());
      chosen_samples.push_back(sample.chosen_us);
      if (sample.cmdbuf_valid) {
        cmdbuf_samples.push_back(sample.cmdbuf_us);
        ++cmdbuf_valid_cnt;
      }
      if (sample.counter_valid) {
        counter_samples.push_back(sample.counter_us);
        ++counter_valid_cnt;
      }
    }
  }

  const bool all_cmdbuf = (cmdbuf_valid_cnt == static_cast<size_t>(cfg.timed_iters));
  const bool all_counter = (counter_valid_cnt == static_cast<size_t>(cfg.timed_iters));
  report.kernel_count = max_kernels;
  report.counter_sample_verified = all_counter;
  report.gpu_timer_verified = (max_kernels > 0) && (all_cmdbuf || all_counter);
  if (all_cmdbuf && all_counter) {
    report.timer_source = "counter_sample_buffer+gpu_start_end";
  } else if (all_counter) {
    report.timer_source = "counter_sample_buffer";
  } else if (all_cmdbuf) {
    report.timer_source = "gpu_start_end";
  } else {
    report.timer_source = "unavailable";
  }

  // If counter sampling didn't yield complete coverage, report cmdbuf stats consistently.
  const std::vector<double>& primary_samples = all_counter ? counter_samples : (all_cmdbuf ? cmdbuf_samples : chosen_samples);
  const StatSummary s = compute_stats(primary_samples);
  report.samples_us = primary_samples;
  report.median_us = s.median;
  report.mean_us = s.mean;
  report.p95_us = s.p95;
  report.iqr_us = s.iqr;
  report.min_us = s.min_val;
  if (!cmdbuf_samples.empty()) {
    report.median_cmdbuf_us = compute_stats(cmdbuf_samples).median;
  }
  if (!counter_samples.empty()) {
    report.median_counter_us = compute_stats(counter_samples).median;
  }

  // 4. Mandatory anti-cheat rebind perturbation check.
  if (!cfg.perturb_every_iter) {
    last_variant = 1;
    cb.prepare_input(last_variant);
    @autoreleasepool {
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      (void)cb.encode_fn(cmd, timer);
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) {
        throw std::runtime_error("Metal rebind verification command buffer failed");
      }
    }
  }

  const std::vector<uint8_t> out_rebind = cb.read_output();
  DiffStats rebind_diff = cb.verify_fn(last_variant, out_rebind, &out_base);
  if (rebind_diff.bytes_changed == 0) {
    rebind_diff.bytes_changed = count_bytes_changed(out_base, out_rebind);
  }
  combine_rebind_verdict(report, base_diff, rebind_diff, cfg);
  return report;
}

}  // namespace kf_metal
