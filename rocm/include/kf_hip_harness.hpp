// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Anti-cheat AMD ROCm / HIP benchmark harness with:
//   - Self-contained FIPS 180-4 SHA-256 hashing (no OpenSSL dependency)
//   - Numerical diff statistics (max_abs_err, rel_l2, bytes_changed, all_finite)
//   - Strict GPU hardware timing via hipEvent and optional rocprofiler-sdk /
//     roctracer queue dispatch timestamps (refuses silent CPU wall-clock fallback)
//   - hip_graph capture/launch mode with mandatory rebind_verified perturbation check
//   - eager mode with per-iteration perturbed inputs
//   - Canonical JSON matching cpp/include/kf/harness.hpp

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#if defined(KF_HAS_ROCPROFILER_SDK)
#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/rocprofiler.h>
#elif defined(KF_HAS_ROCTRACER)
#include <roctracer/roctracer.h>
#include <roctracer/roctracer_hip.h>
#endif

#define KF_HIP_CK(expr)                                                                     \
  do {                                                                                      \
    const hipError_t kf_err_ = (expr);                                                      \
    if (kf_err_ != hipSuccess) {                                                            \
      std::fprintf(stderr, "HIP error %s (%d) at %s:%d in %s\n",                            \
                   hipGetErrorString(kf_err_), static_cast<int>(kf_err_), __FILE__,         \
                   __LINE__, #expr);                                                        \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

namespace kf {

// ---------------------------------------------------------------------------
// JSON & statistics helpers (parity with cpp/include/kf/probe_common.hpp)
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
// Clock query (HIP device attributes; APUs may report 0 and enrich via amd-smi)
// ---------------------------------------------------------------------------
struct HipClockInfo {
  double gfx_clock_mhz = 0.0;
  double mem_clock_mhz = 0.0;
  const char* source = "unavailable";
};

inline HipClockInfo query_hip_clocks(int device = 0) {
  HipClockInfo info;
  int gfx_khz = 0;
  int mem_khz = 0;
  const bool got_gfx = (hipDeviceGetAttribute(&gfx_khz, hipDeviceAttributeClockRate, device) == hipSuccess && gfx_khz > 0);
  const bool got_mem = (hipDeviceGetAttribute(&mem_khz, hipDeviceAttributeMemoryClockRate, device) == hipSuccess && mem_khz > 0);
  if (got_gfx) {
    info.gfx_clock_mhz = static_cast<double>(gfx_khz) / 1000.0;
    info.source = "hip_attr";
  }
  if (got_mem) {
    info.mem_clock_mhz = static_cast<double>(mem_khz) / 1000.0;
    info.source = "hip_attr";
  }
  return info;
}

// ---------------------------------------------------------------------------
// Strict GPU hardware timer (hipEvent + optional rocprofiler-sdk / roctracer)
// Never falls back silently to CPU wall-clock timing.
// ---------------------------------------------------------------------------
struct HipTimingSpan {
  double span_us = 0.0;
  size_t kernel_count = 0;
  bool hardware_verified = false;
  bool profiler_verified = false;
  std::string timing_source = "hip_event";
};

class HipHardwareTimer {
 public:
  explicit HipHardwareTimer(bool require_profiler = false)
      : require_profiler_(require_profiler) {
    const hipError_t c0 = hipEventCreateWithFlags(&ev_start_, hipEventDefault);
    const hipError_t c1 = hipEventCreateWithFlags(&ev_stop_, hipEventDefault);
    if (c0 != hipSuccess || c1 != hipSuccess || ev_start_ == nullptr || ev_stop_ == nullptr) {
      if (ev_start_ != nullptr) (void)hipEventDestroy(ev_start_);
      if (ev_stop_ != nullptr) (void)hipEventDestroy(ev_stop_);
      ev_start_ = nullptr;
      ev_stop_ = nullptr;
      throw std::runtime_error(
          "HipHardwareTimer: failed to create timing-enabled hipEvent handles "
          "(refusing silent CPU wall-clock fallback).");
    }
#if defined(KF_HAS_ROCPROFILER_SDK)
    init_rocprofiler_sdk();
#elif defined(KF_HAS_ROCTRACER)
    init_roctracer();
#else
    if (require_profiler_) {
      cleanup_events();
      throw std::runtime_error(
          "HipHardwareTimer: require_profiler=true but neither rocprofiler-sdk "
          "nor roctracer was linked at build time (refusing CPU wall-clock fallback).");
    }
#endif
  }

  ~HipHardwareTimer() {
    shutdown_profiler();
    cleanup_events();
  }

  HipHardwareTimer(const HipHardwareTimer&) = delete;
  HipHardwareTimer& operator=(const HipHardwareTimer&) = delete;

  std::string timing_source() const {
    if (prof_active_) return prof_source_;
    return "hip_event";
  }

  bool profiler_enabled() const { return prof_active_; }

  HipTimingSpan measure_span(hipStream_t stream, const std::function<void()>& launch_fn) {
    HipTimingSpan span;
    reset_profiler_window();

    KF_HIP_CK(hipEventRecord(ev_start_, stream));
    launch_fn();
    KF_HIP_CK(hipEventRecord(ev_stop_, stream));
    KF_HIP_CK(hipEventSynchronize(ev_stop_));

    float elapsed_ms = -1.0f;
    const hipError_t el_err = hipEventElapsedTime(&elapsed_ms, ev_start_, ev_stop_);
    if (el_err != hipSuccess || !std::isfinite(elapsed_ms) || elapsed_ms < 0.0f) {
      throw std::runtime_error(
          "HipHardwareTimer: hipEventElapsedTime returned an invalid hardware timestamp "
          "(refusing silent CPU wall-clock fallback).");
    }

    span.span_us = static_cast<double>(elapsed_ms) * 1000.0;
    span.kernel_count = 1;
    span.hardware_verified = true;
    span.profiler_verified = false;
    span.timing_source = "hip_event";

#if defined(KF_HAS_ROCPROFILER_SDK)
    if (prof_active_) {
      (void)rocprofiler_flush_buffer(prof_buffer_);
      std::lock_guard<std::mutex> lock(prof_mu_);
      if (prof_kernel_count_ > 0 && prof_max_end_ns_ >= prof_min_start_ns_) {
        span.span_us = static_cast<double>(prof_max_end_ns_ - prof_min_start_ns_) / 1000.0;
        span.kernel_count = prof_kernel_count_;
        span.profiler_verified = true;
        span.timing_source = "rocprofiler_sdk";
      } else if (require_profiler_) {
        throw std::runtime_error(
            "HipHardwareTimer: rocprofiler-sdk produced zero kernel dispatch records "
            "(refusing fallback).");
      }
    }
#elif defined(KF_HAS_ROCTRACER)
    if (prof_active_) {
      roctracer_flush_activity();
      std::lock_guard<std::mutex> lock(prof_mu_);
      if (prof_kernel_count_ > 0 && prof_max_end_ns_ >= prof_min_start_ns_) {
        span.span_us = static_cast<double>(prof_max_end_ns_ - prof_min_start_ns_) / 1000.0;
        span.kernel_count = prof_kernel_count_;
        span.profiler_verified = true;
        span.timing_source = "roctracer";
      } else if (require_profiler_) {
        throw std::runtime_error(
            "HipHardwareTimer: roctracer produced zero kernel dispatch records "
            "(refusing fallback).");
      }
    }
#endif
    return span;
  }

 private:
  bool require_profiler_ = false;
  bool prof_active_ = false;
  std::string prof_source_ = "hip_event";
  hipEvent_t ev_start_ = nullptr;
  hipEvent_t ev_stop_ = nullptr;

  std::mutex prof_mu_;
  uint64_t prof_min_start_ns_ = std::numeric_limits<uint64_t>::max();
  uint64_t prof_max_end_ns_ = 0;
  size_t prof_kernel_count_ = 0;

  void cleanup_events() {
    if (ev_start_ != nullptr) {
      (void)hipEventDestroy(ev_start_);
      ev_start_ = nullptr;
    }
    if (ev_stop_ != nullptr) {
      (void)hipEventDestroy(ev_stop_);
      ev_stop_ = nullptr;
    }
  }

  void reset_profiler_window() {
    std::lock_guard<std::mutex> lock(prof_mu_);
    prof_min_start_ns_ = std::numeric_limits<uint64_t>::max();
    prof_max_end_ns_ = 0;
    prof_kernel_count_ = 0;
  }

#if defined(KF_HAS_ROCPROFILER_SDK)
  rocprofiler_context_id_t prof_ctx_{};
  rocprofiler_buffer_id_t prof_buffer_{};

  static void rocprof_buffer_cb(rocprofiler_context_id_t /*ctx*/,
                                rocprofiler_buffer_id_t /*buf*/,
                                rocprofiler_record_header_t** headers,
                                size_t num_headers,
                                void* user_data,
                                uint64_t /*drop_count*/) {
    auto* self = static_cast<HipHardwareTimer*>(user_data);
    if (self == nullptr || headers == nullptr) return;
    std::lock_guard<std::mutex> lock(self->prof_mu_);
    for (size_t i = 0; i < num_headers; ++i) {
      auto* hdr = headers[i];
      if (hdr != nullptr &&
          hdr->category == ROCPROFILER_BUFFER_CATEGORY_TRACING &&
          hdr->kind == ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH) {
        auto* rec = static_cast<rocprofiler_buffer_tracing_kernel_dispatch_record_t*>(hdr->payload);
        if (rec != nullptr && rec->end_timestamp >= rec->start_timestamp) {
          self->prof_min_start_ns_ = std::min(self->prof_min_start_ns_, rec->start_timestamp);
          self->prof_max_end_ns_ = std::max(self->prof_max_end_ns_, rec->end_timestamp);
          ++self->prof_kernel_count_;
        }
      }
    }
  }

  void init_rocprofiler_sdk() {
    rocprofiler_status_t st = rocprofiler_create_context(&prof_ctx_);
    if (st == ROCPROFILER_STATUS_SUCCESS) {
      st = rocprofiler_create_buffer(
          prof_ctx_, 64 * 1024, 56 * 1024, ROCPROFILER_BUFFER_POLICY_LOSSLESS,
          rocprof_buffer_cb, this, &prof_buffer_);
    }
    if (st == ROCPROFILER_STATUS_SUCCESS) {
      st = rocprofiler_configure_buffer_tracing_service(
          prof_ctx_, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, nullptr, 0, prof_buffer_);
    }
    if (st == ROCPROFILER_STATUS_SUCCESS) {
      st = rocprofiler_start_context(prof_ctx_);
    }
    if (st == ROCPROFILER_STATUS_SUCCESS) {
      prof_active_ = true;
      prof_source_ = "rocprofiler_sdk";
    } else if (require_profiler_) {
      cleanup_events();
      throw std::runtime_error("HipHardwareTimer: failed to initialize rocprofiler-sdk context.");
    }
  }

  void shutdown_profiler() {
    if (prof_active_) {
      (void)rocprofiler_stop_context(prof_ctx_);
      prof_active_ = false;
    }
  }
#elif defined(KF_HAS_ROCTRACER)
  static inline std::atomic<HipHardwareTimer*> active_roctracer_owner_{nullptr};

  static void roctracer_activity_cb(const char* begin, const char* end, void* /*arg*/) {
    HipHardwareTimer* self = active_roctracer_owner_.load();
    if (self == nullptr) return;
    std::lock_guard<std::mutex> lock(self->prof_mu_);
    const roctracer_record_t* rec = reinterpret_cast<const roctracer_record_t*>(begin);
    const roctracer_record_t* rec_end = reinterpret_cast<const roctracer_record_t*>(end);
    while (rec < rec_end) {
      if (rec->domain == ACTIVITY_DOMAIN_HIP_OPS && rec->end_ns >= rec->begin_ns) {
        self->prof_min_start_ns_ = std::min(self->prof_min_start_ns_, rec->begin_ns);
        self->prof_max_end_ns_ = std::max(self->prof_max_end_ns_, rec->end_ns);
        ++self->prof_kernel_count_;
      }
      roctracer_next_record(rec, &rec);
    }
  }

  void init_roctracer() {
    roctracer_properties_t props{};
    props.buffer_size = 64 * 1024;
    props.buffer_callback_fun = roctracer_activity_cb;
    active_roctracer_owner_.store(this);
    if (roctracer_open_pool(&props) == ROCTRACER_STATUS_SUCCESS &&
        roctracer_enable_domain_activity(ACTIVITY_DOMAIN_HIP_OPS) == ROCTRACER_STATUS_SUCCESS) {
      prof_active_ = true;
      prof_source_ = "roctracer";
    } else if (require_profiler_) {
      active_roctracer_owner_.store(nullptr);
      cleanup_events();
      throw std::runtime_error("HipHardwareTimer: failed to initialize roctracer activity pool.");
    } else {
      active_roctracer_owner_.store(nullptr);
    }
  }

  void shutdown_profiler() {
    if (prof_active_) {
      (void)roctracer_disable_domain_activity(ACTIVITY_DOMAIN_HIP_OPS);
      (void)roctracer_close_pool();
      active_roctracer_owner_.store(nullptr);
      prof_active_ = false;
    }
  }
#else
  void shutdown_profiler() {
    prof_active_ = false;
  }
#endif
};

// ---------------------------------------------------------------------------
// Canonical benchmark config & report (schema-compatible with harness.hpp)
// ---------------------------------------------------------------------------
struct BenchmarkConfig {
  int device_index = 0;
  int warmup_iters = 5;
  int timed_iters = 30;
  double tol_abs = 1e-4;
  double tol_rel_l2 = 1e-4;
  bool require_rocprofiler = false;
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
  bool hardware_timer_verified = false;
  bool rocprofiler_verified = false;
  std::string timing_source = "hip_event";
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
    os << "\"hardware_timer_verified\":" << (hardware_timer_verified ? "true" : "false") << ",";
    os << "\"rocprofiler_verified\":" << (rocprofiler_verified ? "true" : "false") << ",";
    os << "\"timing_source\":\"" << json_escape(timing_source) << "\",";
    os << "\"bytes_changed\":" << bytes_changed << ",";
    os << "\"all_finite\":" << (all_finite ? "true" : "false");
    if (!error_message.empty()) {
      os << ",\"error_message\":\"" << json_escape(error_message) << "\"";
    }
    os << "}";
    return os.str();
  }
};

// Callbacks contract for run_hip_graph_benchmark / run_hip_eager_benchmark:
//   prepare_input(stream, variant): overwrite the SAME device input buffer(s)
//   launch_fn(stream): enqueue kernel(s) under test on `stream`
//   read_output(stream): synchronize & return output bytes on host
//   verify_fn(variant, output_bytes, prev_output_bytes): compare against reference
struct HarnessCallbacks {
  std::function<void(hipStream_t, int)> prepare_input;
  std::function<void(hipStream_t)> launch_fn;
  std::function<std::vector<uint8_t>(hipStream_t)> read_output;
  std::function<DiffStats(int, const std::vector<uint8_t>&, const std::vector<uint8_t>*)> verify_fn;
};

namespace detail {

inline void populate_report_stats(BenchmarkReport& r, const std::vector<double>& samples,
                                  const HipClockInfo& clocks) {
  r.samples_us = samples;
  const StatSummary s = compute_stats(samples);
  r.median_us = s.median;
  r.mean_us = s.mean;
  r.p95_us = s.p95;
  r.iqr_us = s.iqr;
  r.min_us = s.min_val;
  r.sm_clock_mhz = clocks.gfx_clock_mhz;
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
    r.error_message = "Anti-cheat rebind failed: output bytes unchanged after input perturbation";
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

inline BenchmarkReport run_hip_graph_benchmark(const BenchmarkConfig& cfg, const HarnessCallbacks& cb) {
  KF_HIP_CK(hipSetDevice(cfg.device_index));
  BenchmarkReport report;
  report.mode = "hip_graph";

  hipStream_t stream = nullptr;
  KF_HIP_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  hipGraph_t graph = nullptr;
  hipGraphExec_t graph_exec = nullptr;

  try {
    cb.prepare_input(stream, 0);
    KF_HIP_CK(hipStreamSynchronize(stream));

    KF_HIP_CK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    cb.launch_fn(stream);
    KF_HIP_CK(hipStreamEndCapture(stream, &graph));
    KF_HIP_CK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    for (int i = 0; i < cfg.warmup_iters; ++i) {
      KF_HIP_CK(hipGraphLaunch(graph_exec, stream));
    }
    KF_HIP_CK(hipStreamSynchronize(stream));

    const std::vector<uint8_t> out_base = cb.read_output(stream);
    report.output_sha256 = sha256_hex(out_base);
    const DiffStats base_diff = cb.verify_fn(0, out_base, nullptr);

    HipHardwareTimer timer(cfg.require_rocprofiler);
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(std::max(1, cfg.timed_iters)));
    size_t observed_kernels = 0;
    bool all_hw_ok = true;
    bool all_prof_ok = true;
    std::string source = timer.timing_source();

    for (int i = 0; i < cfg.timed_iters; ++i) {
      const HipTimingSpan span = timer.measure_span(stream, [&] {
        KF_HIP_CK(hipGraphLaunch(graph_exec, stream));
      });
      samples.push_back(span.span_us);
      observed_kernels = std::max(observed_kernels, span.kernel_count);
      all_hw_ok = all_hw_ok && span.hardware_verified;
      all_prof_ok = all_prof_ok && span.profiler_verified;
      source = span.timing_source;
    }

    report.kernel_count = observed_kernels;
    report.hardware_timer_verified = (all_hw_ok && samples.size() == static_cast<size_t>(std::max(1, cfg.timed_iters)));
    report.rocprofiler_verified = (all_prof_ok && observed_kernels > 0);
    report.timing_source = source;

    // Mandatory anti-cheat perturbed-input replay through the same captured graph.
    cb.prepare_input(stream, 1);
    KF_HIP_CK(hipStreamSynchronize(stream));
    KF_HIP_CK(hipGraphLaunch(graph_exec, stream));
    KF_HIP_CK(hipStreamSynchronize(stream));

    const std::vector<uint8_t> out_rebind = cb.read_output(stream);
    DiffStats rebind_diff = cb.verify_fn(1, out_rebind, &out_base);
    if (rebind_diff.bytes_changed == 0) {
      rebind_diff.bytes_changed = count_bytes_changed(out_base, out_rebind);
    }

    detail::combine_rebind_verdict(report, base_diff, rebind_diff, cfg);
    const HipClockInfo clocks = query_hip_clocks(cfg.device_index);
    detail::populate_report_stats(report, samples, clocks);
  } catch (...) {
    if (graph_exec != nullptr) (void)hipGraphExecDestroy(graph_exec);
    if (graph != nullptr) (void)hipGraphDestroy(graph);
    (void)hipStreamDestroy(stream);
    throw;
  }

  KF_HIP_CK(hipGraphExecDestroy(graph_exec));
  KF_HIP_CK(hipGraphDestroy(graph));
  KF_HIP_CK(hipStreamDestroy(stream));
  return report;
}

inline BenchmarkReport run_hip_eager_benchmark(const BenchmarkConfig& cfg, const HarnessCallbacks& cb) {
  KF_HIP_CK(hipSetDevice(cfg.device_index));
  BenchmarkReport report;
  report.mode = "eager";

  hipStream_t stream = nullptr;
  KF_HIP_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

  try {
    cb.prepare_input(stream, 0);
    KF_HIP_CK(hipStreamSynchronize(stream));
    for (int i = 0; i < cfg.warmup_iters; ++i) {
      cb.launch_fn(stream);
    }
    KF_HIP_CK(hipStreamSynchronize(stream));
    const std::vector<uint8_t> out_base = cb.read_output(stream);
    report.output_sha256 = sha256_hex(out_base);
    const DiffStats base_diff = cb.verify_fn(0, out_base, nullptr);

    HipHardwareTimer timer(cfg.require_rocprofiler);
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(std::max(1, cfg.timed_iters)));
    size_t observed_kernels = 0;
    bool all_hw_ok = true;
    bool all_prof_ok = true;
    std::string source = timer.timing_source();
    int last_variant = 1;

    for (int i = 0; i < cfg.timed_iters; ++i) {
      const int variant = i + 1;
      last_variant = variant;
      cb.prepare_input(stream, variant);
      const HipTimingSpan span = timer.measure_span(stream, [&] {
        cb.launch_fn(stream);
      });
      samples.push_back(span.span_us);
      observed_kernels = std::max(observed_kernels, span.kernel_count);
      all_hw_ok = all_hw_ok && span.hardware_verified;
      all_prof_ok = all_prof_ok && span.profiler_verified;
      source = span.timing_source;
    }

    report.kernel_count = observed_kernels;
    report.hardware_timer_verified = (all_hw_ok && samples.size() == static_cast<size_t>(std::max(1, cfg.timed_iters)));
    report.rocprofiler_verified = (all_prof_ok && observed_kernels > 0);
    report.timing_source = source;

    const std::vector<uint8_t> out_last = cb.read_output(stream);
    DiffStats last_diff = cb.verify_fn(last_variant, out_last, &out_base);
    if (last_diff.bytes_changed == 0) {
      last_diff.bytes_changed = count_bytes_changed(out_base, out_last);
    }

    detail::combine_rebind_verdict(report, base_diff, last_diff, cfg);
    const HipClockInfo clocks = query_hip_clocks(cfg.device_index);
    detail::populate_report_stats(report, samples, clocks);
  } catch (...) {
    (void)hipStreamDestroy(stream);
    throw;
  }

  KF_HIP_CK(hipStreamDestroy(stream));
  return report;
}

}  // namespace kf
