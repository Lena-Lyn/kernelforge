// SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Header-only CUPTI Activity API GPU kernel timer (CUDA 12.x / 13.x).
// Strictly refuses silent fallback to wall-clock / cudaEvent timing: if CUPTI
// cannot subscribe, enable kernel activity tracking, flush buffers, or capture
// at least one kernel record, CuptiError is thrown loudly.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cupti.h>

#ifdef _WIN32
#include <malloc.h>
#endif

#ifndef KF_CUPTI_KERNEL_STRUCT
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13020
#define KF_CUPTI_KERNEL_STRUCT CUpti_ActivityKernel11
#elif defined(CUDA_VERSION) && CUDA_VERSION >= 13000
#define KF_CUPTI_KERNEL_STRUCT CUpti_ActivityKernel10
#else
#define KF_CUPTI_KERNEL_STRUCT CUpti_ActivityKernel9
#endif
#endif

namespace kf {

class CuptiError : public std::runtime_error {
 public:
  explicit CuptiError(const std::string& msg) : std::runtime_error(msg) {}
};

inline std::string cupti_result_message(CUptiResult rc, const char* expr) {
  const char* err_str = nullptr;
  cuptiGetResultString(rc, &err_str);
  return std::string("CUPTI error ") + (err_str ? err_str : "UNKNOWN") + " (" +
         std::to_string(static_cast<int>(rc)) + ") in " + expr;
}

inline void cupti_check(CUptiResult rc, const char* expr) {
  if (rc != CUPTI_SUCCESS) {
    throw CuptiError(cupti_result_message(rc, expr));
  }
}

#define KF_CUPTI_CHECK(expr) ::kf::cupti_check((expr), #expr)

struct KernelActivityRecord {
  std::string name;
  uint32_t device_id = 0;
  uint32_t context_id = 0;
  uint32_t stream_id = 0;
  uint32_t correlation_id = 0;
  uint64_t start_ns = 0;
  uint64_t end_ns = 0;

  double duration_us() const {
    return end_ns >= start_ns ? static_cast<double>(end_ns - start_ns) / 1000.0 : 0.0;
  }
};

struct ActivitySpan {
  uint64_t min_start_ns = 0;
  uint64_t max_end_ns = 0;
  double span_us = 0.0;
  double sum_kernel_us = 0.0;
  size_t kernel_count = 0;
  size_t dropped_records = 0;
  std::vector<KernelActivityRecord> records;
};

enum class CuptiActivityMode {
  ConcurrentKernel,
  Kernel,
};

namespace detail {

constexpr size_t kCuptiBufferSize = 2u * 1024u * 1024u;
constexpr size_t kCuptiBufferAlign = 8u;

inline uint8_t* cupti_alloc_buffer() {
#ifdef _WIN32
  void* ptr = _aligned_malloc(kCuptiBufferSize, kCuptiBufferAlign);
#else
  void* ptr = nullptr;
  if (posix_memalign(&ptr, kCuptiBufferAlign, kCuptiBufferSize) != 0) ptr = nullptr;
#endif
  if (!ptr) throw CuptiError("Failed to allocate CUPTI activity buffer");
  return static_cast<uint8_t*>(ptr);
}

inline void cupti_free_buffer(uint8_t* ptr) {
  if (!ptr) return;
#ifdef _WIN32
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

struct CuptiGlobalState {
  std::mutex mutex;
  bool callbacks_registered = false;
  bool enabled = false;
  CUpti_ActivityKind active_kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
  std::vector<KernelActivityRecord> records;
  size_t dropped_records = 0;
  std::string last_callback_error;
};

inline CuptiGlobalState& cupti_state() {
  static CuptiGlobalState state;
  return state;
}

inline void CUPTIAPI cupti_buffer_requested(uint8_t** buffer, size_t* size, size_t* max_num_records) {
  try {
    *buffer = cupti_alloc_buffer();
    *size = kCuptiBufferSize;
    *max_num_records = 0;
  } catch (const std::exception& ex) {
    auto& st = cupti_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.last_callback_error = ex.what();
    *buffer = nullptr;
    *size = 0;
    *max_num_records = 0;
  }
}

inline void CUPTIAPI cupti_buffer_completed(CUcontext ctx, uint32_t stream_id, uint8_t* buffer,
                                            size_t /*size*/, size_t valid_size) {
  auto& st = cupti_state();
  if (valid_size > 0 && buffer != nullptr) {
    CUpti_Activity* record = nullptr;
    for (;;) {
      const CUptiResult status = cuptiActivityGetNextRecord(buffer, valid_size, &record);
      if (status == CUPTI_SUCCESS) {
        if (record->kind == CUPTI_ACTIVITY_KIND_KERNEL ||
            record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
          const auto* kr = reinterpret_cast<const KF_CUPTI_KERNEL_STRUCT*>(record);
          KernelActivityRecord item;
          item.name = kr->name ? kr->name : "";
          item.device_id = kr->deviceId;
          item.context_id = kr->contextId;
          item.stream_id = kr->streamId;
          item.correlation_id = kr->correlationId;
          item.start_ns = kr->start;
          item.end_ns = kr->end;
          std::lock_guard<std::mutex> lock(st.mutex);
          st.records.push_back(std::move(item));
        }
      } else if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) {
        break;
      } else {
        std::lock_guard<std::mutex> lock(st.mutex);
        st.last_callback_error = cupti_result_message(status, "cuptiActivityGetNextRecord");
        break;
      }
    }
  }

  size_t dropped = 0;
  const CUptiResult drop_rc = cuptiActivityGetNumDroppedRecords(ctx, stream_id, &dropped);
  if (drop_rc == CUPTI_SUCCESS && dropped > 0) {
    std::lock_guard<std::mutex> lock(st.mutex);
    st.dropped_records += dropped;
  }
  cupti_free_buffer(buffer);
}

inline CUpti_ActivityKind to_activity_kind(CuptiActivityMode mode) {
  return mode == CuptiActivityMode::Kernel ? CUPTI_ACTIVITY_KIND_KERNEL
                                           : CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
}

}  // namespace detail

class CuptiActivityTimer {
 public:
  explicit CuptiActivityTimer(CuptiActivityMode mode = CuptiActivityMode::ConcurrentKernel)
      : mode_(mode), kind_(detail::to_activity_kind(mode)) {}

  ~CuptiActivityTimer() {
    try {
      disable();
    } catch (...) {
      // Never terminate from a destructor during stack unwinding.
    }
  }

  CuptiActivityTimer(const CuptiActivityTimer&) = delete;
  CuptiActivityTimer& operator=(const CuptiActivityTimer&) = delete;

  void enable() {
    auto& st = detail::cupti_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.callbacks_registered) {
      KF_CUPTI_CHECK(cuptiActivityRegisterCallbacks(detail::cupti_buffer_requested,
                                                    detail::cupti_buffer_completed));
      st.callbacks_registered = true;
    }
    if (st.enabled && st.active_kind != kind_) {
      KF_CUPTI_CHECK(cuptiActivityDisable(st.active_kind));
      st.enabled = false;
    }
    if (!st.enabled) {
      KF_CUPTI_CHECK(cuptiActivityEnable(kind_));
      st.active_kind = kind_;
      st.enabled = true;
    }
    active_ = true;
  }

  void disable() {
    if (!active_) return;
    auto& st = detail::cupti_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (st.enabled && st.active_kind == kind_) {
      cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
      KF_CUPTI_CHECK(cuptiActivityDisable(kind_));
      st.enabled = false;
    }
    active_ = false;
  }

  void begin_window(cudaStream_t stream = nullptr) {
    if (!active_) enable();
    if (stream != nullptr) {
      const cudaError_t sync_rc = cudaStreamSynchronize(stream);
      if (sync_rc != cudaSuccess) {
        throw CuptiError(std::string("cudaStreamSynchronize before CUPTI window failed: ") +
                         cudaGetErrorString(sync_rc));
      }
    } else {
      const cudaError_t sync_rc = cudaDeviceSynchronize();
      if (sync_rc != cudaSuccess) {
        throw CuptiError(std::string("cudaDeviceSynchronize before CUPTI window failed: ") +
                         cudaGetErrorString(sync_rc));
      }
    }
    KF_CUPTI_CHECK(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    auto& st = detail::cupti_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    st.records.clear();
    st.dropped_records = 0;
    st.last_callback_error.clear();
  }

  ActivitySpan end_window(cudaStream_t stream = nullptr, uint32_t stream_id_filter = 0,
                          bool require_non_empty = true) {
    if (stream != nullptr) {
      const cudaError_t sync_rc = cudaStreamSynchronize(stream);
      if (sync_rc != cudaSuccess) {
        throw CuptiError(std::string("cudaStreamSynchronize after CUPTI window failed: ") +
                         cudaGetErrorString(sync_rc));
      }
    } else {
      const cudaError_t sync_rc = cudaDeviceSynchronize();
      if (sync_rc != cudaSuccess) {
        throw CuptiError(std::string("cudaDeviceSynchronize after CUPTI window failed: ") +
                         cudaGetErrorString(sync_rc));
      }
    }

    KF_CUPTI_CHECK(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));

    std::vector<KernelActivityRecord> captured;
    size_t dropped = 0;
    std::string cb_err;
    {
      auto& st = detail::cupti_state();
      std::lock_guard<std::mutex> lock(st.mutex);
      captured = std::move(st.records);
      st.records.clear();
      dropped = st.dropped_records;
      st.dropped_records = 0;
      cb_err = std::move(st.last_callback_error);
      st.last_callback_error.clear();
    }

    if (!cb_err.empty()) {
      throw CuptiError("CUPTI activity callback failure: " + cb_err);
    }
    if (dropped > 0) {
      throw CuptiError("CUPTI dropped " + std::to_string(dropped) +
                       " activity records; refusing incomplete timing");
    }

    ActivitySpan span;
    span.dropped_records = dropped;
    span.min_start_ns = std::numeric_limits<uint64_t>::max();
    span.max_end_ns = 0;

    for (auto& rec : captured) {
      if (stream_id_filter != 0 && rec.stream_id != stream_id_filter) continue;
      if (rec.end_ns < rec.start_ns) {
        throw CuptiError("CUPTI returned invalid kernel timestamps (end < start) for " + rec.name);
      }
      span.min_start_ns = std::min(span.min_start_ns, rec.start_ns);
      span.max_end_ns = std::max(span.max_end_ns, rec.end_ns);
      span.sum_kernel_us += rec.duration_us();
      span.records.push_back(std::move(rec));
    }

    span.kernel_count = span.records.size();
    if (span.kernel_count == 0) {
      span.min_start_ns = 0;
      span.max_end_ns = 0;
      if (require_non_empty) {
        throw CuptiError(
            "CUPTI captured zero kernel activity records; refusing silent fallback to wall-clock timing");
      }
      return span;
    }

    span.span_us = static_cast<double>(span.max_end_ns - span.min_start_ns) / 1000.0;
    return span;
  }

  template <typename LaunchFn>
  ActivitySpan measure_span(cudaStream_t stream, LaunchFn&& launch_fn, uint32_t stream_id_filter = 0) {
    begin_window(stream);
    launch_fn();
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      throw CuptiError(std::string("CUDA launch error inside CUPTI window: ") +
                       cudaGetErrorString(err));
    }
    return end_window(stream, stream_id_filter, /*require_non_empty=*/true);
  }

  CuptiActivityMode mode() const { return mode_; }

 private:
  CuptiActivityMode mode_;
  CUpti_ActivityKind kind_;
  bool active_ = false;
};

}  // namespace kf
