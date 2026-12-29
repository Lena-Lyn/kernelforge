# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)

# Disable CMake's implicit -arch flag when not explicitly supplied so that
# -gencode arch=compute_<CC>a,code=[compute_<CC>a,sm_<CC>a] is never duplicated.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES OFF CACHE STRING "Explicitly managed via KF_CUDA_ARCH" FORCE)
endif()

project(kernelforge_cpp VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# Architecture detection (multi-arch: 89, 90a, 100a, 103a, 120a, native, ...)
# ---------------------------------------------------------------------------
set(KF_CUDA_ARCH "native" CACHE STRING
    "Target CUDA architecture code (e.g. 120a, 100a, 103a, 90a, 89, native)")

if(KF_CUDA_ARCH STREQUAL "native" AND CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "OFF")
  list(GET CMAKE_CUDA_ARCHITECTURES 0 _kf_first_cmake_arch)
  set(KF_CUDA_ARCH "${_kf_first_cmake_arch}")
endif()

if(KF_CUDA_ARCH STREQUAL "native")
  find_program(KF_NVIDIA_SMI nvidia-smi HINTS /usr/lib/wsl/lib /usr/bin "$ENV{SystemRoot}/System32")
  if(KF_NVIDIA_SMI)
    execute_process(
      COMMAND "${KF_NVIDIA_SMI}" --query-gpu=compute_cap --format=csv,noheader
      OUTPUT_VARIABLE _kf_smi_cc
      ERROR_QUIET
      RESULT_VARIABLE _kf_smi_rc
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_kf_smi_rc EQUAL 0 AND _kf_smi_cc)
      string(REGEX MATCH "([0-9]+)\\.([0-9]+)" _kf_cc_match "${_kf_smi_cc}")
      if(_kf_cc_match)
        set(_kf_major "${CMAKE_MATCH_1}")
        set(_kf_minor "${CMAKE_MATCH_2}")
        set(_kf_base "${_kf_major}${_kf_minor}")
        if(_kf_major GREATER_EQUAL 9)
          set(KF_CUDA_ARCH "${_kf_base}a")
        else()
          set(KF_CUDA_ARCH "${_kf_base}")
        endif()
        message(STATUS "KernelForge: auto-detected GPU compute_cap ${_kf_major}.${_kf_minor} -> KF_CUDA_ARCH=${KF_CUDA_ARCH}")
      endif()
    endif()
  endif()
endif()

if(KF_CUDA_ARCH STREQUAL "native")
  message(FATAL_ERROR
    "KernelForge: could not auto-detect GPU compute capability via nvidia-smi. "
    "Specify -DKF_CUDA_ARCH=<arch> (e.g. 120a, 100a, 103a, 90a, 89).")
endif()

string(REGEX MATCH "^([0-9]+)(a|f)?$" _kf_arch_valid "${KF_CUDA_ARCH}")
if(NOT _kf_arch_valid)
  message(FATAL_ERROR
    "KernelForge: invalid KF_CUDA_ARCH='${KF_CUDA_ARCH}'. Expected digits with optional 'a'/'f' suffix (e.g. 120a, 100a, 103a, 90a, 89).")
endif()

set(KF_ARCH_BASE "${CMAKE_MATCH_1}")
set(KF_ARCH_SUFFIX "${CMAKE_MATCH_2}")
math(EXPR KF_ARCH_NUM "${KF_ARCH_BASE} * 10")
set(KF_GENCODE_ARCH "${KF_ARCH_BASE}${KF_ARCH_SUFFIX}")

message(STATUS "KernelForge: building for compute_${KF_GENCODE_ARCH} / sm_${KF_GENCODE_ARCH} (numeric=${KF_ARCH_NUM})")

# ---------------------------------------------------------------------------
# CUDA Toolkit & CUPTI discovery (Linux + Windows)
# ---------------------------------------------------------------------------
find_package(CUDAToolkit REQUIRED)

if(DEFINED CUDAToolkit_ROOT AND CUDAToolkit_ROOT)
  set(_kf_cuda_root "${CUDAToolkit_ROOT}")
elseif(DEFINED CUDAToolkit_BIN_DIR AND CUDAToolkit_BIN_DIR)
  get_filename_component(_kf_cuda_root "${CUDAToolkit_BIN_DIR}/.." ABSOLUTE)
elseif(DEFINED CUDAToolkit_TARGET_DIR AND CUDAToolkit_TARGET_DIR)
  if(EXISTS "${CUDAToolkit_TARGET_DIR}/extras/CUPTI")
    set(_kf_cuda_root "${CUDAToolkit_TARGET_DIR}")
  else()
    get_filename_component(_kf_cuda_root "${CUDAToolkit_TARGET_DIR}/../.." ABSOLUTE)
  endif()
elseif(DEFINED ENV{CUDA_PATH})
  file(TO_CMAKE_PATH "$ENV{CUDA_PATH}" _kf_cuda_root)
endif()

find_path(KF_CUPTI_INCLUDE_DIR
  NAMES cupti.h
  HINTS
    "${_kf_cuda_root}/extras/CUPTI/include"
    "${CUDAToolkit_TARGET_DIR}/extras/CUPTI/include"
    "$ENV{CUDA_PATH}/extras/CUPTI/include"
    ${CUDAToolkit_INCLUDE_DIRS}
    "${_kf_cuda_root}/include"
    "${CUDAToolkit_TARGET_DIR}/include"
  NO_DEFAULT_PATH
)
if(NOT KF_CUPTI_INCLUDE_DIR)
  find_path(KF_CUPTI_INCLUDE_DIR NAMES cupti.h)
endif()

if(WIN32)
  find_library(KF_CUPTI_LIBRARY
    NAMES cupti
    HINTS
      "${_kf_cuda_root}/extras/CUPTI/lib/x64"
      "${_kf_cuda_root}/extras/CUPTI/lib64"
      "${_kf_cuda_root}/lib/x64"
      ${CUDAToolkit_LIBRARY_DIR}
    NO_DEFAULT_PATH
  )
  if(NOT KF_CUPTI_LIBRARY)
    find_library(KF_CUPTI_LIBRARY NAMES cupti)
  endif()
  file(GLOB _kf_cupti_dlls
    "${_kf_cuda_root}/extras/CUPTI/lib/x64/cupti*.dll"
    "${_kf_cuda_root}/bin/cupti*.dll"
    "${_kf_cuda_root}/bin/x64/cupti*.dll"
  )
else()
  find_library(KF_CUPTI_LIBRARY
    NAMES cupti
    HINTS
      "${CUDAToolkit_TARGET_DIR}/lib"
      "${_kf_cuda_root}/lib64"
      "${CUDAToolkit_LIBRARY_DIR}"
      "${_kf_cuda_root}/extras/CUPTI/lib64"
    NO_DEFAULT_PATH
  )
  if(NOT KF_CUPTI_LIBRARY)
    find_library(KF_CUPTI_LIBRARY NAMES cupti)
  endif()
endif()

if(NOT KF_CUPTI_INCLUDE_DIR OR NOT KF_CUPTI_LIBRARY)
  message(FATAL_ERROR
    "KernelForge: CUPTI not found (include='${KF_CUPTI_INCLUDE_DIR}', lib='${KF_CUPTI_LIBRARY}'). "
    "Ensure the CUDA Toolkit CUPTI headers and library are installed.")
endif()

get_filename_component(KF_CUPTI_LIB_DIR "${KF_CUPTI_LIBRARY}" DIRECTORY)
message(STATUS "KernelForge: CUPTI include=${KF_CUPTI_INCLUDE_DIR}")
message(STATUS "KernelForge: CUPTI library=${KF_CUPTI_LIBRARY}")

# Auto-detect the highest non-deprecated CUpti_ActivityKernel<N> struct in cupti_activity.h
set(KF_CUPTI_KERNEL_STRUCT "" CACHE STRING
    "Override CUPTI kernel activity record struct (e.g. CUpti_ActivityKernel11)")

if(NOT KF_CUPTI_KERNEL_STRUCT AND EXISTS "${KF_CUPTI_INCLUDE_DIR}/cupti_activity.h")
  file(READ "${KF_CUPTI_INCLUDE_DIR}/cupti_activity.h" _kf_cupti_hdr)
  # Match declarations defining CUpti_ActivityKernel<N> as a typedef end token
  string(REGEX MATCHALL "}[ \t\r\n]*CUpti_ActivityKernel([0-9]+)[ \t\r\n]*;" _kf_k_matches "${_kf_cupti_hdr}")
  set(_kf_max_ver 0)
  foreach(_m IN LISTS _kf_k_matches)
    string(REGEX MATCH "CUpti_ActivityKernel([0-9]+)" _ver_match "${_m}")
    string(REGEX REPLACE "[^0-9]" "" _ver_num "${_ver_match}")
    if(_ver_num GREATER _kf_max_ver)
      set(_kf_max_ver "${_ver_num}")
    endif()
  endforeach()
  if(_kf_max_ver GREATER 0)
    set(KF_CUPTI_KERNEL_STRUCT "CUpti_ActivityKernel${_kf_max_ver}")
    message(STATUS "KernelForge: auto-detected active CUPTI kernel record struct: ${KF_CUPTI_KERNEL_STRUCT}")
  endif()
endif()

# ---------------------------------------------------------------------------
# Interface library for shared headers & flags
# ---------------------------------------------------------------------------
add_library(kf_headers INTERFACE)
target_include_directories(kf_headers INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CUDAToolkit_INCLUDE_DIRS}"
)
target_compile_definitions(kf_headers INTERFACE
  KF_TARGET_ARCH_NUMERIC=${KF_ARCH_NUM}
)
target_compile_options(kf_headers INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${KF_GENCODE_ARCH},code=[compute_${KF_GENCODE_ARCH},sm_${KF_GENCODE_ARCH}]>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/Zc:__cplusplus /Zc:preprocessor /utf-8 /EHsc /W3>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:__cplusplus -Xcompiler=/Zc:preprocessor -Xcompiler=/utf-8 -Xcompiler=/EHsc -Xcompiler=/W3>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall -Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-lineinfo>
)

if(KF_CUPTI_KERNEL_STRUCT)
  target_compile_definitions(kf_headers INTERFACE KF_CUPTI_KERNEL_STRUCT=${KF_CUPTI_KERNEL_STRUCT})
endif()

add_library(kf_cupti INTERFACE)
target_include_directories(kf_cupti INTERFACE "${KF_CUPTI_INCLUDE_DIR}")
target_link_libraries(kf_cupti INTERFACE "${KF_CUPTI_LIBRARY}")

function(kf_configure_binary TARGET_NAME USES_CUPTI)
  target_link_libraries(${TARGET_NAME} PRIVATE kf_headers CUDA::cudart ${CMAKE_DL_LIBS})
  if(USES_CUPTI)
    target_link_libraries(${TARGET_NAME} PRIVATE kf_cupti)
    if(WIN32 AND _kf_cupti_dlls)
      foreach(_dll IN LISTS _kf_cupti_dlls)
        add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:${TARGET_NAME}>"
          COMMENT "Copying CUPTI runtime DLL ${_dll} for ${TARGET_NAME}"
        )
      endforeach()
    endif()
  endif()
  if(NOT WIN32)
    set(_rpaths "${CUDAToolkit_LIBRARY_DIR}")
    if(USES_CUPTI)
      list(APPEND _rpaths "${KF_CUPTI_LIB_DIR}")
    endif()
    list(REMOVE_DUPLICATES _rpaths)
    set_target_properties(${TARGET_NAME} PROPERTIES
      BUILD_RPATH "${_rpaths}"
      INSTALL_RPATH "${_rpaths}"
    )
  endif()
endfunction()

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
add_executable(kf_cupti_selftest src/kf_cupti_selftest.cu)
kf_configure_binary(kf_cupti_selftest TRUE)

add_executable(probe_device_caps probes/probe_device_caps.cu)
kf_configure_binary(probe_device_caps FALSE)

if(KF_ARCH_NUM GREATER_EQUAL 800)
  add_executable(probe_mma_sm120 probes/probe_mma_sm120.cu)
  kf_configure_binary(probe_mma_sm120 FALSE)
else()
  message(STATUS "KernelForge: skipping probe_mma_sm120 (requires compute capability >= 8.0)")
endif()

if(KF_ARCH_NUM GREATER_EQUAL 900)
  add_executable(pdl_race_control acceptance/pdl_race_control.cu)
  kf_configure_binary(pdl_race_control FALSE)
else()
  message(STATUS "KernelForge: skipping pdl_race_control (requires compute capability >= 9.0)")
endif()

# 9 portable microbenchmark probes adapted from NVlabs/kda
add_executable(fixed_costs probes/fixed_costs.cu)
kf_configure_binary(fixed_costs TRUE)

set(_kf_standard_probes
  op_latency
  cluster_sync_latency
  ldg_sweep
  fma_and_read
  launch_cost
  cross_sm_sync
  cluster_occupancy
  tma_sweep
)

foreach(_probe IN LISTS _kf_standard_probes)
  add_executable(${_probe} "probes/${_probe}.cu")
  kf_configure_binary(${_probe} FALSE)
endforeach()
