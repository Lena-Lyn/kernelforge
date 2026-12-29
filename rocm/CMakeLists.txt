# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)

# Allow explicit override via -DKF_HIP_ARCH=gfx942 (or gfx950, gfx1100, gfx1151, gfx1201, native)
# or standard -DCMAKE_HIP_ARCHITECTURES="gfx942".
set(KF_HIP_ARCH "native" CACHE STRING
    "Target AMD GPU HIP architecture (e.g. gfx942, gfx950, gfx1100, gfx1151, gfx1201, native)")

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
  if(NOT KF_HIP_ARCH STREQUAL "native")
    set(CMAKE_HIP_ARCHITECTURES "${KF_HIP_ARCH}" CACHE STRING "Target HIP GPU architectures" FORCE)
  else()
    set(_kf_detected_arch "")
    find_program(KF_ROCM_AGENT_ENUM rocm_agent_enumerator HINTS /opt/rocm/bin /usr/bin)
    if(KF_ROCM_AGENT_ENUM)
      execute_process(
        COMMAND "${KF_ROCM_AGENT_ENUM}" -t GPU
        OUTPUT_VARIABLE _kf_agents_out
        ERROR_QUIET
        RESULT_VARIABLE _kf_agents_rc
        OUTPUT_STRIP_TRAILING_WHITESPACE
      )
      if(_kf_agents_rc EQUAL 0 AND _kf_agents_out)
        string(REGEX REPLACE "\r?\n" ";" _kf_agent_list "${_kf_agents_out}")
        foreach(_agent IN LISTS _kf_agent_list)
          string(STRIP "${_agent}" _agent_clean)
          if(_agent_clean MATCHES "^gfx[0-9]+[a-z0-9]*$" AND NOT _agent_clean STREQUAL "gfx000")
            set(_kf_detected_arch "${_agent_clean}")
            break()
          endif()
        endforeach()
      endif()
    endif()

    if(NOT _kf_detected_arch)
      find_program(KF_ROCMINFO rocminfo HINTS /opt/rocm/bin /usr/bin)
      if(KF_ROCMINFO)
        execute_process(
          COMMAND "${KF_ROCMINFO}"
          OUTPUT_VARIABLE _kf_rocminfo_out
          ERROR_QUIET
          RESULT_VARIABLE _kf_rocminfo_rc
        )
        if(_kf_rocminfo_rc EQUAL 0 AND _kf_rocminfo_out)
          string(REGEX MATCHALL "Name:[ \t]+gfx[0-9]+[a-z0-9]*" _kf_gfx_matches "${_kf_rocminfo_out}")
          foreach(_match IN LISTS _kf_gfx_matches)
            string(REGEX MATCH "gfx[0-9]+[a-z0-9]*" _gfx_name "${_match}")
            if(_gfx_name AND NOT _gfx_name STREQUAL "gfx000")
              set(_kf_detected_arch "${_gfx_name}")
              break()
            endif()
          endforeach()
        endif()
      endif()
    endif()

    if(_kf_detected_arch)
      set(CMAKE_HIP_ARCHITECTURES "${_kf_detected_arch}" CACHE STRING "Target HIP GPU architectures" FORCE)
      set(KF_HIP_ARCH "${_kf_detected_arch}" CACHE STRING "Detected HIP architecture" FORCE)
      message(STATUS "KernelForge ROCm: auto-detected HIP arch ${_kf_detected_arch}")
    else()
      message(FATAL_ERROR
        "KernelForge ROCm: could not auto-detect AMD GPU architecture via rocm_agent_enumerator or rocminfo. "
        "Specify -DKF_HIP_ARCH=<arch> (supported families: CDNA3 gfx942, CDNA4 gfx950, "
        "RDNA3 gfx1100, Strix Halo APU gfx1151, RDNA4 gfx1201).")
    endif()
  endif()
endif()

foreach(_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
  if(NOT _arch MATCHES "^gfx[0-9]+[a-z0-9]*$")
    message(FATAL_ERROR
      "KernelForge ROCm: invalid HIP architecture '${_arch}'. "
      "Expected pattern gfx<digits>[suffix] (e.g. gfx942, gfx950, gfx1100, gfx1151, gfx1201).")
  endif()
endforeach()

project(kernelforge_rocm VERSION 0.1.0 LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

message(STATUS "KernelForge ROCm: building for CMAKE_HIP_ARCHITECTURES=${CMAKE_HIP_ARCHITECTURES}")

# ---------------------------------------------------------------------------
# HIP Runtime & optional rocprofiler-sdk / roctracer hardware timing hooks
# ---------------------------------------------------------------------------
find_package(hip REQUIRED HINTS /opt/rocm /opt/rocm/hip)

option(KF_ENABLE_ROCPROFILER "Enable optional rocprofiler-sdk or roctracer hardware timing hooks" ON)
set(KF_HAS_ROCPROFILER_SDK FALSE)
set(KF_HAS_ROCTRACER FALSE)

if(KF_ENABLE_ROCPROFILER)
  find_package(rocprofiler-sdk CONFIG QUIET HINTS /opt/rocm /opt/rocm/lib/cmake/rocprofiler-sdk)
  if(rocprofiler-sdk_FOUND)
    set(KF_HAS_ROCPROFILER_SDK TRUE)
    message(STATUS "KernelForge ROCm: found rocprofiler-sdk CMake package")
  else()
    find_path(KF_ROCPROFILER_SDK_INCLUDE_DIR
      NAMES rocprofiler-sdk/rocprofiler.h
      HINTS /opt/rocm/include /usr/include
    )
    find_library(KF_ROCPROFILER_SDK_LIBRARY
      NAMES rocprofiler-sdk
      HINTS /opt/rocm/lib /opt/rocm/lib64 /usr/lib /usr/lib64
    )
    if(KF_ROCPROFILER_SDK_INCLUDE_DIR AND KF_ROCPROFILER_SDK_LIBRARY)
      set(KF_HAS_ROCPROFILER_SDK TRUE)
      message(STATUS "KernelForge ROCm: found rocprofiler-sdk at ${KF_ROCPROFILER_SDK_LIBRARY}")
    else()
      find_path(KF_ROCTRACER_INCLUDE_DIR
        NAMES roctracer/roctracer.h roctracer.h
        HINTS /opt/rocm/include /usr/include
      )
      find_library(KF_ROCTRACER_LIBRARY
        NAMES roctracer64 roctracer
        HINTS /opt/rocm/lib /opt/rocm/lib64 /usr/lib /usr/lib64
      )
      if(KF_ROCTRACER_INCLUDE_DIR AND KF_ROCTRACER_LIBRARY)
        set(KF_HAS_ROCTRACER TRUE)
        message(STATUS "KernelForge ROCm: found roctracer at ${KF_ROCTRACER_LIBRARY}")
      else()
        message(STATUS "KernelForge ROCm: no rocprofiler-sdk/roctracer found; using strict hipEvent hardware timing")
      endif()
    endif()
  endif()
endif()

# ---------------------------------------------------------------------------
# Interface headers & target wiring
# ---------------------------------------------------------------------------
add_library(kf_hip_headers INTERFACE)
target_include_directories(kf_hip_headers INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(kf_hip_headers INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall -Wextra>
)

if(KF_HAS_ROCPROFILER_SDK)
  target_compile_definitions(kf_hip_headers INTERFACE KF_HAS_ROCPROFILER_SDK=1)
  if(TARGET rocprofiler-sdk::rocprofiler-sdk)
    target_link_libraries(kf_hip_headers INTERFACE rocprofiler-sdk::rocprofiler-sdk)
  else()
    target_include_directories(kf_hip_headers INTERFACE "${KF_ROCPROFILER_SDK_INCLUDE_DIR}")
    target_link_libraries(kf_hip_headers INTERFACE "${KF_ROCPROFILER_SDK_LIBRARY}")
  endif()
elseif(KF_HAS_ROCTRACER)
  target_compile_definitions(kf_hip_headers INTERFACE KF_HAS_ROCTRACER=1)
  target_include_directories(kf_hip_headers INTERFACE "${KF_ROCTRACER_INCLUDE_DIR}")
  target_link_libraries(kf_hip_headers INTERFACE "${KF_ROCTRACER_LIBRARY}")
endif()

function(kf_configure_hip_probe TARGET_NAME SOURCE_FILE)
  set_source_files_properties("${SOURCE_FILE}" PROPERTIES LANGUAGE HIP)
  add_executable(${TARGET_NAME} "${SOURCE_FILE}")
  target_link_libraries(${TARGET_NAME} PRIVATE kf_hip_headers hip::host ${CMAKE_DL_LIBS})
  set_target_properties(${TARGET_NAME} PROPERTIES
    BUILD_RPATH "/opt/rocm/lib;/opt/rocm/lib64"
    INSTALL_RPATH "/opt/rocm/lib;/opt/rocm/lib64"
  )
endfunction()

# ---------------------------------------------------------------------------
# Hardware calibration probe executables
# ---------------------------------------------------------------------------
kf_configure_hip_probe(probe_hip_caps probes/probe_hip_caps.hip)
kf_configure_hip_probe(probe_hip_bw probes/probe_hip_bw.hip)
kf_configure_hip_probe(probe_hip_mfma_wmma probes/probe_hip_mfma_wmma.hip)
