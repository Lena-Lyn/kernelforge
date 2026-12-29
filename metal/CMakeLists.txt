# SPDX-FileCopyrightText: Copyright (c) 2026 KernelForge Contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.24)
project(kernelforge_metal LANGUAGES OBJCXX CXX)

if(NOT APPLE)
  message(FATAL_ERROR "kernelforge_metal requires macOS with Apple Silicon Metal support.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

find_program(XCRUN_BIN xcrun REQUIRED)

execute_process(
  COMMAND ${XCRUN_BIN} -sdk macosx -f metal
  OUTPUT_VARIABLE KF_METAL_CC
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE KF_METAL_RC
)
if(NOT KF_METAL_RC EQUAL 0)
  message(FATAL_ERROR "Unable to locate Metal compiler via xcrun -sdk macosx -f metal")
endif()

execute_process(
  COMMAND ${XCRUN_BIN} -sdk macosx -f metallib
  OUTPUT_VARIABLE KF_METALLIB_TOOL
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE KF_METALLIB_RC
)
if(NOT KF_METALLIB_RC EQUAL 0)
  message(FATAL_ERROR "Unable to locate metallib tool via xcrun -sdk macosx -f metallib")
endif()

# Auto-detect highest supported Metal Shading Language standard (4.0 -> 3.2 -> 3.1).
set(KF_METAL_STD "" CACHE STRING "Metal shading language standard override")
if(NOT KF_METAL_STD)
  set(_probe_src "${CMAKE_BINARY_DIR}/kf_std_probe.metal")
  file(WRITE "${_probe_src}" "kernel void kf_std_probe(device float* a [[buffer(0)]]) { a[0] = 0.0f; }\n")
  foreach(_cand metal4.0 metal3.2 metal3.1)
    execute_process(
      COMMAND ${KF_METAL_CC} -std=${_cand} -c "${_probe_src}" -o "${CMAKE_BINARY_DIR}/kf_std_probe.air"
      RESULT_VARIABLE _rc
      OUTPUT_QUIET
      ERROR_QUIET
    )
    if(_rc EQUAL 0)
      set(KF_METAL_STD "${_cand}")
      break()
    endif()
  endforeach()
  file(REMOVE "${_probe_src}" "${CMAKE_BINARY_DIR}/kf_std_probe.air")
  if(NOT KF_METAL_STD)
    message(FATAL_ERROR "Metal compiler rejected metal4.0, metal3.2, and metal3.1")
  endif()
endif()
message(STATUS "KernelForge Metal shading standard: ${KF_METAL_STD}")

function(kf_add_metallib target_name metal_source extra_flags)
  set(_air "${CMAKE_BINARY_DIR}/${target_name}.air")
  set(_lib "${CMAKE_BINARY_DIR}/${target_name}.metallib")
  add_custom_command(
    OUTPUT "${_air}"
    COMMAND ${KF_METAL_CC} -std=${KF_METAL_STD} -O3 ${extra_flags} -c "${metal_source}" -o "${_air}"
    DEPENDS "${metal_source}"
    COMMENT "Compiling Metal shader ${metal_source} (${KF_METAL_STD})"
    VERBATIM
  )
  add_custom_command(
    OUTPUT "${_lib}"
    COMMAND ${KF_METALLIB_TOOL} "${_air}" -o "${_lib}"
    DEPENDS "${_air}"
    COMMENT "Linking Metal library ${_lib}"
    VERBATIM
  )
  add_custom_target("${target_name}_lib" ALL DEPENDS "${_lib}")
endfunction()

function(kf_add_metal_bin target_name mm_source)
  add_executable(${target_name} "${mm_source}")
  target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_options(${target_name} PRIVATE -fobjc-arc -Wall -Wextra -Werror)
  target_compile_definitions(${target_name} PRIVATE KF_METAL_STD="${KF_METAL_STD}")
  target_link_libraries(${target_name} PRIVATE
    "-framework Metal"
    "-framework Foundation"
    "-framework CoreFoundation"
    "-framework IOKit"
  )
endfunction()

kf_add_metallib(kf_metal_selftest "${CMAKE_CURRENT_SOURCE_DIR}/src/kf_metal_selftest.metal" "-fno-fast-math")
kf_add_metallib(probe_metal_bw "${CMAKE_CURRENT_SOURCE_DIR}/probes/probe_metal_bw.metal" "-fno-fast-math")
kf_add_metallib(probe_metal_compute "${CMAKE_CURRENT_SOURCE_DIR}/probes/probe_metal_compute.metal" "-ffast-math")
kf_add_metallib(probe_metal_quant_matvec "${CMAKE_CURRENT_SOURCE_DIR}/probes/probe_metal_quant_matvec.metal" "-fno-fast-math")

kf_add_metal_bin(kf_metal_selftest "${CMAKE_CURRENT_SOURCE_DIR}/src/kf_metal_selftest.mm")
add_dependencies(kf_metal_selftest kf_metal_selftest_lib)

kf_add_metal_bin(probe_metal_caps "${CMAKE_CURRENT_SOURCE_DIR}/probes/probe_metal_caps.mm")

kf_add_metal_bin(probe_metal_bw "${CMAKE_CURRENT_SOURCE_DIR}/probes/probe_metal_bw.mm")
add_dependencies(probe_metal_bw probe_metal_bw_lib)

kf_add_metal_bin(probe_metal_compute "${CMAKE_CURRENT_SOURCE_DIR}/probes/probe_metal_compute.mm")
add_dependencies(probe_metal_compute probe_metal_compute_lib)

kf_add_metal_bin(probe_metal_quant_matvec "${CMAKE_CURRENT_SOURCE_DIR}/probes/probe_metal_quant_matvec.mm")
add_dependencies(probe_metal_quant_matvec probe_metal_quant_matvec_lib)
