# Gemma tensor implementation plus a compatibility executable. The unified
# engine links sg_core and shares native runtime/matrix services with Qwen.
cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 61)
endif()

project(strata_gemma4 VERSION 0.1.0 LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(SG_PORTABLE "Build an AVX2-baseline binary with the static MSVC runtime" ON)
set(SG_LLAMA_DIR "" CACHE PATH "Pinned llama.cpp checkout containing ggml/")

foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "-.*$" "" _base "${_arch}")
  if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
    continue()
  endif()
  if(_base LESS 60)
    message(FATAL_ERROR "strata-gemma4 needs compute capability 6.0 or newer")
  endif()
endforeach()

if(NOT SG_LLAMA_DIR OR NOT EXISTS "${SG_LLAMA_DIR}/ggml/src/ggml-cuda/mmq.cuh")
  message(FATAL_ERROR "Set -DSG_LLAMA_DIR=<llama.cpp checkout at commit 3cf03257f219afbe7334045ff7c6a06ac68c627d>")
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/cuda_resources.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/cpu_executor.cmake")

if(SG_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/O2> $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
                      $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
                      $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
if(SG_PORTABLE)
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  foreach(_flag GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
    set(${_flag} ON CACHE BOOL "" FORCE)
  endforeach()
else()
  set(GGML_NATIVE ON CACHE BOOL "" FORCE)
endif()
if(NOT TARGET ggml-base)
  add_subdirectory("${SG_LLAMA_DIR}/ggml" "${CMAKE_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)
endif()

set(_gg "${SG_LLAMA_DIR}/ggml")
set(_ggcuda "${_gg}/src/ggml-cuda")
# Capability-based matrix dispatch. IQ2_M files are mixtures of these tensor
# types (commonly IQ2_XXS/IQ2_S gate-up plus IQ4_NL down); no Q6 conversion is
# performed. IQ4_NL and the K quants take their native GGUF representations too.
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/mmq_backend.cmake")
strata_add_mmq_backend("${SG_LLAMA_DIR}")
add_library(sg_mmq STATIC src/mmq.cu)
target_include_directories(sg_mmq PRIVATE "${_gg}/include" "${_gg}/src" "${_ggcuda}")
target_compile_options(sg_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;-use_fast_math>)
if(MSVC)
  target_compile_options(sg_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()
target_link_libraries(sg_mmq PUBLIC strata_mmq_backend)

# Decode uses the packed GGUF tensors directly. The slot kernel launches up to
# eight cached experts together, reducing launch gaps on small Pascal GPUs.
add_library(sg_native STATIC src/native_mmvq.cu src/iq_kernels.cu)
target_include_directories(sg_native PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
                           PRIVATE "${_gg}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(sg_native PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
target_link_libraries(sg_native PUBLIC CUDA::cudart)

set(_sg_iq_avx2 "${CMAKE_CURRENT_SOURCE_DIR}/../../src/kernels/cpu/iq_avx2.cpp")

add_library(sg_core STATIC
  src/engine.cpp
  src/phase_affinity.cpp
  src/vmm.cpp
  src/elastic_kv.cpp
  src/gemma4.cpp
  src/cpu_experts.cpp
  src/cpu_iq2_prepack.cpp
  "${_sg_iq_avx2}"
  src/kernels.cu
  src/conversation_memory.cpp
  src/draft_policy.cpp
  src/suffix_drafter.cpp)
target_include_directories(sg_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
                           "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/../../include"
                           "${_gg}/include" "${_gg}/src")
target_compile_definitions(sg_core PRIVATE STRATA_VERSION="gemma4-pascal-${PROJECT_VERSION}")
target_compile_options(sg_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
if(MSVC)
  set_source_files_properties("${_sg_iq_avx2}" PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/cpu_iq2_prepack.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  set_source_files_properties("${_sg_iq_avx2}" PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/cpu_iq2_prepack.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
target_link_libraries(sg_core PUBLIC sg_mmq sg_native ggml-cpu ggml-base CUDA::cublas CUDA::cudart
                                             Threads::Threads)
set_target_properties(sg_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(strata-gemma4 src/main.cpp)
target_link_libraries(strata-gemma4 PRIVATE sg_core)
target_compile_definitions(strata-gemma4 PRIVATE STRATA_VERSION="gemma4-pascal-${PROJECT_VERSION}")

# Host-only lossless cache parity and optional DRAM microbenchmark. No model or GPU needed.
add_executable(sg_cpu_iq2_prepack_test EXCLUDE_FROM_ALL
  tests/cpu_iq2_prepack_test.cpp src/cpu_iq2_prepack.cpp src/cpu_experts.cpp "${_sg_iq_avx2}")
target_include_directories(sg_cpu_iq2_prepack_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../include" "${_gg}/include" "${_gg}/src")
target_link_libraries(sg_cpu_iq2_prepack_test PRIVATE ggml-cpu ggml-base strata_cpu_executor)

# Host-only and excluded from the default build: it verifies topology-derived masks, live phase changes and restore.
add_executable(sg_phase_affinity_test EXCLUDE_FROM_ALL
  src/phase_affinity.cpp
  src/phase_affinity_test.cpp)
target_include_directories(sg_phase_affinity_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

# Synthetic GPU gate for the opt-in global Q8 KV format. Excluded from the normal release build because it compiles
# kernels.cu a second time; build `sg_global_kv_q8_test` explicitly before enabling the model-level A/B campaign.
add_executable(sg_global_kv_q8_test EXCLUDE_FROM_ALL
  tests/global_kv_q8_cuda_test.cu
  src/kernels.cu)
target_include_directories(sg_global_kv_q8_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(sg_global_kv_q8_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
target_link_libraries(sg_global_kv_q8_test PRIVATE CUDA::cublas CUDA::cudart)
set_target_properties(sg_global_kv_q8_test PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

# Small VMM test: reserves three synthetic K/V arrays, proves their addresses stay fixed and their existing
# contents survive two physical growth steps.  It needs only a few VMM chunks and no model file.
add_executable(sg_elastic_kv_test EXCLUDE_FROM_ALL
  tests/elastic_kv_test.cpp
  src/vmm.cpp
  src/elastic_kv.cpp)
target_include_directories(sg_elastic_kv_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(sg_elastic_kv_test PRIVATE CUDA::cudart)

# Exact stochastic speculative sampling and legacy seeded sampler parity; host-only.
add_executable(sg_prob_sampling_test EXCLUDE_FROM_ALL tests/prob_sampling_test.cpp)
target_include_directories(sg_prob_sampling_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

target_link_libraries(sg_core PUBLIC strata_cuda_resources strata_cpu_executor)
