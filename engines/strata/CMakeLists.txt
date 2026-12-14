cmake_minimum_required(VERSION 3.24)
project(strata_unified LANGUAGES C CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
find_package(CUDAToolkit REQUIRED)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 61)
endif()
set(SQ_ENABLE_PREFILL_MMQ ON CACHE BOOL "" FORCE)
set(SQ_LLAMA_DIR "${SG_LLAMA_DIR}" CACHE PATH "" FORCE)
add_subdirectory(../gemma4 gemma4 EXCLUDE_FROM_ALL)
add_subdirectory(../qwen35moe qwen35moe EXCLUDE_FROM_ALL)
# The unified Qwen4 path uses sq_prefill_mmq for routed prefill and sg_native
# for cached decode. Enable the same K formats already built by MmqBackend.
target_compile_definitions(sq_prefill_mmq PRIVATE STRATA_MMQ_KQUANTS=1 STRATA_Q6K_EXPERTS=1)
target_compile_definitions(sg_native PRIVATE STRATA_QWEN4_EXPERTS=1 STRATA_Q6K_EXPERTS=1)
set(STRATA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(STRATA_ENABLE_CUDA ON CACHE BOOL "" FORCE)
set(STRATA_EXPERIMENTAL_SM60 ON CACHE BOOL "" FORCE)
set(STRATA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STRATA_PORTABLE ON CACHE BOOL "" FORCE)
set(STRATA_GGML_DIR "${SG_LLAMA_DIR}" CACHE PATH "" FORCE)
add_subdirectory("${STRATA_ROOT}" strata_core_build EXCLUDE_FROM_ALL)
add_library(strata_runtime STATIC
  "${STRATA_ROOT}/src/runtime/engine.cpp"
  "${STRATA_ROOT}/src/runtime/draft_policy.cpp"
  "${STRATA_ROOT}/src/runtime/model_metadata.cpp"
  "${STRATA_ROOT}/src/runtime/qwen4_model.cpp"
  "${STRATA_ROOT}/src/runtime/qwen_model.cpp"
  "${STRATA_ROOT}/src/runtime/gemma_model.cpp")
target_include_directories(strata_runtime PUBLIC "${STRATA_ROOT}/include")
target_include_directories(strata_runtime PRIVATE "${STRATA_ROOT}/engines/qwen35moe/src")

# Only enable this diagnostic adapter when explicitly configured. Never
# inject headers discovered in a neighboring benchmark directory.
# The Qwen4 llama.cpp executor calls the same C API used by llama-server, so
# its Qwen4 graph, CUDA MMQ kernels and MoE cache stay upstream-owned. This is
# a runtime-loaded backend to avoid compiling a second ggml copy into Strata.
set(STRATA_LLAMA_CPP_SOURCE_DIR "" CACHE PATH "llama.cpp b13045 source tree (headers for the Qwen4 C API adapter)")
if(STRATA_LLAMA_CPP_SOURCE_DIR AND EXISTS "${STRATA_LLAMA_CPP_SOURCE_DIR}/include/llama.h" AND EXISTS "${STRATA_LLAMA_CPP_SOURCE_DIR}/ggml/include/ggml-backend.h")
  target_sources(strata_runtime PRIVATE "${STRATA_ROOT}/src/runtime/qwen4_llama_model.cpp")
  target_include_directories(strata_runtime BEFORE PRIVATE
    "${STRATA_LLAMA_CPP_SOURCE_DIR}/include"
    "${STRATA_LLAMA_CPP_SOURCE_DIR}/ggml/include")
  target_compile_definitions(strata_runtime PRIVATE STRATA_HAVE_LLAMA_CPP_CAPI=1)
  message(STATUS "Strata Qwen4: enabling the upstream llama.cpp C API executor from ${STRATA_LLAMA_CPP_SOURCE_DIR}")
else()
  message(STATUS "Strata Qwen4: llama.cpp C API executor unavailable; set STRATA_LLAMA_CPP_SOURCE_DIR to b13045 source")
endif()
target_link_libraries(strata_runtime PRIVATE sq_core sq_cpu sg_core strata_engine strata_prefill CUDA::cublas ${CMAKE_DL_LIBS})
add_executable(strata-engine "${STRATA_ROOT}/src/runtime/main.cpp")
target_link_libraries(strata-engine PRIVATE strata_runtime CUDA::cudart_static)
# The build root contains only the inference executable. All diagnostics are opt-in.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests")
add_executable(test_unified_runtime EXCLUDE_FROM_ALL
  "${STRATA_ROOT}/src/runtime/test_runtime.cpp"
  "${STRATA_ROOT}/src/runtime/engine.cpp"
  "${STRATA_ROOT}/src/runtime/draft_policy.cpp")
target_include_directories(test_unified_runtime PRIVATE "${STRATA_ROOT}/include")
add_executable(test_model_metadata EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_model_metadata.cpp")
target_link_libraries(test_model_metadata PRIVATE strata_runtime CUDA::cudart_static)
add_executable(test_qwen4_ple EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_qwen4_ple.cpp")
target_link_libraries(test_qwen4_ple PRIVATE strata_runtime CUDA::cudart_static)
add_executable(test_qwen4_ple_prefill EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_qwen4_ple_prefill.cpp")
target_link_libraries(test_qwen4_ple_prefill PRIVATE strata_runtime CUDA::cudart_static)
add_executable(test_qwen4_expert_transfer EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_qwen4_expert_transfer.cu")
target_link_libraries(test_qwen4_expert_transfer PRIVATE strata_runtime CUDA::cudart_static)
add_executable(test_qwen4_hc EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_qwen4_hc.cpp")
target_link_libraries(test_qwen4_hc PRIVATE strata_runtime CUDA::cudart_static)
add_executable(test_qwen4_kv_growth EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_qwen4_kv_growth.cpp")
target_link_libraries(test_qwen4_kv_growth PRIVATE strata_engine sg_native strata_prefill CUDA::cudart_static)
add_executable(test_qwen4_decode_avx EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_qwen4_decode_avx.cpp")
target_link_libraries(test_qwen4_decode_avx PRIVATE sq_cpu strata_kernels_cpu strata_artifact)
add_executable(test_qwen4_unified_gpu_expert EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_qwen4_gpu_expert.cu")
target_include_directories(test_qwen4_unified_gpu_expert BEFORE PRIVATE "${STRATA_ROOT}/engines/gemma4/include" "${STRATA_ROOT}/include")
target_compile_definitions(test_qwen4_unified_gpu_expert PRIVATE STRATA_QWEN4_TEST_GGML=1)
target_link_libraries(test_qwen4_unified_gpu_expert PRIVATE sg_native ggml-base CUDA::cudart_static)
add_executable(q5k_rows_bench EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/kernels/q5k_rows_bench.cpp")
target_include_directories(q5k_rows_bench BEFORE PRIVATE "${STRATA_ROOT}/engines/gemma4/include" "${STRATA_ROOT}/include")
target_link_libraries(q5k_rows_bench PRIVATE sg_native CUDA::cudart_static)
enable_testing()
add_test(NAME test_unified_runtime COMMAND test_unified_runtime)
add_test(NAME test_model_metadata COMMAND test_model_metadata "${CMAKE_CURRENT_BINARY_DIR}/model_metadata_fixture")
add_executable(test_cuda_resources EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_cuda_resources.cpp")
target_link_libraries(test_cuda_resources PRIVATE strata_cuda_resources)
add_executable(test_cpu_executor EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_cpu_executor.cpp")
target_link_libraries(test_cpu_executor PRIVATE strata_cpu_executor)
add_executable(test_mmq_backend EXCLUDE_FROM_ALL "${STRATA_ROOT}/src/runtime/test_mmq_backend.cpp")
target_include_directories(test_mmq_backend PRIVATE "${STRATA_ROOT}/engines/qwen35moe/src"
  "${STRATA_ROOT}/engines/gemma4/src" "${SG_LLAMA_DIR}/ggml/src")
target_link_libraries(test_mmq_backend PRIVATE sq_prefill_mmq sg_mmq strata_mmq_backend strata_kernels)
if(MSVC)
  target_compile_options(strata_runtime PRIVATE /O2 /EHsc /utf-8)
  target_compile_options(strata-engine PRIVATE /O2 /EHsc /utf-8)
endif()
