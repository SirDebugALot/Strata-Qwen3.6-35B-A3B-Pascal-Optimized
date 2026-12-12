# One packed-product implementation and kernel registry for all native models.
# Call after adding the pinned ggml-base target; this also works for compatibility
# builds that select just one model. Never mix two dependency trees in one engine.
function(strata_add_mmq_backend llama_dir)
  get_filename_component(_llama "${llama_dir}" REALPATH)
  if(TARGET strata_mmq_backend)
    get_target_property(_existing strata_mmq_backend STRATA_LLAMA_DIR)
    if(NOT _existing STREQUAL _llama)
      message(FATAL_ERROR "Native models must share one pinned ggml dependency: ${_existing} vs ${_llama}")
    endif()
    return()
  endif()
  get_filename_component(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
  set(_cuda "${_llama}/ggml/src/ggml-cuda")
  set(_instances)
  foreach(_type q2_0 q4_0 q4_1 q5_0 q5_1 q8_0 q2_k q3_k q4_k q5_k q6_k
                iq1_s iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs)
    list(APPEND _instances "${_cuda}/template-instances/mmq-instance-${_type}.cu")
  endforeach()
  add_library(strata_mmq_backend STATIC "${_root}/src/runtime/mmq_backend.cu"
    "${_root}/src/prefill/ggml_cuda_host.cu" "${_cuda}/quantize.cu" ${_instances})
  set_target_properties(strata_mmq_backend PROPERTIES STRATA_LLAMA_DIR "${_llama}")
  target_include_directories(strata_mmq_backend PUBLIC "${_root}/include"
    PRIVATE "${_llama}/ggml/include" "${_llama}/ggml/src" "${_cuda}")
  target_compile_options(strata_mmq_backend PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;-use_fast_math;--expt-relaxed-constexpr;-lineinfo>)
  if(MSVC)
    target_compile_options(strata_mmq_backend PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj;-Xcompiler=/utf-8;-Xcompiler=/wd4819;-Xcompiler=/Zc:preprocessor>)
  endif()
  target_link_libraries(strata_mmq_backend PUBLIC ggml-base CUDA::cudart_static strata_cuda_resources)
endfunction()
