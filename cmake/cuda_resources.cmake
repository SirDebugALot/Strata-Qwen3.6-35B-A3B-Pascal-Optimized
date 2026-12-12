if(NOT TARGET strata_cuda_resources)
  get_filename_component(_strata_resource_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  add_library(strata_cuda_resources STATIC "${_strata_resource_root}/src/runtime/cuda_resources.cpp"
    "${_strata_resource_root}/src/runtime/workspace.cpp"
    "${_strata_resource_root}/src/runtime/cuda_stage_profiler.cpp")
  target_include_directories(strata_cuda_resources PUBLIC "${_strata_resource_root}/include")
  target_link_libraries(strata_cuda_resources PUBLIC CUDA::cudart_static)
endif()
