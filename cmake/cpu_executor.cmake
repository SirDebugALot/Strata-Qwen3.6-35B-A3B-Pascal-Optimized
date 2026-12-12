if(NOT TARGET strata_cpu_executor)
  find_package(Threads REQUIRED)
  get_filename_component(_strata_cpu_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  add_library(strata_cpu_executor STATIC "${_strata_cpu_root}/src/runtime/cpu_executor.cpp"
    "${_strata_cpu_root}/src/runtime/cpu_resources.cpp")
  target_include_directories(strata_cpu_executor PUBLIC "${_strata_cpu_root}/include")
  target_compile_features(strata_cpu_executor PUBLIC cxx_std_20)
  target_link_libraries(strata_cpu_executor PUBLIC Threads::Threads)
endif()
