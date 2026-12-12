cmake_minimum_required(VERSION 3.20)
project(gemma4_route_accounting_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
enable_testing()

add_executable(route_accounting_test route_accounting_test.cpp)
target_include_directories(route_accounting_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
add_test(NAME route_accounting_test COMMAND route_accounting_test)

add_executable(transient_shadow_test transient_shadow_test.cpp)
target_include_directories(transient_shadow_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
add_test(NAME transient_shadow_test COMMAND transient_shadow_test)

add_executable(mtp_top2_shadow_test mtp_top2_shadow_test.cpp)
target_include_directories(mtp_top2_shadow_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
add_test(NAME mtp_top2_shadow_test COMMAND mtp_top2_shadow_test)

add_executable(phase_scratch_test phase_scratch_test.cpp)
target_include_directories(phase_scratch_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
add_test(NAME phase_scratch_test COMMAND phase_scratch_test)
