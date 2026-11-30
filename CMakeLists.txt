cmake_minimum_required(VERSION 3.20)
project(ag_osbj LANGUAGES CXX)

include(CTest)

option(JACOBI_BUILD_CUDA "Build the CUDA tests (needs CUDA 12.6+ and CUTLASS, see cmake/JacobiCuda.cmake)" OFF)

# The sweep schedules: header-only C++20.
add_library(jacobi_schedule INTERFACE)
target_include_directories(jacobi_schedule INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(jacobi_schedule INTERFACE cxx_std_20)

if(JACOBI_BUILD_CUDA)
    enable_language(CUDA)
    include(cmake/JacobiCuda.cmake)
endif()

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
