# The CUTLASS headers and the helpers of the CUDA tests.

if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.6)
    message(FATAL_ERROR "CUDA 12.6 or newer is required, found ${CMAKE_CUDA_COMPILER_VERSION}")
endif()

# CUTLASS 4.2 or newer, header-only: a checkout under third_party/cutlass, or JACOBI_CUTLASS_INCLUDE_DIR.
set(JACOBI_CUTLASS_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/third_party/cutlass/include" CACHE PATH
    "CUTLASS include directory, containing cute/ and cutlass/")
if(NOT IS_DIRECTORY "${JACOBI_CUTLASS_INCLUDE_DIR}/cute")
    message(FATAL_ERROR
        "CuTe was not found in JACOBI_CUTLASS_INCLUDE_DIR=${JACOBI_CUTLASS_INCLUDE_DIR}; "
        "clone CUTLASS into third_party/cutlass or set it to the include/ directory of CUTLASS 4.2 or newer.")
endif()
message(STATUS "CUTLASS: ${JACOBI_CUTLASS_INCLUDE_DIR} (CUDA ${CMAKE_CUDA_COMPILER_VERSION})")

function(add_jacobi_cuda_library target)
    add_library(${target} INTERFACE)
    target_include_directories(${target} INTERFACE "${PROJECT_SOURCE_DIR}/include")
    target_include_directories(${target} SYSTEM INTERFACE "${JACOBI_CUTLASS_INCLUDE_DIR}")
    target_compile_features(${target} INTERFACE cxx_std_20 cuda_std_20)
    # CuTe and our constexpr layout helpers are called from device code.
    target_compile_options(${target} INTERFACE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
endfunction()

function(add_jacobi_cuda_check target source architecture library)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE ${library})
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES ${architecture})
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-Wno-deprecated-declarations>)
endfunction()
