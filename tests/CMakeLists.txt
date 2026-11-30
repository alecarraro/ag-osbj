# The schedule test needs only a C++20 compiler; the CUDA tests an H200 (sm_90), and skip elsewhere.
add_executable(schedule-test schedule_test.cpp)
target_link_libraries(schedule-test PRIVATE jacobi_schedule)
add_test(NAME schedule COMMAND schedule-test)

if(JACOBI_BUILD_CUDA)
    add_jacobi_cuda_library(jacobi)
    foreach(name kernels svd)
        add_jacobi_cuda_check(${name}-test ${name}_test.cu 90 jacobi)
        add_test(NAME ${name} COMMAND ${name}-test)
        set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 LABELS cuda)
    endforeach()
endif()
