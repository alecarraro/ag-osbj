#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Helpers shared by the CUDA checks: error checking, an owning device buffer,
// and the device requirement (exit code 77 = skipped, as ctest's SKIP).
namespace jacobi_test {

inline void check_cuda(cudaError_t status, char const* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

inline void require(bool condition, std::string const& message) {
    if (!condition) throw std::runtime_error(message);
}

#define CUDA_CHECK(operation) ::jacobi_test::check_cuda((operation), #operation)

template<class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(pointer_); }
    DeviceBuffer(DeviceBuffer const&) = delete;
    DeviceBuffer& operator=(DeviceBuffer const&) = delete;
    T* get() const { return pointer_; }
    void upload(std::vector<T> const& host) {
        require(host.size() == count_, "Upload size mismatch");
        CUDA_CHECK(cudaMemcpy(pointer_, host.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> host(count_);
        CUDA_CHECK(cudaMemcpy(host.data(), pointer_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
    T download_one() const {
        T value{};
        CUDA_CHECK(cudaMemcpy(&value, pointer_, sizeof(T), cudaMemcpyDeviceToHost));
        return value;
    }

private:
    T* pointer_ = nullptr;
    std::size_t count_ = 0;
};

// 0 with the current device's properties, or 77 (printed SKIP) without a
// usable device or driver.
inline int require_device(cudaDeviceProp& properties) {
    int count = 0;
    auto const status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && count == 0)) {
        std::cerr << "SKIP: no usable CUDA device/driver (" << cudaGetErrorString(status) << ")\n";
        return 77;
    }
    CUDA_CHECK(status);
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    return 0;
}

// 0 on a device of compute capability major.minor (exactly, or at least with
// at_least), else 77 (printed SKIP).
inline int require_compute_capability(int major, int minor, bool at_least = false) {
    cudaDeviceProp properties{};
    if (int const status = require_device(properties)) return status;
    int const found = 10 * properties.major + properties.minor, wanted = 10 * major + minor;
    if (at_least ? found < wanted : found != wanted) {
        std::cerr << "SKIP: needs sm_" << wanted << (at_least ? " or newer" : "") << "; found " << properties.name
                  << " (sm_" << found << ")\n";
        return 77;
    }
    std::cerr << "GPU: " << properties.name << ", SMs=" << properties.multiProcessorCount << '\n';
    return 0;
}

} // namespace jacobi_test
