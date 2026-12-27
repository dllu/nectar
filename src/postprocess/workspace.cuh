#pragma once

#include <cuda_runtime.h>
#include <array>
#include <stdexcept>
#include <string>

#include "renderer.hpp"

namespace nectar {

inline void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Nectar CUDA: ") + cudaGetErrorString(status));
}

struct Workspace {
    // Reuse the same slots for successive tiles and display strips. In
    // particular, never allocate scratch proportional to a whole print row.
    struct Buffer {
        void* data = nullptr;
        size_t capacity = 0;
        ~Buffer() { cudaFree(data); }
    };
    std::array<Buffer, 16> buffers;
    size_t cursor = 0;

    template <typename T>
    T* allocate(size_t count) {
        auto& slot = buffers.at(cursor++);
        size_t bytes = count * sizeof(T);
        if (bytes > slot.capacity) {
            check(cudaFree(slot.data));
            slot.capacity = 0;
            slot.data = nullptr;
            check(cudaMalloc(&slot.data, bytes));
            slot.capacity = bytes;
        }
        return static_cast<T*>(slot.data);
    }

    template <typename T>
    const T* upload(const T* source, size_t count) {
        if (!source) return nullptr;
        auto target = allocate<T>(count);
        check(cudaMemcpy(target, source, count * sizeof(T), cudaMemcpyHostToDevice));
        return target;
    }
};

__device__ inline float saturate(float v) { return fminf(fmaxf(0, v), 1); }
__device__ inline float fade(float v) {
    float x = saturate(v);
    return 1 - x * x * (3 - 2 * x);
}
}  // namespace nectar
