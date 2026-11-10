// Small CUDA helpers shared by every component: error checks, a device buffer
// that owns its memory, and an event-based GPU timer.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error '%s' at %s:%d\n  %s\n",           \
                         cudaGetErrorString(err_), __FILE__, __LINE__, #call);  \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

inline unsigned divUp(size_t a, size_t b) { return static_cast<unsigned>((a + b - 1) / b); }

// Grows on demand and never shrinks, so per-frame calls do not reallocate.
template <class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { resize(n); }
    ~DeviceBuffer() { release(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept { *this = std::move(o); }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            release();
            ptr_ = std::exchange(o.ptr_, nullptr);
            cap_ = std::exchange(o.cap_, 0);
        }
        return *this;
    }

    void resize(size_t n) {
        if (n <= cap_) return;
        release();
        CUDA_CHECK(cudaMalloc(&ptr_, n * sizeof(T)));
        cap_ = n;
    }
    void release() {
        if (ptr_) cudaFree(ptr_);
        ptr_ = nullptr;
        cap_ = 0;
    }
    void upload(const T* host, size_t n) {
        resize(n);
        CUDA_CHECK(cudaMemcpy(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T* host, size_t n) const {
        CUDA_CHECK(cudaMemcpy(host, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    T* get() const { return ptr_; }
    size_t capacity() const { return cap_; }

private:
    T* ptr_ = nullptr;
    size_t cap_ = 0;
};

// Measures GPU time between start() and stop() on one stream.
class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&begin_));
        CUDA_CHECK(cudaEventCreate(&end_));
    }
    ~GpuTimer() {
        cudaEventDestroy(begin_);
        cudaEventDestroy(end_);
    }
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;
    void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(begin_, s)); }
    void stop(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(end_, s)); }
    float elapsedMs() {
        CUDA_CHECK(cudaEventSynchronize(end_));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, begin_, end_));
        return ms;
    }

private:
    cudaEvent_t begin_{}, end_{};
};
