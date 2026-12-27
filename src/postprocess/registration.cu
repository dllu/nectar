#include "workspace.cuh"

namespace nectar {
namespace {
constexpr int threads = 256;

// One block per (lag, sensor band). Compact features fit in registers and
// are reused after the first reduction to remove the displaced patch mean.
__device__ double sum(double value) {
    __shared__ double partial[threads / 32];
    int lane = threadIdx.x % 32;
    for (int n = 16; n; n /= 2) value += __shfl_down_sync(0xffffffff, value, n);
    if (lane == 0) partial[threadIdx.x / 32] = value;
    __syncthreads();
    value = lane < threads / 32 ? partial[lane] : 0;
    __syncthreads();
    for (int n = threads / 64; n; n /= 2) value += __shfl_xor_sync(0xffffffff, value, n);
    return __shfl_sync(0xffffffff, value, 0);
}

// The reference forms the cubic coefficients in float32 and interpolates
// with the optimizer's double-precision displacement.
__device__ double cubic(const float* p, double f) {
    if (!f) return p[0];
    float a = -p[-1] + p[1];
    float b = 2 * p[-1] - 5 * p[0] + 4 * p[1] - p[2];
    float c = -p[-1] + 3 * p[0] - 3 * p[1] + p[2];
    return 0.5 * (2 * p[0] + a * f + b * (f * f) + c * (f * f * f));
}

template <bool masked>
__global__ void correlate(int width, int padding, int start, double fraction,
                          const float* reference, const float* mask, const double* mass,
                          const float* target, double* result) {
    int band = blockIdx.x, lag = start + blockIdx.y;
    int base = band * width;
    target += band * (width + 2 * padding) + padding + lag;
    double samples[4096 / threads];
    double total = 0;
#pragma unroll
    for (int i = 0; i < 4096 / threads; ++i) {
        int x = i * threads + threadIdx.x;
        if (x < width) {
            double v = cubic(target + x, fraction);
            samples[i] = masked ? double(float(v)) : v;
            total += masked ? float(v) * mask[base + x] : v;
        }
    }
    double mean = sum(total) / (masked ? mass[band] : width);
    double dot = 0, norm = 0;
#pragma unroll
    for (int i = 0; i < 4096 / threads; ++i) {
        int x = i * threads + threadIdx.x;
        if (x < width) {
            float a = reference[base + x];
            double b = samples[i] - mean;
            if (masked) {
                float v = float(b);
                dot += a * v;
                norm += mask[base + x] * (v * v);
            } else {
                dot += a * b;
                norm += b * b;
            }
        }
    }
    dot = sum(dot);
    norm = sum(norm);
    if (threadIdx.x == 0) {
        int i = 2 * (band * gridDim.y + blockIdx.y);
        result[i] = dot;
        result[i + 1] = norm;
    }
}
}  // namespace

Registration::Registration() : work(new Workspace) {}
Registration::~Registration() = default;

void Registration::prepare(int rows, int cols, int margin, const float* weighted,
                           const float* global, const float* weights, const double* support,
                           const float* search) {
    if (rows < 1 || rows > 128 || cols < 1 || cols > 4096 || margin < 2 || margin > 128)
        throw std::invalid_argument("unsupported compact feature geometry");
    work->cursor = 0;
    height = 0;
    width = cols;
    padding = margin;
    reference = work->upload(weighted, rows * cols);
    centered = work->upload(global, rows * cols);
    mask = work->upload(weights, rows * cols);
    mass = work->upload(support, rows);
    target = work->upload(search, rows * (cols + 2 * margin));
    output = work->allocate<double>(rows * 2 * margin * 2);
    height = rows;
}

void Registration::measure(int start, int count, double fraction, bool masked, double* result) {
    if (!height || count < 1 || count > 2 * padding || start < 1 - padding ||
        start > padding - count - (fraction ? 2 : 0))
        throw std::invalid_argument("displacement outside compact speed window");
    dim3 grid(height, count);
    if (masked)
        correlate<true><<<grid, threads>>>(width, padding, start, fraction,
                                            reference, mask, mass, target, output);
    else
        correlate<false><<<grid, threads>>>(width, padding, start, fraction,
                                             centered, mask, mass, target, output);
    check(cudaGetLastError());
    check(cudaMemcpy(result, output, 2 * height * count * sizeof(double), cudaMemcpyDeviceToHost));
}
}  // namespace nectar
