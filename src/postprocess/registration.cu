#include "workspace.cuh"

namespace nectar {
namespace {
constexpr int threads = 256;
constexpr int groups = 64;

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

// Both inputs carry a one-column halo outside every valid lag. Only the
// first and last row need a one-sided derivative, as in numpy.gradient.
__global__ void gradients(const float* input, float* output, int rows, int cols, float floor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int y = i / cols, j = i + 2 * y + 1;
    float dx = (input[j + 1] - input[j - 1]) * 0.5f;
    float dy = input[j + (y + 1 < rows ? cols + 2 : 0)]
             - input[j - (y ? cols + 2 : 0)];
    if (y && y + 1 < rows) dy *= 0.5f;
    float scale = sqrtf(dx * dx + dy * dy) + floor;
    output[i] = scale > 0 ? dx / scale : 0;
}

// Fuse L1, dot product, energies and edge counts. A two-level reduction
// keeps the result independent of the order in which blocks finish.
__global__ void integer_scores(int count, int width, const float* a, const float* b,
                               float threshold, double* partial) {
    int lag = blockIdx.y;
    // A thread visits only a short strided span. Accumulate each block
    // and the complete profile in double precision.
    float total[5] = {};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += groups * threads) {
        float u = a[i], v = b[i + (i / width) * (gridDim.y - 1) + lag];
        total[0] -= fabsf(u - v);
        total[1] += u * v;
        total[2] += v * v;
        if (lag == gridDim.y / 2) {
            total[3] += u * u;
            total[4] += (fabsf(u) > threshold) + (fabsf(v) > threshold);
        }
    }
    for (int k = 0; k < 5; ++k) {
        double s = k < 3 || lag == gridDim.y / 2 ? sum(total[k]) : 0;
        if (!threadIdx.x) partial[(lag * 5 + k) * groups + blockIdx.x] = s;
    }
}

__global__ void reduce_scores(const double* partial, double* scores) {
    double v = threadIdx.x < groups ? partial[blockIdx.x * groups + threadIdx.x] : 0;
    double s = sum(v);
    if (!threadIdx.x) scores[blockIdx.x] = s;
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

void Registration::coarse(int rows, int cols, int margin, const float* a, const float* b,
                          float floor_a, float floor_b, float threshold, double* result) {
    work->cursor = 0;
    height = 0;
    int lags = 2 * margin - 1, wide = cols + lags - 1;
    auto first = work->upload(a, rows * (cols + 2));
    auto second = work->upload(b, rows * (wide + 2));
    auto dx1 = work->allocate<float>(rows * cols);
    auto dx2 = work->allocate<float>(rows * wide);
    auto partial = work->allocate<double>(lags * 5 * groups);
    auto scores = work->allocate<double>(lags * 5);
    gradients<<<(rows * cols + threads - 1) / threads, threads>>>(first, dx1, rows, cols, floor_a);
    gradients<<<(rows * wide + threads - 1) / threads, threads>>>(second, dx2, rows, wide, floor_b);
    integer_scores<<<dim3(groups, lags), threads>>>(rows * cols, cols, dx1, dx2, threshold, partial);
    reduce_scores<<<lags * 5, threads>>>(partial, scores);
    check(cudaGetLastError());
    check(cudaMemcpy(result, scores, lags * 5 * sizeof(double), cudaMemcpyDeviceToHost));
}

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
