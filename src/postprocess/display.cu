#include "workspace.cuh"

namespace nectar {
namespace {
// OpenCV BORDER_REFLECT_101, including strips narrower than the filter.
__device__ int mirror(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

// Two separable 21x7 box filters. Keep sums in double until normalization:
// the shot noise variance can be tiny next to the squared highlight level.
template <bool second>
__global__ void horizontal(Display d, const float2* weights, double2* sums) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * d.height * d.width) return;
    int x = (i / 3) % d.width;
    double2 s{};
    for (int offset = -10; offset <= 10; ++offset) {
        int j = i + 3 * (mirror(x + offset, d.width) - x);
        if (second) {
            s.x += weights[j].x;
            s.y += weights[j].y;
        } else {
            float v = d.rgb[j];
            s.x += v;
            s.y += v * v;
        }
    }
    sums[i] = s;
}

template <bool second>
__global__ void vertical(Display d, const double2* sums, float2* weights, float* denoised) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = d.width * 3;
    if (i >= d.height * stride) return;
    int y = i / stride;
    double2 s{};
    for (int offset = -3; offset <= 3; ++offset) {
        auto v = sums[i + stride * (mirror(y + offset, d.height) - y)];
        s.x += v.x;
        s.y += v.y;
    }
    float a = float(s.x / 147), b = float(s.y / 147);
    if (second) {
        denoised[i] = d.rgb[i] + a - d.rgb[i] * b;
    } else {
        constexpr float shot[] = {6, 3, 5}, read[] = {4900, 4761, 3844};
        float noise = a * shot[i % 3] + read[i % 3];
        float weight = fminf(noise / fmaxf(b - a * a, 1), 0.88f);
        weights[i] = make_float2(weight * a, weight);
    }
}

__global__ void color(Display d, float* pixels) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 3;
    if (i >= 3 * d.width * d.height) return;
    float v[3];
    for (int c = 0; c < 3; ++c) v[c] = d.low_light ? pixels[i + c] : d.rgb[i + c];
    if (d.correct_neutral) {
        float level = 0, peak = 0, total = 0, max_lift = 0;
        for (int c = 0; c < 3; ++c) level = fmaxf(level, v[c] / d.neutral[c]);
        float strength = d.end ? fade((level - d.anchor) / (d.end - d.anchor)) : 1;
        for (int c = 0; c < 3; ++c) {
            v[c] += fminf(d.lift[c], level * d.neutral[c]) * strength;
            float balanced = fmaxf(v[c] / d.neutral[c], 0);
            peak = fmaxf(peak, balanced);
            total += balanced;
            max_lift = fmaxf(max_lift, d.lift[c]);
        }
        for (int c = 0; c < 3; ++c) {
            if (d.threshold)
                v[c] += (total / 3 * d.neutral[c] - v[c]) * fade(peak / d.threshold);
            if (!d.end) v[c] *= 65535 / (65535 + max_lift);
        }
    }
    for (int c = 0; c < 3; ++c) v[c] *= d.balance[c];
    for (int c = 0; c < 3; ++c) {
        auto m = d.matrix + c * 3;
        pixels[i + c] = v[0] * m[0] + v[1] * m[1] + v[2] * m[2];
    }
}

template <bool vertical>
__device__ float2 blur(Display d, const float* rgb, const float2* tmp, int i) {
    int step = vertical ? d.width * 3 : 3;
    int length = vertical ? d.height : d.width;
    int x = (i / step) % length;
    auto v = vertical ? tmp[i] : make_float2(rgb[i], rgb[i]);
    float2 sum = make_float2(v.x * d.gaussian1[0], v.y * d.gaussian2[0]);
#pragma unroll
    for (int j = 1; j <= 8; ++j) {
        int ia = i + step * (mirror(x - j, length) - x);
        int ib = i + step * (mirror(x + j, length) - x);
        auto a = vertical ? tmp[ia] : make_float2(rgb[ia], rgb[ia]);
        auto b = vertical ? tmp[ib] : make_float2(rgb[ib], rgb[ib]);
        if (j <= 4) sum.x += (a.x + b.x) * d.gaussian1[j];
        sum.y += (a.y + b.y) * d.gaussian2[j];
    }
    return sum;
}

__global__ void blur_rows(Display d, const float* rgb, float2* tmp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3 * d.width * d.height) tmp[i] = blur<false>(d, rgb, nullptr, i);
}

__global__ void encode(Display d, const float* rgb, const float2* tmp, uint8_t* bgr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * d.width * d.height) return;
    auto blurs = blur<true>(d, nullptr, tmp, i);
    float v = (rgb[i] * 1.4f - (blurs.x + blurs.y) * 0.2f - d.black) / d.range;
    if (d.low_light && v > 0.75f) v = 1 - 0.25f * expf(-4 * (v - 0.75f));
    v = saturate(v);
    float encoded = v <= 0.0031308f ? 12.92f * v : 1.055f * powf(v, 1 / 2.4f) - 0.055f;
    bgr[i + 2 - 2 * (i % 3)] = uint8_t(__float2int_rn(255 * encoded));
}
}  // namespace

void Renderer::display(const Display& strip, uint8_t* bgr) {
    auto& w = *work;
    w.cursor = 0;
    Display d = strip;
    int pixels = d.width * d.height, count = 3 * pixels;
    constexpr int n = 256;
    int blocks = (count + n - 1) / n;
    d.rgb = w.upload(d.rgb, count);
    auto rgb = w.allocate<float>(count);
    auto tmp = w.allocate<float2>(count);
    auto output = w.allocate<uint8_t>(count);
    if (d.low_light) {
        auto sums = w.allocate<double2>(count);
        horizontal<false><<<blocks, n>>>(d, nullptr, sums);
        vertical<false><<<blocks, n>>>(d, sums, tmp, nullptr);
        horizontal<true><<<blocks, n>>>(d, tmp, sums);
        vertical<true><<<blocks, n>>>(d, sums, nullptr, rgb);
    }
    color<<<(pixels + n - 1) / n, n>>>(d, rgb);
    blur_rows<<<blocks, n>>>(d, rgb, tmp);
    encode<<<blocks, n>>>(d, rgb, tmp, output);
    check(cudaGetLastError());
    check(cudaMemcpy(bgr, output, count, cudaMemcpyDeviceToHost));
}
}  // namespace nectar
