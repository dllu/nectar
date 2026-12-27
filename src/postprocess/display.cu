#include "workspace.cuh"

namespace nectar {
namespace {
// OpenCV BORDER_REFLECT_101, including strips narrower than the filter.
__device__ int mirror(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

// Each block filters a strip of interleaved RGB. Keep the vertical sums in
// shared memory so both 21x7 box filters need just one kernel launch each.
constexpr int span = 192;
constexpr int halo = 10 * 3;
template <bool second>
__global__ void wiener(Display d, float2* weights, float* denoised) {
    __shared__ float2 band[span + 2 * halo];
    int stride = d.width * 3;
    int y = blockIdx.y, base = blockIdx.x * span;
    for (int k = threadIdx.x; k < span + 2 * halo; k += span) {
        int x = 3 * mirror((base + k) / 3 - 10, d.width) + k % 3;
        float2 s{};
#pragma unroll
        for (int dy = -3; dy <= 3; ++dy) {
            int j = mirror(y + dy, d.height) * stride + x;
            if (second) {
                s.x += weights[j].x;
                s.y += weights[j].y;
            } else {
                float v = d.rgb[j];
                s.x += v;
                s.y = fmaf(v, v, s.y);
            }
        }
        band[k] = s;
    }
    __syncthreads();
    int x = base + threadIdx.x;
    if (x >= stride) return;
    float2 s{};
#pragma unroll
    for (int k = 0; k <= 2 * halo; k += 3) {
        auto v = band[threadIdx.x + k];
        s.x += v.x;
        s.y += v.y;
    }
    float a = s.x / 147, b = s.y / 147;
    int i = y * stride + x;
    if (second) {
        // Average the predictions of all windows containing this pixel.
        denoised[i] = fmaf(-float(d.rgb[i]), b, d.rgb[i] + a);
    } else {
        int c = x % 3;
        float variance = fmaxf(fmaf(-a, a, b), 0);
        float noise = d.read_variance[c] + a * d.shot[c];
        // Approximate sRGB with a square root for noise visibility only.
        // Convert 1.25 display codes of tolerance back to camera variance
        // using the local derivative, limiting the gain in the sRGB toe.
        float white = d.range / d.balance[c];
        float level = fmaxf(a - d.black / d.balance[c], 0.00313f * white);
        constexpr float tolerance = 2 * 1.25f / 255;
        float floor = tolerance * tolerance * level * white;
        float weight = fminf(0.88f, noise / fmaxf(fmaxf(variance, noise) + floor, 1));
        weights[i] = make_float2(weight * a, weight);
    }
}

__global__ void color(Display d, float* pixels) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 3;
    if (i >= 3 * d.width * d.height) return;
    float v[3];
    for (int c = 0; c < 3; ++c) v[c] = pixels[i + c];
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
    float knee = 1 - d.shoulder;
    if (v > knee && d.shoulder > 0)
        v = 1 - d.shoulder * expf((knee - v) / d.shoulder);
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
    dim3 grid((3 * d.width + span - 1) / span, d.height);
    wiener<false><<<grid, span>>>(d, tmp, nullptr);
    wiener<true><<<grid, span>>>(d, tmp, rgb);
    color<<<(pixels + n - 1) / n, n>>>(d, rgb);
    blur_rows<<<blocks, n>>>(d, rgb, tmp);
    encode<<<blocks, n>>>(d, rgb, tmp, output);
    check(cudaGetLastError());
    check(cudaMemcpy(bgr, output, count, cudaMemcpyDeviceToHost));
}
}  // namespace nectar
