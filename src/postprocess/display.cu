#include "workspace.cuh"

#include <cub/device/device_segmented_radix_sort.cuh>

namespace nectar {
namespace {
// OpenCV BORDER_REFLECT_101, including strips narrower than the filter.
__device__ int mirror(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

// Convert 1.25 display codes of tolerance back to camera variance with
// the local derivative of sqrt, limiting the gain in the sRGB toe.
__device__ float visibility_floor(const Display& d, int c, float value) {
    float white = d.range / d.balance[c];
    float level = fmaxf(value - d.black / d.balance[c], 0.00313f * white);
    constexpr float tolerance = 2 * 1.25f / 255;
    return tolerance * tolerance * level * white;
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
        float floor = visibility_floor(d, c, a);
        float weight = fminf(0.88f, noise / fmaxf(fmaxf(variance, noise) + floor, 1));
        weights[i] = make_float2(weight * a, weight);
    }
}

// Match against the Wiener estimate to reduce selection bias toward the
// noise in the original sample. The integral of
// 1/sqrt(read_variance + shot * v) measures contrast in noise sigmas.
__global__ void guide(Display d, const float* pilot, float2* features) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * d.width * d.height) return;
    int c = i % 3;
    float v = fmaxf(0, pilot[i]);
    float noise = d.read_variance[c] + d.shot[c] * v;
    float scale = sqrtf(noise) + sqrtf(d.read_variance[c]);
    features[i] = make_float2(2 * v / fmaxf(scale, 1),
                              noise / fmaxf(noise + visibility_floor(d, c, v), 1));
}

// Adjacent output columns can come from the same exposure. Spread the
// nine RGB taps across a 9x5 footprint to see independent measurements.
constexpr int dimensions = 27;
__device__ void patch(const Display& d, const float2* features, int x, int y,
                      float (&values)[dimensions]) {
#pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int row = mirror(y + 2 * dy, d.height) * d.width;
#pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            int i = 3 * (row + mirror(x + 4 * dx, d.width));
            int k = 3 * (3 * (dy + 1) + dx + 1);
            for (int c = 0; c < 3; ++c) values[k + c] = features[i + c].x;
        }
    }
}

__global__ void index_patches(Display d, const float2* features, float* keys,
                              int* columns, int* offsets) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= d.width) return;
    if (x == 0) {
        offsets[y] = y * d.width;
        if (y == d.height - 1) offsets[d.height] = d.height * d.width;
    }
    float values[dimensions];
    patch(d, features, x, y, values);
    float sum = 0;
    for (float v : values) sum += v;
    keys[y * d.width + x] = sum;
    columns[y * d.width + x] = x;
}

// One thread per sorted patch. Load each candidate once per block, including
// the two rank halos. No list of pairwise distances or weights is stored.
constexpr int queries = 128, radius = 32;
__global__ void nonlocal_means(Display d, const float2* features, const int* order,
                               float* pilot) {
    constexpr int size = queries + 2 * radius;
    __shared__ float library[dimensions][size];
    __shared__ float centers[3][size];
    int base = blockIdx.x * queries, y = blockIdx.y;
    int t = threadIdx.x;
    for (int k = t; k < size; k += queries) {
        int rank = base + k - radius;
        if (rank < 0 || rank >= d.width) continue;
        int x = order[y * d.width + rank];
        float values[dimensions];
        patch(d, features, x, y, values);
        for (int j = 0; j < dimensions; ++j) library[j][k] = values[j];
        for (int c = 0; c < 3; ++c) centers[c][k] = d.rgb[3 * (y * d.width + x) + c];
    }
    __syncthreads();
    int rank = base + t;
    if (rank >= d.width) return;
    float query[dimensions];
    for (int j = 0; j < dimensions; ++j) query[j] = library[j][t + radius];
    float sum[3]{}, mass = 0;
    for (int delta = -radius; delta <= radius; ++delta) {
        if (delta == 0 || rank + delta < 0 || rank + delta >= d.width) continue;
        int k = t + radius + delta;
        float distance = 0;
#pragma unroll
        for (int j = 0; j < dimensions; ++j) {
            float diff = query[j] - library[j][k];
            distance = fmaf(diff, diff, distance);
        }
        // Gaussian falloff at about 0.77 sigma RMS across the patch.
        float weight = __expf(-distance / 16);
        mass += weight;
        for (int c = 0; c < 3; ++c) sum[c] = fmaf(weight, centers[c][k], sum[c]);
    }
    int i = 3 * (y * d.width + order[y * d.width + rank]);
    // Start with two votes for the local prediction. If the new estimate
    // contradicts the center sample by 3-4 sigmas, protect isolated marks
    // even when the surrounding paint has many good matches.
    float correction[3], trust = 1;
    for (int c = 0; c < 3; ++c) {
        float v = pilot[i + c];
        correction[c] = (sum[c] - mass * v) / (mass + 2);
        float noise = d.read_variance[c] + d.shot[c] * v;
        float residual = fabsf(d.rgb[i + c] - v - correction[c]);
        trust = fminf(trust, fade(residual * rsqrtf(fmaxf(noise, 1)) - 3));
    }
    for (int c = 0; c < 3; ++c)
        pilot[i + c] += trust * features[i + c].y * correction[c];
}

void denoise(Workspace& w, Display d, float* pilot, float2* features) {
    int pixels = d.width * d.height;
    constexpr int n = 256;
    guide<<<(3 * pixels + n - 1) / n, n>>>(d, pilot, features);
    cub::DoubleBuffer<float> keys(w.allocate<float>(pixels), w.allocate<float>(pixels));
    cub::DoubleBuffer<int> columns(w.allocate<int>(pixels), w.allocate<int>(pixels));
    auto offsets = w.allocate<int>(d.height + 1);
    dim3 grid((d.width + n - 1) / n, d.height);
    index_patches<<<grid, n>>>(d, features, keys.Current(), columns.Current(), offsets);
    size_t bytes = 0;
    auto sort = [&](void* scratch) {
        check(cub::DeviceSegmentedRadixSort::SortPairs(
            scratch, bytes, keys, columns, pixels, d.height, offsets, offsets + 1));
    };
    sort(nullptr);
    sort(w.allocate<uint8_t>(bytes));
    grid.x = (d.width + queries - 1) / queries;
    nonlocal_means<<<grid, queries>>>(d, features, columns.Current(), pilot);
}

__global__ void color(Display d, float* pixels, uint16_t* linear) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 3;
    if (i >= 3 * d.width * d.height) return;
    float v[3];
    for (int c = 0; c < 3; ++c)
        v[c] = d.denoise == Display::Denoise::Off ? d.rgb[i + c] : pixels[i + c];
    // All neighborhood reads are complete. Reuse the uploaded camera strip
    // for the DNG and keep full precision for the JPEG in registers.
    if (linear) {
        for (int c = 0; c < 3; ++c)
            linear[i + c] = __float2uint_rn(fminf(65535, fmaxf(0, v[c])));
    }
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

void Renderer::display(const Display& strip, uint8_t* bgr, uint16_t* linear) {
    auto& w = *work;
    w.cursor = 0;
    Display d = strip;
    int pixels = d.width * d.height, count = 3 * pixels;
    constexpr int n = 256;
    int blocks = (count + n - 1) / n;
    auto camera = w.upload(d.rgb, count);
    d.rgb = camera;
    auto rgb = w.allocate<float>(count);
    auto tmp = w.allocate<float2>(count);
    auto output = w.allocate<uint8_t>(count);
    if (d.denoise != Display::Denoise::Off) {
        dim3 grid((3 * d.width + span - 1) / span, d.height);
        wiener<false><<<grid, span>>>(d, tmp, nullptr);
        wiener<true><<<grid, span>>>(d, tmp, rgb);
        if (d.denoise == Display::Denoise::NLM) denoise(w, d, rgb, tmp);
    }
    color<<<(pixels + n - 1) / n, n>>>(d, rgb, linear ? camera : nullptr);
    blur_rows<<<blocks, n>>>(d, rgb, tmp);
    encode<<<blocks, n>>>(d, rgb, tmp, output);
    check(cudaGetLastError());
    check(cudaMemcpy(bgr, output, count, cudaMemcpyDeviceToHost));
    if (linear)
        check(cudaMemcpy(linear, camera, count * sizeof(*linear), cudaMemcpyDeviceToHost));
}
}  // namespace nectar
