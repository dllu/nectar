#include "workspace.cuh"

namespace nectar {
Renderer::Renderer() : work(new Workspace) { check(cudaFree(nullptr)); }
Renderer::~Renderer() = default;

namespace {
__device__ float interpolate(const Tile& t, const float* base, int x, int y, bool gate) {
    float center = (y + 0.5f) * t.bands / t.height;
    if (gate && !base[int(center) * t.width + x]) return 0;
    float band = fmaxf(0, center - 0.5f);
    int lo = int(band), hi = min(lo + 1, t.bands - 1);
    float a = base[lo * t.width + x], b = base[hi * t.width + x];
    return a + (b - a) * (band - lo);
}

// R and odd green come from the second physical line, even green and
// blue from the first. Keep signed dark residuals until final quantization.
__device__ float sensor(const Tile& t, int x, int y, int c) {
    int site = (c < 2 ? 2 * t.height : 0) + 2 * y + (c & 1);
    float value = t.raw[x * 4 * t.height + site];
    if (t.dark) value -= t.dark[site];
    if (t.flat) value *= t.flat[site];
    if (!t.coarse || x < t.model_first || x >= t.model_stop) return value;
    int offset = c * t.bands * t.width;
    float delta = t.paired ? t.coarse[offset + x]
                           : interpolate(t, t.coarse + offset, x, y, true);
    if (t.fine) delta += interpolate(t, t.fine + offset, x, y, true);
    float signal = value - t.black[c];
    if (t.protect && !t.paired) {
        float limit = t.relative * fmaxf(signal, 0);
        float limited = fmaxf(-limit, fminf(limit, delta));
        delta = t.scene ? delta + interpolate(t, t.scene, x, y, false) * (limited - delta)
                        : limited;
    }
    float weight = fminf(saturate(signal / t.shadow),
                         saturate((t.white[c] - value) / t.highlight[c]));
    float result = value + delta * weight;
    return t.paired ? fmaxf(t.black[c], result) : result;
}

__device__ float clip(float v) { return fminf(fmaxf(0, v), 65535); }

__device__ float calibrated(const Tile& t, int x, int y, int c) {
    float value = sensor(t, x, y, c);
    int i = y - t.row_start;
    if (i < 0 || i >= t.row_count) return value;
    auto bias = t.row_bias + c * t.row_count;
    float adjusted = clip(value - bias[i]);
    if (value >= 65535) return 65535;
    if (value > 0 || bias[i] >= 0) return adjusted;

    // Censored samples on a defective row. Find the two nearest usable
    // observations of this phase, including the good rows outside the band.
    int lo = i, hi = i;
    float a, b;
    do {
        a = sensor(t, x, t.row_start + --lo, c);
    } while (lo >= 0 && a <= 0 && bias[lo] < 0);
    do {
        b = sensor(t, x, t.row_start + ++hi, c);
    } while (hi < t.row_count && b <= 0 && bias[hi] < 0);
    if (lo >= 0) a = clip(a - bias[lo]);
    if (hi < t.row_count) b = clip(b - bias[hi]);
    float estimate = a + (b - a) * (i - lo) / (hi - lo);
    return fmaxf(0, (estimate + adjusted - hypotf(estimate - adjusted, 110)) * 0.5f);
}

__global__ void correct(Tile t, float* planes) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y, c = blockIdx.z;
    if (y < t.height)
        planes[(c * t.width + x) * t.height + y] = calibrated(t, x, y, c);
}

__device__ float pitched(const float* column, int h, int row, float shift) {
    int lo = int(floorf(shift));
    float fraction = shift - lo;
    float a = column[max(0, min(h - 1, row + lo))];
    float b = column[max(0, min(h - 1, row + lo + 1))];
    return a + fraction * (b - a);
}

// Sample each exposure once. Without pitch compensation skew is evaluated
// on the Bayer grid and interpolation happens *after* aperture integration.
__global__ void sample(Tile t, const float* planes, float4* lines, float* phase) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    int s = blockIdx.y;
    int rows = t.pitch ? t.height * 2 : t.height;
    if (y >= rows) return;
    auto grid = t.grid + 3 * s;
    float dy = (t.pitch ? y : 2 * y) - (t.height - 0.5f);
    float center = t.double_grid ? float(grid[0] + grid[1] * dy)
                                 : float(grid[0]) + float(grid[1]) * dy;
    int base = int(floorf(center)) - t.x0, half = int(ceil(grid[2]));
    float sum = 0, direction = 0, acc[4] = {};
    for (int x = max(0, base - half); x <= min(t.width - 1, base + half); ++x) {
        float dist = float(x + t.x0) - center;
        if (fabsf(dist) >= grid[2]) continue;
        // The angle is bounded by pi. The single-precision intrinsic keeps
        // this per-tap calculation off the Jetson's low-throughput FP64 units.
        float w = 1.0f + __cosf(3.14159265358979323846f * dist / float(grid[2]));
        sum += w;
        float offset = t.pitch ? t.pitch[x] : 0;
        if (t.pitch) {
            float r = offset + 1;
            direction += w * (1 - 2 * fabsf(r - 2 * floorf(r * 0.5f) - 1));
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            auto col = planes + (c * t.width + x) * t.height;
            float shift = (offset + ((y & 1) - (c & 1))) * 0.5f;
            float v = t.pitch ? pitched(col, t.height, y / 2, shift) : col[y];
            acc[c] += w * v;
        }
    }
    if (!sum) sum = 1;
    int i = s * rows + y;
    lines[i] = make_float4(acc[0] / sum, acc[1] / sum, acc[2] / sum, acc[3] / sum);
    if (phase) phase[i] = direction / sum;
}

__device__ float4 line(const Tile& t, const float4* lines, int s, int y) {
    if (t.pitch) return lines[s * (2 * t.height) + y];
    auto col = lines + s * t.height;
    auto a = col[y / 2];
    if (y & 1) {
        auto b = col[min(t.height - 1, y / 2 + 1)];
        a.x = (a.x + b.x) * 0.5f;
        a.z = (a.z + b.z) * 0.5f;
    } else {
        auto b = col[max(0, y / 2 - 1)];
        a.y = (a.y + b.y) * 0.5f;
        a.w = (a.w + b.w) * 0.5f;
    }
    return a;
}

__device__ float ratio(float a, float b) {
    return a + b > 0 ? (a - b) / (a + b) : 0;
}

__device__ float fused(const Tile& t, const float4* lines, const float* phase,
                       int s, int y, float odd, float even) {
    float r[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        int i = min(t.samples - 1, max(0, s + k - 2));
        float a = line(t, lines, max(i - 1, 0), y).y;
        float b = line(t, lines, i, y).z;
        r[k] = ratio(fmaxf(a, 0), fmaxf(b, 0));
    }
    float center = r[2];
#pragma unroll
    for (int i = 1; i < 5; ++i) {
#pragma unroll
        for (int j = i; j > 0; --j) {
            float a = r[j - 1], b = r[j];
            r[j - 1] = fminf(a, b);
            r[j] = fmaxf(a, b);
        }
    }
    float detail = fminf(odd, even) * (center - r[2]);
    if (phase) {
        int h = 2 * t.height;
        detail *= 0.5f * (phase[max(s - 1, 0) * h + y] + phase[s * h + y]);
    }
    return clip(0.5f * (odd + even + (odd - even) * center) + ((y & 1) ? detail : -detail));
}

// Invert the signal-weighted green mean near a legacy clipped readout.
// Recovery gains estimate missing measurements only; store camera RGB.
__device__ void recover(float& r, float& g, float& b, float gap, float rg, float bg) {
    float red = r * rg, blue = b * bg;
    float signal = fmaxf(fmaxf(red, g), blue);
    float scale = signal / fmaxf(gap, 1);
    float strength = fminf(gap / 128, 1);
    float weak = fade((scale - 0.8f) / 1.35f) * strength;
    g += (signal - g) * weak;
    r += fmaxf(g - red, 0) * weak / rg;
    float total = g + sqrtf(fmaxf(g * g - gap * gap, 0));
    float loss = 0.5f * gap * (1 + fminf(gap / fmaxf(total, 1), 1));
    float support = fade(fabsf(red - g) / fmaxf(0.3f * g, 1));
    support *= fade(blue / fmaxf(gap, 1));
    support *= fade((scale - 1.3f) / 0.9f) * strength;
    loss += support * fmaxf(g - blue - loss, 0);
    b += fminf(fmaxf(g - blue, 0), loss) * fade((scale - 1.4f) / 4.5f) / bg;
}

__global__ void compose(Tile t, const float4* lines, const float* phase,
                        uint16_t* rgb, float* green) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= 2 * t.height) return;
    int x = blockIdx.y, s = t.first + x;
    auto prev = line(t, lines, max(0, s - 1), y);
    auto curr = line(t, lines, s, y);
    int i = y * t.count + x;
    if (green) {
        green[i] = 0.5f * (prev.y + curr.z);
        return;
    }
    float r = clip(prev.x), b = clip(curr.w);
    float g = fused(t, lines, phase, s, y, fmaxf(prev.y, 0), fmaxf(curr.z, 0));
    if (t.gap) recover(r, g, b, t.gap[y], t.red_gain, t.blue_gain);
    rgb[3 * i] = uint16_t(clip(r));
    rgb[3 * i + 1] = uint16_t(clip(g));
    rgb[3 * i + 2] = uint16_t(clip(b));
}
}  // namespace

void Renderer::render(const Tile& tile, uint16_t* linear, float* green) {
    auto& w = *work;
    w.cursor = 0;
    Tile t = tile;
    int sites = 4 * t.height, bands = t.bands * t.width;
    t.raw = w.upload(t.raw, sites * t.width);
    t.dark = w.upload(t.dark, sites);
    t.flat = w.upload(t.flat, sites);
    t.pitch = w.upload(t.pitch, t.width);
    t.coarse = w.upload(t.coarse, 4 * bands);
    t.fine = w.upload(t.fine, 4 * bands);
    t.scene = w.upload(t.scene, bands);
    t.row_bias = w.upload(t.row_bias, 4 * t.row_count);
    t.grid = w.upload(t.grid, 3 * t.samples);
    t.gap = w.upload(t.gap, 2 * t.height);
    auto planes = w.allocate<float>(sites * t.width);
    int rows = t.pitch ? 2 * t.height : t.height;
    auto lines = w.allocate<float4>(t.samples * rows);
    auto phase = t.pitch ? w.allocate<float>(t.samples * rows) : nullptr;
    int pixels = 2 * t.height * t.count;
    auto rgb = linear ? w.allocate<uint16_t>(3 * pixels) : nullptr;
    auto gray = green ? w.allocate<float>(pixels) : nullptr;
    constexpr int n = 128;
    correct<<<dim3((t.height + n - 1) / n, t.width, 4), n>>>(t, planes);
    sample<<<dim3((rows + n - 1) / n, t.samples), n>>>(t, planes, lines, phase);
    compose<<<dim3((2 * t.height + n - 1) / n, t.count), n>>>(t, lines, phase, rgb, gray);
    check(cudaGetLastError());
    if (green) check(cudaMemcpy(green, gray, pixels * sizeof(float), cudaMemcpyDeviceToHost));
    else check(cudaMemcpy(linear, rgb, 3 * pixels * sizeof(uint16_t), cudaMemcpyDeviceToHost));
}
}  // namespace nectar
