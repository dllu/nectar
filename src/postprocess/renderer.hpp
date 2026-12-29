#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace nectar {

// All pointers refer to contiguous host arrays. Raw16 pairs are laid out as
// recorded, with two physical lines per column. Calibration precedes geometry.
struct Tile {
    int height, width, x0;  // Bayer rows, columns in tile, first absolute column
    const uint16_t* raw;
    const float *dark, *flat, *pitch;

    // Model planes are [channel, band, x], cropped to this tile. Outside
    // the modeled interval corrections are zero (original camera padding).
    int bands, model_first, model_stop;
    bool paired, protect;
    const float *coarse, *fine, *scene;
    float black[4], white[4], highlight[4], shadow, relative;
    int row_start, row_count;
    const float* row_bias;

    // [column, (position, signed skew slope, aperture)]. Include one
    // preceding exposure and two columns on each side for green fusion.
    int samples, first, count;
    const double* grid;
    bool double_grid;
    const float* gap;
    float red_gain, blue_gain;
};

struct Display {
    int width, height;
    const uint16_t* rgb;
    enum class Denoise { Off, Wiener, NLM };
    Denoise denoise = Denoise::NLM;
    float balance[3], matrix[9], black, range;
    float gaussian1[5], gaussian2[9];
    // Linear-camera variance = read_variance + shot * level.
    float shot[3], read_variance[3], shoulder;
    bool correct_neutral;
    float neutral[3], lift[3], threshold, anchor, end;
};

// Each renderer owns a reusable GPU workspace. A call completes its device
// work before returning and never retains pointers into its input arrays.
struct Workspace;
class Renderer {
   public:
    Renderer();
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    void render(const Tile& tile, uint16_t* linear, float* green);
    // Optionally return the same denoised samples before JPEG development.
    // The linear output can reuse the input strip's storage.
    void display(const Display& strip, uint8_t* bgr, uint16_t* linear = nullptr);

   private:
    std::unique_ptr<Workspace> work;
};

// Cache a pair of compact green windows across all integer and fractional
// displacements tried by the speed estimator.
class Registration {
   public:
    Registration();
    ~Registration();
    void coarse(int rows, int cols, int margin, const float* a, const float* b,
                float floor_a, float floor_b, float threshold, double* result);
    void prepare(int rows, int cols, int margin, const float* weighted,
                 const float* global, const float* weights, const double* support,
                 const float* search);
    int rows() const { return height; }
    void measure(int start, int count, double fraction, bool masked, double* result);

   private:
    int height = 0, width = 0, padding = 0;
    const float *reference, *centered, *mask, *target;
    const double* mass;
    double* output;
    std::unique_ptr<Workspace> work;
};
}  // namespace nectar
