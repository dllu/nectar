#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "renderer.hpp"

namespace py = pybind11;
using nectar::Renderer;

namespace {
template <class T>
using Array = py::array_t<T, py::array::c_style>;

void require(bool ok, const char* message) {
    if (!ok) throw py::value_error(message);
}

// The dictionary owns every array until the synchronous native call returns.
// Reject implicit type conversions here: their temporaries would expire early.
const float* field(const py::dict& options, const char* name, size_t count) {
    auto value = options[name];
    if (value.is_none()) return nullptr;
    require(Array<float>::check_(value), name);
    auto array = py::reinterpret_borrow<Array<float>>(value);
    require(size_t(array.size()) == count, name);
    return array.data();
}

template <size_t N>
void read(const py::dict& options, const char* name, float (&dest)[N]) {
    auto data = field(options, name, N);
    require(data, name);
    std::copy_n(data, N, dest);
}

py::array render(Renderer& renderer, Array<uint16_t> raw, Array<double> grid,
                 int first, int count, bool green, const py::dict& options) {
    require(raw.ndim() == 3 && raw.shape(1) == 2 && raw.shape(2) % 2 == 0 &&
                raw.shape(2) >= 2 && raw.shape(2) <= 4096 &&
                raw.shape(0) > 0 && raw.shape(0) <= 8192, "invalid Raw16 tile");
    require(grid.ndim() == 2 && grid.shape(1) == 3 && grid.shape(0) <= 8192 &&
                first >= 0 && count > 0 && first <= grid.shape(0) - count,
            "invalid sampling grid");
    nectar::Tile t{};
    t.width = raw.shape(0);
    t.height = raw.shape(2) / 2;
    t.raw = raw.data();
    t.grid = grid.data();
    t.samples = grid.shape(0);
    t.first = first;
    t.count = count;
    t.x0 = options["x0"].cast<int>();
    t.double_grid = options["double_grid"].cast<bool>();
    t.dark = field(options, "dark", 4 * t.height);
    t.flat = field(options, "flat", 4 * t.height);
    t.pitch = field(options, "pitch", t.width);
    t.bands = options["bands"].cast<int>();
    require(t.bands >= 0 && t.bands <= t.height, "invalid correction band count");
    if (t.bands) {
        size_t n = t.width * t.bands;
        t.paired = options["paired"].cast<bool>();
        t.model_first = options["model_first"].cast<int>();
        t.model_stop = options["model_stop"].cast<int>();
        t.protect = options["protect"].cast<bool>();
        t.coarse = field(options, "coarse", 4 * n);
        t.fine = field(options, "fine", 4 * n);
        t.scene = field(options, "scene", n);
        read(options, "black", t.black);
        read(options, "white", t.white);
        read(options, "highlight", t.highlight);
        t.shadow = options["shadow"].cast<float>();
        t.relative = options["relative"].cast<float>();
    }
    t.row_count = options["row_count"].cast<int>();
    if (t.row_count) {
        t.row_start = options["row_start"].cast<int>();
        require(t.row_count > 0 && t.row_start > 0 && t.row_start < t.height - t.row_count,
                "row calibration needs an adjacent good row on each side");
        t.row_bias = field(options, "row_bias", 4 * t.row_count);
        require(t.row_bias, "missing row bias");
    }
    t.gap = field(options, "gap", 2 * t.height);
    if (t.gap) {
        t.red_gain = options["red_gain"].cast<float>();
        t.blue_gain = options["blue_gain"].cast<float>();
    }
    if (green) {
        Array<float> out({2 * t.height, count});
        renderer.render(t, nullptr, out.mutable_data());
        return out;
    }
    Array<uint16_t> out({2 * t.height, count, 3});
    renderer.render(t, out.mutable_data(), nullptr);
    return out;
}

Array<uint8_t> display(Renderer& renderer, Array<uint16_t> camera, const py::dict& opts,
                       bool denoise_in_place) {
    require(camera.ndim() == 3 && camera.shape(2) == 3 &&
                camera.shape(0) > 0 && camera.shape(1) > 0 &&
                camera.size() <= 32 * 1024 * 1024, "invalid display strip");
    nectar::Display d{};
    d.height = camera.shape(0);
    d.width = camera.shape(1);
    d.rgb = camera.data();
    if (opts.contains("denoise")) {
        using Mode = nectar::Display::Denoise;
        auto mode = opts["denoise"].cast<std::string>();
        if (mode == "off") d.denoise = Mode::Off;
        else if (mode == "wiener") d.denoise = Mode::Wiener;
        else require(mode == "nlm", "invalid denoising mode");
    }
    read(opts, "balance", d.balance);
    read(opts, "matrix", d.matrix);
    read(opts, "gaussian1", d.gaussian1);
    read(opts, "gaussian2", d.gaussian2);
    d.black = opts["black"].cast<float>();
    d.range = opts["range"].cast<float>();
    read(opts, "shot", d.shot);
    read(opts, "read_variance", d.read_variance);
    d.shoulder = opts["shoulder"].cast<float>();
    d.correct_neutral = opts["correct_neutral"].cast<bool>();
    if (d.correct_neutral) {
        read(opts, "neutral", d.neutral);
        read(opts, "lift", d.lift);
        d.threshold = opts["threshold"].cast<float>();
        d.anchor = opts["anchor"].cast<float>();
        d.end = opts["end"].cast<float>();
    }
    Array<uint8_t> out({d.height, d.width, 3});
    renderer.display(d, out.mutable_data(), denoise_in_place ? camera.mutable_data() : nullptr);
    return out;
}

// Integrate the fitted log-speed cubic in double precision. Evaluating
// SciPy's PPoly coefficients here avoids rebuilding a spline per pixel.
py::tuple positions(Array<double> knots, Array<double> coefficients,
                    double direction, int width) {
    int n = knots.size() - 1;
    require(n >= 1 && coefficients.size() == 4 * n && width > 0 &&
                std::abs(direction) == 1, "invalid log speed model");
    const auto* k = knots.data();
    const auto* c = coefficients.data();
    require(std::is_sorted(k, k + n + 1), "invalid knots");
    std::vector<double> xs, steps;
    double x = direction > 0 ? 0 : width - 1;
    while (x >= 0 && x < width) {
        int i = std::clamp(int(std::upper_bound(k, k + n + 1, x) - k) - 1, 0, n - 1);
        double u = std::clamp(x, k[0], k[n]);
        double t = u - k[i];
        double value = ((c[i] * t + c[n + i]) * t + c[2 * n + i]) * t + c[3 * n + i];
        double slope = (3 * c[i] * t + 2 * c[n + i]) * t + c[2 * n + i];
        double step = std::exp(value + slope * (x - u));
        require(step > 0 && std::isfinite(step), "invalid spline step");
        step = direction * std::max(0.1, step);
        xs.push_back(x);
        steps.push_back(step);
        x += step;
    }
    return py::make_tuple(Array<double>(xs.size(), xs.data()),
                          Array<double>(steps.size(), steps.data()));
}
}  // namespace

PYBIND11_MODULE(_nectar_cuda, m) {
    py::class_<Renderer>(m, "Renderer")
        .def(py::init<>())
        .def("render", &render)
        .def("display", &display, py::arg("camera").noconvert(), py::arg("options"),
             py::arg("denoise_in_place") = false);
    m.def("positions", &positions);
    using nectar::Registration;
    py::class_<Registration>(m, "Registration")
        .def(py::init<>())
        .def("coarse", [](Registration& r, Array<float> a, Array<float> b,
                          float floor_a, float floor_b, float threshold) {
            require(a.ndim() == 2 && b.ndim() == 2 && a.shape(0) == b.shape(0),
                    "mismatched green windows");
            int rows = a.shape(0), cols = a.shape(1) - 2;
            int margin = (b.shape(1) - cols) / 2;
            require(rows >= 2 && rows <= 4096 && cols > 0 && cols <= 4096 &&
                        margin >= 2 && margin <= 128 && b.shape(1) == cols + 2 * margin,
                    "invalid integer correlation window");
            Array<double> out({2 * margin - 1, 5});
            r.coarse(rows, cols, margin, a.data(), b.data(), floor_a, floor_b,
                     threshold, out.mutable_data());
            return out;
        })
        .def("prepare", [](Registration& r, Array<float> weighted, Array<float> global,
                           Array<float> mask, Array<double> support, Array<float> search) {
            require(weighted.ndim() == 2 && search.ndim() == 2, "invalid speed windows");
            int rows = weighted.shape(0), cols = weighted.shape(1);
            int margin = (search.shape(1) - cols) / 2;
            require(weighted.size() == global.size() && weighted.size() == mask.size() &&
                        rows == support.size() && rows == search.shape(0) &&
                        search.shape(1) == cols + 2 * margin, "mismatched speed windows");
            r.prepare(rows, cols, margin, weighted.data(), global.data(), mask.data(),
                      support.data(), search.data());
        })
        .def("measure", [](Registration& r, int start, int count, double f, bool masked) {
            require(count > 0 && count <= 256, "invalid lag count");
            Array<double> result({r.rows(), count, 2});
            r.measure(start, count, f, masked, result.mutable_data());
            return result;
        });
}
