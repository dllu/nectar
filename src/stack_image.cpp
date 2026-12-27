#include "stack_image.hpp"

#include <algorithm>
#include <csetjmp>
#include <cstdio>
#include <stdexcept>

#include <jpeglib.h>

namespace nectar {
namespace {

// Keep the decoder and its output outside the setjmp frame. A JPEG error
// must unwind through normal C++ destructors instead of terminating the UI.
struct Decoder {
    jpeg_decompress_struct jpeg{};
    jpeg_error_mgr errors{};
    std::jmp_buf bail;
    char message[JMSG_LENGTH_MAX]{};
    FILE* file = nullptr;

    ~Decoder() {
        jpeg_destroy_decompress(&jpeg);
        if (file) std::fclose(file);
    }

    void read(StackImage& out, StackRegion request, const std::atomic<bool>& cancel) {
        jpeg.err = jpeg_std_error(&errors);
        errors.error_exit = [](j_common_ptr c) {
            auto* self = static_cast<Decoder*>(c->client_data);
            c->err->format_message(c, self->message);
            std::longjmp(self->bail, 1);
        };
        jpeg.client_data = this;
        if (setjmp(bail)) throw std::runtime_error(message);
        jpeg_create_decompress(&jpeg);
        jpeg_stdio_src(&jpeg, file);
        jpeg_read_header(&jpeg, TRUE);
        out.full_width = jpeg.image_width;
        out.full_height = jpeg.image_height;
        const bool overview = request.step == 0;
        if (overview) {
            request.step = 1;
            while (request.step < 8 &&
                   std::max(out.full_width, out.full_height) > 2400 * request.step)
                request.step *= 2;
        }
        jpeg.scale_num = 1;
        jpeg.scale_denom = request.step;
        jpeg.out_color_space = JCS_RGB;
        // Multiscan files can require full-frame coefficient storage. Nectar
        // writes sequential JPEGs, which need only a few scanlines internally.
        jpeg.mem->max_memory_to_use = 96L << 20;
        jpeg_start_decompress(&jpeg);
        int width = jpeg.output_width, height = jpeg.output_height;
        if (overview) {
            request.width = width;
            request.height = height;
        } else {
            if (request.x < 0 || request.y < 0 || request.width <= 0 ||
                request.height <= 0 || request.x + request.width > width ||
                request.y + request.height > height)
                throw std::runtime_error("Stack changed during decoding");
            // libjpeg-turbo rounds the left edge out to an MCU boundary.
            JDIMENSION left = request.x, span = request.width;
            jpeg_crop_scanline(&jpeg, &left, &span);
            request.x = left;
            request.width = span;
        }
        out.region = request;
        while (int(jpeg.output_scanline) < request.y) {
            if (cancel) return;
            int skip = std::min(128, request.y - int(jpeg.output_scanline));
            if (!jpeg_skip_scanlines(&jpeg, skip))
                throw std::runtime_error("Cannot seek to JPEG row");
        }
        size_t stride = 3u * request.width;
        out.rgb.resize(stride * request.height);
        for (int y = 0; y < request.height; ++y) {
            if (cancel) return;
            JSAMPROW row = out.rgb.data() + y * stride;
            if (!jpeg_read_scanlines(&jpeg, &row, 1))
                throw std::runtime_error("Incomplete JPEG row");
        }
        if (overview) jpeg_finish_decompress(&jpeg);
        if (errors.num_warnings) throw std::runtime_error("Damaged or incomplete JPEG");
    }
};

}  // namespace

StackImage decode_stack(const std::filesystem::path& path, StackRegion request,
                        const std::atomic<bool>& cancel) {
    Decoder decoder;
    decoder.file = std::fopen(path.c_str(), "rb");
    if (!decoder.file) throw std::runtime_error("Cannot open stack JPEG");
    StackImage out;
    decoder.read(out, request, cancel);
    return out;
}

}  // namespace nectar
