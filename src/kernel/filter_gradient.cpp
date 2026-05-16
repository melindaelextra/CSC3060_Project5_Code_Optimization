#include "filter_gradient.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>

void initialize_filter_gradient(filter_gradient_args* args,
                        std::size_t width,
                        std::size_t height,
                        std::uint_fast64_t seed) {
    if (!args) {
        return;
    }

    assert(width >= 3);
    assert(height >= 3);

    args->width = width;
    args->height = height;
    args->out = 0.0f;

    const std::size_t count = width * height;

    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    args->data.a.resize(count);
    args->data.b.resize(count);
    args->data.c.resize(count);
    args->data.d.resize(count);
    args->data.e.resize(count);
    args->data.f.resize(count);
    args->data.g.resize(count);
    args->data.h.resize(count);
    args->data.i.resize(count);

    for (std::size_t k = 0; k < count; ++k) {
        args->data.a[k] = dist(gen);
        args->data.b[k] = dist(gen);
        args->data.c[k] = dist(gen);
        args->data.d[k] = dist(gen);
        args->data.e[k] = dist(gen);
        args->data.f[k] = dist(gen);
        args->data.g[k] = dist(gen);
        args->data.h[k] = dist(gen);
        args->data.i[k] = dist(gen);
    }
}

void naive_filter_gradient(float& out, const data_struct& data,
                   std::size_t width, std::size_t height) {
    const std::size_t W = width;
    const std::size_t H = height;
    constexpr float inv9 = 1.0f / 9.0f;

    double total = 0.0f;

    for (std::size_t y = 1; y + 1 < H; ++y) {
        for (std::size_t x = 1; x + 1 < W; ++x) {

            double sum_a = 0.0, sum_b = 0.0, sum_c = 0.0;
            for (int dy = -1; dy <= 1; ++dy) {
                const std::size_t row = (y + dy) * W;
                for (int dx = -1; dx <= 1; ++dx) {
                    const std::size_t idx = row + (x + dx);
                    sum_a += data.a[idx];
                    sum_b += data.b[idx];
                    sum_c += data.c[idx];
                }
            }
            const float avg_a = sum_a * inv9;
            const float avg_b = sum_b * inv9;
            const float avg_c = sum_c * inv9;
            const float p1 = avg_a * avg_b + avg_c;

            const std::size_t ym1 = (y - 1) * W;
            const std::size_t y0  = y * W;
            const std::size_t yp1 = (y + 1) * W;

            const std::size_t xm1 = x - 1;
            const std::size_t x0  = x;
            const std::size_t xp1 = x + 1;

            const float sobel_dx =
                -data.d[ym1 + xm1] + data.d[ym1 + xp1]
                -2.0f * data.d[y0 + xm1] + 2.0f * data.d[y0 + xp1]
                -data.d[yp1 + xm1] + data.d[yp1 + xp1];

            const float sobel_ex =
                -data.e[ym1 + xm1] + data.e[ym1 + xp1]
                -2.0f * data.e[y0 + xm1] + 2.0f * data.e[y0 + xp1]
                -data.e[yp1 + xm1] + data.e[yp1 + xp1];

            const float sobel_fx =
                -data.f[ym1 + xm1] + data.f[ym1 + xp1]
                -2.0f * data.f[y0 + xm1] + 2.0f * data.f[y0 + xp1]
                -data.f[yp1 + xm1] + data.f[yp1 + xp1];

            const float p2 = sobel_dx * sobel_ex + sobel_fx;

            const float sobel_gy =
                -data.g[ym1 + xm1] - 2.0f * data.g[ym1 + x0] - data.g[ym1 + xp1]
                + data.g[yp1 + xm1] + 2.0f * data.g[yp1 + x0] + data.g[yp1 + xp1];

            const float sobel_hy =
                -data.h[ym1 + xm1] - 2.0f * data.h[ym1 + x0] - data.h[ym1 + xp1]
                + data.h[yp1 + xm1] + 2.0f * data.h[yp1 + x0] + data.h[yp1 + xp1];

            const float sobel_iy =
                -data.i[ym1 + xm1] - 2.0f * data.i[ym1 + x0] - data.i[ym1 + xp1]
                + data.i[yp1 + xm1] + 2.0f * data.i[yp1 + x0] + data.i[yp1 + xp1];

            const float p3 = sobel_gy * sobel_hy + sobel_iy;

            total += p1 + p2 + p3;
        }
    }

    out = total;
}

void stu_filter_gradient(float& out, const data_struct& data,
                   std::size_t width, std::size_t height) {
    // TODO: You may need to add a function to convert data structure (not 
    // included in time measurement), then implement your version in 
    // stu_filter_gradient, whch is called by stu_filter_gradient_wrapper.
    const std::size_t W = width;
    const std::size_t H = height;
    constexpr float inv9 = 1.0f / 9.0f;

    const float* __restrict__ a = data.a.data();
    const float* __restrict__ b = data.b.data();
    const float* __restrict__ c = data.c.data();
    const float* __restrict__ d = data.d.data();
    const float* __restrict__ e = data.e.data();
    const float* __restrict__ f = data.f.data();
    const float* __restrict__ g = data.g.data();
    const float* __restrict__ h = data.h.data();
    const float* __restrict__ i_arr = data.i.data();

    double total = 0.0;

    #pragma omp parallel for reduction(+:total) schedule(static)
    for (std::size_t y = 1; y < (H - 1); ++y) {

        const std::size_t ym1 = (y - 1) * W;
        const std::size_t y0  = y * W;
        const std::size_t yp1 = (y + 1) * W;
        
        #pragma omp simd reduction(+:total)
        for (std::size_t x = 1; x < W - 1; ++x) {

            const std::size_t xm1 = x - 1;
            const std::size_t x0  = x;
            const std::size_t xp1 = x + 1;

            const std::size_t xm1_ym1 = ym1 + xm1;
            const std::size_t x_ym1   = ym1 + x0;
            const std::size_t xp1_ym1 = ym1 + xp1;

            const std::size_t xm1_y0 = y0 + xm1;
            const std::size_t x_y0   = y0 + x0;
            const std::size_t xp1_y0 = y0 + xp1;

            const std::size_t xm1_yp1 = yp1 + xm1;
            const std::size_t x_yp1   = yp1 + x0;
            const std::size_t xp1_yp1 = yp1 + xp1;

            // -------------------------
            // 3x3 mean filter (A, B, C)
            // -------------------------

            const float sum_a =
                a[xm1_ym1] + a[x_ym1] + a[xp1_ym1] +
                a[xm1_y0]  + a[x_y0]  + a[xp1_y0] +
                a[xm1_yp1] + a[x_yp1] + a[xp1_yp1];

            const float sum_b =
                b[xm1_ym1] + b[x_ym1] + b[xp1_ym1] +
                b[xm1_y0]  + b[x_y0]  + b[xp1_y0] +
                b[xm1_yp1] + b[x_yp1] + b[xp1_yp1];

            const float sum_c =
                c[xm1_ym1] + c[x_ym1] + c[xp1_ym1] +
                c[xm1_y0]  + c[x_y0]  + c[xp1_y0] +
                c[xm1_yp1] + c[x_yp1] + c[xp1_yp1];

            const float avg_a = sum_a * inv9;
            const float avg_b = sum_b * inv9;
            const float avg_c = sum_c * inv9;

            const float p1 = avg_a * avg_b + avg_c;

            // -------------------------
            // Sobel X (D, E, F)
            // -------------------------

            const float d_x =
                -d[xm1_ym1] + d[xp1_ym1]
                -2.0f * d[xm1_y0] + 2.0f * d[xp1_y0]
                -d[xm1_yp1] + d[xp1_yp1];

            const float e_x =
                -e[xm1_ym1] + e[xp1_ym1]
                -2.0f * e[xm1_y0] + 2.0f * e[xp1_y0]
                -e[xm1_yp1] + e[xp1_yp1];

            const float f_x =
                -f[xm1_ym1] + f[xp1_ym1]
                -2.0f * f[xm1_y0] + 2.0f * f[xp1_y0]
                -f[xm1_yp1] + f[xp1_yp1];

            const float p2 = d_x * e_x + f_x;

            // -------------------------
            // Sobel Y (G, H, I)
            // -------------------------

            const float g_y =
                -g[xm1_ym1] - 2.0f * g[x_ym1] - g[xp1_ym1]
                + g[xm1_yp1] + 2.0f * g[x_yp1] + g[xp1_yp1];

            const float h_y =
                -h[xm1_ym1] - 2.0f * h[x_ym1] - h[xp1_ym1]
                + h[xm1_yp1] + 2.0f * h[x_yp1] + h[xp1_yp1];

            const float i_y =
                -i_arr[xm1_ym1] - 2.0f * i_arr[x_ym1] - i_arr[xp1_ym1]
                + i_arr[xm1_yp1] + 2.0f * i_arr[x_yp1] + i_arr[xp1_yp1];

            const float p3 = g_y * h_y + i_y;

            total += (p1 + p2 + p3);
        }
    }

    out = static_cast<float>(total);
}

void naive_filter_gradient_wrapper(void* ctx) {
    auto& args = *static_cast<filter_gradient_args*>(ctx);
    args.out = 0.0f;
    naive_filter_gradient(args.out, args.data, args.width, args.height);
}
void stu_filter_gradient_wrapper(void* ctx) {
    auto& args = *static_cast<filter_gradient_args*>(ctx);
    args.out = 0.0f;
    stu_filter_gradient(args.out, args.data, args.width, args.height);
}

bool filter_gradient_check(void* stu_ctx, void* ref_ctx, lab_test_func naive_func) {
    auto& stu_args = *static_cast<filter_gradient_args*>(stu_ctx);
    auto& ref_args = *static_cast<filter_gradient_args*>(ref_ctx);

    ref_args.out = 0.0f;
    naive_func(ref_ctx);

    const auto eps = ref_args.epsilon;
    const double s = static_cast<double>(stu_args.out);
    const double r = static_cast<double>(ref_args.out);
    const double err = std::abs(s - r);
    const double atol = 1e-6;
    const double rel = (std::abs(r) > atol) ? err / std::abs(r) : err;
    debug_log("DEBUG: filter_gradient stu={} ref={} err={} rel={}\n",
              stu_args.out,
              ref_args.out,
              err,
              rel);

    return err <= (atol + eps * std::abs(r));
}
