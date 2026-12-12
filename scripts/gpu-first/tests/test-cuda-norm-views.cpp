// Link with ggml and ggml-base. --probe reports numerical failures on the old plugin.
#include "cuda-rows-bench.h"

static constexpr float eps = 1e-5f;
static bool bad(float v, double ref) {
    return !std::isfinite(v) || std::abs(v - ref) > 3e-5*(1.0 + std::abs(ref));
}

static int rows(ggml_backend_t b, ggml_op op, int width, bool inplace, int gap, bool shifted, bool affine, bool probe) {
    const int heads = 3, tokens = 5, samples = 2, count = heads*tokens*samples;
    const int pitch = width+gap;
    ggml_context_ptr ctx(ggml_init({24*ggml_tensor_overhead()+ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto g = ggml_new_graph(c);
    auto raw = ggml_new_tensor_4d(c, GGML_TYPE_F32, pitch, heads, tokens, samples);
    auto x = ggml_view_4d(c, raw, width, heads, tokens, samples, raw->nb[1], raw->nb[2], raw->nb[3], 0);
    ggml_tensor * y;
    switch (op) {
        case GGML_OP_NORM: y = inplace ? ggml_norm_inplace(c, x, eps) : ggml_norm(c, x, eps); break;
        case GGML_OP_RMS_NORM: y = inplace ? ggml_rms_norm_inplace(c, x, eps) : ggml_rms_norm(c, x, eps); break;
        case GGML_OP_L2_NORM: y = inplace ? ggml_l2_norm_inplace(c, x, eps) : ggml_l2_norm(c, x, eps); break;
        default: return 1;
    }
    auto w = ggml_new_tensor_1d(c, GGML_TYPE_F32, width);
    auto bias = ggml_new_tensor_1d(c, GGML_TYPE_F32, width);
    if (affine) { y = ggml_add(c, ggml_mul(c, y, w), bias); }
    ggml_build_forward_expand(g, y);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(buf && ggml_backend_supports_op(b, y));
    std::vector<float> data(pitch*count, 71.f), weights(width, 1.25f), offset(width, 0.25f);
    for (int r = 0; r < count; ++r) {
        for (int j = 0; j < width; ++j) {
            const int t = (j*11+r*5)%17 - 8;
            data[r*pitch+j] = shifted ? (r%2 ? 1024.f : 8192.f) + t/256.f : t/8.f;
        }
    }
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(bias, offset.data(), 0, ggml_nbytes(bias));
    for (int i = 0; i < 3; ++i) {
        ggml_backend_tensor_set(raw, data.data(), 0, ggml_nbytes(raw));
        CHECK(!execute(b, g, false));
    }
    auto result = inplace ? raw : y;
    std::vector<float> actual(ggml_nelements(result));
    ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
    int errors = 0, guards = 0;
    for (int r = 0; r < count; ++r) {
        const float * p = data.data()+r*pitch;
        double mean = 0, ss = 0;
        if (op == GGML_OP_NORM) {
            for (int j = 0; j < width; ++j) { mean += p[j]; }
            mean = float(mean/width);
        }
        for (int j = 0; j < width; ++j) { ss += (p[j]-mean)*(p[j]-mean); }
        const double denom = op == GGML_OP_L2_NORM ? std::max(std::sqrt(ss), double(eps)) : std::sqrt(ss/width + eps);
        for (int j = 0; j < width; ++j) {
            const double v = (p[j]-mean)/denom;
            errors += bad(actual[r*(inplace ? pitch : width)+j], affine ? v*weights[j]+offset[j] : v);
        }
        if (inplace) {
            for (int j = width; j < pitch; ++j) { guards += actual[r*pitch+j] != p[j]; }
        }
    }
    std::printf("rows %s width=%d inplace=%d gap=%d shift=%d affine=%d guards=%d errors=%d hash=%016llx\n",
        ggml_op_name(op), width, inplace, gap, shifted, affine, guards, errors, digest(actual.data(), ggml_nbytes(result)));
    CHECK(probe || !(guards || errors));
    return 0;
}

static int groups(ggml_backend_t b, int width, int channels, int groups, int samples, bool probe) {
    constexpr int h = 3;
    const int plane = width*h, stride = plane*channels;
    const int step = (channels+groups-1)/groups;
    ggml_context_ptr ctx(ggml_init({8*ggml_tensor_overhead()+ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto x = ggml_new_tensor_4d(c, GGML_TYPE_F32, width, h, channels, samples);
    auto y = ggml_group_norm(c, x, groups, eps);
    auto g = ggml_new_graph(c);
    ggml_build_forward_expand(g, y);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(buf && ggml_backend_supports_op(b, y));
    std::vector<float> data(stride*samples), actual(data.size());
    for (int i = 0; i < int(data.size()); ++i) { data[i] = float(i/stride)*2.f + float((i*3)%29-14)/16; }
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    CHECK(!execute(b, g, false));
    ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
    int errors = 0;
    for (int s = 0; s < samples; ++s) {
        for (int i = 0; i < channels; i += step) {
            int start = s*stride + i*plane, n = std::min(channels-i, step)*plane;
            double mean = 0, ss = 0;
            for (int j = start; j < start+n; ++j) { mean += data[j]; }
            mean /= n;
            for (int j = start; j < start+n; ++j) { ss += (data[j]-mean)*(data[j]-mean); }
            for (int j = start; j < start+n; ++j) { errors += bad(actual[j], (data[j]-mean)/std::sqrt(ss/n + eps)); }
        }
    }
    std::printf("group width=%d channels=%d groups=%d samples=%d errors=%d hash=%016llx\n",
        width, channels, groups, samples, errors, digest(actual.data(), ggml_nbytes(y)));
    CHECK(probe || !errors);
    return 0;
}

// The left operand of a fused multiply can also be a writable strided view.
static int scale_view(ggml_backend_t b, int width, int gap, bool probe) {
    constexpr int rows = 7;
    const int pitch = width + gap;
    ggml_context_ptr ctx(ggml_init({12*ggml_tensor_overhead()+ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto x = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows);
    auto storage = ggml_new_tensor_2d(c, GGML_TYPE_F32, pitch, rows);
    auto multiplier = ggml_view_2d(c, storage, width, rows, pitch*sizeof(float), 0);
    auto y = ggml_mul_inplace(c, multiplier, ggml_rms_norm(c, x, eps));
    auto graph = ggml_new_graph(c);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(buf && ggml_backend_supports_op(b, y));
    std::vector<float> data(pitch*rows, 77.f), input(width*rows, -1.f), out(data.size());
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < width; ++j) { data[r*pitch+j] = float((r*5+j)%29)/32; }
    }
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(storage, data.data(), 0, ggml_nbytes(storage));
    CHECK(!execute(b, graph, false));
    ggml_backend_tensor_get(storage, out.data(), 0, ggml_nbytes(storage));
    int errors = 0;
    for (int i = 0; i < pitch*rows; ++i) {
        errors += i%pitch < width ? bad(out[i], -data[i]/std::sqrt(1.+eps)) : out[i] != data[i];
    }
    std::printf("multiplier width=%d gap=%d errors=%d hash=%016llx\n", width, gap, errors, digest(out.data(), ggml_nbytes(storage)));
    CHECK(probe || !errors);
    return 0;
}

// A residual on the left may broadcast the normalized right operand.
static int residual(ggml_backend_t b, int width, int rows, bool probe) {
    ggml_context_ptr ctx(ggml_init({14*ggml_tensor_overhead()+ggml_graph_overhead(), nullptr, true}));
    CHECK(ctx);
    auto c = ctx.get();
    auto x = ggml_new_tensor_1d(c, GGML_TYPE_F32, width);
    auto w = ggml_new_tensor_1d(c, GGML_TYPE_F32, width);
    auto base = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows);
    auto y = ggml_add(c, base, ggml_mul(c, ggml_rms_norm(c, x, eps), w));
    auto g = ggml_new_graph(c);
    ggml_build_forward_expand(g, y);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, b));
    CHECK(buf && ggml_backend_supports_op(b, y));
    std::vector<float> v(width, 1.f), data(width*rows), actual(data.size());
    for (int i = 0; i < int(data.size()); ++i) { data[i] = float(i%113)/32; }
    ggml_backend_tensor_set(x, v.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(w, v.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(base, data.data(), 0, ggml_nbytes(base));
    ggml_backend_tensor_memset(y, 0, 0, ggml_nbytes(y));
    CHECK(!execute(b, g, false));
    ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
    int errors = 0;
    for (size_t i = 0; i < data.size(); ++i) { errors += bad(actual[i], data[i]+1/std::sqrt(1.+eps)); }
    std::printf("residual width=%d rows=%d errors=%d hash=%016llx\n", width, rows, errors, digest(actual.data(), ggml_nbytes(y)));
    CHECK(probe || !errors);
    return 0;
}

int main(int argc, char ** argv) {
    const bool probe = argc == 3 && !std::strcmp(argv[2], "--probe");
    CHECK(argc == 2 || probe);
    auto reg = ggml_backend_load(argv[1]);
    CHECK(reg && ggml_backend_reg_dev_count(reg));
    auto dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_ptr b(ggml_backend_dev_init(dev, nullptr));
    CHECK(b);
    for (int width : {127, 128, 1024, 4096}) {
        for (auto op : {GGML_OP_NORM, GGML_OP_RMS_NORM, GGML_OP_L2_NORM}) {
            for (int gap : {0, 4, 5}) {
                CHECK(!rows(b.get(), op, width, false, gap, false, false, probe));
                CHECK(!rows(b.get(), op, width, true, gap, false, false, probe));
            }
        }
        CHECK(!rows(b.get(), GGML_OP_NORM, width, false, 0, true, false, probe));
        CHECK(!rows(b.get(), GGML_OP_NORM, width, false, 4, true, true, probe));
        CHECK(!residual(b.get(), width, 1, probe));
        CHECK(!residual(b.get(), width, 7, probe));
        for (int gap : {0, 4, 5}) { CHECK(!scale_view(b.get(), width, gap, probe)); }
    }
    for (int width : {8, 256}) {
        for (int samples : {1, 3}) {
            CHECK(!groups(b.get(), width, 6, 3, samples, probe));
            CHECK(!groups(b.get(), width, 5, 3, samples, probe));
            CHECK(!groups(b.get(), width, 7, 5, samples, probe));
        }
    }
}
