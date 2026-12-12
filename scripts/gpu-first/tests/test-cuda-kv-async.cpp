// Link with ggml and ggml-base. Pass an isolated CUDA backend path as argv[1].
#include "ggml-cpp.h"
#include "ggml-cuda.h"
#include "ggml-cuda-kv-growth.h"
#include "ggml-cuda-upload.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(int argc, char ** argv) {
    CHECK(argc == 2);
    const auto reg = ggml_backend_load(argv[1]);
    CHECK(reg);
    if (!ggml_backend_reg_dev_count(reg)) { return 77; }
    const auto device = ggml_backend_reg_dev_get(reg, 0);
    const auto proc = [reg](const char * name) { return ggml_backend_reg_get_proc_address(reg, name); };
    auto kv = static_cast<const ggml_backend_cuda_kv_growth_api *>(proc("ggml_backend_cuda_kv_growth_api"));
    auto upload = static_cast<const ggml_backend_cuda_upload_api *>(proc("ggml_backend_cuda_upload_api"));
    auto trim = reinterpret_cast<ggml_backend_cuda_kv_trim_t>(proc("ggml_backend_cuda_kv_trim_empty"));
    auto live = reinterpret_cast<ggml_backend_cuda_kv_range_committed_t>(proc("ggml_backend_cuda_kv_range_committed"));
    auto room = reinterpret_cast<size_t (*)(size_t)>(proc("ggml_cuda_swap_kv_initial_room"));
    auto host = reinterpret_cast<size_t (*)(ggml_backend_buffer_t)>(proc("ggml_cuda_kv_host_committed"));
    auto supported = reinterpret_cast<bool (*)(ggml_backend_buffer_type_t)>(proc("ggml_cuda_kv_host_supported"));
    auto set_limit = reinterpret_cast<decltype(&ggml_backend_cuda_set_memory_limit)>(proc("ggml_backend_cuda_set_memory_limit"));
    auto stats = reinterpret_cast<decltype(&ggml_backend_cuda_get_memory_stats)>(proc("ggml_backend_cuda_get_memory_stats"));
    CHECK(kv && kv->version == 1 && trim && live && room && host && supported && upload && upload->version == 1);
    CHECK(set_limit && stats && set_limit(device, 64u << 20, true));
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    const auto b = backend.get();
    CHECK(b);
    auto buft = ggml_backend_get_default_buffer_type(b);
    const size_t p = kv->granularity(buft);
    if (!p || p > (4u << 20)) { return 77; }
    const bool spill = supported(buft);
    ggml_backend_cuda_memory_stats before{}, after{};
    CHECK(stats(device, &before));
    {
        ggml_context_ptr ctx(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}));
        ggml_backend_buffer_ptr a(kv->reserve(buft, 5*p)), dest(kv->reserve(buft, 5*p));
        CHECK(ctx && a && dest);
        auto x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 5*p);
        auto y = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 5*p);
        CHECK(ggml_backend_tensor_alloc(a.get(), x, ggml_backend_buffer_get_base(a.get())) == GGML_STATUS_SUCCESS);
        CHECK(ggml_backend_tensor_alloc(dest.get(), y, ggml_backend_buffer_get_base(dest.get())) == GGML_STATUS_SUCCESS);
        ggml_backend_buffer_clear(a.get(), 0);
        CHECK(kv->committed(a.get()) == 0);
        constexpr size_t row = 256;
        std::vector<uint8_t> input(3*row), output(3*row);
        for (size_t i = 0; i < input.size(); ++i) { input[i] = uint8_t(i*17 + i/row); }
        const size_t saved = room(p);
        ggml_backend_tensor_set_2d_async(b, x, input.data(), 8, row, 3, 2*p, row);
        room(saved);
        ggml_backend_tensor_get_2d_async(b, x, output.data(), 8, row, 3, 2*p, row);
        ggml_backend_synchronize(b);
        CHECK(input == output && kv->committed(a.get()) == 3*p && !live(a.get(), p, 1));
        CHECK(host(a.get()) == (spill ? 2*p : 0));
        CHECK(kv->clear_existing(a.get(), p, 3*p));
        CHECK(kv->committed(a.get()) == 3*p);
        // Copy through unbacked holes in both operands. Missing source bytes are zero.
        ggml_backend_tensor_copy_async(b, b, x, y);
        std::vector<uint8_t> result(5*p), expected(5*p);
        std::copy_n(input.data(), row, expected.data()+8);
        std::copy_n(input.data()+2*row, row, expected.data()+4*p+8);
        ggml_backend_tensor_get_async(b, y, result.data(), 0, result.size());
        ggml_backend_synchronize(b);
        CHECK(expected == result && live(a.get(), 0, 5*p) && live(dest.get(), 0, 5*p));
        CHECK(trim(a.get(), nullptr, 0) && !kv->committed(a.get()) && !host(a.get()));
        // Read sparse, never-written pages then write across a fresh page boundary.
        ggml_backend_tensor_get_2d_async(b, x, output.data(), 0, row, 3, 2*p, row);
        ggml_backend_synchronize(b);
        CHECK(std::all_of(output.begin(), output.end(), [](uint8_t v) { return v == 0; }));
        CHECK(kv->committed(a.get()) == 3*p);
        ggml_backend_tensor_set_async(b, x, input.data(), p-8, input.size());
        ggml_backend_tensor_get_async(b, x, output.data(), p-8, output.size());
        ggml_backend_synchronize(b);
        CHECK(input == output && kv->committed(a.get()) == 4*p);
        CHECK(trim(a.get(), nullptr, 0));
        // A compact pitched copy spans consecutive GPU and host pages. It must
        // also work with the blocking buffer interface, with no extra pages.
        const size_t previous = room(p);
        ggml_backend_tensor_set_2d_async(b, x, input.data(), 8, row, 3, p, row);
        room(previous);
        ggml_backend_tensor_get_2d_async(b, x, output.data(), 8, row, 3, p, row);
        ggml_backend_synchronize(b);
        CHECK(input == output && kv->committed(a.get()) == 3*p);
        CHECK(trim(a.get(), nullptr, 0));
        std::fill(output.begin(), output.end(), 0);
        ggml_backend_tensor_set_2d(x, input.data(), 8, row, 3, 2*p, row);
        ggml_backend_tensor_get_2d(x, output.data(), 8, row, 3, 2*p, row);
        CHECK(input == output && kv->committed(a.get()) == 3*p);
        CHECK(trim(a.get(), nullptr, 0));
        CHECK(ggml_backend_dev_host_buffer_type(device));
        ggml_backend_buffer_ptr pinned(ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(device), input.size()));
        CHECK(pinned);
        auto source = ggml_backend_buffer_get_base(pinned.get());
        std::memcpy(source, input.data(), input.size());
        auto queue = upload->create(b);
        CHECK(queue && upload->begin(queue, b));
        CHECK(upload->copy(queue, x, source, p, input.size()) && upload->record(queue, 0));
        CHECK(upload->synchronize(queue) && upload->wait_host(queue, 0));
        CHECK(upload->begin(queue, b) && upload->copy(queue, x, source, 2*p, input.size()));
        CHECK(upload->record(queue, 0) && upload->end(queue, b) && upload->wait_host(queue, 0));
        upload->free(queue);
        ggml_backend_tensor_get_async(b, x, output.data(), 2*p, output.size());
        ggml_backend_synchronize(b);
        CHECK(output == input && kv->committed(a.get()) == 2*p);
        CHECK(trim(a.get(), nullptr, 0));
        ggml_backend_buffer_clear(a.get(), 0x35);
        ggml_backend_tensor_get_async(b, x, output.data(), 0, output.size());
        ggml_backend_synchronize(b);
        CHECK(std::all_of(output.begin(), output.end(), [](uint8_t v) { return v == 0x35; }));
    }
    CHECK(stats(device, &after) && before.managed_used_bytes == after.managed_used_bytes);
    std::printf("PASS KV async 1D/2D, GPU copy, pinned queue, trim, sparse fill. page=%zu host=%zu peak=%zu remaining=%zu\n",
                p, spill ? 2*p : 0, after.managed_peak_bytes, after.managed_used_bytes);
    backend.reset();
    CHECK(set_limit(device, 0, false));
}
