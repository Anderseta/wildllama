#include "model_manager.h"
#include "name_conversion.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <thread>

static void check_line(bool value, int line) {
    if (!value) throw std::runtime_error("LoRA source cache regression, line " + std::to_string(line));
}

#define check(condition) check_line((condition), __LINE__)

// A 32-block Turbo-shaped index, with two tiny F32 values per tensor.
static void write_adapter(const std::filesystem::path& path, int layers) {
    nlohmann::ordered_json header;
    std::vector<float> payload;
    for (int block = 0; block < layers; ++block) {
        for (auto linear : {"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"}) {
            for (auto suffix : {".lora_A.weight", ".lora_B.weight"}) {
                std::string name = "transformer.transformer_blocks." + std::to_string(block) + "." + linear + suffix;
                size_t offset = payload.size() * sizeof(float);
                header[name] = {{"dtype", "F32"}, {"shape", {1, 2}}, {"data_offsets", {offset, offset + 8}}};
                payload.push_back(float(offset));
                payload.push_back(-float(offset + 1));
            }
        }
    }
    std::string bytes = header.dump();
    bytes.resize((bytes.size() + 7) / 8 * 8, ' ');
    uint64_t size = bytes.size();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&size), sizeof(size));
    out.write(bytes.data(), bytes.size());
    out.write(reinterpret_cast<const char*>(payload.data()), payload.size() * sizeof(float));
    check(out.good());
}

template<class Fn>
static double median_ms(Fn fn) {
    std::vector<double> times;
    for (int i = 0; i < 10; ++i) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        if (i) times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) {
    // Optional read-only measurement with installed files; reads their headers only.
    if (argc == 3) {
        ModelManager manager;
        check(manager.add_file(argv[1], "model.diffusion_model."));
        ModelManager::LoraSpec spec;
        spec.path = argv[2];
        spec.required = true;
        std::vector<ModelManager::LoraSpec> specs{spec};
        check(manager.prepare_lora_sources(specs));
        const auto id = specs.at(0).file_id;
        const auto& loader = manager.loader();
        const auto tensors = loader.file_tensors(id).size();
        check(tensors > 0);
        const double lookup = median_ms([&] { check(loader.file_tensors(id, VERSION_QWEN_IMAGE_2_1).size() > 0); });
        const double prepare = median_ms([&] { check(manager.prepare_lora_sources(specs)); });
        std::printf("%zu base and %zu LoRA tensors, median of 9: normalized index %.4f ms, unchanged preparation %.4f ms\n",
                    loader.get_tensor_storage_map().size(), tensors, lookup, prepare);
        return 0;
    }
    check(argc == 1);
    const auto file = std::filesystem::temp_directory_path() / ("wildimage-lora-source-" +
                        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".safetensors");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(path, ec); }
    } cleanup{file};
    const auto base = std::filesystem::path(file.u8string() + ".base.safetensors");
    Cleanup cleanup_base{base};
    write_adapter(file, 32);
    write_adapter(base, 1);
    ModelLoader initial;
    check(initial.add_file(base.u8string()));
    ModelManager manager;
    check(manager.set_loader(std::move(initial)));
    ModelManager::LoraSpec spec;
    spec.path = file.u8string();
    spec.required = true;
    std::vector<ModelManager::LoraSpec> specs{spec};
    check(manager.prepare_lora_sources(specs));
    const auto id = specs[0].file_id, revision = specs[0].file_revision;
    const auto& loader = manager.loader();
    const auto cat_revision = loader.revision();
    const auto raw = loader.file_tensors(id);
    check(id && revision && raw.size() == 448);
    for (SDVersion version : {VERSION_QWEN_IMAGE_2_1, VERSION_MOSS_IMAGE, VERSION_QWEN_IMAGE_2_1}) {
        auto normalized = loader.file_tensors(id, version);
        for (const auto& entry : raw) {
            auto found = normalized.find(convert_tensor_name(entry.first, version));
            check(found != normalized.end() && found->second.offset == entry.second.offset &&
                  found->second.file_id == id && found->second.file_revision == revision &&
                  found->second.nelements() == 2 && found->second.type == GGML_TYPE_F32);
        }
    }
    auto named = loader.file_tensors(id, VERSION_QWEN_IMAGE_2_1);
    const auto target = convert_tensor_name("lora.transformer.transformer_blocks.0.attn.to_q.lora_A.weight", VERSION_QWEN_IMAGE_2_1);
    check(named.count(target) == 1);
    // Only a different catalog member disappears; the isolated source remains readable.
    check(std::filesystem::remove(base));
    auto arena = ggml_init({65536, nullptr, false});
    auto output = ggml_new_tensor_1d(arena, GGML_TYPE_F32, 2);
    auto read = [&](const TensorStorage& t, ggml_tensor** dst) {
        check(t.name == target);
        *dst = output;
        return true;
    };
    check(loader.load_file_tensors(id, VERSION_QWEN_IMAGE_2_1, read, {target}));
    check(static_cast<float*>(output->data)[0] == 0.f && static_cast<float*>(output->data)[1] == -1.f);
    ggml_free(arena);

    double lookup = median_ms([&] { check(loader.file_tensors(id, VERSION_QWEN_IMAGE_2_1).size() == 448); });
    specs.push_back(spec);
    specs[0].multiplier = -0.75f;
    specs[1].tensor_name_prefix_filter = "model.diffusion_model";
    double prepare = median_ms([&] { check(manager.prepare_lora_sources(specs)); });
    check(specs[0].file_id == id && specs[1].file_id == id && specs[0].multiplier == -0.75f &&
          specs[1].tensor_name_prefix_filter == "model.diffusion_model" && loader.revision() == cat_revision);

    // Simultaneous read-only normalizations may ask for different architectures.
    auto compare = [&](SDVersion version) {
        for (int i = 0; i < 3; ++i) {
            auto map = loader.file_tensors(id, version);
            check(map.find(convert_tensor_name(raw.begin()->first, version)) != map.end());
        }
    };
    std::thread worker(compare, VERSION_MOSS_IMAGE);
    compare(VERSION_QWEN_IMAGE_2_1);
    worker.join();
    ModelLoader snapshot = loader;
    write_adapter(file, 1); // Same path, new revision and weights.
    check(manager.prepare_lora_sources(specs) && specs[0].file_id == id && specs[0].file_revision != revision);
    check(loader.file_tensors(id, VERSION_QWEN_IMAGE_2_1).size() == 14 &&
          snapshot.file_tensors(id, VERSION_QWEN_IMAGE_2_1).size() == 448);
    auto bad = spec;
    bad.path += ".missing";
    std::vector<ModelManager::LoraSpec> failed{bad};
    check(!manager.prepare_lora_sources(failed) && failed[0].file_id == 0 && loader.file_revision(id) == specs[0].file_revision);
    specs.clear();
    check(manager.prepare_lora_sources(specs) && loader.file_revision(id) == 0);
    std::printf("448-tensor LoRA, median of 9: normalized index %.4f ms, unchanged preparation %.4f ms; exact\n", lookup, prepare);
}
