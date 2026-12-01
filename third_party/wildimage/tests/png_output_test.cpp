#include "common/media_io.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<uint8_t> noise(size_t count) {
    std::vector<uint8_t> pixels(count);
    uint32_t state = 149;
    for (auto& value : pixels) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        value = static_cast<uint8_t>(state >> 24);
    }
    return pixels;
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const fs::path output = fs::u8path(argv[1]) / "png-output-test.png";
    if (fs::exists(output)) return 1;

    const std::string metadata = R"({"seed":42})";
    for (int channels = 1; channels <= 4; ++channels) {
        if (!sd_set_memory_budget("0.0078125", true, "0")) return 2;
        const int width = 73, height = 47;
        const auto pixels = noise(width * height * channels);
        if (!write_image_to_file(output.u8string(), pixels.data(), width, height, channels, metadata)) return 3;
        std::ifstream file(output, std::ios::binary);
        const std::vector<uint8_t> disk{std::istreambuf_iterator<char>(file), {}};
        file.close();
        const auto memory = encode_image_to_vector(EncodedImageFormat::PNG, pixels.data(), width, height, channels, metadata);
        if (disk.empty() || disk != memory || std::search(disk.begin(), disk.end(), metadata.begin(), metadata.end()) == disk.end()) return 4;
        int w = 0, h = 0, c = 0;
        auto* decoded = load_image_from_file(output.u8string().c_str(), w, h, c, 0, 0, channels);
        const bool exact = decoded && w == width && h == height && c == channels && std::equal(pixels.begin(), pixels.end(), decoded);
        sd_host_free(decoded);
        if (!exact) return 5;
        fs::remove(output);
    }

    // A 3 MiB input fits in 8 MiB of codec workspace. An extra reservation
    // for two complete rasters would make the same file impossible to save.
    const auto pixels = noise(1024 * 1024 * 3);
    if (!write_image_to_file(output.u8string(), pixels.data(), 1024, 1024, 3)) return 6;
    fs::remove(output);

    // A large metadata chunk can fail the final PNG allocation after successful
    // compression. Reconfiguring the budget requires all live charges to be gone.
    if (!sd_set_memory_budget("0.001953125", true, "0")) return 7;
    const std::string large_metadata = "{\"prompt\":\"" + std::string(3 * 1024 * 1024, 'x') + "\"}";
    if (write_image_to_file(output.u8string(), pixels.data(), 16, 16, 3, large_metadata) || fs::exists(output)) return 8;
    return sd_set_memory_budget("0.001953125", true, "0") ? 0 : 9;
}
