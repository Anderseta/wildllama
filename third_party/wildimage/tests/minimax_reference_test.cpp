// Run in an empty, isolated test directory. This test needs no CUDA device.
#include "core/tensor.hpp"
#include "core/wildimage_h3_reference.h"
#include "core/wildimage_h3_io.h"
#include <cstdio>
#include <fstream>

using Tensor = sd::Tensor<float>;
using wildimage_h3_reference::Settings;
using ReferenceCache = wildimage_h3_reference::Cache;

static void check(bool ok) {
    if (!ok) std::abort();
}

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    using namespace wildimage_conditioning;
    check(argc == 2);
    const auto root = fs::absolute(fs::u8path(argv[1]));
    check(fs::create_directory(root));
    Config cfg{root / "store", std::string(64, 'a'), 4u << 20};
    ReferenceCache memo(cfg);
    Settings p{16, 16, 0.5f, true, false, "CUDA0", "GPU"};
    Tensor image({128, 128, 1, 3, 1}), latent({8, 8, 1, 24, 1}), hit;
    for (int i = 0; i < latent.numel(); ++i) latent[i] = float(i - 750) / 127.f;
    SHA256 baseline;
    baseline.update(image.data(), image.numel() * sizeof(float));
    check(baseline.finish() == sha256(image.data(), image.numel() * sizeof(float)));
    check(!memo.load(image, p, hit) && memo.save(latent));
    check(memo.load(image, p, hit) && hit.shape() == latent.shape());
    check(!std::memcmp(hit.data(), latent.data(), latent.numel() * sizeof(float)));
    image[0] = 0.5f;
    check(!memo.load(image, p, hit));
    image[0] = 0.f;
    auto changed = p;
    changed.tile_h = 8;
    check(!memo.load(image, changed, hit));
    changed = p;
    changed.conv3d = true;
    check(!memo.load(image, changed, hit));
    auto alternate = cfg;
    alternate.name_space[0] = 'b';
    check(!ReferenceCache(alternate).load(image, p, hit));
    Tensor bad({8, 8, 1, 23, 1});
    check(!memo.save(bad));
    latent[1] = std::numeric_limits<float>::infinity();
    check(!memo.save(latent));
    latent[1] = 0.f;
    auto disabled = cfg;
    disabled.directory = root / "off";
    disabled.budget = 0;
    ReferenceCache off(disabled);
    check(!off.load(image, p, hit) && !off.save(latent) && !fs::exists(disabled.directory));

    Config small{root / "limited", cfg.name_space, 64000};
    Store store(small);
    const std::string key(64, 'f');
    Bytes prompt(62000, 0x96), copy;
    check(store.save(key, prompt));
    ReferenceCache limited(small);
    check(!limited.load(image, p, hit) && !limited.save(latent));
    check(store.load(key, copy) && copy == prompt);
#ifdef _WIN32
    // Editing text changes the main namespace only. Reuse requires
    // a valid conditioning cache, a valid visual key and identical pixels.
    const std::string prompt_key(64, 'c');
    check(!_wputenv_s(L"WILDIMAGE_CONDITION_CACHE_DIR", cfg.directory.c_str()));
    check(!_putenv_s("WILDIMAGE_CONDITION_CACHE_BYTES", "4194304"));
    check(!_putenv_s("WILDIMAGE_CONDITION_NAMESPACE", prompt_key.c_str()));
    check(!_putenv_s("WILDIMAGE_CONDITION_STILL_NAMESPACE", cfg.name_space.c_str()));
    check(ReferenceCache().load(image, p, hit));
    check(!_putenv_s("WILDIMAGE_CONDITION_STILL_NAMESPACE", "invalid"));
    check(!ReferenceCache().enabled());
    check(!_putenv_s("WILDIMAGE_CONDITION_STILL_NAMESPACE", ""));
    check(!ReferenceCache().load(image, p, hit));
    auto make_file = [&](const char* file, const char* bytes) {
        const auto path = root / file;
        std::ofstream(path, std::ios::binary) << bytes;
        auto view = MmapWrapper::create(path.u8string(), false);
        check(view != nullptr);
        return view;
    };
    auto a = make_file("alpha", "abcdefgh"), b = make_file("digit", "12345678");
    wildimage_h3_io::MappedCursor cursor;
    uint8_t pair[2];
    auto read = [&](const MmapWrapper& view, size_t offset, const char* expected) {
        check(cursor.read(view, offset, pair, 2) && !std::memcmp(pair, expected, 2));
    };
    read(*a, 1, "bc");
    read(*a, 3, "de");
    read(*b, 5, "67");
    check(!cursor.read(*b, 7, pair, 2));
    read(*b, 0, "12");
    read(*a, 2, "cd");
#endif
    std::puts("MiniMax reference cache and upload cursor passed");
}
