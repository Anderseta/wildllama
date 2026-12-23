#pragma once

#include "conditioning/wildimage_conditioning_cache.h"

namespace wildimage_h3_reference {
// H3 video's still VAE is deterministic. The caller adds visual noise
// *after* this operation and must do so again for every seed. Use only
// the existing conditioning namespace, quota and cleanup policy.
struct Settings {
    int tile_w, tile_h;
    float overlap;
    bool conv2d, conv3d;
    const char* backend;
    const char* device;
};

class Cache {
    wildimage_conditioning::Store store_;
    std::string key_;
    int64_t w_ = 0, h_ = 0;

    size_t bytes() const { return size_t(w_ * h_) * 24 * sizeof(float); }

    static wildimage_conditioning::Config environment() noexcept {
        // New hosts can bind just the visual input to the exact same model
        // fingerprints without the prompt. Older hosts remain prompt-specific.
        auto cfg = wildimage_conditioning::Config::environment();
        if (const char* stamp = std::getenv("WILDIMAGE_CONDITION_STILL_NAMESPACE")) {
            try {
                if (!cfg.enabled() || !wildimage_conditioning::valid_key(stamp)) return {};
                cfg.name_space = stamp;
            } catch (...) { return {}; }
        }
        return cfg;
    }

public:
    explicit Cache(wildimage_conditioning::Config config = environment())
        : store_(std::move(config)) {}

    bool enabled() const {
        const auto* opt = std::getenv("WILDIMAGE_H3_REFERENCE_CACHE");
        return (!opt || opt[0] != '0') && store_.config().enabled() && wildimage_conditioning::supported_host();
    }

    template<class Tensor>
    bool load(const Tensor& image, const Settings& settings, Tensor& latent) noexcept {
        using namespace wildimage_conditioning;
        key_.clear();
        try {
            if (!enabled() || image.empty() || !settings.backend || !settings.device) return false;
            const auto& dims = image.shape();
            if (!((dims.size() == 4 && dims[2] == 3 && dims[3] == 1) ||
                  (dims.size() == 5 && dims[2] == 1 && dims[3] == 3 && dims[4] == 1)) ||
                dims[0] < 16 || dims[1] < 16 || dims[0] > 4096 || dims[1] > 4096 ||
                dims[0] % 16 || dims[1] % 16 || image.numel() != dims[0] * dims[1] * 3) return false;
            w_ = dims[0] / 16;
            h_ = dims[1] / 16;
            if (bytes() > (2u << 20) || bytes() + envelope_bytes > store_.config().budget / 8) return false;

            wildimage_ram::OptionalWork optional;
            HashWriter writer;
            writer.text("h3-video-still-vae-f32-v1");
            writer.text(store_.config().name_space);
            writer.text(settings.backend);
            writer.text(settings.device);
            writer.u32(settings.conv2d);
            writer.u32(settings.conv3d);
            writer.u32(settings.tile_w);
            writer.u32(settings.tile_h);
            writer.bytes(&settings.overlap, sizeof(settings.overlap));
            writer.u32(uint32_t(w_));
            writer.u32(uint32_t(h_));
            for (const char* name : {"WILDIMAGE_H3_ENCODER_BORDER", "WILDIMAGE_H3_FRAME_GROUPS",
                                     "WILDIMAGE_H3_FRAME_FUSION", "WILDIMAGE_H3_FRAME_CONV",
                                     "WILDIMAGE_H3_STILL_CONV", "GGML_CUDA_DISABLE_FUSION"}) {
                const auto* value = std::getenv(name);
                writer.text(value ? value : "");
            }
            const auto digest = sha256(image.data(), size_t(image.numel()) * sizeof(float));
            writer.bytes(digest.data(), digest.size());
            key_ = writer.finish();
            Bytes data;
            if (!store_.load(key_, data, bytes())) return false;
            if (data.size() != bytes()) return false;
            Tensor candidate({w_, h_, 1, 24, 1});
            std::memcpy(candidate.data(), data.data(), bytes());
            for (float v : candidate.values()) if (!std::isfinite(v)) return false;
            latent = std::move(candidate);
            return true;
        } catch (...) {
            key_.clear();
            return false;
        }
    }

    template<class Tensor>
    bool save(const Tensor& latent) const noexcept {
        try {
            const auto& dims = latent.shape();
            if (key_.empty() || dims.size() != 5 || dims[0] != w_ || dims[1] != h_ ||
                dims[2] != 1 || dims[3] != 24 || dims[4] != 1 || latent.numel() != w_ * h_ * 24)
                return false;
            for (float v : latent.values()) if (!std::isfinite(v)) return false;
            wildimage_ram::OptionalWork optional;
            const auto* p = reinterpret_cast<const uint8_t*>(latent.data());
            // Never displace a more expensive prompt entry for a still.
            return store_.save(key_, wildimage_conditioning::Bytes(p, p + bytes()), false);
        } catch (...) { return false; }
    }
};
} // namespace wildimage_h3_reference
