// Standalone. Compile with the native source include and examples/common directories.
#include "resource_owners.hpp"
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <string>

static int releases;
extern "C" void sd_host_free(void* data) { std::free(data); }
extern "C" void free_sd_video_generation_result(sd_video_generation_result_t* clip) {
    ++releases;
    for (int i = 0; i < clip->frame_count; ++i) assert(!clip->frames[i].data);
    delete[] clip->frames;
    delete clip;
}
std::string merge_generation_info(const std::string& src, const std::string& op) { return src + op; }
std::string generation_info_with_relative_lora_paths(const std::string& text, const std::string&) { return text; }

int main() {
    SDImageVec a, b;
    char metadata[] = "video";
    auto* clip = new sd_video_generation_result_t{};
    clip->generation_info = metadata;
    clip->frame_count = 7200;
    clip->frames = new sd_image_t[clip->frame_count]{};
    a.adopt_video(clip);
    assert(releases == 1 && a.count() == 7200);
    assert(&a.generation_info(17) == &a.generation_info(7199));
    assert(a.generation_info(7200).empty());
    SDImageVec tmp(std::move(a));
    b = std::move(tmp);
    assert(b.generation_info(7199) == "video");
    assert(a.generation_info(0).empty() && tmp.generation_info(0).empty());
    b.push_back(sd_image_t{});
    assert(b.generation_info(7200).empty());
    b.append_generation_info(10, "edit");
    assert(b.generation_info(10) == "videoedit");
    assert(b.generation_info(9) == "video");
    assert(b.generation_info(7199) == "video");
    assert(b.generation_info(7200).empty());
    b.clear();
    assert(b.generation_info(10).empty());
}
