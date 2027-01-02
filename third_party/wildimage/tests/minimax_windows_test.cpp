// Standalone C++17 test with the patched WildImage src include directory.
// Link src/core/parallel.cpp. No CUDA kernels or model files are needed.
#define LOG_INFO(...) ((void)0)
#define LOG_ERROR(...) ((void)0)
#include "runtime/h3_windows.hpp"
#include <cassert>
#include <sstream>

using namespace wild_h3;
constexpr float visual_t = 0.999f;

static void check_window_prompts() {
    Plan plan;
    assert(plan.setup("72,39,22,0", 73));
    const std::string first = "light\nthrough trees";
    const std::string fields = first + '\0' + "wind" + '\0' + first;
    std::istringstream prompts(fields);
    assert(plan.read_window_prompts(prompts));
    assert(plan.story.size() == 2);
    assert(plan.story[0] == first);
    for (int i = 0; i < 3; ++i) {
        plan.index = i;
        assert(plan.chapter() == i % 2);
    }
    for (const auto& text : {first, first + '\0' + " " + '\0' + first, fields + '\0' + "extra"}) {
        Plan bad;
        assert(bad.setup("72,39,22,1", 73));
        std::istringstream invalid(text);
        assert(!bad.read_window_prompts(invalid));
    }
    Plan many;
    assert(many.setup("7200,39,22,1", 7213));
    assert(many.windows.size() == 423);
    std::stringstream all;
    for (int i = 0; i < 423; ++i) {
        if (i) all << '\0';
        all << i;
    }
    assert(many.read_window_prompts(all));
    for (int i = 0; i < 423; ++i) {
        many.index = i;
        assert(many.story[many.chapter()] == std::to_string(i));
    }
}

static Tensor timeline(const Plan& p) {
    const int n = 4 * p.full_t;
    return Tensor({2,2,p.full_t,24+(64*p.full_a+n-1)/n,1});
}

// At the first Euler evaluation of a continuation window, even sigma=1
// must expose the finished tail. Exercise both 22 and 39 frames of overlap
// on the user's 20 second timeline, including every video plane.
static void check_motion_history(float video_shift, float audio_shift, bool three = false) {
    Plan p;
    const int count = three ? 3 : 4;
    assert(three ? p.setup("408,158,22,1",413) : p.setup("480,141,22,1",481));
    assert(int(p.windows.size()) == count);
    assert(p.windows[1].left == 7 && p.windows[2].left == 12);
    assert(p.windows[1].audio_left == (three ? 36 : 37) && p.windows[2].audio_left == 65);
    if (!three) assert(p.windows[3].left == 7 && p.windows[3].audio_left == 36);
    const float ratio = audio_shift / video_shift;
    // Distinguish both stereo channels, all latent planes, time and window.
    auto packed = [](int w, int c, int t) {
        return (c % 2 ? -1.f : 1.f) * (w+1 + c/64.f + (t%61)/4096.f);
    };
    const Layout layout(p, 4);
    Tensor noise = timeline(p);
    std::fill_n(noise.data(), noise.numel(), -1.f);
    int calls = 0;
    auto model = [&](const Tensor& in, float sigma, int step) {
        struct Result { Tensor pred; };
        const int w = p.index;
        const auto& span = p.windows[w];
        assert(p.video_prefix() == span.left);
        assert(p.audio_prefix() == span.audio_left);
        if (step == 1) {
            ++calls;
            assert(sigma == 1.f);
            for (int c = 0; c < 24; ++c) {
                const auto* plane = in.data() + layout.part*c;
                for (int i = 0; i < span.left*4; ++i)
                    assert(std::abs(plane[i] - (visual_t*w - (1.f-visual_t))) < 1e-6f);
                assert(plane[span.left*4] == -1.f);
            }
        }
        // Undo the sampler carrier exactly as the graph does. At every
        // step the overlap must be clean, even at the first model call.
        const float base = sigma / (video_shift + sigma*(1.f-video_shift));
        const float sigma_a = audio_shift * base / (1.f + (audio_shift-1.f)*base);
        for (int c=0; c<64; ++c) {
            const auto* plane = in.data() + 24*layout.part + c*p.local_a;
            for (int i=0; i<span.audio_left; ++i)
                assert(std::abs(plane[i]*sigma_a/sigma - packed(w-1,c,span.a+i)*ratio) < 1e-5f);
            if (step == 1) assert(plane[span.audio_left] == -1.f);
        }
        if (w) {
            // Preserve the original visual conditioning schedule.
            const float amount = std::min(sigma, 1.f-visual_t);
            const float expected = (1.f-amount)*w - amount;
            for (int c=0; c<24; ++c)
                for (int i=0; i<span.left*4; ++i)
                    assert(std::abs(in.data()[layout.part*c+i] - expected) < 1e-5f);
        }
        Tensor out(in.shape());
        std::fill_n(out.data(), out.numel(), float(w+1));
        for (int c=0; c<64; ++c)
            for (int i=0; i<p.local_a; ++i)
                out.data()[24*layout.part+c*p.local_a+i] = packed(w,c,span.a+i);
        return Result{std::move(out)};
    };
    const auto result = sample(p, model, noise, {1.f, 0.5f, 0.f}, p.full_a, visual_t, ratio);
    assert(calls == count && !result.empty());
    calls = 0;
    auto slow = sample(p, model, noise, {1.f, 0.7f, 0.0004f, 0.f}, p.full_a, visual_t, ratio);
    assert(calls == count && !slow.empty());
    for (int w=0; w<count; ++w) {
        layout.ranges(p.windows[w], [&](int64_t to, int64_t, int n, int common, int64_t axis) {
            for (int64_t i=common*axis; i<n*axis; ++i) {
                const int64_t a = to+i-24*layout.whole;
                const float expected = a < 0 ? float(w+1) : packed(w, int(a/p.full_a), int(a%p.full_a));
                assert(result.data()[to+i] == expected);
            }
        });
    }
}

static void check_packed_noise() {
    Plan p;
    assert(p.setup("480,141,22,1",481));
    Tensor init = timeline(p), noise = timeline(p);
    for (int i=0; i<init.numel(); ++i) {
        init.data()[i] = float(i % 89 - 51) / 79.f;
        noise.data()[i] = float(i % 53 - 31) / 47.f;
    }
    const auto count = 24*4*p.full_t;
    for (float sigma : {1.f, 0.91f, 0.5f, 0.01f}) {
        for (float scale : {1.f, 4.f, 1.47f}) {
            auto ref = init;
            for (auto i=count; i<init.numel(); ++i) ref.data()[i] *= scale;
            auto expected = ref*(1.f-sigma) + noise*sigma;
            auto copy = noise;
            auto* data = copy.data();
            auto actual = initialize(init, std::move(copy), sigma, scale);
            assert(actual.data()==data && !std::memcmp(data,expected.data(),actual.numel()*sizeof(float)));
            finish_audio(actual, 1.f/scale);
            for (auto i=count; i<init.numel(); ++i) expected.data()[i] *= 1.f/scale;
            assert(actual.data()==data && !std::memcmp(data,expected.data(),actual.numel()*sizeof(float)));
        }
    }
}

static void check_prompt_selection() {
    Plan p;
    assert(p.setup("480,141,22,1",481));
    p.story = {"open", "walk", "return"};
    p.prompt_by_window = {0, 1, 2, 1};
    p.select_remaining(2);
    assert(p.story.size()==2 && p.story[0]=="return" && p.story[1]=="walk");
    p.index = 3;
    assert(p.chapter()==1);
    assert(p.setup("480,141,22,1",481) && p.prepared_from==0 && p.prompt_by_window.empty());
    p.story = {"first", "second"};
    p.select_remaining(2);
    assert(p.story.size()==1 && p.story[0]=="second");
    assert(p.setup("480,141,22,0",481));
    p.story = {"first", "second"};
    p.select_remaining(2);
    assert(p.story.size()==2 && p.prompt_by_window.empty());
}

static void check_fades(const char* spec, int aligned) {
    Plan p;
    assert(p.setup(spec, aligned));
    Layout layout(p, 4);
    Tensor result = timeline(p);
    const auto c = 24 + (64*p.local_a+layout.part-1)/layout.part;
    Tensor local({2,2,p.local_t,c,1});
    std::vector<double> weights(result.numel()), sum(result.numel());
    for (size_t w = 0; w < p.windows.size(); ++w) {
        const Span& span = p.windows[w];
        std::fill(local.data(), local.data()+local.numel(), float(w+1));
        layout.scatter(span, local, result, false);
        layout.ranges(span, [&](int64_t to, int64_t from, int n, int left, int64_t axis) {
            assert(left >= 0 && left < n);
            assert(to >= 0 && to+n*axis <= result.numel());
            assert(from >= 0 && from+n*axis <= local.numel());
            const int right = w+1 == p.windows.size() ? 0 :
                (axis==1 ? p.windows[w+1].audio_left : p.windows[w+1].left);
            for (int i=0; i<n; ++i) {
                const double f = std::min({1., double(i+1)/(left+1), double(n-i)/(right+1)});
                for (int k=0; k<axis; ++k) {
                    weights[to+i*axis+k] += f;
                    sum[to+i*axis+k] += f*(w+1);
                }
            }
        });
    }
    for (int i=0; i<24*layout.whole+64*p.full_a; ++i) {
        assert(weights[i]>0);
        assert(std::abs(result.data()[i]-sum[i]/weights[i])<0.0002);
    }
}

#ifdef _WIN32
static void check_restore(int motion) {
    Plan p;
    assert(p.setup(motion ? "144,56,39,1" : "144,56,39,0",158));
    const int count = int(p.windows.size());
    assert(count == 7);
    Tensor x = timeline(p);
    for (int i=0; i<x.numel(); ++i) x.data()[i] = float(i%71)/71;
    const std::vector<float> sigmas{1.f,0.75f,0.5f,0.25f,0.f};
    int calls=0, stop=-1;
    auto model = [&](const Tensor& in, float, int step) {
        struct Result { Tensor pred; };
        if (!motion) assert(p.video_prefix() == 0 && p.audio_prefix() == 0);
        if (++calls == stop) return Result{};
        Tensor y(in);
        for (int i=0; i<y.numel(); ++i)
            y.data()[i] = 0.3f*in.data()[i] + float(p.index*4+step) + in.data()[0] + in.data()[24*4*p.local_t];
        return Result{std::move(y)};
    };
    _putenv_s("WILDLLAMA_H3_STEP","");
    const Tensor expected = sample(p, model, x, sigmas, p.full_a, visual_t, 0.25f);
    assert(!expected.empty());
    const size_t bytes = expected.numel()*sizeof(float);
    const auto name = std::string("Local\\wildllama-wan-") + std::to_string(GetCurrentProcessId());
    HANDLE mapping = CreateFileMappingA(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,DWORD(16+2*bytes),name.c_str());
    assert(mapping && GetLastError()!=ERROR_ALREADY_EXISTS);
    auto* view = static_cast<unsigned char*>(MapViewOfFile(mapping,FILE_MAP_ALL_ACCESS,0,0,0));
    assert(view);
    _putenv_s("WILDLLAMA_H3_STEP",name.c_str());
    const int units = motion ? count : 4;
    const int per = motion ? 4 : count;
    // Recreate a disk reload by poisoning the inactive slot, then advance
    // three units before cancelling again to exercise both slot parities.
    for (int saved = 1; saved <= units; ++saved) {
        std::memset(view,0,16+2*bytes);
        calls=0;
        stop=saved*per+1;
        auto first=sample(p,model,x,sigmas,p.full_a,visual_t,0.25f);
        assert(first.empty()==(saved<units));
        assert(*reinterpret_cast<uint32_t*>(view)==uint32_t(saved));
        std::memset(view+16+bytes*((saved+1)%2),0xff,bytes);
        if (saved+3 < units) {
            calls=0; stop=3*per+1;
            assert(sample(p,model,x,sigmas,p.full_a,visual_t,0.25f).empty());
            assert(*reinterpret_cast<uint32_t*>(view)==uint32_t(saved+3));
        }
        calls=0; stop=-1;
        const int committed = int(*reinterpret_cast<uint32_t*>(view));
        p.prepared_from = committed;
        calls = 0;
        // The video pipeline skips noise allocation when only decoding
        // remains and donates the original latent to the sampler.
        const bool complete = committed == units;
        Tensor input = complete ? Tensor(x.shape()) : Tensor(x);
        float* original = input.data();
        auto actual = sample(p, model, std::move(input), sigmas, p.full_a, visual_t, 0.25f,
                             complete ? Tensor{} : Tensor(x.shape()));
        if (complete) assert(actual.data() == original);
        assert(calls == (units-committed)*per);
        p.prepared_from = committed + 1;
        assert(sample(p,model,x,sigmas,p.full_a,visual_t,0.25f).empty() == (committed+1 != units));
        p.prepared_from = 0;
        assert(actual.numel()==expected.numel());
        assert(!std::memcmp(actual.data(),expected.data(),bytes));
    }
    _putenv_s("WILDLLAMA_H3_STEP","");
    UnmapViewOfFile(view);
    CloseHandle(mapping);
}
#endif

static void check_motion_references() {
    enum class Kind { IMAGE, AUDIO, VIDEO_AUDIO };
    struct Ref { Kind kind; int video_index, audio_index; };
    const std::vector<Ref> still{{Kind::IMAGE, 0, -1}}, voice{{Kind::AUDIO, -1, 1}};
    const std::vector<Ref> both{still[0], voice[0]};
    std::vector<Ref> keep;
    Plan plan;
    for (int motion : {0, 1}) {
        assert(plan.setup(motion ? "408,158,22,1" : "408,158,22,0", 413));
        for (int w=0; w<3; ++w) {
            plan.index = w;
            const bool continuation = motion && w;
            assert(plan.use_motion_history(still, keep) == continuation);
            if (continuation) assert(keep.empty());
            assert(plan.use_motion_history(both, keep) == continuation);
            if (continuation) assert(keep.size() == 1 && keep[0].audio_index == 1);
            assert(!plan.use_motion_history(voice, keep));
            assert(!plan.use_motion_history(std::vector<Ref>{{Kind::VIDEO_AUDIO,0,0}}, keep));
        }
    }
}

int main() {
    check_motion_references();
    check_motion_history(12.f, 3.f, true);
    check_packed_noise();
    check_prompt_selection();
    check_motion_history(12.f, 3.f);
    check_motion_history(7.f, 3.f);
    check_window_prompts();
    check_fades("72,39,22,0",73);
    check_fades("144,56,39,0",158);
    check_fades("1440,141,22,0",1450);
    check_fades("7200,362,345,0",7213);
#ifdef _WIN32
    check_restore(0);
    check_restore(1);
#endif
    std::puts("H3 temporal windows PASS");
}
