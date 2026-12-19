// Standalone producer test with the patched WildImage src include directory.
#include "core/wildimage_h3_preview.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main() {
#if defined(_WIN32)
    const auto name = std::string("Local\\wildllama-wan-tap-") + std::to_string(GetCurrentProcessId());
    HANDLE mapping = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, 2u<<20, name.c_str());
    assert(mapping && GetLastError() != ERROR_ALREADY_EXISTS);
    auto* view = static_cast<unsigned char*>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0));
    assert(view);
    auto* words = reinterpret_cast<int32_t*>(view);
    WildH3Preview tap(name.c_str());
    assert(!tap.requested());
    const float weights[24][3] = {{1.f, 2.f, 3.f}};
    const float bias[3] = {.25f,.5f,.75f};
    constexpr int w=64,h=48,t=42;
    std::vector<float> latent(w*h*t*25);
    for (int i=0;i<int(latent.size());++i) latent[i]=float(i);
    const auto original=latent;
    auto send=[&](int skip) {
        InterlockedExchange(reinterpret_cast<volatile LONG*>(view),1);
        assert(tap.requested());
        tap.publish(latent.data(),w,h,t,skip,3,5,8,240,360,weights,bias);
        assert(words[0]==2 && !tap.requested());
    };
    send(12);
    assert(words[1]==32 && words[2]==24 && words[3]==15 && words[4]==3);
    assert(words[5]==5 && words[6]==8 && words[7]==240 && words[8]==360);
    assert(std::memcmp(view+64,weights,sizeof(weights))==0);
    assert(std::memcmp(view+352,bias,sizeof(bias))==0);
    auto* pixels=reinterpret_cast<const float*>(view+384);
    // Only the 24 video planes, every second pixel and no locked history.
    for(int c=0;c<24;++c) for(int f=0;f<15;++f) for(int y=0;y<24;++y) for(int x=0;x<32;++x)
        assert(*pixels++ == latent[((c*t+13+2*f)*h+2*y)*w+2*x]);
    // Normal I2V and T2V use all 42 time slices for a 141-frame clip.
    InterlockedExchange(reinterpret_cast<volatile LONG*>(view),1);
    tap.publish(latent.data(),w,h,t,0,1,3,8,0,141,weights,bias);
    assert(words[0]==2 && words[3]==21 && words[4]==1 && words[5]==3);
    assert(words[6]==8 && words[7]==0 && words[8]==141);
    pixels=reinterpret_cast<const float*>(view+384);
    for(int c=0;c<24;++c) for(int f=0;f<21;++f) for(int y=0;y<24;++y) for(int x=0;x<32;++x)
        assert(*pixels++ == latent[((c*t+1+2*f)*h+2*y)*w+2*x]);
    constexpr int trials=300;
    const auto start=std::chrono::steady_clock::now();
    for (int i=0;i<trials;++i) send(0);
    const auto elapsed=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start);
    assert(latent==original);
    std::printf("H3 preview 1024x768 / 141 frames: %.1f us per capture (%d trials)\n",elapsed.count()/trials,trials);
    UnmapViewOfFile(view);
    CloseHandle(mapping);
#endif
}
