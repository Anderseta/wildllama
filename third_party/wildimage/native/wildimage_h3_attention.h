#pragma once

// Optional dense MiniMax video attention. Only the existing SM120 fused
// projection path invokes this, after RoPE and Q scaling, before ConvRot.
#include <memory>

struct CUstream_st;

namespace wildimage_h3_attention {
enum class Backend { classic, fa4, cudnn };
enum class Result { complete, unavailable, failed };
struct Session;
using Cache = std::shared_ptr<Session>;

Backend requested();
Result launch(Cache& cache, Backend backend, CUstream_st* stream, const void* q, const void* k,
              const void* v, void* out, int rows, int keys);
} // namespace wildimage_h3_attention
