//go:build cgo && !purego

package imagegen

/*
#include <immintrin.h>
#include <string.h>

// SSE2 is part of the amd64 baseline. Round the sums in channel order,
// with separate multiplies/adds. MAXPS selects its second input for NaN,
// matching projectionByte's zero for unordered inputs.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
static inline __m128i h3_bytes(__m128 x, float bias) {
    x = _mm_add_ps(x, _mm_set1_ps(bias));
    x = _mm_max_ps(x, _mm_set1_ps(-1.f));
    x = _mm_min_ps(x, _mm_set1_ps(1.f));
    x = _mm_add_ps(_mm_mul_ps(x, _mm_set1_ps(.5f)), _mm_set1_ps(.5f));
    return _mm_cvttps_epi32(_mm_mul_ps(x, _mm_set1_ps(255.f)));
}

static inline void h3_store_rgb(unsigned char *dst, __m128 r, __m128 g, __m128 b, const float *bias) {
    // Repack four RGB triples into exactly 12 bytes, including the tail.
    __m128i red = h3_bytes(r, bias[0]);
    __m128i green = h3_bytes(g, bias[1]);
    __m128i blue = h3_bytes(b, bias[2]);
    __m128i rgb = _mm_or_si128(red, _mm_or_si128(_mm_slli_epi32(green,8), _mm_slli_epi32(blue,16)));
    unsigned char pixels[16];
    memcpy(pixels, &rgb, sizeof pixels);
    for (int k = 0; k < 4; ++k)
        memcpy(dst + 3*k, pixels + 4*k, 3);
}

// Only the dispatched functions may require AVX2. Keep the same ordered
// FP32 arithmetic as SSE2. In particular, don't contract multiply and add.
#define H3_AVX2 __attribute__((target("avx2")))
static inline H3_AVX2 __m256i h3_bytes8(__m256 x, float bias) {
    x = _mm256_add_ps(x, _mm256_set1_ps(bias));
    x = _mm256_max_ps(x, _mm256_set1_ps(-1.f));
    x = _mm256_min_ps(x, _mm256_set1_ps(1.f));
    x = _mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(.5f)), _mm256_set1_ps(.5f));
    return _mm256_cvttps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(255.f)));
}

static inline H3_AVX2 void h3_store_rgb8(unsigned char *dst, __m256 r, __m256 g, __m256 b, const float *bias) {
    const __m256i rgb = _mm256_or_si256(h3_bytes8(r, bias[0]), _mm256_or_si256(
        _mm256_slli_epi32(h3_bytes8(g, bias[1]), 8), _mm256_slli_epi32(h3_bytes8(b, bias[2]), 16)));
    // Drop each fourth byte, then join the two 12-byte groups. Never
    // overwrite the next pixel, including on a trimmed final frame.
    const __m128i pick = _mm_setr_epi8(0,1,2,4,5,6,8,9,10,12,13,14,-1,-1,-1,-1);
    const __m256i halves = _mm256_shuffle_epi8(rgb, _mm256_broadcastsi128_si256(pick));
    const __m256i packed = _mm256_permutevar8x32_epi32(halves, _mm256_setr_epi32(0,1,2,4,5,6,3,7));
    memcpy(dst, &packed, 24);
}

static H3_AVX2 void h3_preview16(unsigned char *dst, const float weights[24][3], const float *bias,
                                const unsigned char *planes, int stride, int count) {
    for (int i = 0; i < count; i += 16) {
        __m256 r0 = _mm256_setzero_ps(), g0 = r0, b0 = r0, r1 = r0, g1 = r0, b1 = r0;
        for (int c = 0; c < 24; ++c) {
            const unsigned char *src = planes + 4 * (c * stride + i);
            __m256 x, y;
            memcpy(&x, src, sizeof x);
            memcpy(&y, src + sizeof x, sizeof y);
            const __m256 wr = _mm256_set1_ps(weights[c][0]);
            const __m256 wg = _mm256_set1_ps(weights[c][1]);
            const __m256 wb = _mm256_set1_ps(weights[c][2]);
            r0 = _mm256_add_ps(r0, _mm256_mul_ps(x, wr));
            g0 = _mm256_add_ps(g0, _mm256_mul_ps(x, wg));
            b0 = _mm256_add_ps(b0, _mm256_mul_ps(x, wb));
            r1 = _mm256_add_ps(r1, _mm256_mul_ps(y, wr));
            g1 = _mm256_add_ps(g1, _mm256_mul_ps(y, wg));
            b1 = _mm256_add_ps(b1, _mm256_mul_ps(y, wb));
        }
        h3_store_rgb8(dst + 3*i, r0, g0, b0, bias);
        h3_store_rgb8(dst + 3*(i+8), r1, g1, b1, bias);
    }
}

static void h3_preview(unsigned char *dst, const unsigned char *coefficients,
                       const unsigned char *planes, int stride, int count, int wide) {
    float weights[24][3], bias[3];
    memcpy(weights, coefficients, sizeof weights);
    memcpy(bias, coefficients + sizeof weights, sizeof bias);
    // Share each coefficient broadcast between adjacent vectors. For a
    // final group of four, keep both loads inside the original plane.
    const int first = wide ? count & ~15 : 0;
    if (first) h3_preview16(dst, weights, bias, planes, stride, first);
    for (int i = first; i < count; i += 8) {
        const int next = i + 4 < count ? 4 : 0;
        __m128 r0 = _mm_setzero_ps(), g0 = r0, b0 = r0, r1 = r0, g1 = r0, b1 = r0;
        for (int c = 0; c < 24; ++c) {
            const unsigned char *src = planes + 4 * (c * stride + i);
            __m128 x, y;
            memcpy(&x, src, sizeof x);
            memcpy(&y, src + 4 * next, sizeof y);
            const __m128 wr = _mm_set1_ps(weights[c][0]);
            const __m128 wg = _mm_set1_ps(weights[c][1]);
            const __m128 wb = _mm_set1_ps(weights[c][2]);
            r0 = _mm_add_ps(r0, _mm_mul_ps(x, wr));
            g0 = _mm_add_ps(g0, _mm_mul_ps(x, wg));
            b0 = _mm_add_ps(b0, _mm_mul_ps(x, wb));
            r1 = _mm_add_ps(r1, _mm_mul_ps(y, wr));
            g1 = _mm_add_ps(g1, _mm_mul_ps(y, wg));
            b1 = _mm_add_ps(b1, _mm_mul_ps(y, wb));
        }
        h3_store_rgb(dst + 3*i, r0, g0, b0, bias);
        if (next) h3_store_rgb(dst + 3*(i+4), r1, g1, b1, bias);
    }
}
*/
import "C"
import "golang.org/x/sys/cpu"

// data uses the original per-plane stride even for a trimmed last window.
func projectVideoBlocks(dst, data []byte, stride int) int {
	return projectVideoBlocksCPU(dst, data, stride, cpu.X86.HasAVX2)
}

func projectVideoBlocksCPU(dst, data []byte, stride int, wide bool) int {
	n := len(dst) / 3 &^ 3
	if n < 64 || stride < n || stride > 48*48*24 || len(data) < projectionHeader+stride*24*4 {
		return 0
	}
	var useWide C.int
	if wide && cpu.X86.HasAVX2 {
		useWide = 1
	}
	C.h3_preview((*C.uchar)(&dst[0]), (*C.uchar)(&data[64]), (*C.uchar)(&data[projectionHeader]), C.int(stride), C.int(n), useWide)
	return n
}
