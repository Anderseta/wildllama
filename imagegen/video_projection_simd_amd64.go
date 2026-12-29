//go:build cgo && !purego

package imagegen

/*
#include <emmintrin.h>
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

static void h3_preview(unsigned char *dst, const unsigned char *coefficients,
                       const unsigned char *planes, int stride, int count) {
    float weights[24][3], bias[3];
    memcpy(weights, coefficients, sizeof weights);
    memcpy(bias, coefficients + sizeof weights, sizeof bias);
    for (int i = 0; i < count; i += 4) {
        __m128 r = _mm_setzero_ps(), g = r, b = r;
        for (int c = 0; c < 24; ++c) {
            __m128 x;
            memcpy(&x, planes + 4 * (c * stride + i), sizeof x);
            r = _mm_add_ps(r, _mm_mul_ps(x, _mm_set1_ps(weights[c][0])));
            g = _mm_add_ps(g, _mm_mul_ps(x, _mm_set1_ps(weights[c][1])));
            b = _mm_add_ps(b, _mm_mul_ps(x, _mm_set1_ps(weights[c][2])));
        }
        // Repack four RGB triples into exactly 12 bytes, including the tail.
        __m128i red = h3_bytes(r, bias[0]);
        __m128i green = h3_bytes(g, bias[1]);
        __m128i blue = h3_bytes(b, bias[2]);
        __m128i rgb = _mm_or_si128(red, _mm_or_si128(_mm_slli_epi32(green,8), _mm_slli_epi32(blue,16)));
        unsigned char pixels[16];
        memcpy(pixels, &rgb, sizeof pixels);
        for (int k = 0; k < 4; ++k)
            memcpy(dst + 3*(i+k), pixels + 4*k, 3);
    }
}
*/
import "C"

// data uses the original per-plane stride even for a trimmed last window.
func projectVideoBlocks(dst, data []byte, stride int) int {
	n := len(dst) / 3 &^ 3
	if n < 64 || stride < n || stride > 48*48*24 || len(data) < projectionHeader+stride*24*4 {
		return 0
	}
	C.h3_preview((*C.uchar)(&dst[0]), (*C.uchar)(&data[64]), (*C.uchar)(&data[projectionHeader]), C.int(stride), C.int(n))
	return n
}
