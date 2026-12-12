#include "cpu_iq2_prepack.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include <immintrin.h>
#include <cstring>

namespace strata::poly {
template<class Block>
void prepack(const uint8_t* native, Block* packed, size_t blocks) {
    for (size_t i = 0; i < blocks; ++i) {
        const uint8_t* b = native + i * 66;
        Block& out = packed[i];
        std::memcpy(&out.d, b, 2);
        for (int h = 0; h < 8; ++h) {
            const uint8_t* q = b + 2 + h * 8;
            uint32_t signs;
            std::memcpy(&signs, q + 4, 4);
            out.scales[h] = uint8_t(2 * (signs >> 28) + 1);
            uint8_t codes[32];
            for (int group = 0; group < 4; ++group) {
                const uint64_t grid = iq2xxs_grid[q[group]];
                const uint8_t mask = ksigns_iq2xs[(signs >> (7 * group)) & 127];
                for (int lane = 0; lane < 8; ++lane) {
                    const int mag = (grid >> (8 * lane)) & 255;
                    codes[group * 8 + lane] = uint8_t((mag == 8 ? 0 : mag == 25 ? 1 : 2) |
                                                                    (((mask >> lane) & 1) << 3));
                }
            }
            if constexpr (sizeof(Block) == 138) {
                for (int k = 0; k < 16; ++k) out.codes[h * 16 + k] = codes[k] | (codes[k + 16] << 4);
            } else {
                uint8_t* dst = out.codes + h * 12;
                for (int k = 0; k < 8; ++k)
                    dst[k] = (codes[k] & 3) | ((codes[k + 8] & 3) << 2) |
                             ((codes[k + 16] & 3) << 4) | ((codes[k + 24] & 3) << 6);
                for (int group = 0; group < 4; ++group) {
                    uint8_t sign = 0;
                    for (int k = 0; k < 8; ++k) sign |= ((codes[group * 8 + k] >> 3) & 1) << k;
                    dst[8 + group] = sign;
                }
            }
        }
    }
}
void iq2_prepack(const uint8_t* native, Iq2PrepackBlock* packed, size_t blocks) { prepack(native, packed, blocks); }
void iq2_prepack3(const uint8_t* native, Iq2CompactBlock* packed, size_t blocks) { prepack(native, packed, blocks); }
namespace {
inline float reduce(__m256 v, bool ggml_order) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    if (ggml_order) {
        // ggml's hsum_float_8: (lane0+lane2)+(lane1+lane3), after halves are added.
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
    }
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(_mm_hadd_ps(s, s));
}
inline __m256i coefficients(const Iq2PrepackBlock& b, int h) {
    const __m128i table = _mm_setr_epi8(8,25,43,0,0,0,0,0,-8,-25,-43,0,0,0,0,0);
    const __m128i p = _mm_loadu_si128((const __m128i*)(b.codes + h * 16));
    const __m128i m = _mm_set1_epi8(15);
    const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(p, m));
    const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(p, 4), m));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
inline void coefficients(const Iq2PrepackBlock& b, int h, __m256i& mag, __m256i& sign) {
    sign = coefficients(b, h);
    mag = _mm256_abs_epi8(sign);
}
inline void coefficients(const Iq2CompactBlock& b, int h, __m256i& mag, __m256i& sign) {
    const uint8_t* p = b.codes + 12 * h;
    // Byte k holds magnitude codes k,k+8,k+16,k+24, in successive two-bit fields.
    const __m256i codes = _mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*)p));
    const __m256i unpacked = _mm256_and_si256(_mm256_srlv_epi32(codes,
                                    _mm256_setr_epi32(0,0,2,2,4,4,6,6)), _mm256_set1_epi8(3));
    const __m256i table = _mm256_setr_epi8(8,25,43,0,0,0,0,0,0,0,0,0,0,0,0,0,
                                         8,25,43,0,0,0,0,0,0,0,0,0,0,0,0,0);
    mag = _mm256_shuffle_epi8(table, unpacked);
    uint32_t bits;
    std::memcpy(&bits, p + 8, 4);
    const __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(int(bits)),
        _mm256_setr_epi8(0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3));
    const __m256i select = _mm256_setr_epi8(1,2,4,8,16,32,64,char(128),1,2,4,8,16,32,64,char(128),
                                          1,2,4,8,16,32,64,char(128),1,2,4,8,16,32,64,char(128));
    sign = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bytes, select), select), _mm256_set1_epi8(1));
}
template<int NT, bool GGML, class Block>
void rows(const Block* weights, int nb, const void* const* acts,
          float* const* output, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*)acts[t];
    for (int r = r0; r < r1; ++r) {
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const auto& b = weights[size_t(r) * nb + i];
            // Keep pointer arithmetic within the actual matrix, including short parity fixtures.
            if (r + 2 < r1) _mm_prefetch((const char*)(weights + size_t(r + 2) * nb + i), _MM_HINT_T0);
            __m256i acci[NT];
            for (int t = 0; t < NT; ++t) acci[t] = _mm256_setzero_si256();
            for (int h = 0; h < 8; ++h) {
                __m256i mag, w;
                coefficients(b, h, mag, w);
                const __m256i sc = _mm256_set1_epi16(b.scales[h]);
                for (int t = 0; t < NT; ++t) {
                    const __m256i a = _mm256_loadu_si256((const __m256i*)(y[t][i].qs + 32 * h));
                    // Preserve native vpsignb's -128 behavior, not a mathematical signed dot.
                    const __m256i signed_a = _mm256_sign_epi8(a, w);
                    acci[t] = _mm256_add_epi32(acci[t], _mm256_madd_epi16(_mm256_maddubs_epi16(mag, signed_a), sc));
                }
            }
            float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b.d)));
            if constexpr (!GGML) d *= 0.125f;
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y[t][i].d), _mm256_cvtepi32_ps(acci[t]), accf[t]);
        }
        for (int t = 0; t < NT; ++t) output[t][r] = reduce(accf[t], GGML) * (GGML ? 0.125f : 1.f);
    }
}
template<bool GGML, class Block>
void dispatch(const Block* w, int cols, const void* const* a, int nt, float* const* o, int r0, int r1) {
    switch (nt) {
        case 1: rows<1, GGML>(w, cols / 256, a, o, r0, r1); break;
        case 2: rows<2, GGML>(w, cols / 256, a, o, r0, r1); break;
        case 3: rows<3, GGML>(w, cols / 256, a, o, r0, r1); break;
        case 4: rows<4, GGML>(w, cols / 256, a, o, r0, r1); break;
    }
}
}
void iq2_prepack_rows(const Iq2PrepackBlock* w, int cols, const void* const* a, int nt,
                     float* const* o, int r0, int r1, bool ggml_order) {
    if (ggml_order) dispatch<true>(w, cols, a, nt, o, r0, r1);
    else dispatch<false>(w, cols, a, nt, o, r0, r1);
}
void iq2_prepack3_rows(const Iq2CompactBlock* w, int cols, const void* const* a, int nt,
                      float* const* o, int r0, int r1, bool ggml_order) {
    if (ggml_order) dispatch<true>(w, cols, a, nt, o, r0, r1);
    else dispatch<false>(w, cols, a, nt, o, r0, r1);
}
}
