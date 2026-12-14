// src/kernels/cpu/kq_avx2.cpp - Unsloth UD-Q4_K_XL's expert rows (Q4_K gate/up, Q5_1 and Q8_0 down) for several
// tokens at once, BIT-EXACT against ggml-cpu's own dot products.
//
// ggml-cpu is built for AVX2 here (STRATA_PORTABLE: GGML_AVX2=ON, GGML_AVX512=OFF), so its vec_dot for these formats
// is the __AVX2__ branch of ggml-cpu/arch/x86/quants.c: ggml_vec_dot_q4_K_q8_K, ggml_vec_dot_q5_1_q8_1,
// ggml_vec_dot_q8_0_q8_0.  The functions below are those branches with the loop over tokens moved inside the loop
// over blocks: everything that depends only on the weights (the 4-bit unpacking, the 6-bit scales and mins, the
// fifth bits, the absolute values of the Q8_0 weights, the fp16 scales) is done once per block, and every token then
// runs exactly ggml's integer chain and ggml's float operations in ggml's order - so each token's result is ggml's
// to the bit (native_expert_parity checks it), whatever the number of tokens.  Unlike the i-quant kernels (#152)
// the group size therefore never changes an answer.
//
// The gain is the weight-side work and the weight bytes, read once per verify window instead of once per token.
#include "strata/kernels/cpu/kq_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr int MAXT = 8;   // the verify window's tokens per group (kVerifyMaxT)

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
// the fp16 pair {d, dmin} / {d, m} / {d, s} a block starts with (a union in ggml-common.h's C++ declarations)
inline float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}

// ---- ggml's helpers (ggml-cpu/arch/x86/quants.c, the AVX2 / non-VNNI forms), verbatim
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
inline __m256i bytes_from_bits_32(const uint8_t* x) {
    uint32_t x32;
    std::memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101,
                                                0x0000000000000000);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}
inline __m256i bytes_from_nibbles_32(const uint8_t* rsi) {
    const __m128i tmp = _mm_loadu_si128((const __m128i*) rsi);
    const __m256i bytes = _mm256_insertf128_si256(_mm256_castsi128_si256(tmp), _mm_srli_epi16(tmp, 4), 1);
    const __m256i lowMask = _mm256_set1_epi8(0xF);
    return _mm256_and_si256(lowMask, bytes);
}
inline __m256 sum_i16_pairs_float(const __m256i x) {
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, x));
}
inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    return sum_i16_pairs_float(_mm256_maddubs_epi16(ax, sy));
}
alignas(32) const uint8_t k_shuffle[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};
inline __m256i get_scale_shuffle_k4(int i) { return _mm256_loadu_si256((const __m256i*) k_shuffle + i); }

// ---- Q4_K x Q8_K (ggml_vec_dot_q4_K_q8_K, __AVX2__)
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[MAXT];
    __m128 acc_m[MAXT];
    for (int t = 0; t < nt; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        const float xd = half_at(&x[i], 0), xdmin = half_at(&x[i], 1);
        uint32_t utmp[4];
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                           (int) utmp[1], (int) utmp[0]));
        const __m128i mins = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
        __m256i scale_l[4], scale_h[4], q4l[4], q4h[4];
        const uint8_t* q4 = x[i].qs;
        for (int j = 0; j < QK_K / 64; ++j) {
            scale_l[j] = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 0));
            scale_h[j] = _mm256_shuffle_epi8(scales, get_scale_shuffle_k4(2 * j + 1));
            const __m256i q4bits = _mm256_loadu_si256((const __m256i*) q4);
            q4 += 32;
            q4l[j] = _mm256_and_si256(q4bits, m4);
            q4h[j] = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);
        }
        for (int t = 0; t < nt; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d * xd;
            const float dmin = -y->d * xdmin;
            const int8_t* q8 = y->qs;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(mins, q8s);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < QK_K / 64; ++j) {
                const __m256i q8l = _mm256_loadu_si256((const __m256i*) q8);
                q8 += 32;
                __m256i p16l = _mm256_maddubs_epi16(q4l[j], q8l);
                p16l = _mm256_madd_epi16(scale_l[j], p16l);
                const __m256i q8h = _mm256_loadu_si256((const __m256i*) q8);
                q8 += 32;
                __m256i p16h = _mm256_maddubs_epi16(q4h[j], q8h);
                p16h = _mm256_madd_epi16(scale_h[j], p16h);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

// Qwen4's 512-wide Q4_K down projection always has two blocks.
// Compute the Q8 correction sums once per row range. Keep ggml's two FMA
// chains and horizontal reduction order, including the separate minimum.
static void q4k_down_512(const uint8_t* weights, size_t stride, const block_q8_K* y,
                         float* out, int r0, int r1) {
    __m128i sums[2];
    for(int i=0;i<2;++i) {
        const auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].bsums));
        sums[i]=_mm_hadd_epi16(_mm256_castsi256_si128(q),_mm256_extracti128_si256(q,1));
    }
    const auto mask=_mm256_set1_epi8(15);
    for(int r=r0;r<r1;++r) {
        const auto* x=reinterpret_cast<const block_q4_K*>(weights+size_t(r)*stride);
        auto acc=_mm256_setzero_ps();
        auto correction=_mm_setzero_ps();
        for(int i=0;i<2;++i) {
            uint32_t u[3];
            std::memcpy(u,x[i].scales,12);
            const auto expanded=_mm_set_epi32(
                ((u[2]>>4)&0x0f0f0f0fu)|((u[1]>>2)&0x30303030u),u[1]&0x3f3f3f3fu,
                (u[2]&0x0f0f0f0fu)|((u[0]>>2)&0x30303030u),u[0]&0x3f3f3f3fu);
            const auto both=_mm256_cvtepu8_epi16(expanded);
            const auto sc=_mm256_broadcastsi128_si256(_mm256_castsi256_si128(both));
            const auto prod=_mm_madd_epi16(_mm256_extracti128_si256(both,1),sums[i]);
            const float dm=-y[i].d*half_at(&x[i],1);
            correction=_mm_fmadd_ps(_mm_set1_ps(dm),_mm_cvtepi32_ps(prod),correction);
            auto dot=_mm256_setzero_si256();
            for(int j=0;j<4;++j) {
                const auto w=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs+32*j));
                const auto* a=reinterpret_cast<const __m256i*>(y[i].qs+64*j);
                const auto lo=_mm256_maddubs_epi16(_mm256_and_si256(w,mask),_mm256_loadu_si256(a));
                const auto hi=_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w,4),mask),_mm256_loadu_si256(a+1));
                const auto dl=_mm256_madd_epi16(lo,_mm256_shuffle_epi8(sc,get_scale_shuffle_k4(2*j)));
                const auto dh=_mm256_madd_epi16(hi,_mm256_shuffle_epi8(sc,get_scale_shuffle_k4(2*j+1)));
                dot=_mm256_add_epi32(dot,_mm256_add_epi32(dl,dh));
            }
            acc=_mm256_fmadd_ps(_mm256_set1_ps(y[i].d*half_at(&x[i],0)),_mm256_cvtepi32_ps(dot),acc);
        }
        correction=_mm_add_ps(correction,_mm_movehl_ps(correction,correction));
        correction=_mm_add_ss(correction,_mm_movehdup_ps(correction));
        out[r]=hsum_float_8(acc)+_mm_cvtss_f32(correction);
    }
}

// A repeated verifier route has one Q4_K matrix and NT independent Q8_K
// activations. Unpack each 64-weight group once, with the same integer
// lanes, two FP32 FMA chains and final reductions as q4k_down_512.
template<int NT>
static void q4k_down_512_multi(const uint8_t* weights, size_t stride, const void* const* act,
                               float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    __m128i sums[2][NT];
    for(int t=0;t<NT;++t) {
        y[t]=static_cast<const block_q8_K*>(act[t]);
        for(int i=0;i<2;++i) {
            const auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].bsums));
            sums[i][t]=_mm_hadd_epi16(_mm256_castsi256_si128(q),_mm256_extracti128_si256(q,1));
        }
    }
    const auto mask=_mm256_set1_epi8(15);
    for(int r=r0;r<r1;++r) {
        const auto* x=reinterpret_cast<const block_q4_K*>(weights+size_t(r)*stride);
        __m256 acc[NT];
        __m128 correction[NT];
        for(int t=0;t<NT;++t) {
            acc[t]=_mm256_setzero_ps();
            correction[t]=_mm_setzero_ps();
        }
        for(int i=0;i<2;++i) {
            uint32_t u[3];
            std::memcpy(u,x[i].scales,12);
            const auto expanded=_mm_set_epi32(
                ((u[2]>>4)&0x0f0f0f0fu)|((u[1]>>2)&0x30303030u),u[1]&0x3f3f3f3fu,
                (u[2]&0x0f0f0f0fu)|((u[0]>>2)&0x30303030u),u[0]&0x3f3f3f3fu);
            const auto both=_mm256_cvtepu8_epi16(expanded);
            const auto sc=_mm256_broadcastsi128_si256(_mm256_castsi256_si128(both));
            const auto mins=_mm256_extracti128_si256(both,1);
            const float d=half_at(&x[i],0), dmin=half_at(&x[i],1);
            __m256i dot[NT];
            for(int t=0;t<NT;++t) {
                const auto prod=_mm_madd_epi16(mins,sums[i][t]);
                const float dm=-y[t][i].d*dmin;
                correction[t]=_mm_fmadd_ps(_mm_set1_ps(dm),_mm_cvtepi32_ps(prod),correction[t]);
                dot[t]=_mm256_setzero_si256();
            }
            for(int j=0;j<4;++j) {
                const auto w=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs+32*j));
                const auto wl=_mm256_and_si256(w,mask);
                const auto wh=_mm256_and_si256(_mm256_srli_epi16(w,4),mask);
                const auto sl=_mm256_shuffle_epi8(sc,get_scale_shuffle_k4(2*j));
                const auto sh=_mm256_shuffle_epi8(sc,get_scale_shuffle_k4(2*j+1));
                for(int t=0;t<NT;++t) {
                    const auto* a=reinterpret_cast<const __m256i*>(y[t][i].qs+64*j);
                    const auto lo=_mm256_maddubs_epi16(wl,_mm256_loadu_si256(a));
                    const auto hi=_mm256_maddubs_epi16(wh,_mm256_loadu_si256(a+1));
                    const auto dl=_mm256_madd_epi16(lo,sl);
                    const auto dh=_mm256_madd_epi16(hi,sh);
                    dot[t]=_mm256_add_epi32(dot[t],_mm256_add_epi32(dl,dh));
                }
            }
            for(int t=0;t<NT;++t)
                acc[t]=_mm256_fmadd_ps(_mm256_set1_ps(y[t][i].d*d),_mm256_cvtepi32_ps(dot[t]),acc[t]);
        }
        for(int t=0;t<NT;++t) {
            auto m=correction[t];
            m=_mm_add_ps(m,_mm_movehl_ps(m,m));
            m=_mm_add_ss(m,_mm_movehdup_ps(m));
            out[t][r]=hsum_float_8(acc[t])+_mm_cvtss_f32(m);
        }
    }
}

// ---- Q5_1 x Q8_1 (ggml_vec_dot_q5_1_q8_1, __AVX2__)
void q5_1_dot(const block_q5_1* x, int nb, const void* const* act, int nt, float* res) {
    __m256 acc[MAXT];
    float summs[MAXT];
    for (int t = 0; t < nt; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
    for (int ib = 0; ib < nb; ++ib) {
        const __m256 dx = _mm256_set1_ps(half_at(&x[ib], 0));
        const float xm = half_at(&x[ib], 1);
        __m256i qx = bytes_from_nibbles_32(x[ib].qs);
        __m256i bxhi = bytes_from_bits_32(x[ib].qh);
        bxhi = _mm256_and_si256(bxhi, _mm256_set1_epi8(0x10));
        qx = _mm256_or_si256(qx, bxhi);
        for (int t = 0; t < nt; ++t) {
            const block_q8_1* y = (const block_q8_1*) act[t] + ib;
            summs[t] += xm * half_at(y, 1);
            const __m256 dy = _mm256_set1_ps(half_at(y, 0));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 q = mul_sum_us8_pairs_float(qx, qy);
            acc[t] = _mm256_fmadd_ps(q, _mm256_mul_ps(dx, dy), acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]) + summs[t];
}

// ---- Q8_0 x Q8_0 (ggml_vec_dot_q8_0_q8_0, __AVX2__; mul_sum_i8_pairs_float without AVX-VNNI-INT8)
void q8_0_dot(const block_q8_0* x, int nb, const void* const* act, int nt, float* res) {
    __m256 acc[MAXT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const float xd = h2f(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        for (int t = 0; t < nt; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const __m256 d = _mm256_set1_ps(xd * h2f(y->d));
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = mul_sum_us8_pairs_float(ax, sy);
            acc[t] = _mm256_fmadd_ps(d, q, acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = hsum_float_8(acc[t]);
}

void dot_rows(int type, const uint8_t* row, int n, const void* const* act, int nt, float* res) {
    switch (type) {
        case 12: q4k_dot((const block_q4_K*) row, n / QK_K, act, nt, res); break;
        case 7: q5_1_dot((const block_q5_1*) row, n / QK5_1, act, nt, res); break;
        case 8: q8_0_dot((const block_q8_0*) row, n / QK8_0, act, nt, res); break;
        default: break;
    }
}

}  // namespace

bool kq256_supported(int type) noexcept { return type == 12 || type == 7 || type == 8; }

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    // each row is read once for all `nt` (<= 8) tokens: the router (2.6 MB per layer) streams once per prediction
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) cols;
        __m256 acc[8];
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
        for (int c = 0; c + 8 <= cols; c += 8) {
            const __m256 wf = _mm256_castsi256_ps(
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c))), 16));
            for (int t = 0; t < nt; ++t) acc[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + (size_t) t * cols + c), acc[t]);
        }
        for (int t = 0; t < nt; ++t) out[(size_t) t * rows + r] = hsum_float_8(acc[t]);   // cols % 8 == 0 (2560)
    }
}

void bf16_rows_dot(const uint16_t* w, int rows, int cols, const float* x, float* out) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) cols;
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256i h = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c)));
            acc = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(h, 16)), _mm256_loadu_ps(x + c), acc);
        }
        float s = hsum_float_8(acc);
        for (; c < cols; ++c) {
            const uint32_t b = (uint32_t) wr[c] << 16;
            float f;
            std::memcpy(&f, &b, 4);
            s += f * x[c];
        }
        out[r] = s;
    }
}

void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float g[MAXT], u[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, blob + (size_t) r * gu_row, n, act + t0, m, g);
            dot_rows(type, blob + up_off + (size_t) r * gu_row, n, act + t0, m, u);
            // native_gu_rows' own SwiGLU expression: the same bits as the per-token ggml path
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

void qwen4_q4k_down_rows(const uint8_t* w, size_t row_bytes, const void* act, float* out, int r0, int r1) {
    q4k_down_512(w,row_bytes,static_cast<const block_q8_K*>(act),out,r0,r1);
}

void qwen4_q4k_down_rows_multi(const uint8_t* w, size_t row_bytes, const void* const* act, int nt,
                               float* const* out, int r0, int r1) {
    switch(nt) {
        case 2: return q4k_down_512_multi<2>(w,row_bytes,act,out,r0,r1);
        case 3: return q4k_down_512_multi<3>(w,row_bytes,act,out,r0,r1);
        case 4: return q4k_down_512_multi<4>(w,row_bytes,act,out,r0,r1);
        default:
            for(int t=0;t<nt;++t) qwen4_q4k_down_rows(w,row_bytes,act[t],out[t],r0,r1);
    }
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float s[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, w + (size_t) r * row_bytes, n, act + t0, m, s);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
        }
    }
}

}  // namespace strata::kernels::cpu
