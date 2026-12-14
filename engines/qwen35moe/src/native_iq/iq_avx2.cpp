// Adapted from Niko1221/Strata v0.1.40.2, e8ca9afd03d839d4f8dbbe82dffce7f8a3bafd7a. MIT.
// src/kernels/cpu/iq_avx2.cpp - the i-quant expert rows in 256-bit lanes, several tokens at once.
//
// The AVX-512 kernels' (iq_avx512.cpp) multi-token scheme on the CPUs without AVX-512 (AMD Zen 2/3, Intel
// Core 12th-14th gen and Core Ultra): each 32-value chunk is decoded once - grid lookups, one sign vector,
// one scale vector - and every token of the verify window applies them with a load, a `sign`, a `maddubs`,
// a `madd` and an `add`.  ggml-cpu's own AVX2 dot products for these formats are single-token: every token
// re-does the codebook lookups and the sign expansion.  The sign vector is ggml's bit_selector pattern
// (ggml-cpu/arch/x86/quants.c): pshufb-broadcast of each sign byte, AND with the bit selector, CMPEQ, OR
// with one, `vpsignb`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references) - only the
// order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23).  IQ1_M stays on ggml-cpu.
//
// IQ3_XXS, IQ3_S and IQ2_S also have a gathered decode (Fmt32<118>, <121>, <122>): the grid indices built in a
// register and read with one vpgather, the same words into the same lanes, so the same bits.  Where it is faster
// depends on the core, so STRATA_IQ256_GATHER picks it per thread (expert_layout.hpp, cpu_gather_fast_here).
//
// Where the CPU has AVX-VNNI (cpu_avxvnni_ok: Alder Lake, Sapphire Rapids and later) the row kernels take a second
// copy with vpdpwssd / vpdpbusd (iq_avx2_rows.inl), the same integer sums.
//
// This file is compiled for AVX2 and must not run anything before the engine's cpu_avx2_ok() check: no runtime
// initializer at namespace scope (#391, 016ea2e), the switches are read on first use.
#include "iq_avx2.hpp"
#include "../cpu_moe.hpp"
#include <type_traits>
// This Pascal build targets AVX2 only; Coffee Lake has no AVX-VNNI.
namespace strata::kernels::cpu {
inline int iq256_gather_setting() {
    // Expert row chunks call this concurrently and very frequently. Resolve process configuration once, as
    // prefetch_distance() does, instead of consulting the CRT environment for every expert/chunk dispatch.
    // Explicit iq256_*_v entry points still select either variant for parity/benchmark tests.
    static const int setting = [] {
        const char* s = std::getenv("STRATA_IQ256_GATHER");
        return s && *s ? std::atoi(s) : -1;
    }();
    return setting;
}
inline bool cpu_gather_fast_here() { return false; }
inline bool cpu_avxvnni_ok() { return false; }
inline bool iq256_inline_rows_enabled() {
    static const bool enabled = [] {
        const char* s = std::getenv("STRATA_IQ_INLINE_ROWS");
        return s && std::atoi(s) != 0;
    }();
    return enabled;
}
inline bool iq256_compact_scales_enabled() {
    static const bool enabled = [] {
        const char* s = std::getenv("STRATA_IQ_COMPACT_SCALES");
        return s && std::atoi(s) != 0;
    }();
    return enabled;
}
inline bool iq256_pair_gu_enabled() {
    static const bool enabled = [] {
        const char* s = std::getenv("STRATA_IQ_PAIR_GU");
        return s && std::atoi(s) != 0;
    }();
    return enabled;
}
}

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../../../third_party/ggml/ggml-common.h"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

// STRATA_AVXVNNI (CMake: the compiler has the AVX-VNNI intrinsics): GCC and Clang compile them only inside functions
// with target("avxvnni") - the VNNI copy of iq_avx2_rows.inl.
#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif
#if STRATA_AVXVNNI && (defined(__GNUC__) || defined(__clang__))
#define STRATA_AVXVNNI_FN __attribute__((target("avxvnni")))
#else
#define STRATA_AVXVNNI_FN
#endif

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// 32 sign bits -> 32 bytes of -1 (bit set) / +1: ggml's bit_selector pattern, shared by all tokens.
inline __m256i sgn_vec(uint32_t m) {
    const __m128i bm = _mm_set1_epi32((int) m);
    const __m128i lo = _mm_shuffle_epi8(bm, _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1));
    const __m128i hi = _mm_shuffle_epi8(bm, _mm_setr_epi8(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i bits = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

// The same sign vector read in place from the half's four sign bytes (IQ3_S, IQ2_S): the bytes come in as one
// broadcast load (vpbroadcastd from memory, a load uop) and ONE pshufb expands them, instead of sgn_vec's two
// pshufb + inserti128 - three uops on the single shuffle port of Haswell-class cores, one here.
inline __m256i sgn_vec_at(const uint8_t* p) {
    const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int) u32(p)),
                                             _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                                              2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80,
                                         1, 2, 4, 8, 16, 32, 64, (char) 0x80);
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

// The two 16-value scales of one 32-value half (IQ2_XS, IQ2_S): int16 lanes 0-7 = a (values 0-15),
// 8-15 = b (values 16-31).  NOT a broadcast dword [a,b] - that would alternate the scales lane by lane.
inline __m256i sc16(int a, int b) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16((short) a)),
                                   _mm_set1_epi16((short) b), 1);
}
// One scale for the whole 32-value half (IQ2_XXS, IQ3_XXS, IQ3_S).
inline __m256i sc32(int s) { return _mm256_set1_epi16(s); }

// keven_signs_q2xs (ggml keeps it static in arch/x86/quants.c): one u64 per 7-bit sign index, byte k
// = 0xFF when bit k of ksigns_iq2xs[i] is set, 0x01 otherwise.  With this a whole 32-value sign vector
// is four scalar loads and a set_epi64x - no ksigns byte packing chain and no bit_selector expansion.
//
// Computed at COMPILE time (constexpr), so this file has no static constructor at all.  This TU is compiled
// for AVX2, and a runtime constructor here runs before main() on every CPU: MSVC turned its variable shift
// into BMI2 `shlx` (#391, demetree: strata.exe exited 0xC000001D before printing anything on a Sandy Bridge
// Xeon) and GCC vectorised the loop into AVX2 (`vpbroadcastb`, found on an AVX-only Xeon E5 by the
// Strata_Dirigo fork).  ksigns_iq2xs[i] is i's 7 bits plus an even-parity bit 7 (ggml-common.h); a const
// array is not usable in a constant expression, so the byte is derived the same way here, and
// native_expert_parity checks these kernels against ggml-cpu's.
struct EvenSigns {
    uint64_t v[128];
    constexpr EvenSigns() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);          // == ksigns_iq2xs[i]
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) r |= (uint64_t) (((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            v[i] = r;
        }
    }
};
static constexpr EvenSigns even_signs{};
static_assert(even_signs.v[0] == 0x0101010101010101ull && even_signs.v[1] == 0xFF010101010101FFull,
              "keven_signs_q2xs: byte k = 0xFF when bit k of ksigns_iq2xs[i] is set");

// IQ3_S / IQ2_S grid indices: the high index bits of a 32-value half (one qh byte) spread one index per byte,
// so a single punpcklbw puts them next to the low index bytes and every grid lookup is a 16-bit load plus the
// table load - instead of a shift, a mask and an or per index.  IQ3_S: byte k = bit k (the 9th bit of index k).
// IQ2_S: byte k = bits 2k,2k+1 (bits 8-9 of index k), k < 4.  constexpr for the same reason as EvenSigns.
struct HiSpread {
    uint64_t iq3s[256];
    uint64_t iq2s[256];
    constexpr HiSpread() : iq3s{}, iq2s{} {
        for (int h = 0; h < 256; ++h) {
            uint64_t r3 = 0, r2 = 0;
            for (int k = 0; k < 8; ++k) r3 |= (uint64_t) ((h >> k) & 1) << (8 * k);
            for (int k = 0; k < 4; ++k) r2 |= (uint64_t) ((h >> (2 * k)) & 3) << (8 * k);
            iq3s[h] = r3;
            iq2s[h] = r2;
        }
    }
};
static constexpr HiSpread hi_spread{};
static_assert(hi_spread.iq3s[0x81] == 0x0100000000000001ull && hi_spread.iq2s[0xE4] == 0x0000000003020100ull,
              "hi_spread: one high-bit group per index byte");

// The (2s+1) scale vectors as tables (IQ3_S: one 4-bit scale per 32-value half; IQ2_S: one scale byte holding
// the two 16-value scales of the half) - one load instead of the shift/or/broadcast chain of sc32()/sc16().
struct ScaleVecs {
    int16_t s32[16][16];    // all 16 lanes = 2s+1
    int16_t s16[256][16];   // lanes 0-7 = 2*(b&15)+1, lanes 8-15 = 2*(b>>4)+1 (the layout sc16() builds)
    constexpr ScaleVecs() : s32{}, s16{} {
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) s32[s][l] = (int16_t) (2 * s + 1);
        for (int b = 0; b < 256; ++b)
            for (int l = 0; l < 8; ++l) {
                s16[b][l] = (int16_t) (2 * (b & 15) + 1);
                s16[b][l + 8] = (int16_t) (2 * (b >> 4) + 1);
            }
    }
};
static constexpr ScaleVecs scale_vecs{};
static_assert(scale_vecs.s32[15][0] == 31 && scale_vecs.s16[0x2F][7] == 31 && scale_vecs.s16[0x2F][8] == 5,
              "scale_vecs: 2s+1, low nibble in lanes 0-7");

inline __m256i scale_vec(const int16_t* lanes) { return _mm256_loadu_si256((const __m256i*) lanes); }

// IQ2's full scale vectors occupy 8192 bytes, although a vector contains only two distinct int16 values.
// The opt-in table uses 1024 bytes and reconstructs the exact lane order with one broadcast + one shuffle.
// IQ3's one-value vectors similarly shrink from 512 to 32 bytes and need just a word broadcast.
struct CompactScaleVecs {
    uint32_t s16[256];
    int16_t s32[16];
    constexpr CompactScaleVecs() : s16{}, s32{} {
        for (int b = 0; b < 256; ++b)
            s16[b] = (uint32_t)(2 * (b & 15) + 1) | ((uint32_t)(2 * (b >> 4) + 1) << 16);
        for (int s = 0; s < 16; ++s) s32[s] = (int16_t)(2 * s + 1);
    }
};
static constexpr CompactScaleVecs compact_scale_vecs{};
static_assert(sizeof(CompactScaleVecs) == 1056 && compact_scale_vecs.s16[0x2F] == 0x0005001fu &&
              compact_scale_vecs.s32[15] == 31, "compact scale tables retain every original subscale");
inline __m256i compact_sc16(uint8_t s) {
    const __m256i pair = _mm256_set1_epi32((int)compact_scale_vecs.s16[s]);
    return _mm256_shuffle_epi8(pair, _mm256_setr_epi8(
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
        2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3));
}
inline __m256i compact_sc32(uint8_t s) { return _mm256_set1_epi16(compact_scale_vecs.s32[s]); }

// The low index bytes q[0..7] interleaved with the spread high bits: eight 16-bit grid indices in sp[].
inline void grid_indices(const uint8_t* q, uint64_t hi, uint16_t* sp) {
    _mm_storeu_si128((__m128i*) sp, _mm_unpacklo_epi8(_mm_cvtsi64_si128((long long) u64(q)),
                                                      _mm_cvtsi64_si128((long long) hi)));
}

inline float hsum8(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// E-2 (iq_avx512.cpp) on the AVX-2 path: the pool streams the expert rows from DRAM at ~25 GB/s (4 KB pages
// when large pages are refused), so ask for the bytes a few blocks before the decode needs them - 2048 B is
// two gate/up rows ahead, a row is ~1 KB.  Same switch as the AVX-512 kernels: STRATA_IQ_PREFETCH is the
// distance in bytes, 0 = off, default 2048.  Measured on a Zen 3 5700X3D (no AVX-512) on IQ3_S decode: -4% on
// the gate/up phase, +1.0 GB/s over the rows, -1.3% ms/round end to end.  The non-temporal hint measured
// worse than T0 at the same distance, so this keeps T0.
int prefetch_distance() {
    static const int d = [] {
        const char* v = std::getenv("STRATA_IQ_PREFETCH");
        return v ? std::atoi(v) : 2048;
    }();
    return d;
}

inline void rows_ahead(const uint8_t* blk, int pf) {
    if (pf <= 0) return;
    _mm_prefetch((const char*) blk + pf, _MM_HINT_T0);
    _mm_prefetch((const char*) blk + pf + 64, _MM_HINT_T0);
}

// ---- per format: one 32-value half (values 64*j + 32*half .. +31) -> grid magnitudes, sign vector, scales
template <int TY> struct Fmt32;

template <> struct Fmt32<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t w0 = u32(q), w1 = u32(q + 4);
        g = _mm256_set_epi64x((long long) iq2xxs_grid[w0 >> 24], (long long) iq2xxs_grid[(w0 >> 16) & 255],
                              (long long) iq2xxs_grid[(w0 >> 8) & 255], (long long) iq2xxs_grid[w0 & 255]);
        sgn = _mm256_set_epi64x((long long) even_signs.v[(w1 >> 21) & 127], (long long) even_signs.v[(w1 >> 14) & 127],
                                (long long) even_signs.v[(w1 >> 7) & 127], (long long) even_signs.v[w1 & 127]);
        sc = sc32(2 * (int) (w1 >> 28) + 1);
    }
};

template <> struct Fmt32<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        uint16_t v[8];
        std::memcpy(v, b + 2 + 16 * j, 16);
        const int o = 4 * half;
        g = _mm256_set_epi64x((long long) iq2xs_grid[v[o + 3] & 511], (long long) iq2xs_grid[v[o + 2] & 511],
                              (long long) iq2xs_grid[v[o + 1] & 511], (long long) iq2xs_grid[v[o] & 511]);
        uint32_t s = 0;
        for (int l = 0; l < 4; ++l) s |= (uint32_t) ksigns_iq2xs[v[o + l] >> 9] << (8 * l);
        sgn = sgn_vec(s);
        const uint8_t sb = b[66 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        // grid_indices reads 8 index bytes; only the first 4 are this half's (the rest stay inside the block)
        alignas(16) uint16_t sp[8];
        grid_indices(b + 2 + 8 * j + 4 * half, hi_spread.iq2s[b[66 + 2 * j + half]], sp);
        g = _mm256_set_epi64x((long long) iq2s_grid[sp[3]], (long long) iq2s_grid[sp[2]],
                              (long long) iq2s_grid[sp[1]], (long long) iq2s_grid[sp[0]]);
        sgn = sgn_vec_at(b + 2 + 32 + 8 * j + 4 * half);
        sc = scale_vec(scale_vecs.s16[b[74 + 2 * j + half]]);
    }
};

template <> struct Fmt32<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_set_epi32((int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t w = u32(b + 2 + 64 + 8 * j + 4 * half);
        sgn = _mm256_set_epi64x((long long) even_signs.v[(w >> 21) & 127], (long long) even_signs.v[(w >> 14) & 127],
                                (long long) even_signs.v[(w >> 7) & 127], (long long) even_signs.v[w & 127]);
        sc = sc32(2 * (int) (w >> 28) + 1);
    }
};

template <> struct Fmt32<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
        alignas(16) uint16_t sp[8];
        grid_indices(q, hi_spread.iq3s[h], sp);
#define G3(k) (int) iq3s_grid[sp[k]]
        g = _mm256_set_epi32(G3(7), G3(6), G3(5), G3(4), G3(3), G3(2), G3(1), G3(0));
#undef G3
        sgn = sgn_vec_at(b + 74 + 8 * j + 4 * half);
        const uint8_t s = b[106 + j];
        sc = scale_vec(scale_vecs.s32[half ? s >> 4 : s & 15]);
    }
};

// ---- the gathered decodes (STRATA_IQ256_GATHER, see the top of the file): each its format's Fmt32 bit for bit
// The 32 sign bits of a half from the j's 8 sign bytes: one broadcast and one shuffle (sgn_vec: two and an insert).
inline __m256i sgn_half(const uint8_t* m8, int half) {
    const __m256i sb = _mm256_shuffle_epi8(
        _mm256_set1_epi64x((long long) u64(m8)),
        half ? _mm256_setr_epi8(4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7)
             : _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, sel), sel), _mm256_set1_epi8(1));
}
// The four 7-bit even-sign indices of a u32 (bits 0-6, 7-13, 14-20, 21-27) -> their four masks, one gather.
inline __m256i even_signs4(uint32_t w) {
    const __m128i idx = _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32((int) w), _mm_setr_epi32(0, 7, 14, 21)),
                                      _mm_set1_epi32(127));
    return _mm256_i32gather_epi64((const long long*) even_signs.v, idx, 8);
}

// IQ3_S: the eight 9-bit grid indices built in one register (8 low bits from qs, the 9th from bit k of qh) and read
// with one gather; the scalar form spends ~7 shuffle-port uops per half on vpinsrd and runs the index arithmetic on
// the scalar ports.  On a 14900KF's P-cores, gate/up rows of an IQ3_S expert at three tokens: 0.40 -> 0.27 ms.
template <> struct Fmt32<121> {
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
        const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q));
        const __m256i hb = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32((int) h),
                                                              _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)),
                                            _mm256_set1_epi32(0x100));
        g = _mm256_i32gather_epi32((const int*) iq3s_grid, _mm256_or_si256(lo, hb), 4);
        sgn = sgn_half(b + 74 + 8 * j, half);
        const uint8_t s = b[106 + j];
        sc = sc32(half ? 2 * (s >> 4) + 1 : 2 * (s & 15) + 1);
    }
};

// IQ3_XXS: the grid entries and the four even-sign masks each by one gather.  P-core gate/up rows at three tokens:
// 0.26 -> 0.24 ms.
template <> struct Fmt32<118> {
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_i32gather_epi32((const int*) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q)), 4);
        const uint32_t w = u32(b + 2 + 64 + 8 * j + 4 * half);
        sgn = even_signs4(w);
        sc = sc32(2 * (int) (w >> 28) + 1);
    }
};

// IQ2_S: the four 10-bit grid indices (qs byte k, bits 2k and 2k+1 of qh at bits 8-9) by one 64-bit gather and the
// explicit sign bits from one broadcast.  P-core gate/up rows at three tokens: 0.31 -> 0.27 ms.  IQ2_XXS measured 4%
// slower gathered (its four 8-byte grid loads are few enough already) and IQ2_XS has its own sign decode, so both
// keep their Fmt32 everywhere.
template <> struct Fmt32<122> {
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* qs = b + 2 + 8 * j + 4 * half;
        const uint32_t h = b[66 + 2 * j + half];
        const __m128i idx = _mm_or_si128(
            _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int) u32(qs))),
            _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32((int) h), _mm_setr_epi32(8, 6, 4, 2)), _mm_set1_epi32(0x300)));
        g = _mm256_i32gather_epi64((const long long*) iq2s_grid, idx, 8);
        sgn = sgn_half(b + 2 + 32 + 8 * j, half);
        const uint8_t sb = b[74 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<23> {   // IQ4_XS: d, scales_h, scales_l[4], qs[128] - 136 B, 8 signed sub-scales
    // ggml's ggml_vec_dot_iq4_xs_q8_K: the same 16-value codebook as IQ4_NL, but each of the eight 32-value
    // sub-blocks carries its own 6-bit scale, read as two nibbles of scales_l[p] plus two bits of scales_h, and
    // used SIGNED as (ls - 32).  The scale therefore folds into the int16 operand of madd_epi16 instead of
    // becoming a float multiply per sub-block, and the codebook sign is carried the way iq4nl_rows does it.
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        const int H = 2 * j + half;   // the eight 32-value sub-blocks, in the order the activation bytes come
        const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl);
        const __m128i bits = _mm_loadu_si128((const __m128i*) (b + 8 + 16 * H));
        const __m128i m4 = _mm_set1_epi8(0x0f);
        const __m256i q4 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_shuffle_epi8(values, _mm_and_si128(bits, m4))),
            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)), 1);
        g   = _mm256_sign_epi8(q4, q4);                       // |w|, the unsigned operand of maddubs
        sgn = _mm256_sign_epi8(_mm256_set1_epi8(1), q4);      // w's sign, applied to the activation
        const int ls = ((b[4 + (H >> 1)] >> (4 * (H & 1))) & 0xf) | (((u16(b + 2) >> (2 * H)) & 3) << 4);
        sc = _mm256_set1_epi16((short) (ls - 32));
    }
};

// Only the two actual trunk IQ formats get compact-scale decode variants. Scalar IQ3 spells out the exact
// old grid/sign statements: MSVC otherwise outlines a nested Fmt32<21>::decode call and retains its unused
// old scale load. Force only the new wrapper inline, leaving every default decoder unchanged.
#if defined(_MSC_VER)
#define STRATA_COMPACT_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define STRATA_COMPACT_INLINE inline __attribute__((always_inline))
#else
#define STRATA_COMPACT_INLINE inline
#endif
template <int Base> struct CompactFmt32 : Fmt32<Base> {
    static STRATA_COMPACT_INLINE void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) {
        if constexpr (Base == 21) {
            const uint8_t* q = b + 2 + 16 * j + 8 * half;
            const uint32_t h = b[66 + 2 * j + half];
            alignas(16) uint16_t sp[8];
            grid_indices(q, hi_spread.iq3s[h], sp);
            g = _mm256_set_epi32((int)iq3s_grid[sp[7]], (int)iq3s_grid[sp[6]],
                                (int)iq3s_grid[sp[5]], (int)iq3s_grid[sp[4]],
                                (int)iq3s_grid[sp[3]], (int)iq3s_grid[sp[2]],
                                (int)iq3s_grid[sp[1]], (int)iq3s_grid[sp[0]]);
            sgn = sgn_vec_at(b + 74 + 8 * j + 4 * half);
        } else {
            Fmt32<Base>::decode(b, j, half, g, sgn, sc);
        }
        if constexpr (Base == 22 || Base == 122) sc = compact_sc16(b[74 + 2 * j + half]);
        else {
            const uint8_t sb = b[106 + j];
            sc = compact_sc32(half ? sb >> 4 : sb & 15);
        }
    }
};
template <> struct Fmt32<221> : CompactFmt32<21> {};
template <> struct Fmt32<222> : CompactFmt32<22> {};
template <> struct Fmt32<321> : CompactFmt32<121> {};
template <> struct Fmt32<322> : CompactFmt32<122> {};

// Each IQ3_XXS dword carries four 7-bit even-sign codes, followed by the scale.
// Spread all 32 codes at once and recover the high bit with two register LUTs.
// This removes the eight 64-bit sign gathers in a 256-weight block.
STRATA_COMPACT_INLINE __m256i qwen4_even_sign_bytes(const uint8_t* p) {
    const auto words = _mm256_loadu_si256((const __m256i*)p);
    // Select [0..13] and [14..27] into bits [0..13] of successive words.
    const auto pairs = _mm256_blend_epi16(words, _mm256_slli_epi32(words, 2), 0xaa);
    const auto bytes = _mm256_blendv_epi8(pairs, _mm256_slli_epi16(pairs, 1), _mm256_set1_epi16(-256));
    const auto codes = _mm256_and_si256(bytes, _mm256_set1_epi8(127));
    constexpr char bit = static_cast<char>(0x80);
    const auto parity = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0,bit,bit,0,bit,0,0,bit,bit,0,0,bit,0,bit,bit,0));
    // The low nibble shuffle can use codes directly because bit 7 is clear.
    const auto high = _mm256_and_si256(_mm256_srli_epi16(codes, 4), _mm256_set1_epi8(7));
    return _mm256_or_si256(codes, _mm256_xor_si256(_mm256_shuffle_epi8(parity, codes),
                                                   _mm256_shuffle_epi8(parity, high)));
}

// The verify window has up to four activations for an expert. Specialize
// their count as well as the sub-block offset, so the gather, signs and scale
// are computed once and the same reduction tree is used for every token.
template<int NT>
struct Qwen4Dot {
    __m256i value[NT];
    STRATA_COMPACT_INLINE Qwen4Dot operator+(const Qwen4Dot& other) const {
        Qwen4Dot result;
        for (int t = 0; t < NT; ++t)
            result.value[t] = _mm256_add_epi32(value[t], other.value[t]);
        return result;
    }
};

struct Qwen4BlockParams { __m256i scales, signs; };

template<int TY, int H, bool VectorScales, int NT>
STRATA_COMPACT_INLINE Qwen4Dot<NT> qwen4_dot32(const uint8_t* b, const int8_t* const (&x)[NT], const Qwen4BlockParams& params) {
    __m256i g, sgn, sc;
    if constexpr (TY == 23) {   // IQ4_XS
        // Duplicate the packed 16 bytes, take low/high nibbles in opposite lanes and
        // look up both with one shuffle. VPSIGNB consumes the signed codebook directly.
        const auto values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
        const auto bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (b + 8 + 16 * H)));
        const auto shifts = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
        const auto code = _mm256_and_si256(_mm256_srlv_epi32(bits, shifts), _mm256_set1_epi8(15));
        sgn = _mm256_shuffle_epi8(values, code);
        g = _mm256_abs_epi8(sgn);
        if constexpr (VectorScales) {
            sc = _mm256_permutevar8x32_epi32(params.scales, _mm256_set1_epi32(H));
        } else {
            const int ls = ((u32(b + 4) >> (4 * H)) & 15) | (((u16(b + 2) >> (2 * H)) & 3) << 4);
            sc = _mm256_set1_epi16((short) (ls - 32));
        }
    } else if constexpr (TY == 21) {   // IQ3_S
        // The ninth bit of each index comes from a single byte expansion shared by
        // all eight entries. Widen to gather offsets without spilling to the stack.
        const auto idx = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*) (b + 2 + 8 * H)),
                                           _mm_cvtsi64_si128((long long) hi_spread.iq3s[b[66 + H]]));
        g = _mm256_i32gather_epi32((const int*) iq3s_grid, _mm256_cvtepu16_epi32(idx), 4);
        if constexpr (!VectorScales) {
            sgn = sgn_vec_at(b + 74 + 4 * H);
            sc = scale_vec(scale_vecs.s32[(b[106 + H / 2] >> (4 * (H & 1))) & 15]);
        }
    } else if constexpr (TY == 118) {
        const auto q = _mm_loadl_epi64((const __m128i*) (b + 2 + 8 * H));
        g = _mm256_i32gather_epi32((const int*) iq3xxs_grid, _mm256_cvtepu8_epi32(q), 4);
        if constexpr (!VectorScales) sc = sc32(2 * (int)(b[69 + 4 * H] >> 4) + 1);
    } else {
        static_assert(TY == 18, "expected IQ3_XXS");
        Fmt32<118>::decode(b, H / 2, H & 1, g, sgn, sc);
    }
    if constexpr (TY == 118 || (TY == 21 && VectorScales)) {
        const auto signs = _mm256_permute2x128_si256(params.signs, params.signs, H < 4 ? 0x00 : 0x11);
        constexpr int k = 4 * (H & 3);
        const auto spread = _mm256_shuffle_epi8(signs, _mm256_setr_epi64x(
            0x0101010101010101LL*k, 0x0101010101010101LL*(k+1),
            0x0101010101010101LL*(k+2), 0x0101010101010101LL*(k+3)));
        // VPSIGNB needs only the sign. 127 + any single bit is negative.
        const auto mask = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
        sgn = _mm256_add_epi8(_mm256_and_si256(spread, mask), _mm256_set1_epi8(127));
        if constexpr (VectorScales) sc = _mm256_permutevar8x32_epi32(params.scales, _mm256_set1_epi32(H));
    }
    Qwen4Dot<NT> result;
    for (int t = 0; t < NT; ++t) {
        const auto sy = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (x[t] + 32 * H)), sgn);
        result.value[t] = _mm256_madd_epi16(_mm256_maddubs_epi16(g, sy), sc);
    }
    return result;
}

// Each dword holds the same signed IQ4_XS scale twice for VPMADDWD.
STRATA_COMPACT_INLINE __m256i qwen4_iq4_scales(const uint8_t* b) {
    const auto lo = _mm256_srlv_epi32(_mm256_set1_epi32((int) u32(b + 4)),
                                      _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
    const auto hi = _mm256_srlv_epi32(_mm256_set1_epi32(u16(b + 2) << 4),
                                      _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14));
    const auto raw = _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi32(15)),
                                     _mm256_and_si256(hi, _mm256_set1_epi32(48)));
    const auto ls = _mm256_sub_epi32(raw, _mm256_set1_epi32(32));
    return _mm256_shuffle_epi8(ls, _mm256_setr_epi32(
        0x01000100, 0x05040504, 0x09080908, 0x0d0c0d0c, 0x01000100, 0x05040504, 0x09080908, 0x0d0c0d0c));
}

template<int TY, int NT, bool VectorScales = false>
static void qwen4_iq_rows(const uint8_t* w, size_t row_bytes, int blocks, const void* const* act,
                          float* const* out, int r0, int r1) {
    static_assert(NT >= 1 && NT <= 4);
    const sq::Q8K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = static_cast<const sq::Q8K*>(act[t]);
    const int pf = prefetch_distance();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + size_t(r) * row_bytes;
        __m256 sum[NT];
        for (int t = 0; t < NT; ++t) sum[t] = _mm256_setzero_ps();
        for (int i = 0; i < blocks; ++i) {
            const auto* b = row + size_t(i) * Fmt32<TY>::bytes;
            rows_ahead(b, pf);
            const int8_t* x[NT];
            for (int t = 0; t < NT; ++t) x[t] = y[t][i].nat;
            Qwen4BlockParams scales{};
            if constexpr (TY == 118) scales.signs = qwen4_even_sign_bytes(b + 66);
            if constexpr (TY == 23 && VectorScales) scales.scales = qwen4_iq4_scales(b);
            if constexpr (VectorScales && (TY == 21 || TY == 118)) {
                // Pair each scale with itself for VPMADDWD. IQ3_S packs the
                // eight nibbles consecutively, IQ3_XXS in the high bits of
                // the eight sign words. Share both vectors across all rows.
                __m256i raw;
                if constexpr (TY == 21) {
                    scales.signs = _mm256_loadu_si256((const __m256i*)(b + 74));
                    const auto s = _mm256_srlv_epi32(_mm256_set1_epi32((int)u32(b + 106)),
                                                    _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
                    raw = _mm256_and_si256(s, _mm256_set1_epi32(15));
                } else {
                    raw = _mm256_srli_epi32(_mm256_loadu_si256((const __m256i*)(b + 66)), 28);
                }
                scales.scales = _mm256_add_epi32(_mm256_mullo_epi32(raw, _mm256_set1_epi32(0x00020002)),
                                                 _mm256_set1_epi16(1));
            }
            const auto lo = (qwen4_dot32<TY, 0, VectorScales>(b, x, scales) + qwen4_dot32<TY, 1, VectorScales>(b, x, scales))
                          + (qwen4_dot32<TY, 2, VectorScales>(b, x, scales) + qwen4_dot32<TY, 3, VectorScales>(b, x, scales));
            const auto hi = (qwen4_dot32<TY, 4, VectorScales>(b, x, scales) + qwen4_dot32<TY, 5, VectorScales>(b, x, scales))
                          + (qwen4_dot32<TY, 6, VectorScales>(b, x, scales) + qwen4_dot32<TY, 7, VectorScales>(b, x, scales));
            const auto total = lo + hi;
            const float dx = h2f(u16(b)) * Fmt32<TY>::K;
            for (int t = 0; t < NT; ++t)
                sum[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(total.value[t]), sum[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(sum[t]);
    }
}

template<int TY, bool VectorScales = false>
static void qwen4_iq_window(const uint8_t* w, size_t row_bytes, int blocks, const void* const* act,
                            int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 2: return qwen4_iq_rows<TY,2,VectorScales>(w,row_bytes,blocks,act,out,r0,r1);
        case 3: return qwen4_iq_rows<TY,3,VectorScales>(w,row_bytes,blocks,act,out,r0,r1);
        case 4: return qwen4_iq_rows<TY,4,VectorScales>(w,row_bytes,blocks,act,out,r0,r1);
    }
}
// IQ4_XS encodes two 32-weight groups in one AVX2 load. Put the low
// nibbles of both groups in a register and the high nibbles in another.
// Permute the input once per row span so a pair uses one scale broadcast,
// two shuffles and a fixed high-nibble shift for all active tokens.
template<int NT>
static void qwen4_iq4_pairs(const uint8_t* w, size_t row_bytes, int blocks, const void* const* act,
                             float* const* out, int r0, int r1) {
    const sq::Q8K* y[NT];
    alignas(32) __m256i x[8][4][NT][2];
    for (int t = 0; t < NT; ++t) {
        y[t] = static_cast<const sq::Q8K*>(act[t]);
        for (int i = 0; i < blocks; ++i) for (int p = 0; p < 4; ++p) {
            const auto* q = y[t][i].nat + 64 * p;
            const auto a = _mm256_loadu_si256((const __m256i*)q);
            const auto b = _mm256_loadu_si256((const __m256i*)(q + 32));
            x[i][p][t][0] = _mm256_permute2x128_si256(a, b, 0x20);
            x[i][p][t][1] = _mm256_permute2x128_si256(a, b, 0x31);
        }
    }
    const int pf = prefetch_distance();
    const auto lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
    const auto mask = _mm256_set1_epi8(15);
    for (int r = r0; r < r1; ++r) {
        const auto* row = w + size_t(r) * row_bytes;
        __m256 sum[NT];
        for (int t = 0; t < NT; ++t) sum[t] = _mm256_setzero_ps();
        for (int i = 0; i < blocks; ++i) {
            const auto* b = row + size_t(i) * Fmt32<23>::bytes;
            rows_ahead(b, pf);
            const auto scales = qwen4_iq4_scales(b);
            __m256i lo[NT], hi[NT];
            for (int t = 0; t < NT; ++t) lo[t] = hi[t] = _mm256_setzero_si256();
            for (int p = 0; p < 4; ++p) {
                const auto bits = _mm256_loadu_si256((const __m256i*)(b + 8 + 32 * p));
                const auto l = _mm256_shuffle_epi8(lut, _mm256_and_si256(bits, mask));
                const auto h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(bits, 4), mask));
                const auto la = _mm256_abs_epi8(l), ha = _mm256_abs_epi8(h);
                const auto idx = _mm256_add_epi32(_mm256_set1_epi32(2 * p),
                                                 _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1));
                const auto sc = _mm256_permutevar8x32_epi32(scales, idx);
                for (int t = 0; t < NT; ++t) {
                    const auto dl = _mm256_maddubs_epi16(la, _mm256_sign_epi8(x[i][p][t][0], l));
                    const auto dh = _mm256_maddubs_epi16(ha, _mm256_sign_epi8(x[i][p][t][1], h));
                    lo[t] = _mm256_add_epi32(lo[t], _mm256_madd_epi16(dl, sc));
                    hi[t] = _mm256_add_epi32(hi[t], _mm256_madd_epi16(dh, sc));
                }
            }
            const float dx = h2f(u16(b)) * Fmt32<23>::K;
            for (int t = 0; t < NT; ++t) {
                // Restore all eight lanes before conversion. Integer sums
                // fit in 32 bits and the FP32 FMA sequence is unchanged.
                const auto total = _mm256_add_epi32(_mm256_permute2x128_si256(lo[t], hi[t], 0x20),
                                                    _mm256_permute2x128_si256(lo[t], hi[t], 0x31));
                sum[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(total), sum[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(sum[t]);
    }
}
// A one-token cache miss needs the same Q8_K vector twice. Interleave
// gate/up at the 32-value dot, keeping both reductions in registers until
// SiLU. The two independent GGUF mappings may have unrelated addresses.
template<int TY, int H>
STRATA_COMPACT_INLINE Qwen4Dot<2> qwen4_gu_dot32(const uint8_t* gate, const uint8_t* up,
                                                 const int8_t* const (&x)[1],
                                                 const Qwen4BlockParams& gp, const Qwen4BlockParams& upm) {
    Qwen4Dot<2> pair;
    if constexpr (TY == 23) {
        // Put gate in the low 128 bits and up in the high 128 bits. Each
        // nibble operation and scale shuffle now serves both projections.
        const auto a = _mm_loadu_si128((const __m128i*)(gate + 8 + 16 * H));
        const auto b = _mm_loadu_si128((const __m128i*)(up + 8 + 16 * H));
        const auto codes = _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
        const auto lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
        const auto mask = _mm256_set1_epi8(15);
        const auto lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(codes, mask));
        const auto hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(codes, 4), mask));
        const auto bank = _mm256_permute2x128_si256(gp.scales, upm.scales, H < 4 ? 0x20 : 0x31);
        const auto scale = _mm256_shuffle_epi32(bank, (H & 3) * 0x55);
        const auto* p = (const __m128i*)(x[0] + 32 * H);
        const auto yl = _mm256_sign_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p)), lo);
        const auto yh = _mm256_sign_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p+1)), hi);
        pair.value[0] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(lo), yl), scale);
        pair.value[1] = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(hi), yh), scale);
    } else {
        // Match the Qwen4 1-token gather and parity expansion on both rows.
        pair.value[0] = qwen4_dot32<TY,H,false>(gate, x, gp).value[0];
        pair.value[1] = qwen4_dot32<TY,H,false>(up, x, upm).value[0];
    }
    return pair;
}

template<int TY>
static void qwen4_gu_rows(const uint8_t* gate, const uint8_t* up, size_t stride,
                          const sq::Q8K* y, float* ff, int begin, int end) {
    const int pf = prefetch_distance();
    for (int r = begin; r < end; ++r) {
        const size_t at = size_t(r) * stride;
        __m256 gate_f = _mm256_setzero_ps(), up_f = _mm256_setzero_ps();
        for (int i = 0; i < 2048 / QK_K; ++i) {
            const size_t off = at + size_t(i) * Fmt32<TY>::bytes;
            const auto* g = gate + off;
            const auto* u = up + off;
            rows_ahead(g, pf);
            rows_ahead(u, pf);
            Qwen4BlockParams gp{}, upm{};
            if constexpr (TY == 118) {
                gp.signs = qwen4_even_sign_bytes(g+66);
                upm.signs = qwen4_even_sign_bytes(u+66);
            } else if constexpr (TY == 23) {
                gp.scales = qwen4_iq4_scales(g);
                upm.scales = qwen4_iq4_scales(u);
            }
            const int8_t* x[1] = {y[i].nat};
            const auto lo = (qwen4_gu_dot32<TY,0>(g,u,x,gp,upm) + qwen4_gu_dot32<TY,1>(g,u,x,gp,upm))
                          + (qwen4_gu_dot32<TY,2>(g,u,x,gp,upm) + qwen4_gu_dot32<TY,3>(g,u,x,gp,upm));
            const auto hi = (qwen4_gu_dot32<TY,4>(g,u,x,gp,upm) + qwen4_gu_dot32<TY,5>(g,u,x,gp,upm))
                          + (qwen4_gu_dot32<TY,6>(g,u,x,gp,upm) + qwen4_gu_dot32<TY,7>(g,u,x,gp,upm));
            const auto total = lo + hi;
            auto gi = total.value[0], ui = total.value[1];
            if constexpr (TY == 23) {
                // Restore the original eight integer lanes before the FMA.
                gi = _mm256_permute2x128_si256(total.value[0], total.value[1], 0x20);
                ui = _mm256_permute2x128_si256(total.value[0], total.value[1], 0x31);
            }
            const float gd = h2f(u16(g)) * Fmt32<TY>::K * y[i].d;
            const float ud = h2f(u16(u)) * Fmt32<TY>::K * y[i].d;
            gate_f = _mm256_fmadd_ps(_mm256_set1_ps(gd), _mm256_cvtepi32_ps(gi), gate_f);
            up_f = _mm256_fmadd_ps(_mm256_set1_ps(ud), _mm256_cvtepi32_ps(ui), up_f);
        }
        const float g = hsum8(gate_f), u = hsum8(up_f);
        ff[r] = (g / (1.f + std::exp(-g))) * u;
    }
}

// The two tokens share their expert weights. Keep one activation from
// each token live across the gate/up dots, then retire both SiLU products
// together. Match qwen4_dot32's integer lanes and per-block FMA order.
STRATA_COMPACT_INLINE void iq3s_pair_accumulate(const uint8_t* b, int h, __m256i x0, __m256i x1,
                                                __m256i& a0, __m256i& a1) {
    const auto idx = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(b + 2 + 8*h)),
                                       _mm_cvtsi64_si128((long long)hi_spread.iq3s[b[66+h]]));
    const auto grid = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_cvtepu16_epi32(idx), 4);
    const auto bits = _mm256_shuffle_epi8(_mm256_set1_epi32(int(u32(b + 74 + 4*h))),
        _mm256_setr_epi64x(0, 0x0101010101010101LL, 0x0202020202020202LL, 0x0303030303030303LL));
    const auto mask = _mm256_set1_epi64x((long long)0x8040201008040201ull);
    const auto signs = _mm256_add_epi8(_mm256_and_si256(bits,mask),_mm256_set1_epi8(127));
    const auto sc = scale_vec(scale_vecs.s32[(b[106+h/2] >> (4*(h&1))) & 15]);
    const auto s0 = _mm256_sign_epi8(x0,signs);
    const auto s1 = _mm256_sign_epi8(x1,signs);
    a0 = _mm256_add_epi32(a0,_mm256_madd_epi16(_mm256_maddubs_epi16(grid,s0),sc));
    a1 = _mm256_add_epi32(a1,_mm256_madd_epi16(_mm256_maddubs_epi16(grid,s1),sc));
}

#undef STRATA_COMPACT_INLINE

// ---- the row kernels, twice: the AVX2 forms and the AVX-VNNI ones (iq_avx2_rows.inl)
namespace plain {
#define STRATA_ROWS_VNNI 0
#define STRATA_ROWS_FN
#include "iq_avx2_rows.inl"
#define STRATA_CHUNK_FN
#include "iq_avx2_chunks.inl"
}  // namespace plain
#if STRATA_AVXVNNI
namespace vnni {
#define STRATA_ROWS_VNNI 1
#define STRATA_ROWS_FN STRATA_AVXVNNI_FN
#include "iq_avx2_rows.inl"
#define STRATA_CHUNK_FN STRATA_AVXVNNI_FN
#include "iq_avx2_chunks.inl"
}  // namespace vnni
#endif

bool vnni_on() { return STRATA_AVXVNNI && cpu_avxvnni_ok(); }

}  // namespace

// ggml's quantize_row_q8_K_ref (ggml-quants.c), which is also what ggml-cpu runs on x86 (no SIMD version there),
// in AVX-2: the same per-value arithmetic - one IEEE multiply by the same iscale, the same 1.5*2^23 rounding add,
// the same clamp - so the bytes are identical (q8k_quant_parity checks it).  The block's sign-carrying max is the
// FIRST value of the largest magnitude, as in the scalar loop; NaNs are skipped as there (`ax > amax` is false for
// them, and max_ps returns its second operand for a NaN first one).  A zero block leaves bsums as the reference
// does.  A verify window quantizes up to 6 tokens per layer on the host before the pool can start.
void q8k_quant_avx2(const float* x, void* vy, int64_t k) {
    block_q8_K* y = (block_q8_K*) vy;
    const int64_t nb = k / QK_K;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff), off = _mm256_set1_epi32(0x00400000);
    const __m256i c127 = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) m = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m);
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!amax) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        float mx = 0.f;
        const __m256 va = _mm256_set1_ps(amax);
        for (int j = 0; j < QK_K; j += 8) {
            const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ));
            if (msk) {
                int b = 0;
                while (!((msk >> b) & 1)) ++b;
                mx = x[j + b];
                break;
            }
        }
        const float iscale = -127.f / mx;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 32) {
            __m256i v[4];
            for (int q = 0; q < 4; ++q) {
                __m256 p = _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * q));
#if defined(__GNUC__) && !defined(__clang__)
                // GCC fuses a multiply and an add into an FMA by default (-ffp-contract=fast); the reference rounds
                // the product before the add, so the product must stay a separate value
                __asm__("" : "+x"(p));
#endif
                const __m256 t = _mm256_add_ps(p, magic);
                v[q] = _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(t), mant), off), c127);
                // the reference stores MIN(127, v) into an int8 (keeps the low byte), and its bsums add those bytes:
                // the same here, so even a degenerate block (iscale overflowing to inf) gives the same bytes
                v[q] = _mm256_srai_epi32(_mm256_slli_epi32(v[q], 24), 24);
            }
            for (int q = 0; q < 2; ++q) {   // two 16-value sums
                const __m256i s = _mm256_add_epi32(v[2 * q], v[2 * q + 1]);
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
                y[i].bsums[j / 16 + q] = (int16_t) _mm_cvtsi128_si32(s4);
            }
            const __m256i p16a = _mm256_packs_epi32(v[0], v[1]), p16b = _mm256_packs_epi32(v[2], v[3]);
            const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
            _mm256_storeu_si256((__m256i*) (y[i].qs + j), p8);
        }
        y[i].d = 1 / iscale;
    }
}

bool iq256_qwen4_gu_multi(int type, const uint8_t* gate, const uint8_t* up, size_t stride,
                          int width, const void* const* acts, int nt, float* const* ff, int begin, int end) {
    if (type != 21 || width != 2048 || nt != 2 || stride < 8*Fmt32<21>::bytes ||
        begin < 0 || begin >= end || end > 512) return false;
    const auto* x = static_cast<const sq::Q8K*>(acts[0]);
    const auto* y = static_cast<const sq::Q8K*>(acts[1]);
    const int pf = prefetch_distance();
    for (int r = begin; r < end; ++r) {
        __m256 gx = _mm256_setzero_ps(), gy = gx, ux = gx, uy = gx;
        for (int i = 0; i < 8; ++i) {
            const size_t offset = size_t(r)*stride + i*Fmt32<21>::bytes;
            const auto* g = gate + offset;
            const auto* u = up + offset;
            rows_ahead(g,pf);
            rows_ahead(u,pf);
            __m256i ag = _mm256_setzero_si256(), bg = ag, au = ag, bu = ag;
            for (int h = 0; h < 8; ++h) {
                const auto x0 = _mm256_loadu_si256((const __m256i*)(x[i].nat + h*32));
                const auto x1 = _mm256_loadu_si256((const __m256i*)(y[i].nat + h*32));
                iq3s_pair_accumulate(g,h,x0,x1,ag,bg);
                iq3s_pair_accumulate(u,h,x0,x1,au,bu);
            }
            const float gd = h2f(u16(g)), ud = h2f(u16(u));
            gx = _mm256_fmadd_ps(_mm256_set1_ps(gd*x[i].d),_mm256_cvtepi32_ps(ag),gx);
            gy = _mm256_fmadd_ps(_mm256_set1_ps(gd*y[i].d),_mm256_cvtepi32_ps(bg),gy);
            ux = _mm256_fmadd_ps(_mm256_set1_ps(ud*x[i].d),_mm256_cvtepi32_ps(au),ux);
            uy = _mm256_fmadd_ps(_mm256_set1_ps(ud*y[i].d),_mm256_cvtepi32_ps(bu),uy);
        }
        const float a = hsum8(gx), b = hsum8(gy);
        ff[0][r] = (a/(1.f + std::exp(-a)))*hsum8(ux);
        ff[1][r] = (b/(1.f + std::exp(-b)))*hsum8(uy);
    }
    return true;
}

bool iq256_supported(int type) noexcept {
    return type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 23;
}

bool iq256_gu_separate(int type,const uint8_t* gate,const uint8_t* up,size_t stride,
                       int width,const void* activation,float* ff,int begin,int end) {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_QWEN4_MTP_GU_FAST");
        return v && v[0] && !v[1] ? v[0] - '0' : 0;
    }();
    if (mode && width == 2048) {
        const auto* y = static_cast<const sq::Q8K*>(activation);
        if ((mode == 1 || mode == 3) && type == 18) {
            qwen4_gu_rows<118>(gate,up,stride,y,ff,begin,end);
            return true;
        }
        if ((mode == 1 || mode == 3) && type == 21) {
            qwen4_gu_rows<21>(gate,up,stride,y,ff,begin,end);
            return true;
        }
        if ((mode == 1 || mode == 4) && type == 23) {
            qwen4_gu_rows<23>(gate,up,stride,y,ff,begin,end);
            return true;
        }
    }
    switch(type) {
#define PAIR(T) case T: plain::paired_gu_split<T>(gate,up,stride,width,&activation,&ff,begin,end); return true
        PAIR(16); PAIR(17); PAIR(18); PAIR(21); PAIR(22); PAIR(23);
#undef PAIR
        default: return false;
    }
}

int iq256_variant() noexcept {
    // STRATA_IQ256_GATHER=0/1 for every core; unset, where the calling thread's core gathers faster (per thread: a
    // hybrid CPU's pool runs on P- and E-cores).  AVX-VNNI where cpu_avxvnni_ok().  The same bits either way.
    const int s = iq256_gather_setting();
    return ((s >= 0 ? s == 1 : cpu_gather_fast_here()) ? kIq256Gather : 0) | (vnni_on() ? kIq256Vnni : 0) |
           (iq256_inline_rows_enabled() ? kIq256InlineRows : 0) |
           (iq256_compact_scales_enabled() ? kIq256CompactScales : 0) |
           (iq256_pair_gu_enabled() ? kIq256PairGu : 0);
}

int iq256_variants() noexcept {
    return kIq256Gather | kIq256InlineRows | kIq256CompactScales | kIq256PairGu | (vnni_on() ? kIq256Vnni : 0);
}

void iq256_gu_rows_v(int variant, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                     const void* const* act, int nt, float* const* ff, int r0, int r1) {
    const bool g = (variant & kIq256Gather) != 0;
    const bool compact = (variant & kIq256CompactScales) != 0;
#if STRATA_AVXVNNI
    if (variant & kIq256Vnni) {
        if ((variant & kIq256PairGu) && nt == 1 &&
            vnni::paired_gu_type(g, compact, type, blob, gu_row, up_off, n, act, ff, r0, r1)) return;
        if ((variant & kIq256InlineRows) &&
            vnni::inline_chunk_type<true>(g, type, nt, blob, gu_row, up_off, n, act, ff, r0, r1, compact)) return;
        if (compact && vnni::compact_chunk_type<true>(g, type, nt, blob, gu_row, up_off, n, act, ff, r0, r1)) return;
        if (g) vnni::gu_type<true>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1);
        else vnni::gu_type<false>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1);
        return;
    }
#endif
    if ((variant & kIq256PairGu) && nt == 1 &&
        plain::paired_gu_type(g, compact, type, blob, gu_row, up_off, n, act, ff, r0, r1)) return;
    if ((variant & kIq256InlineRows) &&
        plain::inline_chunk_type<true>(g, type, nt, blob, gu_row, up_off, n, act, ff, r0, r1, compact)) return;
    if (compact && plain::compact_chunk_type<true>(g, type, nt, blob, gu_row, up_off, n, act, ff, r0, r1)) return;
    if (g) plain::gu_type<true>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1);
    else plain::gu_type<false>(type, nt, blob, gu_row, up_off, n, act, ff, r0, r1);
}

// Single-token IQ2_XXS. Use independent integer sums for the two halves
// of each group, as in ggml's x86 IQ2_XXS dot. Preserve the Q8K layout
// and the order of floating-point accumulation used by the native executor.
// Decode all 256 grids x 128 even-parity sign patterns once. Keep the
// activation-side psignb (including its -128 convention) and original scales.
struct alignas(64) SignedIq2Grid {
    long long entries[32768];
    SignedIq2Grid() {
        for(int s=0;s<128;++s) for(int g=0;g<256;++g)
            entries[s*256+g]=_mm_cvtsi128_si64(_mm_sign_epi8(
                _mm_cvtsi64_si128(iq2xxs_grid[g]),_mm_cvtsi64_si128(even_signs.v[s])));
    }
    inline void decode(const uint8_t* q,__m256i& g,__m256i& signs,__m256i& sc) const {
        const uint32_t w=u32(q+4);
        signs=_mm256_set_epi64x(entries[q[3]+256*((w>>21)&127)],entries[q[2]+256*((w>>14)&127)],
                                entries[q[1]+256*((w>>7)&127)],entries[q[0]+256*(w&127)]);
        g=_mm256_abs_epi8(signs);
        sc=sc32(2*int(w>>28)+1);
    }
};
template<bool Packed>
static void iq2_split_rows(const uint8_t* w,size_t row_bytes,int blocks,const sq::Q8K* y,
                           float* out,int r0,int r1) {
    const int pf=prefetch_distance();
    const SignedIq2Grid* table=nullptr;
    if constexpr(Packed) {
        static const SignedIq2Grid grid{};
        table=&grid;
    }
    for(int r=r0;r<r1;++r) {
        const uint8_t* row=w+size_t(r)*row_bytes;
        __m256 sum=_mm256_setzero_ps();
        for(int i=0;i<blocks;++i) {
            const auto* b=row+size_t(i)*Fmt32<16>::bytes;
            rows_ahead(b,pf);
            __m256i a=_mm256_setzero_si256(),c=_mm256_setzero_si256();
            for(int j=0;j<4;++j) {
                __m256i g0,s0,d0,g1,s1,d1;
                if constexpr(Packed) {
                    table->decode(b+2+j*16,g0,s0,d0);
                    table->decode(b+10+j*16,g1,s1,d1);
                } else {
                    Fmt32<16>::decode(b,j,0,g0,s0,d0);
                    Fmt32<16>::decode(b,j,1,g1,s1,d1);
                }
                const auto* x=reinterpret_cast<const __m256i*>(y[i].nat+64*j);
                const auto y0=_mm256_sign_epi8(_mm256_loadu_si256(x),s0);
                const auto y1=_mm256_sign_epi8(_mm256_loadu_si256(x+1),s1);
                a=_mm256_add_epi32(a,_mm256_madd_epi16(_mm256_maddubs_epi16(g0,y0),d0));
                c=_mm256_add_epi32(c,_mm256_madd_epi16(_mm256_maddubs_epi16(g1,y1),d1));
            }
            const float scale=h2f(u16(b))*Fmt32<16>::K*y[i].d;
            sum=_mm256_fmadd_ps(_mm256_set1_ps(scale),_mm256_cvtepi32_ps(_mm256_add_epi32(a,c)),sum);
        }
        out[r]=hsum8(sum);
    }
}

void iq256_rows_v(int variant, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    static const bool split=[] {
        const char* v=std::getenv("STRATA_QWEN4_IQ2_SPLIT_SUM");
        return v && std::strcmp(v,"1")==0;
    }();
    if(split && type==16 && nt==1 && variant==0) {
        static const bool packed=[] {
            const char* v=std::getenv("STRATA_QWEN4_IQ2_PREDECODE");
            return v && std::strcmp(v,"1")==0;
        }();
        const auto kernel=packed?iq2_split_rows<true>:iq2_split_rows<false>;
        kernel(w,row_bytes,n/QK_K,static_cast<const sq::Q8K*>(act[0]),out[0],r0,r1);
        return;
    }
    const bool g = (variant & kIq256Gather) != 0;
    const bool compact = (variant & kIq256CompactScales) != 0;
#if STRATA_AVXVNNI
    if (variant & kIq256Vnni) {
        if ((variant & kIq256InlineRows) &&
            vnni::inline_chunk_type<false>(g, type, nt, w, row_bytes, 0, n, act, out, r0, r1, compact)) return;
        if (compact && vnni::compact_chunk_type<false>(g, type, nt, w, row_bytes, 0, n, act, out, r0, r1)) return;
        if (g) vnni::dot_type<true>(type, nt, w, row_bytes, n, act, out, r0, r1);
        else vnni::dot_type<false>(type, nt, w, row_bytes, n, act, out, r0, r1);
        return;
    }
#endif
    if ((variant & kIq256InlineRows) &&
        plain::inline_chunk_type<false>(g, type, nt, w, row_bytes, 0, n, act, out, r0, r1, compact)) return;
    if (compact && plain::compact_chunk_type<false>(g, type, nt, w, row_bytes, 0, n, act, out, r0, r1)) return;
    if (g) plain::dot_type<true>(type, nt, w, row_bytes, n, act, out, r0, r1);
    else plain::dot_type<false>(type, nt, w, row_bytes, n, act, out, r0, r1);
}

void iq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    iq256_gu_rows_v(iq256_variant(), type, blob, gu_row, up_off, n, act, nt, ff, r0, r1);
}

void iq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    iq256_rows_v(iq256_variant(), type, w, row_bytes, n, act, nt, out, r0, r1);
}

void iq256_qwen4_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                      float* const* out, int r0, int r1) {
    if (type == 23 && (n == 2048 || n == 512)) {
        static const bool pair = [] {
            const char* v = std::getenv("STRATA_QWEN4_MTP_IQ4_PAIR");
            return v && std::strcmp(v, "1") == 0;
        }();
        if (pair) switch (nt) {
            case 1: return qwen4_iq4_pairs<1>(w, row_bytes, n / QK_K, act, out, r0, r1);
            case 2: return qwen4_iq4_pairs<2>(w, row_bytes, n / QK_K, act, out, r0, r1);
            case 3: return qwen4_iq4_pairs<3>(w, row_bytes, n / QK_K, act, out, r0, r1);
            case 4: return qwen4_iq4_pairs<4>(w, row_bytes, n / QK_K, act, out, r0, r1);
        }
    }
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_QWEN4_IQ3S_AVX");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (enabled && nt == 1) {
        switch (type) {
            case 18: {
                static const bool vector_signs = [] {
                    const char* v = std::getenv("STRATA_QWEN4_IQ3XXS_SIGNS");
                    return v && std::strcmp(v, "1") == 0;
                }();
                if (vector_signs) return qwen4_iq_rows<118,1>(w, row_bytes, n / QK_K, act, out, r0, r1);
                return qwen4_iq_rows<18,1>(w, row_bytes, n / QK_K, act, out, r0, r1);
            }
            case 21: return qwen4_iq_rows<21,1>(w, row_bytes, n / QK_K, act, out, r0, r1);
            case 23: {
                static const bool vector_scales = [] {
                    const char* v = std::getenv("STRATA_QWEN4_IQ4_VECTOR_SCALES");
                    return v && std::strcmp(v, "1") == 0;
                }();
                if (vector_scales) return qwen4_iq_rows<23,1,true>(w, row_bytes, n / QK_K, act, out, r0, r1);
                return qwen4_iq_rows<23,1>(w, row_bytes, n / QK_K, act, out, r0, r1);
            }
        }
    }
    if (nt >= 2 && nt <= 4) {
        static const bool multi = [] {
            const char* v = std::getenv("STRATA_QWEN4_MTP_AVX_MULTI");
            return v && std::strcmp(v, "1") == 0;
        }();
        static const bool iq3_pair = [] {
            const char* v = std::getenv("STRATA_QWEN4_MTP_IQ3_PAIR");
            return v && std::strcmp(v, "1") == 0;
        }();
        if (iq3_pair) switch (type) {
            case 18: return qwen4_iq_window<118,true>(w, row_bytes, n / QK_K, act, nt, out, r0, r1);
            case 21: return qwen4_iq_window<21,true>(w, row_bytes, n / QK_K, act, nt, out, r0, r1);
        }
        if (multi) switch (type) {
            case 18: return qwen4_iq_window<118>(w, row_bytes, n / QK_K, act, nt, out, r0, r1);
            case 21: return qwen4_iq_window<21>(w, row_bytes, n / QK_K, act, nt, out, r0, r1);
            case 23: return qwen4_iq_window<23,true>(w, row_bytes, n / QK_K, act, nt, out, r0, r1);
        }
    }
    iq256_rows(type, w, row_bytes, n, act, nt, out, r0, r1);
}

void iq4nl256_down_rows_v(int variant, const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
                          float* const* out, int r0, int r1) {
    const block_q8_0* y[8];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_0*) hq[t];
#if STRATA_AVXVNNI
    if (variant & kIq256Vnni) {
        vnni::iq4nl_nt(w, row_bytes, n, y, nt, out, r0, r1);
        return;
    }
#endif
    (void) variant;
    plain::iq4nl_nt(w, row_bytes, n, y, nt, out, r0, r1);
}

void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
                        int r0, int r1) {
    iq4nl256_down_rows_v(vnni_on() ? kIq256Vnni : 0, w, row_bytes, n, hq, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu

// Adapt the row ABI directly to Qwen's existing Q8K activations. No row-by-row
// activation repacking, and no requantization of the source IQ expert weights.
namespace sq::native_iq {
template<int Type> float dot(const void* w, const Q8K* a, int nb) {
    const Q8K* acts[1] = {a};
    float result;
    strata::kernels::cpu::plain::row_dot<Type, 1>((const uint8_t*)w, nb, acts, &result);
    return result;
}
float dot_iq2s(const void* w, const Q8K* a, int nb) { return dot<22>(w, a, nb); }
float dot_iq3s(const void* w, const Q8K* a, int nb) { return dot<21>(w, a, nb); }
float dot_iq4xs(const void* w, const Q8K* a, int nb) { return dot<23>(w, a, nb); }
}
