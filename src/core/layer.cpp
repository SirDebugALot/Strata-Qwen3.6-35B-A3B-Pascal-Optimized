
// src/core/layer.cpp - the GDN layer, composed.  See the header for the operation order and its traps.
#include "strata/core/layer.hpp"
#include "strata/core/qsa_elastic.hpp"
#include "strata/core/native_head.hpp"
#include "strata/runtime/qwen4_ple.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_flash_attn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/prefill/gemm.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <exception>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
namespace strata::core {
namespace { bool g_shared_early = true; bool g_fused_gr = false; bool g_fast_attn = true; bool g_publish_kernel = true; bool g_fused_gdn = true; bool g_fast_select = true; int g_q4k_decode_rows = 0; }
namespace {constexpr int Q8K_BYTES_PER_BLOCK = 292;
constexpr int Q8K_ELEMS_PER_BLOCK = 256;
constexpr float RMS_EPS = 1e-6f;
const std::string EMBEDDING_NAME = "token_embd.weight";
bool qwen4_env_enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "off") != 0;
}
// Keep the dense projections at their full tile width. Only indexer scores
// grow with the context. Halving keeps large tiles even and avoids tiny tails.
constexpr int qsa_score_rows(int rows, int64_t blocks, uint64_t floats) {
    if (blocks <= 0 || rows <= 0) return 0;
    const uint64_t limit = floats / uint64_t(blocks);
    if (!limit) return 0;
    while (uint64_t(rows) > limit) rows = (rows + 1) / 2;
    return rows;
}
static_assert(qsa_score_rows(256, 4097, 1090304) == 256);
static_assert(qsa_score_rows(256, 4289, 1090304) == 128);
static_assert(qsa_score_rows(256, 16385, 1090304) == 64);
static_assert(qsa_score_rows(256, 32769, 1090304) == 32);
static_assert(qsa_score_rows(37, 32769, 1090304) == 19);
static_assert(qsa_score_rows(1, 11, 10) == 0);

bool qwen4_qsa_dynamic_prefill_cap_enabled() {
    const char* value = std::getenv("STRATA_QWEN4_QSA_PREFILL_DYNAMIC_CAP");
    // This changes only the scalar prefill launch grid; the max-context grid remains available with =0.
    return !value || (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
                      std::strcmp(value, "off") != 0);
}
bool qwen4_qsa_batch_prefill_enabled() {
    const char* value = std::getenv("STRATA_QWEN4_QSA_PREFILL_BATCH");
    // The batched identity-prefix path now preserves the indexer state for later sparse rows.
    return !value || (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
                      std::strcmp(value, "off") != 0);
}
bool qwen4_batched_gdn_ab_enabled() {
    const char* value = std::getenv("STRATA_QWEN4_BATCHED_GDN_AB");
    return !value || (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
                      std::strcmp(value, "off") != 0);
}
bool qwen4_gdn_sequence_prefill_enabled() {
    const char* value = std::getenv("STRATA_QWEN4_GDN_SEQUENCE_PREFILL");
    // Keep this in lockstep with qwen4_model.cpp: the sequence path is the
    // default for windowed prefill, and an explicit 0 opts back into the
    // scalar causal recurrence. A mismatched default silently selected a
    // 256-row tile here while still running gdn_layer_impl once per row.
    return !value || std::strcmp(value, "1") == 0;
}
bool qwen4_gdn_chunk32_prefill_enabled() {
    const char* value = std::getenv("STRATA_QWEN4_GDN_CHUNK32");
    return value && std::strcmp(value, "1") == 0;
}
int qwen4_prefill_mmvq_columns(int type) {
    (void)type;
    return 16;
}
int qwen4_prefill_mmvq_count(int first,int tokens,int width) {
    return std::min(width,tokens-first);
}
void qwen4_prefill_quantize(int type,const float* x,void* xq,int n_in,int columns,void* stream) {
    (void)type;
    strata::kernels::native_quantize_q8_1(x,xq,n_in,columns,stream);
}
void qwen4_native_mmvq_prefill(int type,const void* weights,const void* xq,float* y,
                              int n_in,int n_out,int columns,void* stream) {
    strata::kernels::native_mmvq(type,weights,xq,y,n_in,n_out,columns,stream);
}
// qwen4exp.attention.layer_norm_rms_epsilon, used for BOTH norms here
/// A Q8_K buffer needs `n` a multiple of 256 and `n/256` blocks of 292 bytes.
uint64_t q8k_bytes(int64_t n) { return (uint64_t) (n / Q8K_ELEMS_PER_BLOCK) * Q8K_BYTES_PER_BLOCK; }
/// `s_gemv_q8k` takes the canonical-form attributes; a `WeightRef` carries them, and a tensor that is NOT
/// quantized has none.  Returns false and names the tensor rather than building a form out of zeroes - which
/// would decode every code as `0 + bias` and produce a perfectly finite wrong answer.
bool sform_of(const WeightRef& r, strata::kernels::SForm& f, const std::string& name, std::string& err) {    if (!r.quantized()) {        err = name + " is not a quantized tensor, so it has no S-form";        return false;    }    f.code_bits = r.code_bits;    f.code_bias = r.code_bias;    f.group_elems = r.group_elems;    f.codebook = r.codebook_iq4nl ? strata::kernels::Codebook::Iq4Nl : strata::kernels::Codebook::Affine;    f.has_offset = r.has_offset;    f.act_kind = r.act_kind;
// carried, not derived - see the note on `SForm::act_kind`
return true;}
/// The three canonical planes of a quantized tensor, located INSIDE the loaded region.
//
//
// **THIS FUNCTION USED TO RE-DERIVE THE LAYOUT, AND THAT IS HOW A WIDTH BUG SURVIVED A ROUND.**  It computed
/// `n_groups = n_in / group_elems` and then `scales_bytes = n_out * n_groups * sizeof(float)` - 4 bytes per
/// scale for every tensor.  90 of the 303 quantized tensors hold fp16 scales in the pack (all 58 Q2_0 expert
/// tensors, plus Q4_0, Q5_0, Q8_0 and IQ4_NL), so for those the computed plane was TWICE the real one and the
/// three planes did not add up to the tensor.  The first diagnosis was "the manifest's `group_elems` must be
/// wrong, the real group is 64"; it is not, and an audit of all 303 tensors against `scales_fp16` found zero
/// inconsistencies.  **The unexamined input was the scale WIDTH, not the group COUNT.**
//
//
// The loader now widens fp16 scales to f32 on the way into the arena and records the resulting plane sizes in
/// the `WeightRef`, so this function has nothing left to derive - it reads what was loaded.  The redundancy is
/// deliberate: the sizes come from ONE place (the index, checked against the manifest by `pack_index.py` and
/// against the span by the loader), and this function only checks that they describe the tensor it was given.
//
//
// **THE PLANE KEY IS `offsets`, NOT `mins`, AND THAT COST 136 MiB.**  `tools/pack_index.py` and
/// `tools/pack_budget.py` both looked for `mins` and both therefore omitted the offset plane of 54 Q4_K/Q5_K
/// tensors - so the arena was sized without it AND the bytes were never copied.  Two tools agreeing is only
/// evidence when they do not share the assumption that is wrong.  This function refuses rather than guessing,
/// which is what caught it.
struct Planes {    const uint8_t* codes = nullptr;    const float* scales = nullptr;    const float* offset = nullptr;
///< null when the form has none
};
bool plane_ptrs(const WeightRef& r, const std::string& name, Planes& out, std::string& err) {
// A native GGUF projection has no canonical code/scale planes. Its actual
// type, device pointer and scratch are checked by gemv_quantized below.
if (r.native_data) {
    if (!r.native_q8_1 || !r.quantized()) { err = name + ": invalid native projection"; return false; }
    out = {};
    return true;
}
// S2, S4 AND S8 ALL SPLIT THE SAME WAY.  The plane LOCATION does not depend on the code width - the three
// sizes come from the index and are checked against the tensor below - so the guard is here to catch a
// tensor that is not quantized at all, not to pick a decoder.  WHICH KERNEL reads the planes is the
// caller's choice and the two differ: an S2 tensor's activation contract is Q8_0 (`s2_gemv_q8`) while a
// K-quant's is Q8_K (`s_gemv_q8k`).  This used to accept only 4 and 8, which refused `attn_q` - a Q2_0
// tensor and the reason the QSA layer could not be composed at all.
if (r.code_bits != 2 && r.code_bits != 4 && r.code_bits != 8) {        err = name + ": code_bits " + std::to_string(r.code_bits) + " is not an S2/S4/S8 form";        return false;    }    const uint64_t end = r.codes_bytes + r.scales_bytes + r.offset_bytes;    if (r.codes_bytes == 0 || r.scales_bytes == 0 || end != r.bytes) {        char buf[320];        std::snprintf(buf, sizeof buf,                      "%s: the planes add up to %llu B but the tensor is %llu B (codes %llu, scales %llu, "                      "offsets %llu) - what the loader recorded is not the layout that was loaded",                      name.c_str(), (unsigned long long) end, (unsigned long long) r.bytes,                      (unsigned long long) r.codes_bytes, (unsigned long long) r.scales_bytes,                      (unsigned long long) r.offset_bytes);        err = buf;        return false;    }    if (r.has_offset != (r.offset_bytes != 0)) {        err = name + ": has_offset is " + std::to_string(r.has_offset ? 1 : 0) + " but the offset plane is " +              std::to_string(r.offset_bytes) + " B";        return false;    }    const uint8_t* base = (const uint8_t*) r.data;    out.codes = base;    out.scales = (const float*) (base + r.codes_bytes);    out.offset = r.offset_bytes ? (const float*) (base + r.codes_bytes + r.scales_bytes) : nullptr;    return true;}
constexpr int TPR = 32;
bool native_bf16_projections = false;
bool native_flash_attn_short = false;

void project_bf16(const float* x, const uint16_t* x_bf16, const uint16_t* weights, float* out,
                  int64_t n_in, int64_t n_out, bool split, void* stream) {
    using namespace strata::kernels;
    if (native_bf16_projections) bf16_gemv_fp32_mmvf(x, weights, out, n_in, n_out, stream);
    else if (split) bf16_gemv_split(x_bf16, weights, out, n_in, n_out, TPR, stream);
    else bf16_gemv(x_bf16, weights, out, n_in, n_out, stream);
}
///< threads per row for the row-split GEMVs.
/// **MEASURED, NOT ASSUMED, AND 64 IS NOT BETTER.**  `dense_pass.exe` drives the same split kernels at
/// threads_per_row 64 and reports 248.5 GB/s, so matching it looked like free performance.  It is not:
/// TPR=64 gives 11.75 tok/s against 32's 11.99 with experts, and 20.19 against 20.26 without - identical
/// inside noise and marginally worse on both.  That is also what the stage table predicts, because the GEMVs
/// are only ~16% of a token, so a few percent there cannot move the total.  Kept at 32; the sweep that would
/// actually settle it is per-tensor, not global, and belongs with the fusion work rather than before it.
///< threads per row for the row-split GEMVs
/// Writes the sequence number into MAPPED PINNED memory.  A KERNEL, not cudaEventRecord - round 199 found
/// that an event record inside a capture is silently dropped, while this is captured normally and the host can
/// read its result MID-GRAPH.  One thread: it is a store.
// (the ring kernel lives in src/kernels/cuda/elementwise.cu; this file is HOST code)
/// WHICH ACTIVATION A QUANTIZED WEIGHT WANTS, AND IT IS A PROPERTY OF THE **TENSOR**, NOT OF ITS ROLE.
//
//
// Rounds 205-215 ran `gdn_layer` and `qsa_layer` on the assumption that a name implies a family: `attn_qkv` is
/// a K-quant, `attn_q` is Q2_0, and so on.  **The pack does not work that way.**  The same name is quantized
/// per LAYER, and the spread is wide:
//
//
//     attn_qkv     IQ4_XS x13, Q3_K x18, Q2_0 x1,  Q4_K x4      (36 GDN layers)
///     attn_gate    Q3_K x25,  IQ4_XS x4, Q4_K x3,  Q2_0 x4
///     attn_q       Q3_K x6,   IQ4_XS x4, Q2_0 x2                (12 QSA layers)
//
//
// `docs/activation-contract.md` fixes the rule per TYPE, and it is short:
//
//
//     code_bits == 2           ->  Q8_0,  via `quantize_q8_0` + `s2_gemv_q8`
///     anything else quantized  ->  Q8_K,  via `quantize_q8_K` + `s_gemv_q8k_split`
//
//
// Getting it wrong is worth 0.6-1.4% on the GEMV - a plausible vector, not a broken one - which is exactly
/// what Gate C1 exists to find and what nothing before C1 would have.  `s_gemv_q8k`'s own guard is what caught
/// it here (`code_bits 2 has no Q8_K contract`).
//
//
// `x80` and `xq8k` are the two quantized images of the SAME activation; a caller produces both once and this
/// picks.  Producing only the one it thinks it needs is how the assumption gets baked in again.
bool gemv_quantized(const WeightRef& w, const Planes& p, const strata::kernels::SForm& f, const uint8_t* x80, const uint8_t* xq8k,                    float* y, int64_t n_in, int64_t n_out, const std::string& name, void* stream,                    std::string& err, const float* x_f32 = nullptr, bool x_q8_1_ready = false) {
    using namespace strata::kernels;
    if (w.native_data) {
        if (!x_f32 || !w.native_q8_1 || !stream || n_in != w.ne0 || n_out != w.ne1) {
            err = name + ": native projection requires matching FP32 input and session scratch";
            return false;
        }
        try {
            // Plan v0.3 P3: a caller whose previous native projection quantized the SAME x into the shared
            // scratch, with no native projection in between, passes x_q8_1_ready and the quantize is skipped.
            if (!x_q8_1_ready) native_quantize_q8_1(x_f32, w.native_q8_1, (int) n_in, 1, stream);
            if (g_q4k_decode_rows != 0 && w.native_type == 12 && n_in == 2048 && n_out == 8192 &&
                name.find("attn_qkv.weight") != std::string::npos) {
                native_q4_k_mmvq_rows(w.native_data, w.native_q8_1, y,
                                      (int) n_in, (int) n_out, g_q4k_decode_rows, stream);
            } else {
                native_mmvq(w.native_type, w.native_data, w.native_q8_1, y,
                            (int) n_in, (int) n_out, 1, stream);
            }
        } catch (const std::exception& error) {
            err = name + ": " + error.what();
            return false;
        }
        return true;
    }
    if ((w.code_bits == 2 || !w.wants_q8k()) ? !x80 : !xq8k) {
        err = name + ": missing canonical quantized activation";
        return false;
    }
    if (w.code_bits == 2) {
// S2 carries no offset plane and no SForm: its attributes are fixed (2 bits, group 64, bias -1), which
// is why `s2_gemv_q8` takes neither.
if (w.has_offset || p.offset != nullptr) {            err = name + ": an S2 form must have no offset plane";            return false;        }        if (w.group_elems != 64 || w.code_bias != -1) {            err = name + ": an S2 form must be group 64 with bias -1, this one is group " +                  std::to_string(w.group_elems) + " with bias " + std::to_string(w.code_bias);            return false;        }        s2_gemv_q8(x80, p.codes, p.scales, y, n_in, n_out, TPR, stream);        return true;    }
// **A LEGACY 4/8-BIT FORM WANTS Q8_0, NOT Q8_K, AND `code_bits` CANNOT TELL YOU WHICH.**  This used to be
// `code_bits == 2 ? Q8_0 : Q8_K`, which is CORRECT ONLY BY LUCK: every legacy tensor in this pack apart
// from `ffn_down_shexp` is Q2_0, whose attributes happen to be S2's.  Q5_0 and Q5_K are both 8-bit with
// bias -16 and differ only in `has_offset`; IQ4_NL and IQ4_XS differ in NOTHING the S-form carries.  The
// kind therefore comes from the manifest's `source_type`, through the index (LEDGER L54/L55).
if (!w.wants_q8k()) {        s_gemv_q8_0_split(x80, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);        return true;    }    s_gemv_q8k_split(xq8k, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);    return true;}}
// namespace
void layer_set_native_bf16(bool enabled) { native_bf16_projections = enabled; }
void layer_set_native_flash_attn_short(bool enabled) { native_flash_attn_short = enabled; }
namespace { bool g_kv_int8 = false, g_kv_q4 = false, g_kv_hybrid = false; }
void qsa_set_kv_int8(bool enabled) { g_kv_int8 = enabled; }
bool qsa_kv_int8() { return g_kv_int8; }
void qsa_set_kv_q4(bool enabled) { g_kv_q4 = enabled; }
bool qsa_kv_q4() { return g_kv_q4; }
void qsa_set_kv_hybrid(bool enabled) { g_kv_hybrid = enabled; }
bool qsa_kv_hybrid() { return g_kv_hybrid; }
uint64_t gdn_buffers_bytes(const ModelGeometry& g) {    const int64_t C = g.ssm_conv_channels;    const int64_t V = g.ssm_value_dim;    const uint64_t parts[] = {        q8k_bytes(g.n_embd),
// x_q8k
(uint64_t) (g.n_embd / 32) * 34,
// x_q8_0
(uint64_t) g.n_embd * 2,
// x_bf16
(uint64_t) C * 4,
// qkv
(uint64_t) C * 4,
// conv_out
(uint64_t) C * 4,
// h
(uint64_t) g.ssm_v_heads * 4,
// alpha
(uint64_t) g.ssm_v_heads * 4,
// beta
(uint64_t) g.ssm_v_heads * 4,
// gate
(uint64_t) g.ssm_v_heads * g.ssm_state_size * 4,
// o
(uint64_t) V * 4,
// z
(uint64_t) V * 4,
// y
q8k_bytes(V),
// y_q8k
(uint64_t) (V / 32) * 34,
// y_q8_0
(uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * 4,
// state
(uint64_t) C * (g.ssm_d_conv - 1) * 4,
// conv_state
};    uint64_t total = 0;    for (uint64_t v : parts) total += (v + 15) & ~(uint64_t) 15;    return total;}
uint64_t gdn_buffers_init(const ModelGeometry& g, void* base, GdnBuffers& b) {    const int64_t C = g.ssm_conv_channels;    const int64_t V = g.ssm_value_dim;    const uint64_t parts[] = {        q8k_bytes(g.n_embd), (uint64_t) (g.n_embd / 32) * 34, (uint64_t) g.n_embd * 2, (uint64_t) C * 4,        (uint64_t) C * 4, (uint64_t) C * 4,        (uint64_t) g.ssm_v_heads * 4, (uint64_t) g.ssm_v_heads * 4, (uint64_t) g.ssm_v_heads * 4,        (uint64_t) g.ssm_v_heads * g.ssm_state_size * 4, (uint64_t) V * 4, (uint64_t) V * 4, q8k_bytes(V),        (uint64_t) (V / 32) * 34,        (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * 4, (uint64_t) C * (g.ssm_d_conv - 1) * 4,    };    uint8_t* p = (uint8_t*) base;    void* ptr[16];    uint64_t total = 0;    for (int i = 0; i < 16; ++i) {        ptr[i] = p;        const uint64_t al = (parts[i] + 15) & ~(uint64_t) 15;        p += al;        total += al;    }    b.x_q8k = (uint8_t*) ptr[0];    b.x_q8_0 = (uint8_t*) ptr[1];    b.x_bf16 = (uint16_t*) ptr[2];    b.qkv = (float*) ptr[3];    b.conv_out = (float*) ptr[4];    b.h = (float*) ptr[5];    b.alpha = (float*) ptr[6];    b.beta = (float*) ptr[7];    b.gate = (float*) ptr[8];    b.o = (float*) ptr[9];    b.z = (float*) ptr[10];    b.y = (float*) ptr[11];    b.y_q8k = (uint8_t*) ptr[12];    b.y_q8_0 = (uint8_t*) ptr[13];    b.state = (float*) ptr[14];    b.conv_state = (float*) ptr[15];    return total;}
uint64_t gdn_prefill_buffers_bytes(const ModelGeometry& g, int capacity) {
    if (capacity < 1 || capacity > kGdnPrefillTileMax) return 0;
    const uint64_t parts[] = {(uint64_t)capacity*g.n_embd*4,
        (uint64_t)capacity*g.ssm_conv_channels*4, (uint64_t)capacity*g.ssm_value_dim*4,
        (uint64_t)capacity*g.ssm_value_dim*4, (uint64_t)capacity*g.n_embd*4,
        (uint64_t)capacity*g.ssm_v_heads*4, (uint64_t)capacity*g.ssm_v_heads*4};
    uint64_t total=0; for (uint64_t n:parts) total+=(n+15)&~uint64_t(15);
    if (qwen4_gdn_chunk32_prefill_enabled()) {
        const uint64_t chunks=(uint64_t(capacity)+31)/32;
        total+=(uint64_t(capacity)*g.ssm_v_heads*4+15)&~uint64_t(15);
        total+=2*((chunks*g.ssm_v_heads*32*32*4+15)&~uint64_t(15));
    }
    return total;
}
uint64_t gdn_prefill_buffers_init(const ModelGeometry& g, int capacity, void* base, GdnPrefillBuffers& b) {
    const uint64_t need=gdn_prefill_buffers_bytes(g,capacity); if (!need || !base) return 0;
    uint8_t* p=static_cast<uint8_t*>(base);
    b.mixed=reinterpret_cast<float*>(p); p+=(uint64_t(capacity)*g.n_embd*4+15)&~uint64_t(15);
    b.qkv=reinterpret_cast<float*>(p); p+=(uint64_t(capacity)*g.ssm_conv_channels*4+15)&~uint64_t(15);
    b.z=reinterpret_cast<float*>(p); p+=(uint64_t(capacity)*g.ssm_value_dim*4+15)&~uint64_t(15);
    b.y=reinterpret_cast<float*>(p); p+=(uint64_t(capacity)*g.ssm_value_dim*4+15)&~uint64_t(15);
    b.out=reinterpret_cast<float*>(p); p+=(uint64_t(capacity)*g.n_embd*4+15)&~uint64_t(15);
    b.alpha=reinterpret_cast<float*>(p); p+=(uint64_t(capacity)*g.ssm_v_heads*4+15)&~uint64_t(15);
    b.beta=reinterpret_cast<float*>(p); p+=(uint64_t(capacity)*g.ssm_v_heads*4+15)&~uint64_t(15);
    b.chunk_gcum=b.chunk_a=b.chunk_p=nullptr;
    if (qwen4_gdn_chunk32_prefill_enabled()) {
        const uint64_t chunks=(uint64_t(capacity)+31)/32;
        b.chunk_gcum=reinterpret_cast<float*>(p); p+=(uint64_t(capacity)*g.ssm_v_heads*4+15)&~uint64_t(15);
        b.chunk_a=reinterpret_cast<float*>(p); p+=(chunks*g.ssm_v_heads*32*32*4+15)&~uint64_t(15);
        b.chunk_p=reinterpret_cast<float*>(p);
    }
    b.capacity=capacity; return need;
}
void gdn_buffers_zero_state(const GdnBuffers& b, const ModelGeometry& g, void* stream) {    const uint64_t st = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * sizeof(float);    const uint64_t cs = (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * sizeof(float);    cudaMemsetAsync(b.state, 0, st, (cudaStream_t) stream);    cudaMemsetAsync(b.conv_state, 0, cs, (cudaStream_t) stream);}
// Forward-declared because `gdn_layer` and `qsa_layer` are both defined above the timer's own definition, and
// the sub-stage marks live inside them.
static void st_begin(int64_t layer, int slot, void* stream);
static void st_end(int64_t layer, int slot, void* stream);
static bool gdn_layer_impl(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const GdnBuffers& b,
                           const float* mixed, float* out, void* stream, std::string& err,
                           const float* pre_qkv, const float* pre_z, float* capture_y,
                           float* pre_alpha, float* pre_beta) {    const LayerView v(tables, layer);    const int64_t C = g.ssm_conv_channels;
const float* z_input = pre_z ? pre_z : b.z;
// ---- resolve.  Every one of these was shape-checked by `check_layer` at load time, so a miss here is a
//      NAME problem and not a geometry one, and the message says which name.
const WeightRef* w_qkv = v.get("attn_qkv.weight");    const WeightRef* w_gate = v.get("attn_gate.weight");    const WeightRef* w_out = v.get("ssm_out.weight");    const WeightRef* w_alpha = v.get("ssm_alpha.weight");    const WeightRef* w_beta = v.get("ssm_beta.weight");    const WeightRef* w_conv = v.get("ssm_conv1d.weight");    const WeightRef* w_norm = v.get("ssm_norm.weight");    const WeightRef* w_dt = v.get("ssm_dt.bias");    const WeightRef* w_a = v.get("ssm_a");    const char* missing = !w_qkv ? "attn_qkv.weight" : !w_gate ? "attn_gate.weight"                          : !w_out ? "ssm_out.weight" : !w_alpha ? "ssm_alpha.weight"                          : !w_beta ? "ssm_beta.weight" : !w_conv ? "ssm_conv1d.weight"                          : !w_norm ? "ssm_norm.weight" : !w_dt ? "ssm_dt.bias"                          : !w_a ? "ssm_a" : nullptr;    if (missing) { err = v.name(missing) + " is missing"; return false; }
// The conv kernel and the two norms are F32 source types, and the loader copied them verbatim - so their
// device bytes ARE f32 and can be handed straight to the kernels that want `const float*`.
const float* conv_kernel = (const float*) w_conv->data;    const float* ssm_norm = (const float*) w_norm->data;    const float* dt = (const float*) w_dt->data;    const float* ssm_a = (const float*) w_a->data;    strata::kernels::SForm f_qkv, f_gate, f_out;    if (!sform_of(*w_qkv, f_qkv, v.name("attn_qkv.weight"), err)) return false;    if (!sform_of(*w_gate, f_gate, v.name("attn_gate.weight"), err)) return false;    if (!sform_of(*w_out, f_out, v.name("ssm_out.weight"), err)) return false;    Planes p_qkv, p_gate, p_out;    if (!plane_ptrs(*w_qkv, v.name("attn_qkv.weight"), p_qkv, err)) return false;    if (!plane_ptrs(*w_gate, v.name("attn_gate.weight"), p_gate, err)) return false;    if (!plane_ptrs(*w_out, v.name("ssm_out.weight"), p_out, err)) return false;    using namespace strata::kernels;    cudaStream_t st = (cudaStream_t) stream;
float* alpha_values = pre_alpha ? pre_alpha : b.alpha;
float* beta_values = pre_beta ? pre_beta : b.beta;
// ---- 1. the activation, in EVERY format a weight on this layer might ask for.  BOTH quantized images are
//         produced, because which one is wanted is a property of the TENSOR and the pack mixes them by
//         layer - producing only the "right" one is how the per-role assumption gets baked back in.
st_begin(layer, 8, stream);
    // Plan v0.3 P3: the canonical activation images only when a canonical projection reads them.
    if (!w_qkv->native_data || !w_gate->native_data) {
        quantize_q8_K(mixed, b.x_q8k, g.n_embd, stream);
        quantize_q8_0(mixed, b.x_q8_0, g.n_embd, stream);
    }
    st_end(layer, 8, stream);
// ---- 2. qkv = wqkv @ x, with the activation THIS layer's `attn_qkv` asks for
st_begin(layer, 9, stream);    if (!pre_qkv && !gemv_quantized(*w_qkv, p_qkv, f_qkv, b.x_q8_0, b.x_q8k, b.qkv, g.n_embd, C,                        v.name("attn_qkv.weight"), stream, err, mixed)) return false;    st_end(layer, 9, stream);
const float* qkv_input = pre_qkv ? pre_qkv : b.qkv;
// ---- 3. conv, then SiLU on the WHOLE conv output - before the q|k|v split, which is what
//         `ref/gdn.py` L262 says and what makes the split a reshape rather than a copy.
st_begin(layer, 10, stream);
// Plan v0.3 P3: under the native contract, conv + SiLU + both L2 norms are one kernel, and alpha/beta with their
// epilogues another (`fused_gdn.hpp`).
const bool fused_pre = g_fused_gdn && native_gdn_enabled() && native_bf16_projections && g.ssm_d_conv == 4 &&
                       g.ssm_state_size == 128;
const bool direct_conv=!native_gdn_enabled() && C==8192 && g.ssm_d_conv==4 &&
    g.ssm_state_size==128 && g.ssm_k_heads==16 && g.ssm_v_heads==32 &&
    qwen4_env_enabled("STRATA_QWEN4_CONV_NORM_DECODE");
if (fused_pre) {
    fused_gdn_conv_l2(b.conv_state, qkv_input, conv_kernel, b.h, (int) C, (int) (2 * g.ssm_k_heads), RMS_EPS, stream);
} else
try {
    if(direct_conv)
        qwen4_conv_norm(b.conv_state,qkv_input,b.h,conv_kernel,1,nullptr,RMS_EPS,
                        1.0f/std::sqrt(float(g.ssm_state_size)),stream);
    else if (native_gdn_enabled()) native_gdn_conv_silu(b.conv_state, qkv_input, conv_kernel, b.conv_out, b.h, C, g.ssm_d_conv, stream);
    else {
        gdn_conv_step(b.conv_state, qkv_input, conv_kernel, b.conv_out, C, g.ssm_d_conv, stream);
        cudaMemcpyAsync(b.h, b.conv_out, (size_t) C * 4, cudaMemcpyDeviceToDevice, st);
        silu_inplace(b.h, C, stream);
    }
} catch (const std::exception& error) { err = v.name("gdn_conv_silu") + ": " + error.what(); return false; }
st_end(layer, 10, stream);
// ---- 4. q,k = l2_norm; v is NOT normalised.  The three views are contiguous runs of the same buffer:
//         q at [0, 2048), k at [2048, 4096), v at [4096, 10240), each 128-wide heads.    const
st_begin(layer, 11, stream);    int64_t qk = g.ssm_state_size * g.ssm_k_heads;
if (!fused_pre && !direct_conv) try {
    if (native_gdn_enabled()) {
        native_gdn_l2_norm(b.h, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
        native_gdn_l2_norm(b.h + qk, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
    } else {
        gdn_l2_norm(b.h, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
        gdn_l2_norm(b.h + qk, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
    }
} catch (const std::exception& error) { err = v.name("gdn_l2_norm") + ": " + error.what(); return false; }
// The recurrence needs another 1/sqrt(S) beyond Q/K normalization. The legacy
// recurrence consumes prescaled Q; pinned CUDA applies it after the readout dot.
// Keep the scale at that backend-specific boundary to preserve rounding order.
if (!native_gdn_enabled() && !direct_conv) scale_inplace(b.h, qk, 1.0f / std::sqrt((float) g.ssm_state_size), stream);
st_end(layer, 11, stream);
// ---- 5. beta and the gate. The weights are BF16. Native single-token CUDA MMVF
//         consumes F32 activations; the legacy path rounds them to BF16 first.
//
//         THE ROW-SPLIT FORM, and here the case is stronger than the router's: `ssm_v_heads` is **48**, so
//         the plain one-thread-per-row form puts 48 threads on a 48-SM GPU and each walks 2,560 elements
//         alone.  Measured 0.1072 ms each, against 0.0277 for the split - and there are two of them, in all
//         36 GDN layers.
st_begin(layer, 12, stream);
const bool decode_ab = native_bf16_projections && !native_gdn_enabled() && !pre_alpha && !pre_beta &&
    g.n_embd==2048 && g.ssm_v_heads==32 && qwen4_env_enabled("STRATA_QWEN4_DECODE_AB");
if (decode_ab) {
    // Keep the MMVF dot order, then use the standard-math GDN kernel
    // for sigmoid and softplus. The BF16 CUDA file uses fast math.
    bf16_gemv_qwen4_gate_pair(mixed, static_cast<const uint16_t*>(w_alpha->data),
        static_cast<const uint16_t*>(w_beta->data), b.gate, b.beta, 1, stream);
    gdn_gate_beta_sequence(b.gate,b.beta,dt,ssm_a,1,32,stream);
} else if (fused_pre) {
        fused_gdn_ab(mixed, (const uint16_t*) w_alpha->data, (const uint16_t*) w_beta->data, dt, ssm_a, b.gate, b.beta,
                     (int) g.n_embd, (int) g.ssm_v_heads, stream);
    } else {
    if (!native_bf16_projections) f32_to_bf16_bulk(mixed, b.x_bf16, g.n_embd, stream);
    if (!pre_alpha || !pre_beta) {
        project_bf16(mixed, b.x_bf16, (const uint16_t*) w_alpha->data, b.alpha, g.n_embd, g.ssm_v_heads, true, stream);
        project_bf16(mixed, b.x_bf16, (const uint16_t*) w_beta->data, b.beta, g.n_embd, g.ssm_v_heads, true, stream);
    }
    }
    if (!fused_pre && !decode_ab) try {
        if (native_gdn_enabled()) {
            native_gdn_beta_gate(beta_values, g.ssm_v_heads, stream);
            native_gdn_gate(alpha_values, dt, ssm_a, b.gate, g.ssm_v_heads, stream);
        } else {
            gdn_beta_gate(beta_values, g.ssm_v_heads, stream);
            gdn_gate(alpha_values, dt, ssm_a, b.gate, 1, g.ssm_v_heads, stream);
        }
    } catch (const std::exception& error) { err = v.name("gdn_gate") + ": " + error.what(); return false; }
    st_end(layer, 12, stream); st_begin(layer, 13, stream);
    GdnShapes gs{g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads};
    // Plan v0.3 P3: with the native contract the step and the output norm are one kernel (after the z GEMV).
    const bool fused_gdn = g_fused_gdn && native_gdn_enabled() && g.ssm_state_size == 128;
    if (!fused_gdn) try {
        if (native_gdn_enabled()) native_gdn_step(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, beta_values, b.o, gs, stream);
        else gdn_step(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, beta_values, b.o, gs, stream);
    } catch (const std::exception& error) {
        err = v.name("gdn_step") + ": " + error.what();
        return false;
    }
    st_end(layer, 13, stream); st_begin(layer, 14, stream);
// ---- 6. the recurrence.  q and k are the (16, 128) views; v is the (48, 128) view.  The stage marks for
// it live at the end of the alpha/beta/gate line above, because the gate and the step are one sequence.
// ---- 7. z, then y = rms_norm(o) * ssm_norm * sigmoid(z).  SIGMOID, not SiLU.
// qkv's native quantize of `mixed` is still in the shared q8_1 scratch: nothing native ran in between.
if (!pre_z && !gemv_quantized(*w_gate, p_gate, f_gate, b.x_q8_0, b.x_q8k, b.z, g.n_embd, g.ssm_value_dim, v.name("attn_gate.weight"), stream, err, mixed,
                    w_qkv->native_data != nullptr && w_gate->native_data != nullptr)) return false;
try {
    if (fused_gdn) fused_gdn_step_norm(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, beta_values, z_input, ssm_norm, RMS_EPS, b.y,
                                       (int) g.ssm_k_heads, (int) g.ssm_v_heads, stream);
    else if (native_gdn_enabled()) native_gdn_out_norm(b.o, z_input, ssm_norm, b.y, g.ssm_v_heads, g.ssm_state_size, RMS_EPS, stream);
    else gdn_out_norm(b.o, z_input, ssm_norm, b.y, g.ssm_v_heads, g.ssm_state_size, RMS_EPS, stream);
} catch (const std::exception& error) { err = v.name("gdn_out_norm") + ": " + error.what(); return false; }
st_end(layer, 14, stream);
// ---- 8. out = ssm_out @ y, whose activation is whatever THIS layer's `ssm_out` asks for
st_begin(layer, 15, stream);
if (capture_y) {
    if (capture_y != b.y)
        cudaMemcpyAsync(capture_y, b.y, (size_t) g.ssm_value_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
    st_end(layer, 15, stream);
    return true;
}
    if (!w_out->native_data) {
        quantize_q8_K(b.y, b.y_q8k, g.ssm_value_dim, stream);
        quantize_q8_0(b.y, b.y_q8_0, g.ssm_value_dim, stream);
    }    if (!gemv_quantized(*w_out, p_out, f_out, b.y_q8_0, b.y_q8k, out, g.ssm_value_dim, g.n_embd,                        v.name("ssm_out.weight"), stream, err, b.y)) return false;    st_end(layer, 15, stream);    return true;}
bool gdn_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const GdnBuffers& b,
               const float* mixed, float* out, void* stream, std::string& err) {
    return gdn_layer_impl(tables,g,layer,b,mixed,out,stream,err,nullptr,nullptr,nullptr,nullptr,nullptr);
}

uint64_t gdn_verify_bytes(int tokens) {
    if (tokens < 2 || tokens > 4) return 0;
    return size_t(tokens) * (8192 + 4096) * sizeof(float) + strata::kernels::native_q8_1_bytes(2048, tokens);
}

// Reuse the eight 2048-float expert slots per row on the verification stream.
// The first 12288*T floats hold GDN [QKV | Z] or QSA [Q | K | V | spare].
// The last 4096*T hold Q8_1 inputs, then the gated mixer results in FP32.
// Once all causal rows are complete the first region is free for Q8_1 and out.
uint64_t verify_mixer_bytes(int tokens) {
    return tokens >= 2 && tokens <= 4 ? size_t(tokens) * 16384 * sizeof(float) : 0;
}

static float* verify_gated(void* scratch, int tokens) {
    return static_cast<float*>(scratch) + 12288 * tokens;
}

static bool verify_weight(const WeightRef* w, int type, int in, int out) {
    return w && w->native_data && w->native_type == type && w->ne0 == in && w->ne1 == out;
}

static void verify_quantize_inputs(const BlockBuffers* bb, int tokens, void* scratch, void* stream) {
    using namespace strata::kernels;
    auto* xq = reinterpret_cast<uint8_t*>(verify_gated(scratch, tokens));
    const size_t stride = native_q8_1_bytes(2048);
    for (int t = 0; t < tokens; ++t)
        native_quantize_q8_1(bb[t].mixed, xq + t * stride, 2048, 1, stream);
}

bool gdn_verify_eligible(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int tokens) {
    if (tokens < 2 || tokens > 4 || g_fused_gr || !strata::kernels::native_mmvq_multi_exact() ||
        g.n_embd != 2048 || g.ssm_conv_channels != 8192 || g.ssm_value_dim != 4096 ||
        layer < 0 || layer >= g.n_layers || is_qsa_layer(g, layer)) return false;
    const LayerView v(tables, layer);
    // Match the UD-IQ3_S projection pair. Other formats keep their scalar decode policy.
    return verify_weight(v.get("attn_qkv.weight"), 13, 2048, 8192) &&
           verify_weight(v.get("attn_gate.weight"), 13, 2048, 4096);
}

bool gdn_verify_output_eligible(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int tokens) {
    return gdn_verify_eligible(tables, g, layer, tokens) &&
           verify_weight(LayerView(tables, layer).get("ssm_out.weight"), 13, 4096, 2048);
}

bool gdn_verify_project(const WeightTable& tables, const ModelGeometry& g, int64_t layer,
                        const BlockBuffers* bb, int tokens, void* scratch, void* stream, std::string& err) {
    using namespace strata::kernels;
    if (!bb || !scratch || !gdn_verify_eligible(tables, g, layer, tokens)) {
        err = "gdn_verify_project: missing buffers or unsupported projection pair";
        return false;
    }
    const LayerView v(tables, layer);
    const auto* qkv = v.get("attn_qkv.weight");
    const auto* gate = v.get("attn_gate.weight");
    auto* qkv_out = static_cast<float*>(scratch);
    auto* z = qkv_out + tokens * g.ssm_conv_channels;
    auto* xq = reinterpret_cast<uint8_t*>(z + tokens * g.ssm_value_dim);
    try {
        // The HC outputs live in distinct row slabs. Quantize directly into one
        // contiguous Q8_1 tile and feed both projections from the same tile.
        verify_quantize_inputs(bb, tokens, scratch, stream);
        native_mmvq(qkv->native_type, qkv->native_data, xq, qkv_out, 2048, 8192, tokens, stream);
        native_mmvq(gate->native_type, gate->native_data, xq, z, 2048, 4096, tokens, stream);
    } catch (const std::exception& e) {
        err = std::string("gdn_verify_project: ") + e.what();
        return false;
    }
    return true;
}

bool gdn_verify_scan(const WeightTable& tables,const ModelGeometry& g,int64_t layer,
                     const GdnBuffers& gb,const BlockBuffers* bb,int tokens,void* scratch,
                     float* first_snapshot,void* stream,std::string& err,
                     float* second_journal,float* third_journal) {
    using namespace strata::kernels;
    err.clear();
    if(!bb || !scratch || !stream || !gb.state || !gb.conv_state || !gb.qkv || !gb.h ||
       gb.conv_out!=gb.qkv+8192 || !native_bf16_projections || native_gdn_enabled() ||
       g.ssm_state_size!=128 || g.ssm_k_heads!=16 || g.ssm_v_heads!=32 || g.ssm_d_conv!=4 ||
       !gdn_verify_output_eligible(tables,g,layer,tokens) ||
       !qwen4_env_enabled("STRATA_QWEN4_CONV_NORM_DECODE") ||
       !qwen4_env_enabled("STRATA_QWEN4_DECODE_AB")) return false;
    const LayerView v(tables,layer);
    const auto* alpha=v.get("ssm_alpha.weight");
    const auto* beta=v.get("ssm_beta.weight");
    const auto* conv=v.get("ssm_conv1d.weight");
    const auto* dt=v.get("ssm_dt.bias");
    const auto* ssm_a=v.get("ssm_a");
    const auto* norm=v.get("ssm_norm.weight");
    if(!alpha || !alpha->data || !beta || !beta->data || !conv || !conv->data ||
       !dt || !dt->data || !ssm_a || !ssm_a->data || !norm || !norm->data) return false;
    auto* qkv=static_cast<float*>(scratch);
    const auto* z=qkv+8192*tokens;
    auto* y=verify_gated(scratch,tokens);
    // The scalar GDN buffers for QKV + conv_out are consecutive and idle
    // after verification projected all inputs into the expert arena. They
    // fit four 4096-float output rows. h holds the two small gate arrays.
    auto* o=gb.qkv;
    auto* decay=gb.h;
    auto* betas=decay+32*tokens;
    try {
        // The gate-pair kernel expects token-major input. Group the mixed
        // rows in the still unused gated-output span, then overwrite with Y.
        for(int t=0;t<tokens;++t) {
            const auto e=cudaMemcpyAsync(y+2048*t,bb[t].mixed,2048*sizeof(float),
                                         cudaMemcpyDeviceToDevice,static_cast<cudaStream_t>(stream));
            if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        }
        bf16_gemv_qwen4_gate_pair(y,static_cast<const uint16_t*>(alpha->data),
            static_cast<const uint16_t*>(beta->data),decay,betas,tokens,stream);
        gdn_gate_beta_sequence(decay,betas,static_cast<const float*>(dt->data),
            static_cast<const float*>(ssm_a->data),tokens,32,stream,true);
        qwen4_gdn_verify_sequence(gb.state,gb.conv_state,qkv,static_cast<const float*>(conv->data),
            decay,betas,o,first_snapshot,tokens,RMS_EPS,1.0f/std::sqrt(128.f),stream,
            second_journal,third_journal);
        gdn_out_norm_sequence(o,z,static_cast<const float*>(norm->data),y,tokens,32,128,RMS_EPS,stream);
    } catch(const std::exception& e) {
        err=std::string("gdn_verify_scan: ")+e.what();
        return false;
    }
    return true;
}

bool gdn_verify_row(const WeightTable& tables, const ModelGeometry& g, int64_t layer,
                    const GdnBuffers& gb, const BlockBuffers& bb, int row, int tokens,
                    void* scratch, void* stream, std::string& err, bool defer_output) {
    if (!scratch || tokens < 2 || tokens > 4 || row < 0 || row >= tokens) {
        err = "gdn_verify_row: invalid verification row";
        return false;
    }
    const auto* qkv = static_cast<const float*>(scratch);
    const auto* z = qkv + tokens * g.ssm_conv_channels;
    GdnBuffers b = gb;
    if (defer_output) b.y = verify_gated(scratch, tokens) + row * 4096;
    if (!gdn_layer_impl(tables, g, layer, b, bb.mixed, bb.block_out, stream, err,
                        qkv + row * g.ssm_conv_channels, z + row * g.ssm_value_dim,
                        defer_output ? b.y : nullptr, nullptr, nullptr)) return false;
    if (defer_output) return true;
    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    strata::kernels::gr_write(bb.R, bb.block_out, bb.inject, gs, bb.R, stream);
    return true;
}

bool gdn_layer_prefill_eligible(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int tokens) {
    using namespace strata::kernels;
    if (tokens < 2 || tokens > kGdnPrefillTileMax || !native_mmvq_multi_exact()) return false;
    const LayerView v(tables,layer);
    for (const char* name:{"attn_qkv.weight","attn_gate.weight","ssm_out.weight"}) {
        const WeightRef* w=v.get(name);
        if (!w || !w->native_data || !w->native_q8_1 || !native_mmvq_supported(w->native_type)) return false;
    }
    return true;
}
bool gdn_layer_prefill(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const GdnBuffers& b,
                       const float* mixed, float* out, int tokens, GdnPrefillBuffers& scratch,
                       void* stream, std::string& err, strata::prefill::Gemm* qkv_gemm,
                       float* qkv_gemm_weight_scratch, int qkv_gemm_rows, int ssm_out_gemm_rows) {
    using namespace strata::kernels;
    if (!gdn_layer_prefill_eligible(tables,g,layer,tokens) || !mixed || !out || scratch.capacity<tokens ||
        !scratch.qkv || !scratch.z || !scratch.y || !scratch.out) {
        err="gdn_layer_prefill: unsupported projection layout or insufficient tile scratch"; return false;
    }
    const LayerView v(tables,layer);
    const WeightRef* qkv=v.get("attn_qkv.weight"); const WeightRef* gate=v.get("attn_gate.weight");
    const WeightRef* wo=v.get("ssm_out.weight");
    const WeightRef* alpha=v.get("ssm_alpha.weight"); const WeightRef* beta=v.get("ssm_beta.weight");
    const WeightRef* conv=v.get("ssm_conv1d.weight"); const WeightRef* dt=v.get("ssm_dt.bias");
    const WeightRef* ssm_a=v.get("ssm_a"); const WeightRef* norm=v.get("ssm_norm.weight");
    const bool batch_alpha_beta = native_bf16_projections && !native_gdn_enabled() && qwen4_batched_gdn_ab_enabled();
    scratch.joined_ready=false;
    if(!batch_alpha_beta || !qwen4_gdn_sequence_prefill_enabled() || g.ssm_d_conv!=4 ||
       g.ssm_k_heads!=16 || g.ssm_v_heads!=32 || g.ssm_state_size!=128)
        scratch.joined_pair=nullptr;
    stage_mark_begin(layer,26,stream);
    if (std::getenv("STRATA_QWEN4_PREFILL_PROFILE_DETAIL")) {
        static bool printed[40]{};
        if (layer >= 0 && layer < 40 && !printed[layer]) {
            std::fprintf(stderr,
                "Qwen4 GDN projection geometry layer=%lld qkv(type=%d N=%lld K=%lld) gate(type=%d N=%lld K=%lld) ssm_out(type=%d N=%lld K=%lld)\n",
                (long long)layer,qkv->native_type,(long long)g.ssm_conv_channels,(long long)g.n_embd,
                gate->native_type,(long long)g.ssm_value_dim,(long long)g.n_embd,
                wo->native_type,(long long)g.n_embd,(long long)g.ssm_value_dim);
            printed[layer]=true;
        }
    }
    int projection_subtile=0;
    try {
        const int projection_cols=std::min(qwen4_prefill_mmvq_columns(qkv->native_type),
                                           qwen4_prefill_mmvq_columns(gate->native_type));
        const bool qkv_sgemm = qkv_gemm && qkv_gemm_weight_scratch && qkv_gemm_rows > 0 &&
            qkv->native_type == 12 && dequant_bf16_supported(qkv->native_type) &&
            tokens <= kGdnPrefillTileMax && g.n_embd == 2048 && g.ssm_conv_channels == 8192;
        const bool try_pair=!qkv_sgemm && scratch.dense_pair && tokens>=32;
        if(try_pair) stage_mark_begin(layer,20,stream);
        const bool packed_pair=try_pair &&
            scratch.dense_pair(scratch.dense_context, *qkv, *gate, mixed, scratch.qkv, scratch.z,
                               tokens, g.n_embd, g.ssm_conv_channels, g.ssm_value_dim, stream);
        if(try_pair) stage_mark_end(layer,20,stream);
        if (packed_pair) {
            // The packed MMQ input is shared by QKV and the output gate.
        } else if (qkv_sgemm) {
            // Keep one converted Q4_K matrix live for this prompt tile. The following SGEMMs split only
            // the activation rows; they reuse this matrix instead of repeating dequantization per chunk.
            stage_mark_prefill_projection_begin(layer,0,0,stream);
            stage_mark_begin(layer,28,stream);
            dequant_f32(qkv->native_type,qkv->native_data,0,g.ssm_conv_channels,g.n_embd,
                        qkv_gemm_weight_scratch,stream);
            stage_mark_end(layer,28,stream);
            stage_mark_begin(layer,29,stream);
            for(int first=0;first<tokens;) {
                const int count=std::min(qkv_gemm_rows,tokens-first);
                qkv_gemm->f32(mixed+(size_t)first*g.n_embd,qkv_gemm_weight_scratch,
                              scratch.qkv+(size_t)first*g.ssm_conv_channels,count,
                              g.ssm_conv_channels,g.n_embd);
                first+=count;
            }
            stage_mark_end(layer,29,stream);
            stage_mark_prefill_projection_end(layer,0,0,stream);
            if(layer==0 && qwen4_env_enabled("STRATA_QWEN4_GDN_QKV_GEMM_COMPARE")) {
                static bool compared=false;
                if(!compared) {
                    compared=true;
                    const int compare_rows=std::min(16,tokens);
                    const size_t values=(size_t)compare_rows*g.ssm_conv_channels;
                    std::vector<float> reference(values),candidate(values);
                    native_quantize_q8_1(mixed,qkv->native_q8_1,(int)g.n_embd,compare_rows,stream);
                    native_mmvq(qkv->native_type,qkv->native_data,qkv->native_q8_1,scratch.z,
                                (int)g.n_embd,(int)g.ssm_conv_channels,compare_rows,stream);
                    if(cudaMemcpyAsync(reference.data(),scratch.z,values*sizeof(float),cudaMemcpyDeviceToHost,
                                       (cudaStream_t)stream)!=cudaSuccess ||
                       cudaMemcpyAsync(candidate.data(),scratch.qkv,values*sizeof(float),cudaMemcpyDeviceToHost,
                                       (cudaStream_t)stream)!=cudaSuccess ||
                       cudaStreamSynchronize((cudaStream_t)stream)!=cudaSuccess)
                        throw std::runtime_error("Q4_K qkv parity sample device copy failed");
                    double max_abs=0.0,sum_sq=0.0,ref_sq=0.0;
                    for(size_t i=0;i<values;++i) {
                        const double ref=reference[i],delta=(double)candidate[i]-ref;
                        max_abs=std::max(max_abs,std::abs(delta));
                        sum_sq+=delta*delta; ref_sq+=ref*ref;
                    }
                    const double rms=std::sqrt(sum_sq/values);
                    const double ref_rms=std::sqrt(ref_sq/values);
                    std::fprintf(stderr,"Qwen4 GDN qkv SGEMM parity sample rows=%d max_abs=%.9g rms=%.9g ref_rms=%.9g rel_rms=%.6f\n",
                                 compare_rows,max_abs,rms,ref_rms,ref_rms>0.0?rms/ref_rms:0.0);
                }
            }
            // The gate path remains the known Q8_1 MMVQ implementation. It has a separate view of the
            // layer-shared activation scratch, so quantize each <=16-row block explicitly.
            stage_mark_begin(layer,20,stream);
            int gate_subtile=0;
            for(int first=0;first<tokens;) {
                const int count=qwen4_prefill_mmvq_count(first,tokens,projection_cols);
                qwen4_prefill_quantize(gate->native_type,mixed+(size_t)first*g.n_embd,
                                       gate->native_q8_1,(int)g.n_embd,count,stream);
                stage_mark_prefill_projection_begin(layer,1,gate_subtile,stream);
                qwen4_native_mmvq_prefill(gate->native_type,gate->native_data,gate->native_q8_1,
                            scratch.z+(size_t)first*g.ssm_value_dim,
                            (int)g.n_embd,(int)g.ssm_value_dim,count,stream);
                stage_mark_prefill_projection_end(layer,1,gate_subtile,stream);
                ++gate_subtile;
                first+=count;
            }
            stage_mark_end(layer,20,stream);
        } else {
            stage_mark_begin(layer,20,stream);
            for(int first=0;first<tokens;) {
                const int count=qwen4_prefill_mmvq_count(first,tokens,projection_cols);
                stage_mark_prefill_projection_begin(layer,0,projection_subtile,stream);
                qwen4_prefill_quantize(qkv->native_type,mixed+(size_t)first*g.n_embd,
                                       qkv->native_q8_1,(int)g.n_embd,count,stream);
                qwen4_native_mmvq_prefill(qkv->native_type,qkv->native_data,qkv->native_q8_1,
                            scratch.qkv+(size_t)first*g.ssm_conv_channels,
                            (int)g.n_embd,(int)g.ssm_conv_channels,count,stream);
                stage_mark_prefill_projection_end(layer,0,projection_subtile,stream);
                stage_mark_prefill_projection_begin(layer,1,projection_subtile,stream);
                qwen4_native_mmvq_prefill(gate->native_type,gate->native_data,gate->native_q8_1,
                            scratch.z+(size_t)first*g.ssm_value_dim,
                            (int)g.n_embd,(int)g.ssm_value_dim,count,stream);
                stage_mark_prefill_projection_end(layer,1,projection_subtile,stream);
                ++projection_subtile;
                first+=count;
            }
            stage_mark_end(layer,20,stream);
        }
        if (batch_alpha_beta) {
            if (!alpha || !beta || !alpha->data || !beta->data || !scratch.alpha || !scratch.beta)
                throw std::runtime_error("missing BF16 alpha/beta tile projection data");
            stage_mark_begin(layer,21,stream);
            if(tokens>=32 && g.n_embd==2048 && g.ssm_v_heads==32 &&
               qwen4_env_enabled("STRATA_QWEN4_GDN_GATE_PAIR")) {
                bf16_gemv_qwen4_gate_pair(mixed,(const uint16_t*)alpha->data,(const uint16_t*)beta->data,
                                          scratch.alpha,scratch.beta,tokens,stream);
            } else {
                bf16_gemv_fp32_mmvf_multi(mixed,g.n_embd,(const uint16_t*)alpha->data,scratch.alpha,g.ssm_v_heads,
                                      g.n_embd,g.ssm_v_heads,tokens,stream);
                bf16_gemv_fp32_mmvf_multi(mixed,g.n_embd,(const uint16_t*)beta->data,scratch.beta,g.ssm_v_heads,
                                      g.n_embd,g.ssm_v_heads,tokens,stream);
            }
            stage_mark_end(layer,21,stream);
        }
    } catch (const std::exception& e) { err=std::string("gdn_layer_prefill projection: ")+e.what(); return false; }
    const bool sequence_path=qwen4_gdn_sequence_prefill_enabled() && native_bf16_projections &&
                             !native_gdn_enabled() && batch_alpha_beta;
    if(sequence_path) {
        if(!conv || !dt || !ssm_a || !norm || !conv->data || !dt->data || !ssm_a->data || !norm->data) {
            err="gdn_layer_prefill sequence: missing convolution, gate, A or norm weights"; return false;
        }
        try {
            stage_mark_begin(layer,22,stream);
            if(tokens>=32 && g.ssm_conv_channels==8192 && g.ssm_k_heads==16 &&
               g.ssm_v_heads==32 && g.ssm_value_dim==4096 && g.ssm_state_size==128 &&
               g.ssm_d_conv==4 && (scratch.joined_ready || qwen4_env_enabled("STRATA_QWEN4_FAST_CONV") ||
                                  qwen4_env_enabled("STRATA_QWEN4_CONV_NORM_TILE"))) {
                // The scan writes scratch.y only after this pair of launches.
                // Its T*4096 floats cover ceil(T/16)*3*8192 for every T>=32.
                qwen4_conv_norm(b.conv_state,scratch.joined_ready?scratch.joined_pair:scratch.qkv,
                                scratch.qkv,(const float*)conv->data,tokens,scratch.y,1e-6f,1.0f/std::sqrt(128.f),
                                stream,scratch.joined_ready?scratch.z:nullptr,qwen4_env_enabled("STRATA_QWEN4_FAST_CONV"));
            } else {
                gdn_conv_silu_sequence(b.conv_state,scratch.qkv,(const float*)conv->data,tokens,
                                       (int)g.ssm_conv_channels,(int)g.ssm_d_conv,stream);
                gdn_qk_norm_sequence(scratch.qkv,tokens,(int)g.ssm_conv_channels,(int)g.ssm_k_heads,
                                     (int)g.ssm_state_size,1e-6f,
                                     1.0f/std::sqrt((float)g.ssm_state_size),stream);
            }
            stage_mark_end(layer,22,stream);
            const GdnShapes shapes{g.ssm_state_size,g.ssm_k_heads,g.ssm_v_heads};
            const bool chunk32=qwen4_gdn_chunk32_prefill_enabled() && scratch.chunk_gcum && scratch.chunk_a && scratch.chunk_p;
            const bool use_precomputed_decay=!chunk32;
            stage_mark_begin(layer,23,stream);
            gdn_gate_beta_sequence(scratch.alpha,scratch.beta,(const float*)dt->data,(const float*)ssm_a->data,
                                   tokens,(int)g.ssm_v_heads,stream,use_precomputed_decay);
            if(chunk32)
                gdn_step_sequence_chunk32(b.state,scratch.qkv,scratch.alpha,scratch.beta,scratch.y,tokens,shapes,
                                          scratch.chunk_gcum,scratch.chunk_a,scratch.chunk_p,stream);
            else
                gdn_step_sequence(b.state,scratch.qkv,scratch.alpha,scratch.beta,scratch.y,tokens,shapes,stream,
                                  use_precomputed_decay);
            stage_mark_end(layer,23,stream);
            const bool ssm_out_sgemm = qkv_gemm && qkv_gemm_weight_scratch && ssm_out_gemm_rows > 0 &&
                wo->native_type == 14 && dequant_bf16_supported(wo->native_type) &&
                tokens <= kGdnPrefillTileMax && g.n_embd == 2048 && g.ssm_value_dim == 4096;
            stage_mark_begin(layer,24,stream);
            const bool projected=!ssm_out_sgemm && scratch.norm_out && g.n_embd==2048 &&
                g.ssm_v_heads==32 && g.ssm_state_size==128 && g.ssm_value_dim==4096 &&
                scratch.norm_out(scratch.dense_context,*wo,scratch.y,scratch.z,
                                 static_cast<const float*>(norm->data),scratch.out,tokens,RMS_EPS,stream);
            if(!projected) {
                // The fallback reuses the now-dead QKV scratch for FP32 normalized rows.
                gdn_out_norm_sequence(scratch.y,scratch.z,(const float*)norm->data,scratch.qkv,tokens,
                                      g.ssm_v_heads,g.ssm_state_size,RMS_EPS,stream);
            }
            stage_mark_end(layer,24,stream);
            stage_mark_begin(layer,25,stream);
            if(projected) {
                // Stage 24 includes the projection for the fused path.
            } else if (ssm_out_sgemm) {
                // Reuse the prompt-loaned FP32 weight buffer after qkv is dead. Q6_K expands to FP32,
                // and cublasSgemm keeps the arithmetic FP32; no FP16/BF16 compute is introduced here.
                stage_mark_begin(layer,30,stream);
                dequant_f32(wo->native_type,wo->native_data,0,g.n_embd,g.ssm_value_dim,
                            qkv_gemm_weight_scratch,stream);
                stage_mark_end(layer,30,stream);
                stage_mark_begin(layer,31,stream);
                for(int first=0;first<tokens;) {
                    const int count=std::min(ssm_out_gemm_rows,tokens-first);
                    qkv_gemm->f32(scratch.qkv+(size_t)first*g.ssm_value_dim,qkv_gemm_weight_scratch,
                                  scratch.out+(size_t)first*g.n_embd,count,g.n_embd,g.ssm_value_dim);
                    first+=count;
                }
                stage_mark_end(layer,31,stream);
            } else if (scratch.dense_out &&
                       scratch.dense_out(scratch.dense_context,*wo,scratch.qkv,scratch.out,
                                         tokens,g.ssm_value_dim,g.n_embd,stream)) {
                // Packed MMQ produced the complete projection.
            } else {
                const int projection_cols=qwen4_prefill_mmvq_columns(wo->native_type);
                projection_subtile=0;
                for(int first=0;first<tokens;) {
                    const int count=qwen4_prefill_mmvq_count(first,tokens,projection_cols);
                    stage_mark_prefill_projection_begin(layer,2,projection_subtile,stream);
                    native_quantize_q8_1(scratch.qkv+(size_t)first*g.ssm_value_dim,
                                         wo->native_q8_1,(int)g.ssm_value_dim,count,stream);
                    qwen4_native_mmvq_prefill(wo->native_type,wo->native_data,wo->native_q8_1,
                                scratch.out+(size_t)first*g.n_embd,
                                (int)g.ssm_value_dim,(int)g.n_embd,count,stream);
                    stage_mark_prefill_projection_end(layer,2,projection_subtile,stream);
                    ++projection_subtile;
                    first+=count;
                }
            }
            stage_mark_end(layer,25,stream);
        } catch(const std::exception& e) { err=std::string("gdn_layer_prefill sequence: ")+e.what(); return false; }
        stage_mark_end(layer,26,stream);
        return true;
    }
    // The GDN and convolution states are causal. Advance them in the same token order as scalar decode,
    // retaining the original per-token conv/norm/gate/scan arithmetic.
    for (int t=0;t<tokens;++t) {
        if (!gdn_layer_impl(tables,g,layer,b,mixed+(size_t)t*g.n_embd,out+(size_t)t*g.n_embd,stream,err,
                            scratch.qkv+(size_t)t*g.ssm_conv_channels,
                            scratch.z+(size_t)t*g.ssm_value_dim,
                            scratch.y+(size_t)t*g.ssm_value_dim,
                            batch_alpha_beta ? scratch.alpha+(size_t)t*g.ssm_v_heads : nullptr,
                            batch_alpha_beta ? scratch.beta+(size_t)t*g.ssm_v_heads : nullptr)) return false;
    }
    try {
        const int projection_cols=qwen4_prefill_mmvq_columns(wo->native_type);
        for(int first=0;first<tokens;) {
            const int count=qwen4_prefill_mmvq_count(first,tokens,projection_cols);
            native_quantize_q8_1(scratch.y+(size_t)first*g.ssm_value_dim,
                                 wo->native_q8_1,(int)g.ssm_value_dim,count,stream);
            qwen4_native_mmvq_prefill(wo->native_type,wo->native_data,wo->native_q8_1,
                        out+(size_t)first*g.n_embd,
                        (int)g.ssm_value_dim,(int)g.n_embd,count,stream);
            first+=count;
        }
    } catch (const std::exception& e) { err=std::string("gdn_layer_prefill output projection: ")+e.what(); return false; }
    stage_mark_end(layer,26,stream);
    return true;
}
// ================================ the MoE block ================================
uint64_t moe_buffers_bytes(const ModelGeometry& g, int64_t k) {    const uint64_t parts[] = {        (uint64_t) g.n_embd * 2,
// x_bf16
(uint64_t) g.n_embd * 2,
// x_f16
(uint64_t) g.n_expert * 4,
// logits
(uint64_t) k * 4,
// ids (int32)
(uint64_t) k * 4,
// weights
(uint64_t) g.n_embd * 4,
// shared
strata::kernels::shared_expert_scratch_bytes(g.n_ff),
// the shared expert's own scratch
(uint64_t) (g.n_embd / 32) * 34,
// x_q8_0
q8k_bytes(g.n_embd),
// x_q8k
};    uint64_t total = 0;    for (uint64_t v : parts) total += (v + 15) & ~(uint64_t) 15;    return total;}
uint64_t moe_buffers_init(const ModelGeometry& g, int64_t k, void* base, MoEBuffers& b) {    const uint64_t parts[] = {        (uint64_t) g.n_embd * 2, (uint64_t) g.n_embd * 2, (uint64_t) g.n_expert * 4,        (uint64_t) k * 4, (uint64_t) k * 4, (uint64_t) g.n_embd * 4,        strata::kernels::shared_expert_scratch_bytes(g.n_ff),        (uint64_t) (g.n_embd / 32) * 34, q8k_bytes(g.n_embd),    };    uint8_t* p = (uint8_t*) base;    void* ptr[9];    uint64_t total = 0;    for (int i = 0; i < 9; ++i) {        ptr[i] = p;        const uint64_t al = (parts[i] + 15) & ~(uint64_t) 15;        p += al;        total += al;    }    b.x_bf16 = (uint16_t*) ptr[0];    b.x_f16 = (uint16_t*) ptr[1];    b.logits = (float*) ptr[2];    b.ids = (int*) ptr[3];    b.weights = (float*) ptr[4];    b.shared = (float*) ptr[5];    b.sh_scratch = (float*) ptr[6];    b.x_q8_0 = (uint8_t*) ptr[7];    b.x_q8k = (uint8_t*) ptr[8];    return total;}
bool moe_route(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,               const float* x, void* stream, std::string& err, const Doorbell* db) {    using namespace strata::kernels;    const LayerView v(tables, layer);    const WeightRef* w_router = v.get("ffn_gate_inp.weight");    if (w_router == nullptr) { err = v.name("ffn_gate_inp.weight") + " is missing"; return false; }    if (k < 1 || k > 64) { err = "moe_route: k must be 1..64"; return false; }
// ---- the router's activation.  The router's weight is BF16 and that is the one `ref/moe.py` singles out.
if (!native_bf16_projections) f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
// ---- logits = ffn_gate_inp @ bf16(x).  The weight is BF16, so this is `bf16_gemv` and not `s_gemv` -
//      and using the fp16 activation here instead is the 8.100e-03 error that flips a selection.
//
//      **THE ROW-SPLIT VARIANT, BECAUSE THE PLAIN ONE'S PARALLELISM IS THE OUTPUT WIDTH.**  `bf16_gemv` is
//      one thread per output row: for the router that is 512 threads over 48 SMs, each walking 2,560
//      elements sequentially, and it measured **0.2711 ms for a 2.6 MB weight** - about 65x its
//      memory-bound floor and the largest single item left inside the MoE after the top-10 was fixed.
//      `bf16_gemv_split` exists for precisely this case; its own header says so.  Measured here:
//      LEDGER L41 -> L42.
project_bf16(x, b.x_bf16, (const uint16_t*) w_router->data, b.logits, g.n_embd, g.n_expert, true, stream);
// ---- routing: softmax over ALL experts, stable descending argsort with ties by index, gather, renormalise
// the native fused router is canonical-512x10 only; anything else takes the generic top-k kernel
// The event-based Qwen4 executor never polls the sequence counter. Captured
// graphs clear ready_event and must retain the ordinary doorbell protocol.
static const bool publish_route = qwen4_env_enabled("STRATA_QWEN4_ROUTE_PUBLISH");
const bool event_only = publish_route && db && db->ready_event && g_publish_kernel &&
    g.n_expert == 256 && k == 8 && g.n_embd == 2048 &&
    (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0;
if (event_only) {
    qwen4_router_publish(b.logits, b.ids, b.weights, x, db->d_x_f, db->d_ids, db->d_weights, stream);
} else if (native_router_enabled() && g.n_expert == 512 && k == 10) {
    try { native_router_top10(b.logits, b.ids, b.weights, stream); }
    catch (const std::exception& error) { err = v.name("router") + ": " + error.what(); return false; }
} else router_top10(b.logits, 1, (int) g.n_expert, (int) k, b.ids, b.weights, stream);
// ---- THE DOORBELL, AND IT IS THE WHOLE POINT OF THE PROTOCOL.  The routed experts' INPUT (`x`) and the
//      miss list (`ids`, `weights`) are published to the host HERE, before anything that depends on them,
//      so a CPU pool can start on them while the GPU keeps working.  Both the copy and the ring are
//      captured into `G[l]` like anything else - a kernel writing mapped pinned memory, which round 209
//      measured the host seeing 0.050 ms into a 39.8 ms graph.
if (db != nullptr && g_publish_kernel && !event_only) {
    strata::kernels::doorbell_publish(x, b.ids, b.weights, g.n_embd, k, db->d_x_f, db->d_ids, db->d_weights, db->d_seq,
                                      stream);
} else if (db != nullptr && !event_only) {        if (cudaMemcpyAsync(db->d_x_f, x, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice,                            (cudaStream_t) stream) != cudaSuccess ||            cudaMemcpyAsync(db->d_ids, b.ids, (size_t) k * 4, cudaMemcpyDeviceToDevice,                            (cudaStream_t) stream) != cudaSuccess ||            cudaMemcpyAsync(db->d_weights, b.weights, (size_t) k * 4, cudaMemcpyDeviceToDevice,                            (cudaStream_t) stream) != cudaSuccess) {            err = "moe_route: the doorbell handoff copy failed";            return false;        }
// THE RING IS LAST, so a host that sees it knows every byte above is in place.  Ordering within a
// stream is what makes that true; it is not a timing assumption.
// THE RING LIVES IN A .cu: this file is compiled by the HOST compiler, where `__global__` and `<<<>>>` do
// not exist.  The sequence value is read from the HOST copy and incremented, which is what makes the
// write idempotent across replays of the same graph - a captured literal would ring the same number
// forever and the host would never see a change.
strata::kernels::doorbell_ring(db->d_seq, stream);    }
if (db != nullptr && db->ready_event &&
    cudaEventRecord((cudaEvent_t) db->ready_event, (cudaStream_t) stream) != cudaSuccess) {
    err = "moe_route: recording the optional router-ready event failed";
    return false;
}
return true;}
bool moe_shared(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const MoEBuffers& b,                const float* x, void* stream, std::string& err) {    using namespace strata::kernels;    const LayerView v(tables, layer);    const WeightRef* w_ginp = v.get("ffn_gate_inp_shexp.weight");    const WeightRef* w_sgate = v.get("ffn_gate_shexp.weight");    const WeightRef* w_sup = v.get("ffn_up_shexp.weight");    const WeightRef* w_sdown = v.get("ffn_down_shexp.weight");    const char* missing = !w_ginp ? "ffn_gate_inp_shexp.weight" : !w_sgate ? "ffn_gate_shexp.weight"                          : !w_sup ? "ffn_up_shexp.weight" : !w_sdown ? "ffn_down_shexp.weight" : nullptr;    if (missing) { err = v.name(missing) + " is missing"; return false; }
// ---- the shared expert.  Its three weights are quantized, so they need their planes.
SForm f_gate, f_up, f_down;    if (!sform_of(*w_sgate, f_gate, v.name("ffn_gate_shexp.weight"), err)) return false;    if (!sform_of(*w_sup, f_up, v.name("ffn_up_shexp.weight"), err)) return false;    if (!sform_of(*w_sdown, f_down, v.name("ffn_down_shexp.weight"), err)) return false;    Planes p_gate, p_up, p_down;    if (!plane_ptrs(*w_sgate, v.name("ffn_gate_shexp.weight"), p_gate, err)) return false;    if (!plane_ptrs(*w_sup, v.name("ffn_up_shexp.weight"), p_up, err)) return false;    if (!plane_ptrs(*w_sdown, v.name("ffn_down_shexp.weight"), p_down, err)) return false;
// `ffn_gate_inp_shexp` is a 1-D BF16 vector, so THE ARENA HOLDS 2 BYTES PER ELEMENT, not 4 - the loader
// re-rounded it to the engine form like any other BF16 tensor.  Reading it as f32 is 5120 bytes past the
// end of a 5120-byte tensor inside a 4.5 GiB arena, where nothing faults.  Refuse here rather than trust
// the layout check to have run: this function is reachable without it.
if (w_ginp->kind != WeightKind::Bf16InF32) {        err = v.name("ffn_gate_inp_shexp.weight") + " is engine form " +              std::to_string((int) w_ginp->kind) + " (" + std::to_string(w_ginp->bytes) +              " B); the scalar gate reads it as bf16, so it must be form 1 (" +              std::to_string((uint64_t) g.n_embd * 2) + " B)";        return false;    }
// THE SHARED EXPERT'S WEIGHTS ARE NOT ONE FAMILY: `ffn_gate_shexp` is Q2_0 on 21 layers and a K-quant on
// the rest, `ffn_up_shexp` Q2_0 on 13, and `ffn_down_shexp` is LEGACY in every layer (IQ4_NL/Q4_0/Q5_0/
// Q8_0/Q2_0, `n_in` 640 so Q8_K is impossible).  So BOTH quantized images of the activation are produced
// and each projection takes the one its own form asks for.
    if(!qwen4_fuse_scalar_shared(g.n_embd,g.n_ff))
        f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
    if (!w_sgate->native_data || !w_sup->native_data) {
        quantize_q8_K(x, b.x_q8k, g.n_embd, stream);
        quantize_q8_0(x, b.x_q8_0, g.n_embd, stream);
    }
    NativeSharedWeights native;
    native.gate_type = w_sgate->native_type; native.gate_data = w_sgate->native_data;
    native.up_type = w_sup->native_type; native.up_data = w_sup->native_data;
    native.down_type = w_sdown->native_type; native.down_data = w_sdown->native_data;
    // The NativeDense owner publishes one shared workspace for this ordered session stream.
    native.q8_1 = w_sgate->native_q8_1 ? w_sgate->native_q8_1 :
                  w_sup->native_q8_1 ? w_sup->native_q8_1 : w_sdown->native_q8_1;
    try {
        shared_expert(b.x_q8_0, b.x_q8k, b.x_bf16, f_gate, p_gate.codes, p_gate.scales, p_gate.offset,
                      f_up, p_up.codes, p_up.scales, p_up.offset, f_down, p_down.codes, p_down.scales,
                      p_down.offset, (const uint16_t*) w_ginp->data, b.sh_scratch, b.shared,
                      g.n_embd, g.n_ff, /*tpr=*/32, stream, x, &native);
    } catch (const std::exception& error) {
        err = v.name("shared_expert") + ": " + error.what();
        return false;
    }
    return true;
}
bool moe_combine_parts(const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* parts,
                       float* out, void* stream, std::string& err) {
    using namespace strata::kernels;
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    // ---- the combination: sum of w[i] * parts[i], plus the shared output ADDED PLAIN.
//
// **`parts` IS COMBINED WITH `b.weights`, WHICH `moe_route` WROTE FOR *THIS* LAYER.**  That is the whole
// reason this is a separate function: a caller that passes the previous layer's expert vectors gets
// `sum_j w_l[j] * expert_{ids_{l-1},j}(x_{l-1})`, which is finite, fluent and not the model.
try {
    if (native_moe_combine_enabled()) native_moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
    else moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
} catch (const std::exception& error) {
    err = "blk." + std::to_string(layer) + ".moe_combine" + ": " + error.what();
    return false;
}
return true;}
bool moe_finish(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
                const float* x, const float* parts, float* out, void* stream, std::string& err) {
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    if (!moe_shared(tables, g, layer, b, x, stream, err)) return false;
    return moe_combine_parts(g, layer, k, b, parts, out, stream, err);
}
bool layer_verify_compatible(std::string& why) {
    // Plan v0.3 P6: the verify window reproduces exactly this configuration's per-token arithmetic.
    if (!native_bf16_projections) why = "the native BF16 projections are off";
    else if (!g_fused_gr) why = "the fused hyper-connection read is off";
    else if (!g_fused_gdn || !strata::kernels::native_gdn_enabled()) why = "the fused native GDN kernels are off";
    else if (!g_fast_attn || native_flash_attn_short) why = "the split-K decode attention is off";
    else if (!g_fast_select) why = "the block top-k selection is off";
    else if (!strata::kernels::native_qsa_indexer_enabled()) why = "the native QSA indexer is off";
    else return true;
    return false;
}
void layer_set_publish_kernel(bool enabled) { g_publish_kernel = enabled; }
void layer_set_fused_gdn(bool enabled) { g_fused_gdn = enabled; }
void layer_set_fast_select(bool enabled) { g_fast_select = enabled; }
void layer_set_fast_attn(bool enabled) { g_fast_attn = enabled; }
void layer_set_fused_gr(bool enabled) { g_fused_gr = enabled; }
bool layer_fused_gr() { return g_fused_gr; }
void layer_set_shared_early(bool enabled) { g_shared_early = enabled; }
bool layer_shared_early() { return g_shared_early; }
void layer_set_q4k_decode_rows(int rows_per_block) {
    if (rows_per_block != 0 && rows_per_block != 2 && rows_per_block != 4 && rows_per_block != 8)
        throw std::invalid_argument("Q4_K decode rows must be 0, 2, 4, or 8");
    g_q4k_decode_rows = rows_per_block;
}
bool moe_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,               const float* x, const float* parts, float* out, void* stream, std::string& err,               const Doorbell* db) {
// The two halves in sequence.  `moe_route` publishes `ids`/`weights` for THIS layer and `moe_finish`
// combines `parts` with them, so a caller of this wrapper must have `parts` ready BEFORE the call - which
// is what `session_token` (the uncaptured path) does and what the captured loop CANNOT, which is why the
// loop uses the halves separately.
if (!moe_route(tables, g, layer, k, b, x, stream, err, db)) return false;    return moe_finish(tables, g, layer, k, b, x, parts, out, stream, err);}
// ================================ the QSA mixer ================================
namespace {using strata::kernels::QsaIndexerBuffers;using strata::kernels::QsaShapes;
/// The geometry the QSA kernels want, from the one place that defines it.  `ModelGeometry` carries the widths
/// the LAYOUT needs; `QsaShapes` adds `n_rot`, `idx_block` and `idx_top_k`, which are kernel contracts.
QsaShapes qsa_shapes(const ModelGeometry& g) {    QsaShapes s = strata::kernels::qsa_real_shapes();    s.n_head = g.n_head;    s.n_head_kv = g.n_head_kv;    s.head_dim = g.head_dim;    s.idx_n_head = g.idx_q_heads;    s.idx_dim = g.idx_key_dim;    return s;}
uint64_t align_up16(uint64_t n) { return (n + 15) & ~15ull; }
/// One cursor over an arena, so every region is 16-byte aligned without a list of hand-added offsets.
struct Cursor {    uint8_t* p;    uint64_t used = 0;    template <typename T>    T* take(uint64_t count) {        T* r = (T*) (p + used);        used = align_up16(used + count * sizeof(T));        return r;    }    uint8_t* take_bytes(uint64_t n) {        uint8_t* r = p + used;        used = align_up16(used + n);        return r;    }};
// `TPR` and `gemv_quantized` live in the FIRST anonymous namespace, above, because `gdn_layer` needs the
// dispatch too and the two must not be able to drift.
}
// namespace
namespace {
// KV streaming (docs/kv-streaming-design.md): 0 keeps every cell in VRAM.
int64_t g_kv_resident = 0;
uint64_t g_kv_host_bytes = 0;

/// How one state holds its K/V: `mode` as in QsaState::kv_mode, `slots` VRAM pages of `pages` logical ones.
struct KvPlan {
    int mode = 0;
    int64_t pages = 0, slots = 0, pooled_rows = 0;
};
KvPlan kv_plan(const QsaShapes& s, int64_t max_cells, int64_t ring_cells) {
    KvPlan p;
    p.pages = (max_cells + s.page_size - 1) / s.page_size;
    p.slots = p.pages;
    p.pooled_rows = max_cells / s.idx_block + 2;
    if (g_kv_resident <= 0 || ring_cells < 0) return p;   // ring_cells < 0: always fully resident
    // A/B only: STRATA_KV_RING_OFF keeps the drafter fully resident, STRATA_KV_MAIN_OFF the main layers
    static const bool ring_off = std::getenv("STRATA_KV_RING_OFF") != nullptr;
    static const bool main_off = std::getenv("STRATA_KV_MAIN_OFF") != nullptr;
    if (ring_cells > 0 ? ring_off : main_off) return p;
    if (ring_cells > 0) {
        const int64_t r = (ring_cells + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 2; p.slots = r; p.pooled_rows = 2; }   // the drafter has no indexer
    } else {
        const int64_t r = (std::max(g_kv_resident, qsa_kv_resident_min()) + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 1; p.slots = r; }
    }
    return p;
}
uint64_t kv_pool_bytes(const QsaShapes& s, int64_t pages, bool hybrid, bool int8) {
    if (hybrid) {   // K8V4: the INT8 K half (codes + scales) plus the Q4_0 V half (kv_q4.hpp's rotation)
        const uint64_t rows = (uint64_t) pages * s.page_size * s.n_head_kv;
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2 +
               rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim) + 64;
    }
    if (g_kv_q4) return (uint64_t) pages * s.page_size * strata::kernels::kv_q4_bytes_per_cell(s) + 64;
    return int8 ? (uint64_t) pages * s.page_size * strata::kernels::kv_q8_bytes_per_cell(s) + 64
                : (uint64_t) pages * s.n_head_kv * s.page_size * s.head_dim * 2 * 2;
}
}  // namespace

void qsa_set_kv_resident(int64_t cells) { g_kv_resident = cells > 0 ? cells : 0; }
int64_t qsa_kv_resident() { return g_kv_resident; }
int64_t qsa_kv_resident_min() { return 20480; }
uint64_t qsa_kv_host_bytes() { return g_kv_host_bytes; }

namespace {
void take_q8_pools(Cursor& c, QsaState& st, const QsaShapes& s, uint64_t rows) {
    st.k_q = c.take<int8_t>(rows * s.head_dim);
    st.v_q = c.take<int8_t>(rows * s.head_dim);
    st.k_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
    st.v_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
}

bool qsa_pool_fits(const QsaState& st, const QsaShapes& s, int64_t end) {
    return st.kv_mode != 0 || st.n_slots == st.n_pages || end <= st.n_slots * s.page_size;
}
}  // namespace

uint64_t qsa_elastic_page_cells(const ModelGeometry& g) { return qsa_shapes(g).page_size; }

uint64_t qsa_elastic_pool_bytes(const ModelGeometry& g, int64_t physical_cells) {
    if (physical_cells <= 0) return 0;
    const auto s = qsa_shapes(g);
    const uint64_t pages = 1 + (physical_cells - 1) / s.page_size;
    const uint64_t rows = pages * s.page_size * s.n_head_kv;
    return 2 * align_up16(rows * s.head_dim) +
           2 * align_up16(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * sizeof(uint16_t));
}

bool qsa_elastic_bind(const ModelGeometry& g, QsaState& st, void* pool, int64_t physical_cells) {
    if (!pool || physical_cells <= 0 || physical_cells > st.max_cells ||
        st.kv_mode != 0 || !st.kv_int8 || st.kv_q4 || st.kv_hybrid) return false;
    const auto s = qsa_shapes(g);
    const int64_t slots = 1 + (physical_cells - 1) / s.page_size;
    if (slots > st.n_pages) return false;
    Cursor c{static_cast<uint8_t*>(pool)};
    take_q8_pools(c, st, s, uint64_t(slots) * s.page_size * s.n_head_kv);
    st.n_slots = st.map.n_slots = slots;
    return true;
}

bool qsa_elastic_copy(const ModelGeometry& g, const QsaState& from, QsaState& to, cudaStream_t stream) {
    auto valid = [](const QsaState& st) {
        return st.kv_mode == 0 && st.kv_int8 && !st.kv_q4 && !st.kv_hybrid &&
               st.n_slots > 0 && st.n_slots <= st.n_pages && st.k_q && st.v_q && st.k_scale && st.v_scale;
    };
    if (!valid(from) || !valid(to) || from.n_slots > to.n_slots || from.k_q == to.k_q) return false;
    const auto s = qsa_shapes(g);
    const size_t codes = size_t(from.n_slots) * s.page_size * s.n_head_kv * s.head_dim;
    const size_t scales = (codes / strata::kernels::KV_Q8_GROUP) * sizeof(uint16_t);
    // The offsets of V and the two scale arrays change as the pool grows.
    auto copy = [stream](void* dst, const void* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    };
    return copy(to.k_q, from.k_q, codes) && copy(to.v_q, from.v_q, codes) &&
           copy(to.k_scale, from.k_scale, scales) && copy(to.v_scale, from.v_scale, scales);
}

void qsa_state_prepare_step(QsaState& st,const ModelGeometry& g,int64_t pos,int32_t pos_base) {
    const auto s = qsa_shapes(g);
    if(!st.host_step || !st.host_pos || pos<0 || pos_base<0 || pos_base+pos>=st.max_cells ||
       !qsa_pool_fits(st,s,pos+1))
        throw std::invalid_argument("qsa_state_prepare_step: invalid state or position");
    qsa_step_fill(st.host_step,pos,s);
    st.host_step[strata::kernels::kStepCount]=0;
    std::fill_n(st.host_pos,g.n_head,static_cast<int32_t>(pos_base+pos));
}

static uint64_t qsa_state_bytes_impl(const ModelGeometry& g, int64_t max_cells, bool with_rope,
                                     int64_t ring_cells, bool external_q8) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    uint64_t n = 0;
    if (!external_q8)
        n += kv_pool_bytes(s, p.slots, g_kv_hybrid && ring_cells <= 0,
                           g_kv_int8 || g_kv_hybrid) + 4 * 16;   // K/V pools (the VRAM slots)
    n += (uint64_t) p.pages * 4;                                               // page_table
    if (p.mode == 1) n += strata::kernels::kv_stream_map_bytes(p.slots) + 6 * 16;   // the residency map
    n += (uint64_t) (s.idx_block - 1) * s.idx_dim * 4;                         // tail
    n += (uint64_t) s.idx_dim * 4;                                             // dead
    n += (uint64_t) p.pooled_rows * s.idx_dim * 4;                             // pooled
    n += 16;                                                                   // block_pos
    if (with_rope) n += (uint64_t) max_cells * (s.n_rot / 2) * 4 * 2;          // cos + sin tables
    n += strata::kernels::qsa_step_bytes() + 16;                               // counts and aligned attention status
    n += (uint64_t) s.n_head * 4;                                              // pos_dev
    return align_up16(n) + 256;
}

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells) {
    return qsa_state_bytes_impl(g, max_cells, with_rope, ring_cells, false);
}

uint64_t qsa_elastic_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope) {
    return qsa_state_bytes_impl(g, max_cells, with_rope, 0, true);
}

static uint64_t qsa_state_init_impl(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                                    const QsaState* share_rope, int64_t ring_cells,
                                    void* pool, int64_t physical_cells) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    if (pool && (p.mode != 0 || !g_kv_int8 || g_kv_q4 || g_kv_hybrid)) return 0;
    const int64_t pages = p.pages;
    Cursor c{(uint8_t*) base};
    st.kv_int8 = g_kv_int8 && !g_kv_q4;
    st.kv_q4 = g_kv_q4;
    // Hybrid K8V4, main layers only (the drafter's state is created with the globals toggled to INT8 -
    // mtp.cpp). Streamed mode is refused outright; generate.cpp validates it too, this is the backstop.
    if (g_kv_hybrid && ring_cells <= 0) {
        if (p.mode == 1) {
            std::fprintf(stderr, "strata: hybrid K8V4 KV does not support --kv-resident streaming\n");
            return 0;
        }
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_mode = p.mode;
    st.n_slots = p.slots;
    const uint64_t rows = (uint64_t) p.slots * s.n_head_kv * s.page_size;   // VRAM rows: the slots
    const uint64_t q4_row = strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    if (st.kv_hybrid) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(rows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_q4) {
        st.k_q4 = c.take<uint8_t>(rows * q4_row);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_int8) {   // st, not the global: the drafter's ring is INT8 under --kv k8v4 too
        if (!pool) take_q8_pools(c, st, s, rows);
    } else {
        st.k_pool = c.take<uint16_t>(rows * s.head_dim);
        st.v_pool = c.take<uint16_t>(rows * s.head_dim);
    }
    st.page_table = c.take<int32_t>((uint64_t) pages);
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map = strata::kernels::KvStreamMap{};
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = p.slots;
    if (pool && !qsa_elastic_bind(g, st, pool, physical_cells)) return 0;
    if (p.mode == 1) {
        st.map.slot_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_stamp = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_ref = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_slot = c.take<int32_t>((uint64_t) p.slots);
        st.map.ctl = c.take<int32_t>((uint64_t) strata::kernels::kKvCtlInts);
    }
    st.idx_tail = c.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = c.take<float>((uint64_t) s.idx_dim);
    st.idx_pooled_rows = p.pooled_rows;
    st.idx_pooled = c.take<float>((uint64_t) p.pooled_rows * s.idx_dim);
    st.idx_block_pos = c.take<int32_t>(1);
    if (share_rope != nullptr) {
        st.cos_tab = share_rope->cos_tab;
        st.sin_tab = share_rope->sin_tab;
    } else {
        st.cos_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
        st.sin_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
    }
    st.step = c.take<int32_t>((uint64_t) strata::kernels::kStepCount);
    st.attention_status = c.take<int32_t>(1);
    st.pos_dev = c.take<int32_t>((uint64_t) s.n_head);
    // the pinned staging the uploads copy FROM - see the note on `host_step` in the header
    if (cudaHostAlloc((void**) &st.host_step, strata::kernels::qsa_step_bytes() + sizeof(int32_t),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &st.host_pos, (size_t) s.n_head * 4, cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess) {
        return 0;   // the caller sees a zero byte count; a half-built state is worse than none
    }
    st.host_step[strata::kernels::kStepCount] = 0;
    // KV streaming: the authoritative K/V of every cell, pinned and device-mapped, in the identity layout
    st.host = strata::kernels::KvHostPools{};
    if (p.mode != 0) {
        const uint64_t hrows = (uint64_t) pages * s.n_head_kv * s.page_size;
        const uint64_t bytes = (uint64_t) pages * strata::kernels::kv_block_bytes(s, qsa_kv_format(st)) + 4 * 256;
        uint8_t* h = nullptr;
        uint8_t* d = nullptr;
        if (cudaHostAlloc((void**) &h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
            // under WSL the NVIDIA driver pins only ~1 GiB in all, which is less than 128K of 8-bit KV needs
            if (p.mode == 1) std::fprintf(stderr, "strata: KV streaming: cannot pin %.2f GiB of RAM for a layer's KV copy "
                                 "(%.2f GiB pinned so far) - lower the context, or run without --kv-resident (under "
                                 "WSL the driver pins only about 1 GiB in all)\n", (double) bytes / 1073741824.0,
                                 (double) g_kv_host_bytes / 1073741824.0);
            return 0;
        }
        g_kv_host_bytes += bytes;
        Cursor hc{d};
        if (st.kv_q4) {
            st.host.k_q4 = hc.take<uint8_t>(hrows * q4_row);
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
        } else if (st.kv_int8) {
            st.host.k_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.v_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.k_scale = hc.take<uint16_t>(hrows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
            st.host.v_scale = hc.take<uint16_t>(hrows * (s.head_dim / strata::kernels::KV_Q8_GROUP));
        } else {
            st.host.k_pool = hc.take<uint16_t>(hrows * s.head_dim);
            st.host.v_pool = hc.take<uint16_t>(hrows * s.head_dim);
        }
    }
    // THE ROPE TABLE IS BUILT ON THE HOST IN FLOAT64 and uploaded once, because the reference computes its
    // frequencies in float64 and reproducing that on device means double-precision `pow`/`cos` that need not
    // agree with the host's libm.  A table shorter than the sequence would have the rotation read past it.
    // The process's rope scaling (none by default) is INSIDE the table - the rotation kernels cannot tell.
    if (share_rope == nullptr) {
        std::vector<float> hc((size_t) max_cells * (s.n_rot / 2)), hs((size_t) max_cells * (s.n_rot / 2));
        strata::kernels::build_rope_table((int) s.n_rot, strata::kernels::rope_scaling(), (int) max_cells,
                                          hc.data(), hs.data());
        cudaMemcpy(st.cos_tab, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(st.sin_tab, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
    }
    // the page table starts as the IDENTITY, which is the simplest legal mapping and what a caller that does
    // not page at all wants; a streamed state starts with nothing resident, a ring at `block % n_slots`.
    if (p.mode == 0) {
        std::vector<int32_t> tab((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) i;
        cudaMemcpy(st.page_table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
    } else if (p.mode == 1) {
        strata::kernels::kv_stream_reset(st.map, nullptr);
    } else {
        strata::kernels::kv_ring_table(st.page_table, pages, p.slots, nullptr);
    }
    cudaDeviceSynchronize();
    return c.used;
}

uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        const QsaState* share_rope, int64_t ring_cells) {
    return qsa_state_init_impl(g, max_cells, base, st, share_rope, ring_cells, nullptr, 0);
}

uint64_t qsa_elastic_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                          const QsaState* share_rope, void* pool, int64_t physical_cells) {
    if (!base || !pool || physical_cells <= 0 || physical_cells > max_cells) return 0;
    return qsa_state_init_impl(g, max_cells, base, st, share_rope, 0, pool, physical_cells);
}

void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    const size_t rows = (size_t) st.n_slots * s.n_head_kv * s.page_size;
    if (st.kv_hybrid) {
        cudaMemsetAsync(st.k_q, 0, rows * s.head_dim, cs);
        cudaMemsetAsync(st.k_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
        cudaMemsetAsync(st.v_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
    } else if (st.kv_q4) {
        cudaMemsetAsync(st.k_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
        cudaMemsetAsync(st.v_q4, 0, rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), cs);
    } else if (st.kv_int8) {
        cudaMemsetAsync(st.k_q, 0, rows * s.head_dim, cs);
        cudaMemsetAsync(st.v_q, 0, rows * s.head_dim, cs);
        cudaMemsetAsync(st.k_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
        cudaMemsetAsync(st.v_scale, 0, rows * (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2, cs);
    } else {
        cudaMemsetAsync(st.k_pool, 0, rows * s.head_dim * 2, cs);
        cudaMemsetAsync(st.v_pool, 0, rows * s.head_dim * 2, cs);
    }
    // A streamed state starts over with nothing resident. Its host copy is not cleared (GBs over PCIe per new
    // conversation): no reader names a cell before this sequence has written it, and a block copied in whole
    // carries the unwritten cells past the end, which nothing reads.
    if (st.kv_mode == 1) strata::kernels::kv_stream_reset(st.map, stream);
    cudaMemsetAsync(st.idx_tail, 0, (size_t) (s.idx_block - 1) * s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_dead, 0, (size_t) s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_pooled, 0, (size_t) st.idx_pooled_rows * s.idx_dim * 4, cs);
}

uint64_t qsa_indexer_bytes(const ModelGeometry& g, const QsaState& st) {
    const QsaShapes s = qsa_shapes(g);
    return ((uint64_t) (s.idx_block - 1) * s.idx_dim + (uint64_t) st.idx_pooled_rows * s.idx_dim) * 4 +
           sizeof(int32_t);
}

void qsa_indexer_save(const QsaState& st, const ModelGeometry& g, void* dst, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    uint8_t* p = (uint8_t*) dst;
    const size_t tail = (size_t) (s.idx_block - 1) * s.idx_dim * 4;
    const size_t pooled = (size_t) st.idx_pooled_rows * s.idx_dim * 4;
    cudaMemcpyAsync(p, st.idx_tail, tail, cudaMemcpyDeviceToDevice, cs);
    cudaMemcpyAsync(p + tail, st.idx_pooled, pooled, cudaMemcpyDeviceToDevice, cs);
    cudaMemcpyAsync(p + tail + pooled, st.idx_block_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice, cs);
}

void qsa_indexer_restore(const QsaState& st, const ModelGeometry& g, const void* src, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    const uint8_t* p = (const uint8_t*) src;
    const size_t tail = (size_t) (s.idx_block - 1) * s.idx_dim * 4;
    const size_t pooled = (size_t) st.idx_pooled_rows * s.idx_dim * 4;
    cudaMemcpyAsync(st.idx_tail, p, tail, cudaMemcpyDeviceToDevice, cs);
    cudaMemcpyAsync(st.idx_pooled, p + tail, pooled, cudaMemcpyDeviceToDevice, cs);
    cudaMemcpyAsync(st.idx_block_pos, p + tail + pooled, sizeof(int32_t), cudaMemcpyDeviceToDevice, cs);
}

strata::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) {
    strata::kernels::QsaAttnPools pools;
    pools.page_table = st.page_table;
    if (st.kv_hybrid) { pools.k_q = st.k_q; pools.k_scale = st.k_scale; pools.v_q4 = st.v_q4; }
    else if (st.kv_q4) { pools.k_q4 = st.k_q4; pools.v_q4 = st.v_q4; }
    else if (st.kv_int8) { pools.k_q = st.k_q; pools.v_q = st.v_q; pools.k_scale = st.k_scale; pools.v_scale = st.v_scale; }
    else { pools.k_pool = st.k_pool; pools.v_pool = st.v_pool; }
    return pools;
}

void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream) {
    if (st.kv_mode != 1) return;
    strata::kernels::kv_stream_resolve(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), ids, steps, n_q, cap,
                                       qsa_shapes(g), stream);
}

uint64_t qsa_buffers_bytes(const ModelGeometry& g, int64_t max_cells) {    const QsaShapes s = qsa_shapes(g);    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);    uint64_t n = 0;    n += (uint64_t) q8k_bytes(g.n_embd);    n += (uint64_t) (g.n_embd / 32) * 34;
// block_q8_0
n += (uint64_t) g.n_embd * 2;    n += (uint64_t) g.n_head * 2 * g.head_dim * 4;    n += (uint64_t) g.n_head * g.head_dim * 4;    n += (uint64_t) g.n_head_kv * g.head_dim * 4 * 2;    n += (uint64_t) g.idx_key_dim * 4;    n += (uint64_t) g.idx_q_heads * g.idx_key_dim * 4;    n += (uint64_t) max_cells * 4;    n += (uint64_t) cap * 4;    n += (uint64_t) cap * g.n_head_kv * g.head_dim * 2 * 2;    n += (uint64_t) g.n_head * g.head_dim * 4;
// attn
n += (uint64_t) g.n_head * g.head_dim * 2;
// attn16
n += (uint64_t) g.n_head * g.head_dim * 4;
// attn32
n += (uint64_t) q8k_bytes(g.n_head * g.head_dim);
// attn_q8k
    n += strata::kernels::qsa_decode_attn_scratch_floats(cap, s) * 4 + 16;
    n += (uint64_t)cap * sizeof(int32_t) + 16; // immutable identity selection
    return align_up16(n) + 256;
}
uint64_t qsa_buffers_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers& b) {
    const QsaShapes s = qsa_shapes(g);
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    Cursor c{(uint8_t*) base};
    b.x_q8k = c.take_bytes(q8k_bytes(g.n_embd));
    b.x_q8_0 = c.take_bytes((uint64_t) (g.n_embd / 32) * 34);
    b.x_bf16 = c.take<uint16_t>((uint64_t) g.n_embd);
    b.q_full = c.take<float>((uint64_t) g.n_head * 2 * g.head_dim);
    b.qcur = c.take<float>((uint64_t) g.n_head * g.head_dim);
    b.kcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);
    b.vcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);
    b.idx_raw = c.take<float>((uint64_t) g.idx_key_dim);
    b.q_idx = c.take<float>((uint64_t) g.idx_q_heads * g.idx_key_dim);
    b.cell_scores = c.take<float>((uint64_t) max_cells);
    b.ids = c.take<int32_t>((uint64_t) cap);
    b.identity_ids = c.take<int32_t>((uint64_t) cap);
    b.k_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);
    b.v_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);
    b.attn = c.take<float>((uint64_t) g.n_head * g.head_dim);
    b.attn16 = c.take<uint16_t>((uint64_t) g.n_head * g.head_dim);
    b.attn32 = c.take<float>((uint64_t) g.n_head * g.head_dim);
    b.attn_q8k = c.take_bytes(q8k_bytes(g.n_head * g.head_dim));
    b.attn_scratch = c.take<float>(strata::kernels::qsa_decode_attn_scratch_floats(cap, s));
    std::vector<int32_t> identity((size_t)cap);
    for (int64_t i=0;i<cap;++i) identity[(size_t)i]=(int32_t)i;
    if (cudaMemcpy(b.identity_ids,identity.data(),identity.size()*sizeof(int32_t),cudaMemcpyHostToDevice)!=cudaSuccess) return 0;
    return c.used;
}
// ================================ PER-STAGE TIMING, DEBUG ONLY ================================
//
// **THE ENGINE SPENDS 1.047 ms PER LAYER WITH THE EXPERTS OFF, AND EVERY COST MODEL IN `bench/` PREDICTS LESS
// THAN HALF OF THAT.**  `dense_pass.exe` puts all 302 dense GEMVs at 11.64 ms/token and the 1.377 GiB of
// BF16/F32 weights they exclude at another ~5.9, so ~17.5 ms of the 50.25 ms captured no-pool floor is
// accounted for and ~33 ms is not.  Arithmetic has already discounted the obvious candidates - the GDN
// recurrence moves 6.2 MB of state per token, the QSA attention at 1,024 tokens is 75M MACs over twelve
// layers, and `gr_norm_kernel`'s 4-block launch moves 40 KB - so the attribution has to come from the engine.
//
// Event pairs are recorded per (layer, stage) and read once at the end, so **NOTHING IS SYNCHRONISED DURING
// THE RUN** and the measurement does not perturb what it measures.  That matters here more than usual: a
// per-stage `cudaEventSynchronize` would serialise the pipeline and report the serialised time.
//
// **IT CANNOT BE USED WITH CAPTURED GRAPHS.**  An event record inside a stream capture is silently dropped
// (round 199: 2 nodes for two kernels plus an event record, and the event never completed across a 41 ms
// graph), so this is gated on the `--no-capture` path where the layers are ordinary launches.
constexpr int STAGE_SLOTS = 44;
struct StageTimer {
    bool on=false, samples_on=false, collecting=false;
    cudaEvent_t a[64][STAGE_SLOTS]={},b[64][STAGE_SLOTS]={};
    bool recorded[64][STAGE_SLOTS]={};
    struct Pair { cudaEvent_t start{},stop{}; int slot=-1; bool closed=false; };
    // One pair per invocation, reused only after the tile is drained.
    std::vector<Pair> events;
    size_t used=0, open[64][STAGE_SLOTS]={};
    uint64_t calls[STAGE_SLOTS]={}, measured[STAGE_SLOTS]={};
    const char* names[STAGE_SLOTS]={};
    double prefill_ms[STAGE_SLOTS]={};
    int nslots=0;
};
static StageTimer g_st;

bool stage_timing_enable() {
    if (g_st.on) return true;
    for (int l = 0; l < 64; ++l) {
        for (int s = 0; s < STAGE_SLOTS; ++s) {
            if (cudaEventCreate(&g_st.a[l][s]) != cudaSuccess) return false;
            if (cudaEventCreate(&g_st.b[l][s]) != cudaSuccess) return false;
        }
    }
    g_st.on = true;
    return true;
}

void stage_timing_name(int slot, const char* name) {
    if (slot >= 0 && slot < STAGE_SLOTS) {
        g_st.names[slot] = name;
        if (slot + 1 > g_st.nslots) g_st.nslots = slot + 1;
    }
}

void stage_mark_begin(int64_t layer,int slot,void* stream) {
    if(!g_st.on || layer<0 || layer>=64 || slot<0 || slot>=STAGE_SLOTS) return;
    if(!g_st.collecting || slot<16) { st_begin(layer,slot,stream); return; }
    ++g_st.calls[slot];
    auto& index=g_st.open[layer][slot];
    index=0;
    if(g_st.used==g_st.events.size()) return;
    auto& e=g_st.events[g_st.used];
    if(cudaEventRecord(e.start,(cudaStream_t)stream)!=cudaSuccess) return;
    e.slot=slot; e.closed=false;
    index=++g_st.used;
}
void stage_mark_end(int64_t layer,int slot,void* stream) {
    if(!g_st.on || layer<0 || layer>=64 || slot<0 || slot>=STAGE_SLOTS) return;
    if(!g_st.collecting || slot<16) { st_end(layer,slot,stream); return; }
    auto& index=g_st.open[layer][slot];
    if(!index) return;
    auto& e=g_st.events[index-1];
    e.closed=cudaEventRecord(e.stop,(cudaStream_t)stream)==cudaSuccess;
    index=0;
}
bool stage_timing_prefill_samples_enable() {
    if(!g_st.on || g_st.samples_on) return g_st.samples_on;
    g_st.events.resize(32768);
    for(auto& e:g_st.events) {
        if(cudaEventCreate(&e.start)!=cudaSuccess || cudaEventCreate(&e.stop)!=cudaSuccess) {
            for(auto& pair:g_st.events) {
                if(pair.start) cudaEventDestroy(pair.start);
                if(pair.stop) cudaEventDestroy(pair.stop);
            }
            g_st.events.clear();
            return false;
        }
    }
    return g_st.samples_on=true;
}
void stage_timing_prefill_reset() {
    g_st.collecting=g_st.samples_on;
    g_st.used=0;
    for(auto& row:g_st.open) for(auto& i:row) i=0;
    for(int s=16;s<STAGE_SLOTS;++s) {
        g_st.prefill_ms[s]=0;
        g_st.measured[s]=g_st.calls[s]=0;
    }
}
bool stage_timing_prefill_projections_enable() { return stage_timing_prefill_samples_enable(); }
void stage_mark_prefill_projection_begin(int64_t l,int p,int,void* stream) {
    if(g_st.collecting && p>=0 && p<3) stage_mark_begin(l,36+p,stream);
}
void stage_mark_prefill_projection_end(int64_t l,int p,int,void* stream) {
    if(g_st.collecting && p>=0 && p<3) stage_mark_end(l,36+p,stream);
}
void stage_timing_prefill_accumulate() {
    // Called after the prompt stream's tile completion, including partial tiles.
    for(size_t i=0;i<g_st.used;++i) {
        const auto& e=g_st.events[i];
        float ms=0;
        if(e.closed && cudaEventElapsedTime(&ms,e.start,e.stop)==cudaSuccess) {
            g_st.prefill_ms[e.slot]+=ms;
            ++g_st.measured[e.slot];
        }
    }
    g_st.used=0;
}
void stage_timing_prefill_report(int64_t tokens) {
    g_st.collecting=false;
    const auto* m=g_st.prefill_ms;
    std::fprintf(stderr,"Qwen4 PREFILL_STAGE_PROFILE prompt_tokens=%lld, inclusive stream times\n",(long long)tokens);
    for(int s=16;s<STAGE_SLOTS;++s) if(g_st.calls[s])
        std::fprintf(stderr,"  %2d %-32s %9.3f ms calls=%llu measured=%llu dropped=%llu\n",
            s,g_st.names[s]?g_st.names[s]:"unnamed",m[s],(unsigned long long)g_st.calls[s],
            (unsigned long long)g_st.measured[s],(unsigned long long)(g_st.calls[s]-g_st.measured[s]));
    std::fprintf(stderr,"  mixer parents %.3f ms; GDN residual %.3f ms; QSA residual %.3f ms; HC residual %.3f ms\n",
        m[18]+m[26]+m[27],m[26]-m[20]-m[21]-m[22]-m[23]-m[24]-m[25],
        m[18]-m[19]-m[34]-m[35],m[27]-m[32]-m[33]);
}

static void st_begin(int64_t layer, int slot, void* stream) {
    if (g_st.on && layer < 64) cudaEventRecord(g_st.a[layer][slot], (cudaStream_t) stream);
}

static void st_end(int64_t layer, int slot, void* stream) {
    if (g_st.on && layer < 64) {
        cudaEventRecord(g_st.b[layer][slot], (cudaStream_t) stream);
        g_st.recorded[layer][slot] = true;
    }
}

void stage_timing_report(int64_t n_layers) {
    if (!g_st.on) return;
    cudaDeviceSynchronize();
    double tot[STAGE_SLOTS] = {};
    for (int s = 0; s < std::min(g_st.nslots, 20); ++s) {
        for (int64_t l = 0; l < n_layers && l < 64; ++l) {
            if (!g_st.recorded[l][s]) continue;
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, g_st.a[l][s], g_st.b[l][s]) == cudaSuccess) tot[s] += (double) ms;
        }
    }
    double sum = 0;
    const int nslots = std::min(g_st.nslots, 20);
    for (int s = 0; s < nslots; ++s) sum += tot[s];
    std::fprintf(stderr, "\nper-stage GPU time, summed over %lld layers (one token):\n", (long long) n_layers);
    for (int s = 0; s < nslots; ++s) {
        std::fprintf(stderr, "  %-22s %8.3f ms/token   %6.3f ms/layer   %5.1f%%\n",
                     g_st.names[s] ? g_st.names[s] : "(unnamed)", tot[s], tot[s] / (double) n_layers,
                     sum > 0 ? 100.0 * tot[s] / sum : 0.0);
    }
    std::fprintf(stderr, "  %-22s %8.3f ms/token\n", "sum of stages", sum);
    // ---- THE PER-LAYER SPLIT, because the attention block is 55% of the token and the engine mixes two
    // entirely different attention implementations: GDN on 36 layers and QSA on the twelve where
    // `full_attention_interval` divides the index.  A single total cannot say which one is expensive, and the
    // two have nothing in common to optimise.
    std::fprintf(stderr, "\nper-layer, the attention block (ms).  A `*` marks a QSA layer:\n");
    double gdn = 0, qsa = 0;
    int ng = 0, nq = 0;
    for (int64_t l = 0; l < n_layers && l < 64; ++l) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, g_st.a[l][1], g_st.b[l][1]) != cudaSuccess) continue;
        const bool is_qsa = (l % 4) == 3;
        if (is_qsa) { qsa += ms; ++nq; } else { gdn += ms; ++ng; }
        std::fprintf(stderr, "  %s%2lld %7.3f%s", is_qsa ? "*" : " ", (long long) l, (double) ms,
                     ((l + 1) % 8 == 0) ? "\n" : "");
    }
    std::fprintf(stderr, "\n  GDN: %d layers, %.3f ms total, %.4f ms/layer\n", ng, gdn, ng ? gdn / ng : 0.0);
    std::fprintf(stderr, "  QSA: %d layers, %.3f ms total, %.4f ms/layer\n", nq, qsa, nq ? qsa / nq : 0.0);
}

uint64_t qsa_prefill_buffers_bytes(const ModelGeometry& g, int capacity) {
    if(capacity<1 || capacity>kQsaPrefillWindowMax) return 0;
    const auto s=qsa_shapes(g);
    const int64_t cap=strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells,s);
    const uint64_t kv=(uint64_t)capacity*g.n_head_kv*g.head_dim*4;
    const uint64_t attn_row=(uint64_t)kQsaPrefillAttentionBatch*g.n_head*g.head_dim*4;
    const uint64_t parts[]={(uint64_t)capacity*g.n_embd*4,
        (uint64_t)capacity*g.n_head*2*g.head_dim*4,kv,kv,
        (uint64_t)capacity*g.idx_key_dim*4,
        (uint64_t)capacity*strata::kernels::kStepCount*4,
        (uint64_t)capacity*g.n_head*4,
        (uint64_t)kQsaPrefillAttentionBatch*cap*4,
        attn_row,attn_row,attn_row,
        (uint64_t)kQsaPrefillAttentionBatch*strata::kernels::qsa_decode_attn_scratch_floats(cap,s)*4};
    uint64_t total=0; for(uint64_t n:parts) total+=(n+15)&~uint64_t(15); return total;
}
uint64_t qsa_prefill_buffers_init(const ModelGeometry& g,int capacity,void* base,QsaPrefillBuffers& b,int host_capacity) {
    if(host_capacity==0) host_capacity=capacity;
    if(host_capacity<capacity || host_capacity>kQsaPrefillWindowMax) return 0;
    const uint64_t need=qsa_prefill_buffers_bytes(g,capacity); if(!need || !base) return 0;
    const auto s=qsa_shapes(g);
    const int64_t cap=strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells,s);
    uint8_t* p=static_cast<uint8_t*>(base);
    const auto take=[&](uint64_t bytes) { void* result=p; p+=(bytes+15)&~uint64_t(15); return result; };
    b.mixed=static_cast<float*>(take((uint64_t)capacity*g.n_embd*4));
    b.qfull=static_cast<float*>(take((uint64_t)capacity*g.n_head*2*g.head_dim*4));
    b.k=static_cast<float*>(take((uint64_t)capacity*g.n_head_kv*g.head_dim*4));
    b.v=static_cast<float*>(take((uint64_t)capacity*g.n_head_kv*g.head_dim*4));
    b.idx_raw=static_cast<float*>(take((uint64_t)capacity*g.idx_key_dim*4));
    b.steps=static_cast<int32_t*>(take((uint64_t)capacity*strata::kernels::kStepCount*4));
    b.positions=static_cast<int32_t*>(take((uint64_t)capacity*g.n_head*4));
    b.identity_ids=static_cast<int32_t*>(take((uint64_t)kQsaPrefillAttentionBatch*cap*4));
    const uint64_t attn_row=(uint64_t)kQsaPrefillAttentionBatch*g.n_head*g.head_dim*4;
    b.q_batch=static_cast<float*>(take(attn_row));
    b.attn_batch=static_cast<float*>(take(attn_row));
    b.gated_batch=static_cast<float*>(take(attn_row));
    b.attn_scratch_floats=(uint64_t)kQsaPrefillAttentionBatch*strata::kernels::qsa_decode_attn_scratch_floats(cap,s);
    b.attn_scratch=static_cast<float*>(take(b.attn_scratch_floats*sizeof(float)));
    const int staging_layers=g.qsa_interval>0
        ? std::max(1,(int)((g.n_layers+g.qsa_interval-1)/g.qsa_interval)) : 1;
    const size_t host_rows=(size_t)host_capacity*(size_t)staging_layers;
    if(cudaHostAlloc((void**)&b.host_step,host_rows*(strata::kernels::kStepCount+1)*sizeof(int32_t),
                     cudaHostAllocMapped)!=cudaSuccess) { b={}; return 0; }
    if(cudaHostAlloc((void**)&b.host_pos,host_rows*g.n_head*sizeof(int32_t),cudaHostAllocMapped)!=cudaSuccess) {
        qsa_prefill_buffers_free(b); return 0;
    }
    if(cudaHostAlloc((void**)&b.host_pos_k,host_rows*g.n_head_kv*sizeof(int32_t),cudaHostAllocMapped)!=cudaSuccess) {
        qsa_prefill_buffers_free(b); return 0;
    }
    std::memset(b.host_step,0,host_rows*(strata::kernels::kStepCount+1)*sizeof(int32_t));
    std::memset(b.host_pos,0,host_rows*g.n_head*sizeof(int32_t));
    std::memset(b.host_pos_k,0,host_rows*g.n_head_kv*sizeof(int32_t));
    std::vector<int32_t> identity((size_t)kQsaPrefillAttentionBatch*cap);
    for(int row=0;row<kQsaPrefillAttentionBatch;++row)
        for(int64_t i=0;i<cap;++i) identity[(size_t)row*cap+(size_t)i]=(int32_t)i;
    if(cudaMemcpy(b.identity_ids,identity.data(),identity.size()*sizeof(int32_t),cudaMemcpyHostToDevice)!=cudaSuccess) {
        qsa_prefill_buffers_free(b); return 0;
    }
    b.capacity=capacity; b.host_staging_layers=staging_layers; return need;
}
void qsa_prefill_buffers_free(QsaPrefillBuffers& b) noexcept {
    if(b.host_step) cudaFreeHost(b.host_step);
    if(b.host_pos) cudaFreeHost(b.host_pos);
    if(b.host_pos_k) cudaFreeHost(b.host_pos_k);
    b={};
}

// Declared here because `qsa_layer` is defined above `block_layer_pre`, where the body lives.  The dump buffer
// is a plain host pointer and the copy is a graph node of whichever layer's capture is running, so the helper
// needs nothing from the layer it is called for beyond its index.
static void dump_slot(float* dump, const ModelGeometry& g, int64_t layer, const float* src, uint64_t off,
                      uint64_t n, void* stream);
static bool qsa_layer_impl(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base, const QsaState& st, const QsaBuffers& b, const float* x, float* out, void* stream, std::string& err, float* dump, const float* pre_k, const float* pre_v, const float* pre_qfull, bool prefill_dynamic_attn_capacity = false, float* deferred_output_projection = nullptr, bool state_only = false) {    using namespace strata::kernels;    const QsaShapes s = qsa_shapes(g);    const LayerView v(tables, layer);    const int64_t n_kv = pos + 1;    /* P7 audit: RoPE reads cos/sin row pos_base + pos, and the table holds max_cells rows. */    if ((int64_t) pos_base + pos >= st.max_cells || pos_base < 0) {        err = "qsa_layer: position " + std::to_string((long long) pos_base + pos) + " is outside the RoPE table (" + std::to_string((long long) st.max_cells) + " rows)";        return false;    }    const int64_t width = qsa_selection_width(n_kv, s);    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);
    if (!qsa_pool_fits(st, s, n_kv)) { err = "qsa_layer: KV pool too small"; return false; }
    const bool identity_selection = width == n_kv;
    // A shared scratch buffer can revisit a shorter prefix in the next
    // layer of a boundary-crossing tile, after rollback, or on a new turn.
    // Its mutable sparse IDs may even name future cells in that layer.
    const int32_t* selected_ids = identity_selection ? b.identity_ids : b.ids;
    const bool indexer_needed = st.max_cells > qsa_selection_width(kTopkMaxCells, s);
const auto normalize_rotate = [&](float* data, const WeightRef* norm, int rows, int cols) {
    try {
        if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, RMS_EPS, stream);
        else rms_norm_weighted(data, (const float*) norm->data, rows, cols, RMS_EPS, stream);
        if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), st.pos_dev, stream);
        else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, st.pos_dev, stream);
        return true;
    } catch (const std::exception& error) {
        err = v.name("qsa_norm_rope") + ": " + error.what();
        return false;
    }
};
// ---- resolve every tensor by name, and REFUSE rather than reading a null.  `check_layer` has already
// asserted the shapes at load time; a missing name here is a wiring mistake.
struct Req { const char* suf; };    const WeightRef* w_idxk = v.get("indexer.k_proj.weight");    const WeightRef* w_attnq = v.get("attn_q.weight");    const WeightRef* w_attnk = v.get("attn_k.weight");    const WeightRef* w_attnv = v.get("attn_v.weight");    const WeightRef* w_attno = v.get("attn_output.weight");    const WeightRef* w_idxq = v.get("indexer.q_proj.weight");    const WeightRef* w_qn = v.get("attn_q_norm.weight");    const WeightRef* w_kn = v.get("attn_k_norm.weight");    const WeightRef* w_iqn = v.get("indexer.q_norm.weight");    const WeightRef* w_ikn = v.get("indexer.k_norm.weight");    const char* missing = !w_idxk ? "indexer.k_proj.weight" : !w_attnq ? "attn_q.weight"                          : !w_attnk ? "attn_k.weight" : !w_attnv ? "attn_v.weight"                          : !w_attno ? "attn_output.weight" : !w_idxq ? "indexer.q_proj.weight"                          : !w_qn ? "attn_q_norm.weight" : !w_kn ? "attn_k_norm.weight"                          : !w_iqn ? "indexer.q_norm.weight" : !w_ikn ? "indexer.k_norm.weight" : nullptr;    if (missing) { err = v.name(missing) + " is missing"; return false; }    if (pos < 0 || pos >= st.max_cells) {        err = "qsa_layer: pos " + std::to_string(pos) + " is outside the state's 0.." +              std::to_string(st.max_cells - 1);        return false;    }
// THE TWO BF16 PROJECTIONS: the arena holds them re-rounded to 2 B/elem, which is what `bf16_gemv` wants.
// Reading one as f32 would walk 2x its length inside the arena without faulting.
if (w_idxk->kind != WeightKind::Bf16InF32 || w_idxq->kind != WeightKind::Bf16InF32) {        err = v.name("indexer.*_proj.weight") + " must be engine form 1 (bf16); they are " +              std::to_string((int) w_idxk->kind) + " and " + std::to_string((int) w_idxq->kind);        return false;    }
    if (pre_k && pre_k != b.kcur) cudaMemcpyAsync(b.kcur,pre_k,(size_t)g.n_head_kv*g.head_dim*sizeof(float),cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
    if (pre_v && pre_v != b.vcur) cudaMemcpyAsync(b.vcur,pre_v,(size_t)g.n_head_kv*g.head_dim*sizeof(float),cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
    if (pre_qfull && pre_qfull != b.q_full) cudaMemcpyAsync(b.q_full,pre_qfull,(size_t)g.n_head*2*g.head_dim*sizeof(float),cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
// ---- 1. the three activation formats, once each
if (!w_attnk->native_data || !w_attnv->native_data || !w_attnq->native_data) {
        quantize_q8_K(x, b.x_q8k, g.n_embd, stream);
        quantize_q8_0(x, b.x_q8_0, g.n_embd, stream);
    }
    if (!native_bf16_projections) f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
// ---- 2. the step state: ONE H2D carries every per-token count the kernels need.  Nothing below passes a
// per-token scalar as an argument, which is what keeps this layer capturable.
//
// THE SOURCES ARE `st.host_step`/`st.host_pos`, WHICH LIVE AS LONG AS THE STATE DOES.  A stack array or a
// local vector here would be captured as a dangling POINTER and replayed as garbage - see the note in
// `layer.hpp`.  That is a silent failure, not a fault: the copy succeeds, the counts are wrong, and the
// token that comes out is plausible.
{        qsa_step_fill(st.host_step, pos, s);        for (int64_t h = 0; h < g.n_head; ++h) st.host_pos[h] = (int32_t) (pos_base + pos);
        int32_t* m_step = nullptr;
        int32_t* m_pos = nullptr;
        if (g_publish_kernel && cudaHostGetDevicePointer((void**) &m_step, st.host_step, 0) == cudaSuccess &&
            cudaHostGetDevicePointer((void**) &m_pos, st.host_pos, 0) == cudaSuccess) {
            strata::kernels::copy_i32_from_mapped(st.step, m_step, strata::kernels::kStepCount, stream);
            strata::kernels::copy_i32_from_mapped(st.pos_dev, m_pos, g.n_head, stream);
        } else
        if (cudaMemcpyAsync(st.step, st.host_step, qsa_step_bytes(), cudaMemcpyHostToDevice,                            (cudaStream_t) stream) != cudaSuccess ||            cudaMemcpyAsync(st.pos_dev, st.host_pos, (size_t) g.n_head * 4, cudaMemcpyHostToDevice,                            (cudaStream_t) stream) != cudaSuccess) {            err = "qsa_layer: the step-state upload failed";            return false;        }    }
// ---- 3. the indexer's RAW key: appended before any norm, pooled later once per block
if (indexer_needed) project_bf16(x, b.x_bf16, (const uint16_t*) w_idxk->data, b.idx_raw, g.n_embd, g.idx_key_dim, false, stream);
// ---- 4. K and V, in Q8_K, then norm and rotate K only
    SForm f_o{},f_q{};
    Planes p_o{},p_q{};
    if(!sform_of(*w_attno,f_o,v.name("attn_output.weight"),err) ||
       !sform_of(*w_attnq,f_q,v.name("attn_q.weight"),err) ||
       !plane_ptrs(*w_attno,v.name("attn_output.weight"),p_o,err) ||
       !plane_ptrs(*w_attnq,v.name("attn_q.weight"),p_q,err)) return false;
// k and v, with the activation THIS layer's tensors ask for.  Both are K-quants in every QSA layer of this
// artifact, but the dispatch is here for the same reason it is in `gdn_layer`: the pack decides per tensor,
// and "it happens to be uniform here" is the assumption that was wrong for `attn_q`.
    const auto project_kv=[&](const WeightRef& w,const char* name,float* dst,bool reuse) {
        const int64_t rows=g.n_head_kv*g.head_dim;
        if(w.kind==WeightKind::Bf16InF32 && w.data && !w.quantized()) {
            project_bf16(x,b.x_bf16,static_cast<const uint16_t*>(w.data),dst,g.n_embd,rows,false,stream);
            return true;
        }
        SForm f{}; Planes p{};
        return sform_of(w,f,v.name(name),err) && plane_ptrs(w,v.name(name),p,err) &&
            gemv_quantized(w,p,f,b.x_q8_0,b.x_q8k,dst,g.n_embd,rows,v.name(name),stream,err,x,reuse);
    };
    if(!pre_k && !project_kv(*w_attnk,"attn_k.weight",b.kcur,false)) return false;
    if(!pre_v && !project_kv(*w_attnv,"attn_v.weight",b.vcur,!pre_k && w_attnk->native_data && w_attnv->native_data)) return false;
    dump_slot(dump, g, layer, b.vcur,                            (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim,                            (uint64_t) g.n_head_kv * g.head_dim, stream);    if (!normalize_rotate(b.kcur, w_kn, (int) g.n_head_kv, (int) g.head_dim)) return false;
// ---- 5. into the cache, and the indexer's append (which pools AND rotates on a block completion).
// EVERY ENTRY POINT FROM HERE ON IS THE CAPTURABLE ONE: the per-token counts come from `st.step` and every
// launch is sized from a capacity in `st`/`b`, so this sequence can be captured and replayed.  The
// host-scalar wrappers would be correct here today and silently wrong in a graph.
if (st.kv_hybrid) {
    // K8V4: only V is rotated (kv_q4.hpp's H); the scores pair unrotated q with unrotated INT8 K, and the
    // output - a mix of rotated values - is rotated back after attention. Each append/gather call folds the
    // unused half's lanes onto the used pool (a bit-identical duplicate write), so no kernel variants exist.
    strata::kernels::fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
    kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, st.step, b.kcur, b.kcur, s, stream, nullptr);   // mode 0: no host mirror
    strata::kernels::kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, st.step, b.vcur, b.vcur, s, stream, nullptr);
} else if (st.kv_q4) {
    strata::kernels::fwht256_inplace_cuda(b.kcur, g.n_head_kv, stream);   // Q4_0: rotated K and V (kv_q4.hpp)
    strata::kernels::fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
    strata::kernels::kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, st.step, b.kcur, b.vcur, s, stream, &st.host);
} else if (st.kv_int8) kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, st.step, b.kcur, b.vcur, s, stream, &st.host);    else kv_append_step(st.k_pool, st.v_pool, st.page_table, st.step, b.kcur, b.vcur, s, stream, &st.host);    {        const uint64_t nvk = (uint64_t) g.n_head_kv * g.head_dim;        const uint64_t base = (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim + 2 * nvk + 8;        if (!st.kv_int8 && !st.kv_hybrid) dump_slot(dump, g, layer, (const float*) st.k_pool, base, nvk / 2, stream);        if (!st.kv_int8 && !st.kv_hybrid) dump_slot(dump, g, layer, (const float*) st.v_pool, base + nvk / 2, nvk / 2, stream);        dump_slot(dump, g, layer, b.vcur, base + nvk, nvk, stream);        dump_slot(dump, g, layer, b.kcur, base + 2 * nvk, nvk, stream);    }    {        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};        if (indexer_needed) {
            if (native_qsa_indexer_enabled()) {
                try {
                    native_qsa_indexer_append(b.idx_raw, st.step + kStepPos, pos_base,
                        (const float*) w_ikn->data, RMS_EPS, ib, s, st.max_cells, rope_scaling(), stream);
                } catch (const std::exception& error) { err = v.name("native_indexer") + ": " + error.what(); return false; }
            } else indexer_key_append(b.idx_raw, st.pos_dev, pos_base, (const float*) w_ikn->data, RMS_EPS, ib, s,
                                      st.cos_tab, st.sin_tab, stream);
        }
    }
// A resident MTP append already completed every persistent state update.
// Query selection and attention only produce the next prediction.
if (state_only) return true;
// ---- 6. the query projection, and the HALF-SPLIT into q and gate.
//
// **`attn_q` IS *NOT* ALWAYS Q2_0.**  It is Q2_0 on TWO of the twelve QSA layers, Q3_K on six and IQ4_XS on
// four, and this line used to call `s2_gemv_q8` unconditionally - so TEN of the twelve layers decoded an
// S4 code plane with a Q8_0 activation.  Both are "a quantized activation", both produce a plausible
// vector, and the difference is 0.6-1.4%.
if (!pre_qfull && !gemv_quantized(*w_attnq, p_q, f_q, b.x_q8_0, b.x_q8k, b.q_full, g.n_embd, g.n_head * 2 * g.head_dim,                        v.name("attn_q.weight"), stream, err, x, w_attnv->native_data && w_attnq->native_data)) return false;
// The same 256-wide Qwen4 kernel used by prompt processing can handle
// the current token's heads using the positions uploaded earlier in this step.
static const bool fused_decode_q=qwen4_env_enabled("STRATA_QWEN4_DECODE_QUERY_FUSE");
if (fused_decode_q && g.head_dim==256 && s.n_rot==64 &&
    !native_qsa_enabled() && !native_rope_enabled()) {
    qsa_prepare_query(b.q_full,b.qcur,(const float*)w_qn->data,(int)g.n_head,
                      st.cos_tab,st.sin_tab,st.pos_dev,stream);
} else {
    if (cudaMemcpy2DAsync(b.qcur, (size_t) g.head_dim * 4, b.q_full, (size_t) g.head_dim * 2 * 4,
                          (size_t) g.head_dim * 4, (size_t) g.n_head, cudaMemcpyDeviceToDevice,
                          (cudaStream_t) stream) != cudaSuccess) {
        err = "qsa_layer: the q/gate split failed";
        return false;
    }
    if (!normalize_rotate(b.qcur, w_qn, (int) g.n_head, (int) g.head_dim)) return false;
}
// ---- 7. the indexer's query: BF16, then norm and rotate
if (!identity_selection) {
    project_bf16(x, b.x_bf16, (const uint16_t*) w_idxq->data, b.q_idx, g.n_embd, g.idx_q_heads * g.idx_key_dim, false, stream);
    if (!normalize_rotate(b.q_idx, w_iqn, (int) g.idx_q_heads, (int) g.idx_key_dim)) return false;
}
// ---- 8. score, select, gather, attend.  `max_blocks` and `cap` are CAPACITIES from the state, not this
// token's counts: a grid or a shared-memory size that follows the sequence length is baked into a captured
// graph, and the kernels guard for the surplus.    const
int64_t max_blocks = (st.max_cells / s.idx_block) + 2;
    stage_mark_begin(layer,16,stream);
    if (!identity_selection) {
        if (g_fast_select) {
            // Plan v0.3 P7: block-level FP32 scores and a radix selection over blocks (qsa_select.hpp).
            qsa_block_scores(st.idx_pooled, st.idx_dead, b.q_idx, st.step, 1, max_blocks, s, b.cell_scores, stream);
            qsa_block_topk(b.cell_scores, st.step, 1, max_blocks, cap, s, b.ids, stream);
        } else {
            qsa_index_step(st.idx_pooled, b.q_idx, nullptr, s, st.step, max_blocks, b.cell_scores, stream);
            topk_512_step(b.cell_scores, s, cap, st.step, b.ids, stream);
        }
    }
    // KV streaming: every block the selection names is made resident before anything reads it
    qsa_kv_resolve(st, g, selected_ids, st.step, 1, cap, stream);
    stage_mark_end(layer,16,stream);
    if (st.kv_q4) strata::kernels::fwht256_inplace_cuda(b.qcur, g.n_head, stream);   // <Hq, Hk> = <q, k>
    if (g_fast_attn && !native_flash_attn_short && dump == nullptr) {
        const strata::kernels::QsaAttnPools pools = qsa_attn_pools(st);
        stage_mark_begin(layer,17,stream);
        // Decode keeps a graph-stable grid sized to the model's max selection width. During prompt prefill,
        // this scalar fallback is not captured and the current causal selection width is sufficient: all
        // later chunks are empty and the merge kernel ignores their (-FLT_MAX, 0) partials.
        strata::kernels::qsa_decode_attn_step(b.qcur, pools, selected_ids, st.step, prefill_dynamic_attn_capacity ? width : cap, s, b.attn_scratch, b.attn, stream);
        stage_mark_end(layer,17,stream);
    } else {
    if (st.kv_hybrid) {
        kv_gather_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, selected_ids, st.step, cap, s,
                          b.k_scratch, b.k_scratch, stream);
        strata::kernels::kv_gather_q4_step(st.v_q4, st.v_q4, st.page_table, selected_ids, st.step, cap, s,
                                           b.v_scratch, b.v_scratch, stream);
    }
    else if (st.kv_q4) strata::kernels::kv_gather_q4_step(st.k_q4, st.v_q4, st.page_table, selected_ids, st.step, cap, s, b.k_scratch, b.v_scratch, stream);
    else if (st.kv_int8) kv_gather_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, selected_ids, st.step, cap, s,                                 b.k_scratch, b.v_scratch, stream);    else kv_gather_step(st.k_pool, st.v_pool, st.page_table, selected_ids, st.step, cap, s, b.k_scratch, b.v_scratch,                   stream);    if (native_flash_attn_short) {
    if (st.max_cells < 1 || st.max_cells > 256 || !st.attention_status || !st.host_step) {
        err = v.name("native_flash_attn") + ": short adapter requires context <=256 and persistent status storage";
        return false;
    }
    try {
        native_flash_attn_short_step(b.qcur, b.k_scratch, b.v_scratch, st.step, cap,
            (int) st.max_cells, s, b.attn, st.attention_status, nullptr, stream);
    } catch (const std::exception& error) { err = v.name("native_flash_attn") + ": " + error.what(); return false; }
    if (cudaMemcpyAsync(st.host_step + kStepCount, st.attention_status, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess) {
        err = v.name("native_flash_attn") + ": status readback failed"; return false;
    }
} else qsa_attend_step(b.qcur, b.k_scratch, b.v_scratch, st.step, cap, s, b.attn, nullptr, stream);
    }
    if (st.kv_q4 || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(b.attn, g.n_head, stream);   // the output back: H is self-inverse
    dump_slot(dump, g, layer, b.attn, (uint64_t) 2 * g.n_embd + 2 * g.hc,                            (uint64_t) g.n_head * g.head_dim, stream);    {        const uint64_t vs = (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim +                            (uint64_t) 2 * g.n_head_kv * g.head_dim;        dump_slot(dump, g, layer, (const float*) b.v_scratch, vs,                            (uint64_t) g.n_head_kv * g.head_dim / 2, stream);        dump_slot(dump, g, layer, (const float*) selected_ids, vs + (uint64_t) g.n_head_kv * g.head_dim / 2, 4, stream);        dump_slot(dump, g, layer, (const float*) st.step,                            vs + (uint64_t) g.n_head_kv * g.head_dim / 2 + 4, 4, stream);    }
// ---- 9. Gate the attention output before its projection. Native CUDA keeps F32
// sigmoid/multiply arithmetic and uses Q8_1 for the native quantized projection.
// The canonical fallback retains its prior FP64 gate and Q8_K projection.
try {
    if (native_qsa_enabled()) native_qsa_gate_apply(b.attn, b.q_full, b.attn32, (int) g.n_head, (int) g.head_dim, stream);
    else qsa_gate_apply_f32(b.attn, b.q_full, s, b.attn32, stream);
} catch (const std::exception& error) { err = v.name("qsa_gate") + ": " + error.what(); return false; }
    if (deferred_output_projection != nullptr) {
        if (deferred_output_projection == b.attn32) return true;
        if (cudaMemcpyAsync(deferred_output_projection, b.attn32,
                            (size_t) g.n_head * g.head_dim * sizeof(float),
                            cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess) {
            err = v.name("attn_output") + ": deferred projection staging copy failed";
            return false;
        }
        return true;
    }
    if (!w_attno->native_data) quantize_q8_K(b.attn32, b.attn_q8k, g.n_head * g.head_dim, stream);    if (w_attno->native_data) {
    if (!gemv_quantized(*w_attno, p_o, f_o, nullptr, b.attn_q8k, out,
        g.n_head * g.head_dim, g.n_embd, v.name("attn_output.weight"), stream, err, b.attn32)) return false;
} else {
    s_gemv_q8k_split(b.attn_q8k, p_o.codes, p_o.scales, p_o.offset, out,
                    g.n_head * g.head_dim, g.n_embd, f_o, stream);
}    return true;}
bool qsa_layer(const WeightTable& tables,const ModelGeometry& g,int64_t layer,int64_t pos,int32_t pos_base,
               const QsaState& st,const QsaBuffers& b,const float* x,float* out,void* stream,
               std::string& err,float* dump) {
    return qsa_layer_impl(tables,g,layer,pos,pos_base,st,b,x,out,stream,err,dump,nullptr,nullptr,nullptr);
}
bool qsa_mtp_append(const WeightTable& tables,const ModelGeometry& g,int64_t pos,
                    const QsaState& st,const QsaBuffers& b,const float* mixed,void* stream,std::string& err) {
    if(st.kv_mode!=0 || !mixed) {
        err="qsa_mtp_append: resident KV and mixed input required"; return false;
    }
    return qsa_layer_impl(tables,g,g.n_layers,pos,0,st,b,mixed,nullptr,stream,err,
                          nullptr,nullptr,nullptr,nullptr,false,nullptr,true);
}
bool qsa_verify_eligible(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int tokens) {
    if (tokens < 2 || tokens > 4 || g_fused_gr || !strata::kernels::native_mmvq_multi_exact() ||
        g.n_embd != 2048 || g.n_head != 16 || g.n_head_kv != 2 || g.head_dim != 256 ||
        layer < 0 || layer >= g.n_layers || !is_qsa_layer(g, layer)) return false;
    const LayerView v(tables, layer);
    // UD-IQ3_S has four Q6_K projections. Keep heterogeneous and BF16 layers scalar.
    return verify_weight(v.get("attn_q.weight"), 14, 2048, 8192) &&
           verify_weight(v.get("attn_k.weight"), 14, 2048, 512) &&
           verify_weight(v.get("attn_v.weight"), 14, 2048, 512) &&
           verify_weight(v.get("attn_output.weight"), 14, 4096, 2048);
}

bool qsa_verify_project(const WeightTable& tables, const ModelGeometry& g, int64_t layer,
                        const BlockBuffers* bb, int tokens, void* scratch, void* stream, std::string& err) {
    if (!bb || !scratch || !qsa_verify_eligible(tables, g, layer, tokens)) {
        err = "qsa_verify_project: missing buffers or unsupported projections";
        return false;
    }
    const LayerView v(tables, layer);
    auto* q = static_cast<float*>(scratch);
    auto* k = q + tokens * 8192;
    auto* xq = verify_gated(scratch, tokens);
    try {
        verify_quantize_inputs(bb, tokens, scratch, stream);
        const auto project = [&](const char* name, float* out, int n) {
            const auto* w = v.get(name);
            strata::kernels::native_mmvq(w->native_type, w->native_data, xq, out, 2048, n, tokens, stream);
        };
        project("attn_q.weight", q, 8192);
        project("attn_k.weight", k, 512);
        project("attn_v.weight", k + tokens * 512, 512);
    } catch (const std::exception& e) {
        err = std::string("qsa_verify_project: ") + e.what();
        return false;
    }
    return true;
}

bool qsa_verify_row(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos,
                    int32_t pos_base, const QsaState& qs, const QsaBuffers& qb, const BlockBuffers& bb,
                    int row, int tokens, void* scratch, void* host_rows, void* stream, std::string& err) {
    if (!host_rows || !scratch || tokens < 2 || tokens > 4 || row < 0 || row >= tokens) {
        err = "qsa_verify_row: missing buffers or invalid row";
        return false;
    }
    // The mapped uploads can still be pending when the next row is prepared.
    // Keep host sources distinct until the layer's router completion event.
    QsaState state = qs;
    state.host_step = static_cast<int32_t*>(host_rows) + row * 2048;
    state.host_pos = state.host_step + strata::kernels::kStepCount + 1;
    // K is normalized and rotated in place. Its row belongs only to this step.
    QsaBuffers b = qb;
    auto* q = static_cast<float*>(scratch);
    b.q_full = q + row * 8192;
    b.kcur = q + tokens * 8192 + row * 512;
    b.vcur = b.kcur + tokens * 512;
    b.attn32 = verify_gated(scratch, tokens) + row * 4096;
    return qsa_layer_impl(tables, g, layer, pos, pos_base, state, b, bb.mixed, bb.block_out, stream, err,
                          bb.dump, b.kcur, b.vcur, b.q_full, false, b.attn32);
}

bool qsa_verify_sparse(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos,
                       int32_t pos_base, const QsaState& st, const QsaBuffers& qb, const BlockBuffers* bb,
                       int tokens, void* scratch, void* host_rows, void* stream, std::string& err,
                       const std::function<void(int)>& save_state) {
    using namespace strata::kernels;
    err.clear();
    const auto s=qsa_shapes(g);
    const int64_t cap=qsa_selection_width(kTopkMaxCells,s);
    if(!bb || !scratch || !host_rows || !stream || !save_state || !native_bf16_projections ||
       !g_fast_select || !g_fast_attn || native_flash_attn_short || st.kv_mode!=0 || st.host.present() ||
       !st.kv_int8 || st.kv_q4 || st.kv_hybrid || !st.k_q || !st.v_q || !st.k_scale || !st.v_scale ||
       !st.page_table || !st.idx_tail || !st.idx_dead || !st.idx_pooled || !st.idx_block_pos ||
       g.idx_q_heads!=4 || g.idx_key_dim!=128 || s.idx_block!=4 || s.n_rot!=64 || cap!=2051 ||
       pos_base!=0 || pos<0 || pos+tokens<=cap || pos+tokens>st.max_cells ||
       !qsa_verify_eligible(tables,g,layer,tokens) || !qsa_pool_fits(st,s,pos+tokens) ||
       !qb.k_scratch || qb.v_scratch!=qb.k_scratch+cap*512) return false;
    const LayerView v(tables,layer);
    const auto* ik=v.get("indexer.k_proj.weight");
    const auto* iq=v.get("indexer.q_proj.weight");
    const auto* ikn=v.get("indexer.k_norm.weight");
    const auto* iqn=v.get("indexer.q_norm.weight");
    const auto* kn=v.get("attn_k_norm.weight");
    const auto* qn=v.get("attn_q_norm.weight");
    if(!ik || !ik->data || ik->kind!=WeightKind::Bf16InF32 ||
       !iq || !iq->data || iq->kind!=WeightKind::Bf16InF32 ||
       !ikn || !ikn->data || !iqn || !iqn->data || !kn || !kn->data || !qn || !qn->data)
        return false;

    // The direct INT8 reader never gathers K/V. Borrow both consecutive
    // gather buffers for partial sums and all temporary verification rows.
    // Scores are consumed before the split attention overwrites them.
    const int64_t pitch=(pos+tokens)/s.idx_block+1;
    const uint64_t partials=qsa_decode_attn_scratch_floats(cap,s);
    if(uint64_t(pitch)>partials) return false;
    Cursor c{reinterpret_cast<uint8_t*>(qb.k_scratch)};
    auto* work=c.take<float>(tokens*partials);
    auto* ids=c.take<int32_t>(tokens*cap);
    auto* raw=c.take<float>(tokens*128);
    auto* query=c.take<float>(tokens*512);
    auto* q=c.take<float>(tokens*4096);
    auto* attn=c.take<float>(tokens*4096);
    constexpr int header=kStepCount+2+4+16;
    auto* steps=c.take<int32_t>(tokens*header);
    if(c.used>2*cap*512*sizeof(uint16_t)) return false;
    const auto* kp=steps+tokens*kStepCount;
    const auto* ip=kp+tokens*2;
    const auto* qp=ip+tokens*4;
    auto* qfull=static_cast<float*>(scratch);
    auto* k=qfull+tokens*8192;
    auto* val=k+tokens*512;
    auto* gated=verify_gated(scratch,tokens);
    const float* inputs[4]{};
    float* keys[4]{};
    float* queries[4]{};
    for(int t=0;t<tokens;++t) {
        if(bb[t].dump || !bb[t].mixed) return false;
        inputs[t]=bb[t].mixed;
        keys[t]=raw+t*128;
        queries[t]=query+t*512;
    }
    auto* h=static_cast<int32_t*>(host_rows);
    for(int t=0;t<tokens;++t) {
        qsa_step_fill(h+t*kStepCount,pos+t,s);
        std::fill_n(h+tokens*kStepCount+t*2,2,int32_t(pos+t));
        std::fill_n(h+tokens*(kStepCount+2)+t*4,4,int32_t(pos+t));
        std::fill_n(h+tokens*(kStepCount+6)+t*16,16,int32_t(pos+t));
    }
    const auto cs=static_cast<cudaStream_t>(stream);
    auto check=[](cudaError_t e) {
        if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    };
    auto prepare=[&](float* x, const WeightRef* norm, int rows, int width, const int32_t* positions) {
        auto* gamma=static_cast<const float*>(norm->data);
        if(native_qsa_enabled()) native_qsa_rms_norm_weighted(x,gamma,x,width,rows,RMS_EPS,stream);
        else rms_norm_weighted(x,gamma,rows,width,RMS_EPS,stream);
        if(native_rope_enabled())
            native_rope_apply(x,x,rows,width,(int)s.n_rot,rope_scaling(),positions,stream);
        else rope_neox_apply(x,x,rows,width,(int)s.n_rot,st.cos_tab,st.sin_tab,positions,stream);
    };
    try {
        int32_t* mapped=nullptr;
        if(g_publish_kernel && cudaHostGetDevicePointer((void**)&mapped,h,0)==cudaSuccess)
            copy_i32_from_mapped(steps,mapped,tokens*header,stream);
        else check(cudaMemcpyAsync(steps,h,tokens*header*sizeof(int32_t),cudaMemcpyHostToDevice,cs));
        prepare(k,kn,tokens*2,256,kp);
        kv_append_q8_batch(st.k_q,st.v_q,st.k_scale,st.v_scale,st.page_table,pos,k,val,tokens,s,stream);
        bf16_gemv_fp32_mmvf_multi_ptrs(inputs,static_cast<const uint16_t*>(ik->data),keys,
                                      2048,128,tokens,4,stream);
        // Only the indexer is recurrent. Save every requested prefix before
        // appending the next key. KV rows are append-only, masked by steps.
        const QsaIndexerBuffers ib{st.idx_tail,st.idx_dead,st.idx_pooled,st.idx_block_pos};
        for(int t=0;t<tokens;++t) {
            const auto* p=steps+t*kStepCount+kStepPos;
            const auto* w=static_cast<const float*>(ikn->data);
            if(native_qsa_indexer_enabled())
                native_qsa_indexer_append(keys[t],p,pos_base,w,RMS_EPS,ib,s,st.max_cells,rope_scaling(),stream);
            else indexer_key_append(keys[t],p,pos_base,w,RMS_EPS,ib,s,st.cos_tab,st.sin_tab,stream);
            save_state(t);
        }
        bf16_gemv_fp32_mmvf_multi_ptrs(inputs,static_cast<const uint16_t*>(iq->data),queries,
                                      2048,512,tokens,4,stream);
        prepare(query,iqn,tokens*4,128,ip);
        // Per-row n_bid forces the final partial block to use idx_dead even if
        // a later row completed it. TopK emits identity IDs below the cutoff.
        qsa_block_scores(st.idx_pooled,st.idx_dead,query,steps,tokens,pitch,s,work,stream);
        qsa_block_topk(work,steps,tokens,pitch,cap,s,ids,stream,true);
        static const bool fused=qwen4_env_enabled("STRATA_QWEN4_DECODE_QUERY_FUSE");
        if(fused && !native_qsa_enabled() && !native_rope_enabled())
            qsa_prepare_query(qfull,q,static_cast<const float*>(qn->data),tokens*16,
                              st.cos_tab,st.sin_tab,qp,stream);
        else {
            check(cudaMemcpy2DAsync(q,256*sizeof(float),qfull,512*sizeof(float),256*sizeof(float),
                                    tokens*16,cudaMemcpyDeviceToDevice,cs));
            prepare(q,qn,tokens*16,256,qp);
        }
        QsaGateTile mode{};
        mode.decode_order=true;
        qsa_decode_attn_batch(q,qsa_attn_pools(st),ids,steps,cap,s,work,attn,tokens,stream,cap,mode);
        if(native_qsa_enabled()) native_qsa_gate_apply_multi(attn,qfull,gated,16,256,tokens,stream);
        else qsa_gate_apply_f32_multi(attn,qfull,s,gated,tokens,stream);
    } catch(const std::exception& e) {
        err=std::string("qsa_verify_sparse: ")+e.what();
        return false;
    }
    return true;
}

bool verify_mixer_output(const WeightTable& tables, const ModelGeometry& g, int64_t layer,
                         const BlockBuffers* bb, int tokens, void* scratch, void* stream, std::string& err) {
    using namespace strata::kernels;
    if (!bb || !scratch || tokens < 2 || tokens > 4 || layer < 0 || layer >= g.n_layers ||
        g.n_embd != 2048 || g_fused_gr) {
        err = "verify_mixer_output: invalid window or missing buffers";
        return false;
    }
    const bool qsa = is_qsa_layer(g, layer);
    const auto* w = LayerView(tables, layer).get(qsa ? "attn_output.weight" : "ssm_out.weight");
    if (!verify_weight(w, qsa ? 14 : 13, 4096, 2048)) {
        err = "verify_mixer_output: unsupported output projection";
        return false;
    }
    auto* projected = static_cast<float*>(scratch) + tokens * 2048;
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    try {
        native_quantize_q8_1(verify_gated(scratch, tokens), scratch, 4096, tokens, stream);
        native_mmvq(w->native_type, w->native_data, scratch, projected, 4096, 2048, tokens, stream);
        if (gr_write_multi_supported(gs, tokens)) {
            std::array<GrWriteMultiArgs, 4> args{};
            for (int t = 0; t < tokens; ++t)
                args[t] = {bb[t].R, projected + t * 2048, bb[t].inject, bb[t].R};
            gr_write_multi(args.data(), tokens, gs, stream);
        } else {
            for (int t = 0; t < tokens; ++t)
                gr_write(bb[t].R, projected + t * 2048, bb[t].inject, gs, bb[t].R, stream);
        }
    } catch (const std::exception& e) {
        err = std::string("verify_mixer_output: ") + e.what();
        return false;
    }
    return true;
}

bool qsa_layer_prefill_eligible(const WeightTable& tables,int64_t layer,int tokens) {
    using namespace strata::kernels;
    if(tokens<2 || tokens>kQsaPrefillTileMax || !native_mmvq_multi_exact()) return false;
    const LayerView v(tables,layer);
    int bf16_kv=0;
    for(const char* name:{"attn_k.weight","attn_v.weight","attn_q.weight"}) {
        const WeightRef* w=v.get(name);
        if(w && w->kind==WeightKind::Bf16InF32 && w->data && !w->quantized() &&
           native_bf16_projections && std::strcmp(name,"attn_q.weight")!=0) {
            ++bf16_kv;
            continue;
        }
        if(!w || !w->native_data || !w->native_q8_1 || !native_mmvq_supported(w->native_type)) return false;
    }
    return bf16_kv!=1;
}
bool qsa_layer_prefill(const WeightTable& tables,const ModelGeometry& g,int64_t layer,int64_t pos,int32_t pos_base,
                       const QsaState& st,const QsaBuffers& b,const float* mixed,float* out,int tokens,
                       QsaPrefillBuffers& scratch,void* stream,std::string& err,float* const* dumps,bool state_only) {
    using namespace strata::kernels;
    struct QsaPrefillStageScope {
        int64_t layer; void* stream;
        QsaPrefillStageScope(int64_t l,void* s):layer(l),stream(s) { stage_mark_begin(layer,18,stream); }
        ~QsaPrefillStageScope() { stage_mark_end(layer,18,stream); }
    } qsa_prefill_stage_scope(layer,stream);
    if(!qsa_layer_prefill_eligible(tables,layer,tokens) || !mixed || (!state_only && !out) || scratch.capacity<tokens ||
       !scratch.qfull || !scratch.k || !scratch.v || !scratch.host_step || !scratch.host_pos) {
        err="qsa_layer_prefill: unsupported projection layout or insufficient tile scratch"; return false;
    }
    if(state_only && (layer!=g.n_layers || dumps || mixed!=scratch.mixed || st.kv_mode ||
       st.kv_q4 || st.kv_hybrid || pos<0 || pos_base<0 || pos+pos_base+tokens>st.max_cells)) {
        err="qsa_layer_prefill: invalid MTP state-only tile"; return false;
    }
    if (!qsa_pool_fits(st, qsa_shapes(g), pos + tokens)) {
        err = "qsa_layer_prefill: KV pool too small"; return false;
    }
    if(qwen4_env_enabled("STRATA_QWEN4_QSA_ENTRY_SYNC") &&
       cudaStreamSynchronize((cudaStream_t)stream)!=cudaSuccess) {
        err="qsa_layer_prefill: diagnostic entry fence failed"; return false;
    }
    const LayerView v(tables,layer);
    const WeightRef* wk=v.get("attn_k.weight"); const WeightRef* wv=v.get("attn_v.weight");
    const WeightRef* wq=v.get("attn_q.weight");
    try {
        // The Pascal multi-column MMVQ contract tops out at 16 rows. Keep that
        // fast projection tile while carrying the causal QSA sequence in a
        // larger causal tile.
        const bool bf16_kv=wk->kind==WeightKind::Bf16InF32 && !wk->quantized();
        const int projection_cols=bf16_kv?qwen4_prefill_mmvq_columns(wq->native_type):
            std::min({qwen4_prefill_mmvq_columns(wk->native_type),
            qwen4_prefill_mmvq_columns(wv->native_type),qwen4_prefill_mmvq_columns(wq->native_type)});
        const bool shared_q8_1=wk->native_q8_1==wv->native_q8_1 && wk->native_q8_1==wq->native_q8_1;
        const int kv_rows=(int)(g.n_head_kv*g.head_dim);
        const int q_rows=(int)(g.n_head*2*g.head_dim);
        if(bf16_kv) {
            bf16_gemv_fp32_mmvf_multi(mixed,g.n_embd,static_cast<const uint16_t*>(wk->data),
                                      scratch.k,kv_rows,g.n_embd,kv_rows,tokens,stream);
            bf16_gemv_fp32_mmvf_multi(mixed,g.n_embd,static_cast<const uint16_t*>(wv->data),
                                      scratch.v,kv_rows,g.n_embd,kv_rows,tokens,stream);
        }
        const bool packed=!state_only && scratch.dense_in && tokens>=32 &&
            scratch.dense_in(scratch.dense_context,*wq,mixed,scratch.qfull,tokens,g.n_embd,q_rows,stream,false) &&
            (bf16_kv || (scratch.dense_in(scratch.dense_context,*wk,mixed,scratch.k,tokens,g.n_embd,kv_rows,stream,
                             wk->native_type==wq->native_type) &&
            scratch.dense_in(scratch.dense_context,*wv,mixed,scratch.v,tokens,g.n_embd,kv_rows,stream,
                             wv->native_type==wk->native_type)));
        // A state-only MTP tile never consumes the query projection.
        // Borrow its output for a single Q8_1 conversion shared by both K/V.
        const bool pack_kv=state_only && !bf16_kv && qwen4_env_enabled("STRATA_QWEN4_MTP_PACK_TILE") &&
            native_q8_1_bytes((int)g.n_embd,1)<=size_t(q_rows)*sizeof(float);
        if(pack_kv) native_quantize_q8_1(mixed,scratch.qfull,(int)g.n_embd*tokens,1,stream);
        for(int first=0;!packed && !(bf16_kv && state_only) && first<tokens;) {
            const int count=qwen4_prefill_mmvq_count(first,tokens,projection_cols);
            const float* x=mixed+(size_t)first*g.n_embd;
            if(bf16_kv) {
                qwen4_prefill_quantize(wq->native_type,x,wq->native_q8_1,(int)g.n_embd,count,stream);
                qwen4_native_mmvq_prefill(wq->native_type,wq->native_data,wq->native_q8_1,
                    scratch.qfull+(size_t)first*q_rows,(int)g.n_embd,q_rows,count,stream);
                first+=count;
                continue;
            }
            void* k_input=wk->native_q8_1;
            if(pack_kv) k_input=reinterpret_cast<uint8_t*>(scratch.qfull)+size_t(first)*native_q8_1_bytes((int)g.n_embd,1);
            else qwen4_prefill_quantize(wk->native_type,x,k_input,(int)g.n_embd,count,stream);
            qwen4_native_mmvq_prefill(wk->native_type,wk->native_data,k_input,
                        scratch.k+(size_t)first*g.n_head_kv*g.head_dim,
                        (int)g.n_embd,(int)(g.n_head_kv*g.head_dim),count,stream);
            if(!pack_kv && !shared_q8_1) native_quantize_q8_1(x,wv->native_q8_1,(int)g.n_embd,count,stream);
            qwen4_native_mmvq_prefill(wv->native_type,wv->native_data,(pack_kv || shared_q8_1)?k_input:wv->native_q8_1,
                        scratch.v+(size_t)first*g.n_head_kv*g.head_dim,
                        (int)g.n_embd,(int)(g.n_head_kv*g.head_dim),count,stream);
            if(state_only) { first+=count; continue; }
            if(!shared_q8_1) native_quantize_q8_1(x,wq->native_q8_1,(int)g.n_embd,count,stream);
            qwen4_native_mmvq_prefill(wq->native_type,wq->native_data,shared_q8_1?wk->native_q8_1:wq->native_q8_1,
                        scratch.qfull+(size_t)first*g.n_head*2*g.head_dim,
                        (int)g.n_embd,(int)(g.n_head*2*g.head_dim),count,stream);
            first+=count;
        }
    } catch(const std::exception& e) { err=std::string("qsa_layer_prefill projection: ")+e.what(); return false; }

    const auto shapes=qsa_shapes(g);
    const int64_t cap=qsa_selection_width(kTopkMaxCells,shapes);
    const WeightRef* w_kn=v.get("attn_k_norm.weight");
    const WeightRef* w_qn=v.get("attn_q_norm.weight");
    const WeightRef* w_out=v.get("attn_output.weight");
    const WeightRef* w_idxk=v.get("indexer.k_proj.weight");
    const WeightRef* w_ikn=v.get("indexer.k_norm.weight");
    const bool indexer_needed=st.max_cells>cap;
    const bool dynamic_attention_capacity=qwen4_qsa_dynamic_prefill_cap_enabled();
    const bool identity_tile=pos>=0 && pos+tokens<=cap;
    const bool indexer_batch_ready=!indexer_needed || (scratch.idx_raw && w_idxk && w_idxk->data &&
        w_idxk->kind==WeightKind::Bf16InF32 && w_ikn && w_ikn->data);
    const bool identity_q8=st.kv_mode==0 && st.kv_int8 && !st.kv_q4 && !st.kv_hybrid && (state_only || (
        qwen4_env_enabled("STRATA_QWEN4_QSA_INT8_IDENTITY_BATCH") &&
        !qwen4_env_enabled("STRATA_QWEN4_QSA_COMPARE") &&
        !qwen4_env_enabled("STRATA_QWEN4_QSA_PREFILL_CACHE_SCALAR") &&
        !qwen4_env_enabled("STRATA_QWEN4_QSA_KV_APPEND_SCALAR") &&
        !qwen4_env_enabled("STRATA_QWEN4_QSA_QUERY_SCALAR")));
    const bool identity_f16=st.kv_mode==0 && !st.kv_int8 && !st.kv_q4 && !st.kv_hybrid;
    const bool batch_ready=indexer_batch_ready && (identity_f16 || identity_q8) &&
        scratch.steps && scratch.positions && scratch.host_pos_k && scratch.identity_ids &&
        scratch.q_batch && scratch.attn_batch && scratch.gated_batch && scratch.attn_scratch &&
        w_kn && w_kn->data && w_qn && w_qn->data && w_out && w_out->native_data &&
        w_out->native_q8_1 && native_mmvq_supported(w_out->native_type);
    const bool identity_batch=identity_tile && batch_ready;
    const WeightRef* idx_query=v.get("indexer.q_proj.weight");
    const WeightRef* idx_norm=v.get("indexer.q_norm.weight");
    // Keep the per-query causal frontier even when a tile crosses the first
    // sparse selection. The resident KV pool can be filled ahead of attention.
    const int64_t sparse_blocks=(pos+tokens)/shapes.idx_block+1;
    const uint64_t score_capacity=kQsaPrefillAttentionBatch*qsa_decode_attn_scratch_floats(cap,shapes);
    const int score_rows=qsa_score_rows(tokens,sparse_blocks,score_capacity);
    const bool sparse_batch=!identity_tile && batch_ready && identity_q8 && g_fast_select && g_fast_attn &&
        native_bf16_projections && !dumps && tokens>=32 && pos>=0 && pos_base>=0 &&
        pos+tokens+pos_base<=st.max_cells && indexer_needed && scratch.dense_out && scratch.gated_tile &&
        idx_query && idx_query->data && idx_query->kind==WeightKind::Bf16InF32 && idx_norm && idx_norm->data &&
        g.idx_q_heads==4 && g.idx_key_dim==128 && shapes.idx_block==4 &&
        g.n_head_kv==2 && g.head_dim==256 && g.n_head==16 &&
        cap<=g.n_head*g.head_dim &&
        score_rows>0 && (score_rows==tokens || !qwen4_env_enabled("STRATA_QWEN4_QSA_FORCE_SCALAR_OVERFLOW")) &&
        qwen4_env_enabled("STRATA_QWEN4_QSA_SPARSE_BATCH");
    if(state_only && (!indexer_batch_ready || !scratch.steps || !scratch.positions ||
                      !scratch.host_pos_k || !w_kn || !w_kn->data)) {
        err="qsa_layer_prefill: missing MTP state-only staging"; return false;
    }
    if(!state_only && dynamic_attention_capacity && !identity_batch && !sparse_batch) {
        static bool reported=false;
        if(!reported) {
            std::fprintf(stderr,"QSA prefill dynamic attention capacity active: layer=%lld pos=%lld rows=%d max_cells=%lld first_width=%lld last_width=%lld\n",
                (long long)layer,(long long)pos,tokens,(long long)st.max_cells,
                (long long)qsa_selection_width(pos+1,shapes),
                (long long)qsa_selection_width(pos+tokens,shapes));
            reported=true;
        }
    }
    // Diagnostic: populate the whole resident KV tile with the single-token K path,
    // then let the established scalar QSA path consume it. This checks whether
    // future cells in the cache alter the causal attention result.
    if(!state_only && identity_batch && qwen4_env_enabled("STRATA_QWEN4_QSA_PREFILL_CACHE_SCALAR")) {
        for(int t=0;t<tokens;++t) {
            float* krow=b.kcur;
            float* vrow=b.vcur;
            cudaMemcpyAsync(krow,scratch.k+(size_t)t*g.n_head_kv*g.head_dim,
                (size_t)g.n_head_kv*g.head_dim*sizeof(float),cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
            cudaMemcpyAsync(vrow,scratch.v+(size_t)t*g.n_head_kv*g.head_dim,
                (size_t)g.n_head_kv*g.head_dim*sizeof(float),cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
            if(native_qsa_enabled()) native_qsa_rms_norm_weighted(krow,(const float*)w_kn->data,krow,
                (int)g.head_dim,(int)g.n_head_kv,1e-6f,stream);
            else rms_norm_weighted(krow,(const float*)w_kn->data,g.n_head_kv,g.head_dim,1e-6f,stream);
            int32_t* row_pos=scratch.positions+(size_t)t*g.n_head_kv;
            if(native_rope_enabled()) native_rope_apply(krow,krow,(int)g.n_head_kv,
                (int)g.head_dim,(int)shapes.n_rot,rope_scaling(),row_pos,stream);
            else rope_neox_apply(krow,krow,g.n_head_kv,(int)g.head_dim,(int)shapes.n_rot,
                st.cos_tab,st.sin_tab,row_pos,stream);
            kv_append(st.k_pool,st.v_pool,st.page_table,pos+t,krow,vrow,shapes,stream);
        }
    }
    // Both paths update the indexer for subsequent rows. A tile straddling
    // the identity boundary uses the causal selector for all of its rows.
    if(state_only || ((identity_batch || sparse_batch) && qwen4_qsa_batch_prefill_enabled())) {
        static bool reported_batch=false;
        if(!state_only && identity_batch && !reported_batch) {
            std::fprintf(stderr,"QSA identity-tile batch active: layer=%lld pos=%lld rows=%d indexer_catchup=%d context=%lld kv=%s\n",
                (long long)layer,(long long)pos,tokens,indexer_needed?1:0,(long long)st.max_cells,identity_q8?"int8":"fp16");
            reported_batch=true;
        }
        for(int t=0;t<tokens;++t) {
            qsa_step_fill(scratch.host_step+(size_t)t*(kStepCount+1),pos+t,shapes);
            scratch.host_step[(size_t)t*(kStepCount+1)+kStepCount]=0;
            for(int h=0;h<g.n_head;++h)
                scratch.host_pos[(size_t)t*g.n_head+h]=pos_base+(int32_t)(pos+t);
            for(int h=0;h<g.n_head_kv;++h)
                scratch.host_pos_k[(size_t)t*g.n_head_kv+h]=pos_base+(int32_t)(pos+t);
        }
        if(cudaMemcpy2DAsync(scratch.steps,(size_t)kStepCount*sizeof(int32_t),
                scratch.host_step,(size_t)(kStepCount+1)*sizeof(int32_t),
                (size_t)kStepCount*sizeof(int32_t),(size_t)tokens,cudaMemcpyHostToDevice,
                (cudaStream_t)stream)!=cudaSuccess ||
           cudaMemcpyAsync(scratch.positions,scratch.host_pos_k,
                (size_t)tokens*g.n_head_kv*sizeof(int32_t),cudaMemcpyHostToDevice,(cudaStream_t)stream)!=cudaSuccess) {
            err="qsa_layer_prefill: batched QSA position upload failed"; return false;
        }
        if((qwen4_env_enabled("STRATA_QWEN4_QSA_UPLOAD_SYNC") ||
            qwen4_env_enabled("STRATA_QWEN4_QSA_STEP_SYNC")) &&
           cudaStreamSynchronize((cudaStream_t)stream)!=cudaSuccess) {
            err="qsa_layer_prefill: diagnostic step/K-position upload fence failed"; return false;
        }
        if(qwen4_env_enabled("STRATA_QWEN4_QSA_K_PREP_SCALAR")) {
            for(int t=0;t<tokens;++t) {
                float* row=scratch.k+(size_t)t*g.n_head_kv*g.head_dim;
                int32_t* row_pos=scratch.positions+(size_t)t*g.n_head_kv;
                if(native_qsa_enabled()) native_qsa_rms_norm_weighted(row,(const float*)w_kn->data,row,
                    (int)g.head_dim,(int)g.n_head_kv,1e-6f,stream);
                else rms_norm_weighted(row,(const float*)w_kn->data,g.n_head_kv,g.head_dim,1e-6f,stream);
                if(native_rope_enabled()) native_rope_apply(row,row,(int)g.n_head_kv,
                    (int)g.head_dim,(int)shapes.n_rot,rope_scaling(),row_pos,stream);
                else rope_neox_apply(row,row,g.n_head_kv,(int)g.head_dim,(int)shapes.n_rot,
                    st.cos_tab,st.sin_tab,row_pos,stream);
            }
        } else {
            if(native_qsa_enabled()) native_qsa_rms_norm_weighted(scratch.k,(const float*)w_kn->data,scratch.k,
                (int)g.head_dim,tokens*(int)g.n_head_kv,1e-6f,stream);
            else rms_norm_weighted(scratch.k,(const float*)w_kn->data,tokens*g.n_head_kv,g.head_dim,1e-6f,stream);
            if(native_rope_enabled()) native_rope_apply(scratch.k,scratch.k,tokens*(int)g.n_head_kv,
                (int)g.head_dim,(int)shapes.n_rot,rope_scaling(),scratch.positions,stream);
            else rope_neox_apply(scratch.k,scratch.k,tokens*g.n_head_kv,(int)g.head_dim,(int)shapes.n_rot,
                st.cos_tab,st.sin_tab,scratch.positions,stream);
        }
        if(identity_q8) {
            kv_append_q8_batch(st.k_q,st.v_q,st.k_scale,st.v_scale,st.page_table,
                pos,scratch.k,scratch.v,tokens,shapes,stream);
        } else if(qwen4_env_enabled("STRATA_QWEN4_QSA_KV_APPEND_SCALAR")) {
            for(int t=0;t<tokens;++t)
                kv_append(st.k_pool,st.v_pool,st.page_table,pos+t,
                    scratch.k+(size_t)t*g.n_head_kv*g.head_dim,
                    scratch.v+(size_t)t*g.n_head_kv*g.head_dim,shapes,stream);
        } else {
            kv_append_batch(st.k_pool,st.v_pool,st.page_table,pos,scratch.k,scratch.v,tokens,shapes,stream);
        }
        // Even while attention selection is the identity, a longer session still needs the QSA indexer
        // state for later rows whose selection becomes sparse. Build its raw-key prefix before returning.
        if(indexer_needed) {
            if(native_bf16_projections) {
                bf16_gemv_fp32_mmvf_multi(scratch.mixed,g.n_embd,(const uint16_t*)w_idxk->data,
                    scratch.idx_raw,g.idx_key_dim,g.n_embd,g.idx_key_dim,tokens,stream);
            } else {
                for(int t=0;t<tokens;++t) {
                    const float* row=scratch.mixed+(size_t)t*g.n_embd;
                    f32_to_bf16_bulk(row,b.x_bf16,g.n_embd,stream);
                    bf16_gemv(b.x_bf16,(const uint16_t*)w_idxk->data,
                        scratch.idx_raw+(size_t)t*g.idx_key_dim,g.n_embd,g.idx_key_dim,stream);
                }
            }
            const QsaIndexerBuffers ib{st.idx_tail,st.idx_dead,st.idx_pooled,st.idx_block_pos};
            if(native_qsa_indexer_enabled()) {
                try {
                    native_qsa_indexer_append_batch(scratch.idx_raw,tokens,pos,pos_base,
                        (const float*)w_ikn->data,RMS_EPS,ib,shapes,st.max_cells,rope_scaling(),stream);
                } catch(const std::exception& e) {
                    err=std::string("qsa_layer_prefill indexer batch append: ")+e.what(); return false;
                }
            } else if(tokens>=8 && qwen4_env_enabled("STRATA_QWEN4_QSA_INDEX_TILE")) {
                qsa_indexer_append_tile(scratch.idx_raw,scratch.steps,(int)pos,tokens,pos_base,
                    (const float*)w_ikn->data,RMS_EPS,ib,shapes,st.cos_tab,st.sin_tab,stream);
            } else {
                for(int t=0;t<tokens;++t)
                    indexer_key_append(scratch.idx_raw+(size_t)t*g.idx_key_dim,
                        scratch.steps+(size_t)t*kStepCount,pos_base,(const float*)w_ikn->data,RMS_EPS,
                        ib,shapes,st.cos_tab,st.sin_tab,stream);
            }
        }
        // The drafter receives the following token's residual from the trunk.
        // Its own query, attention result and FFN are dead after this append.
        if(state_only) return true;
        int32_t* sparse_ids=nullptr;
        if(sparse_batch) {
            stage_mark_begin(layer,34,stream);
            // K has already been appended. Reuse its 512 floats per row
            // for the indexer's 4 x 128 query, in the same stream.
            float* iq=scratch.k;
            const int64_t dim=g.idx_key_dim, heads=g.idx_q_heads;
            if(scratch.index_query && heads*dim==512 && tokens>=32)
                scratch.index_query(scratch.dense_context,(const uint16_t*)idx_query->data,mixed,iq,tokens,stream);
            else bf16_gemv_fp32_mmvf_multi(mixed,g.n_embd,(const uint16_t*)idx_query->data,
                                     iq,heads*dim,g.n_embd,heads*dim,tokens,stream);
            if(cudaMemcpy2DAsync(scratch.positions,heads*sizeof(int32_t),scratch.host_pos,
                    g.n_head*sizeof(int32_t),heads*sizeof(int32_t),tokens,cudaMemcpyHostToDevice,
                    (cudaStream_t)stream)!=cudaSuccess) {
                err="qsa_layer_prefill: indexer position upload failed"; return false;
            }
            if(native_qsa_enabled()) native_qsa_rms_norm_weighted(iq,(const float*)idx_norm->data,iq,
                (int)dim,int(tokens*heads),RMS_EPS,stream);
            else rms_norm_weighted(iq,(const float*)idx_norm->data,tokens*heads,dim,RMS_EPS,stream);
            if(native_rope_enabled()) native_rope_apply(iq,iq,int(tokens*heads),(int)dim,
                (int)shapes.n_rot,rope_scaling(),scratch.positions,stream);
            else rope_neox_apply(iq,iq,tokens*heads,(int)dim,(int)shapes.n_rot,
                st.cos_tab,st.sin_tab,scratch.positions,stream);
            // Completed blocks are immutable. The partial block uses idx_dead
            // even if a later query in this tile has completed that block.
            // Put IDs at the end of the gated arena. After consuming r rows the
            // first unread ID is at W*T-cap*(T-r) >= W*r, safe for gate writes.
            sparse_ids=reinterpret_cast<int32_t*>(scratch.gated_tile+size_t(tokens)*(g.n_head*g.head_dim-cap));
            stage_mark_begin(layer,16,stream);
            // Each query's step retains its own causal frontier. Consume the
            // scores before reusing the same buffer on this stream. The IDs
            // for all rows remain live until the attention pass below.
            for(int first=0; first<tokens; first+=score_rows) {
                const int count=std::min(score_rows,tokens-first);
                const int64_t stride=(pos+first+count)/shapes.idx_block+1;
                const auto* steps=scratch.steps+size_t(first)*kStepCount;
                qsa_block_scores(st.idx_pooled,st.idx_dead,iq+size_t(first)*heads*dim,steps,count,stride,
                                 shapes,scratch.attn_scratch,stream,stride);
                qsa_block_topk(scratch.attn_scratch,steps,count,stride,cap,shapes,
                               sparse_ids+size_t(first)*cap,stream);
            }
            stage_mark_end(layer,16,stream);
            stage_mark_end(layer,34,stream);
            if(score_rows<tokens && tokens==kQsaPrefillTileMax) {
                static thread_local int previous=0;
                if(previous!=score_rows) {
                    previous=score_rows;
                    std::fprintf(stderr,"QSA sparse score split: pos=%lld tile=%d rows=%d blocks=%lld\n",
                                 (long long)pos,tokens,score_rows,(long long)sparse_blocks);
                }
            }
            static bool reported=false;
            if(!reported) {
                std::fprintf(stderr,"QSA sparse batch: pos=%lld rows=%d blocks=%lld cap=%lld\n",
                    (long long)pos,tokens,(long long)sparse_blocks,(long long)cap);
                reported=true;
            }
        }
        if(cudaMemcpyAsync(scratch.positions,scratch.host_pos,
                (size_t)tokens*g.n_head*sizeof(int32_t),cudaMemcpyHostToDevice,(cudaStream_t)stream)!=cudaSuccess) {
            err="qsa_layer_prefill: batched QSA query-position upload failed"; return false;
        }
        if((qwen4_env_enabled("STRATA_QWEN4_QSA_UPLOAD_SYNC") ||
            qwen4_env_enabled("STRATA_QWEN4_QSA_QPOS_SYNC")) &&
           cudaStreamSynchronize((cudaStream_t)stream)!=cudaSuccess) {
            err="qsa_layer_prefill: diagnostic query-position upload fence failed"; return false;
        }
        const bool compare_probe=qwen4_env_enabled("STRATA_QWEN4_QSA_COMPARE") && tokens>=8;
        const int compare_tokens=compare_probe?tokens:0;
        float* compare_input=nullptr;
        if(compare_probe) {
            const size_t probe_bytes=(size_t)compare_tokens*g.n_embd*sizeof(float);
            cudaError_t e=cudaMalloc((void**)&compare_input,probe_bytes);
            if(e==cudaSuccess) e=cudaMemcpyAsync(compare_input,mixed,probe_bytes,cudaMemcpyDeviceToDevice,
                                                 (cudaStream_t)stream);
            if(e!=cudaSuccess) {
                if(compare_input) cudaFree(compare_input);
                err=std::string("qsa_layer_prefill: QSA parity input snapshot failed: ")+cudaGetErrorString(e);
                return false;
            }
        }
        const QsaAttnPools pools=qsa_attn_pools(st);
        const bool shared_kv_aq2=qwen4_env_enabled("STRATA_QWEN4_QSA_SHARED_KV_AQ2") &&
            pools.k_pool && pools.v_pool && g.head_dim==256 && g.n_head==8*g.n_head_kv;
        const bool scalar_query=qwen4_env_enabled("STRATA_QWEN4_QSA_QUERY_SCALAR");
        const bool defer_output=scratch.gated_tile && scratch.dense_out && tokens>=32 &&
            !scalar_query && !compare_probe;
        const bool direct_pack=defer_output && scratch.packed_tile && scratch.packed_out &&
            !shared_kv_aq2 && !native_qsa_enabled() && w_out->native_type==14 && w_out->native_data &&
            g.n_head==16 && g.n_head_kv==2 && g.head_dim==256 && g.n_embd==2048;
        int attention_batch=kQsaPrefillAttentionBatch;
        if(const char* value=std::getenv("STRATA_QWEN4_QSA_ATTN_BATCH")) {
            const int requested=std::atoi(value);
            if(requested==1 || requested==2 || requested==4 || requested==8) attention_batch=requested;
        }
        for(int first=0;first<tokens;first+=attention_batch) {
            const int count=std::min(attention_batch,tokens-first);
            const float* qfull=scratch.qfull+(size_t)first*g.n_head*2*g.head_dim;
            if(scalar_query) {
                for(int row=0;row<count;++row) {
                    const int token=first+row;
                    const float* qfull_row=scratch.qfull+(size_t)token*g.n_head*2*g.head_dim;
                    if(cudaMemcpy2DAsync(scratch.q_batch,(size_t)g.head_dim*sizeof(float),qfull_row,
                            (size_t)2*g.head_dim*sizeof(float),(size_t)g.head_dim*sizeof(float),
                            (size_t)g.n_head,cudaMemcpyDeviceToDevice,(cudaStream_t)stream)!=cudaSuccess) {
                        err="qsa_layer_prefill: scalar QSA query split failed"; return false;
                    }
                    if(native_qsa_enabled()) native_qsa_rms_norm_weighted(scratch.q_batch,(const float*)w_qn->data,
                        scratch.q_batch,(int)g.head_dim,(int)g.n_head,1e-6f,stream);
                    else rms_norm_weighted(scratch.q_batch,(const float*)w_qn->data,g.n_head,g.head_dim,1e-6f,stream);
                    int32_t* row_pos=scratch.positions+(size_t)token*g.n_head;
                    if(native_rope_enabled()) native_rope_apply(scratch.q_batch,scratch.q_batch,(int)g.n_head,
                        (int)g.head_dim,(int)shapes.n_rot,rope_scaling(),row_pos,stream);
                    else rope_neox_apply(scratch.q_batch,scratch.q_batch,g.n_head,(int)g.head_dim,
                        (int)shapes.n_rot,st.cos_tab,st.sin_tab,row_pos,stream);
                    qsa_decode_attn_step(scratch.q_batch,pools,scratch.identity_ids,
                        scratch.steps+(size_t)token*kStepCount,cap,shapes,b.attn_scratch,b.attn,stream);
                    if(native_qsa_enabled()) native_qsa_gate_apply(b.attn,qfull_row,b.attn32,
                        (int)g.n_head,(int)g.head_dim,stream);
                    else qsa_gate_apply_f32(b.attn,qfull_row,shapes,b.attn32,stream);
                    native_quantize_q8_1(b.attn32,w_out->native_q8_1,(int)(g.n_head*g.head_dim),1,stream);
                    native_mmvq(w_out->native_type,w_out->native_data,w_out->native_q8_1,
                        out+(size_t)token*g.n_embd,(int)(g.n_head*g.head_dim),(int)g.n_embd,1,stream);
                }
                continue;
            }
            stage_mark_begin(layer,35,stream);
            static const bool fused_query=qwen4_env_enabled("STRATA_QWEN4_QUERY_FUSE");
            if(fused_query && g.head_dim==256 && shapes.n_rot==64 && !native_rope_enabled() && !native_qsa_enabled()) {
                qsa_prepare_query(qfull,scratch.q_batch,(const float*)w_qn->data,count*(int)g.n_head,
                    st.cos_tab,st.sin_tab,scratch.positions+(size_t)first*g.n_head,stream);
            } else {
                if(cudaMemcpy2DAsync(scratch.q_batch,(size_t)g.head_dim*sizeof(float),qfull,
                        (size_t)2*g.head_dim*sizeof(float),(size_t)g.head_dim*sizeof(float),
                        (size_t)count*g.n_head,cudaMemcpyDeviceToDevice,(cudaStream_t)stream)!=cudaSuccess) {
                    err="qsa_layer_prefill: batched QSA query split failed"; return false;
                }
                if(native_qsa_enabled()) native_qsa_rms_norm_weighted(scratch.q_batch,(const float*)w_qn->data,
                    scratch.q_batch,(int)g.head_dim,count*(int)g.n_head,1e-6f,stream);
                else rms_norm_weighted(scratch.q_batch,(const float*)w_qn->data,
                    (int64_t)count*g.n_head,g.head_dim,1e-6f,stream);
                if(native_rope_enabled()) native_rope_apply(scratch.q_batch,scratch.q_batch,count*(int)g.n_head,
                    (int)g.head_dim,(int)shapes.n_rot,rope_scaling(),scratch.positions+(size_t)first*g.n_head,stream);
                else rope_neox_apply(scratch.q_batch,scratch.q_batch,(int64_t)count*g.n_head,
                    (int)g.head_dim,(int)shapes.n_rot,st.cos_tab,st.sin_tab,
                    scratch.positions+(size_t)first*g.n_head,stream);
            }
            const int64_t active_cap=qsa_selection_width(pos+first+count,shapes);
            stage_mark_end(layer,35,stream);
            stage_mark_begin(layer,19,stream);
            if(shared_kv_aq2 && count>=2) {
                static bool reported_shared=false;
                if(!reported_shared) {
                    std::fprintf(stderr,"QSA identity AQ2 shared-KV attention active: G=8 KV=FP16 tile=16 context=%lld\n",
                        (long long)st.max_cells);
                    reported_shared=true;
                }
                qsa_decode_attn_identity_batch(scratch.q_batch,pools,
                    scratch.steps+(size_t)first*kStepCount,active_cap,shapes,scratch.attn_scratch,
                    scratch.attn_batch,count,stream);
            } else {
                auto gate_tile=direct_pack ? QsaGateTile{qfull,scratch.packed_tile,first,tokens} : QsaGateTile{};
                static const bool pair_q8=qwen4_env_enabled("STRATA_QWEN4_QSA_PAIR_INT8");
                gate_tile.identity_q8_pair=pair_q8 && identity_batch && identity_q8;
                const int32_t* ids=sparse_batch?sparse_ids+size_t(first)*cap:scratch.identity_ids;
                qsa_decode_attn_batch(scratch.q_batch,pools,ids,
                    scratch.steps+(size_t)first*kStepCount,active_cap,shapes,scratch.attn_scratch,
                    scratch.attn_batch,count,stream,cap,
                    gate_tile);
            }
            stage_mark_end(layer,19,stream);
            if(direct_pack) continue;
            float* gated=defer_output?scratch.gated_tile+(size_t)first*g.n_head*g.head_dim:scratch.gated_batch;
            if(native_qsa_enabled()) native_qsa_gate_apply_multi(scratch.attn_batch,qfull,
                gated,(int)g.n_head,(int)g.head_dim,count,stream);
            else qsa_gate_apply_f32_multi(scratch.attn_batch,qfull,shapes,gated,count,stream);
            if(defer_output) continue;
            native_quantize_q8_1(scratch.gated_batch,w_out->native_q8_1,
                (int)(g.n_head*g.head_dim),count,stream);
            native_mmvq(w_out->native_type,w_out->native_data,w_out->native_q8_1,
                out+(size_t)first*g.n_embd,(int)(g.n_head*g.head_dim),(int)g.n_embd,count,stream);
        }
        if(direct_pack) {
            scratch.packed_out(scratch.dense_context,*w_out,out,tokens,stream);
        } else if(defer_output) {
            const int width=(int)(g.n_head*g.head_dim);
            if(!scratch.dense_out(scratch.dense_context,*w_out,scratch.gated_tile,out,tokens,width,g.n_embd,stream)) {
                for(int first=0;first<tokens;first+=8) {
                    const int count=std::min(8,tokens-first);
                    native_quantize_q8_1(scratch.gated_tile+(size_t)first*width,w_out->native_q8_1,width,count,stream);
                    native_mmvq(w_out->native_type,w_out->native_data,w_out->native_q8_1,
                        out+(size_t)first*g.n_embd,width,g.n_embd,count,stream);
                }
            }
        }
        if(compare_probe) {
            cudaError_t e=cudaStreamSynchronize((cudaStream_t)stream);
            std::vector<float> candidate((size_t)compare_tokens*g.n_embd),reference(candidate.size());
            if(e==cudaSuccess) e=cudaMemcpy(candidate.data(),out,candidate.size()*sizeof(float),cudaMemcpyDeviceToHost);
            if(e!=cudaSuccess) {
                cudaFree(compare_input);
                err=std::string("qsa_layer_prefill: QSA parity candidate copy failed: ")+cudaGetErrorString(e);
                return false;
            }

            // Replay the scalar reference in an isolated QSA state. The old probe
            // reused `mixed` after `out` had overwritten it and replayed into the live
            // cache/indexer, so it compared different inputs and could perturb the run.
            const int64_t compare_cells=st.max_cells;
            const uint64_t state_bytes=qsa_state_bytes(g,compare_cells,false);
            void* state_arena=nullptr;
            void* indexer_snapshot=nullptr;
            float* reference_device=nullptr;
            QsaState reference_state{};
            auto cleanup=[&]() {
                cudaStreamSynchronize((cudaStream_t)stream);
                if(reference_state.host_step) cudaFreeHost(reference_state.host_step);
                if(reference_state.host_pos) cudaFreeHost(reference_state.host_pos);
                if(reference_device) cudaFree(reference_device);
                if(indexer_snapshot) cudaFree(indexer_snapshot);
                if(state_arena) cudaFree(state_arena);
                if(compare_input) cudaFree(compare_input);
            };
            e=cudaMalloc(&state_arena,(size_t)state_bytes);
            if(e==cudaSuccess) e=cudaMalloc((void**)&reference_device,candidate.size()*sizeof(float));
            if(e==cudaSuccess) e=cudaMalloc(&indexer_snapshot,(size_t)qsa_indexer_bytes(g,st));
            if(e!=cudaSuccess) {
                cleanup();
                err=std::string("qsa_layer_prefill: isolated QSA parity state init failed: ")+cudaGetErrorString(e);
                return false;
            }
            if(qsa_state_init(g,compare_cells,state_arena,reference_state,&st)==0) {
                cleanup();
                err="qsa_layer_prefill: isolated QSA parity state init returned zero";
                return false;
            }
            // The candidate has appended this tile already. Copying its state is still
            // safe for a scalar replay: causal steps make each row overwrite its own
            // K/V before reading it, and future rows are masked. Preserve prior KV,
            // page mapping and indexer state so nonzero prompt tiles are comparable.
            const size_t kv_bytes=(size_t)st.n_slots*g.n_head_kv*(size_t)shapes.page_size*g.head_dim*sizeof(uint16_t);
            e=cudaMemcpyAsync(reference_state.k_pool,st.k_pool,kv_bytes,cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
            if(e==cudaSuccess) e=cudaMemcpyAsync(reference_state.v_pool,st.v_pool,kv_bytes,
                                                  cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
            if(e==cudaSuccess) e=cudaMemcpyAsync(reference_state.page_table,st.page_table,
                (size_t)st.n_pages*sizeof(int32_t),cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
            if(e==cudaSuccess) e=cudaMemcpyAsync(reference_state.idx_dead,st.idx_dead,
                (size_t)shapes.idx_dim*sizeof(float),cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
            if(e==cudaSuccess) qsa_indexer_save(st,g,indexer_snapshot,stream);
            if(e==cudaSuccess) qsa_indexer_restore(reference_state,g,indexer_snapshot,stream);
            if(e!=cudaSuccess) {
                cleanup();
                err=std::string("qsa_layer_prefill: isolated QSA state copy failed: ")+cudaGetErrorString(e);
                return false;
            }
            e=cudaStreamSynchronize((cudaStream_t)stream);
            if(e!=cudaSuccess) {
                cleanup();
                err=std::string("qsa_layer_prefill: isolated QSA parity state reset failed: ")+cudaGetErrorString(e);
                return false;
            }
            for(int t=0;t<compare_tokens;++t) {
                QsaState token_state=reference_state;
                token_state.host_step=scratch.host_step+(size_t)t*(kStepCount+1);
                token_state.host_pos=scratch.host_pos+(size_t)t*g.n_head;
                if(!qsa_layer_impl(tables,g,layer,pos+t,pos_base,token_state,b,
                        compare_input+(size_t)t*g.n_embd,reference_device+(size_t)t*g.n_embd,
                        stream,err,nullptr,nullptr,nullptr,nullptr)) {
                    cleanup();
                    return false;
                }
            }
            e=cudaStreamSynchronize((cudaStream_t)stream);
            if(e==cudaSuccess) e=cudaMemcpy(reference.data(),reference_device,reference.size()*sizeof(float),
                                             cudaMemcpyDeviceToHost);
            if(e!=cudaSuccess) {
                cleanup();
                err=std::string("qsa_layer_prefill: QSA parity reference copy failed: ")+cudaGetErrorString(e);
                return false;
            }
            const size_t kv_elements=(size_t)st.n_slots*g.n_head_kv*(size_t)shapes.page_size*g.head_dim;
            const size_t pool_bytes=kv_elements*sizeof(uint16_t);
            std::vector<uint16_t> candidate_k(kv_elements),reference_k(kv_elements),
                                 candidate_v(kv_elements),reference_v(kv_elements);
            e=cudaMemcpy(candidate_k.data(),st.k_pool,pool_bytes,cudaMemcpyDeviceToHost);
            if(e==cudaSuccess) e=cudaMemcpy(reference_k.data(),reference_state.k_pool,pool_bytes,cudaMemcpyDeviceToHost);
            if(e==cudaSuccess) e=cudaMemcpy(candidate_v.data(),st.v_pool,pool_bytes,cudaMemcpyDeviceToHost);
            if(e==cudaSuccess) e=cudaMemcpy(reference_v.data(),reference_state.v_pool,pool_bytes,cudaMemcpyDeviceToHost);
            if(e!=cudaSuccess) {
                cleanup();
                err=std::string("qsa_layer_prefill: QSA parity cache copy failed: ")+cudaGetErrorString(e);
                return false;
            }
            auto pool_error=[](const std::vector<uint16_t>& a,const std::vector<uint16_t>& b,
                               size_t& first,uint64_t& different) {
                double maximum=0.0; first=SIZE_MAX; different=0;
                for(size_t i=0;i<a.size();++i) {
                    if(a[i]!=b[i]) {
                        if(first==SIZE_MAX) first=i;
                        ++different;
                        maximum=std::max(maximum,std::abs((double)f32_from_f16(a[i])-f32_from_f16(b[i])));
                    }
                }
                return maximum;
            };
            size_t first_k=SIZE_MAX,first_v=SIZE_MAX; uint64_t different_k=0,different_v=0;
            const double max_k=pool_error(candidate_k,reference_k,first_k,different_k);
            const double max_v=pool_error(candidate_v,reference_v,first_v,different_v);
            std::fprintf(stderr,"QSA cache parity layer=%lld pos=%lld K max_abs=%.9g diff=%llu first=%s%llu; V max_abs=%.9g diff=%llu first=%s%llu\n",
                (long long)layer,(long long)pos,max_k,(unsigned long long)different_k,
                first_k==SIZE_MAX?"none/":"",(unsigned long long)(first_k==SIZE_MAX?0:first_k),
                max_v,(unsigned long long)different_v,
                first_v==SIZE_MAX?"none/":"",(unsigned long long)(first_v==SIZE_MAX?0:first_v));
            double max_abs=0.0,sum_sq=0.0;
            for(size_t i=0;i<candidate.size();++i) {
                const double d=std::abs((double)candidate[i]-(double)reference[i]);
                max_abs=std::max(max_abs,d); sum_sq+=d*d;
            }
            std::fprintf(stderr,"QSA prefill parity probe layer=%lld pos=%lld tokens=%d isolated-scalar max_abs=%.9g rms=%.9g\n",
                (long long)layer,(long long)pos,compare_tokens,max_abs,std::sqrt(sum_sq/candidate.size()));
            for(int t=0;t<compare_tokens;++t) {
                double row_max=0.0,row_sq=0.0;
                for(int d=0;d<g.n_embd;++d) {
                    const size_t i=(size_t)t*g.n_embd+d;
                    const double delta=std::abs((double)candidate[i]-(double)reference[i]);
                    row_max=std::max(row_max,delta); row_sq+=delta*delta;
                }
                std::fprintf(stderr,"  row=%d max_abs=%.9g rms=%.9g\n",t,row_max,std::sqrt(row_sq/g.n_embd));
            }
            cleanup();
        }
        // Diagnostic fence: determine whether full-model divergence is caused by
        // asynchronous QSA tile work or by the QSA math itself. Disabled by default.
        if(qwen4_env_enabled("STRATA_QWEN4_QSA_PREFILL_SYNC")) {
            const cudaError_t sync_error=cudaStreamSynchronize((cudaStream_t)stream);
            if(sync_error!=cudaSuccess) {
                err=std::string("qsa_layer_prefill: diagnostic stream fence failed: ")+cudaGetErrorString(sync_error);
                return false;
            }
        }
        return true;
    }
    const bool batch_output_projection=dumps==nullptr && w_out && w_out->native_data && w_out->native_q8_1 &&
        native_mmvq_multi_exact() && native_mmvq_supported(w_out->native_type);
    const auto sparse_row=[&](int t,float* dump,float* gated) {
        QsaState token_state=st;
        token_state.host_step=scratch.host_step+(size_t)t*(kStepCount+1);
        token_state.host_pos=scratch.host_pos+(size_t)t*g.n_head;
        return qsa_layer_impl(tables,g,layer,pos+t,pos_base,token_state,b,mixed+(size_t)t*g.n_embd,
            out+(size_t)t*g.n_embd,stream,err,dump,scratch.k+(size_t)t*g.n_head_kv*g.head_dim,
            scratch.v+(size_t)t*g.n_head_kv*g.head_dim,scratch.qfull+(size_t)t*g.n_head*2*g.head_dim,
            dynamic_attention_capacity,gated);
    };
    if(batch_output_projection && tokens>=32 && scratch.dense_out && scratch.gated_tile &&
       qwen4_env_enabled("STRATA_QWEN4_SPARSE_QSA_PREFILL_TILES")) {
        const size_t width=static_cast<size_t>(g.n_head)*g.head_dim;
        for(int t=0;t<tokens;++t)
            if(!sparse_row(t,nullptr,scratch.gated_tile+static_cast<size_t>(t)*width)) return false;
        if(scratch.dense_out(scratch.dense_context,*w_out,scratch.gated_tile,out,tokens,
                             static_cast<int>(width),static_cast<int>(g.n_embd),stream))
            return true;
        for(int first=0;first<tokens;first+=kQsaPrefillAttentionBatch) {
            const int count=std::min(kQsaPrefillAttentionBatch,tokens-first);
            native_quantize_q8_1(scratch.gated_tile+static_cast<size_t>(first)*width,w_out->native_q8_1,
                                 static_cast<int>(width),count,stream);
            native_mmvq(w_out->native_type,w_out->native_data,w_out->native_q8_1,
                out+(size_t)first*g.n_embd,static_cast<int>(width),static_cast<int>(g.n_embd),count,stream);
        }
    } else if(batch_output_projection) {
        const int batch=kQsaPrefillAttentionBatch;
        for(int first=0;first<tokens;first+=batch) {
            const int count=std::min(batch,tokens-first);
            for(int row=0;row<count;++row)
                if(!sparse_row(first+row,nullptr,scratch.gated_batch+(size_t)row*g.n_head*g.head_dim)) return false;
            native_quantize_q8_1(scratch.gated_batch,w_out->native_q8_1,
                                 (int)(g.n_head*g.head_dim),count,stream);
            native_mmvq(w_out->native_type,w_out->native_data,w_out->native_q8_1,
                        out+(size_t)first*g.n_embd,(int)(g.n_head*g.head_dim),(int)g.n_embd,count,stream);
        }
    } else {
        for(int t=0;t<tokens;++t) if(!sparse_row(t,dumps?dumps[t]:nullptr,nullptr)) return false;
    }
    return true;
}
// ================================ THE DOORBELL ================================
namespace {}
// namespace
uint64_t doorbell_init(const ModelGeometry& g, int64_t k, Doorbell& db) {    db.n_embd = g.n_embd;    db.k = k;    uint64_t bytes = 0;
// ONE region per field, each MAPPED PINNED, so the device and the host have different pointers to the same
// bytes and no copy is needed to publish them.
auto alloc = [&](size_t n, void** h, void** d, const char* what) {        if (cudaHostAlloc(h, n, cudaHostAllocMapped) != cudaSuccess) {            std::fprintf(stderr, "doorbell_init: cudaHostAlloc(%s) failed\n", what);            return false;        }        if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) {            std::fprintf(stderr, "doorbell_init: cudaHostGetDevicePointer(%s) failed\n", what);            return false;        }        std::memset(*h, 0, n);        bytes += n;        return true;    };    if (!alloc((size_t) g.n_embd * 4, (void**) &db.h_x_f, (void**) &db.d_x_f, "x_f")) return 0;    if (!alloc((size_t) k * 4, (void**) &db.h_ids, (void**) &db.d_ids, "ids")) return 0;    if (!alloc((size_t) k * 4, (void**) &db.h_weights, (void**) &db.d_weights, "weights")) return 0;    if (!alloc(4, (void**) &db.h_seq, (void**) &db.d_seq, "seq")) return 0;    if (!alloc(4, (void**) &db.h_flag, (void**) &db.d_flag, "flag")) return 0;    return bytes;}
void doorbell_free(Doorbell& db) {    if (db.h_x_f) cudaFreeHost(db.h_x_f);    if (db.h_ids) cudaFreeHost(db.h_ids);    if (db.h_weights) cudaFreeHost(db.h_weights);    if (db.h_seq) cudaFreeHost(db.h_seq);    if (db.h_flag) cudaFreeHost(db.h_flag);    db = Doorbell{};}
void doorbell_reset(const Doorbell& db) {
    if (db.h_seq) *db.h_seq = 0;
    if (db.h_flag) *(volatile uint32_t*) db.h_flag = 0;
}
// ================================ THE TWO ENDS OF A TOKEN ================================
bool embed_row(const WeightTable& tables, const ModelGeometry& g, int64_t token, float* out_dev,
               void* stream, std::string& err) {
    if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table (IQ model files)
        if (token < 0 || out_dev == nullptr) { err = "embed_row: invalid token or output"; return false; }
        ne->gather_one(token, out_dev, stream);
        return true;
    }
    const WeightRef* w = tables.find(EMBEDDING_NAME);
    if (w == nullptr) { err = "token_embd.weight is missing"; return false; }
    if (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8) {
        err = "embed_row: token_embd.weight is not an S2/S4/S8 tensor";
        return false;
    }
    if (w->codebook_iq4nl) {
        err = "embed_row: an IQ4NL embedding is not supported";
        return false;
    }
    if (w->data == nullptr || out_dev == nullptr || w->ne0 <= 0 || w->ne1 <= 0 ||
        w->ne0 != g.n_embd || w->group_elems <= 0 ||
        w->ne0 % w->group_elems != 0 || w->ne0 % (8 / w->code_bits) != 0) {
        err = "embed_row: invalid embedding pointers, dimensions or group size";
        return false;
    }
    if (token < 0 || token >= w->ne1) {
        err = "embed_row: token " + std::to_string(token) + " is outside 0.." + std::to_string(w->ne1 - 1);
        return false;
    }

    const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
    const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
    const uint64_t rows = (uint64_t) w->ne1;
    // Division-based checks avoid overflow in rows * row_bytes and reject partial
    // code/group rows before any device pointer arithmetic.
    if (w->codes_bytes > w->bytes || w->scales_bytes > w->bytes - w->codes_bytes ||
        w->offset_bytes != w->bytes - w->codes_bytes - w->scales_bytes ||
        w->codes_bytes % row_codes != 0 || w->codes_bytes / row_codes != rows ||
        w->codes_bytes % alignof(float) != 0 || w->scales_bytes % sizeof(float) != 0 ||
        (w->scales_bytes / sizeof(float)) % row_groups != 0 ||
        (w->scales_bytes / sizeof(float)) / row_groups != rows ||
        w->has_offset != (w->offset_bytes != 0) ||
        (w->has_offset && w->offset_bytes != w->scales_bytes)) {
        err = "embed_row: embedding planes do not match the loaded tensor shape";
        return false;
    }

    const auto* codes = static_cast<const uint8_t*>(w->data);
    const auto* scales = reinterpret_cast<const float*>(codes + w->codes_bytes);
    const auto* offsets = w->has_offset ? reinterpret_cast<const float*>(codes + w->codes_bytes + w->scales_bytes)
                                       : nullptr;
    const uint64_t group_offset = (uint64_t) token * row_groups;
    strata::kernels::embedding_gather(codes + (uint64_t) token * row_codes, scales + group_offset,
                                       offsets ? offsets + group_offset : nullptr, w->ne0,
                                       w->code_bits, w->code_bias, w->group_elems, out_dev, stream);
    return true;
}
bool lm_head_mix(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
                 void* stream, std::string& err) {
    const WeightRef* wn = tables.find("output_hc_norm.weight");
    const WeightRef* wd = tables.find("output_hc_down.weight");
    const WeightRef* wu = tables.find("output_hc_up.weight");
    if (!wn || !wd || !wu) {
        err = "lm_head: an output_hc_* weight is missing";
        return false;
    }
    if (wn->kind != WeightKind::F32 || wd->kind != WeightKind::Bf16InF32 ||
        wu->kind != WeightKind::Bf16InF32) {
        err = "lm_head: the output_hc_* weights have the wrong engine forms";
        return false;
    }
    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    strata::kernels::gr_read(bb.R, (const float*) wn->data, (const uint16_t*) wd->data,
                            (const uint16_t*) wu->data, nullptr, RMS_EPS, gs, bb.gr,
                            bb.mixed, bb.inject, stream);
    return true;
}

bool lm_head(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
             float* logits, void* stream, std::string& err) {
    const WeightRef* wo = tables.find("output.weight");
    if (!wo) { err = "output.weight is missing"; return false; }
    strata::kernels::SForm form;
    Planes planes;
    if (!sform_of(*wo, form, "output.weight", err) ||
        !plane_ptrs(*wo, "output.weight", planes, err)) return false;
    if (g.n_embd % Q8K_ELEMS_PER_BLOCK != 0) {
        err = "lm_head: n_embd is not a multiple of 256";
        return false;
    }
    if (!lm_head_mix(tables, g, bb, stream, err)) return false;
    if (!wo->native_data) strata::kernels::quantize_q8_K(bb.mixed, bb.head_q8k, g.n_embd, stream);
    return gemv_quantized(*wo, planes, form, bb.head_q8k, bb.head_q8k, logits,
                          g.n_embd, wo->ne1, "output.weight", stream, err, bb.mixed);
}
// ================================ ONE WHOLE BLOCK ================================
uint64_t block_buffers_bytes(const ModelGeometry& g, bool external_gr, bool external_row) {
    const strata::kernels::GrShapes s{g.n_embd, g.hc, g.hc_lr};
    uint64_t n = (uint64_t) g.hc * g.n_embd * 4;  // R
    if(!external_row) n += (uint64_t) g.n_embd * 4 * 2;  // mixed, block_out
    n += (uint64_t) g.hc * 4 * 3 + 32;            // inject, inject2, gr_rs
    if(!external_row) n += q8k_bytes(g.n_embd);
    if(!external_gr) n += strata::kernels::gr_workspace_bytes(s);
    return align_up16(n) + 256;
}
uint64_t block_buffers_init(const ModelGeometry& g, void* base, BlockBuffers& b, void* external_gr, const PromptRowScratch* row) {
    const strata::kernels::GrShapes s{g.n_embd, g.hc, g.hc_lr};
    Cursor c{static_cast<uint8_t*>(base)};
    b.R = c.take<float>((uint64_t) g.hc * g.n_embd);
    b.mixed = row ? row->mixed : c.take<float>(g.n_embd);
    b.block_out = row ? row->block_out : c.take<float>(g.n_embd);
    b.inject = c.take<float>(g.hc);
    b.inject2 = c.take<float>(g.hc);
    b.gr_rs = c.take<float>(g.hc);
    b.head_q8k = row ? row->head_q8k : c.take_bytes(q8k_bytes(g.n_embd));
    void* grw = external_gr ? external_gr : c.take_bytes(strata::kernels::gr_workspace_bytes(s));
    strata::kernels::gr_workspace_init(s, grw, b.gr);
    return c.used;
}
// ---- THE HALF-LEVEL C1 ORACLE.  `dump` is a HOST buffer of `2 * n_embd + 2 * hc + n_head * head_dim` floats
// per layer; this enqueues one slice of it as a device-to-host copy.  **IT RUNS INSIDE THE CAPTURE**, which is
// the point: the copy becomes a node of that layer's graph and replays with it, so the layer functions stay one
// function each and no per-layer plumbing reaches `generate.cpp`.  A null `dump` is the default and skips the
// enqueue entirely, so the fast path records no extra node.
uint64_t dump_stride_floats(const ModelGeometry& g) {
    // Layout per layer, all in floats:
    //   [0, 2*n_embd)                     the two halves' block_out
    //   [2*n_embd, +2*hc)                 the two halves' inject
    //   [+NH*HD)                          the QSA pre-gate attention
    //   [+2*NKV*HD)                       the QSA RAW vcur  (as floats)
    //   [+NKV*HD/2)                       the gathered v_scratch, as fp16 pairs
    //   [+4) [+4)                         ids[0..3], then step[0..3]
    //   [+NKV*HD/2)                       the v_pool prefix, as fp16 pairs
    //   [+NKV*HD)                         the post-norm POST-ROPE kcur
    // The last four are what separate a wrong projection from a wrong pool round trip.
    const uint64_t nvk = (uint64_t) g.n_head_kv * g.head_dim;
    return (uint64_t) 2 * g.n_embd + (uint64_t) 2 * g.hc + (uint64_t) g.n_head * g.head_dim + 5 * nvk + 8;
}
static void dump_slot(float* dump, const ModelGeometry& g, int64_t layer, const float* src, uint64_t off,
                      uint64_t n, void* stream) {
    if (dump == nullptr || src == nullptr || n == 0) return;
    cudaMemcpyAsync(dump + (size_t) layer * dump_stride_floats(g) + off, src, n * sizeof(float),
                    cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}
static void dump_half(const BlockBuffers& bb, const ModelGeometry& g, int64_t layer, const float* src,
                      uint64_t off, uint64_t n, void* stream) {
    dump_slot(bb.dump, g, layer, src, off, n, stream);
}
bool block_layer_pre(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos,                     int32_t pos_base, const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb,                     const MoEBuffers& mb, int64_t k, const BlockBuffers& bb, void* stream, std::string& err,                     const Doorbell* db, const PleRun* ple, int half, int stage_prefix, bool skip_shared,
                     bool skip_mixer_gr_read) {
    // ================================ THE PLE, AT LAYER 1 ONLY ================================
    //
    // **THIS IS THE CALL WHOSE ABSENCE FAILED GATE C1.**  Layer 1 carries the six `blk.1.ple_*` tensors and no
    // other layer does; every part of the module was built and parity-tested and none of it was reachable from
    // here.  The block's output is `hidden + gated + silu(conv)` on the RESIDUAL STACK ITSELF, so it is a
    // residual update applied BEFORE layer 1's own `gr_read` - which is what the architecture means by the
    // gathered rows arriving "before layer 2".
    //
    // **THE HASH AND THE GATHER ARE *NOT* HERE, AND THAT IS THE WHOLE REASON `ple_stage_token` EXISTS.**  Both
    // are HOST operations - the hash is 64-bit multiply/xor that `qwen4exp.cpp` says is host-side because "ggml
    // has no int64 and no xor", and the table is a host mapping.  This function is CAPTURED, so anything host
    // side in it runs ONCE, at capture time, and the graph then replays that result for every token: the engine
    // would gather the capture-time token's rows forever and produce a perfectly finite, perfectly stable,
    // completely wrong answer.  It is the same bug as the doorbell's cloned literal, and it is silent.
    //
    // So the driver calls `ple_stage_token` once per token, BEFORE the graphs, and what is captured here is only
    // the device half: `ple_block` reading `emb_dev`, and the history shift.
    const bool fused = g_fused_gr && stage_prefix == 0 && (half == 0 || half == 3 || half == 4) &&
                       strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr);
    // layer-1's FFN write has not been applied to R yet - unless a control vector follows it, which needs R
    bool pending_ffn = fused && layer > 0 && !strata::kernels::cvec().covers(layer - 1);
    if (ple != nullptr && ple->ready() && layer == 1 && (half == 0 || half == 1 || half == 3)) {
        if (pending_ffn) {
            const strata::kernels::GrShapes gs0{g.n_embd, g.hc, g.hc_lr};
            gr_write(bb.R, bb.block_out, bb.inject2, gs0, bb.R, stream);
            pending_ffn = false;
        }
        if (ple->hidden_size != g.n_embd || g.hc != 4) {
            err = "block_layer_pre: PLE geometry does not match model geometry";
            return false;
        }
        strata::kernels::PleOut po;
        // Exports must not alias the block's internal workspace. The previous diagnostic views used a
        // different layout inside that workspace: exporting gated values overwrote normalized values
        // before the latter were copied to history. Allocate only the one export the recurrence needs.
        po.normalized = (float*) ((uint8_t*) ple->scratch + strata::kernels::ple_block_scratch_bytes_for_hidden(ple->hidden_size));
        // `result` IS THE RESIDUAL, in place: the block computes `hidden[i] + gated[i] + conv[i]` elementwise,
        // so reading and writing `R` at the same index is well-defined.
        po.result = bb.R;
        try {
            strata::kernels::ple_block_for_hidden(ple->hidden_size, ple->emb_dev, bb.R, ple->hist,
                ple->w, po, ple->scratch, stream, ple->projected_key, ple->projected_value);
        } catch (const std::exception& error) {
            err = std::string("block_layer_pre PLE: ") + error.what();
            return false;
        }

        // ---- AND THE HISTORY ADVANCES, ONCE PER TOKEN, WHICH IS WHAT MAKES IT A CONV HISTORY.
        //
        // `ple_block` deliberately does NOT write back to the history - "the caller keeps ownership of its
        // state and this stays a pure function of its inputs, which is what makes the chunked-versus-single-shot
        // property testable" - so the shift is here.  The layout is ROW-FASTEST (`hist[row + NG_HIST*channel]`,
        // from `ggml_reshape_3d(state, d_conv-1, conv_channels, n_seqs)`), so a row shift is a STRIDED copy of
        // NG_HIST-1 elements per channel and an append is a strided copy of one - not a flat memmove, which
        // would be the natural reading and would scramble the channels.
        strata::kernels::ple_history_advance_for_hidden(ple->hidden_size, ple->hist, po.normalized, stream);
        if (cudaPeekAtLastError() != cudaSuccess) {
            err = "block_layer_pre: the PLE history shift failed";
            return false;
        }
    }
    // A layer index at or beyond the trunk is the in-file MTP (nextn) block. Those blocks are always
    // full-attention QSA layers even though the periodic map would put them on a recurrent slot
    // (Qwen4's layer 40 is 40 % 4 == 0). The trunk never asks for such an index, so this only
    // affects the experimental MTP drafter.
    const bool qsa = layer >= g.n_layers || is_qsa_layer(g, layer);    const LayerView v(tables, layer);    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
// ---- the two halves' GR tensors.  Both halves have the same four names with a different prefix, and the
// prefix is the ONLY thing that distinguishes them - so it is built rather than written twice.
const char* pre[2] = {"hc_attn_", "hc_ffn_"};    const WeightRef* w_norm[2];    const WeightRef* w_down[2];    const WeightRef* w_up[2];    const WeightRef* w_inject[2];    for (int h = 0; h < 2; ++h) {        const std::string a = std::string(pre[h]) + "norm.weight";        const std::string d = std::string(pre[h]) + "down.weight";        const std::string u = std::string(pre[h]) + "up.weight";        const std::string i = std::string(pre[h]) + "inject.weight";        w_norm[h] = v.get(a.c_str());        w_down[h] = v.get(d.c_str());        w_up[h] = v.get(u.c_str());        w_inject[h] = v.get(i.c_str());        if (!w_norm[h] || !w_down[h] || !w_up[h] || !w_inject[h]) {            err = v.name((std::string(pre[h]) + "{norm,down,up,inject}.weight").c_str()) + " is missing";            return false;        }
// The GR weights are BF16 and the arena holds them re-rounded to 2 B/elem.  `gr_read` wants exactly
// that; handing it f32 bytes would walk 2x the tensor inside the arena without faulting.
if (w_down[h]->kind != WeightKind::Bf16InF32 || w_up[h]->kind != WeightKind::Bf16InF32 ||            w_inject[h]->kind != WeightKind::Bf16InF32 || w_norm[h]->kind != WeightKind::F32) {            err = v.name(pre[h]) + "has the wrong engine forms (norm must be F32, the other three bf16)";            return false;        }    }
// ---- half 1: the mixer
float* R = bb.R;
    // R0.11: WHICH STAGES TO RUN.  `stage_prefix == 0` means "as `half` says", so every caller that predates
    // this parameter is bit-for-bit unaffected; `stage_prefix == k` runs stages 0..k-1 and ignores `half`.
    const bool run0 = stage_prefix > 0 ? (stage_prefix >= 1) : (half == 0 || half == 1 || half == 3);
    const bool run1 = stage_prefix > 0 ? (stage_prefix >= 2) : (half == 0 || half == 1);
    const bool run2 = stage_prefix > 0 ? (stage_prefix >= 3) : (half == 0 || half == 1);
    const bool run3 = stage_prefix > 0 ? (stage_prefix >= 4) : (half == 0 || half == 2 || half == 4);
    const bool run4 = stage_prefix > 0 ? (stage_prefix >= 5) : (half == 0 || half == 2 || half == 4);        // R0.9: this is the MIXER half, and `half == 2` skips it entirely.  A `half` of 1 or 0 runs it,
    // and 0 is what every caller before this used.
    if (run0 && !skip_mixer_gr_read) {
st_begin(layer, 0, stream);
    if (fused) {
        strata::kernels::FusedGrArgs fa;
        fa.R = R; fa.R_out = R; fa.apply = pending_ffn; fa.bo_prev = bb.block_out; fa.inj_prev = bb.inject2;
        fa.w_norm = (const float*) w_norm[0]->data; fa.w_down = (const uint16_t*) w_down[0]->data;
        fa.w_up = (const uint16_t*) w_up[0]->data; fa.w_inject = (const uint16_t*) w_inject[0]->data;
        fa.eps = RMS_EPS; fa.lo = bb.gr.lo; fa.rs = bb.gr_rs; fa.inject_out = bb.inject; fa.mixed = bb.mixed;
        strata::kernels::fused_gr_read(fa, stream);
    } else {
    gr_read(R,(const float*)w_norm[0]->data,(const uint16_t*)w_down[0]->data,(const uint16_t*)w_up[0]->data,
        (const uint16_t*)w_inject[0]->data,RMS_EPS,gs,bb.gr,bb.mixed,bb.inject,stream,
        bb.packed_hc_up?w_up[0]->native_data:nullptr,
        bb.packed_hc_down && w_down[0]->native_type==8?w_down[0]->native_data:nullptr,w_up[0]->native_type);
    }
    st_end(layer, 0, stream);    dump_half(bb, g, layer, bb.inject, 2 * g.n_embd, g.hc, stream);        }
    if (run1) {
    st_begin(layer, 1, stream);    if (qsa) {        if (!qsa_layer(tables, g, layer, pos, pos_base, qst, qb, bb.mixed, bb.block_out, stream, err,                            bb.dump))            return false;    } else {        if (!gdn_layer(tables, g, layer, gb, bb.mixed, bb.block_out, stream, err)) return false;    }    st_end(layer, 1, stream);    dump_half(bb, g, layer, bb.block_out, 0, g.n_embd, stream);        }
    if (run2) {
    st_begin(layer, 2, stream);    if (!fused) gr_write(R, bb.block_out, bb.inject, gs, R, stream);    st_end(layer, 2, stream);
// ---- half 2, UP TO AND INCLUDING THE ROUTER.  `gr_read` leaves the normed activation in `bb.mixed` and
// the per-stream injection in `bb.inject`, and BOTH must survive until `block_layer_post` runs - which is
// the contract the two functions have with each other and with the host loop's ordering.
    }
    // R0.9: the FFN front and the ROUTER.  It reads `bb.mixed`/`bb.inject`, which the mixer left -
    // the same contract `block_layer_post` has, and the reason the two are only meaningful in order.
    if (run3) {
st_begin(layer, 3, stream);
    if (fused) {
        strata::kernels::FusedGrArgs fa;
        fa.R = R; fa.R_out = R; fa.apply = true; fa.bo_prev = bb.block_out; fa.inj_prev = bb.inject;
        fa.w_norm = (const float*) w_norm[1]->data; fa.w_down = (const uint16_t*) w_down[1]->data;
        fa.w_up = (const uint16_t*) w_up[1]->data; fa.w_inject = (const uint16_t*) w_inject[1]->data;
        fa.eps = RMS_EPS; fa.lo = bb.gr.lo; fa.rs = bb.gr_rs; fa.inject_out = bb.inject2; fa.mixed = bb.mixed;
        strata::kernels::fused_gr_read(fa, stream);
    } else {
    gr_read(R,(const float*)w_norm[1]->data,(const uint16_t*)w_down[1]->data,(const uint16_t*)w_up[1]->data,
        (const uint16_t*)w_inject[1]->data,RMS_EPS,gs,bb.gr,bb.mixed,bb.inject,stream,
        bb.packed_hc_up?w_up[1]->native_data:nullptr,
        bb.packed_hc_down && w_down[1]->native_type==8?w_down[1]->native_data:nullptr,w_up[1]->native_type);
    }
    st_end(layer, 3, stream);        }
    if (run4) {
    st_begin(layer, 4, stream);    {        const bool ok = moe_route(tables, g, layer, k, mb, bb.mixed, stream, err, db);        st_end(layer, 4, stream);        if (!ok) return false;    }
    // Plan v0.3 P3: after the ring, so the GPU computes the shared expert while the host runs the pool.
    if (g_shared_early && !skip_shared && !moe_shared(tables, g, layer, mb, bb.mixed, stream, err)) return false;
    }
    // Every stage this call was asked to run has run.  There is no other way out: the old `return ok;`
    // lived inside the stage-4 block and restructuring that left the function with no return at all.
    return true;
}
static bool mixer_gr_read_multi_eligible(const WeightTable& tables, const ModelGeometry& g, int64_t layer,
                                         int tokens) {
    using namespace strata::kernels;
    if (g_fused_gr || !gr_read_multi_supported({g.n_embd,g.hc,g.hc_lr},tokens)) return false;
    const LayerView v(tables,layer);
    const WeightRef* norm=v.get("hc_attn_norm.weight");
    const WeightRef* down=v.get("hc_attn_down.weight");
    const WeightRef* up=v.get("hc_attn_up.weight");
    const WeightRef* inject=v.get("hc_attn_inject.weight");
    return norm && down && up && inject && norm->kind==WeightKind::F32 && norm->data &&
           down->kind==WeightKind::Bf16InF32 && down->data && up->kind==WeightKind::Bf16InF32 && up->data &&
           inject->kind==WeightKind::Bf16InF32 && inject->data;
}

static bool mixer_prefill_inputs(const WeightTable& tables,const ModelGeometry& g,int64_t layer,int64_t pos,
                                 int32_t pos_base,const GdnBuffers& gb,const QsaState& qs,const QsaBuffers& qb,
                                 const MoEBuffers* mb,const BlockBuffers* bb,const PleRun* ple,int tokens,
                                 float* mixed,void* stream,std::string& err,bool batch_gr_read) {
    using namespace strata::kernels;
    const auto* dense=bb[0].prompt_gr_dense;
    const int tile=dense && tokens>=32 ? dense->rows : kGrReadMultiMaxTokens;
    if(batch_gr_read && tokens>tile) {
        for(int first=0;first<tokens;) {
            const int count=std::min(tile,tokens-first);
            if(!mixer_prefill_inputs(tables,g,layer,pos+first,pos_base,gb,qs,qb,mb+first,bb+first,
                                    ple?ple+first:nullptr,count,mixed+(size_t)first*g.n_embd,
                                    stream,err,true)) return false;
            first+=count;
        }
        return true;
    }
    stage_mark_begin(layer,27,stream);
    const bool dense_active=dense && tokens>=32;
    const bool batched=batch_gr_read && mixer_gr_read_multi_eligible(tables,g,layer,
                       dense_active ? kGrReadMultiMaxTokens : tokens);
    const bool direct_input=batched && dense_active &&
        qwen4_env_enabled("STRATA_QWEN4_DIRECT_MIXER");
    if (batched) {
        static bool logged=false;
        if(!logged) {
            std::fprintf(stderr,"Qwen4 mixer prefill: multi-row hyper-connection reads enabled (first tile=%d rows)\n",tokens);
            logged=true;
        }
        stage_mark_begin(layer,32,stream);
        // This branch already checked mixer weights and will run the batched
        // read below. The scalar helper has work here only in the PLE layer.
        const bool needs_row_prep=layer==1 || !qwen4_env_enabled("STRATA_QWEN4_SKIP_EMPTY_MIXER_PREP");
        for(int t=0;needs_row_prep && t<tokens;++t) {
            const PleRun* p=ple?&ple[t]:nullptr;
            // Apply the row-local PLE update, but defer its independent mixer GR projection so the tile
            // can use gr_read_multi below. PLE history still advances in exact token order on this stream.
            if(!block_layer_pre(tables,g,layer,pos+t,pos_base,gb,qs,qb,mb[t],8,bb[t],stream,err,
                                nullptr,p,3,0,false,true)) return false;
        }
        stage_mark_end(layer,32,stream);
        const LayerView v(tables,layer);
        const auto* norm=static_cast<const float*>(v.get("hc_attn_norm.weight")->data);
        const auto* down=static_cast<const uint16_t*>(v.get("hc_attn_down.weight")->data);
        const auto* up_weight=v.get("hc_attn_up.weight");
        const auto* up=static_cast<const uint16_t*>(up_weight->data);
        const auto* inject=static_cast<const uint16_t*>(v.get("hc_attn_inject.weight")->data);
        // The direct mixer consumes only the dense tile. FFN produces
        // fresh mixed rows after this mixer finishes on the same stream.
        const bool single_write=direct_input && qwen4_env_enabled("STRATA_QWEN4_PHASE_ARENA");
        std::array<GrReadMultiArgs,kGrDenseMaxRows> args{};
        for(int t=0;t<tokens;++t) {
            args[t].R=bb[t].R; args[t].ws=bb[t].gr; args[t].inject=bb[t].inject;
            args[t].mixed=single_write?mixed+size_t(t)*g.n_embd:bb[t].mixed;
        }
        stage_mark_begin(layer,33,stream);
        try {
            if (dense_active) gr_read_dense_prefill(args.data(),tokens,norm,down,up,inject,*dense,stream,
                direct_input && !single_write?mixed:nullptr,up_weight->native_data,
                v.get("hc_attn_down.weight")->native_type==8?v.get("hc_attn_down.weight")->native_data:nullptr,up_weight->native_type);
            else gr_read_multi(args.data(),tokens,norm,down,up,inject,1e-6f,{g.n_embd,g.hc,g.hc_lr},stream);
        } catch(const std::exception& e) {
            err=std::string("mixer prefill batched GR read: ")+e.what(); return false;
        }
        stage_mark_end(layer,33,stream);
    } else {
        stage_mark_begin(layer,32,stream);
        for(int t=0;t<tokens;++t) {
            const PleRun* p=ple?&ple[t]:nullptr;
            if(!block_layer_pre(tables,g,layer,pos+t,pos_base,gb,qs,qb,mb[t],8,bb[t],stream,err,
                                nullptr,p,3)) return false;
        }
        stage_mark_end(layer,32,stream);
    }
    for(int t=0;!direct_input && t<tokens;++t)
        cudaMemcpyAsync(mixed+(size_t)t*g.n_embd,bb[t].mixed,(size_t)g.n_embd*sizeof(float),
                        cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
    stage_mark_end(layer,27,stream);
    return true;
}

bool block_gdn_prefill(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos,
                       int32_t pos_base, const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb,
                       const MoEBuffers* mb, int64_t k, const BlockBuffers* bb, const PleRun* ple, int tokens,
                       GdnPrefillBuffers& scratch, void* stream, std::string& err,bool batch_gr_read,
                       strata::prefill::Gemm* qkv_gemm,float* qkv_gemm_weight_scratch,int qkv_gemm_rows,
                       int ssm_out_gemm_rows) {
    if (!mb || !bb || tokens<2 || tokens>scratch.capacity || !scratch.mixed || !scratch.out ||
        !gdn_layer_prefill_eligible(tables,g,layer,tokens)) {
        err="block_gdn_prefill: unsupported layer or incomplete tile buffers"; return false;
    }
    // Stage PLE and the hyper-connection input before running the causal mixer. When eligible, the independent
    // GR reads share one multi-row launch set; GDN state still advances in token order.
    if(!mixer_prefill_inputs(tables,g,layer,pos,pos_base,gb,qst,qb,mb,bb,ple,tokens,
                             scratch.mixed,stream,err,batch_gr_read)) return false;
    if (!gdn_layer_prefill(tables,g,layer,gb,scratch.mixed,scratch.out,tokens,scratch,stream,err,
                           qkv_gemm,qkv_gemm_weight_scratch,qkv_gemm_rows,ssm_out_gemm_rows)) return false;
    const strata::kernels::GrShapes gs{g.n_embd,g.hc,g.hc_lr};
    const bool fused=g_fused_gr && strata::kernels::fused_gr_supported(g.n_embd,g.hc,g.hc_lr);
    const bool direct_output=!fused && qwen4_env_enabled("STRATA_QWEN4_DIRECT_MIXER");
    const auto output_row=[&](int t) {
        return direct_output?scratch.out+(size_t)t*g.n_embd:bb[t].block_out;
    };
    for (int t=0;t<tokens;++t) {
        if(!direct_output) cudaMemcpyAsync(bb[t].block_out,scratch.out+(size_t)t*g.n_embd,(size_t)g.n_embd*sizeof(float),
                        cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
        dump_half(bb[t],g,layer,output_row(t),0,g.n_embd,stream);
    }
    if(!fused) {
        for(int first=0;first<tokens;) {
            const int count=std::min(strata::kernels::kGrReadMultiMaxTokens,tokens-first);
            if(count>1 && strata::kernels::gr_write_multi_supported(gs,count)) {
                std::array<strata::kernels::GrWriteMultiArgs,strata::kernels::kGrReadMultiMaxTokens> args{};
                for(int t=0;t<count;++t)
                    args[t]={bb[first+t].R,output_row(first+t),bb[first+t].inject,bb[first+t].R};
                try { strata::kernels::gr_write_multi(args.data(),count,gs,stream); }
                catch(const std::exception& e) { err=std::string("mixer prefill batched GR write: ")+e.what(); return false; }
            } else {
                for(int t=0;t<count;++t) {
                    const int row=first+t;
                    gr_write(bb[row].R,output_row(row),bb[row].inject,gs,bb[row].R,stream);
                }
            }
            first+=count;
        }
    }
    return true;
}

bool block_qsa_prefill(const WeightTable& tables,const ModelGeometry& g,int64_t layer,int64_t pos,
                       int32_t pos_base,const GdnBuffers& gb,const QsaState& qs,const QsaBuffers& qb,
                       const MoEBuffers* mb,int64_t k,const BlockBuffers* bb,const PleRun* ple,int tokens,
                       QsaPrefillBuffers& scratch,void* stream,std::string& err,bool batch_gr_read) {
    if(!mb || !bb || tokens<2 || tokens>scratch.capacity || !scratch.mixed || !scratch.qfull ||
       !qsa_layer_prefill_eligible(tables,layer,tokens)) {
        err="block_qsa_prefill: unsupported layer or incomplete tile buffers"; return false;
    }
    if(qwen4_env_enabled("STRATA_QWEN4_QSA_BLOCK_ENTRY_SYNC") &&
       cudaStreamSynchronize((cudaStream_t)stream)!=cudaSuccess) {
        err="block_qsa_prefill: diagnostic block-entry fence failed"; return false;
    }
    if(!mixer_prefill_inputs(tables,g,layer,pos,pos_base,gb,qs,qb,mb,bb,ple,tokens,
                             scratch.mixed,stream,err,batch_gr_read)) return false;
    if(!qsa_layer_prefill(tables,g,layer,pos,pos_base,qs,qb,scratch.mixed,scratch.mixed,tokens,scratch,stream,err)) return false;
    const strata::kernels::GrShapes gs{g.n_embd,g.hc,g.hc_lr};
    const bool fused=g_fused_gr && strata::kernels::fused_gr_supported(g.n_embd,g.hc,g.hc_lr);
    const bool direct_output=!fused && qwen4_env_enabled("STRATA_QWEN4_DIRECT_MIXER");
    const auto output_row=[&](int t) {
        return direct_output?scratch.mixed+(size_t)t*g.n_embd:bb[t].block_out;
    };
    for(int t=0;t<tokens;++t) {
        // qsa_layer_prefill writes outputs to its input/output span, so this row already lives in scratch.mixed.
        if(!direct_output) cudaMemcpyAsync(bb[t].block_out,scratch.mixed+(size_t)t*g.n_embd,(size_t)g.n_embd*sizeof(float),
                        cudaMemcpyDeviceToDevice,(cudaStream_t)stream);
        dump_half(bb[t],g,layer,output_row(t),0,g.n_embd,stream);
    }
    if(!fused) {
        for(int first=0;first<tokens;) {
            const int count=std::min(strata::kernels::kGrReadMultiMaxTokens,tokens-first);
            if(count>1 && strata::kernels::gr_write_multi_supported(gs,count)) {
                std::array<strata::kernels::GrWriteMultiArgs,strata::kernels::kGrReadMultiMaxTokens> args{};
                for(int t=0;t<count;++t)
                    args[t]={bb[first+t].R,output_row(first+t),bb[first+t].inject,bb[first+t].R};
                try { strata::kernels::gr_write_multi(args.data(),count,gs,stream); }
                catch(const std::exception& e) { err=std::string("mixer prefill batched GR write: ")+e.what(); return false; }
            } else {
                for(int t=0;t<count;++t)
                    gr_write(bb[first+t].R,output_row(first+t),bb[first+t].inject,gs,bb[first+t].R,stream);
            }
            first+=count;
        }
    }
    return true;
}

bool ple_issue_token(const PleRun& p, std::string& err) {
    if (!p.ready()) { err = "ple_issue_token: the PLE run is not ready"; return false; }
    if (p.qwen4_table) {
        if (p.qwen4_pending) { err = "ple_issue_token: the previous token's rows were never collected"; return false; }
        try {
            const auto rows = p.qwen4_table->rows(*p.token, {p.prev[0], p.prev[1]});
            p.qwen4_table->gather(rows, p.emb_host);
        } catch (const std::exception& error) {
            err = std::string("ple_issue_token: ") + error.what(); return false;
        }
        p.qwen4_pending = true;
        return true;
    }
    uint32_t rows[strata::kernels::PLE_N_HEADS];
    strata::kernels::ngram_rows(p.token, p.prev, 1, p.consts, rows);
    if (!p.table->issue(rows)) { err = "ple_issue_token: the previous token's rows were never collected"; return false; }
    return true;
}

bool ple_finish_token(const PleRun& p, void* stream, std::string& err) {
    if (!p.ready()) { err = "ple_finish_token: the PLE run is not ready"; return false; }
    if (p.qwen4_table) {
        if (!p.qwen4_pending) { err = "ple_finish_token: no Qwen4 rows are pending"; return false; }
        p.qwen4_pending = false;
    } else if (!p.table->collect(p.emb_host, err)) { err = "ple_finish_token: " + err; return false; }
    if (cudaMemcpyAsync(p.emb_dev, p.emb_host, (size_t) p.hidden_size * sizeof(float),
                        cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess) {
        err = "ple_finish_token: the row upload failed";
        return false;
    }
    return true;
}

bool ple_stage_token(const PleRun& p, void* stream, std::string& err) {
    if (!ple_issue_token(p, err)) return false;
    return ple_finish_token(p, stream, err);
}

uint64_t ple_run_scratch_bytes() {
    // Internal workspace followed by a disjoint normalized export used for the next history row.
    return strata::kernels::ple_block_scratch_bytes() + strata::kernels::NG_HC_DIM * sizeof(float);
}
uint64_t ple_run_scratch_bytes_for_hidden(int n_embd) {
    return strata::kernels::ple_block_scratch_bytes_for_hidden(n_embd) + (uint64_t) 4 * n_embd * sizeof(float);
}

bool block_layer_post(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k,                      const MoEBuffers& mb, const BlockBuffers& bb, const float* parts, void* stream,                      std::string& err,bool defer_gr_write,bool precombined) {    const strata::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
// `bb.mixed` and `bb.inject` are what `block_layer_pre` left, and NOTHING between the two calls may touch
// them - that is what makes `post[l]` safe to launch after the host has run the pool.
st_begin(layer, 5, stream);
    if (!precombined && (g_shared_early ? !moe_combine_parts(g, layer, k, mb, parts, bb.block_out, stream, err)
                       : !moe_finish(tables, g, layer, k, mb, bb.mixed, parts, bb.block_out, stream, err))) return false;
    st_end(layer, 5, stream);    dump_half(bb, g, layer, bb.block_out, (uint64_t) g.n_embd, g.n_embd, stream);    dump_half(bb, g, layer, bb.inject, (uint64_t) 2 * g.n_embd + g.hc, g.hc, stream);
    if(defer_gr_write) return true;
    st_begin(layer, 6, stream);
    const bool steer = strata::kernels::cvec().covers(layer);   // --control-vector-scaled: after this write
    try {
        if (!(g_fused_gr && strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr))) {
            gr_write(bb.R, bb.block_out, bb.inject, gs, bb.R, stream);
            if (steer) strata::kernels::cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, nullptr, 0, nullptr, 0, false, stream);
        } else if (layer == g.n_layers - 1) {
            gr_write(bb.R, bb.block_out, bb.inject2, gs, bb.R, stream);   // materialise R for the head
            if (steer) strata::kernels::cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, nullptr, 0, nullptr, 0, false, stream);
        } else if (steer) {
            // the write the next layer's fused read would have folded, then the vector
            strata::kernels::cvec_apply(bb.R, layer, 1, g.hc * g.n_embd, bb.block_out, g.n_embd, bb.inject2, g.hc,
                                        true, stream);
        }
    } catch (const std::exception& e) {
        err = std::string("block_layer_post: ") + e.what();
        return false;
    }
    st_end(layer, 6, stream);    return true;}
bool block_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t pos, int32_t pos_base,                 const GdnBuffers& gb, const QsaState& qst, const QsaBuffers& qb, const MoEBuffers& mb,                 int64_t k, const BlockBuffers& bb, const float* parts, void* stream, std::string& err,                 const Doorbell* db, const PleRun* ple) {
// The two halves back to back.  `parts` must be THIS layer's experts and must be ready before the call -
// which holds for `session_token`, where the caller supplies them, and does NOT hold for a host loop that
// has only just seen the router.  That is why the captured path calls the halves separately.
if (!block_layer_pre(tables, g, layer, pos, pos_base, gb, qst, qb, mb, k, bb, stream, err, db, ple))        return false;    return block_layer_post(tables, g, layer, k, mb, bb, parts, stream, err);}}
// namespace strata::core
