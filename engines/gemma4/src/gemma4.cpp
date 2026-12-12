// src/poly/gemma4.cpp - Gemma 4's layers.  The reference for the math is llama.cpp's gemma4 graph.
#include "gemma4.hpp"

#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum
constexpr size_t kScoreFloats = size_t(16) << 20;  // the attention's scores of the tokens it takes at a time
constexpr int kQ8PromptStageRows = 1024;   // two global K/V tiles occupy 4 MiB at width 2 * 512

bool mtp_reuse_xq() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_GEMMA4_MTP_REUSE_XQ");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool dense_moe_overlap() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_GEMMA4_DENSE_MOE_OVERLAP");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

bool draft_graph_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_GEMMA4_DRAFT_GRAPH");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// A value a file gives once for the model or once a layer.
int64_t of_layer(const MetaValue& v, int il) {
    if (v.type != MetaType::ARRAY) return (int64_t) v.u;
    if ((size_t) il >= v.items.size()) throw std::runtime_error("a per-layer value of the GGUF ends before its layers");
    return (int64_t) v.items[(size_t) il].u;
}

}  // namespace

Gemma4::~Gemma4() {
    // This graph belongs to the derived assistant, not Engine::graphs_.  Its captured scratch and K/V must
    // remain alive until its last launch finishes; destructors cannot report CUDA failures by throwing.
    if (draft_graph_) {
        if (st_) (void) cudaStreamSynchronize(cs(st_));
        (void) cudaGraphExecDestroy((cudaGraphExec_t) draft_graph_);
        draft_graph_ = nullptr;
    }
    // Derived members are destroyed before Engine::~Engine() synchronizes its streams.  Release the VMM range
    // explicitly while every stream and CUDA object still exists, after waiting for all possible K/V readers.
    if (elastic_kv_.active()) {
        (void) cudaDeviceSynchronize();
        elastic_kv_.release();
    }
}

void Gemma4::begin_pass() {
    clear_draft_graph();
    blocks_.assign(layers_.size(), Block{});
    freq_ = Dev{};
    ple_projection_ = ple_projection_norm_ = Dev{};
}

void Gemma4::load_geometry() {
    // --draft-model is a model of its own here, not a file of this one with a block in it, which is what
    // load_shape() would look for
    std::unique_ptr<Shards> other = std::move(dg_);
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    auto must = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = find(key);
        need(v != nullptr, key);
        return *v;
    };
    gelu_ = true;
    window_ = shape_i("attention.sliding_window");
    dim_full_ = shape_i("attention.key_length");
    dim_swa_ = shape_i("attention.key_length_swa");
    const MetaValue* rot = find("rope.dimension_count");
    const MetaValue* rot_swa = find("rope.dimension_count_swa");
    rot_full_ = rot ? (int) rot->u : dim_full_;
    rot_swa_ = rot_swa ? (int) rot_swa->u : dim_swa_;
    base_full_ = shape_f("rope.freq_base");
    const MetaValue* base_swa = find("rope.freq_base_swa");
    base_swa_ = base_swa ? (float) base_swa->f : base_full_;
    const char* global_q8 = std::getenv("STRATA_GLOBAL_KV_Q8");
    global_q8_ = opt_.global_kv_q8 || (global_q8 && std::strcmp(global_q8, "1") == 0);
    const MetaValue* cap = find("final_logit_softcapping");
    softcap_ = cap ? (float) cap->f : 0.f;

    const MetaValue& pattern = must("attention.sliding_window_pattern");
    const MetaValue& heads = must("attention.head_count");
    const MetaValue& kv = must("attention.head_count_kv");
    swa_.resize((size_t) n_layer_);
    kv_.resize((size_t) n_layer_);
    n_head_ = (int) of_layer(heads, 0);
    for (int il = 0; il < n_layer_; ++il) {
        swa_[(size_t) il] = of_layer(pattern, il) != 0;
        kv_[(size_t) il] = (int) of_layer(kv, il);
        need(of_layer(heads, il) == n_head_, "layers with different numbers of heads");
        need(kv_[(size_t) il] > 0 && n_head_ % kv_[(size_t) il] == 0, "bad attention.head_count_kv");
    }
    need(n_head_ > 0 && n_head_ <= 256, "bad attention.head_count");
    need(window_ > 0 && dim_full_ > 0 && dim_swa_ > 0, "bad attention.sliding_window or key lengths");
    need(!global_q8_ || dim_full_ % KV_Q8_GROUP == 0,
         "global Q8 requires attention.key_length to be a multiple of 64");
    need(shape_i("attention.value_length") == dim_full_ && shape_i("attention.value_length_swa") == dim_swa_,
         "the attention's keys and values differ in length");
    need(rot_full_ % 2 == 0 && rot_full_ <= dim_full_ && rot_swa_ % 2 == 0 && rot_swa_ <= dim_swa_,
         "bad rope.dimension_count");
    const MetaValue* shared = find("attention.shared_kv_layers");
    const int share = shared ? (int) shared->u : 0;
    kv_first_shared_ = n_layer_ - share;
    need(share >= 0 && share < n_layer_ && (!share || kv_first_shared_ >= 2), "bad shared KV layer count");
    for (int il = kv_first_shared_; il < n_layer_; ++il) {
        const int source = kv_first_shared_ - (swa_[il] ? 2 : 1);
        need(swa_[source] == swa_[il] && kv_[source] == kv_[il], "incompatible shared KV geometry");
    }
    const MetaValue* per_layer = find("embedding_length_per_layer_input");
    ple_width_ = per_layer ? (int) per_layer->u : 0;
    need(ple_width_ >= 0 && ple_width_ <= 4096 && (!ple_width_ || ple_width_ % 32 == 0), "bad PLE width");
    if (ple_width_) {
        const TensorInfo* table = gg_->find("per_layer_token_embd.weight");
        const auto* traits = table ? ggml_get_type_traits((ggml_type) table->type) : nullptr;
        need(table && table->shape.size() == 2 && table->shape[0] == uint64_t(ple_width_) * n_layer_ &&
             table->shape[1] == uint64_t(n_vocab_) && traits &&
             (table->type == kTypeF32 || traits->to_float), "bad per-layer token table");
        ple_table_ = gg_->data(*table);
        ple_type_ = table->type;
        ple_row_bytes_ = gg_->payload(*table) / size_t(n_vocab_);
    }

    // the dense MLP's width is its matrix's: a file may give it once a layer
    const TensorInfo* gate = tensor(0, "ffn_gate.weight");
    need(gate && gate->shape.size() == 2, "no blk.0.ffn_gate.weight");
    n_ff_ = (int) gate->shape[1];

    // GELU has no limits to clamp to
    clamp_exp_.assign((size_t) n_layer_, INFINITY);
    clamp_shexp_ = clamp_exp_;

    if (other) {
        dg_ = std::move(other);
        load_draft_shape();
        block_ = dg_.get();   // the file its tensors are read from (home())
        draft_ = true;
    }
}

// The draft model's shape, which must fit this model's: it takes the model's output and its token embeddings, its
// queries have the model's heads, and each of its layers reads the rows of one of the model's.  llama.cpp gives a
// window layer the model's layer before the last, and a full layer the last.
void Gemma4::load_draft_shape() {
    const Shards& g = *dg_;
    const std::string file = opt_.draft_model;
    auto need = [&](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error(file + " is not a draft model for this model: " + what);
    };
    const MetaValue* arch = g.get("general.architecture");
    need(arch && arch->s == "gemma4-assistant",
         "its architecture is " + (arch ? "'" + arch->s + "'" : std::string("missing")) + ", not 'gemma4-assistant'");
    auto must = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = meta_in(g, key);
        need(v != nullptr, std::string("no gemma4-assistant.") + key);
        return *v;
    };
    d_embd_ = (int) must("embedding_length").u;
    d_ff_ = (int) must("feed_forward_length").u;
    d_eps_ = (float) must("attention.layer_norm_rms_epsilon").f;
    const int n = (int) must("block_count").u;
    need((int64_t) must("embedding_length_out").u == n_embd_, "it is made for a model of another width");
    need(d_embd_ > 0 && d_embd_ % 32 == 0 && d_embd_ <= n_embd_ && d_ff_ > 0 && d_ff_ % 32 == 0 && n > 0 && n <= 64,
         "bad embedding_length, feed_forward_length or block_count");
    need((int) must("attention.sliding_window").u == window_, "its window is not the model's");
    const MetaValue& pattern = must("attention.sliding_window_pattern");
    const MetaValue& heads = must("attention.head_count");
    const MetaValue& kv = must("attention.head_count_kv");
    const int dim_full = (int) must("attention.key_length").u, dim_swa = (int) must("attention.key_length_swa").u;
    const MetaValue* rot = meta_in(g, "rope.dimension_count");
    const MetaValue* rot_swa = meta_in(g, "rope.dimension_count_swa");
    const float base_full = (float) must("rope.freq_base").f;
    const MetaValue* base_swa = meta_in(g, "rope.freq_base_swa");
    need(n_layer_ >= 2 && swa_[(size_t) n_layer_ - 2] && !swa_[(size_t) n_layer_ - 1],
         "the model does not end on a window layer and a full layer");
    guess_.assign((size_t) n, Guess{});
    for (int il = 0; il < n; ++il) {
        Guess& G = guess_[(size_t) il];
        G.swa = of_layer(pattern, il) != 0;
        G.of = kv_first_shared_ - (G.swa ? 2 : 1); // assistant reads the actual KV owner
        G.heads = (int) of_layer(heads, il);
        G.dim = G.swa ? dim_swa : dim_full;
        G.n_rot = G.swa ? (rot_swa ? (int) rot_swa->u : dim_swa) : (rot ? (int) rot->u : dim_full);
        need(G.n_rot > 0 && G.n_rot % 2 == 0 && G.n_rot <= G.dim, "bad rope.dimension_count");
        G.theta_scale = std::pow(G.swa && base_swa ? (float) base_swa->f : base_full, -2.f / (float) G.n_rot);
        need(G.heads > 0 && G.heads <= n_head_ && G.heads % kv_[(size_t)G.of] == 0 &&
                 G.dim == (G.swa ? dim_swa_ : dim_full_) &&
                 of_layer(kv, il) == kv_[(size_t) G.of],
             "layer " + std::to_string(il) + "'s heads are not those of the model's layer " + std::to_string(G.of));
    }
}

// Twice, like the model's weights: the first time adds up the arena.
void Gemma4::load_drafter() {
    const Shards& g = *dg_;
    auto up = [&](const std::string& name, int64_t a, int64_t b, Want w) { return upload(g.find(name), name, a, b, w); };
    d_pre_ = up("nextn.pre_projection.weight", 2 * n_embd_, d_embd_, kAnyMat);
    d_post_ = up("nextn.post_projection.weight", d_embd_, n_embd_, kAnyMat);
    d_out_norm_ = up("output_norm.weight", d_embd_, 1, kF32);
    d_table_ = up("token_embd.weight", d_embd_, n_vocab_, kAnyMat);
    d_freq_ = Dev{};
    for (int il = 0; il < (int) guess_.size(); ++il) {
        Guess& G = guess_[(size_t) il];
        auto f32 = [&](const char* n, int64_t a) { return up(blk(il, n), a, 1, kF32); };
        auto mat = [&](const char* n, int64_t a, int64_t b) { return up(blk(il, n), a, b, kAnyMat); };
        G.attn_norm = f32("attn_norm.weight", d_embd_);
        G.wq = mat("attn_q.weight", d_embd_, (int64_t) G.heads * G.dim);
        G.wo = mat("attn_output.weight", (int64_t) G.heads * G.dim, d_embd_);
        G.q_norm = f32("attn_q_norm.weight", G.dim);
        G.post_attn = f32("post_attention_norm.weight", d_embd_);
        G.ffn_norm = f32("ffn_norm.weight", d_embd_);
        G.ffn_gate = mat("ffn_gate.weight", d_embd_, d_ff_);
        G.ffn_up = mat("ffn_up.weight", d_embd_, d_ff_);
        G.ffn_down = mat("ffn_down.weight", d_ff_, d_embd_);
        G.post_ffn = f32("post_ffw_norm.weight", d_embd_);
        if (!G.swa && !d_freq_.p) d_freq_ = up("rope_freqs.weight", G.n_rot / 2, 1, kF32);
        const TensorInfo* s = g.find(blk(il, "layer_output_scale.weight"));
        if (!s) continue;
        if (s->type != kTypeF32 || s->elements() != 1 || g.payload(*s) != sizeof(float))
            throw std::runtime_error(s->name + " is " + shape_of(*s) + ", expected F32 [1]");
        std::memcpy(&G.out_scale, g.data(*s), sizeof(float));
    }
}

void Gemma4::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    auto has = [&](const char* n) { return tensor(il, n) != nullptr; };

    B.swa = swa_[(size_t) il] != 0;
    B.owns_kv = il < kv_first_shared_;
    B.kv_source = B.owns_kv ? il : kv_first_shared_ - (B.swa ? 2 : 1);
    B.q8 = global_q8_ && !B.swa;
    B.dim = B.swa ? dim_swa_ : dim_full_;
    B.n_kv = kv_[(size_t) il];
    B.n_rot = B.swa ? rot_swa_ : rot_full_;
    B.theta_scale = std::pow(B.swa ? base_swa_ : base_full_, -2.f / (float) B.n_rot);
    L.fixed = true;   // the attention's launches read the position on the card when they are recorded

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    B.wq = mat("attn_q.weight", n_embd_, (int64_t) n_head_ * B.dim);
    if (B.owns_kv) {
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) B.n_kv * B.dim);
        if (has("attn_v.weight")) B.wv = mat("attn_v.weight", n_embd_, (int64_t) B.n_kv * B.dim);
        B.k_norm = f32("attn_k_norm.weight", B.dim);
    }
    B.wo = mat("attn_output.weight", (int64_t) n_head_ * B.dim, n_embd_);
    B.q_norm = f32("attn_q_norm.weight", B.dim);
    B.post_attn = f32("post_attention_norm.weight", n_embd_);
    // the full layers' rotary pairs turn by frequencies the file scales; the tensor is the model's, not a layer's
    if (!B.swa && !freq_.p)
        freq_ = upload(gg_->find("rope_freqs.weight"), "rope_freqs.weight", B.n_rot / 2, 1, kF32);

    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
    B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
    B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
    B.post_ffn = f32("post_ffw_norm.weight", n_embd_);
    if (ple_width_) {
        if (!il) {
            // Lossless F32 upload avoids rounding the official F16/BF16 projection
            // and avoids a large per-prompt BF16 expansion workspace on Pascal.
            const TensorInfo* projection = gg_->find("per_layer_model_proj.weight");
            const char* packed = std::getenv("STRATA_GEMMA4_PLE_PROJECTION_BF16_ALIAS");
            const bool alias = packed && std::strcmp(packed, "1") == 0 && projection &&
                               projection->type == kTypeBF16 &&
                               std::min(opt_.prompt_batch, opt_.max_context) >= 512;
            const size_t previous_max = bf16_max_;
            ple_projection_ = upload(projection, "per_layer_model_proj.weight",
                                     n_embd_, ple_width_ * n_layer_, alias ? kFloatMat : kF32);
            // This one matrix expands into idle FFN/attention scratch only while
            // preparing PLE, before layers use those views. Do not allocate a
            // second full-size permanent expansion buffer for it.
            if (alias) bf16_max_ = previous_max;
            ple_projection_norm_ = upload(gg_->find("per_layer_proj_norm.weight"),
                                          "per_layer_proj_norm.weight", ple_width_, 1, kF32);
        }
        static const bool lossless_bf16 = [] {
            const char* v = std::getenv("STRATA_GEMMA4_PLE_LOSSLESS_BF16");
            return v && std::strcmp(v, "1") == 0;
        }();
        const Want storage = lossless_bf16 ? kLosslessFloatMat : kAnyMat;
        B.ple_gate = upload(tensor(il, "inp_gate.weight"), blk(il, "inp_gate.weight"),
                            n_embd_, ple_width_, storage);
        B.ple_proj = upload(tensor(il, "proj.weight"), blk(il, "proj.weight"),
                            ple_width_, n_embd_, storage);
        B.ple_norm = f32("post_norm.weight", n_embd_);
    }
    if (const TensorInfo* s = tensor(il, "layer_output_scale.weight")) {
        if (s->type != kTypeF32 || s->elements() != 1 || home(*s).payload(*s) != sizeof(float))
            throw std::runtime_error(s->name + " is " + shape_of(*s) + ", expected F32 [1]");
        std::memcpy(&B.out_scale, home(*s).data(*s), sizeof(float));
    }
    if (!has("ffn_gate_inp.weight")) return;   // a layer with the MLP alone

    B.rscale = f32("ffn_gate_inp.scale", n_embd_);
    B.post_mlp = f32("post_ffw_norm_1.weight", n_embd_);
    B.pre_moe = f32("pre_ffw_norm_2.weight", n_embd_);
    B.post_moe = f32("post_ffw_norm_2.weight", n_embd_);
    load_moe(il, false);
    B.escale.assign((size_t) n_expert_, 1.f);
    if (const TensorInfo* s = tensor(il, "ffn_down_exps.scale")) {
        if (s->type != kTypeF32 || (int64_t) s->elements() != n_expert_ ||
            home(*s).payload(*s) != (size_t) n_expert_ * sizeof(float))
            throw std::runtime_error(s->name + " is " + shape_of(*s) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        std::memcpy(B.escale.data(), home(*s).data(*s), (size_t) n_expert_ * sizeof(float));
    }
    for (const char* other : {"ffn_gate_exps.scale", "ffn_up_exps.scale", "ffn_gate_up_exps.scale"})
        if (has(other)) throw std::runtime_error(blk(il, other) + ": a scale this engine does not apply");
}

// The draft model's inputs count: the model's output beside a token's embedding, and its MLPs' hidden values.
int Gemma4::widest() const {
    return std::max({n_head_ * std::max(dim_full_, dim_swa_), guess_.empty() ? 0 : 2 * n_embd_, d_ff_});
}

size_t Gemma4::cache_values(const Block& B, int rows) const {
    if (rows <= 0 || B.n_kv <= 0 || B.dim <= 0) throw std::logic_error("bad attention cache shape");
    const size_t heads = (size_t) B.n_kv, dim = (size_t) B.dim, n = (size_t) rows;
    if (heads > std::numeric_limits<size_t>::max() / dim ||
        heads * dim > std::numeric_limits<size_t>::max() / n)
        throw std::overflow_error("the attention cache is too large");
    return n * heads * dim;
}

size_t Gemma4::q8_scale_values(const Block& B, int rows) const {
    if (B.dim % KV_Q8_GROUP != 0) throw std::logic_error("a Q8 attention head is not a multiple of 64");
    return cache_values(B, rows) / KV_Q8_GROUP;
}

size_t Gemma4::one_cache_row_bytes(const Block& B) const {
    const size_t width = (size_t) B.n_kv * B.dim;
    if (!B.q8) {
        if (width > std::numeric_limits<size_t>::max() / sizeof(uint16_t))
            throw std::overflow_error("the attention cache row is too large");
        return width * sizeof(uint16_t);
    }
    const size_t scales = width / KV_Q8_GROUP;
    if (scales > (std::numeric_limits<size_t>::max() - width) / sizeof(uint16_t))
        throw std::overflow_error("the Q8 attention cache row is too large");
    return width + scales * sizeof(uint16_t);
}

void Gemma4::alloc_q8_cache(Block& B, int rows) {
    if (!B.q8 || B.swa || B.keys || B.vals || B.q8_cache)
        throw std::logic_error("bad global Q8 cache allocation");
    const size_t codes = cache_values(B, rows), scales = q8_scale_values(B, rows);
    if (codes > std::numeric_limits<size_t>::max() / 2 ||
        scales > (std::numeric_limits<size_t>::max() - 2 * codes) / (2 * sizeof(uint16_t)))
        throw std::overflow_error("the Q8 attention cache is too large");
    const size_t bytes = 2 * codes + 2 * scales * sizeof(uint16_t);
    B.q8_cache = (uint8_t*) dmalloc(bytes, "the global Q8 attention cache");
    B.keys_q8 = (int8_t*) B.q8_cache;
    B.vals_q8 = B.keys_q8 + codes;
    B.key_scales = (uint16_t*) (B.q8_cache + 2 * codes);
    B.val_scales = B.key_scales + scales;
}

size_t Gemma4::swa_cache_bytes(int rows) const {
    size_t bytes = 0;
    for (const Block& B : blocks_) {
        if (!B.owns_kv) continue;
        if (!B.swa) continue;
        const size_t values = cache_values(B, rows);
        if (values > std::numeric_limits<size_t>::max() / (2 * sizeof(uint16_t)) ||
            bytes > std::numeric_limits<size_t>::max() - 2 * values * sizeof(uint16_t))
            throw std::overflow_error("the attention cache is too large");
        bytes += 2 * values * sizeof(uint16_t);
    }
    return bytes;
}

// The default path keeps the original cache layout.  The optional phase loan uses one compact arena for all
// SWA layers: separate allocations can round each small decode ring up, losing part of the physical loan.
// Resizing needs both arenas briefly; resize_swa_cache can borrow additional expert-cache space for that peak.
void Gemma4::alloc_caches() {
    if (window_ > std::numeric_limits<int>::max() - rows_ ||
        window_ > std::numeric_limits<int>::max() - opt_.window)
        throw std::overflow_error("the attention ring is too large");
    prompt_ring_ = std::min(opt_.max_context, window_ + rows_);
    decode_ring_ = std::min(opt_.max_context, window_ + opt_.window);
    ring_ = prompt_ring_;
    keep_ = std::min(window_, ring_);
    if (decode_ring_ < keep_ || decode_ring_ > prompt_ring_)
        throw std::logic_error("bad prompt and decode attention ring sizes");

    const auto add_pair = [&](size_t& total, const Block& B, int rows) {
        const size_t values = cache_values(B, rows);
        if (values > std::numeric_limits<size_t>::max() / 2 ||
            total > std::numeric_limits<size_t>::max() - 2 * values)
            throw std::overflow_error("the attention cache is too large");
        total += 2 * values;
    };

    // Elastic mode changes only the five full-attention layers.  Their maximum address ranges are reserved once,
    // while the SWA layers remain ordinary rings with the existing phase-loan behavior.  Each K, V, code and scale
    // array begins at a VMM chunk boundary, so CUDA graphs keep valid pointers across growth.
    if (opt_.kv_grow) {
        size_t swa_values = 0;
        for (const Block& B : blocks_) if (B.owns_kv && B.swa) add_pair(swa_values, B, ring_);
        if (swa_values > std::numeric_limits<size_t>::max() / sizeof(uint16_t))
            throw std::overflow_error("the sliding attention cache is too large");
        uint16_t* swa_all = swa_values
                                ? (uint16_t*) dmalloc(swa_values * sizeof(uint16_t), "the sliding attention cache")
                                : nullptr;
        if (swa_phase_loan()) swa_arena_ = swa_all;
        uint16_t* swa_at = swa_all;
        for (Block& B : blocks_) {
            if (!B.owns_kv) continue;
            if (!B.swa) continue;
            const size_t values = cache_values(B, ring_);
            if (swa_phase_loan()) B.cache = swa_at;
            B.keys = swa_at;
            swa_at += values;
            B.vals = swa_at;
            swa_at += values;
            B.ring = ring_;
        }
        if (swa_values && swa_at != swa_all + swa_values)
            throw std::logic_error("bad sliding attention cache layout");

        std::vector<uint64_t> arrays;
        for (const Block& B : blocks_) {
        if (!B.owns_kv) continue;
            if (B.swa) continue;
            const uint64_t width = (uint64_t) B.n_kv * (uint64_t) B.dim;
            if (B.q8) {
                arrays.insert(arrays.end(), {width, width / KV_Q8_GROUP * sizeof(uint16_t),
                                             width, width / KV_Q8_GROUP * sizeof(uint16_t)});
            } else {
                arrays.insert(arrays.end(), {width * sizeof(uint16_t), width * sizeof(uint16_t)});
            }
        }
        const int init = std::min(opt_.kv_grow_init, opt_.max_context);
        constexpr int kGrowStep = 2048;
        if (!elastic_kv_.create(arrays, opt_.max_context, init, kGrowStep))
            throw std::runtime_error("--kv-grow requires CUDA VMM support and enough VRAM for its initial K/V");
        size_t ai = 0;
        for (Block& B : blocks_) {
            if (!B.owns_kv) continue;
            if (B.swa) continue;
            if (B.q8) {
                B.keys_q8 = (int8_t*) elastic_kv_.pointer(ai++);
                B.key_scales = (uint16_t*) elastic_kv_.pointer(ai++);
                B.vals_q8 = (int8_t*) elastic_kv_.pointer(ai++);
                B.val_scales = (uint16_t*) elastic_kv_.pointer(ai++);
                B.q8_cache = (uint8_t*) B.keys_q8;   // non-owning marker; ElasticKv owns the range
            } else {
                B.keys = (uint16_t*) elastic_kv_.pointer(ai++);
                B.vals = (uint16_t*) elastic_kv_.pointer(ai++);
            }
        }
        if (ai != arrays.size()) throw std::logic_error("bad elastic attention cache layout");
        chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1,
                                          (size_t) rows_);
        std::fprintf(stderr,
                     "strata-gemma4: elastic global K/V: %lld of %d rows physically resident "
                     "(%.3f of %.3f MiB, stable VMM addresses, grow step %d)%s\n",
                     (long long) elastic_kv_.mapped_rows(), opt_.max_context,
                     (double) elastic_kv_.mapped_bytes() / (1u << 20),
                     (double) elastic_kv_.full_bytes() / (1u << 20), kGrowStep,
                     global_q8_ ? ", Q8" : ", FP16");
        return;
    }

    if (!swa_phase_loan()) {
        size_t all_values = 0;
        for (const Block& B : blocks_)
            if (B.owns_kv && !B.q8) add_pair(all_values, B, B.swa ? ring_ : opt_.max_context);
        if (all_values > std::numeric_limits<size_t>::max() / sizeof(uint16_t))
            throw std::overflow_error("the attention cache is too large");
        uint16_t* all = all_values ? (uint16_t*) dmalloc(all_values * sizeof(uint16_t), "the attention cache") : nullptr;
        uint16_t* at = all;
        for (Block& B : blocks_) {
            if (!B.owns_kv) continue;
            const int rows = B.swa ? ring_ : opt_.max_context;
            if (B.q8) {
                alloc_q8_cache(B, rows);
                continue;
            }
            const size_t values = cache_values(B, rows);
            B.keys = at;
            at += values;
            B.vals = at;
            at += values;
            if (B.swa) B.ring = rows;
        }
        if (all_values && at != all + all_values) throw std::logic_error("bad attention cache layout");
        chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1,
                                          (size_t) rows_);
        if (global_q8_) {
            size_t bytes = 0, fp16 = 0;
            for (const Block& B : blocks_) if (B.owns_kv && B.q8) {
                bytes += 2 * (size_t) opt_.max_context * one_cache_row_bytes(B);
                fp16 += 2 * cache_values(B, opt_.max_context) * sizeof(uint16_t);
            }
            std::fprintf(stderr, "Global KV Q8 prototype: %.3f MiB (freed %.3f MiB before prompt staging)\n",
                         (double) bytes / (1u << 20), (double) (fp16 - bytes) / (1u << 20));
        }
        return;
    }

    size_t full_values = 0;
    for (const Block& B : blocks_) {
        if (!B.owns_kv) continue;
        if (B.swa || B.q8) continue;
        add_pair(full_values, B, opt_.max_context);
    }
    if (full_values > std::numeric_limits<size_t>::max() / sizeof(uint16_t))
        throw std::overflow_error("the attention cache is too large");
    uint16_t* full = full_values ? (uint16_t*) dmalloc(full_values * sizeof(uint16_t), "the attention cache") : nullptr;
    uint16_t* at = full;
    const size_t swa_bytes = swa_cache_bytes(ring_);
    swa_arena_ = swa_bytes ? (uint16_t*) dmalloc(swa_bytes, "the sliding attention cache") : nullptr;
    uint16_t* swa_at = swa_arena_;
    for (Block& B : blocks_) {
            if (!B.owns_kv) continue;
        const int rows = B.swa ? ring_ : opt_.max_context;
        const size_t values = cache_values(B, rows);
        if (B.swa) {
            B.cache = swa_at;
            B.keys = B.cache;
            B.vals = B.cache + values;
            B.ring = rows;
            swa_at += 2 * values;
        } else if (B.q8) {
            alloc_q8_cache(B, rows);
        } else {
            B.keys = at;
            at += values;
            B.vals = at;
            at += values;
        }
    }
    if (full_values && at != full + full_values) throw std::logic_error("bad attention cache layout");
    if (swa_bytes && swa_at != swa_arena_ + swa_bytes / sizeof(uint16_t))
        throw std::logic_error("bad sliding attention cache layout");
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
    if (global_q8_) {
        size_t bytes = 0, fp16 = 0;
        for (const Block& B : blocks_) if (B.owns_kv && B.q8) {
            bytes += 2 * (size_t) opt_.max_context * one_cache_row_bytes(B);
            fp16 += 2 * cache_values(B, opt_.max_context) * sizeof(uint16_t);
        }
        std::fprintf(stderr, "Global KV Q8 prototype: %.3f MiB (freed %.3f MiB before prompt staging)\n",
                     (double) bytes / (1u << 20), (double) (fp16 - bytes) / (1u << 20));
    }
}

uint64_t Gemma4::kv_grow_need(int64_t rows) const {
    if (!opt_.kv_grow) return 0;
    if (rows < 0 || rows > opt_.max_context)
        throw std::logic_error("the elastic K/V request is outside the context");
    return elastic_kv_.bytes_needed(rows);
}

bool Gemma4::kv_grow_to(int64_t rows) {
    if (!opt_.kv_grow || rows <= elastic_kv_.mapped_rows()) return true;
    const int64_t before = elastic_kv_.mapped_rows();
    const uint64_t bytes_before = elastic_kv_.mapped_bytes();
    if (!elastic_kv_.grow(rows)) return false;
    std::fprintf(stderr,
                 "strata-gemma4: elastic global K/V grown from %lld to %lld resident rows "
                 "(%.3f -> %.3f MiB); full attention remains on the GPU\n",
                 (long long) before, (long long) elastic_kv_.mapped_rows(),
                 (double) bytes_before / (1u << 20),
                 (double) elastic_kv_.mapped_bytes() / (1u << 20));
    return true;
}

int64_t Gemma4::kv_grow_rows() const {
    return opt_.kv_grow ? elastic_kv_.mapped_rows() : opt_.max_context;
}

size_t Gemma4::phase_cache_loan() const {
    if (!swa_phase_loan() || decode_ring_ <= 0 || prompt_ring_ < decode_ring_) return 0;
    return swa_cache_bytes(prompt_ring_) - swa_cache_bytes(decode_ring_);
}

bool Gemma4::needs_prompt_cache(int64_t unread_before_last) const {
    if (!swa_phase_loan() || unread_before_last <= opt_.window) return false;
    return std::any_of(blocks_.begin(), blocks_.end(), [&](const Block& B) {
        return B.swa && B.ring != prompt_ring_;
    });
}

bool Gemma4::needs_decode_cache() const {
    if (!swa_phase_loan()) return false;
    return std::any_of(blocks_.begin(), blocks_.end(), [&](const Block& B) {
        return B.swa && B.ring != decode_ring_;
    });
}

void Gemma4::restore_prompt_cache() {
    if (swa_phase_loan()) resize_swa_cache(prompt_ring_);
}

void Gemma4::release_prompt_cache() {
    if (swa_phase_loan()) resize_swa_cache(decode_ring_);
}

// The row for logical position p moves from p % old_rows to p % rows.  Keep the old arena and every layer view
// intact until all copies finish, then commit the replacement together.  B.cache is a view, never an owner.
void Gemma4::resize_swa_cache(int rows) {
    if (rows < keep_ || rows > prompt_ring_ || (rows != prompt_ring_ && rows != decode_ring_))
        throw std::logic_error("the sliding attention cache has an invalid phase size");
    if (pos_ < 0 || pos_ > opt_.max_context || win_ != 0 || windowed_ || recording_)
        throw std::logic_error("the sliding attention cache cannot change during a model call");
    if (rows == ring_) return;
    const auto phase_started = std::chrono::steady_clock::now();
    if (!swa_arena_ || !state_arena().owns(swa_arena_))
        throw std::logic_error("the sliding attention arena is not tracked");
    uint16_t* old_at = swa_arena_;
    for (const Block& B : blocks_) {
        if (!B.owns_kv) continue;
        if (!B.swa) continue;
        const size_t values = cache_values(B, ring_);
        if (B.ring != ring_ || B.cache != old_at || B.keys != old_at || B.vals != old_at + values)
            throw std::logic_error("bad sliding attention arena layout");
        old_at += 2 * values;
    }
    const size_t old_bytes = swa_cache_bytes(ring_), next_bytes = swa_cache_bytes(rows);
    if (old_at != swa_arena_ + old_bytes / sizeof(uint16_t))
        throw std::logic_error("bad sliding attention arena size");
    clear_draft_graph();
    clear_graphs();
    ck(cudaStreamSynchronize(cs(st_)), "sliding attention cache");

    size_t free_before = 0, total = 0;
    ck(cudaMemGetInfo(&free_before, &total), "sliding attention peak");
    constexpr size_t mib = size_t(1) << 20;
    constexpr size_t guard = 16 * mib;
    if (next_bytes > std::numeric_limits<size_t>::max() - guard - (mib - 1))
        throw std::overflow_error("the sliding attention allocation peak is too large");
    const size_t peak = next_bytes + guard;
    if (free_before < peak && exp_) {
        // A long prompt already reserves its workspace before this call.  A 5..31-token continuation may
        // restore only SWA, reserving the net loan (~99 MiB), while the new arena briefly needs ~300 MiB.
        // Borrow enough expert slots for the full allocation peak; restore the caller's reserve intent even
        // on failure. Extra evictions are harmless, and no K/V pointer or allocation has changed yet.
        const size_t peak_mib = (peak + mib - 1) / mib;
        if (peak_mib > (size_t) std::numeric_limits<int>::max())
            throw std::overflow_error("the sliding attention allocation reserve is too large");
        const int saved_option = opt_.vram_reserve_mib, saved_reserve = reserve_mib_;
        try {
            resize_cache_to(std::max(saved_reserve, (int) peak_mib));
        } catch (...) {
            opt_.vram_reserve_mib = saved_option;
            reserve_mib_ = saved_reserve;
            throw;
        }
        opt_.vram_reserve_mib = saved_option;
        reserve_mib_ = saved_reserve;
        size_t free_after_reserve = 0;
        ck(cudaMemGetInfo(&free_after_reserve, &total), "sliding attention peak");
        std::fprintf(stderr,
                     "strata-gemma4: SWA arena peak borrowed expert space: %.2f -> %.2f MiB CUDA free, "
                     "%.2f MiB new arena; caller reserve %d MiB retained\n",
                     (double) free_before / mib, (double) free_after_reserve / mib,
                     (double) next_bytes / mib, saved_reserve);
        free_before = free_after_reserve;
    }
    uint16_t* next = (uint16_t*) dmalloc(next_bytes, "the compact sliding attention arena");
    const int64_t first = std::max<int64_t>(0, pos_ - keep_);
    uint16_t* next_at = next;
    try {
        for (const Block& B : blocks_) {
        if (!B.owns_kv) continue;
            if (!B.swa) continue;
            const size_t old_values = cache_values(B, ring_), new_values = cache_values(B, rows);
            const size_t width = (size_t) B.n_kv * B.dim;
            for (int part = 0; part < 2; ++part) {
                const uint16_t* src = B.cache + (size_t) part * old_values;
                uint16_t* dst = next_at + (size_t) part * new_values;
                for (int64_t p = first; p < pos_;) {
                    const int64_t from = p % ring_, to = p % rows;
                    const int64_t n = std::min({pos_ - p, (int64_t) ring_ - from, (int64_t) rows - to});
                    if (n <= 0 || (size_t) n > (size_t) keep_)
                        throw std::logic_error("bad sliding attention cache copy");
                    ck(cudaMemcpyAsync(dst + (size_t) to * width, src + (size_t) from * width,
                                       (size_t) n * width * sizeof(uint16_t), cudaMemcpyDeviceToDevice, cs(st_)),
                       "sliding attention cache");
                    p += n;
                }
            }
            next_at += 2 * new_values;
        }
        if (next_at != next + next_bytes / sizeof(uint16_t))
            throw std::logic_error("bad replacement sliding attention arena size");
        ck(cudaStreamSynchronize(cs(st_)), "sliding attention cache");
    } catch (...) {
        (void) cudaStreamSynchronize(cs(st_));
        try { state_arena().release(next); } catch (...) {}
        throw;
    }

    // Re-find after dmalloc(), which may have reallocated the tracking vector. All fallible copy work is done.
    uint16_t* old = swa_arena_;
    if (!state_arena().owns(old)) throw std::logic_error("the sliding attention arena is not tracked");
    state_arena().release(old);
    swa_arena_ = next;
    next_at = next;
    for (Block& B : blocks_) {
            if (!B.owns_kv) continue;
        if (!B.swa) continue;
        const size_t new_values = (size_t) rows * (size_t) B.n_kv * (size_t) B.dim;
        B.cache = next_at;
        B.keys = B.cache;
        B.vals = next_at + new_values;
        B.ring = rows;
        next_at += 2 * new_values;
    }
    ring_ = rows;
    size_t free_after = 0;
    ck(cudaMemGetInfo(&free_after, &total), "sliding attention allocation result");
    std::fprintf(stderr,
                 "strata-gemma4: compact SWA arena %.5f -> %.5f MiB (%d rows); CUDA free %.2f -> %.2f MiB "
                 "(delta %+.2f MiB, before expert refill); phase %.3f ms\n",
                 (double) old_bytes / mib, (double) next_bytes / mib, rows,
                 (double) free_before / mib, (double) free_after / mib,
                 ((double) free_after - (double) free_before) / mib,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - phase_started).count());
}

// Per-token buffers hold rows_ tokens, row after row.
void Gemma4::assign_scratch() {
    clear_draft_graph();
    const size_t n = (size_t) rows_, heads = n * widest();
    awork_ = nullptr;
    q8_stage_ = nullptr;
    q8_stage_rows_ = 0;
    size_t kv = 0;
    for (const Block& B : blocks_) kv = std::max(kv, n * B.n_kv * B.dim);
    qraw_ = fbuf(heads);
    q_ = fbuf(heads);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    vraw_ = fbuf(kv);
    v_ = fbuf(kv);
    att_ = fbuf(heads);
    // chunk_ is the prompt ceiling.  A phase-switched decode arena only needs the rows a call can actually use.
    score_ = fbuf((size_t) std::min(chunk_, rows_) * n_head_ * opt_.max_context);
    mlp_ = fbuf(n * n_embd_);
    rin_ = fbuf(n * n_embd_);
    if (ple_width_) {
        const size_t full = size_t(ple_width_) * n_layer_;
        ple_rows_ = fbuf(n * full);
        ple_values_ = fbuf(n * full);
        ple_gate_ = fbuf(n * ple_width_);
        ple_tmp_ = fbuf(n * ple_width_);
        if (scratch_ && !h_ple_)
            h_ple_ = (float*) hmalloc(size_t(opt_.prompt_batch) * full * sizeof(float), "PLE token rows");
    }
    if (!guess_.empty()) {   // one token at a time
        dxh_ = fbuf(2 * (size_t) n_embd_);
        dg_gate_ = fbuf((size_t) d_ff_);
        dg_up_ = fbuf((size_t) d_ff_);
        dg_h_ = fbuf((size_t) d_ff_);
    }
    if (rows_ >= kStageRows) {
        awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * n_head_);   // a prompt batch's attention
        size_t q8_width = 0;
        for (const Block& B : blocks_)
            if (B.q8) q8_width = std::max(q8_width, (size_t) B.n_kv * B.dim);
        if (q8_width) {
            q8_stage_rows_ = std::min(kQ8PromptStageRows, opt_.max_context);
            // Two FP16 tiles have q8_stage_rows_ * q8_width floats' worth of bytes together.
            q8_stage_ = (uint16_t*) fbuf((size_t) q8_stage_rows_ * q8_width);
        }
    }
}

// A sequence's rows are the full layers': a window layer's are part of its state (save_layer()).
size_t Gemma4::row_bytes() const {
    size_t b = 0;
    for (const Block& B : blocks_) {
        if (!B.owns_kv) continue;
        if (B.swa) continue;
        const size_t one = one_cache_row_bytes(B);
        if (one > (std::numeric_limits<size_t>::max() - b) / 2)
            throw std::overflow_error("the saved attention row is too large");
        b += 2 * one;
    }
    return b;
}

void Gemma4::save_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    for (const Block& B : blocks_) {
        if (!B.owns_kv) continue;
        if (B.swa || n == 0) continue;
        const auto copy = [&](const void* cache, size_t row) {
            const size_t bytes = (size_t) n * row;
            const ProfileTime pcie = pcie_begin();
            ck(cudaMemcpy(dst, (const uint8_t*) cache + (size_t) first * row, bytes, cudaMemcpyDeviceToHost),
               "save rows");
            pcie_end(false, bytes, 1, pcie);
            dst += bytes;
        };
        if (B.q8) {
            const size_t code_row = (size_t) B.n_kv * B.dim;
            const size_t scale_row = code_row / KV_Q8_GROUP * sizeof(uint16_t);
            copy(B.keys_q8, code_row);
            copy(B.key_scales, scale_row);
            copy(B.vals_q8, code_row);
            copy(B.val_scales, scale_row);
        } else {
            const size_t row = (size_t) B.n_kv * B.dim * sizeof(uint16_t);
            copy(B.keys, row);
            copy(B.vals, row);
        }
    }
}

void Gemma4::load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    ensure_kv_capacity(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    for (const Block& B : blocks_) {
        if (!B.owns_kv) continue;
        if (B.swa || n == 0) continue;
        const auto copy = [&](void* cache, size_t row) {
            const size_t bytes = (size_t) n * row;
            const ProfileTime pcie = pcie_begin();
            ck(cudaMemcpy((uint8_t*) cache + (size_t) first * row, src + (size_t) (first - from) * row, bytes,
                          cudaMemcpyHostToDevice),
               "load rows");
            pcie_end(true, bytes, 1, pcie);
            src += (size_t) count * row;
        };
        if (B.q8) {
            const size_t code_row = (size_t) B.n_kv * B.dim;
            const size_t scale_row = code_row / KV_Q8_GROUP * sizeof(uint16_t);
            copy(B.keys_q8, code_row);
            copy(B.key_scales, scale_row);
            copy(B.vals_q8, code_row);
            copy(B.val_scales, scale_row);
        } else {
            const size_t row = (size_t) B.n_kv * B.dim * sizeof(uint16_t);
            copy(B.keys, row);
            copy(B.vals, row);
        }
    }
}

// The last keep_ positions before `pos` as runs of a ring's rows: f(the run's place among the keep_, its first
// ring row, its rows).  A position before the sequence's start has no run.
template <class F>
void Gemma4::window_runs(int64_t pos, int ring, F&& f) const {
    if (ring < keep_) throw std::logic_error("the sliding attention ring is too small");
    for (int64_t p = std::max<int64_t>(0, pos - keep_); p < pos;) {
        const int64_t at = p % ring, m = std::min<int64_t>(pos - p, ring - at);
        f((size_t) (p - (pos - keep_)), (size_t) at, (size_t) m);
        p += m;
    }
}

// What a window layer has of the sequence: the rows the next token attends.
size_t Gemma4::extra_bytes() const {
    size_t b = 0;
    for (const Block& B : blocks_)
        if (B.owns_kv && B.swa) b += 2 * (size_t) keep_ * B.n_kv * B.dim * sizeof(uint16_t);
    return b;
}

// A window layer's rows, behind the recurrent state (which this architecture has none of) and the window layers
// before it.
void Gemma4::save_layer(int il, int64_t pos, uint8_t* dst) {
    if (!blocks_[(size_t) il].owns_kv || !blocks_[(size_t) il].swa) return;
    dst += state_n_ * sizeof(float);
    for (int j = 0; j < il; ++j) {
        const Block& B = blocks_[(size_t) j];
        if (B.owns_kv && B.swa) dst += 2 * (size_t) keep_ * B.n_kv * B.dim * sizeof(uint16_t);
    }
    const Block& B = blocks_[(size_t) il];
    const size_t row = (size_t) B.n_kv * B.dim * sizeof(uint16_t);
    for (const uint16_t* cache : {B.keys, B.vals}) {
        std::memset(dst, 0, (size_t) keep_ * row);   // the places of positions before the sequence's start
        window_runs(pos, B.ring, [&](size_t slot, size_t at, size_t m) {
            const size_t bytes = m * row;
            const ProfileTime pcie = pcie_begin();
            ck(cudaMemcpy(dst + slot * row, (const uint8_t*) cache + at * row, bytes, cudaMemcpyDeviceToHost),
               "save state");
            pcie_end(false, bytes, 1, pcie);
        });
        dst += (size_t) keep_ * row;
    }
}

void Gemma4::load_extra(const uint8_t* src, int64_t pos) {
    for (const Block& B : blocks_) {
        if (!B.owns_kv) continue;
        if (!B.swa) continue;
        const size_t row = (size_t) B.n_kv * B.dim * sizeof(uint16_t);
        for (uint16_t* cache : {B.keys, B.vals}) {
            window_runs(pos, B.ring, [&](size_t slot, size_t at, size_t m) {
                const size_t bytes = m * row;
                const ProfileTime pcie = pcie_begin();
                ck(cudaMemcpy((uint8_t*) cache + at * row, src + slot * row, bytes, cudaMemcpyHostToDevice),
                   "load state");
                pcie_end(true, bytes, 1, pcie);
            });
            src += (size_t) keep_ * row;
        }
    }
}

// The recordings of a full layer's head are numbered by the rows they are sized for; a window layer's never
// reads more than its window.
int Gemma4::head_key(int il, int n) const { return swa_[(size_t) il] ? 0 : room_key(n); }
int Gemma4::dense_graph_key(int n) const {
    // E4B's full-attention layers share one capacity; sliding layers need no
    // capacity key. Other architectures retain their per-layer recordings.
    return ple_width_ && n_moe_ == 0 ? room_key(n) : -1;
}

// n tokens' rows from position `pos` into a layer's cache.  A ring's rows may end and go on from its start.  A
// recorded launch stores them from the position at_ holds when it runs.
void Gemma4::store(const float* x, Block& B, bool value, int64_t pos, int n) {
    const int width = B.n_kv * B.dim;
    if (B.swa && B.ring < opt_.max_context && (n < 1 || n > B.ring - window_))
        throw std::logic_error("a call is wider than the sliding attention ring");
    if (B.q8) {
        int8_t* codes = value ? B.vals_q8 : B.keys_q8;
        uint16_t* scales = value ? B.val_scales : B.key_scales;
        if (recording_) return store_q8_at(x, codes, scales, width, at_, n, 0, st_);
        return store_q8(x, codes, scales, width, pos, n, st_);
    }
    uint16_t* cache = value ? B.vals : B.keys;
    if (recording_) return store_f16_at(x, cache, width, at_, n, B.swa ? B.ring : 0, st_);
    if (!B.swa) return store_f16(x, cache, width, pos, n, st_);
    const int at = (int) (pos % B.ring), head = std::min(n, B.ring - at);
    store_f16(x, cache, width, at, head, st_);
    if (head < n) store_f16(x + (size_t) head * width, cache, width, 0, n - head, st_);
}

// A picture's rows see each other in the window layers (llama.cpp reads a picture without the causal mask there,
// and with it in the full layers), so a picture goes into the model in a call of its own.
int64_t Gemma4::whole(int64_t at, int64_t m) const {
    for (const Image& im : images_) {
        if (at >= im.at + im.n) continue;
        if (at < im.at) return std::min(m, im.at - at);
        if (at != im.at) throw std::logic_error("a sequence cannot go on from the middle of a picture");
        if (im.n > rows_)
            throw std::runtime_error("a picture of " + std::to_string(im.n) + " rows is more than a prompt batch (" +
                                     std::to_string(rows_) + "): raise --prompt-batch or lower the picture's tokens");
        return im.n;
    }
    return m;
}

// Queries and keys are normed a head and turned by the position; values are normed without weights.  The scores
// are not scaled: the norms set their size.
void Gemma4::attn(Block& B, int64_t pos, int n) {
    // a call is a picture or has no row of one (whole())
    const Image* im = image_at(pos);
    for (const Image& o : images_)
        if (o.at < pos + n && o.at + o.n > pos && (&o != im || o.at != pos || o.n != n))
            throw std::logic_error("a picture's rows in a call with other rows");
    const bool sees_all = B.swa && im != nullptr;
    const float* freq = B.swa ? nullptr : fp(freq_);
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    lin(B.wq, xn_, qraw_, n, xq_);
    head_norm_rope(qraw_, B.dim, fp(B.q_norm), q_, B.dim, n_head_, B.n_rot, B.theta_scale, pos, n, rms_eps_, st_,
                   freq, nullptr, 1, at);
    if (B.owns_kv) {
    lin(B.wk, xn_, kraw_, n, xq_);
    head_norm_rope(kraw_, B.dim, fp(B.k_norm), k_, B.dim, B.n_kv, B.n_rot, B.theta_scale, pos, n, rms_eps_, st_,
                   freq, nullptr, 1, at);
    const float* values = kraw_;   // a layer without a value projection takes the keys'
    if (B.wv.p) {
        lin(B.wv, xn_, vraw_, n, xq_);
        values = vraw_;
    }
    head_norm_rope(values, B.dim, nullptr, v_, B.dim, B.n_kv, 0, 1.f, pos, n, rms_eps_, st_);
    store(k_, B, false, pos, n);
    store(v_, B, true, pos, n);
    }
    const Block& C = blocks_[(size_t) B.kv_source];
    const int window = B.swa ? window_ : 0, ring = B.swa ? C.ring : 0;
    // a prompt batch through cuBLAS; a few tokens with the kernels that give a token the same bits in any company
    if (B.q8 && n >= kStageRows)
        attend_batch_q8(blas_, q_, C.keys_q8, C.vals_q8, C.key_scales, C.val_scales, pos, n, score_,
                        (size_t) chunk_ * n_head_ * opt_.max_context, awork_, q8_stage_, q8_stage_rows_, att_, B.dim,
                        n_head_, B.n_kv, 1.f, st_, sees_all);
    else if (B.q8)
        attend_q8(q_, C.keys_q8, C.vals_q8, C.key_scales, C.val_scales, pos, n, score_, chunk_, att_, B.dim,
                  n_head_, B.n_kv, 1.f, st_, sees_all, at, !at ? 0 : room(n));
    else if (n >= kStageRows)
        attend_batch(blas_, q_, C.keys, C.vals, pos, n, score_, (size_t) chunk_ * n_head_ * opt_.max_context, awork_,
                     att_, B.dim, n_head_, B.n_kv, 1.f, st_, window, ring, sees_all);
    else
        attend(q_, C.keys, C.vals, pos, n, score_, chunk_, att_, B.dim, n_head_, B.n_kv, 1.f, st_, window, ring,
               sees_all, at, !at ? 0 : B.swa ? std::min(window_ + n - 1, opt_.max_context) : room(n));
    lin(B.wo, att_, ao_, n);
}

// Both schedules use the same normalization, Q8 conversion and matrix kernels.  The delayed dense branch
// supplies separate scratch so it cannot overwrite the routed experts' xn_/xq_ while the CPU uses their copy.
void Gemma4::dense_mlp(const Layer& L, const Block& B, int n, float* input, void* input_q8) {
    rms_norm(r_, fp(L.ffn_norm), input, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(input, input_q8, n * n_embd_, 1, st_);
    lin(B.ffn_gate, input, g_, n, input_q8);
    lin(B.ffn_up, input, u_, n, input_q8);
    geglu(g_, u_, h_, n * n_ff_, st_);
    lin(B.ffn_down, h_, cur_, n);
}

// A layer from its input to its router's copy (a layer without routed experts: to its end).  r_ holds the
// residual with the attention added from the middle on, which the MLP, the router and the experts each norm
// their own way.  A prompt batch's MoE (moe_rows) does its own routing.
void Gemma4::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const int all = n * n_embd_;
    rms_norm(r_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, all, 1, st_);
    dbg("attn_in", il, xn_, n_embd_);
    attn(B, pos_, n);
    rms_norm(ao_, fp(B.post_attn), cur_, n_embd_, n, rms_eps_, st_);
    dbg("attn", il, cur_, n_embd_);
    axpy(cur_, 1.f, r_, all, true, st_);

    const bool delayed_dense = L.moe && dense_moe_overlap() && !(mmq_ && n >= kStageRows);
    if (!delayed_dense) dense_mlp(L, B, n, xn_, xq_);
    if (!L.moe) {
        rms_norm(cur_, fp(B.post_ffn), fo_, n_embd_, n, rms_eps_, st_);
        dbg("ffn", il, fo_, n_embd_);
        axpy(fo_, 1.f, r_, all, true, st_);
        per_layer_embedding(B, il, n);
        if (B.out_scale != 1.f) axpy(r_, B.out_scale, r_, all, false, st_);
        return;
    }
    if (!delayed_dense) {
        rms_norm(cur_, fp(B.post_mlp), mlp_, n_embd_, n, rms_eps_, st_);
        dbg("mlp", il, mlp_, n_embd_);
    }

    rms_norm(r_, fp(B.rscale), rin_, n_embd_, n, rms_eps_, st_);
    rms_norm(r_, fp(B.pre_moe), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, all, 1, st_);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!(mmq_ && n >= kStageRows)) moe_router(L, n);
}

// The router reads the residual, normed and scaled a value at a time (rin_).
void Gemma4::router_scores(const Layer& L, int n) { lin(L.gate_inp, rin_, rl_, n); }

// The router event precedes this branch, so CPU misses can run while the independent dense MLP executes.
// rin_ has finished feeding the router on st_; q8_ is shared sequential scratch.  Keep xn_/xq_ intact for
// cached experts.  Only mlp_ lives until layer_tail(), and shift_rows() already gives each half its own rows.
// Prompt MMQ keeps its original layer_head() schedule.  No routed expert is shared: its sum starts at zero.
void Gemma4::moe_shared(const Layer& L, int il, int n) {
    if (L.moe && dense_moe_overlap() && !(mmq_ && n >= kStageRows)) {
        const Block& B = blocks_[(size_t) il];
        dense_mlp(L, B, n, rin_, q8_);
        rms_norm(cur_, fp(B.post_mlp), mlp_, n_embd_, n, rms_eps_, st_);
        dbg("mlp", il, mlp_, n_embd_);
    }
    ck(cudaMemsetAsync(fo_, 0, (size_t) n * n_embd_ * sizeof(float), cs(st_)), "experts");
}

// The routed experts' sum is normed, the MLP's output is added, their sum is normed again and goes into the
// residual, which the layer then scales.
void Gemma4::layer_tail(Layer&, int il, int n) {
    const Block& B = blocks_[(size_t) il];
    const int all = n * n_embd_;
    rms_norm(fo_, fp(B.post_moe), cur_, n_embd_, n, rms_eps_, st_);
    axpy(mlp_, 1.f, cur_, all, true, st_);
    rms_norm(cur_, fp(B.post_ffn), fo_, n_embd_, n, rms_eps_, st_);
    axpy(fo_, 1.f, r_, all, true, st_);
    if (B.out_scale != 1.f) axpy(r_, B.out_scale, r_, all, false, st_);
}

// Keep each half's MLP output until its tail adds it to the experts' output.
void Gemma4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    mlp_ += by * n_embd_;
    if (ple_width_) {
        ple_rows_ += by * ple_width_ * n_layer_;
        ple_values_ += by * ple_width_ * n_layer_;
        ple_gate_ += by * ple_width_;
        ple_tmp_ += by * ple_width_;
    }
}

void Gemma4::prepare_inputs(const int32_t* tokens, int n) {
    if (!ple_width_) return;
    const size_t full = size_t(ple_width_) * n_layer_;
    const auto* traits = ggml_get_type_traits((ggml_type) ple_type_);
    for (int t = 0; t < n; ++t) {
        if (tokens[t] < 0 || tokens[t] >= n_vocab_)
            throw std::runtime_error("E4B PLE currently requires text token IDs");
        const uint8_t* row = ple_table_ + size_t(tokens[t]) * ple_row_bytes_;
        float* out = h_ple_ + size_t(t) * full;
        if (ple_type_ == kTypeF32) std::memcpy(out, row, full * sizeof(float));
        else traits->to_float(row, out, (int64_t) full);
    }
    const size_t bytes = size_t(n) * full * sizeof(float);
    ck(cudaMemcpyAsync(ple_rows_, h_ple_, bytes, cudaMemcpyHostToDevice, cs(st_)), "PLE token rows");
    if (ple_projection_.type == kTypeBF16 && n >= kStageRows) {
        const size_t count = size_t(n_embd_) * full;
        const uintptr_t first = uintptr_t(g_), limit = uintptr_t(ple_rows_);
        if (limit < first || count > (limit - first) / sizeof(float) ||
            uintptr_t(r_) >= first || uintptr_t(ple_values_) < limit)
            throw std::logic_error("PLE projection scratch alias does not fit or overlaps live inputs/output");
        bf16_to_f32((const uint16_t*)ple_projection_.p, g_, count, st_);
        gemm_f32(blas_, g_, r_, ple_values_, n_embd_, int(full), int(full), n);
    } else {
        lin(ple_projection_, r_, ple_values_, n);
    }
    axpy(ple_values_, 1.f / std::sqrt(float(n_embd_)), ple_values_, int(n * full), false, st_);
    rms_norm(ple_values_, fp(ple_projection_norm_), ple_values_, ple_width_, n * n_layer_, rms_eps_, st_);
    axpy(ple_rows_, std::sqrt(float(ple_width_)), ple_rows_, int(n * full), false, st_);
    axpy(ple_rows_, 1.f, ple_values_, int(n * full), true, st_);
    axpy(ple_values_, 1.f / std::sqrt(2.f), ple_values_, int(n * full), false, st_);
}

void Gemma4::per_layer_embedding(const Block& B, int il, int n) {
    if (!ple_width_) return;
    lin(B.ple_gate, r_, ple_gate_, n);
    static const bool fused = [] {
        const char* v = std::getenv("STRATA_GEMMA4_PLE_FUSED");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (fused) {
        geglu_strided(ple_gate_, ple_values_ + size_t(il) * ple_width_, ple_gate_,
                      ple_width_, ple_width_ * n_layer_, n, st_);
    } else {
    const size_t row = size_t(ple_width_) * sizeof(float);
    ck(cudaMemcpy2DAsync(ple_tmp_, row, ple_values_ + size_t(il) * ple_width_,
                        row * n_layer_, row, n, cudaMemcpyDeviceToDevice, cs(st_)), "PLE layer slice");
    geglu(ple_gate_, ple_tmp_, ple_gate_, n * ple_width_, st_);
    }
    lin(B.ple_proj, ple_gate_, fo_, n);
    rms_norm(fo_, fp(B.ple_norm), cur_, n_embd_, n, rms_eps_, st_);
    axpy(cur_, 1.f, r_, n * n_embd_, true, st_);
}

void Gemma4::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void Gemma4::finish_logits(float* logits, int rows) {
    if (softcap_ > 0.f) softcap(logits, (size_t) rows * n_vocab_, softcap_, st_);
}

// One guess of the draft model.  Its input is the token as the model embeds it and, beside it, the model's output
// for the token before: the model's own for the first guess, and from then on the draft model's guess at it (its
// second output).  Every guess asks from the position of the first, pos(), and reads the rows before it; the
// guessed tokens leave no rows.  The model's scratch is free between its calls, and a guess is narrower than a
// token of the model's.
void Gemma4::draft_step(int32_t token, int i) {
    if (pos_ < 1) throw std::logic_error("draft: the sequence has no token yet");
    const int e = n_embd_;
    const size_t e_bytes = (size_t) e * sizeof(float);
    float* own = hn_ + e;
    embed(token, h_r_);
    const float scale = embed_scale();
    for (int k = 0; k < e; ++k) h_r_[k] *= scale;
    const ProfileTime pcie = pcie_begin();
    ck(cudaMemcpyAsync(dxh_, h_r_, e_bytes, cudaMemcpyHostToDevice, cs(st_)), "draft");
    pcie_end(true, e_bytes, 1, pcie);
    ck(cudaMemcpyAsync(dxh_ + e, i == 0 ? hn_ : own, e_bytes, cudaMemcpyDeviceToDevice, cs(st_)), "draft");
    if (draft_graph_enabled() && opt_.graphs && !opt_.dump) {
        // RoPE asks at pos(), but the assistant reads only target K/V through pos()-1.  Both remain fixed
        // throughout a speculative chain.  A single row needs only the first element at each pointer.
        h_at_[0] = pos_;
        h_at_[1] = pos_ - 1;
        const ProfileTime position_pcie = pcie_begin();
        ck(cudaMemcpyAsync(at_, h_at_, 2 * sizeof(long long), cudaMemcpyHostToDevice, cs(st_)), "draft position");
        pcie_end(true, 2 * sizeof(long long), 1, position_pcie);
        if (!draft_graph_ || pos_ > draft_graph_room_) capture_draft_graph(room(0));
        ck(cudaGraphLaunch((cudaGraphExec_t) draft_graph_, cs(st_)), "draft graph");
        if (cuda_stage_profile()) ++stats_.cuda_graph_replays;
        return;
    }
    draft_core(false, 0);
}

// Device-only work with stable input/output addresses.  Token embedding and the first/recursive hidden-state
// selection happen before this boundary, so the same graph serves greedy and probabilistic proposals.
void Gemma4::draft_core(bool dynamic_position, int attention_room) {
    const int e = n_embd_, a = d_embd_;
    float* own = hn_ + e;
    const long long* query_at = dynamic_position ? at_ : nullptr;
    const long long* keys_at = dynamic_position ? at_ + 1 : nullptr;
    // xq_ is a target-width activation buffer.  A draft pair can reuse its identical quantized input when it
    // fits; lin() only reads a supplied xq and all producers/consumers stay ordered on st_.  Float matrices do
    // not need this conversion, so leave their path alone.  Opt-in for same-binary, lossless A/B measurements.
    const bool reuse_xq = mtp_reuse_xq() && a <= e && a % 32 == 0;
    auto pair_xq = [&](const Dev& left, const Dev& right) -> const void* {
        if (!reuse_xq || left.type == kTypeF32 || left.type == kTypeBF16 ||
            right.type == kTypeF32 || right.type == kTypeBF16)
            return nullptr;
        kernels::native_quantize_q8_1(xn_, xq_, a, 1, st_);
        return xq_;
    };
    float* x = r_;
    lin(d_pre_, dxh_, x, 1);
    for (const Guess& G : guess_) {
        const Block& B = blocks_[(size_t) G.of];
        rms_norm(x, fp(G.attn_norm), xn_, a, 1, d_eps_, st_);
        lin(G.wq, xn_, qraw_, 1);
        head_norm_rope(qraw_, G.dim, fp(G.q_norm), q_, G.dim, G.heads, G.n_rot, G.theta_scale, pos_, 1, d_eps_, st_,
                       G.swa ? nullptr : fp(d_freq_), nullptr, 1, query_at);
        // a window layer's token attends itself and the window_ - 1 before it; the asking token has no row
        if (B.q8)
            attend_q8(q_, B.keys_q8, B.vals_q8, B.key_scales, B.val_scales, pos_ - 1, 1, score_, chunk_, att_,
                      G.dim, G.heads, B.n_kv, 1.f, st_, false, keys_at, attention_room);
        else
            attend(q_, B.keys, B.vals, pos_ - 1, 1, score_, chunk_, att_, G.dim, G.heads, B.n_kv, 1.f, st_,
                   G.swa ? window_ - 1 : 0, G.swa ? B.ring : 0, false, keys_at,
                   !dynamic_position ? 0 : G.swa ? std::min(window_ - 1, opt_.max_context) : attention_room);
        lin(G.wo, att_, ao_, 1);
        rms_norm(ao_, fp(G.post_attn), cur_, a, 1, d_eps_, st_);
        axpy(cur_, 1.f, x, a, true, st_);

        rms_norm(x, fp(G.ffn_norm), xn_, a, 1, d_eps_, st_);
        const void* ffn_xq = pair_xq(G.ffn_gate, G.ffn_up);
        lin(G.ffn_gate, xn_, dg_gate_, 1, ffn_xq);
        lin(G.ffn_up, xn_, dg_up_, 1, ffn_xq);
        geglu(dg_gate_, dg_up_, dg_h_, d_ff_, st_);
        lin(G.ffn_down, dg_h_, cur_, 1);
        rms_norm(cur_, fp(G.post_ffn), fo_, a, 1, d_eps_, st_);
        axpy(fo_, 1.f, x, a, true, st_);
        if (G.out_scale != 1.f) axpy(x, G.out_scale, x, a, false, st_);
    }
    rms_norm(x, fp(d_out_norm_), xn_, a, 1, d_eps_, st_);
    const void* output_xq = pair_xq(d_table_, d_post_);
    lin(d_table_, xn_, logits_, 1, output_xq);
    lin(d_post_, xn_, own, 1, output_xq);
}

void Gemma4::clear_draft_graph() {
    if (!draft_graph_) return;
    if (recording_) throw std::logic_error("the assistant graph cannot change while recording");
    ck(cudaStreamSynchronize(cs(st_)), "clear draft graph");
    ck(cudaGraphExecDestroy((cudaGraphExec_t) draft_graph_), "clear draft graph");
    draft_graph_ = nullptr;
    draft_graph_room_ = 0;
}

void Gemma4::capture_draft_graph(int attention_room) {
    if (recording_ || attention_room < pos_ || attention_room > opt_.max_context)
        throw std::logic_error("bad assistant graph capture state or attention capacity");
    clear_draft_graph();
    cudaGraph_t graph = nullptr;
    ck(cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal), "begin draft graph");
    recording_ = true;
    try {
        draft_core(true, attention_room);
    } catch (...) {
        recording_ = false;
        (void) cudaStreamEndCapture(cs(st_), &graph);
        if (graph) (void) cudaGraphDestroy(graph);
        throw;
    }
    recording_ = false;
    const cudaError_t ended = cudaStreamEndCapture(cs(st_), &graph);
    if (ended != cudaSuccess) {
        if (graph) (void) cudaGraphDestroy(graph);
        ck(ended, "end draft graph");
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t made = cudaGraphInstantiateWithFlags(&exec, graph, 0);
    const cudaError_t released = cudaGraphDestroy(graph);
    if (made != cudaSuccess || released != cudaSuccess) {
        if (exec) (void) cudaGraphExecDestroy(exec);
        ck(made != cudaSuccess ? made : released, "instantiate draft graph");
    }
    draft_graph_ = exec;
    draft_graph_room_ = attention_room;
    recorded_ = true;
    if (cuda_stage_profile()) ++stats_.cuda_graph_records;
}

float Gemma4::embed_scale() const { return std::sqrt((float) n_embd_); }

// What ggml's MoE graph does for this model: the router's scores over the root of the width, a softmax over every
// expert, the n_used most likely with their weights made to sum to one, and each expert's own scale on its output.
void Gemma4::route(int il, const float* logits, int* ids, float* w, float* probs) const {
    const std::vector<float>& escale = blocks_[(size_t) il].escale;
    const float s = 1.f / std::sqrt((float) n_embd_);
    float mx = logits[0] * s;
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e] * s);
    double all = 0.0;
    for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] * s - mx);
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (probs[e] > probs[best]) best = e;
        ids[k] = best;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.f;
    }
    const float denom = std::max(sum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] = w[k] / denom * escale[(size_t) ids[k]];
}

}  // namespace strata::poly
