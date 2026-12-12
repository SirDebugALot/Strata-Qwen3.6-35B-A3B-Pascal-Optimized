#pragma once

#include "strata/artifact/dequant.hpp"
#include <array>
#include <climits>
#include <stdexcept>
#include <string>

namespace strata::runtime {

// The mapped GGUF model must outlive this view. The large PLE table stays in
// the OS file mapping; gather touches only the sixteen rows for one token.
class Qwen4Ple {
public:
    static constexpr size_t heads = 16, row_elements = 128, row_bytes = 72;
    explicit Qwen4Ple(const strata::GgufModel& model) {
        const auto& meta = model.meta();
        const auto* arch = meta.get("general.architecture");
        if (!arch || arch->type != MetaType::STRING || arch->s != "qwen4exp")
            throw std::runtime_error("Qwen4 PLE requires qwen4exp GGUF metadata");
        if (scalar(meta, "qwen4exp.ple.ngram_size") != 3 ||
            scalar(meta, "qwen4exp.ple.heads_per_ngram") != 8 ||
            scalar(meta, "qwen4exp.embedding_length_per_layer_input") != row_elements)
            throw std::runtime_error("unsupported Qwen4 PLE geometry");
        eos_ = scalar(meta, "qwen4exp.ple.eos_token_id");
        if (eos_ > INT32_MAX) throw std::runtime_error("Qwen4 PLE EOS token is out of range");
        read_array(meta, "qwen4exp.ple.layer_multipliers", multipliers_);
        read_array(meta, "qwen4exp.ple.head_offsets", offsets_);
        read_array(meta, "qwen4exp.ple.head_vocab_sizes", vocab_);
        size_t shard = 0;
        const auto* tensor = model.find("per_layer_token_embd.weight", &shard);
        if (!tensor || tensor->type != 20 || tensor->shape.size() != 2 ||
            tensor->shape[0] != row_elements || !model.in_bounds(*tensor, shard))
            throw std::runtime_error("Qwen4 PLE table must be a bounded IQ4_NL [128, rows] tensor");
        rows_ = tensor->shape[1];
        for (size_t h = 0; h < heads; ++h) {
            if (!vocab_[h] || offsets_[h] > rows_ || vocab_[h] > rows_ - offsets_[h] ||
                offsets_[h] + vocab_[h] > uint64_t(INT32_MAX))
                throw std::runtime_error("Qwen4 PLE head range exceeds its table");
        }
        data_ = model.shard(shard).tensor_data(*tensor);
    }

    // prev is oldest first. EOS or a missing predecessor cuts older context.
    std::array<uint32_t, heads> rows(int32_t token, const std::array<int32_t, 2>& prev) const {
        if (token < 0) throw std::invalid_argument("Qwen4 PLE token must be nonnegative");
        std::array<uint64_t, 3> ctx{uint64_t(token), 0, 0};
        bool cut = false;
        for (size_t i = 1; i < 3; ++i) {
            const int32_t t = prev[2 - i];
            cut = cut || t < 0 || uint64_t(t) == eos_;
            ctx[i] = cut ? eos_ : uint64_t(t);
        }
        std::array<uint32_t, heads> result{};
        uint64_t mixed = ctx[0] * multipliers_[0];
        for (size_t n = 2; n <= 3; ++n) {
            mixed ^= ctx[n - 1] * multipliers_[n - 1];
            for (size_t h = (n - 2) * 8; h < (n - 1) * 8; ++h)
                result[h] = static_cast<uint32_t>(offsets_[h] + mixed % vocab_[h]);
        }
        return result;
    }

    void gather(const std::array<uint32_t, heads>& indices, float* out) const {
        if (!out) throw std::invalid_argument("Qwen4 PLE output is null");
        for (size_t h = 0; h < heads; ++h) {
            if (indices[h] < offsets_[h] || uint64_t(indices[h]) - offsets_[h] >= vocab_[h])
                throw std::out_of_range("Qwen4 PLE row is outside its head range");
        }
        for (size_t h = 0; h < heads; ++h) {
            const auto* row = data_ + uint64_t(indices[h]) * row_bytes;
            for (size_t b = 0; b < row_elements / 32; ++b)
                strata::dequantize_iq4_nl(row + b * 18, out + h * row_elements + b * 32);
        }
    }

    uint64_t table_rows() const { return rows_; }

private:
    static uint64_t scalar(const GgufFile& file, const char* name) {
        const auto* v = file.get(name);
        if (!v || (v->type != MetaType::U32 && v->type != MetaType::U64))
            throw std::runtime_error(std::string("missing or invalid Qwen4 PLE key: ") + name);
        return v->u;
    }
    template<size_t N> static void read_array(const GgufFile& file, const char* name,
                                               std::array<uint64_t, N>& out) {
        const auto* v = file.get(name);
        if (!v || v->type != MetaType::ARRAY || v->elem != MetaType::U64 ||
            v->count != N || v->items.size() != N)
            throw std::runtime_error(std::string("missing or invalid Qwen4 PLE array: ") + name);
        for (size_t i = 0; i < N; ++i) out[i] = v->items[i].u;
    }
    const uint8_t* data_ = nullptr;
    uint64_t rows_ = 0, eos_ = 0;
    std::array<uint64_t, 3> multipliers_{};
    std::array<uint64_t, heads> offsets_{}, vocab_{};
};

} // namespace strata::runtime
