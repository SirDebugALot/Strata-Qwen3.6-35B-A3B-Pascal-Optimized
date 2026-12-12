// Lossless CPU-only repacking. Original GGUF/GPU weights remain unchanged.
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::poly {
// IQ2_XXS has three magnitudes {8,25,43}; a nibble stores magnitude index and sign.
// This removes the repeated grid and parity-sign table lookups at the cost of RAM bandwidth.
struct Iq2PrepackBlock {
    uint16_t d;
    uint8_t scales[8];
    uint8_t codes[128];
};
static_assert(sizeof(Iq2PrepackBlock) == 138);
// Two magnitude bits and one sign bit per coefficient, retaining the same scales.
// Each 32-coefficient group stores 8 magnitude bytes followed by 4 sign bytes.
struct Iq2CompactBlock {
    uint16_t d;
    uint8_t scales[8];
    uint8_t codes[96];
};
static_assert(sizeof(Iq2CompactBlock) == 106);
void iq2_prepack(const uint8_t* native, Iq2PrepackBlock* packed, size_t blocks);
void iq2_prepack3(const uint8_t* native, Iq2CompactBlock* packed, size_t blocks);
// ggml_order=true preserves ggml's single-token float reduction; false preserves iq256_rows.
void iq2_prepack_rows(const Iq2PrepackBlock* weights, int columns, const void* const* activations,
                     int nt, float* const* outputs, int r0, int r1, bool ggml_order);
void iq2_prepack3_rows(const Iq2CompactBlock* weights, int columns, const void* const* activations,
                      int nt, float* const* outputs, int r0, int r1, bool ggml_order);
}
