#pragma once

#include <algorithm>

namespace strata::poly {

// The Pascal phase loan is entered immediately before the prompt's final
// one-row eval. Decode calls eval() for one token or window(), bounded by max_window.
// A later short text prompt may retain this arena; read() splits it into calls
// no wider than its resident scratch rows. Wide prompts and image batches restore it.
// Keep this calculation shared by the normal and recovery transition paths.
constexpr int decode_phase_rows(int prompt_rows, int max_window) {
    return std::min(prompt_rows, std::max(1, max_window));
}

}  // namespace strata::poly
