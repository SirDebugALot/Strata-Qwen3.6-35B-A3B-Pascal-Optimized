#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>
namespace strata::runtime {
// GGUF-derived turn markers preserve the established feed boundaries. A model
// with no matching markers simply uses ordinary tiles. This is request planning,
// not a second model-specific GEN loop or a hard-coded token-ID table.
inline std::vector<int> prompt_boundaries(const std::vector<int32_t>& tokens,
                                          const std::array<int32_t, 3>& markers,
                                          int32_t assistant_role = -1) {
    std::vector<int> out;
    const int n = (int)tokens.size();
    if (n == 0 || markers[0] < 0 || markers[1] < 0) return out;
    if (assistant_role >= 0) {
        // Only the final assistant turn needs a rollback checkpoint. Earlier
        // user and system turns can share its preceding prompt tile.
        if (tokens.back() == markers[0]) return out;
        for (int i = n - 2; i > 0; --i) if (tokens[i] == markers[0]) {
            if (tokens[i + 1] == assistant_role) out.push_back(i);
            break;
        }
        return out;
    }
    for (int i = n - 1; i >= 0; --i) if (tokens[i] == markers[0]) { if (i > 0) out.push_back(i); break; }
    if (tokens[0] == markers[0]) {
        for (int i = 1; i < n; ++i) if (tokens[i] == markers[1]) {
            const int end = i + 1 < n && tokens[i + 1] == markers[2] ? i + 2 : i + 1;
            if (end < n) out.push_back(end);
            break;
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}
}
