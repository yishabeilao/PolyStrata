#pragma once
// V33: q4-only KV (no resident Q8 shadow rows) -- accounting, option parsing and ring helpers.
// With `--kv q4_0` every attention layer keeps the Q4_0 rows (block_q4_0 = 18 B / 32 values) and,
// unless the q4-only lane applies, a Q8_0 shadow (codes + scales; 11,968 B/token for this model).
// The layout switch lives in Qwen4::alloc_caches(): CUDA with the direct-read q4_0 attention
// kernels on a supported layout (whole in-VRAM cache or KVBC ring/block cache); other requests
// fall back to q4+q8 with an explicit log.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::core {

struct Q4OnlyKvGeometry {
    uint32_t kv_heads = 2;
    uint32_t head_dim = 256;
    uint32_t attn_layers = 11;
};

// block_q4_0: fp16 scale (2 B) + 32 nibbles (16 B) = 18 B per 32 values.
constexpr uint64_t q4_kv_row_bytes(uint32_t kv_heads, uint32_t head_dim) {
    return 2ull * uint64_t(kv_heads) * (head_dim / 32) * 18ull;   // K + V
}

// Grayscale switch: off (default), auto (q4-only unless a configured cap excludes long contexts), on (force).
enum class Q4OnlyKvMode : uint8_t { Off = 0, Auto = 1, On = 2 };

constexpr bool q4_only_auto_eligible(int64_t max_context, int64_t cap = 0) {
    if (cap <= 0) return true;
    // max_context <= 0 means --max-context was not given (or unbounded); do not silently
    // degrade auto to q4+q8 on an unset context.
    return max_context <= 0 || max_context <= cap;
}

inline bool parse_q4_only_kv_mode(const char* text, Q4OnlyKvMode& out) {
    if (!text) return false;
    std::string v(text);
    for (char& c : v) c = (char) std::tolower((unsigned char) c);
    if (v == "off" || v == "0" || v == "false" || v == "no") { out = Q4OnlyKvMode::Off; return true; }
    if (v == "auto") { out = Q4OnlyKvMode::Auto; return true; }
    if (v == "on" || v == "1" || v == "true" || v == "yes") { out = Q4OnlyKvMode::On; return true; }
    return false;
}

// Default for Options::q4_only_kv: STRATA_POLY_Q4_ONLY_KV, with the same diagnostic as the CLI option.
inline Q4OnlyKvMode q4_only_kv_mode_from_env() {
    const char* v = std::getenv("STRATA_POLY_Q4_ONLY_KV");
    Q4OnlyKvMode m = Q4OnlyKvMode::Off;
    if (v && *v && !parse_q4_only_kv_mode(v, m))
        std::fprintf(stderr, "strata-poly: STRATA_POLY_Q4_ONLY_KV=%s: expected off, auto, or on\n", v);
    return m;
}

// Strict decimal parser for --q4-only-kv-max-context: digits only, no sign/space/trailer/overflow; 0 = unlimited.
inline bool parse_q4_only_kv_max_context(const char* text, int64_t& out) {
    if (!text || text[0] < '0' || text[0] > '9') return false;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || parsed < 0) return false;
    out = (int64_t) parsed;
    return true;
}

// One raw block_q4_0 plane row (K or V) has a 16-byte multiple length for direct/host-KV copies.
constexpr bool q4_only_q4_plane_rows_aligned(uint32_t kv_heads, uint32_t head_dim) {
    return ((uint64_t(kv_heads) * (head_dim / 32) * 18ull) % 16ull) == 0;
}

// Q8_0 shadow: int8 codes + fp16 scales per 32 values, K and V.
constexpr uint64_t q8_shadow_row_bytes(uint32_t kv_heads, uint32_t head_dim) {
    const uint64_t codes = uint64_t(kv_heads) * head_dim;              // int8
    const uint64_t scales = uint64_t(kv_heads) * (head_dim / 32) * 2;  // uint16
    return 2ull * (codes + scales);                                    // K + V
}

// Bytes per token across all attention layers, with or without the resident Q8 shadow.
constexpr uint64_t kv_bytes_per_token(const Q4OnlyKvGeometry& g, bool with_q8_shadow) {
    const uint64_t per_layer = q4_kv_row_bytes(g.kv_heads, g.head_dim) +
                               (with_q8_shadow ? q8_shadow_row_bytes(g.kv_heads, g.head_dim) : 0ull);
    return per_layer * g.attn_layers;
}

// Bytes released at a given context length when the Q8 shadow is not kept resident.
constexpr uint64_t q8_shadow_bytes_for(uint64_t tokens, const Q4OnlyKvGeometry& g) {
    return tokens * q8_shadow_row_bytes(g.kv_heads, g.head_dim) * g.attn_layers;
}

// Rows from logical row p (< hi) that stay contiguous in a ring of `ring` cells (ring <= 0: linear cache).
inline int64_t q4_only_ring_run(int64_t p, int64_t hi, int64_t ring) {
    if (ring <= 0) return hi - p;
    const int64_t cell = p % ring;
    return std::min<int64_t>(hi - p, ring - cell);
}

}  // namespace strata::core
