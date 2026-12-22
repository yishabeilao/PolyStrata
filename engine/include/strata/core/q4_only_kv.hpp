#pragma once
// V33 isolation prototype: q4-only KV (drop the resident Q8 shadow rows).
//
// With `--kv q4_0` the engine keeps, per attention layer and token:
//   * the Q4_0 rows (k_q4 / v_q4, block_q4_0 = 18 bytes / 32 values)  -> 576 B (288 K + 288 V)
//   * a Q8_0 shadow of the same rows (codes + scales, K and V)       -> 1,088 B
// so the shadow is 11,968 B/token for this model (11 attention layers, 2 KV heads, head_dim 256);
// at 512K that is 6,274,678,784 B = 5.84 GiB of VRAM that a q4-only lane would release.
//
// The arithmetic below is the accounting used by the prototype's tests and report; the
// layout switch itself lives in Qwen4::alloc_caches() and only turns on for a CUDA build with
// the direct-read q4_0 attention kernels (kernels.cu attend()/attend_batch(), qwen4.cu
// q4_qsa_attend) on a supported layout: the whole in-VRAM cache (ring == 0, no KVBC) or the
// KVBC ring/block cache (--kv-block-cache / --kv-block-stage-above: raw Q4_0 ring rows +
// pinned Q4_0 mirror, no Q8 shadow); any other request falls back to q4+q8 with an explicit log.

#include <cctype>
#include <cerrno>
#include <cstdint>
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

// Grayscale switch: off (default, disabled), auto (q4-only for every context by default; an optional
// configured cap can gate long contexts), on (force the q4-only lane).
enum class Q4OnlyKvMode : uint8_t { Off = 0, Auto = 1, On = 2 };
// auto = q4-only for every context by default; an optional configured cap (0 = unlimited) can gate long contexts.
constexpr bool q4_only_auto_eligible(int64_t max_context, int64_t cap = 0) {
    if (cap <= 0) return true;
    return max_context > 0 && max_context <= cap;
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

// Strict decimal parser for --q4-only-kv-max-context: digits only, no sign/leading space/trailing chars,
// no overflow; 0 is the explicit "unlimited" value. Non-numeric or negative input returns false.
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
    const uint64_t codes = uint64_t(kv_heads) * head_dim;          // int8
    const uint64_t scales = uint64_t(kv_heads) * (head_dim / 32) * 2;  // uint16
    return 2ull * (codes + scales);                                // K + V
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

}  // namespace strata::core
