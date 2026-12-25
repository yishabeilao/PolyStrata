// V33 prototype: q4-only KV accounting (block_q4_0 rows + resident Q8 shadow).
// Model geometry from the Qwen4-35B-A3B GGUF: 11 attention layers (full_attention_interval 4 over
// 41 blocks + 1 MTP), 2 KV heads, head_dim 256.  Matches item-183 audit: q4+q8 = 18,304 B/token,
// q4-only = 6,336 B/token; 512K q8 shadow = 5.84 GiB.
#include "strata/core/q4_only_kv.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::core;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
}  // namespace

int main() {
    const Q4OnlyKvGeometry g;  // 2 KV heads, head_dim 256, 11 attention layers
    CHECK(q4_kv_row_bytes(g.kv_heads, g.head_dim) == 576);          // 288 K + 288 V
    CHECK(q8_shadow_row_bytes(g.kv_heads, g.head_dim) == 1088);     // 2 * (512 + 32)
    CHECK(kv_bytes_per_token(g, /*with_q8_shadow=*/false) == 6336);
    CHECK(kv_bytes_per_token(g, /*with_q8_shadow=*/true) == 18304);

    const uint64_t shadow_512k = q8_shadow_bytes_for(524288, g);
    CHECK(shadow_512k == 6274678784ull);                            // 11,968 B/token * 524,288
    // 5.84 GiB: within 1% of the roadmap's ~5.84G reconciliation figure.
    CHECK(shadow_512k > 6259914833ull && shadow_512k < 6281389670ull);   // 5.83 .. 5.85 GiB
    CHECK(q8_shadow_bytes_for(262144, g) == shadow_512k / 2);

    // Host-KV raw Q4_0 plane row alignment (GPT r7 medium): the row is kv_heads * (head_dim/32) * 18 B.
    CHECK(q4_only_q4_plane_rows_aligned(2, 256));    // 288 B, production Qwen4-35B-A3B geometry
    CHECK(q4_only_q4_plane_rows_aligned(2, 128));    // 144 B
    CHECK(!q4_only_q4_plane_rows_aligned(1, 128));   // 72 B -> must fall back to q4+q8 before hostkv alloc
    CHECK(!q4_only_q4_plane_rows_aligned(1, 64));    // 36 B
    CHECK(q4_only_q4_plane_rows_aligned(4, 64));     // 144 B

    // Grayscale tri-state switch: off (default) / auto (q4-only for all contexts unless capped) / on.
    Q4OnlyKvMode m = Q4OnlyKvMode::Off;
    CHECK(parse_q4_only_kv_mode("auto", m) && m == Q4OnlyKvMode::Auto);
    CHECK(parse_q4_only_kv_mode("ON", m) && m == Q4OnlyKvMode::On);
    CHECK(parse_q4_only_kv_mode("off", m) && m == Q4OnlyKvMode::Off);
    CHECK(parse_q4_only_kv_mode("1", m) && m == Q4OnlyKvMode::On);
    CHECK(!parse_q4_only_kv_mode("maybe", m));
    CHECK(q4_only_auto_eligible(131072));          // default auto (no cap): all contexts q4-only
    CHECK(q4_only_auto_eligible(524288));
    CHECK(q4_only_auto_eligible(131072, 262144));  // optional configured cap still gates long contexts
    CHECK(q4_only_auto_eligible(262144, 262144));
    CHECK(!q4_only_auto_eligible(262145, 262144));
    CHECK(!q4_only_auto_eligible(524288, 262144));
    CHECK(!q4_only_auto_eligible(524288, 524288 - 1));
    CHECK(q4_only_auto_eligible(0, 262144));      // --max-context unset must not degrade auto
    CHECK(q4_only_auto_eligible(0));

    // Strict --q4-only-kv-max-context parser: valid decimal only; reject sign/space/junk/overflow.
    int64_t cap = -1;
    CHECK(parse_q4_only_kv_max_context("0", cap) && cap == 0);
    CHECK(parse_q4_only_kv_max_context("262144", cap) && cap == 262144);
    CHECK(parse_q4_only_kv_max_context("524288", cap) && cap == 524288);
    CHECK(!parse_q4_only_kv_max_context("256k", cap));
    CHECK(!parse_q4_only_kv_max_context("262144x", cap));
    CHECK(!parse_q4_only_kv_max_context("-1", cap));
    CHECK(!parse_q4_only_kv_max_context("+262144", cap));
    CHECK(!parse_q4_only_kv_max_context(" 262144", cap));
    CHECK(!parse_q4_only_kv_max_context("", cap));
    CHECK(!parse_q4_only_kv_max_context("99999999999999999999999999", cap));
    CHECK(parse_q4_only_kv_max_context("9223372036854775807", cap) && cap == INT64_MAX);
    CHECK(!parse_q4_only_kv_max_context("9223372036854775808", cap));

    // Item 203: ring-layout run tiling (half-full ring behaviour pinned by test).
    CHECK(q4_only_ring_run(0, 20, 8) == 8);                              // ring run stops at the wrap
    CHECK(q4_only_ring_run(8, 20, 8) == 8);
    CHECK(q4_only_ring_run(13, 17, 8) == 3);                             // half-full ring tail
    CHECK(q4_only_ring_run(16, 17, 8) == 1);
    CHECK(q4_only_ring_run(3, 17, 0) == 14);                             // linear cache: one contiguous run
    int64_t covered = 0;                                                 // ring layout: runs tile [lo, hi) exactly
    for (int64_t p = 9; p < 31; ) {
        const int64_t run = q4_only_ring_run(p, 31, 8);
        CHECK(run > 0);
        covered += run;
        p += run;
    }
    CHECK(covered == 22);

    // Env default switch (Options::q4_only_kv default): off / auto / on, invalid warns and stays off.
#ifdef _WIN32
    _putenv_s("STRATA_POLY_Q4_ONLY_KV", "auto");
#else
    setenv("STRATA_POLY_Q4_ONLY_KV", "auto", 1);
#endif
    CHECK(q4_only_kv_mode_from_env() == Q4OnlyKvMode::Auto);
#ifdef _WIN32
    _putenv_s("STRATA_POLY_Q4_ONLY_KV", "off");
#else
    setenv("STRATA_POLY_Q4_ONLY_KV", "off", 1);
#endif
    CHECK(q4_only_kv_mode_from_env() == Q4OnlyKvMode::Off);

    if (failed == 0) std::printf("q4_only_kv_test: ALL PASSED (512K q8 shadow = %llu B = %.4f GiB)\n",
                                 (unsigned long long) shadow_512k,
                                 (double) shadow_512k / (double) (1ull << 30));
    return failed == 0 ? 0 : 1;
}
