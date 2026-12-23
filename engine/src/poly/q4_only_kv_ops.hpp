#pragma once
// Qwen4 q4-only KV lane helpers (V33): lane activation policy and the Q4_0/Q8_0 Kvq8 selectors used by
// the attention call sites.  Header-only so the call sites in qwen4.cpp stay a one-line dispatch.

#include <cstdint>
#include <cstdio>

#include "strata/core/q4_only_kv.hpp"
#include "strata/poly/kernels.hpp"

namespace strata::poly::q4_only_ops {

inline Kvq8 kvq8_q4(const void* q4) {
    Kvq8 k{};
    k.q4 = (const int8_t*) q4;
    return k;
}

// Q4_0 direct rows (q4o), else the Q8_0 shadow (q8), else the unreachable fallback (empty).
inline Kvq8 kvq8_sel(bool q4o, const void* q4, bool q8, const int8_t* codes, const uint16_t* scales) {
    if (q4o) return kvq8_q4(q4);
    return q8 ? Kvq8{codes, scales} : Kvq8{};
}

inline Kvq8 kvq8_sel_rs(bool q4o, const void* q4, bool q8, const int8_t* codes, const uint16_t* scales, size_t rs) {
    if (q4o) return kvq8_q4(q4);
    return q8 ? Kvq8{codes, scales, rs} : Kvq8{};
}

struct Q4OnlyLaneInput {
    strata::core::Q4OnlyKvMode mode = strata::core::Q4OnlyKvMode::Off;
    int64_t max_context = 0;
    int64_t cap = 0;                 // --q4-only-kv-max-context (0 = unlimited)
    bool kv_q4 = false;              // opt_.kv_format == KvFmt::kQ4_0
    bool hostkv_planned = false;
    bool basinkv_on = false;
    bool hk_rows_ok = false;
    bool axes = false;
    int ring = 0;                    // kv_ring_alloc(): 0 = whole in-VRAM cache
    int n_kv = 0;
    int head_dim = 0;
};

struct Q4OnlyLaneState {
    bool active = false;
    bool fallback = false;
};

// V33 opt-in q4-only KV lane: drops the resident Q8 shadow of the Q4_0 rows (q8_shadow_row_bytes per attention
// layer per token).  Needs direct-read q4_0 attention kernels on the CUDA backend and either a whole in-VRAM cache
// (ring == 0, no host-KV/BasinKV) or the KVBC ring/block cache (raw Q4_0 ring + pinned Q4_0 mirror, hostkv raw
// planes).  Axes, BasinKV, misaligned rows and unusable block sizes fall back to q4+q8 with a log.
inline Q4OnlyLaneState resolve_q4_only_lane(const Q4OnlyLaneInput& in) {
    using namespace strata::core;
    Q4OnlyLaneState st;
    bool wanted = in.mode != Q4OnlyKvMode::Off;
    if (in.mode == Q4OnlyKvMode::Auto) {
        if (!q4_only_auto_eligible(in.max_context, in.cap)) {
            st.fallback = true;
            wanted = false;
            std::fprintf(stderr, "strata-poly: q4-only KV auto: max_context=%lld > configured cap %lld, falling back to "
                                 "q4+q8 (Q8 shadow stays resident)\n", (long long) in.max_context, (long long) in.cap);
        } else {
            std::fprintf(stderr, "strata-poly: q4-only KV auto: max_context=%lld, cap=%lld (%s), q4-only lane eligible\n",
                         (long long) in.max_context, (long long) in.cap, in.cap <= 0 ? "unlimited" : "configured");
        }
    }
    if (!wanted) return st;
    const bool ring_ok = in.ring == 0 ? (!in.hostkv_planned && !in.basinkv_on) : (in.hostkv_planned && !in.basinkv_on);
    const bool hk_align_ok = !in.hostkv_planned ||
                             (in.hk_rows_ok && q4_only_q4_plane_rows_aligned((uint32_t) in.n_kv, (uint32_t) in.head_dim));
    const bool layout_ok = in.kv_q4 && !in.axes && ring_ok && hk_align_ok && in.head_dim % 32 == 0 && in.n_kv > 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    constexpr bool direct_kernels = true;
#else
    constexpr bool direct_kernels = false;
#endif
    if (!layout_ok) {
        st.fallback = true;
        std::fprintf(stderr, "strata-poly: q4-only KV requested but needs --kv q4_0 with head_dim %% 32 == 0, "
                             "no axes, 16-byte aligned K/V rows for --kv-block-cache, and either a whole in-VRAM "
                             "cache or --kv-block-cache (not BasinKV); falling back to q4+q8 (Q8 shadow stays resident)\n");
    } else if (!direct_kernels) {
        st.fallback = true;
        std::fprintf(stderr, "strata-poly: q4-only KV requested but the q4_0 direct-read attention kernels are not "
                             "built in this prototype; falling back to q4+q8 (Q8 shadow stays resident, "
                             "%llu B per attention layer per token)\n",
                     (unsigned long long) q8_shadow_row_bytes((uint32_t) in.n_kv, (uint32_t) in.head_dim));
    } else {
        st.active = true;
        std::fprintf(stderr, "strata-poly: q4-only KV active: Q8 shadow not allocated\n");
    }
    return st;
}

}  // namespace strata::poly::q4_only_ops
