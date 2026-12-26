// Unit tests for shared_prefix_disk_policy.hpp (pure logic, no GPU / disk).
#include "shared_prefix_disk_policy.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::poly::SharedPrefixDiskBaseline;
using strata::poly::SharedPrefixDiskThrottle;
using strata::poly::SharedPrefixDiskThrottleDecision;
using strata::poly::SharedPrefixDiskThrottleInput;
using strata::poly::SharedPrefixDiskThrottleReason;
using strata::poly::decide_shared_prefix_disk_save;
using strata::poly::shared_prefix_disk_prefix_key;
using strata::poly::shared_prefix_disk_throttle_reason_name;

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(cond)) {                                                               \
            ++g_failed;                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                            \
    } while (0)

#define CHECK_REASON(d, want_save, want_reason)                                      \
    do {                                                                             \
        const SharedPrefixDiskThrottleDecision& _d = (d);                            \
        ++g_checks;                                                                  \
        if (_d.save != (want_save) || _d.reason != (want_reason)) {                  \
            ++g_failed;                                                              \
            std::fprintf(stderr, "FAIL %s:%d: save=%d reason=%s, want save=%d %s\n", \
                         __FILE__, __LINE__, (int) _d.save,                          \
                         shared_prefix_disk_throttle_reason_name(_d.reason),         \
                         (int) (want_save),                                          \
                         shared_prefix_disk_throttle_reason_name(want_reason));      \
        }                                                                            \
    } while (0)

constexpr uint64_t kBinds = 0x1111222233334444ull;
constexpr int64_t kThreshold = 8192;

SharedPrefixDiskThrottleInput input_for(const std::vector<int32_t>& ids, int64_t cur, int64_t threshold,
                                        uint64_t binds, bool new_session,
                                        SharedPrefixDiskBaseline baseline) {
    SharedPrefixDiskThrottleInput in;
    in.threshold_tokens = threshold;
    in.is_new_session = new_session;
    in.current_binds = binds;
    in.current_tokens = cur;
    in.baseline = baseline;
    in.baseline_is_prefix = strata::poly::shared_prefix_disk_baseline_is_prefix(baseline, binds, ids.data(), cur);
    return in;
}

SharedPrefixDiskBaseline baseline_for(const std::vector<int32_t>& ids, int64_t len, uint64_t binds = kBinds) {
    SharedPrefixDiskBaseline b;
    b.valid = true;
    b.binds = binds;
    b.tokens = len;
    b.prefix_key = shared_prefix_disk_prefix_key(binds, ids.data(), len);
    return b;
}

std::vector<int32_t> make_tokens(int64_t n, int32_t seed = 0) {
    std::vector<int32_t> ids((size_t) n);
    for (int64_t i = 0; i < n; ++i) ids[(size_t) i] = seed + (int32_t) (i * 31 + 7);
    return ids;
}

void test_disabled_has_zero_effect() {
    std::vector<int32_t> ids = make_tokens(6000);
    SharedPrefixDiskThrottle off(0);
    CHECK(!off.enabled());
    CHECK(off.min_delta_tokens() == 0);
    // With no baseline a disabled policy saves; after recording a baseline it still saves.
    auto d0 = off.decide(false, kBinds, ids.data(), 6000);
    CHECK_REASON(d0, true, SharedPrefixDiskThrottleReason::kDisabled);
    off.record_saved(kBinds, shared_prefix_disk_prefix_key(kBinds, ids.data(), 3000), 3000);
    auto d1 = off.decide(false, kBinds, ids.data(), 6000);
    CHECK_REASON(d1, true, SharedPrefixDiskThrottleReason::kDisabled);
    // Negative thresholds are clipped to disabled rather than enabling anything.
    SharedPrefixDiskThrottle neg(-5);
    CHECK(!neg.enabled());
    auto dn = neg.decide(false, kBinds, ids.data(), 6000);
    CHECK_REASON(dn, true, SharedPrefixDiskThrottleReason::kDisabled);
}

void test_first_save_and_basic_threshold() {
    std::vector<int32_t> ids = make_tokens(20000);
    SharedPrefixDiskThrottle th(kThreshold);
    CHECK(th.enabled());
    // No baseline yet: must write.
    auto first = th.decide(false, kBinds, ids.data(), 10000);
    CHECK_REASON(first, true, SharedPrefixDiskThrottleReason::kFirstSave);
    CHECK(first.delta_tokens == 10000);

    th.record_saved(kBinds, shared_prefix_disk_prefix_key(kBinds, ids.data(), 10000), 10000);
    // delta = N - 1 -> skip.
    auto below = th.decide(false, kBinds, ids.data(), 10000 + kThreshold - 1);
    CHECK_REASON(below, false, SharedPrefixDiskThrottleReason::kDeltaBelowThreshold);
    CHECK(below.delta_tokens == kThreshold - 1);
    // delta = N -> write.
    auto at = th.decide(false, kBinds, ids.data(), 10000 + kThreshold);
    CHECK_REASON(at, true, SharedPrefixDiskThrottleReason::kDeltaReachedThreshold);
    CHECK(at.delta_tokens == kThreshold);
    // delta = 0 (identical prefix) -> skip; nothing new to persist.
    auto same = th.decide(false, kBinds, ids.data(), 10000);
    CHECK_REASON(same, false, SharedPrefixDiskThrottleReason::kDeltaBelowThreshold);
    CHECK(same.delta_tokens == 0);
}

void test_consecutive_skips_accumulate_to_threshold() {
    std::vector<int32_t> ids = make_tokens(12000);
    SharedPrefixDiskThrottle th(kThreshold);
    th.record_saved(kBinds, shared_prefix_disk_prefix_key(kBinds, ids.data(), 1000), 1000);
    int skipped = 0;
    int64_t max_unpersisted = 0;
    for (int64_t at : {2000, 3500, 5000, 6500, 8000, 9000}) {
        auto d = th.decide(false, kBinds, ids.data(), at);
        CHECK_REASON(d, false, SharedPrefixDiskThrottleReason::kDeltaBelowThreshold);
        ++skipped;
        max_unpersisted = std::max(max_unpersisted, d.delta_tokens);
    }
    CHECK(skipped == 6);
    // Worst-case re-prefill after a restart is bounded by N - 1.
    CHECK(max_unpersisted == 8000);
    CHECK(max_unpersisted < kThreshold);
    // Cumulative delta reaches the threshold -> write; only a completed write moves the baseline.
    auto go = th.decide(false, kBinds, ids.data(), 9192);
    CHECK_REASON(go, true, SharedPrefixDiskThrottleReason::kDeltaReachedThreshold);
    CHECK(go.delta_tokens == 8192);
    CHECK(th.baseline().tokens == 1000);  // still pending until worker completion
    th.record_saved(kBinds, shared_prefix_disk_prefix_key(kBinds, ids.data(), 9192), 9192);
    auto after = th.decide(false, kBinds, ids.data(), 10000);
    CHECK_REASON(after, false, SharedPrefixDiskThrottleReason::kDeltaBelowThreshold);
    CHECK(after.delta_tokens == 808);
}

void test_rollback_and_branch_force_save() {
    std::vector<int32_t> ids = make_tokens(20000);
    SharedPrefixDiskThrottle th(kThreshold);
    th.record_saved(kBinds, shared_prefix_disk_prefix_key(kBinds, ids.data(), 10000), 10000);

    // Truncation / rollback: shorter than the saved prefix -> write.
    auto rb = th.decide(false, kBinds, ids.data(), 9999);
    CHECK_REASON(rb, true, SharedPrefixDiskThrottleReason::kRolledBack);
    CHECK(rb.delta_tokens == -1);

    // Same length, different content -> write.
    std::vector<int32_t> branch = ids;
    branch[5000] ^= 0x5a5a;
    auto changed = th.decide(false, kBinds, branch.data(), 10000);
    CHECK_REASON(changed, true, SharedPrefixDiskThrottleReason::kPrefixChanged);

    // Longer than baseline, but branched at 5000 -> not a prefix extension -> write.
    auto changed_long = th.decide(false, kBinds, branch.data(), 15000);
    CHECK_REASON(changed_long, true, SharedPrefixDiskThrottleReason::kPrefixChanged);

    // Pure input-level check: prefix_changed flag is honoured even without token hashing.
    SharedPrefixDiskBaseline b = baseline_for(ids, 10000);
    auto in = input_for(ids, 10500, kThreshold, kBinds, false, b);
    in.baseline_is_prefix = false;
    CHECK_REASON(decide_shared_prefix_disk_save(in), true, SharedPrefixDiskThrottleReason::kPrefixChanged);
}

void test_session_and_binds_boundaries_force_save() {
    std::vector<int32_t> ids = make_tokens(20000);
    SharedPrefixDiskBaseline b = baseline_for(ids, 10000);

    // Explicit conversation boundary -> write regardless of small delta.
    auto in_new = input_for(ids, 10500, kThreshold, kBinds, true, b);
    CHECK_REASON(decide_shared_prefix_disk_save(in_new), true, SharedPrefixDiskThrottleReason::kNewSession);

    // Different model/session binds -> write.
    auto in_binds = input_for(ids, 10500, kThreshold, kBinds + 1, false, b);
    CHECK_REASON(decide_shared_prefix_disk_save(in_binds), true, SharedPrefixDiskThrottleReason::kDifferentBinds);

    // Same prefix content under different binds must not match the baseline key.
    CHECK(!strata::poly::shared_prefix_disk_baseline_is_prefix(b, kBinds + 1, ids.data(), 10500));
    // Prefix shorter than token buffer is still a valid prefix only for the same binds.
    CHECK(strata::poly::shared_prefix_disk_baseline_is_prefix(b, kBinds, ids.data(), 10000));
    CHECK(strata::poly::shared_prefix_disk_baseline_is_prefix(b, kBinds, ids.data(), 20000));
    CHECK(!strata::poly::shared_prefix_disk_baseline_is_prefix(b, kBinds, ids.data(), 9999));
}

void test_prefix_key_contract() {
    std::vector<int32_t> ids = make_tokens(64);
    const uint64_t k4 = shared_prefix_disk_prefix_key(kBinds, ids.data(), 4);
    // Prefix key depends only on tokens[0, at), binds and length.
    std::vector<int32_t> extended = ids;
    extended.push_back(123456);
    CHECK(shared_prefix_disk_prefix_key(kBinds, extended.data(), 4) == k4);
    CHECK(shared_prefix_disk_prefix_key(kBinds, ids.data(), 5) != k4);
    CHECK(shared_prefix_disk_prefix_key(kBinds + 1, ids.data(), 4) != k4);
    std::vector<int32_t> mutated = ids;
    mutated[1] += 1;
    CHECK(shared_prefix_disk_prefix_key(kBinds, mutated.data(), 4) != k4);
    // Zero-length baseline is representable and only matches a zero-length prefix marker.
    CHECK(shared_prefix_disk_prefix_key(kBinds, nullptr, 0) == shared_prefix_disk_prefix_key(kBinds, ids.data(), 0));
    SharedPrefixDiskBaseline zero;
    zero.valid = true;
    zero.binds = kBinds;
    zero.tokens = 0;
    zero.prefix_key = shared_prefix_disk_prefix_key(kBinds, nullptr, 0);
    SharedPrefixDiskThrottle th(kThreshold);
    th.record_saved(zero.binds, zero.prefix_key, zero.tokens);
    auto d = th.decide(false, kBinds, ids.data(), 100);
    CHECK_REASON(d, false, SharedPrefixDiskThrottleReason::kDeltaBelowThreshold);
    CHECK(d.delta_tokens == 100);
}

void test_threshold_one_never_skips_positive_delta() {
    std::vector<int32_t> ids = make_tokens(200);
    SharedPrefixDiskThrottle th(1);
    th.record_saved(kBinds, shared_prefix_disk_prefix_key(kBinds, ids.data(), 100), 100);
    CHECK_REASON(th.decide(false, kBinds, ids.data(), 101), true,
                 SharedPrefixDiskThrottleReason::kDeltaReachedThreshold);
    CHECK_REASON(th.decide(false, kBinds, ids.data(), 100), false,
                 SharedPrefixDiskThrottleReason::kDeltaBelowThreshold);
}

void test_stateful_reset_and_large_threshold() {
    std::vector<int32_t> ids = make_tokens(500);
    SharedPrefixDiskThrottle th(1LL << 40);
    th.record_saved(kBinds, shared_prefix_disk_prefix_key(kBinds, ids.data(), 100), 100);
    CHECK_REASON(th.decide(false, kBinds, ids.data(), 499), false,
                 SharedPrefixDiskThrottleReason::kDeltaBelowThreshold);
    th.reset();
    CHECK(!th.baseline().valid);
    CHECK_REASON(th.decide(false, kBinds, ids.data(), 499), true, SharedPrefixDiskThrottleReason::kFirstSave);
}

void test_prefix_key_matches_legacy_formula() {
    // Independent re-implementation of main.cpp's original prefix_file_key ("PREFIX01" seed,
    // binds, count, tokens) to prove the shared policy helper is bit-identical.
    std::vector<int32_t> ids = make_tokens(37, 5);
    for (int64_t at : {0LL, 1LL, 12LL, 37LL}) {
        strata::core::SessionHasher h(0x5052454649583031ull);
        h.update(&kBinds, sizeof kBinds);
        const uint64_t count = (uint64_t) at;
        h.update(&count, sizeof count);
        if (at > 0) h.update(ids.data(), (size_t) at * sizeof(int32_t));
        CHECK(shared_prefix_disk_prefix_key(kBinds, ids.data(), at) == h.digest());
    }
}

}  // namespace

int main() {
    test_disabled_has_zero_effect();
    test_first_save_and_basic_threshold();
    test_consecutive_skips_accumulate_to_threshold();
    test_rollback_and_branch_force_save();
    test_session_and_binds_boundaries_force_save();
    test_prefix_key_contract();
    test_prefix_key_matches_legacy_formula();
    test_threshold_one_never_skips_positive_delta();
    test_stateful_reset_and_large_threshold();
    if (g_failed != 0) {
        std::fprintf(stderr, "FAILED shared_prefix_disk_policy: %d/%d checks failed\n", g_failed, g_checks);
        return 1;
    }
    std::printf("PASS shared_prefix_disk_policy: %d checks (disabled, first save, threshold, accumulation, "
                "rollback, branch, session/binds, key contract)\n", g_checks);
    return 0;
}
