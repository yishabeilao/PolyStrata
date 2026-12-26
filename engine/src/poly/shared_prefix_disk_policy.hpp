// src/poly/shared_prefix_disk_policy.hpp - throttle policy for shared-prefix disk saves.
//
// Long chats re-save the whole auto-captured shared prefix on every request.  When the
// prompt grows by only a few hundred tokens, rewriting gigabytes for a tiny delta both
// blocks the request thread on enqueue and wears the disk.  This policy decides whether
// a disk save can be skipped because the last snapshot on disk is still close enough to
// the current prefix.
//
// Correctness contract: skipping only suppresses the disk write (and its synchronous
// enqueue); in-memory capture and KV state are untouched.  Disk snapshots are content
// addressed by the full prefix, so the previous snapshot stays loadable on restore and
// at most `min_delta_tokens - 1` tokens are re-prefilled after a restart.
//
// The decision is pure and header-only so it can be unit-tested without a GPU.  The
// stateful SharedPrefixDiskThrottle is owned by Session and touched only on the request
// thread (the same confinement as Conversations and the writer's completed queue), so
// it needs no lock.

#pragma once

#include <cstdint>

#include <strata/core/conversation_file.hpp>

namespace strata::poly {

// Identity of the last successfully persisted shared-prefix snapshot.
struct SharedPrefixDiskBaseline {
    bool valid = false;
    uint64_t binds = 0;       // session_binds() of the model/session that wrote it
    uint64_t prefix_key = 0;  // shared_prefix_disk_prefix_key() over tokens[0, tokens)
    int64_t tokens = 0;       // prefix length in tokens
};

enum class SharedPrefixDiskThrottleReason : uint8_t {
    kDisabled,               // threshold <= 0: policy off, always save
    kFirstSave,              // no successfully persisted baseline yet
    kNewSession,             // caller signalled a conversation boundary
    kDifferentBinds,         // model/session identity changed
    kRolledBack,             // current prefix is shorter than the saved one
    kPrefixChanged,          // saved prefix is not a prefix of the current tokens
    kDeltaBelowThreshold,    // SKIP: 0 <= current - saved < threshold
    kDeltaReachedThreshold,  // SAVE: current - saved >= threshold
};

inline const char* shared_prefix_disk_throttle_reason_name(SharedPrefixDiskThrottleReason reason) noexcept {
    switch (reason) {
        case SharedPrefixDiskThrottleReason::kDisabled: return "disabled";
        case SharedPrefixDiskThrottleReason::kFirstSave: return "first_save";
        case SharedPrefixDiskThrottleReason::kNewSession: return "new_session";
        case SharedPrefixDiskThrottleReason::kDifferentBinds: return "different_binds";
        case SharedPrefixDiskThrottleReason::kRolledBack: return "rolled_back";
        case SharedPrefixDiskThrottleReason::kPrefixChanged: return "prefix_changed";
        case SharedPrefixDiskThrottleReason::kDeltaBelowThreshold: return "delta_below_threshold";
        case SharedPrefixDiskThrottleReason::kDeltaReachedThreshold: return "delta_reached_threshold";
    }
    return "unknown";
}

struct SharedPrefixDiskThrottleDecision {
    bool save = true;
    SharedPrefixDiskThrottleReason reason = SharedPrefixDiskThrottleReason::kDisabled;
    int64_t delta_tokens = 0;  // current - baseline (or current when no baseline)
};

struct SharedPrefixDiskThrottleInput {
    int64_t threshold_tokens = 0;
    bool is_new_session = false;
    uint64_t current_binds = 0;
    int64_t current_tokens = 0;
    // True when baseline.prefix_key is the content key of the current ids[0, baseline.tokens).
    bool baseline_is_prefix = false;
    SharedPrefixDiskBaseline baseline{};
};

// Pure decision function: no state, no I/O.
inline SharedPrefixDiskThrottleDecision decide_shared_prefix_disk_save(
    const SharedPrefixDiskThrottleInput& in) noexcept {
    SharedPrefixDiskThrottleDecision out;
    out.delta_tokens = in.baseline.valid ? in.current_tokens - in.baseline.tokens : in.current_tokens;
    if (in.threshold_tokens <= 0) {
        out.save = true;
        out.reason = SharedPrefixDiskThrottleReason::kDisabled;
        return out;
    }
    if (!in.baseline.valid) {
        out.save = true;
        out.reason = SharedPrefixDiskThrottleReason::kFirstSave;
        return out;
    }
    if (in.is_new_session) {
        out.save = true;
        out.reason = SharedPrefixDiskThrottleReason::kNewSession;
        return out;
    }
    if (in.current_binds != in.baseline.binds) {
        out.save = true;
        out.reason = SharedPrefixDiskThrottleReason::kDifferentBinds;
        return out;
    }
    if (in.current_tokens < in.baseline.tokens) {
        out.save = true;
        out.reason = SharedPrefixDiskThrottleReason::kRolledBack;
        return out;
    }
    if (!in.baseline_is_prefix) {
        out.save = true;
        out.reason = SharedPrefixDiskThrottleReason::kPrefixChanged;
        return out;
    }
    if (out.delta_tokens < in.threshold_tokens) {
        out.save = false;
        out.reason = SharedPrefixDiskThrottleReason::kDeltaBelowThreshold;
        return out;
    }
    out.save = true;
    out.reason = SharedPrefixDiskThrottleReason::kDeltaReachedThreshold;
    return out;
}

// Content key of tokens[0, at) for `binds`; must stay byte-identical to the shared
// prefix file naming hash so a baseline key is directly comparable to a file key.
inline uint64_t shared_prefix_disk_prefix_key(uint64_t binds, const int32_t* tokens, int64_t at) noexcept {
    strata::core::SessionHasher h(0x5052454649583031ull);  // "PREFIX01" (matches prefix_file_key)
    h.update(&binds, sizeof(binds));
    const uint64_t n = (uint64_t) at;
    h.update(&n, sizeof(n));
    if (at > 0 && tokens != nullptr) h.update(tokens, (size_t) at * sizeof(int32_t));
    return h.digest();
}

// True when the saved baseline prefix is a prefix of the current token sequence.
inline bool shared_prefix_disk_baseline_is_prefix(const SharedPrefixDiskBaseline& baseline, uint64_t binds,
                                                  const int32_t* tokens, int64_t current_tokens) noexcept {
    if (!baseline.valid || current_tokens < baseline.tokens) return false;
    if (baseline.tokens > 0 && tokens == nullptr) return false;
    return shared_prefix_disk_prefix_key(binds, tokens, baseline.tokens) == baseline.prefix_key;
}

// Stateful request-thread wrapper.  Threshold 0 (default) is a no-op: enabled() is false
// and callers keep their original save path untouched.
class SharedPrefixDiskThrottle {
public:
    SharedPrefixDiskThrottle() = default;
    explicit SharedPrefixDiskThrottle(int64_t min_delta_tokens) noexcept
        : min_delta_tokens_(min_delta_tokens > 0 ? min_delta_tokens : 0) {}

    int64_t min_delta_tokens() const noexcept { return min_delta_tokens_; }
    bool enabled() const noexcept { return min_delta_tokens_ > 0; }
    const SharedPrefixDiskBaseline& baseline() const noexcept { return baseline_; }

    SharedPrefixDiskThrottleDecision decide(bool is_new_session, uint64_t binds, const int32_t* tokens,
                                            int64_t tokens_len) const noexcept {
        SharedPrefixDiskThrottleInput in;
        in.threshold_tokens = min_delta_tokens_;
        in.is_new_session = is_new_session;
        in.current_binds = binds;
        in.current_tokens = tokens_len;
        in.baseline = baseline_;
        // Only pay the O(baseline.tokens) prefix-key hash when the cheap checks allow a throttle.
        if (min_delta_tokens_ > 0 && baseline_.valid && !is_new_session && binds == baseline_.binds &&
            tokens_len >= baseline_.tokens) {
            in.baseline_is_prefix =
                shared_prefix_disk_baseline_is_prefix(baseline_, binds, tokens, tokens_len);
        }
        return decide_shared_prefix_disk_save(in);
    }

    // Fold a prefix that is confirmed on disk: a completed worker write or an
    // already-present file reported by the writer's dedup check.
    void record_saved(uint64_t binds, uint64_t prefix_key, int64_t tokens) noexcept {
        baseline_.valid = true;
        baseline_.binds = binds;
        baseline_.prefix_key = prefix_key;
        baseline_.tokens = tokens;
    }

    void reset() noexcept { baseline_ = SharedPrefixDiskBaseline{}; }

private:
    int64_t min_delta_tokens_ = 0;
    SharedPrefixDiskBaseline baseline_{};
};

}  // namespace strata::poly
