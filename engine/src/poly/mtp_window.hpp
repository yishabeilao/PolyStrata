#pragma once
// Dynamic MTP window for the Qwen4 auto gate on pre-SM80 GPUs (#818 gates the wide window off there).
// Auto mode starts wide (most) for long requests, then falls back to the stable kBlockWindow (= 4)
// once the verify acceptance rate drops below 75% (hysteresis: at least 16 offered drafts first).
// Explicit --mtp-window 4/8 and non-Qwen4/other architectures never enter this path.

#include <cstdint>
#include <cstdio>

namespace strata::poly {

class DynMtpWindow {
public:
    static constexpr int64_t kLongTokens = 256;
    static constexpr int kMinDrafts = 16;
    static constexpr int kLowAcceptNum = 3, kLowAcceptDen = 4;   // fall back below 75% acceptance

    DynMtpWindow(int base_window, int most, bool dynamic, bool guesses_at_once, int64_t max_new)
        : base_(base_window), window_(base_window) {
        if (!dynamic || guesses_at_once || base_window >= most || max_new < kLongTokens) return;
        window_ = most;
        widened_ = true;
        std::fprintf(stderr, "strata-poly: dynamic MTP window %d->%d (request max_new=%lld, pre-SM80 auto gate)\n",
                     base_window, window_, (long long) max_new);
        std::fflush(stderr);
    }

    int window() const { return window_; }
    bool wide() const { return widened_ && window_ > base_; }
    bool use_cum(bool guesses_at_once, int mtp_cum_env) const {
        return !guesses_at_once && (mtp_cum_env >= 0 ? (mtp_cum_env != 0) : (window_ > base_));
    }

    // One verify round with `offered` drafts and `right` accepted matches.  Returns true on the round
    // the window falls back; the caller then refreshes its window and use_mtp_cum from this object.
    bool observe(int offered, int right) {
        if (!wide() || offered < 1) return false;
        offered_ += offered;
        accepted_ += right;
        if (offered_ < kMinDrafts || accepted_ * kLowAcceptDen >= offered_ * kLowAcceptNum) return false;
        const int from = window_;
        window_ = base_;
        std::fprintf(stderr, "strata-poly: dynamic MTP window %d->%d (acceptance %.2f over %d drafts)\n",
                     from, window_, (double) accepted_ / offered_, offered_);
        std::fflush(stderr);
        return true;
    }

private:
    int base_;
    int window_;
    bool widened_ = false;
    int offered_ = 0, accepted_ = 0;
};

}  // namespace strata::poly
