#pragma once

#include "ple_warmer.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::poly {

inline size_t ple_os_page_bytes() noexcept {
    static const size_t pg = []() -> size_t {
#if defined(_WIN32)
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        return si.dwPageSize >= 4096 ? static_cast<size_t>(si.dwPageSize) : size_t(4096);
#elif defined(__APPLE__)
        return static_cast<size_t>(std::max<long>(getpagesize(), 4096));
#elif defined(__linux__)
        return static_cast<size_t>(std::max<long>(sysconf(_SC_PAGESIZE), 4096));
#else
        return 4096;
#endif
    }();
    return pg;
}

// PVM call accounting, accumulated since resolution (one-time resolution log is emitted by the
// first ple_advise_willneed() call; qwen4 logs the counters when a warm pass completes).
struct PlePrefetchStats {
    unsigned long long calls = 0;
    unsigned long long failures = 0;
    unsigned long last_error = 0;
    bool enabled = false;
};

#if defined(_WIN32)
namespace detail {
// Self-contained copy of WIN32_MEMORY_RANGE_ENTRY so this header still compiles with pre-Win8 SDK
// headers / MinGW / clang-cl; the API is resolved dynamically at runtime.
struct PlePrefetchMemoryRange {
    void* VirtualAddress;
    SIZE_T NumberOfBytes;
};
using PlePrefetchVirtualMemoryFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PlePrefetchMemoryRange*, ULONG);
struct PlePrefetchState {
    PlePrefetchVirtualMemoryFn fn = nullptr;
    bool resolved = false;
    bool disabled_by_env = false;
    bool test_fail = false;
    unsigned long long calls = 0;
    unsigned long long failures = 0;
    unsigned long last_error = 0;
};
inline PlePrefetchState& ple_prefetch_state() noexcept {
    static PlePrefetchState s;
    return s;
}
}  // namespace detail

// Interior page-aligned subrange [begin, end) strictly inside [p, p + n), suitable for
// PrefetchVirtualMemory. Empty when no complete page is covered; never extends outside the range.
inline PlePageRange ple_prefetch_pages(const uint8_t* p, size_t n, size_t pg) noexcept {
    return ple_interior_pages(p, n, pg);
}

inline detail::PlePrefetchState& ple_prefetch_resolve() noexcept {
    auto& st = detail::ple_prefetch_state();
    if (st.resolved) return st;
    st.resolved = true;
    const char* off = std::getenv("STRATA_PLE_PVM");
    if (off && std::strcmp(off, "0") == 0) {
        st.disabled_by_env = true;
        std::fprintf(stderr, "strata-poly: PLE warm prefetch: disabled by STRATA_PLE_PVM=0\n");
        return st;
    }
    // Test hook: forces the API call path to fail (with ERROR_INVALID_PARAMETER) so tests cover
    // call-failure accounting without relying on an OS error. Never set in production.
    const char* tf = std::getenv("STRATA_TEST_PLE_PVM_FAIL");
    st.test_fail = tf && std::strcmp(tf, "1") == 0;
    const HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    st.fn = k32 ? reinterpret_cast<detail::PlePrefetchVirtualMemoryFn>(reinterpret_cast<void*>(
                     GetProcAddress(k32, "PrefetchVirtualMemory")))
               : nullptr;
    if (!st.fn) {
        std::fprintf(stderr, "strata-poly: PLE warm prefetch: unavailable (PrefetchVirtualMemory not found); using page-touch warming\n");
    } else if (st.test_fail) {
        std::fprintf(stderr, "strata-poly: PLE warm prefetch: enabled (PrefetchVirtualMemory; STRATA_TEST_PLE_PVM_FAIL=1)\n");
    } else {
        std::fprintf(stderr, "strata-poly: PLE warm prefetch: enabled (PrefetchVirtualMemory)\n");
    }
    return st;
}

inline PlePrefetchStats ple_prefetch_stats() noexcept {
    const auto& st = detail::ple_prefetch_state();
    PlePrefetchStats out;
    out.calls = st.calls;
    out.failures = st.failures;
    out.last_error = st.last_error;
    out.enabled = st.resolved && st.fn != nullptr && !st.disabled_by_env;
    return out;
}

inline void ple_prefetch_reset_counts() noexcept {
    auto& st = detail::ple_prefetch_state();
    st.calls = 0;
    st.failures = 0;
    st.last_error = 0;
}

// Test-only: clears resolution, env/toggle capture and counters so a test can exercise the
// disabled/failure/enabled paths in one process. Not called by production code.
inline void ple_prefetch_reset_for_test() noexcept {
    detail::ple_prefetch_state() = detail::PlePrefetchState{};
}
#endif

inline void ple_advise_willneed(const uint8_t* p, size_t n) noexcept {
#if defined(_WIN32)
    if (!p || n == 0) return;
    auto& st = ple_prefetch_resolve();
    if (st.disabled_by_env || !st.fn) return;
    const PlePageRange r = ple_prefetch_pages(p, n, ple_os_page_bytes());
    if (r.empty()) return;
    ++st.calls;
    if (st.test_fail) {
        ++st.failures;
        st.last_error = 87ul;  // ERROR_INVALID_PARAMETER: simulated PrefetchVirtualMemory failure
        return;
    }
    detail::PlePrefetchMemoryRange range{};
    range.VirtualAddress = reinterpret_cast<void*>(r.begin);
    range.NumberOfBytes = static_cast<SIZE_T>(r.bytes());
    SetLastError(0);
    if (!st.fn(GetCurrentProcess(), 1, &range, 0)) {
        ++st.failures;
        st.last_error = static_cast<unsigned long>(GetLastError());
    }
#elif defined(__linux__) || defined(__APPLE__)
    if (!p || n == 0) return;
    const size_t pg = ple_os_page_bytes();
    const uintptr_t raw = reinterpret_cast<uintptr_t>(p);
    const uintptr_t a = raw - (raw % pg);
    const uintptr_t b = raw + n;
    if (b > a) (void) madvise(reinterpret_cast<void*>(a), static_cast<size_t>(b - a), MADV_WILLNEED);
#else
    (void) p;
    (void) n;
#endif
}

// Releases whole interior mapped pages of [p, p + n) from the process working set / page tables.
// On Windows, VirtualUnlock on unlocked file-backed mapped pages removes them from the active
// Working Set and moves them to the Standby List (returning FALSE / ERROR_NOT_LOCKED on success),
// keeping them warm in Standby RAM while counting them as available in GlobalMemoryStatusEx().
inline size_t drop_ple_mmap_pages(const uint8_t* p, size_t n) noexcept {
    const PlePageRange r = ple_interior_pages(p, n, ple_os_page_bytes());
    if (r.empty()) return 0;
#if defined(_WIN32)
    (void) VirtualUnlock(reinterpret_cast<LPVOID>(r.begin), static_cast<SIZE_T>(r.bytes()));
    return r.bytes();
#elif defined(__APPLE__)
    (void) msync(reinterpret_cast<void*>(r.begin), r.bytes(), MS_INVALIDATE);
    (void) madvise(reinterpret_cast<void*>(r.begin), r.bytes(), MADV_DONTNEED);
    return r.bytes();
#elif defined(__linux__)
    (void) madvise(reinterpret_cast<void*>(r.begin), r.bytes(), MADV_DONTNEED);
    return r.bytes();
#else
    return 0;
#endif
}

}  // namespace strata::poly
