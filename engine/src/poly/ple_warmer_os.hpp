#pragma once

#include "ple_warmer.hpp"

#include <algorithm>
#include <atomic>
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

struct PlePrefetchStats {
    unsigned long long calls = 0;
    unsigned long long failures = 0;
    unsigned long last_error = 0;
    bool enabled = false;
};

#if defined(_WIN32)
// Per-warm-pass PVM counters. Owned by the caller (qwen4 creates one shared_ptr per warm pass and
// captures it in both willneed and completion callbacks), so concurrent or overlapping Qwen4
// instances never share counters. Atomics make the counters safe to read from any thread.
struct PlePrefetchPass {
    std::atomic<unsigned long long> calls{0};
    std::atomic<unsigned long long> failures{0};
    std::atomic<unsigned long> last_error{0};
};

namespace detail {
// Self-contained copy of WIN32_MEMORY_RANGE_ENTRY so this header still compiles with pre-Win8 SDK
// headers / MinGW / clang-cl; the API is resolved dynamically at runtime.
struct PlePrefetchMemoryRange {
    void* VirtualAddress;
    SIZE_T NumberOfBytes;
};
using PlePrefetchVirtualMemoryFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PlePrefetchMemoryRange*, ULONG);

enum class PlePrefetchKind : uint8_t { kDisabledByEnv = 0, kUnavailable, kEnabled };

// Immutable after construction. Resolved once per process through a function-local static
// (C++11 magic static = thread-safe one-time initialization) and only read afterwards.
struct PlePrefetchBackend {
    PlePrefetchVirtualMemoryFn fn = nullptr;
    PlePrefetchKind kind = PlePrefetchKind::kUnavailable;
};

inline PlePrefetchBackend ple_prefetch_build_backend(PlePrefetchVirtualMemoryFn found_fn,
                                                     bool disabled_by_env, bool emit_log) noexcept {
    PlePrefetchBackend b;
    if (disabled_by_env) {
        b.kind = PlePrefetchKind::kDisabledByEnv;
        if (emit_log) std::fprintf(stderr, "strata-poly: PLE warm prefetch: disabled by STRATA_PLE_PVM=0\n");
        return b;
    }
    b.fn = found_fn;
    if (!b.fn) {
        b.kind = PlePrefetchKind::kUnavailable;
        if (emit_log)
            std::fprintf(stderr,
                         "strata-poly: PLE warm prefetch: unavailable (PrefetchVirtualMemory not found); using page-touch warming\n");
        return b;
    }
    b.kind = PlePrefetchKind::kEnabled;
    if (emit_log) std::fprintf(stderr, "strata-poly: PLE warm prefetch: enabled (PrefetchVirtualMemory)\n");
    return b;
}

inline const PlePrefetchBackend& ple_prefetch_backend() noexcept {
    static const PlePrefetchBackend b = []() -> PlePrefetchBackend {
        const char* off = std::getenv("STRATA_PLE_PVM");
        const bool disabled = off && std::strcmp(off, "0") == 0;
        PlePrefetchVirtualMemoryFn fn = nullptr;
        if (!disabled) {
            const HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
            if (k32) {
                fn = reinterpret_cast<PlePrefetchVirtualMemoryFn>(
                    reinterpret_cast<void*>(GetProcAddress(k32, "PrefetchVirtualMemory")));
            }
        }
        return ple_prefetch_build_backend(fn, disabled, true);
    }();
    return b;
}
}  // namespace detail

// Interior page-aligned subrange [begin, end) strictly inside [p, p + n), suitable for
// PrefetchVirtualMemory. Empty when no complete page is covered; never extends outside the range.
inline PlePageRange ple_prefetch_pages(const uint8_t* p, size_t n, size_t pg) noexcept {
    return ple_interior_pages(p, n, pg);
}

inline PlePrefetchStats ple_prefetch_stats(const detail::PlePrefetchBackend& backend,
                                           const PlePrefetchPass& pass) noexcept {
    PlePrefetchStats out;
    out.calls = pass.calls.load(std::memory_order_relaxed);
    out.failures = pass.failures.load(std::memory_order_relaxed);
    out.last_error = pass.last_error.load(std::memory_order_relaxed);
    out.enabled = backend.kind == detail::PlePrefetchKind::kEnabled;
    return out;
}

inline PlePrefetchStats ple_prefetch_stats(const PlePrefetchPass& pass) noexcept {
    return ple_prefetch_stats(detail::ple_prefetch_backend(), pass);
}

// Submits one PrefetchVirtualMemory hint for the page-aligned interior pages of [p, p + n) using the
// supplied immutable backend. Does not allocate, write, or retain pointers; safe on any thread.
inline void ple_prefetch_apply(const detail::PlePrefetchBackend& backend, const uint8_t* p, size_t n,
                               PlePrefetchPass& pass) noexcept {
    if (!p || n == 0 || backend.kind != detail::PlePrefetchKind::kEnabled || !backend.fn) return;
    const PlePageRange r = ple_prefetch_pages(p, n, ple_os_page_bytes());
    if (r.empty()) return;
    detail::PlePrefetchMemoryRange range{};
    range.VirtualAddress = reinterpret_cast<void*>(r.begin);
    range.NumberOfBytes = static_cast<SIZE_T>(r.bytes());
    pass.calls.fetch_add(1, std::memory_order_relaxed);
    SetLastError(0);
    if (!backend.fn(GetCurrentProcess(), 1, &range, 0)) {
        pass.failures.fetch_add(1, std::memory_order_relaxed);
        pass.last_error.store(static_cast<unsigned long>(GetLastError()), std::memory_order_relaxed);
    }
}

inline void ple_advise_willneed(const uint8_t* p, size_t n, PlePrefetchPass& pass) noexcept {
    ple_prefetch_apply(detail::ple_prefetch_backend(), p, n, pass);
}
#elif defined(__linux__) || defined(__APPLE__)
inline void ple_advise_willneed(const uint8_t* p, size_t n) noexcept {
    if (!p || n == 0) return;
    const size_t pg = ple_os_page_bytes();
    const uintptr_t raw = reinterpret_cast<uintptr_t>(p);
    const uintptr_t a = raw - (raw % pg);
    const uintptr_t b = raw + n;
    if (b > a) (void) madvise(reinterpret_cast<void*>(a), static_cast<size_t>(b - a), MADV_WILLNEED);
}
#else
inline void ple_advise_willneed(const uint8_t* p, size_t n) noexcept {
    (void) p;
    (void) n;
}
#endif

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
