#!/usr/bin/env python3
"""Offline analyzer for AtomCode observation data (no GPU, no service calls).

Reads observer samples/events JSONL plus optional gateway ledger and summarizes the
engine-side issues from the 2026-12-26 observation window. Also models a proposed
shared-prefix disk save throttle using observed token lengths.

Usage: analyze_observe.py --observe-dir <dir> [--ledger <jsonl>] [--json]
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Iterable


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def simulate_disk_throttle(saves: list[dict[str, Any]], min_delta_tokens: int) -> dict[str, Any]:
    """Model skipping a shared-prefix disk save when the prefix grew < min_delta_tokens.

    RAM auto-prefix capture is unaffected; only disk persistence (and its synchronous
    snapshot copy / enqueue) is skipped. Stale tokens = how far the latest on-disk prefix
    lags behind the latest captured prefix (worst-case extra prefill after a restart).
    """
    if min_delta_tokens < 0:
        raise ValueError("min_delta_tokens must be >= 0")
    ordered = sorted(saves, key=lambda e: (e.get("tokens", 0), e.get("ts", "")))
    total_mib = sum(float(e.get("mib", 0) or 0) for e in ordered)
    kept: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    last_saved_tokens: int | None = None
    max_stale = 0
    for e in ordered:
        tok = int(e.get("tokens", 0) or 0)
        if last_saved_tokens is not None and tok - last_saved_tokens < min_delta_tokens:
            skipped.append(e)
            if tok > last_saved_tokens:
                max_stale = max(max_stale, tok - last_saved_tokens)
            continue
        kept.append(e)
        last_saved_tokens = tok
    kept_mib = sum(float(e.get("mib", 0) or 0) for e in kept)
    final_stale = (int(ordered[-1].get("tokens", 0) or 0) - last_saved_tokens) if ordered and last_saved_tokens is not None else 0
    return {
        "min_delta_tokens": min_delta_tokens,
        "total_saves": len(ordered),
        "kept": len(kept),
        "skipped": len(skipped),
        "total_mib": round(total_mib, 1),
        "kept_mib": round(kept_mib, 1),
        "reduction_pct": round(100.0 * (1.0 - kept_mib / total_mib), 1) if total_mib else 0.0,
        "max_stale_tokens_during_run": max_stale,
        "stale_tokens_at_end": final_stale,
    }


def _stats(xs: Iterable[float]) -> dict[str, Any]:
    vals = [float(x) for x in xs if x is not None]
    if not vals:
        return {"count": 0}
    return {
        "count": len(vals),
        "min": round(min(vals), 2),
        "median": round(statistics.median(vals), 2),
        "mean": round(statistics.mean(vals), 2),
        "max": round(max(vals), 2),
        "p95": round(percentile(vals, 0.95) or 0.0, 2),
    }


def summarize(events: list[dict[str, Any]], samples: list[dict[str, Any]], ledger: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for e in events:
        by_kind.setdefault(e.get("kind", ""), []).append(e)

    saves = by_kind.get("prefix_saved", [])
    queued = by_kind.get("prefix_queued_save", [])
    cuts = by_kind.get("attn_cut", [])
    wholes = by_kind.get("attn_whole", [])
    prompts = by_kind.get("engine_prompt", [])
    parked = by_kind.get("cache_parked", [])
    restores = by_kind.get("cache_restore", [])

    throttle = [simulate_disk_throttle(saves, t) for t in (0, 4096, 8192, 16384)]

    sample_summary: dict[str, Any] = {"count": len(samples)}
    if samples:
        for key in ("ram_avail_gib", "ram_used_pct", "gpu_free_mb", "gpu_used_mb",
                    "gpu_util_pct", "gpu_mem_util_pct", "cpu_pct"):
            vals = [s.get(key) for s in samples if isinstance(s.get(key), (int, float))]
            if vals:
                sample_summary[key] = _stats(vals)
        rss = []
        for s in samples:
            for e in s.get("engine") or []:
                if isinstance(e.get("rss_mb"), (int, float)):
                    rss.append(e["rss_mb"])
        if rss:
            sample_summary["engine_rss_mb"] = _stats(rss)
        utils = [s.get("gpu_util_pct") for s in samples if isinstance(s.get("gpu_util_pct"), (int, float))]
        if utils:
            sample_summary["gpu_util_le5_pct"] = round(100.0 * sum(1 for u in utils if u <= 5) / len(utils), 1)
        first, last = samples[0], samples[-1]
        sample_summary["time"] = f"{first.get('t')} -> {last.get('t')}"

    led = ledger if ledger is not None else []
    adopt = [x for x in led if x.get("event") == "admit"]
    fwd = [x for x in led if x.get("event") == "forward"]
    refuse = [x for x in led if x.get("event") == "refuse"]

    return {
        "event_counts": {k: len(v) for k, v in sorted(by_kind.items())},
        "prefix_disk": {
            "saves": len(saves),
            "saved_mib": round(sum(float(e.get("mib", 0) or 0) for e in saves), 1),
            "saved_ms": _stats(e.get("ms") for e in saves),
            "queued": len(queued),
            "enqueue_ms": _stats(e.get("enqueue_ms") for e in queued),
            "throttle_models": throttle,
        },
        "attention": {
            "cut_count": len(cuts),
            "cut_ms": _stats(e.get("ms") for e in cuts),
            "whole_count": len(wholes),
            "whole_ms": _stats(e.get("ms") for e in wholes),
            "total_cut_whole_ms": round(sum(float(e.get("ms", 0) or 0) for e in cuts + wholes), 1),
        },
        "cache_parked": {
            "count": len(parked),
            "ms": _stats(e.get("ms") for e in parked),
            "slow_gt_100ms": [
                {"ts": e.get("ts"), "tokens": e.get("tokens"), "ms": e.get("ms")}
                for e in parked if float(e.get("ms", 0) or 0) > 100
            ],
        },
        "cache_restore": {"count": len(restores), "ms": _stats(e.get("ms") for e in restores)},
        "prompts": {
            "count": len(prompts),
            "read_tok_s": _stats(e.get("read_tok_s") for e in prompts),
            "read_ms": _stats(e.get("read_ms") for e in prompts),
            "read_tokens": _stats(e.get("read") for e in prompts),
            "gen_tok_s": _stats(e.get("gen_tok_s") for e in prompts),
            "draft_acceptance": _stats(
                (e.get("drafts_accepted", 0) / e.get("drafts_total", 1))
                for e in prompts if e.get("drafts_total")
            ),
            "reuse_pct": _stats(
                100.0 * e.get("reused", 0) / e.get("prompt_tokens", 1)
                for e in prompts if e.get("prompt_tokens")
            ),
        },
        "samples": sample_summary,
        "gateway": {
            "admit": len(adopt),
            "forward": len(fwd),
            "refuse": len(refuse),
            "forward_wall_s": _stats(x.get("wall_s") for x in fwd),
            "refuse_reasons": sorted({str((x.get("reason") or x.get("info") or "")) for x in refuse}),
        },
    }


def render_text(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    p = summary["prefix_disk"]
    lines.append(f"events: {summary['event_counts']}")
    lines.append(
        f"prefix disk: saves={p['saves']} total={p['saved_mib']} MiB save_ms={p['saved_ms']} "
        f"queued={p['queued']} enqueue_ms={p['enqueue_ms']}")
    for m in p["throttle_models"]:
        lines.append(
            f"  throttle min_delta={m['min_delta_tokens']}: kept {m['kept']}/{m['total_saves']} "
            f"saves, {m['kept_mib']}/{m['total_mib']} MiB (-{m['reduction_pct']}%), "
            f"max_stale={m['max_stale_tokens_during_run']} tok, end_stale={m['stale_tokens_at_end']}")
    a = summary["attention"]
    lines.append(
        f"attention: cuts={a['cut_count']} {a['cut_ms']} whole={a['whole_count']} {a['whole_ms']} "
        f"total={a['total_cut_whole_ms']} ms")
    cp = summary["cache_parked"]
    lines.append(f"cache parked: count={cp['count']} ms={cp['ms']} slow={cp['slow_gt_100ms']}")
    pr = summary["prompts"]
    lines.append(
        f"prompts: n={pr['count']} prefill={pr['read_tok_s']} decode={pr['gen_tok_s']} "
        f"acceptance={pr['draft_acceptance']} reuse%={pr['reuse_pct']}")
    lines.append(f"samples: {summary['samples']}")
    lines.append(f"gateway: {summary['gateway']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--observe-dir", required=True, help="directory holding events.jsonl/samples.jsonl")
    ap.add_argument("--ledger", default=None, help="optional gateway unified-ledger.jsonl")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    d = Path(args.observe_dir)
    events = load_jsonl(d / "events.jsonl")
    samples = load_jsonl(d / "samples.jsonl")
    ledger = load_jsonl(Path(args.ledger)) if args.ledger else []
    summary = summarize(events, samples, ledger)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(render_text(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
