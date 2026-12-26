#!/usr/bin/env python3
"""Window-only checks/benchmarks for observed fixes (never run against 8080/8081 production).

Modes:
  --check-log LOG       read-only: extract latest PLE warm timings and look for prefetch stats.
  --bench-url URL ...   sends fixed-size requests to an ISOLATED engine endpoint; requires
                        --confirm-window and refuses ports 8080/8081 or non-loopback hosts.

This script never starts/stops services and never edits configs. For A/B runs, the operator
starts an isolated clone (e.g. port 18081) with the candidate flag and passes its --log.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

PLE_START = re.compile(r"PLE warm started: .*avail ([0-9.]+) GiB")
PLE_DONE = re.compile(r"PLE warm completed in (\d+) ms")
PLE_PREFETCH = re.compile(r"PLE warm prefetch: calls=(\d+) failures=(\d+)")
PROMPT_LINE = re.compile(
    r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([0-9.]+) tok/s\)")


def parse_prefetch_log(text: str) -> dict:
    """Return the latest PLE warm block's timings and whether prefetch stats were logged."""
    lines = text.splitlines()
    starts = [(i, m) for i, l in enumerate(lines) if (m := PLE_START.search(l))]
    dones = [(i, m) for i, l in enumerate(lines) if (m := PLE_DONE.search(l))]
    pref = [(i, m) for i, l in enumerate(lines) if (m := PLE_PREFETCH.search(l))]
    out = {
        "ple_warm_started": len(starts),
        "ple_warm_completed": len(dones),
        "prefetch_stats_lines": len(pref),
        "last_done_ms": int(dones[-1][1].group(1)) if dones else None,
        "last_prefetch_calls": int(pref[-1][1].group(1)) if pref else None,
        "last_prefetch_failures": int(pref[-1][1].group(2)) if pref else None,
    }
    out["prefetch_stats_present_for_last_load"] = bool(
        dones and pref and pref[-1][0] > dones[-1][0] - 5)
    return out


def is_isolated_url(url: str) -> tuple[bool, str]:
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        return False, "scheme must be http/https"
    if p.hostname not in ("127.0.0.1", "localhost", "::1"):
        return False, "host must be loopback"
    if p.port in (8080, 8081):
        return False, "port 8080/8081 is production and refused"
    if p.port is None:
        return False, "explicit isolated port required"
    return True, "ok"


def _chat(url: str, model: str, text: str, max_tokens: int, timeout: float) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        status = r.status
    return {"status": status, "wall_s": round(time.time() - t0, 3), "raw_len": len(raw)}


def run_bench(args: argparse.Namespace) -> int:
    ok, why = is_isolated_url(args.bench_url)
    if not ok:
        print(f"REFUSED: {why}", file=sys.stderr)
        return 2
    if not args.confirm_window:
        print("REFUSED: pass --confirm-window after starting an isolated engine (port != 8080/8081)", file=sys.stderr)
        return 2
    log_before = Path(args.log).read_text(encoding="utf-8", errors="replace") if args.log and Path(args.log).exists() else ""
    rows = []
    for n in args.tokens:
        # Roughly 0.75 tokens per whitespace token for Qwen; actual count is read from log.
        words = max(16, int(n / 0.75))
        filler = " ".join(["observation probe alpha beta gamma delta"] * (words // 6 + 1))
        res = _chat(args.bench_url, args.model, f"Reply with OK only.\n\n{filler}", args.max_tokens, args.timeout)
        log_after = Path(args.log).read_text(encoding="utf-8", errors="replace") if args.log and Path(args.log).exists() else ""
        new_lines = log_after[len(log_before):] if log_after.startswith(log_before) else log_after
        log_before = log_after
        matches = [PROMPT_LINE.search(l) for l in new_lines.splitlines()]
        matches = [m for m in matches if m]
        prompt = None
        if matches:
            m = matches[-1]
            prompt = {
                "prompt_tokens": int(m.group(1)), "reused": int(m.group(2)),
                "read": int(m.group(3)), "read_ms": int(m.group(4)), "read_tok_s": float(m.group(5)),
            }
        rows.append({"target_tokens": n, **res, "engine_prompt": prompt})
    print(json.dumps({"url": args.bench_url, "model": args.model, "rows": rows}, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-log", help="read-only: analyze PLE warm/prefetch lines in a log")
    ap.add_argument("--bench-url", help="isolated engine base URL, e.g. http://127.0.0.1:18081")
    ap.add_argument("--log", help="engine log path for the isolated endpoint (used for prompt timings)")
    ap.add_argument("--model", default="qwen4-35b-a3b-ud-q3_k_xl")
    ap.add_argument("--tokens", type=int, nargs="*", default=[6000, 15000, 50000])
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--confirm-window", action="store_true")
    args = ap.parse_args(argv)
    if args.check_log:
        print(json.dumps(parse_prefetch_log(Path(args.check_log).read_text(encoding="utf-8", errors="replace")),
                         ensure_ascii=False, indent=2))
        return 0
    if args.bench_url:
        return run_bench(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
