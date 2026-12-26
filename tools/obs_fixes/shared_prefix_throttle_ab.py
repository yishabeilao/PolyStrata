#!/usr/bin/env python3
"""Window-only A/B driver for --shared-prefix-disk-min-delta-tokens (never touches production 8080/8081).

The script does not start, stop, or configure any service.  The operator starts an isolated clone
(e.g. port 18081) for each arm: baseline (no flag) then throttle (--shared-prefix-disk-min-delta-tokens 8192),
and passes its engine log.  Both arms run the same fixed 9-round growing long conversation.

Phases:
  --phase conversation  run the fixed long conversation, write <prefix>_conversation.json + history.json
  --phase restart       after restarting the SAME isolated arm with the same --shared-prefix-dir, replay the
                        stored history and read the on-disk snapshot reuse (reused/read/prefill) from the log
  --phase compare       read-only: merge <prefix>_baseline.json and <prefix>_throttle.json into a table

Operator recipe (isolated clone, never production ports 8080/8081; start with STRATA_REQUEST_LINES=1 so the
"strata serve: prompt N tokens = R reused + K read" line is logged for restart reuse):
  arm=baseline : <isolated engine argv>  --shared-prefix-mib ... --shared-prefix-dir <dir> 2> base.log
  arm=throttle : <isolated engine argv>  --shared-prefix-mib ... --shared-prefix-dir <dir> \
                 --shared-prefix-disk-min-delta-tokens 8192 2> thr.log
  python shared_prefix_throttle_ab.py --confirm-window --arm baseline --base-url http://127.0.0.1:18081 \
         --log base.log --out out/ab
  (restart baseline isolated engine, then)
  python shared_prefix_throttle_ab.py --confirm-window --arm baseline --phase restart --base-url \
         http://127.0.0.1:18081 --log base.log --out out/ab
  (repeat both phases for --arm throttle --base-url http://127.0.0.1:18082 --log thr.log, then)
  python shared_prefix_throttle_ab.py --arm throttle --phase compare --out out/ab

All request phases require --confirm-window and refuse non-loopback URLs and ports 8080/8081.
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

PROMPT_LINE = re.compile(
    r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([0-9.]+) tok/s\)")
SP_QUEUED = re.compile(
    r"shared prefix cache: queued async disk save \((\d+) tokens, (\S+), (\d+) MiB, enqueue ([0-9.]+) ms\)")
SP_SAVED = re.compile(
    r"shared prefix cache: saved (\d+) tokens to disk \((\S+), (\d+) MiB in ([0-9.]+) ms, async\)")
SP_THROTTLED = re.compile(
    r"shared prefix cache: throttled disk save \((\S+), skipped_by_delta, (\d+) tokens, "
    r"last_saved=(\d+), delta=(\d+) < threshold=(\d+)")
SP_SKIPPED = re.compile(r"shared prefix cache: skipped disk save \((\S+?)(?:, right after a save)?\): (.*)")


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


def make_filler(tokens: int, round_index: int) -> str:
    """Deterministic long user text (~tokens), unique per round so prefixes only extend (never repeat)."""
    words = max(16, int(tokens / 0.75))
    unit = f"window probe round {round_index} alpha beta gamma delta epsilon zeta eta theta"
    return " ".join([unit] * (words // 9 + 1))


def parse_log(text: str) -> dict:
    """Aggregate shared-prefix events and prompt reuses from an engine log slice."""
    out = {
        "queued": [], "saved": [], "throttled": [], "skipped": [], "prompts": [],
        "throttle_enabled": False,
    }
    for line in text.splitlines():
        if "shared prefix cache: disk save throttle enabled" in line:
            out["throttle_enabled"] = True
        m = SP_QUEUED.search(line)
        if m:
            out["queued"].append({"tokens": int(m.group(1)), "file": m.group(2),
                                  "mib": int(m.group(3)), "enqueue_ms": float(m.group(4))})
            continue
        m = SP_SAVED.search(line)
        if m:
            out["saved"].append({"tokens": int(m.group(1)), "file": m.group(2),
                                 "mib": int(m.group(3)), "write_ms": float(m.group(4))})
            continue
        m = SP_THROTTLED.search(line)
        if m:
            out["throttled"].append({"file": m.group(1), "tokens": int(m.group(2)),
                                     "last_saved": int(m.group(3)), "delta": int(m.group(4)),
                                     "threshold": int(m.group(5))})
            continue
        m = SP_SKIPPED.search(line)
        if m:
            out["skipped"].append({"file": m.group(1), "why": m.group(2)})
            continue
        m = PROMPT_LINE.search(line)
        if m:
            out["prompts"].append({"prompt_tokens": int(m.group(1)), "reused": int(m.group(2)),
                                   "read": int(m.group(3)), "read_ms": int(m.group(4)),
                                   "read_tok_s": float(m.group(5))})
    return out


def summarize_log(events: dict) -> dict:
    queued, saved, throttled = events["queued"], events["saved"], events["throttled"]
    enq = [q["enqueue_ms"] for q in queued]
    return {
        "throttle_enabled": events["throttle_enabled"],
        "queued_count": len(queued),
        "enqueue_ms_avg": round(sum(enq) / len(enq), 2) if enq else 0.0,
        "enqueue_ms_max": round(max(enq), 2) if enq else 0.0,
        "saved_count": len(saved),
        "saved_mib": sum(s["mib"] for s in saved),
        "saved_write_ms_total": round(sum(s["write_ms"] for s in saved), 1),
        "throttled_count": len(throttled),
        "throttled_tokens": sum(t["tokens"] for t in throttled),
        "skipped_count": len(events["skipped"]),
    }


def log_slice(log_path: str, start: int) -> str:
    p = Path(log_path)
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8", errors="replace")[start:]


def _post_chat(url: str, model: str, messages: list[dict], max_tokens: int, timeout: float) -> tuple[dict, dict]:
    body = json.dumps({
        "model": model, "messages": messages, "max_tokens": max_tokens, "stream": False,
        "temperature": 0, "top_p": 1,
    }).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        status = r.status
    wall = time.time() - t0
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        parsed = {}
    usage = parsed.get("usage") if isinstance(parsed, dict) else None
    return {"status": status, "wall_s": round(wall, 3), "raw_len": len(raw),
            "prompt_tokens": usage.get("prompt_tokens") if isinstance(usage, dict) else None,
            "completion_tokens": usage.get("completion_tokens") if isinstance(usage, dict) else None}, parsed


def _reply_text(parsed: dict) -> str:
    try:
        content = parsed["choices"][0]["message"]["content"]
        return content if isinstance(content, str) and content.strip() else "OK"
    except Exception:
        return "OK"


def run_conversation(args: argparse.Namespace) -> int:
    out_prefix = Path(args.out)
    log_start = Path(args.log).stat().st_size if args.log and Path(args.log).exists() else 0
    messages = [{"role": "system", "content": "You are a concise assistant. Reply with OK unless asked otherwise."}]
    rounds = []
    for r in range(args.rounds):
        user_text = f"Reply with OK only.\n\n{make_filler(args.filler_tokens, r)}"
        messages.append({"role": "user", "content": user_text})
        res, parsed = _post_chat(args.base_url, args.model, messages, args.max_tokens, args.timeout)
        reply = _reply_text(parsed)
        messages.append({"role": "assistant", "content": reply})
        rounds.append({"round": r + 1, **res, "reply": reply[:80]})
        # Give the async writer a moment to finish so the next round sees the completed baseline.
        time.sleep(args.settle_s)
    events = parse_log(log_slice(args.log, log_start))
    summary = {
        "arm": args.arm,
        "base_url": args.base_url,
        "model": args.model,
        "rounds": args.rounds,
        "filler_tokens": args.filler_tokens,
        "http": rounds,
        "log": summarize_log(events),
        "prompts": events["prompts"],
    }
    out_prefix.with_name(out_prefix.name + "_conversation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    out_prefix.with_name(out_prefix.name + "_history.json").write_text(
        json.dumps({"messages": messages, "rounds": args.rounds}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["log"], ensure_ascii=False, indent=2))
    return 0


def run_restart(args: argparse.Namespace) -> int:
    out_prefix = Path(args.out)
    hist_path = out_prefix.with_name(out_prefix.name + "_history.json")
    messages = json.loads(hist_path.read_text(encoding="utf-8"))["messages"]
    # Replay the exact final history after a restart; the on-disk snapshot should satisfy the prefix.
    messages.append({"role": "user", "content": "Reply with OK only."})
    log_start = Path(args.log).stat().st_size if args.log and Path(args.log).exists() else 0
    res, parsed = _post_chat(args.base_url, args.model, messages, args.max_tokens, args.timeout)
    events = parse_log(log_slice(args.log, log_start))
    prompt = events["prompts"][-1] if events["prompts"] else None
    summary = {
        "arm": args.arm,
        "base_url": args.base_url,
        "model": args.model,
        "http": {**res, "reply": _reply_text(parsed)[:80]},
        "restart": prompt,
        "restart_reuse_ratio": round(prompt["reused"] / prompt["prompt_tokens"], 4)
        if prompt and prompt["prompt_tokens"] else None,
        "log": summarize_log(events),
    }
    out_prefix.with_name(out_prefix.name + "_restart.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def compare_arms(baseline: dict, throttle: dict) -> dict:
    b, t = baseline.get("log", {}), throttle.get("log", {})
    b_saved, t_saved = b.get("saved_mib", 0), t.get("saved_mib", 0)
    b_enq, t_enq = b.get("enqueue_ms_avg", 0.0), t.get("enqueue_ms_avg", 0.0)
    out = {
        "baseline_saved_mib": b_saved, "throttle_saved_mib": t_saved,
        "saved_mib_reduction_pct": round(100.0 * (b_saved - t_saved) / b_saved, 1) if b_saved else 0.0,
        "baseline_saved_count": b.get("saved_count", 0), "throttle_saved_count": t.get("saved_count", 0),
        "baseline_throttled_count": b.get("throttled_count", 0),
        "throttle_throttled_count": t.get("throttled_count", 0),
        "baseline_enqueue_ms_avg": b_enq, "throttle_enqueue_ms_avg": t_enq,
        "enqueue_ms_reduction_pct": round(100.0 * (b_enq - t_enq) / b_enq, 1) if b_enq else 0.0,
    }
    for arm, data in (("baseline", baseline), ("throttle", throttle)):
        r = data.get("restart") or {}
        out[f"{arm}_restart_reuse_tokens"] = r.get("reused")
        out[f"{arm}_restart_read_tokens"] = r.get("read")
        out[f"{arm}_restart_prefill_ms"] = r.get("read_ms")
        out[f"{arm}_restart_prompt_tokens"] = r.get("prompt_tokens")
    out["restart_read_token_delta"] = (
        (out["throttle_restart_read_tokens"] or 0) - (out["baseline_restart_read_tokens"] or 0)
        if out["throttle_restart_read_tokens"] is not None
        and out["baseline_restart_read_tokens"] is not None else None)
    return out


def _load_arm(p: Path, arm: str) -> dict:
    restart = p.with_name(p.name + f"_{arm}_restart.json")
    conversation = p.with_name(p.name + f"_{arm}_conversation.json")
    if restart.exists():
        return json.loads(restart.read_text(encoding="utf-8"))
    if conversation.exists():
        return json.loads(conversation.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"missing {restart.name} and {conversation.name}")


def run_compare(args: argparse.Namespace) -> int:
    p = Path(args.out)
    base = _load_arm(p, "baseline")
    thr = _load_arm(p, "throttle")
    merged = {
        "baseline": {"log": base.get("log"), "restart": base.get("restart")},
        "throttle": {"log": thr.get("log"), "restart": thr.get("restart")},
        **compare_arms(base, thr),
    }
    p.with_name(p.name + "_compare.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(merged, ensure_ascii=False, indent=2))
    return 0


def _check_window(args: argparse.Namespace) -> bool:
    ok, why = is_isolated_url(args.base_url or "")
    if not ok:
        print(f"REFUSED: {why}", file=sys.stderr)
        return False
    if not args.confirm_window:
        print("REFUSED: pass --confirm-window after starting an isolated engine on loopback port != 8080/8081",
              file=sys.stderr)
        return False
    if not args.log or not Path(args.log).exists():
        print("REFUSED: --log <isolated engine log> is required for the request phases", file=sys.stderr)
        return False
    if not 8 <= args.rounds <= 10 and args.phase == "conversation":
        print("REFUSED: --rounds must be 8..10 for the fixed A/B long conversation", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=("conversation", "restart", "compare"), default="conversation")
    ap.add_argument("--arm", choices=("baseline", "throttle"), required=True,
                    help="baseline (no flag) or throttle (engine started with --shared-prefix-disk-min-delta-tokens 8192)")
    ap.add_argument("--base-url", help="isolated engine URL, e.g. http://127.0.0.1:18081")
    ap.add_argument("--log", help="engine log path of that isolated arm")
    ap.add_argument("--out", required=True, help="output prefix, e.g. E:/.../pending/ab/throttle_ab")
    ap.add_argument("--model", default="qwen4-35b-a3b-ud-q3_k_xl")
    ap.add_argument("--rounds", type=int, default=9, help="fixed growing conversation rounds (8..10)")
    ap.add_argument("--filler-tokens", type=int, default=6000, help="approx new user tokens per round")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--settle-s", type=float, default=2.0, help="pause after each round for async writer")
    ap.add_argument("--confirm-window", action="store_true")
    args = ap.parse_args(argv)

    if args.phase == "compare":
        return run_compare(args)
    if not _check_window(args):
        return 2
    if args.phase == "conversation":
        return run_conversation(args)
    return run_restart(args)


if __name__ == "__main__":
    raise SystemExit(main())
