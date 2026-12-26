import unittest

from shared_prefix_throttle_ab import (
    compare_arms,
    is_isolated_url,
    make_filler,
    main,
    parse_log,
    summarize_log,
)

SAMPLE_LOG = """\
strata-poly: shared prefix cache: disk save throttle enabled (min_delta_tokens=8192)
strata-poly: shared prefix cache: queued async disk save (12000 tokens, prefix-aa.bin, 900 MiB, enqueue 120.50 ms)
strata-poly: shared prefix cache: saved 12000 tokens to disk (prefix-aa.bin, 900 MiB in 1100.0 ms, async)
strata-poly: shared prefix cache: throttled disk save (prefix-bb.bin, skipped_by_delta, 14000 tokens, last_saved=12000, delta=2000 < threshold=8192, reason=delta_below_threshold)
strata-poly: shared prefix cache: skipped disk save (prefix-cc.bin): async writer queue full
strata-poly: shared prefix cache: throttled disk save (prefix-dd.bin, skipped_by_delta, 19000 tokens, last_saved=12000, delta=7000 < threshold=8192, reason=delta_below_threshold)
strata serve: prompt 15000 tokens = 12000 reused + 3000 read in 420 ms (7.14 tok/s)
"""


class GuardTest(unittest.TestCase):
    def test_refuses_production_ports_and_remote_hosts(self):
        self.assertFalse(is_isolated_url("http://127.0.0.1:8080")[0])
        self.assertFalse(is_isolated_url("http://127.0.0.1:8081")[0])
        self.assertFalse(is_isolated_url("http://10.0.0.5:18081")[0])
        self.assertFalse(is_isolated_url("http://127.0.0.1")[0])
        ok, why = is_isolated_url("http://127.0.0.1:18081")
        self.assertTrue(ok, why)

    def test_confirm_window_required(self):
        self.assertEqual(main(["--phase", "conversation", "--arm", "baseline",
                               "--base-url", "http://127.0.0.1:18081", "--out", "x"]), 2)
        self.assertEqual(main(["--phase", "restart", "--arm", "baseline",
                               "--base-url", "http://127.0.0.1:8081", "--confirm-window", "--out", "x"]), 2)

    def test_rounds_fixed_range(self):
        self.assertEqual(main(["--phase", "conversation", "--arm", "baseline", "--rounds", "3",
                               "--base-url", "http://127.0.0.1:18081", "--confirm-window",
                               "--log", __file__, "--out", "x"]), 2)


class ParseTest(unittest.TestCase):
    def test_parse_and_summarize_log(self):
        ev = parse_log(SAMPLE_LOG)
        self.assertTrue(ev["throttle_enabled"])
        self.assertEqual(len(ev["queued"]), 1)
        self.assertEqual(ev["queued"][0]["enqueue_ms"], 120.5)
        self.assertEqual(len(ev["saved"]), 1)
        self.assertEqual(ev["saved"][0]["mib"], 900)
        self.assertEqual(len(ev["throttled"]), 2)
        self.assertEqual(ev["throttled"][0]["delta"], 2000)
        self.assertEqual(len(ev["skipped"]), 1)
        self.assertEqual(ev["prompts"][-1]["reused"], 12000)
        self.assertEqual(ev["prompts"][-1]["read"], 3000)
        s = summarize_log(ev)
        self.assertEqual(s["saved_mib"], 900)
        self.assertEqual(s["saved_count"], 1)
        self.assertEqual(s["enqueue_ms_avg"], 120.5)
        self.assertEqual(s["throttled_count"], 2)
        self.assertEqual(s["skipped_count"], 1)
        self.assertEqual(s["throttled_tokens"], 33000)

    def test_compare_reductions(self):
        base = {"log": summarize_log(parse_log(SAMPLE_LOG)),
                "restart": {"prompt_tokens": 15000, "reused": 12000, "read": 3000, "read_ms": 420}}
        thr = {"log": {**summarize_log(parse_log(SAMPLE_LOG)), "saved_mib": 450, "saved_count": 1,
                       "enqueue_ms_avg": 60.0, "throttled_count": 4},
               "restart": {"prompt_tokens": 15000, "reused": 8000, "read": 7000, "read_ms": 900}}
        out = compare_arms(base, thr)
        self.assertEqual(out["saved_mib_reduction_pct"], 50.0)
        self.assertEqual(out["enqueue_ms_reduction_pct"], 50.2)
        self.assertEqual(out["throttle_restart_read_tokens"], 7000)
        self.assertEqual(out["restart_read_token_delta"], 4000)

    def test_filler_deterministic_and_unique(self):
        a = make_filler(6000, 0)
        self.assertEqual(a, make_filler(6000, 0))
        self.assertNotEqual(a, make_filler(6000, 1))
        self.assertGreater(len(a.split()), 4000)


if __name__ == "__main__":
    unittest.main()
