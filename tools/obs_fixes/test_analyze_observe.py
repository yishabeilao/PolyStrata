import unittest

from analyze_observe import simulate_disk_throttle, summarize, percentile


class ThrottleModelTest(unittest.TestCase):
    def test_threshold_skips_small_deltas(self):
        saves = [
            {"tokens": 69299, "mib": 822},
            {"tokens": 73311, "mib": 868},
            {"tokens": 77261, "mib": 913},
            {"tokens": 85212, "mib": 1004},
        ]
        m = simulate_disk_throttle(saves, 8192)
        self.assertEqual(m["kept"], 2)
        self.assertEqual(m["skipped"], 2)
        self.assertEqual(m["kept_mib"], 822 + 1004)
        self.assertEqual(m["max_stale_tokens_during_run"], 7962)
        self.assertEqual(m["stale_tokens_at_end"], 0)

    def test_zero_threshold_never_skips(self):
        saves = [{"tokens": 10, "mib": 1}, {"tokens": 11, "mib": 1}]
        m = simulate_disk_throttle(saves, 0)
        self.assertEqual(m["kept"], 2)
        self.assertEqual(m["skipped"], 0)
        self.assertEqual(m["reduction_pct"], 0.0)

    def test_final_stale_reported_when_last_skipped(self):
        saves = [{"tokens": 1000, "mib": 10}, {"tokens": 5000, "mib": 50}, {"tokens": 5500, "mib": 55}]
        m = simulate_disk_throttle(saves, 2000)
        self.assertEqual(m["kept"], 2)
        self.assertEqual(m["stale_tokens_at_end"], 500)

    def test_rejects_negative(self):
        with self.assertRaises(ValueError):
            simulate_disk_throttle([], -1)


class SummarizeTest(unittest.TestCase):
    def test_empty(self):
        s = summarize([], [], [])
        self.assertEqual(s["prompts"]["count"], 0)
        self.assertEqual(s["attention"]["cut_count"], 0)

    def test_basic_metrics(self):
        events = [
            {"kind": "prefix_saved", "tokens": 100, "mib": 10, "ms": 5},
            {"kind": "prefix_queued_save", "tokens": 100, "mib": 10, "enqueue_ms": 20},
            {"kind": "attn_cut", "tokens": 100, "ms": 30},
            {"kind": "attn_whole", "tokens": 100, "ms": 10},
            {"kind": "engine_prompt", "prompt_tokens": 100, "reused": 80, "read": 20,
             "read_ms": 10, "read_tok_s": 2000, "gen_tokens": 5, "gen_ms": 50,
             "gen_tok_s": 100, "drafts_accepted": 3, "drafts_total": 4},
        ]
        samples = [{"ram_avail_gib": 8.0, "gpu_free_mib": 1000, "gpu_util_pct": 5}]
        s = summarize(events, samples, [])
        self.assertEqual(s["prefix_disk"]["saves"], 1)
        self.assertEqual(s["attention"]["total_cut_whole_ms"], 40.0)
        self.assertEqual(s["prompts"]["draft_acceptance"]["median"], 0.75)
        self.assertEqual(s["prompts"]["reuse_pct"]["median"], 80.0)
        self.assertEqual(s["samples"]["ram_avail_gib"]["min"], 8.0)


class PercentileTest(unittest.TestCase):
    def test_percentile(self):
        self.assertEqual(percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertIsNone(percentile([], 0.5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
