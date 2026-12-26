import unittest

from window_bench import is_isolated_url, parse_prefetch_log


class IsolationTest(unittest.TestCase):
    def test_refuses_production(self):
        self.assertFalse(is_isolated_url("http://127.0.0.1:8080")[0])
        self.assertFalse(is_isolated_url("http://127.0.0.1:8081")[0])

    def test_refuses_remote(self):
        self.assertFalse(is_isolated_url("http://10.0.0.5:18081")[0])

    def test_accepts_isolated(self):
        self.assertTrue(is_isolated_url("http://127.0.0.1:18081")[0])


class PrefetchLogTest(unittest.TestCase):
    def test_detects_missing_prefetch_stats(self):
        log = "\n".join([
            "strata-poly: PLE warm started: 10.7 GiB in 4 MiB chunks (avail 25.8 GiB)",
            "strata-poly: PLE warm completed in 11459 ms",
        ])
        r = parse_prefetch_log(log)
        self.assertEqual(r["ple_warm_completed"], 1)
        self.assertEqual(r["last_done_ms"], 11459)
        self.assertFalse(r["prefetch_stats_present_for_last_load"])

    def test_detects_prefetch_stats(self):
        log = "\n".join([
            "strata-poly: PLE warm started: 10.7 GiB in 4 MiB chunks (avail 25.8 GiB)",
            "strata-poly: PLE warm completed in 10180 ms",
            "strata-poly: PLE warm prefetch: calls=2745 failures=0 last_error=0",
        ])
        r = parse_prefetch_log(log)
        self.assertTrue(r["prefetch_stats_present_for_last_load"])
        self.assertEqual(r["last_prefetch_calls"], 2745)
        self.assertEqual(r["last_prefetch_failures"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
