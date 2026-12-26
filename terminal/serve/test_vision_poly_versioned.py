"""serve/test_vision_poly_versioned.py - versioned strata-poly builds keep the poly CLI shape.

engine-poly/ holds both `strata-poly.exe` and versioned copies `strata-poly_<rev>.exe`.
strata-poly has neither `--vision` nor `--vram-elastic` (docs/RUN_CONFIG_KEYS.md); the
vision section and vram_elastic live in the run config.  A versioned copy must not get
those two flags appended, while non-poly engines (strata.exe) still do.
"""
import unittest


class VersionedPolyVisionArgsTests(unittest.TestCase):
    def _cfg(self, exe):
        return {
            "exe": exe,
            "args": ["--model", "m.gguf"],
            "vision": {"exe": r"C:\x\strata-vision.exe", "mmproj": r"C:\x\mmproj.gguf",
                       "model": r"C:\x\m.gguf", "gpu": False, "elastic": True},
            "vram_elastic": True,
        }

    def test_poly_binary_name(self):
        from serve.server import poly_binary_name
        for name in ("strata-poly.exe", "strata-poly_b2738bc18.exe", "strata-poly_44c99f28a.exe",
                     r"D:\engines\engine-poly\strata-poly_b2738bc18.exe",
                     "strata-glm.exe"):
            self.assertTrue(poly_binary_name(name), name)
        for name in ("strata.exe", "strata-vision.exe", "strata-vision-hip.exe", ""):
            self.assertFalse(poly_binary_name(name), name)

    def test_versioned_poly_gets_no_vision_or_vram_elastic_flag(self):
        from serve.server import engine_args
        for exe in ("strata-poly.exe", r"D:\engines\strata-poly_b2738bc18.exe"):
            out = engine_args(self._cfg(exe))
            self.assertNotIn("--vision", out, exe)
            self.assertNotIn("--vram-elastic", out, exe)

    def test_non_poly_still_gets_vision_flag(self):
        from serve.server import engine_args
        out = engine_args(self._cfg("strata.exe"))
        self.assertIn("--vision", out)

    def test_production_style_versioned_config_unchanged_for_text(self):
        from serve.server import engine_args
        base = {"args": ["--model", "m.gguf", "--vram-reserve-mib", "1500"]}
        stable = engine_args({**base, "exe": "strata-poly.exe"})
        versioned = engine_args({**base, "exe": r"D:\engines\strata-poly_b2738bc18.exe"})
        self.assertEqual(stable, versioned)


if __name__ == "__main__":
    unittest.main()
