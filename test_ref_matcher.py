"""
test_ref_matcher.py — Unit test & benchmark untuk app/compare_text/ref_matcher.py.
Jalankan: python test_ref_matcher.py
"""

import time
import unittest

from app.compare_text.ref_matcher import match_reference_candidates


class TestRefMatcher(unittest.TestCase):
    def test_distinct_styles_confident_with_minor_ocr_typo(self):
        candidates = [
            {
                "set_key": "TSET-POLO",
                "name": "Polo Classic",
                "slots": {
                    "front1": "STYLE POLO-2026\n100% COTTON\nMADE IN INDONESIA",
                    "front2": "none",
                    "back1": "MACHINE WASH COLD\nDO NOT BLEACH\nRN 54321",
                    "back2": "none",
                },
            },
            {
                "set_key": "TSET-JACKET",
                "name": "Winter Jacket",
                "slots": {
                    "front1": "STYLE JKT-990\nSHELL 100% NYLON\nLINING 100% POLYESTER",
                    "front2": "none",
                    "back1": "DRY CLEAN ONLY\nDO NOT TUMBLE DRY\nCA 99887",
                    "back2": "none",
                },
            },
        ]

        # Minor OCR typo: INDONES1A, WASH -> WASK
        scan = {
            "front1": "STYLE POLO-2026\n100% COTTON\nMADE IN INDONES1A",
            "front2": "none",
            "back1": "MACHINE WASK COLD\nDO NOT BLEACH\nRN 54321",
            "back2": "none",
        }

        res = match_reference_candidates(scan, candidates)
        self.assertEqual(res["status"], "confident")
        self.assertEqual(res["matched_set_key"], "TSET-POLO")
        self.assertGreaterEqual(res["confidence"], 0.85)
        self.assertGreaterEqual(res["margin"], 0.20)

    def test_nearly_identical_size_labels_separated_by_discriminating_tokens(self):
        base_back = "EN: MACHINE WASH COLD\nDO NOT BLEACH\nTUMBLE DRY LOW\nCOOL IRON\nDO NOT DRY CLEAN\nRN 11223 CA 44556"
        candidates = [
            {
                "set_key": "TSET-S",
                "name": "Polo Size S",
                "match_keywords": "SIZE S",
                "slots": {
                    "front1": "100% COTTON\nMADE IN INDONESIA\nSIZE: S / SMALL",
                    "front2": "none",
                    "back1": base_back,
                    "back2": "none",
                },
            },
            {
                "set_key": "TSET-M",
                "name": "Polo Size M",
                "match_keywords": "SIZE M",
                "slots": {
                    "front1": "100% COTTON\nMADE IN INDONESIA\nSIZE: M / MEDIUM",
                    "front2": "none",
                    "back1": base_back,
                    "back2": "none",
                },
            },
            {
                "set_key": "TSET-L",
                "name": "Polo Size L",
                "match_keywords": "SIZE L",
                "slots": {
                    "front1": "100% COTTON\nMADE IN INDONESIA\nSIZE: L / LARGE",
                    "front2": "none",
                    "back1": base_back,
                    "back2": "none",
                },
            },
        ]

        scan_m = {
            "front1": "100% COTTON\nMADE IN INDONESIA\nSIZE: M / MEDIUM",
            "front2": "none",
            "back1": base_back,
            "back2": "none",
        }

        res = match_reference_candidates(scan_m, candidates)
        self.assertEqual(res["status"], "confident")
        self.assertEqual(res["matched_set_key"], "TSET-M")
        self.assertGreaterEqual(res["margin"], 0.15)
        self.assertEqual(res["candidates"][0]["set_key"], "TSET-M")
        self.assertIn("M", res["candidates"][0]["matched_anchors"])

    def test_blurred_missing_size_triggers_ambiguous_guard(self):
        base_back = "EN: MACHINE WASH COLD\nDO NOT BLEACH\nTUMBLE DRY LOW\nCOOL IRON\nDO NOT DRY CLEAN\nRN 11223 CA 44556"
        candidates = [
            {
                "set_key": "TSET-M",
                "name": "Polo Size M",
                "slots": {
                    "front1": "100% COTTON\nMADE IN INDONESIA\nSIZE: M",
                    "front2": "none",
                    "back1": base_back,
                    "back2": "none",
                },
            },
            {
                "set_key": "TSET-L",
                "name": "Polo Size L",
                "slots": {
                    "front1": "100% COTTON\nMADE IN INDONESIA\nSIZE: L",
                    "front2": "none",
                    "back1": base_back,
                    "back2": "none",
                },
            },
        ]

        # OCR gagal membaca huruf M/L di bagian size
        scan_blurred = {
            "front1": "100% COTTON\nMADE IN INDONESIA\nSIZE:",
            "front2": "none",
            "back1": base_back,
            "back2": "none",
        }

        res = match_reference_candidates(scan_blurred, candidates)
        self.assertEqual(res["status"], "ambiguous")
        self.assertIsNone(res["matched_set_key"])
        self.assertLess(res["margin"], 0.05)

    def test_unrelated_label_returns_unknown(self):
        candidates = [
            {
                "set_key": "TSET-A",
                "name": "Style A",
                "slots": {
                    "front1": "100% COTTON\nMADE IN INDONESIA",
                    "front2": "none",
                    "back1": "RN 12345",
                    "back2": "none",
                },
            },
            {
                "set_key": "TSET-B",
                "name": "Style B",
                "slots": {
                    "front1": "80% WOOL 20% NYLON\nMADE IN VIETNAM",
                    "front2": "none",
                    "back1": "CA 98765",
                    "back2": "none",
                },
            },
        ]

        scan_foreign = {
            "front1": "IMPORTADO POR TEXTIL MEXICO SA DE CV\nRFC TME900101ABC",
            "front2": "none",
            "back1": "LAVAR A MANO CON AGUA FRIA NO USAR BLANQUEADOR",
            "back2": "none",
        }

        res = match_reference_candidates(scan_foreign, candidates)
        self.assertEqual(res["status"], "unknown")
        self.assertIsNone(res["matched_set_key"])
        self.assertLess(res["confidence"], 0.70)

    def test_icon_tie_breaker_and_multiscript_support(self):
        candidates = [
            {
                "set_key": "TSET-AR-1",
                "name": "Export Arab Bleaching Allowed",
                "slots": {
                    "front1": "100% COTTON\nAR: ١٠٠٪ قطن",
                    "front2": "none",
                    "back1": "BG: 100% ПАМУК",
                    "back2": "none",
                },
                "icons": {"front1": "[Machine Wash Cold, Any Bleach, Tumble Dry Low]"},
            },
            {
                "set_key": "TSET-AR-2",
                "name": "Export Arab No Bleach",
                "slots": {
                    "front1": "100% COTTON\nAR: ١٠٠٪ قطن",
                    "front2": "none",
                    "back1": "BG: 100% ПАМУК",
                    "back2": "none",
                },
                "icons": {"front1": "[Machine Wash Cold, Do Not Bleach, Tumble Dry Low]"},
            },
        ]

        scan = {
            "front1": "100% COTTON\nAR: ١٠٠٪ قطن",
            "front2": "none",
            "back1": "BG: 100% ПАМУК",
            "back2": "none",
        }
        scan_icons = {
            "front1": {"icon_count": 3, "formatted_text": "[Machine Wash Cold, Do Not Bleach, Tumble Dry Low]"},
        }

        res = match_reference_candidates(scan, candidates, slot_icons=scan_icons, min_margin=0.01)
        self.assertEqual(res["status"], "confident")
        self.assertEqual(res["matched_set_key"], "TSET-AR-2")

    def test_performance_10_candidates_under_50ms(self):
        candidates = []
        for i in range(10):
            candidates.append({
                "set_key": f"TSET-PERF-{i}",
                "name": f"Perf Style {i}",
                "slots": {
                    "front1": f"STYLE CODE PRF-{i:03d}\n100% COTTON\nMADE IN INDONESIA\nLOT {1000 + i}",
                    "front2": "EN: BODY 100% COTTON\nES: CUERPO 100% ALGODON",
                    "back1": "MACHINE WASH COLD\nDO NOT BLEACH\nTUMBLE DRY LOW\nCOOL IRON",
                    "back2": f"RN 5550{i} CA 8880{i}",
                },
            })

        scan = {
            "front1": "STYLE CODE PRF-007\n100% COTTON\nMADE IN INDONESIA\nLOT 1007",
            "front2": "EN: BODY 100% COTTON\nES: CUERPO 100% ALGODON",
            "back1": "MACHINE WASH COLD\nDO NOT BLEACH\nTUMBLE DRY LOW\nCOOL IRON",
            "back2": "RN 55507 CA 88807",
        }

        t0 = time.perf_counter()
        res = match_reference_candidates(scan, candidates)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(res["status"], "confident")
        self.assertEqual(res["matched_set_key"], "TSET-PERF-7")
        self.assertLess(elapsed_ms, 50.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
