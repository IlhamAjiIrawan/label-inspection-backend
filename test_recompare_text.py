import unittest

from app.compare_text.similarity import compare_slot, recompare_text


class TestRecompareText(unittest.TestCase):
    def test_matches_compare_slot_identically(self):
        ref = "100% COTTON\nMADE IN INDONESIA\nMACHINE WASH WARM"
        corrected = "100% COTTON\nMADE IN INDONESIA\nMACHINE WASH WARM"
        lines = corrected.splitlines()

        expected = compare_slot(ref, corrected, lines, 0.85)
        actual = recompare_text(ref, corrected, lines, 0.85)

        self.assertEqual(actual["verdict"], expected["verdict"])
        self.assertEqual(actual["score"], expected["score"])
        self.assertEqual(actual["verdict"], "PASS")
        self.assertEqual(actual["score"], 1.0)
        self.assertEqual(actual["diff_details"], expected["diff_details"])

    def test_infers_corrected_lines_when_omitted(self):
        ref = "100% COTTON\nMADE IN INDONESIA"
        corrected = "100% COTON\nMADE IN INDONESIA"

        res = recompare_text(ref, corrected, None, 0.85)
        self.assertEqual(res["verdict"], "PASS")
        self.assertGreaterEqual(res["score"], 0.85)
        self.assertEqual(res["slot_lines"], 2)

    def test_detects_drop_below_pass_threshold_for_guard(self):
        res = recompare_text(
            "100% COTTON\nMADE IN INDONESIA",
            "TOTALLY DIFFERENT GARMENT TEXT",
            None,
            0.85,
        )
        self.assertEqual(res["verdict"], "FAIL")
        self.assertLess(res["score"], 0.85)

    def test_preserves_numeric_diff_flag_and_content_gate(self):
        res = recompare_text(
            "100% COTTON\nWASH AT 30C",
            "100% COTTON\nWASH AT 60C",
            None,
            0.85,
        )
        self.assertTrue(res["numeric_diff"])


if __name__ == "__main__":
    unittest.main()
