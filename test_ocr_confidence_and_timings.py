"""
test_ocr_confidence_and_timings.py — Unit test untuk avg_confidence di parser,
dispatch, serta callback payload.
Jalankan: python test_ocr_confidence_and_timings.py
"""

import unittest

from app.callback.payload import build_callback_payload
from app.ocr.dispatch import _blank_ocr_result, _round_conf
from app.ocr.parser import build_paddle_result


class TestOcrConfidenceAndTimings(unittest.TestCase):
    def test_build_paddle_result_computes_avg_confidence(self):
        lines_raw = [
            {"text": "100% COTTON", "det_score": 0.99, "rec_score": 0.95},
            {"text": "MADE IN INDONESIA", "det_score": 0.98, "rec_score": 0.85},
            {"text": "LOW CONF NOISE", "det_score": 0.95, "rec_score": 0.20},  # < 0.50 filtered
            {"text": "   ", "det_score": 0.90, "rec_score": 0.99},             # blank filtered
        ]
        res = build_paddle_result(lines_raw, det_thr=0.5, rec_thr=0.5)
        self.assertTrue(res["text_present"])
        self.assertEqual(res["lines"], ["100% COTTON", "MADE IN INDONESIA"])
        self.assertEqual(res["avg_confidence"], 0.9)

    def test_build_paddle_result_none_text_has_null_confidence(self):
        res = build_paddle_result([], det_thr=0.5, rec_thr=0.5)
        self.assertFalse(res["text_present"])
        self.assertEqual(res["cleaned_text"], "none")
        self.assertIsNone(res["avg_confidence"])

    def test_dispatch_confidence_helpers(self):
        self.assertEqual(_round_conf(1.25), 1.0)
        self.assertEqual(_round_conf(-0.1), 0.0)
        self.assertEqual(_round_conf(0.91234), 0.9123)
        self.assertIsNone(_round_conf(None))

        blank = _blank_ocr_result("rapidocr", "rapidocr_multiscript", {"bg_luma": 200.0})
        self.assertIsNone(blank["confidence"])
        self.assertEqual(blank["timings"], {"blank_skip": True})

    def test_callback_payload_preserves_ocr_confidence_and_timings(self):
        ocr_res = {
            "filename": "slot1_test.png",
            "original_filename": "front1.png",
            "cleaned_text": "100% COTTON",
            "lines": ["100% COTTON"],
            "status": "success",
            "engine": "rapidocr",
            "processing_time_seconds": 1.425,
            "ocr_confidence": 0.9412,
            "timings": {"decode_s": 0.02, "det_s": 0.35, "rec_s": 0.95},
        }
        payload = build_callback_payload(ocr_res)
        self.assertEqual(payload["processing_time_seconds"], 1.425)
        self.assertEqual(payload["ocr_confidence"], 0.9412)
        self.assertEqual(payload["timings"], {"decode_s": 0.02, "det_s": 0.35, "rec_s": 0.95})


if __name__ == "__main__":
    unittest.main(verbosity=2)
