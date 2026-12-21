"""
test_typo_suggest.py — Unit test & benchmark untuk app/compare_text/typo_suggest.py.
Jalankan: python test_typo_suggest.py
"""

import time
import unittest

from app.compare_text.typo_suggest import suggest_corrections


class TestTypoSuggest(unittest.TestCase):
    def test_suggests_care_label_typos_and_confusables(self):
        text = "100% COTON\nMADE IN INDONES1A"
        res = suggest_corrections(text, mode="reference", line_scores=[0.95, 0.72])
        self.assertTrue(res["enabled"])

        by_orig = {s["original"]: s for s in res["suggestions"]}
        self.assertIn("COTON", by_orig)
        self.assertEqual(by_orig["COTON"]["candidates"][0]["text"], "COTTON")
        self.assertIn("INDONES1A", by_orig)
        self.assertEqual(by_orig["INDONES1A"]["candidates"][0]["text"], "INDONESIA")
        self.assertTrue(by_orig["INDONES1A"]["candidates"][0]["reason"].startswith("confusable:"))

        # Baris 2 punya score 0.72 < 0.88 -> low_confidence flag; 100% -> numeric_protected
        reasons = {f["reason"] for f in res["flags"]}
        self.assertIn("numeric_protected", reasons)
        self.assertIn("low_confidence", reasons)

    def test_numeric_and_codes_are_never_suggested(self):
        text = "100% COTTON RN54321 1.5 KG SIZE-10"
        res = suggest_corrections(text, mode="check")
        suggested_originals = {s["original"] for s in res["suggestions"]}
        self.assertNotIn("100%", suggested_originals)
        self.assertNotIn("RN54321", suggested_originals)
        self.assertNotIn("1.5", suggested_originals)
        self.assertNotIn("SIZE-10", suggested_originals)

        flag_tokens = {f["original"] for f in res["flags"] if f["reason"] == "numeric_protected"}
        self.assertIn("100%", flag_tokens)
        self.assertIn("RN54321", flag_tokens)

    def test_never_crosses_scripts_and_fixes_homoglyph_only_within_mixed_latin(self):
        # Kata Sirilik murni tidak disarankan ke Latin
        res_cyr = suggest_corrections("ХЛОПОК СОТТОН", mode="reference")
        self.assertEqual(res_cyr["suggestions"], [])

        # Homoglyph campuran Latin+Sirilik (С=Cyrillic U+0421) disarankan ke Latin "COTTON"
        res_mix = suggest_corrections("100% \u0421OTTON", mode="reference")
        by_orig = {s["original"]: s for s in res_mix["suggestions"]}
        self.assertIn("\u0421OTTON", by_orig)
        self.assertEqual(by_orig["\u0421OTTON"]["candidates"][0]["text"], "COTTON")

    def test_check_mode_ignores_reference_extra_vocab(self):
        # "ZAPATILLAX" hanya ada di extra_vocab Reference; saat mode="check" tidak boleh disarankan
        extra = ["ZAPATILLAX"]
        res_ref = suggest_corrections("ZAPATILLAY", mode="reference", extra_vocab=extra)
        self.assertEqual(res_ref["suggestions"][0]["candidates"][0]["text"], "ZAPATILLAX")

        res_chk = suggest_corrections("ZAPATILLAY", mode="check", extra_vocab=extra)
        self.assertEqual(res_chk["suggestions"], [])

    def test_suggests_multiscript_cyrillic_greek_arabic_within_own_script(self):
        # 1. Cyrillic typo & homoglyph (Latin X/0 terselip di kata Rusia)
        res_ru = suggest_corrections("100% ХЛАПОК XЛОПОК ХЛ0ПОК ПОЛИЭСТР", mode="reference")
        by_ru = {s["original"]: s for s in res_ru["suggestions"]}
        self.assertIn("ХЛАПОК", by_ru)
        self.assertEqual(by_ru["ХЛАПОК"]["script"], "cyrillic")
        self.assertEqual(by_ru["ХЛАПОК"]["candidates"][0]["text"], "ХЛОПОК")
        self.assertIn("XЛОПОК", by_ru)
        self.assertEqual(by_ru["XЛОПОК"]["candidates"][0]["text"], "ХЛОПОК")
        self.assertIn("ХЛ0ПОК", by_ru)
        self.assertEqual(by_ru["ХЛ0ПОК"]["candidates"][0]["text"], "ХЛОПОК")
        self.assertIn("ПОЛИЭСТР", by_ru)
        self.assertEqual(by_ru["ПОЛИЭСТР"]["candidates"][0]["text"], "ПОЛИЭСТЕР")

        # 2. Greek typo
        res_el = suggest_corrections("100% ΒΑΜΒΑΚΥ ΠΟΛΥΕΣΤΡΑΣ", mode="reference")
        by_el = {s["original"]: s for s in res_el["suggestions"]}
        self.assertIn("ΒΑΜΒΑΚΥ", by_el)
        self.assertEqual(by_el["ΒΑΜΒΑΚΥ"]["script"], "el")
        self.assertEqual(by_el["ΒΑΜΒΑΚΥ"]["candidates"][0]["text"], "ΒΑΜΒΑΚΙ")
        self.assertIn("ΠΟΛΥΕΣΤΡΑΣ", by_el)
        self.assertEqual(by_el["ΠΟΛΥΕΣΤΡΑΣ"]["candidates"][0]["text"], "ΠΟΛΥΕΣΤΕΡΑΣ")

        # 3. Arabic typo (termasuk kata 3 huruf & kata lebih panjang)
        res_ar = suggest_corrections("100% قطت بولستر", mode="reference")
        by_ar = {s["original"]: s for s in res_ar["suggestions"]}
        self.assertIn("قطت", by_ar)
        self.assertEqual(by_ar["قطت"]["script"], "arabic")
        self.assertEqual(by_ar["قطت"]["candidates"][0]["text"], "قطن")
        self.assertIn("بولستر", by_ar)
        self.assertEqual(by_ar["بولستر"]["candidates"][0]["text"], "بوليستر")

        # 4. extra_vocab multi-aksara hanya aktif di mode=reference, bukan mode=check
        extra_ru = ["КАШЕМИРОВАЯ"]
        self.assertEqual(
            suggest_corrections("КАШЕМИРОВАА", mode="reference", extra_vocab=extra_ru)["suggestions"][0]["candidates"][0]["text"],
            "КАШЕМИРОВАЯ",
        )
        self.assertEqual(
            suggest_corrections("КАШЕМИРОВАА", mode="check", extra_vocab=extra_ru)["suggestions"],
            [],
        )

    def test_slash_compounds_diacritics_and_mixed_digit_confusables(self):
        # 1. CHICAVEXP/EXTRA -> CHICA/EXP/EXTRA (both check mode & reference mode)
        res_check = suggest_corrections(
            "CHICAVEXP/EXTRA\nALVARO\nP0LYESTER 35%P0LYESTER COTTON/P0LYESTER P0LYESTER/",
            mode="check",
        )
        origs_check = {s["original"]: [c["text"] for c in s["candidates"]] for s in res_check["suggestions"]}
        self.assertIn("CHICAVEXP/EXTRA", origs_check)
        self.assertEqual(origs_check["CHICAVEXP/EXTRA"][0], "CHICA/EXP/EXTRA")
        self.assertIn("ALVARO", origs_check)
        self.assertEqual(origs_check["ALVARO"][0], "ÁLVARO")
        self.assertIn("P0LYESTER", origs_check)
        self.assertEqual(origs_check["P0LYESTER"][0], "POLYESTER")

        # 2. Mixed Cyrillic 'Р' + digit '0' -> 'POLYESTER' (\u04200LYESTER -> POLYESTER)
        res_mix_digit = suggest_corrections("100% \u04200LYESTER", mode="check")
        self.assertTrue(len(res_mix_digit["suggestions"]) >= 1)
        self.assertEqual(res_mix_digit["suggestions"][0]["candidates"][0]["text"], "POLYESTER")

        # 3. NFD decomposed accented word in extra_vocab ('A\u0301LVARO') -> restores 'ÁLVARO'
        res_nfd = suggest_corrections("ALVARO", mode="reference", extra_vocab=["A\u0301LVARO"])
        self.assertEqual(res_nfd["suggestions"][0]["candidates"][0]["text"], "ÁLVARO")

        # 4. Numeric slash codes like 10/12 tetap terlindungi (bukan typo)
        res_num = suggest_corrections("10/12 S/10", mode="check")
        self.assertEqual(res_num["suggestions"], [])
        num_flags = {f["original"] for f in res_num["flags"] if f["reason"] == "numeric_protected"}
        self.assertIn("10/12", num_flags)
        self.assertIn("S/10", num_flags)

    def test_performance_under_50ms(self):
        text = "\n".join([
            "100% COTON P0LYESTER",
            "MACH1NE WASK COLD GENTLE CYCLE",
            "DO NOT BLEACH TUMBLE DRY LOW",
            "MADE IN INDONES1A",
        ] * 2)
        t0 = time.perf_counter()
        suggest_corrections(text, mode="reference", extra_vocab=["BRANDNAME", "WINTERJACKET"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
