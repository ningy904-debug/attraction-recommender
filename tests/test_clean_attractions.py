import unittest

import pandas as pd

from recommed.clean_attractions import clean_description, clean_name, make_attraction_ids


class CleanDescriptionTests(unittest.TestCase):
    def test_removes_exact_repeated_summary_once(self):
        summary = "这是具有代表性的景点介绍" * 3
        full_text = summary + "后面还有完整介绍...以及景点信息。"
        self.assertEqual(clean_description(summary + "..." + full_text), full_text)

    def test_keeps_unverified_ellipsis(self):
        summary = "这是具有代表性的景点介绍" * 3
        for text in ("很短...很短后文", summary + "...不相同的后文", summary + "..." + summary):
            with self.subTest(text=text):
                self.assertEqual(clean_description(text), text)

    def test_english_only_name_has_no_cleaned_display_form(self):
        original = "come on farm"
        self.assertEqual(clean_name(original), "")


class AttractionIdTests(unittest.TestCase):
    def test_same_city_link_is_stable_and_cross_city_is_distinct(self):
        rows = pd.DataFrame([
            {"城市": "甲城", "链接": "https://example.org/a", "名字": "同名"},
            {"城市": "甲城", "链接": "https://example.org/b", "名字": "同名"},
            {"城市": "乙城", "链接": "https://example.org/a", "名字": "同名"},
        ])
        ids = make_attraction_ids(rows)
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(make_attraction_ids(rows.iloc[::-1]), ids[::-1])

    def test_identical_empty_link_records_remain_distinct(self):
        rows = pd.DataFrame([{"城市": "甲城", "链接": "", "名字": "景点"}] * 2)
        ids = make_attraction_ids(rows)
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual(make_attraction_ids(rows), ids)


if __name__ == "__main__":
    unittest.main()
