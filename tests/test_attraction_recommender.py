"""内容推荐的行为测试；所有样本均为本地构造，不访问网络。"""

import unittest

import pandas as pd

from recommed.attraction_recommender import AttractionRecommender


def sample_attractions():
    return pd.DataFrame([
        {"景点ID": "h1", "城市": "杭州", "名字": "林间步道", "介绍": "森林 徒步 登山"},
        {"景点ID": "h2", "城市": "杭州", "名字": "林间步道", "介绍": "森林 徒步 登山"},
        {"景点ID": "h3", "城市": "杭州", "名字": "海边公园", "介绍": "海滩 亲子 沙滩"},
        {"景点ID": "b1", "城市": "北京", "名字": "山林公园", "介绍": "森林 徒步 登山"},
    ])


class AttractionRecommenderTests(unittest.TestCase):
    def setUp(self):
        self.model = AttractionRecommender(sample_attractions())

    def test_filters_by_city_and_ranks_relevant_results(self):
        results = self.model.recommend("杭州", "森林 徒步", top_k=5)
        self.assertEqual([r["景点ID"] for r in results], ["h1", "h2"])
        self.assertTrue(all(r["城市"] == "杭州" for r in results))
        self.assertTrue(all(r["score"] > 0 for r in results))

    def test_explanation_contributions_add_up_to_actual_similarity(self):
        result = self.model.recommend("杭州", "森林 徒步", top_k=1)[0]
        contributions = result["matched_terms"]
        self.assertEqual({item["term"] for item in contributions}, {"森林", "徒步"})
        self.assertTrue(all(item["contribution"] > 0 for item in contributions))
        self.assertTrue(all("介绍" in item["source"] for item in contributions))
        self.assertAlmostEqual(sum(item["contribution"] for item in contributions), result["score"], places=7)
        self.assertIn("森林", result["介绍"])
        self.assertIn("徒步", result["介绍"])

    def test_attraction_name_contributes_even_when_description_lacks_the_term(self):
        data = pd.DataFrame([
            {"景点ID": "m1", "城市": "北京", "名字": "城市博物馆", "介绍": "展出历代书画与文物"},
            {"景点ID": "m2", "城市": "北京", "名字": "森林公园", "介绍": "自然山林与徒步"},
        ])
        result = AttractionRecommender(data).recommend("北京", "博物馆", top_k=1)[0]
        self.assertEqual(result["景点ID"], "m1")
        self.assertNotIn("博物馆", result["介绍"])
        term = next(t for t in result["matched_terms"] if t["term"] == "博物馆")
        self.assertIn("名字", term["source"])
        self.assertNotIn("介绍", term["source"])

    def test_explanation_identifies_both_original_sources(self):
        data = pd.DataFrame([
            {"景点ID": "f1", "城市": "杭州", "名字": "森林 公园", "介绍": "森林 徒步"},
            {"景点ID": "f2", "城市": "杭州", "名字": "文化展馆", "介绍": "书画 艺术"},
        ])
        result = AttractionRecommender(data).recommend("杭州", "森林", top_k=1)[0]
        term = next(t for t in result["matched_terms"] if t["term"] == "森林")
        self.assertEqual(set(term["source"]), {"名字", "介绍"})

    def test_zero_matches_and_unknown_city_do_not_return_random_results(self):
        self.assertEqual(self.model.recommend("杭州", "火山探险"), [])
        self.assertEqual(self.model.recommend("不存在的城市", "森林"), [])

    def test_blank_and_explicit_negative_interests_raise_clear_error(self):
        for interests in ("", "   ", "不喜欢登山"):
            with self.subTest(interests=interests), self.assertRaises(ValueError) as error:
                self.model.recommend("杭州", interests)
            self.assertTrue(str(error.exception).strip())

    def test_equal_scores_preserve_original_order_and_top_k(self):
        results = self.model.recommend("杭州", "森林 徒步", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["景点ID"], "h1")

    def test_missing_descriptions_do_not_turn_into_words_or_change_scores(self):
        missing = pd.DataFrame([
            {"景点ID": "h4", "城市": "杭州", "名字": "缺失景点", "介绍": None},
            {"景点ID": "h5", "城市": "杭州", "名字": "空白景点", "介绍": "   "},
            {"景点ID": "h6", "城市": "杭州", "名字": "空值景点", "介绍": pd.NA},
        ])
        model_with_missing = AttractionRecommender(pd.concat([sample_attractions(), missing], ignore_index=True))
        expected = self.model.recommend("杭州", "森林 徒步")
        actual = model_with_missing.recommend("杭州", "森林 徒步")
        self.assertEqual([r["景点ID"] for r in actual], [r["景点ID"] for r in expected])
        self.assertAlmostEqual(actual[0]["score"], expected[0]["score"], places=7)
        self.assertEqual(model_with_missing.recommend("杭州", "nan"), [])

    def test_all_blank_corpus_fails_with_useful_message(self):
        data = pd.DataFrame([
            {"景点ID": "h4", "城市": "杭州", "名字": "无介绍", "介绍": None},
            {"景点ID": "h5", "城市": "杭州", "名字": "空介绍", "介绍": "  "},
        ])
        with self.assertRaises(ValueError) as error:
            AttractionRecommender(data)
        self.assertTrue(str(error.exception).strip())


if __name__ == "__main__":
    unittest.main()
