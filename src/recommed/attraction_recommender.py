"""基于景点名称和介绍进行可解释的内容推荐。"""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


DEFAULT_INPUT = Path(__file__).with_name("sample.csv")

# 只统一少量含义明确的表达，查询和景点文本使用同一套规则。
ALIASES = {
    "爬山": "登山",
    "自然风光": "自然风景",
    "亲子游": "亲子",
    "博物院": "博物馆",
}
DOMAIN_WORDS = ["自然风景", "自然风光", "历史文化", "古建筑", "博物馆", "博物院", "亲子游", "徒步", "登山", "爬山"]
STOP_WORDS = set("""
的 了 是 在 和 与 或 为 等 也 都 就 及 有 从 对 被 把 一些 一个 一座
喜欢 我们 自己 想要 想去 希望 这里 可以 进行 其中 还有 主要 非常
景点 景区 游客 游玩 游览 旅游 地方 公里 面积 之一 以及
""".split())
SINGLE_CHARACTER_WORDS = {"山", "湖", "海", "水", "寺", "塔"}
WORD = re.compile(r"[\u3400-\u9fffA-Za-z0-9]+\Z")
NEGATIVE_INTEREST = re.compile(r"不(?:太)?(?:喜欢|想|爱|要|去|愿意|适合)|不感兴趣|讨厌|避免|不要|别去|拒绝")


class AttractionRecommender:
    """对景点名称和介绍建立全量 TF-IDF，再在指定城市内排序。"""

    def __init__(self, data: pd.DataFrame) -> None:
        required = {"景点ID", "城市", "名字", "介绍"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"景点数据缺少字段：{', '.join(sorted(missing))}")

        self.data = data.copy()
        for column in required:
            self.data[column] = self.data[column].fillna("").astype(str)
        self.data = self.data.loc[self.data["介绍"].str.strip().ne("")].reset_index(drop=True)
        if self.data.empty:
            raise ValueError("没有非空的景点介绍，无法建立推荐模型。")
        if self.data["景点ID"].str.strip().eq("").any() or self.data["景点ID"].duplicated().any():
            raise ValueError("景点ID存在空值或重复，无法识别推荐结果。")

        # 使用独立分词器，避免修改项目中其他模块的 jieba 词典。
        self.tokenizer = jieba.Tokenizer()
        for word in DOMAIN_WORDS:
            self.tokenizer.add_word(word, freq=100_000)
        self.vectorizer = TfidfVectorizer(
            tokenizer=self.tokenize,
            token_pattern=None,
            lowercase=False,
            norm="l2",
            smooth_idf=True,
        )
        documents = self.data["名字"] + " " + self.data["介绍"]
        try:
            self.matrix = self.vectorizer.fit_transform(documents)
        except ValueError as exc:
            if "empty vocabulary" in str(exc):
                raise ValueError("景点文本分词后没有有效词语，无法建立推荐模型。") from exc
            raise
        self.terms = self.vectorizer.get_feature_names_out()
        self.document_frequencies = self.matrix.getnnz(axis=0)

    def tokenize(self, text: str) -> list[str]:
        """分词后保留词序和重复词，以便计算 TF；不改变原始景点文本。"""
        normalized = unicodedata.normalize("NFKC", text).lower()
        tokens = []
        for token in self.tokenizer.cut_for_search(normalized, HMM=False):
            token = token.strip()
            if not WORD.fullmatch(token) or token.isdigit() or token in STOP_WORDS:
                continue
            token = ALIASES.get(token, token)
            if len(token) == 1 and token not in SINGLE_CHARACTER_WORDS:
                continue
            tokens.append(token)
        return tokens

    def _excerpt(self, text: str, term: str) -> str:
        """寻找含匹配词的原句，保留否定等上下文。"""
        for sentence in re.split(r"(?<=[。！？!?；;])|\n+", text):
            sentence = sentence.strip()
            if sentence and term in self.tokenize(sentence):
                return sentence
        return ""

    def recommend(self, city: str, interests: str, top_k: int = 5) -> list[dict]:
        """返回正相似度结果；逐词贡献之和等于归一化向量的余弦相似度。"""
        city = str(city).strip()
        interests = str(interests).strip()
        if not city:
            raise ValueError("请输入城市名称。")
        if not interests:
            raise ValueError("请输入感兴趣的内容。")
        if NEGATIVE_INTEREST.search(unicodedata.normalize("NFKC", interests)):
            raise ValueError("暂不支持排除或否定偏好，请只输入喜欢的内容，例如：森林、徒步。")
        if top_k < 1:
            raise ValueError("推荐数量必须大于 0。")

        candidates = np.flatnonzero(self.data["城市"].str.strip().eq(city).to_numpy())
        if not len(candidates):
            return []
        query_tokens = self.tokenize(interests)
        query = self.vectorizer.transform([interests])
        if not query.nnz:
            return []
        query_counts = Counter(query_tokens)
        scores = (self.matrix[candidates] @ query.T).toarray().ravel()
        results = []
        for position in np.argsort(-scores, kind="stable"):
            if scores[position] <= 0 or len(results) >= top_k:
                break
            row_index = int(candidates[position])
            row = self.data.iloc[row_index]
            name_counts = Counter(self.tokenize(row["名字"]))
            description_counts = Counter(self.tokenize(row["介绍"]))
            document_counts = name_counts + description_counts
            query_weights = dict(zip(query.indices, query.data, strict=True))
            document = self.matrix.getrow(row_index)
            document_weights = dict(zip(document.indices, document.data, strict=True))
            common = query_weights.keys() & document_weights.keys()
            matched = []
            for index in common:
                term = str(self.terms[index])
                source = []
                evidence = {}
                if name_counts[term]:
                    source.append("名字")
                    evidence["名字"] = row["名字"]
                if description_counts[term]:
                    source.append("介绍")
                    evidence["介绍"] = self._excerpt(row["介绍"], term)
                query_weight = float(query_weights[index])
                document_weight = float(document_weights[index])
                matched.append({
                    "term": term,
                    "source": source,
                    "evidence": evidence,
                    "query_tf": query_counts[term],
                    "document_tf": document_counts[term],
                    "document_frequency": int(self.document_frequencies[index]),
                    "idf": float(self.vectorizer.idf_[index]),
                    "query_weight": query_weight,
                    "document_weight": document_weight,
                    "contribution": query_weight * document_weight,
                })
            matched.sort(key=lambda item: (-item["contribution"], item["term"]))
            results.append({
                "景点ID": row["景点ID"],
                "城市": row["城市"],
                "名字": row["名字"],
                "介绍": row["介绍"],
                "score": float(scores[position]),
                "matched_terms": matched,
            })
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="清洗后的景点 CSV，默认使用内置虚构样例")
    parser.add_argument("--city", required=True, help="城市名称，例如青岚市")
    parser.add_argument("--interests", required=True, help="喜欢的内容，例如森林、徒步")
    parser.add_argument("--top-k", type=int, default=5, help="最多展示的景点数量，默认 5")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出结果和词项计算详情")
    args = parser.parse_args()

    try:
        data = pd.read_csv(args.input, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        model = AttractionRecommender(data)
        results = model.recommend(args.city, args.interests, args.top_k)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        print(f"无法生成推荐：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if args.json:
        query_terms = model.tokenize(args.interests)
        evidence_terms = {
            match["term"] for result in results for match in result["matched_terms"]
        }
        print(json.dumps({
            "城市": args.city,
            "兴趣": args.interests,
            "算法": "名称和介绍的 TF-IDF + 余弦相似度",
            "景点文档数": len(model.data),
            "查询词": query_terms,
            "匹配词": [term for term in dict.fromkeys(query_terms) if term in evidence_terms],
            "结果": results,
        }, ensure_ascii=False, indent=2))
    elif not results:
        print("没有找到内容匹配的景点。请检查城市名称，或尝试其他兴趣词。")
    else:
        print(f"{args.city}：{args.interests}（按内容相似度排序，未使用评分）")
        for number, result in enumerate(results, 1):
            print(f"\n{number}. {result['名字']}  相似度：{result['score']:.4f}")
            for match in result["matched_terms"]:
                sources = "、".join(match["source"])
                print(f"   匹配词：{match['term']}（来自{sources}；得分贡献 {match['contribution']:.4f}）")
                for field, excerpt in match["evidence"].items():
                    if excerpt:
                        print(f"   {field}原文：{excerpt}")


if __name__ == "__main__":
    main()
