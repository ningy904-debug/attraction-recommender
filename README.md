# 中文景点推荐 · Attraction Recommender

输入一座城市和几个兴趣词，返回匹配的景点。每个结果都能看到**哪些词贡献了多少分**，以及它们出现在哪一句原文里。无需用户画像、外部 API 或预训练模型。

## 跑一次推荐

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在仓库根目录运行

```bash
uv run --locked attraction-recommender --city 青岚市 --interests "森林 徒步" --top-k 3
```

首次运行会安装依赖。默认读取 [8 条虚构景点](src/recommed/sample.csv)。下面是这条命令的实际结果，分数保留四位小数。

| 排名 | 景点 | 余弦相似度 | 匹配原句 |
| ---: | --- | ---: | --- |
| 1 | 云杉步道 | 0.4159 | 沿**森林**小径**徒步**。 |
| 2 | 河畔长堤 | 0.2176 | 沿河**徒步**可以看见老码头。 |
| 3 | 松影营地 | 0.1783 | 营地北面是**森林**。 |

为什么云杉步道排第一？它同时命中两个词。将查询向量和景点向量按 L2 范数归一化后，逐词权重相乘再求和，得到这条结果的相似度。

| 词 | 查询权重 | 景点权重 | 对分数的贡献 |
| --- | ---: | ---: | ---: |
| 森林 | 0.707107 | 0.294116 | 0.207972 |
| 徒步 | 0.707107 | 0.294116 | 0.207972 |

两项贡献之和约为 **0.415944**。只想看数值和证据时，追加 `--json`。每条结果的 `matched_terms` 包含词频、文档频率、IDF、两个权重、得分贡献和原文。顶层的 `匹配词` 沿用原脚本的查询分词，可能包含未命中的词，核对分数请看每条结果。

## 换成自己的数据

准备 UTF-8 CSV，至少包含下列四列。景点 ID 必须非空且唯一。空白介绍会在建模前过滤。

```csv
景点ID,城市,名字,介绍
001,青岚市,松谷,穿过森林可以到达湖边。
002,青岚市,南山,登山步道沿山脊通往观景台。
```

```bash
uv run --locked attraction-recommender --input my.csv --city 青岚市 --interests "爬山" --json
```

<details>
<summary>从 Excel 清洗并导出 CSV</summary>

```bash
uv run --locked clean-attractions --input attractions.xlsx --output outputs/clean.csv
uv run --locked attraction-recommender --input outputs/clean.csv --city 青岚市 --interests "登山"
```

Excel 首行需要 `城市`、`名字`、`链接`、`介绍`、`门票`、`小贴士`、`建议季节`。清洗脚本保留原表，重复运行会覆盖指定的输出 CSV。

- 先过滤空介绍，再按城市和非空链接去重。清洗后的介绍全文相同也只留第一条，即使它们来自不同城市。
- 尝试去掉名字里的英文字母，清洗后为空则恢复原名。用原始 Excel 行号和原始介绍复核清洗结果。
- 城市和链接不变时，生成的 ID 保持一致。空链接记录的 ID 取决于行内容和相同行出现的次序。

如果不需要这些清洗规则，请直接准备四列 CSV。

</details>

## 排序规则与局限

- [推荐器](src/recommed/attraction_recommender.py) 用独立的 jieba 词典分词，把“爬山”归为“登山”等。名称和介绍共同组成景点文档。TF-IDF 在全库拟合，只对指定城市的候选排序。
- 只返回相似度大于零的前 K 条，同分保持输入顺序。未知城市或没有命中时返回空结果。显式否定偏好会按规则提示改写。
- 相似度衡量词项重合程度，不表示喜欢的概率。描述里“不适合登山”也可能命中“登山”，因此保留原句供复核。示例没有使用点击或评分数据，不能据此判断真实用户的满意度。

## 验证

```bash
uv sync --locked --no-editable
uv run --no-sync python -m unittest discover -s tests -v
```

[测试](tests) 覆盖排序、得分分解、原文来源、空查询和跨城过滤，并用临时工作簿跑通 Excel → CSV → 推荐。所有测试只用构造样本，安装依赖后可离线运行。
