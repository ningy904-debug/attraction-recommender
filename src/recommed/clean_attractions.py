"""清洗景点信息、去除重复记录，输出 CSV。"""

import argparse
import json
import re
import uuid
from collections import defaultdict
from pathlib import Path

import pandas as pd


DEFAULT_OUTPUT = Path("outputs/attractions_cleaned.csv")
DROP_COLUMNS = ["门票", "小贴士", "链接"]


def clean_name(name: str) -> str:
    """移除名字中的英文，保留中文、数字及非空括号中的内容。"""
    name = re.sub(r"[A-Za-zＡ-Ｚａ-ｚ]+(?:['’\-][A-Za-zＡ-Ｚａ-ｚ]+)*", "", name)
    name = re.sub(r"\(\s*\)|（\s*）|\[\s*\]|【\s*】", "", name)
    name = name.strip(" \t\r\n,，;；'\"、")
    return name if any(char.isalnum() for char in name) else ""


def clean_description(text: str) -> str:
    """仅去除与全文开头完全相同的摘要，保留其他省略号。"""
    prefix, separator, rest = text.partition("...")
    if separator and len(prefix) >= 30 and rest.startswith(prefix) and len(rest) > len(prefix):
        return rest
    return text


def make_attraction_ids(data: pd.DataFrame) -> list[str]:
    """按原始城市和链接生成稳定 ID；空链接使用原始内容与出现序号。"""
    missing_link_counts: dict[str, int] = defaultdict(int)
    result = []
    for row in data.itertuples(index=False, name=None):
        values = dict(zip(data.columns, row, strict=True))
        city, link = str(values["城市"]), str(values["链接"])
        if link.strip():
            identity = ["城市和链接", city, link]
        else:
            raw_values = [[str(column), str(values[column])] for column in data.columns]
            fingerprint = json.dumps(raw_values, ensure_ascii=False, separators=(",", ":"))
            missing_link_counts[fingerprint] += 1
            identity = ["空链接", raw_values, missing_link_counts[fingerprint]]
        key = json.dumps(["recommed.attraction.v1", *identity], ensure_ascii=False, separators=(",", ":"))
        result.append(uuid.uuid5(uuid.NAMESPACE_URL, key).hex)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="原始 Excel 路径")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出 CSV 路径")
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        parser.error("输出文件不能与输入文件相同")
    if args.output.suffix.lower() != ".csv":
        parser.error("输出文件必须使用 .csv 后缀")

    # 保留原始文本（例如 NA），只把空单元格和纯空白介绍视作缺失。
    data = pd.read_excel(args.input, keep_default_na=False)
    required = {"城市", "名字", "链接", "介绍", "建议季节", *DROP_COLUMNS}
    missing = required - set(data.columns)
    if missing:
        parser.error(f"输入文件缺少必要字段：{', '.join(sorted(missing))}")

    has_description = data["介绍"].astype(str).str.strip().ne("")
    with_description = data.loc[has_description]
    # 链接为空时无法判断是否为同一景点，因此保留这些记录。
    has_link = with_description["链接"].astype(str).str.strip().ne("")
    duplicate = has_link & with_description.duplicated(subset=["城市", "链接"])
    retained = with_description.loc[~duplicate].copy()
    cleaned = retained.drop(columns=DROP_COLUMNS).copy()
    cleaned.insert(0, "景点ID", make_attraction_ids(retained))
    cleaned.insert(1, "原始Excel行号", retained.index + 2)
    cleaned.insert(cleaned.columns.get_loc("介绍") + 1, "原始介绍", retained["介绍"])

    original_names = retained["名字"].astype(str)
    cleaned_names = original_names.map(clean_name)
    fallback = cleaned_names.eq("") & original_names.str.strip().ne("")
    cleaned["名字"] = cleaned_names.where(~fallback, original_names)
    cleaned["介绍"] = retained["介绍"].map(clean_description)
    description_changed = cleaned["介绍"].ne(cleaned["原始介绍"])
    cleaned.insert(cleaned.columns.get_loc("原始介绍") + 1, "介绍去重", description_changed)
    # 按清洗后的介绍全文去重，保持原始顺序，即使城市不同也只保留第一条。
    duplicate_descriptions = cleaned.duplicated(subset=["介绍"], keep="first")
    cleaned = cleaned.loc[~duplicate_descriptions].copy()
    changed_names = original_names.loc[cleaned.index].ne(cleaned["名字"]).sum()

    if not cleaned["景点ID"].is_unique:
        raise ValueError("景点 ID 不唯一，请检查输入数据")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False, encoding="utf-8-sig")

    print(f"原始记录：{len(data)} 条")
    print(f"删除介绍为空的记录：{len(data) - len(with_description)} 条")
    print(f"删除同城市、同链接的重复记录：{duplicate.sum()} 条")
    print(f"删除介绍完全相同的重复记录：{duplicate_descriptions.sum()} 条")
    print(f"清理名字：{changed_names} 条；使用原名避免空名称：{fallback.loc[cleaned.index].sum()} 条")
    print(f"去除重复摘要的介绍：{cleaned['介绍去重'].sum()} 条")
    print(f"保留记录：{len(cleaned)} 条；保留字段：{len(cleaned.columns)} 列")
    print(f"已删除字段：{'、'.join(DROP_COLUMNS)}")
    print(f"输出文件：{args.output}")


if __name__ == "__main__":
    main()
