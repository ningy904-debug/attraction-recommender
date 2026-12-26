"""Use a temporary workbook to exercise both commands together."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook


class WorkbookImportTests(unittest.TestCase):
    def test_cleaned_workbook_feeds_the_recommender(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            workbook = Workbook()
            sheet = workbook.active
            sheet.append(["城市", "名字", "链接", "介绍", "门票", "小贴士", "建议季节"])
            sheet.append(["甲城", "Forest", "a", "森林 徒步", "", "", "春"])
            sheet.append(["甲城", "重复链接", "a", "森林", "", "", "春"])
            sheet.append(["甲城", "空白", "b", "  ", "", "", "冬"])
            sheet.append(["乙城", "湿地", "a", "湖边森林", "", "", "夏"])
            source = directory / "sample.xlsx"
            workbook.save(source)
            before = source.read_bytes()

            def run(module, *args):
                return subprocess.run(
                    [sys.executable, "-m", f"recommed.{module}", *args],
                    cwd=directory, capture_output=True, encoding="utf-8", check=True,
                ).stdout

            run("clean_attractions", "--input", source, "--output", "clean.csv")
            self.assertEqual(source.read_bytes(), before)
            with (directory / "clean.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["名字"] for r in rows], ["Forest", "湿地"])
            self.assertNotEqual(rows[0]["景点ID"], rows[1]["景点ID"])
            output = run(
                "attraction_recommender", "--input", "clean.csv",
                "--city", "甲城", "--interests", "森林", "--json",
            )
            hits = json.loads(output)["结果"]
            self.assertEqual([r["景点ID"] for r in hits], [rows[0]["景点ID"]])
