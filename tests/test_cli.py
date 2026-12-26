"""Run the public command from outside the checkout, with no user's data."""
import json
import subprocess
import sys
import tempfile
import unittest


def query(*args):
    with tempfile.TemporaryDirectory() as cwd:
        return subprocess.run(
            [sys.executable, "-m", "recommed.attraction_recommender", "--json", *args],
            cwd=cwd, capture_output=True, encoding="utf-8",
        )


class CommandTests(unittest.TestCase):
    def test_installed_example_works_without_local_data(self):
        run = query("--city", "青岚市", "--interests", "森林 徒步", "--top-k", "1")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["景点文档数"], 8)
        self.assertEqual([row["景点ID"] for row in report["结果"]], ["q01"])
        terms = report["结果"][0]["matched_terms"]
        self.assertEqual({t["term"] for t in terms}, {"森林", "徒步"})
        self.assertTrue(all(t["evidence"]["介绍"] == "沿森林小径徒步。" for t in terms))
