"""Endpoint checks on synthetic JSON records."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fedresp.__main__ import parse, stages
from fedresp.metrics import collect


def fixture(tmp, variant, partition="same", final=199):
    _, root, plan = list(stages(parse(["plan", "--out", tmp, "--variant", variant])))[-1]
    target = root / "runs" / "example"
    target.mkdir(parents=True)
    (root / "plan.json").write_text(json.dumps(plan))
    run = dict(method=plan["methods"][0], seed=1, source_commit=plan["source_commit"],
               round=final, partition_sha256=partition,
               global_raw=dict(overall=.5, head=.7, middle=.6, tail=.2),
               local=dict(accuracy=.8, macro_f1=.45, weighted_f1=.81))
    (target / "FINAL.json").write_text(json.dumps(run))


class ReportTests(unittest.TestCase):
    def test_percentages_and_seed(self):
        with TemporaryDirectory() as tmp:
            fixture(tmp, "fedresp")
            fixture(tmp, "no-kd")
            rows = collect(Path(tmp))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0][3:6], [1, "fedresp", "50.0000"])
            self.assertEqual(rows[0][9], "80.0000")

    def test_refuses_mismatched_partitions(self):
        with TemporaryDirectory() as tmp:
            fixture(tmp, "fedresp")
            fixture(tmp, "fedrela", "different")
            with self.assertRaises(ValueError):
                collect(tmp)

    def test_refuses_nonfinal_round(self):
        with TemporaryDirectory() as tmp:
            fixture(tmp, "fedresp", final=180)
            with self.assertRaises(ValueError):
                collect(tmp)
