"""Report completed runs only. All displayed scores are percentages."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

FIELDS = (("global_raw", "overall"), ("global_raw", "head"),
          ("global_raw", "middle"), ("global_raw", "tail"),
          ("local", "accuracy"), ("local", "macro_f1"), ("local", "weighted_f1"))
HEADER = ["dataset", "if", "alpha", "seed", "variant", "GM", "head", "middle",
          "tail", "PM", "macro_f1", "weighted_f1", "partition_sha256"]


def collect(root):
    splits, seen, rows = {}, set(), []
    for path in sorted(Path(root).glob("*/*/runs/*/FINAL.json")):
        stage = path.parents[2]
        if stage.name not in ("fedresp", "no-kd", "fedrela"):
            continue
        plan = json.loads((stage / "plan.json").read_text(encoding="utf-8"))
        p = plan["parameters"]
        run = json.loads(path.read_text(encoding="utf-8"))
        key = p["dataset"], round(1 / p["IF"]), p["alpha_dirichlet"], run["seed"]
        if (run["round"] != 199 or run["seed"] not in plan["seeds"] or run["method"] not in plan["methods"]
                or stage.name != plan["variant"] or run["source_commit"] != plan["source_commit"]):
            raise ValueError(f"Inconsistent endpoint or configuration in {path}")
        if (key, stage.name) in seen:
            raise ValueError(f"Duplicate endpoint for {key}, {stage.name}")
        seen.add((key, stage.name))
        partition = run["partition_sha256"]
        if not partition or splits.setdefault(key, partition) != partition:
            raise ValueError(f"Unmatched data partitions for {key}")
        values = [float(run[section][field]) for section, field in FIELDS]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError(f"Invalid accuracy or F1 score in {path}")
        rows.append([*key, stage.name, *(f"{100*v:.4f}" for v in values), partition])
    if not rows:
        raise ValueError("No completed round-200 experiments found")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("runs"))
    rows = collect(parser.parse_args().root)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
