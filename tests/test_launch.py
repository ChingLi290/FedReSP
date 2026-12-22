"""Offline protocol checks. No network, real datasets or training."""
import hashlib
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fedresp.__main__ import CONTINUATION, checkpoint, encoded, parse, prepare, run_phase, stages
from fedresp.prefix import validate_prefix_plan
from fedresp.upstream import FILES, materialize


class PlanTests(unittest.TestCase):
    def test_grid_and_lineage(self):
        for ds, ratio, alpha, seed, variant in product(
            ("cifar10", "cifar100"), (50, 100), (0.1, 0.3, 10.0), (1, 2, 3),
            ("fedresp", "no-kd", "fedrela"),
        ):
            cfg = parse(["plan", "--dataset", ds, "--if", str(ratio), "--alpha", str(alpha),
                         "--seed", str(seed), "--variant", variant])
            jobs = list(stages(cfg))
            params = jobs[0][-1]["parameters"]
            self.assertEqual(params["IF"], 1 / ratio)
            self.assertEqual(params["alpha_dirichlet"], alpha)
            self.assertEqual(params["rounds"], 200)
            self.assertEqual(params["dataset"], ds)
            self.assertEqual(params.get("num_classes", 100), int(ds[5:]))
            if variant == "fedrela":
                self.assertEqual([j[0] for j in jobs], ["baseline"])
                self.assertNotIn("rbl", jobs[0][-1])
                continue
            (first, path, parent), (second, _, plan) = jobs
            self.assertEqual((first, second), ("prefix", "continuation"))
            self.assertEqual(validate_prefix_plan(parent, path, "fedrela", seed), alpha)
            self.assertEqual(plan["parameters"], params)
            self.assertEqual(plan["reference_plan_sha256"], hashlib.sha256(encoded(parent)).hexdigest())
            self.assertEqual(plan["reference_root"], str(path))
            self.assertEqual(plan["hard_labels"]["refresh_rounds"], 1)
            for key in ("head_kd", "client_kd"):
                self.assertEqual(plan[key]["lambda_by_method"][CONTINUATION],
                                 1.0 if variant == "fedresp" else 0.0)
                self.assertEqual(plan[key]["temperature"], 2.0)

    def test_only_prefix_is_shared(self):
        full, ablated = [list(stages(parse(["plan", "--variant", v]))) for v in ("fedresp", "no-kd")]
        self.assertEqual(full[0], ablated[0])
        self.assertNotEqual(full[1][1], ablated[1][1])

    def test_no_replacement_of_incomplete_run(self):
        with TemporaryDirectory() as tmp:
            job = next(stages(parse(["train", "--out", tmp])))
            (job[1] / "runs/fedrela_seed1").mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                run_phase(*job, "train")

    def test_invalid_parent_is_rejected_before_link(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            leaf = root / "prefix/runs/fedrela_seed1"
            leaf.mkdir(parents=True)
            (leaf / "PREFIX_FINAL.json").write_bytes(encoded({"completed_rounds": 179}))
            with self.assertRaises(RuntimeError):
                checkpoint(root / "prefix", root / "fedresp", 1)
            self.assertFalse((root / "fedresp").exists())

    def test_wrong_source_is_rejected_offline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / next(iter(FILES))
            first.parent.mkdir(parents=True, exist_ok=True)
            first.write_bytes(b"unexpected content")
            with self.assertRaises(ValueError):
                materialize(root, root / "built", "prefix")
            self.assertFalse((root / "built").exists())

    def test_prepare_does_not_replace_changed_plan(self):
        def empty_fixture(source, target, phase):
            target.mkdir(parents=True)

        with TemporaryDirectory() as tmp, patch("fedresp.__main__.materialize", empty_fixture), \
                patch("fedresp.__main__.FILES", {}):
            cfg = parse(["prepare", "--out", tmp, "--upstream", tmp])
            job = next(stages(cfg))
            prepare(cfg, *job)
            prepare(cfg, *job)
            path = job[1] / "plan.json"
            path.write_bytes(b"changed")
            with self.assertRaises(RuntimeError):
                prepare(cfg, *job)
            self.assertEqual(path.read_bytes(), b"changed")


if __name__ == "__main__":
    unittest.main()
