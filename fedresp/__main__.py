"""Reproduce one FedReSP, no-KD or FedReLa + FedLoGe experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .upstream import COMMIT, FILES, fetch, materialize

PACKAGE = Path(__file__).resolve().parent
NUMERICS = dict(cudnn_benchmark=False, cudnn_deterministic=True,
                deterministic_algorithms=True, cublas_workspace_config=":4096:8")
CONTINUATION = "fedrela_hard1_origpm_rbl"
PRETRAIN = "fedrela"
PHASE_FILES = {
    "prefix": ("prefix.py", "rbl.py"),
    "continuation": ("continuation.py", "rbl.py", "head_kd.py"),
    "baseline": ("baseline.py",),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def encoded(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "fetch", "prepare", "data", "train"])
    ap.add_argument("--variant", choices=["fedresp", "no-kd", "fedrela"], default="fedresp")
    ap.add_argument("--dataset", choices=["cifar100", "cifar10"], default="cifar100")
    ap.add_argument("--if", dest="ratio", type=int, choices=[50, 100], default=100,
                    help="Head-to-tail imbalance ratio, not its reciprocal")
    ap.add_argument("--alpha", type=float, choices=[0.1, 0.3, 10.0], default=0.3)
    ap.add_argument("--seed", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--upstream", type=Path, default=Path("build/FedReLa"))
    return ap.parse_args(argv)


def paths(args):
    key = f"{args.dataset}_if{args.ratio}_a{args.alpha:g}_s{args.seed}"
    base = args.out.expanduser().resolve() / key
    if args.variant == "fedrela":
        return [("baseline", base / "fedrela")]
    return [("prefix", base / "prefix"), ("continuation", base / args.variant)]


def make_plan(args, phase, prefix=None):
    is_control = phase == "baseline"
    method = CONTINUATION if phase == "continuation" else PRETRAIN
    params = dict(dataset=args.dataset, model="resnet34", num_users=10, frac=1.0,
                  alpha_dirichlet=args.alpha, IF=1.0 / args.ratio, imbtype="exp",
                  rounds=200, local_ep=5, local_bs=8, lr=0.03, momentum=0.5,
                  beta=0, loss_type="CE", ghead="g_head", thre=5, relabel_period=0,
                  early_stop_after_relabel_patience=0, realign_eval_every=0,
                  save_epoch_milestones="1.0" if args.dataset == "cifar10" or is_control else "0.8,0.9,1.0",
                  gpu=0)
    if args.dataset == "cifar10" or is_control:
        params["num_classes"] = int(args.dataset[5:])
    main_setting = (args.dataset, args.ratio, args.alpha) == ("cifar100", 100, 0.3)
    plan = dict(protocol_status="ready", source_commit=COMMIT, methods=[method],
                seeds=[args.seed], data_root=str(args.data.expanduser().resolve()),
                parameters=params, numerics=NUMERICS, relabel_start={method: 180},
                variant="prefix" if phase == "prefix" else args.variant,
                checkpoint_rounds={"baseline": [179, 199], "prefix": [0, 49, 99, 149, 159, 179] if main_setting else [179],
                                   "continuation": [180, 181, 182, 183, 184, 189, 199] if main_setting else [180, 199]}[phase])
    if not is_control:
        plan.update(prefix_rounds=180, rbl=dict(start_round=0, rotation_lr_scale=0.1))
    if phase == "continuation":
        path, parent_plan = prefix
        kd = dict(temperature=2.0, lambda_by_method={method: 1.0 if args.variant == "fedresp" else 0.0})
        plan.update(reference_root=str(path),
                    reference_plan_sha256=hashlib.sha256(encoded(parent_plan)).hexdigest(),
                    hard_labels=dict(refresh_start=180, refresh_rounds=1, refresh_indices=[180]),
                    head_kd=kd, client_kd=kd,
                    pm_original_labels=True, pm_label_policy="original_labels")
    return plan


def stages(args):
    prefix = None
    for phase, directory in paths(args):
        plan = make_plan(args, phase, prefix)
        if phase == "prefix":
            prefix = directory, plan
        yield phase, directory, plan


def prepare(args, phase, root, plan):
    """Materialize immutable inputs. Never replace a previous run."""
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError(f"Refusing a symlinked experiment directory: {root}")
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        work = Path(tmp) / "work"
        source = args.upstream.expanduser().resolve()
        if not source.is_dir():
            raise FileNotFoundError("Run python -m fedresp fetch or supply --upstream PATH")
        materialize(source, work / "upstream", phase)
        impl = {}
        for name in PHASE_FILES[phase]:
            shutil.copyfile(PACKAGE / name, work / name)
            impl[name] = digest(work / name)
        hashes = {p: digest(work / "upstream" / p) for p in FILES}
        (work / "SOURCE_MANIFEST.json").write_bytes(encoded(dict(commit=COMMIT, files=hashes)))
        (work / "plan.json").write_bytes(encoded(plan))
        impl["plan.json"] = digest(work / "plan.json")
        (work / "IMPLEMENTATION_MANIFEST.json").write_bytes(encoded(dict(commit=COMMIT, files=impl)))
        if root.exists():
            for path in work.rglob("*"):
                other = root / path.relative_to(work)
                if other.is_symlink() or (path.is_file() and (not other.is_file() or digest(other) != digest(path))):
                    raise RuntimeError(f"Inputs changed at {other}. Use a fresh --out.")
        else:
            work.rename(root)


def checkpoint(prefix, root, seed):
    """Bind stage II only to the completed, trusted stage I in the same run."""
    base = prefix / "runs" / f"fedrela_seed{seed}"
    result = read(base / "PREFIX_FINAL.json")
    model = base / "checkpoints/round179.pt"
    note = model.with_suffix(".json")
    if (result["completed_rounds"] != 180 or result["plan_sha256"] != digest(prefix / "plan.json")
            or result["checkpoint_sha256"] != digest(model)
            or result["checkpoint_note_sha256"] != digest(note) or read(note)["round"] != 179):
        raise RuntimeError("The round-180 checkpoint or its provenance does not match")
    target = root / "parent_checkpoints" / f"seed{seed}"
    target.mkdir(parents=True, exist_ok=False)
    # Share immutable prefix artifacts, including the RNG state, without copying model tensors.
    for path in (model, note):
        (target / path.name).symlink_to(path.resolve())
    (target / "PARENT_RECORD.json").write_bytes(encoded({"sha256": result["checkpoint_sha256"]}))


def run_phase(phase, root, plan, mode):
    method, seed = plan["methods"][0], plan["seeds"][0]
    run_id = f"{method}_seed{seed}"
    leaf = root / ("data_checks" if mode == "data" else "runs") / run_id
    done = leaf / ("PASSED.json" if mode == "data" else "FINAL.json")
    if done.is_file():
        print("Using completed", done)
        return
    if leaf.exists():
        raise FileExistsError(f"Incomplete output {leaf}. Keep it for inspection and choose a fresh --out.")
    if mode == "train" and phase == "continuation":
        checkpoint(Path(plan["reference_root"]), root, seed)
    cmd = [sys.executable, "-B", str(root / PHASE_FILES[phase][0]),
           "--root", str(root), "--method", method, "--seed", str(seed), "--phase", mode]
    env = dict(os.environ, PYTHONHASHSEED=str(seed), MPLBACKEND="Agg", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    if mode == "data":
        env["CUDA_VISIBLE_DEVICES"] = ""
    print(f"{mode} {phase} -> {leaf}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    if not done.is_file():
        raise RuntimeError(f"Missing completion record {done}")


def main(argv=None):
    args = parse(argv)
    if args.action == "fetch":
        print(fetch(args.upstream.expanduser().resolve()))
        return
    jobs = list(stages(args))
    if args.action == "plan":
        print(json.dumps({phase: plan for phase, _, plan in jobs}, indent=2))
        return
    if args.action in ("train", "data"):
        if not sys.platform.startswith("linux") or not __debug__:
            raise SystemExit("Use Linux without python -O for data or train.")
        if args.action == "train":
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise SystemExit("Expose exactly one GPU using CUDA_VISIBLE_DEVICES.")
        args.data.expanduser().resolve().mkdir(parents=True, exist_ok=True)
    for phase, root, plan in jobs:
        prepare(args, phase, root, plan)
        print("Verified", root)
    if args.action == "prepare":
        return
    for mode in (["data"] if args.action == "data" else ["data", "train"]):
        for job in jobs:
            run_phase(*job, mode)


if __name__ == "__main__":
    main()
