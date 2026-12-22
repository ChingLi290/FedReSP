# FedReSP

[中文说明](README.zh-CN.md) · [Source provenance](THIRD_PARTY.md) · [Reproduction notes](docs/protocol.md)

FedReSP studies a trade-off in federated long-tailed classification. When a sample receives a new label for representation learning, should its client classifier also learn the new label? This repository separates these decisions and provides a matched control and a distillation ablation on CIFAR-10-LT and CIFAR-100-LT.

| Variant | Classifier rotation | Representation target after round 180 | Client heads | Distillation |
| --- | --- | --- | --- | --- |
| `fedresp` (F) | From round 1 | One hard reassignment | Original labels | Global and personalized |
| `no-kd` (A) | From round 1 | One hard reassignment | Original labels | Both losses disabled |
| `fedrela` | Fixed SSE-C | One hard reassignment | Upstream FedReLa + FedLoGe rule | None |

The first two variants share the same round-180 checkpoint for matching configurations. The control trains independently from initialization. This portable release reconstructs the training code from a pinned FedReLa revision and small verified changes. It contains no datasets, checkpoints, paper figures or prefilled results.

## Quick start

Run commands from the repository root. Python 3.10 is the reference interpreter. Printing the plan and preparing the source trees require only the standard library.

```bash
python -m fedresp plan
python -m fedresp fetch
python -m fedresp prepare
```

`fetch` downloads the pinned [FedReLa source](https://github.com/guangzhengh/FedReLa/tree/20a58bd75f48b3243f80adb35537b5b4ba252773) into a fresh `build/FedReLa` directory. Run it once. To work offline, skip this command and supply `--upstream /path/to/pristine/FedReLa` to prepare, data and train. The file digests include line endings.

### GPU server

Use a clean Linux environment with one visible CUDA GPU. These pins provide a reference setup for reproduction. They do not establish that every historical run used the same hardware or software.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The default setting is CIFAR-100-LT, IF 100, Dirichlet alpha 0.3 and seed 1. The data step uses torchvision to obtain CIFAR if it is absent. The train step runs the data check first if needed.

```bash
export CUDA_VISIBLE_DEVICES=0
python -m fedresp data --variant fedresp
python -m fedresp train --variant fedresp
python -m fedresp train --variant no-kd
python -m fedresp train --variant fedrela
python -m fedresp.metrics runs
```

Each `train` command can launch a full experiment. Run the variants sequentially when reusing a prefix. For a different setting, specify all settings on each command.

```bash
CUDA_VISIBLE_DEVICES=0 python -m fedresp train --variant fedresp \
  --dataset cifar10 --if 50 --alpha 0.1 --seed 1 --data ./data --out ./runs
```

| Argument | Accepted values |
| --- | --- |
| `--variant` | `fedresp`, `no-kd`, `fedrela` |
| `--dataset` | `cifar10`, `cifar100` |
| `--if` | `50`, `100`. The upstream loader receives the reciprocal. |
| `--alpha` | `0.1`, `0.3`, `10` |
| `--seed` | `1`, `2`, `3` |

## Reading results

`python -m fedresp.metrics runs > results.csv` exports one line per completed experiment. GM and PM are global and mean personalized accuracy. The report includes class-group accuracies, client F1 metrics and the data partition digest. It rejects comparisons across mismatched partitions and reads only the fixed round-200 endpoint. It never estimates missing seeds. See [the protocol](docs/protocol.md) for the test-class support used by the inherited PM evaluation.

For the default run, look under `runs/cifar100_if100_a0.3_s1/`. The directories `prefix`, `fedresp`, `no-kd` and `fedrela` identify independent stages. Training logs use zero-based round indices. Always check the containing directory and `plan.json` because runner IDs retain historical names.

## Implementation

- [Launch and checkpoint handoff](fedresp/__main__.py)
- [Rounds 1–180](fedresp/prefix.py) and [rounds 181–200](fedresp/continuation.py)
- [Classifier rotation](fedresp/rbl.py), [label cache and selective KD](fedresp/head_kd.py)
- [Matched upstream control](fedresp/baseline.py) and [verified source preparation](fedresp/upstream.py)

## License and credits

See [LICENSE](LICENSE) for the project code. Preserve the [upstream MIT notice](licenses/FedReLa.txt) with the applicable files. See [THIRD_PARTY.md](THIRD_PARTY.md) for FedReLa, FedLoGe, the rotation method and the CIFAR datasets.
