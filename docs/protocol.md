# Reproduction protocol

## Experiment unit

One process simulates ten clients sequentially on one visible GPU. The server selects all ten clients in every round and weights shared updates by local training-set size. Local heads stay with their respective clients. Running several independent processes on different cards does not change the number of GPUs per experiment.

| Setting | Value |
| --- | --- |
| Model | ResNet-34 |
| Communication rounds | 200 |
| Local epochs, batch size | 5, 8 |
| Optimizer | SGD, momentum 0.5 |
| Learning rates | 0.03 for rounds 1–180, 0.003 for 181–200 |
| Rotation LR multiplier | 0.1 |
| Temperature | 2.0 on both paths |
| Distillation weights | F uses 1 and 1. A uses 0 and 0. |
| Training eligibility | Original global training class count strictly greater than 100 |

The launcher uses the upstream dataset code for exponential imbalance and a Dirichlet client split. Dataset ratio and client heterogeneity are independent settings. For example, `--if 50 --alpha 10` selects upstream `IF=0.02` and `alpha_dirichlet=10`. Each process has its own working directory and links `cifar_lt` to the chosen data directory. Prepare the dataset before running concurrent independent jobs.

## Stage boundaries

1. The prefix stage starts with the upstream SSE-C construction, fixes its base and bias, and learns a rotation from the first round. The server averages client rotation parameters by sample count before applying the matrix exponential. The full horizon remains 200 for scheduling. This stage ends after zero-based round 179.
2. The launcher checks the SHA-256 digests for the parent plan, checkpoint and sidecar and links the trusted prefix artifacts into the continuation directory. The runner checks partition identity, model state, client heads and random-number states. Keep the prefix and the original directory layout intact.
3. In round 181, each client refreshes its hard-label cache once. The representation loss uses hard targets through round 200. The auxiliary and private heads use original labels on detached features. The original labels also determine the global class-frequency gate for both distillation terms. The personalized term forms a single distribution from summed logits.
4. Variant A sets both distillation weights to zero. It retains teacher state for audit checks but disables teacher forward passes for these losses. It reuses the prefix and recomputes the label cache. For a paired analysis, compare the incremental runs' first refresh counts and per-client cache digests under `RELABEL_AUDIT_round180.json`.
5. The upstream control starts independently and uses the original fixed classifier and label handling. It has no FedReSP rotation or teacher loss.

## Reporting

Use the complete test set for GM. For PM, the inherited evaluator reads the class support of each client's **test** set. It replaces the corresponding weight rows for absent classes in both evaluation heads with `-1e10`, leaving the biases intact. This uses test-class support at evaluation. Comparisons should state this convention and use it consistently. Training eligibility uses the original global training histogram. Its threshold is separate from the evaluation groups.

Collect the endpoint of each seed separately. A complete three-seed comparison needs three completed runs per variant under identical dataset, imbalance and heterogeneity settings. Avoid combining a single-seed curve with a multi-seed endpoint. `FINAL.json` stores fractions and the metrics command converts them to percentages. A shared prefix is excluded from the round-200 summary.

## Files and failure behavior

- Stage inputs include `plan.json`, `SOURCE_MANIFEST.json`, `IMPLEMENTATION_MANIFEST.json` and a reconstructed `upstream/` tree. Source checks are sensitive to file bytes.
- `data_checks/<run-id>/PARTITION.json` records the sample split and iteration order. These files can be large and should stay outside version control.
- `runs/<run-id>/audit/metrics.csv` contains the rounds executed by that stage. Concatenate prefix and continuation records in round order to obtain a complete FedReSP curve.
- `runs/<run-id>/FINAL.json` records a completed stage. Existing completed stages with matching inputs are reused. An interrupted stage requires a fresh output directory. The supported handoff is at the 180-round boundary.
- Use a trusted, private output directory. The training scripts load locally generated PyTorch and pickle state. A digest checks consistency but cannot establish that an unknown checkpoint is safe.

## Verification scope

The public launcher generalizes the original per-server scripts. It removes host-specific guards and deployment logic, keeps the pinned source and its phase-specific changes, and provides a single CLI. Local checks cover source reconstruction, parameter mapping, offline protocol tests, tensor-level loss and rotation tests, and synthetic partition checks. No fresh 200-round training run is claimed for this release. Hardware and library differences can affect numerical reproducibility.
