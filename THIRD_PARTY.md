# Third-party sources

## FedReLa

The experiments build on [FedReLa](https://github.com/guangzhengh/FedReLa/tree/20a58bd75f48b3243f80adb35537b5b4ba252773)
by Guangzheng Hu. The [MIT notice](licenses/FedReLa.txt) is reproduced
verbatim. Retain it with copies or substantial portions of the software.
The release includes changes to two files and a list of SHA-256 digests.
The upstream source tree is obtained separately.

### Reconstructing the source trees

The preparation functions use only the Python standard library. Run them
from the repository root with a fresh destination for each tree.

```python
from pathlib import Path
from fedresp.upstream import fetch, materialize

base = Path("build")
source = fetch(base / "FedReLa")
for phase in ("baseline", "prefix", "continuation"):
    materialize(source, base / phase / "upstream", phase)
```

For offline preparation, replace the `fetch` line with the path to a
pristine checkout of commit `20a58bd75f48b3243f80adb35537b5b4ba252773`.
Use `core.autocrlf=false` when checking out the files. The upstream tree
contains a mix of LF and CRLF line endings. A recompressed GitHub archive
can have a different digest. In that case, use the exact checkout and
retain all file checks. Neither function imports or executes training code.

| Phase | Changes relative to the pinned source |
| --- | --- |
| `baseline` | All 25 upstream files are unchanged. |
| `prefix` | `util/update_baseline.py` supports a separate rotation learning rate. |
| `continuation` | `util/FedReLa.py` and `util/update_baseline.py` add hard-label caching, original-label supervision for client heads, and selective distillation. |

Each file in [patches](patches/) contains edits indexed by upstream path.
The zero-based `start` refers to a line in the original file. Each edit
replaces `delete` lines with the list of lines in `insert`. All 25 input
files and the reconstructed changes are checked against the digests in
[fedresp/upstream.py](fedresp/upstream.py) before writing.

## Method and data credits

- The pinned FedReLa README credits [FedLoGe](https://github.com/ZackZikaiXiao/FedLoGe)
  for the underlying framework. See [Joint Local and Generic Federated Learning
  under Long-tailed Data](https://openreview.net/forum?id=V3j5d0GQgH).
  No standalone FedLoGe distribution is included.
- The classifier rotation follows the orthogonal parameterization described
  in [RBL](https://proceedings.mlr.press/v202/peifeng23a.html). The implementation
  retains the SSE-C base and bias and omits test-time logit adjustment.
- [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html)
  are obtained separately. The repository does not include dataset files.
