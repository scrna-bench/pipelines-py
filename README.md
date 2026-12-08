# Methods in python

Python pipelines for the scRNA pipelines benchmark, one omnibenchmark entrypoint per pipeline:

| entrypoint | script                    | environment(s)                                  |
| ---------- | ------------------------- | ----------------------------------------------- |
| `scanpy`   | `pipelines/run_scanpy.py` | `envs/scanpy`                                   |
| `rapids`   | `pipelines/run_rapids.py` | `envs/rsc-0.13`, `envs/rsc-0.14` (GPU, CUDA 12) |
| `brisc`    | `pipelines/run_brisc.py`  | `envs/brisc` (no Louvain: that column is NA)    |

Shared code lives in `src/`: argument parsing (`arguments.py`, with
[obkit](https://github.com/omnibenchmark/obkit)'s `obkit.cli`), inputs
(`data.py`), the resolution search (`search.py`) and output writers
(`writers.py`).

## Environments

Each `envs/<env>/` is its own [pixi](https://pixi.sh) project (linux-64).
CI (`.github/workflows/containers.yml`) builds each into
`ghcr.io/scrna-bench/pipelines-py:<env>-<sha>`, which the benchmark plan
references. After editing a `pixi.toml`, run `pixi lock` in its folder.
