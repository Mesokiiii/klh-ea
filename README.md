# Acyclic Updates for Stable State Reuse in Looped Transformers

Code, raw RTX 5090 benchmark outputs, and figure scripts for "Acyclic Updates for Stable State Reuse in Looped Transformers" (Andrey Gruzdev, Tver State Technical University, 2026).

This repository holds the implementations of Kraus-Loewner-Hasse Effect Algebras (KLH-EA), Dual-Stream Hybrid-KLH, and matched NoPE Looped Transformer baselines across seven experiment suites. The suites test state retention at high loop counts, arrival-time freezing, aged counterfactual swaps, group automata (S3, S4, A5, S5), bounded Dyck-2 stacks, directed cyclic graphs, 2D cyclic mazes, in-context minimal Mealy machines (8-row and 32-row tables), multi-hop reasoning, 3-seed state noise, and chunked two-hop max-min profiling.

## Repository layout

```text
.
|-- experiments/       Training and evaluation suites (suite1 through suite6b)
|-- figures/           TikZ source for Figure 1 and plotting script for Figures 2-6
|-- results/           Raw JSON outputs and execution logs from the RTX 5090 runs
|   `-- raw_logs/      Stdout logs for the 32-row warmup and dual-stream diagnostics
|-- tests/             CPU smoke tests (tests/smoke_test.py)
`-- requirements.txt   Python dependencies
```

## Setup

Install the Python dependencies into a Python 3 environment with PyTorch:

```bash
pip install -r requirements.txt
```

All paper runs used a single NVIDIA GeForce RTX 5090 (31.8 GB VRAM) with PyTorch 2.14.1+cu132 and CUDA 13.2. Full training runs expect a CUDA GPU for practical runtime; `tests/smoke_test.py` and `figures/make_figures.py` run on CPU.

## Reproducing benchmarks

Run any suite from the repository root (or any directory). Each script writes its JSON output into `results/`:

```bash
python experiments/suite1_s3_ablations.py
python experiments/suite2_boundaries.py
python experiments/suite3_s3_and_ic_mealy.py
python experiments/suite4_groups_graphs_noise.py
python experiments/suite5_hybrid_and_s5.py
python experiments/suite6a_dualstream_8row.py
python experiments/suite6b_dualstream_32row.py
```

| Script | Output JSON (`results/`) | Paper tables and figures | Contents |
| --- | --- | --- | --- |
| `experiments/suite1_s3_ablations.py` | `klh_5090_results.json` | Table 4 (Recall-CNN maze), Fig. 4a, Table A1 | S3 800-step component ablations, 2D maze, R > N, parametric 2-hop, profiling |
| `experiments/suite2_boundaries.py` | `klh_5090_boundaries.json` | Table 4 (KLH mazes), Table 5, Fig. 2b, Fig. 4b, Fig. 6, Table A1 | Parametric 2-hop (V1-V3), S3 R=2000 and m in {4,8,12}, 2D maze 15x15, Chunk-32 profiling |
| `experiments/suite3_s3_and_ic_mealy.py` | `klh_5090_round3_iclr.json` | Table 1, Table 4 (single-stream IC Mealy), Fig. 2a, Fig. 2b, Table A1 | S3 vs. L=2 Pre-LN baselines, unified IC Mealy (H=32), parameter/mask/freeze/swap checks |
| `experiments/suite4_groups_graphs_noise.py` | `klh_5090_round4_stress.json` | Table 1 (SampledPrefix, RandomExit), Table 2 (S4, A5, Dyck-2), Table 4 (cyclic graphs, IC multi-hop), Fig. 2, Fig. 4b, Fig. 5b, Table A1 | Jitter-8 and sampled-prefix S3 controls, S4, A5, Dyck-2, cyclic shortest-path graphs, 3-seed S3 noise, IC multi-hop |
| `experiments/suite5_hybrid_and_s5.py` | `klh_5090_round5_boss.json` | Table 2 (S5), Table 3 (8-row vs. L=2), Fig. 2b, Table A1 | Hybrid-KLH vs. L=2 on 8-row IC Mealy (H <= 8 -> 32), S5 (120 states) |
| `experiments/suite6a_dualstream_8row.py` | `klh_5090_round6_audit.json` | Table 3 (8-row matched d=128), Fig. 3a, Fig. 5a, Table A1 | Dual-stream 8-row control (H -> 64), no-warmup 32-row collapse diagnostic, invariance checks |
| `experiments/suite6b_dualstream_32row.py` | `klh_5090_round6_audit2_hard.json` | Table 3 (32-row matched d=256), Fig. 3b, Fig. 3c, Fig. 4b, Table A1 | Dual-stream 32-row control (|Q|=8, |Sigma|=4, H -> 64, 150-step warmup) |

The logs in `results/raw_logs/` record stdout from Suite 6A (`suite6a_8row_and_32row_nowarmup.log`), the 32-row warmup/capacity diagnostic plotted in Figure 5a (`suite6_warmup_capacity_diag.log`), and the 32-row curriculum stages plotted in Figure 3c (`suite6b_32row_matched.log`).

## Figures and smoke tests

Regenerate Figures 2 through 6 into `figures/out/` from the saved JSON files:

```bash
python figures/make_figures.py
```

Figure 1 compiles from `figures/fig1_architecture.tex` (pre-built PDF in `figures/out/fig1_architecture.pdf`).

Run the CPU smoke test suite (checks compilation, clean module imports, forward passes and [0, I] PSD bounds for all model classes, and JSON result schemas):

```bash
python tests/smoke_test.py
```

## Note on raw JSON key naming

In `results/klh_5090_round4_stress.json` (under `stress_0_zhou_baselines_tau`), `Baseline_L2_PonderLM_RandEx` corresponds to `Baseline_L2_RandomExit` (the uniform Jitter-8 random-exit baseline without learned halting) in Table 1 and Figure 2a.

## Citation

```bibtex
@article{gruzdev2026acyclic,
  title   = {Acyclic Updates for Stable State Reuse in Looped Transformers},
  author  = {Gruzdev, Andrey},
  journal = {Preprint},
  year    = {2026}
}
```
