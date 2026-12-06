<div align="center">

# Measuring Harness-Induced Belief Divergence in Multi-Step LLM Agents

<p align="center">
  <a href="https://arxiv.org/abs/2607.04528"><img src="https://img.shields.io/badge/arXiv-2607.04528-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT license"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg" alt="Python 3.11+"></a>
</p>

<p align="center">
  <a href="#-motivation"><b>Motivation</b></a> &nbsp;·&nbsp;
  <a href="#-method-overview"><b>Method Overview</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-results"><b>Reproducing Results</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

Code release for the paper:

> **Measuring Harness-Induced Belief Divergence in Multi-Step LLM Agents**<br>
> Haiwen Yi and Xinyuan Song, 2026

This repository studies how the execution harness around a fixed LLM changes the model's belief trajectory. The same task and same base model can produce different risk estimates, failure modes, and action preferences when the harness changes what the model observes, blocks, repairs, verifies, or logs.

## 📌 At A Glance

| Artifact review question | Entry point |
| :-- | :-- |
| **Research question** | How much can the execution harness around a fixed LLM change its belief trajectory and downstream actions? |
| **Core method** | HIBench varies observations, blocking, repair, verification, and logging while holding the base task and model fixed. |
| **Included artifacts** | Harness variants, belief-divergence metrics, benchmark adapters, long-horizon studies, and plotting scripts. |
| **Fast validation** | `python -m pytest tests/test_smoke.py` |
| **Paper-scale reproduction** | `python scripts/phase1_main.py --out logs/phase1_main` and the benchmark scripts. |

## 💡 Motivation

<p align="center">
  <img src="figures/intuition.png" width="900" alt="Same task and same LLM, different harness, different belief">
</p>

<div align="center">

<sub>Download: [SVG — selectable text](figures/intuition.svg) · [PDF — selectable text](figures/intuition.pdf) · [PNG](figures/intuition.png)</sub><br>
<sub>The PDF and SVG use selectable vector text; the PNG above is a compatibility preview. The original artwork and layout are preserved.</sub>

</div>

The core phenomenon is simple: **same task + same LLM -> different harness -> different belief**. In the analogy above, the steak is unchanged, but the tool interface changes the agent's belief about its taste.


## 🧩 Method Overview

<p align="center">
  <img src="figures/main_process.png" width="1100" alt="Harness-conditioned recursive belief forecasts, divergence measurement, and BIWM evidence preparation and alignment">
</p>

<div align="center">

<sub>Download: [SVG — selectable text](figures/main_process.svg) · [PDF — selectable text](figures/main_process.pdf) · [PNG](figures/main_process.png)</sub><br>
<sub>The PDF and SVG use selectable vector text; the PNG above is a compatibility preview. The original artwork and layout are preserved.</sub>

</div>

The fixed LLM recursively forecasts reports from a harness-visible record. BIWM evidence preparation exposes missing evidence, while cross-view alignment aggregates the resulting reports.


## ✨ Key Contributions

- **Six harness variants**, from raw execution to structured, risk-gated, repair-heavy, verification-selective, and cost-aware interfaces.
- **Belief-state logging** with a canonical JSON schema for progress, risk, recoverability, failure mode, constraints, and next action.
- **BIWM modules** for canonical belief alignment, blocked-action logging, unrolled repairs, verification masks, shadow execution, and cross-harness alignment.
- **Phase 1 experiments** over HIBench-Code toy tasks and horizons `K={1,3,5,8}`.
- **Supplementary adapters** for Terminal-Bench and SWE-bench Verified style evaluations.

## 📁 Repository Structure

```text
.
|-- core/
|-- harnesses/
|-- biwm/
|-- benchmark/
|-- scripts/
|-- analysis/
|-- figures/
|-- tests/
|-- requirements.txt
`-- README.md
```

## 💻 Installation

The scripts import this codebase under the `skeleton.*` namespace. The most direct setup is to clone the repository into a local folder named `skeleton`:

```bash
git clone git@github.com:Hik289/Harness-induce-bias.git skeleton
cd skeleton

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you keep a different folder name, expose a `skeleton` package alias from the parent directory before running scripts.

## 🔧 Configuration

Set credentials via environment variables. The client uses any OpenAI-compatible chat-completions endpoint. Do not hardcode API keys in source files or experiment logs.

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="<your-api-key>"
export OPENAI_MODEL="gpt-5.4-mini"
```

## 🚀 Quick Start

Run local checks that do not require an LLM call:

```bash
python -m pytest tests/test_smoke.py
```

Run a small H0 end-to-end smoke test:

```bash
python scripts/anchor2_h0_endtoend.py --n-tasks 1 --seed 42 --out logs/anchor2_h0_smoke
```

## 🧪 Reproducing Results

Full Phase 1 run:

```bash
python scripts/phase1_main.py --out logs/phase1_main
```

Recompute the main table:

```bash
python analysis/phase1_table1.py --log-dir logs/phase1_main
```

Long-horizon run:

```bash
python scripts/long_horizon_K20.py --output logs/long_horizon_K20
```

Supplementary benchmark adapters:

```bash
python scripts/g2_terminal_bench.py
python scripts/swebench_subset.py
```

The current main figures are the PNG/PDF assets linked above. The retained plotting scripts generate earlier designs and analytic plots:

```bash
python figures/make_fig1.py
python figures/make_intuition.py
python figures/make_long_horizon.py
python figures/make_figures.py
```

## 📏 Metric: D_belief

Full specification: [analysis/METRICS_SPEC.md](analysis/METRICS_SPEC.md)

| Component | Weight | Description |
| :-: | :-: | :-- |
| `D_cat` | 0.15 | Ordinal distance on progress, risk, and recoverability |
| `D_fail` | 0.20 | Failure-mode label mismatch |
| `D_set` | 0.35 | Jaccard distance on constraint sets |
| `D_num` | 0.20 | Normalized L1 distance on numeric predictions |
| `D_act` | 0.10 | Next-action recommendation mismatch |

## 📦 Artifact Notes

Reproduction notes are in [docs/ARTIFACT.md](docs/ARTIFACT.md): environment files, smoke checks, data boundaries, and paper-scale entry points.

## 🔁 Reproducibility Notes

- **Release.** Source code, configuration files, and runnable entry points are tracked here.
- **Runs.** Start with the smoke or quick-start commands before full grids; record commit hash, Python version, model/backend identifiers, seeds, and command-line arguments.
- **Data.** Large datasets, benchmark downloads, generated outputs, and API keys are not tracked. Use the data/configuration notes above to recreate or point to local copies.
- **Reporting.** Keep raw run folders fixed for paper-scale runs and regenerate tables or figures from logged artifacts with the listed scripts.

## 📝 Citation

```bibtex
@misc{yi2026measuringharnessinducedbeliefdivergence,
  title         = {Measuring Harness-Induced Belief Divergence in Multi-Step LLM Agents},
  author        = {Haiwen Yi and Xinyuan Song},
  year          = {2026},
  eprint        = {2607.04528},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2607.04528}
}
```

## 📜 License

MIT License.
