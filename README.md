# Subsurface Model Programming

**How a Language Model Relates Reservoir Heterogeneity to Well Responses**

Yanchen Song · Research companion

Can a language model use a text description of the rock and the well history to decide **where to change permeability** and **whether to raise or lower it**? This repository contains four histories from a heterogeneous SPE10 waterflood, the prompts and recorded decisions, and code to check the physical and model-side evidence.

## Start here

Run from this directory with Python 3.11 or newer. The default analysis uses only the standard library. No GPU, network, model or simulator is required.

~~~sh
python -B reproduce.py --out audit
python -B -m unittest discover -s tests -v
~~~

Use a new output directory or omit `--out` to print the report only. The command verifies the data checksums and computes `audit.json`, `windows.csv`, `profiles.csv` and `cross_scores.csv`. Numeric replay takes the archived proposals and simulation results as its starting point.

| Question | Evidence | Expected check |
|---|---|---|
| [1. Which cells did the model select?](experiments/01_spatial_localization/README.md) | Two proposals and 198 local simulations | The overlap ranks 5th and 7th by water-cut error among 99 windows |
| [2. Which row is preferable for a given water-cut target?](experiments/02_spatial_counterfactual/README.md) | One main response for B and one for C, each comparing rows 5 and 6 | The two naturally completed responses choose row 5 for B and row 6 for C |
| [3. How does the adjustment change with the observations?](experiments/03_production_counterfactual/README.md) | Complete plans, isolated edits, numerical readouts and state replacements | 7 of 16 full replacements reverse direction, 0 of 48 random controls do |

## Four histories

| Case | Bottom-hole pressures | Producer water cut | Use |
|---|---|---|---|
| [A](reservoir/A/prompt.in) | Baseline | Baseline | No mismatch |
| [B](reservoir/B/prompt.in) | B | Earlier rise | Pressure and water cut from one perturbed sector |
| [C](reservoir/C/prompt.in) | C | Later rise | Pressure and water cut from the opposite perturbation |
| [X](reservoir/X/prompt.in) | B | C | Crossed observations, no fourth target simulation |

There are **four histories and six distinct prompts**. The [prompt manifest](inference/prompts.csv) distinguishes the task from the history label.

| Manuscript | Prompt task | Cases | Output |
|---|---|---|---|
| Test 1 · Section 3.1 | edit | A, B, C | KEEP or rectangular edits |
| Test 2 · Section 3.2 | spatial | B, C | One row per water-cut target |
| Test 3 · Section 3.3 | edit | B, X, C | Reuse B and C from Test 1 and add one proposal for X |

The model sees the original geology in every case. Test 2 supplies **only water cut** and uses B and C. Test 3 reuses the unconstrained B and C answers from Test 1 and adds X. The shared interval was identified after submission. Only the local simulator comparison constrains edits to those cells.

## Rebuild or extend

1. [Rebuild prompts and simulator inputs](docs/replay.md) using the original SPE10 source from the [preceding study](https://github.com/syclong/llm-reservoir-engineering-benchmarks). Feed the reconstructed user prompt to another model or use the exact rendered version with the original tokenizer. Keep evaluation data separate.
2. [Run inference and state replacement](docs/model.md) using local weights. These optional programs require a suitable GPU and an environment for Qwen4. Live outputs may depend on the hardware and kernels.
3. [Inspect the data dictionary](docs/data.md) for the measurement units, indexing conventions and denominators used in the paper.

The package includes selected numerical J-lens measurements indexed by token position. It excludes model weights, complete generated reasoning, device configurations and activation caches. [Provenance and reuse](PROVENANCE.md) · [Citation metadata](CITATION.cff)
