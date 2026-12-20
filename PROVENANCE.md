# Provenance and reuse

This repository accompanies *Subsurface Model Programming: How a Language Model Relates Reservoir Heterogeneity to Well Responses* by Yanchen Song. No license has been specified for the original code, prompts or derived records in this repository. Please contact the author about reuse.

- [Earlier benchmark repository](https://github.com/syclong/llm-reservoir-engineering-benchmarks) and [SPE10 data and software notes](https://github.com/syclong/llm-reservoir-engineering-benchmarks/blob/main/experiments/03-development-planning/docs/data-and-software.md). The original model arrays are obtained separately. Follow those notices for the source data.
- M. A. Christie and M. J. Blunt, [Tenth SPE Comparative Solution Project](https://doi.org/10.2118/72469-PA). The sector uses the revised Model 2 properties in the preceding study.
- [OPM Flow](https://doi.org/10.1016/j.camwa.2020.05.014), archived build 2026.04. No simulator binary or container image is distributed.
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Konoe English Jacobian lens](https://huggingface.co/KonoeIntelligence/jlens) and [Jacobian lens method](https://github.com/anthropics/jacobian-lens). All third-party assets retain their source terms. No checkpoints or tokenizer files are bundled.

The repository separates exact input reconstruction and analysis of archived numerical records from optional simulator and model reruns. The code to recalculate metrics uses the full-precision archived rates and pressures. The manuscript and figures are maintained separately.
