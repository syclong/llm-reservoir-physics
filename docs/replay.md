# Rebuild the sector and run the simulator

The offline audit needs no external files. To recover the actual prompts and decks, obtain [BASE.DATA](https://github.com/syclong/llm-reservoir-engineering-benchmarks/blob/main/experiments/03-development-planning/inputs/BASE.DATA) from the earlier benchmark under its source terms. Save the raw file outside this repository. The expected LF-normalized Git blob ID is `f5de8a84827ed456a476ab55afe3187eed067996`.

Run these commands from the project root. Use an output directory that does not exist yet.

~~~sh
python -B -m reservoir.rebuild /path/to/BASE.DATA --out build
~~~

The program takes columns 17–29 and rows 40–48 of the earlier 60 × 50 deck, corresponding to original SPE10 layer 3. It reconstructs PERMX, PORO, the horizontal copy and the KZ.INC include. It checks SHA-256 for each deck, include, user message and rendered model prompt.

- build/prompts/edit/ contains A, B, C and X. The two messages in build/prompts/spatial/ are B and C for Test 2. Use these as user messages with a different model. Reapply that model's own chat template.
- build/rendered/edit/ and build/rendered/spatial/ contain the corresponding text after applying the study's xhigh conversation wrapper. Avoid adding the wrapper twice.
- build/opm/ contains each case directory. To inspect just one, run `flow RUN.DATA --solver-max-time-step-in-days=0.5` there with OMP_NUM_THREADS set to 1. Use a separate fresh build for batch execution.

## Optional full simulation

Install OPM Flow in your environment. The archive used 2026.04. With the flow executable on PATH, run:

~~~sh
python -m pip install -r requirements.txt
python -B -m reservoir.run_flow build/opm new_series.csv
python -B reproduce.py --flow new_series.csv --out audit_new
~~~

To extract an existing set of RUN.ESMRY files, pass `--reuse` to reservoir.run_flow with a fresh CSV destination. The program checks input hashes, samples report dates, validates rates and reuses identical decks. The audit accepts a CSV with exactly the archived run names and report dates. Compare numerical values across OPM builds, as binary summaries may vary. Model-side results still refer to the original answers.
