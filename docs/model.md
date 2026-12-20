# Model and intervention replay

## Archived evidence

The offline program reads exported scores. It does not generate new model responses. The released alignment code was checked on the original token records against the exported site table. Full raw generations and attention caches remain outside this release.

## Optional live run

Use a machine with BF16 GPU support, sufficient host memory and disk, and a compatible CUDA or ROCm build of PyTorch. The release includes an adaptation of the study's text-only loader, sharded embedding lookup and repetition guard. It uses the Transformers Qwen4 MoE text implementation. Hardware-specific graph optimizations are omitted. This portable entry point has not been validated end to end on a fresh 35B model run.

Obtain the [checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) and [English lens](https://huggingface.co/KonoeIntelligence/jlens/tree/461306e2a0c9feafca1e2317d6b0e06623f64c52/qwen4-35b-a3b/en) separately. The model directory needs config.json, tokenizer-compat/tokenizer.json, the index and its 33 weight files. The lens file is qwen4_35b_a3b_jacobian_lens_n668.pt. Its SHA-256 and the revisions are recorded in inference/config.json. Follow [replay.md](replay.md) to create build/.

~~~sh
python -m pip install -r inference/requirements.txt
python -B -m inference.generate --model /model --lens /lens.pt --bundle build --case B --out runs/B
python -B -m inference.generate --model /model --lens /lens.pt --bundle build --case C --out runs/C
python -B -m jlens.align runs/B /model/tokenizer-compat/tokenizer.json runs/B-mentions.csv
~~~

The default task is edit (A, B, C or X). Use the following commands for the two Test 2 prompts. The same B and C history names apply to both tasks. Keep their output folders separate.

~~~sh
python -B -m inference.generate --model /model --lens /lens.pt --bundle build --task spatial --case B --out runs/spatial/B
python -B -m inference.generate --model /model --lens /lens.pt --bundle build --task spatial --case C --out runs/spatial/C
~~~

Each output directory must be new. The default budget is the model window. Use --max-tokens for a short smoke test. A truncated response cannot be scored as a formal submission. The sustained-loop rule was active for spatial B. Both reported responses finished without forced closure. Hardware and decoding differences can affect fresh runs.

Each generation saves answer.json, a private local token log and pre-token scores.f32 in little-endian (position, layer, contrast) order. A run directory can contain reconstructible reasoning text. Keep it outside version control.

## Local interventions

~~~sh
python -B -m interventions.replay --model /model --lens /lens.pt --bundle build --runs runs --out runs/patches
~~~

The script checks the generated prefixes against interventions/design.json before using archived token positions. It reconstructs clean contexts, checks clean multiplier outputs, exchanges the state after the last PERMX token and follows the space token with greedy number decoding. It stops if the recorded contexts cannot be reproduced. Do not patch an unrelated token at the same absolute index.

For a source i, donor j and layer L, the three random seeds are 17321 + 1000L + 100i + 10j + k, for k = 0, 1, 2. The lens-visible projection uses the Jacobian row space. The physical projection uses 16 word pairs. Compare predictions.csv to results/swaps.csv by layer, source, donor and mode. Multipliers in this test refer to the local intermediate plans, distinct from the formal submissions.
