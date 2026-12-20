# Test 3 · Crossed production histories

Use the existing free B and C proposals plus a new proposal for X. Keep the geology and well controls fixed in the prompts. B and X share 44 pressures. C and X share eight water-cut targets. Do not give the model the target-generation parameters or the selected interval.

## Distinguish three comparisons

1. Compare proposals on their shared cells (row 5, columns 4–6). B uses PERMX ×1.8 and PORO ×0.6. C uses PERMX ×0.5. X leaves local permeability unchanged and increases porosity over rows 4–6 and columns 4–8 by a factor of 1.6. The complete X plan also edits permeability elsewhere.
2. Compare the local outcomes and two isolated components of plan X. The names `split_X_100` and `split_X_010` identify the porosity change alone and the left-side permeability increase alone. Pressure RMSE pools all 44 pressure points.
3. Score each **complete** proposal against each target. Use `cross_scores.csv` for all 12 target/plan combinations including the initial model. In B versus X, compare water-cut error. In X versus C, compare pressure error. Keep these criteria separate.

## Internal measurements

Use `profiles.csv` to inspect pre-edit mentions of I1 and water cut at layer 31. The seven final instructions appear in [edits.csv](../../results/edits.csv). All seven pre-digit contrast signs agree with the written direction at each layer from 29 to 39. Agreement concerns the model's own instruction, not an independent test of physical correctness.

The state-replacement test uses three earlier generation sites, distinct from the seven final instructions. Sites 0 and 1 are from **the same B generation**, with original values 0.2 and 2.0. Site 2 comes from C, value 0.5. There are four directed exchanges at each of four layers. The 16 full replacements, 16 lens-visible replacements, 16 physical-pair projections and 48 norm-matched random controls are recorded separately in [swaps.csv](../../results/swaps.csv). Full replacements produce seven reversals, four with exact donor values. The finding concerns the local multiplier after the coordinates and property have already been specified.
