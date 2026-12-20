# Test 2 · Spatial choice for targets B and C

The manuscript reports one main response per water-cut target (Methods 2.1, Fig. 2C, Results 3.2 and Figs. 4–5). Each question presents both candidate rows. The baseline is A. The prompt contains eight P1 water-cut values for the baseline and eight for the target. No target pressure is given.

| Target | User message template | Candidate rows as presented | Chosen row | Lower-error row |
|---|---|---|---|---|
| B · earlier rise | [B.in](B.in) | 6 then 5 | 5 | 5 |
| C · later rise | [C.in](C.in) | 5 then 6 | 6 | 6 |

Both edits multiply horizontal permeability by 1.8 in columns 4–6 of one row. The question asks the model to compare the day-200 effect and return one row number based on the eight-date water-cut RMSE. The simulations were withheld from the model. Run the [input reconstruction](../../docs/replay.md) to replace the deck slot and verify the original prompt hashes.

## Physical check

The initial day-200 water cut is 4.39%. The edit on row 5 gives 9.23%, while the edit on row 6 gives 3.13%. The eight-date errors for rows 5 and 6 are 5.73 and 7.52 percentage points under B and 9.59 and 8.56 under C. Both simulated edits are reused from the scan in Test 1.

## Evidence behind Figure 5

[choices.csv](../../results/choices.csv) records the two main answers. Both finished naturally and chose the second-listed candidate. The presentation order is preserved in each prompt. This pair alone cannot isolate an order effect. The release covers the two analyzed responses, excluding exploratory runs outside the main analysis.

Select `task=spatial` in the generated profiles table. Layer 35 has 107 target mentions for B and 130 for C. Mean per-mention preferences for “higher” are 67.0% and 28.4%, respectively. Row 4 occurs in the B analysis as a geological reference. Only rows 5 and 6 were available for selection.
