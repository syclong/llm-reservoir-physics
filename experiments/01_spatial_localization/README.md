# Test 1 · Unconstrained editing

A, B and C share the original 13-column, 9-row, single-layer model. The user message contains the baseline and target pressure and water-cut tables. The model can return KEEP or up to four rectangular changes. PERMX scales both horizontal permeability components. PORO scales porosity.

Read the exact answers in [proposals.csv](../../results/proposals.csv). A retains the original deck. The PERMX edits in B and C overlap on row 5, columns 4 through 6, between injector I1 and producer P1. The larger B proposal also changes cells outside that interval.

For each of the 99 horizontal windows, move a three-cell edit across the original deck and apply a permeability multiplier of 1.8 for the B comparison and 0.5 for C. Rank by increasing RMSE for each metric separately. The intersection ranks 5/99 and 7/99 for water cut and 7/99 for both pressure targets. The same ten coordinates improve both metrics in their respective comparisons. Neighboring windows overlap, so their rankings describe spatial sensitivity.

See `windows.csv` after running the root audit. Complete plans are scored separately in `cross_scores.csv`. In particular the complete B plan improves water cut while increasing pressure RMSE. The window ranking applies only to the isolated edit.
