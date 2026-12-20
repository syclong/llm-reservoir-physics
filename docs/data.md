# Data dictionary and evidence map

All indices are one-based for reservoir rows/columns and zero-based for decoder layers and generated-token positions. Locations are (column, row). CSV uses UTF-8. Gzip streams contain plain CSV.

| Evidence | Source files | Derived output |
|---|---|---|
| Table 1 and case definitions | reservoir/targets.json, reservoir/decks.csv, prompt.in files | User and rendered prompts |
| Test 1, Fig. 3 | results/proposals.csv, results/flow.csv | windows.csv and ranks |
| Test 2, Figs. 4–5 | results/choices.csv, results/mentions.csv.gz, results/selected_positions.csv | spatial_errors, profiles.csv, spatial_contrasts |
| Test 3, Fig. 6 and Table 2 | results/flow.csv, reservoir/decks.csv | cross_scores.csv and X_isolated |
| Test 3, Fig. 7 | results/mentions.csv.gz, results/edits.csv, results/swaps.csv | layer counts and reversal counts |

The spatial_contrasts entries are keyed by B and C. Each pair of numbers gives the row 5 minus row 6 difference and the mean after target mentions.

## Well histories

Each run has 20 dates. The pressure metric uses I1, I2 and P1 on the 12 dates before day 20 and P1 alone on the eight remaining dates. Bottom-hole pressure is in bar. Rates are in m³/day. The injection rates are q_i1 and q_i2. Producer water cut is 100 × water / (water + oil). Its RMSE uses days 20, 50, 100, 150, 200, 300, 400 and 500, in percentage points. Compute metrics before rounding the displayed values. Reported ranks list water cut first, pressure second.

The 206 labels cover the initial sector, two simulated targets, three complete proposals, 198 window perturbations and two isolated X edits. There are 205 distinct decks because proposal_C and slide_C_04_5 are identical. X is an observation pairing [pressure source, water-cut source]. A, B, C and X are the only study histories. Files with other suffixes describe operations on these histories.

## J-lens

Each of the 2,577 rows in mentions.csv.gz contains one contrast at a selected token site, with 40 numeric columns L0–L39. Use the pair (task, case) to distinguish spatial choices for B and C from free editing on the same histories. A site may have several contrasts. For each layer we use the recorded linear projection of the residual onto the difference of two vocabulary directions. In symbols, the exported score is (w₁ − w₂)ᵀ J h. The archive uses no second RMS normalization after transport. The percentage is the mean of the per-site sigmoid scores multiplied by 100. It measures relative preference within a word pair.

* Probe labels are historical names. pressure = higher − lower, conductance = stronger − weaker, rate = more − less, arrival = earlier − later, action = increase − decrease. Exact IDs are in inference/config.json.
* Spatial readings cover the first 11,520 generated tokens for target B and 6,912 for target C, before the first guard intervention. A row or target anchor indexes the next-token prediction following that mention. The filtered sample removes sites adjacent to explicit comparison words, using eight tokens on either side. The comparison list appears in jlens/align.py.
* selected_positions.csv holds the 22 plotted positions of Fig. 5D and the higher-minus-lower contrast. B1 and B2 here are two excerpts of the same spatial response for B, shown in topic order. C indexes the spatial response for C. These positions illustrate context changes.
* For free edits, I1 and water cut (including WC) are sampled before the first complete edit pattern. Here clean excludes the corresponding two probe token IDs within eight tokens. Action rows are the sites before the first digit of each formal multiplier. Their clean flag is set to one by convention and is never used for filtering.
* In swaps.csv, source means the **recipient** of the intervention. donor supplies the alternate state. A reversal crosses 1.0 in either direction. Exact transfer requires equality to the donor value. The random controls use three seeds per exchange. The same positions recur across layers.

Token-aligned scores can be analyzed independently of the model. They do not contain complete hidden states or the full text needed for arbitrary new interventions.
