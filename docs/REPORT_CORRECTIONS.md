# Report corrections

Every replacement value comes from a file in this repository. Do not change a number without checking its source.

## Table 7.3 and Table 7.4 (source: `results/swap/grid12.csv`, learning rate 3e-5, seed 0)

Table 7.3: change the dominant encoder to **Vision** for Flowers102→EuroSAT, DTD→Flowers102 and DTD→EuroSAT.
The before, after and forgetting columns need no change.

Table 7.4: regenerate every row from columns `total`, `F_V` (φ_V), `F_L` (φ_L) and `D`. Known differences:

| Pair | Report φ_V / φ_L | Correct φ_V / φ_L |
| --- | --- | --- |
| EuroSAT→Pets | 28.90 / 16.90 | 36.10 / 9.70 |
| EuroSAT→Flowers102 | 17.80 / 7.75 | 25.43 / 0.13 |
| EuroSAT→DTD | 41.20 / 24.70 | 62.38 / 3.53 |
| Flowers102→EuroSAT | 24.10 / 55.80 | 44.58 / 35.33 |

## Table 7.5 (source: `results/confidence/confidence_results.csv`, pair "Pets->EuroSAT (lr 3e-5)")

| Condition | Accuracy | ECE | Wrong among predictions above 0.9 | Predictions above 0.9 (of 2,000) |
| --- | --- | --- | --- | --- |
| A_pp | 86.05 | 0.0239 | 2.95% | 1,288 |
| A_pf | 43.85 | 0.1723 | none above 0.9 | 0 |
| A_fp | 69.30 | 0.0416 | 6.51% | 645 |
| A_ff | 32.30 | 0.1317 | none above 0.9 | 0 |

These are the Kaggle run (forgetting 53.75). Tables 7.3 and 7.4 use the laptop run (54.65). Say so under the table.

## Text that must change with them

- **Abstract, Table 7.5 discussion, Conclusion ("Fourth, ...").** Remove the 2.1% → 27.9% claim and the claim that
  this model becomes more overconfident. Mean confidence falls from 0.878 to 0.195 while accuracy is 32.3%, so it is
  underconfident and worse calibrated. At learning rate 1e-5, Pets→Flowers102 does become more overconfident:
  2.95% → 6.38% wrong among predictions above 0.9.
- **"Operational definition of hallucination".** Pets→EuroSAT at 3e-5 does not show it. Use Pets→Flowers102 or drop it.
- **Reliability diagram caption (Figure 7.2).** Regenerate or re-describe it from `results/swap/predictions.csv`.
- **Labels.** Restoring the vision encoder gives A_pf. Restoring the text encoder gives A_fp.
- **Source-domain pattern (after Table 7.4, Conclusion "Second, ...").** EuroSAT as old domain: vision 3 of 3. Pets: language
  3 of 3. Flowers102 and DTD: mixed. State the causal explanation as a hypothesis.
- **Gap signal (7.3.4, Conclusion "Third, ...").** 10 of 12 uses the median of the same 12 pairs as cutoff. By sign it is
  6 of 12, because Gap_V − Gap_L is positive for every pair. A symmetric score cannot exceed 10 of 12 here.
- **Future work, freezing the predicted encoder.** The diagnostic-decisions study tested acting on the split: signed rule 24.89
  utility points, always damping text 25.10. Describe it as tested, not only planned.
