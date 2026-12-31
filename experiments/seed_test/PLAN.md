# ViT-B/32 seed and calibration plan

On Kaggle T4, pilot MNIST → StanfordCars at training seeds 1 and 2 and Pets → EuroSAT at seed 0. Check image IDs, steps, batch size and all four swap measurements before continuing. Count successful pilots once.

Repeat the exact 288 confirm rows for each new seed. Retrain both stages, keeping seed 0 for image selection and order, cap 2,000, batch 64, one epoch per stage, AdamW, mixed precision and learning rates 1e-5 then 3e-5. Stop on OOM. Fixed order and deterministic transforms may yield identical outcomes.

Match each run to seed 0 by ordered pair and cap. Report mean signed and absolute changes in total, vision and language forgetting in percentage points. Keep the 220 known rows fixed. Apply the original scoring and bootstrap per seed with 36 references and 252 predictions. Report profile versus IIMM MAE and both verdicts, including negative results.

Separately train all 12 directed pairs among Pets, Flowers, EuroSAT and DTD at seed 0 with the same settings. On the old test split compute top-label ECE as the sample-weighted absolute accuracy–confidence gap across 15 equal-width bins on [0,1], left-inclusive with 1 in the last bin. Report pp, pf, fp and ff (image then text, p before stage two and f after), and mean changes from pp. Save all rows and flag incomplete coverage.

## Follow-up on training order

The first 576 repetitions establish Kaggle repeatability with fixed batches. To test sensitivity to batch order, rerun the 288 ViT-B/32 confirmation pairs at seeds 1 and 2. Keep the original seed 0 rows as the baseline. Select the same training images with data seed 0, then apply a seeded permutation to the selected indices in **both** training stages. Preserve test IDs and order, preprocessing, batch size 64, one epoch per stage, AdamW, mixed precision and learning rates 1e-5 then 3e-5. Leave the calibration experiment and original CSVs untouched.

Pilot MNIST → StanfordCars once per seed. Check that both stages keep the original image sets and have three distinct orders across the baseline and both seeds. Compare test IDs with the fixed-order export. Require each pilot to differ from seed 0 on at least one of the four swap accuracies or total, vision or language forgetting. Also check the two pilots differ from each other. Stop and report any failed check before launching another pair.

If the pilot passes, include it once per seed and finish the other 287 pairs per seed. Save the 576 new rows in `shuffled_runs.csv`, with order hashes, test IDs and matched changes from seed 0. Report signed and absolute changes in total, vision and language forgetting by seed. Keep the 220 known rows fixed and use the same 36 references, 252 predictions, bootstrap and verdict rules per seed. Report both outcomes even if performance drops. Treat this as a sensitivity analysis of training order on the same datasets.
