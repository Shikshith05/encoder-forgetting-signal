# A Pre-Fine-Tuning Signal for Encoder-Level Forgetting Asymmetry in Vision-Language Continual Learning

PES University Capstone PW26_VK_06.

| Part | Owner |
|---|---|
| A Signal | Kishan Kabadi S |
| B Fine-tuning | Shreyas K M |
| C Swap + Shapley | Shikshith V |
| D Confidence (ECE) | Mythri S |

Shreyas's Part B is ready in [the self-contained Kaggle/Colab notebook](notebooks/B_finetune_Shreyas.ipynb).
On Kaggle, import it, select a GPU, enable Internet, and use **Save Version → Save & Run All**.
Follow the [Kaggle steps through result verification and GitHub handoff](docs/KAGGLE_PART_B.md).
On Colab, select a GPU and run its cells; Drive is optional. The notebook
embeds all required Part B code and saves the four
named checkpoints, measured training times, all four test accuracies and reproducible
data manifests to `OUTPUT_DIR`. Download the artifact archive before ending a local
Colab runtime. Kaggle writes `part_b_artifacts.zip` under `/kaggle/working` for the
saved version's Output tab. See [the implementation notes](docs/SHREYAS_PART_B.md).

For a local CUDA environment:

```bash
pip install -r requirements.txt
python scripts/run_finetune.py --out-dir checkpoints/quickgelu --fallback
```

The optional fallback adds a matched EuroSAT pair at lr 3e-5 only if base Pets
forgetting is below 1 percentage point. Base results are retained.

[Verified Kaggle results](results/finetune/kaggle_quickgelu/README.md) record four
base runs plus the triggered two-run sensitivity check on one Tesla T4. Base
Pets→EuroSAT forgetting was 0.70 percentage points; the exploratory lr-3e-5 run
increased it to 53.75 points while reducing target accuracy. Report the protocols
separately. Part C now uses the shared QuickGELU-corrected loader for these checkpoints.

The latest output is the single current result record. All six local checkpoints
have passed binary checksum, model-shape and frozen-weight verification. Latest
training time is **143.29 seconds** across six runs; evaluations add **260.26 seconds**.
To verify the local checkpoint folder without a GPU or dataset downloads:

```bash
python scripts/verify_finetune_checkpoints.py checkpoints --report results/finetune/kaggle_quickgelu/checkpoint_verification.json
```

`checkpoints/` holds the six model files, their JSON sidecars and the CSV/protocol/
environment/baseline/forgetting metadata required for verification and reuse. Keep
the two sensitivity models under `checkpoints/sensitivity_lr3e-5/`. All local
contents are ignored by Git except `.gitkeep`; only the small current result and
verification reports under `results/finetune/kaggle_quickgelu/` are committed.

After changing shared source, rebuild the embedded notebook with
`python scripts/build_finetune_notebook.py`. Validate with
`python -m pytest -q`; Part B tests run on CPU without downloading datasets/weights.

See the [new research experiment](experiments/encoder_specific_signal_methods/README.md) for the protocol, code, and findings.

[Four-dataset encoder study](experiments/encoder_signal_next/README.md)
[Post-training reserve diagnostic](experiments/encoder_reserve_next/README.md)
[Larger-reserve follow-up](experiments/encoder_reserve_large/README.md)

[Encoder-specific checkpoint release under a forgetting budget](experiments/encoder_release_gate/README.md)

[Label-efficient encoder attribution audit](experiments/disagreement_audit/README.md)

[Sequential encoder dominance audit](experiments/sequential_encoder_audit/README.md)

[Audit meaningful encoder dominance within a user-set tolerance](experiments/practical_encoder_audit/README.md)

## CLIP Retention Lab

[Run the end-to-end project, understand the preservation method, and reproduce the benchmark](docs/CLIP_RETENTION_LAB.md).

[Can the encoder diagnostic improve update selection? Benchmark, manuscript, and randomized study](experiments/diagnostic_decisions/README.md).
