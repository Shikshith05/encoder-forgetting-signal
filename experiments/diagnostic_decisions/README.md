# CLIP update selection study

This package separates a completed automated benchmark from a prospective randomized participant study. The [manuscript draft](manuscript.md) reports the negative primary benchmark result. The [benchmark protocol](prereg.md) and [human protocol](human_protocol.md) were committed before the new held-out outcomes were scored. The human experiment is ready for institutional review and has no participant results.

## Reproduce the benchmark

Install `retention-requirements.txt`. Use the pinned OpenAI CLIP weights and four data files or folders from the [retention benchmark](../boundary_preserving_adaptation/README.md). Add `stl-train.parquet`, `stl-test.parquet`, `svhn-train.parquet`, and `svhn-test.parquet` from the named mirrors from the [earlier STL-10 study](../encoder_reserve_next/README.md) and [SVHN study](../encoder_release_gate/README.md). The grids reuse only the loader and archive, while the protocol excludes their previously sampled rows.

```sh
python -m experiments.diagnostic_decisions.grid --data .run/data --weights /path/to/open_clip_model.safetensors --output .run/evaluation --device mps
python -m experiments.diagnostic_decisions.evaluate .run/evaluation .run/evaluation/analysis.json
python -m experiments.diagnostic_decisions.exploratory .run/evaluation
MPLBACKEND=Agg python -m experiments.diagnostic_decisions.figure .run/evaluation/analysis.json .run/decision-results.svg
```

On other platforms select `cpu` or `cuda`. Benchmarked adapter fitting uses CPU, with PyTorch 2.15.0 and OpenCLIP 4.2.2 for the backbone. Raw calibration and test case scores remain local. The [aggregate result and figure](../../results/diagnostic-decisions/) contain no participant data or answer key.

## Dry-run the participant study

```sh
python -m experiments.diagnostic_decisions.bank .run/evaluation .run/study-bank
python -m streamlit run experiments/diagnostic_decisions/study_app.py --server.address 127.0.0.1 --server.port 8540
```

The bank command writes two files. The study server reads `cases.json`, containing only calibration metrics and presentation order. On an approved deployment, copy only that calibration file to the participant server. Keep `scoring-key.json` in the researcher workspace. The dry-run database is separate and rejected by the result scorer. Participants can resume a session with their generated code.

### Coordinator workflow after approval

Before enrollment, freeze file hashes, post the locked protocol through the institution's approved process, and prepare the approved consent and eligibility materials. Run a disjoint feasibility pilot first if the study committee requires one. Bind the participant service only to the approved study network and configure access and server-log handling with the institution.

Set `CLIP_STUDY_MODE=confirmatory`, `CLIP_STUDY_INPUT` to a directory containing only the frozen calibration bank, `CLIP_STUDY_CONSENT` to the approved participant information file, and `CLIP_STUDY_DB` to a new private database path. Confirm that the first two approved enrollments form a matched randomized pair. Do not switch modes or case hashes on an existing database.

After data collection closes, archive the database and use a researcher-only copy for scoring.

```sh
python -m experiments.diagnostic_decisions.score_study /path/to/private.sqlite /path/to/cases.json /path/to/scoring-key.json /path/to/human-results.json --collection-closed
```

The scorer reports pair-level inference, per-arm enrollment and completion, case-level results, and pessimistic/optimistic attrition bounds. The user claim depends on the actual randomized results. No human scores have been collected or imputed into the manuscript.
