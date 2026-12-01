# Does encoder attribution improve CLIP update selection?

Working manuscript. The automated benchmark is complete. The randomized participant experiment is preregistered in the repository and has no outcome data.

## Abstract

An encoder-forgetting attribution can identify which part of a CLIP update contributed more to old-task loss, yet a deployment decision must weigh that loss against new-task gains and broken predictions. We evaluate whether attribution or crossed-checkpoint measurements help a decision maker choose one family of partial adapter updates to validate. The locked benchmark covers 90 directed update cases from six public image-classification datasets and three seeds. Both diagnostic-guided policies outperform fixed equal damping, but neither outperforms the strongest fixed asymmetric policy. The counterfactual policy trails fixed text damping by 1.46 utility points and fails its preregistered superiority gate. Validating all families improves average utility and increases budget violations. In a separate retraining comparison, boundary-preserving adapters deliver a larger average new-task gain with zero old-task accuracy loss and negative flips on this benchmark. The evidence supports separating an encoder explanation from a release recommendation. We provide a blinded randomized experiment to test the separate claim about human decisions.

## Methods

**Tasks and conditions.** The six datasets are CIFAR-100, EMNIST Letters, FER-2013, OrganCMNIST, STL-10, and SVHN. Each ordered pair is tested for seeds 0–2. The frozen OpenAI CLIP ViT-B/32 QuickGELU backbone supplies embeddings at 224 pixels. Each task and seed draws 640 fit images, 512 separate calibration images, and 512 held-out test images. Earlier sampled rows are excluded. The case families use the same two learned adapter checkpoints and the same calibration sets. Protected retraining uses the earlier boundary-preservation method and requires training access, so it is recorded outside the checkpoint-only comparison.

**Decision task.** Each strategy starts with aggregate calibration outcomes for the current and full candidate checkpoints. It can validate four candidates from one family. Equal damping retains the same fraction of the update in each adapter. The asymmetric families damp vision or text more. All strategies can keep the existing model or release the full update. The locked selector maximizes new calibration gain among candidates with positive gain, at most 5 points of old-task accuracy loss, and at most 10% of previously correct old predictions newly wrong. Calibration eligibility uses point estimates. The independent holdout checks whether the same limits are met.

For a decision, let G be new-task accuracy gain, L old-task accuracy loss, and R the percent of previously correct old predictions that became wrong. All are in percentage units. The prespecified utility is

`U = G − max(0, L − 5) − max(0, R − 10)`.

This is a penalized utility. We also report hard-limit violations and safe gain, which credits no new-task gain when a limit is exceeded.

**Diagnostic policies.** The signed rule uses the difference in old-task accuracy between the two crossed checkpoints. This is the same signed difference as the original two-encoder Shapley split. It dampens the larger attributed contributor. The second rule estimates the three decision quantities by bilinearly interpolating measured endpoint quantities from the current, full and crossed checkpoints. It chooses a family from the estimates, measures that family's four candidates and applies the common selector. Equal, always-vision-damped, and always-text-damped search are the fixed controls. The score-all reference measures all 12 candidates before selection and spends a larger comparison budget. It can cheaply reuse cached endpoint logits for these linear adapters.

**Inference.** The primary contrast is the counterfactual rule against all three fixed controls. We require more than one point of advantage over the strongest control, a positive one-sided fifth percentile for the worst paired advantage over those controls, no increase in counted violations against the strongest fixed strategy, and a positive minimum advantage after each dataset deletion. Resampling is over the six dataset vertices, with every pair and seed kept together. The 46,650 nonempty draws characterize sensitivity within the six chosen domains. They do not turn the 90 cases into independent datasets. The signed rule is a locked ablation.

## Results

| Policy | Utility (pp) | New-task gain (pp) | Old accuracy loss (pp) | Budget violations | Safe gain (pp) |
|---|---:|---:|---:|---:|---:|
| Equal damping | 18.21 | 18.35 | 1.12 | 6/90 | 15.18 |
| Always damp vision more | 23.50 | 23.75 | 1.54 | 13/90 | 19.25 |
| Always damp text more | 25.10 | 25.26 | 1.23 | 6/90 | 22.46 |
| Signed Shapley | 24.89 | 25.00 | 1.19 | 7/90 | 21.84 |
| Counterfactual diagnostic | 23.64 | 23.75 | 1.14 | 5/90 | 21.15 |
| Score all families | 27.57 | 27.96 | 1.70 | 17/90 | 20.81 |
| Protected retraining | 44.98 | 44.98 | 0.00 | 0/90 | 44.98 |

![Utility and hard-budget violations for the checkpoint-only policies](../../results/diagnostic-decisions/decision-results.svg)

The counterfactual rule improved on equal damping by +5.42 points, with a grouped fifth percentile of +1.02. Against the strongest fixed rule its mean advantage was −1.46. The joint fifth percentile of the worst comparison was −3.17. The minimum leave-one-dataset advantage ranged from −1.98 to −0.53 points. Its five violations were one fewer than fixed text damping, the only passed gate component. The signed rule improved on equal damping by +6.67 points (fifth percentile +2.43) and trailed fixed text damping by 0.21 points (fifth percentile −1.56). The pooled signed contrast was vision-positive in 31 cases, text-positive in 56, and tied in three. It chose a family tied for highest realized test utility after calibration selection in 46/90 cases. The corresponding counterfactual count was 37/90.

On this cohort, scoring all families improved penalized utility while breaching the hard release limits in 17 cases. Fixed text damping had higher safe gain among the checkpoint-only strategies. Protected retraining achieved +44.98 new-task points and zero violations under the same held-out scoring but uses a different intervention. Full release without a gate violated at least one budget in 89/90 cases.

### Exploratory failure analysis

The counterfactual family's interpolation operates on measured accuracies and flip rates. It does not generally agree with interpolating logits and then taking argmax. On the 1,080 partial calibration candidates, mean absolute endpoint-proxy errors were 13.87 pp for new gain, 4.65 pp for old loss, and 6.38 points for negative flips. These are descriptive diagnostics computed after the primary test. They identify a plausible reason to measure actual partial candidates. No replacement proxy was fitted on these cases. The two diagnostic rules chose different families in 31/90 cases, and the signed rule changed the actual release compared with fixed text damping in 33/90 cases.

## Human evaluation

The prospective experiment assigns matched participants to an identical metrics-only interface or to that interface plus the encoder diagnostic. Both arms have the same choice set and can reveal one family. The outcome is utility of the participant's release decision on test data hidden from the UI. The preregistered human protocol fixes allocation, primary inference, outcome guards, and attrition bounds. Its effect is the effect of access to the whole panel, including crossed measurements. Isolating the effect of the Shapley visual alone would require another arm. The software has been exercised in dry-run mode. The study has no participant evidence.

## Limits and interpretation

The evaluation covers one backbone and task-aware image classification with compatible linear residual adapters. It does not establish transfer to whole-backbone updates, alternative architectures, or open-vocabulary operation. The six dataset families had appeared elsewhere in the capstone, although this experiment retrains checkpoints and excludes their previously selected images. There is no external product population or participant cohort in this result. A strong practitioner-facing claim requires the approved randomized study and an independent replication before broad claims about users. The completed benchmark supports a narrower conclusion about the value of these particular diagnostic rules against strong fixed selectors.

## Related work and reproducibility

Compatibility metrics and user outcomes are motivated by [Bansal et al., AAAI 2019](https://aiweb.cs.washington.edu/ai/pubs/bansal-aaai19.pdf). Evidence that explanations need behavioral evaluation comes from [Bansal et al., CHI 2021](https://aiweb.cs.washington.edu/ai/pubs/bansal-chi21.pdf). Checkpoint interpolation is established in [WiSE-FT](https://openaccess.thecvf.com/content/CVPR2022/html/Wortsman_Robust_Fine-Tuning_of_Zero-Shot_Models_CVPR_2022_paper.html) and [AlphaWiSE](https://arxiv.org/abs/2607.15094). The [locked benchmark protocol](prereg.md), [participant protocol](human_protocol.md), [aggregate results](../../results/diagnostic-decisions/aggregate.json), and [reproduction commands](README.md) accompany the draft.
