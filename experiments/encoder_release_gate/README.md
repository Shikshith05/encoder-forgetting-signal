# Which CLIP update should I deploy?

Give the selector a source checkpoint, its adapted checkpoint, labeled calibration images from both tasks, and an acceptable old-task accuracy drop. It measures which encoder contributed more to forgetting and evaluates how much of each update to keep. The experiment sets the old-task budget at 5 percentage points.

The earlier web preview already allowed separate checkpoint interpolation. This experiment adds a paired old-loss bound and a locked comparison on independent test samples.

The vision and text updates can each be kept at 0%, 50%, or 100%. A 50% setting means averaging the parameters of the two corresponding encoders. Every candidate is one ordinary CLIP model. The selector measures how many examples each candidate loses and recovers on the old task. Among candidates whose estimated old-loss upper bound fits the budget, it selects the one with highest measured new-task accuracy, with the existing checkpoint available as a fallback. The evaluation measures both tasks on separate official test samples.

The original Shapley audit answers **which encoder contributed more to the old-task accuracy change**. The release selector answers **which combination to keep for both tasks**. These answers can differ because the Shapley audit does not use new-task labels and does not directly measure partial updates.

## Prior work

- WiSE-FT interpolates compatible weights using a common coefficient. Our matched selection baseline uses the same allowed percentages in both encoders. [Wortsman et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Wortsman_Robust_Fine-Tuning_of_Zero-Shot_Models_CVPR_2022_paper.html)
- AlphaWiSE already learns tensor-level interpolation on exemplar memory for multimodal retrieval. The distinctive hypothesis tested here is whether a simple two-encoder release rule with an explicit old-task loss bound reliably improves the CLIP classification trade-off and how that decision compares with the four-hybrid Shapley diagnosis. [Jain et al., TMLR 2026](https://arxiv.org/abs/2607.15094)
- Candidate screening uses simultaneous paired binomial bounds, motivated by risk control for selecting from fixed candidates. The implementation bounds the probability of losing or regaining correct predictions separately. It assumes independent calibration examples from the population of interest for the advertised nominal bound. [Angelopoulos et al., Learn then Test](https://arxiv.org/abs/2110.01052)

## Reproduce

Install the [previous grid's requirements](../encoder_signal_next/README.md). Use OpenCLIP-format OpenAI ViT-B/32 weights with SHA-256 `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31`. Save the data under one directory using the names below.

| Dataset | Files |
|---|---|
| [CIFAR-100 parquet mirror](https://huggingface.co/datasets/uoft-cs/cifar100/tree/main/cifar100) | `cifar100-train.parquet`, `cifar100-test.parquet` |
| [Cropped SVHN mirror](https://huggingface.co/datasets/ufldl-stanford/svhn/tree/main/cropped_digits) | `svhn-train.parquet`, `svhn-test.parquet` |
| [GTSRB clean parquet mirror](https://huggingface.co/datasets/tanganke/gtsrb/tree/main/data) | `gtsrb-train.parquet`, `gtsrb-test.parquet` from the named mirror's original splits |
| [BloodMNIST 28px](https://zenodo.org/records/10519652) | `bloodmnist.npz` |

```sh
python -m experiments.encoder_release_gate.grid --data .run/release-inputs --weights /path/to/open_clip_model.safetensors --output .run/release --device mps
MPLBACKEND=Agg python -m experiments.encoder_release_gate.evaluate --run .run/release --output .run/release/analysis.json
```

[Preregistration](prereg.md) · [Selection code](policy.py) · [Evaluation code](evaluate.py) · [Findings](findings.md)
