# Preregistration | IIMM formula comparison

Frozen before these comparisons. Retain the earlier forgetting_formula preregistration and its CIFAR-100/GTSRB or SVHN experiment as a separate activity. For development use the twelve seed-0 anchor pairs in the tracked cross-modal feature export at commit 274f65fd87a2d6485b13b0bc35e29c8834203eb5. Use strictly disjoint two-dataset blocks for resampling. MNIST and Fashion-MNIST form a separate, previously unused feasibility block. Lock full-development fits before evaluating that block. It may consume read-only features and Shapley labels tied to the registered training protocol by the separate encoder-signal runner, with independent code and output on this branch. The feasibility block has two datasets, one unordered pair and one seed. It is not used to pick a formula or support a superiority claim. A confirmatory extension needs at least four fresh fully crossed datasets and seeds 0, 1, 2. Exclude the four development datasets, both feasibility datasets, and all datasets from the interrupted formula run.

## Inputs, formulas and targets

Use L2-normalized projected representations on training images only, with ten template class prototypes processed by the repo. From initial OpenAI CLIP on the new-domain training images use I = (S_inter + S_intra)/2, P = top-1 accuracy in percent, and both IIMM components separately. For S_inter average cosine similarity to each incorrect class prototype for each labeled new image. For S_intra average distinct pairs of new images. Compute CMS = (mean cosine(old images, new prototypes) + mean cosine(new images, old prototypes))/2, using the same initial model and both domains' training inputs. These are dimensionless except P. New-domain and old-domain test information, adapted features, and all Shapley outputs are excluded from inputs.

Fit independently to total old-domain accuracy drop in percentage points (primary target) and signed encoder difference F_V−F_L in percentage points (distinct secondary target). The dominance threshold for the latter is zero, with ties counted as errors when the actual target is nonzero. Evaluate MAE (primary per target), Spearman and, for signed encoder dominance, sign accuracy and AUROC. A result on total forgetting cannot support an encoder claim.

- Mean baseline | constant mean of each training-fold target.
- Published IIMM baseline | training-fold OLS a + b I.
- Zero-shot baseline | training-fold OLS a + b P.
- Weighted IIMM | a + b₁ z(S_inter) + b₂ z(S_intra), ridge α=1.
- IIMM plus CMS | a + b₁ z(I) + b₂ z(CMS), ridge α=1, the sole primary candidate versus published IIMM on total MAE. I represents target embedding geometry, CMS represents initial cross-domain alignment.

Ridge objective is sum of squared errors plus α times squared slope norm, with intercept unpenalized. Standardization uses only training means and population standard deviations. A constant feature fits slope zero. Other alternatives and the encoder comparison remain exploratory. No interaction terms or tuning.

## Folds and decision

For each unordered pair of development datasets, train exclusively on edges in the complementary dataset set and score exclusively on edges within the held-out pair. Discard crossing edges. There are two directed rows for training and two for testing per fold. Report each fold's sample size, metrics, errors and original-unit coefficients. Pool out-of-fold metrics with equal pair weights and report sensitivity by deleting all evaluation rows incident to each dataset. These descriptive ranges are not confidence intervals. Full-development coefficients are frozen for the disjoint feasibility block, with no refit on its outcomes.

Prefer the published IIMM baseline unless a later fully crossed, independent test gives IIMM plus CMS at least a 1 pp lower total MAE and positive MAE improvement after deleting all pairs incident to each single dataset, with a dependence-aware paired delete-domain uncertainty analysis reported. This small run cannot qualify. For the signed encoder target report results separately with no confirmatory claim. Publish no selected replacement formula from the two-direction or development comparison.
