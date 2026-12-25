# Pre-registration: which encoder forgets more?

Committed before any of the 16 remaining test pairs was trained. It adds a second question to `prereg.md`.
The F5-vs-F1 test in `prereg.md` is unchanged and is still run and reported.

**Question.** Before training on B, can we predict the signed encoder difference S = F_V - F_L (accuracy points,
A's test split)? S > 0 means the vision encoder accounts for more of the forgetting.

## Data
- **Development, used to choose and fit everything:** the 12 grid12 pairs.
- **Test:** the 16 pairs below. All involve CIFAR-100 or SVHN (SVHN replaced GTSRB under the fallback in `prereg.md`).
  Old = Flowers102, EuroSAT, DTD (new = CIFAR100, SVHN); old = CIFAR100, SVHN (new = each of the other five).
- **Excluded:** Pets->CIFAR100 and Pets->SVHN. Their results were seen before this plan was written
  (the first fits the primary signal, the second contradicts it). They are reported separately.

## Predictors of S
Coefficients are least-squares fits on the 12 development pairs, frozen in `encoder_frozen.json`.
No predictor reads A's test split.

| id | inputs | role |
|---|---|---|
| **E1 PRIMARY** | pretrained CLIP zero-shot accuracy on A's train images | old-dataset signal |
| E0 | none (development mean) | control |
| E2 | Gap_V - Gap_L, pretrained | control, Phase-1 signal |
| E5 | IIMM of B, pretrained | control, base paper |
| E3 | E1 input + E2 input | secondary |
| E4 | F_V from Con_TT (pretrained) minus F_L from text_overlap (theta_A) | secondary |

## Primary test. PASS needs all three
1. **Size:** E1's mean absolute error on S is lower than that of E0, E2 and E5.
2. **Direction:** the share of pairs where E1 gets the sign of S right is higher than for the better of
   "always vision" and "always language". Pairs with S = 0 or total forgetting <= 1 point are left out.
3. **Not chance:** p <= 0.05 for Spearman(E1, S), one-sided, from all 120 reassignments of the five old-dataset
   values. Whole datasets are permuted because pairs that share an old dataset are not independent.

Otherwise the result is **NOT SHOWN** and is reported as a negative result.

Also reported, no verdict: AUROC, Spearman, MAE and sign accuracy for every predictor; E1 with each old dataset
left out; per-pair predictions.

## Known limits
- E1 was picked after looking at the 12 development pairs, which have only four old datasets.
- E1 gives the same prediction for every B, so it cannot explain differences between pairs that share A. The test has
  five old datasets, so a PASS is evidence for these datasets, not proof in general.
- A related formula with old-task accuracy failed on `exp/iimm-formula-next` under much shorter training. Other
  branches report vision-led results in most runs, including runs with CIFAR-100 and SVHN, under other protocols.
- One model (CLIP ViT-B/32), one seed.

**Not allowed after the first new pair finishes:** changing the primary predictor, coefficients, pairs or pass rule.
