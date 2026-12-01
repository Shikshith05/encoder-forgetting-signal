# Findings | Practical encoder dominance audit

**The audit passed its preregistered test.** With a margin of five percentage points, it used **142.83 labels** on average versus **267.22** for uniform sampling with the same stopping rule, a **46.55% reduction**. An exact disagreement census took **220.08 labels** on average, so the staged audit also saved **35.10%** relative to that option. Its primary output is whether the signed Shapley difference is above +5 points, below −5 points, or inside the practical-tie band.

All 12 ordered pairs between USPS, Caltech-101, COIL-100 and PneumoniaMNIST ran over three independent checkpoint seeds. Each audit pool contained 384 old-task official test examples. The previously sampled fit, reserve, and test rows were excluded for the three reused datasets. Each of 36 trained runs was replayed with 16 label orders. These are repeated annotation orders over the 36 pools. The 252 grouped resamples carry the dataset structure and do not treat annotation orders or shared pairs as independent.

The paired saving was 124.39 labels per audit. Its grouped fifth percentile was +36.67 labels, with a positive gain after deleting any one dataset (94.28 to 163.78 labels). There were zero wrong decisions in 576 label-order replays for either policy. The exact reference was inside every stopped interval. The candidate never exceeded the cost of an exact disagreement census. It needed such a census in 246 replays. Four trained runs, or 64 replays, resolved without labels. The reference decisions were **21 vision and 15 practical ties**. No text-dominant run exceeded the five-point margin in this held-out cohort.

| Cohort | Trained runs | Labels with uniform selection | Labels with disagreement selection | Exact disagreement labels | Reduction vs uniform | Wrong decisions |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 36 | 267.22 | 142.83 | 220.08 | 46.55% | 0/576 |
| source USPS | 9 | 180.89 | 118.33 | 287.44 | 34.58% | 0/144 |
| target USPS | 9 | 265.11 | 157.67 | 219.56 | 40.53% | 0/144 |
| source Caltech101 | 9 | 177.78 | 56.76 | 172.89 | 68.07% | 0/144 |
| target Caltech101 | 9 | 360.00 | 189.11 | 199.22 | 47.47% | 0/144 |
| source COIL100 | 9 | 384.00 | 354.33 | 354.33 | 7.73% | 0/144 |
| target COIL100 | 9 | 259.11 | 64.54 | 148.00 | 75.09% | 0/144 |
| source PneumoniaMNIST | 9 | 326.22 | 41.89 | 65.67 | 87.16% | 0/144 |
| target PneumoniaMNIST | 9 | 184.67 | 160.00 | 313.56 | 13.36% | 0/144 |
| seed 0 | 12 | 260.17 | 128.91 | 223.17 | 50.45% | 0/192 |
| seed 1 | 12 | 295.33 | 149.42 | 196.75 | 49.41% | 0/192 |
| seed 2 | 12 | 246.17 | 150.17 | 240.33 | 39.00% | 0/192 |

## Examples and limitations

- In the first label-order replay for PneumoniaMNIST to Caltech-101, seed 0, the two crossed predictions disagreed on 14 of 384 images. That limits the signed difference to ±3.65 points regardless of the true labels. The tool returned a practical tie with zero labels. The fully labeled contrast was +3.125 points.
- In the first replay for PneumoniaMNIST to USPS, seed 0, the tool concluded vision dominance after 32 labels, versus 256 for uniform staged sampling. The stopped interval was +6.77 to +16.93 points. The reference was +14.32 points.
- COIL-100 as the old task needed every available disagreement in all nine trained runs and sixteen replays per run. Its anonymous class names and high disagreement gave the smallest average saving versus uniform (7.7%).

Among replays with a point estimate, signed MAE was 1.39 points for the audit and 1.61 for uniform. Mean stopped interval widths were 19.88 and 29.16 points. The method can resolve a decision while leaving considerable uncertainty about the exact magnitude. When a deterministic practical tie is established without any labeled disagreement, the tool may report only a range. The scope covers top-1 CLIP ViT-B/32 after short four-step updates, a fixed reference pool, and the preregistered five-point margin. It does not tell how well the updated model performs on new data. The preceding [exact-label audit](../disagreement_audit/findings.md) and [exact-sign audit](../sequential_encoder_audit/findings.md) retain their failed gates.
