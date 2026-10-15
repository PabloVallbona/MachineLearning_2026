# Experiments

## Ablation study of the pipeline of `run.py`

Each row adds one step of the pipeline to the previous row. Row 5 is the model
of `run.py`. Rows 6 and 7 are an optional test of the BRFSS special codes,
which are **not** part of `run.py`.

### Protocol

- **Data**: `x_train.csv` / `y_train.csv` only (328,135 samples, 321 raw
  features, 8.83% positive). The test set is not used.
- **Cross-validation**: 5 folds. The samples are shuffled with
  `np.random.default_rng(0).permutation` and cut into 5 folds of 65,627 samples
  with `np.array_split` (not stratified). Every row uses the same folds.
- **Model**: `reg_logistic_regression` with `lambda = 1e-5`, `gamma = 0.5`,
  1000 iterations and zero initialization, identical for every row.
- **Preprocessing**: statistics (means, standard deviations, categories,
  missing ratios) are computed on the training folds only.
- **Threshold**: 0.5 in row 1. In the other rows it is chosen as in `run.py`,
  on the training folds only, never on the validation fold. The model is trained
  on a random 80% of the training folds (`np.random.default_rng(0)`). The
  threshold maximizing F1 on the remaining 20% is kept, chosen among 200
  candidates (the 0.50 to 0.99 quantiles of the predicted probabilities). The
  model is then retrained on all the training folds.
- **Metrics**: F1 (positive class = MICHD) and accuracy on the validation fold,
  reported as mean ± sample standard deviation (`ddof = 1`) over the 5 folds.
- **Reproduce**: `python ablation.py` (prints the per-fold scores and the
  table below).

| # | Configuration | `preprocess` options | Threshold | Features |
|---|---|---|---|---|
| 1 | Baseline | `drop_incomplete=True, one_hot=False, missing_indicators=False` | 0.5 | 218 |
| 2 | + F1-tuned threshold | same as 1 | tuned | 218 |
| 3 | + keep incomplete features | `drop_incomplete=False, one_hot=False, missing_indicators=False` | tuned | 315 |
| 4 | + one-hot (≤ 10 values) | `one_hot=True, missing_indicators=False` | tuned | 1106 |
| 5 | + missing indicators (= `run.py`) | defaults | tuned | 1190 |
| 6 | + special codes → NaN | defaults, after `replace_special_codes(none_value=nan)` | tuned | 1200 |
| 7 | + special codes → NaN, "none" → 0 | defaults, after `replace_special_codes(none_value=0)` | tuned | 1200 |

In the baseline, every feature is mean-imputed and standardized. Features
missing in at least 90% of the training samples are dropped, which includes the
features never observed. Dropping at 90% is what gives row 3 something to add;
the first baseline committed to the repository dropped only the features never
observed.

"Features" is the number of columns without the bias, computed on the whole
training set (it varies by a few columns between folds).

### Results

| Configuration | F1 | Accuracy | Mean threshold | Time (s) |
|---|---|---|---|---|
| Baseline (threshold 0.5) | 0.1800 ± 0.0023 | 0.9134 ± 0.0009 | 0.500 | 104 |
| + F1-tuned threshold | 0.4121 ± 0.0016 | 0.8634 ± 0.0087 | 0.196 | 184 |
| + keep incomplete features | 0.4140 ± 0.0015 | 0.8623 ± 0.0061 | 0.193 | 254 |
| + one-hot (<= 10 values) | 0.4381 ± 0.0050 | 0.8729 ± 0.0068 | 0.196 | 685 |
| + missing indicators (= run.py) | 0.4381 ± 0.0055 | 0.8723 ± 0.0055 | 0.194 | 730 |
| + special codes -> NaN (optional) | 0.4373 ± 0.0064 | 0.8730 ± 0.0082 | 0.196 | 680 |
| + special codes -> NaN, none -> 0 (optional) | 0.4365 ± 0.0048 | 0.8702 ± 0.0051 | 0.190 | 698 |

For reference, the AIcrowd score of `run.py` (row 5) is F1 0.448 and accuracy
0.881 (submission #335524), slightly above the cross-validation estimate.

Since all rows use the same folds, the effect of each step is best read from
its fold-by-fold difference with the previous row (rows 6 and 7 are compared
with row 5):

| Step | Δ F1 (mean ± std over folds) | Folds improved | Δ accuracy |
|---|---|---|---|
| F1-tuned threshold | +0.2321 ± 0.0034 | 5 / 5 | −0.0500 |
| Keep incomplete features | +0.0019 ± 0.0024 | 3 / 5 | −0.0011 |
| One-hot encoding | +0.0240 ± 0.0042 | 5 / 5 | +0.0106 |
| Missing indicators | +0.0001 ± 0.0008 | 3 / 5 | −0.0005 |
| Special codes → NaN | −0.0009 ± 0.0016 | 1 / 5 | +0.0007 |
| Special codes → NaN, "none" → 0 | −0.0016 ± 0.0016 | 1 / 5 | −0.0021 |

<details>
<summary>F1 on each fold</summary>

| Configuration | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| Baseline (threshold 0.5) | 0.1832 | 0.1813 | 0.1797 | 0.1783 | 0.1777 |
| + F1-tuned threshold | 0.4109 | 0.4116 | 0.4118 | 0.4150 | 0.4113 |
| + keep incomplete features | 0.4156 | 0.4141 | 0.4116 | 0.4140 | 0.4149 |
| + one-hot (≤ 10 values) | 0.4393 | 0.4436 | 0.4306 | 0.4407 | 0.4361 |
| + missing indicators (= run.py) | 0.4401 | 0.4434 | 0.4294 | 0.4414 | 0.4363 |
| + special codes → NaN | 0.4372 | 0.4449 | 0.4279 | 0.4410 | 0.4353 |
| + special codes → NaN, "none" → 0 | 0.4362 | 0.4409 | 0.4295 | 0.4410 | 0.4351 |

</details>

### Observations

- **The threshold is by far the most important step** (+0.23 F1 on every
  fold). With a threshold of 0.5 the model predicts very few positives: its
  accuracy (0.913) is barely above the 0.912 of always predicting "no MICHD".
  Lowering the threshold to about 0.2 costs 5 points of accuracy, which is the
  expected trade-off when optimizing F1 on an imbalanced problem.
- **One-hot encoding is the most useful preprocessing step** (+0.024, every
  fold). Most BRFSS features are answer codes (1 = yes, 2 = no, 7 = don't
  know…), which a linear model cannot use as numbers.
- **Keeping the incomplete features gives little at this point of the
  ablation** (+0.002, 3 folds out of 5, within noise). On a single train /
  validation split, keeping them *after* one-hot encoding gave +0.008 to
  +0.010. The likely reason is that most of these features are categorical and
  only become useful once one-hot encoded, so the gain depends on the order of
  the steps.
- **The missing indicators have no measurable effect** (+0.0001 ± 0.0008).
  They only apply to the continuous features, since a missing categorical
  answer is already encoded by one-hot (all zeros). They could be removed from
  `run.py` without loss.
- **Replacing the special codes does not help** (−0.001 and −0.002, worse on 4
  folds out of 5), so it is not integrated into `run.py`.

### Special codes (rows 6 and 7)

`replace_special_codes` in `ablation.py` only changes the continuous features,
meaning those with more than 10 distinct values in the training folds. The codes
are the numbers 7…7 (don't know), 8…8 (none) and 9…9 (refused), with as many
digits as the largest value of the feature, e.g. 77 / 88 / 99 for PHYSHLTH
(days, 1 to 30). A feature is only changed if its largest value is itself the
code 9…9. This avoids treating real answers such as 77 in `_AGE80` (18 to 80)
or `HTIN4` (36 to 95) as codes. 62 features are affected, including PHYSHLTH,
MENTHLTH, WEIGHT2, HEIGHT3, ALCDAY5 and the ADxxx depression questions.

7…7 and 9…9 become NaN in both rows. Row 6 also sets 8…8 to NaN, as in the
task description. Row 7 sets it to 0 instead, its meaning ("none", e.g. zero
days).

Known limitations of this rule:
- ASDRVIST (largest value 98) is skipped.
- The kilogram encoding of WEIGHT2 (9000–9998) and the code 99900 of
  `_DRNKWEK` are not handled.
- Encodings such as 1xx = per week / 2xx = per month (ALCDAY5, FRUIT1, …) are
  left as they are.

### Computing time

Apple M4 (10 cores), 16 GB of RAM, Python 3.13.5, NumPy 2.1.3. The whole study
took 3334 s (about 56 min), not counting about 40 s of data loading. Each row
covers 5 folds. Rows with a tuned threshold train two models per fold (the
inner split, then all the training folds), and the cost grows with the number
of features, mostly through one-hot encoding.
