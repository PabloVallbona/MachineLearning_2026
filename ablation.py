"""Ablation study of the pipeline of run.py, evaluated with k-fold cross-validation.

Usage: put x_train.csv, y_train.csv and x_test.csv in DATA_PATH (see run.py),
then run `python ablation.py`. The results are printed as a Markdown table
(reported in experiments.md).
"""

import time

import numpy as np

from helpers import load_csv_data
from run import (
    DATA_PATH,
    MAX_CATEGORIES,
    SEED,
    VALIDATION_RATIO,
    best_threshold,
    f1_score,
    train,
)

K_FOLDS = 5

# each configuration adds one step to the previous one; special_codes is None
# (codes left as they are) or the value given to the "none" code (see
# replace_special_codes)
CONFIGS = [
    {
        "name": "Baseline (threshold 0.5)",
        "options": dict(drop_incomplete=True, one_hot=False, missing_indicators=False),
        "tune_threshold": False,
        "special_codes": None,
    },
    {
        "name": "+ F1-tuned threshold",
        "options": dict(drop_incomplete=True, one_hot=False, missing_indicators=False),
        "tune_threshold": True,
        "special_codes": None,
    },
    {
        "name": "+ keep incomplete features",
        "options": dict(drop_incomplete=False, one_hot=False, missing_indicators=False),
        "tune_threshold": True,
        "special_codes": None,
    },
    {
        "name": f"+ one-hot (<= {MAX_CATEGORIES} values)",
        "options": dict(drop_incomplete=False, one_hot=True, missing_indicators=False),
        "tune_threshold": True,
        "special_codes": None,
    },
    {
        "name": "+ missing indicators (= run.py)",
        "options": dict(),
        "tune_threshold": True,
        "special_codes": None,
    },
    {
        "name": "+ special codes -> NaN (optional)",
        "options": dict(),
        "tune_threshold": True,
        "special_codes": np.nan,
    },
    {
        "name": "+ special codes -> NaN, none -> 0 (optional)",
        "options": dict(),
        "tune_threshold": True,
        "special_codes": 0.0,
    },
]


def replace_special_codes(x_train, x_test, none_value):
    """Replace the BRFSS special codes of the continuous features.

    A feature is continuous if it has more than MAX_CATEGORIES distinct values
    in the training set. Its codes have as many digits as its largest answer,
    e.g. 77 / 88 / 99 for PHYSHLTH (a number of days, 1 to 30): 7...7 (don't
    know) and 9...9 (refused) become NaN, and 8...8 (none) becomes none_value.

    Args:
        x_train: numpy array of shape (N, D), may contain NaNs
        x_test: numpy array of shape (M, D), may contain NaNs
        none_value: scalar, the value given to the "none" code

    Returns:
        x_train: numpy array of shape (N, D), a modified copy
        x_test: numpy array of shape (M, D), a modified copy
    """
    x_train, x_test = x_train.copy(), x_test.copy()
    for j in range(x_train.shape[1]):
        observed = x_train[~np.isnan(x_train[:, j]), j]
        if len(np.unique(observed)) <= MAX_CATEGORIES:
            continue
        # only the features whose largest value is a code use the codes: for
        # _AGE80 (18 to 80) or HTIN4 (36 to 95), 77 is a real answer
        digits = len(str(int(observed.max())))
        if digits < 2 or observed.max() != int("9" * digits):
            continue
        for x in (x_train, x_test):
            column = x[:, j]
            column[np.isin(column, [int("7" * digits), int("9" * digits)])] = np.nan
            column[column == int("8" * digits)] = none_value
    return x_train, x_test


def cross_validate(x, y, folds, options, tune_threshold, special_codes):
    """Evaluate one configuration with k-fold cross-validation.

    When tune_threshold is True, the threshold is chosen as in run.py, using
    the training folds only: the model is trained on a split of them, the
    threshold maximizing F1 on the rest is kept, then the model is retrained on
    all the training folds.

    Args:
        x: numpy array of shape (N, D), may contain NaNs
        y: numpy array of shape (N,), labels in {0, 1}
        folds: list of K numpy arrays of indices, the validation folds
        options: dict, keyword arguments passed to preprocess
        tune_threshold: bool, tune the threshold instead of using 0.5
        special_codes: None, or the value given to the "none" code

    Returns:
        f1s: numpy array of shape (K,), the F1 score on each fold
        accuracies: numpy array of shape (K,), the accuracy on each fold
        thresholds: numpy array of shape (K,), the threshold used on each fold
    """
    f1s, accuracies, thresholds = [], [], []
    for k, val_idx in enumerate(folds):
        train_idx = np.concatenate([fold for i, fold in enumerate(folds) if i != k])
        x_train, y_train = x[train_idx], y[train_idx]
        x_val, y_val = x[val_idx], y[val_idx]
        if special_codes is not None:
            x_train, x_val = replace_special_codes(x_train, x_val, special_codes)

        threshold = 0.5
        if tune_threshold:
            indices = np.random.default_rng(SEED).permutation(len(y_train))
            split = int(len(y_train) * (1 - VALIDATION_RATIO))
            inner_train, inner_val = indices[:split], indices[split:]
            probabilities = train(
                x_train[inner_train],
                y_train[inner_train],
                x_train[inner_val],
                **options,
            )
            threshold, _ = best_threshold(y_train[inner_val], probabilities)

        y_pred = train(x_train, y_train, x_val, **options) > threshold
        f1s.append(f1_score(y_val, y_pred))
        accuracies.append(np.mean(y_pred == y_val))
        thresholds.append(threshold)
        print(f"  fold {k + 1}: F1 {f1s[-1]:.4f}, accuracy {accuracies[-1]:.4f}")
    return np.array(f1s), np.array(accuracies), np.array(thresholds)


def main():
    """Run every configuration on the same folds and print the results table."""
    x_train, _, y_train, _, _ = load_csv_data(DATA_PATH)
    y = (y_train == 1) * 1.0
    folds = np.array_split(np.random.default_rng(SEED).permutation(len(y)), K_FOLDS)

    rows = []
    start_all = time.time()
    for config in CONFIGS:
        print(config["name"])
        start = time.time()
        f1s, accuracies, thresholds = cross_validate(
            x_train,
            y,
            folds,
            config["options"],
            config["tune_threshold"],
            config["special_codes"],
        )
        rows.append(
            f"| {config['name']} "
            f"| {f1s.mean():.4f} ± {f1s.std(ddof=1):.4f} "
            f"| {accuracies.mean():.4f} ± {accuracies.std(ddof=1):.4f} "
            f"| {thresholds.mean():.3f} "
            f"| {time.time() - start:.0f} |"
        )
        print(rows[-1])

    print(f"\nTotal time: {time.time() - start_all:.0f} s\n")
    print("| Configuration | F1 | Accuracy | Mean threshold | Time (s) |")
    print("|---|---|---|---|---|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
