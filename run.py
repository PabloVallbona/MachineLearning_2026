"""Train the model and write the predictions for the test set.

Usage: put x_train.csv, y_train.csv and x_test.csv in DATA_PATH, then run
`python run.py`. The predictions are written to OUTPUT_PATH.
"""

import numpy as np

from helpers import create_csv_submission, load_csv_data
from implementations import reg_logistic_regression, sigmoid

DATA_PATH = "dataset"
OUTPUT_PATH = "submission.csv"
SEED = 0

MAX_CATEGORIES = 10
MAX_MISSING = 0.9
VALIDATION_RATIO = 0.2

LAMBDA = 1e-5
MAX_ITERS = 1000
GAMMA = 0.5


def preprocess(
    x_train, x_test, drop_incomplete=False, one_hot=True, missing_indicators=True
):
    """Encode, impute, standardize and add a bias column, using training statistics only.

    Features with at most MAX_CATEGORIES distinct values are treated as
    categorical and one-hot encoded (a missing value gives all zeros). The other
    features are imputed with their training mean, and a missing indicator is
    added for each of them that has missing values. The options switch steps
    on or off for the ablation study; the defaults give the model of run.py.

    Args:
        x_train: numpy array of shape (N, D), may contain NaNs
        x_test: numpy array of shape (M, D), may contain NaNs
        drop_incomplete: bool, drop the features missing in at least
            MAX_MISSING of the training samples
        one_hot: bool, one-hot encode the categorical features; if False, they
            are treated like the other features
        missing_indicators: bool, add the missing indicators

    Returns:
        tx_train: numpy array of shape (N, D' + 1)
        tx_test: numpy array of shape (M, D' + 1)
    """
    # by default features are kept however often they are missing: in the survey
    # a missing answer often means the question was skipped, which is informative
    if drop_incomplete:
        keep = np.isnan(x_train).mean(axis=0) < MAX_MISSING
        x_train, x_test = x_train[:, keep], x_test[:, keep]

    columns_train, columns_test = [], []
    for col_train, col_test in zip(x_train.T, x_test.T):
        missing_train, missing_test = np.isnan(col_train), np.isnan(col_test)
        values = np.unique(col_train[~missing_train])
        if len(values) <= 1:
            continue
        if one_hot and len(values) <= MAX_CATEGORIES:
            for value in values:
                columns_train.append(col_train == value)
                columns_test.append(col_test == value)
        else:
            mean = col_train[~missing_train].mean()
            columns_train.append(np.where(missing_train, mean, col_train))
            columns_test.append(np.where(missing_test, mean, col_test))
            if missing_indicators and missing_train.any():
                columns_train.append(missing_train)
                columns_test.append(missing_test)
    x_train = np.column_stack(columns_train).astype(float)
    x_test = np.column_stack(columns_test).astype(float)

    # drop the constant features, then standardize
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    keep = std > 0
    x_train = (x_train[:, keep] - mean[keep]) / std[keep]
    x_test = (x_test[:, keep] - mean[keep]) / std[keep]

    tx_train = np.c_[np.ones(len(x_train)), x_train]
    tx_test = np.c_[np.ones(len(x_test)), x_test]
    return tx_train, tx_test


def train(x_train, y_train, x_test, **options):
    """Preprocess the data and train regularized logistic regression.

    Args:
        x_train: numpy array of shape (N, D), may contain NaNs
        y_train: numpy array of shape (N,), labels in {0, 1}
        x_test: numpy array of shape (M, D), may contain NaNs
        **options: keyword arguments passed to preprocess

    Returns:
        numpy array of shape (M,), the predicted probabilities for x_test.
    """
    tx_train, tx_test = preprocess(x_train, x_test, **options)
    initial_w = np.zeros(tx_train.shape[1])
    w, loss = reg_logistic_regression(
        y_train, tx_train, LAMBDA, initial_w, MAX_ITERS, GAMMA
    )
    print(f"Training loss: {loss:.6f}")
    return sigmoid(tx_test @ w)


def f1_score(y_true, y_pred):
    """Compute the F1 score of binary predictions.

    Args:
        y_true: numpy array of shape (N,), labels in {0, 1}
        y_pred: numpy array of shape (N,), predictions in {0, 1}

    Returns:
        scalar, the F1 score.
    """
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    return 2 * tp / (2 * tp + fp + fn)


def best_threshold(y_true, probabilities):
    """Find the probability threshold that maximizes the F1 score.

    Args:
        y_true: numpy array of shape (N,), labels in {0, 1}
        probabilities: numpy array of shape (N,), predicted probabilities

    Returns:
        threshold: scalar, the best threshold
        f1: scalar, the F1 score obtained with it
    """
    # the positive class is rare, so only the upper half of the scores is searched
    thresholds = np.quantile(probabilities, np.linspace(0.5, 0.99, 200))
    scores = [f1_score(y_true, probabilities > t) for t in thresholds]
    best = int(np.argmax(scores))
    return thresholds[best], scores[best]


def main():
    """Load the data, tune the threshold, train the model and create the submission file."""
    x_train, x_test, y_train, _, test_ids = load_csv_data(DATA_PATH)

    # the labels are given in {-1, 1}, logistic regression needs {0, 1}
    y = (y_train == 1) * 1.0

    # tune the decision threshold on a held-out validation split
    indices = np.random.default_rng(SEED).permutation(len(y))
    split = int(len(y) * (1 - VALIDATION_RATIO))
    train_idx, val_idx = indices[:split], indices[split:]
    val_probabilities = train(x_train[train_idx], y[train_idx], x_train[val_idx])
    threshold, f1 = best_threshold(y[val_idx], val_probabilities)
    print(f"Validation F1: {f1:.4f} (threshold {threshold:.3f})")

    # retrain on the whole training set and predict the test set
    test_probabilities = train(x_train, y, x_test)
    y_pred = np.where(test_probabilities > threshold, 1, -1)
    create_csv_submission(test_ids, y_pred, OUTPUT_PATH)
    print(f"Predictions written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
