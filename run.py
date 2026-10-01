"""Train a baseline model and write the predictions for the test set.

Usage: put x_train.csv, y_train.csv and x_test.csv in DATA_PATH, then run
`python run.py`. The predictions are written to OUTPUT_PATH.
"""

import numpy as np

from helpers import create_csv_submission, load_csv_data
from implementations import reg_logistic_regression, sigmoid

DATA_PATH = "dataset"
OUTPUT_PATH = "submission.csv"

LAMBDA = 1e-4
MAX_ITERS = 200
GAMMA = 0.1
THRESHOLD = 0.5


def preprocess(x_train, x_test):
    """Impute, standardize and add a bias column, using training statistics only.

    Args:
        x_train: numpy array of shape (N, D), may contain NaNs
        x_test: numpy array of shape (M, D), may contain NaNs

    Returns:
        tx_train: numpy array of shape (N, D' + 1)
        tx_test: numpy array of shape (M, D' + 1)
    """
    # drop the features that are never observed in the training set
    observed = ~np.all(np.isnan(x_train), axis=0)
    x_train, x_test = x_train[:, observed], x_test[:, observed]

    # replace missing values by the training mean of the feature
    mean = np.nanmean(x_train, axis=0)
    x_train = np.where(np.isnan(x_train), mean, x_train)
    x_test = np.where(np.isnan(x_test), mean, x_test)

    # drop the constant features, then standardize
    std = x_train.std(axis=0)
    keep = std > 0
    x_train = (x_train[:, keep] - mean[keep]) / std[keep]
    x_test = (x_test[:, keep] - mean[keep]) / std[keep]

    tx_train = np.c_[np.ones(len(x_train)), x_train]
    tx_test = np.c_[np.ones(len(x_test)), x_test]
    return tx_train, tx_test


def main():
    """Load the data, train the model and create the submission file."""
    x_train, x_test, y_train, _, test_ids = load_csv_data(DATA_PATH)
    tx_train, tx_test = preprocess(x_train, x_test)

    # the labels are given in {-1, 1}, logistic regression needs {0, 1}
    y = (y_train == 1) * 1.0
    initial_w = np.zeros(tx_train.shape[1])
    w, loss = reg_logistic_regression(y, tx_train, LAMBDA, initial_w, MAX_ITERS, GAMMA)
    print(f"Training loss: {loss:.6f}")

    y_pred = np.where(sigmoid(tx_test @ w) > THRESHOLD, 1, -1)
    create_csv_submission(test_ids, y_pred, OUTPUT_PATH)
    print(f"Predictions written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
