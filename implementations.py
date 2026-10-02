"""Implementations of the six ML methods of Project 1, Step 2 (NumPy only).

Every method returns (w, loss): the last weight vector and the corresponding
loss. All vectors are 1D arrays, the MSE has a factor 1/2, and the loss of the
regularized methods does not include the penalty term.
"""

import numpy as np


def compute_mse(y, tx, w):
    """Compute the mean squared error loss (with the 1/2 factor).

    Args:
        y: numpy array of shape (N,)
        tx: numpy array of shape (N, D)
        w: numpy array of shape (D,)

    Returns:
        scalar, the value of the loss at w.
    """
    e = y - tx @ w
    return e @ e / (2 * len(y))


def compute_mse_gradient(y, tx, w):
    """Compute the gradient of the MSE loss.

    Args:
        y: numpy array of shape (N,)
        tx: numpy array of shape (N, D)
        w: numpy array of shape (D,)

    Returns:
        numpy array of shape (D,), the gradient of the loss at w.
    """
    e = y - tx @ w
    return -tx.T @ e / len(y)


def sigmoid(t):
    """Apply the sigmoid function elementwise, without overflowing for large |t|.

    Args:
        t: scalar or numpy array

    Returns:
        scalar or numpy array of the same shape as t.
    """
    # exp is only ever evaluated on non-positive values
    z = np.exp(-np.abs(t))
    return np.where(t >= 0, 1 / (1 + z), z / (1 + z))


def compute_logistic_loss(y, tx, w):
    """Compute the negative log-likelihood loss of logistic regression.

    Args:
        y: numpy array of shape (N,), labels in {0, 1}
        tx: numpy array of shape (N, D)
        w: numpy array of shape (D,)

    Returns:
        scalar, the value of the loss at w.
    """
    t = tx @ w
    # logaddexp(0, t) = log(1 + exp(t)), computed stably
    return np.mean(np.logaddexp(0, t) - y * t)


def compute_logistic_gradient(y, tx, w):
    """Compute the gradient of the logistic loss.

    Args:
        y: numpy array of shape (N,), labels in {0, 1}
        tx: numpy array of shape (N, D)
        w: numpy array of shape (D,)

    Returns:
        numpy array of shape (D,), the gradient of the loss at w.
    """
    return tx.T @ (sigmoid(tx @ w) - y) / len(y)


def mean_squared_error_gd(y, tx, initial_w, max_iters, gamma):
    """Linear regression using gradient descent.

    Args:
        y: numpy array of shape (N,)
        tx: numpy array of shape (N, D)
        initial_w: numpy array of shape (D,), the initial weight vector
        max_iters: int, the number of steps to run
        gamma: scalar, the step size

    Returns:
        w: numpy array of shape (D,), the last weight vector
        loss: scalar, the MSE loss at w
    """
    w = initial_w
    for _ in range(max_iters):
        w = w - gamma * compute_mse_gradient(y, tx, w)
    return w, compute_mse(y, tx, w)


def mean_squared_error_sgd(y, tx, initial_w, max_iters, gamma):
    """Linear regression using stochastic gradient descent with mini-batch size 1.

    Args:
        y: numpy array of shape (N,)
        tx: numpy array of shape (N, D)
        initial_w: numpy array of shape (D,), the initial weight vector
        max_iters: int, the number of steps to run
        gamma: scalar, the step size

    Returns:
        w: numpy array of shape (D,), the last weight vector
        loss: scalar, the MSE loss at w over the full dataset
    """
    w = initial_w
    for _ in range(max_iters):
        # sample one datapoint; slicing keeps the (1,) / (1, D) shapes
        n = np.random.randint(len(y))
        w = w - gamma * compute_mse_gradient(y[n : n + 1], tx[n : n + 1], w)
    return w, compute_mse(y, tx, w)


def least_squares(y, tx):
    """Least squares regression using normal equations.

    Args:
        y: numpy array of shape (N,)
        tx: numpy array of shape (N, D)

    Returns:
        w: numpy array of shape (D,), the optimal weight vector
        loss: scalar, the MSE loss at w
    """
    w = np.linalg.solve(tx.T @ tx, tx.T @ y)
    return w, compute_mse(y, tx, w)


def ridge_regression(y, tx, lambda_):
    """Ridge regression using normal equations.

    Args:
        y: numpy array of shape (N,)
        tx: numpy array of shape (N, D)
        lambda_: scalar, the regularization parameter

    Returns:
        w: numpy array of shape (D,), the optimal weight vector
        loss: scalar, the MSE loss at w (without the penalty term)
    """
    N, D = tx.shape
    # minimizing MSE + lambda * ||w||^2 gives (X^T X + 2 N lambda I) w = X^T y
    w = np.linalg.solve(tx.T @ tx + 2 * N * lambda_ * np.eye(D), tx.T @ y)
    return w, compute_mse(y, tx, w)


def logistic_regression(y, tx, initial_w, max_iters, gamma):
    """Logistic regression using gradient descent.

    Args:
        y: numpy array of shape (N,), labels in {0, 1}
        tx: numpy array of shape (N, D)
        initial_w: numpy array of shape (D,), the initial weight vector
        max_iters: int, the number of steps to run
        gamma: scalar, the step size

    Returns:
        w: numpy array of shape (D,), the last weight vector
        loss: scalar, the logistic loss at w
    """
    w = initial_w
    for _ in range(max_iters):
        w = w - gamma * compute_logistic_gradient(y, tx, w)
    return w, compute_logistic_loss(y, tx, w)


def reg_logistic_regression(y, tx, lambda_, initial_w, max_iters, gamma):
    """Regularized logistic regression using gradient descent.

    Args:
        y: numpy array of shape (N,), labels in {0, 1}
        tx: numpy array of shape (N, D)
        lambda_: scalar, the regularization parameter
        initial_w: numpy array of shape (D,), the initial weight vector
        max_iters: int, the number of steps to run
        gamma: scalar, the step size

    Returns:
        w: numpy array of shape (D,), the last weight vector
        loss: scalar, the logistic loss at w (without the penalty term)
    """
    w = initial_w
    for _ in range(max_iters):
        # the penalty lambda * ||w||^2 adds 2 * lambda * w to the gradient
        w = w - gamma * (compute_logistic_gradient(y, tx, w) + 2 * lambda_ * w)
    return w, compute_logistic_loss(y, tx, w)
