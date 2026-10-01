# CS-433 Machine Learning — Project 1

Prediction of coronary heart disease (MICHD) from the BRFSS health survey data,
using NumPy only.

## Files

- `implementations.py` — the six required methods (`mean_squared_error_gd`,
  `mean_squared_error_sgd`, `least_squares`, `ridge_regression`,
  `logistic_regression`, `reg_logistic_regression`). Each returns `(w, loss)`.
- `run.py` — trains the model and writes the predictions for the test set.
- `helpers.py` — data loading and submission helpers provided by the course.

## Running

Requires Python 3 and NumPy.

1. Download `x_train.csv`, `y_train.csv` and `x_test.csv` from the
   [competition page](https://www.aicrowd.com/challenges/epfl-machine-learning-project-1)
   into a `dataset/` folder at the root of the repository.
2. Run `python run.py`. The predictions are written to `submission.csv`.

## Model

`run.py` currently trains a baseline:

- features never observed in the training set and constant features are dropped;
- missing values are replaced by the training mean of the feature;
- features are standardized with the training mean and standard deviation, and
  a bias column is added;
- regularized logistic regression is trained by gradient descent
  (`lambda = 1e-4`, `gamma = 0.1`, 200 iterations, zero initialization);
- a sample is predicted positive when its predicted probability exceeds 0.5.

## Tests

The course grading tests are in
[`epfml/ML_course`](https://github.com/epfml/ML_course/tree/main/projects/project1/grading_tests).
From that directory:

```
pytest --github_link <path or GitHub URL of this repository> .
```
