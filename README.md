# CS-433 Machine Learning — Project 1

Prediction of coronary heart disease (MICHD) from the BRFSS health survey data,
using NumPy only.

## Files

- `implementations.py` — the six required methods (`mean_squared_error_gd`,
  `mean_squared_error_sgd`, `least_squares`, `ridge_regression`,
  `logistic_regression`, `reg_logistic_regression`). Each returns `(w, loss)`.
- `run.py` — trains the model and writes the predictions for the test set.
- `helpers.py` — data loading and submission helpers provided by the course.
- `ablation.py` — ablation study of the pipeline of `run.py` with 5-fold
  cross-validation; the results are in `experiments.md`.

## Running

Requires Python 3 and NumPy.

1. Download `x_train.csv`, `y_train.csv` and `x_test.csv` from the
   [competition page](https://www.aicrowd.com/challenges/epfl-machine-learning-project-1)
   into a `dataset/` folder at the root of the repository.
2. Run `python run.py`. The predictions are written to `submission.csv`.

## Model

`run.py` trains the following model:

- features are kept however often they are missing, since a missing answer
  often means the question was skipped, which is informative; features never
  observed in the training set are dropped;
- features with at most 10 distinct values are treated as categorical and
  one-hot encoded (a missing value gives all zeros);
- the other features are imputed with their training mean, and a missing
  indicator is added for each of them that has missing values;
- constant features are dropped, features are standardized with the training
  mean and standard deviation, and a bias column is added;
- regularized logistic regression is trained by gradient descent
  (`lambda = 1e-5`, `gamma = 0.5`, 1000 iterations, zero initialization);
- since only about 9% of the samples are positive, a threshold of 0.5 gives a
  poor F1 score. The threshold that maximizes F1 is chosen on a 20% validation
  split, then the model is retrained on the whole training set and a test sample
  is predicted positive when its predicted probability exceeds that threshold.

## Tests

The course grading tests are in
[`epfml/ML_course`](https://github.com/epfml/ML_course/tree/main/projects/project1/grading_tests).
From that directory:

```
pytest --github_link <path or GitHub URL of this repository> .
```
