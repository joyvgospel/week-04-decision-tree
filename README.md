# Week 4 – Evaluation and Decision Tree

## Purpose and limitations

This project evaluates small Decision Tree classifiers using scikit-learn's built-in
Wine dataset. It demonstrates the effect of tree depth, compares training and
development performance, selects depth/leaf-size settings using training folds,
and reports one final result on a held-out test set.

The Wine dataset has 178 rows, 13 numeric features and 3 classes. It is a small,
curated teaching dataset. Results on it should not be treated as evidence that a
model will perform equally well on new commercial or real-world wine samples.
A Decision Tree can also be unstable: small changes in data can change its splits.

## Input definitions and method

- Classification input: 13 numeric feature columns from `load_wine()`.
- Classification target: integer class labels 0, 1 and 2.
- Split: stratified 60% training, 20% development and 20% held-out test.
- Fixed random seed: 42, for reproducibility.
- Required comparison: maximum depths 1, 3 and 5 using 5-fold stratified
  cross-validation on the training partition; selection score is macro-F1.
- Additional tuning: `max_depth` in [2, 3, 5, None] and
  `min_samples_leaf` in [1, 2, 4], using stratified training folds only.
- Final evaluation: refit the selected settings on training + development data,
  then evaluate on the held-out test partition once.
- Regression example: explicit actual/predicted numeric arrays; report MAE,
  including a one-item perfect-prediction boundary case.

## Execution order

1. Install dependencies.
2. Run `walkthrough/walkthrough.py` to reproduce the supplied small examples.
3. Run `baseline_run.py`. It saves the first baseline results to
   `outputs/first_successful_run/`.
4. Run `main.py`. It performs the full experiment and saves final evidence to
   `outputs/final_run/`.
5. Inspect `summary.json`, `test_report.csv`, `observations.txt`,
   `final_confusion_matrix.csv` and the PNG figures.

The baseline run is saved separately before the full tuning workflow. Do not
use its test score to choose settings. The final model selection is performed
only using training folds.

## Environment setup (Windows PowerShell)

Open this folder in VS Code and run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

## Run commands

```powershell
python walkthrough/walkthrough.py
python baseline_run.py
python main.py
```

## Outputs

- `outputs/first_successful_run/`: first baseline run evidence, saved before tuning.
- `outputs/final_run/depth_1_3_5_cross_validation.csv`: required depth comparison.
- `outputs/final_run/shallow_vs_unrestricted.csv`: training/development comparison.
- `outputs/final_run/controlled_depth_variation.csv`: changes only tree depth.
- `outputs/final_run/depth_leaf_grid_search.csv`: candidate settings and CV scores.
- `outputs/final_run/final_confusion_matrix.csv`: labeled held-out confusion matrix.
- `outputs/final_run/per_class_scores.csv`: precision, recall and F1 by class.
- `outputs/final_run/manual_class_0_precision_recall.json`: manual one-class calculation.
- `outputs/final_run/regression_metric_cases.csv`: numeric MAE normal and boundary cases.
- `outputs/final_run/test_report.csv`: case ID, input, expected and actual behavior, result.
- `outputs/final_run/observations.txt`: generated interpretation and actual class errors.
- `outputs/final_run/summary.json`: machine-readable summary.
- PNG files: final confusion matrix and selected tree diagram.

## Test strategy and expected properties

The test report does not assume that all model predictions are correct. It checks
properties that must hold regardless of the learned parameters:

1. Confusion matrix shape is 3 x 3 and its cell total equals the number of held-out
   test examples.
2. Every predicted class belongs to the allowed set {0, 1, 2}.
3. Manually calculated Class 0 precision and recall are between 0 and 1.
4. For the numeric normal case, actual MAE is 0.5.
5. For the one-item perfect-prediction boundary case, actual MAE is 0.0.

Floating-point metric checks use a tolerance of 1e-12. The program writes PASS
or FAIL based on the computed result, rather than marking cases passed in advance.

## Manual metric calculation

For the confusion matrix, rows are actual classes and columns are predicted classes.
For Class 0:

- TP = cell (Class 0, Class 0)
- FP = other actual classes predicted as Class 0
- FN = actual Class 0 examples predicted as another class
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)

The code calculates these directly from the confusion matrix and saves the
intermediate counts with the resulting precision and recall.

For the small regression example:
actual = [3, -0.5, 2, 7]
predicted = [2.5, 0, 2, 8]
absolute errors = [0.5, 0.5, 0, 1]
MAE = (0.5 + 0.5 + 0 + 1) / 4 = 0.5.

## Why the final test set is not a tuning dataset

The held-out test set is reserved for estimating the final selected model's
performance on unseen examples. Repeatedly changing depth, leaf size or other
settings after inspecting test results leaks information from the test set into
model selection and makes the final estimate overly optimistic. All parameter
selection therefore uses training folds and development data. The test set is
evaluated only after selection is complete.

## Walkthrough provenance

The Week 3 README and run log available for this project specify:
- Cost = 40 + 3 × distance, evaluated at distances 10 and 30.
- Polynomial terms for a=2 and b=3 through degree 2.
- KNN prediction for query 6 equals 25.
- Threshold outputs at 0.5 and 0.6.

The exact original KNN training array was not present in the retrieved README/log.
The walkthrough uses a transparent two-point reconstruction (x=4,8; y=20,30)
whose two-neighbor prediction at query 6 is 25. This reproduces the stated result
without claiming to have recovered the original hidden input array.

## Data provenance

- Classification data: built-in `sklearn.datasets.load_wine()`. No external
  download or manually collected data.
- Regression data: four explicit numeric actual/predicted values defined in code.
- Walkthrough: supplied educational examples; the KNN input array is explicitly
  documented as a reconstruction because the original array was not provided.
