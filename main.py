from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "final_run"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
LABELS = [0, 1, 2]
CLASS_NAMES = ["class_0", "class_1", "class_2"]


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def make_stratified_split(X, y):
    """Create a reproducible 60/20/20 stratified train/development/test split."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=SEED, stratify=y
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )
    return X_train, X_dev, X_test, y_train, y_dev, y_test


def depth_fold_experiment(X_train, y_train):
    """Compare the required depths 1, 3 and 5 on stratified training folds."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for depth in (1, 3, 5):
        estimator = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
        scores = cross_val_score(
            estimator, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1
        )
        rows.append({
            "max_depth": depth,
            "fold_scores_macro_f1": [float(v) for v in scores],
            "mean_macro_f1": float(scores.mean()),
            "std_macro_f1": float(scores.std()),
        })
    result = pd.DataFrame(rows).sort_values("mean_macro_f1", ascending=False)
    result.to_json(OUT / "depth_1_3_5_cross_validation.json", orient="records", indent=2)
    result.to_csv(OUT / "depth_1_3_5_cross_validation.csv", index=False)
    return result


def shallow_unrestricted_comparison(X_train, y_train, X_dev, y_dev):
    rows = []
    fitted = {}
    candidates = {
        "shallow_depth_3": DecisionTreeClassifier(max_depth=3, random_state=SEED),
        "unrestricted": DecisionTreeClassifier(max_depth=None, random_state=SEED),
    }
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        dev_pred = model.predict(X_dev)
        fitted[name] = model
        rows.append({
            "model": name,
            "train_accuracy": float(accuracy_score(y_train, train_pred)),
            "development_accuracy": float(accuracy_score(y_dev, dev_pred)),
            "train_macro_f1": float(f1_score(y_train, train_pred, average="macro")),
            "development_macro_f1": float(f1_score(y_dev, dev_pred, average="macro")),
            "tree_depth": int(model.get_depth()),
            "leaf_count": int(model.get_n_leaves()),
        })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "shallow_vs_unrestricted.csv", index=False)
    return result, fitted


def controlled_depth_variation(X_train, y_train, X_dev, y_dev):
    """Change only max_depth; keep split, seed and all other settings fixed."""
    rows = []
    for depth in (1, 3, 5, None):
        model = DecisionTreeClassifier(
            max_depth=depth, min_samples_leaf=1, random_state=SEED
        )
        model.fit(X_train, y_train)
        rows.append({
            "max_depth": "unrestricted" if depth is None else depth,
            "train_macro_f1": float(
                f1_score(y_train, model.predict(X_train), average="macro")
            ),
            "development_macro_f1": float(
                f1_score(y_dev, model.predict(X_dev), average="macro")
            ),
            "train_development_gap": float(
                f1_score(y_train, model.predict(X_train), average="macro")
                - f1_score(y_dev, model.predict(X_dev), average="macro")
            ),
        })
    pd.DataFrame(rows).to_csv(OUT / "controlled_depth_variation.csv", index=False)
    return rows


def tune_on_training_folds(X_train, y_train):
    """Tune depth and leaf size using training folds only, not the test set."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    grid = {
        "max_depth": [2, 3, 5, None],
        "min_samples_leaf": [1, 2, 4],
    }
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=SEED),
        param_grid=grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        return_train_score=True,
        refit=True,
    )
    search.fit(X_train, y_train)
    results = pd.DataFrame(search.cv_results_)[[
        "param_max_depth", "param_min_samples_leaf",
        "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"
    ]].rename(columns={
        "param_max_depth": "max_depth",
        "param_min_samples_leaf": "min_samples_leaf",
        "mean_train_score": "mean_train_macro_f1",
        "mean_test_score": "mean_cv_macro_f1",
        "std_test_score": "std_cv_macro_f1",
        "rank_test_score": "rank",
    })
    results.to_csv(OUT / "depth_leaf_grid_search.csv", index=False)
    return search, results


def manual_class_metrics_from_cm(cm, class_index):
    """Calculate one class's precision and recall directly from confusion counts."""
    tp = int(cm[class_index, class_index])
    fp = int(cm[:, class_index].sum() - tp)
    fn = int(cm[class_index, :].sum() - tp)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "class": CLASS_NAMES[class_index],
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "manual_precision": precision,
        "manual_recall": recall,
    }


def regression_metric_cases():
    """Normal and boundary cases for the small numeric MAE example."""
    cases = [
        {
            "case_id": "REG-01-normal",
            "actual": [3.0, -0.5, 2.0, 7.0],
            "predicted": [2.5, 0.0, 2.0, 8.0],
            "expected_mae": 0.5,
        },
        {
            "case_id": "REG-02-perfect-boundary",
            "actual": [0.0],
            "predicted": [0.0],
            "expected_mae": 0.0,
        },
    ]
    results = []
    for case in cases:
        actual = np.asarray(case["actual"], dtype=float)
        predicted = np.asarray(case["predicted"], dtype=float)
        mae = float(mean_absolute_error(actual, predicted))
        results.append({
            **case,
            "actual_mae": mae,
            "passed": bool(np.isclose(mae, case["expected_mae"], atol=1e-12)),
        })
    return results


def final_test_evaluation(best_params, X_train, y_train, X_dev, y_dev, X_test, y_test, feature_names):
    """Refit on train+development, then inspect the held-out test set once."""
    X_fit = pd.concat([X_train, X_dev], axis=0)
    y_fit = pd.concat([y_train, y_dev], axis=0)
    model = DecisionTreeClassifier(**best_params, random_state=SEED)
    model.fit(X_fit, y_fit)
    prediction = model.predict(X_test)

    cm = confusion_matrix(y_test, prediction, labels=LABELS)
    assert int(cm.sum()) == len(y_test), "Confusion matrix total must equal test sample count."

    metrics = {
        "accuracy": float(accuracy_score(y_test, prediction)),
        "macro_precision": float(precision_score(y_test, prediction, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, prediction, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, prediction, average="macro", zero_division=0)),
    }

    cm_frame = pd.DataFrame(
        cm,
        index=[f"actual_{name}" for name in CLASS_NAMES],
        columns=[f"predicted_{name}" for name in CLASS_NAMES],
    )
    cm_frame.to_csv(OUT / "final_confusion_matrix.csv")
    pd.DataFrame(classification_report(
        y_test, prediction, labels=LABELS, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0
    )).transpose().to_csv(OUT / "per_class_scores.csv")
    (OUT / "classification_report.txt").write_text(
        classification_report(
            y_test, prediction, labels=LABELS,
            target_names=CLASS_NAMES, zero_division=0
        ),
        encoding="utf-8",
    )
    pd.DataFrame({
        "actual_class": y_test.to_numpy(),
        "predicted_class": prediction,
    }).to_csv(OUT / "held_out_test_predictions.csv", index=False)

    manual = manual_class_metrics_from_cm(cm, 0)
    save_json(OUT / "manual_class_0_precision_recall.json", manual)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm)
    ax.set_title("Held-out test confusion matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticks(range(3), CLASS_NAMES)
    ax.set_yticks(range(3), CLASS_NAMES)
    for (r, c), value in np.ndenumerate(cm):
        ax.text(c, r, str(value), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUT / "final_confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(17, 9))
    plot_tree(
        model, feature_names=list(feature_names), class_names=CLASS_NAMES,
        filled=True, rounded=True, fontsize=7, ax=ax
    )
    ax.set_title("Selected Decision Tree")
    fig.tight_layout()
    fig.savefig(OUT / "selected_tree.png", dpi=160)
    plt.close(fig)

    return model, prediction, cm, metrics, manual


def build_test_report(y_test, prediction, cm, manual, regression_cases):
    """Case-based evidence; outcomes are computed, not pre-declared as passed."""
    rows = []
    # Case 1: matrix dimensions and count property.
    rows.append({
        "case_id": "CLS-01-confusion-matrix-count",
        "input": f"held-out labels and predictions; n={len(y_test)}",
        "expected_behavior": "3x3 matrix; sum equals held-out sample count",
        "actual_behavior": f"shape={cm.shape}; sum={int(cm.sum())}; test_n={len(y_test)}",
        "result": "PASS" if cm.shape == (3, 3) and int(cm.sum()) == len(y_test) else "FAIL",
    })
    # Case 2: only valid Wine class IDs may be predicted.
    allowed = set(LABELS)
    actual_classes = set(int(v) for v in np.unique(prediction))
    rows.append({
        "case_id": "CLS-02-allowed-class-membership",
        "input": sorted(actual_classes),
        "expected_behavior": "Every predicted label belongs to {0, 1, 2}",
        "actual_behavior": f"predicted labels={sorted(actual_classes)}",
        "result": "PASS" if actual_classes.issubset(allowed) else "FAIL",
    })
    # Case 3: manual precision/recall calculations are bounded and defined.
    rows.append({
        "case_id": "CLS-03-manual-class-0-metrics",
        "input": manual,
        "expected_behavior": "Precision and recall each lie in [0, 1]",
        "actual_behavior": (
            f"precision={manual['manual_precision']:.6f}; "
            f"recall={manual['manual_recall']:.6f}"
        ),
        "result": (
            "PASS" if 0 <= manual["manual_precision"] <= 1
            and 0 <= manual["manual_recall"] <= 1 else "FAIL"
        ),
    })
    for case in regression_cases:
        rows.append({
            "case_id": case["case_id"],
            "input": f"actual={case['actual']}; predicted={case['predicted']}",
            "expected_behavior": f"MAE={case['expected_mae']}",
            "actual_behavior": f"MAE={case['actual_mae']}",
            "result": "PASS" if case["passed"] else "FAIL",
        })
    pd.DataFrame(rows).to_csv(OUT / "test_report.csv", index=False)
    return rows


def main():
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target
    X_train, X_dev, X_test, y_train, y_dev, y_test = make_stratified_split(X, y)

    split_info = {
        "dataset": "sklearn.datasets.load_wine()",
        "rows": len(X),
        "features": X.shape[1],
        "classes": int(y.nunique()),
        "split": "stratified 60% train / 20% development / 20% held-out test",
        "random_state": SEED,
        "train_rows": len(X_train),
        "development_rows": len(X_dev),
        "held_out_test_rows": len(X_test),
    }
    save_json(OUT / "split_strategy.json", split_info)

    depth_results = depth_fold_experiment(X_train, y_train)
    shallow_results, _ = shallow_unrestricted_comparison(X_train, y_train, X_dev, y_dev)
    controlled_results = controlled_depth_variation(X_train, y_train, X_dev, y_dev)
    search, grid_results = tune_on_training_folds(X_train, y_train)

    model, prediction, cm, metrics, manual = final_test_evaluation(
        search.best_params_, X_train, y_train, X_dev, y_dev,
        X_test, y_test, X.columns
    )
    regression_cases = regression_metric_cases()
    regression_frame = pd.DataFrame(regression_cases)
    regression_frame.to_csv(OUT / "regression_metric_cases.csv", index=False)
    test_rows = build_test_report(y_test, prediction, cm, manual, regression_cases)

    errors = []
    for actual_class in LABELS:
        for predicted_class in LABELS:
            count = int(cm[actual_class, predicted_class])
            if actual_class != predicted_class and count:
                errors.append({
                    "actual_class": CLASS_NAMES[actual_class],
                    "predicted_class": CLASS_NAMES[predicted_class],
                    "count": count,
                })

    observations = [
        "WEEK 4 ACTUAL OBSERVATIONS",
        "==========================",
        f"Best required depth (1, 3, 5) by training-fold macro-F1: {int(depth_results.iloc[0]['max_depth'])}.",
        f"Grid-search selected parameters: {search.best_params_}.",
        f"Held-out test accuracy: {metrics['accuracy']:.6f}.",
        f"Held-out test macro-F1: {metrics['macro_f1']:.6f}.",
        f"Manually calculated Class 0 precision: {manual['manual_precision']:.6f}.",
        f"Manually calculated Class 0 recall: {manual['manual_recall']:.6f}.",
        f"Confusion matrix total: {int(cm.sum())}; held-out samples: {len(y_test)}.",
        "Class errors from actual held-out predictions:",
        json.dumps(errors, indent=2),
        "Interpretation: compare train and development scores. A large positive train-development gap is a warning that a tree may be overfitting.",
        "Limitation: the Wine dataset is small and curated; results on it do not establish performance on real-world wine samples.",
        "The held-out test set was used only after model selection. It was not a tuning dataset.",
    ]
    (OUT / "observations.txt").write_text("\n".join(observations) + "\n", encoding="utf-8")

    summary = {
        "split": split_info,
        "best_depth_from_required_comparison": int(depth_results.iloc[0]["max_depth"]),
        "best_grid_parameters": {
            "max_depth": search.best_params_["max_depth"],
            "min_samples_leaf": search.best_params_["min_samples_leaf"],
        },
        "best_training_cv_macro_f1": float(search.best_score_),
        "selected_tree_depth": int(model.get_depth()),
        "selected_tree_leaf_count": int(model.get_n_leaves()),
        "held_out_test_metrics": metrics,
        "manual_class_0_metrics": manual,
        "regression_metric_cases": regression_cases,
        "class_errors": errors,
        "test_cases_all_passed": all(row["result"] == "PASS" for row in test_rows),
    }
    save_json(OUT / "summary.json", summary)

    print("WEEK 4 DECISION TREE EXPERIMENT COMPLETE")
    print(json.dumps(summary, indent=2))
    print("\nSHALLOW VS UNRESTRICTED")
    print(shallow_results.to_string(index=False))
    print("\nCONTROLLED DEPTH VARIATION")
    print(pd.DataFrame(controlled_results).to_string(index=False))
    print("\nTEST REPORT")
    print(pd.DataFrame(test_rows)[["case_id", "result"]].to_string(index=False))
    if not summary["test_cases_all_passed"]:
        raise SystemExit("One or more test-report cases failed.")


if __name__ == "__main__":
    main()
