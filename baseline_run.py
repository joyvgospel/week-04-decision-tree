from pathlib import Path
import json
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "first_successful_run"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42

def main():
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, random_state=SEED, stratify=y
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for depth in (1, 3, 5):
        tree = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
        scores = cross_val_score(tree, X_train, y_train, cv=cv, scoring="f1_macro")
        rows.append({"depth": depth, "mean_training_fold_macro_f1": float(scores.mean())})
    pd.DataFrame(rows).to_csv(OUT / "initial_depth_results.csv", index=False)

    first_model = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(X_train, y_train)
    pred = first_model.predict(X_test)
    cm = confusion_matrix(y_test, pred)
    assert cm.sum() == len(y_test)
    result = {
        "first_successful_configuration": {"max_depth": 3, "random_state": SEED},
        "test_accuracy_for_baseline_record_only": float(accuracy_score(y_test, pred)),
        "test_macro_f1_for_baseline_record_only": float(f1_score(y_test, pred, average="macro")),
        "confusion_matrix": cm.tolist(),
        "note": "Saved as the first baseline run before running the later depth/leaf grid search. Do not use this baseline test score to tune.",
    }
    (OUT / "baseline_run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
