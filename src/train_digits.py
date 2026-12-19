"""Train the complementary Digits experiment independently of Airline."""
import json

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import C_VALUES, DIGITS_RESULTS, DIGITS_TREE_GRID, MODEL_DIR, SEED


def split_indices(y):
    """Hold out 20%, then take a quarter of the remaining 80% for validation."""
    development, test = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=y[development], random_state=SEED
    )
    if len(np.unique(np.concatenate([train, validation, test]))) != len(y):
        raise ValueError("Invalid Digits partition")
    return train, validation, test


def select_models(x, y, train, validation):
    """Fit fresh pipelines on train and freeze each winner before test evaluation."""
    candidates = {
        "logistic_regression": (StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED),
                                {"C": C_VALUES}),
        "decision_tree": ("passthrough", DecisionTreeClassifier(random_state=SEED), DIGITS_TREE_GRID),
    }
    winners, trials = {}, {}
    for name, (transform, classifier, grid) in candidates.items():
        pipeline = Pipeline([("pixels", transform), ("classifier", classifier)])
        trials[name] = []
        best = -1
        for params in ParameterGrid(grid):
            candidate = clone(pipeline)
            candidate.named_steps["classifier"].set_params(**params)
            candidate.fit(x[train], y[train])
            score = f1_score(y[validation], candidate.predict(x[validation]), average="macro")
            trials[name].append({"params": params, "validation_macro_f1": float(score)})
            if score > best:
                best = score
                winners[name] = clone(candidate)
    return winners, trials


def main():
    x, y = load_digits(return_X_y=True)
    train, validation, test = split_indices(y)
    winners, trials = select_models(x, y, train, validation)
    development = np.concatenate([train, validation])
    for pipeline in winners.values():
        pipeline.fit(x[development], y[development])

    labels = list(range(10))
    sizes = dict(train=len(train), validation=len(validation), test=len(test))
    report = dict(seed=SEED, sizes=sizes, labels=labels, trials=trials, models={})
    print(sizes)
    model_dir = MODEL_DIR / "digits"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, pipeline in winners.items():
        prediction = pipeline.predict(x[test])
        matrix = confusion_matrix(y[test], prediction, labels=labels)
        if matrix.shape != (10, 10) or matrix.sum() != len(test):
            raise ValueError(f"Invalid test matrix for {name}")
        choice = max(trials[name], key=lambda row: row["validation_macro_f1"])
        scores = dict(**choice, accuracy=float(accuracy_score(y[test], prediction)),
                      macro_f1=float(f1_score(y[test], prediction, average="macro")))
        print(name, scores)
        report["models"][name] = dict(**scores, confusion_matrix=matrix.tolist())
        joblib.dump(pipeline, model_dir / f"{name}.pkl")
    DIGITS_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    DIGITS_RESULTS.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
