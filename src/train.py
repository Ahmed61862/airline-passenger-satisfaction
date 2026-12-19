import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid

from config import BASELINE, C_VALUES, MODELS, TREE_GRID
from src.model import build_model


def candidates():
    yield BASELINE, "unused", {}, DummyClassifier(strategy="most_frequent")
    grids = {"logistic_regression": {"C": C_VALUES}, "decision_tree": TREE_GRID}
    for name, grid in grids.items():
        for strategy in ("median", "drop"):
            for params in ParameterGrid(grid):
                yield name, strategy, params, build_model(name, strategy == "median", params)


def train_models(train_x, train_y, val_x, val_y):
    """Freeze choices using validation alone, then refit fresh pipelines."""
    rows, selected, winners = [], {}, {}
    for name, delay, params, model in candidates():
        model.fit(train_x, train_y)
        score = f1_score(val_y, model.predict(val_x), average="macro")
        row = dict(model=name, arrival_delay=delay, **params, validation_macro_f1=score)
        rows.append(row)
        if name not in selected or score > selected[name]["validation_macro_f1"]:
            selected[name] = row
            winners[name] = clone(model)

    default = max(MODELS, key=lambda key: selected[key]["validation_macro_f1"])
    features = pd.concat([train_x, val_x], ignore_index=True)
    labels = pd.concat([train_y, val_y], ignore_index=True)
    for model in winners.values():
        model.fit(features, labels)
    return winners, default, selected, pd.DataFrame(rows)
