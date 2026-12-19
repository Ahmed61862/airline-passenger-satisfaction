from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import SEED
from src.preprocessing import build_preprocessor


def build_model(name, keep_delay, params):
    """Use the same encoding and imputation, scaling only for regression."""
    if name == "logistic_regression":
        classifier = LogisticRegression(max_iter=1000, random_state=SEED, **params)
    elif name == "decision_tree":
        classifier = DecisionTreeClassifier(random_state=SEED, **params)
    else:
        raise ValueError(name)
    return Pipeline([
        ("preprocess", build_preprocessor(keep_delay, name == "logistic_regression")),
        ("classifier", classifier),
    ])
