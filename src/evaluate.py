import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from config import SEED
from src.data import FEATURE_GROUPS, LABELS
from src.preprocessing import model_input_columns


def metrics(model, features, labels):
    predicted = model.predict(features)
    return {
        "accuracy": accuracy_score(labels, predicted),
        "macro_f1": f1_score(labels, predicted, labels=list(LABELS.values()), average="macro"),
        "roc_auc": roc_auc_score(labels, model.predict_proba(features)[:, 1]),
        "confusion_matrix": confusion_matrix(
            labels, predicted, labels=list(LABELS.values())
        ).tolist(),
        "per_class": classification_report(
            labels, predicted, labels=list(LABELS.values()), target_names=list(LABELS),
            output_dict=True, zero_division=0,
        ),
    }


def save_interpretation(model, features, labels, output):
    """Rank original columns by permutation importance."""
    sample = features[model_input_columns(model)].sample(
        n=min(5000, len(features)), random_state=SEED
    )
    result = permutation_importance(
        model, sample, labels.loc[sample.index], scoring="f1_macro",
        n_repeats=5, random_state=SEED,
    )
    importance = pd.DataFrame({
        "feature": sample.columns,
        "mean_macro_f1_decrease": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("mean_macro_f1_decrease", ascending=False)
    group_by_feature = {
        feature: group for group, columns in FEATURE_GROUPS.items() for feature in columns
    }
    importance.insert(1, "group", importance["feature"].map(group_by_feature))
    importance.to_csv(output / "feature_importance.csv", index=False)

    ax = importance.head(10).iloc[::-1].plot.barh(
        x="feature", y="mean_macro_f1_decrease", legend=False, figsize=(9, 5)
    )
    ax.set(xlabel="Mean macro-F1 decrease after shuffling", ylabel="")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "feature_importance.png", dpi=160)
    plt.close(ax.figure)



def save_coefficients(model, output):
    columns = model.named_steps["preprocess"].get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]
    pd.DataFrame({"encoded_feature": columns, "coefficient": coefficients}).to_csv(
        output / "coefficients.csv", index=False
    )


def save_confusion_matrix(matrix, output):
    figure, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ConfusionMatrixDisplay(
        confusion_matrix=pd.DataFrame(matrix).to_numpy(), display_labels=list(LABELS)
    ).plot(ax=ax, colorbar=False)
    figure.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(figure)
