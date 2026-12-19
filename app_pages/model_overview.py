import pandas as pd
import streamlit as st

from app_pages._shared import read_results, show_training_hint
from config import BASELINE, MODELS, OUTPUT_DIR

DISPLAY = {**MODELS, BASELINE: "Majority baseline"}
METRICS = {
    "Accuracy": ("accuracy", ".2%"),
    "Macro-F1": ("macro_f1", ".4f"),
    "ROC-AUC": ("roc_auc", ".4f"),
}


def show_overview(results):
    fitted = results[results["default_model"]]
    values = [
        (label, format(fitted[key], spec))
        for label, (key, spec) in METRICS.items()
    ]
    values.append(("Test Passengers", f"{results['test_rows']:,}"))
    for card, (label, value) in zip(st.columns(4), values, strict=True):
        card.metric(label, value, border=True)

    matrix_panel, baseline_panel = st.columns(2)
    with matrix_panel.container(border=True):
        st.subheader("Confusion matrix")
        st.caption("Rows show actual classes. Columns show predicted classes.")
        labels = [label.capitalize() for label in results["confusion_matrix_label_order"]]
        matrix = pd.DataFrame(
            fitted["confusion_matrix"],
            index=labels,
            columns=[f"Predicted {label.lower()}" for label in labels],
        ).map(lambda count: f"{count:,}")
        matrix.insert(0, "Actual class", labels)
        st.table(matrix, hide_index=True, alt="Held-out confusion matrix for the validation winner")

    with baseline_panel.container(border=True):
        st.subheader("Baseline comparison")
        st.caption("All models were evaluated on the same test passengers.")
        comparison = pd.DataFrame([
            {
                "Metric": label,
                **{name: format(results[key][metric], spec) for key, name in DISPLAY.items()},
            }
            for label, (metric, spec) in METRICS.items()
        ])
        st.table(comparison, hide_index=True, alt="Test scores for both classifiers and the majority baseline")


def show_model_details(results):
    st.subheader("Fixed validation split")
    st.caption(
        f"{results['train_rows']:,} training passengers and {results['validation_rows']:,} "
        "validation passengers. Each selected model was then refitted on both sets."
    )
    path = OUTPUT_DIR / "validation_results.csv"
    if path.is_file():
        st.dataframe(
            pd.read_csv(path).sort_values("validation_macro_f1", ascending=False),
            hide_index=True,
            column_config={"validation_macro_f1": st.column_config.NumberColumn(
                "Validation macro-F1", format="%.6f")},
            alt="Validation scores by model, arrival delay strategy and hyperparameters",
        )
    else:
        show_training_hint(path)

    st.subheader("Full test metrics")
    rows = [
        {"Model": name, "Class or average": group.capitalize(), **scores}
        for key, name in DISPLAY.items()
        for group, scores in results[key]["per_class"].items()
        if isinstance(scores, dict)
    ]
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        height="content",
        column_config={
            "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
            "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
            "f1-score": st.column_config.NumberColumn("F1", format="%.4f"),
            "support": st.column_config.NumberColumn("Passengers", format="localized", step=1),
        },
        alt="Precision, recall, F1, and support by class and average for all models",
    )


st.header("Model Overview")
results = read_results()
st.caption(f"Test performance of {MODELS[results['default_model']]} selected by validation macro-F1.")
show_overview(results)
details = st.expander("Model details", on_change="rerun")
if details.open:
    with details:
        show_model_details(results)
