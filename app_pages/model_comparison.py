"""Present the frozen validation choices and held-out evaluation."""
import pandas as pd
import streamlit as st

from app_pages._heatmap import TITLES, show_heatmap
from app_pages._shared import read_results, saved_model, show_training_hint
from config import BASELINE, MODELS, OUTPUT_DIR


def show_tree():
    model = saved_model("decision_tree")
    names = model.named_steps["preprocess"].get_feature_names_out()
    tree = model.named_steps["classifier"].tree_

    def node(index, branch):
        with st.container(border=True):
            st.caption(branch)
            if tree.children_left[index] != -1:
                feature = names[tree.feature[index]].split("__", 1)[-1]
                if "_" in feature and tree.threshold[index] == 0.5:
                    field, category = feature.split("_", 1)
                    st.markdown(f"**{field} ≠ {category}**")
                else:
                    st.markdown(f"**{feature} ≤ {tree.threshold[index]:g}**")
            else:
                st.markdown("**Leaf**")
            share = tree.value[index, 0, 1] / tree.value[index, 0].sum()
            st.write(f"{tree.n_node_samples[index]:,} passengers · {share:.1%} satisfied")

    st.subheader("First two levels of the fitted tree")
    st.caption("Excerpt only. Follow the left branch when the condition is true. "
               "Percentages describe the refit sample at each node.")
    node(0, "Level 1 · Root")
    if tree.children_left[0] != -1:
        left, right = st.columns(2)
        with left:
            node(tree.children_left[0], "↙ Yes · Level 2")
        with right:
            node(tree.children_right[0], "↘ No · Level 2")


st.header("Model Comparison")
results = read_results()
summary = OUTPUT_DIR / "split_summary.csv"
if not summary.exists():
    show_training_hint(summary)
    st.stop()
st.table(pd.read_csv(summary), hide_index=True, alt="Passenger counts and class percentages by split")
st.caption("No shared passenger IDs. The original training set was split 80/20 by satisfaction.")
st.subheader("Validation choices")
for key, label in MODELS.items():
    choice = results["selected"][key]
    params = ", ".join(f"{k} = {v}" for k, v in choice.items()
                       if k not in ("model", "validation_macro_f1"))
    badge = " · default" if key == results["default_model"] else ""
    st.write(f"**{label}{badge}** · macro-F1 {choice['validation_macro_f1']:.5f} · {params}")

st.subheader("Test scores after refitting")
names = {BASELINE: "Majority baseline", **MODELS}
scores = pd.DataFrame([
    {"Model": name, "Metric": label, "Score": results[key][metric]}
    for key, name in names.items()
    for metric, label in [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("roc_auc", "ROC-AUC")]
])
st.vega_lite_chart(scores, {
    "height": 260,
    "encoding": {
        "x": {"field": "Metric", "type": "nominal", "title": None, "axis": {"labelAngle": 0}},
        "xOffset": {"field": "Model", "sort": list(names.values()), "type": "nominal"},
        "y": {"field": "Score", "type": "quantitative", "scale": {"domain": [0, 1.08]}},
        "tooltip": [{"field": "Model", "type": "nominal"},
                    {"field": "Score", "type": "quantitative", "format": ".5f"}],
    },
    "layer": [
        {"mark": {"type": "bar", "cornerRadiusEnd": 4}, "encoding": {
            "color": {"field": "Model", "type": "nominal", "legend": {"orient": "top", "title": None},
                      "scale": {"domain": list(names.values()), "range": ["#93A6B6", "#3869B5", "#08766D"]}}}},
        {"mark": {"type": "text", "dy": -9}, "encoding": {
            "text": {"field": "Score", "type": "quantitative", "format": ".4f"}}},
    ],
}, alt="Accuracy, macro-F1 and ROC-AUC for all three models on the same test set")

st.subheader("Matrices de confusion sur le test")
st.write("**0** = Neutre ou insatisfait · **1** = Satisfait")
matrices = {key: results[key]["confusion_matrix"] for key in MODELS}
view = st.segmented_control(
    "Affichage des matrices", ["Effectifs", "Pourcentage par classe réelle"],
    default="Effectifs", required=True, key="matrix_view", label_visibility="collapsed",
)
percentages = view == "Pourcentage par classe réelle"
if percentages:
    st.caption("Chaque ligne représente 100 % des passagers de la classe réelle.")
maximum = 100 if percentages else max(max(row) for matrix in matrices.values() for row in matrix)
for column, (key, matrix) in zip(st.columns(2), matrices.items(), strict=True):
    with column.container(border=True):
        st.markdown(f"#### {TITLES[key]}")
        total = sum(map(sum, matrix))
        correct = matrix[0][0] + matrix[1][1]
        if (total != results["test_rows"] or not total
                or round(correct / total, 4) != round(results[key]["accuracy"], 4)):
            st.error("La matrice ne correspond pas aux résultats du test sauvegardés.")
            continue
        if percentages and any(sum(row) == 0 for row in matrix):
            st.error("Une classe réelle est absente du test. Pourcentage non défini.")
            continue
        show_heatmap(matrix, maximum, TITLES[key], percentages)
        accuracy = f"{correct / total:.2%}".replace(".", ",")
        st.write(f"**Accuracy · {accuracy}**")
st.write("La diagonale contient les prédictions correctes. Les deux autres cases montrent les erreurs du modèle.")
show_tree()
