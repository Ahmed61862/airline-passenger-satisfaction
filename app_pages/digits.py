"""Display the saved Digits experiment without fitting or loading estimators."""
import json

import streamlit as st

from app_pages._heatmap import TITLES, show_heatmap
from config import DIGITS_RESULTS

st.title("Classification multiclasse — Digits")
st.write("Démonstration complémentaire · Reconnaître un chiffre manuscrit de 0 à 9 "
         "sur une image de 8 × 8 pixels. Les deux modèles sont comparés sur les mêmes images.")
if not DIGITS_RESULTS.is_file():
    st.info("Générez les résultats Digits depuis le dossier du projet.")
    st.code("& $airlinePython -m src.train_digits", language="powershell")
    st.stop()

report = json.loads(DIGITS_RESULTS.read_text(encoding="utf-8"))
sizes = report["sizes"]
models = report["models"]
for col, (key, title) in zip(st.columns(3), [
    ("train", "Entraînement · 60 %"), ("validation", "Validation · 20 %"), ("test", "Test · 20 %")
], strict=True):
    col.metric(title, f"{sizes[key]:,}".replace(",", " "), border=True)

st.subheader("Matrices de confusion sur le test")
st.caption("Chaque case indique un nombre d’images. La diagonale regroupe les chiffres correctement reconnus.")
matrices = [models[key]["confusion_matrix"] for key in TITLES]
for matrix in matrices:
    if (report["labels"] != list(range(10)) or len(matrix) != 10
            or any(len(row) != 10 for row in matrix) or sum(map(sum, matrix)) != sizes["test"]):
        st.error("Les matrices Digits ne correspondent pas aux dix classes et au test enregistré.")
        st.stop()
maximum = max(max(row) for matrix in matrices for row in matrix)
for column, (key, title) in zip(st.columns(2), TITLES.items(), strict=True):
    scores = models[key]
    with column.container(border=True):
        st.markdown(f"#### {title}")
        accuracy = f"{scores['accuracy']:.2%}".replace(".", ",")
        macro = f"{scores['macro_f1']:.4f}".replace(".", ",")
        st.write(f"**Accuracy {accuracy}**　 ·　 **Macro-F1 {macro}**")
        show_heatmap(scores["confusion_matrix"], maximum, title)
        params = " · ".join(f"{k} = {v}" for k, v in scores["params"].items())
        st.caption(f"{params} · Macro-F1 de validation {scores['validation_macro_f1']:.4f}")

gap = models["logistic_regression"]["accuracy"] - models["decision_tree"]["accuracy"]
if gap:
    leader = "La régression logistique" if gap > 0 else "L’arbre de décision"
    st.write(f"{leader} obtient {abs(gap) * 100:.2f} points d’accuracy de plus sur le test Digits.")
st.caption("Découpage stratifié avec la graine 42. Réglages choisis sur la validation, "
           "puis réentraînement sur les deux premiers jeux réunis. "
           "Les scores Digits et Airline portent sur des tâches différentes.")
