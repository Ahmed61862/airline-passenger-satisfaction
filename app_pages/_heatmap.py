import pandas as pd
import streamlit as st

TITLES = {"logistic_regression": "Régression logistique", "decision_tree": "Arbre de décision"}


def matrix_cells(matrix, percentages):
    """Keep full precision for the colour scale and round only the visible labels."""
    cells = []
    for i, row in enumerate(matrix):
        total = sum(row)
        for j, count in enumerate(row):
            value = 100 * count / total if percentages else count
            label = (f"{value:.1f} %".replace(".", ",") if percentages
                     else f"{count:,}".replace(",", " "))
            cells.append({"actual": i, "predicted": j, "value": value, "label": label})
    return pd.DataFrame(cells)


def show_heatmap(matrix, maximum, name, percentages=False):
    """Draw a square matrix with real classes down the rows and a common blue scale."""
    cells = matrix_cells(matrix, percentages)
    binary = len(matrix) == 2
    scale = {"domain": [0, maximum], "range": ["#EAF5FA", "#064763"], "nice": False}

    def axis(field, title):
        return {
            "field": field, "type": "ordinal", "sort": list(range(len(matrix))),
            "axis": {"title": title, "titleFontSize": 17, "titlePadding": 10,
                     "labelFontSize": 18, "labelAngle": 0, "labelPadding": 8,
                     "labelOverlap": False, "values": list(range(len(matrix))),
                     "ticks": False, "domain": False},
        }

    st.vega_lite_chart(cells, {
        "height": 250 if binary else 370,
        "encoding": {
            "x": axis("predicted", "Classe prédite"),
            "y": axis("actual", "Classe réelle"),
        },
        "layer": [
            {"mark": {"type": "rect", "stroke": "white", "strokeWidth": 3 if binary else 1},
             "encoding": {"color": {
                 "field": "value", "type": "quantitative", "legend": None, "scale": scale,
             }}},
            {"mark": {"type": "text", "fontSize": 28 if binary else 15, "fontWeight": "bold"},
             "encoding": {
                 "text": {"field": "label", "type": "nominal"},
                 "color": {"condition": {"test": f"datum.value >= {0.6 * maximum}",
                                         "value": "white"}, "value": "#092F44"},
             }},
        ],
    }, alt=f"{name} sur le test, par classe réelle en ligne et prédite en colonne.")
