import pandas as pd
import streamlit as st

from app_pages._shared import WIFI_RATING, read_results, show_training_hint
from config import MODELS, OUTPUT_DIR
from src.data import SERVICES

FACTOR_GROUPS = ("All", "Service", "Passenger", "Trip")


def show_importance_chart(rankings, feature):
    chart_data = rankings.assign(selected=rankings["feature"].eq(feature))
    st.vega_lite_chart(
        chart_data,
        {
            "mark": {"type": "bar", "cornerRadiusEnd": 3, "size": 13},
            "height": max(105, 21 * len(rankings)),
            "encoding": {
                "x": {
                    "field": "mean_macro_f1_decrease",
                    "type": "quantitative",
                    "title": "Mean macro-F1 decrease after shuffling",
                    "axis": {"format": ".3f", "tickCount": 5},
                },
                "y": {
                    "field": "feature",
                    "type": "nominal",
                    "sort": rankings["feature"].tolist(),
                    "title": None,
                    "axis": {"labelLimit": 225, "labelFontSize": 12},
                },
                "color": {
                    "condition": {"test": "datum.selected", "value": "#08766D"},
                    "value": "#8BA4B8",
                },
                "tooltip": [
                    {"field": "feature", "type": "nominal", "title": "Feature"},
                    {"field": "group", "type": "nominal", "title": "Factor group"},
                    {
                        "field": "mean_macro_f1_decrease",
                        "type": "quantitative",
                        "title": "Mean macro-F1 decrease",
                        "format": ".5f",
                    },
                ],
            },
        },
        width="stretch",
        alt=f"Permutation importance by feature, ranked highest to lowest. {feature} is highlighted.",
    )


def show_observed_rates(feature):
    st.subheader("Observed satisfaction")
    st.caption("Survey responses from the training set")
    path = OUTPUT_DIR / "satisfaction_rates.csv"
    if not path.is_file():
        show_training_hint(path)
        return
    rates = pd.read_csv(path, dtype={"value": "string"})
    rates = rates.loc[rates["feature"].eq(feature)].copy()
    if rates.empty:
        st.info("Grouped satisfaction rates are unavailable for this feature.")
        return
    if feature == WIFI_RATING:
        rates["value"] = rates["value"].replace({"0": "0 (N/A)"})
    if feature in SERVICES:
        st.vega_lite_chart(
            rates,
            {
                "height": 205,
                "mark": {"type": "bar", "color": "#08766D", "cornerRadiusEnd": 4},
                "encoding": {
                    "x": {"field": "value", "type": "ordinal", "title": "Rating",
                          "axis": {"labelAngle": 0, "labelLimit": 100}},
                    "y": {"field": "satisfaction_rate", "type": "quantitative",
                          "title": "Satisfied", "scale": {"domain": [0, 1]},
                          "axis": {"format": ".0%"}},
                    "tooltip": [{"field": "value", "title": "Rating", "type": "ordinal"},
                                {"field": "passengers", "type": "quantitative", "format": ","},
                                {"field": "satisfaction_rate", "type": "quantitative", "format": ".1%"}],
                },
            }, alt=f"Training satisfaction by rating for {feature} with sample counts",
        )
    st.table(
        pd.DataFrame({
            "Group": rates["value"].fillna("Missing"),
            "Satisfied": rates["satisfaction_rate"].map("{:.1%}".format),
            "Passengers": rates["passengers"].map("{:,}".format),
        }),
        hide_index=True,
        alt=f"Observed satisfaction rates and passenger counts for {feature}",
    )


def show_insights(rankings):
    group = st.segmented_control(
        "Factor group", FACTOR_GROUPS, default="Service", required=True, key="factor_group",
    )
    if group and group != "All":
        rankings = rankings.loc[rankings["group"].eq(group.lower())]
    if rankings.empty:
        st.info("No features are available for this factor group.")
        return

    chart_side, rates_side = st.columns([3, 2])
    chart_card = chart_side.container(border=True)
    with rates_side.container(border=True):
        feature = st.selectbox(
            "Feature to explore", rankings["feature"].tolist(), key=f"insight_feature_{group}",
        )
        if feature:
            show_observed_rates(feature)
    with chart_card:
        st.subheader("Feature importance")
        show_importance_chart(rankings, feature)
        st.caption("Feature importance shows what the model relies on and does not establish causation.")


st.header("Satisfaction Insights")
st.caption(f"Permutation importance for {MODELS[read_results()['default_model']]} on a fixed test sample.")
path = OUTPUT_DIR / "feature_importance.csv"
if path.is_file():
    show_insights(pd.read_csv(path).sort_values("mean_macro_f1_decrease", ascending=False))
else:
    show_training_hint(path)
