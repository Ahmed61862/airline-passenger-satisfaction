import streamlit as st

st.set_page_config(
    page_title="Flight Experience Analytics",
    page_icon=":material/flight:",
    layout="wide",
)

page = st.navigation([
    st.Page(
        "app_pages/model_overview.py",
        title="Model Overview",
        icon=":material/dashboard:",
        help="Review held-out model performance and compare it with the majority baseline.",
        default=True,
    ),
    st.Page(
        "app_pages/model_comparison.py",
        title="Model Comparison",
        icon=":material/compare_arrows:",
    ),
    st.Page(
        "app_pages/digits.py",
        title="Classification multiclasse — Digits",
        icon=":material/grid_on:",
    ),
    st.Page(
        "app_pages/satisfaction_insights.py",
        title="Satisfaction Insights",
        icon=":material/bar_chart:",
        help="Explore feature rankings and observed satisfaction by passenger group.",
    ),
    st.Page(
        "app_pages/passenger_simulator.py",
        title="Passenger Simulator",
        icon=":material/flight_takeoff:",
        help="Change a test passenger's trip and ratings to see the model's prediction.",
    ),
])

if page.url_path != "digits":
    st.title("Flight Experience Analytics")
page.run()
