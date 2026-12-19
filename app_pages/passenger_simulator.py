import pandas as pd
import streamlit as st

from app_pages._shared import WIFI_RATING, read_results, saved_model
from config import MODELS, SPLIT_DIR
from src.data import ARRIVAL_DELAY, CATEGORICAL, LABELS, NUMERIC, SERVICES
from src.preprocessing import model_input_columns

AIRPORT_RATINGS = (
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Checkin service",
    "Online boarding",
    "Baggage handling",
)
RESULT_KEY = "simulator_result"
STALE_KEY = "simulator_result_stale"


def input_key(feature):
    return f"simulator_{feature}"


def example_inputs(sample):
    defaults = {}
    for feature, value in sample.items():
        if pd.isna(value):
            defaults[feature] = None
        elif feature in CATEGORICAL:
            defaults[feature] = str(value)
        elif feature == ARRIVAL_DELAY:
            defaults[feature] = float(value)
        else:
            defaults[feature] = int(value)
    return defaults


def reset_example(defaults):
    for feature, value in defaults.items():
        st.session_state[input_key(feature)] = value
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(STALE_KEY, None)


def clear_result():
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(STALE_KEY, None)


def mark_stale():
    if RESULT_KEY in st.session_state:
        st.session_state[STALE_KEY] = True


def show_trip_inputs(defaults, model):
    encoder = model.named_steps["preprocess"].named_transformers_["categorical"][-1]
    categories = dict(zip(CATEGORICAL, encoder.categories_, strict=True))
    with st.container(border=True):
        st.subheader("Passenger & Flight")
        columns = st.columns(2)
        fields = [feature for feature in CATEGORICAL + NUMERIC if feature in defaults]
        for index, feature in enumerate(fields):
            with columns[index % 2]:
                options = {
                    "key": input_key(feature),
                    "persist_state": "session",
                    "on_change": mark_stale,
                }
                if feature in categories:
                    choices = list(categories[feature])
                    example = defaults[feature]
                    if example is not None and example not in choices:
                        choices.append(example)
                    st.selectbox(feature, choices, **options)
                else:
                    step = 1.0 if feature == ARRIVAL_DELAY else 1
                    st.number_input(feature, min_value=type(step)(0), step=step, **options)


def show_ratings(title, features):
    with st.container(border=True):
        st.subheader(title)
        columns = st.columns(2)
        for index, feature in enumerate(features):
            zero = "0 (Not applicable)" if feature == WIFI_RATING else "0"
            labels = [zero, *(f"★ {score}" for score in range(1, 6))]
            with columns[index % 2]:
                st.segmented_control(
                    feature,
                    range(6),
                    format_func=labels.__getitem__,
                    required=True,
                    wrap=True,
                    key=input_key(feature),
                    persist_state="session",
                    on_change=mark_stale,
                )


def predict(model, features):
    values = [st.session_state[input_key(feature)] for feature in features]
    row = [float("nan") if value is None else value for value in values]
    data = pd.DataFrame([row], columns=features)
    predicted = model.predict(data)[0]
    satisfied_index = list(model.classes_).index(LABELS["satisfied"])
    probability = float(model.predict_proba(data)[0, satisfied_index])
    label = next(label for label, value in LABELS.items() if value == predicted)
    st.session_state[RESULT_KEY] = (label.capitalize(), probability)
    st.session_state[STALE_KEY] = False


def show_result():
    label, probability = st.session_state[RESULT_KEY]
    with st.container(border=True):
        st.subheader("Prediction result")
        if st.session_state[STALE_KEY]:
            st.warning("Inputs changed. Select Predict satisfaction to refresh this result.", title="Result out of date")
        result, score = st.columns([3, 2])
        result.metric("Predicted class", label)
        score.metric("Model-estimated probability of satisfaction", f"{probability:.2%}")
        st.progress(probability)


def show_simulator():
    results = read_results()
    name = st.segmented_control(
        "Prediction model", list(MODELS), format_func=MODELS.get,
        default=results["default_model"], required=True, key="simulator_model",
        on_change=clear_result, persist_state="session",
    )
    model = saved_model(name)
    test_path = SPLIT_DIR / "test.csv"
    features = model_input_columns(model)
    try:
        sample = pd.read_csv(test_path, nrows=1, usecols=features)
    except (OSError, ValueError) as error:
        st.error(f"Could not read the model inputs from data/splits/test.csv. {error}")
        return
    if sample.empty:
        st.warning("The test CSV has no passenger rows. Restore the original data/splits/test.csv.")
        return

    defaults = example_inputs(sample.iloc[0])
    for feature, value in defaults.items():
        st.session_state.setdefault(input_key(feature), value)

    st.caption("Prefilled with the first passenger in the test set.")
    with st.container(horizontal=True):
        st.button("Predict satisfaction", type="primary", key="simulator_predict", on_click=predict, args=(model, features))
        st.button("Reset example", key="simulator_reset", on_click=reset_example, args=(defaults,))
    if RESULT_KEY in st.session_state:
        show_result()
    show_trip_inputs(defaults, model)
    show_ratings("Airport & Boarding", [feature for feature in AIRPORT_RATINGS if feature in defaults])
    show_ratings(
        "In-flight Experience",
        [feature for feature in SERVICES if feature in defaults and feature not in AIRPORT_RATINGS],
    )


st.header("Passenger Simulator")
show_simulator()
