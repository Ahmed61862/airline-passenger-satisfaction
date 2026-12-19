import json

import joblib
import streamlit as st

from config import MODEL_DIR, OUTPUT_DIR


def read_results():
    path = OUTPUT_DIR / "test_metrics.json"
    if not path.exists():
        show_training_hint(path)
        st.stop()
    results = json.loads(path.read_text(encoding="utf-8"))
    if "default_model" not in results:
        show_training_hint(OUTPUT_DIR / "validation_results.csv")
        st.stop()
    return results


@st.cache_resource(max_entries=2)
def _load_model(path, modified_at):
    return joblib.load(path)


def saved_model(name):
    path = MODEL_DIR / f"{name}.pkl"
    if not path.is_file():
        show_training_hint(path)
        st.stop()
    return _load_model(path, path.stat().st_mtime_ns)



WIFI_RATING = "Inflight wifi service"


def show_training_hint(path):
    st.warning(f"Missing `{path.parent.name}/{path.name}`. Run the training script to generate it.")
    st.code("& $airlinePython main.py", language="powershell")
