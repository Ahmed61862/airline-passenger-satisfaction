import pandas as pd

TARGET = "satisfaction"
LABELS = {"neutral or dissatisfied": 0, "satisfied": 1}
ARRIVAL_DELAY = "Arrival Delay in Minutes"
CATEGORICAL = ["Gender", "Customer Type", "Type of Travel", "Class"]
SERVICES = [
    "Inflight wifi service", "Departure/Arrival time convenient",
    "Ease of Online booking", "Gate location", "Food and drink",
    "Online boarding", "Seat comfort", "Inflight entertainment",
    "On-board service", "Leg room service", "Baggage handling",
    "Checkin service", "Inflight service", "Cleanliness",
]
NUMERIC = ["Age", "Flight Distance", "Departure Delay in Minutes", ARRIVAL_DELAY]
FEATURES = CATEGORICAL + NUMERIC + SERVICES
FEATURE_GROUPS = {
    "passenger": ["Gender", "Customer Type", "Age"],
    "trip": ["Type of Travel", "Class", *NUMERIC[1:]],
    "service": SERVICES,
}


def load_split(path):
    """Read a Kaggle split and return the model features and binary labels."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Download the Kaggle ZIP and place both CSVs in data/. "
            "See README.md for the dataset link."
        )
    frame = pd.read_csv(path)
    missing = [column for column in [TARGET, *FEATURES] if column not in frame]
    if missing:
        raise ValueError(f"{path.name} is missing expected columns: {missing}")
    labels = frame[TARGET].astype("string").str.strip().str.lower().map(LABELS)
    if labels.isna().any():
        raise ValueError(f"{path.name} has missing or unknown satisfaction labels.")
    return frame[FEATURES], labels.astype(int)
