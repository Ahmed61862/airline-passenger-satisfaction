import argparse
from pathlib import Path

import joblib
import pandas as pd

from config import MODEL_DIR, MODEL_PATH, MODELS, SPLIT_DIR
from src.data import LABELS
from src.preprocessing import model_input_columns


def main():
    parser = argparse.ArgumentParser(description="Predict satisfaction from an unseen CSV.")
    parser.add_argument("--input", type=Path, default=SPLIT_DIR / "test.csv")
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--model", choices=list(MODELS), help="Defaults to validation winner")
    args = parser.parse_args()
    path = MODEL_DIR / f"{args.model}.pkl" if args.model else MODEL_PATH
    if args.rows < 1:
        parser.error("--rows must be at least 1.")
    if not path.is_file():
        parser.error("Run python main.py to create the saved model first.")
    if not args.input.is_file():
        parser.error(f"CSV file not found: {args.input}")
    frame = pd.read_csv(args.input, nrows=args.rows)
    model = joblib.load(path)
    print(type(model.named_steps["classifier"]).__name__)
    input_columns = model_input_columns(model)
    missing = sorted(set(input_columns) - set(frame))
    if missing:
        parser.error(f"CSV is missing feature columns: {missing}")
    if frame.empty:
        parser.error("The CSV has no data rows.")
    features = frame[input_columns]
    predicted = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    result = pd.DataFrame({
        "prediction": [list(LABELS)[value] for value in predicted],
        "probability_satisfied": probabilities.round(4),
    })
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
