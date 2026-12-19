"""Reproduce the fixed development split and audit passenger IDs."""
from itertools import combinations
from shutil import copyfile

import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_DIR, OUTPUT_DIR, SEED, SPLIT_DIR, VALIDATION_SIZE
from src.data import LABELS, TARGET


def audit(parts):
    """Reject missing IDs, shared passengers and invalid labels before writing."""
    rows = []
    for name, frame in parts.items():
        if frame["id"].isna().any() or not frame[TARGET].isin(LABELS).all():
            raise ValueError(f"Invalid passenger ID or satisfaction in {name}")
        counts = frame[TARGET].value_counts()
        row = {"Split": name, "Rows": len(frame)}
        for label in LABELS:
            row[label] = int(counts.get(label, 0))
            row[label + " (%)"] = round(100 * row[label] / len(frame), 2)
        rows.append(row)
    for left, right in combinations(parts, 2):
        overlap = set(parts[left]["id"]).intersection(parts[right]["id"])
        if overlap:
            raise ValueError(f"{left} and {right} share {len(overlap)} passenger IDs")
    return pd.DataFrame(rows)


def generate_splits():
    """Split only the original training file and preserve test bytes exactly."""
    raw = pd.read_csv(DATA_DIR / "train.csv")
    train, validation = train_test_split(
        raw, test_size=VALIDATION_SIZE, stratify=raw[TARGET], random_state=SEED
    )
    test_path = DATA_DIR / "test.csv"
    summary = audit({"train": train, "validation": validation,
                     "test": pd.read_csv(test_path, usecols=["id", TARGET])})
    SPLIT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    for name, frame in [("train", train), ("validation", validation)]:
        frame.to_csv(SPLIT_DIR / f"{name}.csv", index=False)
    copyfile(test_path, SPLIT_DIR / "test.csv")
    summary.to_csv(OUTPUT_DIR / "split_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("Shared passenger IDs across splits: 0")


if __name__ == "__main__":
    generate_splits()
