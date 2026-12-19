import pandas as pd

from src.data import CATEGORICAL, LABELS, SERVICES


def save_training_summary(features, labels, output):
    missing = features.isna().sum()
    pd.DataFrame({
        "dtype": features.dtypes,
        "missing": missing,
        "missing_fraction": missing / len(features),
        "distinct": features.nunique(),
    }).to_csv(output / "data_summary.csv", index_label="feature")

    counts = labels.value_counts().reindex(LABELS.values(), fill_value=0).to_numpy()
    pd.DataFrame({
        "label": list(LABELS),
        "passengers": counts,
        "fraction": counts / len(labels),
    }).to_csv(output / "class_counts.csv", index=False)

    rates = []
    for column in CATEGORICAL + SERVICES:
        grouped = labels.groupby(features[column], dropna=False).agg(
            passengers="size", satisfaction_rate="mean"
        )
        rates.append(grouped.rename_axis("value").reset_index().assign(feature=column))
    pd.concat(rates, ignore_index=True)[
        ["feature", "value", "passengers", "satisfaction_rate"]
    ].to_csv(output / "satisfaction_rates.csv", index=False)
