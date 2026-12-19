import json

import joblib

from config import MODEL_DIR, MODEL_PATH, OUTPUT_DIR, SPLIT_DIR
from src.data import LABELS, load_split
from src.evaluate import metrics, save_coefficients, save_confusion_matrix, save_interpretation
from src.explore import save_training_summary
from src.splits import generate_splits
from src.train import train_models


def main():
    generate_splits()
    train_x, train_y = load_split(SPLIT_DIR / "train.csv")
    val_x, val_y = load_split(SPLIT_DIR / "validation.csv")
    save_training_summary(train_x, train_y, OUTPUT_DIR)
    models, default, selected, scores = train_models(train_x, train_y, val_x, val_y)
    scores.to_csv(OUTPUT_DIR / "validation_results.csv", index=False)
    print("Validation choices", selected, "Default", default)
    MODEL_DIR.mkdir(exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, MODEL_DIR / f"{name}.pkl")
    joblib.dump(models[default], MODEL_PATH)

    test_x, test_y = load_split(SPLIT_DIR / "test.csv")
    results = dict(default_model=default, selected=selected, train_rows=len(train_y),
                   validation_rows=len(val_y), test_rows=len(test_y),
                   confusion_matrix_label_order=list(LABELS))
    for name, model in models.items():
        report = metrics(model, test_x, test_y)
        results[name] = report
        print(name, {k: v for k, v in report.items() if k != "per_class"})
    (OUTPUT_DIR / "test_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    save_confusion_matrix(results[default]["confusion_matrix"], OUTPUT_DIR)
    save_coefficients(models["logistic_regression"], OUTPUT_DIR)
    save_interpretation(models[default], test_x, test_y, OUTPUT_DIR)


if __name__ == "__main__":
    main()
