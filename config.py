from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = ROOT / "models" / "best_model.pkl"
SEED = 42
SPLIT_DIR = DATA_DIR / "splits"
MODEL_DIR = MODEL_PATH.parent
VALIDATION_SIZE = 0.2
TREE_GRID = {"max_depth": [6, 12, 18], "min_samples_leaf": [5, 25]}
MODELS = {"logistic_regression": "Logistic regression", "decision_tree": "Decision tree"}
BASELINE = "majority_baseline"
C_VALUES = [0.01, 0.1, 1, 10]
DIGITS_RESULTS = OUTPUT_DIR / "digits" / "metrics.json"
DIGITS_TREE_GRID = {"max_depth": [6, 12, None], "min_samples_leaf": [1, 3, 5]}
