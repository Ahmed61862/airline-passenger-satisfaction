from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import ARRIVAL_DELAY, CATEGORICAL, NUMERIC, SERVICES


def build_preprocessor(include_arrival_delay, standardize):
    numeric = NUMERIC + SERVICES
    if not include_arrival_delay:
        numeric.remove(ARRIVAL_DELAY)
    steps = [SimpleImputer(strategy="median")]
    if standardize:
        steps.append(StandardScaler())
    return ColumnTransformer([
        ("numeric", make_pipeline(*steps), numeric),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
        ), CATEGORICAL),
    ])


def model_input_columns(model):
    """Return the original columns used by the fitted pipeline."""
    preprocess = model.named_steps["preprocess"]
    return [
        column
        for name, _, columns in preprocess.transformers_
        if name != "remainder"
        for column in columns
    ]
