import joblib
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


rf_model = joblib.load(MODEL_DIR / "irrigation_model.pkl")

feature_columns = joblib.load(
    MODEL_DIR / "feature_columns.pkl"
)

class_labels = joblib.load(
    MODEL_DIR / "class_labels.pkl"
)

categorical_categories = joblib.load(
    MODEL_DIR / "categorical_categories.pkl"
)


categorical_col = [
    "soil_type",
    "moisture_regime",
    "thermal_regime",
    "nutrient_balance",
    "plant_category"
]


def prepare_input(fields):

    data = pd.DataFrame(fields)

    location_ids = data["location_id"].tolist()

    X = data.drop(columns=["location_id"])

    for col in categorical_col:

        allowed_categories = categorical_categories[col]

        unknown_values = set(X[col].dropna()) - set(allowed_categories)

        if unknown_values:
            raise ValueError(
                f"Unknown value(s) for {col}: {unknown_values}. "
                f"Allowed values: {allowed_categories}"
            )

        X[col] = pd.Categorical(
            X[col],
            categories=allowed_categories
        )

    X = pd.get_dummies(
        X,
        columns=categorical_col,
        drop_first=True
    )

    X = X.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return X, location_ids


def predict_stress(X):

    predictions = rf_model.predict(X)

    probabilities = rf_model.predict_proba(X)

    return predictions, probabilities