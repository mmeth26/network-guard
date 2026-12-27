from pathlib import Path

import joblib
import numpy as np
import pandas as pd


DETECTORS = ["random_forest", "isolation_forest", "simple_rule"]

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent
    / "v3_grouped_run1"
    / "models.joblib"
)


def load_model_bundle(model_path=DEFAULT_MODEL_PATH):
    """Load a trusted model file that you generated locally."""
    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    bundle = joblib.load(model_path)

    required_keys = [
        "features",
        "if_preprocess",
        "rf_preprocess",
        "random_forest",
        "isolation_forest",
        "thresholds",
    ]

    missing = [key for key in required_keys if key not in bundle]

    if missing:
        raise ValueError("Model bundle is missing: " + ", ".join(missing))

    for detector in DETECTORS:
        threshold = bundle["thresholds"].get(detector)

        if threshold is None or not np.isfinite(threshold):
            raise ValueError(f"Invalid threshold for {detector}")

    return bundle


def prepare_measurements(frame, features):
    """Clean measurements without changing the original table."""
    if frame.empty:
        raise ValueError("The CSV contains no data rows.")

    if frame.columns.duplicated().any():
        raise ValueError("The CSV contains duplicate column names.")

    missing = [column for column in features if column not in frame.columns]

    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    measurements = frame[features].apply(pd.to_numeric, errors="coerce")
    measurements = measurements.replace([np.inf, -np.inf], np.nan)
    measurements = measurements.mask(measurements < 0)

    if measurements.isna().all(axis=1).any():
        raise ValueError("Some flows have no usable measurements.")

    missing_cells = int(measurements.isna().sum().sum())

    return measurements, missing_cells


def score_measurements(measurements, bundle):
    """Apply saved preprocessing and models without retraining."""
    isolation_data = bundle["if_preprocess"].transform(measurements)
    forest_data = bundle["rf_preprocess"].transform(measurements)

    forest = bundle["random_forest"]
    attack_class_index = list(forest.classes_).index(1)

    scores = {
        "random_forest": forest.predict_proba(
            forest_data
        )[:, attack_class_index],
        "isolation_forest": -bundle["isolation_forest"].score_samples(
            isolation_data
        ),
        "simple_rule": np.abs(isolation_data).max(axis=1),
    }

    for name, values in scores.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{name} produced invalid scores.")

    return scores