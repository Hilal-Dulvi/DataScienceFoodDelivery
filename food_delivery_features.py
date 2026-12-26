"""Feature engineering used by the saved food-delivery model pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create the optional order features selected using training CV only."""

    _CATEGORICAL_INTERACTIONS = {
        "distance_x_traffic": "traffic_level",
        "distance_x_weather": "weather",
        "distance_x_vehicle": "vehicle_type",
    }
    _BASE_CATEGORICAL = (
        "area",
        "food_type",
        "time_of_day",
        "traffic_level",
        "weather",
        "vehicle_type",
    )

    def __init__(self, feature_options: tuple[str, ...] = ()):
        self.feature_options = feature_options

    def fit(self, X: pd.DataFrame, y=None):
        allowed = {
            *self._CATEGORICAL_INTERACTIONS,
            "items_in_order",
            "log_distance",
            "rush_hour_flag",
        }
        unknown = set(self.feature_options) - allowed
        if unknown:
            raise ValueError(f"Unknown feature options: {sorted(unknown)}")

        self.interaction_levels_ = {}
        for feature, column in self._CATEGORICAL_INTERACTIONS.items():
            if feature in self.feature_options:
                levels = X[column].fillna("Unknown").astype(str).unique()
                self.interaction_levels_[feature] = tuple(sorted(levels))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        result = X[["distance_km", *self._BASE_CATEGORICAL]].copy()
        result["distance_km"] = pd.to_numeric(result["distance_km"], errors="coerce")
        for column in self._BASE_CATEGORICAL:
            result[column] = result[column].fillna("Unknown").astype(object)

        if "items_in_order" in self.feature_options:
            result["items_in_order"] = pd.to_numeric(
                X["items_in_order"], errors="coerce"
            )
        if "log_distance" in self.feature_options:
            distance = pd.to_numeric(X["distance_km"], errors="coerce")
            result["log_distance"] = np.log1p(distance.clip(lower=0))
        if "rush_hour_flag" in self.feature_options:
            result["rush_hour_flag"] = (
                X["time_of_day"].astype(str).str.casefold().isin({"morning", "evening"}).astype(int)
            )

        distance = pd.to_numeric(X["distance_km"], errors="coerce")
        for feature, levels in self.interaction_levels_.items():
            column = self._CATEGORICAL_INTERACTIONS[feature]
            categories = X[column].fillna("Unknown").astype(str)
            for index, level in enumerate(levels):
                result[f"{feature}_{index}"] = distance * categories.eq(level).astype(float)
        return result

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = ["distance_km", *self._BASE_CATEGORICAL]
        if "items_in_order" in self.feature_options:
            names.append("items_in_order")
        if "log_distance" in self.feature_options:
            names.append("log_distance")
        if "rush_hour_flag" in self.feature_options:
            names.append("rush_hour_flag")
        for feature, levels in getattr(self, "interaction_levels_", {}).items():
            names.extend(f"{feature}_{index}" for index, _ in enumerate(levels))
        return np.asarray(names, dtype=object)
