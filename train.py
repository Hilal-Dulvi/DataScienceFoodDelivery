"""Train, compare, tune, and evaluate food-delivery time regressors."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from food_delivery_features import FeatureEngineer


TARGET = "delivery_time_min"
ID_COLUMN = "order_id"
CATEGORY_COLUMNS = (
    "area",
    "food_type",
    "time_of_day",
    "traffic_level",
    "weather",
    "vehicle_type",
)
NUMERIC_COLUMNS = ("distance_km", "items_in_order")
FEATURE_CANDIDATES = (
    "distance_x_traffic",
    "distance_x_weather",
    "distance_x_vehicle",
    "items_in_order",
    "log_distance",
    "rush_hour_flag",
)
CV = KFold(n_splits=5, shuffle=True, random_state=42)


class Report:
    def __init__(self):
        self.lines = []

    def log(self, text=""):
        line = str(text)
        self.lines.append(line)
        print(line)

    def save(self, path: Path):
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def category_values(frame: pd.DataFrame, columns: tuple[str, ...], report: Report, label: str):
    report.log(f"\n{label}")
    for column in columns:
        report.log(f"\n{column} (unique={frame[column].nunique(dropna=False)}):")
        report.log(frame[column].value_counts(dropna=False).to_string())


def normalize_category(series: pd.Series, aliases: dict[str, str]) -> pd.Series:
    values = series.astype("string").str.strip()

    def canonicalize(value):
        if pd.isna(value) or not value:
            return "Unknown"
        return aliases.get(value.casefold(), value.title())

    return values.map(canonicalize).astype(object)


ALIASES = {
    "area": {
        "dubai marina": "Dubai Marina",
        "jumeirah village circle": "Jumeirah Village Circle",
        "jvc": "Jumeirah Village Circle",
        "business bay": "Business Bay",
        "downtown dubai": "Downtown Dubai",
        "downtown": "Downtown Dubai",
        "al barsha": "Al Barsha",
        "deira": "Deira",
        "jumeirah": "Jumeirah",
        "dubai silicon oasis": "Dubai Silicon Oasis",
    },
    "food_type": {
        "burgers": "Burgers",
        "burger": "Burgers",
        "pizza": "Pizza",
        "fried chicken": "Fried chicken",
        "grills": "Grills",
        "sandwiches": "Sandwiches",
        "salads": "Salads",
        "seafood": "Seafood",
        "desserts": "Desserts",
    },
    "time_of_day": {
        "evening": "Evening",
        "lunch": "Lunch",
        "late night": "Late night",
        "afternoon": "Afternoon",
        "morning": "Morning",
    },
    "traffic_level": {"low": "Low", "medium": "Medium", "med": "Medium", "high": "High"},
    "weather": {
        "clear": "Clear",
        "extreme heat": "Extreme heat",
        "sandstorm": "Sandstorm",
        "rain": "Rain",
        "fog": "Fog",
    },
    "vehicle_type": {
        "motorbike": "Motorbike",
        "motorcycle": "Motorbike",
        "car": "Car",
        "bicycle": "Bicycle",
        "bike": "Bicycle",
    },
}


def explore(frame: pd.DataFrame, report: Report):
    report.log("RAW DATA EXPLORATION")
    report.log(f"Shape: {frame.shape}")
    report.log("\nDtypes:\n" + frame.dtypes.to_string())
    report.log("\nMissing values:\n" + frame.isna().sum().to_string())
    report.log(f"\nExact duplicate rows: {frame.duplicated().sum()}")
    report.log(f"Target column identified from header: {TARGET}")
    report.log(f"Distinct order IDs: {frame[ID_COLUMN].nunique(dropna=False)}")
    report.log(
        "Categorical identifier order_id is excluded from predictor-category listings "
        "and from all model features."
    )
    category_values(frame, CATEGORY_COLUMNS, report, "Raw categorical predictor values")
    target = frame[TARGET]
    report.log("\nRaw target distribution:")
    report.log(target.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_string())
    bins = [-np.inf, 0, 20, 30, 40, 50, 60, 80, 120, 240, 1000, np.inf]
    report.log("\nRaw target histogram counts:\n" + pd.cut(target, bins=bins).value_counts(sort=False).to_string())
    report.log(f"Nonpositive target values: {(target <= 0).sum()}")
    report.log(f"Target values over 120 minutes (flagged, retained): {(target > 120).sum()}")

    report.log("\nIQR outlier flags (1.5 x IQR; flags do not imply dropping):")
    for column in NUMERIC_COLUMNS + (TARGET,):
        values = frame[column].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
        report.log(f"{column}: {count}")


def clean_data(raw: pd.DataFrame, report: Report) -> pd.DataFrame:
    if TARGET not in raw.columns:
        raise ValueError(f"Required target column {TARGET!r} was not found.")
    required = {ID_COLUMN, *CATEGORY_COLUMNS, *NUMERIC_COLUMNS, TARGET}
    missing_columns = required - set(raw.columns)
    if missing_columns:
        raise ValueError(f"Required columns are missing: {sorted(missing_columns)}")

    duplicate_ids = int(raw[ID_COLUMN].duplicated().sum())
    duplicated = raw.loc[raw[ID_COLUMN].duplicated(keep=False)]
    conflicting_ids = sum(
        len(group.drop(columns=[ID_COLUMN]).drop_duplicates()) > 1
        for _, group in duplicated.groupby(ID_COLUMN, dropna=False)
    )
    cleaned = raw.drop_duplicates(subset=ID_COLUMN, keep="first").copy()
    report.log("\nCLEANING")
    report.log(
        f"Removed {duplicate_ids} repeated order rows by order_id; "
        f"{conflicting_ids} duplicated IDs had conflicting contents."
    )

    for column in CATEGORY_COLUMNS:
        cleaned[column] = normalize_category(cleaned[column], ALIASES[column])
    category_values(cleaned, CATEGORY_COLUMNS, report, "Normalized categorical predictor values")

    for column in NUMERIC_COLUMNS + (TARGET,):
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    nonpositive_target = cleaned[TARGET].le(0)
    removed_target_rows = int(nonpositive_target.sum())
    cleaned = cleaned.loc[~nonpositive_target].copy()
    report.log(
        f"Dropped {removed_target_rows} rows with nonpositive delivery_time_min: "
        "a delivery duration cannot be zero or negative."
    )

    distance = cleaned["distance_km"]
    gross_distance = distance.gt(50)
    gross_count = int(gross_distance.sum())
    is_scale_pattern = (
        gross_count > 0
        and bool(np.equal(distance[gross_distance] % 100, 0).all())
    )
    if is_scale_pattern:
        cleaned.loc[gross_distance, "distance_km"] /= 1000
        report.log(
            f"Corrected {gross_count} distance outliers above 50 km by dividing by 1,000: "
            "all were integer multiples of 100 and map to 0.6–17.5 km. No rows were dropped."
        )
    elif gross_count:
        cleaned.loc[gross_distance, "distance_km"] = np.nan
        report.log(
            f"Set {gross_count} unexplained distances above 50 km to missing; "
            "their rows are retained for training-fold median imputation."
        )
    negative_distance = cleaned["distance_km"].lt(0)
    report.log(f"Set {int(negative_distance.sum())} negative distances to missing (rows retained).")
    cleaned.loc[negative_distance, "distance_km"] = np.nan

    zero_items = cleaned["items_in_order"].le(0)
    report.log(
        f"Set {int(zero_items.sum())} zero/nonpositive item counts to missing (rows retained); "
        "numeric imputation is fit within each training fold."
    )
    cleaned.loc[zero_items, "items_in_order"] = np.nan
    report.log(
        "Positive target outliers, including deliveries over 1,000 minutes, are retained; "
        "they are unusual but not physically impossible and are not removed to improve RMSE."
    )
    report.log(f"Rows after deduplication and invalid-target removal: {len(cleaned)}")
    return cleaned


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        remainder="drop",
    )


def make_model(name: str, params: dict | None = None):
    params = dict(params or {})
    if name == "Mean baseline":
        return DummyRegressor(strategy="mean")
    if name == "Ridge":
        return Ridge(**({"alpha": 1.0} | params))
    if name == "Random Forest":
        return RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
            **({"n_estimators": 250} | params),
        )
    if name == "Gradient Boosting":
        return GradientBoostingRegressor(random_state=42, **({"n_estimators": 150} | params))
    if name == "XGBoost":
        return XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            **({"n_estimators": 200} | params),
        )
    if name == "LightGBM":
        return LGBMRegressor(
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
            **({"n_estimators": 200} | params),
        )
    if name == "CatBoost":
        return CatBoostRegressor(
            loss_function="RMSE",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
            **({"iterations": 200} | params),
        )
    raise ValueError(f"Unsupported model: {name}")


def make_pipeline(model, feature_options: tuple[str, ...]) -> Pipeline:
    return Pipeline(
        [
            ("features", FeatureEngineer(feature_options=feature_options)),
            ("preprocessor", make_preprocessor()),
            ("regressor", model),
        ]
    )


MODEL_NAMES = (
    "Mean baseline",
    "Ridge",
    "Random Forest",
    "Gradient Boosting",
    "XGBoost",
    "LightGBM",
    "CatBoost",
)


def cv_rmse(estimator, X: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    scores = -cross_val_score(
        estimator,
        X,
        y,
        cv=CV,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        error_score="raise",
    )
    return float(scores.mean()), float(scores.std(ddof=1))


def evaluate_models(
    names: tuple[str, ...], X: pd.DataFrame, y: pd.Series, features: tuple[str, ...], report: Report
) -> dict[str, tuple[float, float]]:
    results = {}
    for name in names:
        report.log(f"5-fold CV: {name} ...")
        results[name] = cv_rmse(make_pipeline(make_model(name), features), X, y)
        report.log(f"  RMSE {results[name][0]:.4f} +/- {results[name][1]:.4f}")
    return results


def suggest_params(name: str, trial: optuna.Trial) -> dict:
    if name == "Ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 600),
            "max_depth": trial.suggest_categorical("max_depth", [None, 10, 16, 24, 32]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 12),
            "max_features": trial.suggest_float("max_features", 0.5, 1.0),
        }
    if name == "Gradient Boosting":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 1, 5),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 12),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    if name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 650),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
        }
    if name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 650),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 40),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
        }
    if name == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 150, 650),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.1, 20, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
        }
    raise ValueError(f"No tuning space for {name}")


def run_optuna(
    name: str,
    trials: int,
    X: pd.DataFrame,
    y: pd.Series,
    features: tuple[str, ...],
    report: Report,
):
    def objective(trial):
        params = suggest_params(name, trial)
        model = make_pipeline(make_model(name, params), features)
        return cv_rmse(model, X, y)[0]

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    report.log(
        f"Optuna {name}: {len(study.trials)} trials; "
        f"best 5-fold CV RMSE={study.best_value:.4f}; params={study.best_params}"
    )
    return study.best_params, float(study.best_value)


def save_plots(
    y_true: pd.Series,
    predictions: np.ndarray,
    importance: pd.Series,
    output_dir: Path,
):
    actual = np.asarray(y_true)
    residuals = actual - predictions

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(actual, predictions, alpha=0.55, s=18)
    lower = min(float(actual.min()), float(predictions.min()))
    upper = max(float(actual.max()), float(predictions.max()))
    ax.plot([lower, upper], [lower, upper], color="firebrick", linestyle="--")
    ax.set_xscale("symlog", linthresh=60)
    ax.set_yscale("symlog", linthresh=60)
    ax.set_xlabel("Actual delivery time (minutes)")
    ax.set_ylabel("Predicted delivery time (minutes)")
    ax.set_title("Predicted vs. actual (held-out test set; symlog scale)")
    fig.tight_layout()
    fig.savefig(output_dir / "predicted_vs_actual.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(predictions, residuals, alpha=0.55, s=18)
    ax.axhline(0, color="firebrick", linestyle="--")
    ax.set_yscale("symlog", linthresh=60)
    ax.set_xlabel("Predicted delivery time (minutes)")
    ax.set_ylabel("Residual (actual - predicted; minutes)")
    ax.set_title("Residuals (held-out test set; symlog residual scale)")
    fig.tight_layout()
    fig.savefig(output_dir / "residuals.png", dpi=160)
    plt.close(fig)

    importance = importance.sort_values(ascending=True).tail(20)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(importance.index, importance.values)
    ax.set_xlabel("Training RMSE increase after permutation (minutes)")
    ax.set_title("Training-set permutation importance")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).with_name("dubai_food_delivery_time.csv"),
    )
    parser.add_argument("--trials", type=int, default=100, help="Optuna trials per top model.")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")

    warnings.filterwarnings("ignore", category=FutureWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    output_dir = Path(__file__).resolve().parent
    report = Report()

    raw = pd.read_csv(args.data)
    explore(raw, report)
    cleaned = clean_data(raw, report)
    feature_columns = [column for column in cleaned.columns if column not in {ID_COLUMN, TARGET}]
    X = cleaned[feature_columns].copy()
    y = cleaned[TARGET].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    report.log(
        f"\nSplit after cleaning, before model/feature selection: "
        f"train={X_train.shape}, test={X_test.shape}, random_state=42."
    )
    report.log(
        "Predictors are order attributes available before/during dispatch; order_id is excluded. "
        "No post-delivery field is used."
    )

    report.log("\nINITIAL MODEL COMPARISON (base features, 5-fold CV on training set)")
    initial_results = evaluate_models(MODEL_NAMES, X_train, y_train, (), report)
    champion = min((name for name in MODEL_NAMES if name != "Mean baseline"),
                   key=lambda name: initial_results[name][0])
    report.log(f"\nFeature-screening reference model: {champion}")

    selected_features: list[str] = []
    current_rmse = initial_results[champion][0]
    report.log("\nSEQUENTIAL FEATURE SCREENING (accept only lower 5-fold CV RMSE)")
    feature_screen = []
    for candidate in FEATURE_CANDIDATES:
        options = tuple([*selected_features, candidate])
        score, std = cv_rmse(
            make_pipeline(make_model(champion), options), X_train, y_train
        )
        keep = score < current_rmse
        feature_screen.append(
            {"candidate": candidate, "cv_rmse": score, "cv_std": std, "kept": keep}
        )
        report.log(
            f"{candidate}: RMSE={score:.4f} +/- {std:.4f}; "
            f"{'KEEP' if keep else 'REJECT'} (current={current_rmse:.4f})"
        )
        if keep:
            selected_features.append(candidate)
            current_rmse = score

    selected_tuple = tuple(selected_features)
    report.log(
        "\nMODEL COMPARISON WITH CV-SELECTED FEATURES: "
        f"{selected_tuple if selected_tuple else '(base features only)'}"
    )
    selected_results = evaluate_models(MODEL_NAMES, X_train, y_train, selected_tuple, report)
    top_three = sorted(
        (name for name in MODEL_NAMES if name != "Mean baseline"),
        key=lambda name: selected_results[name][0],
    )[:3]
    report.log(f"\nTop three models selected by 5-fold CV: {top_three}")

    tuned_models = {}
    tuned_scores = {}
    for name in top_three:
        report.log(f"\nOPTUNA TUNING: {name}, {args.trials} trials x 5-fold CV")
        params, score = run_optuna(
            name, args.trials, X_train, y_train, selected_tuple, report
        )
        tuned_models[name] = make_pipeline(make_model(name, params), selected_tuple)
        tuned_scores[name] = score

    stack_estimators = [
        (f"model_{index}", tuned_models[name])
        for index, name in enumerate(top_three)
    ]
    stack = StackingRegressor(
        estimators=stack_estimators,
        final_estimator=Ridge(alpha=10.0),
        cv=5,
        n_jobs=1,
        passthrough=False,
    )
    stack_pipeline = Pipeline([("stacker", stack)])
    report.log("\nEvaluating stacked ensemble with 5-fold CV on training set...")
    stack_score, stack_std = cv_rmse(stack_pipeline, X_train, y_train)
    report.log(f"Stacked ensemble: RMSE={stack_score:.4f} +/- {stack_std:.4f}")

    comparison = []
    for name in MODEL_NAMES:
        comparison.append(
            {
                "model": name,
                "base_cv_rmse": initial_results[name][0],
                "selected_features_cv_rmse": selected_results[name][0],
                "tuned_cv_rmse": tuned_scores.get(name, np.nan),
            }
        )
    comparison.append(
        {
            "model": "Stacked ensemble",
            "base_cv_rmse": np.nan,
            "selected_features_cv_rmse": stack_score,
            "tuned_cv_rmse": np.nan,
        }
    )
    table = pd.DataFrame(comparison).set_index("model")
    report.log(
        "\nCV RMSE TABLE (all values are training-set CV; test set not used):\n"
        + table.to_string(float_format=lambda value: f"{value:.4f}")
    )

    final_candidates = {
        **tuned_models,
        "Stacked ensemble": stack_pipeline,
    }
    final_cv_scores = {**tuned_scores, "Stacked ensemble": stack_score}
    final_name = min(final_cv_scores, key=final_cv_scores.get)
    final_model = final_candidates[final_name]
    report.log(f"\nSelected final estimator using CV only: {final_name}")
    final_model.fit(X_train, y_train)

    importance = permutation_importance(
        final_model,
        X_train,
        y_train,
        n_repeats=5,
        random_state=42,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    importance_series = pd.Series(importance.importances_mean, index=X_train.columns)

    # The held-out test set is evaluated exactly once, after all model choices are complete.
    predictions = final_model.predict(X_test)
    rmse = float(np.sqrt(np.mean((y_test.to_numpy() - predictions) ** 2)))
    mae = float(mean_absolute_error(y_test, predictions))
    r_squared = float(r2_score(y_test, predictions))
    report.log("\nFINAL HELD-OUT TEST METRICS (one evaluation after model selection)")
    report.log(f"Final model: {final_name}")
    report.log(f"RMSE: {rmse:.4f} minutes")
    report.log(f"MAE: {mae:.4f} minutes")
    report.log(f"R^2: {r_squared:.6f}")

    save_plots(y_test, predictions, importance_series, output_dir)
    model_path = output_dir / "model.joblib"
    joblib.dump(
        {
            "pipeline": final_model,
            "target": TARGET,
            "input_features": feature_columns,
            "selected_engineered_features": selected_features,
            "final_model_name": final_name,
            "test_metrics": {"rmse": rmse, "mae": mae, "r2": r_squared},
        },
        model_path,
        compress=3,
    )
    report.log(f"\nSaved final pipeline: {model_path}")
    report.log("Saved plots: predicted_vs_actual.png, residuals.png, feature_importance.png")
    report.log("The fitted FeatureEngineer class is in food_delivery_features.py for joblib loading.")
    report.save(output_dir / "training_report.txt")
    table.to_csv(output_dir / "cv_rmse.csv")


if __name__ == "__main__":
    main()
