"""Train a baseline model on pre-outcome features to predict grades.

The script performs a time-based train/validation split to avoid leakage
(earlier outcomes for training, later outcomes for validation). It fits a
regularized linear model (Ridge regression or multinomial logistic regression)
with standardized features and reports validation metrics plus feature
coefficients.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger("baseline_model")

DEFAULT_FEATURE_PREFIXES = ["login_", "attendance_", "activity_"]


def _load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def _infer_numeric_grades(grade_series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(grade_series, errors="coerce")
    non_null = grade_series.notna().sum()
    if non_null == 0:
        return numeric
    numeric_rate = numeric.notna().sum() / non_null
    if numeric_rate >= 0.8:
        return numeric
    return pd.Series([pd.NA] * len(grade_series), index=grade_series.index)


def _select_feature_columns(
    df: pd.DataFrame,
    prefixes: Iterable[str],
    grade_col: str,
    time_col: str,
) -> list[str]:
    numeric_cols = df.select_dtypes(include="number").columns
    exclude = {"student_id", "outcome_id", grade_col}
    numeric_cols = [col for col in numeric_cols if col not in exclude]
    numeric_cols = [col for col in numeric_cols if col != time_col]
    prefixed = [
        col for col in numeric_cols if any(col.startswith(prefix) for prefix in prefixes)
    ]
    return prefixed if prefixed else numeric_cols


def _prepare_time_split(
    df: pd.DataFrame,
    time_col: str,
    split_date: Optional[str],
    split_quantile: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    valid = df[df[time_col].notna()].copy()
    if valid.empty:
        raise ValueError(f"No valid timestamps found in column '{time_col}'.")

    if split_date:
        cutoff = pd.to_datetime(split_date, utc=True)
    else:
        cutoff = valid[time_col].quantile(split_quantile)
    train = valid[valid[time_col] <= cutoff].copy()
    val = valid[valid[time_col] > cutoff].copy()
    if train.empty or val.empty:
        raise ValueError(
            "Time split resulted in empty train or validation set. "
            "Adjust --split-date or --split-quantile."
        )
    return train, val, cutoff


def _fit_ridge(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    alpha: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[feature_cols])
    x_val = scaler.transform(val[feature_cols])

    model = Ridge(alpha=alpha, random_state=0)
    model.fit(x_train, train[target_col])

    preds = model.predict(x_val)
    mse = mean_squared_error(val[target_col], preds)
    metrics = {
        "mae": float(mean_absolute_error(val[target_col], preds)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(val[target_col], preds)),
    }

    coef_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "standardized_coefficient": model.coef_.ravel(),
        }
    ).sort_values("standardized_coefficient", key=lambda s: s.abs(), ascending=False)
    return coef_df, metrics


def _fit_logistic(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    c_value: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[feature_cols])
    x_val = scaler.transform(val[feature_cols])

    model = LogisticRegression(
        C=c_value,
        max_iter=2000,
        multi_class="multinomial",
        solver="lbfgs",
    )
    model.fit(x_train, train[target_col])

    preds = model.predict(x_val)
    metrics = {
        "accuracy": float(accuracy_score(val[target_col], preds)),
        "f1_macro": float(f1_score(val[target_col], preds, average="macro")),
    }

    coef_matrix = model.coef_
    class_labels = model.classes_
    coef_df = pd.DataFrame(coef_matrix, columns=feature_cols, index=class_labels)
    coef_df = coef_df.transpose()
    coef_df["mean_abs_coefficient"] = coef_df.abs().mean(axis=1)
    coef_df = coef_df.sort_values("mean_abs_coefficient", ascending=False)
    coef_df = coef_df.reset_index().rename(columns={"index": "feature"})
    return coef_df, metrics


def _write_output(df: pd.DataFrame, output_path: Optional[Path]) -> None:
    if output_path is None:
        LOGGER.info("Feature coefficients preview (first 20 rows):\n%s", df.head(20))
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        df.to_csv(output_path, index=False)
    elif output_path.suffix.lower() == ".parquet":
        df.to_parquet(output_path, index=False)
    else:
        raise ValueError("Output path must end with .csv or .parquet")
    LOGGER.info("Wrote feature coefficients to %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a baseline model with time-based validation split.",
    )
    parser.add_argument(
        "--feature-path",
        type=Path,
        default=Path("dataset-analysis/feature_table.parquet"),
        help="CSV/Parquet feature table from feature_engineering.py.",
    )
    parser.add_argument("--grade-col", default="grade", help="Target grade column.")
    parser.add_argument(
        "--time-col",
        default="outcome_timestamp",
        help="Timestamp column for time-based split.",
    )
    parser.add_argument(
        "--split-date",
        default=None,
        help="Optional ISO date for train/validation split (UTC).",
    )
    parser.add_argument(
        "--split-quantile",
        type=float,
        default=0.8,
        help="Quantile cutoff for time-based split if --split-date is not set.",
    )
    parser.add_argument(
        "--feature-prefixes",
        nargs="*",
        default=DEFAULT_FEATURE_PREFIXES,
        help="Prefixes to identify activity features.",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=1.0,
        help="Regularization strength for Ridge regression.",
    )
    parser.add_argument(
        "--logistic-c",
        type=float,
        default=1.0,
        help="Inverse regularization strength for logistic regression.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("dataset-analysis/baseline_coefficients.csv"),
        help="Output path for coefficients (csv/parquet).",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    df = _load_table(args.feature_path)
    if args.grade_col not in df.columns:
        raise ValueError(f"Grade column '{args.grade_col}' not found in feature table.")
    if args.time_col not in df.columns:
        raise ValueError(f"Time column '{args.time_col}' not found in feature table.")

    feature_cols = _select_feature_columns(
        df,
        prefixes=args.feature_prefixes,
        grade_col=args.grade_col,
        time_col=args.time_col,
    )
    if not feature_cols:
        raise ValueError("No numeric features found for modeling.")

    df = df.copy()
    df[feature_cols] = df[feature_cols].fillna(0)

    numeric_grades = _infer_numeric_grades(df[args.grade_col])
    if numeric_grades.notna().any():
        df["_target"] = numeric_grades
        task_type = "regression"
    else:
        df["_target"] = df[args.grade_col].astype(str).fillna("Missing")
        task_type = "classification"

    df = df[df["_target"].notna()].copy()
    train, val, cutoff = _prepare_time_split(
        df,
        time_col=args.time_col,
        split_date=args.split_date,
        split_quantile=args.split_quantile,
    )

    LOGGER.info("Using %s task with %d features.", task_type, len(feature_cols))
    LOGGER.info("Time split cutoff: %s", cutoff)
    LOGGER.info("Train size: %d | Validation size: %d", len(train), len(val))

    if task_type == "regression":
        coef_df, metrics = _fit_ridge(
            train,
            val,
            feature_cols=feature_cols,
            target_col="_target",
            alpha=args.ridge_alpha,
        )
    else:
        coef_df, metrics = _fit_logistic(
            train,
            val,
            feature_cols=feature_cols,
            target_col="_target",
            c_value=args.logistic_c,
        )

    for metric, value in metrics.items():
        LOGGER.info("Validation %s: %.4f", metric, value)

    _write_output(coef_df, args.output_path)


if __name__ == "__main__":
    main()
