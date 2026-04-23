"""
Improved Baseline Models for Learning Path Recommendation.

This script implements SOTA baselines referenced in literature:
1. Ridge Regression (original baseline)
2. Random Forest (ensemble, interpretable)
3. XGBoost (gradient boosting, SOTA for tabular data)
4. LightGBM (fast gradient boosting, efficient)

These baselines represent the current state-of-the-art for tabular educational data
and are appropriate comparisons for our swarm intelligence approach.
"""

from __future__ import annotations

import argparse
import logging
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

LOGGER = logging.getLogger("improved_baseline")

# Try to import optional libraries
try:
    from xgboost import XGBRegressor
    # Test if it actually works (libomp might be missing)
    _ = XGBRegressor()
    HAS_XGB = True
except Exception as e:
    HAS_XGB = False
    LOGGER.warning(f"XGBoost not available: {e}")

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
    LOGGER.warning("LightGBM not installed. Install with: pip install lightgbm")


def load_feature_table(path: Path) -> pd.DataFrame:
    """Load feature table from CSV or Parquet."""
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")


def prepare_data(
    df: pd.DataFrame,
    grade_col: str = "grade",
    exclude_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Prepare feature matrix and target variable.
    
    Args:
        df: Raw feature table
        grade_col: Name of the target column
        exclude_cols: Additional columns to exclude
        
    Returns:
        X: Feature matrix
        y: Target variable
        feature_names: List of feature column names
    """
    if exclude_cols is None:
        exclude_cols = ["student_id", "outcome_id", "course_id", "course_name",
                       "assignment_group", "assignment_name", "grade_timestamp",
                       "due_timestamp", "source_file", "source_sheet",
                       "outcome_timestamp", "lookback_7d_start", "lookback_7d_end",
                       "lookback_14d_start", "lookback_14d_end", "lookback_30d_start",
                       "lookback_30d_end", "prev_due_timestamp", 
                       "since_prev_assignment_start", "since_prev_assignment_end"]
    
    # Remove excluded columns
    available_exclude = [col for col in exclude_cols if col in df.columns]
    df = df.drop(columns=available_exclude, errors='ignore')
    
    # Select only numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove target from features
    if grade_col in numeric_cols:
        numeric_cols.remove(grade_col)
    
    # Filter to behavioral features (login, attendance, activity)
    feature_cols = [col for col in numeric_cols if any(
        prefix in col for prefix in ['login_', 'attendance_', 'activity_']
    )]
    
    if not feature_cols:
        feature_cols = numeric_cols  # Fallback to all numeric
    
    X = df[feature_cols].fillna(0)
    y = df[grade_col]
    
    # Remove rows with missing target
    valid_mask = y.notna()
    X = X[valid_mask]
    y = y[valid_mask]
    
    return X, y, feature_cols


def evaluate_model(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    model_name: str
) -> Dict:
    """Train and evaluate a model, returning metrics."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    metrics = {
        "model": model_name,
        "r2": float(r2_score(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_test, y_pred)) * 100
    }
    
    return metrics


def run_benchmark(
    feature_path: Path,
    grade_col: str = "grade",
    test_size: float = 0.2,
    random_state: int = 42,
    output_dir: Optional[Path] = None
) -> pd.DataFrame:
    """
    Run comprehensive baseline benchmark.
    
    Args:
        feature_path: Path to feature table
        grade_col: Name of target column
        test_size: Proportion of test set
        random_state: Random seed
        output_dir: Directory to save results
        
    Returns:
        DataFrame with benchmark results
    """
    LOGGER.info(f"Loading data from {feature_path}")
    df = load_feature_table(feature_path)
    LOGGER.info(f"Loaded {len(df)} rows")
    
    # Prepare data
    X, y, feature_names = prepare_data(df, grade_col)
    LOGGER.info(f"Features: {len(feature_names)}, Samples: {len(X)}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = []
    
    # 1. Ridge Regression (Original Baseline)
    LOGGER.info("Evaluating Ridge Regression...")
    ridge = Ridge(alpha=1.0, random_state=random_state)
    metrics = evaluate_model(ridge, X_train_scaled, X_test_scaled, y_train, y_test, "Ridge")
    metrics["features_used"] = len(feature_names)
    metrics["feature_selection"] = "none"
    results.append(metrics)
    
    # 2. Random Forest (Ensemble Baseline)
    LOGGER.info("Evaluating Random Forest...")
    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1
    )
    metrics = evaluate_model(rf, X_train, X_test, y_train, y_test, "Random Forest")
    metrics["features_used"] = len(feature_names)
    metrics["feature_selection"] = "none"
    results.append(metrics)
    
    # 3. Gradient Boosting (sklearn)
    LOGGER.info("Evaluating Gradient Boosting...")
    gb = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=random_state
    )
    metrics = evaluate_model(gb, X_train, X_test, y_train, y_test, "Gradient Boosting")
    metrics["features_used"] = len(feature_names)
    metrics["feature_selection"] = "none"
    results.append(metrics)
    
    # 4. XGBoost (if available)
    if HAS_XGB:
        LOGGER.info("Evaluating XGBoost...")
        xgb = XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        )
        metrics = evaluate_model(xgb, X_train, X_test, y_train, y_test, "XGBoost")
        metrics["features_used"] = len(feature_names)
        metrics["feature_selection"] = "none"
        results.append(metrics)
    
    # 5. LightGBM (if available)
    if HAS_LGBM:
        LOGGER.info("Evaluating LightGBM...")
        lgbm = LGBMRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1
        )
        metrics = evaluate_model(lgbm, X_train, X_test, y_train, y_test, "LightGBM")
        metrics["features_used"] = len(feature_names)
        metrics["feature_selection"] = "none"
        results.append(metrics)
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("r2", ascending=False)
    
    # Save results
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results_df.to_csv(output_dir / "baseline_benchmark_results.csv", index=False)
        
        # Save summary
        summary = {
            "dataset": str(feature_path),
            "n_samples": len(X),
            "n_features": len(feature_names),
            "test_size": test_size,
            "feature_names": feature_names,
            "best_model": results_df.iloc[0]["model"],
            "best_r2": float(results_df.iloc[0]["r2"]),
            "benchmark_date": pd.Timestamp.now().isoformat()
        }
        
        with open(output_dir / "baseline_benchmark_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        
        LOGGER.info(f"Results saved to {output_dir}")
    
    return results_df


def main():
    parser = argparse.ArgumentParser(
        description="Run improved baseline benchmark for learning path recommendation"
    )
    parser.add_argument(
        "--feature-path",
        type=Path,
        default=Path("dataset-analysis/feature_table.parquet"),
        help="Path to feature table (CSV or Parquet)"
    )
    parser.add_argument(
        "--grade-col",
        default="grade",
        help="Name of target column"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper_submission_code/benchmark_results"),
        help="Output directory for results"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of test set"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level"
    )
    
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    results = run_benchmark(
        feature_path=args.feature_path,
        grade_col=args.grade_col,
        test_size=args.test_size,
        output_dir=args.output_dir
    )
    
    print("\n" + "="*60)
    print("BASELINE BENCHMARK RESULTS")
    print("="*60)
    print(results[["model", "r2", "rmse", "mae", "mape"]].to_string(index=False))
    print("="*60)
    print(f"\nBest model: {results.iloc[0]['model']} (R² = {results.iloc[0]['r2']:.4f})")


if __name__ == "__main__":
    main()
