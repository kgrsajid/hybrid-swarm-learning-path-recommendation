
import argparse
import pandas as pd
import numpy as np
import logging
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# Import Selectors (Assuming they are in same dir, or we simply re-implement classes here to avoid import issues or use exec)
# For simplicity and robustness, I will import the classes from the files I just created if possible, 
# but to avoid path/module errors, I'll rely on subprocess or just importing if python path allows.
# Given the setup, I'll assume I can import. If not, I'll just use the file execution method or code duplication.
# Actually, the user environment might not treat logic as a package. 
# Plan B: Define standard Wrapper classes here that call the CLIs or import if safe.
# Safest approach: Import the files dynamically.


import sys
sys.path.append(str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
LOGGER = logging.getLogger("BENCHMARK")

# Dynamic Imports
try:
    from aco_feature_selection import ACTFeatureSelector
    from pso_feature_selection import PSOFeatureSelector
    from abc_feature_selection import ABCFeatureSelector
except ImportError:
    # Fallback if running from root
    from dataset_analysis.aco_feature_selection import ACTFeatureSelector
    from dataset_analysis.pso_feature_selection import PSOFeatureSelector
    from dataset_analysis.abc_feature_selection import ABCFeatureSelector

# Models
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception as e:
    LOGGER.warning(f"XGBoost could not be imported: {e}")
    HAS_XGB = False

def evaluate_model(model, X_train, X_val, y_train, y_val):
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    return {
        "R2": r2_score(y_val, preds),
        "RMSE": np.sqrt(mean_squared_error(y_val, preds)),
        "MAE": mean_absolute_error(y_val, preds)
    }

def main():
    parser = argparse.ArgumentParser(description="Unified Benchmark Pipeline")
    parser.add_argument("--feature-path", type=Path, default=Path("dataset-analysis/features_synthetic_v2.parquet"))
    parser.add_argument("--grade-col", default="grade")
    parser.add_argument("--output-dir", type=Path, default=Path("dataset-analysis"))
    args = parser.parse_args()

    # Load Data
    if args.feature_path.suffix == ".parquet":
        df = pd.read_parquet(args.feature_path)
    else:
        df = pd.read_csv(args.feature_path)
    
    df = df.select_dtypes(include=["number"]).fillna(0)
    X_raw = df.drop(columns=[args.grade_col])
    if "student_id" in X_raw.columns: X_raw = X_raw.drop(columns=["student_id"])
    if "outcome_id" in X_raw.columns: X_raw = X_raw.drop(columns=["outcome_id"])
    y = df[args.grade_col]
    
    # Pre-scale for consistency
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_raw), columns=X_raw.columns)
    
    feature_names = X_raw.columns.tolist()
    
    # Matrix Definitions
    # Using 50 iterations for all algorithms for maximum stability and performance
    selectors = {
        "None (All Features)": None,
        "ACO": ACTFeatureSelector(n_ants=20, n_iterations=50), 
        "PSO": PSOFeatureSelector(n_particles=20, n_iterations=50),
        "ABC": ABCFeatureSelector(n_bees=20, n_iterations=50)
    }
    
    models = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(n_estimators=50, max_depth=5, learning_rate=0.1, random_state=42)
    else:
        LOGGER.warning("XGBoost not installed, skipping.")

    results = []
    
    # Run Benchmark
    for sel_name, selector in selectors.items():
        LOGGER.info(f"--- Running Selector: {sel_name} ---")
        
        selected_feats = feature_names
        
        if selector is not None:
            # Perform Selection (Using Ridge internally usually)
            # Note: Selectors in our impl assume raw DF interaction mostly, 
            # let's adapt to pass clean X, y
            # Re-instantiate to reset state if needed (50 iterations for all)
            if sel_name == "ACO": selector = ACTFeatureSelector(n_ants=20, n_iterations=50)
            if sel_name == "PSO": selector = PSOFeatureSelector(n_particles=20, n_iterations=50)
            if sel_name == "ABC": selector = ABCFeatureSelector(n_bees=20, n_iterations=50)
            
            # Selectors return list of strings
            try:
                selected_feats, _ = selector.fit(X_raw, y) # Pass raw, they handle scaling split internally
                LOGGER.info(f"Selected {len(selected_feats)} features: {selected_feats}")
            except Exception as e:
                LOGGER.error(f"Selector {sel_name} failed: {e}")
                selected_feats = feature_names # Fallback

        # Check if selection is empty
        if not selected_feats:
            LOGGER.warning(f"{sel_name} selected 0 features. Using all.")
            selected_feats = feature_names

        # Prepare Data Subset
        X_subset = X_scaled[selected_feats]
        X_train, X_val, y_train, y_val = train_test_split(X_subset, y, test_size=0.2, random_state=42)

        for mod_name, model in models.items():
            LOGGER.info(f"Training Model: {mod_name} with features from {sel_name}")
            metrics = evaluate_model(model, X_train, X_val, y_train, y_val)
            
            res = {
                "Selector": sel_name,
                "Model": mod_name,
                "Num_Features": len(selected_feats),
                "R2": metrics["R2"],
                "RMSE": metrics["RMSE"],
                "MAE": metrics["MAE"],
                "Features": str(selected_feats)
            }
            results.append(res)
            LOGGER.info(f"Result: R2={res['R2']:.4f}")

    # Save
    res_df = pd.DataFrame(results)
    res_df.sort_values("R2", ascending=False, inplace=True)
    res_df.to_csv(args.output_dir / "benchmark_results.csv", index=False)
    LOGGER.info(f"Benchmark Saved to {args.output_dir / 'benchmark_results.csv'}")

if __name__ == "__main__":
    main()
