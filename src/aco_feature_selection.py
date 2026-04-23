
import argparse
import random
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
LOGGER = logging.getLogger("ACO")

class ACTFeatureSelector:
    def __init__(self, n_ants=10, n_iterations=10, alpha=1.0, beta=2.0, evaporation=0.1, q=1.0):
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha  # Pheromone importance
        self.beta = beta    # Heuristic importance
        self.evaporation = evaporation
        self.q = q  # Pheromone constant

    def fit(self, X, y):
        n_features = X.shape[1]
        feature_names = X.columns.tolist()
        
        # Initialize pheromones (small constant)
        pheromones = np.ones(n_features) * 0.1
        
        # Heuristic: Correlation with target (absolute value)
        correlations = X.corrwith(y).abs().fillna(0).values
        # Normalize heuristics
        heuristics = np.power(correlations, self.beta)
        
        best_r2 = -float("inf")
        best_features = []
        
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        for iteration in range(self.n_iterations):
            ant_solutions = []
            ant_scores = []
            
            for ant in range(self.n_ants):
                # Probabilistic construction
                selected_indices = []
                
                # Each ant selects n features (let's say random size between 5 and n_features/2)
                # Or simpler: traverse all features and decide to pick or not based on prob?
                # Standard ACO for FS: Iterate through features, verify transitions.
                # Simplified: Iterate all features, pick based on probability P_i
                
                probs = (pheromones ** self.alpha) * heuristics
                probs = probs / probs.sum()
                
                # Select a subset of features (e.g. 5 to 15)
                n_to_select = random.randint(3, min(20, n_features))
                selected_indices = np.random.choice(range(n_features), size=n_to_select, replace=False, p=probs)
                
                if len(selected_indices) == 0:
                    continue

                # Evaluate
                model = Ridge(alpha=1.0)
                model.fit(X_train_scaled[:, selected_indices], y_train)
                score = model.score(X_val_scaled[:, selected_indices], y_val)
                
                ant_solutions.append(selected_indices)
                ant_scores.append(score)
                
                if score > best_r2:
                    best_r2 = score
                    best_features = [feature_names[i] for i in selected_indices]
                    LOGGER.info(f"Iter {iteration} Ant {ant}: New Best R2={score:.4f} with {len(best_features)} features")

            # Update Pheromones
            # Evaporation
            pheromones *= (1 - self.evaporation)
            
            # Deposit
            for i, score in enumerate(ant_scores):
                if score > 0: # Only deposit for positive results
                    indices = ant_solutions[i]
                    deposit = self.q * score
                    pheromones[indices] += deposit

        return best_features, best_r2

def main():
    parser = argparse.ArgumentParser(description="ACO Feature Selection")
    parser.add_argument("--feature-path", type=Path, required=True)
    parser.add_argument("--grade-col", default="grade")
    parser.add_argument("--output-path", type=Path, default=Path("dataset-analysis/aco_selected_features.txt"))
    args = parser.parse_args()

    # Load data
    if args.feature_path.suffix == ".parquet":
        df = pd.read_parquet(args.feature_path)
    else:
        df = pd.read_csv(args.feature_path)
        
    df = df.select_dtypes(include=["number"]).fillna(0)
    
    if args.grade_col not in df.columns:
        print(f"Error: {args.grade_col} column missing.")
        return
        
    X = df.drop(columns=[args.grade_col])
    # Also drop IDs if they persisted as numbers (unlikely if strictly controlled, but safe check)
    if "student_id" in X.columns: X = X.drop(columns=["student_id"])
    if "outcome_id" in X.columns: X = X.drop(columns=["outcome_id"])
    
    y = df[args.grade_col]
    
    LOGGER.info(f"Starting ACO on {X.shape[1]} features...")
    
    aco = ACTFeatureSelector(n_ants=20, n_iterations=15)
    best_feats, best_score = aco.fit(X, y)
    
    LOGGER.info(f"ACO Finished. Best R2: {best_score:.4f}")
    LOGGER.info(f"Selected Features: {best_feats}")
    
    with open(args.output_path, "w") as f:
        f.write(f"Best R2: {best_score}\n")
        f.write("Selected Features:\n")
        for ft in best_feats:
            f.write(f"{ft}\n")

if __name__ == "__main__":
    main()
