
import argparse
import random
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import copy
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
LOGGER = logging.getLogger("ABC")

class ABCFeatureSelector:
    def __init__(self, n_bees=20, n_iterations=15, limit=5):
        self.n_bees = n_bees # Total bees (Employed + Onlooker)
        self.n_employed = n_bees // 2
        self.n_onlooker = n_bees - self.n_employed
        self.n_iterations = n_iterations
        self.limit = limit # Abandonment limit

    def _evaluate(self, feature_mask, X_train, X_val, y_train, y_val):
        indices = np.where(feature_mask == 1)[0]
        if len(indices) == 0:
            return -1.0
        
        model = Ridge(alpha=1.0)
        model.fit(X_train[:, indices], y_train)
        return model.score(X_val[:, indices], y_val)

    def _neighbor(self, current_mask):
        # Flip random bit
        new_mask = current_mask.copy()
        idx = random.randint(0, len(new_mask) - 1)
        new_mask[idx] = 1 - new_mask[idx]
        return new_mask

    def fit(self, X, y):
        n_features = X.shape[1]
        feature_names = X.columns.tolist()
        
        # Data Prep
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # Initialization
        # Solutions: Binary masks
        solutions = [np.random.randint(0, 2, n_features) for _ in range(self.n_employed)]
        fitness = [self._evaluate(sol, X_train_scaled, X_val_scaled, y_train, y_val) for sol in solutions]
        trials = [0] * self.n_employed
        
        best_solution = solutions[np.argmax(fitness)].copy()
        best_fitness = max(fitness)
        
        for iteration in range(self.n_iterations):
            # 1. Employed Bees Phase
            for i in range(self.n_employed):
                # Produce candidate solution
                new_sol = self._neighbor(solutions[i])
                new_fit = self._evaluate(new_sol, X_train_scaled, X_val_scaled, y_train, y_val)
                
                # Greedy selection
                if new_fit > fitness[i]:
                    solutions[i] = new_sol
                    fitness[i] = new_fit
                    trials[i] = 0
                else:
                    trials[i] += 1
            
            # 2. Onlooker Bees Phase
            # Calculate probabilities based on fitness (softmax or proportion)
            # Handle negative fitness for probability calculation
            min_fit = min(fitness)
            if min_fit < 0:
                adj_fitness = [f - min_fit + 0.001 for f in fitness]
            else:
                adj_fitness = fitness
            
            sum_fit = sum(adj_fitness)
            probs = [f / sum_fit for f in adj_fitness]
            
            # Onlookers select employed bees
            for _ in range(self.n_onlooker):
                # Select parent based on probability
                i = np.random.choice(range(self.n_employed), p=probs)
                
                new_sol = self._neighbor(solutions[i])
                new_fit = self._evaluate(new_sol, X_train_scaled, X_val_scaled, y_train, y_val)
                
                if new_fit > fitness[i]:
                    solutions[i] = new_sol
                    fitness[i] = new_fit
                    trials[i] = 0
                else:
                    trials[i] += 1

            # 3. Scout Bees Phase
            for i in range(self.n_employed):
                if trials[i] >= self.limit:
                    LOGGER.info(f"Iter {iteration}: Abandoning solution {i} (Trials: {trials[i]})")
                    solutions[i] = np.random.randint(0, 2, n_features)
                    fitness[i] = self._evaluate(solutions[i], X_train_scaled, X_val_scaled, y_train, y_val)
                    trials[i] = 0

            # Update Global Best
            current_best_idx = np.argmax(fitness)
            if fitness[current_best_idx] > best_fitness:
                best_fitness = fitness[current_best_idx]
                best_solution = solutions[current_best_idx].copy()
                selected_count = sum(best_solution)
                LOGGER.info(f"Iter {iteration}: New Best R2={best_fitness:.4f} with {selected_count} features")

        best_indices = np.where(best_solution == 1)[0]
        best_features = [feature_names[i] for i in best_indices]
        
        return best_features, best_fitness

def main():
    parser = argparse.ArgumentParser(description="ABC Feature Selection")
    parser.add_argument("--feature-path", type=Path, required=True)
    parser.add_argument("--grade-col", default="grade")
    parser.add_argument("--output-path", type=Path, default=Path("dataset-analysis/abc_selected_features.txt"))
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
    if "student_id" in X.columns: X = X.drop(columns=["student_id"])
    if "outcome_id" in X.columns: X = X.drop(columns=["outcome_id"])
    
    y = df[args.grade_col]
    
    LOGGER.info(f"Starting ABC on {X.shape[1]} features...")
    
    abc = ABCFeatureSelector(n_bees=20, n_iterations=20, limit=5)
    best_feats, best_score = abc.fit(X, y)
    
    LOGGER.info(f"ABC Finished. Best R2: {best_score:.4f}")
    LOGGER.info(f"Selected Features: {best_feats}")
    
    with open(args.output_path, "w") as f:
        f.write(f"Best R2: {best_score}\n")
        f.write("Selected Features:\n")
        for ft in best_feats:
            f.write(f"{ft}\n")

if __name__ == "__main__":
    main()
