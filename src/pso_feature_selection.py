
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
LOGGER = logging.getLogger("PSO")

class PSOFeatureSelector:
    def __init__(self, n_particles=20, n_iterations=15, w=0.5, c1=1.5, c2=1.5):
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.w = w   # Inertia weight
        self.c1 = c1 # Cognitive weight
        self.c2 = c2 # Social weight

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def fit(self, X, y):
        n_features = X.shape[1]
        feature_names = X.columns.tolist()
        
        # Initialize particles 
        # Position: Binary (0 or 1) - Random initialization
        # Velocity: Zero or small random
        
        particles_x = np.random.choice([0, 1], size=(self.n_particles, n_features))
        particles_v = np.random.uniform(-1, 1, size=(self.n_particles, n_features))
        
        p_best_x = particles_x.copy()
        p_best_scores = np.full(self.n_particles, -float("inf"))
        
        g_best_x = np.zeros(n_features)
        g_best_score = -float("inf")
        
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        for iteration in range(self.n_iterations):
            for i in range(self.n_particles):
                # 1. Evaluate Fitness
                features_idx = np.where(particles_x[i] == 1)[0]
                
                if len(features_idx) == 0:
                    score = -1.0 # Penalize empty selection
                else:
                    model = Ridge(alpha=1.0)
                    model.fit(X_train_scaled[:, features_idx], y_train)
                    score = model.score(X_val_scaled[:, features_idx], y_val)
                
                # 2. Update Personal Best
                if score > p_best_scores[i]:
                    p_best_scores[i] = score
                    p_best_x[i] = particles_x[i].copy()
                    
                # 3. Update Global Best
                if score > g_best_score:
                    g_best_score = score
                    g_best_x = particles_x[i].copy()
                    features_names = [feature_names[j] for j in features_idx]
                    LOGGER.info(f"Iter {iteration} Particle {i}: New Best R2={score:.4f} with {len(features_names)} features")

            # 4. Update Velocity and Position (Binary PSO)
            for i in range(self.n_particles):
                r1, r2 = np.random.rand(), np.random.rand()
                
                # Velocity update
                particles_v[i] = (self.w * particles_v[i]) + \
                                 (self.c1 * r1 * (p_best_x[i] - particles_x[i])) + \
                                 (self.c2 * r2 * (g_best_x - particles_x[i]))
                
                # Position update using Sigmoid transfer function
                sigmoid_v = self._sigmoid(particles_v[i])
                random_v = np.random.rand(n_features)
                
                # Rule: if sigmoid(v) > rand, x = 1, else x = 0
                particles_x[i] = (sigmoid_v > random_v).astype(int)

        best_features_indices = np.where(g_best_x == 1)[0]
        best_features = [feature_names[i] for i in best_features_indices]
        
        return best_features, g_best_score

def main():
    parser = argparse.ArgumentParser(description="PSO Feature Selection")
    parser.add_argument("--feature-path", type=Path, required=True)
    parser.add_argument("--grade-col", default="grade")
    parser.add_argument("--output-path", type=Path, default=Path("dataset-analysis/pso_selected_features.txt"))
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
    
    # Drop IDs
    if "student_id" in X.columns: X = X.drop(columns=["student_id"])
    if "outcome_id" in X.columns: X = X.drop(columns=["outcome_id"])
    
    y = df[args.grade_col]
    
    LOGGER.info(f"Starting PSO on {X.shape[1]} features...")
    
    pso = PSOFeatureSelector(n_particles=20, n_iterations=15)
    best_feats, best_score = pso.fit(X, y)
    
    LOGGER.info(f"PSO Finished. Best R2: {best_score:.4f}")
    LOGGER.info(f"Selected Features: {best_feats}")
    
    with open(args.output_path, "w") as f:
        f.write(f"Best R2: {best_score}\n")
        f.write("Selected Features:\n")
        for ft in best_feats:
            f.write(f"{ft}\n")

if __name__ == "__main__":
    main()
