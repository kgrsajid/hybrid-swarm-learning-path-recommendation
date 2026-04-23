import numpy as np
import pandas as pd
from pathlib import Path
from recommendation_engine import run_hybrid_engine

class PSOParameterTuner:
    def __init__(self, n_particles=10, n_iterations=10, feature_dim=24):
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.feature_dim = feature_dim
        self.dim = 2 + feature_dim 
        
        self.positions = np.random.rand(self.n_particles, self.dim)
        self.velocities = np.zeros((self.n_particles, self.dim))
        self.p_best = self.positions.copy()
        self.p_best_fitness = np.zeros(self.n_particles) - np.inf
        self.g_best = None
        self.g_best_fitness = -np.inf

    def fitness_function(self, params_vec, student_feature_set, curriculum_path, feature_names=None, coef_path=None):
        params = {
            'alpha': params_vec[0] * 5.0,
            'beta': params_vec[1] * 5.0,
            'weights': params_vec[2:]
        }
        
        total_fitness = 0
        for features in student_feature_set:
            _, fitness = run_hybrid_engine(features, curriculum_path, params, feature_names=feature_names, coef_path=coef_path)
            total_fitness += fitness
            
        return total_fitness / len(student_feature_set)

    def tune(self, student_feature_set, curriculum_path, feature_names=None, coef_path=None):
        w, c1, c2 = 0.7, 1.5, 1.5
        
        for iteration in range(self.n_iterations):
            for i in range(self.n_particles):
                fitness = self.fitness_function(self.positions[i], student_feature_set, curriculum_path, feature_names=feature_names, coef_path=coef_path)
                
                if fitness > self.p_best_fitness[i]:
                    self.p_best_fitness[i] = fitness
                    self.p_best[i] = self.positions[i].copy()
                
                if fitness > self.g_best_fitness:
                    self.g_best_fitness = fitness
                    self.g_best = self.positions[i].copy()
            
            r1, r2 = np.random.rand(self.n_particles, self.dim), np.random.rand(self.n_particles, self.dim)
            self.velocities = w * self.velocities + c1 * r1 * (self.p_best - self.positions) + c2 * r2 * (self.g_best - self.positions)
            self.positions = np.clip(self.positions + self.velocities, 0, 1)
            
            if (iteration + 1) % 5 == 0:
                print(f"PSO Iteration {iteration+1}: Best Global Fitness = {self.g_best_fitness:.4f}")
            
        return {
            'alpha': self.g_best[0] * 5.0,
            'beta': self.g_best[1] * 5.0,
            'weights': self.g_best[2:]
        }
