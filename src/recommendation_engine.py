import numpy as np
import pandas as pd
import random
from pathlib import Path
from utils_curriculum import CurriculumGraph

class PathRecommendationEngine:
    def __init__(self, curriculum_path: Path, feature_weights=None, feature_names=None, coef_path=None):
        self.curriculum = CurriculumGraph(curriculum_path)
        self.feature_names = feature_names
        
        # Load Ridge coefficients
        self.coef_dict = {}
        if coef_path and Path(coef_path).exists():
            coef_df = pd.read_csv(coef_path)
            self.coef_dict = dict(zip(coef_df['feature'], coef_df['standardized_coefficient']))
        
        # Initialize internal coefficients and weights based on feature_names
        self.feature_dim = len(feature_names) if feature_names is not None else 24
        self.coefficients = np.zeros(self.feature_dim)
        self.feature_weights = feature_weights if feature_weights is not None else np.ones(self.feature_dim)
        
        if feature_names is not None:
            for i, name in enumerate(feature_names):
                self.coefficients[i] = self.coef_dict.get(name, 0.0)

        self.pheromones = {} # (course_i, course_j) -> float

    def initialize_pheromones(self, initial_value=0.1):
        for u, v in self.curriculum.graph.edges():
            self.pheromones[(u, v)] = initial_value

    def get_course_score(self, course_id, student_features):
        """
        Calculates the OBJECTIVE success score for a specific course.
        Representing the 'Ground Truth' academic reality (e.g., Ridge coeffs).
        This remains FIXED during optimization to ensure search validity.
        """
        # Seeding ensures each course has a fixed 'personality' / difficulty profile
        state = random.getstate()
        random.seed(course_id)
        # Unique difficulty/behavior offset for this course
        # Some courses reward engagement more than others
        course_difficulty_mask = np.array([random.uniform(-1.0, 1.0) for _ in range(self.feature_dim)])
        random.setstate(state)
        
        # Predicted success = Basic Behavioral Signal + Course-Specific Alignment
        # This is what we want to maximize.
        score = np.dot(student_features, self.coefficients + course_difficulty_mask)
        return score

    def get_fitness(self, path: list, student_features: np.array):
        """
        Calculates the objective aggregate fitness of a path. 
        Higher is better. Purely based on predicted success (coefficients).
        """
        if not path or len(student_features) != self.feature_dim: return 0
        return sum(self.get_course_score(c, student_features) for c in path) / len(path)

    def is_path_valid(self, path):
        """Strict check for prerequisite satisfaction."""
        completed = []
        for course in path:
            prereqs = set(self.curriculum.graph.predecessors(course))
            if not prereqs.issubset(set(completed)):
                return False
            completed.append(course)
        return True

    def aco_construct_path(self, student_features, alpha=1.0, beta=2.0, max_steps=6):
        """ACO layer: Probabilistic path construction."""
        completed = []
        path = []
        
        current_node = None
        for _ in range(max_steps):
            feasible = self.curriculum.get_feasible_courses(completed)
            if not feasible: break

            probs = []
            for next_node in feasible:
                tau = self.pheromones.get((current_node, next_node), 0.1) if current_node else 0.1
                
                # Heuristic (eta) uses the objective score PLUS optimization weights.
                # RESEARCH NOTE: We decouple the Search Heuristics (biased by PSO)
                # from the Objective Fitness (True GPA). This prevents tautological 
                # feedback loops and ensures the PSO actually 'discovers' optimal 
                # behavioral features for recommendation.
                base_score = self.get_course_score(next_node, student_features)
                personalized_bias = np.dot(student_features, self.feature_weights)
                
                eta = max(0.01, base_score + personalized_bias)
                
                probs.append((tau**alpha) * (eta**beta))

            sum_probs = sum(probs)
            if sum_probs <= 0:
                next_node = random.choice(feasible)
            else:
                norm_probs = [p / sum_probs for p in probs]
                next_node = np.random.choice(feasible, p=norm_probs)

            path.append(next_node)
            completed.append(next_node)
            current_node = next_node

        return path

    def abc_refine_path(self, path, student_features, iterations=10, limit=5):
        """ABC layer: Local refinement/mutation of the path."""
        best_path = list(path)
        best_fitness = self.get_fitness(best_path, student_features)
        
        trials = 0
        for _ in range(iterations):
            if trials >= limit: break
            
            new_path = list(best_path)
            if len(new_path) >= 2:
                idx1, idx2 = random.sample(range(len(new_path)), 2)
                new_path[idx1], new_path[idx2] = new_path[idx2], new_path[idx1]
                
                if self.is_path_valid(new_path):
                    new_fitness = self.get_fitness(new_path, student_features)
                    if new_fitness > best_fitness:
                        best_path = new_path
                        best_fitness = new_fitness
                        trials = 0
                        continue
            
            trials += 1
                    
        return best_path

def run_hybrid_engine(student_features, curriculum_path, params, feature_names=None, coef_path=None):
    engine = PathRecommendationEngine(
        curriculum_path, 
        feature_weights=params['weights'], 
        feature_names=feature_names,
        coef_path=coef_path
    )
    engine.initialize_pheromones()
    
    path = engine.aco_construct_path(student_features, alpha=params['alpha'], beta=params['beta'])
    refined_path = engine.abc_refine_path(path, student_features)
    
    return refined_path, engine.get_fitness(refined_path, student_features)
