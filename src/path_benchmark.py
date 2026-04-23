import numpy as np
import pandas as pd
from pathlib import Path
from recommendation_engine import PathRecommendationEngine, run_hybrid_engine
from pso_parameter_tuner import PSOParameterTuner

def run_benchmark(features_path, curriculum_path, coef_path):
    print("--- Starting Recommendation Benchmark ---")
    
    # Load student features
    df = pd.read_parquet(features_path)
    df = df.select_dtypes(include=["number"]).fillna(0)
    
    # Cache Student IDs for reference
    student_ids = df["student_id"].values if "student_id" in df.columns else np.arange(len(df))
    
    # Identify behavioral features (skip IDs and non-predictor columns)
    metadata_cols = ["student_id", "outcome_id", "course_id", "course_name", "assignment_group", "assignment_name", "grade", "target", "outcome_timestamp", "grade_timestamp", "due_timestamp", "source_file", "source_sheet"]
    # Also skip window start/end columns
    drop_cols = metadata_cols + [col for col in df.columns if "_start" in col or "_end" in col or "_timestamp" in col]
    
    feature_names = [col for col in df.columns if col not in drop_cols]
    print(f"Detected {len(feature_names)} behavioral features.")
    
    # Ensure no nans in features AND only include students with some activity signals
    # We want rows where at least one behavioral feature is non-zero
    df_active = df[df[feature_names].gt(0).any(axis=1)].copy()
    df_clean = df_active.dropna(subset=feature_names)
    
    print(f"Found {len(df_clean)} students with active behavioral signals.")
    benchmark_students = df_clean[feature_names].head(100).values
    # Update student_ids to match the active subset
    student_ids = df_clean["student_id"].values if "student_id" in df_clean.columns else np.arange(len(df_clean))
    feature_dim = len(feature_names)
    
    results = []
    
    # Methodology Definitions
    methods = [
        "1. Baseline (Random-Greedy)",
        "2. ACO Alone (Fixed Params)",
        "3. ACO + ABC (No PSO)",
        "4. Final Hybrid (PSO-ACO-ABC)"
    ]
    
    # PSO Tuning (Layer 3)
    print(f"Tuning PSO parameters for the Hybrid model ({feature_dim} features)...")
    # Increase complexity for better results
    tuner = PSOParameterTuner(n_particles=20, n_iterations=20, feature_dim=feature_dim)
    best_params = tuner.tune(benchmark_students[:5], curriculum_path, feature_names=feature_names, coef_path=coef_path)
    
    # Load profiles if available
    profile_path = Path("/Users/kazirabbany/Documents/Proactive-Multiagent-LMS/dataset-analysis/student_profiles.csv")
    profiles_df = pd.read_csv(profile_path) if profile_path.exists() else None
    
    for s_idx, features in enumerate(benchmark_students):
        s_id = str(student_ids[s_idx])
        matching_profile = profiles_df[profiles_df["student_id"].astype(str) == s_id]
        s_label = matching_profile["profile_label"].iloc[0] if not matching_profile.empty else "Unknown"
        
        print(f"Processing Student {s_idx+1}/10 (ID: {s_id}, Persona: {s_label})...")
        
        # Method 1: Baseline
        engine = PathRecommendationEngine(curriculum_path, feature_weights=np.ones(feature_dim), feature_names=feature_names, coef_path=coef_path)
        path_b = engine.aco_construct_path(features, alpha=0, beta=0) 
        fit_b = engine.get_fitness(path_b, features)
        results.append({"Student": s_id, "Persona": s_label, "Method": methods[0], "Fitness": fit_b, "Path_Length": len(path_b)})
        
        # Method 2: ACO Alone
        path_aco = engine.aco_construct_path(features, alpha=1.0, beta=1.0)
        fit_aco = engine.get_fitness(path_aco, features)
        results.append({"Student": s_id, "Persona": s_label, "Method": methods[1], "Fitness": fit_aco, "Path_Length": len(path_aco)})
        
        # Method 3: ACO + ABC
        path_abc = engine.abc_refine_path(path_aco, features)
        fit_abc = engine.get_fitness(path_abc, features)
        results.append({"Student": s_id, "Persona": s_label, "Method": methods[2], "Fitness": fit_abc, "Path_Length": len(path_abc)})
        
        # Method 4: Final Hybrid
        path_h, fit_h = run_hybrid_engine(features, curriculum_path, best_params, feature_names=feature_names, coef_path=coef_path)
        results.append({"Student": s_id, "Persona": s_label, "Method": methods[3], "Fitness": fit_h, "Path_Length": len(path_h)})
        
        if s_idx < 3: # Sample paths for the report
             print(f"   [Rec] {' -> '.join(map(str, path_h[:5]))}...")
        
    res_df = pd.DataFrame(results)
    
    # Global Summary
    summary = res_df.groupby("Method").agg({"Fitness": ["mean", "std"], "Path_Length": "mean"})
    print("\n--- GLOBAL BENCHMARK SUMMARY ---")
    print(summary)
    
    # Persona-based Summary
    if profiles_df is not None:
        p_summary = res_df.groupby(["Persona", "Method"]).agg({"Fitness": "mean"})
        print("\n--- PERFORMANCE BY LEARNER PERSONA ---")
        print(p_summary)
    
    output_path = Path("/Users/kazirabbany/Documents/Proactive-Multiagent-LMS/dataset-analysis/path_benchmark_results.csv")
    res_df.to_csv(output_path, index=False)
    print(f"\nDetailed results saved to {output_path}")

if __name__ == "__main__":
    base_path = Path("/Users/kazirabbany/Documents/Proactive-Multiagent-LMS")
    feat_path = base_path / "dataset-analysis/feature_table.parquet"
    cur_path = base_path / "data/real_curriculum.csv"
    coef_path = base_path / "dataset-analysis/model_coefficients_v2.csv"
    
    if feat_path.exists() and cur_path.exists():
        run_benchmark(feat_path, cur_path, coef_path)
    else:
        print(f"Missing required files. Looked in:\n{feat_path}\n{cur_path}")
