import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from pathlib import Path

def categorize_students(features_path, n_clusters=4):
    print("--- Categorizing Students into Learner Profiles ---")
    
    # Load features
    df = pd.read_parquet(features_path)
    
    # Filter only the numeric columns and then drop metadata
    metadata_cols = ["student_id", "outcome_id", "course_id", "course_name", "assignment_group", "assignment_name", "grade", "target", "source_file", "source_sheet", "profile_id"]
    
    # Standardize: Group by Student ID first to get a 'Stable Persona'
    # We must keep student_id for grouping
    numeric_df = df.select_dtypes(include=[np.number]).fillna(0)
    if 'student_id' in df.columns:
        numeric_df['student_id'] = df['student_id']
        X_grouped = numeric_df.groupby('student_id').mean()
    else:
        X_grouped = numeric_df
    
    # Drop surviving metadata
    X_final = X_grouped.drop(columns=[col for col in metadata_cols if col in X_grouped.columns])
    # Also skip window start/end columns
    X_final = X_final.drop(columns=[col for col in X_final.columns if "_start" in col or "_end" in col or "_timestamp" in col])
    
    feature_names = X_final.columns.tolist()
    
    # Scale for clustering
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_final)
    
    # K-Means Clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    X_final['profile_id'] = kmeans.fit_predict(X_scaled)
    
    # Interpret clusters based on means
    cluster_means = X_final.groupby('profile_id')[feature_names].mean()

    # Calculate a composite engagement score for ranking clusters
    # Use 'event_count' and 'active_days' as primary signals
    cluster_means['engagement_score'] = (
        cluster_means.filter(like='event_count').mean(axis=1) + 
        cluster_means.filter(like='active_days').mean(axis=1)
    )
    
    # Rank clusters by engagement score
    ranked_indices = cluster_means['engagement_score'].sort_values(ascending=False).index.tolist()
    
    # Assign distinct labels to each rank
    profile_map = {
        ranked_indices[0]: "Consistent High-Achiever",
        ranked_indices[1]: "Steady Navigator",
        ranked_indices[2]: "Intense Crammer",
        ranked_indices[3]: "At-Risk/Low Engagement"
    }
            
    X_final['profile_label'] = X_final['profile_id'].map(profile_map)
    
    # Save student mapping (Index is student_id now)
    output_path = Path("/Users/kazirabbany/Documents/Proactive-Multiagent-LMS/dataset-analysis/student_profiles.csv")
    X_final.reset_index()[['student_id', 'profile_id', 'profile_label']].to_csv(output_path, index=False)
    
    print(f"Student profiles saved to {output_path}")
    print("\nProfile Distribution:")
    print(X_final['profile_label'].value_counts())
    
    return X_final, profile_map

if __name__ == "__main__":
    base_path = Path("/Users/kazirabbany/Documents/Proactive-Multiagent-LMS")
    feat_path = base_path / "dataset-analysis/feature_table.parquet"
    if feat_path.exists():
        categorize_students(feat_path)
    else:
        print(f"Feature file not found at {feat_path}")
