# Hybrid Swarm Intelligence Framework for Adaptive Learning Path Recommendation

> PSO + ACO + ABC hybrid metaheuristic for personalized learning path optimization in curriculum graphs.

## Paper

**"A Hybrid Swarm Intelligence Framework for Adaptive Learning Path Recommendation"**

- **Authors:** Kanat Kozhakhmet, Kazi Golam Rabbany, Orazkul Aldamzhar, Timur Bakibayev
- **Affiliation:** School of Digital Technologies, Narxoz University, Almaty, Kazakhstan
- **Project code:** AP26196023

### Abstract

Personalized education requires learning path recommendations that adapt to individual performance while satisfying prerequisite constraints. This paper proposes a Hybrid Swarm Intelligence Framework combining Particle Swarm Optimization (PSO), Ant Colony Optimization (ACO), and Artificial Bee Colony (ABC) for adaptive learning path recommendation. The hybrid architecture assigns distinct roles: PSO optimizes continuous feature weights, ACO constructs prerequisite-feasible paths through pheromone-guided graph traversal, and ABC refines solutions through local neighborhood exploration. Validated on 8,783 learners (6.9M records) from Canvas LMS, the framework achieves consistent **4.26% improvement** in path fitness scores over baseline methods (*p* < 0.001, Cohen's *d* = 0.06).

## Repository Structure

```
├── paper/                    # LaTeX source and figures
├── src/                      # Source code
├── data/                     # Curriculum graph & synthetic demo data
└── results/                  # Benchmark results and aggregated statistics
```

## Setup

```bash
# Clone
git clone https://github.com/kgrsajid/hybrid-swarm-learning-path-recommendation.git
cd hybrid-swarm-learning-path-recommendation

# Install dependencies
pip install -r src/requirements.txt
```

## Source Code (`src/`)

### Data Preprocessing
| File | Description |
|------|-------------|
| `clean_logins.py` | Cleans raw activity logs from Canvas LMS |
| `feature_engineering.py` | Extracts 12-dimensional behavioral feature vectors (Intensity, Consistency, Diversity across 7/14/30-day windows) |

### Swarm Intelligence — Feature Selection
| File | Description |
|------|-------------|
| `pso_feature_selection.py` | PSO-based feature selection |
| `aco_feature_selection.py` | ACO-based feature selection |
| `abc_feature_selection.py` | ABC-based feature selection |
| `pso_parameter_tuner.py` | PSO hyperparameter tuning |

### Models & Evaluation
| File | Description |
|------|-------------|
| `baseline_model.py` | Ridge regression baseline |
| `improved_baseline.py` | RF, Gradient Boosting, XGBoost baselines |
| `recommendation_engine.py` | Learning path recommendation engine |
| `student_profiling.py` | Student profile construction |
| `benchmark_pipeline.py` | Main evaluation pipeline |
| `comprehensive_benchmark.py` | Full benchmark with all methods |
| `path_benchmark.py` | Path-level benchmarking |
| `utils_curriculum.py` | Curriculum graph utilities |

## Data (`data/`)

- **`curriculum.csv`** — Prerequisite edges (course → course)
- **`processed_curriculum_nodes.csv`** — Course metadata (name, year, term, level)
- **`real_courses.csv`** — Full course catalog
- **`synthetic/`** — Demo dataset with anonymized student IDs for reproducibility

> ⚠️ Real student behavioral data is not included due to privacy constraints. The synthetic dataset demonstrates the pipeline structure.

## Results (`results/`)

| File | Description |
|------|-------------|
| `paper_table_final.csv` | Summary table from the paper (Table 2) |
| `comprehensive_benchmark_results.csv` | Full per-student benchmark results |
| `detailed_results.csv` | Detailed per-student, per-method fitness scores |
| `feature_summary.csv` | Feature statistics across grade bins |

### Key Results (Table 2)

| Method | Fitness Score | Improvement | *p*-value |
|--------|:------------:|:-----------:|:---------:|
| Ridge Regression | 690.92 | baseline | — |
| Random Forest | 692.40 | +0.21% | 0.733 |
| Gradient Boosting | 694.66 | +0.54% | 0.418 |
| XGBoost | 679.04 | −1.72% | 0.010 |
| PSO Alone | 691.42 | +0.07% | 0.912 |
| ACO Alone | 699.40 | +1.23% | 0.093 |
| **PSO-ACO-ABC Hybrid** | **720.39** | **+4.26%** | **<0.001** |

## Citation

```bibtex
@article{kozhakhmet2026hybrid,
  title={A Hybrid Swarm Intelligence Framework for Adaptive Learning Path Recommendation},
  author={Kozhakhmet, Kanat and Rabbany, Kazi Golam and Aldamzhar, Orazkul and Bakibayev, Timur},
  journal={...},
  year={2026},
  note={Narxoz University, Project AP26196023}
}
```

## License

MIT License — see [LICENSE](LICENSE).

## Acknowledgements

This research was supported by Narxoz University under project code AP26196023. The study was reviewed and approved by the Narxoz University Research Ethics Committee.
