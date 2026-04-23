import pandas as pd
import networkx as nx
from pathlib import Path

class CurriculumGraph:
    def __init__(self, prerequisites_path: Path):
        self.graph = nx.DiGraph()
        self.load_graph(prerequisites_path)

    def load_graph(self, path: Path):
        """Loads a CSV with 'course_id' and 'prerequisite_id' columns."""
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            self.graph.add_edge(row['prerequisite_id'], row['course_id'])
            
    def get_feasible_courses(self, completed_courses: list) -> list:
        """Returns courses where all prerequisites are in completed_courses."""
        all_courses = set(self.graph.nodes())
        completed = set(completed_courses)
        remaining = all_courses - completed
        
        feasible = []
        for course in remaining:
            prereqs = set(self.graph.predecessors(course))
            if prereqs.issubset(completed):
                feasible.append(course)
        return feasible

    def get_successors(self, course_id: str) -> list:
        return list(self.graph.successors(course_id))

def generate_sample_curriculum(output_path: Path):
    """Generates a sample curriculum DAG."""
    data = [
        # Foundation Layer (Term 1)
        ("CS101", "CS201"), ("CS101", "CS202"),
        ("Math101", "CS201"), ("Math101", "Math201"),
        ("Eng101", "Eng201"),
        
        # Intermediate Layer (Term 2)
        ("CS201", "CS301"), ("CS201", "CS302"),
        ("CS202", "CS302"), ("CS202", "DS250"),
        ("Math201", "CS305"), ("Math201", "Math301"),
        
        # Specialization Layer (Term 3)
        ("CS301", "CS401"), ("CS301", "AI410"),
        ("CS302", "DS350"), ("CS302", "AI410"),
        ("DS250", "DS350"),
        ("CS305", "AI410"),
        
        # Capstone (Term 4)
        ("CS401", "CAP499"),
        ("AI410", "CAP499"),
        ("DS350", "CAP499"),
    ]
    df = pd.DataFrame(data, columns=["prerequisite_id", "course_id"])
    # Add some entry level courses (no prereqs)
    all_nodes = set(df["prerequisite_id"]).union(set(df["course_id"]))
    entry_nodes = ["CS101", "Math101", "Eng101"]
    for node in entry_nodes:
        if node not in df["prerequisite_id"].values:
            # Entry nodes don't necessarily need to be in the dataframe if they have no successors in this sample
            pass
            
    df.to_csv(output_path, index=False)
    print(f"Sample curriculum saved to {output_path}")

if __name__ == "__main__":
    output_dir = Path("/Users/kazirabbany/Documents/Proactive-Multiagent-LMS/data")
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_sample_curriculum(output_dir / "curriculum.csv")
