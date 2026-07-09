from dataclasses import dataclass
from pathlib import Path
import json

@dataclass
class ProblemsManager:
    """Manage problem's config"""
    problems_spec_path: Path

    def __post_init__(self):
        with self.problems_spec_path.open("r") as f:
            data = json.load(f)

        self.problem_hints = data

    def get_hint(self, problem_type: str) -> str:
        return self.problem_hints.get(problem_type, "default")
