from dataclasses import dataclass
from pathlib import Path
import json


@dataclass
class ExamplesManager:
    """Managing examples"""

    examples_path: Path

    def __post_init__(self):
        with self.examples_path.open("r") as f:
            data = f.read().split("\n===\n")
        self.examples = {i: d for i, d in enumerate(data)}

    def create_examples_str(self) -> str:
        return "\n\n".join(self.examples.values())
