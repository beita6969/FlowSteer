from dataclasses import asdict, dataclass
from pathlib import Path
import json

from flowsteervnptai.entity.extra_operator import ExtraOperator


@dataclass
class OperatorsManager:
    """Class for managing operators"""
    operators_path: Path

    def __post_init__(self):
        try:
            with open(self.operators_path, "r") as f:
                data = json.load(f)
            self.operators = [
                ExtraOperator(
                    name=d['name'],
                    short_description=d['short_description'],
                    usage=d['usage'],
                    is_solver=d['is_solver']
                )
                for d in data
            ]
        except Exception:
            self.operators: list[ExtraOperator] = []

    def add_operators(self, operators: list[ExtraOperator]):
        final_operators = self.operators + operators
        raw_operators_data = [
            asdict(o) for o in final_operators
        ]
        with open(self.operators_path,  "w") as f:
            json.dump(raw_operators_data, f, indent=2)

    def get_operators_names(self) -> list[str]:
        return [o.name for o in self.operators]

    def get_solvers_names(self) -> list[str]:
        return [o.name for o in self.operators if o.is_solver]
