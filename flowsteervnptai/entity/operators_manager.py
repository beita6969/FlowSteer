import json
from dataclasses import asdict, dataclass
from pathlib import Path

from flowsteervnptai.entity.extra_operator import ExtraOperator
from flowsteervnptai.entity.operator_signature import OperatorSignature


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
                    name=d["name"],
                    short_description=d["short_description"],
                    usage=d["usage"],
                    is_solver=d["is_solver"],
                    is_checker=d["is_checker"],
                    signature=OperatorSignature(**d["signature"]),
                )
                for d in data
            ]
        except Exception as e:
            print(e)
            self.operators: list[ExtraOperator] = []

    def add_operators(self, operators: list[ExtraOperator]):
        final_operators = self.operators + operators
        raw_operators_data = [asdict(o) for o in final_operators]
        with open(self.operators_path, "w") as f:
            json.dump(raw_operators_data, f, indent=2)

    def get_operators_names(self) -> list[str]:
        return [o.name for o in self.operators]

    def get_solvers_names(self) -> list[str]:
        return [o.name for o in self.operators if o.is_solver]

    def get_checkers_names(self) -> list[str]:
        return [o.name for o in self.operators if o.is_checker]

    def get_signatures(self) -> dict[str, dict]:
        return {op.name: asdict(op.signature) for op in self.operators}

    def correction_dict(self) -> dict[str, str]:
        return {
            "Giver": "Custom",
            "Generator": "Custom",
            "Solver": "Custom",
            "Thinker": "Custom",
            "Reasoner": "Custom",
            "Answer": "Custom",
            "Coder": "Programmer",
            "Code": "Programmer",
            "Python": "Programmer",
            "Execute": "Programmer",
            "Calc": "Programmer",
            "Calculator": "Programmer",
            "Check": "Review",
            "Verify": "Review",
            "Validate": "Review",
            "Fix": "Revise",
            "Correct": "Revise",
            "Improve": "Revise",
            "Vote": "ScEnsemble",
            "Ensemble": "ScEnsemble",
            "Select": "ScEnsemble",
            "Cust": "Custom",
            "Prog": "Programmer",
            "Rev": "Review",
            "Sc": "ScEnsemble",
            "custom": "Custom",
            "programmer": "Programmer",
            "review": "Review",
            "revise": "Revise",
            "scensemble": "ScEnsemble",
            "test": "Test",
            "format": "Format",
            "decompose": "Decompose",
            "verify": "Verify",
            "plan": "Plan",
            "aggregate": "Aggregate",
            "Break": "Decompose",
            "Split": "Decompose",
            "Divide": "Decompose",
            "Combine": "Aggregate",
            "Merge": "Aggregate",
            "Join": "Aggregate",
            "Collect": "Aggregate",
            "Confirm": "Verify",
            "Strategy": "Plan",
            "Think": "Plan",
            "Approach": "Plan",
        }
