from dataclasses import dataclass

from flowsteervnptai.entity.operator_signature import OperatorSignature


@dataclass
class ExtraOperator:
    """
    Base class for extra operators
    """

    name: str
    short_description: str
    usage: str
    is_solver: bool
    is_checker: bool
    signature: OperatorSignature

    def make_system_description(self) -> str:
        return f"- **{self.name}**: {self.short_description} -> {self.usage}"
