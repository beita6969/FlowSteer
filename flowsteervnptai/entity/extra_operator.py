from dataclasses import dataclass


@dataclass
class ExtraOperator:
    """
    Base class for extra operators
    """
    name: str
    short_description: str
    usage: str
    is_solver: bool

    def make_system_description(self) -> str:
        return f"- **{self.name}**: {self.short_description} -> {self.usage}"
