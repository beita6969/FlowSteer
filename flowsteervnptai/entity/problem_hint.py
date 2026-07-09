from dataclasses import dataclass

@dataclass
class ProblemHint:
    """Problem hint for LLM"""

    problem_type: str
    hint: str
