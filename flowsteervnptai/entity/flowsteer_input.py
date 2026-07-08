from abc import ABC
from dataclasses import dataclass


class TaskMeta(ABC):
    "Interface for domain-specific meta fields"


@dataclass
class MathTaskMeta(TaskMeta):
    full_solution: str
    level: str
    type: str


@dataclass
class CodeTaskMeta(TaskMeta):
    task_id: str
    entry_point: str
    test: str


@dataclass
class QATaskMeta(TaskMeta):
    qa_id: str
    has_answer: bool
    all_answers: list[str]


@dataclass
class FlowSteerInput:
    """Base class for FlowSteer input format"""

    problem: str
    problem_type: str
    source: str
    ground_truth: str
    meta: TaskMeta
