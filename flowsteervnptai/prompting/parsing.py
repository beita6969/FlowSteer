"""
Utilities for parsing prompts. Wrapper around FlowSteer basic prompt
"""


from flowsteervnptai.entity.extra_operator import ExtraOperator
from flowsteervnptai.prompting.templates import FLEXIBLE_OPERATORS_SYSTEM_PROMPT


def parse_system_prompt(operators: list[ExtraOperator], examples_str: str) -> str:
    solver_names = "\\".join([e.name for e in operators if e.is_solver])
    num_ops = len(operators)
    ops_descriptions = "\n".join([e.make_system_description() for e in operators])

    prompt = FLEXIBLE_OPERATORS_SYSTEM_PROMPT.format(
        solver_names = solver_names,
        num_ops = num_ops,
        ops_descriptions = ops_descriptions,
        workflow_examples = examples_str
    )

    return prompt
