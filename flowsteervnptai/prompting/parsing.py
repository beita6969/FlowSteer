"""
Utilities for parsing prompts. Wrapper around FlowSteer basic prompt
"""


from flowsteervnptai.entity.extra_operator import ExtraOperator
from flowsteervnptai.prompting.templates import FLEXIBLE_OPERATORS_SYSTEM_PROMPT


def parse_system_prompt(extra_operators: list[ExtraOperator] | None = None) -> str:
    if not extra_operators:
        extra_solver_names = "",
        num_ops = 12,   # Default numbers of operators
        extra_ops_descriptions = "",
        extra_ops_examples = ""
    else:
        extra_solver_names = [e.name for e in extra_operators if e.is_solver]
        num_ops = len(extra_operators)
        extra_ops_descriptions = "\n".join([e.make_system_description() for e in extra_operators])
        extra_ops_examples = "\n".join([e.make_system_examples() for e in extra_operators])
    prompt = FLEXIBLE_OPERATORS_SYSTEM_PROMPT.format(
        extra_solver_names = extra_solver_names,
        num_ops = num_ops,
        extra_ops_descriptions = extra_ops_descriptions,
        extra_ops_examples = extra_ops_examples
    )

    return prompt
