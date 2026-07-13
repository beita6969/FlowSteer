from dataclasses import dataclass
from typing import Dict, Optional

from typing_extensions import List

from flowsteervnptai.entity.examples_manager import ExamplesManager
from flowsteervnptai.entity.operators_manager import OperatorsManager
from flowsteervnptai.entity.problems_manager import ProblemsManager
from flowsteervnptai.prompting.parsing import parse_system_prompt
from flowsteervnptai.prompting.templates import (
    FEEDBACK_TEMPLATE,
    HISTORY_TEMPLATE,
    PROMPT_REQUEST_TEMPLATE,
    STATE_TEMPLATE,
)


@dataclass
class PromptConfig:
    include_examples: bool = True
    include_negative_examples: bool = True
    include_constraints: bool = True
    include_current_state: bool = True
    max_history_turns: int = 5


@dataclass
class PromptBuilder:
    config: PromptConfig
    operators_manager: OperatorsManager
    examples_manager: ExamplesManager
    problems_manager: ProblemsManager

    def build_system_prompt(self, problem_type: str = "default") -> str:
        prompt = parse_system_prompt(
            self.operators_manager.operators,
            self.examples_manager.create_examples_str(),
        )
        hint = self.problems_manager.get_hint(problem_type)
        if hint:
            return f"{prompt}\n\n{hint}"
        return prompt

    def build_user_prompt(
        self,
        problem: str,
        current_dsl: str = "",
        total_operators: int = 0,
        unique_types: int = 0,
        round_number: int = 1,
        max_rounds: int = 15,
        node_ids: List[str] | None = None,
        last_success: Optional[bool] = None,
        last_result: str = "",
        last_message: str = "",
        history: List[Dict] | None = None,
    ) -> str:
        parts = []

        parts.append(f"## Problem\n{problem}")

        if self.config.include_current_state and round_number > 1:
            state = STATE_TEMPLATE.format(
                current_dsl=current_dsl or "(empty)",
                total_operators=total_operators,
                unique_types=unique_types,
                round_number=round_number,
                max_rounds=max_rounds,
                node_ids=", ".join(node_ids) if node_ids else "(none)",
            )
            parts.append(state)

        if last_success is not None:
            feedback = FEEDBACK_TEMPLATE.format(
                result_preview=last_result[:800] + "..."
                if len(last_result) > 800
                else last_result,
            )
            parts.append(feedback)

        if history and len(history) > 0:
            recent = history[-self.config.max_history_turns :]
            history_text = ""
            for h in recent:
                history_text += f"\nTurn {h.get('turn', '?')}:\n"
                history_text += f"  Action: {h.get('action', 'N/A')}\n"
                result_val = h.get("result", "N/A")
                history_text += f"  Result: {str(result_val)[:100]}...\n"
            parts.append(HISTORY_TEMPLATE.format(history=history_text))

        parts.append(f"\n## Your Turn\nRound {round_number}. Output your action:")

        return "\n".join(parts)

    def build_initial_prompt(
        self,
        problem: str,
        problem_type: str = "default",
    ) -> str:
        system = self.build_system_prompt(problem_type)
        user = self.build_user_prompt(
            problem=problem,
            round_number=1,
        )

        return f"{system}\n\n{user}"

    def build_continuation_prompt(
        self,
        problem: str,
        current_dsl: str,
        total_operators: int,
        unique_types: int,
        round_number: int,
        max_rounds: int,
        node_ids: List[str],
        last_success: bool,
        last_result: str,
        last_message: str,
        history: List[Dict] | None = None,
        problem_type: str = "default",
    ) -> str:
        system = self.build_system_prompt(problem_type)
        user = self.build_user_prompt(
            problem=problem,
            current_dsl=current_dsl,
            total_operators=total_operators,
            unique_types=unique_types,
            round_number=round_number,
            max_rounds=max_rounds,
            node_ids=node_ids,
            last_success=last_success,
            last_result=last_result,
            last_message=last_message,
            history=history,
        )
        return f"{system}\n\n{user}"

    def build_prompt_request(
        self,
        problem: str,
        operator_name: str,
        operator_description: str = "",
        context: str = "",
        problem_type: str = "default",
    ) -> str:
        pt = str(problem_type or "default").strip().lower()
        op = str(operator_name or "").strip()

        operator_rules: List[str] = []
        if op == "Programmer":
            if pt == "code":
                operator_rules = [
                    "OPERATOR-SPECIFIC RULES (Programmer / CODE):",
                    "- You are writing an instruction for a code generation model.",
                    "- Mention required signature / entry_point if provided in Context/tests.",
                    '- DO NOT write a step-by-step plan ("Step 1/2/3"); ask to implement code directly.',
                    "- Require: output ONLY Python code (no explanations, no markdown).",
                ]
            elif pt == "math":
                operator_rules = [
                    "OPERATOR-SPECIFIC RULES (Programmer / MATH):",
                    "- Write Python that computes the answer; define solve() and RETURN the final value.",
                    "- For EXACT answers: use sympy.Rational(a,b) for fractions, sympy.sqrt(n) for radicals.",
                    "- Example: return str(sympy.Rational(5,9)) → '5/9' (NOT 5/9 which gives 0.555...)",
                    "- Example: return str(sympy.sqrt(3)/3) → 'sqrt(3)/3' (NOT 0.577...)",
                    "- PREFER symbolic form over decimal approximations for MATH problems!",
                    "- Output ONLY Python code (no explanations, no markdown).",
                ]
        elif pt == "qa" and op in {"Custom", "Verify", "AnswerGenerate"}:
            operator_rules = [
                "OPERATOR-SPECIFIC RULES (QA):",
                "- Force SHORT final answer (usually 1-5 words).",
                "- No full sentences or extra words in the final answer field.",
            ]

        operator_rules_block = "\n".join(operator_rules).strip()
        if operator_rules_block:
            operator_rules_block += "\n"

        return PROMPT_REQUEST_TEMPLATE.format(
            operator_name=operator_name,
            operator_description=operator_description
            or f"A workflow operator that processes input and produces output.",
            context_block=(f"Context: {context}\n\n" if context else ""),
            problem=problem,
            operator_rules_block=operator_rules_block,
        )
