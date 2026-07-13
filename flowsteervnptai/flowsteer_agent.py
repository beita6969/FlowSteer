from dataclasses import dataclass, field
from typing import Callable, cast

from flowsteervnptai.entity.extra_operator import ExtraOperator
from flowsteervnptai.entity.flowsteer_input import CodeTaskMeta, FlowSteerInput
from flowsteervnptai.entity.flowsteer_output import FlowSteerOutput
from flowsteervnptai.entity.operators_manager import OperatorsManager
from flowsteervnptai.format_utils import sanitize_feedback
from flowsteervnptai.prompting.prompt_builder import PromptBuilder
from src.aflow_executor import AFlowExecutor
from src.interactive.prompt_templates import InteractivePromptBuilder
from src.interactive.workflow_builder import create_aflow_executor_wrapper
from src.interactive.workflow_env import EnvState, InteractiveWorkflowEnv, create_env


@dataclass
class FlowSteerAgent:
    """Wrapper class to run inferences on input data"""

    operators_manager: OperatorsManager
    aflow_executor: AFlowExecutor
    prompt_builder: PromptBuilder
    generate_fn: Callable
    num_workers: int
    max_rounds: int
    min_total_operators: int = 1
    require_checker: bool = False
    require_structure: bool = False
    extra_operators: list[ExtraOperator] | None = None

    def _build_executor_kwards(self, input: FlowSteerInput) -> dict:
        """Build arguments for executor"""
        executor_kwargs = {}
        if input.problem_type == "code":
            meta = cast(CodeTaskMeta, input.meta)
            if meta.test:
                executor_kwargs["test"] = meta.test
            if meta.entry_point:
                executor_kwargs["entry_point"] = meta.entry_point
        return executor_kwargs

    def _create_executor(self, input: FlowSteerInput) -> Callable:
        """Create executor for environment"""
        return create_aflow_executor_wrapper(
            self.aflow_executor,
            input.problem_type,
            operators_manager=self.operators_manager,
        )

    def _create_env(
        self, input: FlowSteerInput, executor: Callable
    ) -> InteractiveWorkflowEnv:
        """Create environment for agent to interact"""
        return create_env(
            problem=input.problem,
            problem_type=input.problem_type,
            executor=executor,
            executor_kwargs=self._build_executor_kwards(input),
            max_rounds=self.max_rounds,
            execute_each_step=True,
            finish_min_total_operators=self.min_total_operators,
            finish_require_checker=self.require_checker,
            finish_require_structure=self.require_structure,
            use_custom_prompts_in_execution=True,
        )

    def _processing_pred_obj(self, pred_obj):
        if isinstance(pred_obj, dict):
            pred_obj = (
                pred_obj.get("output")
                or pred_obj.get("answer")
                or pred_obj.get("response")
                or pred_obj.get("aggregated_answer")
                or pred_obj.get("solution")
                or pred_obj.get("result")
                or pred_obj
            )
            if isinstance(pred_obj, dict):
                for key in [
                    "output",
                    "answer",
                    "response",
                    "aggregated_answer",
                    "solution",
                    "result",
                ]:
                    if key in pred_obj and pred_obj[key]:
                        pred_obj = pred_obj[key]
                        break
        elif isinstance(pred_obj, list) and pred_obj:
            pred_obj = ", ".join(str(x) for x in pred_obj)

        return pred_obj

    def build_workflow(self, input: FlowSteerInput) -> FlowSteerOutput:
        executor = self._create_executor(input)
        env = self._create_env(input, executor)
        prompt = self.prompt_builder.build_initial_prompt(
            input.problem, input.problem_type
        )

        rounds_used = 0
        final_answer = ""
        final_dsl = ""

        # The purpose of this loop is to get the `final_answer` and `final_dsl`
        # The prompt and environment is updated through each loop.
        for round_idx in range(self.max_rounds):
            rounds_used = round_idx + 1
            # If awaiting prompt, disable thinking
            is_awaiting_prompt = (
                hasattr(env, "env_state") and env.env_state == EnvState.AWAITING_PROMPT
            )

            # 1. GET AGENT'S RESPONSE (reasoning, action type, ...)
            response = self.generate_fn(prompt, disable_thinking=is_awaiting_prompt)

            # 2. UPDATE ENVIRONMENT BASED ON AGENT'S RESPONSE
            feedback, success_list, active = env.step(response)
            print(feedback)
            done = not active

            # 3. IF ENVIRONMENT HAS FOUND FINAL ANSWER:
            ### update `final_answer`
            if hasattr(env, "final_answer") and getattr(env, "final_answer"):
                final_answer = getattr(env, "final_answer")

            ### update `final_answer`
            if (
                hasattr(env, "last_execution_result")
                and getattr(env, "last_execution_result") is not None
            ):
                final_answer = getattr(env, "last_execution_result")

            # 4. IF ENVIRONMENT HAS REACHED TERMINATE STATE:
            ### obtain `final_answer` and `final_dsl`
            ### break out of loop
            if done:
                final_dsl = env.get_dsl()
                if hasattr(env, "final_answer"):
                    final_answer = getattr(env, "final_answer")
                elif hasattr(env, "last_execution_result"):
                    final_answer = env.last_execution_result
                break

            # 5. ELSE IF ENVIRONMENT HAS NOT REACHED TERMINAL STATE:
            # update prompt for next step
            if hasattr(env, "env_state") and env.env_state == EnvState.AWAITING_PROMPT:
                # If env awaiting prompt, request for new prompt
                operator_name = env.pending_operator or "Custom"
                prompt = self.prompt_builder.build_prompt_request(
                    problem=input.problem,
                    operator_name=operator_name,
                    operator_description="",
                    context=getattr(env, "pending_prompt_context", "") or "",
                    problem_type=input.problem_type,
                )
            else:
                # If environment not awaiting prompt, build next prompt
                stats = env.graph.get_statistics() if hasattr(env, "graph") else {}
                prompt = self.prompt_builder.build_continuation_prompt(
                    problem=input.problem,
                    current_dsl=env.get_dsl(),
                    total_operators=stats.get("total_operators", 0),
                    unique_types=stats.get("unique_types", 0),
                    round_number=round_idx + 2,
                    max_rounds=self.max_rounds,
                    node_ids=[n.id for n in env.graph.nodes]
                    if hasattr(env, "graph")
                    else [],
                    last_success=all(success_list) if success_list else True,
                    last_result=sanitize_feedback(feedback),
                    last_message="",
                    problem_type=input.problem_type,
                )

        # 6. AFTER LOOP PROCESSING
        if not final_dsl:
            final_dsl = env.get_dsl() if hasattr(env, "get_dsl") else ""

        pred_obj = self._processing_pred_obj(final_answer)

        return FlowSteerOutput(
            pred_obj=str(pred_obj), dsl=final_dsl, rounds_used=rounds_used
        )
