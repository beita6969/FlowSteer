import unittest
from pathlib import Path

from eval_only import create_vllm_generate_fn
from flowsteervnptai.dataloader.local_dataloader import LocalDataloader
from flowsteervnptai.entity.flowsteer_input import FlowSteerInput
from src.aflow_executor import AFlowExecutor
from src.interactive import create_prompt_builder
from src.interactive.workflow_env import InteractiveWorkflowEnv
from src.vllm_workflow_generator import WorkflowCodeGenerator
from train_interactive import load_config


class TestAflowExecutor(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.config = load_config("config/training_interactive.yaml")
        self.aflow_executor = AFlowExecutor(
            llm_config_path=self.config.get(
                "aflow_config_path", "config/aflow_llm.yaml"
            ),
            llm_model_name=self.config.get("aflow_executor_model", "gptoss120b"),
            timeout=int(self.config.get("execution_timeout", 600) or 600),
        )
        self.workflow_generator = WorkflowCodeGenerator(problem_type="math")

    async def test_execute_workflow(self):
        problem = "Write me a palindrome function in Python."
        problem_type = "code"
        env = InteractiveWorkflowEnv(problem=problem)
        prompt_builder = create_prompt_builder(compact=False)
        generate_fn = create_vllm_generate_fn(self.config)
        prompt = prompt_builder.build_initial_prompt(problem, problem_type)
        response = generate_fn(prompt)
        _, _, _ = env.step(response)
        final_dsl = env.get_dsl()
        print(f"DSL: {final_dsl}")
        workflow_code, _, _ = self.workflow_generator.generate(final_dsl)
        print(workflow_code)
        results = await self.aflow_executor.execute_workflow(
            problem=problem, problem_type="math", workflow_code=workflow_code
        )
        print(results)


if __name__ == "__main__":
    unittest.main()
