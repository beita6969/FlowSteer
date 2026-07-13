import unittest
from pathlib import Path

from flowsteervnptai.entity.operators_manager import OperatorsManager
from flowsteervnptai.workflow.workflow_code_generator_v2 import WorkflowCodeGeneratorV2
from src.aflow_executor import AFlowExecutor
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
        operators_manager = OperatorsManager(Path("config/operators.json"))
        self.workflow_generator = WorkflowCodeGeneratorV2(
            operators_manager=operators_manager, problem_type="math"
        )
        self.workflow_generator = WorkflowCodeGenerator(problem_type="math")

    async def test_execute_workflow(self):
        problem = "Write me a SQLite query to select all in `revenue` table."
        problem_type = "code"
        # problem = "What is 2 + 2 ?"
        # problem_type = "math"
        # dsl = "Plan -> [Custom, Programmer] -> ScEnsemble -> Review ? Revise : done"
        dsl = "Plan -> SQLGenerator: done -> Format"
        print(dsl)
        workflow_code, _, _ = self.workflow_generator.generate(dsl)
        print(workflow_code)
        results = await self.aflow_executor.execute_workflow(
            problem=problem, problem_type=problem_type, workflow_code=workflow_code
        )
        print(results)


if __name__ == "__main__":
    unittest.main()
