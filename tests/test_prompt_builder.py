from pathlib import Path
import unittest

from eval_only import create_vllm_generate_fn
from flowsteervnptai.entity.examples_manager import ExamplesManager
from flowsteervnptai.entity.extra_operator import ExtraOperator
from flowsteervnptai.entity.operators_manager import OperatorsManager
from flowsteervnptai.entity.problems_manager import ProblemsManager
from flowsteervnptai.prompting.prompt_builder import PromptBuilder, PromptConfig
from src.interactive import InteractivePromptBuilder
from train_interactive import load_config


class TestPromptBuilder(unittest.TestCase):
    def setUp(self) -> None:
        prompt_config = PromptConfig()
        operators_manager = OperatorsManager(Path("config/operators.json"))
        examples_manager = ExamplesManager(Path("config/examples.txt"))
        hints_manager = ProblemsManager(Path("config/problem_hints.json"))
        self.prompt_builder = PromptBuilder(prompt_config, operators_manager, examples_manager, hints_manager)

        config = load_config("config/training_interactive.yaml")
        self.generate_fn = create_vllm_generate_fn(config)

    def test_build_initial_prompt(self):
        problem = "What is the last year's revenue?"
        problem_type = "sql"
        prompt = self.prompt_builder.build_initial_prompt(
            problem, problem_type
        )
        self.assertIsInstance(prompt, str)
        print(prompt)
        # response = self.generate_fn(prompt)
        # print(response)



if __name__ == '__main__':
    unittest.main()
