import unittest

from eval_only import create_vllm_generate_fn
from flowsteervnptai.entity.extra_operator import ExtraOperator
from src.interactive import InteractivePromptBuilder
from train_interactive import load_config


class TestPromptBuilder(unittest.TestCase):
    def setUp(self) -> None:
        self.prompt_builder = InteractivePromptBuilder()
        config = load_config("config/training_interactive.yaml")
        self.generate_fn = create_vllm_generate_fn(config)

    def test_build_initial_prompt(self):
        problem = "What is the last year's revenue?"
        problem_type = "sql"
        extra_operators = [
            ExtraOperator(
                name="SQLGenerator",
                short_description="Write & EXECUTE SQL query",
                usage="USE FOR: ALL sql tasks",
                examples=[
"""
Example - Self-correcting SQL workflow (RECOMMENDED for sql tasks):
DSL: Plan -> SQLGenerator -> (Verify ? SQLGenerator : done) -> Format
<action>add</action><operator>SQLGenerator</operator>
<action>add</action><structure>conditional</structure><condition>Verify</condition><true>SQLGenerator</true><false>done</false>
<action>add</action><operator>Format</operator>
<action>finish</action>
"""
                ],
                is_solver=True
            )
        ]
        prompt = self.prompt_builder.build_initial_prompt(
            problem, problem_type, extra_operators
        )
        self.assertIsInstance(prompt, str)
        response = self.generate_fn(prompt)
        print(response)



if __name__ == '__main__':
    unittest.main()
