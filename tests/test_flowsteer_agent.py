import json
import unittest
from dataclasses import asdict
from pathlib import Path

from eval_only import create_vllm_generate_fn, load_config
from flowsteervnptai.dataloader.local_dataloader import LocalDataloader
from flowsteervnptai.entity.examples_manager import ExamplesManager
from flowsteervnptai.entity.flowsteer_input import FlowSteerInput, TaskMeta
from flowsteervnptai.entity.operators_manager import OperatorsManager
from flowsteervnptai.entity.problems_manager import ProblemsManager
from flowsteervnptai.flowsteer_agent import FlowSteerAgent
from flowsteervnptai.prompting.prompt_builder import PromptBuilder, PromptConfig
from src.aflow_executor import AFlowExecutor


class TestFlowSteerAgent(unittest.TestCase):
    def setUp(self) -> None:
        config = load_config("config/training_interactive.yaml")
        aflow_executor = AFlowExecutor(
            llm_config_path=config.get("aflow_config_path", "config/aflow_llm.yaml"),
            llm_model_name=config.get("aflow_executor_model", "gptoss120b"),
            timeout=int(config.get("execution_timeout", 600) or 600),
        )
        generate_fn = create_vllm_generate_fn(config)
        examples_manager = ExamplesManager(Path("config/examples.txt"))
        operators_manager = OperatorsManager(Path("config/operators.json"))
        problems_manager = ProblemsManager(Path("config/problem_hints.json"))

        prompt_builder = PromptBuilder(
            config=PromptConfig(),
            examples_manager=examples_manager,
            operators_manager=operators_manager,
            problems_manager=problems_manager,
        )
        interactive_cfg = config.get("interactive_grpo", {}) or {}
        max_rounds = int(interactive_cfg.get("max_rounds", 20))
        finish_cfg = interactive_cfg.get("finish_constraints", {}) or {}
        min_total_operators = finish_cfg.get("min_total_operators", 1)
        require_checker = finish_cfg.get("require_checker", False)
        require_structure = finish_cfg.get("require_structure", False)

        self.agent = FlowSteerAgent(
            operators_manager=operators_manager,
            aflow_executor=aflow_executor,
            generate_fn=generate_fn,
            prompt_builder=prompt_builder,
            max_rounds=max_rounds,
            min_total_operators=min_total_operators,
            require_checker=require_checker,
            require_structure=require_structure,
            num_workers=4,
        )

        self.dataloader = LocalDataloader(data_path=Path("data/eval/humaneval.jsonl"))

    def test_build_workflow(self):
        # input = FlowSteerInput(
        #     problem="Đếm số lượng đơn hàng trong `northwind.db` bằng bảng `Order Details`",
        #     problem_type="sql",
        #     ground_truth="6000",
        #     source="",
        #     meta=TaskMeta(),
        # )
        input = self.dataloader.load()[0]
        results = self.agent.build_workflow(input)
        print(asdict(results))


if __name__ == "__main__":
    unittest.main()
