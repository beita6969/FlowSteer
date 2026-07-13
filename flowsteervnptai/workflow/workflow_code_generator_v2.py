from flowsteervnptai.entity.operators_manager import OperatorsManager
from flowsteervnptai.workflow.workflow_dsl_parser_v2 import WorkflowDSLParserV2
from src.vllm_workflow_generator import WorkflowCodeGenerator


class WorkflowCodeGeneratorV2(WorkflowCodeGenerator):
    def __init__(self, operators_manager: OperatorsManager, problem_type: str = "math"):
        self.problem_type = problem_type
        self.parser = WorkflowDSLParserV2(
            operators_manager=operators_manager, problem_type=problem_type
        )
