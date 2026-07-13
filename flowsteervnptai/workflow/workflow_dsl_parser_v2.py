from flowsteervnptai.entity.operators_manager import OperatorsManager
from src.vllm_workflow_generator import WorkflowDSLParser


class WorkflowDSLParserV2(WorkflowDSLParser):
    """Using Operators Manager instead of fixed operators list"""

    def __init__(
        self,
        operators_manager: OperatorsManager,
        debug: bool = False,
        problem_type: str = "math",
    ):
        super().__init__(debug, problem_type)
        self.operators_manager = operators_manager
        self.VALID_OPERATORS = self.operators_manager.get_operators_names()
        print(self.VALID_OPERATORS)
        self.OPERATOR_CORRECTIONS = self.operators_manager.correction_dict()
        self.OPERATOR_SIGNATURES = self.operators_manager.get_signatures()
