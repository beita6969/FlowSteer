from dataclasses import dataclass


@dataclass
class OperatorSignature:
    inputs: list[str]
    output: str
    output_type: str
    has_result: bool = True
    accepts_list: bool = False
    produces_list: bool = False
