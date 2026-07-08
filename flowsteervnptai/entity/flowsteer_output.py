from dataclasses import dataclass


@dataclass
class FlowSteerOutput:
    """
    Output for FlowSteer inference. Example:
        {
          "pred_obj": "Scotland",
          "dsl": "Custom -> Review -> Format -> Verify -> Revise -> Format -> Verify ? Revise : done",
          "rounds_used": 18
        }

    """

    pred_obj: str
    dsl: str
    rounds_used: int
