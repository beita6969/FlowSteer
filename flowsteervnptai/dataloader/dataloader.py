from abc import ABC, abstractmethod

from flowsteervnptai.entity.flowsteer_input import FlowSteerInput


class Dataloader(ABC):
    """Interface for any dataloaders used within FlowSteer"""

    @abstractmethod
    def load(self) -> list[FlowSteerInput]:
        pass
