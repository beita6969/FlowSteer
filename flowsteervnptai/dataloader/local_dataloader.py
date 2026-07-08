import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path

from flowsteervnptai.dataloader.dataloader import Dataloader
from flowsteervnptai.entity.flowsteer_input import (
    CodeTaskMeta,
    FlowSteerInput,
    MathTaskMeta,
    QATaskMeta,
)


@dataclass
class LocalDataloader(Dataloader):
    """Loader for local dataset"""

    data_path: Path
    num_samples: int | None = None

    def _load_raw(self) -> list[dict]:
        """
        Samples data by source. Each source contributes the same amount of samples.
        """
        with self.data_path.open("r") as f:
            raws = [json.loads(line.strip()) for line in f]

        if self.num_samples and self.num_samples < len(raws):
            raws.sort(key=lambda x: x["source"])
            sources = itertools.groupby(
                iterable=raws, key=lambda x: x["source"].strip()
            )
            data = []
            for _, group in sources:
                items = list(group)
                if len(items) >= self.num_samples:
                    selected_items = random.sample(items, k=self.num_samples)
                else:
                    selected_items = items
                data.extend(selected_items)
            return data
        else:
            return raws

    def load(self) -> list[FlowSteerInput]:
        raws = self._load_raw()

        data = []
        for raw in raws:
            meta = raw["meta"]
            match raw["problem_type"]:
                case "code":
                    meta = CodeTaskMeta(
                        task_id=meta["task_id"],
                        entry_point=meta["entry_point"],
                        test=meta["test"],
                    )
                case "math":
                    meta = MathTaskMeta(
                        full_solution=meta["full_solution"]
                        if "full_solution" in meta
                        else "None",
                        level=meta["level"] if "level" in meta else "Level 1",
                        type=meta["type"] if "type" in meta else "None",
                    )
                case "qa":
                    meta = QATaskMeta(
                        qa_id=meta["id"],
                        all_answers=meta["all_answers"]
                        if "all_answers" in meta
                        else [],
                        has_answer=meta["has_answer"] if "has_answer" in meta else True,
                    )
                case _:
                    raise NotImplementedError(
                        f"Task type not supported: {raw['problem_type']}"
                    )
            flowsteer_input = FlowSteerInput(
                problem=raw["problem"],
                problem_type=raw["problem_type"],
                ground_truth=raw["ground_truth"],
                source=raw["source"],
                meta=meta,
            )
            data.append(flowsteer_input)
        return data
