import unittest
from pathlib import Path

from flowsteervnptai.dataloader.local_dataloader import LocalDataloader
from flowsteervnptai.entity.flowsteer_input import FlowSteerInput


class TestDataloaders(unittest.TestCase):
    def setUp(self) -> None:
        self.data_path = Path("data/train/train_12k.jsonl")
        self.num_samples = 500

    def test_local_dataloader(self):
        dataloader = LocalDataloader(self.data_path, self.num_samples)
        raws = dataloader._load_raw()
        self.assertEqual(len(raws), self.num_samples * 6)
        self.assertIsInstance(raws[0], dict)

    def test_local_load(self):
        dataloader = LocalDataloader(self.data_path, self.num_samples)
        inputs = dataloader.load()
        self.assertEqual(len(inputs), self.num_samples * 6)
        self.assertIsInstance(inputs[0], FlowSteerInput)


if __name__ == "__main__":
    unittest.main()
