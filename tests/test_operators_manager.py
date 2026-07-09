from pathlib import Path
import unittest

from flowsteervnptai.entity.operators_manager import OperatorsManager


class TestOperatorsManager(unittest.TestCase):
    def setUp(self) -> None:
        path = Path("config/operators.json")
        self.manager = OperatorsManager(operators_path=path)

    def test_get_operators_names(self):
        names = self.manager.get_operators_names()
        self.assertEqual(len(names), 12)
        print(names)

if __name__ == '__main__':
    unittest.main()
