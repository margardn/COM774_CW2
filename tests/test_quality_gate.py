import unittest

from src.quality_gate import passes_quality_gate


class TestQualityGate(unittest.TestCase):

    def test_improved_model(self):
        self.assertTrue(passes_quality_gate(28.91, 33.05))

    def test_degraded_model(self):
        self.assertFalse(passes_quality_gate(65.48, 33.05))

    def test_equal_performance(self):
        self.assertTrue(passes_quality_gate(33.05, 33.05))

    def test_invalid_metric(self):
        self.assertFalse(
            passes_quality_gate(float("nan"), 33.05)
        )

    def test_negative_metric(self):
        self.assertFalse(passes_quality_gate(-1, 33.05))


if __name__ == "__main__":
    unittest.main()
