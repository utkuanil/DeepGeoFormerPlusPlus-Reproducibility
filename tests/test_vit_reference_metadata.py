import unittest
from pathlib import Path

class TestViTMetadata(unittest.TestCase):
    def test_pinned_weight_identifier_and_adaptation(self):
        code=(Path(__file__).resolve().parents[1] / 'models.py').read_text()
        self.assertIn('vit_base_patch16_224.augreg_in21k_ft_in1k', code)
        self.assertIn('expected_grid**2 + 1', code)

if __name__ == '__main__':
    unittest.main()
