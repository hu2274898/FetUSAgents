from __future__ import annotations

import unittest

import numpy as np

from fetusagents.core.image_utils import _apply_postprocess, _majority_voting
from fetusagents.specific.parsers import _majority_vote_masks


class MaskFusionTests(unittest.TestCase):
    def test_two_mask_tie_is_background(self) -> None:
        left = np.array([[1, 0], [0, 1]], dtype="uint8")
        right = np.array([[0, 1], [0, 1]], dtype="uint8")
        expected = np.array([[0, 0], [0, 1]], dtype="uint8")

        np.testing.assert_array_equal(_majority_voting([left, right]), expected)
        np.testing.assert_array_equal(_majority_vote_masks([left, right]), expected)

    def test_three_mask_majority_keeps_two_votes(self) -> None:
        a = np.array([[1, 0], [1, 0]], dtype="uint8")
        b = np.array([[1, 1], [0, 0]], dtype="uint8")
        c = np.array([[0, 1], [0, 0]], dtype="uint8")
        expected = np.array([[1, 1], [0, 0]], dtype="uint8")

        np.testing.assert_array_equal(_majority_voting([a, b, c]), expected)
        np.testing.assert_array_equal(_majority_vote_masks([a, b, c]), expected)

    def test_postprocess_removes_disconnected_noise(self) -> None:
        mask = np.zeros((12, 12), dtype="uint8")
        mask[2:7, 2:7] = 1
        mask[10, 10] = 1

        cleaned = _apply_postprocess(mask, min_area=5)

        self.assertEqual(int(cleaned.sum()), 25)
        self.assertEqual(int(cleaned[10, 10]), 0)

    def test_postprocess_rejects_component_below_min_area(self) -> None:
        mask = np.zeros((8, 8), dtype="uint8")
        mask[2:4, 2:4] = 1

        cleaned = _apply_postprocess(mask, min_area=5)

        self.assertEqual(int(cleaned.sum()), 0)


if __name__ == "__main__":
    unittest.main()
