"""Test intervention vectors and alignment without model weights."""

import importlib.util
import unittest

from jlens.align import positions


class Alignment(unittest.TestCase):
    def test_mention_boundary(self):
        text = [b" row", b" 5", b" target", b" lower", b"</think>"]
        events = [{"id": i} for i in range(len(text))]
        actual = list(positions("B", events, text, "spatial"))
        self.assertEqual(actual[0], ("row5", 2, 0, "pressure"))
        self.assertEqual(actual[3], ("target", 3, 0, "pressure"))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "Optional NumPy check")
    def test_components(self):
        import numpy as np

        from interventions.replay import variants

        rng = np.random.default_rng(135)
        states = np.array([[0.0] * 12, [1.0] * 12])
        changes = dict(
            variants(
                states, rng.normal(size=(5, 12)), rng.normal(size=(3, 5)), 31, 0, 1
            )
        )
        self.assertEqual(len(changes), 6)
        np.testing.assert_array_equal(changes["full"], states[1])
        for k in range(3):
            length = np.linalg.norm(changes[f"random_{k}"])
            self.assertAlmostEqual(length / np.sqrt(12), 1, delta=0.005)
