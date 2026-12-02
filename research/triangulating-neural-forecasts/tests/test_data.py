import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import MAX_COORD, SIZE, SPLIT_SEEDS, intervene, load, reflect, render, serialize


class PuckDataTests(unittest.TestCase):
    def test_reflection_matches_independent_step_simulator_for_every_start(self):
        for pos in range(SIZE):
            for vel in (-1, 1):
                actual = reflect(np.array([[pos, pos]]), np.array([[vel, vel]]), np.arange(40))
                expected = []
                p, v = pos, vel
                for _ in range(40):
                    expected.append(p)
                    if not 0 <= p + v <= MAX_COORD:
                        v *= -1
                    p += v
                np.testing.assert_array_equal(actual[0, :, 0], expected)
                np.testing.assert_array_equal(actual[0, :, 1], expected)

    def test_contract_and_split_prefixes(self):
        for split in SPLIT_SEEDS:
            short, long = load(split, 7), load(split, 13)
            self.assertEqual(set(short), {"visual", "telemetry", "history", "future"})
            for field, coordinates in short.items():
                self.assertEqual(coordinates.shape, (7, 3, 2))
                self.assertEqual(coordinates.dtype, np.int64)
                self.assertTrue(np.all((0 <= coordinates) & (coordinates <= MAX_COORD)))
                np.testing.assert_array_equal(coordinates, long[field][:7])
            path = np.concatenate((short["history"], short["future"]), axis=1)
            self.assertTrue(np.all(np.abs(np.diff(path, axis=1)) == 1))
        for field in short:
            self.assertFalse(np.array_equal(load("cal", 100)[field], load("test", 100)[field]))

    def test_streams_and_noise_shift_are_as_described(self):
        weak_errors = {}
        for split in ("test", "shift"):
            b = load(split, 5000)
            error = {s: np.abs(b[s] - b["history"]) for s in ("visual", "telemetry")}
            weak = np.concatenate((error["visual"][:, :, 1], error["telemetry"][:, :, 0]))
            strong = np.concatenate((error["visual"][:, :, 0], error["telemetry"][:, :, 1]))
            self.assertLessEqual(strong.max(), 1)
            self.assertLess(strong.mean(), weak.mean())
            self.assertEqual(weak.max(), 2 if split == "test" else 3)
            weak_errors[split] = weak.mean()
        self.assertGreater(weak_errors["shift"], weak_errors["test"])

    def test_pixels_and_text_match_only_the_observed_values(self):
        series = np.array([[[0, 8], [3, 5], [8, 0]]])
        pixels = render(series)
        self.assertEqual(pixels.shape, (1, 3, 9, 9))
        self.assertEqual(pixels.sum(), 3)
        np.testing.assert_array_equal(pixels[0, np.arange(3), [8, 5, 0], [0, 3, 8]], [1, 1, 1])
        self.assertEqual(serialize(series), ["t0 x0 y8 t1 x3 y5 t2 x8 y0"])

    def test_intervention_preserves_original_and_truth(self):
        b = load("test", 91)
        original = {k: v.copy() for k, v in b.items()}
        for s in ("visual", "telemetry"):
            for axis in (0, 1):
                for delta in (-1, 1):
                    shifted = intervene(b, s, axis, delta)
                    expected = original[s].copy()
                    expected[:, :, axis] = np.clip(expected[:, :, axis] + delta, 0, MAX_COORD)
                    np.testing.assert_array_equal(shifted[s], expected)
                    for k in b:
                        np.testing.assert_array_equal(b[k], original[k])
                        if k != s:
                            np.testing.assert_array_equal(shifted[k], original[k])


if __name__ == "__main__":
    unittest.main()
