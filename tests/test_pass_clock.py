import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from scripts.pass_clock import alert_counts, average_precision, rank
from video_analyst.data.pass_clock import labels, observations, snapshot
from video_analyst.models.pass_clock import (
    PassClock,
    forecast,
    observed_marks,
    time_distribution,
)


class PassClockLabels(unittest.TestCase):
    def test_strict_next_pass_bin_edges_and_holder_interval(self):
        frames = np.array([9, 10, 14, 15, 19, 20, 24, 25, 29, 30, 31, 50])
        passes = np.array([[1, 10, 0, 1, 7], [1, 30, 2, 3, 29], [1, 51, 3, -1, 50]])
        y = labels(frames, passes, [(1, 7, 10, 0), (1, 29, 30, 2), (1, 50, 51, 3)])
        np.testing.assert_array_equal(y[:, 0], [0, 3, 3, 2, 2, 1, 1, 0, 0, 4, 3, 0])
        self.assertEqual(y[1, 1], 2)  # The release exactly at the decision has passed.
        self.assertEqual(y[8, 3], 2)
        self.assertEqual(y[9, 3], -1)
        self.assertEqual(
            y[-1, 2], -1
        )  # A missing target still contributes the pass time and sender.

    def test_inputs_depend_only_on_measured_prefix(self):
        rng = np.random.default_rng(42)
        xy = rng.normal(size=(625, 5, 2)).astype(np.float32)
        home = np.array([1, 1, 0, 0], bool)
        xy[10:, 0] = np.nan
        xy[605:, -1] = np.nan
        frames = np.array([0, 5, 609, 610, 611])
        before = observations(xy, frames, home, 1)
        xy[612:] = 10000
        after = observations(xy, frames, home, 1)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertTrue(
            before[0][2, 0, 0]
        )  # Last directly seen exactly 60 seconds ago.
        self.assertFalse(before[0][3, 0, 0])
        self.assertFalse(before[1][-1, 1])  # The ball is currently unobserved.

    def test_second_half_starts_with_an_empty_history(self):
        xy = np.ones((80, 5, 2), np.float32)
        xy[40:, 0] = np.nan
        role = {"player_role": {"acronym": "CM", "position_group": "Midfield"}}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "period.npy"
            np.save(path, np.repeat([1, 2], 40))
            m = SimpleNamespace(
                path=lambda _: path,
                positions=lambda: xy,
                players=dict.fromkeys(range(4), role),
                sides=[0, 1, -1],
                home=np.array([1, 1, 0, 0], bool),
            )
            before = snapshot(m, 40)
            self.assertEqual(before[0][0, 0, 0, 0], 0)
            self.assertFalse(before[0][0, 1:].any())
            xy[:40] = 999
            for a, b in zip(before, snapshot(m, 40), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


class PassClockForecast(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.models = [PassClock(v).eval() for v in ("history", "possession")]
        history = torch.randn(4, 5, 5, 15)
        history[..., 0] = 1
        history[:, :, 4] = 0  # Last player has never been observed.
        self.inputs = (
            history,
            torch.randn(4, 5, 12),
            torch.rand(4, 5, 6),
            torch.tensor([[1, 1, 0, 0, 0]] * 4).bool(),
        )
        self.y = torch.tensor(
            [
                [0, 0, 1, 0, 4, 0],
                [1, 4, 2, 0, 8, 7],
                [2, 2, 4, 0, 14, 12],
                [4, -1, -1, -1, -1, -1],
            ]
        )

    def test_marginalization_and_scoring_agree_with_training(self):
        halves = time_distribution(torch.zeros(1, 4)).exp()
        torch.testing.assert_close(
            halves[0], torch.tensor([0.5, 0.25, 0.125, 0.0625, 0.0625])
        )
        timing, sender, pairs, observed = forecast(self.models, self.inputs, self.y)
        torch.testing.assert_close(timing.sum(1), torch.ones(4))
        torch.testing.assert_close(sender.sum(1), timing[:, :2].sum(1))
        self.assertTrue((pairs.sum((1, 2)) <= sender.sum(1) + 1e-6).all())
        self.assertEqual(torch.diagonal(pairs, dim1=1, dim2=2).sum().item(), 0)
        self.assertEqual(pairs[:, :2, 2:].sum().item(), 0)
        self.assertEqual(pairs[:, :, 4].sum().item() + pairs[:, 4, :].sum().item(), 0)
        expected = torch.stack(
            [observed_marks(m, self.inputs, self.y)[0].exp() for m in self.models]
        ).mean(0)
        torch.testing.assert_close(observed, expected)
        torch.testing.assert_close(observed[-1], timing[-1, -1])
        for a, b in zip(
            forecast(self.models, self.inputs), [timing, sender, pairs], strict=True
        ):
            torch.testing.assert_close(a, b)

    def test_roster_permutation_and_empty_scene(self):
        perm = torch.tensor([4, 3, 1, 0, 2])
        h, ball, r, home = self.inputs
        a, b, j = forecast(self.models, (h, ball, r, home))
        c, d, k = forecast(
            self.models, (h[:, :, perm], ball, r[:, perm], home[:, perm])
        )
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(b[:, :-1][:, perm], d[:, :-1])
        torch.testing.assert_close(j[:, perm][:, :, perm], k)
        pred = rank(forecast(self.models, (torch.zeros_like(h), ball, r, home)))
        self.assertTrue((pred["pairs"] == -1).all())


class ClockReview(unittest.TestCase):
    def test_intervals_do_not_alert_twice_on_one_release_and_reset_at_half(self):
        row = {
            "half": np.array([1, 1, 1, 2, 2]),
            "frames": np.array([10, 15, 20, 21, 26]),
            "pair": np.array([12, 12, -1, 4, 4]),
            "y": np.full((5, 6), -1),
            "pred": {
                "selected": {
                    "conf": np.full((5, 1), 0.2),
                    "pairs": np.array([[12], [12], [1], [4], [4]]),
                }
            },
        }
        row["y"][:, 4] = [18, 18, -1, 28, 28]
        result = alert_counts([row], 0.15)
        self.assertEqual(
            (result["hits"], result["false"], result["lead"]), (2, 1, [8, 7])
        )
        self.assertAlmostEqual(result["expected"], 0.6)
        self.assertAlmostEqual(
            average_precision(np.array([1, 0, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])),
            0.5,
        )
