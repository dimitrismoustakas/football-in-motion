import unittest

import numpy as np
import torch

from video_analyst.data.pass_receivers import UNSEEN, pass_scene
from video_analyst.models.pass_receiver import ReceiverRanker


class PassScenes(unittest.TestCase):
    def setUp(self):
        # A ten-metre lane. The defender is three metres perpendicular to it.
        locations = np.array([[0, 2], [10, 2], [4, 6], [4, 5], [0, 2]], np.float32)
        self.xy = np.tile(locations, (26, 1, 1))
        self.half = np.ones(26, int)
        self.home = np.array([True, True, True, False])
        self.xy[15, 2] = np.nan

    def scene(self, xy, direction=1):
        return pass_scene(xy, self.half, 15, 0, self.home, direction, (105, 68))

    def test_only_observed_teammates_and_opponents_define_a_lane(self):
        players, tokens, _, edges = self.scene(self.xy)
        self.assertEqual(players.tolist(), [1])
        self.assertAlmostEqual(tokens[0, 2] * 25, 10, places=5)
        self.assertAlmostEqual(tokens[0, 17] * 12, np.hypot(6, 3), places=5)
        self.assertAlmostEqual(tokens[0, 21] * 8, 3, places=5)
        self.assertEqual(edges[..., -1].sum(), 1)
        self.xy[15, 0] = np.nan
        self.assertIsNone(self.scene(self.xy))

    def test_future_and_pitch_reflections_cannot_change_inputs(self):
        self.xy[:15, :, 0] += np.linspace(-2, 0, 15)[:, None]
        expected = self.scene(self.xy)
        changed = self.xy.copy()
        changed[16:] = 9999
        for reflected, direction in (
            (changed, 1),
            (changed * [-1, 1], -1),
            (changed * [1, -1], 1),
        ):
            for a, b in zip(expected, self.scene(reflected, direction), strict=True):
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)

    def test_velocity_never_crosses_half_time(self):
        self.half[:15] = 0
        expected = self.scene(self.xy)
        self.xy[:15] = 900
        for a, b in zip(expected, self.scene(self.xy), strict=True):
            np.testing.assert_array_equal(a, b)


class ReceiverScores(unittest.TestCase):
    def test_ranking_is_equivariant_to_receiver_and_defender_order(self):
        torch.manual_seed(42)
        model = ReceiverRanker("graph", 30, 15).eval()
        x = torch.randn(1, UNSEEN, 30)
        c = torch.randn(1, 15)
        e = torch.randn(1, UNSEEN, 11, 11)
        e[..., -1] = 1
        e[:, :, 8:, -1] = 0
        size = torch.tensor([3])
        perm = torch.tensor([2, 0, 1, 3, 4, 5, 6, 7, 8, 9])
        with torch.no_grad():
            p = model(x, c, size, e).softmax(1)
            q = model(x[:, perm], c, size, e[:, perm].flip(2)).softmax(1)
        torch.testing.assert_close(p[:, :UNSEEN][:, perm], q[:, :UNSEEN])
        torch.testing.assert_close(p[:, UNSEEN], q[:, UNSEEN])
        self.assertEqual(float(p[:, 3:UNSEEN].sum()), 0.0)

    def test_attacker_control_cannot_see_defender_channels(self):
        model = ReceiverRanker("attack", 30, 15).eval()
        x = torch.randn(2, UNSEEN, 30)
        c = torch.randn(2, 15)
        n = torch.tensor([3, 10])
        with torch.no_grad():
            before = model(x, c, n)
            x[..., 15:] = 1e4
            after = model(x, c, n)
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        self.assertEqual(after[1].softmax(0)[-1].item(), 0.0)
