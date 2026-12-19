import unittest

import numpy as np
import torch

from scripts.shared_tracking import known_receiver, movement
from video_analyst.data.pass_clock import observations, orient
from video_analyst.data.tracking_targets import next_possession, run_labels
from video_analyst.models.pass_clock import (
    PassClock,
    distribution,
    forecast,
    observed_marks,
)
from video_analyst.models.pass_lanes import LaneCorrection, lane_features, refine_pairs
from video_analyst.models.tracking import TrackingModel, path_nll


class ClockOrientation(unittest.TestCase):
    def test_ball_crossing_does_not_reflect_prior_player_positions(self):
        xy = np.zeros((6, 3, 2), dtype=np.float32)
        xy[:, 0, 1] = np.linspace(11.62, 10.93, 6)
        xy[:, -1, 1] = np.linspace(1.45, -0.46, 6)
        x, b = observations(xy, np.array([5, 0]), np.array([True, False]), 1)
        history, ball = orient(torch.from_numpy(x)[None], torch.from_numpy(b)[None])
        torch.testing.assert_close(
            history[0, :, 0, 4] * 34, torch.tensor([-10.93, -11.62])
        )
        torch.testing.assert_close(ball[0, :, 4] * 34, torch.tensor([0.46, -1.45]))
        self.assertGreater(float(history[0, 0, 0, 10]), 0)

    def test_run_boundaries_and_next_possession_stay_in_period(self):
        frames = np.arange(0, 40, 5)
        half = np.repeat([1, 2], 4)
        runs = [(1, 5, 17, 1), (0, 16, 25, 1), (0, 25, 29, 2)]
        labels = run_labels(frames, half, runs, 2)
        np.testing.assert_array_equal(np.flatnonzero(labels[:, 0]), [5])
        np.testing.assert_array_equal(np.flatnonzero(labels[:, 1]), [1, 2, 3])
        events = [(1, 5, 12, 1), (2, 20, 32, 0), (2, 40, 45, 1)]
        np.testing.assert_array_equal(
            next_possession(frames, half, events), [1, -1, -1, -1, 1, 1, 1, 1]
        )


class SharedTracking(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.model = TrackingModel().eval()
        history = torch.rand(3, 5, 6, 15)
        history[..., :2] = 1
        history[0, 0, 2, 1] = 0
        history[-1] = 0
        self.inputs = (
            history,
            torch.rand(3, 5, 12),
            torch.zeros(3, 6, 6),
            torch.tensor([[True, True, True, False, False, False]] * 3),
        )
        self.y = torch.tensor(
            [[0, 0, 1, 0, 4, 0], [1, 4, 5, 4, 8, 0], [4, -1, -1, -1, -1, -1]]
        )

    def test_lane_geometry_uses_opponents_in_the_senders_frame(self):
        h = self.inputs[0]
        h[0, 0, :, 3:5] = 0
        h[0, 0, 1, 3] = 10 / 52.5
        h[0, 0, 3, 3:5] = torch.tensor([-5 / 52.5, 3 / 34])
        h[0, 0, 4:, 1] = 0
        x = lane_features(self.inputs, torch.tensor([0]), torch.tensor([0]))
        self.assertAlmostEqual(float(x[0, 1, -8] * 6), 3.0, places=5)
        self.assertAlmostEqual(float(x[0, 1, -6]), 0.5, places=5)
        self.assertFalse(x[0, 2, -11:].any())  # Stale teammate.
        h[0, 0, 3, 1] = 0
        x = lane_features(self.inputs, torch.tensor([0]), torch.tensor([0]))
        self.assertFalse(x[..., -11:].any())

    def test_correction_conserves_each_sender_and_unknown_mass_is_scored(self):
        base = [PassClock("history").eval()]
        correction = [LaneCorrection().eval()]
        self.inputs[0][0, 0, 1] = 0
        _, mass, joint = distribution(base, self.inputs)
        new = refine_pairs(correction, self.inputs, joint)
        torch.testing.assert_close(new.sum(-1), joint.sum(-1))
        self.assertFalse(new[joint == 0].any())
        *pred, likelihood = forecast(base, self.inputs, self.y, correction)
        expected = new[0, 0, -1] * mass[0, 0, 0] / mass[0, :, 0].sum()
        torch.testing.assert_close(likelihood[0], expected)
        for a, b in zip(pred, forecast(base, self.inputs, correction=correction)):
            torch.testing.assert_close(a, b)
        self.assertFalse(pred[2][-1].any())

    def test_joint_probabilities_integrate_distinct_time_conditionals(self):
        model = self.model
        time, sender, _, state = model(*self.inputs)
        p = torch.zeros(3, 1, dtype=torch.long)
        choice = model.receivers(state, self.inputs, p).exp()[:, 0]
        self.assertFalse(torch.allclose(choice[0, 0], choice[0, 1]))
        _, _, joint, likelihood = forecast([model], self.inputs, self.y)
        expected = (
            (time[0, :2] + sender[0, :2, 0]).exp()[:, None] * choice[0, :2]
        ).sum(0)
        torch.testing.assert_close(joint[0, 0], expected[:-1])
        torch.testing.assert_close(
            likelihood, observed_marks(model, self.inputs, self.y)[0].exp()
        )
        torch.testing.assert_close(
            known_receiver([model], self.inputs, p[:, 0]), choice[:, 0]
        )
        self.assertFalse(joint[:, :3, 3:].any())
        self.assertFalse(joint.diagonal(dim1=1, dim2=2).any())
        self.assertFalse(joint[-1].any())

    def test_masked_location_excludes_self_and_player_derived_ball_features(self):
        h, b, roles, home = self.inputs
        original = self.model.locations(h, b, roles, home)[0]
        h[:, 0, 1] = 100
        b[:, 0, 8:] = 100
        changed = self.model.locations(h, b, roles, home)[0]
        torch.testing.assert_close(original[:, 1], changed[:, 1])

    def test_permutation_and_missing_observations(self):
        h, b, roles, home = self.inputs
        perm = torch.tensor([3, 0, 1, 4, 2, 5])
        inputs = h[:, :, perm], b, roles[:, perm], home[:, perm]
        time, sender, pairs = forecast([self.model], self.inputs)
        new_time, new_sender, new_pairs = forecast([self.model], inputs)
        torch.testing.assert_close(time, new_time)
        torch.testing.assert_close(sender[:, perm], new_sender[:, :-1])
        torch.testing.assert_close(pairs[:, perm][:, :, perm], new_pairs)
        paths, _, _, nxt = movement([self.model], self.inputs)
        self.assertEqual(float(nxt[-1, -1]), 1.0)
        target = torch.full((3, 6, 4, 2), torch.nan)
        self.assertEqual(float(path_nll(*paths, target)), 0.0)

    def test_supervised_heads_backpropagate_without_future_inputs(self):
        motion = torch.rand(3, 6, 4, 2)
        motion[1, 0, -1] = torch.nan
        motion[-1] = torch.nan
        targets = motion, torch.zeros(3, 6, dtype=torch.bool), self.y[:, 1]
        losses = self.model.train().losses(self.inputs, self.y, targets)
        sum(losses.values()).backward()
        for name, p in self.model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all(), name)
