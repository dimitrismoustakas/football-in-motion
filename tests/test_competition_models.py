import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts.defender_local import PathCorrection, encoded, forecast_local, past
from scripts.run_context import ball_context
from video_analyst.data.soccernet_spotting import SpottingDataset, held_out_games
from video_analyst.models.event_refiner import (
    EventRefiner,
    anchor_features,
    refine_anchors,
)
from video_analyst.models.receiver_history import history_inputs, recent_options


class ReceiverMemory(unittest.TestCase):
    def test_only_same_period_history_can_receive_outside_probability(self):
        period = np.array([1] * 10 + [2] * 12)
        xy = np.full((22, 6, 2), np.nan, np.float32)
        xy[10:18, 0] = [0, 2]
        xy[17, 1] = [4, 6]
        xy[11, 2] = [8, 2]
        xy[9, 3] = [8, 9]
        xy[18:, 3] = [3, 4]
        roster = {
            i: {"player_role": {"acronym": "CF", "position_group": "Center Forward"}}
            for i in range(5)
        }
        m = SimpleNamespace(
            period=period,
            ids=list(roster),
            players=roster,
            home=np.array([1, 1, 1, 1, 0]),
            direction=lambda p, h: 1,
        )
        scene = recent_options(m, xy, 17, 0)
        self.assertEqual(scene[0].tolist(), [1, 2])
        self.assertEqual(scene[2].tolist(), [0, 6])
        for a, b in zip(scene, recent_options(m, xy[:18], 17, 0), strict=True):
            np.testing.assert_array_equal(a, b)
        baseline = np.r_[0.4, np.zeros(9), 0.6]
        _, prior = history_inputs(scene, np.zeros(2), baseline, 1)
        np.testing.assert_allclose(prior, [0.4, 0.3, 0.3])


class TrackingExtensions(unittest.TestCase):
    def test_ball_proximity_resets_at_halftime_and_is_causal(self):
        x = np.zeros((2, 12, 26), dtype=np.float32)
        x[:, :, 13] = 1
        x[0, :, 12] = 0.8
        m = SimpleNamespace(
            home=np.array([False, True]), tick_period=np.repeat([1, 2], 6), x=x
        )
        ctx = ball_context(m)
        np.testing.assert_allclose(ctx[0], ctx[6])
        m.x[:, 4:, 12] = np.flip(m.x[:, 4:, 12], axis=0)
        np.testing.assert_array_equal(ctx[:4], ball_context(m)[:4])

    def test_motion_history_ends_at_request_and_honors_period(self):
        xy = np.random.default_rng(42).normal(size=(45, 4, 2)).astype(np.float32)
        m = SimpleNamespace(period=np.r_[np.ones(27), np.full(18, 2)])
        arrays = (np.array([35]), np.array([0]), np.array([1]), np.array([-1]))
        h = past(m, xy, *arrays)
        self.assertTrue(np.isnan(h[:, :, 5:]).all())
        np.testing.assert_array_equal(h, past(m, xy[:36], *arrays))
        h = torch.from_numpy(h)
        base = torch.randn(1, 20, 2)
        x, basis = encoded(h, base, 9)
        state = PathCorrection(x.shape[-1]).state_dict()
        torch.testing.assert_close(forecast_local([state], x, basis, base, "cpu"), base)


class DenseAnchors(unittest.TestCase):
    def test_crossfitting_excludes_both_halves_and_covers_each_match_once(self):
        games = [f"league/season/game{i}" for i in range(9)]
        held = []
        with (
            TemporaryDirectory() as tmp,
            patch("SoccerNet.utils.getListGames", return_value=games),
        ):
            root = Path(tmp)
            for name in games:
                game = root / "spotting" / name
                game.mkdir(parents=True)
                (game / "Labels-v2.json").touch()
                for half in (1, 2):
                    (game / f"{half}_ResNET_TF2_PCA512.npy").touch()
            for f in range(3):
                group = held_out_games(f)
                held.extend(group)
                data = SpottingDataset(root, holdout_fold=f)
                self.assertEqual(len(data), 12)
                train = {
                    h.features_dir.relative_to(root / "spotting").as_posix()
                    for h in data._halves
                }
                self.assertEqual(train, set(games) - set(group))
        self.assertCountEqual(held, games)

    def test_visual_pooling_uses_only_valid_frames_and_preserves_score_control(self):
        prob = np.zeros((12, 1), np.float32)
        prob[0] = 0.9
        offsets = np.zeros_like(prob)
        features = np.eye(12, dtype=np.float32)
        base = anchor_features(prob, offsets)
        rich = anchor_features(prob, offsets, features)
        np.testing.assert_allclose(
            rich[0][0, -12:], np.r_[np.ones(3) / np.sqrt(3), np.zeros(9)]
        )
        weights = [EventRefiner(base[0].shape[1]).state_dict()]
        for a, b in zip(
            refine_anchors(base, weights, "blend", 12),
            refine_anchors(rich, weights, "blend", 12),
        ):
            np.testing.assert_array_equal(a, b)

    def test_neighbors_can_vote_for_different_times_in_two_classes(self):
        prob = np.zeros((30, 2), np.float32)
        off = np.zeros_like(prob)
        prob[2:10] = np.linspace(0.40, 0.98, 8)[:, None]
        for cls, target in enumerate((5, 7)):
            off[:, cls] = target - np.arange(30)
        x, c, peak, _, consensus = anchor_features(prob, off)
        self.assertEqual(set(c), {0, 1})
        np.testing.assert_allclose(peak, 5 + 2 * c)
        np.testing.assert_allclose(consensus, peak, atol=1e-5)
        self.assertTrue(np.isfinite(x).all())
