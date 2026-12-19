import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from scripts.detect_runs import (
    alerts,
    hard_negatives,
    matches_at_alerts,
    scores,
    time_in_match,
    windows_at,
)
from scripts.pose_forecast import fit_mlp, torso
from video_analyst.data.run_detection import scene_features
from video_analyst.models.run_detector import HISTORY, RunDetector


class CausalRuns(unittest.TestCase):
    def test_mining_keeps_highest_misses_and_separates_repeated_peaks(self):
        score = np.zeros((2, 30), np.float32)
        score[0, [1, 4, 7, 11, 17]] = [0.7, 0.99, 0.8, 0.95, 0.6]
        score[1, 8] = 0.5
        eligible = np.ones_like(score, bool)
        eligible[0, 4] = False
        owner = np.full(score.shape, -1)
        owner[0, 11] = 0
        match = SimpleNamespace(eligible=eligible, owner=owner, runs=[1, 2])
        negatives = hard_negatives(match, score)
        self.assertEqual(negatives[:3].tolist(), [7, 17, 38])
        self.assertNotIn(1, negatives)
        self.assertTrue((owner.flat[negatives] < 0).all())
        self.assertTrue(eligible.flat[negatives].all())

    def test_second_half_clock_includes_45_minutes(self):
        periods = np.full(120, 2, np.int8)
        m = SimpleNamespace(
            period=periods,
            meta={"match_periods": [{"start_frame": 0}, {"start_frame": 100}]},
        )
        self.assertEqual(time_in_match(m, 112), "45:01.2")

    def test_positions_after_a_tick_cannot_change_its_features(self):
        xy = np.random.default_rng(42).normal(size=(30, 5, 2)).astype(np.float32)
        half = np.ones(30, int)
        home = np.array([True, True, False, False])
        ticks = np.arange(10, 20)
        base = scene_features(xy, half, ticks, home, np.array([0, 1, -1]))
        xy[20:] *= 100
        np.testing.assert_array_equal(
            base, scene_features(xy, half, ticks, home, np.array([0, 1, -1]))
        )
        reflected = xy.copy()
        reflected[:, :, 1] *= -1
        np.testing.assert_array_equal(
            base, scene_features(reflected, half, ticks, home, np.array([0, 1, -1]))
        )

    def test_dense_scores_agree_with_online_prefix_at_half_start_and_chunk_seam(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2, 1150, 7)).astype(np.float32)
        periods = np.r_[np.ones(100), np.zeros(2), np.full(1048, 2)]
        match = SimpleNamespace(
            x=x, tick_period=periods, eligible=np.ones(x.shape[:2], bool)
        )
        model = RunDetector(7).eval()
        out = scores(match, [model.state_dict()], torch.device("cpu"))
        for t in (0, 15, 99, 102, 110, 1126, 1149):
            start = max(0 if t < 100 else 102, t - HISTORY + 1)
            inputs = torch.from_numpy(x[:, start : t + 1]).transpose(1, 2)
            inputs = torch.nn.functional.pad(inputs, (HISTORY - inputs.size(-1), 0))
            with torch.no_grad():
                logits = model(inputs).squeeze(-1)
            np.testing.assert_allclose(
                out[:3, :, t], logits[:, :3].sigmoid().numpy().T, atol=1e-6
            )

    def test_first_crossing_fires_once_and_matches_only_the_correct_player(self):
        score = np.zeros((2, 25))
        score[0, 2:4] = 0.8
        score[0, 7:9] = 0.9
        score[0, 12:16] = 0.9
        score[1, 2:4] = 1
        owner = np.full((2, 25), -1)
        owner[0, 1:5] = 0
        m = SimpleNamespace(
            eligible=np.ones_like(score, bool),
            tick_period=np.ones(25),
            ids=[11, 22],
            owner=owner,
        )
        marks = alerts(m, score, 0.5)
        self.assertEqual(marks.tolist(), [[0, 2], [0, 12], [1, 2]])
        self.assertEqual(matches_at_alerts(m, marks).tolist(), [0, -1, -1])
        np.testing.assert_array_equal(
            marks[:1], alerts(m, score[:, :] * (np.arange(25) < 5), 0.5)[:1]
        )

    def test_review_lookahead_is_bounded_and_stays_within_the_half(self):
        x = np.arange(60, dtype=np.float32)[None, :, None] + 1
        m = SimpleNamespace(x=x, tick_period=np.repeat([1, 2], 30))
        p, t = np.array([0]), np.array([25])
        past = windows_at(m, p, t)[0, :, 0]
        review = windows_at(m, p, t, lookahead=10)[0, :, 0]
        self.assertEqual(past.tolist(), list(range(12, 27)))
        self.assertEqual(review.tolist(), list(range(22, 31)) + [0] * 6)
        m.tick_period[:] = 1
        self.assertEqual(windows_at(m, p, t, lookahead=10)[0, -1, 0], 36)


class BodyPose(unittest.TestCase):
    def test_matched_neural_controls_agree_when_joint_channels_are_zero(self):
        rng = np.random.default_rng(42)
        xy = rng.normal(size=(18, 4))
        pose = np.column_stack([xy, np.zeros((18, 3))])
        source = {
            "features": {"xy": xy, "pose": pose},
            "residual": rng.normal(size=(18, 40)),
        }
        train = np.arange(18) < 12
        curve = fit_mlp(source, train, "xy", xy[~train], 42, 3, True)
        pred = fit_mlp(source, train, "pose", pose[~train], 42, 3, False)
        np.testing.assert_array_equal(curve[-1], pred[:, -2:])

    def test_axes_use_only_detected_joints_in_the_past_and_mirror_the_pitch(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "bodypose/raw"
            raw.mkdir(parents=True)
            rows = []
            # Tracking frame 11 is at pose frame 27.5. Frame 28 must be excluded.
            for f in range(30):
                left = [0, 1, 0] if f <= 27 else [1, 0, 0]
                joints = {
                    side + name: {"xyz": left if side == "l" else [0, 0, 0]}
                    for side in ("l", "r")
                    for name in ("Shoulder", "Hip")
                }
                if f == 26:
                    del joints["rHip"]
                rows.append(
                    {
                        "frame": f,
                        "period": 1 if f >= 9 else 0,
                        "player_data": [
                            {"player_id": 7, "is_detected": f != 25, "joints": joints}
                        ],
                    }
                )
            with ZipFile(raw / "1.jsonl.zip", "w") as archive:
                archive.writestr("1.jsonl", "\n".join(map(json.dumps, rows)))
            details = [
                {"frame": 11, "defender_id": 7, "period": 1, "direction": d}
                for d in (1, -1)
            ]
            axes, coverage = torso(root, 1, details)
            np.testing.assert_allclose(
                axes[0, :2], [[[1, 0], [1, 0]], [[1, 0], [1, 0]]]
            )
            np.testing.assert_array_equal(axes[0], -axes[1])
            np.testing.assert_allclose(coverage[0], [[0.8, 0.6], [1.0, 1.0], [0, 0]])
