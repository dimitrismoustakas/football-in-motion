import json
import unittest
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2

from scripts.defender_forecast import forecast, other_opponents, tensors
from scripts.evaluate_spotting import ranked_hits
from video_analyst.data.skillcorner import observed, run_window, split_matches
from video_analyst.data.soccernet_spotting import SPOTTING_CLASSES, event_rows
from video_analyst.models.defender import DefenderForecast
from video_analyst.models.spotting_model import (
    build_dense_targets,
    class_offsets,
    decode_predictions,
)


class Spotting(unittest.TestCase):
    def test_review_joins_halves_by_score_and_never_reuses_an_annotation(self):
        annotations = [{"label": "Goal", "gameTime": "2 - 00:10", "position": "10000"}]
        guesses = [
            {"label": "Goal", "half": h, "position": t, "confidence": s}
            for h, t, s in [(2, 10000, 0.5), (1, 10000, 0.9), (2, 12500, 0.8)]
        ]
        self.assertEqual(
            ranked_hits(annotations, guesses)["Goal"], [False, True, False]
        )

    def test_class_vocabulary(self):
        self.assertCountEqual(SPOTTING_CLASSES, EVENT_DICTIONARY_V2)

    def test_nearest_event_and_padding(self):
        centers = torch.tensor([[0, 0, 0, 0], [0, 2, 1, 1]])
        valid = torch.arange(5) < torch.tensor([[4], [5]])
        t = build_dense_targets(centers, 2, radius=2, valid_mask=valid)
        self.assertEqual(t.class_targets[0].argmax(-1)[:4].tolist(), [0, 0, 1, 1])
        self.assertEqual(t.offset_targets[0].tolist(), [0, -0.5, 0, -0.5, 0])
        self.assertEqual(t.pos_mask.sum().item(), 4)

    def test_simultaneous_events_keep_both_labels_and_visibility(self):
        rows = event_rows(
            [
                {
                    "gameTime": "1 - 00:01",
                    "position": "1000",
                    "label": "Penalty",
                    "visibility": "visible",
                },
                {
                    "gameTime": "1 - 00:01",
                    "position": "1020",
                    "label": "Goal",
                    "visibility": "not shown",
                },
            ],
            half=1,
            length=5,
            fps=2,
        )
        self.assertEqual(rows[:, 2].tolist(), [0, 1])
        events = torch.nn.functional.pad(rows, (1, 0))
        t = build_dense_targets(events, 17, 1, torch.ones(1, 5, dtype=torch.bool))
        self.assertTrue((t.class_targets[0, 1:4, rows[:, 1]] == 1).all())

    def test_nearby_events_get_independent_times(self):
        centers = torch.tensor([[0, 3, 0, 0], [0, 5, 1, 1]])
        valid = torch.ones(1, 9, dtype=torch.bool)
        delta = class_offsets(centers, 3, 2, valid)
        self.assertEqual(delta[0, 4, :2].tolist(), [-1, 1])
        self.assertTrue((delta[0, :, 2].abs() > 4).all())
        logits = torch.full((1, 9, 3), -10.0)
        logits[0, 4, :2] = 5.0
        spots = decode_predictions({"class_logits": logits, "offset": delta / 2}, 2)[0]
        self.assertEqual({p.c: p.t for p in spots}, {0: 3, 1: 5})

    def test_boundary_peaks_and_exact_suppression_distance(self):
        logits = torch.tensor([6.0, -8.0, 4.0, -8.0, -8.0, 5.0]).view(1, 6, 1)
        outputs = {"class_logits": logits, "offset": torch.zeros_like(logits)}
        spots = decode_predictions(outputs, radius=6, per_class_nms_distance=5)[0]
        self.assertEqual([p.t for p in spots], [0.0, 5.0])


class Tracking(unittest.TestCase):
    def setUp(self):
        self.players = {
            i: {"team_id": i == 1, "player_role": {"acronym": role}}
            for i, role in enumerate(("GK", "CF", "RB", "CB"))
        }
        self.positions = {0: (0, 0), 1: (0, 0), 2: (1, 0), 3: (2, 0)}

    def test_extrapolated_coordinates_never_enter_observations(self):
        p = {"player_id": 9, "is_detected": False, "x": 3, "y": 4}
        self.assertEqual(observed({"player_data": [p], "ball_data": p}), {})

    def test_missing_target_does_not_change_selected_opponent(self):
        future = dict(self.positions)
        del future[2]
        result = run_window([self.positions] * 11, [future] * 20, 1, self.players, 1)
        self.assertEqual(result, "incomplete target")

    def test_folds_score_each_match_once(self):
        ids = list(range(19)) + [2017461]
        with TemporaryDirectory() as tmp:
            matches = [{"id": i, "date_time": i} for i in ids]
            root = Path(tmp)
            (root / "matches.json").write_text(json.dumps(matches))
            held_out = []
            for fold in range(5):
                split = split_matches(root, fold)
                self.assertCountEqual(chain.from_iterable(split.values()), ids)
                held_out.extend(split["test"])
            self.assertIn(2017461, split_matches(root)["valid"])
            self.assertCountEqual(held_out, ids)

    def test_extra_examples_swap_histories_and_exclude_keepers(self):
        future = dict(self.positions)
        future[3] = (2, 7)
        xy, role, _, keepers = run_window(
            [self.positions] * 11, [future] * 20, 1, self.players, 1
        )
        x, roles, y = other_opponents(xy[None], role[None], [{"keepers": keepers}])
        self.assertEqual(len(x), 1)
        self.assertEqual(x[0, 0, -1].tolist(), [2, 0])
        self.assertEqual(x[0, 4, -1].tolist(), [1, 0])
        self.assertEqual(y[0, -1].tolist(), [0, 7])
        x[0, 1, :, 1] = torch.arange(11) * 0.3
        flip = torch.tensor([1.0, -1.0])
        graph = DefenderForecast("graph", motion=True).eval()
        torch.testing.assert_close(
            forecast(graph, x, roles), flip * forecast(graph, x * flip, roles)
        )

    def test_forecast_cannot_see_future_and_self_cannot_see_opponents(self):
        xy, role, player, keepers = run_window(
            [self.positions] * 11, [self.positions] * 20, 1, self.players, -1
        )
        self.assertEqual(player, 2)
        self.assertEqual(keepers, [3])
        xy, role = xy[None], role[None]
        x, roles, y = tensors(xy, role)
        xy[:, :, 11:] += 5
        changed, _, changed_y = tensors(xy, role)
        torch.testing.assert_close(x, changed, equal_nan=True)
        torch.testing.assert_close(y + 5, changed_y)
        pair = DefenderForecast("pair", motion=True).eval()
        changed[:, 2:] = 10
        torch.testing.assert_close(pair(x, roles), pair(changed, roles))
        model = DefenderForecast("self").eval()
        changed[:, 1:] = 10
        torch.testing.assert_close(model(x, roles), model(changed, roles))
        # A missing ball and padded player slots are allowed.
        self.assertTrue(DefenderForecast("graph")(x, roles).isfinite().all())
        self.assertTrue(np.isnan(xy[0, 2]).all())
