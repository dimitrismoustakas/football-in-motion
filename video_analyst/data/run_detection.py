"""Observed player and ball movement for whole-match run detection at 5 Hz."""

import csv
from pathlib import Path

import numpy as np
import orjson

from video_analyst.data.skillcorner import observed

STRIDE = 2  # 10 Hz source frames per detector tick.
INPUTS = Path("checkpoints/run-inputs")


def roster_id(match_id, player_id):
    # Ghossaini's event ID differs from his roster and tracking ID in this fixture.
    return 972981 if match_id == 1953632 and player_id == 973077 else player_id


class TrackingMatch:
    def __init__(self, root, match_id):
        self.id = int(match_id)
        self.directory = root / "matches" / str(self.id)
        self.meta = orjson.loads(
            (self.directory / f"{self.id}_match.json").read_bytes()
        )
        self.players = {p["id"]: p for p in self.meta["players"]}
        self.ids = list(self.players)
        self.index = {p: i for i, p in enumerate(self.ids)}
        self.home = np.array(
            [
                p["team_id"] == self.meta["home_team"]["id"]
                for p in self.players.values()
            ]
        )
        self.outfield = np.array(
            [p["player_role"]["acronym"] != "GK" for p in self.players.values()]
        )
        self.sides = np.array(
            [0]
            + [1 if v == "left_to_right" else -1 for v in self.meta["home_team_side"]]
        )

    def path(self, key):
        return INPUTS / f"{self.id}-{key}.npy"

    def direction(self, player, period):
        return int(self.sides[period]) * (1 if self.home[player] else -1)

    def positions(self):
        return np.load(self.path("xy"), mmap_mode="r")


class RunMatch(TrackingMatch):
    def __init__(self, root, match_id, read_run_labels=True):
        super().__init__(root, match_id)
        self.runs, self.passes = [], []
        with (self.directory / f"{self.id}_dynamic_events.csv").open(
            encoding="utf-8"
        ) as f:
            for d in csv.DictReader(f):
                if read_run_labels and d["event_type"] == "off_ball_run":
                    pid = int(d["player_id"])
                    self.runs.append(
                        (
                            self.index[roster_id(self.id, pid)],
                            int(d["frame_start"]),
                            int(d["frame_end"]),
                            int(d["period"]),
                            d["event_subtype"] == "behind",
                            d["targeted"] == "True",
                        )
                    )
                elif (
                    d["event_type"] == "player_possession"
                    and d["end_type"] == "pass"
                    and d["player_targeted_id"]
                ):
                    pid = int(d["player_targeted_id"])
                    self.passes.append(
                        (int(d["period"]), int(d["frame_end"]), roster_id(self.id, pid))
                    )
        self.runs.sort(key=lambda r: r[1])

    def open_inputs(self):
        self.x = np.load(self.path("features"), mmap_mode="r")
        self.period = np.load(self.path("period"))
        self.tick_period = self.period[::STRIDE]
        self.minutes = (
            sum(p["duration_frames"] for p in self.meta["match_periods"]) / 600
        )
        self.eligible = (
            (self.x[:, :, 0] > 0) & self.outfield[:, None] & (self.tick_period > 0)
        )
        self.owner = np.full(self.eligible.shape, -1, np.int16)
        for i, (p, start, end, half, _, _) in enumerate(self.runs):
            ticks = np.arange(
                (start + STRIDE - 1) // STRIDE, min(start + 10, end) // STRIDE + 1
            )
            self.owner[p, ticks[self.tick_period[ticks] == half]] = i
        self.positive = np.flatnonzero(self.eligible & (self.owner >= 0))
        self.visible = np.flatnonzero(self.eligible)
        self.moving = np.flatnonzero(self.eligible & (self.x[:, :, 5] > 0.55))

    def points(self, xy, frame):
        ids = self.ids + ["ball"]
        row = xy[frame]
        return {ids[j]: row[j] for j in np.flatnonzero(np.isfinite(row[:, 0]))}

    def prepare(self):
        path = self.directory / f"{self.id}_tracking_extrapolated.jsonl"
        with path.open("rb") as f:
            n = sum(1 for _ in f)
        xy = np.full((n, len(self.ids) + 1, 2), np.nan, np.float32)
        period = np.zeros(n, np.int8)
        with path.open("rb") as f:
            for i, line in enumerate(f):
                row = orjson.loads(line)
                if row["frame"] != i:
                    raise ValueError(
                        f"{self.id}: expected frame {i}, got {row['frame']}"
                    )
                if row["period"] not in (1, 2):
                    continue
                period[i] = row["period"]
                for key, pt in observed(row).items():
                    xy[i, -1 if key == "ball" else self.index[key]] = pt
        INPUTS.mkdir(parents=True, exist_ok=True)
        np.save(self.path("xy"), xy)
        np.save(self.path("period"), period)
        xy, half = xy[::STRIDE], period[::STRIDE]
        chunks = []
        for start in range(0, len(xy), 512):
            ticks = np.arange(start, min(start + 512, len(xy)))
            chunks.append(scene_features(xy, half, ticks, self.home, self.sides))
        features = np.concatenate(chunks).transpose(1, 0, 2).copy()
        np.save(self.path("features"), features)
        print(
            f"{self.id}: {n} frames, {len(self.runs)} tagged runs, {features.shape[-1]} inputs"
        )


def scene_features(xy, period, ticks, home, sides):
    """Use only the current frame and earlier frames in the same period."""
    now = xy[ticks]

    def earlier(lag):
        prev = np.maximum(0, ticks - lag)
        same = (ticks >= lag) & (period[prev] == period[ticks])
        return np.where(same[:, None, None], xy[prev], np.nan)

    past, older = earlier(2), earlier(4)
    v = (now - past) / 0.4
    own, vel = now[:, :-1], v[:, :-1]
    slow = (own - older[:, :-1]) / 0.8
    speed = np.linalg.norm(vel, axis=-1)
    prev_speed = np.linalg.norm(past[:, :-1] - older[:, :-1], axis=-1) / 0.4
    seen = np.isfinite(own[..., 0])
    dx = sides[period[ticks], None] * np.where(home, 1, -1)
    dy = np.where(own[..., 1] < 0, -1, 1)
    ball = now[:, -1:] - own
    ball_dist = np.linalg.norm(ball, axis=-1)
    ball_v = v[:, -1:]
    team = home[:, None] == home
    delta = own[:, None] - own[:, :, None]
    dist = np.linalg.norm(delta, axis=-1)
    opponents = ~team & np.isfinite(dist)
    nearest = np.where(opponents, dist, np.inf).argmin(-1)
    batch = np.arange(len(own))[:, None]
    foe = np.where(opponents.any(-1)[..., None], own[batch, nearest] - own, np.nan)
    foe_v = np.where(opponents.any(-1)[..., None], vel[batch, nearest] - vel, np.nan)
    mate_dist = np.where(
        team & ~np.eye(len(home), dtype=bool) & np.isfinite(dist), dist, np.inf
    ).min(-1)
    # Second-deepest visible opponent along the candidate's attacking direction.
    ahead = np.where(opponents, own[:, None, :, 0] * dx[:, :, None], -np.inf)
    line = np.partition(ahead, -2, axis=-1)[:, :, -2]
    ball_closing = -((ball_v - vel) * ball).sum(-1) / np.maximum(ball_dist, 1)
    cols = [
        seen,
        own[..., 0] * dx / 52.5,
        np.abs(own[..., 1]) / 34,
        vel[..., 0] * dx / 5,
        vel[..., 1] * dy / 5,
        speed / 5,
        (speed - prev_speed) / 2,
        slow[..., 0] * dx / 5,
        slow[..., 1] * dy / 5,
        np.isfinite(speed),
        ball[..., 0] * dx / 25,
        ball[..., 1] * dy / 25,
        ball_dist / 25,
        np.isfinite(ball_dist),
        ball_v[..., 0] * dx / 10,
        ball_v[..., 1] * dy / 10,
        ball_closing / 10,
        foe[..., 0] * dx / 10,
        foe[..., 1] * dy / 10,
        foe_v[..., 0] * dx / 5,
        foe_v[..., 1] * dy / 5,
        np.linalg.norm(foe, axis=-1) / 10,
        mate_dist / 15,
        (line - own[..., 0] * dx) / 15,
        opponents.sum(-1) / 11,
        ((dist < 5) & opponents).sum(-1) / 3,
    ]
    result = np.stack(cols, axis=-1).astype(np.float32)
    result[~np.isfinite(result)] = 0
    result[~seen] = 0
    return result
