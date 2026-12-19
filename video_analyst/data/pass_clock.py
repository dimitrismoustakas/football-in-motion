"""Two-Hz tracking decisions and the first strictly subsequent pass in a playing period."""

import csv
from dataclasses import dataclass

import numpy as np
import torch

from video_analyst.data.run_detection import TrackingMatch, roster_id
from video_analyst.models.receiver_history import ROLE_GROUPS

STRIDE = 5
N_BINS = 4
LAGS = np.array([0, 1, 2, 4, 8])  # In half-second decisions.
NODE_WIDTH = 15
BALL_WIDTH = 12
MEMORY_FRAMES = 600
VELOCITY_LAG = 4


def observations(xy, frames, home, home_direction):
    """Coordinates for one half. Each row uses only detections up to its requested frame."""
    xy = xy[: int(frames.max()) + 1]
    measured = np.isfinite(xy[..., 0])
    timeline = np.arange(len(xy), dtype=np.int32)[:, None]
    last = np.maximum.accumulate(np.where(measured, timeline, -1), axis=0)[frames]
    age = frames[:, None] - last
    seen = (last >= 0) & (age <= MEMORY_FRAMES)
    col = np.arange(xy.shape[1])
    pos = xy[last.clip(0), col]
    pos = np.where(seen[..., None], pos, 0.0)
    # Velocity at the last measurement, with its own availability flag.
    before = xy[(last - VELOCITY_LAG).clip(0), col]
    have_v = seen & (last >= VELOCITY_LAG) & np.isfinite(before[..., 0])
    vel = np.where(have_v[..., None], (pos - before) * (10 / VELOCITY_LAG), 0.0)
    dx = (home_direction * np.where(home, 1.0, -1.0)).astype(np.float32)
    own, ball = pos[:, :-1], pos[:, -1:]
    rel = own - ball
    dist = np.linalg.norm(rel, axis=-1)
    available = seen[:, :-1] & seen[:, -1:]
    both_v = have_v[:, :-1] & have_v[:, -1:]
    closing_speed = -(rel * (vel[:, :-1] - vel[:, -1:])).sum(-1) / np.maximum(dist, 1)
    half_pitch = np.array([52.5, 34], dtype=np.float32)
    nodes = np.stack(
        (
            seen[:, :-1],
            age[:, :-1] == 0,
            np.log1p(age[:, :-1].clip(0, MEMORY_FRAMES) / 10) / 4.2,
            own[..., 0] * dx / half_pitch[0],
            own[..., 1] / half_pitch[1],
            np.where(available, rel[..., 0] * dx / 25, 0),
            np.where(available, rel[..., 1] / 25, 0),
            np.where(available, dist / 25, 0),
            np.where(available, np.exp(-dist / 3), 0),
            vel[:, :-1, 0] * dx / 6,
            vel[:, :-1, 1] / 6,
            have_v[:, :-1],
            np.where(both_v, closing_speed / 12, 0),
            np.where(seen[:, -1:], vel[:, -1:, 0] * dx / 15, 0),
            both_v,
        ),
        axis=-1,
    ).astype(np.float32)
    nodes[~seen[:, :-1]] = 0
    current = (age[:, :-1] == 0) & seen[:, :-1]
    distance = np.where(current & (age[:, -1:] == 0), dist, 60.0)
    nearest = np.partition(distance, 1, axis=1)[:, :2]
    ball_features = np.column_stack(
        (
            seen[:, -1],
            (age[:, -1] == 0) & seen[:, -1],
            np.log1p(age[:, -1].clip(0, MEMORY_FRAMES) / 10) / 4.2,
            np.abs(ball[:, 0, 0]) / 52.5,
            ball[:, 0, 1] / 34,
            np.linalg.norm(vel[:, -1], axis=1) / 16,
            vel[:, -1, 1] / 15,
            have_v[:, -1],
            nearest[:, 0].clip(0, 60) / 20,
            nearest[:, 1].clip(0, 60) / 20,
            current.sum(1) / 22,
            (distance < 3).sum(1) / 3,
        )
    ).astype(np.float32)
    return nodes, ball_features


def orient(history, ball, *, aligned=True):
    """Reflect position, relative position and velocity in the same frame as the decision.

    The frozen pass-clock controls were fitted with separate reflections at each lag.
    Both arguments are freshly gathered tensors, never views into the clock bank.
    """
    lateral = ball[:, :1, 4] if aligned else ball[:, :, 4]
    sign = torch.where(lateral < 0, -1.0, 1.0)
    for column in (4, 6, 10):
        history[..., column].mul_(sign[..., None])
    for column in (4, 6):
        ball[..., column].mul_(sign)
    return history, ball


def annotated_events(match):
    passes = []
    possessions = []
    with (match.directory / f"{match.id}_dynamic_events.csv").open(
        encoding="utf-8-sig"
    ) as file:
        for e in csv.DictReader(file):
            if e["event_type"] != "player_possession":
                continue
            half, start, end = (
                int(e[k]) for k in ("period", "frame_start", "frame_end")
            )
            player = match.index[roster_id(match.id, int(e["player_id"]))]
            possessions.append((half, start, end, player))
            if e["end_type"] == "pass":
                target = (
                    match.index[roster_id(match.id, int(e["player_targeted_id"]))]
                    if e["player_targeted_id"]
                    else -1
                )
                value = float(e["pass_epv_total"]) if e["pass_epv_total"] else np.nan
                passes.append(((half, end, player, target, start), value))
    passes.sort(key=lambda item: item[0])
    return (
        np.array([event for event, _ in passes], np.int32),
        possessions,
        np.array([v for _, v in passes]),
    )


def labels(frames, passes, possessions):
    """Time bin, next sender/target, holder, next release frame, possession start."""
    y = np.full((len(frames), 6), -1, np.int32)
    y[:, 0] = N_BINS
    if len(passes):
        index = np.searchsorted(passes[:, 1], frames, side="right")
        next_pass = passes[index.clip(0, len(passes) - 1)]
        delay = next_pass[:, 1] - frames
        exists = (index < len(passes)) & (delay <= STRIDE * N_BINS)
        y[exists, 0] = (delay[exists] - 1) // STRIDE
        y[exists, 1:3] = next_pass[exists, 2:4]
        y[exists, 4:6] = next_pass[exists][:, [1, 4]]
    # The auxiliary target describes tagged possession on [start, end).
    for _, start, end, player in possessions:
        a, b = np.searchsorted(frames, [start, end])
        stored = y[a:b, 3]
        stored[:] = np.where((stored == -1) | (stored == player), player, -2)
    return y


def roster(match):
    info = [p["player_role"] for p in match.players.values()]
    return np.array(
        [
            [r["acronym"] == "GK", *[r["position_group"] == g for g in ROLE_GROUPS]]
            for r in info
        ],
        np.float32,
    )


@dataclass
class ClockGame:
    match: TrackingMatch
    frames: np.ndarray
    half: np.ndarray
    passes: np.ndarray
    pass_values: np.ndarray
    rows: slice
    possessions: list


class ClockBank:
    """Keep the per-tick observations once. Gather the five past snapshots for each minibatch."""

    def __init__(self, root, ids, device):
        matches = [TrackingMatch(root, i) for i in ids]
        periods = [np.load(m.path("period"), mmap_mode="r") for m in matches]
        sections = [[np.flatnonzero(per == h) for h in (1, 2)] for per in periods]
        grids = [
            [
                np.arange(0, len(h) - STRIDE * N_BINS, STRIDE, dtype=np.int32)
                for h in halves
            ]
            for halves in sections
        ]
        n = 1 + sum(sum(map(len, g)) for g in grids)
        self.width = max(len(m.ids) for m in matches)
        p = self.width
        self.nodes = torch.zeros(n, p, NODE_WIDTH, device=device)
        self.ball = torch.zeros(n, BALL_WIDTH, device=device)
        self.history = torch.zeros(n, len(LAGS), dtype=torch.long, device=device)
        self.game_index = torch.zeros(n, dtype=torch.long, device=device)
        self.roles = torch.zeros(len(matches), p, 6, device=device)
        self.home = torch.zeros(len(matches), p, device=device, dtype=torch.bool)
        self.target = torch.full((n, 6), -1, dtype=torch.long, device=device)
        self.games = {}
        cursor = 1
        for g, (match, halves, local_grids) in enumerate(
            zip(matches, sections, grids, strict=True)
        ):
            first = cursor
            xy = match.positions()
            events, poss, pass_values = annotated_events(match)
            period_rows = []
            frame_rows = []
            for h, (indices, grid) in enumerate(
                zip(halves, local_grids, strict=True), start=1
            ):
                absolute = indices[0] + grid
                node, ball = observations(
                    xy[indices[0] : indices[-1] + 1], grid, match.home, match.sides[h]
                )
                batch = slice(cursor, cursor + len(grid))
                self.nodes[batch, : len(match.ids)] = torch.from_numpy(node)
                self.ball[batch] = torch.from_numpy(ball)
                look = np.arange(len(grid))[:, None] - LAGS
                self.history[batch] = torch.from_numpy(
                    np.where(look >= 0, cursor + look, 0)
                )
                y = labels(
                    absolute, events[events[:, 0] == h], [v for v in poss if v[0] == h]
                )
                self.target[batch] = torch.from_numpy(y)
                period_rows.append(np.full(len(grid), h, np.int8))
                frame_rows.append(absolute)
                cursor += len(grid)
            batch = slice(first, cursor)
            self.game_index[batch] = g
            self.roles[g, : len(match.ids)] = torch.from_numpy(roster(match))
            self.home[g, : len(match.ids)] = torch.from_numpy(match.home)
            self.games[match.id] = ClockGame(
                match,
                np.concatenate(frame_rows),
                np.concatenate(period_rows),
                events,
                pass_values,
                batch,
                poss,
            )

    def indices(self, ids):
        return torch.cat(
            [
                torch.arange(
                    self.games[i].rows.start,
                    self.games[i].rows.stop,
                    device=self.nodes.device,
                )
                for i in ids
            ]
        )

    def inputs(self, ids, *, aligned=True):
        history = self.history[ids]
        g = self.game_index[ids]
        x, b = orient(self.nodes[history], self.ball[history], aligned=aligned)
        return x, b, self.roles[g], self.home[g]


def frame_inputs(match, frames, *, aligned=True):
    """Gather arbitrary 10 Hz decision frames and retain the pitch reflection for path scoring."""
    frames = np.asarray(frames, dtype=np.int64)
    period = np.load(match.path("period"), mmap_mode="r")
    if (
        frames.min() < 0
        or frames.max() >= len(period)
        or not np.isin(period[frames], (1, 2)).all()
    ):
        raise ValueError("Decision frame outside the two playing periods")
    xy = match.positions()
    shape = (len(frames), len(LAGS))
    nodes = np.zeros((*shape, len(match.home), NODE_WIDTH), np.float32)
    ball = np.zeros((*shape, BALL_WIDTH), np.float32)
    for h in np.unique(period[frames]):
        rows = np.flatnonzero(period[frames] == h)
        first, last = frames[rows].min(), frames[rows].max()
        earliest = max(
            0, first - int(LAGS.max()) * STRIDE - MEMORY_FRAMES - VELOCITY_LAG
        )
        start = earliest + int(np.flatnonzero(period[earliest : first + 1] == h)[0])
        requested = (frames[rows, None] - start - LAGS * STRIDE).ravel()
        x, b = observations(
            xy[start : last + 1], requested.clip(0), match.home, match.sides[h]
        )
        x[requested < 0] = 0
        b[requested < 0] = 0
        nodes[rows] = x.reshape(len(rows), len(LAGS), len(match.home), NODE_WIDTH)
        ball[rows] = b.reshape(len(rows), len(LAGS), BALL_WIDTH)
    sign = np.where(ball[:, 0, 4] < 0, -1.0, 1.0).astype(np.float32)
    x, b = orient(torch.from_numpy(nodes), torch.from_numpy(ball), aligned=aligned)
    roles = torch.from_numpy(roster(match)).expand(len(frames), -1, -1)
    home = torch.from_numpy(match.home).expand(len(frames), -1)
    return (x, b, roles, home), sign


def snapshot(match, frame, *, aligned=True):
    return frame_inputs(match, [frame], aligned=aligned)[0]
