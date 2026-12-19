"""Training-only supervision on the exact decision rows of the pass clock."""

import numpy as np
import torch

from video_analyst.data.pass_clock import N_BINS, STRIDE
from video_analyst.data.run_detection import RunMatch


def run_labels(frames, half, runs, players):
    """Match the online detector's inclusive first second, including short runs."""
    target = np.zeros((len(frames), players), bool)
    for player, start, end, period, *_ in runs:
        left = frames.searchsorted(start)
        right = frames.searchsorted(min(end, start + 10), side="right")
        target[left:right, player] |= half[left:right] == period
    return target


def next_possession(frames, half, possessions):
    """First tagged possession starting strictly after the decision, within two seconds."""
    target = np.full(len(frames), -1, np.int64)
    for period in (1, 2):
        events = sorted((start, p) for h, start, _, p in possessions if h == period)
        if not events:
            continue
        start, player = np.asarray(events).T
        rows = np.flatnonzero(half == period)
        idx = start.searchsorted(frames[rows], side="right")
        valid = (idx < len(start)) & (
            start[idx.clip(max=len(start) - 1)] <= frames[rows] + N_BINS * STRIDE
        )
        target[rows[valid]] = player[idx[valid]]
    return target


class TrackingTargets:
    """Measured future displacements. Each tick of supervision has its own visibility mask."""

    def __init__(self, bank):
        n, p = bank.nodes.shape[:2]
        device = bank.nodes.device
        self.motion = torch.full((n, p, N_BINS, 2), torch.nan, device=device)
        self.runs = torch.zeros(n, p, dtype=torch.bool, device=device)
        self.next = torch.full((n,), -1, dtype=torch.long, device=device)
        for g in bank.games.values():
            match = g.match
            size = len(match.ids)
            runs = RunMatch(match.directory.parents[1], match.id).runs
            self.runs[g.rows, :size] = torch.from_numpy(
                run_labels(g.frames, g.half, runs, size)
            )
            self.next[g.rows] = torch.from_numpy(
                next_possession(g.frames, g.half, g.possessions)
            )
            xy = match.positions()
            # ClockBank has already reserved the last two seconds of each half for outcomes.
            index = g.frames[:, None] + STRIDE * np.arange(1, N_BINS + 1)
            future = xy[index, :-1] - xy[g.frames, None, :-1]
            future[..., 0] *= match.sides[g.half, None, None] * np.where(
                match.home, 1, -1
            )
            target = torch.from_numpy(future.transpose(0, 2, 1, 3)).to(device)
            target[..., 1] *= torch.where(bank.ball[g.rows, 4] < 0, -1.0, 1.0)[
                :, None, None
            ]
            self.motion[g.rows, :size] = target

    def __getitem__(self, rows):
        return self.motion[rows], self.runs[rows], self.next[rows]
