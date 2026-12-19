"""Identify pass options from observed tracks in the minute before a decision."""

import numpy as np
from torch import nn

ROLE_GROUPS = (
    "Central Defender",
    "Full Back",
    "Midfield",
    "Wide Attacker",
    "Center Forward",
)


def recent_options(match, xy, frame, passer):
    period = match.period[frame]
    start = max(0, frame - 600)
    history = xy[start : frame + 1, :-1]
    measured = np.isfinite(history[:, :, 0]) & (
        match.period[start : frame + 1, None] == period
    )
    own = match.home == match.home[passer]
    own[passer] = False
    current = np.flatnonzero(own & measured[-1])
    other = np.flatnonzero(own & ~measured[-1] & measured.any(0))
    if len(current) == 10:
        other = other[:0]
    players = np.r_[current, other]
    age = measured[::-1, players].argmax(0)
    last = frame - age
    pos = xy[last, players]
    origin = xy[frame, passer]
    flip = np.array([match.direction(passer, int(period)), 1 if origin[1] >= 0 else -1])
    relative = (pos - origin) * flip
    distance = np.linalg.norm(relative, axis=1)
    earlier = np.maximum(0, last - 5)
    delta = (pos - xy[earlier, players]) * flip
    have_speed = (
        np.isfinite(delta[:, 0]) & (last >= 5) & (match.period[earlier] == period)
    )
    speed = np.where(have_speed[:, None], delta / 2.5, 0)
    roles = [match.players[match.ids[j]]["player_role"] for j in players]
    role = np.array(
        [
            [r["acronym"] == "GK", *[r["position_group"] == g for g in ROLE_GROUPS]]
            for r in roles
        ],
        dtype=np.float32,
    ).reshape(len(players), 6)
    cols = np.column_stack(
        (
            age == 0,
            np.log1p(age / 10) / 4,
            pos * flip / [52.5, 34],
            relative / 25,
            distance / 25,
            relative / np.maximum(distance[:, None], 0.1),
            speed,
            have_speed,
            measured[-11:, players].mean(0),
            measured[-101:, players].mean(0),
            role,
        )
    )
    return players, cols.astype(np.float32), age


def history_inputs(scene, context, base, n_visible):
    players, features, _ = scene
    missing = len(players) - n_visible
    # The last row represents teammates with no usable observation in the past minute.
    prior = np.r_[
        base[:n_visible], np.full(missing + 1, base[-1] / (missing + 1))
    ].astype(np.float32)
    features = np.pad(features, ((0, 1), (0, 1)))
    features[-1, -1] = 1
    x = np.column_stack(
        (
            features,
            np.tile(context, (len(prior), 1)),
            prior,
            np.log(prior.clip(1e-8)) / 5,
        )
    )
    return x.astype(np.float32), prior


class HistoryRanker(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(features, 64),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x, prior):
        correction = self.score(x).squeeze(-1)
        return (prior.clamp_min(1e-10).log() + correction).masked_fill(prior == 0, -1e4)
