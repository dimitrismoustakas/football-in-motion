"""Pass-choice scenes built from observations available before release at 10 Hz."""

import csv
from collections import Counter
from dataclasses import dataclass

import numpy as np

from video_analyst.data.run_detection import TrackingMatch, roster_id

UNSEEN = 10  # Final choice after the ten possible teammates.
ATTACK_FEATURES = 15
EDGE_FEATURES = 11


def pass_scene(xy, periods, frame, passer, home, direction, pitch):
    """Describe the visible teammates of a known ball carrier at one decision frame."""
    seen = np.isfinite(xy[frame, :, 0])
    if not seen[passer]:
        return None
    own = home == home[passer]
    candidates = np.flatnonzero(seen[:-1] & own & (np.arange(len(home)) != passer))
    opponents = np.flatnonzero(seen[:-1] & ~own)
    flip = np.array(
        [direction, 1 if xy[frame, passer, 1] >= 0 else -1], dtype=np.float32
    )
    pos = xy[frame] * flip
    origin = pos[passer]
    scale = np.asarray(pitch, dtype=np.float32) / 2

    def velocity(lag):
        previous = frame - lag
        valid = seen.copy()
        if previous < 0 or periods[previous] != periods[frame]:
            valid[:] = False
        else:
            valid &= np.isfinite(xy[previous, :, 0])
        v = np.zeros_like(pos)
        v[valid] = (xy[frame, valid] - xy[max(0, previous), valid]) * flip * (10 / lag)
        return v, valid

    v, moving = velocity(4)
    slow, have_slow = velocity(8)
    arm = pos[candidates] - origin
    distance = np.linalg.norm(arm, axis=1)
    unit = arm / np.maximum(distance[:, None], 0.1)
    ball = (pos[-1] - origin) / 5 if seen[-1] else np.zeros(2, np.float32)
    context = np.r_[
        origin / scale,
        v[passer] / 6,
        slow[passer] / 6,
        moving[passer],
        have_slow[passer],
        ball,
        v[-1] / 12,
        seen[-1],
        moving[-1],
        len(candidates) / 10,
    ].astype(np.float32)
    attack = np.column_stack(
        (
            arm / 25,
            distance / 25,
            np.log1p(distance) / 3,
            unit,
            pos[candidates] / scale,
            v[candidates] / 6,
            slow[candidates] / 6,
            moving[candidates],
            have_slow[candidates],
            (v[candidates] * unit).sum(1) / 6,
        )
    ).astype(np.float32)
    defence = np.zeros((len(candidates), 15), np.float32)
    edges = np.zeros((UNSEEN, 11, EDGE_FEATURES), np.float32)
    if len(candidates) and len(opponents):
        defender = pos[opponents] - origin
        diff = defender[None] - arm[:, None]
        dist = np.linalg.norm(diff, axis=-1)
        close = dist.argmin(1)
        along = (defender[None] * unit[:, None]).sum(-1)
        segment = np.clip(along, 0, distance[:, None])
        lane = defender[None] - segment[:, :, None] * unit[:, None]
        clearance = np.linalg.norm(lane, axis=-1)
        edge = edges[: len(candidates), : len(opponents)]
        edge[:, :, 0:2] = defender[None] / 30
        edge[:, :, 2:4] = diff / 25
        edge[:, :, 4:6] = v[opponents][None] / 6
        edge[:, :, 6] = moving[opponents][None]
        edge[:, :, 7] = segment / np.maximum(distance[:, None], 0.1)
        edge[:, :, 8] = (
            defender[None, :, 1] * unit[:, None, 0]
            - defender[None, :, 0] * unit[:, None, 1]
        ) / 15
        edge[:, :, 9] = clearance / 8
        edge[:, :, 10] = 1
        cover = clearance.argmin(1)
        row = np.arange(len(candidates))
        offside_line = np.sort(pos[opponents, 0])[-min(2, len(opponents))]
        defence[:] = np.column_stack(
            (
                diff[row, close] / 12,
                dist[row, close] / 12,
                (v[opponents[close]] - v[candidates]) / 6,
                moving[opponents[close]],
                clearance[row, cover] / 8,
                segment[row, cover] / np.maximum(distance, 0.1),
                (v[opponents[cover]] * unit).sum(1) / 6,
                moving[opponents[cover]],
                ((along > 0) & (along < distance[:, None]) & (clearance < 3)).sum(1)
                / 3,
                np.full(len(row), np.linalg.norm(defender, axis=-1).min() / 12),
                (offside_line - pos[candidates, 0]) / 25,
                (dist < 5).sum(1) / 3,
                np.full(len(row), len(opponents) / 11),
            )
        )
    n = len(candidates)
    tokens = np.zeros((UNSEEN, attack.shape[1] + defence.shape[1]), np.float32)
    tokens[:n] = np.column_stack((attack, defence))
    return candidates, tokens, context, edges


@dataclass
class PassGame:
    match: TrackingMatch
    rows: list
    counts: Counter
    tokens: np.ndarray
    context: np.ndarray
    labels: np.ndarray
    n_visible: np.ndarray
    edges: np.ndarray


def read_pass_game(root, mid):
    match = TrackingMatch(root, mid)
    xy = match.positions()
    match.period = np.load(match.path("period"), mmap_mode="r")
    periods = match.period
    pitch = (match.meta["pitch_length"], match.meta["pitch_width"])
    counts = Counter()
    rows, xs, context, labels, sizes, edges = [], [], [], [], [], []
    path = match.directory / f"{mid}_dynamic_events.csv"
    with path.open(encoding="utf-8-sig") as file:
        for event in csv.DictReader(file):
            if (
                event["event_type"] != "player_possession"
                or event["end_type"] != "pass"
            ):
                continue
            counts["passes"] += 1
            if not event["player_targeted_id"]:
                continue
            counts["known"] += 1
            release = int(event["frame_end"])
            f = release - 5
            if f < int(event["frame_start"]) or int(periods[f]) != int(event["period"]):
                continue
            counts["in_possession"] += 1
            p = match.index[roster_id(mid, int(event["player_id"]))]
            target = match.index[roster_id(mid, int(event["player_targeted_id"]))]
            direction = match.direction(p, int(periods[f]))
            scene = pass_scene(xy, periods, f, p, match.home, direction, pitch)
            if scene is None:
                continue
            candidates, tokens, carrier, pairs = scene
            loc = np.flatnonzero(candidates == target)
            if (
                match.home[p] != match.home[target]
                or p == target
                or (len(candidates) == UNSEEN and not len(loc))
            ):
                raise ValueError(
                    f"{mid} event {event['event_id']} has a target inconsistent with the roster"
                )
            rows.append(
                (
                    f,
                    p,
                    target,
                    candidates,
                    direction,
                    event["pass_outcome"],
                    int(event["event_id"]),
                    int(event["frame_start"]),
                )
            )
            xs.append(tokens)
            context.append(carrier)
            labels.append(int(loc[0]) if len(loc) else UNSEEN)
            sizes.append(len(candidates))
            edges.append(pairs)
    return PassGame(
        match,
        rows,
        counts,
        np.stack(xs),
        np.stack(context),
        np.array(labels),
        np.array(sizes),
        np.stack(edges),
    )
