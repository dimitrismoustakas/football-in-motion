"""SkillCorner off-ball runs at 10 Hz. Index 10 is the annotated run onset."""

import csv
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import orjson


def split_matches(root, fold=0):
    matches = orjson.loads((root / "matches.json").read_bytes())
    ids = [m["id"] for m in sorted(matches, key=lambda m: m["date_time"])]
    # This match was used to design the experiment.
    ids.remove(2017461)
    ids.insert(len(ids) - 4, 2017461)
    ids = ids[4 * fold :] + ids[: 4 * fold]
    return {"train": ids[:-8], "valid": ids[-8:-4], "test": ids[-4:]}


def observed(row):
    points = {
        p["player_id"]: (p["x"], p["y"])
        for p in row["player_data"]
        if p["is_detected"] and p["player_id"] is not None
    }
    ball = row["ball_data"]
    if ball["is_detected"]:
        points["ball"] = (ball["x"], ball["y"])
    return points


def actor_ids(now, runner, focal, players):
    return [focal, runner, "ball"] + [
        p for p in now if p in players and p not in (runner, focal)
    ]


def run_window(history, future, runner, players, direction):
    """Select the focal opponent BEFORE checking future visibility."""
    now = history[-1]
    if runner not in now:
        return "runner absent"
    team = players[runner]["team_id"]
    opponents = [
        p
        for p in now
        if p in players
        and players[p]["team_id"] != team
        and players[p]["player_role"]["acronym"] != "GK"
    ]
    if not opponents:
        return "no opponent"
    x, y = now[runner]
    focal = min(opponents, key=lambda p: (x - now[p][0]) ** 2 + (y - now[p][1]) ** 2)
    if not all(focal in f and runner in f for f in history):
        return "incomplete history"
    if not all(focal in f for f in future):
        return "incomplete target"

    ids = actor_ids(now, runner, focal, players)
    # Focal, runner, ball, defending teammate, other attacker.
    role = np.zeros(23, dtype=np.int64)
    role[: len(ids)] = [0, 1, 2] + [
        3 + (players[p]["team_id"] == team) for p in ids[3:]
    ]
    xy = np.full((23, 31, 2), np.nan, dtype=np.float32)
    for j, p in enumerate(ids):
        for i, f in enumerate(history + future):
            if p in f:
                xy[j, i] = f[p]
    xy[:, :, 0] *= direction
    keepers = [
        i
        for i, p in enumerate(ids)
        if p != "ball" and players[p]["player_role"]["acronym"] == "GK"
    ]
    return xy, role, focal, keepers


def read_match(directory: Path):
    match_id = directory.name
    match = orjson.loads((directory / f"{match_id}_match.json").read_bytes())
    players = {p["id"]: p for p in match["players"]}
    runs = defaultdict(list)
    with (directory / f"{match_id}_dynamic_events.csv").open(encoding="utf-8") as f:
        for event in csv.DictReader(f):
            if event["event_type"] == "off_ball_run":
                runs[int(event["frame_start"])].append(event)

    # The open tracking files contain one row per frame, starting at frame zero.
    needed = {i for start in runs for i in range(start - 10, start + 21)}
    counts = Counter()
    window = deque(maxlen=31)
    with (directory / f"{match_id}_tracking_extrapolated.jsonl").open("rb") as f:
        for i, line in enumerate(f):
            if i not in needed:
                continue
            row = orjson.loads(line)
            if row["frame"] != i:
                raise ValueError(f"{match_id}: expected frame {i}, got {row['frame']}")
            window.append(row)
            start = row["frame"] - 20
            for event in runs.pop(start, []):
                if (
                    window[0]["frame"] != start - 10
                    or len(window) != 31
                    or window[0]["period"] != row["period"]
                ):
                    counts["incomplete window"] += 1
                    continue
                points = [observed(frame) for frame in window]
                direction = 1 if event["attacking_side"] == "left_to_right" else -1
                runner_id = int(event["player_id"])
                result = run_window(
                    points[:11], points[11:], runner_id, players, direction
                )
                if isinstance(result, str):
                    counts[result] += 1
                    continue
                xy, role, focal, keepers = result
                counts["used"] += 1
                meta = {
                    "match": match["id"],
                    "event": event["event_id"],
                    "fixture": f"{match['home_team']['short_name']} vs {match['away_team']['short_name']}",
                    "pitch": [match["pitch_length"], match["pitch_width"]],
                    "time": window[10]["timestamp"],
                    "period": row["period"],
                    "frame": start,
                    "runner_id": runner_id,
                    "defender_id": focal,
                    "direction": direction,
                    "actor_ids": actor_ids(points[10], runner_id, focal, players),
                    "runner": event["player_name"],
                    "defender": players[focal]["short_name"],
                    "type": event["event_subtype"],
                    "targeted": event["targeted"] == "True",
                    "keepers": keepers,
                }
                yield xy, role, meta
    counts["missing window end"] += sum(map(len, runs.values()))
    print(match_id, dict(counts))


def read_runs(root, ids):
    xy, roles, details = zip(
        *(sample for id_ in ids for sample in read_match(root / "matches" / str(id_)))
    )
    return np.stack(xy), np.stack(roles), details
