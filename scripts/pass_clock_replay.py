"""Export two fixed match-clock passages per fixture for the offline pass forecast replay."""

import numpy as np

from video_analyst.data.pass_clock import MEMORY_FRAMES


def demo_game(bank, game, row):
    match = game.match
    meta = match.meta
    players = [
        {"name": p["short_name"], "number": p["number"], "home": bool(match.home[j])}
        for j, p in enumerate(match.players.values())
    ]
    xy = match.positions()
    prediction = row["pred"]["selected"]
    passages = []
    for half, info in enumerate(meta["match_periods"], 1):
        # The same two match-clock moments for every fixture, regardless of pass activity.
        start = int(np.searchsorted(game.frames, info["start_frame"] + 9000))
        half_start = int(game.frames[np.flatnonzero(game.half == half)[0]])
        steps = []
        for i in range(start, start + 60):
            frame = int(game.frames[i])
            points = xy[frame]
            observed = np.flatnonzero(np.isfinite(points[:-1, 0]))
            ball = (
                points[-1].astype(float).round(1).tolist()
                if np.isfinite(points[-1, 0])
                else None
            )
            pairs = []
            for pair, prob in zip(
                prediction["pairs"][i], prediction["conf"][i], strict=True
            ):
                if pair >= 0:
                    source, target = divmod(int(pair), bank.width)
                    pairs.append([source, target, float(f"{prob:.5g}")])
            remembered = []
            earliest = max(half_start, frame - MEMORY_FRAMES)
            for j in sorted(
                {player for s, t, _ in pairs for player in (s, t)} - set(observed)
            ):
                seen = np.flatnonzero(np.isfinite(xy[earliest : frame + 1, j, 0]))
                last = earliest + int(seen[-1])
                remembered.append(
                    [j, *xy[last, j].astype(float).round(1).tolist(), frame - last]
                )
            _, source, target, _, release, _ = row["y"][i]
            steps.append(
                {
                    "players": [
                        [int(j), *points[j].astype(float).round(1).tolist()]
                        for j in observed
                    ],
                    "ball": ball,
                    "remembered": remembered,
                    "time": prediction["time"][i].astype(float).round(5).tolist(),
                    "pairs": pairs,
                    "actual": [int(release - frame), int(source), int(target)]
                    if release >= 0
                    else None,
                }
            )
        clock = int((half - 1) * 27000 + game.frames[start] - info["start_frame"])
        passages.append(
            {
                "half": half,
                "homeDirection": int(match.sides[half]),
                "clock": clock,
                "startFrame": int(game.frames[start]),
                "steps": steps,
            }
        )
    return {
        "id": match.id,
        "home": meta["home_team"]["short_name"],
        "away": meta["away_team"]["short_name"],
        "pitch": [meta["pitch_length"], meta["pitch_width"]],
        "players": players,
        "passages": passages,
    }
