"""Test shoulder and hip orientation on the two SkillCorner body-pose matches."""

import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import orjson
import torch

from scripts.defender_forecast import (
    extra_opponent_indices,
    fit,
    forecast,
    other_opponents,
    tensors,
)
from video_analyst.data.skillcorner import read_runs
from video_analyst.models.defender import DefenderForecast


def train_base(root, pose_ids, path):
    matches = orjson.loads((root / "matches.json").read_bytes())
    ids = sorted(m["id"] for m in matches if m["id"] not in pose_ids)
    windows = read_runs(root, ids)
    train = tensors(*windows[:2])
    extra = other_opponents(*windows)
    del windows
    print(
        f"Base graph: {len(ids)} matches, {len(train[0])} runs, {len(extra[0])} extra opponents"
    )
    weights = []
    for seed in (42, 43, 44):
        weights.append(fit(train, None, "graph", seed, extra))
        print(f"Finished seed {seed}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train_ids": ids, "graph": weights}, path)


def torso(root, match_id, details, player_key="defender_id"):
    """Mean left/right shoulder and hip axes over three past-only 0.2 s windows."""
    wanted = defaultdict(list)
    for i, d in enumerate(details):
        last = 5 * d["frame"] // 2
        for j, lag in enumerate((0, 10, 20)):
            for t in range(last - lag - 4, last - lag + 1):
                wanted[t].append((i, j))
    axes = np.zeros((len(details), 3, 2, 2))
    counts = np.zeros((len(details), 3, 2))
    archive = root / "bodypose/raw" / f"{match_id}.jsonl.zip"
    with ZipFile(archive) as z, z.open(f"{match_id}.jsonl") as stream:
        for frame, line in enumerate(stream):
            if frame not in wanted:
                continue
            row = orjson.loads(line)
            if row["frame"] != frame:
                raise ValueError(f"{match_id}: pose frame and row differ")
            poses = {
                p["player_id"]: p["joints"]
                for p in row["player_data"]
                if p["is_detected"] and p.get("joints")
            }
            for i, j in wanted[frame]:
                d = details[i]
                joints = poses.get(d[player_key])
                if not joints or row["period"] != d["period"]:
                    continue
                for k, joint in enumerate(("Shoulder", "Hip")):
                    left, right = joints.get("l" + joint), joints.get("r" + joint)
                    if left is None or right is None:
                        continue
                    lateral = np.subtract(left["xyz"][:2], right["xyz"][:2])
                    width = np.linalg.norm(lateral)
                    if width > 0 and np.isfinite(width):
                        axes[i, j, k] += (
                            np.array([lateral[1] * d["direction"], -lateral[0]]) / width
                        )
                        counts[i, j, k] += 1
    return axes / np.maximum(counts[..., None], 1), counts / 5


def pose_match(root, mid, weights):
    xy, role, details = read_runs(root, [mid])
    n = len(xy)
    i, j = extra_opponent_indices(xy, role, details)
    extra = xy[i].copy()
    extra[np.arange(len(i)), j] = xy[i, 0]
    extra[:, 0] = xy[i, j]
    xy = np.concatenate([xy, extra])
    role = np.concatenate([role, role[i]])
    details = list(details) + [
        dict(details[a], defender_id=details[a]["actor_ids"][b]) for a, b in zip(i, j)
    ]
    x, roles, y = tensors(xy, role)
    graph = DefenderForecast("graph", motion=True).eval()
    outputs = []
    with torch.inference_mode():
        for w in weights:
            graph.load_state_dict(w)
            outputs.append(
                torch.cat(
                    [
                        forecast(graph, a, b)
                        for a, b in zip(x.split(256), roles.split(256))
                    ]
                )
            )
    base = torch.stack(outputs).mean(0).numpy()
    axis, coverage = torso(root, mid, details)
    pos = xy[:, 0, :11]
    velocity = np.stack(
        [(pos[:, -1] - pos[:, -1 - lag]) * (10 / lag) for lag in (2, 5, 10)], axis=1
    )
    heading = velocity[:, 1]
    speed = np.linalg.norm(heading, axis=-1)
    forward = heading / np.maximum(speed[:, None], 1e-8)
    forward[speed < 1e-8] = (1, 0)
    basis = np.stack([forward, np.stack([-forward[:, 1], forward[:, 0]], -1)], axis=-1)
    previous_velocity = (pos[:, 5] - pos[:, 0]) * 2
    previous_speed = np.linalg.norm(previous_velocity, axis=1)
    stable = (
        (speed >= 1)
        & (previous_speed >= 1)
        & (
            (previous_velocity * forward).sum(-1)
            >= previous_speed * np.cos(np.deg2rad(15))
        )
    )

    def local(vectors):
        return vectors.reshape(len(xy), -1, 2) @ basis

    motion = local(
        np.concatenate(
            [velocity, base[:, [4, 9, 19]], (xy[:, 1, 10] - pos[:, -1])[:, None]], 1
        )
    )
    common = np.column_stack(
        [motion.reshape(len(xy), -1), speed, coverage.reshape(len(xy), -1)]
    )
    pose = local(axis).reshape(len(xy), -1)
    return {
        "id": mid,
        "fixture": details[0]["fixture"],
        "nearest": np.arange(len(xy)) < n,
        "target": y.numpy(),
        "base": base,
        "basis": basis,
        "speed": speed,
        "stable": stable,
        "usable": (coverage[:, 0] > 0).all(-1),
        "period": np.array([d["period"] for d in details]),
        "features": {
            "xy": common,
            "pose": np.column_stack([common, pose, pose * speed[:, None]]),
        },
        "residual": local(y.numpy() - base).reshape(len(xy), -1),
    }


def standardize(x, test):
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1
    return (x - center) / scale, (test - center) / scale


def corrected_path(dest, correction):
    return dest["base"] + correction.reshape(-1, 20, 2) @ dest["basis"].transpose(
        0, 2, 1
    )


def adapted(source, train, dest, key, penalty):
    design, test = standardize(source["features"][key][train], dest["features"][key])
    y = source["residual"][train]
    shift = y.mean(0)
    weights = np.linalg.solve(
        design.T @ design + penalty * np.eye(design.shape[1]), design.T @ (y - shift)
    )
    return corrected_path(dest, test @ weights + shift)


def transfer(source, dest, key, all_opponents):
    train = source["usable"] if all_opponents else source["usable"] & source["nearest"]

    def half_score(penalty):
        errors = []
        for p in (1, 2):
            mask = source["nearest"] & train & (source["period"] == p)
            pred = adapted(
                source, train & (source["period"] != p), source, key, penalty
            )
            errors.extend(np.linalg.norm((pred - source["target"])[mask, -1], axis=-1))
        return np.mean(errors)

    penalty = min((10.0, 100.0, 1000.0), key=half_score)
    print(
        f"{key}, {int(train.sum())} source examples, ridge penalty chosen on source halves: {penalty:g}"
    )
    return adapted(source, train, dest, key, penalty)


def fit_mlp(source, train, key, test_features, seed, epochs, endpoint_curve):
    x, test = standardize(source["features"][key][train], test_features)
    # Identical width and initialization. The position control has zeros in the joint channels.
    padding = (0, source["features"]["pose"].shape[1] - x.shape[1])
    x = torch.nn.functional.pad(torch.as_tensor(x, dtype=torch.float32), padding)
    test = torch.nn.functional.pad(torch.as_tensor(test, dtype=torch.float32), padding)
    target = torch.as_tensor(source["residual"][train], dtype=torch.float32)
    shift = target.mean(0)
    target = target - shift
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, target.shape[1]),
    )
    torch.nn.init.zeros_(model[-1].weight)
    torch.nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    curve = []
    for epoch in range(epochs + 1):
        if endpoint_curve or epoch == epochs:
            with torch.no_grad():
                pred = model(test) + shift
                if endpoint_curve:
                    curve.append(pred[:, -2:].numpy())
                else:
                    return pred.numpy()
        if epoch < epochs:
            for batch in torch.randperm(len(x)).split(128):
                optimizer.zero_grad(set_to_none=True)
                torch.nn.functional.mse_loss(model(x[batch]), target[batch]).backward()
                optimizer.step()
    return np.stack(curve)


def nonlinear_transfer(source, dest, key):
    train = source["usable"]
    seeds = (42, 43, 44)
    errors = np.zeros(61)
    for half in (1, 2):
        valid = train & source["nearest"] & (source["period"] == half)
        other_half = train & (source["period"] != half)
        curves = [
            fit_mlp(
                source, other_half, key, source["features"][key][valid], seed, 60, True
            )
            for seed in seeds
        ]
        errors += np.linalg.norm(
            np.mean(curves, 0) - source["residual"][valid, -2:], axis=-1
        ).sum(1)
    epoch = int(errors.argmin())
    print(
        f"{key} MLP, {train.sum()} source windows, epoch {epoch} chosen on source halves"
    )
    corrections = [
        fit_mlp(source, train, key, dest["features"][key], seed, epoch, False)
        for seed in seeds
    ]
    return corrected_path(dest, np.mean(corrections, 0))


def compare(root, pose_ids, checkpoint):
    base = torch.load(checkpoint, weights_only=True)
    assert len(base["train_ids"]) == 18 and not set(base["train_ids"]).intersection(
        pose_ids
    )
    data = [pose_match(root, mid, base["graph"]) for mid in pose_ids]
    results = []
    for source, dest in (data, data[::-1]):
        mask = dest["usable"] & dest["nearest"]
        pred = {"frozen": dest["base"]}
        for all_opponents in (False, True):
            for key in ("xy", "pose"):
                name = key + ("_all" if all_opponents else "")
                pred[name] = transfer(source, dest, key, all_opponents)
        for key in ("xy", "pose"):
            pred[key + "_mlp"] = nonlinear_transfer(source, dest, key)
        end = dest["target"][:, -1]
        movement = (end[:, None] @ dest["basis"])[:, 0]
        turns = (
            (dest["speed"] >= 1)
            & (np.linalg.norm(end, axis=1) >= 1)
            & (np.abs(np.arctan2(movement[:, 1], movement[:, 0])) >= np.pi / 4)
        )
        mid = dest["id"]
        row = {
            "id": mid,
            "fixture": dest["fixture"],
            "source": source["fixture"],
            "source_nearest": int((source["nearest"] & source["usable"]).sum()),
            "source_all": int(source["usable"].sum()),
            "eligible": int(dest["nearest"].sum()),
            "groups": {},
        }
        print(
            f"Test {mid}: recent shoulders and hips on {mask.sum()}/{row['eligible']} eligible runs"
        )
        for label, subset in (
            ("visible pose", mask),
            ("turns >=45 degrees", mask & turns),
            ("turns from steady heading", mask & turns & dest["stable"]),
        ):
            scores = {}
            for name, path in pred.items():
                delta = (path - dest["target"])[subset]
                e = np.linalg.norm(delta, axis=-1)
                lateral = (delta @ dest["basis"][subset])[:, -1, 1]
                scores[name] = {
                    "path": float(e.mean()),
                    "one": float(e[:, 9].mean()),
                    "two": float(e[:, -1].mean()),
                    "lateral": float(abs(lateral).mean()),
                }
                if label != "visible pose":
                    predicted_side = np.sign(
                        (path[subset, -1:] @ dest["basis"][subset])[:, 0, 1]
                    )
                    scores[name]["side_hits"] = int(
                        (predicted_side == np.sign(movement[subset, 1])).sum()
                    )
                print(f"{mid} {label} {name} n={len(e)}", scores[name])
            row["groups"][label] = {"n": int(subset.sum()), "scores": scores}
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("train", "compare", "passing"))
    args = parser.parse_args()
    if args.action == "passing":
        from scripts.pass_pose import compare_pass_pose

        torch.set_num_threads(1)
        compare_pass_pose(args.root)
        return
    torch.set_num_threads(1)
    manifest = orjson.loads((args.root / "bodypose/MANIFEST.json").read_bytes())
    pose_ids = list(map(int, manifest["matches"]))
    checkpoint = Path("checkpoints/pose-base.pt")
    if args.action == "train":
        train_base(args.root, pose_ids, checkpoint)
    else:
        compare(args.root, pose_ids, checkpoint)


if __name__ == "__main__":
    main()
