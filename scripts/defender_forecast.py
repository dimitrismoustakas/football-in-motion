"""Forecast the nearest detected outfield opponent at the start of an off-ball run."""

import argparse
from pathlib import Path

import numpy as np
import torch

from video_analyst.data.skillcorner import read_runs, split_matches
from video_analyst.models.defender import DefenderForecast, velocity_path


def tensors(xy, role):
    history = torch.from_numpy(xy[:, :, :11].copy())
    target = torch.from_numpy(xy[:, 0, 11:] - xy[:, 0, 10:11])
    return history, torch.from_numpy(role), target


def error(path, target):
    return (path - target).norm(dim=-1)


def extra_opponent_indices(xy, role, details):
    eligible = (role == 3) & np.isfinite(xy).all(axis=(2, 3))
    for i, d in enumerate(details):
        eligible[i, d["keepers"]] = False
    return np.nonzero(eligible)


def other_opponents(xy, role, details):
    """Change the focal player within training windows, never in evaluation."""
    i, j = extra_opponent_indices(xy, role, details)
    # Swap the histories. Slot 0 is still focal and slot j is a defending teammate.
    x = xy[i, :, :11].copy()
    x[np.arange(len(i)), j] = x[:, 0]
    x[:, 0] = xy[i, j, :11]
    y = xy[i, j, 11:] - xy[i, j, 10:11]
    return torch.from_numpy(x), torch.from_numpy(role[i]), torch.from_numpy(y)


def fit(train, valid, context, seed, extra=None):
    torch.manual_seed(seed)
    model = DefenderForecast(context, motion=extra is not None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
    best_fde = float("inf")
    x, role, y = train
    n = len(y)
    if extra is not None:
        x, role, y = [torch.cat([a, b]) for a, b in zip(train, extra)]
    # Both pitch reflections have fixed inputs across all 60 epochs.
    views = x.new_tensor([[1, -1], [1, 1]])
    features = [
        torch.cat(parts)
        for parts in zip(
            *(
                model.features(a * view, b)
                for view in views
                for a, b in zip(x.split(512), role.split(512))
            )
        )
    ]
    for epoch in range(60):
        model.train()
        indices = torch.arange(n)
        if extra is not None:
            indices = torch.cat([indices, n + torch.randperm(len(y) - n)[:n]])
        for batch in indices[torch.randperm(len(indices))].split(128):
            side = torch.randint(2, (len(batch),))
            rows = side * len(y) + batch
            path = model.project(*(v[rows] for v in features))
            loss = error(path, y[batch] * views[side, None]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        if valid is None:
            continue
        model.eval()
        with torch.no_grad():
            fde = error(forecast(model, *valid[:2]), valid[2])[:, -1].mean().item()
        if fde < best_fde:
            best_fde, best_epoch = fde, epoch + 1
            weights = {k: v.clone() for k, v in model.state_dict().items()}
    if valid is None:
        return model.state_dict()
    print(f"{context} seed {seed}, epoch {best_epoch}, valid FDE {best_fde:.3f} m")
    return weights


def forecast(model, history, role):
    path = model(history, role)
    if model.motion:
        flip = history.new_tensor([1, -1])
        path = (path + model(history * flip, role) * flip) / 2
    return path


@torch.inference_mode()
def predict(checkpoint, history, role, target=None):
    paths = {
        "1s velocity": velocity_path(history, 10),
        "tuned velocity": velocity_path(history, checkpoint["lag"]),
    }
    for name in (
        ("self", "pair", "graph") if checkpoint.get("motion") else ("self", "graph")
    ):
        model = DefenderForecast(name, motion=checkpoint.get("motion", False)).eval()
        outputs = []
        for weights in checkpoint[name]:
            model.load_state_dict(weights)
            outputs.append(forecast(model, history, role))
        if target is not None:
            print(
                name,
                "individual FDE (m)",
                *(f"{error(p, target)[:, -1].mean():.3f}" for p in outputs),
            )
        paths[name] = torch.stack(outputs).mean(0)
    return paths


def groups(details):
    match = np.array([d["match"] for d in details])
    behind = np.array([d["type"] == "behind" for d in details])
    untargeted = np.array([not d["targeted"] for d in details])
    return {
        "all": np.ones(len(details), bool),
        "untargeted": untargeted,
        "behind": behind,
        "behind, untargeted": behind & untargeted,
        **{str(g): match == g for g in np.unique(match)},
    }


def report(paths, target, details):
    errors = {k: error(v, target).numpy() for k, v in paths.items()}
    print("Group             Runs     ADE/FDE in metres  |  " + "  |  ".join(paths))
    for name, mask in groups(details).items():
        values = "  |  ".join(
            f"{v[mask].mean():.3f}/{v[mask, -1].mean():.3f}" for v in errors.values()
        )
        print(f"{name:20} {mask.sum():5}    {values}")


def checkpoint_path(motion, fold):
    family = "motion" if motion else "defender"
    suffix = f"-{fold}" if fold else ""
    return Path(f"checkpoints/{family}{suffix}.pt")


def held_out(root, fold):
    xy, role, details = read_runs(root, split_matches(root, fold)["test"])
    data = tensors(xy, role)
    paths = {}
    for motion in (False, True):
        checkpoint = torch.load(checkpoint_path(motion, fold), weights_only=True)
        if fold != checkpoint.get("fold", 0):
            raise ValueError("Checkpoint and evaluation folds differ")
        pred = predict(checkpoint, *data)
        if motion:
            paths.update(pred)
        else:
            paths["original self"], paths["original graph"] = (
                pred["self"],
                pred["graph"],
            )
    return xy, role, details, data[2], paths


def compare_folds(root, shared=False):
    folds = [held_out(root, i) for i in range(5)]
    details = [d for f in folds for d in f[2]]
    target = torch.cat([f[3] for f in folds])
    paths = {k: torch.cat([f[4][k] for f in folds]) for k in folds[0][4]}
    report(paths, target, details)
    if shared:
        from scripts.pass_clock import load_extension
        from scripts.shared_tracking import defender_scores

        device = "cuda" if torch.cuda.is_available() else "cpu"
        rows = []
        for f, (_, _, ds, y, _) in enumerate(folds):
            models = load_extension("shared", f, split_matches(root, f), device)
            rows.append(defender_scores(models, root, ds, y, device))
        shared_scores = torch.cat(rows).mean(0)
        graph = error(paths["graph"][:, 4::5], target[:, 4::5])
        print(
            "Graph at half-second steps, ADE/FDE",
            float(graph.mean()),
            float(graph[:, -1].mean()),
        )
        print("Shared at half-second steps, ADE/FDE/path NLL", *shared_scores.tolist())
    print("Endpoint mean and 90th percentile in metres at 0.5, 1, 1.5 and 2 seconds")
    for name in ("self", "pair", "graph"):
        e = error(paths[name], target).numpy()[:, 4::5]
        print(
            name,
            *(
                f"{m:.3f}/{q:.3f}"
                for m, q in zip(e.mean(0), np.quantile(e, 0.9, axis=0))
            ),
        )
    # Resample whole matches, preserving all paired predictions in each draw.
    matches = np.array([d["match"] for d in details])
    ids = np.unique(matches)
    draws = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
    for base in ("self", "pair", "original graph"):
        gain = (error(paths[base], target) - error(paths["graph"], target))[
            :, -1
        ].numpy()
        for group in ("all", "behind, untargeted"):
            mask = groups(details)[group]
            samples = [gain[mask & (matches == i)] for i in ids]
            sums = np.array([v.sum() for v in samples])
            size = np.array([v.size for v in samples])
            reduced = sums[draws].sum(1) / size[draws].sum(1)
            lo, hi = np.percentile(reduced, [2.5, 97.5])
            print(
                f"{group} vs {base}, endpoint reduction {gain[mask].mean():.3f} m, "
                f"95% paired match bootstrap [{lo:.3f}, {hi:.3f}], improved {(sums > 0).sum()}/{len(ids)}"
            )
    return folds


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="SkillCorner opendata/data directory")
    cli.add_argument(
        "action", choices=("train", "valid", "test", "compare", "transfer", "history")
    )
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument(
        "--motion", action="store_true", help="Use motion features and extra opponents"
    )
    cli.add_argument("--fold", type=int, choices=range(5), default=0)
    cli.add_argument(
        "--shared",
        action="store_true",
        help="Compare the joint model on identical defender windows",
    )
    args = cli.parse_args()
    if args.shared and args.action != "compare":
        cli.error("--shared applies to compare")
    if args.action == "history":
        from scripts.defender_local import train_local

        torch.set_num_threads(1)
        train_local(args.root, "cuda" if torch.cuda.is_available() else "cpu")
        return
    if args.action == "transfer":
        from scripts.defender_transfer import train_transfer

        torch.set_num_threads(1)
        train_transfer(args.root, "cuda" if torch.cuda.is_available() else "cpu")
        return
    torch.set_num_threads(1)
    if args.action == "compare":
        compare_folds(args.root, args.shared)
        return
    splits = split_matches(args.root, args.fold)
    path = args.checkpoint or checkpoint_path(args.motion, args.fold)
    name = "valid" if args.action == "train" else args.action
    xy, role, details = read_runs(args.root, splits[name])
    data = tensors(xy, role)
    if args.action == "train":
        windows = read_runs(args.root, splits["train"])
        train = tensors(*windows[:2])
        extra = other_opponents(*windows) if args.motion else None
        if extra is not None:
            print(f"{len(extra[0])} extra opponent trajectories")
        del windows
        print(f"{len(train[0])} training runs, {len(details)} validation runs")
        lag = min(
            range(1, 11),
            key=lambda k: error(velocity_path(data[0], k), data[2])[:, -1].mean(),
        )
        checkpoint = {"lag": lag, "motion": args.motion, "fold": args.fold}
        for variant in ("self", "pair", "graph") if args.motion else ("self", "graph"):
            checkpoint[variant] = [
                fit(train, data, variant, seed, extra) for seed in (42, 43, 44)
            ]
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
    else:
        checkpoint = torch.load(path, weights_only=True)
        if args.fold != checkpoint.get("fold", 0):
            raise ValueError("Checkpoint and evaluation folds differ")
    print(f"{name}, tuned velocity window {checkpoint['lag'] / 10:.1f} s")
    report(predict(checkpoint, *data), data[2], details)


if __name__ == "__main__":
    main()
