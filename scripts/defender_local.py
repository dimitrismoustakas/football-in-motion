"""Correct graph trajectories in the defender's direction of travel using up to three past seconds."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts import defender_forecast as baseline
from scripts.defender_transfer import ensemble, radius_at, radius_fit
from video_analyst.data.run_detection import TrackingMatch
from video_analyst.data.skillcorner import read_runs, split_matches

LAGS = np.array([0, 1, 2, 4, 8, 10, 15, 20, 30])


def path_for(f):
    return Path(f"checkpoints/motion-local-{f}.pt")


def past(match, xy, frames, focal, runner, direction):
    idx = frames[:, None] - LAGS
    keep = (idx >= 0) & (match.period[idx.clip(0)] == match.period[frames, None])
    a = xy[idx.clip(0), focal[:, None]]
    b = xy[idx.clip(0), runner[:, None]]
    ball = xy[idx.clip(0), -1]
    layers = np.stack((a, b, ball), axis=1).copy()
    layers[:, :, :, 0] *= direction[:, None, None]
    return np.where(keep[:, None, :, None], layers, np.nan).astype(np.float32)


def local_basis(h):
    axis = h[:, 0, 0] - h[:, 0, 3]
    speed = axis.norm(dim=1, keepdim=True)
    unit = torch.where(
        speed > 0.03, axis / speed.clamp_min(0.03), axis.new_tensor([1.0, 0.0])
    )
    return torch.stack((unit, torch.stack((-unit[:, 1], unit[:, 0]), 1)), 2)


def features(h, base, basis, length):
    local = (h - h[:, 0:1, 0:1]) @ basis[:, None]
    actor = local[:, :, :length]
    present = actor[..., 0].isfinite()
    # Displacements over nested windows expose changes in speed and turning.
    field = (
        (actor[:, :, 0:1] - actor[:, :, 1:])
        / h.new_tensor(LAGS[1:length])[None, None, :, None]
        * 2
    )
    acc = field[:, :, 0:1] - field[:, :, 1:]
    fields = [
        (actor[:, :, 0] / 15).flatten(1),
        field.flatten(1),
        acc.flatten(1),
        present.flatten(1),
        h[:, 0, 0] / 50,
        (base[:, [4, 9, 19]] @ basis).flatten(1) / 5,
    ]
    return torch.cat(fields, 1).nan_to_num()


class PathCorrection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, 96),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        t = torch.arange(1, 21) / 10
        knots = torch.tensor([0.0, 0.5, 1.0, 2.0])
        i = torch.searchsorted(knots[1:], t)
        w = (t - knots[i]) / (knots[i + 1] - knots[i])
        mix = torch.zeros((20, 4))
        mix.scatter_(1, i[:, None], (1 - w)[:, None])
        mix.scatter_(1, (i + 1)[:, None], w[:, None])
        self.register_buffer("mix", mix[:, 1:])

    def forward(self, x):
        return self.mix @ self.net(x).reshape(-1, 3, 2)


def encoded(h, base, length):
    views = h.new_tensor([[1, 1], [1, -1]])
    x = []
    axes = []
    for view in views:
        a = local_basis(h * view)
        x.append(features(h * view, base * view, a, length))
        axes.append(a.transpose(1, 2) * view)
    return torch.stack(x), torch.stack(axes)


def apply_snapshot(match, xy, frame, p, focal, history, base, ck):
    sign = match.direction(p, int(match.period[frame]))
    extra = past(
        match, xy, np.array([frame]), np.array([focal]), np.array([p]), np.array([sign])
    )
    b = torch.as_tensor(base, dtype=torch.float32)[None]
    if ck["blend"]:
        h = torch.from_numpy(extra)
        x, axes = encoded(h, b, ck["length"])
        q = forecast_local(ck["weights"], x, axes, b, "cpu")
        b = b + ck["blend"] * (q - b)
    radius = float(radius_at(torch.as_tensor(history)[None], b, ck)[0])
    return b[0].numpy(), radius


def forecast_local(state, x, ax, base, device):
    with torch.inference_mode():
        model = PathCorrection(x.shape[-1]).to(device).eval()
        outputs = []
        for w in state:
            model.load_state_dict(w)
            size = x.shape[1]
            corr = model(x.flatten(0, 1).to(device)).reshape(2, size, 20, 2) @ ax.to(
                device
            )
            outputs.append(corr.mean(0).cpu())
        return base + torch.stack(outputs).mean(0)


def fit_local(train, valid, seed, device):
    torch.manual_seed(seed)
    n = len(train[-1])
    x, ax, base, target = (v.to(device) for v in train)
    model = PathCorrection(x.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0014)
    epochs = 32
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    vx, va, vb, vy = (v.to(device) for v in valid)
    best = float((vb[:, -1] - vy[:, -1]).norm(dim=-1).mean())
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(n, device=device).split(256):
            side = torch.randint(2, (len(ids),), device=device)
            estimate = base[ids] + model(x[side, ids]) @ ax[side, ids]
            err = baseline.error(estimate, target[ids])
            loss = 0.45 * err.mean() + 0.55 * err[:, -1].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        with torch.no_grad():
            model.eval()
            corr = model(vx.flatten(0, 1)).reshape(2, len(vy), 20, 2) @ va
            score = float(
                (vb[:, -1] + corr.mean(0)[:, -1] - vy[:, -1]).norm(dim=-1).mean()
            )
        if score < best:
            best = score
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return state


def collect(root, mid):
    match = TrackingMatch(root, mid)
    tracks = match.positions()
    match.period = np.load(match.path("period"), mmap_mode="r")
    xy, roles, ds = read_runs(root, [mid])
    ii, jj = baseline.extra_opponent_indices(xy, roles, ds)
    ex = baseline.other_opponents(xy, roles, ds)
    d = baseline.tensors(xy, roles)
    inputs = tuple(torch.cat((a, b)) for a, b in zip(d, ex))
    si = np.r_[np.arange(len(ds)), ii]
    focal = np.array(
        [match.index[d["defender_id"]] for d in ds]
        + [match.index[ds[i]["actor_ids"][j]] for i, j in zip(ii, jj)]
    )
    frames = np.array([ds[i]["frame"] for i in si])
    runner = np.array([match.index[ds[i]["runner_id"]] for i in si])
    sign = np.array([ds[i]["direction"] for i in si])
    h = torch.from_numpy(past(match, tracks, frames, focal, runner, sign))
    return inputs, h, len(ds)


def local_records(games, predictions, ids, nearest_only, length):
    histories = []
    base = []
    target = []
    rng = np.random.default_rng(42)
    for i in ids:
        data, h, n = games[i]
        pick = np.arange(n)
        if not nearest_only:
            pick = np.r_[pick, rng.choice(np.arange(n, len(h)), n, replace=False)]
        histories.append(h[pick])
        base.append(predictions[i][pick])
        target.append(data[-1][pick])
    b = torch.cat(base)
    return (*encoded(torch.cat(histories), b, length), b, torch.cat(target))


def corrected_records(data, state, weight, device):
    base = data[2]
    if weight:
        return base + weight * (forecast_local(state, *data[:3], device) - base)
    return base


def train_local(root, device):
    ids = [i for group in split_matches(root).values() for i in group]
    games = {i: collect(root, i) for i in ids}
    rows = []
    for f in range(5):
        s = split_matches(root, f)
        ck = torch.load(baseline.checkpoint_path(True, f), weights_only=True)
        predictions = {i: ensemble(ck["graph"], g[0], device) for i, g in games.items()}
        choices = {"graph": (0, [], 0.0)}
        valid_paths = {}
        for name, length in (("one second", 6), ("three seconds", 9)):
            tr = local_records(games, predictions, s["train"], False, length)
            va = local_records(games, predictions, s["valid"], True, length)
            state = [fit_local(tr, va, seed, device) for seed in (42, 43, 44)]
            pred = forecast_local(state, *va[:3], device)
            valid_paths["graph"] = va[2]
            for w in (0.5, 1.0):
                key = f"{name} x{w}"
                choices[key] = (length, state, w)
                valid_paths[key] = va[2] + w * (pred - va[2])
        selected = min(
            valid_paths,
            key=lambda k: float(baseline.error(valid_paths[k], va[-1])[:, -1].mean()),
        )
        length, state, w = choices[selected]

        def nearest(ids):
            return tuple(
                torch.cat([games[i][0][j][: games[i][2]] for i in ids])
                for j in range(3)
            )

        selected_train = local_records(
            games, predictions, s["train"], True, length or 6
        )
        u = radius_fit(
            nearest(s["train"]),
            nearest(s["valid"]),
            corrected_records(selected_train, state, w, device),
            valid_paths[selected],
        )
        torch.save(
            {
                "length": length,
                "weights": state,
                "blend": w,
                "selection": selected,
                **u,
            },
            path_for(f),
        )
        print(
            "motion-history fold",
            f,
            selected,
            {
                k: round(float(baseline.error(v, va[-1])[:, -1].mean()), 4)
                for k, v in valid_paths.items()
            },
            flush=True,
        )
        for i in s["test"]:
            real = nearest([i])
            b = predictions[i][: games[i][2]]
            paths = {"graph": b}
            for name in ("one second", "three seconds"):
                length1, weights, _ = choices[name + " x1.0"]
                data = local_records(games, predictions, [i], True, length1)
                paths[name] = forecast_local(weights, *data[:3], device)
            if length:
                chosen = paths["three seconds" if length == 9 else "one second"]
                paths["selected"] = b + w * (chosen - b)
            else:
                paths["selected"] = b
            radius = radius_at(real[0], paths["selected"], u).numpy()
            rows.append(
                (
                    i,
                    {k: baseline.error(v, real[-1]).numpy() for k, v in paths.items()},
                    radius,
                    u["constant"],
                )
            )
    for key in rows[0][1]:
        e = np.concatenate([r[1][key] for r in rows])
        print(key, "ADE/FDE", e.mean(), e[:, -1].mean())
    e = np.concatenate([r[1]["selected"][:, -1] for r in rows])
    for key, radius in (
        ("constant", np.concatenate([np.full(len(r[2]), r[3]) for r in rows])),
        ("conditional", np.concatenate([r[2] for r in rows])),
    ):
        d = e - radius
        print(
            key,
            "coverage/radius/quantile-loss",
            np.mean(e <= radius),
            radius.mean(),
            np.maximum(0.8 * d, -0.2 * d).mean(),
        )
    gain = np.array(
        [(r[1]["graph"][:, -1] - r[1]["selected"][:, -1]).sum() for r in rows]
    )
    size = np.array([len(r[2]) for r in rows])
    draws = np.random.default_rng(42).integers(len(rows), size=(10000, len(rows)))
    print(
        "Paired match endpoint reduction interval",
        np.percentile(gain[draws].sum(1) / size[draws].sum(1), [2.5, 97.5]),
    )


def build_demo(root):
    from collections import defaultdict

    from scripts.build_tracking_review import read_demo_data, write_demo_data

    page = read_demo_data("tracking-data")
    wanted = {(d["match"], d["event"]) for d in page["samples"]}
    examples = {}
    scores = defaultdict(list)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for f in range(5):
        state = torch.load(path_for(f), weights_only=True)
        graph = torch.load(baseline.checkpoint_path(True, f), weights_only=True)[
            "graph"
        ]
        for i in split_matches(root, f)["test"]:
            xy, roles, ds = read_runs(root, [i])
            m = TrackingMatch(root, i)
            m.period = np.load(m.path("period"), mmap_mode="r")
            data = baseline.tensors(xy, roles)
            base = ensemble(graph, data, device)
            h = past(
                m,
                m.positions(),
                np.array([d["frame"] for d in ds]),
                np.array([m.index[d["defender_id"]] for d in ds]),
                np.array([m.index[d["runner_id"]] for d in ds]),
                np.array([d["direction"] for d in ds]),
            )
            if state["blend"]:
                x, ax = encoded(torch.from_numpy(h), base, state["length"])
                adj = forecast_local(state["weights"], x, ax, base, device)
                base = base + state["blend"] * (adj - base)
            radius = radius_at(data[0], base, state).numpy()
            error = baseline.error(base, data[-1]).numpy()
            for j, d in enumerate(ds):
                group = ["All runs", d["fixture"]]
                if f == 0:
                    group.append("Original four-match test")
                if not d["targeted"]:
                    group.append("Untargeted runs")
                if d["type"] == "behind":
                    group.append("Runs in behind")
                    if not d["targeted"]:
                        group.append("In behind, untargeted")
                for key in group:
                    scores[key].append(error[j])
                if (i, d["event"]) in wanted:
                    point = (base[j].numpy() + xy[j, 0, 10]).astype(float).round(3)
                    examples[f"{i}/{d['event']}"] = {
                        "path": point.tolist(),
                        "radius": float(radius[j]),
                        "fde": float(error[j, -1]),
                    }
    if len(examples) != len(wanted):
        raise ValueError("A published run was missing its held-out forecast")
    tables = {}
    for name, rows in scores.items():
        e = np.stack(rows)
        tables[name] = {
            f"{k / 10:.1f}": [
                float(e[:, :k].mean()),
                float(e[:, k - 1].mean()),
                float(np.quantile(e[:, k - 1], 0.9)),
            ]
            for k in (5, 10, 15, 20)
        }
    write_demo_data("defender-history", {"examples": examples, "scores": tables})
