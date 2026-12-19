"""Adapt the movement graph on unlabelled tracking and estimate endpoint uncertainty."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts import defender_forecast as defender
from video_analyst.data.run_detection import TrackingMatch
from video_analyst.data.skillcorner import read_runs, split_matches
from video_analyst.models.defender import DefenderForecast


def checkpoint(fold):
    return Path(f"checkpoints/motion-transfer-{fold}.pt")


def open_play(match):
    """Sample one observed outfield runner every four seconds independently of any event."""
    xy = match.positions()
    period = np.load(match.path("period"), mmap_mode="r")
    rng = np.random.default_rng(match.id)
    data = []
    for frame in range(10, len(xy) - 20, 40):
        h = int(period[frame])
        if h not in (1, 2) or period[frame - 10] != h or period[frame + 20] != h:
            continue
        chunk = xy[frame - 10 : frame + 21]
        now = chunk[10, :-1]
        seen = np.flatnonzero(np.isfinite(now[:, 0]))
        field = seen[match.outfield[seen]]
        if not len(field):
            continue
        r = rng.choice(field)
        opponents = field[match.home[field] != match.home[r]]
        if not len(opponents):
            continue
        p = opponents[np.square(now[opponents] - now[r]).sum(-1).argmin()]
        if not np.isfinite(chunk[:11, r]).all() or not np.isfinite(chunk[:, p]).all():
            continue
        rest = seen[(seen != r) & (seen != p)]
        actors = np.r_[p, r, -1, rest]
        direction = match.direction(r, h)
        history = np.full((23, 11, 2), np.nan, np.float32)
        history[: len(actors)] = chunk[:11, actors].transpose(1, 0, 2)
        history[:, :, 0] *= direction
        role = np.zeros(23, np.int64)
        role[: len(actors)] = np.r_[0, 1, 2, 3 + (match.home[rest] == match.home[r])]
        target = (chunk[11:, p] - now[p]).copy()
        target[:, 0] *= direction
        data.append((history, role, target))
    return tuple(torch.from_numpy(np.stack(rows)) for rows in zip(*data))


def join(data, ids):
    return tuple(torch.cat([data[i][k] for i in ids]) for k in range(3))


@torch.inference_mode()
def ensemble(weights, data, device):
    m = DefenderForecast("graph", motion=True).to(device).eval()
    outputs = []
    for state in weights:
        m.load_state_dict(state)
        outputs.append(
            torch.cat(
                [
                    defender.forecast(m, a.to(device), b.to(device)).cpu()
                    for a, b in zip(data[0].split(256), data[1].split(256))
                ]
            )
        )
    return torch.stack(outputs).mean(0)


def tuned(frozen, train, pool, valid, device, seed):
    torch.manual_seed(seed)
    m = DefenderForecast("graph", motion=True).to(device)
    m.load_state_dict(frozen)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0005)
    epochs = 18
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    x, roles, y = train
    n = len(y)
    if pool is not None:
        x, roles, y = (torch.cat((a, b)) for a, b in zip(train, pool))
    views = y.new_tensor([[1, -1], [1, 1]])
    with torch.no_grad():
        encoded = [
            torch.cat(items)
            for items in zip(
                *(
                    m.features(a.to(device) * side.to(device), b.to(device))
                    for side in views
                    for a, b in zip(x.split(256), roles.split(256))
                )
            )
        ]
    y = y.to(device)
    views = views.to(device)
    m.eval()

    def val():
        with torch.no_grad():
            return (
                torch.cat(
                    [
                        (
                            defender.forecast(m, a.to(device), b.to(device))[:, -1]
                            - v[:, -1].to(device)
                        ).norm(dim=-1)
                        for a, b, v in zip(*(t.split(256) for t in valid))
                    ]
                )
                .mean()
                .item()
            )

    best = val()
    state = frozen
    for _ in range(epochs):
        m.train()
        other = (
            torch.randint(n, (n,), device=device)
            if pool is None
            else n + torch.randperm(len(y) - n, device=device)[:n]
        )
        ids = torch.cat((torch.arange(n, device=device), other))
        for batch in ids[torch.randperm(len(ids), device=device)].split(256):
            side = torch.randint(2, (len(batch),), device=device)
            rows = side * len(y) + batch
            path = m.project(*(v[rows] for v in encoded))
            loss = defender.error(path, y[batch] * views[side, None]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        m.eval()
        score = val()
        if score < best:
            best = score
            state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    return state


def uncertainty_features(history, path):
    now = history[:, :, 10]
    v = 10 * (now[:, 0] - history[:, 0, 9])
    slow = 2 * (now[:, 0] - history[:, 0, 5])
    acc = v - slow
    travel = path[:, -1]
    ball = (now[:, 2] - now[:, 0]).norm(dim=-1)
    return torch.column_stack(
        (
            v.norm(dim=-1),
            slow.norm(dim=-1),
            acc.norm(dim=-1),
            travel.norm(dim=-1),
            (travel - 2 * slow).norm(dim=-1),
            (now[:, 0] - now[:, 1]).norm(dim=-1) / 5,
            ball.nan_to_num() / 10,
            ball.isfinite(),
            now[:, :, 0].isfinite().sum(-1) / 10,
        )
    )


def scale_model(features):
    return nn.Sequential(
        nn.Linear(features, 24), nn.SiLU(), nn.Linear(24, 1), nn.Softplus()
    )


def radius_fit(train, valid, pred_tr, pred_va):
    features = uncertainty_features(train[0], pred_tr)
    residual = (pred_tr[:, -1] - train[-1][:, -1]).norm(dim=-1)
    torch.manual_seed(42)
    net = scale_model(features.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(35):
        for i in torch.randperm(len(features)).split(256):
            scale = net(features[i])[:, 0] + 0.05
            loss = (residual[i] / scale + scale.log()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        scale = net(uncertainty_features(valid[0], pred_va))[:, 0] + 0.05
        error = (pred_va[:, -1] - valid[-1][:, -1]).norm(dim=-1)
        return {
            "scale": net.state_dict(),
            "factor": float(torch.quantile(error / scale, 0.8)),
            "constant": float(torch.quantile(error, 0.8)),
        }


def radius_at(history, path, ck):
    x = uncertainty_features(history, path)
    net = scale_model(x.shape[-1])
    net.load_state_dict(ck["scale"])
    with torch.inference_mode():
        return (net(x)[:, 0] + 0.05) * ck["factor"]


def train_transfer(root, device):
    all_ids = [i for group in split_matches(root).values() for i in group]
    real, broader = {}, {}
    for i in all_ids:
        xy, role, _ = read_runs(root, [i])
        real[i] = defender.tensors(xy, role)
        broader[i] = open_play(TrackingMatch(root, i))
        print("tracking windows", i, len(real[i][0]), len(broader[i][0]), flush=True)
    records = []
    for f in range(5):
        s = split_matches(root, f)
        train, valid = [join(real, s[k]) for k in ("train", "valid")]
        pool = join(broader, s["train"])
        base = torch.load(defender.checkpoint_path(True, f), weights_only=True)["graph"]
        options = {"original": base}
        for name, extra in (("continuation", None), ("open play", pool)):
            options[name] = [
                tuned(w, train, extra, valid, device, seed)
                for seed, w in zip((42, 43, 44), base)
            ]
        options["blend"] = options["continuation"] + options["open play"]
        val_preds = {k: ensemble(v, valid, device) for k, v in options.items()}
        selected = min(
            options,
            key=lambda k: float(defender.error(val_preds[k], valid[2])[:, -1].mean()),
        )
        best = options[selected]
        u = radius_fit(train, valid, ensemble(best, train, device), val_preds[selected])
        torch.save({"graph": best, "selection": selected, **u}, checkpoint(f))
        print(
            "defender fold",
            f,
            selected,
            {
                k: round(float(defender.error(v, valid[2])[:, -1].mean()), 4)
                for k, v in val_preds.items()
            },
            flush=True,
        )
        for i in s["test"]:
            d = real[i]
            preds = {
                k: ensemble(v, d, device) for k, v in options.items() if k != "blend"
            }
            preds["blend"] = (preds["continuation"] + preds["open play"]) / 2
            preds["selected"] = preds[selected]
            e = {k: defender.error(v, d[2]).numpy() for k, v in preds.items()}
            rad = radius_at(d[0], preds["selected"], u).numpy()
            records.append((i, e, rad, np.full(len(rad), u["constant"])))
    for k in records[0][1]:
        e = np.concatenate([r[1][k] for r in records])
        print(k, "ADE/FDE", e.mean(), e[:, -1].mean())
    err = np.concatenate([r[1]["selected"][:, -1] for r in records])
    for key, j in (("constant", 3), ("conditional", 2)):
        radius = np.concatenate([r[j] for r in records])
        residual = err - radius
        print(
            key,
            "coverage, mean radius, 80% quantile loss",
            np.mean(err <= radius),
            radius.mean(),
            np.maximum(0.8 * residual, -0.2 * residual).mean(),
        )
    gain = np.array(
        [(r[1]["original"][:, -1] - r[1]["selected"][:, -1]).sum() for r in records]
    )
    counts = np.array([len(r[2]) for r in records])
    draws = np.random.default_rng(42).integers(len(counts), size=(10000, len(counts)))
    print(
        "Paired match FDE reduction interval",
        np.percentile(gain[draws].sum(1) / counts[draws].sum(1), [2.5, 97.5]),
    )
