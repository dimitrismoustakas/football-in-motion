"""Cross the two pose fixtures to test whether a passer's orientation predicts the receiver."""

import numpy as np
import orjson
import torch
from torch.nn import functional as F

from scripts import pass_receivers as receiver
from scripts import receiver_history as history
from scripts.pose_forecast import torso
from video_analyst.data.pass_receivers import read_pass_game
from video_analyst.data.skillcorner import split_matches
from video_analyst.models.receiver_history import recent_options


def pose_design(game):
    m = game.match
    xy = m.positions()
    details = [
        {"frame": f, "period": int(m.period[f]), "passer_id": m.ids[p], "direction": d}
        for f, p, _, _, d, *_ in game.rows
    ]
    # The scanner seeks only the five 25 Hz joint frames ending at each requested lag.
    axes, coverage = torso(
        m.directory.parent.parent, m.id, details, player_key="passer_id"
    )
    scenes = []
    design = []
    for i, (f, p, target, visible, d, *_) in enumerate(game.rows):
        scene = recent_options(m, xy, f, p)
        scenes.append(scene)
        players, _, age = scene
        point = xy[f - age, players]
        delta = (point - xy[f, p]) * [d, 1]
        dist = np.linalg.norm(delta, axis=1)
        unit = delta / np.maximum(dist[:, None], 0.1)
        v = (xy[f, p] - xy[max(0, f - 5), p]) * [d, 1]
        v = np.nan_to_num(v) if m.period[max(0, f - 5)] == m.period[f] else np.zeros(2)
        speed = np.linalg.norm(v) * 2
        vel = unit @ v / max(np.linalg.norm(v), 0.1)
        angles = unit @ axes[i].reshape(-1, 2).T
        common = np.column_stack(
            (
                age == 0,
                np.log1p(age / 10) / 4,
                dist / 25,
                unit[:, 0],
                vel,
                vel * speed / 5,
            )
        )
        body = np.column_stack((angles, angles * (age[:, None] == 0)))
        a = np.pad(common, ((0, 1), (0, 1)))
        a[-1, -1] = 1
        b = np.pad(body, ((0, 1), (0, 0)))
        design.append(np.column_stack((a, b)).astype(np.float32))
    return scenes, design, (coverage[:, 0] > 0).all(-1)


def correction(x, p, y, rows, penalty):
    w = torch.zeros(x.shape[-1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=45, line_search_fn="strong_wolfe")
    prior = p.clamp_min(1e-10).log().masked_fill(p == 0, -1e4)

    def loss():
        opt.zero_grad()
        v = (
            F.cross_entropy((prior[rows] + x[rows] @ w), y[rows])
            + penalty * w.square().sum()
        )
        v.backward()
        return v

    opt.step(loss)
    return w.detach()


def source_penalty(u, p, y, keep, half):
    def score(reg):
        total = 0.0
        for h in (1, 2):
            train = keep & (half != h)
            val = keep & (half == h)
            w = correction(u, p, y, train, reg)
            logits = (p[val].clamp_min(1e-10).log() + u[val] @ w).masked_fill(
                p[val] == 0, -1e4
            )
            total += float(F.cross_entropy(logits, y[val], reduction="sum"))
        return total

    return min((0.001, 0.01, 0.1, 1.0), key=score)


def compare_pass_pose(root, demo=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = list(
        map(
            int, orjson.loads((root / "bodypose/MANIFEST.json").read_bytes())["matches"]
        )
    )
    games = {i: read_pass_game(root, i) for i in ids}
    geo = {i: pose_design(g) for i, g in games.items()}
    gallery = {}
    for dest in ids:
        src = next(i for i in ids if i != dest)
        fold = next(f for f in range(5) if dest in split_matches(root, f)["test"])
        ck = torch.load(history.DIRECTORY / f"fold-{fold}.pt", weights_only=True)
        hc = torch.load(history.DIRECTORY / f"history-{fold}.pt", weights_only=True)
        data = {}
        for i in (src, dest):
            g = games[i]
            scenes, design, _ = geo[i]
            raw = receiver.selected_probabilities(ck, receiver.tensors([g], device))
            samples = history.samples(g, scenes, raw)
            pred = history.distribution(
                history.pack(samples, device), hc["weights"], hc["blend"]
            )
            data[i] = history.pack(
                [
                    (xx, pr[: len(xx)].copy(), s[-1])
                    for xx, pr, s in zip(design, pred, samples)
                ],
                "cpu",
            )
        x, p, y = data[src]
        a, q, z = data[dest]
        half = np.array([games[src].match.period[r[0]] for r in games[src].rows])
        keep = geo[src][2]
        tested = geo[dest][2]
        results = {"minute of tracking": q}
        for name, n in (("position", 7), ("position and pose", x.shape[-1])):
            u = x[:, :, :n]
            penalty = source_penalty(u, p, y, keep, half)
            w = correction(u, p, y, keep, penalty)
            results[name] = (
                (q.clamp_min(1e-10).log() + a[:, :, :n] @ w)
                .masked_fill(q == 0, -1e4)
                .softmax(-1)
            )
        for k, b in results.items():
            n = len(games[dest].rows)
            stats = np.array(
                [
                    history.stats(b[j].numpy(), geo[dest][0][j][0], int(z[j]))
                    for j in np.flatnonzero(tested)
                ]
            )
            print(
                dest,
                k,
                "coverage",
                len(stats),
                n,
                "top1,top3,nll",
                stats.mean(0),
                flush=True,
            )
        if demo:
            g = games[dest]
            ordered = sorted(
                range(len(g.rows)), key=lambda j: (g.rows[j][0], g.rows[j][6])
            )
            picks = [ordered[(2 * k + 1) * len(ordered) // 10] for k in range(5)]
            gallery[dest] = {
                g.rows[j][0]: results["position and pose"][
                    j, : len(geo[dest][0][j][0]) + 1
                ]
                .numpy()
                .astype(float)
                .round(6)
                .tolist()
                for j in picks
                if tested[j]
            }
    if demo:
        from scripts.build_tracking_review import write_demo_data

        write_demo_data("pass-pose", gallery)
