"""Train the pass reader's minute-of-tracking extension on the original match folds."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from scripts import pass_receivers as receiver
from video_analyst.data.pass_receivers import read_pass_game
from video_analyst.data.skillcorner import split_matches
from video_analyst.models.receiver_history import (
    HistoryRanker,
    history_inputs,
    recent_options,
)

DIRECTORY = Path("checkpoints/pass-receivers")


def pack(rows, device):
    features, priors, labels = zip(*rows)
    return (
        pad_sequence([torch.from_numpy(a) for a in features], batch_first=True).to(
            device
        ),
        pad_sequence([torch.from_numpy(a) for a in priors], batch_first=True).to(
            device
        ),
        torch.as_tensor(labels, device=device),
    )


def fit(train, valid, seed):
    torch.manual_seed(seed)
    x, p, y = train
    net = HistoryRanker(x.shape[-1]).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    epochs = 36
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = float("inf")
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(x), device=x.device).split(256):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x[i], p[i]), y[i]).backward()
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            loss = F.cross_entropy(net(*valid[:2]), valid[-1]).item()
        if loss < best:
            best = loss
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return state


@torch.inference_mode()
def distribution(data, weights, blend=1.0):
    x, prior = data[:2]
    net = HistoryRanker(x.shape[-1]).to(x.device).eval()
    preds = []
    for state in weights:
        net.load_state_dict(state)
        preds.append(net(x, prior).softmax(-1))
    return (blend * torch.stack(preds).mean(0) + (1 - blend) * prior).cpu().numpy()


def samples(game, scenes, prior):
    group = []
    for i, (row, scene) in enumerate(zip(game.rows, scenes)):
        names = scene[0]
        target = np.flatnonzero(names == row[2])
        group.append(
            (
                *history_inputs(scene, game.context[i], prior[i], len(row[3])),
                int(target[0]) if len(target) else len(names),
            )
        )
    return group


def stats(score, ids, y):
    order = np.argsort(-score[: len(ids)], kind="stable")
    prob = float(score[y])
    return np.array(
        [int(y in order[:1]), int(y in order[:3]), -np.log(max(prob, 1e-10))]
    )


def snapshot(match, xy, frame, passer, context, base, n_visible, fold, device):
    scene = recent_options(match, xy, frame, passer)
    sample = (*history_inputs(scene, context, base, n_visible), 0)
    ck = torch.load(
        DIRECTORY / f"history-{fold}.pt", map_location="cpu", weights_only=True
    )
    probs = distribution(pack([sample], device), ck["weights"], ck["blend"])[0]
    return scene, probs


def build_demo(root, device):
    from scripts.build_tracking_review import write_demo_data

    gallery = {}
    report = {}
    for f in range(5):
        ck = torch.load(
            DIRECTORY / f"fold-{f}.pt", map_location="cpu", weights_only=True
        )
        hc = torch.load(
            DIRECTORY / f"history-{f}.pt", map_location="cpu", weights_only=True
        )
        for i in split_matches(root, f)["test"]:
            g = read_pass_game(root, i)
            xy = g.match.positions()
            scenes = [recent_options(g.match, xy, r[0], r[1]) for r in g.rows]
            prior = receiver.selected_probabilities(ck, receiver.tensors([g], device))
            samples_i = samples(g, scenes, prior)
            q = distribution(pack(samples_i, device), hc["weights"], hc["blend"])
            ordered = sorted(
                range(len(g.rows)), key=lambda j: (g.rows[j][0], g.rows[j][6])
            )
            picks = {ordered[(2 * k + 1) * len(ordered) // 10] for k in range(5)}
            clips = {}
            for j, (r, scene) in enumerate(zip(g.rows, scenes)):
                frame, _, _, visible, d, outcome, *_ = r
                players, _, age = scene
                y = samples_i[j][-1]
                metric = stats(q[j], players, y)
                for subset in (
                    "all",
                    outcome,
                    "on screen" if g.labels[j] < 10 else "off screen",
                ):
                    report[subset] = report.get(subset, np.zeros(4)) + np.r_[1, metric]
                if j not in picks:
                    continue
                missed = []
                for p, delay in zip(players[len(visible) :], age[len(visible) :]):
                    person = g.match.players[g.match.ids[p]]
                    loc = xy[frame - delay, p] * [d, 1]
                    missed.append(
                        {
                            "id": g.match.ids[p],
                            "name": person["short_name"],
                            "number": person["number"],
                            "age": int(delay),
                            "last": loc.round(2).tolist(),
                        }
                    )
                clips[frame] = {
                    "remembered": missed,
                    "probs": q[j, : len(players) + 1].astype(float).round(6).tolist(),
                }
            gallery[i] = clips
    write_demo_data(
        "pass-history",
        {"games": gallery, "cohorts": {k: v.tolist() for k, v in report.items()}},
    )


def train_history(root, device):
    split = split_matches(root)
    ids = [i for group in split.values() for i in group]
    games = {i: read_pass_game(root, i) for i in ids}
    scenes = {}
    for i, g in games.items():
        xy = g.match.positions()
        scenes[i] = [recent_options(g.match, xy, row[0], row[1]) for row in g.rows]
    results = []
    for f in range(5):
        ck = torch.load(
            DIRECTORY / f"fold-{f}.pt", map_location="cpu", weights_only=True
        )
        s = split_matches(root, f)
        prepared = {}
        for i, g in games.items():
            prior = receiver.selected_probabilities(ck, receiver.tensors([g], device))
            prepared[i] = samples(g, scenes[i], prior)
        train, valid = [
            pack([v for i in s[key] for v in prepared[i]], device)
            for key in ("train", "valid")
        ]
        weights = [fit(train, valid, seed) for seed in (42, 43, 44)]
        learned = distribution(valid, weights)
        p = valid[1].cpu().numpy()
        y = valid[2].cpu().numpy()
        blend = min(
            (0.0, 0.5, 1.0),
            key=lambda w: (
                -np.log(
                    ((1 - w) * p + w * learned)[np.arange(len(y)), y].clip(1e-10)
                ).mean()
            ),
        )
        torch.save({"weights": weights, "blend": blend}, DIRECTORY / f"history-{f}.pt")
        print("history fold", f, "validation-selected weight", blend, flush=True)
        for i in s["test"]:
            data = pack(prepared[i], device)
            prior = data[1].cpu().numpy()
            probs = distribution(data, weights, blend)
            stats_match = []
            for j, (row, scene) in enumerate(zip(games[i].rows, scenes[i])):
                target = prepared[i][j][-1]
                n = len(row[3])
                baseline = np.r_[prior[j, :n], prior[j, n:].sum()]
                base_hits = stats(baseline, row[3], min(target, n))
                stats_match.append(
                    [
                        base_hits,
                        stats(prior[j], scene[0], target),
                        stats(probs[j], scene[0], target),
                    ]
                )
            item = np.array(stats_match)
            is_missing = games[i].labels == 10
            results.append((i, item, is_missing))
    summarize(results)


def summarize(results):
    a = np.concatenate([r[1] for r in results])
    missing = np.concatenate([r[2] for r in results])
    for key, sel in (
        ("all", np.ones(len(a), bool)),
        ("visible", ~missing),
        ("absent", missing),
    ):
        print(
            key,
            sel.sum(),
            "rows: freeze, uniform history, learned history; columns: top1 top3 NLL",
        )
        print(a[sel].mean(0))
    diffs = np.array([(r[1][:, 2, :2] - r[1][:, 0, :2]).sum(0) for r in results])
    ns = np.array([len(r[1]) for r in results])
    draws = np.random.default_rng(42).integers(len(ns), size=(10000, len(ns)))
    print(
        "Paired match top1/top3 percentage point intervals",
        np.percentile(
            100 * diffs[draws].sum(1) / ns[draws].sum(1)[:, None], [2.5, 97.5], axis=0
        ),
    )
