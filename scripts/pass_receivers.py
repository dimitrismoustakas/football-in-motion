"""Read the next pass half a second before release on held-out SkillCorner matches."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.build_tracking_review import write_demo_data
from scripts.detect_runs import time_in_match
from video_analyst.data.pass_receivers import UNSEEN, pass_scene, read_pass_game
from video_analyst.data.run_detection import TrackingMatch
from video_analyst.data.skillcorner import split_matches
from video_analyst.models.pass_receiver import ReceiverRanker

VARIANTS = ("linear", "attack", "defence", "graph")
CHECKPOINTS = Path("checkpoints/pass-receivers")


def tensors(games, device):
    return tuple(
        torch.as_tensor(np.concatenate([getattr(g, key) for g in games]), device=device)
        for key in ("tokens", "context", "n_visible", "edges", "labels")
    )


def fit(variant, train, valid, seed):
    torch.manual_seed(seed)
    device = train[0].device
    model = ReceiverRanker(variant, train[0].shape[-1], train[1].shape[-1]).to(device)
    if variant == "linear":
        optimizer = torch.optim.LBFGS(
            model.parameters(), max_iter=90, line_search_fn="strong_wolfe"
        )

        def objective():
            optimizer.zero_grad()
            loss = F.cross_entropy(model(*train[:3]), train[-1])
            loss = loss + 0.0005 * sum(
                p.square().sum() for p in (model.choice.weight, model.unseen.weight)
            )
            loss.backward()
            return loss

        optimizer.step(objective)
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    epochs = 36
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best = float("inf")
    n_inputs = 4 if variant == "graph" else 3
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(train[-1]), device=device).split(256):
            optimizer.zero_grad(set_to_none=True)
            out = model(*(v[idx] for v in train[:n_inputs]))
            F.cross_entropy(out, train[-1][idx]).backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            loss = F.cross_entropy(model(*valid[:n_inputs]), valid[-1]).item()
        if loss < best:
            best, best_epoch = loss, epoch + 1
            weights = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
    print(
        f"{variant} seed {seed}, selected epoch {best_epoch}, validation log loss {best:.4f}",
        flush=True,
    )
    return weights


@torch.inference_mode()
def probabilities(variant, weights, data):
    model = (
        ReceiverRanker(variant, data[0].shape[-1], data[1].shape[-1])
        .to(data[0].device)
        .eval()
    )
    result = []
    for state in weights:
        model.load_state_dict(state)
        result.append(model(*data[: 4 if variant == "graph" else 3]).softmax(1))
    return torch.stack(result).mean(0).cpu().numpy()


def graph_weight(ck, valid):
    a = probabilities("defence", ck["defence"], valid)
    b = probabilities("graph", ck["graph"], valid)
    target = valid[-1].cpu().numpy()

    def nll(w):
        prob = (1 - w) * a + w * b
        return -np.log(prob[np.arange(len(target)), target].clip(1e-12)).mean()

    weight = min((0.0, 0.5, 1.0), key=nll)
    print(
        f"Validation log loss: geometry {nll(0):.4f}, blend {nll(0.5):.4f}, attention {nll(1):.4f}; attention weight {weight}",
        flush=True,
    )
    return weight


def selected_probabilities(ck, data):
    weight = ck["graph_weight"]
    if weight == 0:
        return probabilities("defence", ck["defence"], data)
    if weight == 1:
        return probabilities("graph", ck["graph"], data)
    return (1 - weight) * probabilities(
        "defence", ck["defence"], data
    ) + weight * probabilities("graph", ck["graph"], data)


def score_game(game, ck, device):
    batch = tensors([game], device)
    probs = {name: probabilities(name, ck[name], batch) for name in VARIANTS}
    w = ck["graph_weight"]
    probs["selected"] = (1 - w) * probs["defence"] + w * probs["graph"]
    distance = game.tokens[:, :, 2].copy()
    distance[np.arange(UNSEEN)[None] >= game.n_visible[:, None]] = np.inf
    orders = {"nearest": np.argsort(distance, axis=1)}
    orders.update(
        {
            name: np.argsort(-values[:, :UNSEEN], axis=1, kind="stable")
            for name, values in probs.items()
        }
    )
    return {"game": game, "probs": probs, "orders": orders, "graph_weight": w}


def timing_check(row, ck, device):
    game = row["game"]
    m = game.match
    xy = m.positions()
    pitch = [m.meta["pitch_length"], m.meta["pitch_width"]]
    endpoints = {10: [], 1: []}
    ids = []
    for i, (f, p, target, _, direction, _, _, start) in enumerate(game.rows):
        release = f + 5
        if release - 10 < start:
            continue
        early = pass_scene(xy, m.period, release - 10, p, m.home, direction, pitch)
        late = pass_scene(xy, m.period, release - 1, p, m.home, direction, pitch)
        if early is None or late is None:
            continue
        ids.append(i)
        for horizon, (players, tokens, carrier, edges) in ((10, early), (1, late)):
            found = np.flatnonzero(players == target)
            endpoints[horizon].append(
                (
                    tokens,
                    carrier,
                    len(players),
                    edges,
                    int(found[0]) if len(found) else UNSEEN,
                )
            )
    outputs = {}
    for horizon in (10, 5, 1):
        if horizon == 5:
            labels = game.labels[ids]
            order = row["orders"]["selected"][ids]
        else:
            x, c, s, edges, labels = (np.stack(col) for col in zip(*endpoints[horizon]))
            data = tuple(
                torch.as_tensor(col, device=device) for col in (x, c, s, edges)
            )
            prob = selected_probabilities(ck, data)
            order = np.argsort(-prob[:, :UNSEEN], axis=1)
        outputs[horizon] = np.column_stack(
            (
                labels != UNSEEN,
                order[:, 0] == labels,
                (order[:, :3] == labels[:, None]).any(1),
            )
        )
    return outputs


def summarize(rows, subset=None):
    labels = np.concatenate([r["game"].labels for r in rows])
    # Each unseen target is a miss for every named-player ranking.
    keep = np.ones(len(labels), bool) if subset is None else subset
    labels = labels[keep]
    stats = {}
    for name in ("nearest", *VARIANTS, "selected"):
        order = np.concatenate([r["orders"][name] for r in rows])[keep]
        first = order[:, 0] == labels
        third = (order[:, :3] == labels[:, None]).any(1)
        s = {"first": int(first.sum()), "three": int(third.sum())}
        if name != "nearest":
            prob = np.concatenate([r["probs"][name] for r in rows])[keep]
            s["nll"] = float(
                -np.log(prob[np.arange(len(labels)), labels].clip(1e-12)).mean()
            )
            s["outside_brier"] = float(
                np.mean((prob[:, UNSEEN] - (labels == UNSEEN)) ** 2)
            )
            s["with_outside"] = int((prob.argmax(1) == labels).sum())
        stats[name] = s
    return {"n": len(labels), "visible": int((labels != UNSEEN).sum()), "models": stats}


def report(rows):
    counts = sum((r["game"].counts for r in rows), Counter())
    outcome = np.array([v[5] for r in rows for v in r["game"].rows])
    sets = {
        "All passes": summarize(rows),
        "Completed": summarize(rows, outcome == "successful"),
        "Unsuccessful": summarize(rows, outcome == "unsuccessful"),
        "Offside": summarize(rows, outcome == "offside"),
    }
    print("Cohort", dict(counts))
    for label, group in sets.items():
        print(label, "passes", group["n"], "target observed", group["visible"])
        for name, s in group["models"].items():
            print(
                f"  {name} top 1 {s['first'] / group['n']:.3%}, top 3 {s['three'] / group['n']:.3%}",
                s,
            )
    per_game = [summarize([r]) for r in rows]
    draws = np.random.default_rng(42).integers(len(rows), size=(10000, len(rows)))
    ns = np.array([g["n"] for g in per_game])
    diff = np.array(
        [
            g["models"]["defence"]["first"] - g["models"]["attack"]["first"]
            for g in per_game
        ]
    )
    interval = np.percentile(
        100 * diff[draws].sum(1) / ns[draws].sum(1), [2.5, 97.5]
    ).tolist()
    print(
        f"Defender context, named top-1 gain {100 * diff.sum() / ns.sum():.2f} points, paired match 95% interval {interval}"
    )
    labels = np.concatenate([r["game"].labels for r in rows])
    named = np.concatenate([r["probs"]["selected"][:, :UNSEEN] for r in rows])
    confidence = named.max(1)
    certain = confidence >= 0.5
    high = {
        "n": int(certain.sum()),
        "correct": int((named[certain].argmax(1) == labels[certain]).sum()),
        "mean": float(confidence[certain].mean()),
    }
    print("Named prediction at 50% or above", high)
    timing = {h: np.concatenate([r["timing"][h] for r in rows]) for h in (10, 5, 1)}
    same = np.logical_and.reduce([v[:, 0] for v in timing.values()])
    times = {}
    for h, matrix in timing.items():
        times[h] = {
            "n": len(matrix),
            "visible": int(matrix[:, 0].sum()),
            "first": int(matrix[:, 1].sum()),
            "three": int(matrix[:, 2].sum()),
            "visible_at_all": int(same.sum()),
            "first_always_visible": int(matrix[same, 1].sum()),
        }
        print(f"Matched passes, {h / 10:.1f} s to release", times[h])
    return {
        "subsets": sets,
        "counts": dict(counts),
        "gain_interval": interval,
        "high": high,
        "timing": times,
    }


def observed_track(pos, j):
    return [pt.round(2).tolist() if np.isfinite(pt).all() else None for pt in pos[:, j]]


def match_replays(row):
    game = row["game"]
    match = game.match
    xy = match.positions()
    meta = match.meta
    # One play from the middle of each chronological fifth, independent of prediction and outcome.
    ordered = sorted(
        range(len(game.rows)), key=lambda i: (game.rows[i][0], game.rows[i][6])
    )
    clips = []
    for k in range(5):
        i = ordered[(2 * k + 1) * len(ordered) // 10]
        f, p, target, candidates, direction, outcome, event, _ = game.rows[i]
        frames = np.arange(f, min(f + 16, len(xy)))
        pos = np.asarray(xy[frames], np.float64) * [direction, 1]
        pos[match.period[frames] != match.period[f]] = np.nan
        actors = []
        for j in np.flatnonzero(np.isfinite(pos[:, :-1, 0]).any(0)):
            player = match.players[match.ids[j]]
            actors.append(
                {
                    "id": match.ids[j],
                    "name": player["short_name"],
                    "number": player["number"],
                    "attacks": bool(match.home[j] == match.home[p]),
                    "track": observed_track(pos, j),
                }
            )
        geometry = []
        for token in game.tokens[i, : len(candidates)]:
            geometry.append(
                [
                    round(float(token[2] * 25), 1),
                    round(float(token[17] * 12), 1) if token[-1] else None,
                    round(float(token[21] * 8), 1) if token[-1] else None,
                ]
            )
        probs = {}
        for name in (*VARIANTS, "selected"):
            values = row["probs"][name][i]
            probs[name] = (
                np.r_[values[: len(candidates)], values[UNSEEN]]
                .astype(float)
                .round(5)
                .tolist()
            )
        clips.append(
            {
                "event": event,
                "frame": f,
                "period": int(match.period[f]),
                "time": time_in_match(match, f),
                "carrier": match.ids[p],
                "target": match.ids[target],
                "target_name": match.players[match.ids[target]]["short_name"],
                "options": [match.ids[j] for j in candidates],
                "actors": actors,
                "ball": observed_track(pos, -1),
                "geometry": geometry,
                "probabilities": probs,
                "outcome": outcome,
            }
        )
    return {
        "id": match.id,
        "graph_weight": row["graph_weight"],
        "fixture": meta["home_team"]["short_name"]
        + " vs "
        + meta["away_team"]["short_name"],
        "date": meta["date_time"][:10],
        "pitch": [meta["pitch_length"], meta["pitch_width"]],
        "clips": clips,
    }


def update_demo(rows, summary):
    games = sorted((match_replays(r) for r in rows), key=lambda g: g["date"])
    write_demo_data("pass-data", {"summary": summary, "games": games})


def predict_frame(root, mid, frame, passer_id, device, history=False, shared=False):
    fold = next((f for f in range(5) if mid in split_matches(root, f)["test"]), None)
    if fold is None:
        raise ValueError(f"Fixture {mid} has no held-out checkpoint")
    match = TrackingMatch(root, mid)
    xy = match.positions()
    match.period = np.load(match.path("period"), mmap_mode="r")
    if not 0 <= frame < len(xy) or match.period[frame] not in (1, 2):
        raise ValueError(f"Frame {frame} is outside the two playing periods")
    p = match.index[passer_id]
    scene = pass_scene(
        xy,
        match.period,
        frame,
        p,
        match.home,
        match.direction(p, int(match.period[frame])),
        (match.meta["pitch_length"], match.meta["pitch_width"]),
    )
    if scene is None:
        print(f"Ball carrier {passer_id} was unobserved at frame {frame}.")
        return
    if shared:
        from scripts.pass_clock import load_extension
        from scripts.shared_tracking import known_receiver
        from video_analyst.data.pass_clock import snapshot
        from video_analyst.models.receiver_history import recent_options

        models = load_extension("shared", fold, split_matches(root, fold), device)
        inputs = tuple(v.to(device) for v in snapshot(match, frame))
        q = (
            known_receiver(models, inputs, torch.tensor([p], device=device))[0]
            .cpu()
            .numpy()
        )
        names, _, age = recent_options(match, xy, frame, p)
        probs = np.r_[q[names], q[-1]]
        history = True
    else:
        names, tokens, context, edges = scene
        data = tuple(
            torch.as_tensor(v, device=device).unsqueeze(0)
            for v in (tokens, context, len(names), edges)
        )
        ck = torch.load(
            CHECKPOINTS / f"fold-{fold}.pt", weights_only=True, map_location="cpu"
        )
        probs = selected_probabilities(ck, data)[0]
        if history:
            from scripts.receiver_history import snapshot

            scene, probs = snapshot(
                match, xy, frame, p, context, probs, len(names), fold, device
            )
            names, _, age = scene
    options = [
        (float(probs[j]), match.players[match.ids[n]]["short_name"], match.ids[n])
        for j, n in enumerate(names)
    ]
    if history and probs[-1] > 0:
        options.append((float(probs[-1]), "Outside one-minute history", None))
    elif not history and len(names) < UNSEEN:
        options.append((float(probs[-1]), "Unobserved teammate", None))
    print(
        f"H{match.period[frame]} {time_in_match(match, frame)} · {match.players[passer_id]['short_name']} · frame {frame}"
    )
    for probability, name, pid in sorted(options, key=lambda o: -o[0]):
        detail = f" ({pid})" if pid is not None else ""
        if history and pid is not None:
            ticks = int(age[np.flatnonzero(names == match.index[pid])[0]])
            if ticks:
                detail += f" · last seen {ticks / 10:.1f} s ago"
        print(f"{probability:6.1%}  {name}" + detail)
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "action", choices=("train", "test", "demo", "predict", "history")
    )
    parser.add_argument("--match", type=int)
    parser.add_argument(
        "--shared",
        action="store_true",
        help="Use the shared clock conditioned on the known passer",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="Include teammates seen in the preceding minute in predict or demo",
    )
    parser.add_argument(
        "--frame", type=int, help="Observed 10 Hz frame at which to rank the options"
    )
    parser.add_argument(
        "--passer", type=int, help="Roster ID of the observed ball carrier"
    )
    args = parser.parse_args()
    if args.shared and (args.history or args.action not in ("test", "predict")):
        parser.error("--shared applies to test or predict, separately from --history")
    if args.history and args.action not in ("predict", "demo"):
        parser.error("--history selects historical candidates for predict or demo")
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snapshot = (args.match, args.frame, args.passer)
    if args.action == "predict":
        if None in snapshot:
            parser.error("predict requires --match, --frame and --passer")
        predict_frame(
            args.root, *snapshot, device, history=args.history, shared=args.shared
        )
        return
    if any(v is not None for v in snapshot):
        parser.error("--match, --frame and --passer select a snapshot for predict")
    if args.action == "history":
        from scripts.receiver_history import train_history

        train_history(args.root, device)
        return
    ids = [i for v in split_matches(args.root).values() for i in v]
    games = {i: read_pass_game(args.root, i) for i in ids}
    if args.shared:
        from scripts.pass_clock import load_extension
        from scripts.shared_tracking import receiver_scores

        results = []
        for f in range(5):
            split = split_matches(args.root, f)
            models = load_extension("shared", f, split, device)
            results.extend(
                receiver_scores(models, games[i], device) for i in split["test"]
            )
        stats = np.concatenate(results)
        print("Shared pass reader: n, top1, top3, receiver log loss")
        for label, rows in (("all", stats), ("off-screen", stats[stats[:, 3] == 0])):
            print(label, len(rows), *rows[:, :3].mean(0))
        return
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in range(5):
        split = split_matches(args.root, f)
        path = CHECKPOINTS / f"fold-{f}.pt"
        if args.action == "train":
            train, valid = (
                tensors([games[i] for i in split[k]], device)
                for k in ("train", "valid")
            )
            ck = {"split": split}
            print(f"Training fold {f} on {len(train[-1])} passes", flush=True)
            for name in VARIANTS:
                ck[name] = [
                    fit(name, train, valid, seed)
                    for seed in ((42,) if name == "linear" else (42, 43, 44))
                ]
            ck["graph_weight"] = graph_weight(ck, valid)
            torch.save(ck, path)
        else:
            ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["split"] != split:
            raise ValueError(f"Different match split in {path}")
        for i in split["test"]:
            row = score_game(games[i], ck, device)
            row["timing"] = timing_check(row, ck, device)
            rows.append(row)
    summary = report(rows)
    if args.action == "demo":
        update_demo(rows, summary)
        if args.history:
            from scripts.receiver_history import build_demo

            build_demo(args.root, device)


if __name__ == "__main__":
    main()
