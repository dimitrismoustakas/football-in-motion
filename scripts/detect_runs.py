"""Find off-ball runs from observed tracking and forecast at the first online alert."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.defender_forecast import checkpoint_path, forecast
from video_analyst.data.run_detection import STRIDE, RunMatch
from video_analyst.data.skillcorner import run_window, split_matches
from video_analyst.models.defender import DefenderForecast, velocity_path
from video_analyst.models.run_detector import HISTORY, RunDetector, losses

BUDGETS = (30, 60, 120)
ROOT_CKPT = Path("checkpoints/run-detector")


def checkpoint_dir(mined):
    return ROOT_CKPT / "mined" if mined else ROOT_CKPT


def windows_at(match, player, tick, lookahead=0):
    indices = tick[:, None] + lookahead - np.arange(HISTORY - 1, -1, -1)
    clipped = indices.clip(0, len(match.tick_period) - 1)
    valid = (indices == clipped) & (
        match.tick_period[clipped] == match.tick_period[tick, None]
    )
    return match.x[player[:, None], clipped] * valid[:, :, None]


def hard_negatives(match, score):
    """Most confident incorrect local peaks, at most one per runner per two seconds."""
    valid = match.eligible & (match.owner < 0)
    peaks = np.where(valid, score, -np.inf)
    keep = valid.copy()
    keep[:, 1:] &= peaks[:, 1:] > peaks[:, :-1]
    keep[:, :-1] &= peaks[:, :-1] >= peaks[:, 1:]
    pool = np.flatnonzero(keep)
    order = pool[np.argsort(-score.flat[pool], kind="stable")]
    blocked = np.zeros_like(valid)
    selected = []
    for flat in order:
        p, t = divmod(int(flat), valid.shape[1])
        if blocked[p, t]:
            continue
        selected.append(flat)
        blocked[p, max(0, t - 9) : t + 10] = True
        if len(selected) == 2 * len(match.runs):
            break
    return np.asarray(selected, dtype=np.int64)


def sample(match, rng, lookahead=0, hard=None):
    n = 2 * len(match.runs)
    indices = [rng.choice(match.positive, n), rng.choice(match.visible, 2 * n)]
    if hard is not None:
        indices.append(hard)
    indices.append(
        rng.choice(match.moving, 2 * n - (len(hard) if hard is not None else 0))
    )
    indices = np.concatenate(indices)
    player, tick = np.unravel_index(indices, match.eligible.shape)
    windows = windows_at(match, player, tick, lookahead)
    ids = match.owner[player, tick]
    run = np.asarray(match.runs)[ids.clip(0)]
    target = np.column_stack(
        [
            ids >= 0,
            run[:, 4],
            (STRIDE * tick - run[:, 1]) / 10,
            np.log1p(np.maximum(0, run[:, 2] - STRIDE * tick) / 10),
        ]
    )
    return windows, target.astype(np.float32)


def batches(matches, rng, device, lookahead, negatives=None):
    # Shuffle across fixtures; each match contributes examples in proportion to its run count.
    xs, ys = zip(
        *(
            sample(m, rng, lookahead, negatives[m.id] if negatives else None)
            for m in matches
        )
    )
    x = torch.from_numpy(np.concatenate(xs)).to(device).transpose(1, 2)
    y = torch.from_numpy(np.concatenate(ys)).to(device)
    return x, y


def train(train_matches, valid_matches, seed, device, lookahead=0, mine=False):
    torch.manual_seed(seed)
    model = RunDetector(train_matches[0].x.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    epochs = 24
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    vx, vy = batches(valid_matches, np.random.default_rng(2026), device, lookahead)
    rng = np.random.default_rng(seed)
    best = (float("inf"),)
    negatives = None
    for epoch in range(epochs):
        if mine and epoch in (8, 16):
            # Use only training fixtures and the current causal model. Validation retains
            # its original sampling distribution for a like-for-like epoch comparison.
            negatives = {
                m.id: hard_negatives(m, scores(m, [model.state_dict()], device)[0])
                for m in train_matches
            }
        model.train()
        x, y = batches(train_matches, rng, device, lookahead, negatives)
        for batch in torch.randperm(len(x), device=device).split(512):
            optimizer.zero_grad(set_to_none=True)
            out = model(x[batch].contiguous()).squeeze(-1)
            loss = losses(out, y[batch])
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            val = torch.cat([model(b.contiguous()).squeeze(-1) for b in vx.split(512)])
            score = losses(val, vy).item()
        if mine:
            if (epoch + 1) % 8:
                continue
            # Compare pre-mining and both mining rounds under the same event budget.
            full = [scores(m, [model.state_dict()], device)[0] for m in valid_matches]
            cutoff = choose_thresholds(valid_matches, full)[60]
            marks = [alerts(m, s, cutoff) for m, s in zip(valid_matches, full)]
            hits = sum(
                int((matches_at_alerts(m, a) >= 0).sum())
                for m, a in zip(valid_matches, marks)
            )
            key = (-hits, sum(map(len, marks)) - hits, score)
        else:
            key = (score,)
        if key < best:
            best, best_epoch = key, epoch + 1
            weights = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if (epoch + 1) % 8 == 0:
            print(f"seed {seed}, epoch {epoch + 1}, validation loss {score:.4f}")
    print(f"seed {seed}, selected epoch {best_epoch}, validation loss {best[-1]:.4f}")
    return weights


@torch.inference_mode()
def scores(match, weights, device):
    """Emit every tick using the same past-only receptive field as a single online call."""
    nets = []
    for state in weights:
        m = RunDetector(match.x.shape[-1]).to(device).eval()
        m.load_state_dict(state)
        nets.append(m)
    result = np.zeros((4, *match.eligible.shape), np.float32)
    for period in (1, 2):
        ticks = np.where(match.tick_period == period)[0]
        if not len(ticks):
            continue
        first, end = ticks[0], ticks[-1] + 1
        for start in range(first, end, 1024):
            stop = min(start + 1024, end)
            left = max(first, start - HISTORY + 1)
            x = (
                torch.from_numpy(match.x[:, left:stop].copy())
                .to(device)
                .transpose(1, 2)
            )
            x = F.pad(x, (HISTORY - 1 - (start - left), 0)).contiguous()
            outputs = []
            for net in nets:
                o = net(x)
                outputs.append(
                    torch.cat([o[:, :3].sigmoid(), o[:, 3:4].clamp(0, 3).expm1()], 1)
                )
            result[:, :, start:stop] = (
                torch.stack(outputs).mean(0).transpose(0, 1).cpu().numpy()
            )
    return result


def speed_rule(match):
    # Speed plus positive acceleration over 0.4 s and forward speed (all in m/s).
    x = match.x
    return (
        5 * x[:, :, 5]
        + 2 * np.maximum(x[:, :, 6], 0)
        + 1.25 * np.maximum(x[:, :, 3], 0)
    )


def alerts(match, score, threshold):
    """First upward crossing for each player, with a two-second refractory period."""
    above = match.eligible & (score >= threshold)
    crossing = above.copy()
    crossing[:, 1:] &= ~above[:, :-1] | (
        match.tick_period[1:] != match.tick_period[:-1]
    )
    players, ticks = np.where(crossing)
    result = []
    last = np.full(len(match.ids), -100)
    for p, t in zip(players, ticks):
        if t - last[p] >= 10 or match.tick_period[t] != match.tick_period[last[p]]:
            result.append((p, t))
            last[p] = t
    return np.asarray(result, dtype=int).reshape(-1, 2)


def matches_at_alerts(match, triggers):
    owner = match.owner[triggers[:, 0], triggers[:, 1]].copy()
    selected = np.where(owner >= 0)[0]
    _, first = np.unique(owner[selected], return_index=True)
    owner[
        selected[np.setdiff1d(np.arange(len(selected)), first, assume_unique=True)]
    ] = -1
    return owner


def choose_thresholds(matches, outputs):
    # Thresholds are picked only on the four validation fixtures of this fold.
    sample_scores = np.concatenate(
        [s[m.eligible][::20] for m, s in zip(matches, outputs)]
    )
    grid = np.r_[
        np.unique(np.quantile(sample_scores, 1 - np.geomspace(0.20, 0.00001, 100))),
        np.inf,
    ]
    minutes = sum(m.minutes for m in matches)
    choices = []
    for threshold in grid:
        hit = total = 0
        for m, score in zip(matches, outputs):
            marks = alerts(m, score, threshold)
            total += len(marks)
            hit += (matches_at_alerts(m, marks) >= 0).sum()
        choices.append((hit, -(total - hit), float(threshold)))
    return {
        k: max(row for row in choices if -row[1] * 90 / minutes <= k)[2]
        for k in BUDGETS
    }


def calibrate(valid, weights, device):
    outputs = [scores(m, weights, device) for m in valid]
    return {
        "speed": choose_thresholds(valid, [speed_rule(m) for m in valid]),
        "neural": choose_thresholds(valid, [o[0] for o in outputs]),
    }


def report(results):
    rows = {}
    for name in ("speed", "neural"):
        rows[name] = {}
        for k in BUDGETS:
            counts = Counter()
            delays = []
            for m, marks, _ in results:
                triggers = marks[name][k]
                ids = matches_at_alerts(m, triggers)
                counts.update(
                    {
                        "runs": len(m.runs),
                        "alerts": len(ids),
                        "hits": int((ids >= 0).sum()),
                        "minutes": m.minutes,
                    }
                )
                delays.extend(
                    (t * STRIDE - m.runs[i][1]) / 10
                    for (_, t), i in zip(triggers, ids)
                    if i >= 0
                )
            n, h, total = counts["runs"], counts["hits"], counts["alerts"]
            rows[name][k] = {
                "runs": n,
                "hits": h,
                "alerts": total,
                "false90": (total - h) * 90 / counts["minutes"],
                "delay": float(np.median(delays)) if delays else None,
            }
            print(
                f"{name} budget={k}: {h}/{n} recall={h / n:.4f}, {total} alerts, "
                f"precision={h / total:.4f}, false/90={(total - h) * 90 / counts['minutes']:.2f}, median delay={np.median(delays):.2f}s"
            )
    return rows


@torch.inference_mode()
def review_scores(match, marks, weights, device):
    x = (
        torch.from_numpy(windows_at(match, marks[:, 0], marks[:, 1], lookahead=10))
        .to(device)
        .transpose(1, 2)
        .contiguous()
    )
    model = RunDetector(match.x.shape[-1]).to(device).eval()
    preds = []
    for w in weights:
        model.load_state_dict(w)
        preds.append(model(x)[:, :2, 0].sigmoid())
    return torch.stack(preds).mean(0).prod(-1).cpu().numpy()


def load_fold(data, split, fold, device, match_id=None, mined=False):
    if match_id is not None and match_id not in split["test"]:
        return []
    ck = torch.load(checkpoint_dir(mined) / f"fold-{fold}.pt", weights_only=True)
    if (
        ck["test"] != split["test"]
        or ck["train"] != split["train"]
        or ck["valid"] != split["valid"]
    ):
        raise ValueError(f"Different match split for fold {fold}")
    result = []
    for i in split["test"]:
        if match_id is not None and i != match_id:
            continue
        m = data[i]
        out = scores(m, ck["models"], device)
        records = {
            name: {k: alerts(m, s, th) for k, th in ck["thresholds"][name].items()}
            for name, s in (("speed", speed_rule(m)), ("neural", out[0]))
        }
        marks = records["neural"][60]
        online = out[:, marks[:, 0], marks[:, 1]].T
        rank = review_scores(m, marks, ck["review_models"], device)
        result.append((m, records, np.column_stack((online, rank))))
    return result


def forecast_window(match, xy, player, frame):
    if (
        frame < 10
        or not (match.period[frame - 10 : frame + 1] == match.period[frame]).all()
    ):
        return None
    direction = match.direction(player, match.period[frame])
    history = [match.points(xy, t) for t in range(frame - 10, frame + 1)]
    selected = run_window(history, [], match.ids[player], match.players, direction)
    if isinstance(selected, str):
        return None
    scene, role, defender, _ = selected
    return scene[:, :11], role, defender


@torch.inference_mode()
def project_windows(match, xy, origins, weights):
    usable, out = [], {}
    for player, frame in sorted(set(origins)):
        window = forecast_window(match, xy, player, frame)
        if window is not None:
            usable.append(((player, frame), window))
    model = DefenderForecast("graph", motion=True).eval()
    for start in range(0, len(usable), 256):
        chunk = usable[start : start + 256]
        x = torch.from_numpy(np.stack([v[0] for _, v in chunk]))
        roles = torch.from_numpy(np.stack([v[1] for _, v in chunk]))
        paths = []
        for w in weights:
            model.load_state_dict(w)
            paths.append(forecast(model, x, roles))
        mean = torch.stack(paths).mean(0).numpy()
        cv = velocity_path(x, 1).numpy()
        for j, ((p, f), (_, _, defender)) in enumerate(chunk):
            direction = match.direction(p, match.period[f])
            actual = (
                xy[f + 1 : f + 21, match.index[defender]] - xy[f, match.index[defender]]
            )
            target = (
                actual * [direction, 1]
                if len(actual) == 20
                and np.isfinite(actual).all()
                and (match.period[f + 1 : f + 21] == match.period[f]).all()
                else None
            )
            out[p, f] = (defender, mean[j], cv[j], target)
    return out


def time_in_match(match, frame, offset=0.0):
    period = int(match.period[frame])
    start = match.meta["match_periods"][period - 1]["start_frame"]
    # Round once on the match clock, including when a predicted time crosses a minute.
    tenths = round((period - 1) * 27000 + frame - start + 10 * offset)
    minutes, within_minute = divmod(tenths, 600)
    return f"{minutes:02d}:{within_minute / 10:04.1f}"


def replay(match, xy, p, f, pred):
    direction = match.direction(p, match.period[f])
    flip = np.array([direction, 1])

    def observed_path(player, start, end):
        return [
            (xy[t, player] * flip).round(2).tolist()
            if 0 <= t < len(xy)
            and match.period[t] == match.period[f]
            and np.isfinite(xy[t, player]).all()
            else None
            for t in range(start, end)
        ]

    item = {}
    item["runner_history"] = observed_path(p, f - 10, f + 1)
    item["runner_future"] = observed_path(p, f + 1, f + 21)
    item["ball"] = observed_path(-1, f, f + 1)[0]
    item["context"] = [
        (xy[f, i] * flip).round(2).tolist() + [bool(match.home[i] == match.home[p])]
        for i in range(len(match.ids))
        if np.isfinite(xy[f, i]).all()
        and i != p
        and (pred is None or match.ids[i] != pred[0])
    ]
    if pred is not None:
        defender, graph, _, _ = pred
        origin = xy[f, match.index[defender]] * flip
        item.update(
            defender=match.players[defender]["short_name"],
            forecast=(origin + graph).round(2).tolist(),
            origin=origin.round(2).tolist(),
            actual=observed_path(match.index[defender], f + 1, f + 21),
            defender_history=observed_path(match.index[defender], f - 10, f + 1),
        )
    return item


def analyse_match(match, records, details, weights):
    triggers = records["neural"][60]
    owners = matches_at_alerts(match, triggers)
    alerts_pf = [(int(p), int(t * STRIDE)) for p, t in triggers]
    references = [
        (p, match.runs[i][1]) for (p, _), i in zip(alerts_pf, owners) if i >= 0
    ]
    xy = match.positions()
    paths = project_windows(match, xy, alerts_pf + references, weights)
    counts = Counter(alerts=len(triggers), matched=int((owners >= 0).sum()))
    paired, errors, ranks, online_ranks = [], [], [], []
    tags = sum(behind and not targeted for _, _, _, _, behind, targeted in match.runs)
    for j, ((p, f), idx, head) in enumerate(zip(alerts_pf, owners, details)):
        on, behind, elapsed, left, review_score = head
        phase = match.period[f]
        # Post-match retrieval uses pass possessions only after the alert and forecast are made.
        attempted = any(
            h == phase
            and pid == match.ids[p]
            and f - 10 * elapsed <= t <= f + 10 * left
            for h, t, pid in match.passes
        )
        if not attempted:
            online_ranks.append((float(on * behind), j))
            ranks.append((float(review_score), j))
        pred = paths.get((p, f))
        if pred is None:
            continue
        counts["with_history"] += 1
        defender, graph, cv, actual = pred
        if actual is not None:
            errors.append([np.linalg.norm((q - actual)[-1]) for q in (graph, cv)])
        if idx < 0:
            continue
        oracle_frame = match.runs[idx][1]
        oracle = paths.get((p, oracle_frame))
        if oracle is None:
            continue
        counts["both_origins"] += 1
        if defender != oracle[0]:
            continue
        counts["same_defender"] += 1
        if actual is not None and oracle[3] is not None:
            lag = f - oracle_frame
            paired.append(
                [
                    np.linalg.norm((graph - actual)[-1]),
                    np.linalg.norm((oracle[1] - oracle[3])[-1]),
                    np.linalg.norm((graph - actual)[19 - lag]),
                    lag / 10,
                ]
            )
    ranks.sort(reverse=True)
    online_ranks.sort(reverse=True)
    confirmed = [
        bool(i >= 0 and match.runs[i][4] and not match.runs[i][5]) for i in owners
    ]
    online_hits = [confirmed[j] for _, j in online_ranks[:10]]
    picks = []
    for score, j in ranks[:10]:
        p, f = alerts_pf[j]
        idx = owners[j]
        pred = paths.get((p, f))
        elapsed, remaining = map(float, details[j, 2:4])
        item = {
            "frame": f,
            "time": time_in_match(match, f),
            "start": time_in_match(match, f, -elapsed),
            "end": time_in_match(match, f, remaining),
            "runner": match.players[match.ids[p]]["short_name"],
            "score": score,
            "hit": confirmed[j],
            "run": bool(idx >= 0),
            "period": int(match.period[f]),
            "truth": (
                ("in behind" if match.runs[idx][4] else "other run")
                + (", targeted" if match.runs[idx][5] else ", untargeted")
            )
            if idx >= 0
            else "no matched run",
        }
        item.update(replay(match, xy, p, f, pred))
        picks.append(item)
    return {
        "id": match.id,
        "fixture": match.meta["home_team"]["short_name"]
        + " vs "
        + match.meta["away_team"]["short_name"],
        "date": match.meta["date_time"][:10],
        "pitch": [match.meta["pitch_length"], match.meta["pitch_width"]],
        "tags": tags,
        "counts": counts,
        "errors": errors,
        "paired": paired,
        "picks": picks,
        "online_hits": online_hits,
        "candidates": len(ranks),
        "candidate_hits": sum(confirmed[j] for _, j in ranks),
    }


def review_results(results, root, print_picks=False):
    data = []
    for fold in range(5):
        ids = split_matches(root, fold)["test"]
        rows = [(m, marks, head) for m, marks, head in results if m.id in ids]
        if not rows:
            continue
        ck = torch.load(checkpoint_path(True, fold), weights_only=True)
        if ck["fold"] != fold:
            raise ValueError(f"Wrong defender model for fold {fold}")
        for m, marks, head in rows:
            row = analyse_match(m, marks, head, ck["graph"])
            data.append(row)
            if print_picks:
                print(
                    row["fixture"],
                    "Highest ranked runs in behind without a pass targeting the runner in the estimated window",
                )
                for p in row["picks"]:
                    response = "Defender history incomplete"
                    if "forecast" in p:
                        x, y = p["forecast"][-1]
                        response = f"{p['defender']} at +2s ({x:.2f}, {y:.2f}) m"
                    print(
                        f"H{p['period']} {p['time']}",
                        p["runner"],
                        f"estimated run {p['start']}–{p['end']}",
                        f"score {p['score']:.3f}",
                        response,
                    )
    return data


def report_review(rows):
    counts = sum((row["counts"] for row in rows), Counter())
    errors = np.asarray([v for row in rows for v in row["errors"]])
    paired = np.asarray([v for row in rows for v in row["paired"]])
    print("Forecast availability", dict(counts))
    print(
        f"Observed endpoints at {len(errors)} alerts: graph / velocity (m)",
        errors.mean(0),
    )
    print(
        f"Same defender and both targets, n={len(paired)}: alert FDE / tagged FDE / common deadline FDE / delay",
        paired.mean(0),
    )
    tags = sum(row["tags"] for row in rows)
    # Resample whole fixtures in pairs to preserve the within-match review budget.
    draws = np.random.default_rng(42).integers(len(rows), size=(10000, len(rows)))
    ranking = {}
    for k in (3, 10):
        seen = np.array([len(row["picks"][:k]) for row in rows])
        hits = np.array([sum(p["hit"] for p in row["picks"][:k]) for row in rows])
        online = np.array([sum(row["online_hits"][:k]) for row in rows])
        gain = 100 * (hits - online)[draws].sum(1) / seen[draws].sum(1)
        interval = np.percentile(gain, [2.5, 97.5]).tolist()
        ranking[k] = {
            "reviews": int(seen.sum()),
            "hits": int(hits.sum()),
            "online": int(online.sum()),
            "gain_interval": interval,
        }
        print(
            f"Top {k} in behind, untargeted: {hits.sum()} hits in {seen.sum()} reviews, {tags} tagged runs; "
            f"onset-only ranking {online.sum()} hits; paired 95% precision gain interval {interval[0]:.1f} to {interval[1]:.1f} points"
        )
    return {
        "ranking": ranking,
        "tags": tags,
        "candidates": sum(row["candidates"] for row in rows),
        "candidate_hits": sum(row["candidate_hits"] for row in rows),
        "coverage": dict(counts),
        "paths": {"n": len(errors), "mean": errors.mean(0).tolist()},
        "paired": {"n": len(paired), "mean": paired.mean(0).tolist()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "action",
        choices=("prepare", "train", "test", "review", "context", "scout", "calibrate"),
    )
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument(
        "--mined",
        action="store_true",
        help="Use the hard-negative run detector and its review pools",
    )
    parser.add_argument(
        "--match", type=int, help="Match to review in its held-out fold"
    )
    args = parser.parse_args()
    directory = checkpoint_dir(args.mined)
    if args.action in ("scout", "context", "calibrate") and args.fold is not None:
        parser.error("context, calibration and scouting select folds by fixture")
    if args.action == "calibrate":
        from scripts.run_context import calibrate_shortlists

        if args.match is not None:
            parser.error("calibrate uses the validation fixtures of each fold")
        torch.set_num_threads(1)
        calibrate_shortlists(
            args.root, "cuda" if torch.cuda.is_available() else "cpu", args.mined
        )
        return
    if args.action == "scout":
        from scripts.run_context import scout

        if args.match is not None and not any(
            args.match in v for v in split_matches(args.root).values()
        ):
            parser.error("--match must name one of the held-out fixtures")

        torch.set_num_threads(1)
        scout(args.root, args.match, mined=args.mined)
        return
    if args.action == "context":
        from scripts.run_context import train_context

        if args.match is not None:
            parser.error("context trains on all five match folds")

        torch.set_num_threads(1)
        train_context(
            args.root, "cuda" if torch.cuda.is_available() else "cpu", args.mined
        )
        return
    if args.action == "review" and (args.match is None or args.fold is not None):
        parser.error("review needs --match and uses that fixture's held-out fold")
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ids = [i for group in split_matches(args.root).values() for i in group]
    if args.match is not None and (args.action != "review" or args.match not in ids):
        parser.error("--match selects a known fixture for review")
    if args.action == "review":
        ids = [args.match]
    matches = {
        i: RunMatch(args.root, i, read_run_labels=args.action != "review") for i in ids
    }
    if args.action == "prepare":
        for m in matches.values():
            m.prepare()
        return
    directory.mkdir(parents=True, exist_ok=True)
    for m in matches.values():
        m.open_inputs()
    results = []
    for fold in range(5) if args.fold is None else [args.fold]:
        split = split_matches(args.root, fold)
        if args.action == "train":
            print(f"Training fold {fold}")
            tm, vm = ([matches[i] for i in split[k]] for k in ("train", "valid"))
            weights = [
                train(tm, vm, seed, device, mine=args.mined) for seed in (42, 43, 44)
            ]
            review_models = [
                train(tm, vm, seed, device, lookahead=10) for seed in (42, 43, 44)
            ]
            torch.save(
                dict(
                    **split,
                    models=weights,
                    review_models=review_models,
                    thresholds=calibrate(vm, weights, device),
                ),
                directory / f"fold-{fold}.pt",
            )
        results.extend(load_fold(matches, split, fold, device, args.match, args.mined))
    if args.action != "review":
        report(results)
    rows = review_results(results, args.root, args.action == "review")
    if args.action != "review":
        report_review(rows)


if __name__ == "__main__":
    main()
