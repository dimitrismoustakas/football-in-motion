"""Use observed ball proximity for causal alerts and train a ranker on actual alerts."""

import numpy as np
import torch
from torch.nn import functional as F

from scripts import detect_runs as runs
from video_analyst.data.run_detection import STRIDE, RunMatch
from video_analyst.data.skillcorner import split_matches


def context_path(fold, mined=False):
    return runs.checkpoint_dir(mined) / f"context-{fold}.pt"


def ball_context(m):
    # The nearest measured player on each side supplies a continuous proximity signal.
    x = m.x
    d = np.where(x[:, :, 13] > 0, x[:, :, 12] * 25, np.inf)
    close = np.stack([d[m.home == team].min(0) for team in (False, True)], axis=-1)
    measured = np.isfinite(close)
    close = np.minimum(close, 30)
    strength = np.exp(-close / 3) * measured
    evidence = strength[:, 1] - strength[:, 0]
    from scipy.signal import lfilter

    smooth = np.zeros((len(evidence), 2), np.float32)
    age = np.full(len(evidence), 10, np.float32)
    touch = np.zeros_like(age)
    for half in (1, 2):
        section = np.flatnonzero(m.tick_period == half)
        for j, seconds in enumerate((1.0, 4.0)):
            decay = np.exp(-0.2 / seconds)
            smooth[section, j] = lfilter([1 - decay], [1, -decay], evidence[section])
        near = close[section].min(1) <= 3
        last = np.maximum.accumulate(np.where(near, np.arange(len(section)), -100000))
        known = last >= 0
        age[section] = np.minimum((np.arange(len(section)) - last) / 5, 10)
        touch[section[known]] = evidence[section[last[known]]]
    return np.column_stack((close / 15, measured, smooth, age / 10, touch)).astype(
        np.float32
    )


def log_odds(p):
    p = np.asarray(p).clip(0.0001, 0.9999)
    return np.log(p / (1 - p))


def context_rows(m, ctx, p, t):
    side = m.home[p].astype(int)
    sign = 2 * side - 1
    return np.column_stack(
        (
            ctx[t, side],
            ctx[t, 1 - side],
            ctx[t, 2 + side],
            ctx[t, 3 - side],
            ctx[t, 4] * sign,
            ctx[t, 5] * sign,
            ctx[t, 6],
            ctx[t, 7] * sign,
            m.x[p, t, 5],
            m.x[p, t, 10],
            m.x[p, t, 12],
            m.x[p, t, 13],
        )
    ).astype(np.float32)


def alert_design(m, ctx, out, p, t):
    odds = log_odds(out[0, p, t])
    cov = context_rows(m, ctx, p, t)
    x = np.column_stack((odds / 4, cov, cov[:, 4] * odds / 4, cov[:, 5] * odds / 4))
    return np.c_[x, np.ones(len(x), np.float32)].astype(np.float32), odds


def fit_logistic(features, prior, target):
    x, p, y = (
        torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
        for v in (features, prior, target)
    )
    w = torch.zeros(x.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        loss = (
            F.binary_cross_entropy_with_logits(p + x @ w, y)
            + 0.002 * w[:-1].square().sum()
        )
        loss.backward()
        return loss

    opt.step(objective)
    return w.detach()


def probability(x, bias, w):
    return torch.sigmoid(torch.from_numpy(bias) + torch.from_numpy(x) @ w).numpy()


def online(m, out, ctx, weights):
    p, t = np.where(m.eligible)
    score = np.zeros(m.eligible.shape, np.float32)
    for lo in range(0, len(p), 32768):
        a, b = p[lo : lo + 32768], t[lo : lo + 32768]
        features, prior = alert_design(m, ctx, out, a, b)
        score[a, b] = probability(features, prior, weights)
    return score


def review_design(m, out, ctx, marks, ck, device):
    p, t = marks.T
    offline = runs.review_scores(m, marks, ck["review_models"], device)
    h = out[:, p, t].T
    keep = np.fromiter(
        (
            not any(
                half == m.tick_period[b]
                and pid == m.ids[a]
                and b * STRIDE - 10 * age <= f <= b * STRIDE + 10 * left
                for half, f, pid in m.passes
            )
            for a, b, (_, _, age, left) in zip(p, t, h)
        ),
        bool,
        count=len(p),
    )
    features = [
        log_odds(offline) / 4,
        log_odds(h[:, 0]) / 4,
        log_odds(h[:, 1]) / 4,
        h[:, 2],
        h[:, 3] / 4,
    ]
    for lag in (0, 5, 10):
        j = np.minimum(t + lag, len(m.tick_period) - 1)
        same = (t + lag == j) & (m.tick_period[t] == m.tick_period[j])
        features.extend((context_rows(m, ctx, p, j) * same[:, None]).T)
        features.extend(m.x[p, j][:, [3, 5, 6, 21, 23, 24]].T * same)
    x = np.column_stack(features + [np.ones(len(t))]).astype(np.float32)
    owner = runs.matches_at_alerts(m, marks)
    truth = np.array([i >= 0 and m.runs[i][4] and not m.runs[i][5] for i in owner])
    return {
        "marks": marks,
        "head": h,
        "keep": keep,
        "truth": truth,
        "x": x,
        "prior": log_odds(offline),
        "old": offline,
    }


def ordered(row, weights):
    scores = (
        row["old"] if weights is None else probability(row["x"], row["prior"], weights)
    )
    ix = np.flatnonzero(row["keep"])
    return ix[np.argsort(-scores[ix], kind="stable")], scores


def hits(row, weights):
    ids, _ = ordered(row, weights)
    return np.array([row["truth"][ids[:k]].sum() for k in (3, 10)])


def alert_counts(m, score, threshold):
    marks = runs.alerts(m, score, threshold)
    hit = int((runs.matches_at_alerts(m, marks) >= 0).sum())
    return np.array([hit, len(marks) - hit])


def read_match(root, i, ck, device, labels=True):
    m = RunMatch(root, i, read_run_labels=labels)
    m.open_inputs()
    return m, runs.scores(m, ck["models"], device), ball_context(m)


def review_counts(m, out, ctx, detector, corrected, thresholds, weights, device):
    """Keep the live alert budget separate from the post-match review budget."""
    counts = {}
    for use_context in (False, True):
        signal = corrected if use_context else out[0]
        cutoffs = thresholds if use_context else detector["thresholds"]["neural"]
        for budget in (60, 120):
            marks = runs.alerts(m, signal, cutoffs[budget])
            row = review_design(m, out, ctx, marks, detector, device)
            for learned in (False, True):
                counts[use_context, budget, learned] = hits(
                    row, weights if learned else None
                )
    return counts


def train_context(root, device, mined=False):
    all_counts = []
    all_review = []
    for f in range(5):
        ck = torch.load(runs.checkpoint_dir(mined) / f"fold-{f}.pt", weights_only=True)
        s = split_matches(root, f)
        if any(s[k] != ck[k] for k in s):
            raise ValueError(f"Different match split for fold {f}")
        ax, ap, ay, rx, rp, ry = [], [], [], [], [], []
        for i in s["train"]:
            m, out, ctx = read_match(root, i, ck, device)
            rnd = np.random.default_rng(i)
            neg = np.flatnonzero(m.eligible & (m.owner < 0))
            ids = np.r_[m.positive, rnd.choice(neg, 4 * len(m.positive), replace=False)]
            p, t = np.unravel_index(ids, m.eligible.shape)
            x, prior = alert_design(m, ctx, out, p, t)
            ax.append(x)
            ap.append(prior)
            ay.append(m.owner[p, t] >= 0)
            marks = runs.alerts(m, out[0], ck["thresholds"]["neural"][120])
            r = review_design(m, out, ctx, marks, ck, device)
            b = r["keep"]
            rx.append(r["x"][b])
            rp.append(r["prior"][b])
            ry.append(r["truth"][b])
        aw = fit_logistic(*[np.concatenate(v) for v in (ax, ap, ay)])
        rw = fit_logistic(*[np.concatenate(v) for v in (rx, rp, ry)])
        valid = [read_match(root, i, ck, device) for i in s["valid"]]
        context = [online(m, o, c, aw) for m, o, c in valid]
        th = runs.choose_thresholds([v[0] for v in valid], context)
        base = ck["thresholds"]["neural"]
        use = {}
        for k in runs.BUDGETS:
            a = sum(alert_counts(m, o[0], base[k]) for m, o, c in valid)
            b = sum(alert_counts(m, p, th[k]) for (m, o, c), p in zip(valid, context))
            use[k] = bool((b[0], -b[1]) > (a[0], -a[1]))
        val_hits = {}
        for (m, o, c), prob in zip(valid, context):
            for key, count in review_counts(m, o, c, ck, prob, th, rw, device).items():
                val_hits[key] = val_hits.get(key, 0) + count
        strategy = max(val_hits, key=lambda mode: tuple(val_hits[mode][::-1]))
        torch.save(
            {
                "alert": aw,
                "review": rw,
                "thresholds": th,
                "context": use,
                "context_pool": strategy[0],
                "budget": strategy[1],
                "rerank": strategy[2],
            },
            context_path(f, mined),
        )
        print(
            "run fold",
            f,
            "context by budget",
            use,
            "validation shortlist hits top3/top10",
            val_hits,
            "selected",
            strategy,
            flush=True,
        )
        del valid, context
        for i in s["test"]:
            m, o, c = read_match(root, i, ck, device)
            prob = online(m, o, c, aw)
            counts = {}
            for k in runs.BUDGETS:
                a = alert_counts(m, o[0], base[k])
                b = alert_counts(m, prob, th[k])
                counts[k] = np.stack((a, b, b if use[k] else a))
            all_counts.append((counts, m.minutes, len(m.runs)))
            reviews = review_counts(m, o, c, ck, prob, th, rw, device)
            all_review.append(
                [
                    reviews[False, 60, False],
                    reviews[False, 120, False],
                    reviews[False, 120, True],
                    reviews[True, 120, True],
                    reviews[strategy],
                ]
            )
    for k in runs.BUDGETS:
        totals = sum(r[0][k] for r in all_counts)
        print(
            k,
            "incumbent, context, selected: hits, false, false/90",
            totals.tolist(),
            (totals[:, 1] * 90 / sum(r[1] for r in all_counts)).tolist(),
        )
    reviews = np.array(all_review)
    print(
        "shortlist top3/top10, old60, old120, adapted120, context120, validation choice",
        reviews.sum(0).tolist(),
    )
    counts = reviews[:, -1] - reviews[:, 0]
    draws = np.random.default_rng(42).integers(len(counts), size=(10000, len(counts)))
    print(
        "paired match shortlist gain pp",
        np.percentile(100 * counts[draws].mean(1) / [3, 10], [2.5, 97.5], axis=0),
    )


def shortlist_forecasts(m, out, ctx, detector, ranker, graph, local, device):
    from scripts.defender_local import apply_snapshot

    if ranker.get("context_pool", False):
        signal = online(m, out, ctx, ranker["alert"])
        threshold = ranker["thresholds"][ranker["budget"]]
    else:
        signal = out[0]
        threshold = detector["thresholds"]["neural"][ranker["budget"]]
    marks = runs.alerts(m, signal, threshold)
    row = review_design(m, out, ctx, marks, detector, device)
    order, scores = ordered(row, ranker["review"] if ranker["rerank"] else None)
    xy = m.positions()
    origins = [(int(marks[j, 0]), int(marks[j, 1] * STRIDE)) for j in order[:10]]
    paths = runs.project_windows(m, xy, origins, graph)
    forecasts = []
    for j, (player, frame) in zip(order[:10], origins):
        prediction = paths.get((player, frame))
        radius = errors = None
        if prediction is not None:
            defender, base, velocity, target = prediction
            history = runs.forecast_window(m, xy, player, frame)[0]
            revised, radius = apply_snapshot(
                m, xy, frame, player, m.index[defender], history, base, local
            )
            prediction = defender, revised, velocity, target
            if target is not None:
                errors = (
                    float(np.linalg.norm(base[-1] - target[-1])),
                    float(np.linalg.norm(revised[-1] - target[-1])),
                )
        forecasts.append((j, player, frame, prediction, radius, errors))
    return marks, row, scores, forecasts


def calibrate_shortlists(root, device, mined=False):
    from scripts.defender_forecast import checkpoint_path
    from scripts.defender_local import path_for

    for fold in range(5):
        detector = torch.load(
            runs.checkpoint_dir(mined) / f"fold-{fold}.pt", weights_only=True
        )
        ranker = torch.load(context_path(fold, mined), weights_only=True)
        graph = torch.load(checkpoint_path(True, fold), weights_only=True)["graph"]
        local = torch.load(path_for(fold), weights_only=True)
        observed = []
        for mid in split_matches(root, fold)["valid"]:
            m, out, ctx = read_match(root, mid, detector, device, labels=False)
            forecasts = shortlist_forecasts(
                m, out, ctx, detector, ranker, graph, local, device
            )[-1]
            observed.extend(
                (errors[1], radius)
                for _, _, _, _, radius, errors in forecasts
                if errors is not None
            )
        error, radius = np.asarray(observed).T
        order = int(np.ceil(0.8 * (len(error) + 1))) - 1
        ranker["radius_factor"] = float(np.sort(error / radius)[order])
        ranker["constant_radius"] = float(np.sort(error)[order])
        torch.save(ranker, context_path(fold, mined))
        print(
            "shortlist calibration fold",
            fold,
            len(error),
            "validation endpoints, radius multiplier",
            ranker["radius_factor"],
            flush=True,
        )


def scout(root, mid=None, demo=False, mined=False):
    from scripts.build_tracking_review import write_demo_data
    from scripts.defender_forecast import checkpoint_path
    from scripts.defender_local import path_for

    device = "cuda" if torch.cuda.is_available() else "cpu"
    games = {}
    total = {k: np.zeros(2, dtype=int) for k in runs.BUDGETS}
    minutes = 0.0
    endpoints = []
    for f in range(5):
        test = split_matches(root, f)["test"]
        if mid is not None and mid not in test:
            continue
        ck = torch.load(runs.checkpoint_dir(mined) / f"fold-{f}.pt", weights_only=True)
        cx = torch.load(context_path(f, mined), weights_only=True)
        graph = torch.load(checkpoint_path(True, f), weights_only=True)["graph"]
        local = torch.load(path_for(f), weights_only=True)
        for i in [mid] if mid is not None else test:
            m, o, c = read_match(root, i, ck, device, labels=demo)
            if demo:
                context = online(m, o, c, cx["alert"])
                for k in runs.BUDGETS:
                    prob, th = (
                        (context, cx["thresholds"][k])
                        if cx["context"][k]
                        else (o[0], ck["thresholds"]["neural"][k])
                    )
                    total[k] += alert_counts(m, prob, th)
                minutes += m.minutes
            marks, row, score, forecasts = shortlist_forecasts(
                m, o, c, ck, cx, graph, local, device
            )
            items = []
            xy = m.positions()
            owners = runs.matches_at_alerts(m, marks)
            for j, p, frame, pred, raw_radius, errors in forecasts:
                rad = (
                    raw_radius * cx["radius_factor"] if raw_radius is not None else None
                )
                if demo and errors is not None:
                    endpoints.append((*errors, raw_radius, rad, cx["constant_radius"]))
                age, left = row["head"][j, 2:]
                item = {
                    "frame": frame,
                    "period": int(m.period[frame]),
                    "time": runs.time_in_match(m, frame),
                    "start": runs.time_in_match(m, frame, -age),
                    "end": runs.time_in_match(m, frame, left),
                    "runner": m.players[m.ids[p]]["short_name"],
                    "score": float(score[j]),
                    "radius": rad,
                }
                if demo:
                    owner = owners[j]
                    item.update(
                        hit=bool(row["truth"][j]),
                        truth=(
                            ("in behind" if m.runs[owner][4] else "other run")
                            + (", targeted" if m.runs[owner][5] else ", untargeted")
                        )
                        if owner >= 0
                        else "no matched run",
                    )
                item.update(runs.replay(m, xy, p, frame, pred))
                items.append(item)
                if not demo:
                    print(
                        i,
                        item["time"],
                        item["runner"],
                        round(item["score"], 4),
                        item.get("defender"),
                        "endpoint",
                        item.get("forecast", [None])[-1]
                        if item.get("forecast")
                        else None,
                    )
            games[i] = {"budget": cx["budget"], "adapted": cx["rerank"], "picks": items}
    if demo:
        detector = {
            k: {
                "hits": int(v[0]),
                "alerts": int(v.sum()),
                "false90": float(v[1] * 90 / minutes),
            }
            for k, v in total.items()
        }
        original, adjusted, raw_radius, radii, fixed = np.asarray(endpoints).T
        comparison = {
            "n": len(radii),
            "graph": original.mean().item(),
            "local": adjusted.mean().item(),
            "inside": int((adjusted <= radii).sum()),
            "onset_inside": int((adjusted <= raw_radius).sum()),
            "fixed_inside": int((adjusted <= fixed).sum()),
            "radius": float(radii.mean()),
            "fixed_radius": float(fixed.mean()),
        }
        write_demo_data(
            "run-context",
            {"games": games, "detector": detector, "endpoints": comparison},
        )
    return games
