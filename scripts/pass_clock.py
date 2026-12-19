"""Train or apply a two-Hz tracking forecast of the time and participants of the next pass."""

import argparse
import time
from pathlib import Path

import numpy as np
import orjson
import torch

from video_analyst.data.pass_clock import ClockBank, snapshot
from video_analyst.data.run_detection import TrackingMatch
from video_analyst.data.skillcorner import split_matches
from video_analyst.models.pass_clock import (
    PassClock,
    distribution,
    forecast,
    marginalize,
    observed_marks,
)
from video_analyst.models.pass_lanes import LaneCorrection
from video_analyst.models.tracking import TrackingModel

CHECKPOINTS = Path("checkpoints/pass-clock")
VARIANTS = ("linear", "snapshot", "history", "possession")
SEEDS = (42, 43)


def model_for(name):
    return TrackingModel() if name == "shared" else PassClock(name)


@torch.inference_mode()
def log_scores(model, bank, rows, aligned=False):
    return torch.cat(
        [
            observed_marks(
                model, bank.inputs(batch, aligned=aligned), bank.target[batch]
            )[0]
            for batch in rows.split(512)
        ]
    )


def fit(variant, seed, bank, train, valid, targets=None, *, aligned=False):
    torch.manual_seed(seed)
    device = bank.nodes.device
    model = model_for(variant).to(device)
    aligned = aligned or variant == "shared"
    phases = 24
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.025 if variant == "linear" else 0.003
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, phases, eta_min=0.00025
    )
    best = float("inf")
    started = time.perf_counter()
    for phase in range(phases):
        # Four staggered passes over the clock give every original decision equal weight.
        rows = train[phase % 4 :: 4]
        model.train()
        for batch in rows[torch.randperm(len(rows), device=device)].split(384):
            optimizer.zero_grad(set_to_none=True)
            inputs = bank.inputs(batch, aligned=aligned)
            if variant == "shared":
                terms = model.losses(inputs, bank.target[batch], targets[batch])
                loss = (
                    terms["pass"]
                    + 0.25 * terms["control"]
                    + 0.1 * terms["next"]
                    + terms["run"]
                    + 0.025 * terms["motion"]
                    + 0.02 * terms["location"]
                )
            else:
                logp, aux = observed_marks(model, inputs, bank.target[batch])
                loss = -logp.mean() + 0.25 * aux
            loss.backward()
            optimizer.step()
        schedule.step()
        if (phase + 1) % 4 == 0:
            model.eval()
            score = -log_scores(model, bank, valid, aligned).mean().item()
            if score < best:
                best, best_phase = score, phase + 1
                weights = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            print(
                f"  {variant} seed {seed}, sweep {(phase + 1) // 4}: {score:.5f} ({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
    return {"weights": weights, "nll": best, "sweep": best_phase // 4}


def restore(name, runs, device):
    models = []
    for run in runs:
        model = model_for(name).to(device).eval()
        model.load_state_dict(run["weights"])
        models.append(model)
    return models


def chronological_split(root):
    fixtures = orjson.loads((root / "matches.json").read_bytes())
    ids = [g["id"] for g in sorted(fixtures, key=lambda g: g["date_time"])]
    return {"train": ids[:12], "valid": ids[12:16], "test": ids[16:]}


def train_folds(root, bank, folds=(*range(5), "forward"), model="baseline"):
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    if model == "shared":
        from video_analyst.data.tracking_targets import TrackingTargets

        targets = TrackingTargets(bank)
    for f in folds:
        split = chronological_split(root) if f == "forward" else split_matches(root, f)
        train, valid = (bank.indices(split[key]) for key in ("train", "valid"))
        print(
            f"Fold {f}: {len(train)} training and {len(valid)} validation decisions",
            flush=True,
        )
        if model == "aligned":
            # Hold the original validation choice fixed to isolate the coordinate change.
            chosen = load_fold(f, split)["selected"]
            revised = {"split": split, "selected": chosen}
            for name in chosen:
                revised[name] = [
                    fit(name, seed, bank, train, valid, aligned=True)
                    for seed in ((42,) if name == "linear" else SEEDS)
                ]
            torch.save(revised, CHECKPOINTS / f"aligned-{f}.pt")
            continue
        if model == "shared":
            runs = [fit("shared", seed, bank, train, valid, targets) for seed in SEEDS]
            torch.save({"split": split, "shared": runs}, CHECKPOINTS / f"shared-{f}.pt")
            continue
        if model == "lanes":
            from scripts.pass_lanes import examples, fit_correction

            base = load_fold(f, split)
            ensemble = frozen_models(base, bank.nodes.device)
            tr, va = (examples(bank, ensemble, rows) for rows in (train, valid))
            weights = [fit_correction(tr, va, seed) for seed in SEEDS]
            torch.save(
                {"split": split, "lanes": weights}, CHECKPOINTS / f"lanes-{f}.pt"
            )
            continue
        ck = {
            "split": split,
            "prior": bank.target[train, 0]
            .bincount(minlength=5)
            .float()
            .div(len(train))
            .tolist(),
        }
        validation = []
        for name in VARIANTS:
            ck[name] = [
                fit(name, seed, bank, train, valid)
                for seed in ((42,) if name == "linear" else SEEDS)
            ]
            models = restore(name, ck[name], bank.nodes.device)
            validation.append(
                torch.stack([log_scores(m, bank, valid).exp() for m in models]).mean(0)
            )
        # Select a family or a half-and-half mixture of two families by joint validation likelihood.
        choices = [
            (i, j) for i in range(len(VARIANTS)) for j in range(i, len(VARIANTS))
        ]
        losses = [
            -((validation[i] + validation[j]) * 0.5)
            .clamp_min(1e-30)
            .log()
            .mean()
            .item()
            for i, j in choices
        ]
        i, j = choices[int(np.argmin(losses))]
        ck["selected"] = list(dict.fromkeys((VARIANTS[i], VARIANTS[j])))
        print(f"Selected {ck['selected']}, NLL {min(losses):.5f}", flush=True)
        torch.save(ck, CHECKPOINTS / f"fold-{f}.pt")


def load_fold(fold, split, name="fold"):
    ck = torch.load(
        CHECKPOINTS / f"{name}-{fold}.pt", map_location="cpu", weights_only=True
    )
    if ck["split"] != split:
        raise ValueError(f"{name} fold {fold} uses a different set of matches")
    return ck


def frozen_models(ck, device):
    # Each selected family has equal weight, even if it has a single linear fit.
    size = max(len(ck[k]) for k in ck["selected"])
    return [
        net
        for k in ck["selected"]
        for net in restore(k, ck[k], device) * (size // len(ck[k]))
    ]


def load_extension(model, f, split, device):
    if model == "baseline":
        return []
    ck = load_fold(f, split, model)
    if model == "aligned":
        return frozen_models(ck, device)
    runs = ck[model]
    if model == "shared":
        return restore("shared", runs, device)
    corrections = []
    for state in runs:
        net = LaneCorrection().to(device).eval()
        net.load_state_dict(state)
        corrections.append(net)
    return corrections


def mix(groups):
    return (
        [torch.stack(items).mean(0) for items in zip(*groups, strict=True)]
        if len(groups) > 1
        else groups[0]
    )


def rank(values, actual_sender=None):
    timing, sender, joint, *observed = values
    mass, order = joint.flatten(1).topk(3, -1)
    sender_mass, source = sender[:, :-1].max(-1)
    result = {
        "time": timing.cumsum(-1)[:, [0, 1, 3]],
        "conf": mass,
        "pairs": order.masked_fill(mass == 0, -1),
        "sender": source.masked_fill(sender_mass == 0, -1),
        **({"nll": -observed[0].clamp_min(1e-30).log()} if observed else {}),
    }
    if actual_sender is not None:
        # Evaluation diagnostic. Read the actual sender's row from the already forecast matrix.
        rows = torch.arange(len(joint), device=joint.device)
        weight, receiver = joint[rows, actual_sender.clamp_min(0)].topk(3, -1)
        result["given_sender"] = receiver.masked_fill(weight == 0, -1)
    return result


def infer_game(bank, game, families, selected, all_variants, model, extension):
    keys = list(families) if all_variants else selected
    aligned = model in ("aligned", "shared")
    columns = {}
    for batch in torch.arange(
        game.rows.start, game.rows.stop, device=bank.nodes.device
    ).split(256):
        y = bank.target[batch]
        prediction = {}
        if aligned:
            prediction["selected"] = forecast(extension, bank.inputs(batch), y)
        if all_variants or not aligned:
            inputs = bank.inputs(batch, aligned=False)
            values = {k: distribution(families[k], inputs, y) for k in keys}
            original = mix([values[k] for k in selected])
            if not aligned:
                prediction["selected"] = marginalize(original, inputs, y, extension)
            if all_variants:
                if model != "baseline":
                    prediction["baseline"] = marginalize(original, inputs)
                prediction.update(
                    {k: marginalize(v, inputs) for k, v in values.items()}
                )
        for k, probabilities in prediction.items():
            dest = columns.setdefault(k, {})
            for name, val in rank(probabilities, y[:, 1]).items():
                dest.setdefault(name, []).append(val.cpu().numpy())
    return {
        k: {name: np.concatenate(chunks) for name, chunks in cols.items()}
        for k, cols in columns.items()
    }


def average_precision(target, score):
    order = np.argsort(-score, kind="stable")
    tp = np.cumsum(target[order])
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(score) - 1]
    return float((np.diff(tp[ends], prepend=0) * tp[ends] / (ends + 1)).sum() / tp[-1])


def alert_counts(rows, threshold):
    hits = false = 0
    expected = 0.0
    lead = []
    for row in rows:
        mask = row["pred"]["selected"]["conf"][:, 0] >= threshold
        half = 0
        next_frame = 0
        for i in np.flatnonzero(mask):
            h, frame = row["half"][i], row["frames"][i]
            if h != half:
                half = h
                next_frame = 0
            if frame < next_frame:
                continue
            next_frame = frame + 10
            expected += float(row["pred"]["selected"]["conf"][i, 0])
            if (
                row["pair"][i] >= 0
                and row["pred"]["selected"]["pairs"][i, 0] == row["pair"][i]
            ):
                hits += 1
                lead.append(int(row["y"][i, 4] - frame))
            else:
                false += 1
    return {"hits": hits, "false": false, "lead": lead, "expected": expected}


def select_alert_threshold(rows):
    scores = np.concatenate([row["pred"]["selected"]["conf"][:, 0] for row in rows])
    budget = len(scores) * 30 / 10800
    best = (0, 0, float("inf"))
    threshold = float(np.nextafter(scores.max(), np.float32(np.inf)))
    for t in np.unique(np.quantile(scores, np.linspace(0.95, 1, 251))):
        result = alert_counts(rows, t)
        key = (result["hits"], -result["false"], float(t))
        if result["false"] <= budget and key > best:
            best = key
            threshold = float(t)
    return threshold


def game_row(bank, i, families, ck, all_variants, model, extension):
    g = bank.games[i]
    y = bank.target[g.rows].cpu().numpy()
    named = (y[:, 0] < 2) & (y[:, 2] >= 0)
    return {
        "id": i,
        "frames": g.frames,
        "half": g.half,
        "y": y,
        "pair": np.where(named, y[:, 1] * bank.width + y[:, 2], -1),
        "seen": bank.ball[g.rows, 1].cpu().numpy().astype(bool),
        "pred": infer_game(
            bank, g, families, ck["selected"], all_variants, model, extension
        ),
        "prior": ck["prior"],
    }


def event_scores(y, probs):
    results = []
    for i, k in enumerate((1, 2, 4)):
        event = y[:, 0] < k
        p = probs[:, i].astype(np.float64).clip(1e-9, 1 - 1e-9)
        results.append(
            {
                "events": int(event.sum()),
                "brier": float(np.square(p - event).mean()),
                "ap": average_precision(event, p),
                "logloss": float(-np.where(event, np.log(p), np.log1p(-p)).mean()),
            }
        )
    return results


def visibility_rates(bank, train_ids, coverage):
    """Timing control with only the directly measured player count and ball visibility."""
    rows = bank.indices(train_ids)
    categories = 2 * (bank.width + 1)
    counts = (
        (5 * coverage[rows] + bank.target[rows, 0])
        .bincount(minlength=5 * categories)
        .reshape(-1, 5)
    )
    prior = counts.sum(0) / len(rows)
    # One prior observation also defines the estimate for an unseen visibility pattern.
    distribution = (counts + prior) / (counts.sum(1, keepdim=True) + 1)
    return distribution.cumsum(1)[:, [0, 1, 3]]


def match_differences(rows):
    """Paired intervals resample complete fixtures, keeping their original numbers of decisions."""
    indices = np.random.default_rng(42).integers(0, len(rows), (10000, len(rows)))
    output = {}
    for control in ("linear", "snapshot", "baseline"):
        if control not in rows[0]["pred"]:
            continue
        counts = []
        for r in rows:
            y, pair = r["y"], r["pair"]
            stronger, base = (r["pred"][k] for k in ("selected", control))
            event = y[:, 0] < 2
            named = pair >= 0
            delta = np.sum(
                (stronger["pairs"][named, 0] == pair[named]).astype(int)
                - (base["pairs"][named, 0] == pair[named])
            )
            brier = (
                (base["time"][:, 1] - event) ** 2
                - (stronger["time"][:, 1] - event) ** 2
            ).sum()
            counts.append([len(y), brier, named.sum(), delta])
        s = np.asarray(counts)[indices].sum(1)
        output[control] = {
            "brier_reduction": np.quantile(s[:, 1] / s[:, 0], [0.025, 0.975]).tolist(),
            "top1_gain": np.quantile(s[:, 3] / s[:, 2], [0.025, 0.975]).tolist(),
        }
    return output


def study(rows):
    y = np.concatenate([r["y"] for r in rows])
    pair = np.concatenate([r["pair"] for r in rows])
    frames = np.concatenate([r["frames"] for r in rows])
    visible = np.concatenate([r["seen"] for r in rows])
    value_group = np.concatenate([r["value_group"] for r in rows])
    rate = np.concatenate(
        [
            np.broadcast_to(np.cumsum(r["prior"])[[0, 1, 3]], (len(r["y"]), 3))
            for r in rows
        ]
    )
    summary = {
        "n": len(y),
        "constant": event_scores(y, rate),
        "coverage": event_scores(y, np.concatenate([r["coverage"] for r in rows])),
        "models": {},
        "paired": match_differences(rows),
    }
    for name in rows[0]["pred"]:
        pred = {
            key: np.concatenate([r["pred"][name][key] for r in rows])
            for key in ("time", "pairs", "sender", "given_sender", "nll")
        }
        timing = event_scores(y, pred["time"])
        cohorts = {}
        for label, eligible in (
            ("all", pair >= 0),
            ("before", (pair >= 0) & (frames < y[:, 5])),
            ("during", (pair >= 0) & (frames >= y[:, 5])),
            ("ball_missing", (pair >= 0) & ~visible),
            ("upper_pass_value", (pair >= 0) & (value_group == 1)),
            ("other_pass_value", (pair >= 0) & (value_group == 0)),
        ):
            hit = pred["pairs"][eligible] == pair[eligible, None]
            conditioned = pred["given_sender"][eligible] == y[eligible, 2, None]
            cohorts[label] = {
                "n": int(eligible.sum()),
                "first": int(hit[:, 0].sum()),
                "three": int(hit.any(1).sum()),
                "sender": int((pred["sender"][eligible] == y[eligible, 1]).sum()),
                "first_given_sender": int(conditioned[:, 0].sum()),
                "three_given_sender": int(conditioned.any(1).sum()),
            }
        summary["models"][name] = {
            "timing": timing,
            "cohorts": cohorts,
            "nll": float(pred["nll"].mean()),
        }
        if name == "selected":
            summary["visibility"] = {
                label: {
                    "n": int(mask.sum()),
                    "timing": event_scores(y[mask], pred["time"][mask]),
                }
                for label, mask in (
                    ("seen", visible),
                    ("missing", ~visible),
                    ("tagged_possession", y[:, 3] >= 0),
                )
            }
    return summary


def predict(root, mid, frame, device, model="baseline"):
    for f in range(5):
        split = split_matches(root, f)
        if mid in split["test"]:
            break
    else:
        raise ValueError(f"Fixture {mid} has no held-out checkpoint in this evaluation")
    match = TrackingMatch(root, mid)
    aligned = model in ("aligned", "shared")
    inputs = tuple(t.to(device) for t in snapshot(match, frame, aligned=aligned))
    extension = load_extension(model, f, split, device)
    if aligned:
        result = rank(forecast(extension, inputs))
    else:
        ensemble = frozen_models(load_fold(f, split), device)
        result = rank(forecast(ensemble, inputs, correction=extension))
    p = result["time"][0].tolist()
    print(
        f"First pass within 0.5 s {p[0]:.1%}, 1 s {p[1]:.1%}, 2 s {p[2]:.1%}. No pass within 1 s {1 - p[1]:.1%}."
    )
    for pair, mass in zip(
        result["pairs"][0].tolist(), result["conf"][0].tolist(), strict=True
    ):
        if pair >= 0:
            s, t = divmod(pair, len(match.ids))
            names = [match.players[match.ids[j]]["short_name"] for j in (s, t)]
            probability = "<0.1%" if mass < 0.001 else f"{mass:.1%}"
            print(f"{probability}  {names[0]} -> {names[1]} within 1 s")
    if model == "shared":
        from scripts.shared_tracking import movement

        paths, onset, eligible, holders = movement(extension, inputs)
        i = int(holders[0].argmax())
        name = (
            match.players[match.ids[i]]["short_name"]
            if i < len(match.ids)
            else "none or unobserved"
        )
        print(f"Next possession starting within 2 s: {name} ({holders[0, i]:.1%})")
        for j in torch.where(eligible[0])[0].tolist():
            name = match.players[match.ids[j]]["short_name"]
            logits, means, _ = (v[0, j] for v in paths)
            posterior = logits.softmax(-1)
            print(
                f"{name}, run onset score {onset[0, j]:.3f}, 2 s displacements in attacking x / reflected y (m)"
            )
            for weight, (x, y) in zip(posterior.tolist(), means[:, -1].tolist()):
                print(f"  {weight:.1%} ({x:.2f}, {y:.2f})")


def evaluate(root, bank, export, model="baseline"):
    import json

    from scripts.pass_clock_replay import demo_game

    rows = []
    clips = []
    alerts = []
    choices = []
    if model == "shared":
        from scripts.shared_tracking import clock_metrics
        from video_analyst.data.tracking_targets import TrackingTargets

        targets = TrackingTargets(bank)
    coverage = (22 * bank.ball[:, 10]).round().long() * 2 + bank.ball[:, 1].long()
    for f in (*range(5), "forward"):
        split = chronological_split(root) if f == "forward" else split_matches(root, f)
        ck = load_fold(f, split)
        extension = load_extension(model, f, split, bank.nodes.device)
        families = {k: restore(k, ck[k], bank.nodes.device) for k in VARIANTS}
        selected = ck["selected"] if model == "baseline" else [model]
        valid = [
            game_row(bank, i, families, ck, False, model, extension)
            for i in split["valid"]
        ]
        threshold = select_alert_threshold(valid)
        del valid
        held = [
            game_row(bank, i, families, ck, True, model, extension)
            for i in split["test"]
        ]
        rates = visibility_rates(bank, split["train"], coverage)
        upper = np.nanquantile(
            np.concatenate([bank.games[i].pass_values for i in split["train"]]), 0.75
        )
        for r in held:
            game = bank.games[r["id"]]
            r["coverage"] = rates[coverage[game.rows]].cpu().numpy()
            # Slice existing forecasts by the provider's value of the recorded attempt, after inference.
            releases = r["y"][:, 4]
            values = game.pass_values[np.searchsorted(game.passes[:, 1], releases)]
            r["value_group"] = np.where(
                (releases >= 0) & np.isfinite(values), values >= upper, -1
            )
        alert = alert_counts(held, threshold)
        if model == "shared":
            metrics = clock_metrics(extension, bank, targets, split["test"])
            print(f"Fold {f} shared tracking", metrics, flush=True)
        print(
            f"Fold {f} complete. Selected {selected}, alert threshold {threshold:.4f}",
            flush=True,
        )
        if f == "forward":
            ahead = study(held)
            forward = {
                "split": split,
                "n": ahead["n"],
                "constant": ahead["constant"][1],
                "coverage": ahead["coverage"][1],
                "models": {
                    k: {"timing": v["timing"][1], "cohort": v["cohorts"]["all"]}
                    for k, v in ahead["models"].items()
                },
                "selected": selected,
                "alert_hits": alert["hits"],
                "alert_false": alert["false"],
            }
            if model == "shared":
                forward["tracking"] = metrics
            continue
        choices.append({"fold": f, "selected": selected, "threshold": threshold})
        if model == "shared":
            choices[-1]["tracking"] = metrics
        alerts.append(alert)
        if export:
            clips.extend(demo_game(bank, bank.games[r["id"]], r) for r in held)
        rows.extend(held)
    result = study(rows)
    result["model"] = model
    result["forward"] = forward
    result["valued_passes"] = sum(
        int(np.isfinite(g.pass_values).sum()) for g in bank.games.values()
    )
    leads = [delay for a in alerts for delay in a["lead"]]
    result["alerts"] = {
        "hits": len(leads),
        "false": sum(a["false"] for a in alerts),
        "false_per_90": 10800 * sum(a["false"] for a in alerts) / result["n"],
        "expected_hits": sum(a["expected"] for a in alerts),
        "median_lead": float(np.median(leads)) * 0.1 if leads else None,
        "named_passes": sum(
            int((g.passes[:, 3] >= 0).sum()) for g in bank.games.values()
        ),
    }
    result["choices"] = choices
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    if export:
        from scripts.build_tracking_review import write_demo_data

        write_demo_data(
            "clock-data",
            {"summary": result, "games": sorted(clips, key=lambda v: v["id"])},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("train", "test", "demo", "predict"))
    parser.add_argument(
        "--model",
        choices=("baseline", "aligned", "lanes", "shared"),
        default="baseline",
    )
    parser.add_argument("--match", type=int)
    parser.add_argument(
        "--frame", type=int, help="Current source frame in the 10 Hz tracking feed"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.action == "predict":
        if args.match is None or args.frame is None:
            parser.error("predict requires --match and --frame")
        predict(args.root, args.match, args.frame, device, args.model)
        return
    if args.frame is not None or args.match is not None:
        parser.error("--match and --frame apply to predict")
    ids = [i for group in split_matches(args.root).values() for i in group]
    bank = ClockBank(args.root, ids, device)
    print(
        f"Loaded {len(bank.nodes) - 1:,} snapshots from {len(ids)} fixtures on {device}",
        flush=True,
    )
    if args.action == "train":
        train_folds(args.root, bank, model=args.model)
    else:
        evaluate(args.root, bank, args.action == "demo", args.model)


if __name__ == "__main__":
    main()
