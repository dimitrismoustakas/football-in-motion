"""Score every match in an official SoccerNet-v2 split with the tight metric."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from SoccerNet.Evaluation.ActionSpotting import evaluate
from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2
from SoccerNet.utils import getListGames

from scripts.infer_spotting import load_spotter, predictions
from video_analyst.data.soccernet_spotting import SPOTTING_CLASSES

REVIEW_BUDGETS = (1, 3, 5, 10, 25, 50)


def ranked_hits(labels, proposals):
    """Per match and class, match each ranked timestamp at most once within 2.5 s."""
    times = defaultdict(list)
    for event in labels:
        times[event["label"], int(event["gameTime"][0])].append(int(event["position"]))
    hits = defaultdict(list)
    for p in sorted(proposals, key=lambda p: p["confidence"], reverse=True):
        row = hits[p["label"]]
        if len(row) == REVIEW_BUDGETS[-1]:
            continue
        candidates = times[p["label"], p["half"]]
        nearest = min(candidates, key=lambda t: abs(t - p["position"]), default=None)
        hit = nearest is not None and abs(nearest - p["position"]) <= 2500
        if hit:
            candidates.remove(nearest)
        row.append(hit)
    return hits


def score(model, root, split, device, corrections=True, expanded=False, demo=False):
    counts = Counter()
    reviewed = Counter()
    found = Counter()
    games = getListGames(split)
    if demo:
        from scripts.build_tracking_review import read_demo_data, write_demo_data

        samples = read_demo_data("spotting-data")["samples"]
        dots = [None] * len(samples)
        local = {}
    with TemporaryDirectory() as tmp:
        for name in games:
            game = root / name
            labels = json.loads((game / "Labels-v2.json").read_bytes())["annotations"]
            counts.update((a["label"], a["visibility"]) for a in labels)
            folder = Path(tmp) / name
            folder.mkdir(parents=True)
            proposals = list(predictions(model, game, device, corrections, expanded))
            ranked = ranked_hits(labels, proposals)
            for label, hits in ranked.items():
                for k in REVIEW_BUDGETS:
                    reviewed[label, k] += len(hits[:k])
                    found[label, k] += sum(hits[:k])
            if demo:
                import re

                title = re.split(r"\d{2}-\d{2} ", Path(name).name)[-1]
                fixture = re.sub(r" \d+ - \d+ ", " vs ", title)
                for j, s in enumerate(samples):
                    if s["fixture"] == fixture and any(
                        a["label"] == s["label"]
                        and int(a["gameTime"][0]) == s["half"]
                        and abs(int(a["position"]) / 1000 - s["t"]) < 0.002
                        for a in labels
                    ):
                        near = sorted(
                            (
                                p
                                for p in proposals
                                if p["label"] == s["label"]
                                and p["half"] == s["half"]
                                and abs(p["position"] / 1000 - s["t"]) <= 5
                            ),
                            key=lambda p: -p["confidence"],
                        )
                        dots[j] = [
                            [
                                round(p["position"] / 1000 - s["t"], 3),
                                round(p["confidence"], 4),
                            ]
                            for p in near
                        ]
                if fixture == "Manchester United vs Arsenal":
                    for label in SPOTTING_CLASSES:
                        cand = sorted(
                            (p for p in proposals if p["label"] == label),
                            key=lambda p: -p["confidence"],
                        )
                        local[label] = [
                            [p["half"], p["position"], round(p["confidence"], 5), hit]
                            for p, hit in zip(cand, ranked[label])
                        ]
            (folder / "results_spotting.json").write_text(
                json.dumps({"predictions": proposals})
            )
        scores = evaluate(str(root), tmp, split=split, metric="tight")
    print(f"{split}, {len(games)} matches. Tight average-mAP (%)")
    for name in ("a_mAP", "a_mAP_visible", "a_mAP_unshown"):
        print(f"{name} {100 * scores[name]:.3f}")
    print(f"{'Class':21}   All AP  Shown AP   Count  Unshown AP   Count")
    for name in SPOTTING_CLASSES:
        i = EVENT_DICTIONARY_V2[name]
        row = f"{name:21} {100 * scores['a_mAP_per_class'][i]:8.2f}"
        for key, tag in (("visible", "visible"), ("unshown", "not shown")):
            n = counts[name, tag]
            ap = scores[f"a_mAP_per_class_{key}"][i]
            value = f"{100 * ap:.2f}" if n else "-"
            row += f" {value:>9} {n:7}"
        print(row)
    print("Ranked review per class and match (hits within 2.5s / timestamps reviewed)")
    print(f"{'Class':21}" + "".join(f"{'Top ' + str(k):>12}" for k in REVIEW_BUDGETS))
    for name in SPOTTING_CLASSES:
        cells = [f"{found[name, k]}/{reviewed[name, k]}" for k in REVIEW_BUDGETS]
        print(f"{name:21}" + "".join(f"{v:>12}" for v in cells))
    if demo:
        if any(v is None for v in dots) or not local:
            raise ValueError(
                "A published example did not match its original SoccerNet annotation"
            )
        metrics = {
            "All classes": [
                100 * float(scores[k])
                for k in ("a_mAP", "a_mAP_visible", "a_mAP_unshown")
            ]
        }
        for label in SPOTTING_CLASSES:
            i = EVENT_DICTIONARY_V2[label]
            metrics[label] = [
                100 * float(scores["a_mAP_per_class"][i]),
                100 * float(scores["a_mAP_per_class_visible"][i])
                if counts[label, "visible"]
                else None,
                100 * float(scores["a_mAP_per_class_unshown"][i])
                if counts[label, "not shown"]
                else None,
            ]
        review = {
            s: {
                "counts": [[found[s, k], reviewed[s, k]] for k in REVIEW_BUDGETS],
                "local": local[s],
            }
            for s in SPOTTING_CLASSES
        }
        write_demo_data(
            "event-refined", {"scores": metrics, "dots": dots, "review": review}
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Directory containing the league folders")
    cli.add_argument("checkpoint", type=Path, nargs="*")
    cli.add_argument(
        "--refined",
        nargs="?",
        const="original",
        choices=("original", "crossfit"),
        help="Evaluate the trained proposal refiner and its fixed ensemble",
    )
    cli.add_argument(
        "--demo",
        action="store_true",
        help="Refresh the refined test scores and review timestamps in the offline demo",
    )
    cli.add_argument("--split", choices=["valid", "test"], default="valid")
    cli.add_argument(
        "--no-offset",
        action="store_true",
        help="Score confidence peaks at their unrefined times",
    )
    cli.add_argument(
        "--expanded",
        action="store_true",
        help="200 peaks/class, 0.005 floor, 10s suppression",
    )
    cli.add_argument(
        "--shift-average",
        action="store_true",
        help="Average four alignments of the U-Net grid",
    )
    args = cli.parse_args()
    if args.demo and (not args.refined or args.split != "test"):
        cli.error("--demo uses --refined and --split test")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.refined:
        if args.checkpoint or args.shift_average or args.no_offset:
            cli.error("--refined selects its trained ensemble, alignment and offsets")
        from scripts.refine_events import load_refined

        model = load_refined(device, args.refined)
    elif args.checkpoint:
        model = load_spotter(args.checkpoint, device, args.shift_average)
    else:
        cli.error("Supply checkpoints or --refined")
    score(
        model,
        args.root,
        args.split,
        device,
        corrections=not args.no_offset,
        expanded=args.expanded,
        demo=args.demo,
    )


if __name__ == "__main__":
    main()
