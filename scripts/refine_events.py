"""Fit and select the SoccerNet event-proposal refiner using the official match splits."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import orjson
import torch
from SoccerNet.Evaluation.ActionSpotting import evaluate
from SoccerNet.utils import getListGames
from torch.nn import functional as F

from scripts.infer_spotting import load_spotter
from video_analyst.data.soccernet_spotting import SPOTTING_CLASSES, held_out_games
from video_analyst.models.event_refiner import (
    EventRefiner,
    anchor_features,
    refine_anchors,
)

CHECKPOINT = Path("checkpoints/spotting/refiner.pt")
CROSSFIT = CHECKPOINT.with_name("crossfit.pt")
BASE = [
    Path(f"checkpoints/spotting/{family}-{seed}/best.pt")
    for family in ("classwise", "onepass")
    for seed in (42, 43, 44)
]


def fold_paths(fold):
    return [
        CHECKPOINT.parent / f"held-{fold}" / path.parent.name / path.name
        for path in BASE
    ]


def fit_fold(root, fold, device):
    """Recreate all six recipes from initialization, excluding this fold's fixtures."""
    from scripts.train_spotting import train

    for base, dest in zip(BASE, fold_paths(fold), strict=True):
        args = torch.load(base, map_location="cpu", weights_only=True)["args"]
        args.update(
            data_root=str(root),
            checkpoint_dir=str(dest.parent),
            device=device,
            no_sam=base.parent.name.startswith("onepass"),
        )
        print(f"Fitting {dest.parent}", flush=True)
        train(argparse.Namespace(**args), holdout_fold=fold)


def load_refined(device, recipe="original"):
    model = load_spotter(BASE, device)
    model.visual = recipe == "crossfit"
    model.proposal_refiner = torch.load(
        CROSSFIT if model.visual else CHECKPOINT, map_location="cpu", weights_only=True
    )
    return model


@torch.inference_mode()
def dense_half(net, root, name, half, device):
    features = np.load(root / name / f"{half}_ResNET_TF2_PCA512.npy")
    outputs = net(torch.as_tensor(features, device=device)[None])
    return (
        outputs["class_logits"][0].sigmoid().cpu().numpy(),
        (outputs["offset"][0] * net.radius).cpu().numpy(),
        features,
    )


def nearest_offset(c, t, labels, half):
    delta = np.full(len(c), np.inf, np.float32)
    for k, name in enumerate(SPOTTING_CLASSES):
        gt = np.array(
            [
                int(a["position"]) / 500
                for a in labels
                if a["label"] == name and int(a["gameTime"][0]) == half
            ]
        )
        rows = np.flatnonzero(c == k)
        if len(gt) and len(rows):
            distances = gt[None, :] - t[rows, None]
            delta[rows] = distances[np.arange(len(rows)), np.abs(distances).argmin(1)]
    return delta


def read_split(root, split, net, device, crossfit=False):
    samples = []
    halves = []
    rng = np.random.default_rng(42)
    held = crossfit and split == "train"
    if held:
        games = ((f, name) for f in range(3) for name in held_out_games(f))
    else:
        games = ((None, name) for name in getListGames(split))
    loaded = None
    for fold, name in games:
        if fold != loaded:
            net = load_spotter(fold_paths(fold), device)
            loaded = fold
        labels = orjson.loads((root / name / "Labels-v2.json").read_bytes())[
            "annotations"
        ]
        for half in (1, 2):
            prob, off, features = dense_half(net, root, name, half, device)
            anchors = anchor_features(prob, off, features if crossfit else None)
            x, c, _, score, vote = anchors
            if split != "train":
                halves.append((name, half, len(prob), anchors))
            if split == "test":
                continue
            delta = nearest_offset(c, vote, labels, half)
            pos = np.flatnonzero(abs(delta) <= 8)
            neg = np.flatnonzero(abs(delta) > 8)
            # Balance each training half with confident mistakes and a random background sample.
            hard = neg[np.argsort(score[neg])[-3 * max(len(pos), 1) :]]
            random = rng.choice(neg, min(len(neg), 5 * max(len(pos), 1)), replace=False)
            pick = (
                np.r_[pos, np.union1d(hard, random)]
                if split == "train"
                else np.arange(len(c))
            )
            samples.append((x[pick], score[pick], delta[pick], c[pick]))
    if samples:
        samples = tuple(
            torch.from_numpy(np.concatenate(a)).to(device) for a in zip(*samples)
        )
    return samples, halves


def losses(net, data, indices):
    x, p, d = (v[indices] for v in data[:3])
    logit, adjust = net(x, p)
    # Five official tolerances correspond to half widths of 1..5 frames at 2 Hz.
    soft = (d.abs()[:, None] <= torch.arange(1, 6, device=d.device)).float().mean(-1)
    cls = F.binary_cross_entropy_with_logits(logit, soft, reduction="none")
    near = d.abs() <= 8
    reg = F.smooth_l1_loss(adjust, d.clamp(-8, 8), reduction="none", beta=1.0)
    return cls, reg * near, near


def train_one(train, valid, seed):
    torch.manual_seed(seed)
    device = train[0].device
    model = EventRefiner(train[0].shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    epochs = 24
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = float("inf")

    def weights(data):
        counts = torch.bincount(
            data[-1],
            weights=(data[2].abs() <= 5).float(),
            minlength=len(SPOTTING_CLASSES),
        ).clamp_min(1)
        w = counts.rsqrt()
        return w / w.mean()

    w, vw = weights(train), weights(valid)
    for _ in range(epochs):
        model.train()
        for ii in torch.randperm(len(train[0]), device=device).split(1024):
            cls, reg, near = losses(model, train, ii)
            wg = w[train[-1][ii]]
            loss = (wg * cls).mean() + 0.12 * (wg * reg).sum() / near.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            total = 0.0
            for ii in torch.arange(len(valid[0]), device=device).split(8192):
                cls, reg, _ = losses(model, valid, ii)
                total += float(((cls + 0.6 * reg) * vw[valid[-1][ii]]).sum())
        if total < best:
            best = total
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return state


def official(root, split, halves, weights, mode):
    from scripts.evaluate_spotting import ranked_hits

    review = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(0, len(halves), 2):
            events = []
            for name, half, n, anchors in halves[i : i + 2]:
                c, t, s = refine_anchors(anchors, weights, mode, n)
                events.extend(
                    {
                        "half": half,
                        "label": SPOTTING_CLASSES[k],
                        "position": round(float(frame) * 500),
                        "confidence": float(p),
                    }
                    for k, frame, p in zip(c, t, s)
                )
            target = Path(tmp) / name / "results_spotting.json"
            target.parent.mkdir(parents=True)
            target.write_bytes(orjson.dumps({"predictions": events}))
            labels = orjson.loads((root / name / "Labels-v2.json").read_bytes())[
                "annotations"
            ]
            review += sum(ranked_hits(labels, events)["Goal"][:3])
        result = evaluate(str(root), tmp, split=split, metric="tight")
    print(
        split,
        mode,
        "tight/shown/unshown, goals top3",
        *(
            round(100 * result[k], 4)
            for k in ("a_mAP", "a_mAP_visible", "a_mAP_unshown")
        ),
        review,
        flush=True,
    )
    return float(result["a_mAP"])


def train_refiner(root, device, crossfit=False):
    net = None if crossfit else load_spotter(BASE, device)
    train, _ = read_split(root, "train", net, device, crossfit)
    if crossfit:
        net = load_spotter(BASE, device)
    valid, halves = read_split(root, "valid", net, device, crossfit)
    print(
        "sampled training anchors",
        len(train[0]),
        "validation anchors",
        len(valid[0]),
        flush=True,
    )
    best = -1
    for visual in (False, True) if crossfit else (False,):
        print("Visual features", visual, flush=True)
        omit = 512 if crossfit and not visual else 0
        width = train[0].size(1) - omit
        tr, va = ((group[0][:, :width], *group[1:]) for group in (train, valid))
        candidate = [train_one(tr, va, seed) for seed in (42, 43, 44)]
        modes = (
            ("learned", "blend") if visual else ("peaks", "votes", "learned", "blend")
        )
        for key in modes:
            score = official(root, "valid", halves, candidate, key)
            if score > best:
                weights, mode, best, use_visual = candidate, key, score, visual
        del tr, va
    del train, valid
    torch.save({"weights": weights, "mode": mode}, CROSSFIT if crossfit else CHECKPOINT)
    del halves
    print("Selected on validation", mode, "visual features", use_visual, flush=True)
    _, held = read_split(root, "test", net, device, use_visual)
    for k in dict.fromkeys(("peaks", "votes", mode)):
        official(root, "test", held, weights, k)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    action = cli.add_mutually_exclusive_group()
    action.add_argument(
        "--fit-fold",
        type=int,
        choices=range(3),
        help="Fit six spotters excluding this match fold",
    )
    action.add_argument(
        "--crossfit",
        action="store_true",
        help="Train the refiner on held-out proposals from all three folds",
    )
    args = cli.parse_args()
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.fit_fold is not None:
        fit_fold(args.root, args.fit_fold, device)
    else:
        train_refiner(args.root, device, args.crossfit)
