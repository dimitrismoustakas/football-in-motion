"""Rank event timestamps in a SoccerNet match using one or more trained models."""

import argparse
from pathlib import Path

import numpy as np
import torch

from video_analyst.data.soccernet_spotting import NUM_CLASSES, SPOTTING_CLASSES
from video_analyst.models.spotting_model import SpottingModel, decode_predictions


def load_model(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    args, state = ckpt["args"], ckpt["model"]
    model = SpottingModel(
        input_dim=state["backbone.proj.weight"].shape[1],
        num_classes=NUM_CLASSES,
        hidden_dim=args["hidden_dim"],
        backbone_depth=args["backbone_depth"],
        backbone_blocks_per_stage=args["blocks_per_stage"],
        radius=args["radius"],
        variant=args["variant"],
    )
    model.load_state_dict(state)
    return model.to(device).eval()


class SpottingEnsemble(torch.nn.Module):
    """Average classwise scores and weight each timing estimate by its score."""

    def __init__(self, models, shift_average=False):
        super().__init__()
        self.models = torch.nn.ModuleList(models)
        self.radius = models[0].radius
        self.classwise = True
        self.phases = (0, 5, 10, 15) if shift_average else (0,)
        if not all(m.classwise and m.radius == self.radius for m in models):
            raise ValueError("Use classwise models with the same radius")

    def forward(self, features):
        outputs = [
            model(features, phase) for model in self.models for phase in self.phases
        ]
        scores = torch.stack([o["class_logits"].sigmoid() for o in outputs])
        offsets = torch.stack([o["offset"] for o in outputs])
        return {
            "class_logits": scores.mean(0).logit(eps=1e-7),
            "offset": (scores * offsets).sum(0) / scores.sum(0).clamp_min(1e-7),
        }


def load_spotter(checkpoints, device, shift_average=False):
    models = [load_model(path, device) for path in checkpoints]
    if len(models) == 1 and not shift_average:
        return models[0]
    return SpottingEnsemble(models, shift_average).eval()


def infer_half(
    model: SpottingModel | SpottingEnsemble,
    features: torch.Tensor,
    fps: float,
    nms_distance: float,
    topk: int,
    score_thresh: float,
    device: torch.device,
    corrections: bool = True,
) -> list[dict]:
    model.eval()
    with torch.no_grad():
        feat = features.unsqueeze(0).to(device)
        outputs = {k: v.cpu() for k, v in model(feat).items()}
        if hasattr(model, "proposal_refiner"):
            from video_analyst.models.event_refiner import (
                anchor_features,
                refine_anchors,
            )

            if fps != 2 or not corrections:
                raise ValueError(
                    "The trained proposal refiner uses corrected 2 Hz anchors"
                )
            prob = outputs["class_logits"][0].sigmoid().numpy()
            offsets = outputs["offset"][0].numpy() * model.radius
            ck = model.proposal_refiner
            visual = features.cpu().numpy() if model.visual else None
            c, t, s = refine_anchors(
                anchor_features(prob, offsets, visual),
                ck["weights"],
                ck["mode"],
                len(prob),
            )
            return [
                {
                    "time_s": float(t[j]) / fps,
                    "class_id": int(c[j]),
                    "score": float(s[j]),
                    "frame_index": float(t[j]),
                }
                for j in np.argsort(-s, kind="stable")
            ]
        batch_dets = decode_predictions(
            outputs,
            radius=model.radius if corrections else 0,
            score_thresh=score_thresh,
            per_class_nms_distance=nms_distance,
            topk_per_class=topk,
        )

    proposals = []
    for d in batch_dets[0]:
        proposals.append(
            {
                "time_s": d.t / fps,
                "class_id": d.c,
                "score": d.score,
                "frame_index": d.t,
            }
        )
    return proposals


def predictions(model, game, device, corrections=True, expanded=False):
    distance, peaks, floor = (20, 200, 0.005) if expanded else (5, 30, 0.05)
    for half in (1, 2):
        features = torch.from_numpy(np.load(game / f"{half}_ResNET_TF2_PCA512.npy"))
        for p in infer_half(
            model, features, 2, distance, peaks, floor, device, corrections
        ):
            yield {
                "half": half,
                "position": round(1000 * p["time_s"]),
                "confidence": p["score"],
                "label": SPOTTING_CLASSES[p["class_id"]],
            }


def format_time(seconds: float) -> str:
    m, s = divmod(round(seconds * 10), 600)
    return f"{m:02d}:{s / 10:04.1f}"


def main():
    parser = argparse.ArgumentParser(description="Find event timestamps for one game")
    parser.add_argument(
        "--game-dir",
        type=str,
        required=True,
        help="Path to a game folder with features",
    )
    parser.add_argument("--checkpoint", nargs="+")
    parser.add_argument("--shift-average", action="store_true")
    parser.add_argument(
        "--refined",
        nargs="?",
        const="original",
        choices=("original", "crossfit"),
        help="Use the six-model ensemble and its validation-selected proposal refiner",
    )
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument(
        "--nms-distance", type=float, default=5.0, help="NMS distance in frames"
    )
    parser.add_argument("--score-thresh", type=float, default=0.05)
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument(
        "--review",
        choices=SPOTTING_CLASSES,
        help="Rank --topk timestamps across both halves with the expanded SoccerNet decoder",
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    game_dir = Path(args.game_dir)

    if args.refined:
        if args.checkpoint or args.shift_average:
            parser.error("--refined selects its trained checkpoints and alignment")
        from scripts.refine_events import load_refined

        model = load_refined(device, args.refined)
    else:
        model = load_spotter(
            args.checkpoint or ["checkpoints/spotting/best.pt"],
            device,
            args.shift_average,
        )

    if args.review:
        picked = [
            p
            for p in predictions(model, game_dir, device, expanded=True)
            if p["label"] == args.review
        ]
        picked.sort(key=lambda p: p["confidence"], reverse=True)
        print(f"{args.review} | {game_dir.name}")
        print("Half    Time    Score")
        for p in picked[: args.topk]:
            print(
                f"{p['half']:4} {format_time(p['position'] / 1000):>8} {p['confidence']:8.3f}"
            )
        return

    for half in (1, 2):
        feat_path = game_dir / f"{half}_ResNET_TF2_PCA512.npy"
        if not feat_path.exists():
            continue

        features = torch.from_numpy(np.load(feat_path))
        proposals = infer_half(
            model,
            features,
            args.fps,
            args.nms_distance,
            args.topk,
            args.score_thresh,
            device,
        )
        if args.refined:
            counts = [0] * NUM_CLASSES
            kept = []
            for p in proposals:
                cls = p["class_id"]
                if p["score"] >= args.score_thresh and counts[cls] < args.topk:
                    kept.append(p)
                    counts[cls] += 1
            proposals = kept

        print(f"\n=== Half {half} --- {len(proposals)} proposals ===")
        print(f"{'Time':>7s}  {'Class':<22s}  {'Score':>6s}")
        print("-" * 40)
        for p in proposals:
            print(
                f"{format_time(p['time_s']):>7s}  "
                f"{SPOTTING_CLASSES[p['class_id']]:<22s}  "
                f"{p['score']:6.3f}"
            )


if __name__ == "__main__":
    main()
