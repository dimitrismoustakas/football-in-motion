"""Refine SoccerNet event proposals using the frozen spotter's temporal context."""

import numpy as np
import torch
from torch import nn

from video_analyst.models.spotting_model import decode_predictions


def anchor_features(prob, offsets, visual=None):
    """The scores and offsets (in frames) come from one complete half at 2 Hz."""
    n, classes = prob.shape
    outputs = {
        "class_logits": torch.from_numpy(prob).clamp(1e-7, 1 - 1e-7).logit()[None],
        "offset": torch.from_numpy(offsets)[None],
    }
    proposals = decode_predictions(
        outputs, 1, score_thresh=0.005, per_class_nms_distance=20, topk_per_class=200
    )[0]
    t = np.array([a.t for a in proposals], np.float32)
    c = np.array([a.c for a in proposals], np.int64)
    score = np.array([a.score for a in proposals], np.float32)
    center = t.round().astype(int)
    index = center[:, None] + np.arange(-6, 7)
    valid = (index >= 0) & (index < n)
    a = index.clip(0, n - 1)
    local = prob[a, c[:, None]] * valid
    delta = (a - t[:, None] + offsets[a, c[:, None]]) * valid
    weights = local**2 * np.exp(-0.5 * (delta / 4) ** 2)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-10)
    consensus = (weights * delta).sum(1)
    spread = np.sqrt((weights * (delta - consensus[:, None]) ** 2).sum(1))
    # Other classes in the preceding and following broadcast can disambiguate a weak event.
    prefix = np.pad(np.cumsum(prob, axis=0, dtype=np.float64), ((1, 0), (0, 0)))
    context = []
    for lo, hi in ((-180, -40), (-40, -8), (-8, 0), (0, 9), (9, 41), (41, 181)):
        left = (center + lo).clip(0, n)
        right = (center + hi).clip(0, n)
        context.append(
            (prefix[right] - prefix[left]) / np.maximum(1, right - left)[:, None]
        )
    x = np.column_stack(
        (
            np.eye(classes, dtype=np.float32)[c],
            score,
            t / n,
            (n - 1 - t) / 120,
            np.minimum(t, 120) / 120,
            consensus / 4,
            spread / 4,
            local,
            delta / 6,
            *context,
        )
    ).astype(np.float32)
    x[:, classes + 2] = np.minimum(x[:, classes + 2], 1)
    vote = (t + consensus).clip(0, n - 1).astype(np.float32)
    if visual is not None:
        # Pool exactly the available 2 Hz PCA frames within one second of each vote.
        center = vote.round().astype(int)
        idx = center[:, None] + np.arange(-2, 3)
        valid = (idx >= 0) & (idx < n)
        pooled = (visual[idx.clip(0, n - 1)] * valid[..., None]).sum(1)
        pooled /= np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-8)
        x = np.concatenate((x, pooled), axis=1).astype(np.float32)
    return x, c, t, score, vote


class EventRefiner(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(features, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 2),
        )

    def forward(self, x, base):
        raw = self.net(x)
        return base.clamp(1e-6, 1 - 1e-6).logit() + raw[:, 0], 4 * raw[:, 1].tanh()


@torch.inference_mode()
def refine_anchors(anchors, weights, mode, n):
    x, c, t, score, consensus = anchors
    if mode == "peaks":
        return c, t, score
    if mode == "votes":
        return c, consensus, score
    # Score-only and visual models use the same proposals and the same feature prefix.
    width = weights[0]["net.0.weight"].shape[1]
    model = EventRefiner(width).eval()
    outputs = []
    for state in weights:
        model.load_state_dict(state)
        logit, adjust = model(torch.from_numpy(x[:, :width]), torch.from_numpy(score))
        outputs.append((logit.sigmoid().numpy(), adjust.numpy()))
    prob, delta = np.mean(outputs, axis=0)
    refined = (consensus + delta).clip(0, n - 1)
    if mode == "blend":
        return c, (t + refined) / 2, (score + prob) / 2
    return c, refined, prob
