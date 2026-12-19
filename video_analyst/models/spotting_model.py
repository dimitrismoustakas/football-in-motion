"""Temporal U-Net with shared or class-specific timing for dense action spotting."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _pick_gn_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    loss = ce * ((1.0 - p_t) ** gamma)

    if alpha >= 0.0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Unknown reduction: {reduction}")


@dataclass
class DenseTargets:
    """Dense targets for anchor-based spotting.

    eventness:      (B, T)    binary
    class_targets:  (B, T, C) multi-hot at positives
    offset_targets: (B, T)    normalized in [-1,1]
    pos_mask:       (B, T)    bool
    pos_weight:     (B, T)    triangular [0,1] peaking at GT center
    """

    eventness: torch.Tensor
    class_targets: torch.Tensor
    offset_targets: torch.Tensor
    pos_mask: torch.Tensor
    pos_weight: torch.Tensor


def nearest_index(event, radius):
    time = torch.arange(event.size(-1), device=event.device)
    left = torch.where(event, time, -radius - 1).cummax(-1).values
    right = (
        torch.where(event, time, event.size(-1) + radius)
        .flip([-1])
        .cummin(-1)
        .values.flip([-1])
    )
    return torch.where(time - left <= right - time, left, right)


def class_offsets(events, num_classes, radius, valid_mask):
    """Signed distance in frames to the nearest event of each class."""
    B, T = valid_mask.shape
    centers = torch.zeros(B, num_classes, T, device=events.device, dtype=torch.bool)
    batch, frame, label, _ = events.T
    centers[batch, label, frame] = True
    distance = nearest_index(centers, 2 * radius) - torch.arange(
        T, device=events.device
    )
    return distance.transpose(1, 2)


def build_dense_targets(
    events: torch.Tensor,
    num_classes: int,
    radius: int,
    valid_mask: torch.Tensor,
) -> DenseTargets:
    """Assign each anchor to the nearest event, preferring the earlier one on ties."""
    B, T = valid_mask.shape
    centers = torch.zeros(B, T, num_classes, device=events.device, dtype=torch.bool)
    batch, frame, label, _ = events.T
    centers[batch, frame, label] = True
    time = torch.arange(T, device=events.device)
    nearest = nearest_index(centers.any(-1), radius)
    delta = nearest - time
    positive = valid_mask & (delta.abs() <= radius)
    labels = centers.gather(1, nearest.clamp(0, T - 1).unsqueeze(-1).expand_as(centers))
    multi_hot = positive.unsqueeze(-1) & labels
    offset = torch.where(positive, delta / radius, 0.0)
    return DenseTargets(
        positive.float(),
        multi_hot.float(),
        offset,
        positive,
        positive * (1 - offset.abs()),
    )


class ResidualConv1DBlock(nn.Module):
    """(Conv1d → GN → GELU → Dropout) × 2  +  residual."""

    def __init__(
        self, in_ch: int, out_ch: int, dropout: float = 0.1, kernel_size: int = 3
    ):
        super().__init__()
        pad = kernel_size // 2

        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad)
        self.gn1 = nn.GroupNorm(_pick_gn_groups(out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad)
        self.gn2 = nn.GroupNorm(_pick_gn_groups(out_ch), out_ch)

        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.proj is None else self.proj(x)
        y = self.drop(self.act(self.gn1(self.conv1(x))))
        y = self.drop(self.act(self.gn2(self.conv2(y))))
        return residual + y


class TemporalUNetBackbone(nn.Module):
    """Temporal U-Net: (B,T,D) → (B,T,H) with multi-scale context."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        depth: int = 4,
        blocks_per_stage: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.depth = depth

        self.proj = nn.Linear(input_dim, hidden_dim)
        self.in_drop = nn.Dropout(dropout)

        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        for _ in range(depth):
            stage = [
                ResidualConv1DBlock(hidden_dim, hidden_dim, dropout=dropout)
                for _ in range(blocks_per_stage)
            ]
            self.enc.append(nn.Sequential(*stage))
            self.down.append(
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, stride=2, padding=1)
            )

        self.bottleneck = nn.Sequential(
            *[
                ResidualConv1DBlock(hidden_dim, hidden_dim, dropout=dropout)
                for _ in range(blocks_per_stage)
            ]
        )

        self.reduce = nn.ModuleList()
        self.dec = nn.ModuleList()
        for _ in range(depth):
            self.reduce.append(nn.Conv1d(2 * hidden_dim, hidden_dim, kernel_size=1))
            stage = [
                ResidualConv1DBlock(hidden_dim, hidden_dim, dropout=dropout)
                for _ in range(blocks_per_stage)
            ]
            self.dec.append(nn.Sequential(*stage))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.in_drop(self.proj(features)).transpose(1, 2)  # (B,H,T)

        skips: list[torch.Tensor] = []
        for enc_stage, down in zip(self.enc, self.down):
            x = enc_stage(x)
            skips.append(x)
            x = down(x)

        x = self.bottleneck(x)

        for i in reversed(range(self.depth)):
            skip = skips[i]
            x = F.interpolate(
                x, size=skip.shape[-1], mode="linear", align_corners=False
            )
            x = self.reduce[i](torch.cat([x, skip], dim=1))
            x = self.dec[i](x)

        return x.transpose(1, 2)  # (B,T,H)


class DenseSpottingHead(nn.Module):
    """Class scores with independent offsets or a shared eventness and offset."""

    def __init__(self, hidden_dim: int, num_classes: int, dropout: float, variant: str):
        super().__init__()
        g = _pick_gn_groups(hidden_dim)
        spacing = 16 if variant in ("context", "shared", "classwise") else 1
        self.trunk = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=spacing, dilation=spacing),
            nn.GroupNorm(g, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, 3, padding=1),
            nn.GroupNorm(g, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        per_class_scores = variant in ("shared", "classwise")
        self.eventness = None if per_class_scores else nn.Conv1d(hidden_dim, 1, 1)
        self.cls = nn.Conv1d(hidden_dim, num_classes, 1)
        self.offset = nn.Conv1d(
            hidden_dim, num_classes if variant == "classwise" else 1, 1
        )
        if per_class_scores:
            nn.init.constant_(self.cls.bias, -3.0)
        self.visibility = (
            nn.Conv1d(hidden_dim, num_classes, 1) if variant == "visibility" else None
        )

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.trunk(h.transpose(1, 2))
        if self.eventness is None:
            logits = self.cls(x).transpose(1, 2)
            offset = 2 * torch.tanh(self.offset(x).transpose(1, 2))
            return {"class_logits": logits, "offset": offset.expand_as(logits)}
        outputs = {
            "eventness_logits": self.eventness(x).squeeze(1),
            "class_logits": self.cls(x).transpose(1, 2).contiguous(),
            "offset": torch.tanh(self.offset(x).squeeze(1)),
        }
        if self.visibility is not None:
            outputs["unshown_logits"] = self.visibility(x).transpose(1, 2)
        return outputs


class SpottingModel(nn.Module):
    """End-to-end dense spotting model: backbone → head → losses."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        backbone_depth: int = 4,
        backbone_blocks_per_stage: int = 2,
        dropout: float = 0.1,
        radius: int = 5,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        lambda_event: float = 1.0,
        lambda_cls: float = 1.0,
        lambda_offset: float = 1.0,
        variant: str = "baseline",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.radius = int(radius)
        self.classwise = variant in ("shared", "classwise")

        self.backbone = TemporalUNetBackbone(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            depth=backbone_depth,
            blocks_per_stage=backbone_blocks_per_stage,
            dropout=dropout,
        )
        self.head = DenseSpottingHead(hidden_dim, num_classes, dropout, variant)

        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.lambda_event = lambda_event
        self.lambda_cls = lambda_cls
        self.lambda_offset = lambda_offset

    def forward(
        self, features: torch.Tensor, phase: int = 0
    ) -> dict[str, torch.Tensor]:
        if self.classwise:
            # Keep the same stride at every U-Net level, even for odd-length halves.
            step = 2**self.backbone.depth
            left = int(torch.randint(step, ())) if self.training else phase
            length = features.shape[1]
            padded = F.pad(features, (0, 0, left, -(left + length) % step))
            return self.head(self.backbone(padded)[:, left : left + length])
        return self.head(self.backbone(features))

    def compute_losses(
        self,
        outputs: dict[str, torch.Tensor],
        targets: DenseTargets | torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        events: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cls_logits = outputs["class_logits"]
        offset = outputs["offset"]
        if self.classwise:
            delta = targets / self.radius
            positive = delta.abs() <= 1
            support = (delta.abs() <= 2) & valid_mask.unsqueeze(-1)
            # Learn background directly for every class, including around other events.
            ce = F.binary_cross_entropy_with_logits(
                cls_logits,
                positive.float(),
                reduction="none",
                pos_weight=cls_logits.new_tensor(4.0),
            )
            cls = (ce.sum(-1) * valid_mask).sum() / valid_mask.sum()
            regression = F.smooth_l1_loss(offset, delta, beta=0.25, reduction="none")
            off = (regression * support).sum() / support.sum().clamp_min(1)
            loss = cls + 2 * off
            return {
                "loss_total": loss,
                "loss_spotting": loss,
                "loss_class": cls,
                "loss_offset": off,
            }
        event_logits = outputs["eventness_logits"]

        # 1) Eventness: focal loss over all (valid) timesteps
        event_loss_raw = sigmoid_focal_loss(
            event_logits,
            targets.eventness,
            alpha=self.focal_alpha,
            gamma=self.focal_gamma,
            reduction="none",
        )
        event_loss = (
            event_loss_raw[valid_mask].mean()
            if valid_mask is not None
            else event_loss_raw.mean()
        )

        # 2) Class: focal loss on positive anchors only
        if targets.pos_mask.any():
            w = targets.pos_weight[targets.pos_mask].unsqueeze(-1)
            cls_loss_raw = sigmoid_focal_loss(
                cls_logits[targets.pos_mask],
                targets.class_targets[targets.pos_mask],
                alpha=self.focal_alpha,
                gamma=self.focal_gamma,
                reduction="none",
            )
            cls_loss = (cls_loss_raw * w).mean()
        else:
            cls_loss = event_loss * 0.0

        # 3) Offset: SmoothL1 on positive anchors only
        if targets.pos_mask.any():
            w = targets.pos_weight[targets.pos_mask]
            off_loss_raw = F.smooth_l1_loss(
                offset[targets.pos_mask],
                targets.offset_targets[targets.pos_mask],
                reduction="none",
                beta=0.2,
            )
            offset_loss = (off_loss_raw * w).mean()
        else:
            offset_loss = event_loss * 0.0

        total = (
            self.lambda_event * event_loss
            + self.lambda_cls * cls_loss
            + self.lambda_offset * offset_loss
        )
        losses = {
            "loss_total": total,
            "loss_spotting": total,
            "loss_eventness": event_loss,
            "loss_class": cls_loss,
            "loss_offset": offset_loss,
        }
        if "unshown_logits" in outputs:
            b, t, c, unshown = events.T
            loss = F.binary_cross_entropy_with_logits(
                outputs["unshown_logits"][b, t, c],
                unshown.float(),
                reduction="sum",
            ) / max(len(events), 1)
            losses["loss_visibility"] = loss
            losses["loss_total"] = total + 0.01 * loss
        return losses


@dataclass
class Detection:
    t: float  # refined time index in frames (fractional)
    c: int  # class id
    score: float


def _local_maxima_1d(scores: torch.Tensor) -> torch.Tensor:
    peaks = torch.ones_like(scores, dtype=torch.bool)
    peaks[1:] &= scores[1:] >= scores[:-1]
    peaks[:-1] &= scores[:-1] >= scores[1:]
    return peaks


def temporal_nms(dets: list[Detection], min_distance: float) -> list[Detection]:
    times, kept = [], []
    for d in sorted(dets, key=lambda d: d.score, reverse=True):
        i = bisect_left(times, d.t)
        if i and d.t - times[i - 1] < min_distance:
            continue
        if i < len(times) and times[i] - d.t < min_distance:
            continue
        times.insert(i, d.t)
        kept.append(d)
    return kept


@torch.no_grad()
def decode_predictions(
    outputs: dict[str, torch.Tensor],
    radius: int,
    score_thresh: float = 0.05,
    peak_only: bool = True,
    per_class_nms_distance: float = 5.0,
    topk_per_class: int = 20,
) -> list[list[Detection]]:
    """Decode dense outputs → list of Detection per batch element."""
    scores = torch.sigmoid(outputs["class_logits"])
    offset = outputs["offset"]
    if "eventness_logits" in outputs:
        scores = scores * outputs["eventness_logits"].sigmoid().unsqueeze(-1)
        offset = offset.unsqueeze(-1).expand_as(scores)
    B, T, C = scores.shape

    batch_out: list[list[Detection]] = []
    for b in range(B):
        final_b: list[Detection] = []
        for c in range(C):
            s = scores[b, :, c]
            if peak_only:
                peak_mask = _local_maxima_1d(s)
                cand = torch.nonzero(
                    peak_mask & (s >= score_thresh), as_tuple=False
                ).squeeze(-1)
            else:
                cand = torch.nonzero(s >= score_thresh, as_tuple=False).squeeze(-1)

            if cand.numel() == 0:
                continue

            if cand.numel() > topk_per_class:
                top_scores, top_idx = torch.topk(
                    s[cand], k=topk_per_class, largest=True
                )
                cand = cand[top_idx]
                cand_scores = top_scores
            else:
                cand_scores = s[cand]

            shifts = offset[b, :, c][cand].tolist()
            dets_c = []
            for t_idx, sc, shift in zip(cand.tolist(), cand_scores.tolist(), shifts):
                t_ref = t_idx + shift * radius
                t_ref = max(0.0, min(float(T - 1), t_ref))
                dets_c.append(Detection(t=t_ref, c=c, score=sc))
            final_b.extend(temporal_nms(dets_c, per_class_nms_distance))

        final_b.sort(key=lambda d: d.score, reverse=True)
        batch_out.append(final_b)

    return batch_out
