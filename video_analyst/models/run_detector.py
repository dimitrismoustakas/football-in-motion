"""Causal temporal convolutions over observed movement for each candidate runner."""

from torch import nn
from torch.nn import functional as F

HISTORY = 15  # 2.8 seconds between the first and last 5 Hz inputs.


class RunDetector(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(features, 40, 3),
            nn.GELU(),
            nn.Conv1d(40, 48, 3, dilation=2),
            nn.GELU(),
            nn.Conv1d(48, 48, 3, dilation=4),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Conv1d(48, 4, 1),
        )

    def forward(self, history):
        return self.net(history)


def losses(out, target):
    on, behind, age, left = out.T
    positive = target[:, 0]
    n = positive.sum().clamp_min(1)
    classification = F.binary_cross_entropy_with_logits(on, positive)
    subtype = F.binary_cross_entropy_with_logits(behind, target[:, 1], reduction="none")
    elapsed = F.smooth_l1_loss(age.sigmoid(), target[:, 2], reduction="none", beta=0.2)
    remaining = F.smooth_l1_loss(left, target[:, 3], reduction="none", beta=0.25)
    return (
        classification
        + ((subtype + 0.3 * elapsed + 0.3 * remaining) * positive).sum() / n
    )
