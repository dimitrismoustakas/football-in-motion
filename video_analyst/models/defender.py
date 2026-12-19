"""Two-second trajectory forecast from eleven observed 10 Hz samples."""

import torch
from torch import nn
from torch.nn import functional as F


def velocity_path(history, lag):
    """Displacements from the last sample at constant average velocity."""
    step = (history[:, 0, -1] - history[:, 0, -1 - lag]) / lag
    return step[:, None] * torch.arange(1, 21, device=step.device)[:, None]


class DefenderForecast(nn.Module):
    """Attend to the focal player alone, the pair, or the full visible scene."""

    def __init__(self, context, motion=False):
        super().__init__()
        self.actors = {"self": 1, "pair": 2, "graph": 23}[context]
        self.motion = motion
        if motion:
            # Cubic coefficients in metres and seconds at t=0. All samples precede the forecast.
            time = torch.linspace(-1.0, 0.0, 11, dtype=torch.float64)
            inverse = torch.linalg.pinv(torch.vander(time, N=4, increasing=True))
            self.register_buffer("coefficients", inverse[1:].float())
        dim = 39 + (14 if motion else 0)
        self.encoder = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 64))
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.decoder = nn.Sequential(
            nn.Linear(128, 96), nn.GELU(), nn.Dropout(0.1), nn.Linear(96, 40)
        )

    def forward(self, history, role):
        return self.project(*self.features(history, role))

    def features(self, history, role):
        history, role = history[:, : self.actors], role[:, : self.actors]
        now = history[:, :, -1]
        seconds = torch.arange(10, 0, -1, device=history.device)[:, None] / 10
        velocity = (now[:, :, None] - history[:, :, :-1]) / seconds
        seen = velocity.isfinite().all(-1)
        relative = now - now[:, :1]
        fields = [
            velocity.flatten(2) / 5,
            seen,
            now / 50,
            relative / 20,
            F.one_hot(role, 5),
        ]
        if self.motion:
            v, a, j = (self.coefficients @ (history - now[:, :, None])).unbind(2)
            distance = relative.norm(dim=-1, keepdim=True)
            unit = relative / distance.clamp_min(1)
            dv = v - v[:, :1]
            closing = -(unit * dv).sum(-1, keepdim=True)
            fields.extend(
                (
                    v / 5,
                    a.asinh(),
                    j.asinh(),
                    unit,
                    dv / 5,
                    closing / 5,
                    (-distance / 10).exp(),
                    (relative + dv) / 10,
                )
            )
        return (
            torch.cat(fields, -1).nan_to_num(),
            ~now.isfinite().all(-1),
            velocity_path(history, 3),
        )

    def project(self, actors, mask, base):
        nodes = self.encoder(actors)
        focal = nodes[:, :1]
        message, _ = self.attention(
            focal, nodes, nodes, key_padding_mask=mask, need_weights=False
        )
        corrections = self.decoder(torch.cat([focal, message], -1)).reshape(-1, 20, 2)
        return base + corrections.cumsum(dim=1) / 10
