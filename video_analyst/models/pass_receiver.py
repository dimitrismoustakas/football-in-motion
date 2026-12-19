"""Conditional distribution over visible teammates and a single unobserved target."""

import torch
from torch import nn

from video_analyst.data.pass_receivers import ATTACK_FEATURES, EDGE_FEATURES, UNSEEN


class ReceiverRanker(nn.Module):
    def __init__(self, variant, n_features, n_context):
        super().__init__()
        self.variant = variant
        if variant == "linear":
            self.choice = nn.Linear(n_features, 1)
            self.unseen = nn.Linear(n_context, 1)
        else:
            width = 48
            if variant == "graph":
                self.edge = nn.Sequential(
                    nn.Linear(EDGE_FEATURES - 1, 24),
                    nn.SiLU(),
                    nn.Linear(24, 16),
                    nn.SiLU(),
                )
                self.attention = nn.Linear(16, 1)
                n_features += 16
            self.encode = nn.Sequential(
                nn.Linear(n_features + n_context, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
            )
            self.choice = nn.Sequential(
                nn.Linear(2 * width, width),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(width, 1),
            )
            self.unseen = nn.Sequential(
                nn.Linear(width + n_context, width), nn.SiLU(), nn.Linear(width, 1)
            )

    def forward(self, tokens, context, sizes, edges=None):
        visible = torch.arange(UNSEEN, device=tokens.device)[None] < sizes[:, None]
        if self.variant == "linear":
            logits = self.choice(tokens).squeeze(-1)
            outside = self.unseen(context)
        else:
            if self.variant == "attack":
                # Keep the same architecture and initialization for the defensive-context comparison.
                tokens = torch.cat(
                    (
                        tokens[..., :ATTACK_FEATURES],
                        torch.zeros_like(tokens[..., ATTACK_FEATURES:]),
                    ),
                    -1,
                )
            if self.variant == "graph":
                present = edges[:, :, :, -1].bool()
                pairs = self.edge(edges[:, :, :, :-1])
                attention = (
                    self.attention(pairs)
                    .squeeze(-1)
                    .masked_fill(~present, -1e4)
                    .softmax(2)
                )
                pooled = (pairs * (attention * present)[:, :, :, None]).sum(2)
                tokens = torch.cat((tokens, pooled), -1)
            carrier = context[:, None].expand(-1, UNSEEN, -1)
            z = self.encode(torch.cat((tokens, carrier), -1))
            mean = (z * visible[..., None]).sum(1) / sizes[:, None].clamp_min(1)
            logits = self.choice(
                torch.cat((z, mean[:, None].expand_as(z)), -1)
            ).squeeze(-1)
            outside = self.unseen(torch.cat((mean, context), -1))
        return torch.cat(
            (
                logits.masked_fill(~visible, -1e4),
                outside.masked_fill(sizes[:, None] == UNSEEN, -1e4),
            ),
            1,
        )
