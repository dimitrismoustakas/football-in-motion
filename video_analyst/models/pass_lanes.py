"""Sender-relative features for the frozen clock correction and joint tracking model."""

import torch
from torch import nn
from torch.nn import functional as F

from video_analyst.data.pass_clock import BALL_WIDTH, NODE_WIDTH

LANE_WIDTH = 2 * NODE_WIDTH + 6 + BALL_WIDTH + 8 + 11


def lane_features(inputs, rows, senders):
    """Describe every destination for each (scene, sender), in the sender's attacking frame."""
    history, ball, roles, home = inputs
    now = history[:, 0]
    source = now[rows, senders][:, None]
    target = now[rows]
    origin = source[..., 3:5] * now.new_tensor([52.5, 34.0])
    point = target[..., 3:5] * now.new_tensor([52.5, 34.0])
    delta = point - origin
    distance = delta.norm(dim=-1).clamp_min(0.1)
    unit = delta / distance[..., None]
    along_source = (unit * source[..., 9:11]).sum(-1)
    along_target = (unit * target[..., 9:11]).sum(-1)

    # Players' x axes point towards their attacking goals. All y axes agree.
    opponent = (home[rows] != home[rows, senders, None]) & target[..., 1].bool()
    present, opp = opponent.float().topk(min(11, now.size(1)), dim=1)
    defenders = now[rows[:, None], opp]
    defpos = defenders[..., 3:5] * now.new_tensor([-52.5, 34.0])
    defvel = defenders[..., 9:11] * now.new_tensor([-1.0, 1.0])
    rel = defpos - origin
    along = (rel[:, None] * unit[:, :, None]).sum(-1)
    fraction = (along / distance[..., None]).clamp(0, 1)
    lane = rel[:, None] - fraction[..., None] * delta[:, :, None]
    invalid = ~present[:, None].bool()
    clearance = lane.norm(dim=-1).masked_fill(invalid, 150)
    separation = (
        (defpos[:, None] - point[:, :, None]).norm(dim=-1).masked_fill(invalid, 150)
    )
    near, nearest = separation.min(-1)
    free, blocker = clearance.min(-1)
    pressure = rel.norm(dim=-1).masked_fill(invalid[:, 0], 150).amin(-1)
    idx = torch.arange(len(rows), device=now.device)[:, None]
    dv = defvel[idx, nearest] - target[..., 9:11]
    opening = ((defpos[idx, nearest] - point) * dv).sum(-1) / near.clamp_min(0.5)
    inside = (fraction > 0) & (fraction < 1)
    defence = torch.stack(
        (
            near.clamp_max(25) / 10,
            (-near / 4).exp(),
            (separation < 5).sum(-1) / 3,
            free.clamp_max(15) / 6,
            (-free / 3).exp(),
            fraction.gather(-1, blocker[..., None]).squeeze(-1),
            (inside & (clearance < 3)).sum(-1) / 3,
            clearance.masked_fill(~inside, 150).amin(-1).clamp_max(15) / 6,
            pressure[:, None].expand_as(distance).clamp_max(20) / 10,
            opening,
            present.sum(-1)[:, None].expand_as(distance) / 11,
        ),
        -1,
    )
    # Last-seen positions are useful for choice, but do not measure pressure now.
    defence *= (source[..., 1] * target[..., 1] * present.any(1)[:, None])[..., None]
    return torch.cat(
        (
            source.expand_as(target),
            target,
            roles[rows],
            ball[rows, 0, None].expand(-1, now.size(1), -1),
            delta / 25,
            unit,
            torch.stack(
                (distance / 25, distance.log() / 4, along_source, along_target), -1
            ),
            defence,
        ),
        -1,
    )


class LaneCorrection(nn.Module):
    """Adjust the conditional choice of receiver while preserving each sender's mass."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LANE_WIDTH + 2, 48),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

    def forward(self, features, log_prior):
        named = log_prior[:, :-1]
        x = torch.cat(
            (features, named.exp()[..., None], named.clamp_min(-20)[..., None] / 5), -1
        )
        # The unnamed receiver is the reference outcome. Impossible pairs stay at -inf.
        return log_prior + F.pad(self.net(x).squeeze(-1), (0, 1))


def choices(inputs, joint, rows, senders):
    mass = joint[rows, senders]
    prior = mass / mass.sum(1, keepdim=True)
    return lane_features(inputs, rows, senders), prior.log()


def refine_pairs(models, inputs, joint):
    rows, senders = torch.where(joint.sum(-1) > 0)
    x, lp = choices(inputs, joint, rows, senders)
    q = torch.stack([model(x, lp).softmax(-1) for model in models]).mean(0)
    result = torch.zeros_like(joint)
    result[rows, senders] = q * joint[rows, senders].sum(-1, keepdim=True)
    return result
