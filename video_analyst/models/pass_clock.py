"""Discrete-time pass hazards with a distribution over directed teammate pairs."""

import torch
from torch import nn
from torch.nn import functional as F

from video_analyst.data.pass_clock import BALL_WIDTH, LAGS, N_BINS, NODE_WIDTH
from video_analyst.models.pass_lanes import refine_pairs


def time_distribution(logits):
    """Four first-event bin probabilities followed by survival through two seconds."""
    log_survive = F.logsigmoid(-logits).cumsum(-1)
    prior = F.pad(log_survive[:, :-1], (1, 0))
    return torch.cat((prior + F.logsigmoid(logits), log_survive[:, -1:]), dim=-1)


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class PassClock(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        if variant == "linear":
            self.clock = nn.Linear(BALL_WIDTH, N_BINS)
            self.sender = nn.Linear(NODE_WIDTH + 6, N_BINS)
            self.unknown_sender = nn.Linear(BALL_WIDTH, N_BINS)
            self.geometry = nn.Linear(10, 1)
            self.receiver = nn.Linear(NODE_WIDTH + 6, 1)
            self.unknown_receiver = nn.Linear(NODE_WIDTH + 6, 1)
            return
        width = 32
        self.player = mlp(len(LAGS) * NODE_WIDTH + 6, width, width)
        self.ball = mlp(len(LAGS) * BALL_WIDTH, width, width)
        self.control = nn.Linear(width, 1)
        self.free_ball = nn.Linear(width, 1)
        self.global_state = mlp(3 * width, width, width)
        self.team_state = mlp(4 * width, width, width)
        self.clock = nn.Linear(width, N_BINS)
        self.sender = nn.Linear(width, N_BINS)
        self.unknown_sender = nn.Linear(width, N_BINS)
        self.query = nn.Linear(width, 16)
        self.key = nn.Linear(width, 16)
        self.receiver = nn.Linear(width, 1)
        self.geometry = mlp(10, 16, 1)
        self.unknown_receiver = nn.Linear(width, 1)

    def forward(self, history, ball, roles, home):
        now = history[:, 0]
        available = now[:, :, 0].bool()
        if self.variant == "linear":
            actors = torch.cat((now, roles), -1)
            global_state = ball[:, 0]
            carrier = None
        else:
            if self.variant == "snapshot":
                history = F.pad(history[:, :1], (0, 0, 0, 0, 0, len(LAGS) - 1))
                ball = F.pad(ball[:, :1], (0, 0, 0, len(LAGS) - 1))
            actors = self.player(
                torch.cat((history.transpose(1, 2).flatten(2), roles), -1)
            )
            scene = self.ball(ball.flatten(1))
            actors = F.silu(actors + scene[:, None])
            carrier = torch.cat(
                (
                    self.control(actors).squeeze(-1).masked_fill(~available, -1e4),
                    self.free_ball(scene),
                ),
                -1,
            )
            ball_player = (carrier.softmax(-1)[:, :-1, None] * actors).sum(1)

            def pool(mask):
                return (actors * mask[:, :, None]).sum(1) / mask.sum(
                    1, keepdim=True
                ).clamp_min(1)

            visiting = pool(available & ~home)
            hosting = pool(available & home)
            global_state = self.global_state(
                torch.cat((scene, ball_player, (hosting + visiting) / 2), -1)
            )
            own = torch.where(home[:, :, None], hosting[:, None], visiting[:, None])
            opponents = torch.where(
                home[:, :, None], visiting[:, None], hosting[:, None]
            )
            actors = self.team_state(
                torch.cat(
                    (actors, own, opponents, global_state[:, None].expand_as(actors)),
                    -1,
                )
            )
        timing = time_distribution(self.clock(global_state))
        sender = (
            self.sender(actors).transpose(1, 2).masked_fill(~available[:, None], -1e4)
        )
        sender = torch.cat(
            (sender, self.unknown_sender(global_state)[:, :, None]), -1
        ).log_softmax(-1)
        return timing, sender, carrier, actors

    def receivers(self, actors, inputs, passers):
        """The control models share their destination scores across all time bins."""
        now, home = inputs[0][:, 0], inputs[3]
        batch = torch.arange(len(now), device=now.device)[:, None]
        source = now[batch, passers]
        loc = now[..., 3:5] * now.new_tensor([52.5, 34.0])
        delta = (loc[:, None] - loc[batch, passers][:, :, None]) / 25
        dist = delta.norm(dim=-1)
        unit = delta / dist.clamp_min(0.004)[..., None]
        to_speed = (unit * now[:, None, :, 9:11]).sum(-1)
        from_speed = (unit * source[:, :, None, 9:11]).sum(-1)
        age = now[:, None, :, 2].expand_as(dist)
        age_source = source[:, :, None, 2].expand_as(dist)
        geometry = torch.stack(
            (
                delta[..., 0],
                delta[..., 1],
                dist,
                torch.log1p(dist),
                unit[..., 0],
                unit[..., 1],
                to_speed,
                from_speed,
                age,
                age_source,
            ),
            -1,
        )
        selection = actors[batch, passers]
        scores = self.geometry(geometry).squeeze(-1) + self.receiver(actors).transpose(
            1, 2
        )
        if self.variant != "linear":
            scores = (
                scores + self.query(selection) @ self.key(actors).transpose(1, 2) / 4
            )
        slots = torch.arange(now.shape[1], device=now.device)
        ok = (
            now[:, None, :, 0].bool()
            & (home[:, None] == home[batch, passers][:, :, None])
            & (slots != passers[:, :, None])
        )
        choice = torch.cat(
            (scores.masked_fill(~ok, -1e4), self.unknown_receiver(selection)), -1
        ).log_softmax(-1)
        return choice.unsqueeze(2).expand(-1, -1, N_BINS, -1)


def score_marks(now, y, time, sender, conditional):
    b = torch.arange(len(y), device=y.device)
    p = now.shape[1]
    event = y[:, 0] < N_BINS
    sender_index = y[:, 1].clamp_min(0)
    target_index = y[:, 2].clamp_min(0)
    bin_index = y[:, 0].clamp_max(N_BINS - 1)
    known_sender = event & now[b, sender_index, 0].bool()
    source = torch.where(known_sender, sender_index, p)
    target = torch.where(now[b, target_index, 0].bool(), target_index, p)
    logp = time[b, y[:, 0]] + sender[b, bin_index, source] * event
    logp = logp + conditional[b, bin_index, target] * (known_sender & (y[:, 2] >= 0))
    return logp


def observed_marks(model, inputs, y, outputs=None):
    now = inputs[0][:, 0]
    time, sender, holder, actors = model(*inputs) if outputs is None else outputs
    # Training uses the actual sender only to score the observed mark. Deployment integrates every sender.
    conditional = model.receivers(actors, inputs, y[:, 1:2].clamp_min(0))[:, 0]
    logp = score_marks(now, y, time, sender, conditional)
    aux = logp.new_zeros(())
    if holder is not None and model.variant in ("possession", "shared"):
        b = torch.arange(len(y), device=y.device)
        p = now.shape[1]
        known = (y[:, 3] >= 0) & now[b, y[:, 3].clamp_min(0), 0].bool()
        holder_target = torch.where(known, y[:, 3], p).masked_fill(y[:, 3] == -2, -100)
        aux = F.cross_entropy(holder, holder_target)
    return logp, aux


@torch.no_grad()
def distribution(models, inputs, y=None):
    """Average full joint probabilities, including the unnamed target, before conditioning."""
    now = inputs[0][:, 0]
    n, p = now.shape[:2]
    slots = torch.arange(p, device=now.device).expand(n, -1)
    out = []
    for model in models:
        time, sender, _, actors = model(*inputs)
        receiver = model.receivers(actors, inputs, slots)
        probability = time.exp()
        mass = probability[:, :2, None] * sender[:, :2].exp()
        joint = (mass[:, :, :p, None] * receiver[:, :, :2].transpose(1, 2).exp()).sum(1)
        values = [probability, mass, joint]
        if y is not None:
            batch = torch.arange(n, device=now.device)
            actual = receiver[batch, y[:, 1].clamp_min(0)]
            values.append(score_marks(now, y, time, sender, actual).exp())
        if out:
            for existing, new in zip(out, values, strict=True):
                existing.add_(new)
        else:
            out = values
    return [v / len(models) for v in out]


@torch.inference_mode()
def forecast(models, inputs, y=None, correction=None):
    """Unconditional timing, sender and named pair probabilities. The latter cover one second."""
    return marginalize(distribution(models, inputs, y), inputs, y, correction)


@torch.no_grad()
def marginalize(values, inputs, y=None, correction=None):
    timing, mass, joint, *observed = values
    who = mass.sum(1)
    if correction:
        joint = refine_pairs(correction, inputs, joint)
        if y is not None:
            # The one-second correction uses the same conditional choice in bins 0 and 1.
            # Only replace likelihoods for which the new choice was actually observed.
            now = inputs[0][:, 0]
            rows = torch.arange(len(y), device=y.device)
            src, dst = y[:, 1:3].clamp_min(0).T
            known = (y[:, 0] < 2) & (y[:, 2] >= 0) & now[rows, src, 0].bool()
            dst = torch.where(now[rows, dst, 0].bool(), dst, now.shape[1])
            q = joint[rows, src, dst] / who[rows, src].clamp_min(1e-30)
            revised = mass[rows, y[:, 0].clamp_max(1), src] * q
            observed = [torch.where(known, revised, observed[0])]
    return [timing, who, joint[:, :, :-1], *observed]
