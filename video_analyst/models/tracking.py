"""Shared player histories, masked location estimation and scene interaction."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from video_analyst.data.pass_clock import BALL_WIDTH, LAGS, N_BINS, NODE_WIDTH
from video_analyst.models.pass_clock import mlp, observed_marks, time_distribution
from video_analyst.models.pass_lanes import LANE_WIDTH, lane_features


def with_unknown(logits, available, unknown):
    return torch.cat((logits.masked_fill(~available, -1e4), unknown), -1)


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def path_nll(weights, paths, scales, target):
    """One mode per trajectory, with isotropic Gaussian errors at measured instants."""
    seen = target.isfinite().all(-1)
    error = (paths - target.nan_to_num()[:, :, None]).square().sum(-1)
    cost = error / (2 * scales.square()) + 2 * scales.log() + math.log(2 * math.pi)
    cost = (cost * seen[:, :, None]).sum(-1)
    nll = -torch.logsumexp(weights.log_softmax(-1) - cost, dim=-1)
    return masked_mean(nll, seen.any(-1))


class TrackingModel(nn.Module):
    """Forecast passes, possession, run onsets and several possible paths per player."""

    variant = "shared"
    modes = 3

    def __init__(self):
        super().__init__()
        width = 64
        self.past = mlp(NODE_WIDTH + 6 + 1, width, width)
        self.present = mlp(NODE_WIDTH + 6, width, width)
        self.locate = mlp(2 * width + 8, width, 2)
        self.temporal = mlp(len(LAGS) * NODE_WIDTH + 6 + 2, width, width)
        self.ball = mlp(len(LAGS) * BALL_WIDTH, width, width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.control = nn.Linear(width, 1)
        self.free = nn.Linear(width, 1)
        self.scene = mlp(2 * width, width, width)
        self.clock = nn.Linear(width, N_BINS)
        self.sender = nn.Linear(width, N_BINS)
        self.unknown_sender = nn.Linear(width, N_BINS)
        self.role_query = nn.Linear(width, 16)
        self.role_key = nn.Linear(width, 16)
        self.choice = mlp(LANE_WIDTH + 16 + 3, width, N_BINS)
        self.unnamed = nn.Linear(width, N_BINS)
        self.run = nn.Linear(width, 1)
        self.next_holder = nn.Linear(width, 1)
        self.no_holder = nn.Linear(width, 1)
        self.motion = mlp(width, width, self.modes * (1 + N_BINS * 3))

    def locations(self, history, ball, roles, home):
        """Predict each current location without seeing that player's current observation.

        Mask the diagonal before pooling teammates. The ball's first eight fields contain
        no player-derived distances or counts. Training varies the gap from 0.5 to 4 s.
        """
        n, _, p, _ = history.shape
        idx = torch.arange(p, device=history.device)
        lag = torch.ones((n, p), dtype=torch.long, device=history.device)
        if self.training:
            lag = torch.randint(1, len(LAGS), (n, p), device=history.device)
        previous = history[torch.arange(n, device=history.device)[:, None], lag, idx]
        gap = history.new_tensor(LAGS)[lag] / LAGS[-1].item()
        query = self.past(torch.cat((previous, roles, gap[..., None]), -1))
        now = history[:, 0]
        team = (home[:, :, None] == home[:, None]) & (idx[:, None] != idx)
        valid = team & now[:, None, :, 1].bool()
        values = self.present(torch.cat((now, roles), -1))
        peers = F.scaled_dot_product_attention(query, values, values, attn_mask=valid)
        scene = ball[:, 0, None, :8].expand(-1, p, -1)
        estimate = previous[..., 3:5] + self.locate(
            torch.cat((query, peers, scene), -1)
        )
        return estimate, previous[..., 0].bool()

    def forward(self, history, ball, roles, home):
        now = history[:, 0]
        available = now[..., 0].bool()
        estimate, past_seen = self.locations(history, ball, roles, home)
        pos = torch.where(
            (now[..., 1].bool() | ~past_seen)[..., None], now[..., 3:5], estimate
        )
        players = self.temporal(
            torch.cat((history.transpose(1, 2).flatten(2), roles, pos), -1)
        )
        nodes = torch.cat((players, self.ball(ball.flatten(1))[:, None]), 1)
        # Attending to the ball is always possible, even at a cut with no visible players.
        # Bias two heads towards local interactions, one towards teammates, one unrestricted.
        x = pos[..., 0] * torch.where(home, 52.5, -52.5)
        y = pos[..., 1] * 34
        xy = torch.stack((x, y), -1)
        dist = torch.cdist(xy, xy)
        same = (home[:, :, None] == home[:, None]).float()
        bias = torch.stack((-dist / 5, -dist / 20, same, torch.zeros_like(dist)), 1)
        bias = F.pad(bias, (0, 1, 0, 1))
        bias.masked_fill_(F.pad(~available, (0, 1))[:, None, None], -torch.inf)
        message, _ = self.attention(
            nodes, nodes, nodes, attn_mask=bias.flatten(0, 1), need_weights=False
        )
        actors = self.norm(nodes + message)
        players, scene = actors[:, :-1], actors[:, -1]
        control = with_unknown(
            self.control(players).squeeze(-1), available, self.free(scene)
        )
        pooled = (actors * control.softmax(-1)[..., None]).sum(1)
        global_state = self.scene(torch.cat((scene, pooled), -1))
        time = time_distribution(self.clock(global_state))
        sender = with_unknown(
            self.sender(players).transpose(1, 2),
            available[:, None],
            self.unknown_sender(global_state)[..., None],
        ).log_softmax(-1)
        return time, sender, control, (players, global_state, pos, estimate, past_seen)

    def receivers(self, state, inputs, passers):
        players, _, pos, *_ = state
        home = inputs[-1]
        n, k = passers.shape
        rows = torch.arange(n, device=home.device).repeat_interleave(k)
        src = passers.flatten()
        actor = players[rows, src]
        interaction = self.role_query(actor)[:, None] * self.role_key(players)[rows]
        delta = pos[rows] - pos[rows, src][:, None]
        features = torch.cat(
            (
                lane_features(inputs, rows, src),
                interaction,
                delta,
                delta.norm(dim=-1, keepdim=True),
            ),
            -1,
        )
        logits = self.choice(features).transpose(1, 2)
        valid = (
            inputs[0][rows, 0, :, 0].bool()
            & (home[rows] == home[rows, src, None])
            & (torch.arange(home.size(1), device=home.device) != src[:, None])
        )
        scores = with_unknown(logits, valid[:, None], self.unnamed(actor)[..., None])
        return scores.log_softmax(-1).reshape(n, k, N_BINS, -1)

    def movement(self, state, now):
        """Return mode logits, displacements in metres and per-step standard deviations."""
        players = state[0]
        raw = self.motion(players).unflatten(-1, (self.modes, 1 + 3 * N_BINS))
        steps = raw[..., 1:].unflatten(-1, (N_BINS, 3))
        base = now[:, :, None, None, 9:11] * 3  # Six m/s per unit, half-second steps.
        paths = (base + steps[..., :2]).cumsum(-2)
        scales = F.softplus(steps[..., 2]) + 0.05
        return raw[..., 0], paths, scales

    def events(self, state, now, roles):
        players, scene = state[:2]
        next_player = with_unknown(
            self.next_holder(players).squeeze(-1),
            now[..., 0].bool(),
            self.no_holder(scene),
        )
        eligible = now[..., 1].bool() & ~roles[..., 0].bool()
        runs = self.run(players).squeeze(-1).masked_fill(~eligible, -1e4)
        return next_player, runs, eligible

    def losses(self, inputs, y, targets):
        motion, running, holder = targets
        outputs = self(*inputs)
        logp, control = observed_marks(self, inputs, y, outputs)
        state = outputs[-1]
        now = inputs[0][:, 0]
        nxt, runs, eligible = self.events(state, now, inputs[2])
        observed = now[..., 0].gather(1, holder.clamp_min(0)[:, None]).squeeze(1).bool()
        holder = torch.where((holder >= 0) & observed, holder, now.size(1))
        # Focal loss emphasizes rare onsets and high-scoring false positives.
        binary = F.binary_cross_entropy_with_logits(
            runs, running.float(), reduction="none"
        )
        focal = binary * (1 - (-binary).exp()).square()
        position = (state[3] - now[..., 3:5]) * now.new_tensor([52.5, 34.0])
        return {
            "pass": -logp.mean(),
            "control": control,
            "next": F.cross_entropy(nxt, holder),
            "run": masked_mean(focal, eligible),
            "motion": path_nll(*self.movement(state, now), motion),
            "location": masked_mean(
                position.norm(dim=-1), state[4] & now[..., 1].bool()
            ),
        }
