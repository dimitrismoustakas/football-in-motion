"""Evaluate the shared model on the match clock and at annotated pass and run times."""

import numpy as np
import torch

from video_analyst.data.pass_clock import frame_inputs
from video_analyst.models.tracking import path_nll


@torch.inference_mode()
def known_receiver(models, inputs, passer):
    """Condition the ensemble on this passer and a release in the first half-second."""
    rows = torch.arange(len(passer), device=passer.device)
    joint = []
    for model in models:
        time, sender, _, state = model(*inputs)
        choice = model.receivers(state, inputs, passer[:, None])[:, 0, 0]
        joint.append(time[:, :1] + sender[rows, 0, passer, None] + choice)
    logits = torch.logsumexp(torch.stack(joint), 0)
    # Match the pass reader's option set when all ten teammates are in view.
    present = inputs[0][:, 0, :, 1].bool()
    home = inputs[-1]
    same = home == home[rows, passer, None]
    complete = (present & same).sum(1) == 11
    logits[:, :-1].masked_fill_(complete[:, None] & ~present, -torch.inf)
    logits[complete, -1] = -torch.inf
    return logits.softmax(-1)


@torch.inference_mode()
def movement(models, inputs):
    """Mixture over seeds and motion modes, without assuming matching mode indices."""
    paths, scales, logits, runs, holders = [], [], [], [], []
    now = inputs[0][:, 0]
    for model in models:
        state = model(*inputs)[-1]
        weight, path, scale = model.movement(state, now)
        next_player, onset, eligible = model.events(state, now, inputs[2])
        logits.append(weight.log_softmax(-1))
        paths.append(path)
        scales.append(scale)
        runs.append(onset.sigmoid())
        holders.append(next_player.softmax(-1))
    trajectory = tuple(torch.cat(group, dim=2) for group in (logits, paths, scales))
    return trajectory, torch.stack(runs).mean(0), eligible, torch.stack(holders).mean(0)


@torch.inference_mode()
def clock_metrics(models, bank, targets, ids):
    from scripts.pass_clock import average_precision

    truth, scores = [], []
    counts = torch.zeros(6, device=bank.nodes.device, dtype=torch.float64)
    for batch in bank.indices(ids).split(256):
        inputs = bank.inputs(batch)
        paths, onset, eligible, holders = movement(models, inputs)
        target, running, player = targets[batch]
        truth.append(running[eligible].cpu().numpy())
        scores.append(onset[eligible].cpu().numpy())
        known = player >= 0
        observed = target[..., 0].isfinite()
        weight, displacement, _ = paths
        mean = (weight.softmax(-1)[..., None, None] * displacement).sum(2)
        error = (mean - target).norm(dim=-1)
        n = observed.any(-1).sum()
        counts += torch.stack(
            (
                known.sum(),
                (known & (holders.argmax(-1) == player)).sum(),
                observed[..., -1].sum(),
                error[..., -1][observed[..., -1]].sum(),
                n,
                path_nll(*paths, target) * n,
            )
        )
    total, correct, endpoints, error, paths, loss = counts.tolist()
    return {
        "next_possessions": int(total),
        "next_player_top1": correct / total,
        "run_onset_frame_ap": average_precision(
            np.concatenate(truth), np.concatenate(scores)
        ),
        "observed_endpoints": int(endpoints),
        "mean_endpoint_error_m": error / endpoints,
        "path_nll": loss / paths,
    }


@torch.inference_mode()
def receiver_scores(models, game, device):
    """Use exactly the pass reader's half-second cohort, including all off-screen misses."""
    stats = []
    for start in range(0, len(game.rows), 128):
        rows = game.rows[start : start + 128]
        frame, sender, target = np.array([r[:3] for r in rows]).T
        inputs, _ = frame_inputs(game.match, frame)
        x = tuple(t.to(device) for t in inputs)
        q = known_receiver(models, x, torch.as_tensor(sender, device=device))
        actual = torch.as_tensor(target, device=device)
        b = torch.arange(len(rows), device=device)
        seen = x[0][b, 0, actual, 0].bool()
        label = torch.where(seen, actual, q.shape[1] - 1)
        mass, order = q[:, :-1].topk(3)
        hit = (order == actual[:, None]) & (mass > 0)
        stats.append(
            torch.stack(
                (
                    hit[:, 0],
                    hit.any(1),
                    -q[b, label].clamp_min(1e-30).log(),
                    x[0][b, 0, actual, 1],
                ),
                -1,
            )
            .cpu()
            .numpy()
        )
    return np.concatenate(stats)


@torch.inference_mode()
def defender_scores(models, root, details, target, device):
    """Evaluate the same nearest opponents and two-second endpoints as the motion graph."""
    from video_analyst.data.run_detection import TrackingMatch

    errors = []
    for mid in dict.fromkeys(d["match"] for d in details):
        match = TrackingMatch(root, mid)
        indices = [i for i, d in enumerate(details) if d["match"] == mid]
        for start in range(0, len(indices), 128):
            ids = indices[start : start + 128]
            frames = [details[i]["frame"] for i in ids]
            focal = [match.index[details[i]["defender_id"]] for i in ids]
            inputs, sign = frame_inputs(match, frames)
            x = tuple(t.to(device) for t in inputs)
            paths, _, _, _ = movement(models, x)
            b = torch.arange(len(ids), device=device)
            logits, means, scales = (v[b, focal] for v in paths)
            # The graph sees runner-attacking x and unreflected y. The shared model
            # sees defender-attacking x and the decision's ball-side reflection.
            flip = means.new_tensor(np.column_stack((-np.ones_like(sign), sign)))
            means = means * flip[:, None, None]
            truth = target[ids, 4::5].to(device)
            mean = (logits.softmax(-1)[..., None, None] * means).sum(1)
            error = (mean - truth).norm(dim=-1)
            nll = path_nll(
                logits[:, None], means[:, None], scales[:, None], truth[:, None]
            )
            errors.append(
                torch.stack(
                    (error.mean(1), error[:, -1], nll.expand(len(ids))), -1
                ).cpu()
            )
    return torch.cat(errors)
