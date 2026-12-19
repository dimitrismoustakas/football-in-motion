"""Fit the one-second receiver correction on top of a frozen clock ensemble."""

import torch
from torch.nn import functional as F

from video_analyst.models.pass_clock import distribution
from video_analyst.models.pass_lanes import LaneCorrection, choices


@torch.no_grad()
def examples(bank, models, rows):
    y = bank.target[rows]
    rows = rows[(y[:, 0] < 2) & (y[:, 2] >= 0)]
    samples = []
    for batch in rows.split(256):
        inputs = bank.inputs(batch, aligned=False)
        now = inputs[0][:, 0]
        src, dst = bank.target[batch, 1:3].T
        ix = torch.arange(len(batch), device=batch.device)
        ix = ix[now[ix, src, 0].bool()]
        joint = distribution(models, inputs)[2]
        x, lp = choices(inputs, joint, ix, src[ix])
        label = torch.where(now[ix, dst[ix], 0].bool(), dst[ix], bank.width)
        samples.append((x, lp, label))
    return tuple(torch.cat(v) for v in zip(*samples))


def fit_correction(train, valid, seed):
    torch.manual_seed(seed)
    x, lp, y = train
    net = LaneCorrection().to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 18)
    best = float("inf")
    for _ in range(18):
        net.train()
        for ids in torch.randperm(len(x), device=x.device).split(384):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(x[ids], lp[ids]), y[ids]).backward()
            opt.step()
        scheduler.step()
        net.eval()
        with torch.no_grad():
            nll = F.cross_entropy(net(*valid[:2]), valid[2]).item()
        if nll < best:
            best = nll
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    print(
        f"Lane correction seed {seed}, validation receiver log loss {best:.5f}",
        flush=True,
    )
    return state
