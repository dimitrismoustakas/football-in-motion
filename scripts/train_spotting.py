"""Train a temporal U-Net on SoccerNet-v2, one match half per sample."""

import argparse
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader

from video_analyst.data.soccernet_spotting import NUM_CLASSES, SpottingDataset
from video_analyst.models.spotting_model import (
    SpottingModel,
    build_dense_targets,
    class_offsets,
)


def spotting_pad_collate(batch):
    from torch.nn.utils.rnn import pad_sequence

    lengths = torch.tensor([len(b["features"]) for b in batch])
    return {
        "features": pad_sequence([b["features"] for b in batch], batch_first=True),
        "valid": torch.arange(lengths.max()) < lengths[:, None],
        "events": torch.cat(
            [
                torch.nn.functional.pad(b["events"], (1, 0), value=i)
                for i, b in enumerate(batch)
            ]
        ),
    }


def sharpness_step(model, loss, device):
    """SAM with radius 0.05. Replay the same dropout masks and temporal phase."""
    parameters = list(model.parameters())
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        losses = loss()
        losses["loss_total"].backward()
    with torch.no_grad():
        original = [p.clone() for p in parameters]
        norm = torch.stack([p.grad.norm() for p in parameters]).norm()
        scale = 0.05 / (norm + 1e-12)
        for p in parameters:
            p.add_(p.grad * scale)
    model.zero_grad(set_to_none=True)
    loss()["loss_total"].backward()
    with torch.no_grad():
        for p, value in zip(parameters, original):
            p.copy_(value)
    return losses


def run_epoch(
    model, loader, optimizer, device, max_batches=None, profiler=None, sam=True
):
    model.train(optimizer is not None)
    build = class_offsets if model.classwise else build_dense_targets
    running = {}
    n = 0
    with torch.set_grad_enabled(model.training):
        for batch in loader:
            x = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            targets = build(x["events"], model.num_classes, model.radius, x["valid"])

            def loss(x=x, targets=targets):
                return model.compute_losses(
                    model(x["features"]), targets, x["valid"], x["events"]
                )

            if model.training:
                optimizer.zero_grad(set_to_none=True)
                if model.classwise and sam:
                    losses = sharpness_step(model, loss, device)
                else:
                    losses = loss()
                    losses["loss_total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            else:
                losses = loss()
            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + v.detach()
            n += 1
            if profiler is not None:
                profiler.step()
            if max_batches is not None and n >= max_batches:
                break
    return {k: (v / n).item() for k, v in running.items()}


def main():
    parser = argparse.ArgumentParser(description="Train a SoccerNet action spotter")
    parser.add_argument("--data-root", type=str, default="data/SoccerNet/spotting")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="1 = one half per step (long sequences)",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--backbone-depth", type=int, default=4)
    parser.add_argument("--blocks-per-stage", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--radius", type=int, default=5, help="Positive window radius in timesteps"
    )
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/spotting")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )

    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--pin-memory", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--persistent-workers", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--prefetch-factor", type=int, default=2)

    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-max-batches", type=int, default=30)
    parser.add_argument("--profile-dir", type=str, default=None)
    parser.add_argument(
        "--variant",
        choices=["baseline", "context", "visibility", "shared", "classwise"],
        default="baseline",
    )
    parser.add_argument(
        "--no-sam",
        action="store_true",
        help="Use one gradient pass for the shared or classwise head",
    )
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


def train(args, holdout_fold=None):
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    pin_memory = (device.type == "cuda") if args.pin_memory is None else args.pin_memory

    root = Path(args.data_root)
    train_ds = SpottingDataset(
        root, split="train", fps=args.fps, holdout_fold=holdout_fold
    )
    val_ds = SpottingDataset(root, split="valid", fps=args.fps)
    print(f"Train: {len(train_ds)} halves | Val: {len(val_ds)} halves")

    loader_kwargs: dict = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": pin_memory,
        "collate_fn": spotting_pad_collate,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = args.persistent_workers
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    sample = train_ds[0]
    input_dim = sample["features"].shape[-1]
    print(f"Input dim D={input_dim}, T={sample['features'].shape[0]}")

    model = SpottingModel(
        variant=args.variant,
        input_dim=input_dim,
        num_classes=NUM_CLASSES,
        hidden_dim=args.hidden_dim,
        backbone_depth=args.backbone_depth,
        backbone_blocks_per_stage=args.blocks_per_stage,
        dropout=args.dropout,
        radius=args.radius,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Keep shuffling and dropout independent of the auxiliary head initialization.
    torch.manual_seed(args.seed)
    best_val_loss = float("inf")

    if args.profile:
        profile_dir = (
            Path(args.profile_dir) if args.profile_dir else (ckpt_dir / "profile")
        )
        profile_dir.mkdir(parents=True, exist_ok=True)

        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)

        print(f"Profiling {args.profile_max_batches} train batches -> {profile_dir}")
        with profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            run_epoch(
                model,
                train_loader,
                optimizer,
                device,
                max_batches=args.profile_max_batches,
                profiler=prof,
                sam=not args.no_sam,
            )

        trace_path = profile_dir / "trace.json"
        prof.export_chrome_trace(str(trace_path))
        sort_key = (
            "self_cpu_time_total" if device.type != "cuda" else "self_cuda_time_total"
        )
        print(prof.key_averages().table(sort_by=sort_key, row_limit=30))
        print(f"Wrote Chrome trace: {trace_path}")
        return

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            max_batches=args.max_train_batches,
            sam=not args.no_sam,
        )
        val_metrics = run_epoch(
            model, val_loader, None, device, max_batches=args.max_val_batches
        )
        scheduler.step()

        print(
            f"Epoch {epoch:3d} | "
            f"train_total={train_metrics.get('loss_total', 0):.4f} "
            f"cls={train_metrics.get('loss_class', 0):.4f} "
            f"offset={train_metrics.get('loss_offset', 0):.4f} | "
            f"val_spotting={val_metrics['loss_spotting']:.4f}"
        )

        if val_metrics["loss_spotting"] < best_val_loss:
            best_val_loss = val_metrics["loss_spotting"]
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "val_loss": best_val_loss,
                    "args": vars(args),
                },
                ckpt_dir / "best.pt",
            )
            print(f"  -> saved best checkpoint (val_loss={best_val_loss:.4f})")

    print("Training complete.")


if __name__ == "__main__":
    main()
