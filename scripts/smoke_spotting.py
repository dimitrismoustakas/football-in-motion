"""Run a forward pass, backpropagation and decoding on synthetic match halves."""

import torch

from video_analyst.data.soccernet_spotting import NUM_CLASSES
from video_analyst.models.spotting_model import (
    SpottingModel,
    build_dense_targets,
    decode_predictions,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    B, T, D = 2, 200, 512
    num_classes = NUM_CLASSES
    radius = 5

    model = SpottingModel(
        input_dim=D,
        num_classes=num_classes,
        hidden_dim=128,
        backbone_depth=3,
        backbone_blocks_per_stage=1,
        dropout=0.1,
        radius=radius,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    # Synthetic data
    features = torch.randn(B, T, D, device=device)
    events = torch.tensor(
        [[0, 20, 0, 0], [0, 80, 5, 1], [0, 150, 10, 0], [1, 50, 3, 0], [1, 120, 16, 0]],
        device=device,
    )
    valid = torch.ones(B, T, dtype=torch.bool, device=device)

    # Forward
    outputs = model(features)
    print(f"eventness_logits: {tuple(outputs['eventness_logits'].shape)}")
    print(f"class_logits:     {tuple(outputs['class_logits'].shape)}")
    print(f"offset:           {tuple(outputs['offset'].shape)}")

    # Build targets + loss
    targets = build_dense_targets(events, num_classes, radius, valid)
    print(f"pos_mask count: {targets.pos_mask.sum().item()}")

    losses = model.compute_losses(outputs, targets)
    print("Losses:")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")

    # Backward
    losses["loss_total"].backward()
    grad_norm = (
        sum(p.grad.norm().item() ** 2 for p in model.parameters() if p.grad is not None)
        ** 0.5
    )
    print(f"Grad norm: {grad_norm:.4f}")

    # Decode
    model.eval()
    with torch.no_grad():
        outputs = model(features)
        dets = decode_predictions(outputs, radius=radius)
    for b in range(B):
        print(f"\nBatch {b}: {len(dets[b])} detections")
        for d in dets[b][:5]:
            print(f"  t={d.t:.1f} class={d.c} score={d.score:.3f}")

    print("\nSmoke test PASSED")


if __name__ == "__main__":
    main()
