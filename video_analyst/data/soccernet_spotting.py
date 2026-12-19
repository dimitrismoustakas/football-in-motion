"""SoccerNet half-match features and sparse (frame, class, visibility) annotations."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from SoccerNet import utils
from torch.utils.data import Dataset

SPOTTING_CLASSES: list[str] = [
    "Ball out of play",
    "Clearance",
    "Corner",
    "Direct free-kick",
    "Foul",
    "Goal",
    "Indirect free-kick",
    "Kick-off",
    "Offside",
    "Penalty",
    "Red card",
    "Shots off target",
    "Shots on target",
    "Substitution",
    "Throw-in",
    "Yellow card",
    "Yellow->red card",
]

NUM_CLASSES = len(SPOTTING_CLASSES)

_CLASS_TO_IDX = {name: i for i, name in enumerate(SPOTTING_CLASSES)}

VISIBILITY_TO_IDX: dict[str, int] = {
    "visible": 0,
    "not shown": 1,
    "shown": 0,
    "unshown": 1,
}


@dataclass(frozen=True)
class _HalfRef:
    features_dir: Path
    half: int

    @property
    def feature_path(self) -> Path:
        return self.features_dir / f"{self.half}_ResNET_TF2_PCA512.npy"


def event_rows(annotations, half, length, fps):
    rows = []
    for a in annotations:
        if int(a["gameTime"][0]) != half:
            continue
        index = round(float(a["position"]) / 1000 * fps)
        # A few labels at the end of a half exceed the feature grid by 1 or 2 steps.
        rows.append(
            (
                min(length - 1, index),
                _CLASS_TO_IDX[a["label"]],
                VISIBILITY_TO_IDX[a["visibility"]],
            )
        )
    return torch.tensor(rows, dtype=torch.long).reshape(-1, 3)


def held_out_games(fold):
    """Partition official training games once, keeping both halves together."""
    games = sorted(path.replace("\\", "/") for path in utils.getListGames("train"))
    np.random.default_rng(42).shuffle(games)
    return games[fold::3]


class SpottingDataset(Dataset):
    """Labeled SoccerNet-v2 matches in the requested official split."""

    def __init__(
        self,
        root: Path,
        split: str = "train",
        fps: float = 2.0,
        holdout_fold: int | None = None,
    ):
        self.fps = fps
        root = Path(root)
        if (root / "spotting").is_dir():
            root = root / "spotting"

        excluded = (
            set(held_out_games(holdout_fold)) if holdout_fold is not None else set()
        )
        games = sorted(Path(name) for name in utils.getListGames(split))
        self._halves = []
        for game in games:
            if game.as_posix() in excluded or not (root / game).is_dir():
                continue
            for half in (1, 2):
                self._halves.append(_HalfRef(root / game, half))

    def __len__(self) -> int:
        return len(self._halves)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ref = self._halves[idx]

        features = torch.from_numpy(np.load(ref.feature_path)).float()
        annotations = json.loads((ref.features_dir / "Labels-v2.json").read_bytes())[
            "annotations"
        ]
        events = event_rows(annotations, ref.half, len(features), self.fps)
        return {"features": features, "events": events}
