"""Download SoccerNet-v2 labels and ResNet features for both halves of each match."""

import argparse
from collections import Counter
from pathlib import Path

from SoccerNet.Downloader import SoccerNetDownloader
from SoccerNet.utils import getListGames

FILES = ["Labels-v2.json", "1_ResNET_TF2_PCA512.npy", "2_ResNET_TF2_PCA512.npy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=Path("data/SoccerNet/spotting")
    )
    parser.add_argument(
        "--per-league", type=int, help="Limit games per league in each split"
    )
    args = parser.parse_args()
    downloader = SoccerNetDownloader(LocalDirectory=str(args.data_root))
    for split in ("train", "valid", "test"):
        counts = Counter()
        for game in getListGames(split):
            league = Path(game).parts[0]
            if args.per_league is not None and counts[league] >= args.per_league:
                continue
            downloader.downloadGame(game=game, files=FILES, spl=split)
            for name in FILES:
                path = args.data_root / game / name
                if not path.is_file():
                    raise FileNotFoundError(path)
            counts[league] += 1
        print(f"{split} {counts.total()} matches")


if __name__ == "__main__":
    main()
