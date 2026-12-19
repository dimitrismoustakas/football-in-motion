"""Refresh the automatic-run replay and pose comparison in the offline demo."""

import argparse
import re
from pathlib import Path

import orjson
import torch

from scripts import detect_runs, pose_forecast
from video_analyst.data.run_detection import RunMatch
from video_analyst.data.skillcorner import split_matches

DEMO = Path("docs/index.html")


def run_review(root):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detections = []
    for fold in range(5):
        split = split_matches(root, fold)
        matches = {i: RunMatch(root, i) for i in split["test"]}
        for match in matches.values():
            match.open_inputs()
        detections.extend(detect_runs.load_fold(matches, split, fold, device))
    metrics = detect_runs.report(detections)
    rows = detect_runs.review_results(detections, root)
    return {
        "detector": metrics,
        **detect_runs.report_review(rows),
        "matches": [
            {k: row[k] for k in ("id", "fixture", "date", "pitch", "picks")}
            for row in sorted(rows, key=lambda row: row["date"])
        ],
    }


def read_demo_data(block):
    html = DEMO.read_text(encoding="utf-8")
    return orjson.loads(
        re.search(
            rf'<script id="{re.escape(block)}" type="application/json">(.*?)</script>',
            html,
            re.DOTALL,
        )[1]
    )


def write_demo_data(block, data):
    html = DEMO.read_text(encoding="utf-8")
    payload = (
        orjson.dumps(data, option=orjson.OPT_NON_STR_KEYS)
        .decode()
        .replace("<", "\\u003c")
    )
    pattern = (
        rf'(<script id="{re.escape(block)}" type="application/json">).*?(</script>)'
    )
    html, count = re.subn(
        pattern, lambda m: m[1] + payload + m[2], html, flags=re.DOTALL
    )
    if count != 1:
        raise ValueError(f"Expected one {block} block in {DEMO}")
    DEMO.write_text(html, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--advanced",
        action="store_true",
        help="Refresh the fitted run shortlist, movement uncertainty and pass history",
    )
    args = parser.parse_args()
    root = args.root
    torch.set_num_threads(1)
    if args.advanced:
        from scripts import defender_local, pass_pose, receiver_history, run_context

        defender_local.build_demo(root)
        run_context.scout(root, demo=True)
        receiver_history.build_demo(
            root, "cuda" if torch.cuda.is_available() else "cpu"
        )
        pass_pose.compare_pass_pose(root, demo=True)
        return
    runs = run_review(root)
    manifest = orjson.loads((root / "bodypose/MANIFEST.json").read_bytes())
    pose = pose_forecast.compare(
        root, list(map(int, manifest["matches"])), Path("checkpoints/pose-base.pt")
    )
    write_demo_data("review-data", {"runs": runs, "pose": pose})


if __name__ == "__main__":
    main()
