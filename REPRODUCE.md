# Reproduce the experiments

[Results and methods](RESULTS.md) · [Interactive demo](https://dimitrismoustakas.github.io/football-in-motion/)

Run commands from the repository root in a Python 3.11 environment. With [uv](https://docs.astral.sh/uv/), run `uv sync --locked --python 3.11`, then activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. With pip, use `python -m pip install -e .` in a fresh environment. The reported fits used PyTorch 2.10.0 and SoccerNet 0.1.62.

Choose [tracking](#tracking) or [broadcast events](#broadcast-events) independently. Training writes weights to `checkpoints/`. Commands that rebuild demo views update `docs/index.html` in place.

## Tracking

Install Git LFS and clone [the data repository](https://github.com/SkillCorner/opendata). The experiment used [revision `4340d27`](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656). Pass the directory containing `matches.json` and `matches/`.

```sh
git clone https://github.com/SkillCorner/opendata.git data/SkillCorner
git -C data/SkillCorner checkout 4340d27
git -C data/SkillCorner lfs pull
python -m scripts.defender_forecast data/SkillCorner/data train --motion
python -m scripts.defender_forecast data/SkillCorner/data test --motion
```

The commands above run fold 0 on CPU and save the three ensembles to `checkpoints/motion.pt`. Omit `--motion` to train the original two ensembles. To reproduce the pooled comparison, train both recipes with `--fold` set to 0, 1, 2, 3 and 4, then run the following command.

```sh
python -m scripts.defender_forecast data/SkillCorner/data compare
```

For automatic detection, prepare the 5 Hz inputs once and train both temporal networks in all five folds. The review commands use the corresponding five motion-graph checkpoints from above. Training uses CUDA when available.

```sh
python -m scripts.detect_runs data/SkillCorner/data prepare
python -m scripts.detect_runs data/SkillCorner/data train
python -m scripts.detect_runs data/SkillCorner/data test
python -m scripts.detect_runs data/SkillCorner/data review --match 2017461
```

`review` prints the alert time, estimated run interval, runner, defender and predicted endpoint using tracking and pass-target records. Removing all off-ball run annotations reproduced the same 200 ranked clips, scores and displayed forecast coordinates. Coordinates are in metres from the pitch centre, with attacking x increasing.

The pass reader reuses the observed XY and period arrays from `scripts.detect_runs ... prepare`. Train and evaluate all five folds, refresh the replay, or rank the options on a specific frame. The last command requires the match metadata and prepared tracking arrays. It can run with the dynamic event file absent.

```sh
python -m scripts.pass_receivers data/SkillCorner/data train
python -m scripts.pass_receivers data/SkillCorner/data test
python -m scripts.pass_receivers data/SkillCorner/data demo
python -m scripts.pass_receivers data/SkillCorner/data predict --match 1874553 --frame 5465 --passer 560983
```

The continuous forecast uses those same prepared arrays. Training fits the five match folds and the chronological split. `test` prints their scores and `demo` also embeds the fixed passages in the offline replay. To forecast at an arbitrary 10 Hz frame, supply the fixture and frame.

```sh
python -m scripts.pass_clock data/SkillCorner/data train
python -m scripts.pass_clock data/SkillCorner/data test
python -m scripts.pass_clock data/SkillCorner/data demo
python -m scripts.pass_clock data/SkillCorner/data predict --match 1874553 --frame 5465
```

At that frame the continuous model assigned 29.1% to any pass in the next second and 14.8% to its highest-ranked pair, A. Burke-Gilroy → K. Jelacic. SkillCorner tagged that pass five frames later. The same fixture and frame appear in the receiver-only example above.

### Tracking experiments

The commands above use the original clock. The following experiments write separate checkpoints and use the same five match folds and chronological split. Each test includes the original clock as a control. The [pass forecasting results](RESULTS.md#forecasting-passes-on-the-full-match-clock) describe the original fits.

```sh
python -m scripts.pass_clock data/SkillCorner/data train --model lanes
python -m scripts.pass_clock data/SkillCorner/data test --model lanes
python -m scripts.pass_clock data/SkillCorner/data train --model aligned
python -m scripts.pass_clock data/SkillCorner/data test --model aligned
python -m scripts.pass_clock data/SkillCorner/data train --model shared
python -m scripts.pass_clock data/SkillCorner/data test --model shared
python -m scripts.pass_clock data/SkillCorner/data predict --model shared --match 1874553 --frame 5465
python -m scripts.pass_receivers data/SkillCorner/data test --shared
python -m scripts.defender_forecast data/SkillCorner/data compare --shared
```

- `lanes` fits a receiver correction on the frozen clock. Measured defender distances, pressure and passing-lane clearance change the receiver probabilities. Each passer's total probability within one second stays fixed.
- `aligned` refits the original validation-selected families with one lateral reflection for all five samples, determined by the ball at decision time.
- `shared` uses that alignment and predicts a different receiver distribution for each half-second bin. It also learns possession, the first possession starting within two seconds, current run onsets, masked player locations and three possible paths per player per seed. The run score covers the first second of the run up to its end. Its 2 Hz frame average precision is separate from the 5 Hz detector's event recall. The defender comparison scores both models at 0.5, 1, 1.5 and 2 seconds.

### Body pose and tracking extensions

The two body-pose archives total 1.27 GB and stream directly from their ZIP files. The [provider’s Python helper](https://github.com/SkillCorner/opendata/blob/4340d274572876239c154c90bc507a9b3250a656/src/data/pose_loading.py) imports pandas. Install it with `uv pip install pandas` or `python -m pip install pandas` for this step, then run the following Python code from the repository root. [SkillCorner body-pose release](https://huggingface.co/datasets/SkillCorner/opendata-bodypose)

```python
import sys
sys.path.insert(0, "data/SkillCorner")
from src.data.pose_loading import BODYPOSE_DIR, download_match, verify_download

for match_id in (1925299, 1996435):
    archive = download_match(match_id, dest_dir=BODYPOSE_DIR / "raw")
    assert verify_download(archive)
```

```sh
python -m scripts.pose_forecast data/SkillCorner/data train
python -m scripts.pose_forecast data/SkillCorner/data compare
python -m scripts.build_tracking_review data/SkillCorner/data
```

Train the extensions after the original pass, run and five motion-graph checkpoints are available. Both pose archives are required for the passing-pose study. The open-play continuation command reproduces the separate augmentation comparison.

```sh
python -m scripts.pass_receivers data/SkillCorner/data history
python -m scripts.detect_runs data/SkillCorner/data context
python -m scripts.defender_forecast data/SkillCorner/data transfer
python -m scripts.defender_forecast data/SkillCorner/data history
python -m scripts.detect_runs data/SkillCorner/data calibrate
python -m scripts.pose_forecast data/SkillCorner/data passing
python -m scripts.build_tracking_review data/SkillCorner/data --advanced
python -m scripts.pass_receivers data/SkillCorner/data predict --history --match 1874553 --frame 5465 --passer 560983
python -m scripts.detect_runs data/SkillCorner/data scout --match 2017461
```

The pass command needs only the supplied carrier, match metadata and prepared tracking arrays. The run shortlist reads pass-target records for its post-match filter. It can rank alerts with every off-ball run annotation withheld. The experiments reuse previously inspected tracking folds and the previously inspected SoccerNet test split. Their evaluation measures performance on these competitions and fixtures.

The two `scripts.build_tracking_review` commands refresh the run and pose comparisons, then the shortlist, defender uncertainty and pass history.

### Hard-negative mining

After fitting the five defender history models, run the mined detector comparison. The mined detector keeps separate weights in `checkpoints/run-detector/mined`. After epochs 8 and 16 it replaces part of the movement sample with high-scoring false peaks from the training matches. Validation selects the epoch by runs recovered within 60 false alerts per 90 minutes. The post-match ranking compares raw and team–ball context alerts under both review candidate budgets.

```sh
python -m scripts.detect_runs data/SkillCorner/data train --mined
python -m scripts.detect_runs data/SkillCorner/data context --mined
python -m scripts.detect_runs data/SkillCorner/data calibrate --mined
python -m scripts.detect_runs data/SkillCorner/data scout --mined --match 2017461
```

## Broadcast events

The [SoccerNet-v2](https://www.soccer-net.org/data) experiments use the two ResNet-PCA512 feature arrays and `Labels-v2.json` in each `data/SoccerNet/spotting/<league>/<season>/<match>/` directory. The [downloader](scripts/download_spotting.py) requests only those three files. The models do not require video.

For a small training run, download one match per league from each official split to a separate directory.

```sh
python -m scripts.download_spotting --per-league 1 --data-root data/sample
python -m scripts.train_spotting --data-root data/sample --epochs 1 --checkpoint-dir checkpoints/sample
```

For the reported experiments, download all 500 matches. Evaluation needs every match in the requested split.

```sh
python -m scripts.download_spotting
python -m scripts.train_spotting --data-root data/SoccerNet/spotting --variant classwise --radius 6 --epochs 18 --seed 42 --num-workers 1 --checkpoint-dir checkpoints/spotting/classwise-42
python -m scripts.evaluate_spotting data/SoccerNet/spotting checkpoints/spotting/classwise-42/best.pt --expanded --split valid
```

Repeat with seeds 43 and 44 and their own checkpoint directories. For the one-pass runs, add `--no-sam` and use directories named `onepass-42`, `onepass-43` and `onepass-44`. For the matched shared-timing control, use `--variant shared` with SAM enabled and directories named `shared-42`, `shared-43` and `shared-44`. The combined ensemble uses the six class-specific checkpoints.

With those six checkpoints, train the context refiner, refresh the event demo and review the three strongest goal predictions for one match. Replace `<match directory>` with the folder containing its two feature arrays.

```sh
python -m scripts.refine_events data/SoccerNet/spotting
python -m scripts.evaluate_spotting data/SoccerNet/spotting --refined --split test --demo
python -m scripts.infer_spotting --game-dir "<match directory>" --refined --review Goal --topk 3
```

To score the same ensemble without the context refiner, pass its six checkpoints directly.

```sh
python -m scripts.evaluate_spotting data/SoccerNet/spotting checkpoints/spotting/classwise-42/best.pt checkpoints/spotting/classwise-43/best.pt checkpoints/spotting/classwise-44/best.pt checkpoints/spotting/onepass-42/best.pt checkpoints/spotting/onepass-43/best.pt checkpoints/spotting/onepass-44/best.pt --expanded --split test
```

Use `--shift-average` for four temporal alignments and `--no-offset` to disable timing corrections. For the first three models, use `--variant baseline`, `context` or `visibility`, `--radius 5 --epochs 10 --seed 42` and a distinct checkpoint directory. For unrefined models, use `--expanded` to reproduce the reported scores.

### Cross-fitted broadcast proposals

With the six original checkpoints available, each `--fit-fold` command trains six new models from initialization on 200 matches. Each model excludes both halves of the other 100 training matches. The refiner receives proposals only from the six models that excluded each match. Validation compares score features alone with the same features plus local ResNet-PCA embeddings. Validation, test and inference use the original full-training ensemble. The selected refiner is saved separately as `checkpoints/spotting/crossfit.pt`.

```sh
python -m scripts.refine_events data/SoccerNet/spotting --fit-fold 0
python -m scripts.refine_events data/SoccerNet/spotting --fit-fold 1
python -m scripts.refine_events data/SoccerNet/spotting --fit-fold 2
python -m scripts.refine_events data/SoccerNet/spotting --crossfit
python -m scripts.evaluate_spotting data/SoccerNet/spotting --refined crossfit --split valid
python -m scripts.infer_spotting --game-dir "<match directory>" --refined crossfit --review Goal --topk 3
```

To find the three highest-ranked goal timestamps in a match, run the command below. Supply the two feature files in the match directory. Labels are unnecessary. The same command accepts multiple checkpoints for ensemble inference.

```sh
python -m scripts.infer_spotting --game-dir "<match directory>" --checkpoint checkpoints/spotting/classwise-42/best.pt --review Goal --topk 3
```
