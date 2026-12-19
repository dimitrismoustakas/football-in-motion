# Football in motion

**[Try the interactive demo](https://dimitrismoustakas.github.io/football-in-motion/#passes)** · [Results and methods](RESULTS.md) · [Reproduce the experiments](REPRODUCE.md)

Can you pick the intended receiver half a second before a pass? Choose a teammate in the **Pass reader**, then press **Reveal** to see where the ball went and how the model ranked your choice.

The demo runs in your browser with recorded tracking and precomputed predictions. For offline use, open `docs/index.html` from a local checkout.

## Explore the experiments

| Demo | What the model sees | What it predicts |
| --- | --- | --- |
| [Live passes](https://dimitrismoustakas.github.io/football-in-motion/#live) | Player and ball observations up to the current frame | Whether a pass will happen in the next 0.5, 1 or 2 seconds, who will pass and to whom |
| [Pass reader](https://dimitrismoustakas.github.io/football-in-motion/#passes) | A known ball carrier and the previous minute of tracking | The intended receiver, including teammates who have left the picture |
| [Run finder](https://dimitrismoustakas.github.io/football-in-motion/#finder) | Movement at 5 Hz, then two more seconds for post-match review | When a run starts and which runs in behind went untargeted |
| [Defender tracking](https://dimitrismoustakas.github.io/football-in-motion/#tracking) | The runner, nearby players and ball at the start of a run | The nearest outfield opponent’s path over the next two seconds |
| [Event detection](https://dimitrismoustakas.github.io/football-in-motion/#spotting) | Broadcast features from a complete half | Timestamps for 17 event classes, including events that occurred off camera |

## Selected results

The tracking experiments held out entire matches across 20 A-League Men fixtures. The broadcast study used 100 SoccerNet-v2 test matches. The [full results](RESULTS.md) include baselines, sample sizes and details of how the splits were used.

- **Pass forecasting.** Across 236,316 half-second decisions, the model reached 45.01% average precision for a pass within one second. When a pass with a named target followed in that window, the correct pair ranked in the top three 72.87% of the time.
- **Receiver choice.** Given the passer and a frame half a second before release, the model ranked the intended receiver first on 52.92% of 11,607 passes. It identified 626 of 2,269 receivers who were out of view.
- **Run review.** Reviewing ten alerts per match found 76 of the 410 annotated untargeted runs in behind. That is 38% precision across 200 reviews.
- **Defender movement.** Across 7,405 runs, mean position error after two seconds was 1.826 m with the motion-corrected graph model and 2.155 m with the defender alone.
- **Event review.** Reviewing the three highest-ranked goal timestamps per match found 226 of 337 goals in 300 reviews.

## Run locally

With [uv](https://docs.astral.sh/uv/), run these commands from a terminal. The tests and the synthetic training and decoding example run on CPU without match data or trained weights.

```sh
git clone https://github.com/dimitrismoustakas/football-in-motion.git
cd football-in-motion
uv sync --locked --python 3.11
uv run python -m unittest discover -s tests
uv run python -m scripts.smoke_spotting
```

For training, start with the [tracking](REPRODUCE.md#tracking) or [broadcast](REPRODUCE.md#broadcast-events) instructions. The [scripts](scripts) run the experiments, [data modules](video_analyst/data) build inputs and targets, and [models](video_analyst/models) implement the PyTorch networks. Full datasets and model checkpoints are separate from this repository.

## Credits

By [@dimitrismoustakas](https://github.com/dimitrismoustakas).

Tracking excerpts come from [SkillCorner Open Data](https://github.com/SkillCorner/opendata) and the [body pose release](https://huggingface.co/datasets/SkillCorner/opendata-bodypose). The demo includes the [SkillCorner license notice](https://github.com/SkillCorner/opendata/blob/master/LICENSE). The action spotting experiments use [SoccerNet-v2](https://www.soccer-net.org/tasks/action-spotting) under its [research use terms](https://www.soccer-net.org/faq).
