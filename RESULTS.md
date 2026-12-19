# Results and methods

[Interactive demo](https://dimitrismoustakas.github.io/football-in-motion/) · [Run the experiments](REPRODUCE.md)

- [Forecasting passes on the full match clock](#forecasting-passes-on-the-full-match-clock)
- [Reading the next pass](#reading-the-next-pass)
- [Finding untargeted runs in behind](#finding-untargeted-runs-in-behind)
- [Forecasting defensive movement](#forecasting-defensive-movement)
- [Spotting events in broadcast footage](#spotting-events-in-broadcast-footage)

## Forecasting passes on the full match clock

Every half-second, the model estimates the probability of a pass within 0.5, 1 and 2 seconds. It ranks directed pairs such as “left back → left winger” with an unconditional probability, so a quiet spell can give every pair a low score. The replay starts 15 minutes into each half of every match. Its opening fixture is the first by ID with the ball measured at the start of the passage. Scrub through play, select a pair to see their measured positions and reveal the next tagged pass. Dashed rings identify earlier observations and give their age. [Open Live passes](https://dimitrismoustakas.github.io/football-in-motion/#live)

The study has **236,316 decisions** across both playing periods of 20 A-League matches, including stoppages. Each target is the first pass released strictly after the decision. The final two seconds of each half are reserved for observing outcomes. Of the 31,745 decisions followed by a pass within one second, **9,079** occurred before the eventual passer's annotated possession began. The model receives measured player and ball coordinates up to the decision, team membership, pitch direction and roster roles. A player last seen within a minute remains eligible. The event file supplies training targets and evaluation answers. [SkillCorner tracking and event fields](https://github.com/SkillCorner/opendata)

| Held-out forecast at one second | Pass timing, average precision | Timing, Brier score ↓ | Named pair first | Pair in top three |
|---|---:|---:|---:|---:|
| Match-independent rate from each training split | 13.03% | 0.11634 | — | — |
| Ball visibility and player count | 22.34% | 0.10582 | — | — |
| Linear model | 31.57% | 0.10016 | 35.45% | 64.65% |
| Neural, current scene | 41.91% | 0.09271 | 40.75% | 71.15% |
| Neural, tracking history | 44.78% | 0.08997 | 41.90% | 72.36% |
| Neural, history with possession supervision | 44.44% | 0.09024 | 41.94% | 72.55% |
| Validation-selected ensemble | **45.01%** | **0.08976** | **42.12%** | **72.87%** |

The timing columns include the full clock. The pair columns include the **31,741** decisions followed by a pass with a named target inside one second. The selected ensemble put **13,368** correct pairs first and **23,129** in the top three. Its first-choice gain over the current-scene network was 1.37 percentage points (paired 95% interval 1.01–1.73). On the four latest fixtures, the chronological evaluation reached **43.67%** timing average precision and **68.17%** top-three pair accuracy.

The high-confidence alerts caught **591 distinct passes in 1,203 calls**. They identified both players a median of **0.4 seconds** before the recorded release. That is **49.1% precision**, **28.0 false alerts per 90 minutes** and **3.68% coverage** of the 16,069 passes with a named target. The mean predicted probability among the alerts was 39.6%, below the observed hit rate. This operating point produces a selective clip list.

The eventual passer ranked first **74.28%** of the time before their tagged possession began and **96.62%** after it began. Top-three pair accuracy was **57.99%** on the 9,077 named decisions in the first group and **78.83%** on the other 22,664. SkillCorner supplied a change in expected possession value for 14,992 of 16,072 attempts. Using the training fixtures' upper quartile as the cutoff, top-three accuracy was **69.43%** on 7,485 higher-value decisions and **76.60%** on the remaining 22,141 decisions with a measured value. Possession tags and recorded pass values define these evaluation groups.

Four conditional half-second hazards give a distribution over the time of the first pass and survival through two seconds. A permutation-equivariant player network estimates the passer for each time bin and a distribution over that player's teammates. One additional sender outcome and one additional receiver outcome retain probability for players outside the observation history. A pass with an unlabelled target contributes its timing and sender likelihood. The one-second pair scores sum the first two bins and average the full joint probabilities across fitted models. This factorization of event time and event attributes also appears in football point-process research. [Narayanan, Kosmidis and Dellaportas, 2023](https://doi.org/10.1093/jrsssc/qlad085)

Five folds hold out four entire matches each. In each fold, 12 matches train the models and four select their checkpoints and ensemble by joint log loss. A camera-visibility control estimates pass rates using only the number of players detected and whether the ball is visible. The linear control adds ball motion, individual player features and pair geometry. The neural controls compare the current scene with five observations spanning four seconds, with and without auxiliary supervision of current possession. The current scene already includes last-seen ages and short-term velocities. A separate chronological evaluation trains on the earliest 12 fixtures, selects on the next four and evaluates on the latest four. All fixtures belong to the same season and league.

Each neural model has 17,809 parameters. Two seeds fit each neural variant. The validation comparison includes each family and equal mixtures of two families. In 60 checks across four fixtures, single-frame inference from the available prefix reproduced the whole-match probabilities. With models loaded and tracking already prepared, median forecast time was 17 ms on one i7-9850H CPU thread and the 95th percentile was 22 ms.

The alert rule uses the highest probability of any single named pair in the coming second. Validation chooses among 251 upper-tail score quantiles to maximize correct alerts within a budget of 30 false alerts per 90 minutes. After an alert, the clock waits one second before it can fire again. A hit requires both players and the first pass within that interval, so one release can count once. The ranking analysis separately scores all half-second decisions followed by a named pass within one second. A single pass can contribute two decisions there. Paired 95% intervals resample complete fixtures 10,000 times with the fitted models held fixed.

## Reading the next pass

Freeze a possession half a second before release and pick the teammate the passer will target. The **Pass reader** remembers teammates seen in the preceding minute. Select one to inspect the passing lane or, for someone who has left the picture, their last measured position and its age. Reveal the target to see the probabilities and replay the recorded movement. Alternative pass outcomes are unknown. [Open the pass reader](https://dimitrismoustakas.github.io/football-in-motion/#passes)

The study uses the football release from SkillCorner × PySport Analytics Cup 2.0. Across the 20 matches, 16,069 of 16,072 passes have an annotated intended teammate. On 12,060 the passer already had possession at the half-second cutoff. The carrier was detected on **11,607**, which form the evaluation cohort. It includes 10,096 completed, 1,480 unsuccessful and 31 offside passes. The event annotation supplies the passer and release time for evaluation. At inference, the ranker receives a carrier, frame and observed tracking history. [Competition datasets](https://pysport.org/analytics-cup/editions/analytics-cup2/datasets) · [SkillCorner football data](https://github.com/SkillCorner/opendata)

### Naming a teammate who has left the picture

Of the 2,269 intended receivers missing at the freeze, **2,092** had appeared in the preceding minute of the same half. The model starts with the freeze-frame probabilities. A control divides the unobserved probability equally among recently seen teammates and one residual outcome. A shared neural network then learns to adjust all option probabilities using location and velocity at the last observation, its age, recent coverage, roster position and the carrier’s current motion. It uses no player names, player IDs as features, future substitutions or extrapolated positions. Three seeds train on each fold’s training fixtures. Its validation fixtures select the blend with the equal-allocation control by log loss. All five selected the learned model.

| Receiver choices on the same 11,607 passes | Named first | Named in top three | First on 2,269 unobserved targets | Log loss |
|---|---:|---:|---:|---:|
| Freeze frame, pooling unobserved teammates | 49.43% | 74.06% | 0% | 1.164 on pooled labels |
| Past minute, equal allocation | 50.04% | 79.20% | 5.24% | 1.460 on expanded labels |
| Past minute, learned allocation | **52.92%** | **83.97%** | **27.59%** | **1.339 on expanded labels** |

The minute model put the correct name first **6,143** times and in its top three **9,746** times. It named **626** off-screen targets first and **1,459** in the top three. Among targets visible at the freeze, first-choice accuracy fell from 61.44% to 59.08%. Across all passes the net gains were **3.50 points** for first choice and **9.91 points** for the top three. Paired 95% intervals from 10,000 resamples of the 20 matches were **3.01–4.01** and **8.45–11.24** points, conditional on the fitted models.

### Can the passer’s body reveal the intended receiver?

Fit a correction on one of the two pose fixtures and apply it to the other. The underlying tracking models were fitted and selected outside the destination fixture. The position control uses the passing angle relative to the carrier’s motion, distance and observation age. Its paired model also receives the direction of the passer’s shoulders and hips at three times before release. Both choose regularization by swapping the two halves of the source fixture. Coverage requires observed shoulder and hip axes at the freeze.

| Held-out fixture | Covered / eligible | Tracking history only | Position correction | Position and pose | Position and pose, log loss |
|---|---:|---:|---:|---:|---:|
| Brisbane vs Perth | 656 / 661 | 54.27% | 54.27% | **56.86%** | 1.340 |
| Sydney vs Adelaide | 616 / 623 | 51.62% | 51.95% | **54.38%** | 1.295 |

Pose added 32 correct first choices across the 1,272 covered passes compared with the matched position correction. The replay offers the pose model on examples with measured joints. Transfer to further fixtures is untested.

### Freeze-frame controls

| Model | Intended teammate ranked first | In the first three | Log loss |
|---|---:|---:|---:|
| Nearest visible teammate | 22.68% | 58.64% | — |
| Linear choice model, both teams | 40.79% | 69.49% | 1.473 |
| Neural, attacking players and ball | 45.28% | 71.64% | 1.327 |
| Neural, adding defensive spacing | 49.38% | 73.79% | 1.168 |
| Neural, adding attention over individual defenders | **49.46%** | 73.95% | 1.166 |
| Selected on validation in each fold | 49.43% | **74.06%** | **1.164** |

The ranking contains visible teammates. All **2,269 unobserved intended receivers** count as misses for the named-player metrics. The probabilistic models can also assign mass to an unobserved teammate. Log loss scores the complete distribution. The validation-selected model put the correct name first **5,737** times and in its top three **8,596** times. First-choice accuracy was 52.54% on completed passes and 28.65% on unsuccessful passes. When it assigned a named teammate at least 50% probability, that teammate was the target **3,716 times in 5,472 calls** (67.9%, mean predicted probability 68.4%).

The matched neural comparison isolates the contribution of defensive spacing. The same candidate-scoring network gains **4.09 percentage points** in first-choice accuracy when given defender positions and movement. A paired bootstrap over whole matches gives a 95% interval of **3.32–4.80 points** across 10,000 resamples, conditional on the fitted models. Attention over individual defenders adds only 0.09 points over the spacing features. The 20 fixtures share a league and include repeat teams.

| Tracking cutoff | Named top-1 on the same 8,944 passes | Named top-1 on the 6,831 whose target was visible at all three times |
|---|---:|---:|
| 1.0 s before release | 41.13% | 53.43% |
| 0.5 s before release | 49.03% | 61.63% |
| 0.1 s before release | 53.39% | 65.55% |

This timing comparison keeps the half-second models fixed. The passer had possession by the first cutoff and was visible at all three. The second column includes changes in receiver visibility over time. The third follows the same visible targets throughout.

Each visible teammate receives a score from a shared network. The inputs describe positions, velocity over the preceding 0.4 and 0.8 seconds and observation flags. Defensive features include nearest-opponent separation, distance to the passing segment and movement relative to it. The attention variant also learns a weighted summary of individual defender–receiver pairs. The output is a softmax over available options. The attacking-only control zeros the defensive channels. Player names, pass direction at release, pass outcome and provider pass scores are excluded from the input.

Each fold trains on 12 fixtures, selects on four and tests on four. Each neural variant averages seeds 42–44 after selecting each epoch by validation log loss. The final choice compares the two defender-aware ensembles and their equal blend by validation log loss. Three folds chose the blend and two chose attention. The 100 demo plays come from the middle of successive chronological fifths of each match's eligible passes, independently of the model scores.

## Finding untargeted runs in behind

The detector scans both teams at 5 Hz. At the first alert for a player, it selects the nearest observed outfield opponent and forecasts two seconds of movement. After the play, a second model ranks the alerts for review. In the [Run finder](https://dimitrismoustakas.github.io/football-in-motion/#finder), select any of the 20 fixtures, choose a ranked alert and reveal the observed response.

Each match is held out once. A hit identifies the correct runner between the tagged onset and the earlier of one second later or the run's end. Each of the **9,898 tagged off-ball runs** counts once in the denominator, including runs with missing tracking. For each model and fold, the four validation matches set the threshold that recovers the most runs within the false-alert budget. Duration includes stoppage time.

| Validation budget, false alerts per 90 | Model | Runs found | Recall | Precision | Held-out false alerts per 90 |
|---:|---|---:|---:|---:|---:|
| 30 | Speed rule | 30 | 0.3% | 4.6% | 28.4 |
| 30 | Neural detector | 1,030 | 10.4% | 63.0% | 27.6 |
| 60 | Speed rule | 53 | 0.5% | 4.1% | 57.3 |
| 60 | Neural detector | **1,790** | **18.1%** | **59.0%** | **56.7** |
| 120 | Speed rule | 209 | 2.1% | 7.4% | 119.2 |
| 120 | Neural detector | 2,711 | 27.4% | 52.5% | 112.1 |

The detector can also measure the closest observed player to the ball on each team, how recently anyone was within three metres, and how the difference in proximity changed over one and four seconds. A logistic correction learned on the training fixtures combines those signals with each causal alert score. The four validation fixtures recalibrate each threshold under the same false-alert budget and choose between the original and corrected scores. All five folds selected the correction at each budget.

| Validation budget, false alerts per 90 | Runs found with team–ball proximity | Recall | Precision | Held-out false alerts per 90 |
|---:|---:|---:|---:|---:|
| 30 | 1,138 | 11.5% | 65.6% | 27.2 |
| 60 | **1,921** | **19.4%** | **60.4%** | **57.5** |
| 120 | 2,906 | 29.4% | 53.6% | 115.0 |

At the 60-alert budget, matched neural alerts had a median delay of **0.3 s**. Of 3,032 alerts, 2,911 had enough history to issue a defender forecast. Across all 2,622 forecasts with a fully observed response, mean two-second error was **1.949 m** for the graph and **2.887 m** for constant velocity using the previous tracking step.

For 1,684 correctly detected runs, both the alert and the tagged onset had enough history to issue a forecast. The selected defender was the same in 1,601. With both responses fully observed, the paired comparison covered 1,520 runs. Forecasting two seconds from the alert gave **1.969 m** mean error versus **1.865 m** for two seconds from the tagged start. The two endpoints are separated by the detection delay.

| Post-match review budget | Reviewed | Confirmed untargeted runs in behind | Review precision | Recall of 410 tagged runs | Hits using only the score at onset |
|---|---:|---:|---:|---:|---:|
| Top 3 per match | 60 | **27** | **45.0%** | 6.6% | 14 |
| Top 10 per match | 200 | **70** | **35.0%** | 17.1% | 44 |

The new post-match ranker trains on alerts produced by the detector. It uses the two original model scores, team–ball proximity and movement at the alert, one and two seconds later. Each validation fold selects between candidate pools from the original detector’s 60- and 120-alert budgets and between the original and learned rankings. Selection maximizes hits in ten reviews, breaking ties on three. The resulting shortlist found **33 of 60** in three reviews per match (55% precision), and **76 of 200** in ten (38%). The paired match intervals for the gains over the original shortlist are −1.7 to +21.7 and 0 to +6.5 percentage points. The fixed 120-budget learned ranker found 32 and 82, respectively. The demo defaults to the validation choice.

Of the 200 shortlisted plays, 175 supplied a complete defender response for scoring. At these automatic alerts, mean endpoint error was **2.113 m** for the three-second model and **2.138 m** for the original graph. The circle calibrated on annotated onsets covered 112 of 175 endpoints (64.0%). This prompted a second, exploratory calibration. Each fold used its ten highest-ranked alerts per validation match and the observed endpoint-error-to-radius ratios. The multiplier was the ratio at rank `ceil(0.8 × (n + 1))` among the fold’s n sorted validation ratios. The resulting circles covered **146 of 175** held-out endpoints (83.4%) at a mean radius of **3.27 m**. A fixed radius fitted on the same validation shortlists covered 145 (82.9%) at 3.28 m. With all off-ball run annotations removed, the 200 selected clips, rankings, forecast paths and radii reproduced exactly.

The ranker observes up to two seconds after each alert. Both rankings remove candidates if a recorded pass targeted the runner between the estimated start and end of the run. Of the 2,555 remaining alerts, 148 matched an annotated untargeted run in behind. At three reviews per match, the second ranking increased precision by 21.7 percentage points. At ten, the gain was 13.0 points. The respective 95% intervals were 6.7–36.7 and 7.5–18.5 points across 10,000 paired resamples of the 20 matches, conditioning on the fitted models. The task measures retrieval. Whether passing to a runner would have been worthwhile is a separate football judgment.

The detector and post-match ranker each average three dilated temporal convolution networks with 16,124 parameters per network. Each takes 15 samples of player and ball movement, separation from nearby players and distance to the second-deepest visible opponent. The detector's last sample is the alert frame. Each sample's velocity uses earlier observations. Both networks learn onset, subtype and run timing from the 12 training matches per fold. Evaluation replays complete matches offline in time order for each player. The speed rule combines current speed, its positive change over 0.4 s and one quarter of forward speed. Both detectors alert on a threshold crossing and impose a two-second lockout per runner. Pass-target records enter only the post-match filter. In match 1953632, six run labels for Michael Ghossaini use a different player ID from his roster and tracking records. The detector evaluation reconciles those IDs.

## Forecasting defensive movement

The [tracking replay](https://dimitrismoustakas.github.io/football-in-motion/#tracking) selects the nearest detected outfield opponent at the annotated start of an off-ball run. The models predict that player's location every 100 ms for two seconds. The defender-only model sees one second of the player's own movement and pitch location. The pair adds the runner. The full graph adds the other visible players and ball. All have the same four-head attention architecture and predict corrections to a constant-velocity path.

Each of the 20 [SkillCorner Open Data](https://github.com/SkillCorner/opendata) matches is scored once using weights trained and selected on other matches. Errors below are pooled over **7,405 runs**. Path error averages Euclidean distance across all 20 steps. Endpoint error measures it at two seconds.

| Model | Mean path error | Mean endpoint error |
|---|---:|---:|
| Constant velocity over the previous second | 1.918 m | 4.252 m |
| Constant velocity over the previous 0.1 s | 1.237 m | 3.124 m |
| Original defender only | 0.827 m | 2.255 m |
| Original graph | 0.769 m | 2.038 m |
| Defender only, revised | 0.783 m | 2.155 m |
| Defender and runner, revised | 0.742 m | 2.036 m |
| Graph, revised | **0.676 m** | **1.837 m** |
| Graph with three-second motion correction | **0.672 m** | **1.826 m** |

A motion correction works in the defender’s direction of travel. It observes sampled movement of the defender, runner and ball over one or three seconds, plus the frozen graph’s forecast. It predicts three correction points at 0.5, 1 and 2 seconds and interpolates between them. The full cohort stays in the evaluation when older samples are missing. All five validation folds chose the three-second, three-seed model. The one-second control reached 1.828 m mean endpoint error. The three-second version improved on the original motion graph by **1.09 cm**, with a paired match 95% interval of **0.74–1.43 cm**.

An independent continuation experiment also sampled **13,791** open-play windows across the 20 fixtures. Each training fold used only its own fixtures. Continuing on tagged runs alone scored 1.836 m. Adding open-play examples scored 1.838 m. The validation choice among the two, their blend and the incumbent scored 1.837 m.

For the uncertainty circle, a network learns the scale of the two-second error from movement and geometry on the training fixtures. The validation errors set the multiplier for 80% coverage. The conditional circle contained **80.22%** of held-out endpoints at a mean radius of **2.67 m**. The fixed-radius control covered 79.77% at 2.69 m. The 80% quantile loss fell from 0.372 to 0.357 m.

The revised graph cut endpoint error by **14.8%** relative to the defender alone, **9.8%** relative to the pair and **9.9%** relative to the original graph. It beat each in all 20 matches. At one second its mean error was 0.480 m and its 90th percentile was 0.889 m. By two seconds the 90th percentile reached 3.401 m.

| Runs | Count | Defender only | Pair | Graph | Reduction vs defender only, 95% interval | Reduction vs pair, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| All | 7,405 | 2.155 m | 2.036 m | 1.837 m | 0.318 m [0.300, 0.338] | 0.199 m [0.181, 0.217] |
| In behind, untargeted | 278 | 2.072 m | 2.115 m | 1.883 m | 0.189 m [0.112, 0.275] | 0.232 m [0.156, 0.318] |

For untargeted runs in behind, the pair alone had slightly higher mean error than the defender-only model. The graph beat the pair in 19 of 20 matches and the defender-only model in 16. Intervals use 10,000 paired bootstrap draws of whole matches, conditioning on the fitted models. The matches are all from A-League Men and include repeat teams. These are exploratory within-league estimates.

- SkillCorner supplies the runner and retrospective run onset. Both featured players must be detected throughout the preceding second and the opponent throughout the forecast. Choose the opponent before filtering on future visibility. Extrapolated coordinates are excluded. Proximity cannot establish marking responsibility.
- In fold 0 the four latest matches other than the previously inspected match 2017461 form the test set. Match 2017461 is in validation. Rotate the match list four places per fold, always using 12 training, four validation and four test matches. Later folds can train on matches played after the held-out ones.
- In fold 0 there are 4,670 training, 1,401 validation and 1,334 test runs. Three test matches involved Western United. Mean endpoint error on those four matches fell from 2.083 m for the original graph to 1.902 m for the revised graph.
- The revision adds a cubic fit to observed positions and relative motion features. Each epoch includes the original nearest-opponent examples and an equally sized random sample of other fully observed outfield opponents from the training windows. The revised models average predictions across pitch reflections.
- Neural results average seeds 42, 43 and 44. Validation endpoint error selects the epoch per seed and the velocity window per fold. The motion features, additional examples and reflection averaging were evaluated together. The revised self, pair and graph differ only in which actors they can see.

### Do shoulder and hip directions improve the forecast?

Two of the same fixtures have 25 Hz joint measurements. A fresh three-seed graph trained on the other 18 matches supplies a fixed position forecast. A ridge regression learns a correction on one pose fixture and predicts the other, then the fixtures swap roles. The position control sees recent velocity, the runner's relative position, the graph forecast and joint coverage. Its matched pose model also sees the directions perpendicular to the shoulder and hip axes over three intervals in the previous second. Both fit corrections in the defender's direction of travel. Regularization is chosen by holding out each half of the training fixture in turn.

**Mean two-second error in metres.** Recent shoulders and hips were available on 810 of 811 eligible nearest-defender forecasts. Each column pair compares the two models on identical test runs.

| Held-out fixture | Runs | Frozen graph | Position | Position + pose | Position, all source defenders | Position + pose, all source defenders |
|---|---:|---:|---:|---:|---:|---:|
| Sydney FC vs Adelaide United | 428 | 1.769 | 1.771 | 1.782 | 1.773 | 1.785 |
| Brisbane Roar vs Perth Glory | 382 | 1.709 | 1.720 | 1.735 | 1.683 | 1.707 |

The expanded fits use other fully tracked outfield opponents from the same training fixture as additional examples. This provided 2,430 source defender windows when testing on Sydney and 3,371 when testing on Brisbane. Adding pose increased two-second error in both transfer directions with either training set.

On the 82 runs where the defender turned by at least 45°, mean two-second error was **2.362 m** with the position correction and **2.403 m** with pose. Both predicted the correct side of the turn on 79 of 82 examples, including 35 of 36 where the defender's prior heading was steady. Turn membership uses the observed future displacement and serves only to evaluate the forecasts. The demo includes the turn definition and errors at one and two seconds for each fixture. This pilot measures transfer between two matches.

A second comparison replaces the linear corrections with matched neural networks trained on all available source defenders. Each has one 32-unit tanh layer and predicts the residual trajectory. The position control receives zeros in the joint channels so both networks share parameter counts and initialization. Three seeds train with AdamW and squared path loss. The two halves of the source fixture select the epoch from 0 to 60 by mean endpoint error on its nearest defenders.

| Held-out fixture | Neural, position | Neural, position + pose | Position on turns ≥45° | Position + pose on turns ≥45° |
|---|---:|---:|---:|---:|
| Sydney FC vs Adelaide United | 1.771 m | 1.776 m | 2.361 m | 2.372 m |
| Brisbane Roar vs Perth Glory | 1.690 m | 1.716 m | 2.440 m | 2.417 m |

Over all 810 runs, adding orientation to the neural correction raised mean two-second error from **1.733 m to 1.748 m**. On the turn subset it helped in Brisbane and hurt in Sydney. Both neural fits also predicted the turn side correctly on 79 of the 82 turns. The run finder uses the position-based graph.

## Spotting events in broadcast footage

A temporal U-Net evaluates a full half of [SoccerNet-v2](https://www.soccer-net.org/tasks/action-spotting) ResNet-PCA512 features at 2 Hz. It uses both past and future frames. The task is offline detection of 17 event classes, including events the broadcast did not show.

The first three models predict a shared timing offset. The wider-context model samples features eight seconds apart in the prediction head. The visibility model instead adds a class-specific loss for whether each event was shown. Among 995 training goals, 859 had another event class within five seconds at a different frame. A shared offset at one frame cannot point to both events.

The revised model uses the wider context and estimates time to the nearest event **of each class**. It follows the [dense detection anchors of Soares, Shah and Biswas](https://arxiv.org/abs/2205.10450). Each class learns a score within three seconds of its annotations and a time correction within six. Training uses weighted binary cross-entropy, smooth L1 regression and random shifts of the temporal grid. We tested ordinary AdamW and sharpness-aware minimization (SAM) with AdamW. The two gradient passes in a SAM update see the same shift and dropout masks.

### Tight average-mAP (%)

All rows use the same peak selection and the official 300/100/100 match split. The benchmark test set was inspected during the earlier experiments and reused here. Model selection uses validation data.

| Model | Validation | Test | Test shown | Test unshown |
|---|---:|---:|---:|---:|
| Baseline, original | 32.152 | 33.074 | 39.426 | 15.665 |
| Wider context, original | 32.487 | 33.499 | 40.238 | 16.201 |
| Visibility, original | 32.201 | 33.259 | 39.702 | 14.732 |
| Shared timing, SAM, three seeds | 27.759 | 27.791 | 32.023 | 12.336 |
| Class timing, one pass, three seeds | 47.003 | 46.845 | 52.870 | 25.198 |
| Class timing, SAM, three seeds | 47.581 | 47.249 | 52.190 | 25.670 |
| Combined six, timing corrections off | 38.753 | 38.352 | 42.702 | 22.523 |
| Combined six, timing corrections on | 48.401 | 47.901 | 53.469 | 25.848 |
| Six models, neighboring timestamps vote | 48.356 | 48.052 | 53.657 | 26.038 |
| Six models with the validation-selected context refiner | **49.997** | **49.938** | **55.134** | **26.817** |

The second stage takes the six-model ensemble’s proposals. Thirteen neighboring frames vote for each event time using their class scores and timing offsets. A small network estimates a score and time correction from those votes, the class, the match clock and the surrounding 90 seconds of class scores on either side. Each of three seeds trained on 413,157 sampled proposals from the 300 training matches. The 100 validation matches selected an equal blend of the original and refined predictions. On the 100 test matches the official tight average-mAP rose **2.04 points**, with higher AP in all 17 classes. Red-card AP rose 10.95 points. Goal review at three timestamps per match remained **226 hits in 300 reviews**.

Disabling timing corrections in the six-model ensemble lowered test tight average-mAP from **47.90% to 38.35%**. The wider-context model's goal AP was 28.62%, compared with 76.56% for the six-model ensemble. Second-yellow-to-red cards remain difficult at 2.01% AP over 14 examples.

- The initial three models use seed 42 and 10 epochs. In the 18-epoch controls, shared and class-specific heads train on the same per-class classification and regression targets using seeds 42–44 and SAM. The shared head must fit a single number across nearby classes with potentially conflicting targets. It is a test of that constraint. The older wider-context model uses a different shared target and is the stronger shared-timing baseline. Lowest validation loss selects the checkpoint per seed.
- The one-pass control changes only the optimizer update for the class-specific head. Each model sees the same number of halves, randomized alignments and epochs as its SAM counterpart.
- The ensemble averages class probabilities across seeds and weights each time correction by its associated probability. On validation, the three SAM models scored 47.58% at one temporal alignment and 47.88% at four. The three one-pass models scored 47.00% either way. Combining both recipes scored **48.40% at one** and 48.23% at four. The six-model, one-alignment configuration was selected on overall validation tight average-mAP.
- The decoder considers the 200 strongest peaks per class per half above a score floor of 0.005. It suppresses lower-scoring predictions less than 10 s from an accepted prediction of the same class. An endpoint can be a peak if it matches or beats its only neighbor. Including those peaks raised validation kick-off AP from 29.46% to 51.60% for seed 42.
- SoccerNet's tight metric integrates mAP over five tolerance windows of widths 1–5 s. Its scorer applies a 17/13 factor to the unshown macro score. The demo and scorer include per-class counts. The visibility columns in the demo also show the number of supporting labels.

Individual runs below show validation / test tight average-mAP (%), using one temporal alignment and the same decoder throughout.

| Seed | Shared timing, SAM | Class timing, one pass | Class timing, SAM |
|---|---:|---:|---:|
| 42 | 24.432 / 24.528 | 43.218 / 43.315 | 44.703 / 44.424 |
| 43 | 25.485 / 24.776 | 44.934 / 44.782 | 43.823 / 43.364 |
| 44 | 22.678 / 21.928 | 44.309 / 44.170 | 45.799 / 45.608 |

### Reviewing match timestamps

Across both halves, rank same-class predictions within each match. Each reviewed timestamp can match one still-unmatched annotation of that class in the same half within ±2.5 seconds. Review limits are per match. Precision divides the number found by the number reviewed. Recall divides it by the number annotated. This measures shortlist utility separately from the official AP metric.

| Goal timestamps per match | Reviewed over 100 matches | Goals found out of 337 | Precision | Recall |
|---:|---:|---:|---:|---:|
| 1 | 100 | 88 | 88.0% | 26.1% |
| 3 | 300 | 226 | 75.3% | 67.1% |
| 5 | 500 | 286 | 57.2% | 84.9% |
| 10 | 1,000 | 306 | 30.6% | 90.8% |

Three corner timestamps per match recovered 282 of 999 annotated corners in 300 reviews. The same budget for second yellow cards recovered just six of 14 in 297 reviews. The [interactive demo](https://dimitrismoustakas.github.io/football-in-motion/#spotting) covers all 17 classes and includes an example match with both hits and false positives.

### Runtime on the training machine

- Event training used a 4 GB Quadro T2000, full halves at 2 Hz, FP32 and 9,215,266 parameters for the class-specific model. In a 36-half profile, the average SAM training step took 407 ms. Forward and backward passes accounted for 353 ms and waiting for the loader accounted for 0.8 ms. The 18-epoch class-specific fits took 82–84 minutes with SAM and 37–46 minutes with ordinary AdamW. Other jobs shared the laptop during parts of these runs.
- With checkpoints already loaded, the single class-specific model took a median of 0.13 s per complete match and the six-model ensemble took 0.60 s over ten validation matches. Both timings include reading features and decoding both halves. They exclude extracting features from raw video.
- Tracking uses fixed input features in both pitch reflections. In the fold-0 seed-42 comparison on CPU, caching them reduced a full 60-epoch fit including validation from 218 s to 174 s for the graph and from 132 s to 106 s for the defender alone. The cached fits reproduced all checkpoint weights bit for bit.
- The tracking reader skips JSON decoding outside annotated windows and uses [orjson](https://github.com/ijl/orjson) on the remaining frames. With window selection already enabled, the reader processed all 20 matches in 68 s versus 88 s with Python's JSON parser in an alternating-order comparison. All 7,405 windows, roles and metadata matched exactly.
