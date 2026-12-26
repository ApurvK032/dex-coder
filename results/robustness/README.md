# Data of the fault study

The [full write-up](../../docs/FAULT_STUDY.md) explains the study. This folder holds everything behind it.

| Folder or file | Contents |
|---|---|
| [controllers/](controllers/) | The 60 programs exactly as the agents submitted them. [index.csv](controllers/index.csv) links the short IDs (`p29`) to file names (`frag_sonnet_sort_warned_b03`: model, task, group, block) |
| [transcripts/](transcripts/) | Every agent run: code it wrote, tool calls, results and its system prompt. `other/` holds the six pilots and two runs that were cut off and repeated |
| [runs/](runs/) | One summary per run: settings, turns, cost, practice results and the agent's closing notes |
| [scores/](scores/) | Every scored episode. `study.json`: healthy robot, practice, exam and extra faults. `elbow.json`: elbow without gravity support. `selection.json`: separate layouts for choosing among programs |
| [correction_off/](correction_off/) | The follow-up with the sensor correction switched off: the 68 programs that ran (two versions of 34), all outcomes, and predictions by Opus 5.6 |
| [prediction/](prediction/) | Opus 5.6 reading all 60 programs and predicting how they cope: prompts, answers and key |
| [own_fault_tests/](own_fault_tests/) | Which faults the agents tested with code of their own |
| [recordings/p29/](recordings/p29/) | Motion of p29 on the filmed layout, enough to draw the video again |
| [locks/](locks/) | Checksums and times of the plan, code, programs and predictions, written during the study |
| [controllers.csv](controllers.csv), [correction.csv](correction.csv), [p29_summary.json](p29_summary.json) | The compact tables behind the figures, described below |

Transcripts, summaries and scores have personal folder paths replaced by `/repo`. Nothing else in them was changed.

`python3 scripts/verify_study.py` checks this folder: completeness, repeated runs, and every recorded error with its retry. To repeat the statistical tests from the full scores, see [REPRODUCE.md](../../docs/REPRODUCE.md).

## Reproduce the figures

Run from the repository root with Python 3.9 or newer. These commands use the two CSVs and the [p29 recording summary](p29_summary.json) in this directory. They do not run a simulator or call a model.

```sh
python3 scripts/robustness.py
python3 scripts/plot_robustness.py
python3 scripts/plot_robustness.py --check
```

The first command checks completeness and recomputes the descriptive results. The second writes four SVGs in [docs/media](../../docs/media/). The last compares those files byte for byte with a fresh rendering in memory. Use it alone to check existing figures without overwriting anything.

The intervals and Holm-adjusted p-values in the [main comparison](../../README.md#three-prompts-60-controllers) come from the locked study analysis. The scripts here reproduce the displayed means, changes and pair counts. To rerun the statistical tests on every scored episode, use the scripts in [scripts/fault_study](../../scripts/fault_study/README.md).

## [controllers.csv](controllers.csv)

Each of 60 rows describes one independently written controller. All condition columns contain **success counts out of 50**, including zeros. Divide by `layouts_per_condition` to get a rate.

| Column | Meaning |
|---|---|
| `controller` | Short ID shared across the two files. [index.csv](controllers/index.csv) gives its program |
| `task` | `sort` or `stack` |
| `group` | `normal` for standard instructions, `warned` for the extra note, `chaos` for the note and tool |
| `block` | Matched set of three controllers, one per prompt on the same task |
| `calibration` | A compares with the known start pose, B probes the table, C does both, D does neither |
| `healthy` | No injected fault |
| `limp_index_finger`, `wrong_shoulder_sensor`, `late_commands` | Three named practice faults |
| `limp_middle_finger`, `jammed_middle_finger`, `wrong_wrist_sensor`, `slippery`, `soft_elbow` | Five equally weighted exam faults |
| `unsupported_elbow`, `jammed_index_finger`, `locked_wrist_roll`, `locked_wrist_pitch` | Additional checks excluded from the main score |

Compute the exam rate for each controller, then average the 20 rates per group. Every controller has the same number of layouts per fault. The reported differences use the original counts before rounding. The 27,000 main episodes exclude the additional checks and the intervention.

## [correction.csv](correction.csv)

The 34 controllers that probe the table (B and C) include 19 from the warning group and 15 from the tool group. Each has 50 rows, one for each layout seed from `320000` to `320049`. A row joins outcomes from six trials. The same seeds recur across controllers.

| Column | Meaning |
|---|---|
| `controller`, `layout` | Joint key for a matched set of outcomes |
| `soft_on`, `soft_off` | Soft elbow at 8% stiffness with gravity support |
| `shoulder_on`, `shoulder_off` | Shoulder sensor offset by 8° |
| `healthy_on`, `healthy_off` | No injected fault |
| `soft_max_deg`, `healthy_max_deg` | Peak absolute estimated correction in degrees with correction enabled. With it disabled, the applied correction was zero on every layout |

Each outcome is 1 for success or 0 for failure. `on` uses the original correction. `off` forces the estimate to zero throughout the trial. The original shoulder outcomes come from the main study. The follow-up ran the other five combinations, for 8,500 episodes. The three original totals per controller must agree with [controllers.csv](controllers.csv).

### How we chose the example

[Controller p29](../../docs/media/p29.svg) is a sorting controller in the warning group. We selected it after seeing the results because the intervention can disable its correction directly. The [video](../../docs/media/two_faults_p29.webp) uses layout `320006`, the first in seed order with the pattern below **and** actual contact on the first shoulder-error probe. The earlier candidate had a false first contact in that condition. Real contact occurred on 46 of 50 shoulder-error layouts.

| Condition | Correction on | Correction off | Success over 50 layouts, on → off |
|---|---|---|---:|
| Soft elbow | Failure | Success | 0% → 96% |
| Shoulder sensor error | Success | Failure | 88% → 56% |
| Healthy robot | Success | Success | 100% → 100% |

The three rows of outcomes define the full pattern. It appears on 16 of 50 layouts for p29 and 130 of 1,700 controller–layout pairs across 19 controllers. Two more pairs show the opposite fault outcomes but fail both healthy trials. The contact check guided video selection only. It is not part of these counts.

### How we checked p29’s first contact report

The [recording summary](p29_summary.json) covers 300 trials across 50 layouts, three conditions and two versions. We used the first entry in `beliefs` for each original trial so retries cannot count twice. In the 0.2 seconds up to and including that report, the simulator sampled hand and wrist contact with the table at 25 Hz. A positive contact force at any sample counts as contact. The recorded height is the smallest gap in that window.

| Condition | Layouts with a contact report | Reports with measured contact |
|---|---:|---:|
| Healthy robot | 50/50 | 50/50 |
| Soft elbow | 50/50 | 0/50 |
| Shoulder sensor error | 50/50 | 46/50 |

With a soft elbow, the hand lagged behind the commanded descent. That lag can trigger p29’s contact detector even in free space. Across these 50 first reports the median gap was **51 mm**. On the filmed layout it was **52 mm**. In every case the controller applied a shoulder correction of −12.61°, the end of its search range (±0.22 radians). On the same layout with a genuine 8° shoulder error, it touched the table and applied −8°. These contact measurements apply to p29 alone.

### How the other controllers compare

[The per-controller chart](../../docs/media/controller-tradeoffs.svg) asks a different question. For each controller, subtract its original success rate from its rate with correction disabled, separately for each fault. For 22 controllers, the soft elbow rate rose and the shoulder error rate fell. These changes can happen on different layouts.

[The aggregate chart](../../docs/media/correction.svg) pools the equally sized sets of 50 layouts. On the soft elbow, 599 failures became successes, 5 successes became failures, 519 succeeded both ways and 577 failed both ways. The gain is (599 − 5) / 1,700, or 34.9 percentage points. Subtracting the rounded percentages gives a slightly different answer.

Disabling the estimated correction tests its effect on task success. We cannot infer physical contact for the other controllers from their peak offsets alone.
