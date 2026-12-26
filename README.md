# dex-coder

## When preparing for robot faults backfires

We asked Claude Sonnet 5.6 to write 60 controllers for a simulated humanoid arm that sorts or stacks cubes.

Warning the coding agent about three possible hardware faults improved success on those faults from **73% to 94%**. On a separate five-fault benchmark, success fell from **81% to 70%**.

A soft elbow drove the decline. Without it, there was no clear difference between the warning and the standard prompt.

*MuJoCo simulation · Unitree G1 · Dex3 hand · 27,000 main evaluation episodes*

[Video](docs/media/two_faults_p29_realistic.webp) · [Full study](docs/FAULT_STUDY.md) · [All programs, transcripts and scores](results/robustness/) · [Reproduce](#reproduce-the-numbers) · [Corrections](#limitations-and-corrections)

## The robot thought it was touching the table

One controller, `p29`, lowers its hand toward the table to check a shoulder sensor. With a soft elbow, the arm lags behind its command. The controller mistakes that lag for contact and “corrects” a sensor that was fine.

**Across 50 layouts with a soft elbow, it reported touching the table 50 times. It was actually touching it zero times.**

[![Moving preview of p29 on layout 320006, correction on and off side by side. With a soft elbow it reports a touch 52 mm above the table; with the correction on it runs out of time, with it off it solves the task. With a shoulder sensor that is 8 degrees wrong, the result is the other way round.](docs/media/two_faults_p29_preview.webp)](docs/media/two_faults_p29_realistic.webp)

[29-second video](docs/media/two_faults_p29_realistic.webp) ([mp4](https://github.com/ApurvK032/dex-coder/raw/main/docs/media/two_faults_p29_realistic.mp4)) · [Program p29](results/robustness/controllers/frag_sonnet_sort_warned_b03.py) · [Plain MuJoCo version](docs/media/two_faults_p29.webp) · Layout `320006`, preview at 4× speed

*Simulation, rendered in Blender. Every robot and object pose comes from the recorded MuJoCo run. The room, lights and materials are decoration.*

The median gap at the first report was **51 mm**. p29 then applied a false **12.6°** correction, the largest its search allows. On the healthy robot, all 50 reports were real. [All layouts](docs/media/p29.svg) · [How we measured contact](results/robustness/README.md#how-we-checked-p29s-first-contact-report)

We chose this example after seeing the results: without the correction, the soft elbow case succeeds and the faulty sensor case fails. That pattern occurs on 16 of 50 layouts for p29, and on 130 of 1,700 controller–layout pairs across 19 of 34 controllers.

## Switching the correction off

34 of the 60 controllers probe the table. We forced their estimated correction to zero and ran each one again on the same layouts.

![Disabling the correction changes soft elbow success from 30.8% to 65.8%, shoulder sensor error success from 95.1% to 70.9%, and healthy success from 96.1% to 96.2%.](docs/media/correction.svg)

With the soft elbow, [about half](docs/FAULT_STUDY.md#how-much-came-back) of the lost success came back, with no detectable reduction in healthy performance. With a genuine sensor error, the correction helped. **22 of 34 controllers** showed both effects. [Every controller](docs/media/controller-tradeoffs.svg) · [Paired outcomes](results/robustness/correction.csv)

## Three prompts, 60 controllers

Each agent had 40 turns to write and test one controller. The standard prompt mentioned unspecified test conditions. The warning named a limp index finger, an 8° shoulder sensor error and a 0.4-second command delay. A third group also got a tool that injects those faults.

| Task success | Standard | Warning | Warning + tool |
|---|---:|---:|---:|
| Healthy robot | 99.0% | 94.9% | 97.4% |
| Three named faults | 73.1% | 93.6% | 96.8% |
| **Five-fault benchmark** | **81.2%** | **69.9%** | **78.3%** |
| Benchmark without the soft elbow | 78.6% | 80.9% | 85.7% |
| Benchmark without the limp middle finger | 83.2% | 63.6% | 73.7% |

The benchmark weights five faults equally: a limp middle finger, a jammed middle finger, a wrist sensor error, slippery surfaces, and a soft elbow (8% stiffness, gravity support retained).

- **Without the soft elbow,** warning minus standard is +2.3 points (95% interval −2.5 to +6.5).
- **The limp middle finger was not new to everyone.** 27 of 60 agents (17 warned, 10 with the tool) had tested it on their own. Without it, warning minus standard is **−19.5 points** (−23.6 to −15.7).
- **The tool helped** compared with the warning alone, but showed no clear advantage over the standard prompt.

### Sorting and stacking differ

![Success with the standard prompt and with the warning for each fault. Sorting: limp middle finger +7.2 points, jammed middle finger −35.8, wrist sensor −6.8, slippery −1.0, soft elbow −79.0, all five −23.1, without the soft elbow −9.1. Stacking: +37.0, +12.0, +7.6, −2.0, −51.4, all five +0.6, without the soft elbow +13.7.](docs/media/warning-by-task.svg)

The soft elbow hurt warned controllers in both tasks. In stacking, gains on other faults offset that loss. This breakdown is exploratory: we did not test for a difference between the tasks. [Values](docs/FAULT_STUDY.md#by-task-exploratory)

<details>
<summary>Planned comparisons and uncertainty</summary>

| Five-fault benchmark | Difference in points | 95% interval | Holm-adjusted p | Without the limp middle finger |
|---|---:|---:|---:|---:|
| Warning − standard | −11.2 | −15.1 to −7.7 | 0.013 | −19.5 (−23.6 to −15.7) |
| Warning + tool − warning | +8.4 | +2.3 to +14.5 | 0.044 | +10.0 (+2.7 to +17.5) |
| Warning + tool − standard | −2.8 | −9.6 to +3.5 | 0.46 | −9.5 (−17.2 to −2.0) |

We randomized the three prompts within 20 matched blocks, ten per task. All 20 warned agents built their own tests for the three named faults. The 27,000 main episodes cover 60 controllers × 9 conditions × 50 layouts. Intervals resample whole blocks. Each interval is individual. Holm adjustment covers the three planned tests. The last column holds secondary estimates without a test. Differences use unrounded scores.

</details>

## Reproduce the numbers

With Python 3.9 or later. No packages, network, GPU or API key.

```sh
python3 scripts/verify_study.py   # is everything there, do repeated runs agree, is every error explained?
python3 scripts/robustness.py     # the numbers on this page
```

[Full statistics, tests and simulation](docs/REPRODUCE.md) · [The data](results/robustness/README.md) · [The plan, written before the first run](docs/FAULT_STUDY_PLAN.md)

## Limitations and corrections

- **Scope.** One model, simulated hardware and exact object positions. Contact was measured in p29 only.
- **Fault study.** A memory bug spoiled the first scoring, so we rescored everything. The planned elbow fault kept its gravity support by mistake. With that support largely removed, the warning group dropped as well.
- **Earlier experiments.** Agents could read simulator source. We [audited 33 runs](results/exposure_audit.csv) and found exposure in **14 of 33**. Agents practised at least one condition intended to be hidden in 11 runs. We found no recorded use of the test layouts. One run printed their seed numbers.
- **Withdrawn:** that six sorting controllers match a human expert. All six agents had practised evaluation conditions.

<details>
<summary><b>Earlier study: sorting from cameras alone</b></summary>

![A camera-only controller sorting a cube on a test layout. Left: the scene. Right: the head camera.](docs/media/vision_sort_opus_3.gif)

In a separate experiment, controllers used RGB-D images and joint readings to sort cubes without privileged object positions. Four runs scored **92–100%** across the five conditions. The audit found no evidence that these four inspected or practised those conditions. One printed code for a sensing fault from a different experiment.

[Read the earlier studies](docs/EARLIER_STUDIES.md): cameras alone, exact positions, costs, limits and how to run the agents yourself.

</details>

## Setup

The two commands above need no installation. For everything else, use Python 3.12:

```sh
git clone --recurse-submodules https://github.com/ApurvK032/dex-coder.git && cd dex-coder
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]" && .venv/bin/pip install --no-deps -e third_party/humanoid-vla
.venv/bin/python third_party/humanoid-vla/scripts/fetch_assets.py
```

Statistics and most tests also run on a Mac. Robot programs need Linux with bubblewrap. [What runs where](docs/REPRODUCE.md)

## Citation

```bibtex
@misc{kushwaha2026dexcoder,
  title  = {dex-coder: An LLM Agent Writes, Tests and Fixes Controllers for a Humanoid Robot Hand},
  author = {Kushwaha, Apurv},
  year   = {2026},
  url    = {https://github.com/ApurvK032/dex-coder}
}
```

## License

Copyright (c) 2026 Apurv Kushwaha. All rights reserved.

This repository is public so the study can be read and cited. It is not open source: no license
is granted to copy, modify or redistribute its code, results or media. To ask for permission,
contact me through GitHub. The simulator, tasks and reference controller come from
[humanoid-vla](https://github.com/ApurvK032/humanoid-vla); the robot models are downloaded from
MuJoCo Menagerie under their own licenses.
