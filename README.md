# dex-coder

**Warning a coding agent about three robot faults raised success on those faults from 73.1% to 93.6%, but cut success on a five-fault benchmark by 11.2 percentage points.** A soft elbow drove the drop. Without it, there was no clear difference.

We asked Claude Sonnet 5.6 to write 60 Python controllers for a simulated Unitree G1 arm with a Dex3 hand. The robot had to sort or stack cubes in MuJoCo. We found one way a controller could fix the wrong problem.

[Watch the demo](docs/media/two_faults_p29_realistic.webp) · [Read the full study](docs/FAULT_STUDY.md) · [All programs, transcripts and scores](results/robustness/) · [Check the numbers](#check-the-numbers) · [Corrections](#corrections)

## One controller, two opposite outcomes

Controller `p29` lowers the hand toward the table to check its shoulder sensor. With a soft elbow, the arm lags behind its command. The program mistakes that lag for contact and “corrects” a sensor that was accurate.

[![Moving preview of p29 on layout 320006, correction on and off side by side. With a soft elbow it reports a touch 52 mm above the table; with the correction on it runs out of time, with it off it solves the task. With a shoulder sensor that is 8 degrees wrong, the result is the other way round.](docs/media/two_faults_p29_preview.webp)](docs/media/two_faults_p29_realistic.webp)

[Watch the 29-second video](docs/media/two_faults_p29_realistic.webp) ([mp4 download](https://github.com/ApurvK032/dex-coder/raw/main/docs/media/two_faults_p29_realistic.mp4)) · [Program p29](results/robustness/controllers/frag_sonnet_sort_warned_b03.py) · Layout `320006` · Preview at 4× speed

*Simulation, rendered in Blender. Every robot and object pose comes from the recorded MuJoCo run. The room, lights and materials are decoration. [Plain MuJoCo version](docs/media/two_faults_p29.webp).*

We chose this example because disabling the correction turns failure into success with a soft elbow and success into failure with a faulty shoulder sensor. Both versions succeed on the healthy robot. This pattern occurred on **16 of 50** layouts for p29 and **130 of 1,700** controller–layout pairs across **19 of 34** controllers.

**Did the hand actually touch the table?** On its first probe, p29 reported contact on all 50 soft-elbow layouts. MuJoCo recorded contact on **0 of 50**, compared with **50 of 50** on the healthy robot. The median gap was **51 mm** (52 mm in the clip). On all 50 soft-elbow layouts, p29 applied a false **12.6°** correction, the largest its search allowed. These measurements describe this one selected controller.

[See all 50 layouts](docs/media/p29.svg) · [How we measured contact and chose the clip](results/robustness/README.md#how-we-chose-the-example)

## What changed across 60 controllers?

Each agent had 40 turns to write and test one controller. The standard prompt mentioned unspecified test conditions. The warning named a limp index finger, an 8° shoulder sensor error and a 0.4-second command delay. The third group also got a tool to inject those faults.

| Task success | Standard | Warning | Warning + tool |
|---|---:|---:|---:|
| Healthy robot | 99.0% | 94.9% | 97.4% |
| Three named faults | 73.1% | 93.6% | 96.8% |
| **Five exam faults** | **81.2%** | **69.9%** | **78.3%** |
| Soft elbow alone | 91.5% | 26.3% | 48.9% |

The exam weighted five faults equally. We tested a limp middle finger, a jammed middle finger, a wrist sensor error, slippery surfaces and an elbow with 8% stiffness and gravity support.

**The tool helped compared with the warning alone.** It showed no clear advantage over the standard prompt. All 20 agents given just the warning built their own tests for the three named faults.

<details>
<summary>Effect sizes, uncertainty and limits</summary>

| Planned comparison | Difference in points | 95% interval | Holm-adjusted p |
|---|---:|---:|---:|
| Warning − standard | −11.2 | −15.1 to −7.7 | 0.013 |
| Warning + tool − warning | +8.4 | +2.3 to +14.5 | 0.044 |
| Warning + tool − standard | −2.8 | −9.6 to +3.5 | 0.46 |

Without the soft elbow, warning versus standard showed **no clear difference** (+2.3 points, 95% interval −2.5 to +6.5). The five-fault drop was concentrated in sorting. Stacking scores were similar.

We randomized the three prompts within 20 matched blocks, ten per task. The 27,000 main episodes cover 60 controllers × 9 conditions × 50 layouts. Intervals resample whole blocks. Each interval is individual. Holm adjustment covers the three planned tests. Differences use unrounded scores.

This study used one model, exact object positions and simulated hardware. Agents could invent tests. In fact, 27 of 60 tried a limp middle finger during development.

</details>

## What did the correction cost?

In a follow-up, we kept the table probe and forced the estimated sensor correction to zero in copies of all 34 controllers that used it. We compared each copy with its original on the same layouts.

![Disabling the correction changes soft elbow success from 30.8% to 65.8%, shoulder sensor error success from 95.1% to 70.9%, and healthy success from 96.1% to 96.2%.](docs/media/correction.svg)

With the soft elbow, disabling the correction recovered about half the loss relative to healthy performance. With a genuine sensor error, the correction helped. **22 of 34 controllers** showed both effects in their average success rates.

[See every controller](docs/media/controller-tradeoffs.svg) · [Inspect the paired outcomes](results/robustness/correction.csv)

## Check the numbers

From the repository root, run this with Python 3.9 or later. No packages, network, GPU or API key are required.

```sh
python3 scripts/robustness.py
```

This checks the controller scores against the paired outcomes and recomputes the descriptive results, including p29’s first contact reports. [How to rebuild the figures and read the data](results/robustness/README.md).

Everything behind the study is here: [the 60 programs](results/robustness/controllers/), [every agent transcript](results/robustness/transcripts/), [every scored episode](results/robustness/scores/) and the [plan](docs/FAULT_STUDY_PLAN.md) written before the first run. The [analysis scripts](scripts/fault_study/README.md) repeat the statistical tests.

## Camera sorting

![A camera-only controller sorting a cube on a test layout. Left: the scene. Right: the head camera.](docs/media/vision_sort_opus_3.gif)

In a separate experiment, controllers used RGB-D images and joint readings to sort cubes without privileged object positions. Four runs scored **92–100%** across the five conditions. The audit found no evidence that these four inspected or practised those specific conditions. One printed code for a sensing fault from a different experiment.

[Read the earlier studies](docs/EARLIER_STUDIES.md): cameras alone, exact positions, costs, limits and how to run the agents yourself.

## Corrections

- **Earlier experiments.** Agents could read simulator source during development. We [audited 33 runs](results/exposure_audit.csv), including the pilot, and found exposure in **14 of 33**. Agents practised at least one condition intended to be hidden in 11 runs, including `sort_opus_3` and `stack_opus_3`. In three more, they printed condition code without practising. We found no evidence that agents used test layouts.
- **Expert comparison.** We withdrew the claim that six sorting controllers matched a human expert. All six agents had practised at least one evaluation condition. The audit cannot tell us how much that practice affected their scores.
- **Fault study.** A memory leak in the original scorer caused spurious failures. We discarded those scores and rescored every layout in a fresh process. The planned elbow fault retained gravity support. Removing that support in a separate check also produced a large drop for the warning group.

## Setup

The quick check in [Check the numbers](#check-the-numbers) needs nothing installed. To repeat the full statistical analysis, install the package with Python 3.12:

```sh
git clone --recurse-submodules https://github.com/ApurvK032/dex-coder.git && cd dex-coder
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]" && .venv/bin/pip install --no-deps -e third_party/humanoid-vla
.venv/bin/python third_party/humanoid-vla/scripts/fetch_assets.py
```

Then follow the [analysis commands](scripts/fault_study/README.md), which work on Linux and on a Mac. Running or scoring robot programs needs Linux with bubblewrap: see the [full setup](docs/EARLIER_STUDIES.md#reproduce).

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
