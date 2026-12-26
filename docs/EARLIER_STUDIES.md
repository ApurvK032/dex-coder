# Earlier studies: can an agent program a robot hand?

Two studies from before the [fault study](../README.md). A coding agent wrote controllers for a simulated
Unitree G1 with a Dex3 hand, first from exact object positions (27 runs and a pilot), then from cameras alone (5 runs).

<p align="center">
  <img src="media/vision_sort_opus_3.gif" width="760" alt="A camera-only controller written by Claude Opus 5.5 sorting a cube into a bin on a test layout">
</p>
<p align="center"><em>A controller Claude Opus 5.5 wrote from the cameras alone, on a test layout it
never saw. Left: the scene. Right: the robot's head camera; it and the wrist camera are everything
the controller gets about the cubes.</em></p>

| **5 / 5** | **92-100%** | **~$2.60** | **0** |
|:---:|:---:|:---:|:---:|
| camera-only agent runs that produced a working controller | success on unseen layouts in every condition, for the four runs that had not practised on the changed conditions ([correction](#correction)) | API cost per controller, about 17 minutes, no human in the loop | integrity failures: every scored episode was checked, and a camera controller has no access to the live simulator |

> **Built on [humanoid-vla](https://github.com/ApurvK032/humanoid-vla)**, my project for
> language-conditioned manipulation with a simulated Unitree G1 and Dex3 hand. dex-coder reuses its
> MuJoCo scene, tasks, outcome judge and hand-tuned scripted expert (pinned as a submodule) and asks
> a different question: instead of training a policy, can an LLM agent *program* one?

## Correction

**December 2026.** The README used to say that controllers were tested under conditions the agents had
never seen. That was wrong. An agent's scratch code could import this package, so it could read the
code of the changed conditions and switch them on, although its instructions said that they could not
be tested. The published transcripts show:

- **11 of 33 runs practised on at least one changed condition,** and 3 more printed the code of one.
  Every run is listed in [results/exposure_audit.csv](../results/exposure_audit.csv); you can rebuild that
  table with `python scripts/audit_exposure.py`.
- **"On par with a human expert" is withdrawn.** All six sort controllers behind that claim had
  practised on the changed conditions; the other three had not. The test used also cannot show that two
  controllers are equally good.
- **Not affected:** we found no recorded use of the test layouts (one run printed their seed numbers), and the four camera runs that did not practise on any
  changed condition score 92-100% in all of them.

**Contents:** [Correction](#correction) · [Highlights](#highlights) · [Why it matters](#why-it-matters) ·
[How it works](#how-it-works) · [Results](#results) · [What the agent wrote](#what-the-agent-wrote) ·
[Reproduce](#reproduce) · [Limitations](#limitations) · [Roadmap](#roadmap)

## Highlights

- **Vision-based manipulation, written by an agent.** From RGB-D cameras alone, 5 of 5 runs of
  Claude Opus 5.5 produced a controller that sorts 92-100% of unseen layouts in every condition,
  for about $2.60 and 17 minutes per run. A camera-based reference scores 99-100%.
- **Changed conditions cost little.** Different lighting with shadows, a noisy, slightly
  mis-calibrated and delayed camera, heavier and slippery cubes, weaker motors: no camera
  controller lost more than 3 points. One of the five had practised on two of these conditions.
- **Iteration is what makes it work.** The agent's last controller beat its first in 25 of 27 runs,
  by 44 points on average: testing and debugging, not the first draft, produce the result.
- **Sandboxed evaluation.** Agent-written code runs only in a bubblewrap sandbox. In the camera study
  the controller lives in its own process: it gets images, joint angles and a robot model for its own
  kinematics, but no access to the live scene and no object positions.
- **Fully costed.** 32 runs and a pilot ($93.67 of API spend in total), every
  agent transcript published, every score re-computed from a clean commit.

## Why it matters

- **Robot programming is slow, expert work.** humanoid-vla's scripted expert took a person several
  days of tuning. Here an agent writes a working controller in minutes, for a few dollars, starting
  from the robot's interface.
- **Agents need honest evaluation.** Coding-agent benchmarks rarely test robustness, isolation or
  cost. dex-coder scores every controller on unseen layouts and under changed physics, lighting and
  sensor noise, and reports the dollar cost of every result. It also shows how easily this goes
  wrong: in these studies, agents found conditions that were meant to be hidden.
- **It connects LLM agents and embodied AI.** The loop an engineer uses to build robot software
  (write, run, read the sensors, fix) is automated end to end, and its output is plain, readable
  Python that can be inspected, reused or distilled into a learned policy.

**Stack:** Python · MuJoCo 3.14 with GPU (EGL) rendering · Anthropic API (Claude Opus 5.5, Sonnet
5.5, Fable 5.1) · bubblewrap sandboxing · NumPy · Unitree G1 and Dex3 models from MuJoCo Menagerie

## How it works

```mermaid
flowchart LR
    A["Claude (API)"] -- "write / edit controller.py" --> B["Controller process<br/>(bubblewrap sandbox:<br/>no network, no home folder,<br/>no simulator)"]
    C["Trusted simulator<br/>MuJoCo physics, cameras, judge"] -- "camera images,<br/>joint angles" --> B
    B -- "8-value action" --> C
    C -- "outcomes, numbers,<br/>camera frames" --> A
    A -- "submit" --> D["Test<br/>100 unseen layouts,<br/>changed conditions"]
```

1. **The agent gets an interface, not a solution.** Claude is told the robot's interface (joints,
   cameras, the 8-value action: 7 arm joint targets and a hand closure at 25 Hz) and the rules, but
   none of the expert's design knowledge: no reachable regions, grasp headings, waypoints or timings
   ([prompt](../src/dexcoder/prompts.py)).
2. **It works like an engineer.** With a fixed budget of turns it writes `controller.py`, runs it on
   practice layouts, reads outcomes, time series and camera frames, saves observations to develop
   perception offline, edits and resubmits.
3. **It is scored on unseen layouts.** The submitted controller runs on 100 layouts it never saw, as in
   practice and under each changed condition, on humanoid-vla's judge.
4. **Scoring is separate from the agent's code.** Agent-written code only runs in a sandbox. With
   exact poses, every episode is replayed from its recorded actions by a trusted process; with
   cameras, the controller lives in a separate process that only ever receives the observation.
   Every result file records the commit that produced it, and every API call goes to a cost
   ledger.

## Results

### Study 2: from the cameras alone

The controller gets the head and wrist camera images (320 x 240, colour and depth), the cameras'
calibrated poses, its joint angles and the instruction (for example "Put the red block in the
right bin."). It never gets cube positions. Opus 5.5, five runs, the sort task.

| Run | Nominal | Heavy & slippery | Weak motors | Lighting | Noisy camera | API cost |
|---|---|---|---|---|---|---|
| 1 | 95% | 94% | 100% | 98% | 98% | $2.41 |
| 2 | 97% | 100% | 97% | 95% | 99% | $2.44 |
| 3 | 100% | 97% | 99% | 100% | 99% | $2.68 |
| 4 | 100% | 98% | 100% | 100% | 100% | $2.79 |
| 5 | 93% | 94% | 95% | 94% | 92% | $2.90 |
| Reference | 99% | 100% | 100% | 99% | 99% | - |

*Success on 100 unseen layouts per condition. Run 4 had practised on "heavy & slippery" and "weak
motors", and had printed the names of the two camera conditions; the other four had not. Reference: humanoid-vla's scripted expert planning
from cubes found by colour and depth in the first head image.*

- **Failures are rare and benign:** 66 of 2,500 test episodes, 49 timeouts and 17 dropped cubes;
  none moved the wrong cube or used the wrong bin.
- **What Claude built, without being told how.** Every controller back-projects the head camera's
  depth image into 3D with the calibration, finds the cubes by colour and height, fits each top
  face for position and rotation, and plans grasps with inverse kinematics and collision checks on
  its private robot model. The designs differ: runs 1, 2 and 4 check with the cameras whether the
  grasp or the placement worked and retry if not; run 2 re-measures the cube with the wrist camera
  before grasping; run 4 re-calibrates its head camera from the bins' walls and tested its
  perception against simulated lighting, noise and calibration errors on its own. Run 3, by its
  notes, does none of this and still scored 97-100%. Code: [results/controllers](../results/controllers).

![Study 2: each controller across the five conditions, and learning curves](../results/figures/camera_study.png)

### What the agent wrote

Every controller is plain, readable Python ([all final controllers](../results/controllers), and
[every agent transcript](../results/transcripts)). The prompt only warned that lighting, camera noise
and calibration might differ somewhat at test time. This excerpt is from run 3, which scores 97-100% in
every condition and shows no sign of having seen the changed ones. Nobody told it how to find a cube's
position and rotation: it takes the 3D points of the cube's top face, tries 45 angles, and keeps the
one where the face fits into the smallest box.

```python
# results/controllers/vision_sort_opus_3.py (excerpt, written by Claude Opus 5.5)
xy = pts[:, :2]
best = None
for th in np.radians(np.arange(0, 90, 2.0)):
    cth, sth = math.cos(th), math.sin(th)
    a = xy @ np.array([cth, sth])
    bb = xy @ np.array([-sth, cth])
    a2, a98 = np.percentile(a, [2, 98])
    b2, b98 = np.percentile(bb, [2, 98])
    ext = (a98 - a2) + (b98 - b2)
    if best is None or ext < best[0]:
        ca = 0.5 * (a98 + a2)
        cb = 0.5 * (b98 + b2)
        best = (ext, th, ca * np.array([cth, sth]) + cb * np.array([-sth, cth]))
ext, th, ctr = best
out[c] = dict(xy=0.5 * (ctr + xy.mean(0)), yaw=th, n=len(pts), ztop=float(np.median(pts[:, 2])))
```

### Study 1: from exact positions

Controllers read the cubes' exact poses from the simulator. Three tasks, three Claude models
(Fable 5.1, Opus 5.5, Sonnet 5.5), three runs each.

| Sort a cube into a bin | Stack two cubes | Two cubes into one bin |
|---|---|---|
| ![Sort controller on a test layout](media/sort_opus_1.gif) | ![Stack controller on a test layout](media/stack_opus_3.gif) | ![Two-cube controller on a test layout](media/pair_opus_1.gif) |

*Normal conditions, test layouts. The sort and the stack run had practised on changed conditions, see
[Correction](#correction).*

1. **Testing and fixing is what makes the controllers work.** On the same test layouts, the
   last controller version beat the first in 25 of 27 runs, by 44 points on average (sort 44% to
   94%, stack 29% to 89%, two cubes 3% to 27%; sign-flip p < 0.001).
2. **Noisy, delayed sensing is the weak spot; changed physics mostly is not.** Each controller
   against itself: noisy cube positions lowered success in 21 of 27 controllers (mean -7 points,
   p < 0.001), mostly where placement must be precise (stacking -10, all nine worse; two cubes -10;
   sorting -1). The 10 runs that had practised on this noise lost 2 points, the other 17 lost 10, but
   that is not a fair comparison: most of the 17 had the harder tasks. Heavy, slippery cubes had no
   clear effect (p = 0.47); weak motors cost about 2 points.
3. **For orientation, the human-written expert** scores 99-100% on the sort task in all four
   conditions. The nine sort controllers score 78-100%.
4. **Failures are unfinished tasks, not wrong actions.** Of 10,800 test episodes, 12 moved the
   wrong cube or used the wrong bin; 91% of failures were timeouts.
5. **Practice scores predicted test scores.** Where the final version had been through the
   trial tool, practice and test success differed by under 1 point on average: no tuning to
   the practice layouts.
6. **Submitted controllers used only the interface.** Every scored episode replayed exactly from its
   recorded actions (no mismatch in 11,200 episodes, pilot included) and the code scan flagged
   nothing. This says nothing about what agents read while they developed them, see
   [Correction](#correction).

Three runs per model are too few to rank the models (the same model on the same task ranged from
19% to 87%), so no ranking is claimed; see [D-6](DECISIONS.md). Every run's numbers are in
[results/SUMMARY.md](../results/SUMMARY.md).

![Study 1: each controller across the four conditions](../results/figures/success_by_condition.png)

![Study 1: learning curves](../results/figures/learning_curves.png)

### Cost

| Study | Runs | Models | API spend | Per run |
|---|---|---|---|---|
| 1: exact positions | 27 + pilot | Fable 5.1, Opus 5.5, Sonnet 5.5 | $80.45 | $1.02-10.26 |
| 2: cameras only | 5 | Opus 5.5 | $13.22 | $2.41-2.90 |
| **Total** | **32 + pilot** | | **$93.67** | |

Simulation, rendering and scoring run locally on one RTX 4070 and cost nothing; the API is billed
only for the text the agent reads and writes. Camera images never go to the model unless it asks
to look at a frame.

## Reproduce

Linux x86_64 with an NVIDIA GPU (EGL rendering), Python 3.12 and bubblewrap.

```bash
git clone --recurse-submodules https://github.com/ApurvK032/dex-coder.git && cd dex-coder
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]" && .venv/bin/pip install --no-deps -e third_party/humanoid-vla
.venv/bin/python third_party/humanoid-vla/scripts/fetch_assets.py
.venv/bin/python -m pytest
```

Use Python 3.12. With an older one, `pip` can stop with a message about `setup.py` that does not name the real cause.

What runs on a Mac, what needs graphics, and shorter ways to check the results: [REPRODUCE.md](REPRODUCE.md).

On Ubuntu 24.04, unprivileged bubblewrap needs Ubuntu's `bwrap-userns-restrict` AppArmor profile,
which ships (disabled) in the `apparmor-profiles` package:

```bash
sudo install -m 644 /usr/share/apparmor/extra-profiles/bwrap-userns-restrict /etc/apparmor.d/
sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict
```

| Step | Command | API cost |
|---|---|---|
| References | `.venv/bin/python scripts/evaluate_runs.py --reference --vision-reference` | none |
| One run, exact positions | `.venv/bin/python scripts/run_agent.py --run-id R --kind sort --model opus --max-usd 6` | up to the cap |
| One run, cameras only | `.venv/bin/python scripts/run_agent.py --run-id R --kind sort --model opus --mode vision --max-turns 50 --max-usd 8` | up to the cap |
| Many runs | `.venv/bin/python scripts/run_campaign.py configs/campaign.json --parallel 4` | up to `--cap` |
| Test evaluation, only for runs you made yourself ([why](REPRODUCE.md#commands-that-need-files-we-did-not-publish)) | `.venv/bin/python scripts/evaluate_runs.py --runs all` | none |
| Tables and figures | `.venv/bin/python scripts/report.py` | none |

The API key is read from `ANTHROPIC_API_KEY` (or `~/.config/dexcoder/anthropic_api_key`). Runs stop
at a per-run and a global spend cap; create `outputs/STOP` to stop every run before its next call.

These are the commands for the current code, which was extended for the [fault study](FAULT_STUDY.md): the models are newer, and agents now
work in a copy of the package without the scoring conditions (run `scripts/fault_study/build_views.py` once before `run_agent.py`). The code
as it was for these two studies is at commit [`540ea34`](https://github.com/ApurvK032/dex-coder/tree/540ea34).

## Repository layout

| Path | What |
|---|---|
| `src/dexcoder/agent.py`, `prompts.py` | The agent loop, its tools and instructions |
| `src/dexcoder/tasks.py`, `hidden.py` | Tasks, layouts and judges; changed physics conditions |
| `src/dexcoder/robot_api.py`, `worker.py`, `trials.py` | Study 1: what a controller gets, sandboxed episodes, trusted replay |
| `src/dexcoder/vision.py`, `vworker.py` | Study 2: trusted physics and cameras, and the controller's own process |
| `src/dexcoder/sandbox.py` | The bubblewrap sandbox for agent-written code |
| `src/dexcoder/evaluate.py`, `ledger.py` | Test scoring and the API cost ledger |
| `scripts/` | Running agents, scoring, statistics, figures, GIFs, exposure audit |
| `results/` | Scores with provenance, every final controller, run summaries, full agent transcripts |
| `docs/DECISIONS.md` | Every non-obvious design decision |
| `third_party/humanoid-vla` | Simulator, tasks, judge and human reference (submodule, pinned) |

## Limitations

- **The changed conditions were not hidden.** 11 of 33 runs practised on at least one, see
  [Correction](#correction).
- **Simulation only.** All conditions are MuJoCo; there is no second engine and no real robot.
- **Small samples.** Study 2 is five runs of one model on one task; study 1 is three runs per task
  and model. Each controller's own score is precise (100 layouts per condition); how often a run
  produces a good controller is not.
- **An easy scene for perception.** Three saturated red, green and blue cubes on a plain table,
  fixed bins and calibrated cameras. Clutter, unknown objects and real images are untested.
- **Some human design is built in.** The one-value hand synergy and the grasp site come from
  humanoid-vla, where a person tuned them.
- **One setup per study:** one prompt, effort `high`, fixed turn limits (40, and 50 with cameras).

## Roadmap

- **Harder vision tasks:** stacking and two cubes from the cameras alone.
- **Stress tests:** push lighting, calibration error, depth noise and clutter until controllers
  break, against a hand-written baseline (no API cost; the controllers already exist).
- **Distillation:** train humanoid-vla's vision-language-action policy on demonstrations recorded
  from the agent's camera controllers.
- **A sound model comparison:** about 10 runs per model and task, enough to rank models.

## Related work

LLMs that write robot code are established: Code as Policies (Liang et al., 2022) generates policy
code from language, and Eureka (Ma et al., 2023) writes reward functions for reinforcement
learning. dex-coder's contribution is the measurement: contact-rich grasping with a humanoid hand,
from exact state and from cameras alone, a hand-written expert scored by the same judge, changed
physics, lighting and sensing, camera controllers without access to the live scene, and the dollar
cost of every result.
