# Reproduce and check

Four levels, from no setup at all to running robot programs. Commands start from the repository root.

| Level | Needs | Time | Command |
|---|---|---|---|
| [1. Quick check](#1-quick-check) | Python 3.9 or later | seconds | `python3 scripts/verify_study.py` |
| [2. Full statistics](#2-full-statistics) | the installed package | under a minute | `.venv/bin/python scripts/fault_study/reproduce_statistics.py` |
| [3. Tests without graphics or robot programs](#3-tests-without-graphics-or-robot-programs) | the installed package | under a minute | `MUJOCO_GL=disable .venv/bin/python -m pytest -m "not graphics and not linux"` |
| [4. Everything](#4-everything-with-simulation-and-cameras) | Linux, bubblewrap, EGL | minutes, more without a GPU | `.venv/bin/python -m pytest` |

None of them calls a model or costs money.

## 1. Quick check

```sh
python3 scripts/verify_study.py            # completeness, repeated runs, errors and their retries
python3 scripts/robustness.py              # the numbers on the front page
python3 scripts/plot_robustness.py --check # the four charts, byte for byte
```

`verify_study.py` answers three questions apart: is every planned episode there, did repeated runs give the same episode, and what became of
every episode that ended with an error. `check_scoring.py`, the check used during the study, answers only the first. Its `PROBLEMS: 0` means
that nothing is missing. It still lists three layouts "to run once more", because it does not know that
[they were run](../results/robustness/correction_off/retries.json).

## Installation for levels 2 to 4

Python 3.12. With an older one, `pip` can stop with a message about `setup.py` that does not name the real cause.

```sh
git clone --recurse-submodules https://github.com/ApurvK032/dex-coder.git && cd dex-coder
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]" && .venv/bin/pip install --no-deps -e third_party/humanoid-vla
.venv/bin/python third_party/humanoid-vla/scripts/fetch_assets.py
```

## 2. Full statistics

```sh
.venv/bin/python scripts/fault_study/reproduce_statistics.py
```

It runs all 13 analyses on the published scores, compares the main results with the published ones and keeps the full outputs in
`outputs/statistics/`. [scripts/fault_study](../scripts/fault_study/README.md) lists the single commands.

**Warnings on Apple computers.** NumPy may print `divide by zero`, `overflow` or `invalid value encountered in matmul`. These are false alarms
of Apple's Accelerate library, which NumPy uses there. They also appear when two small tables of ordinary numbers are multiplied. We ran
the three analyses that multiply matrices a second time without that library: no warning, and exactly the same output.

## 3. Tests without graphics or robot programs

```sh
MUJOCO_GL=disable .venv/bin/python -m pytest -m "not graphics and not linux"
```

This works on Linux and on a Mac, also over SSH or in a container. It includes the tests of the prediction and follow-up analyses.

## 4. Everything, with simulation and cameras

```sh
.venv/bin/python -m pytest
```

| Marker | Tests that | Need |
|---|---|---|
| `graphics` | draw a picture | a working MuJoCo graphics backend |
| `linux` | run a robot program in its own process | Linux, for its memory limit |
| `sandbox` | run it inside bubblewrap (also counted as `linux`) | Linux and bubblewrap |

- **Linux:** the package chooses `MUJOCO_GL=egl`. An NVIDIA GPU is the tested setup. Without a GPU, Mesa's software EGL also works but the camera
  tests are slow, and on a busy computer they can run into their time limit.
- **Mac:** `MUJOCO_GL=cgl .venv/bin/python -m pytest`. One test draws a picture and needs a logged-in desktop session. Over SSH or in a
  restricted shell, MuJoCo fails there with a CoreGraphics error. Use level 3 in that case. Tests that need Linux are skipped.
- **Ubuntu 24.04:** unprivileged bubblewrap needs Ubuntu's `bwrap-userns-restrict` profile, which ships disabled in `apparmor-profiles`:

```sh
sudo install -m 644 /usr/share/apparmor/extra-profiles/bwrap-userns-restrict /etc/apparmor.d/
sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict
```

### Score a program again

Linux with bubblewrap only. No API calls.

```sh
.venv/bin/python scripts/fault_study/score_checked.py --set try --controllers results/robustness/controllers/frag_sonnet_sort_warned_b03.py \
    --conditions nominal weak_elbow wrong_shoulder_sensor --layouts 320000 5 --workers 4
```

This runs `score_faults.py`, the scorer of the study, and refuses result files that belong to another program, another version or other code.
Do not use `score_faults.py` alone for new work: it reuses every file that it finds.

## Commands that need files we did not publish

Agent runs, single episodes and logs lived in `outputs/`, which is not in the repository. These commands stop in a fresh clone with
`FileNotFoundError`, unless you made such runs yourself:

| Command | Needs | Published instead |
|---|---|---|
| `scripts/evaluate_runs.py --runs all` | `outputs/runs/` | [results/eval](../results/eval/), [results/controllers](../results/controllers/) |
| `scripts/make_media.py RUN` | `outputs/runs/`, `outputs/eval/` | the GIFs in [docs/media](media/) |
| `scripts/fault_study/audit_homemade_faults.py` | `outputs/runs/` | [own_fault_tests](../results/robustness/own_fault_tests/) |
| `scripts/fault_study/score_faults.py --runs PREFIX` | `outputs/runs/` | [the 60 programs](../results/robustness/controllers/), with `--controllers` |
| `scripts/fault_study/correction_off/run_fix.py collect` | `outputs/intervention/parts/`, made by `run_fix.py run` | [measured.json](../results/robustness/correction_off/measured.json) |
| `scripts/fault_study/check_scoring.py --void FILE` | the void first scoring | nothing. The [write-up](FAULT_STUDY.md#7-checks-and-remaining-errors) gives the result |
| `scripts/fault_study/video/make_video.py --blender`, `make_preview.py`, `make_social_preview.py` | rendered pictures, made by `render_run.py` and `render_blender.py` | the videos and pictures in [docs/media](media/) |

`run_agent.py`, `run_campaign.py`, `run_study.py`, `prediction/predict.py` and `correction_off/predict_fix.py` call a model and **cost money**.
