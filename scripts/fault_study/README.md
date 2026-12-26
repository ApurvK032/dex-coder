# Running and checking the fault study

[REPRODUCE.md](../../docs/REPRODUCE.md) has the installation, the four levels of checking and what each needs. All statistics in one command:

```bash
.venv/bin/python scripts/fault_study/reproduce_statistics.py
```

The single analyses, from the repository root. They need no GPU, no API key and no simulation. On a Mac, or without graphics, put
`MUJOCO_GL=disable` in front of them.

```bash
D=results/robustness; S=scripts/fault_study
.venv/bin/python $S/analyze_fragility.py $D/scores/study.json --selection $D/scores/selection.json   # main tests, all tables
.venv/bin/python $S/independent_check.py                                                             # the same, written separately
.venv/bin/python $S/sensitivity_elbow.py $D/scores/study.json $D/scores/elbow.json                   # elbow without gravity support
.venv/bin/python $S/check_scoring.py $D/scores/study.json --kind main                                # is every episode there? (errors and retries: scripts/verify_study.py)
.venv/bin/python $S/correction_off/recheck.py                                                        # correction switched off
.venv/bin/python $S/correction_off/group_view.py                                                     # and what it does to the group gap
```

| Step | Files |
|---|---|
| Plan the runs, build the agents' views, run the agents (**costs API money**) | `make_plan.py`, `build_views.py`, `run_study.py`, `memory_guard.py` |
| Score programs in the simulator (Linux with bubblewrap) | `score_checked.py`, which runs the study's scorer `score_faults.py` and refuses results that belong to something else. `check_scoring.py` |
| Analysis | `reproduce_statistics.py` runs all statistics: `analyze_fragility.py`, `independent_check.py`, `sensitivity_elbow.py`, `elbow_details.py` and those below. `measure_elbow.py` measures the elbow fault in the simulator. `ELBOW_READING_RULE.md` |
| Faults that agents tested on their own | `audit_homemade_faults.py`, `homemade_read.py` |
| Switch the sensor correction off | `correction_off/` |
| Predictions by Claude Opus 5.6 | `prediction/`, `correction_off/predict_fix.py`, `correction_off/evaluate_fix.py` |
| Record p29 and make the video | `video/` (Blender 5.3 and a Mac for the pictures) |

To score a published program again (Linux with bubblewrap only), for example p29 on five layouts:

```bash
.venv/bin/python scripts/fault_study/score_checked.py --set try --controllers results/robustness/controllers/frag_sonnet_sort_warned_b03.py \
    --conditions nominal weak_elbow wrong_shoulder_sensor --layouts 320000 5 --workers 4
```

In code and data the soft elbow is called `weak_elbow`, its name in the plan. The names `normal`, `warned` and `chaos` are the standard prompt,
the warning, and the warning with the fault tool.
