# Lock files

Before each step of the study we wrote down the time and the SHA-256 checksums of the plan, the code, the prompts, the changed programs
and the predictions. These are those files, unchanged. They were written on the computer that ran the study, so they are our own
record and not an independent proof of the times.

These published files still have their locked checksums:

- the [plan](../../../docs/FAULT_STUDY_PLAN.md) and the plan of the [follow-up](../../../scripts/fault_study/correction_off/PLAN.md)
- the package code in `src/dexcoder/`, except two comments (`evaluate.py`, `vision.py`) and a later bug fix in the camera mode (`vision.py`), which this study does not use, and the agents' views in `agent_views/`
- all 68 programs of the follow-up, and both sets of predictions

Most scripts and some tests differ from their locked versions because their file paths were changed for this repository. A few locked files
are not published: machine-specific start scripts, run lists that were never used, and an early version of the analysis.
