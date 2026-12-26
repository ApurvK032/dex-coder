"""Run every statistical analysis of the fault study on the published scores and compare the main results with the published ones.

    .venv/bin/python scripts/fault_study/reproduce_statistics.py

No simulation, graphics, network or API key. Full outputs go to outputs/statistics/. Exit code 1 if a script fails or a result differs.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE, DATA = "scripts/fault_study", "results/robustness"
KEY, STUDY, SELECTION, ELBOW = (f"{DATA}/{f}" for f in ("prediction/key.json", "scores/study.json", "scores/selection.json", "scores/elbow.json"))
RUNS = {  # name: (command, text that must appear in its output)
    "main_tests": ([f"{HERE}/analyze_fragility.py", STUDY, "--selection", SELECTION],
                   ["warned vs normal:  -11.2 points, 95% interval -15.1 to -7.7, 20 blocks, p = 0.0042, Holm-corrected 0.0125",
                    "chaos vs warned:   +8.4 points, 95% interval +2.3 to +14.5, 20 blocks, p = 0.0219, Holm-corrected 0.0439",
                    "chaos vs normal:   -2.8 points, 95% interval -9.6 to +3.5, 20 blocks, p = 0.4631, Holm-corrected 0.4631",
                    "warned vs normal, without limp_middle_finger      -19.5 points, 95% interval -23.6 to -15.7",
                    "warned vs normal, without weak_elbow               +2.3 points, 95% interval -2.5 to +6.5"]),
    "main_tests_separate_code": ([f"{HERE}/independent_check.py"],
                                 ["warned-normal  -11.22  exact p 0.0042  Holm 0.0125", "chaos-warned    +8.38  exact p 0.0219  Holm 0.0439",
                                  "chaos-normal    -2.84  exact p 0.4631  Holm 0.4631"]),
    "elbow_without_gravity_support": ([f"{HERE}/sensitivity_elbow.py", STUDY, ELBOW], ["warned vs normal:  -10.6 points, 95% interval -14.5 to -7.1"]),
    "elbow_details": ([f"{HERE}/elbow_details.py"], ["w-n -10.6 [-14.4, -7.1]", "both elbow versions: 80%"]),
    "own_fault_tests": ([f"{HERE}/homemade_read.py"], ["{'normal': 0, 'warned': 20, 'chaos': 0}", "{'normal': 0, 'warned': 17, 'chaos': 10}"]),
    "correction_off": ([f"{HERE}/correction_off/evaluate_fix.py", f"{DATA}/correction_off/predictions.json", f"{DATA}/prediction/predictions.json", KEY,
                        f"{DATA}/correction_off/measured.json"], ["comes back: 54%", "can tell which programs get a wrong correction: True"]),
    "correction_off_separate_code": ([f"{HERE}/correction_off/recheck.py"], ["53.4 [39.7, 66.1]"]),
    "correction_off_groups": ([f"{HERE}/correction_off/group_view.py"], ["warned - normal -27.7 [-40.9, -16.3]"]),
    "predictions": ([f"{HERE}/prediction/evaluate.py", f"{DATA}/prediction/predictions.json", KEY, STUDY, SELECTION], ["+0.22   95% interval -0.08 to +0.46   p = 0.1033"]),
    **{f"complete_{k}": ([f"{HERE}/check_scoring.py", ELBOW if k == "elbow" else SELECTION if k == "selection" else STUDY, "--kind", k], ["PROBLEMS: 0"])
       for k in ("main", "extra", "selection", "elbow")},
}


def run(name: str) -> tuple[str, list[str], int]:
    command, expected = RUNS[name]
    p = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "MUJOCO_GL": "disable"})
    (ROOT / "outputs/statistics" / f"{name}.txt").write_text(p.stdout + ("\n--- stderr ---\n" + p.stderr if p.stderr else ""))
    wrong = [f"exit code {p.returncode}: {p.stderr.strip().splitlines()[-1] if p.stderr.strip() else ''}"] if p.returncode else []
    return name, wrong + [f"not found: {text}" for text in expected if text not in p.stdout], p.stderr.count("encountered in matmul")


def main() -> int:
    (ROOT / "outputs/statistics").mkdir(parents=True, exist_ok=True)
    failed = noisy = 0
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        for name, wrong, warnings in pool.map(run, RUNS):
            failed, noisy = failed + bool(wrong), noisy + warnings
            print(f"{'DIFFERENT' if wrong else 'ok':10}{name}" + "".join(f"\n            {w}" for w in wrong), flush=True)
    if noisy:
        print(f"{noisy} NumPy matmul warnings. On Apple computers they are false alarms, see docs/REPRODUCE.md.")
    print(f"{len(RUNS) - failed} of {len(RUNS)} analyses give the published results. Outputs: outputs/statistics/")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
