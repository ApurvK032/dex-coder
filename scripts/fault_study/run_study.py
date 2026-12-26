"""Run a study plan (scripts/fault_study/make_plan.py) unattended, in plan order, a few runs at a time.

    .venv/bin/python scripts/fault_study/run_study.py configs/main_sonnet.json --parallel 6 --cap 5 \\
        --deadline 2026-12-24T23:30

It never starts a run that could overshoot: money already spent, plus what the active runs are
still expected to spend, plus the new run must fit under --cap. It also stops starting runs when
outputs/STOP exists (create it to stop everything), near --deadline, when the disk is nearly full,
or after three void runs in a row. A run that was cut off (network or API error, no credit, STOP,
reboot) is void and gets repeated, at most twice, as <run_id>_r2 and _r3. Finished runs are skipped,
so the same command resumes an interrupted study.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from dexcoder.agent import CALL_RESERVE_USD, MODELS, REPO, RUNS_DIR, STOP_FILE, finished
from dexcoder.ledger import Ledger

LOGS = REPO / "outputs" / "campaign"
MIN_FREE_GB = 25
NOT_STARTED = 3  # run_agent.py's exit code when too little budget is left


def next_attempt(run_id: str) -> str | None:
    """The name to run next: the run itself, or <run_id>_r2, _r3 after void or cut-off attempts.
    None if an attempt finished or all three are used."""
    for name in (run_id, f"{run_id}_r2", f"{run_id}_r3"):
        if finished(name):
            return None
        if not (RUNS_DIR / name).exists():
            return name
    return None


def margin(run: dict, expect_usd: float) -> float:
    """Kept free so that the last runs finish: agents stop when one more call might pass the cap, and
    some runs cost more than expected."""
    return CALL_RESERVE_USD[MODELS[run["model"]]] + 0.25 * expect_usd


def say(*words) -> None:
    print(time.strftime("%H:%M:%S"), *words, flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("plan")
    p.add_argument("--parallel", type=int, default=6)
    p.add_argument("--cap", type=float, required=True, help="global spend cap over every run in the ledger ($)")
    p.add_argument("--expect-usd", type=float, required=True, help="expected cost of one run in this plan ($)")
    p.add_argument("--deadline", required=True, help="local time by which every run must be finished")
    p.add_argument("--run-min", type=float, default=45, help="start nothing later than this many minutes before the deadline")
    p.add_argument("--effort", default="high")
    p.add_argument("--stagger-s", type=float, default=5)
    a = p.parse_args()
    deadline = datetime.fromisoformat(a.deadline).timestamp()
    ledger = Ledger(REPO / "outputs" / "ledger.jsonl", a.cap)
    LOGS.mkdir(parents=True, exist_ok=True)
    pending = [r for r in json.loads(Path(a.plan).read_text()) if next_attempt(r["run_id"])]
    say(f"{len(pending)} runs to do; ${ledger.total():.2f} spent so far, cap ${a.cap:.2f}")
    active: dict[str, tuple[subprocess.Popen, dict]] = {}
    errors, stopped, announced = 0, None, False
    while True:
        for run_id, (proc, run) in list(active.items()):
            if proc.poll() is None:
                continue
            del active[run_id]
            if proc.returncode == NOT_STARTED:
                pending.insert(0, run)
                stopped = stopped or "too little budget left for another run"
                continue
            path = RUNS_DIR / run_id / "run.json"
            why = json.loads(path.read_text())["end_reason"] if path.exists() else f"no result, exit {proc.returncode}"
            say("finished" if finished(run_id) else "VOID", run_id, f"${ledger.total(run_id):.2f}", str(why)[:200])
            errors = 0 if finished(run_id) else errors + 1
            if next_attempt(run["run_id"]):
                pending.insert(0, run)
        if stopped is None and pending:
            left = sum(max(0.0, a.expect_usd - ledger.total(i)) for i in active)
            if STOP_FILE.exists():
                stopped = "outputs/STOP exists: " + STOP_FILE.read_text()[:200]
            elif errors >= 3:
                stopped = "three void runs in a row"
            elif time.time() > deadline - 60 * a.run_min:
                stopped = "too close to the deadline"
            elif shutil.disk_usage(REPO).free < MIN_FREE_GB * 1e9:
                stopped = "disk nearly full"
            elif ledger.total() + left + a.expect_usd + margin(pending[0], a.expect_usd) > a.cap:
                stopped = "the next run might not fit under the cap" if not active else None
            elif len(active) < a.parallel:
                run = pending.pop(0)
                run_id = next_attempt(run["run_id"])
                cmd = [sys.executable, str(REPO / "scripts/run_agent.py"), "--run-id", run_id, "--kind", run["kind"],
                       "--model", run["model"], "--arm", run["arm"], "--max-turns", str(run["max_turns"]),
                       "--max-usd", str(run["max_usd"]), "--cap", str(a.cap), "--effort", a.effort,
                       "--expect-usd", str(a.expect_usd)]
                with (LOGS / f"{run_id}.log").open("w") as log:
                    active[run_id] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO), run)
                say("started", run_id, MODELS[run["model"]])
                time.sleep(a.stagger_s)
                continue
        if stopped and not announced:
            announced = True
            say("starting no more runs:", stopped)
        if not active and (stopped or not pending):
            break
        time.sleep(5)
    say(f"done: ${ledger.total():.2f} spent, {len(pending)} runs not started")
    return 0


if __name__ == "__main__":
    sys.exit(main())
