"""Run one coaching run: one model writes a controller for one task.

    .venv/bin/python scripts/run_agent.py --run-id pilot_opus_sort --kind sort --model opus \
        --max-turns 40 --max-usd 6

Spends real API money (key from ANTHROPIC_API_KEY or ~/.config/dexcoder/anthropic_api_key). The global cap in
outputs/ledger.jsonl stops every run before total spend passes --cap. Create outputs/STOP to
stop all runs before their next API call.
"""

import argparse
import json
import sys

from dexcoder.agent import MODELS, REPO, AgentRun, RunConfig, make_client
from dexcoder.agent_view import VIEWS
from dexcoder.ledger import Ledger
from dexcoder.prompts import ARMS
from dexcoder.tasks import TASK_KINDS

NOT_STARTED = 3  # exit code: too little budget left, nothing was run
LEDGER = REPO / "outputs" / "ledger.jsonl"
# Expected cost of a full run. A run is not started unless this much budget is left, so the global
# cap does not cut runs off halfway. The two 5.6 figures are guesses until the pilots are in.
FULL_RUN_USD = {"opus": 2.6, "sonnet": 1.4, "haiku": 0.15}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--kind", choices=TASK_KINDS, required=True)
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--max-usd", type=float, default=6.0)
    p.add_argument("--effort", default="high")
    p.add_argument("--cap", type=float, default=95.0, help="global spend cap across all runs ($)")
    p.add_argument("--mode", choices=("state", "vision"), default="state",
                   help="vision: the controller gets camera images instead of cube poses")
    p.add_argument("--arm", choices=ARMS, default="normal", help="study group (dexcoder.prompts)")
    p.add_argument("--expect-usd", type=float, help="budget that must be left to start (default: per model)")
    p.add_argument("--max-wall-min", type=float, default=90.0)
    a = p.parse_args()
    if not VIEWS.exists():
        raise SystemExit("build the agent views first: .venv/bin/python scripts/fault_study/build_views.py")
    cfg = RunConfig(run_id=a.run_id, kind=a.kind, model=MODELS[a.model], max_turns=a.max_turns,
                    max_usd=a.max_usd, effort=a.effort, mode=a.mode, arm=a.arm,
                    max_wall_s=60 * a.max_wall_min)
    ledger = Ledger(LEDGER, a.cap)
    need = min(a.max_usd, a.expect_usd or FULL_RUN_USD[a.model])
    spent = ledger.total()
    if spent + need > a.cap:
        print(json.dumps({"run_id": a.run_id, "skipped": f"not started: ${spent:.2f} spent; a full run needs about ${need:.2f} under the ${a.cap:.2f} cap"}))
        return NOT_STARTED
    state = AgentRun(cfg, ledger, make_client(), sandbox=True).run()
    print(json.dumps({"run_id": a.run_id, "end_reason": state.end_reason, "turns": state.turn,
                      "cost_usd": round(state.cost_usd, 4), "versions": state.versions,
                      "trials": [(t["k"], t["successes"], t["n"]) for t in state.trials]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
