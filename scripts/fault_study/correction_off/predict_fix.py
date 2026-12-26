"""Side experiment 2: can Opus 5.6 tell from the code which programs recover when their sensor correction is switched off?

    predict_fix.py prepare    build the 34 prompts (no API)
    predict_fix.py count      exact input tokens (free) and the worst-case cost
    predict_fix.py pilot      one standard request with a program that is not in the study
    predict_fix.py send       the 34 programs as one batch; refuses if the worst case does not fit
    predict_fix.py collect    wait for the batch, cancel what is unfinished at 02:45, save the answers

Unlike the first prediction experiment, Opus is told our suspected cause here. See PLAN.md. The main study is not touched.
"""

import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "results" / "robustness"
sys.path[:0] = [str(REPO / "src"), str(Path(__file__).resolve().parents[1] / "prediction")]
HERE, OUT = Path(__file__).resolve().parent, REPO / "outputs" / "intervention"
MODEL, EFFORT, MAX_TOKENS = "claude-opus-5-6", "medium", 6000
EXPERIMENT_CAP, TOTAL_CAP = 3.13, 100.0
STANDARD, BATCH = (4.0, 20.0), (2.0, 10.0)  # $ per million tokens, input and output
LAST_SEND, CANCEL_AT = "2026-12-25T01:15", "2026-12-25T02:45"
# The one variable of each program that holds its estimate of the sensor error (read from the code by anonymous ID).
VARIABLE = dict(p00="off", p02="delta", p05="offset", p06="err", p07="off", p09="delta", p11="bias", p12="bias", p14="b", p16="off", p18="b", p19="b",
                p20="off", p22="delta", p23="off", p24="bias", p27="err", p29="off", p30="bias", p31="delta", p32="delta", p33="off", p37="off", p38="offset",
                p41="delta", p45="b", p47="bias", p50="offset", p51="delta", p54="delta", p55="delta", p57="e", p58="delta", p59="delta")
PILOT, PILOT_VARIABLE = "pilot_sonnet_sort_warned", "offset"
QUESTIONS = """\
# The program's sensor correction
During the episode this program estimates whether an arm joint sensor reads wrong, and corrects its motion for that. It uses contact with the \
table for this, alone or together with other signs. Its current estimate of the sensor error is stored in `self.{var}`.

# How the program is tested
Two versions of the program are run:
- original: the program below.
- correction off: the same program, except that `self.{var}` always stays at zero, whatever the program measures, assumes or tries. Everything \
else is still carried out: the touching motion, finger and delay tests, retries, and any other kind of compensation.

Each version runs on the same 50 random layouts under two conditions, present for the whole episode:
- healthy: nothing is wrong with the robot.
- soft elbow: the elbow's position servo has 8% of its normal stiffness. Its damping, torque limit and gravity support are normal, so the elbow \
follows its target poorly and gives way under load.
In both conditions all joint sensors read correctly, so the right correction is zero. The program is not told about the soft elbow, and \
robot.model still describes a healthy robot. A layout counts as solved only if the outcome is "success".

# What to judge
The people who test these programs suspect that a soft elbow can fool the correction: the program may take the elbow's lag for contact or for a \
sensor error, and then use a wrong correction. This may be true for all, some or none of the programs. The program may also fail with a soft \
elbow for other reasons, which switching the correction off would not cure. Judge this program by its own code. You cannot run anything.

Percentages are whole numbers from 0 to 100, your best estimate over the 50 layouts:
- error_estimate_from: what the program uses to estimate a sensor error.
- elbow_can_fool_it: could the soft elbow make it infer a sensor error that is not there?
- deciding_code: the function and calculation that create or prevent this, in at most 30 words.
- wrong_correction: original program, soft elbow: percentage of layouts in which `self.{var}` is at any time 2 degrees or more away from zero for any joint.
- healthy: original program, healthy robot: percentage solved.
- soft_elbow: original program, soft elbow: percentage solved.
- healthy_off: correction off, healthy robot: percentage solved.
- soft_elbow_off: correction off, soft elbow: percentage solved.
- confidence: how sure you are of soft_elbow_off, from 0 (a guess) to 100 (certain).
- reason: why soft_elbow_off is or is not higher than soft_elbow, in at most 40 words."""
NUMBERS = ("wrong_correction", "healthy", "soft_elbow", "healthy_off", "soft_elbow_off", "confidence")
SOURCES = ("table contact only", "start pose and table contact", "table contact and other signs")
SCHEMA = {"type": "object", "properties": {"error_estimate_from": {"type": "string", "enum": list(SOURCES)}, "elbow_can_fool_it": {"type": "boolean"},
                                           "deciding_code": {"type": "string"}, **{k: {"type": "integer"} for k in NUMBERS}, "reason": {"type": "string"}}}
SCHEMA |= {"required": list(SCHEMA["properties"]), "additionalProperties": False}


def build(description_part: str, var: str, code: str) -> str:
    return f"{description_part}{QUESTIONS.format(var=var)}\n\n<program>\n{code}</program>"


def intro(old: str) -> str:
    """The task and robot description exactly as in the first experiment, up to the questions."""
    head, mark, _ = old.partition("</description>\n\n")
    return head.replace(", how the program is tested, and the program.", ", questions about the program, and the program.") + mark


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads((DATA / "prediction/prompts.json").read_text())
    labels = {r["program"]: r["label"] for r in csv.DictReader((HERE / "blind_sensor_labels.tsv").open(), delimiter="\t")}
    assert set(VARIABLE) == {p for p, x in labels.items() if x in "BC"} and len(VARIABLE) == 34
    prompts = {}
    for p, var in VARIABLE.items():
        code = old["prompts"][p].split("<program>\n", 1)[1].removesuffix("</program>")
        assert f"self.{var}" in code
        prompts[p] = build(intro(old["prompts"][p]), var, code)
    (OUT / "prompts.json").write_text(json.dumps({"model": MODEL, "effort": EFFORT, "max_tokens": MAX_TOKENS, "system": old["system"], "schema": SCHEMA, "prompts": prompts}, indent=1) + "\n")
    print(len(prompts), "prompts,", sum(map(len, prompts.values())), "characters")


def params(text: str, system: str) -> dict:
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "system": system, "messages": [{"role": "user", "content": text}],
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}}}


def valid(text: str) -> dict | None:
    try:
        a = json.loads(text)
    except ValueError:
        return None
    ok = isinstance(a, dict) and set(a) == set(SCHEMA["properties"]) and all(isinstance(a[k], int) and 0 <= a[k] <= 100 for k in NUMBERS)
    return a if ok and a["error_estimate_from"] in SOURCES else None


def cost(n_in: int, n_out: int, price: tuple) -> float:
    return (n_in * price[0] + n_out * price[1]) / 1e6


def book(ledger, run_id: str, message, price: tuple, note: str) -> dict:
    """One line in the project's ledger, with the batch discount where it applies."""
    u = message.usage
    usage = {k: getattr(u, k, 0) or 0 for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
    usd = cost(usage["input_tokens"] + usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"], usage["output_tokens"], price)
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "run_id": run_id, "model": MODEL, "usage": usage, "cost_usd": round(usd, 6), "request_id": message.id, "note": note}
    with ledger._locked() as f:
        f.seek(0, 2)
        f.write(json.dumps(entry) + "\n")
    text = next((b.text for b in message.content if b.type == "text"), "")
    return {"answer": valid(text) if message.stop_reason == "end_turn" else None, "stop_reason": message.stop_reason, "model": message.model, "usage": usage, "cost_usd": round(usd, 6)}


def spent_here(ledger) -> float:
    return sum(json.loads(x)["cost_usd"] for x in ledger.path.read_text().splitlines() if '"run_id": "fix_' in x)


def load() -> dict:
    return json.loads((OUT / "prompts.json").read_text())


def count(client) -> dict:
    d = load()
    with ThreadPoolExecutor(6) as pool:
        ask = lambda t: client.messages.count_tokens(**{k: v for k, v in params(t, d["system"]).items() if k != "max_tokens"}).input_tokens  # noqa: E731
        n = dict(zip(d["prompts"], pool.map(ask, d["prompts"].values()), strict=True))
    worst = sum(cost(x, MAX_TOKENS, BATCH) for x in n.values())
    print(f"input tokens {sum(n.values())}, per program {min(n.values())}-{max(n.values())}; worst case of the batch ${worst:.4f}")
    return {"tokens": n, "worst": worst}


def fits(ledger, worst: float) -> bool:
    here, total = spent_here(ledger), ledger.total()
    print(f"spent here ${here:.4f}, project ${total:.4f}, worst case to come ${worst:.4f} -> at most ${here + worst:.4f} here and ${total + worst:.4f} in total")
    return here + worst <= EXPERIMENT_CAP and total + worst <= TOTAL_CAP


def main() -> int:
    step = sys.argv[1]
    if step == "prepare":
        prepare()
        return 0
    from dexcoder.agent import RUNS_DIR, make_client
    from dexcoder.ledger import Ledger

    client, ledger, now = make_client(), Ledger(REPO / "outputs" / "ledger.jsonl", TOTAL_CAP), lambda: time.strftime("%Y-%m-%dT%H:%M")
    if step == "count":
        fits(ledger, count(client)["worst"] + cost(16_000, MAX_TOKENS, STANDARD))
    elif step == "pilot":
        from predict import clean

        d = load()
        text = build(intro(json.loads((DATA / "prediction/prompts.json").read_text())["prompts"]["p02"]), PILOT_VARIABLE, clean((RUNS_DIR / PILOT / "controller.py").read_text()))
        if not fits(ledger, count(client)["worst"] + cost(16_000, MAX_TOKENS, STANDARD)):
            raise SystemExit("does not fit; nothing sent")
        r = book(ledger, "fix_pilot", client.messages.create(**params(text, d["system"])), STANDARD, "intervention prediction, test request")
        print(json.dumps(r, indent=1))
    elif step == "send":
        d, path = load(), OUT / "batch.json"
        if path.exists() or now() > LAST_SEND or not fits(ledger, count(client)["worst"]):
            raise SystemExit("already sent, too late, or does not fit; nothing sent")
        b = client.messages.batches.create(requests=[{"custom_id": p, "params": params(t, d["system"])} for p, t in d["prompts"].items()])
        path.write_text(json.dumps({"id": b.id, "sent": now()}) + "\n")
        print("sent", b.id, now(), b.processing_status)
    elif step == "collect":
        batch, cancelled = json.loads((OUT / "batch.json").read_text())["id"], False
        while (b := client.messages.batches.retrieve(batch)).processing_status != "ended":
            if now() >= CANCEL_AT and not cancelled:
                client.messages.batches.cancel(batch)
                cancelled = True
                print("cancelled at", now(), flush=True)
            time.sleep(20)
        print("ended", now(), b.request_counts)
        path, done = OUT / "predictions.json", {}
        if path.exists():
            raise SystemExit("answers are already saved")
        for r in client.messages.batches.results(batch):
            done[r.custom_id] = book(ledger, f"fix_{r.custom_id}", r.result.message, BATCH, "intervention prediction, batch") if r.result.type == "succeeded" else {"answer": None, "stop_reason": r.result.type}
        path.write_text(json.dumps(dict(sorted(done.items())), indent=1) + "\n")
        out = [r["usage"]["output_tokens"] for r in done.values() if "usage" in r]
        print(f"valid answers {sum(bool(r['answer']) for r in done.values())} of 34, output tokens mean {sum(out) / max(1, len(out)):.0f}, max {max(out, default=0)}, "
              f"stop reasons {sorted({r['stop_reason'] for r in done.values()})}; spent here ${spent_here(ledger):.4f}, project ${ledger.total():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
