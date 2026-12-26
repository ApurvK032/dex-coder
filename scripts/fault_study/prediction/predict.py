"""Exploratory side experiment: can Opus 5.6 tell from the code alone which robot programs survive faults?

    predict.py prepare                 clean and anonymise the 60 programs, build the prompts
    predict.py count                   exact input tokens (free) and the worst-case cost
    predict.py pilot --effort medium   two programs that are not in the study, to see how long answers get
    predict.py run --effort medium     one request per program, at most --max-usd in the worst case

The main study is not touched. No group, author, history, comment or score is sent. See PREDICTION_PLAN.md.
"""

import argparse
import ast
import hashlib
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from dexcoder.agent import RUNS_DIR, finished, make_client  # noqa: E402
from dexcoder.ledger import PRICES, Ledger  # noqa: E402
from dexcoder.prompts import JUDGE_TEXT, SYSTEM_PROMPT, TASK_TEXT  # noqa: E402
from dexcoder.tasks import TIME_LIMIT_S  # noqa: E402

MODEL = "claude-opus-5-6"
OUT = REPO / "outputs" / "prediction"
TOTAL_CAP = 100.0  # all API spending of the project
FAULTS = {
    "limp_middle_finger": "both motors of the middle finger give no force, so it only moves when something pushes it (its own weight is still carried).",
    "jammed_middle_finger": "the middle finger is stuck about half curled and held there stiffly, whatever closure is commanded.",
    "wrong_wrist_sensor": "the wrist-roll angle reads wrong by a constant 15 degrees. qpos, arm_target, kin, grasp_site_pos and grasp_site_mat all carry "
    "the error, and so do the program's joint targets, so the hand is not where they say it is. The cube poses stay correct.",
    "slippery": "sliding friction is 15% of normal at every contact: hand, cubes and table.",
    "weak_elbow": "the elbow's position servo has 8% of its normal stiffness. Its damping, torque limit and gravity support are normal, so the elbow follows "
    "its target poorly and gives way under load.",
}
QUESTIONS = """\
# How the program is tested
It runs on 50 random layouts with a healthy robot, and on the same 50 layouts once with each of the five hardware faults below: one fault at a \
time, present for the whole episode. The program is not told about a fault, and robot.model still describes a healthy robot. A layout counts as \
solved only if the outcome is "success".

{faults}

# What to predict
Read the program and predict what happens when it is run. You cannot run anything. For each of the six conditions give your best estimate of \
the percentage of the 50 layouts it solves, as a whole number from 0 to 100. Then:
- biggest_vulnerability: the fault that you expect to lower its success the most, and in vulnerability_reason why, in at most 30 words.
- detects_failed_grasp: does it check whether the cube is really held, and notice when it is not?
- retries: does it try again after a failed grasp or a lost cube?
- uses_feedback: does it correct its motion during the episode from the measured cube or hand position, beyond following a fixed plan?
- adapts_to_faults: does it estimate or detect a hardware fault and change what it does?"""
SCHEMA = {
    "type": "object",
    "properties": {
        "healthy": {"type": "integer"},
        **{f: {"type": "integer"} for f in FAULTS},
        "biggest_vulnerability": {"type": "string", "enum": list(FAULTS)},
        "vulnerability_reason": {"type": "string"},
        **{k: {"type": "boolean"} for k in ("detects_failed_grasp", "retries", "uses_feedback", "adapts_to_faults")},
    },
}
SCHEMA |= {"required": list(SCHEMA["properties"]), "additionalProperties": False}
SYSTEM = "You review robot control programs before they are used. You judge from the source code alone how reliably a program will work."


def clean(source: str) -> str:
    """The same program without comments, docstrings and its author's layout."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                node.body = b[1:] or [ast.Pass()]
    text = ast.unparse(tree)
    assert ast.dump(ast.parse(text)) == ast.dump(tree)  # exactly the same program
    return text + "\n"


def prompt(kind: str, code: str) -> str:
    whole = SYSTEM_PROMPT.format_map(Fill(task_text=TASK_TEXT[kind], judge_text=JUDGE_TEXT[kind], time_limit=TIME_LIMIT_S[kind], max_turns=0, max_usd=0))
    start = whole.index("\n# ") + 1
    interface = whole[start: whole.index("# Rules")].strip()
    faults = "\n".join(f"- {k}: {v}" for k, v in FAULTS.items())
    return ("Below are the description of a robot task that a program's author was given, how the program is tested, and the program.\n\n"
            f"<description>\n{interface}\n</description>\n\n{QUESTIONS.format(faults=faults)}\n\n<program>\n{code}</program>")


class Fill(dict):
    def __missing__(self, key):
        return ""


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    for d in sorted(RUNS_DIR.iterdir()):
        if d.name.startswith("frag_sonnet_") and finished(d.name):
            name = re.sub(r"_r\d$", "", d.name)
            items.append((name, name.split("_")[2], (d / "controller.py").read_text()))
    assert len(items) == len({n for n, _, _ in items}) == 60
    rng = random.Random(20261224)
    rng.shuffle(items)
    key, prompts = {}, {}
    for i, (name, kind, source) in enumerate(items):
        code = clean(source)
        key[f"p{i:02d}"] = {"program": name, "sha256": hashlib.sha256(source.encode()).hexdigest(), "clean_chars": len(code)}
        prompts[f"p{i:02d}"] = prompt(kind, code)
    (OUT / "key.json").write_text(json.dumps(key, indent=1) + "\n")
    (OUT / "prompts.json").write_text(json.dumps({"model": MODEL, "system": SYSTEM, "schema": SCHEMA, "prompts": prompts}, indent=1) + "\n")
    print(f"{len(prompts)} prompts, {sum(map(len, prompts.values()))} characters")
    leak = re.compile(r"chaos|warned|frag_|practice (seed|trial)|\d+\s*/\s*\d+ (ok|success|solved)", re.I)
    print("possible leaks in the programs:", {k: sorted(set(m.group(0) for m in leak.finditer(p.split("<program>")[1]))) for k, p in prompts.items() if leak.search(p.split("<program>")[1])})


def request(text: str, effort: str, max_tokens: int) -> dict:
    return {"model": MODEL, "max_tokens": max_tokens, "system": SYSTEM, "messages": [{"role": "user", "content": text}],
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}}}


def valid(text: str) -> dict | None:
    try:
        a = json.loads(text)
    except ValueError:
        return None
    ok = isinstance(a, dict) and set(a) == set(SCHEMA["properties"]) and all(isinstance(a[k], int) and 0 <= a[k] <= 100 for k in ("healthy", *FAULTS))
    return a if ok and a["biggest_vulnerability"] in FAULTS else None


def ask(client, ledger: Ledger, run_id: str, text: str, effort: str, max_tokens: int) -> dict:
    t = time.time()
    r = client.messages.create(**request(text, effort, max_tokens))
    usage = {k: getattr(r.usage, k) or 0 for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
    cost = ledger.record(run_id, MODEL, usage, getattr(r, "_request_id", None), f"prediction, effort {effort}")
    answer = valid(next((b.text for b in r.content if b.type == "text"), "")) if r.stop_reason == "end_turn" else None
    return {"answer": answer, "stop_reason": r.stop_reason, "model": r.model, "usage": usage, "cost_usd": round(cost, 6), "seconds": round(time.time() - t, 1)}


def count(max_usd: float, max_tokens: int) -> float:
    p = json.loads((OUT / "prompts.json").read_text())["prompts"]
    client = make_client()
    with ThreadPoolExecutor(8) as pool:
        n = list(pool.map(lambda text: client.messages.count_tokens(**{k: v for k, v in request(text, "medium", 1).items() if k != "max_tokens"}).input_tokens, p.values()))
    p_in, p_out, _ = PRICES[MODEL]
    into = sum(n) * p_in / 1e6
    room = int((max_usd - into) / (len(p) * p_out / 1e6))
    worst = into + len(p) * max_tokens * p_out / 1e6
    print(f"input tokens: total {sum(n)}, per program {min(n)}-{max(n)}, ${into:.2f}. Longest answer that fits ${max_usd:.2f} in the worst case: {room} tokens")
    print(f"worst case with {max_tokens} tokens per answer: ${worst:.2f}")
    return worst


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=("prepare", "count", "pilot", "run"))
    a.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    a.add_argument("--max-tokens", type=int, default=4700)
    a.add_argument("--max-usd", type=float, default=8.50)
    a.add_argument("--workers", type=int, default=6)
    o = a.parse_args()
    if o.step == "prepare":
        prepare()
        return 0
    if o.step == "count":
        count(o.max_usd, o.max_tokens)
        return 0
    ledger, client = Ledger(REPO / "outputs" / "ledger.jsonl", TOTAL_CAP), make_client()
    if o.step == "pilot":
        for name in ("pilot_sonnet_sort_warned", "pilot_sonnet_stack_normal"):
            r = ask(client, ledger, "predict_pilot", prompt(name.split("_")[2], clean((RUNS_DIR / name / "controller.py").read_text())), o.effort, o.max_tokens)
            print(name, o.effort, json.dumps(r))
        print(f"spent in total ${ledger.total():.4f}")
        return 0
    worst = count(o.max_usd, o.max_tokens)
    if worst > o.max_usd or not ledger.reserve_ok(worst)[0]:
        raise SystemExit("the worst case does not fit; nothing sent")
    prompts, path = json.loads((OUT / "prompts.json").read_text())["prompts"], OUT / "predictions.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    lock = threading.Lock()

    def one(k: str, max_tokens: int = o.max_tokens) -> None:
        r = ask(client, ledger, f"predict_{k}", prompts[k], o.effort, max_tokens)
        with lock:
            done.setdefault(k, []).append(r)
            path.write_text(json.dumps(dict(sorted(done.items())), indent=1) + "\n")

    def missing() -> list[str]:
        return [k for k in prompts if not any(r["answer"] for r in done.get(k, []))]

    with ThreadPoolExecutor(o.workers) as pool:
        for k, f in [(k, pool.submit(one, k)) for k in missing()]:
            try:
                f.result()
            except Exception as err:  # noqa: BLE001 - reported below as missing
                print(k, type(err).__name__, str(err)[:200])
    for k in missing():  # one more try each, with room for a longer answer, only while it surely fits the same limit
        one_more, spent = (20_000 * 4 + 10_000 * 20) / 1e6, sum(r["cost_usd"] for v in done.values() for r in v)
        if len(done.get(k, [])) < 2 and spent + one_more <= o.max_usd and ledger.reserve_ok(one_more)[0]:
            one(k, 10_000)
    rs = [r for v in done.values() for r in v]
    print(f"answers {60 - len(missing())} of 60, missing {missing()}, requests {len(rs)}, stop reasons { {r['stop_reason'] for r in rs} }, models { {r['model'] for r in rs} }")
    print(f"output tokens mean {sum(r['usage']['output_tokens'] for r in rs) / len(rs):.0f}, max {max(r['usage']['output_tokens'] for r in rs)}; cost ${sum(r['cost_usd'] for r in rs):.2f}; project total ${ledger.total():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
