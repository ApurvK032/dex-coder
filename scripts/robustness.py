"""Report descriptive results from the public scores and p29 recordings, offline."""

import csv
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "robustness"
GROUPS = ("normal", "warned", "chaos")
PRACTICE = ("limp_index_finger", "wrong_shoulder_sensor", "late_commands")
EXAM = ("limp_middle_finger", "jammed_middle_finger", "wrong_wrist_sensor",
        "slippery", "soft_elbow")
OTHER = ("unsupported_elbow", "jammed_index_finger", "locked_wrist_roll",
         "locked_wrist_pitch")
# Maps the short names in correction.csv to the original scores in controllers.csv.
CONDITIONS = {"soft": "soft_elbow", "shoulder": "wrong_shoulder_sensor",
              "healthy": "healthy"}
SEEDS = range(320000, 320050)
DEMO = "p29"
LAYOUT = 320006


def read_csv(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if Counter(reader.fieldnames or []) != Counter(fields):
            raise ValueError(f"{path.name}: unexpected or duplicate columns")
        for line, row in enumerate(reader, 2):
            if None in row or not all(row.values()):
                raise ValueError(f"{path.name}:{line}: incomplete or extra fields")
            yield row


def load_data(directory=DATA):
    """Validate the matched design, all paired outcomes and original-score joins."""
    scores = ("healthy", *PRACTICE, *EXAM, *OTHER)
    fields = ("controller", "task", "group", "block", "calibration",
              "layouts_per_condition", *scores)
    controllers = {}
    blocks = defaultdict(list)
    for row in read_csv(directory / "controllers.csv", fields):
        cid = row["controller"]
        if cid in controllers or row["calibration"] not in ("A", "B", "C", "D"):
            raise ValueError(f"{cid}: duplicate ID or unknown calibration label")
        if int(row["layouts_per_condition"]) != len(SEEDS):
            raise ValueError(f"{cid}: expected 50 layouts")
        for field in scores:
            row[field] = int(row[field])
            if not 0 <= row[field] <= len(SEEDS):
                raise ValueError(f"{cid}: invalid count for {field}")
        blocks[int(row["block"])].append(row)
        controllers[cid] = row

    if set(controllers) != {f"p{i:02}" for i in range(60)} or set(blocks) != set(range(1, 21)):
        raise ValueError("Expected p00–p59 and 20 blocks")
    for block, rows in blocks.items():
        if (Counter(r["group"] for r in rows) != Counter(GROUPS)
                or len({r["task"] for r in rows}) != 1):
            raise ValueError(f"Block {block}: expected one controller per group on one task")
    if Counter(rows[0]["task"] for rows in blocks.values()) != {"sort": 10, "stack": 10}:
        raise ValueError("Expected 10 sorting and 10 stacking blocks")

    outcomes = [f"{key}_{state}" for key in CONDITIONS for state in ("on", "off")]
    peaks = ("soft_max_deg", "healthy_max_deg")
    paired = defaultdict(dict)
    for row in read_csv(directory / "correction.csv", ["controller", "layout", *outcomes, *peaks]):
        cid, seed = row["controller"], int(row["layout"])
        if seed in paired[cid] or seed not in SEEDS:
            raise ValueError(f"{cid}/{seed}: duplicate or unknown layout")
        for field in outcomes:
            if row[field] not in ("0", "1"):
                raise ValueError(f"{cid}/{seed}: invalid {field}")
            row[field] = int(row[field])
        for field in peaks:
            row[field] = float(row[field])
            if not isfinite(row[field]) or row[field] < 0:
                raise ValueError(f"{cid}/{seed}: invalid {field}")
        paired[cid][seed] = row

    probe = {c for c, row in controllers.items() if row["calibration"] in ("B", "C")}
    if len(probe) != 34 or set(paired) != probe:
        raise ValueError("Expected all 34 table-probe controllers and no others")
    for cid, layouts in paired.items():
        if set(layouts) != set(SEEDS):
            raise ValueError(f"{cid}: missing layout")
        for condition, score in CONDITIONS.items():
            if sum(r[condition + "_on"] for r in layouts.values()) != controllers[cid][score]:
                raise ValueError(f"{cid}: original {score} disagrees between CSVs")
    return controllers, dict(paired)


def group_means(controllers, fields):
    """Each controller and condition receives equal weight."""
    totals = Counter()
    for row in controllers.values():
        totals[row["group"]] += sum(row[k] for k in fields)
    denominator = len(controllers) // len(GROUPS) * len(SEEDS) * len(fields)
    return {g: 100 * totals[g] / denominator for g in GROUPS}


def task_means(controllers, fields):
    """The same means inside each task: {(task, group): %}. Ten controllers per cell."""
    return {(task, g): mean for task in ("sort", "stack") for g, mean in
            group_means({c: r for c, r in controllers.items() if r["task"] == task}, fields).items()}


def rates(rows, condition):
    """Return on %, off %, and the change in percentage points before rounding."""
    on = sum(r[condition + "_on"] for r in rows)
    off = sum(r[condition + "_off"] for r in rows)
    return tuple(100 * n / len(rows) for n in (on, off, off - on))


def full_reversal(row):
    """Both healthy runs succeed, soft is rescued, and shoulder success is lost."""
    return (row["healthy_on"] == row["healthy_off"] == 1
            and (row["soft_on"], row["soft_off"]) == (0, 1)
            and (row["shoulder_on"], row["shoulder_off"]) == (1, 0))


def changes(paired):
    return {cid: (rates(rows.values(), "soft")[2], rates(rows.values(), "shoulder")[2])
            for cid, rows in paired.items()}


def demo_probes(layouts, path=DATA / "p29_summary.json"):
    """Join all six recorded trials per seed and keep each original's first probe."""
    trials = json.loads(path.read_text(encoding="utf-8"))
    versions = {"original": "on", "off": "off"}
    remaining = {(s, c, v) for s in SEEDS for c in CONDITIONS for v in versions}
    probes = {c: {} for c in CONDITIONS}
    for trial in trials:
        key = trial["seed"], trial["condition"], trial["version"]
        seed, condition, version = key
        if key not in remaining:
            raise ValueError(f"Unexpected or duplicate recording: {key}")
        remaining.remove(key)
        if (trial["error"] or trial["output_cut"] or not trial["same_actions_when_logged"]
                or not trial["replay_identical"]):
            raise ValueError(f"Recording failed a replay check: {key}")
        outcome = layouts[seed][f"{condition}_{versions[version]}"]
        if (trial["outcome"] == "success") != outcome:
            raise ValueError(f"Recorded outcome disagrees with paired data: {key}")
        if version == "original":
            probe = trial["beliefs"][0]
            if condition == "soft":
                # The event log starts at zero. Check the first correction actually used.
                first_change = trial["assumed"][1]
                if first_change != [probe["t"], *probe["guess_deg"]]:
                    raise ValueError(f"Estimated and applied corrections differ: {key}")
            probes[condition][seed] = probe
    if remaining:
        raise ValueError(f"Missing {len(remaining)} p29 recordings")
    return probes


def report(controllers, paired):
    print("Task success (%)           Standard    Warned    Warned + tool")
    for name, fields in [("Healthy", ("healthy",)), ("Three named faults", PRACTICE),
                         ("Five exam faults", EXAM), ("Soft elbow", ("soft_elbow",))]:
        means = group_means(controllers, fields)
        print(f"{name:25} {means['normal']:9.1f} {means['warned']:9.1f} {means['chaos']:16.1f}")
    for label, fields in [("Five faults", EXAM), ("Excluding soft elbow", EXAM[:-1])]:
        means = group_means(controllers, fields)
        print(f"{label}, warned minus standard: {means['warned'] - means['normal']:+.1f} pp")

    print("\nBy task (%), exploratory     Sorting: standard, warned     Stacking: standard, warned")
    for label, fields in [("Five faults", EXAM), ("Excluding soft elbow", EXAM[:-1]), *((f.replace("_", " "), (f,)) for f in EXAM)]:
        means = task_means(controllers, fields)
        print(f"  {label:22}" + "".join(f"{means[t, 'normal']:12.2f} {means[t, 'warned']:6.2f} ({means[t, 'warned'] - means[t, 'normal']:+6.2f})" for t in ("sort", "stack")))

    all_rows = [r for layouts in paired.values() for r in layouts.values()]
    print(f"\nCorrection on -> off    {DEMO}, layout {LAYOUT}   {DEMO}, 50 layouts    All 34 controllers")
    for condition in CONDITIONS:
        trial = paired[DEMO][LAYOUT]
        outcome = ["pass" if trial[f"{condition}_{s}"] else "fail" for s in ("on", "off")]
        a, b, _ = rates(paired[DEMO].values(), condition)
        x, y, delta = rates(all_rows, condition)
        print(f"{condition:25}{outcome[0]} -> {outcome[1]}        {a:3.0f}% -> {b:3.0f}%"
              f"      {x:.1f}% -> {y:.1f}% ({delta:+.1f} pp)")

    counts = Counter(r["controller"] for r in all_rows if full_reversal(r))
    tradeoffs = sum(soft > 0 and shoulder < 0 for soft, shoulder in changes(paired).values())
    print(f"\nFull reversals: {counts[DEMO]}/50 for {DEMO}, {sum(counts.values())}/{len(all_rows)}"
          f" pairs across {len(counts)}/{len(paired)} controllers.")
    print(f"Mean soft success up and shoulder success down: {tradeoffs}/{len(paired)} controllers.")
    turns = Counter((r["soft_on"], r["soft_off"]) for r in all_rows)
    print(f"Soft elbow: {turns[0, 1]} rescued, {turns[1, 0]} lost, {turns[1, 1]} passed both,"
          f" {turns[0, 0]} failed both.")

    probes = demo_probes(paired[DEMO])
    print(f"\n{DEMO} only, measured contact at the first reported touch:")
    for condition, events in probes.items():
        count = sum(p["really_touching"] for p in events.values())
        print(f"  {condition}: {count}/{len(events)}")
    soft = probes["soft"].values()
    gap = median(p["hand_height_mm"] for p in soft)
    corrections = Counter(p["guess_deg"][0] for p in soft)
    print(f"Soft elbow median gap: {gap:.0f} mm")
    for degrees, count in sorted(corrections.items()):
        print(f"Applied shoulder correction: {degrees:.1f}° on {count}/{len(soft)} layouts")


if __name__ == "__main__":
    report(*load_data())
