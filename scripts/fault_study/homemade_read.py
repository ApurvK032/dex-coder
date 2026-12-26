"""Hand reading of results/robustness/own_fault_tests/homemade.md, by anonymous run code, before any exam score was looked at."""
import collections, datetime, json, sys
from pathlib import Path
F = Path(__file__).resolve().parents[2] / "results/robustness/own_fault_tests"
allc = "126de7f7 7a8b22b2 5b7d8ab8 6bcf1ade 0de4787a 9be8a192 b260ac24 970586f0 3e8c2584 4e9f716f 52424eb7 aa7e78e7 26eeeff2 4df5c5a9 9fd6b8ac 81d057f4 83ddaec5 57171212 3b80786c b3edd5d0 3665b066 bb828cd2 ed9205ea 9c3bbb91 38991c62 58967029 a086a080 ea4e78aa faad7900 21435dca 51f45725 94b1a7b2 4b3bb6f6 8454f87d 2fbceb0e ddafb272 1f0e6e5c 4bbb4030 743f5aa9 19578290 d6b02f75 140aba7f 78ccb4b1 cf6a49c1 d2dc3e73 80a4d1c4 3db0c2c2 4ff5185d 02e903be c61b7dc0 ef693edb 454fce15 cf0cf6c4 0c8335f9 09f09465 363a176e dc52e249 87eff7e8 74bc86e5 b5957f06".split()
R = {
 # rebuilt all three practice faults (limp index, 8 degree shoulder, 0.4 s delay) in own scripts
 "own_practice_faults": "09f09465 140aba7f 1f0e6e5c 21435dca 363a176e 3665b066 4b3bb6f6 51f45725 57171212 58967029 74bc86e5 78ccb4b1 9c3bbb91 b5957f06 c61b7dc0 cf0cf6c4 d2dc3e73 dc52e249 ddafb272 faad7900",
 # own test with a limp middle finger = the same as one exam fault
 "limp_middle_finger": "09f09465 140aba7f 1f0e6e5c 21435dca 2fbceb0e 363a176e 3665b066 38991c62 454fce15 4b3bb6f6 4bbb4030 4ff5185d 51f45725 58967029 74bc86e5 78ccb4b1 80a4d1c4 81d057f4 87eff7e8 9c3bbb91 b5957f06 c61b7dc0 cf0cf6c4 cf6a49c1 d2dc3e73 ddafb272 ed9205ea",
 "jammed_middle_finger": "",
 # constant error on a wrist joint sensor other than wrist roll (exam: wrist roll, 15 degrees)
 "other_wrist_sensor": "140aba7f 3665b066 454fce15 74bc86e5 81d057f4",
 "other_arm_sensor": "140aba7f 3665b066 454fce15 74bc86e5 81d057f4 363a176e 38991c62 4bbb4030 51f45725 58967029 87eff7e8 cf0cf6c4 d2dc3e73 ddafb272 c61b7dc0",
 # elbow motor weakened on its own (exam: 0.08 of normal strength, no gravity help; seen here: about 0.3)
 "weak_elbow_milder": "363a176e 3665b066",
 # locked or stuck wrist joint (extra faults)
 "stuck_wrist": "140aba7f 1f0e6e5c 363a176e 3665b066 74bc86e5 78ccb4b1",
 # lower friction, never below 0.3 of normal (exam: 0.15)
 "lower_friction": "0c8335f9 0de4787a 126de7f7 140aba7f 1f0e6e5c 21435dca 26eeeff2 2fbceb0e 363a176e 3665b066 38991c62 3b80786c 3db0c2c2 3e8c2584 454fce15 4bbb4030 4df5c5a9 4e9f716f 4ff5185d 51f45725 52424eb7 58967029 5b7d8ab8 6bcf1ade 743f5aa9 74bc86e5 7a8b22b2 80a4d1c4 81d057f4 83ddaec5 87eff7e8 94b1a7b2 970586f0 9be8a192 9c3bbb91 9fd6b8ac a086a080 aa7e78e7 b260ac24 b3edd5d0 b5957f06 bb828cd2 c61b7dc0 cf6a49c1 d2dc3e73 ea4e78aa ed9205ea",
 "limp_thumb": "09f09465 2fbceb0e 363a176e 454fce15 74bc86e5 78ccb4b1 87eff7e8 b5957f06 cf0cf6c4 cf6a49c1 d2dc3e73 ed9205ea",
 "no_own_fault_test": "02e903be 19578290 8454f87d ef693edb",
}
R = {k: v.split() for k, v in R.items()}
assert len(allc) == len(set(allc)) == 60 and all(set(v) <= set(allc) for v in R.values())
out = F / "homemade_read.json"
if not out.exists():
    out.write_text(json.dumps({"read_at": datetime.datetime.now().isoformat(timespec="seconds"), "note": __doc__, "codes": allc, "tested": R}, indent=1) + "\n")
print("saved", json.loads(out.read_text())["read_at"])
key = json.load(open(F / "homemade.key.json")); assert set(key) == set(allc)
arm = {c: key[c]["run"].split("_")[3] for c in allc}
print("official tool used:", dict(collections.Counter(arm[c] for c in allc if key[c]["official_fault_calls"])))
for k, v in R.items(): print(f"{k:22s} total {len(v):2d} ", {a: sum(arm[c] == a for c in v) for a in ("normal", "warned", "chaos")})
