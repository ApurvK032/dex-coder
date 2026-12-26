"""Write the two versions of each of the 34 programs: "original" (only watched) and "off" (sensor correction always zero).

    build_fix.py PROMPTS OUT_DIR

The program text is the one Opus saw: the agent's program without comments, checked to be the same program. Nothing here reads a score.
"""

import ast
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_fix import VARIABLE  # noqa: E402

# Five programs also shift the current command or pose by a local copy of the estimate in the same step: that copy is zero too.
EXTRA = {
    "p00": ("        if est != 0.0:\n            shift = np.zeros(7)\n", "        est = 0.0\n"),
    "p02": ("        self.qc = self.qc - (new - self.delta) * E0\n", "        new = 0.0\n"),
    "p50": ("            if abs(delta) > 0.02:\n                self.q_des[0] -= delta\n", "            delta = 0.0\n"),
    "p51": ("            self.delta = delta\n            self.ref = qc + delta * E0\n", "            delta = 0.0\n"),
    "p57": ("                de = np.zeros(7)\n                de[0] = new - self.e[0]\n", "                new = 0.0\n"),
}
WATCH = '''

# ---- added by the study: the program's own prints are silenced, the largest correction so far is printed ----
import builtins as _builtins
_Program = Controller


def print(*args, **kwargs):
    pass


class Controller(_Program):
    _largest = -1.0

    def act(self, obs):
        action = super().act(obs)
        now = float(np.degrees(np.max(np.abs(np.asarray({read}, dtype=float)))))
        if now > self._largest + 0.005:
            self._largest = now
            _builtins.print("CORRECTION %.2f" % now)
        return action
'''
OFF = '''

# ---- added by the study: the estimate of the sensor error always reads zero ----
def _always_zero(self):
    return {zero}


{cls}.{var} = property(_always_zero, lambda self, value: None)
'''


def owner_and_shape(code: str, var: str) -> tuple[str, bool]:
    """The class that sets self.<var> first in __init__, and whether it is a 7-vector there."""
    found = []
    for c in ast.parse(code).body:
        if isinstance(c, ast.ClassDef):
            for f in c.body:
                if isinstance(f, ast.FunctionDef) and f.name == "__init__":
                    for n in ast.walk(f):
                        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == f"self.{var}":
                            found.append((c.name, "zeros" in ast.unparse(n.value)))
    assert len(found) == 1, (var, found)
    return found[0]


def versions(p: str, code: str) -> dict:
    var = VARIABLE[p]
    cls, vector = owner_and_shape(code, var)
    assert cls == "Controller", (p, cls)
    off = code
    if p in EXTRA:
        mark, line = EXTRA[p]
        assert off.count(mark) == 1, p
        off = off.replace(mark, line + mark)
    off += OFF.format(zero="np.zeros(7)" if vector else "0.0", cls=cls, var=var)
    out = {"original": code + WATCH.format(read=f"self.{var}"), "off": off + WATCH.format(read=f"self.{var}")}
    for text in out.values():
        ast.parse(text)
    return out


def main() -> int:
    prompts, out = json.loads(Path(sys.argv[1]).read_text())["prompts"], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for p in VARIABLE:
        code = prompts[p].split("<program>\n", 1)[1].removesuffix("</program>")
        assert not re.search(r"\b_largest\b|\b_Program\b|__slots__", code), p
        for v, text in versions(p, code).items():
            (out / f"{p}_{v}.py").write_text(text)
    print(len(list(out.glob("p*_*.py"))), "files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
