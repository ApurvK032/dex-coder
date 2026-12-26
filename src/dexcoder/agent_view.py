"""What an agent's sandbox can see of this project: a copy with an allowlist of files.

The agents of the first two studies could read all of src/, including the held-out conditions, and
some did. Here every group gets a view without scoring conditions, exam faults, other prompts or
the human reference. Only the chaos group's view contains the practice faults.
"""

import shutil
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "dexcoder"
HUMANOID = REPO / "third_party" / "humanoid-vla"
VIEWS = REPO / "outputs" / "views"

SHARED = ("__init__.py", "tasks.py", "robot_api.py", "explore.py", "worker.py")
HUMANOID_PARTS = ("__init__.py", "paths.py", "gl_env.py", "envs", "sim")


def build_views(root: Path = VIEWS) -> bool:
    """Build both views. Views that are already right are left alone, so that running the tests or
    this function during a study cannot pull files from under a running agent. True if changed."""
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix="views_") as tmp:
        new = Path(tmp) / "views"
        _write_views(new)
        if root.exists() and _contents(root) == _contents(new):
            return False
        if root.exists():
            root.rename(Path(tmp) / "old")
        new.rename(root)
        return True


def _contents(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _write_views(root: Path) -> None:
    for name in ("plain", "chaos"):
        view = root / name
        dex = view / "dexcoder"
        dex.mkdir(parents=True)
        for f in SHARED:
            shutil.copy(SRC / f, dex / f)
        shutil.copy(REPO / "agent_views" / f"{name}_conditions.py", dex / "conditions.py")
        if name == "chaos":
            shutil.copy(SRC / "faults.py", dex / "faults.py")
            shutil.copy(REPO / "agent_views" / "chaos_explore.py", dex / "explore.py")
        hum = view / "humanoid_vla"
        hum.mkdir()
        for part in HUMANOID_PARTS:
            src = HUMANOID / "src" / "humanoid_vla" / part
            if src.is_dir():
                shutil.copytree(src, hum / part, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy(src, hum / part)


def view_binds(name: str, root: Path = VIEWS) -> list[tuple[Path, Path]]:
    """(source, destination) read-only mounts that replace the project's own files in the sandbox."""
    view = root / name
    if not (view / "dexcoder" / "conditions.py").exists():
        raise FileNotFoundError(f"agent view {name} is not built; run build_views() first")
    return [
        (REPO / ".venv", REPO / ".venv"),
        (view / "dexcoder", SRC),
        (view / "humanoid_vla", HUMANOID / "src" / "humanoid_vla"),
        (HUMANOID / "third_party", HUMANOID / "third_party"),
    ]
