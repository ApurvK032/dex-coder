"""Build what the agents' sandboxes can see (dexcoder.agent_view). Run once, before a study."""

from dexcoder.agent_view import VIEWS, build_views

if __name__ == "__main__":
    build_views()
    print("\n".join(sorted(str(p.relative_to(VIEWS)) for p in VIEWS.rglob("*.py"))))
