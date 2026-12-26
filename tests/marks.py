"""Which tests can run on this computer. Robot programs run in a Linux sandbox; the rest works on a Mac too."""

import sys

import pytest

from dexcoder.sandbox import SandboxUnavailable, check_sandbox


def sandbox_available() -> bool:
    try:
        check_sandbox()
        return True
    except SandboxUnavailable:
        return False


needs_linux = pytest.mark.skipif(sys.platform != "linux", reason="robot programs run on Linux only (memory limit, EGL cameras)")
needs_sandbox = pytest.mark.skipif(not sandbox_available(), reason="bubblewrap is not installed or cannot start (docs/EARLIER_STUDIES.md, Reproduce)")
