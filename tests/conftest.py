"""Skips tests that this computer cannot run, with the reason. The markers are described in pyproject.toml."""

import functools
import sys

import pytest

from dexcoder.sandbox import SandboxUnavailable, check_sandbox


@functools.cache
def sandbox_problem() -> str | None:
    try:
        return check_sandbox()
    except SandboxUnavailable as e:
        return f"{e} (docs/REPRODUCE.md)"


@pytest.hookimpl(tryfirst=True)  # before pytest applies -m
def pytest_collection_modifyitems(items):
    for item in items:
        if item.get_closest_marker("sandbox"):
            item.add_marker(pytest.mark.linux)


def pytest_runtest_setup(item):
    if item.get_closest_marker("linux") and sys.platform != "linux":
        pytest.skip("robot programs run on Linux only (docs/REPRODUCE.md)")
    if item.get_closest_marker("sandbox") and sandbox_problem():
        pytest.skip(sandbox_problem())
