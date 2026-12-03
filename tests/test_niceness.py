"""A module's niceness, and the warning when the host does not allow it."""

from __future__ import annotations

import logging
import multiprocessing
import os

import pytest
from pydantic import ValidationError

from solarian.core.configs import ModuleConfig
from solarian.utils import set_niceness


def _report_niceness(nice, out):
    set_niceness(nice, "test")
    out.put(os.getpriority(os.PRIO_PROCESS, 0))


def test_a_process_runs_at_the_niceness_it_asks_for():
    # Raising niceness needs no privilege; in a child, so this process keeps its own.
    ctx = multiprocessing.get_context("spawn")
    out = ctx.Queue()
    child = ctx.Process(target=_report_niceness, args=(os.getpriority(os.PRIO_PROCESS, 0) + 3, out))
    child.start()
    child.join(timeout=30)
    assert out.get(timeout=5) == os.getpriority(os.PRIO_PROCESS, 0) + 3


def test_a_niceness_the_host_refuses_is_reported_with_the_fix(monkeypatch, caplog):
    def refuse(*_args):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "setpriority", refuse)
    with caplog.at_level(logging.WARNING):
        set_niceness(-10, "Module left_arm")
    assert "Module left_arm: cannot run at niceness -10" in caplog.text
    assert "nice -10' in /etc/security/limits.d/" in caplog.text


@pytest.mark.parametrize("nice", [-21, 20])
def test_niceness_stays_in_the_kernels_range(nice):
    with pytest.raises(ValidationError):
        ModuleConfig(frequency=90, nice=nice)
