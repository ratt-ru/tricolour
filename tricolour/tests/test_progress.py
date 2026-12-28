# -*- coding: utf-8 -*-
"""Tests for :mod:`tricolour.progress`."""

import io
import threading
import time

import dask
import pytest

from tricolour.progress import ThrottledProgressBar


def _run(seconds, **kwargs):
    """ Returns (wall time, output) of a task that sleeps ``seconds`` """
    out = io.StringIO()
    start = time.perf_counter()

    with ThrottledProgressBar(out=out, **kwargs):
        dask.delayed(time.sleep)(seconds).compute(scheduler="threads")

    return time.perf_counter() - start, out.getvalue()


def test_finish_does_not_wait_for_interval():
    """ The computation returns when it is done, not at the next draw """
    wall, output = _run(0.2, interval=30)

    assert wall < 10
    # Only the final bar is drawn
    assert output.count("Completed") == 1
    assert "100% Completed" in output


def test_draws_are_throttled():
    """ The timer thread draws once per interval """
    out = io.StringIO()
    bar = ThrottledProgressBar(interval=3, out=out)
    bar._state = {"finished": [1], "ready": [2], "waiting": [], "running": []}

    def tick():
        for elapsed in range(11):
            bar._update_bar(elapsed)

    bar._timer = threading.Thread(target=tick)
    bar._timer.start()
    bar._timer.join()

    # Drawn at 3, 6 and 9 seconds
    assert out.getvalue().count("50% Completed") == 3
    assert out.getvalue().count("Completed") == 3


def test_minimum_hides_short_computations():
    _, output = _run(0.1, interval=30, minimum=5)

    assert output == ""


def test_failed_computation_draws_last_state():
    """ One bar is drawn, with the progress made before the failure """
    def fail(_):
        raise ValueError("deliberate")

    out = io.StringIO()
    done = dask.delayed(time.sleep)(0)

    with pytest.raises(ValueError, match="deliberate"):
        with ThrottledProgressBar(interval=30, out=out):
            dask.delayed(fail)(done).compute(scheduler="threads")

    assert out.getvalue().count("Completed") == 1
    assert "50% Completed" in out.getvalue()
