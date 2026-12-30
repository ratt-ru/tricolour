# -*- coding: utf-8 -*-

import threading

from dask.diagnostics import ProgressBar


class ThrottledProgressBar(ProgressBar):
    """
    A dask progress bar that draws at most once every ``interval`` seconds.

    Passing a large ``dt`` to :class:`dask.diagnostics.ProgressBar` also
    limits the output, but its timer thread sleeps for ``dt`` seconds at a
    time and is joined when the computation finishes, so the computation
    can take up to ``dt`` seconds longer to return. Here the timer keeps its
    short ``dt`` and only the drawing is limited.

    Parameters
    ----------
    interval : float
        Minimum number of seconds between draws. The final state is
        always drawn, subject to ``minimum``.
    **kwargs : dict
        Passed through to :class:`dask.diagnostics.ProgressBar`.
    """

    def __init__(self, interval, **kwargs):
        super().__init__(**kwargs)
        self._interval = interval
        self._last_draw = 0

    def _start(self, dsk):
        # Set before the timer thread starts
        self._last_draw = 0
        super()._start(dsk)

    def _update_bar(self, elapsed):
        # Only limit the timer thread. If the computation fails, dask calls
        # this method from the main thread to draw the state it reached.
        if (threading.current_thread() is self._timer and
                elapsed - self._last_draw < self._interval):
            return

        self._last_draw = elapsed
        super()._update_bar(elapsed)
