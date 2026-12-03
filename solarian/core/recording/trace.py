"""Per-tick trace rows from a module's process to the robot's recorder.

The episode table samples what a module *published*. What explains a motion
problem is what the module *commanded* on each tick, the interpolator's pose,
the joints IK solved and whether a speed limit bound them, and none of that is
an observation. A module that declares :meth:`Module.trace_columns` gets one of
these channels, and the robot drains it into ``trace/<module>.parquet``.
"""

from __future__ import annotations

from multiprocessing.managers import SharedMemoryManager
from queue import Full

import numpy as np

from solarian.utils.shared_memory.shared_memory_queue import SharedMemoryQueue

#: Rows held between drains. At 90 Hz that is about 11 s, far more than the
#: few milliseconds between two passes of the robot's observation thread.
_BUFFER_ROWS = 1024


class TraceChannel:
    """Fixed-width float rows, written by one module process, read by the robot.

    Created by the robot before the module forks, so a copy of it is what
    crosses into the module's process, as with the action queues' tap.
    """

    def __init__(self, shm_manager: SharedMemoryManager, columns: list[str]):
        self.columns = list(columns)
        self._queue = SharedMemoryQueue.create_from_examples(
            shm_manager=shm_manager,
            examples={"row": np.zeros(len(self.columns), dtype=np.float64)},
            buffer_size=_BUFFER_ROWS,
        )

    def put(self, values) -> None:
        """Queue one row; dropped when nobody drains, never blocking the tick."""
        try:
            self._queue.put({"row": np.asarray(values, dtype=np.float64)})
        except Full:
            pass

    def drain(self) -> np.ndarray:
        """Every row since the last drain, ``(n, len(columns))``, oldest first."""
        if self._queue.empty():
            return np.empty((0, len(self.columns)))
        return self._queue.get_all()["row"]
