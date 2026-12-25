"""End the whole MPI job when one rank fails.

An exception ends only the rank that raised it: the others wait for it in their next
collective, for ever, and the job keeps its cores. :func:`abort_on_error` around the
program ends all of them.
"""

from __future__ import annotations

import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager

from maybempi.launch import get_mpi

__all__ = ["abort_on_error"]


@contextmanager
def abort_on_error() -> Iterator[None]:
    """End every rank of the job when the code inside raises on one of them.

    Use it around the whole program, as a context manager or a decorator::

        @maybempi.abort_on_error()
        def main(): ...

    An exception that leaves it is printed with its rank, then ``COMM_WORLD.Abort`` ends
    the job with the exit code 1. ``sys.exit(code)`` and a keyboard interrupt end it too;
    ``sys.exit()`` and ``sys.exit(0)`` pass. On one process, with or without MPI, every
    exception passes unchanged.

    ``python -m mpi4py`` does this for a script as a whole, but the job does not end when
    petsc4py was imported.
    """
    try:
        yield
    except BaseException as error:
        code = error.code if isinstance(error, SystemExit) else 1
        comm = get_mpi().COMM_WORLD
        if code in (None, 0) or comm.Get_size() == 1:
            raise
        # what this rank printed so far would be lost
        sys.stdout.flush()
        if isinstance(error, SystemExit):
            text = f"exits with {code}\n"
        else:
            text = "".join(traceback.format_exception(error))
        sys.stderr.write(f"[rank {comm.Get_rank()}] {text}")
        sys.stderr.flush()
        comm.Abort(code if isinstance(code, int) else 1)
        raise  # should Abort return
