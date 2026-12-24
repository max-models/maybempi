"""Tests for ``abort_on_error`` with a communicator that records the abort."""

import pytest

import maybempi
from maybempi import errors


class _Comm:
    def __init__(self, size):
        self.size, self.codes = size, []

    def Get_size(self):
        return self.size

    def Get_rank(self):
        return self.size - 1

    def Abort(self, code=0):
        self.codes.append(code)


@pytest.fixture
def comm(monkeypatch, request):
    comm = _Comm(getattr(request, "param", 2))

    class MPI:
        COMM_WORLD = comm

    monkeypatch.setattr(errors, "get_mpi", lambda: MPI)
    return comm


@pytest.mark.parametrize(
    ("error", "code", "text"),
    [
        (ValueError("no field"), 1, "ValueError: no field"),
        (KeyboardInterrupt(), 1, "KeyboardInterrupt"),
        (SystemExit(3), 3, "exits with 3"),
        (SystemExit("bad input"), 1, "exits with bad input"),
    ],
)
def test_the_job_ends_with_the_message_of_the_rank(comm, capsys, error, code, text):
    @maybempi.abort_on_error()
    def main():
        raise error

    with pytest.raises(type(error)):  # (this Abort returns)
        main()
    assert comm.codes == [code]
    printed = capsys.readouterr().err
    assert printed.startswith("[rank 1] ") and text in printed


@pytest.mark.parametrize("code", [None, 0])
def test_a_clean_exit_passes(comm, code):
    with pytest.raises(SystemExit), maybempi.abort_on_error():
        raise SystemExit(code)
    assert comm.codes == []


@pytest.mark.parametrize("comm", [1], indirect=True)
def test_one_process_raises_unchanged(comm, capsys):
    with pytest.raises(ValueError, match="no field"), maybempi.abort_on_error():
        raise ValueError("no field")
    assert comm.codes == [] and capsys.readouterr().err == ""


def test_nothing_happens_without_an_error(comm):
    main = maybempi.abort_on_error()(lambda value: value + 1)
    assert [main(1), main(2)] == [2, 3]  # more than once
    assert comm.codes == []
