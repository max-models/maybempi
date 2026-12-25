# CODEMAP: maybempi

maybempi lets one code path run both serially and under MPI: `from maybempi import MPI`
gives the real `mpi4py.MPI` when the process was started by `mpirun`/`mpiexec`/`srun`, and
a serial stand-in with the same interface otherwise, so a plain `python script.py` never
imports mpi4py or pays for `MPI_Init`. It is the lowest layer of the max-models ecosystem
and has no runtime dependencies. cunumpy, mpiarray, mpiparticles, mpifield, patchwork,
simgeometry, picnic, beamtracer (and freeofcharge, struphy) import it.

## Layout

```
src/maybempi/
  __init__.py       public API; module __getattr__ turns `maybempi.MPI` into get_mpi()
  __main__.py       `python -m maybempi`, same as the `maybempi` command
  launch.py         the decision: launcher variables, MAYBEMPI override, get_mpi, local_rank
  serial.py         the stand-in: SerialMPI (module), SerialComm, SerialCartcomm, groups,
                    requests, status, point-to-point message queue, copy hook
  _datatypes.py     _Datatype: named and derived datatypes (contiguous, vector, subarray)
  _file.py          SerialFile: MPI.File (MPI-IO) on one process with Python file I/O
  _handles.py       placeholder constants (IN_PLACE, COMM_NULL, PROC_NULL, ...) and
                    checks that also accept mpi4py's own constants
  petsc.py          petsc_comm: a maybempi/mpi4py communicator -> petsc4py PETSc.Comm
  collectives.py    NumPy collectives for any comm or None: block, gather_columns, allsum, ...
  testing.py        ThreadComm and run_ranks: several ranks as threads, for pytest
  cli.py            the `maybempi` command: a table of what is decided and why
  tests/unit/       pytest tests, serial (one module per area)
  tests/mpi/        tests meant to run under `mpiexec -n 2`
tutorials/one_code_path.ipynb   the one notebook (docs source)
docs/                           Astro/Starlight site; guides in docs/src/content/docs/guides/
docs/src/components/maybempi_demo.py   Python side of the in-browser (Pyodide) live demo
```

## Main objects

| Name | File | What it does |
|---|---|---|
| `get_mpi(use_mpi=None)` | `launch.py` | `mpi4py.MPI` or the one `SerialMPI` instance; the automatic choice is cached per process in `_AUTO_MPI` |
| `launched_under_mpi()` | `launch.py` | `MAYBEMPI` override, else any of `LAUNCHER_VARIABLES` set, else `mpi4py.MPI.Is_initialized()` if mpi4py is already imported |
| `local_rank()`, `launcher_variable()` | `launch.py` | node-local rank from `LOCAL_RANK_VARIABLES` (works before `MPI_Init`); which variable triggered the decision |
| `is_serial(obj)` | `launch.py` | True for `SerialMPI` and `SerialComm` objects |
| `SerialMPI` | `serial.py` | stand-in for the module: `COMM_WORLD`, `COMM_SELF`, ops, datatypes, constants, `_typedict`, `Wtime`, `Compute_dims`, `Is_initialized()` (False) |
| `SerialComm` | `serial.py` | communicator of size 1: object and buffer collectives, point-to-point to itself, `Split`, `Create_cart`, `Dup` |
| `SerialCartcomm` | `serial.py` | Cartesian topology on one rank: `Shift`, `Get_coords`, `Get_cart_rank`, `Sub` |
| `SerialRequest`, `SerialPrequest`, `SerialStatus`, `SerialGroup` | `serial.py` | requests with state (`Wait`, `Test`, `Waitall`, ...), persistent requests, status of received messages, groups |
| `SerialFile` | `_file.py` | `MPI.File`: `Open`, `Set_view`, `Read_at`/`Write_at`, file pointer, `Seek` |
| `_Datatype` | `_datatypes.py` | a datatype as runs `(start, length)` plus an extent; `Create_contiguous`, `Create_vector`, `Create_subarray` |
| `petsc_comm(comm=None)` | `petsc.py` | `PETSc.COMM_SELF` for the stand-in or one process, else `PETSc.Comm(comm)` |
| `block`, `gather_columns`, `gather_blocks`, `allsum`, `allmax` | `collectives.py` | rank share of `range(n)`; `Allgatherv` of per-rank columns; sum/max over ranks |
| `run_ranks(size, function)`, `ThreadComm` | `testing.py` | run `function(comm)` on thread ranks with a subset of collectives |
| `set_copy_hook(hook)` | `serial.py` | reports device-host copies (arrays with `.get()`, e.g. CuPy) in buffer collectives |
| `info`, `main` | `cli.py` | collect and print the decision report; with `--init` rank 0 gathers all ranks |

## How it fits together

1. A user module does `from maybempi import MPI` (or `MPI = maybempi.get_mpi()`).
   `__init__.__getattr__` calls `launch.get_mpi()`.
2. `get_mpi()` calls `launched_under_mpi()`, which reads only `os.environ` and
   `sys.modules`; it never imports mpi4py to decide. Under a launcher it imports
   `mpi4py.MPI` (which runs `MPI_Init`); if mpi4py is missing it warns
   (`RuntimeWarning`) and falls back to the stand-in. The result is cached.
3. Serial runs get `launch._SERIAL_MPI`, a `SerialMPI()`. Its `COMM_WORLD` is a
   `SerialComm`: object collectives return what one rank would get (`allreduce(x)` is `x`,
   `gather(x)` is `[x]`); buffer collectives copy send into receive via `serial._copy`
   (flattened, C order, with an offset from vector specs `[buf, counts, displs, type]`).
4. Point-to-point on the stand-in: a send becomes a `_Message` posted to the
   communicator's queue (`SerialComm._post`), or handed straight to a pending receive
   (`_receives`); a blocking receive with nothing that can match raises `RuntimeError`.
   Derived datatypes select which elements are read or written (`_datatypes._buffer_runs`).
5. `collectives.py` sits on top: it works with an mpi4py comm, a `SerialComm`, a
   `ThreadComm` or `None`, returns at once for one rank, and picks the reduction op from
   the module the comm's class belongs to (`_op`), falling back to `SerialMPI`'s.
6. `petsc.py` converts a comm for petsc4py; it imports petsc4py only when called.
7. No compiled kernels, no GPU code: the only GPU touchpoint is copying arrays with
   `.get()` to host buffers in `_copy`, reported through `set_copy_hook`.

## Where to look for ...

- Support a new MPI launcher → `LAUNCHER_VARIABLES` (and `LOCAL_RANK_VARIABLES`) in `launch.py`.
- Force serial or MPI → environment variable `MAYBEMPI` (`OVERRIDE_VARIABLE`, `_env_flag`).
- Why a run went serial/MPI → `cli.py` (`maybempi`, `maybempi --init`), `launcher_variable()`.
- Add a missing mpi4py constant, op or datatype → class body of `SerialMPI` in `serial.py`.
- Add a missing communicator method → `SerialComm` in `serial.py` (unimplemented ones raise `AttributeError`).
- Change object/buffer collective semantics → `SerialComm.allreduce`, `Allreduce`, `Gatherv`, `Scatterv`, ... and `_copy`.
- Point-to-point queue and matching → `SerialComm._post`, `_send`, `_take`, `_receive`, `_Message`.
- Request completion (`Wait`, `Waitany`, ...) → `SerialRequest`, `SerialPrequest`.
- Cartesian topology → `SerialComm.Create_cart`, `SerialCartcomm`, `SerialMPI.Compute_dims`.
- Derived datatypes, subarrays → `_datatypes.py` (`_Datatype.Create_subarray`, `_buffer_runs`).
- MPI-IO, file views → `_file.py` (`SerialFile.Set_view`, `_segments`, `_read`, `_write`).
- Accepting mpi4py constants on a stand-in comm → `_handles.py` (`_mpi4py_constant`, `_is_proc_null`).
- PETSc communicators → `petsc.py`.
- Split work over ranks, gather results → `collectives.py` (`block`, `gather_columns`).
- Test parallel code without mpirun → `testing.py` (`run_ranks`).
- GPU-host copy counting → `set_copy_hook` in `serial.py`.

## Tests, examples and docs

- `src/maybempi/tests/unit/`: one module per area (`test_serial`, `test_point_to_point`,
  `test_topology`, `test_file`, `test_launch`, `test_cli`, `test_petsc`, `test_collectives`,
  `test_testing`). `test_compare_mpi4py.py` runs a script in a subprocess that checks the
  stand-in against mpi4py's `COMM_SELF`; it skips without mpi4py. Run with `make test`.
- `src/maybempi/tests/mpi/test_under_mpirun.py`: skipped unless launched under MPI, except
  `test_mpiexec`, which starts `mpiexec` itself when available.
- CI (`.github/workflows/test_pytest.yml`): pytest on Python 3.10-3.14; a `minimal` job that
  checks `import maybempi` pulls in neither numpy nor mpi4py; `mpi` jobs with Open MPI and
  MPICH under `mpiexec -n 2`; a `petsc` job with conda-forge petsc4py. `pyodide.yml` runs
  the unit tests and the live demo in Pyodide.
- Docs: guides in `docs/src/content/docs/guides/` (detection, serial stand-in, collectives,
  libraries), getting-started incl. a live demo (`live-demo.mdx` + `maybempi_demo.py`);
  the notebook `tutorials/one_code_path.ipynb` becomes a page of the examples section via
  `make docs-notebooks` (starlight-notebooks, configured in `docs/package.json`).

## Conventions and gotchas

- `import maybempi` must not import numpy or mpi4py (checked in CI). `collectives.py` and
  `testing.py` import numpy at module level, so they are not imported from `__init__.py`.
- The automatic decision is made once per process; changing the environment afterwards has
  no effect on `get_mpi()` (but `get_mpi(True/False)` bypasses the cache).
- `SLURM_PROCID` is deliberately not a launcher variable: a plain `sbatch` batch script has it.
- Stand-in constants (`SUM`, `DOUBLE`, `IN_PLACE`, ...) are placeholder objects, not
  mpi4py's; but a `SerialComm` also accepts mpi4py's `IN_PLACE`, `PROC_NULL`,
  `ANY_SOURCE`, `ANY_TAG` if mpi4py is imported, so it can be used inside a real MPI job.
- Receive buffers must be C-contiguous; buffer collectives flatten in C order.
- Derived datatypes count in elements of the array's own type, not bytes; build them on the
  array's type. File offsets count elementary types of the current view.
- `testing.ThreadComm` only has `allgather`, `allreduce`, `bcast`, `Allgatherv`,
  `Allreduce`, `Bcast`, `Barrier`; its reductions understand `SerialMPI.SUM/MAX/MIN` only.
- The version comes from the installed metadata (`importlib.metadata`), not a literal in
  `__init__.py`; from an uninstalled tree it is `"unknown"`.
- Methods in `serial.py` are ordered by `ssort` (a pre-commit hook), so related methods of
  `SerialComm` are not always next to each other; search by name.
