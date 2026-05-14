"""pytest fixtures local to the POET test suite.

Three purposes:

1. Make the repo root importable so ``import poet_torch`` and
   ``from megatron.core import poet_adapter`` work without setting
   PYTHONPATH externally.

2. Disable the parent ``tests/unit_tests/conftest.py`` distributed
   fixtures by *not* sitting under that directory. We are at
   ``tests/poet/`` (sibling of ``unit_tests``), so pytest will only walk
   up to the project root when collecting fixtures and our tests stay
   independent of WORLD_SIZE / LOCAL_RANK env vars.

3. Provide the shared ``single_rank_dist`` fixture (single-rank gloo
   process group + Megatron parallel_state at TP=1 / PP=1) used by any
   test that needs to construct Megatron parallel linears on CPU.

Note on torch.compile: ``poet_torch.core.ops.forward_core`` is decorated
with ``@torch.compile(fullgraph=True)``. On CPU with small tensor inputs
that path still works (Inductor falls back gracefully). Tests run in
float64 so even with the Neumann truncation the bit-for-bit checks have
plenty of headroom.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

# tests/poet/conftest.py -> repo root is two parents up.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Defensive: make sure no stray distributed env from a previous run leaks
# in and accidentally activates the unit_tests/Utils path.
for _k in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
    os.environ.pop(_k, None)


@pytest.fixture(scope="session")
def single_rank_dist():
    """Boot a 1-rank gloo group + Megatron TP=1 parallel state for the
    duration of the test session.

    Use ``file://`` init so we don't depend on socket ports being free.
    Session-scoped because (a) torch.distributed only allows one default
    process group per process and (b) re-init across modules would cost
    ~2-3s each.
    """
    import torch.distributed as dist

    from megatron.core import parallel_state as ps

    cleanup_pg = False
    cleanup_file = None

    if not dist.is_initialized():
        tmp = tempfile.NamedTemporaryFile(prefix="poet_pg_", delete=False)
        tmp.close()
        os.unlink(tmp.name)  # init expects a non-existing file path
        cleanup_file = tmp.name
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{cleanup_file}",
            world_size=1,
            rank=0,
        )
        cleanup_pg = True

    ps.destroy_model_parallel()
    ps.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1
    )

    yield

    ps.destroy_model_parallel()
    if cleanup_pg:
        dist.destroy_process_group()
    if cleanup_file is not None:
        try:
            os.unlink(cleanup_file)
        except OSError:
            pass
