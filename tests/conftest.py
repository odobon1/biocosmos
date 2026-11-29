import sys
from pathlib import Path
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Windows is a dev environment only (no fcntl, no Slurm): stand-ins so the single-process tests run there. The
# tests that need the real thing -- locks across processes, signals, fork -- skip on win32 themselves.
# The no-op flock means a locking bug can pass here unnoticed: a green run on Windows says nothing about locking.
# Only the full suite on the cluster, under the real flock, does.
if sys.platform == "win32":
    from types import ModuleType

    _fcntl = ModuleType("fcntl")
    _fcntl.LOCK_SH, _fcntl.LOCK_EX, _fcntl.LOCK_NB, _fcntl.LOCK_UN = 1, 2, 4, 8
    _fcntl.flock = lambda fd, op: None
    sys.modules["fcntl"] = _fcntl

    @pytest.fixture(autouse=True)
    def stub_slurm_alloc(monkeypatch: pytest.MonkeyPatch) -> None:
        import utils.hardware

        def alloc() -> dict:
            return {"n_gpus": 1, "n_cpus": 8, "ram": 64}

        monkeypatch.setattr(utils.hardware, "get_slurm_alloc", alloc)
        if "campaign_runner" in sys.modules:  # it binds the name at import
            monkeypatch.setattr(sys.modules["campaign_runner"], "get_slurm_alloc", alloc)


@pytest.fixture(autouse=True)
def skip_gpu_tests_without_cuda(request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("gpu") is None:
        return
    if torch.cuda.is_available():
        return

    print("Skipping GPU test: no GPU detected.")
    pytest.skip("no GPU detected")