# Testing

The repo includes a `pytest` suite under `tests/` for fast unit tests and lightweight integration checks.

Run all tests:
```
python -m pytest
```

Run all tests except slow tests (excludes phylo tests):
```
python -m pytest -m "not slow"
```

Run only unit tests:
```
python -m pytest tests/unit
```

Run only integration tests:
```
python -m pytest -m integration
```

Run all tests in one file:
```
python -m pytest tests/unit/test_phylo.py
```

Run one specific test:
```
python -m pytest tests/unit/test_utils.py::test_running_mean_tracks_average
```

The job chain's tests (`tests/unit/test_job_chain_*.py`, `tests/integration/test_job_chain_launcher.py`) need no GPU and never reach Slurm: they run real worker processes in test-owned sandboxes against a fake scheduler (`tests/unit/job_chain_fakes.py`), so they take a few minutes:
```
python -m pytest tests/unit/test_job_chain_queue.py tests/unit/test_job_chain_worker.py tests/unit/test_job_chain_spawn.py tests/integration/test_job_chain_launcher.py
```
