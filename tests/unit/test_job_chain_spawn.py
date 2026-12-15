"""
Job chain: replenishment at startup and on the timer, and the timeout continuation (utils/job_chain/
{spawn,sched}.py) -- against the fake Slurm (tests/unit/job_chain_fakes.py), whose own ledger of client invocations
is what the assertions about scheduler traffic are made on. Most of it drives a worker's Spawner directly, check by
check; the last tests run real worker processes under a fake cluster.
"""

import re
import threading
import time
import sys

import pytest

if sys.platform == "win32":
    pytest.skip("POSIX-only: flock, process groups", allow_module_level=True)

from tests.unit.job_chain_fakes import CAMP, FakeSlurm, Sandbox, events, ident, magic, make_cfg, make_pool, run_cluster, set_state
from utils.job_chain import config, queue
from utils.job_chain.queue import Trial
from utils.job_chain.sched import Scheduler
from utils.job_chain.spawn import Spawner
from utils.job_chain.store import Journal, Pool
from utils.utils import load_json


_TRIALS = [("cub", "sp", f"c{i}", 1) for i in range(12)]


def _trial(i: int) -> Trial:
    return Trial(CAMP, "camp", "screen", *_TRIALS[i])


@pytest.fixture
def slurm(tmp_path, monkeypatch) -> FakeSlurm:
    return FakeSlurm(tmp_path / "slurm", monkeypatch)


@pytest.fixture
def pool(tmp_path) -> Pool:
    """A pool of 12 available synthetic trials."""
    return make_pool(tmp_path / "pool", {"camp": {"screen": _TRIALS}}, budget=100)


def _spawner(pool: Pool, slurm: FakeSlurm, job: str | None = None) -> Spawner:
    """The Spawner of a worker running as `job` (default: a new running session of the pool)."""
    me = ident(job if job is not None else slurm.add(pool.job_name))
    return Spawner(pool, Scheduler(pool), me, Journal(pool, me))

def _busy(pool: Pool, slurm: FakeSlurm, i: int, status: str = "RUNNING") -> str:
    """Another session of the pool, training trial i. Returns its job id."""
    job = slurm.add(pool.job_name, status)
    queue.claim(pool, _trial(i), ident(job))
    return job

def _complete(pool: Pool, *idxs: int) -> None:
    for i in idxs:
        set_state(pool, _trial(i), status="complete")

_GPUS = ["ga", "gb", "gc"]  # stand-in GPU types, in the order the settings list them

def _typed(**overrides) -> config.PoolConfig:
    """Settings whose slurm.gpu lists the stand-in types."""
    return make_cfg(slurm={**make_cfg().slurm, "gpu": _GPUS}, **overrides)

def _session(pool: Pool, slurm: FakeSlurm, gpu: str, status: str = "PENDING") -> str:
    """Another job of the pool's that asks for GPU type `gpu`: queued, unless `status` says otherwise. Returns its id."""
    return slurm.add(pool.job_name, status, gres=f"gres/gpu:{gpu}:1")

def _ending(pool: Pool, slurm: FakeSlurm, hour: int) -> Spawner:
    """The Spawner of a worker running as a new session of the pool whose allocation ends at `hour` o'clock."""
    return _spawner(pool, slurm, slurm.add(pool.job_name, end=f"2026-11-13T{hour:02d}:00:00"))

def _asked(slurm: FakeSlurm) -> list[str]:
    """The GPU type each submission so far asked for, in order."""
    return [arg.split(":")[1] for call in slurm.ledger("sbatch") for arg in call["argv"] if arg.startswith("--gres=")]


# ---------------------------------------------------------------------------------------------------------------
# ordinary replenishment
# ---------------------------------------------------------------------------------------------------------------

def test_replenishment_is_bounded_by_the_batch_size(pool, slurm) -> None:
    spawner = _spawner(pool, slurm)  # 1 session, 12 claimable trials, room for 9 more sessions

    assert spawner.replenish(make_cfg(max_jobs=10, spawn_size=3)) == 3

    submitted = slurm.ledger("sbatch")
    assert len(submitted) == 3 and len(slurm.jobs(pool.job_name)) == 4
    argv = submitted[0]["argv"]  # the audited worker request (the fakes run as PACE ICE): one H200 on ice-gpu under cs / coc-ice for 16 h, no mail, a clean environment
    for arg in ("--partition=ice-gpu", "--account=cs", "--qos=coc-ice", "--gres=gpu:h200:1", "--time=16:00:00", "--nodes=1",
                "--ntasks=1", "--cpus-per-task=16", "--mem=512G", "--mail-type=NONE", "--export=NONE", "--parsable",
                f"--job-name={pool.job_name}", "--signal=B:USR1@5"):
        assert arg in argv
    assert not any(arg.startswith("--dependency") for arg in argv)  # an ordinary spawn waits on nobody
    assert argv[-3].endswith("utils/job_chain/worker.sbatch") and argv[-1] == pool.pool_id  # the pool's identity rides the command line

def test_a_submission_is_made_under_the_clusters_own_partition_account_and_qos(pool, slurm, monkeypatch) -> None:
    # config.CLUSTERS gives each cluster where its worker jobs run and what they are charged to (PACE ICE's audited
    # request, HiPerGator's group allocation); a submission uses the entry of the cluster the chain runs on
    monkeypatch.setattr(config, "cluster", "other-cluster")
    monkeypatch.setattr(config, "CLUSTERS", {"other-cluster": {"partition": "part-o", "account": "acct-o", "qos": "qos-o"}})
    spawner = _spawner(pool, slurm)

    assert spawner.replenish(make_cfg(max_jobs=2, spawn_size=1)) == 1

    argv = slurm.ledger("sbatch")[0]["argv"]
    for arg in ("--partition=part-o", "--account=acct-o", "--qos=qos-o"):
        assert arg in argv

def test_an_edit_of_n_gpus_applies_to_the_jobs_submitted_from_then_on(pool, slurm) -> None:
    # workers re-read the cluster's job chain config, and slurm.n-gpus is what a submission asks for as the file reads then:
    # changed under a running chain (2 -> 1), it leaves the job already queued as it was submitted, and still queued,
    # and the next one asks for the new count
    spawner = _spawner(pool, slurm)
    two, one = (make_cfg(max_jobs=10, spawn_size=1, slurm={**make_cfg().slurm, "n-gpus": n}) for n in (2, 1))

    assert spawner.replenish(two) == 1 and spawner.replenish(one) == 1

    queued = list(slurm.jobs(pool.job_name).values())[1:]  # after the session itself: the two it submitted, both live
    assert ["--gres=gpu:h200:2" in job["argv"] for job in queued] == [True, False]
    assert ["--gres=gpu:h200:1" in job["argv"] for job in queued] == [False, True]

@pytest.mark.parametrize("queued, running, picked", [
    ([], [], "ga"),  # nothing queued: the first listed
    ([], ["ga", "ga", "gb"], "ga"),  # a job that runs is in no queue, whatever it runs on
    (["ga"], [], "gb"),
    (["gb"], ["gb", "gc"], "ga"),
    (["ga", "gb"], ["gc"], "gc"),
    (["ga", "gb", "gc"], ["ga"], "ga"),  # as many of each: the first listed again
    (["gc", "ga", "ga", "gc"], [], "gb"),
    (["ga", "ga", "gb", "gc", "gc"], [], "gb"),  # the fewest, wherever it is listed
    (["ga", "gb", "gb", "gc"], ["gc"], "ga"),  # the first listed of those with the fewest
])
def test_a_job_asks_for_the_gpu_type_the_chain_has_fewest_queued_of(pool, slurm, queued, running, picked) -> None:
    # slurm.gpu lists the GPU types a chain's jobs may ask for. Each submission asks for the one the fewest of the
    # chain's QUEUED jobs ask for -- its pending ones: those that run don't count -- and, among types with equally
    # many, the one listed first
    for gpu in queued:
        _session(pool, slurm, gpu)
    for gpu in running:
        _session(pool, slurm, gpu, "RUNNING")
    spawner = _spawner(pool, slurm)

    assert spawner.replenish(_typed(max_jobs=100, spawn_size=1)) == 1

    assert _asked(slurm) == [picked]

def test_the_jobs_of_one_check_count_as_queued_for_the_next_of_them(pool, slurm) -> None:
    spawner = _spawner(pool, slurm)
    cfg = _typed(max_jobs=100, spawn_size=5)

    assert spawner.replenish(cfg) == 5  # nothing queued: down the list, and round again

    assert _asked(slurm) == ["ga", "gb", "gc", "ga", "gb"]
    assert [rec["gpu"] for rec in events(pool, event="spawn")] == _asked(slurm)  # each on record with its type
    # a queued job that has started by the next check is in the queue no longer: ga (2 -> 1) is level with gc, and
    # asked for first
    started = next(job for job, rec in slurm.jobs(pool.job_name).items() if rec["gres"] == "gres/gpu:ga:1")
    slurm.set(started, "RUNNING")
    assert spawner.replenish(_typed(max_jobs=100, spawn_size=2)) == 2
    assert _asked(slurm)[5:] == ["ga", "gc"]

def test_only_the_chains_own_queued_jobs_of_a_listed_type_count(pool, slurm) -> None:
    slurm.add("dev-session", "PENDING", gres="gres/gpu:ga:1")  # the user's own queued job on a listed type,
    slurm.add("job_chain-pool-20200101-000000", "PENDING", gres="gres/gpu:ga:1")  # another chain's,
    _session(pool, slurm, "gz")  # and one of this chain's on a type its settings no longer list
    spawner = _spawner(pool, slurm)

    assert spawner.replenish(_typed(max_jobs=100, spawn_size=1)) == 1

    assert _asked(slurm) == ["ga"]

def test_a_chain_with_one_gpu_type_asks_for_it_whatever_is_queued(pool, slurm) -> None:
    cfg = make_cfg(max_jobs=100, slurm={**make_cfg().slurm, "gpu": ["gx"]})
    for _ in range(2):
        _session(pool, slurm, "gx")
    spawner = _spawner(pool, slurm)

    assert spawner.replenish(cfg) == 2
    n_looks = len(slurm.ledger("squeue"))
    spawner.leaving = True
    spawner.handoff_tick(cfg, needed=True)

    assert spawner.successor == "accepted" and _asked(slurm) == ["gx", "gx", "gx"]
    assert len(slurm.ledger("squeue")) == n_looks  # no new look at the queue for the successor: the snapshot the pool has gives its sessions

def test_the_job_a_chain_was_started_in_is_one_of_its_sessions(tmp_path, slurm) -> None:
    first = slurm.add("camp-h200")  # the user's own job: the pool neither submitted nor named it
    pool = make_pool(tmp_path / "pool", {"camp": {"screen": _TRIALS}}, budget=100, job=first)
    cfg = make_cfg(max_jobs=3, spawn_size=5)
    spawner = _spawner(pool, slurm, first)

    assert spawner.replenish(cfg) == 2  # itself and two more: the target of 3, not 3 on top of it
    assert spawner.replenish(cfg) == 0

def test_only_the_chains_own_jobs_count_toward_its_target(tmp_path, slurm) -> None:
    # the chain counts the jobs it submitted (by the name it gave them) and the job it was started in (by its id).
    # Anything else of the user's in the queue -- a dev session, another chain's jobs, a job that merely shares the
    # first one's name -- is not a session of it, running or pending
    first = slurm.add("chain-init")
    pool = make_pool(tmp_path / "pool", {"camp": {"screen": _TRIALS}}, budget=100, job=first)
    slurm.add("vs-tunnel")
    slurm.add("h100", "PENDING")
    slurm.add("job_chain-pool-20200101-000000")
    slurm.add("chain-init", "PENDING")
    cfg = make_cfg(max_jobs=3, spawn_size=5)
    spawner = _spawner(pool, slurm, first)

    assert spawner.replenish(cfg) == 2  # the session it was started in and two more: its target of 3
    assert spawner.replenish(cfg) == 0
    assert len(slurm.jobs(pool.job_name)) == 2 and len(slurm.jobs()) == 7

def test_replenishment_is_bounded_by_the_session_deficit(pool, slurm) -> None:
    spawner = _spawner(pool, slurm)
    for i in range(2):
        _busy(pool, slurm, i)  # 3 sessions against a target of 4

    assert spawner.replenish(make_cfg(max_jobs=4, spawn_size=3)) == 1
    assert spawner.replenish(make_cfg(max_jobs=4, spawn_size=3)) == 0  # at the target: 4 sessions

def test_pending_and_idle_sessions_cover_demand_before_any_is_added(pool, slurm) -> None:
    _complete(pool, *range(3, 12))  # 3 trials left to run
    spawner = _spawner(pool, slurm)  # this session (not training yet)...
    slurm.add(pool.job_name, "PENDING")  # ...and one already queued: capacity for 2 of the 3
    cfg = make_cfg(max_jobs=10, spawn_size=5)

    assert spawner.replenish(cfg) == 1  # one trial is uncovered: one session, though batch and deficit allow five

    assert spawner.replenish(cfg) == 0  # 3 trials, 3 free sessions: covered
    assert len(slurm.ledger("sbatch")) == 1

def test_sessions_busy_training_are_not_capacity(pool, slurm) -> None:
    _complete(pool, *range(4, 12))
    spawner = _spawner(pool, slurm)
    for i in range(2):
        _busy(pool, slurm, i)  # trials 0, 1 are in training; 2, 3 are claimable; this session can take one

    assert spawner.replenish(make_cfg(max_jobs=10, spawn_size=5)) == 1

def test_nothing_is_added_once_all_remaining_work_is_covered_or_done(pool, slurm) -> None:
    cfg = make_cfg(max_jobs=10, spawn_size=5)
    _complete(pool, *range(2, 12))
    spawner = _spawner(pool, slurm)
    for i in range(2):
        _busy(pool, slurm, i)  # every unfinished trial has a session on it

    assert spawner.replenish(cfg) == 0

    _complete(pool, 0, 1)  # ...and a pool with nothing left adds nothing, with room under the target or not
    assert spawner.replenish(cfg) == 0
    assert slurm.ledger("sbatch") == []

def test_a_trial_whose_owner_is_gone_from_the_queue_is_demand_unless_it_is_quarantined(pool, slurm) -> None:
    cfg = make_cfg(max_jobs=10, spawn_size=5)
    _complete(pool, *range(3, 12))
    dead = [_busy(pool, slurm, i) for i in range(2)]
    for job in dead:
        slurm.set(job, "TIMEOUT")  # both owners' jobs ended without releasing
    set_state(pool, _trial(1), quarantine={"at": 0.0, "reason": "unconfirmed", "by": {}})  # one could not be confirmed dead
    spawner = _spawner(pool, slurm)
    assert queue.claim(pool, _trial(2), spawner.ident) is not None  # this session is busy on the one other trial

    assert spawner.replenish(cfg) == 1  # one orphan to take over; the quarantined one is not respawned for

def test_a_session_does_not_submit_twice_from_one_snapshot(pool, slurm, magic) -> None:
    magic(SNAPSHOT_MIN_INTERVAL_S=3600.0)
    cfg = make_cfg(max_jobs=10, spawn_size=3)
    spawner = _spawner(pool, slurm)
    assert spawner.replenish(cfg) == 3

    for _ in range(10):  # ten more checks before a new snapshot may be taken
        assert spawner.replenish(cfg) == 0
    other = _spawner(pool, slurm)  # nor does another session count the queue as it was before those three
    assert other.replenish(cfg) == 0

    assert len(slurm.ledger("sbatch")) == 3 and len(slurm.ledger("squeue")) == 1

def test_a_failed_stale_or_throttled_query_is_never_zero_sessions(pool, slurm, magic) -> None:
    cfg = make_cfg()
    spawner = _spawner(pool, slurm)
    slurm.inject("squeue", "fail")
    assert spawner.replenish(cfg) == 0  # the query failed: unknown, not "no sessions, 3 to add"

    magic(SNAPSHOT_MIN_INTERVAL_S=3600.0)
    assert spawner.replenish(cfg) == 0  # too soon to ask again: still unknown

    drained = make_pool(pool.dpath.parent / "drained", {"camp": {"screen": _TRIALS}}, budget=100)
    spawner = _spawner(drained, slurm)
    magic(SNAPSHOT_MIN_INTERVAL_S=0.0, RPC_BUCKET_SIZE=0)
    assert spawner.replenish(cfg) == 0  # the request budget is spent: unknown
    assert slurm.ledger("sbatch") == [] and len(slurm.ledger("squeue")) == 1  # one query made (the failed one), nothing submitted

def test_scheduler_traffic_is_bounded_by_the_shared_budget(pool, slurm, magic) -> None:
    # ten sessions checking every tick, each needing its own fresh look at the queue: the pool as a whole makes the
    # requests its budget has -- 6 -- and not one more, however many checks are run
    big = make_pool(pool.dpath.parent / "big", {"camp": {"screen": [("cub", "sp", f"c{i}", 1) for i in range(200)]}},
                    budget=1_000)  # demand and room without end: only the request budget holds it back
    magic(RPC_BUCKET_SIZE=6, RPC_REFILL_PER_MIN=0.0)
    cfg = make_cfg(max_jobs=1_000, spawn_size=2)
    spawners = [_spawner(big, slurm) for _ in range(10)]

    for _ in range(30):
        for spawner in spawners:
            spawner.replenish(cfg)

    assert [call["client"] for call in slurm.ledger()] == ["squeue", "sbatch", "sbatch", "squeue", "sbatch", "sbatch"]
    assert load_json(big.fpath_sched)["tokens"] < 1.0

def test_a_submission_that_was_not_attempted_costs_the_continuation_budget_nothing(tmp_path, slurm, magic) -> None:
    # the pool's request budget is spent (or its lock busy), so a submission is not made at all -- after it took its
    # unit of the continuation budget. The unit goes back: a slow controller must not drain what every other
    # worker's continuation is taken from. Nor is a successor attempt used up
    small = make_pool(tmp_path / "small", {"camp": {"screen": _TRIALS}}, budget=8)
    cfg = make_cfg()
    assert cfg.continuation_budget == 8

    magic(RPC_BUCKET_SIZE=1, RPC_REFILL_PER_MIN=0.0)
    assert _spawner(small, slurm).replenish(cfg) == 0  # the queue snapshot took the one request there was
    assert [call["client"] for call in slurm.ledger()] == ["squeue"] and small.budget() == 8

    magic(WARNING_MARGIN_S=0.0)  # every tick is due
    spawner = _spawner(small, slurm)
    spawner.leaving = True
    for _ in range(20):
        spawner.handoff_tick(cfg, needed=True)
    assert slurm.ledger("sbatch") == [] and (spawner.successor, spawner._attempts) == (None, 0)
    assert small.budget() == 8

def test_a_trial_launch_is_charged_to_the_budget(pool, slurm, magic) -> None:
    magic(RPC_BUCKET_SIZE=2, RPC_REFILL_PER_MIN=0.0)
    scheduler = Scheduler(pool)

    for _ in range(3):  # each trial's own startup asks scontrol once: accounted for, though the pool does not make the call
        scheduler.charge()

    assert load_json(pool.fpath_sched)["tokens"] == -1.0  # drawn regardless: the launches happen either way
    assert scheduler.snapshot() is None and slurm.ledger() == []  # ...and the pool's own requests wait their turn

def test_the_job_cap_refusal_backs_off_instead_of_storming(pool, slurm) -> None:
    # the user's 50 pending-or-running jobs are all taken -- by 49 that are not the pool's, and this session
    for _ in range(49):
        slurm.add("someone-elses")
    cfg = make_cfg(max_jobs=10, spawn_size=5)
    spawner = _spawner(pool, slurm)

    accepted = [spawner.replenish(cfg) for _ in range(40)]

    assert sum(accepted) == 0
    attempts = slurm.ledger("sbatch")
    assert len(attempts) == 6  # one per batch, the batches 1, 2, 4, 8, 16 checks apart: not 40, not 200
    assert events(pool, event="spawn")[0]["outcome"] == "cap"

    slurm.update(lambda state: [rec.update(state="COMPLETED") for rec in state["jobs"].values() if rec["name"] == "someone-elses"])
    accepted = [spawner.replenish(cfg) for _ in range(20)]
    assert sum(accepted) == 9 and accepted.count(0) > 0  # room again: it fills up to the target, batch by batch
    assert len(slurm.jobs(pool.job_name)) == 10

def test_an_unknown_submission_outcome_is_reconciled_by_token_before_anything_else_is_submitted(pool, slurm, magic) -> None:
    cfg = make_cfg(max_jobs=4, spawn_size=3)
    spawner = _spawner(pool, slurm)
    slurm.inject("sbatch", "lost")  # accepted by the scheduler, but the reply never arrives

    assert spawner.replenish(cfg) == 0  # the batch ends on the unknown outcome
    assert len(slurm.ledger("sbatch")) == 1
    magic(SNAPSHOT_MIN_INTERVAL_S=3600.0)
    for _ in range(5):
        assert spawner.replenish(cfg) == 0  # no snapshot newer than the attempt can be had: nothing is submitted
    assert len(slurm.ledger("sbatch")) == 1

    magic(SNAPSHOT_MIN_INTERVAL_S=0.0)
    assert spawner.replenish(cfg) == 2  # a newer snapshot shows the job: it counts, and only the rest is added
    (reconciled,) = events(pool, event="reconciled")
    assert reconciled["job"] in slurm.jobs(pool.job_name) and len(slurm.jobs(pool.job_name)) == 4

def test_an_unknown_outcome_that_left_no_job_frees_the_session_to_submit_again(pool, slurm) -> None:
    cfg = make_cfg(max_jobs=3, spawn_size=2)
    spawner = _spawner(pool, slurm)
    slurm.inject("sbatch", "ghost", "weird")  # no reply and no job; then an error nobody has seen before

    assert spawner.replenish(cfg) == 0
    assert spawner.replenish(cfg) == 0  # reconciled (no such job), tried again, unknown again
    assert spawner.replenish(cfg) == 2
    assert [rec["job"] for rec in events(pool, event="reconciled")] == [None, None]
    assert len(slurm.jobs(pool.job_name)) == 3

@pytest.mark.parametrize("state", ["budget spent", "budget unreadable", "worker latched"])
def test_a_pool_that_must_not_reproduce_submits_nothing(pool, slurm, state) -> None:
    cfg = make_cfg(max_jobs=10)
    spawner = _spawner(pool, slurm)
    if state == "worker latched":
        spawner.blocked = True  # this worker's own storage latch: its storage failed
    elif state == "budget unreadable":
        pool.fpath_budget.write_text("{")
    else:
        pool.fpath_budget.write_text('{"budget": 0}')

    assert spawner.replenish(cfg) == 0  # ordinary replenishment
    assert slurm.ledger() == []  # ...without so much as a query
    spawner.leaving = True
    spawner.handoff_tick(cfg, needed=True)  # the successor
    assert spawner.successor == "denied"
    spawner.successor = "cap"  # ...and even where a refusal had pointed at the requeue fallback
    spawner.depart(cfg, needed=True, deadline=None)

    assert slurm.ledger("sbatch") == [] and slurm.ledger("scontrol") == []  # not a submission, not a requeue


# ---------------------------------------------------------------------------------------------------------------
# timeout continuation
# ---------------------------------------------------------------------------------------------------------------

def test_repeated_warnings_get_one_successor_and_end_ordinary_spawning(pool, slurm) -> None:
    cfg = make_cfg(max_jobs=10, spawn_size=3)
    spawner = _spawner(pool, slurm)
    spawner.leaving = True  # what the worker sets, once, on its first warning

    for _ in range(10):  # every supervision tick from then on, however many warnings follow
        spawner.handoff_tick(cfg, needed=True)
        assert spawner.replenish(cfg) == 0  # ordinary spawning is over for this worker

    (submitted,) = slurm.ledger("sbatch")
    assert f"--dependency=afterany:{spawner.ident['job']}" in submitted["argv"]  # it waits for this job to end
    assert spawner.successor == "accepted"
    spawner.depart(cfg, needed=True, deadline=None)
    assert len(slurm.ledger("sbatch")) == 1 and slurm.ledger("scontrol") == []

def test_a_departing_worker_gets_its_successor_even_at_the_session_target(pool, slurm) -> None:
    cfg = make_cfg(max_jobs=3)
    spawner = _spawner(pool, slurm)
    for i in range(2):
        _busy(pool, slurm, i)
    assert spawner.replenish(cfg) == 0  # at the target: nothing ordinary

    spawner.leaving = True
    spawner.handoff_tick(cfg, needed=True)

    assert spawner.successor == "accepted" and len(slurm.jobs(pool.job_name)) == 4  # it replaces a session; it adds none

def test_a_session_over_the_target_is_not_replaced_when_its_allocation_ends(pool, slurm, magic) -> None:
    # max-jobs lowered under a running pool: 3 sessions against a target of 2 now. The first whose allocation ends
    # leaves without a successor, which brings the pool down to its target; the next, at the target, is replaced
    magic(REPLENISH_INTERVAL_S=0.0)  # every look at the queue is a new snapshot
    cfg = make_cfg(max_jobs=2)
    first, second, _ = (_ending(pool, slurm, hour) for hour in (1, 2, 3))

    first.leaving = True
    first.handoff_tick(cfg, needed=True)
    first.depart(cfg, needed=True, deadline=None)

    assert first.successor == "over-target" and slurm.ledger("sbatch") == [] and slurm.ledger("scontrol") == []
    assert [rec["outcome"] for rec in events(pool, first.ident["job"], "continuation")] == ["over-target"]

    slurm.set(first.ident["job"], "COMPLETED")
    second.leaving = True
    second.handoff_tick(cfg, needed=True)

    assert second.successor == "accepted" and len(slurm.jobs(pool.job_name)) == 3  # the two left, and the one queued behind `second`

def test_sessions_that_leave_together_shed_only_the_surplus_between_them(pool, slurm, magic) -> None:
    # 5 sessions against a target of 3, all in their last minutes at once: none has ended when the others decide, so
    # each of them counts five. Only the two soonest-ending go unreplaced, whatever order they decide in (here: the
    # last to end first) -- and a successor queued behind a session still there is not counted as one more
    magic(REPLENISH_INTERVAL_S=0.0)  # every look at the queue is a new snapshot
    cfg = make_cfg(max_jobs=3)
    spawners = [_ending(pool, slurm, hour) for hour in (1, 2, 3, 4, 5)]

    for spawner in reversed(spawners):
        spawner.leaving = True
        spawner.handoff_tick(cfg, needed=True)

    assert [spawner.successor for spawner in spawners] == ["over-target"] * 2 + ["accepted"] * 3
    waits_on = sorted(arg.split(":")[1] for call in slurm.ledger("sbatch") for arg in call["argv"] if arg.startswith("--dependency"))
    assert waits_on == sorted(spawner.ident["job"] for spawner in spawners[2:])  # three successors: the pool's target

def test_a_successor_asks_for_the_gpu_type_the_chain_has_fewest_queued_of(pool, slurm) -> None:
    # sessions whose allocations end one after the other: each one's successor is queued behind it, and counts when
    # the next one's is picked for
    cfg = _typed(max_jobs=4)
    spawners = [_spawner(pool, slurm) for _ in range(4)]

    for spawner in spawners:
        spawner.leaving = True
        spawner.handoff_tick(cfg, needed=True)

    assert [spawner.successor for spawner in spawners] == ["accepted"] * 4
    assert _asked(slurm) == ["ga", "gb", "gc", "ga"]
    assert [rec["gpu"] for rec in events(pool, event="successor")] == _asked(slurm)

def test_a_successor_is_not_submitted_before_the_queue_can_be_counted(pool, slurm) -> None:
    cfg = _typed()
    _session(pool, slurm, "ga")
    spawner = _spawner(pool, slurm)
    slurm.inject("squeue", "fail")
    spawner.leaving = True

    spawner.handoff_tick(cfg, needed=True)
    # the query failed: unknown is not "nothing queued" -- no type picked, nothing submitted, no attempt used up
    assert (spawner.successor, spawner._attempts) == (None, 0) and slurm.ledger("sbatch") == []

    spawner.handoff_tick(cfg, needed=True)
    assert spawner.successor == "accepted" and _asked(slurm) == ["gb"]

def test_no_successor_when_no_work_is_left_behind(pool, slurm) -> None:
    spawner = _spawner(pool, slurm)
    spawner.leaving = True
    spawner.handoff_tick(make_cfg(), needed=False)
    spawner.depart(make_cfg(), needed=False, deadline=None)
    assert spawner.successor == "not-needed" and slurm.ledger() == []

def test_a_confirmed_cap_refusal_falls_back_to_a_requeue_decided_before_it_is_issued(pool, slurm) -> None:
    cfg = make_cfg()
    spawner = _spawner(pool, slurm)
    job = spawner.ident["job"]
    slurm.inject("sbatch", "cap")
    spawner.leaving = True

    for _ in range(5):
        spawner.handoff_tick(cfg, needed=True)
    assert spawner.successor == "cap" and len(slurm.ledger("sbatch")) == 1  # refused once; not retried, not yet requeued:
    assert slurm.ledger("scontrol") == []  # the requeue waits for the trial to have stopped and the claims to be released

    budget = pool.budget()
    spawner.depart(cfg, needed=True, deadline=None)

    (requeue,) = slurm.ledger("scontrol", "requeue")
    assert requeue["argv"] == ["requeue", job]
    assert slurm.state()["jobs"][job]["restart"] == 1 and slurm.state()["jobs"][job]["state"] == "PENDING"  # the same job, queued again
    decision = events(pool, job, "requeue")[0]
    assert decision["t"] <= requeue["t"] and pool.budget() == budget - 1  # on disk, and paid for, before the call
    assert len(slurm.ledger("sbatch")) == 1  # never a successor on top of the requeue

@pytest.mark.parametrize("outcome", ["denied", "ambiguous"])
def test_a_requeue_that_did_not_go_through(pool, slurm, outcome, magic) -> None:
    magic(WARNING_MARGIN_S=1.0)
    cfg = make_cfg()
    spawner = _spawner(pool, slurm)
    slurm.inject("sbatch", "cap")
    slurm.inject("scontrol", outcome)
    spawner.leaving = True
    spawner.handoff_tick(cfg, needed=True)

    spawner.depart(cfg, needed=True, deadline=None)

    assert len(slurm.ledger("scontrol", "requeue")) == 1
    if outcome == "denied":  # confirmed refused: the successor path reopens, and yields the one continuation
        assert spawner.successor == "accepted" and len(slurm.ledger("sbatch")) == 2
    else:  # it may have gone through: nothing more is tried, rather than risk a successor beside a requeued job
        assert spawner.successor == "cap" and len(slurm.ledger("sbatch")) == 1

def test_the_job_a_chain_was_started_in_never_requeues_itself(tmp_path, slurm, magic) -> None:
    # requeued, that job would run the command it was started with again -- and start a second pool. At the job cap
    # it retries its successor like a worker without the fallback, and no more
    first = slurm.add("camp-h200")
    pool = make_pool(tmp_path / "pool", {"camp": {"screen": _TRIALS}}, budget=100, job=first)
    magic(SUCCESSOR_ATTEMPTS=2, WARNING_MARGIN_S=1.0)
    cfg = make_cfg()
    spawner = _spawner(pool, slurm, first)
    slurm.inject("sbatch", "cap", "cap")
    spawner.leaving = True

    spawner.depart(cfg, needed=True, deadline=None)

    assert spawner.successor == "gave-up" and len(slurm.ledger("sbatch")) == 2 and slurm.ledger("scontrol") == []

def test_a_transiently_refused_successor_is_retried_a_bounded_number_of_times(pool, slurm, magic) -> None:
    magic(SUCCESSOR_ATTEMPTS=3, WARNING_MARGIN_S=1.5)
    cfg = make_cfg()
    spawner = _spawner(pool, slurm)
    slurm.inject("sbatch", "rate", "conn", "rate", "conn", "rate")
    spawner.leaving = True

    spawner.depart(cfg, needed=True, deadline=None)  # settles within the margin: three attempts, spaced, all refused

    assert spawner.successor == "gave-up" and len(slurm.ledger("sbatch")) == 3 and slurm.ledger("scontrol") == []

def test_a_refusal_does_not_use_up_the_one_acceptance(pool, slurm, magic) -> None:
    magic(SUCCESSOR_ATTEMPTS=3, WARNING_MARGIN_S=1.5)
    cfg = make_cfg()
    spawner = _spawner(pool, slurm)
    slurm.inject("sbatch", "rate")
    spawner.leaving = True

    spawner.depart(cfg, needed=True, deadline=None)

    assert spawner.successor == "accepted" and len(slurm.ledger("sbatch")) == 2 and len(slurm.jobs(pool.job_name)) == 2

@pytest.mark.parametrize("lost", ["lost", "ghost"])
def test_an_unknown_successor_outcome_is_reconciled_before_another_attempt(pool, slurm, lost, magic) -> None:
    magic(WARNING_MARGIN_S=1.5)
    cfg = make_cfg()
    spawner = _spawner(pool, slurm)
    slurm.inject("sbatch", lost)
    spawner.leaving = True

    spawner.depart(cfg, needed=True, deadline=None)

    assert spawner.successor == "accepted"
    assert len(slurm.jobs(pool.job_name)) == 2  # this session and ONE successor, either way:
    assert len(slurm.ledger("sbatch")) == (1 if lost == "lost" else 2)  # found by its token / not there, so submitted again

def test_an_unresolved_continuation_gives_up_at_the_deadline_rather_than_risk_a_second_job(pool, slurm, magic) -> None:
    magic(WARNING_MARGIN_S=30.0, SNAPSHOT_MIN_INTERVAL_S=3600.0)  # no newer snapshot will be had in time
    cfg = make_cfg()
    spawner = _spawner(pool, slurm)
    Scheduler(pool).snapshot()
    slurm.inject("sbatch", "lost")
    spawner.leaving = True

    spawner.depart(cfg, needed=True, deadline=time.time() + 1.0)

    assert spawner.successor == "gave-up" and len(slurm.ledger("sbatch")) == 1 and slurm.ledger("scontrol") == []

def test_simultaneous_timeouts_each_get_exactly_one_successor(pool, slurm) -> None:
    cfg = make_cfg(max_jobs=5)
    spawners = [_spawner(pool, slurm) for _ in range(5)]  # the whole pool, started together, times out together

    def leave(spawner):
        spawner.leaving = True
        for _ in range(5):
            spawner.handoff_tick(cfg, needed=True)
        spawner.depart(cfg, needed=True, deadline=None)
    threads = [threading.Thread(target=leave, args=(spawner,)) for spawner in spawners]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    waits_on = sorted(arg.split(":")[1] for call in slurm.ledger("sbatch") for arg in call["argv"] if arg.startswith("--dependency"))
    assert waits_on == sorted(spawner.ident["job"] for spawner in spawners)  # five successors, one behind each departing job
    assert all(spawner.successor == "accepted" for spawner in spawners) and slurm.ledger("scontrol") == []

def test_simultaneous_timeouts_at_the_job_cap_requeue_and_never_also_get_a_successor(pool, slurm) -> None:
    for _ in range(45):
        slurm.add("someone-elses")  # 45 other jobs + the pool's 5: the user's 50
    cfg = make_cfg(max_jobs=5)
    spawners = [_spawner(pool, slurm) for _ in range(5)]

    for spawner in spawners:
        spawner.leaving = True
        spawner.handoff_tick(cfg, needed=True)
    for spawner in spawners:
        spawner.depart(cfg, needed=True, deadline=None)

    assert len(slurm.ledger("sbatch")) == 5 and len(slurm.jobs(pool.job_name)) == 5  # every successor refused: no job added
    assert sorted(call["argv"][1] for call in slurm.ledger("scontrol", "requeue")) == sorted(s.ident["job"] for s in spawners)
    assert all(rec["restart"] == 1 for rec in slurm.jobs(pool.job_name).values())  # each continues as itself, once


# ---------------------------------------------------------------------------------------------------------------
# real workers under a fake cluster
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture
def sandbox(tmp_path, slurm) -> Sandbox:
    return Sandbox(tmp_path / "sandbox", slurm)


def test_replenishment_runs_at_startup_and_on_the_timer_never_between_trials(sandbox, slurm) -> None:
    sandbox.study("camp", n_trials_screen=3)  # six quick trials for one worker
    sandbox.configure(max_jobs=1, REPLENISH_INTERVAL_S=3600.0)
    pool = sandbox.prepare("p1", "camp")
    job = slurm.add(pool.job_name)

    assert sandbox.worker(pool, job).wait() == 0, sandbox.output(job)

    assert len(sandbox.attempts()) == 6
    assert len(slurm.ledger("squeue")) == 1  # one look at the queue: the startup check. Six trial boundaries added none
    assert slurm.ledger("sbatch") == []  # (and at its target of one session, it submitted nothing)

def test_a_worker_cut_off_at_the_job_cap_requeues_itself_and_resumes_as_a_new_execution(sandbox, slurm) -> None:
    sandbox.study("camp")
    sandbox.configure(max_jobs=1, WARNING_MARGIN_S=6.0, HEARTBEAT_STALE_S=600.0, IDLE_EXIT_S=30.0)
    sandbox.script(camp_screen_cub_sp_base_1=["stop"])  # the first attempt trains until told to stop
    pool = sandbox.prepare("p1", "camp")
    slurm.update(lambda state: state.update(cap=1))  # the pool's one job is all the user may have: any further submission is refused
    job = slurm.add(pool.job_name, "PENDING")  # a session the chain submitted (the one it was started in never requeues)

    ended = run_cluster(sandbox, pool, walltime=30.0)

    assert [(j, restart) for j, restart, _ in ended] == [(job, 0), (job, 1)]  # one job, two executions
    assert len(slurm.ledger("scontrol", "requeue")) == 1 and len(slurm.jobs(pool.job_name, live=False)) == 1  # no second job, ever
    refused = [rec for rec in events(pool, job, "successor")]
    assert [rec["outcome"] for rec in refused] == ["cap"]  # the successor was tried first, and confirmed refused
    first, resumed, other = sandbox.attempts()
    assert (first["trial"], first["do"], first["restart"], first["progress"]) == (f"{CAMP}/camp/screen/cub/sp/base/1", "stop", 0, 100)
    assert (resumed["trial"], resumed["restart"], resumed["progress"]) == (f"{CAMP}/camp/screen/cub/sp/base/1", 1, 200)  # resumed, not restarted
    assert resumed["stop_file"] != first["stop_file"]  # a fresh execution identity and stop path after the restart
    # the trial was released before the requeue was issued: execution 1 claimed it like any resumable trial
    released, requeued = events(pool, job, "released")[0], events(pool, job, "requeue")[0]
    assert released["status"] == "available" and released["t"] <= requeued["t"]
    assert events(pool, job, "recovered") == [] and queue.view(pool).outlook() == "complete"

def test_one_command_starts_a_chain_that_drains_the_campaign_queue_and_winds_down(sandbox, slurm) -> None:
    sandbox.study("camp", n_trials_screen=4, n_trials_refine=5)  # 8 screening trials, then 2 refine top-ups
    sandbox.configure(max_jobs=3, spawn_size=2, REPLENISH_INTERVAL_S=3.0, IDLE_EXIT_S=3.0, SNAPSHOT_MIN_INTERVAL_S=1.0)
    sandbox.script(default={"do": "complete", "sleep": 2.5})
    sandbox.queue(CAMP)
    first = slurm.add("camp-h200")  # the allocation `python -m job_chain_runner` is run in by hand

    proc = sandbox.start(first)
    (pool,) = sandbox.pools()
    ended = run_cluster(sandbox, pool, started={first: proc})

    assert re.fullmatch(r"pool-\d{8}-\d{6}", pool.pool_id)
    assert len(ended) > 1 and first in [job for job, _, _ in ended]  # the session started by hand, and those it led to
    assert all(code == 0 for _, _, code in ended)
    attempts = sandbox.attempts()
    assert sorted(rec["trial"] for rec in attempts) == sorted(trial.key for trial, _ in queue.view(pool).trials
                                                              if not (trial.phase == "refine" and trial.n < 5))  # each trial run exactly once
    assert len({rec["job"] for rec in attempts}) >= 2  # the work was shared
    # no trial was ever in two workers' hands at once
    spans = sorted((rec["start"], rec["end"], rec["trial"]) for rec in attempts)
    assert all(a[2] != b[2] or a[1] <= b[0] for a in spans for b in spans if a < b)
    view = queue.view(pool)
    assert view.outlook() == "complete" and view.phases == [(0, CAMP, "camp", "screen", "complete"), (0, CAMP, "camp", "refine", "complete")]
    # the chain grew to its target -- the session it was started in, and two it submitted -- and no further, and is
    # quiet now: nothing pending, nothing running
    assert 2 <= len(slurm.ledger("sbatch")) <= 6 and slurm.jobs(pool.job_name) == {}
    assert all(call["argv"][-1] == pool.pool_id for call in slurm.ledger("sbatch"))  # each told which pool to join
    assert len(slurm.ledger()) <= 60  # all of its scheduler traffic, start to finish
    n_requests, n_submitted = len(slurm.ledger()), len(slurm.ledger("sbatch"))

    # a session started on the finished pool finds it complete and leaves, submitting nothing: no chain after completion
    late = slurm.add(pool.job_name)
    assert sandbox.worker(pool, late).wait() == 0, sandbox.output(late)
    assert events(pool, late, "no-work")[0]["outlook"] == "complete"
    assert len(slurm.ledger("sbatch")) == n_submitted and len(slurm.ledger()) - n_requests <= 1
