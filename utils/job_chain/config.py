"""The job chain's settings and its MAGIC params.

Settings: `job-chain` in config/harness/hardware.yaml's per-cluster sections (PoolConfig; see the file for what each
one means). Read live by the workers, never frozen into a study or a pool. Everything else the chain runs on is a
MAGIC param: fixed below, not a setting."""

from dataclasses import dataclass
import yaml

from utils.config import CLUSTER_SECTIONS, field_kwargs
from utils.paths import cluster, paths


# ---- MAGIC params: the clusters a chain runs on ----

# Per cluster (utils.paths.cluster): where a worker job runs and what it is charged to -- `partition`, `account`,
# `qos`, the same for every worker of a chain: the audited PACE ICE request, and HiPerGator's group allocation.
CLUSTERS = {
    "ice-slurm": {"partition": "ice-gpu", "account": "cs", "qos": "coc-ice"},
    "hipergator": {"partition": "hpg-b200", "account": "arthur.porto", "qos": "arthur.porto"},
}

# ---- MAGIC params: timers (seconds) ----

REPLENISH_INTERVAL_S = 300  # ordinary replenishment: once at worker startup, then on this timer (never between trials)
HEARTBEAT_INTERVAL_S = 30  # a worker's stamp on each trial it owns (filesystem only, no scheduler traffic)
# a claim is only SUSPECTED dead once its heartbeat is older than this; taking it over additionally needs scheduler
# evidence that the owner's execution has ended. Keep it far above NFS attribute caching (~60 s).
HEARTBEAT_STALE_S = 600
# how long before its allocation's end a worker stops accepting work, asks its trial to checkpoint, and arranges its
# continuation. A trial stops only at a batch boundary, so this must cover the longest stretch without one, plus a
# checkpoint write: a trial's startup (model load + base eval: ~45 s for CUB on an H200) and, the longest, a
# manifold-viz trial's work after its last batch (the final eval and its t-SNE) -- and leave a hung Slurm call time to
# be retried (COMMAND_TIMEOUT_S + SNAPSHOT_MIN_INTERVAL_S). A job's walltime (slurm.time) must be well above it.
WARNING_MARGIN_S = 480
# a worker with nothing claimable (the rest is other workers') waits this long, then exits. Keep it above
# HEARTBEAT_STALE_S: a successor whose predecessor was killed before it could release its trial has to outwait that
# heartbeat before it may take the trial over.
IDLE_EXIT_S = 900

# ---- MAGIC params: continuation at the allocation's end ----

SUCCESSOR_ATTEMPTS = 3  # successor submissions one departing worker may make (confirmed refusals don't use up the one acceptance)
CONTINUATION_BUDGET_MIN = 8  # PoolConfig.continuation_budget's floor

# ---- MAGIC params: scheduler traffic ----

# One snapshot of the user's queue is shared by the whole pool and refreshed at most every SNAPSHOT_MIN_INTERVAL_S, by
# whichever worker needs it; submissions, requeues and accounting lookups draw on the same token bucket as the
# snapshots (as does each trial launch, whose own startup makes one scontrol call). The controller allows a user
# ~8 requests/min sustained (bucket 60) across ALL their sessions; this is the pool's share.
SNAPSHOT_MIN_INTERVAL_S = 60
RPC_BUCKET_SIZE = 20
RPC_REFILL_PER_MIN = 4.0
COMMAND_TIMEOUT_S = 60  # a Slurm client call that takes longer is killed and its outcome treated as unknown


@dataclass
class PoolConfig:
    max_jobs: int
    spawn_size: int
    slurm: dict  # gpu (a list of types), n-gpus, time, cpus, mem

    def __post_init__(self):
        # the file is edited under a running chain, and a value left blank or mistyped mid-edit still parses: it is
        # an invalid read here, not a failure wherever the value is first used (worker.Worker._reload_cfg keeps the
        # last good read)
        if not (isinstance(self.max_jobs, int) and isinstance(self.spawn_size, int) and isinstance(self.slurm, dict)
                and isinstance(self.slurm["gpu"], list) and self.slurm["gpu"]):
            raise TypeError(f"job chain settings: max-jobs and spawn-size take an integer, slurm a mapping, slurm.gpu a "
                            f"list of at least one GPU type ({self})")

    @property
    def continuation_budget(self) -> int:
        """Submissions + requeues the whole pool may make without any trial's committed checkpoint advancing
        (store.Pool.reserve / restore_budget). Not a setting: it follows the job target, so a pool can grow to
        it and its workers can hand over together, and never goes below CONTINUATION_BUDGET_MIN -- a refused
        submission takes its unit too, so one departing worker alone can spend SUCCESSOR_ATTEMPTS + 1."""
        return max(self.max_jobs, CONTINUATION_BUDGET_MIN)


def load_pool_config() -> PoolConfig:
    with open(paths["config"] / "harness" / "hardware.yaml") as f:
        return PoolConfig(**field_kwargs(yaml.safe_load(f)[CLUSTER_SECTIONS[cluster]]["job-chain"]))
