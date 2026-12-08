"""
The job chain (PACE ICE or HiPerGator): the studies of config/campaign_queue.yaml's campaigns run by a pool of Slurm sessions -- single- or
multi-GPU, and (with `allow-mixed-gpus` on) not necessarily all on the same GPU type or count -- that share the
work through files, add sessions up to the configured target, and replace themselves when their allocations end -- instead of by one
`python -m campaign_runner` in one allocation (README: "Job chain"; utils/job_chain/). One command, run inside a GPU
allocation, as campaign_runner is:

    python -m job_chain_runner

It starts a chain: a new pool, pool-<YYYYmmdd-HHMMSS>, over the campaign queue, with this process as its first
session. Every later session is a job the chain submits itself (utils/job_chain/worker.sbatch), which runs
`python -m job_chain_runner --pool <id>` to join that pool: --pool is the chain's own flag, not an operator's.
The queue, the queued campaigns' config dirs and the studies' yamls are read as campaign_runner reads them --
live: studies are run in queue order (a campaign's, in name order), entries added while the chain runs are
picked up -- a campaign queued, a study's yaml added to a queued campaign's dir, a study switched on --
and a study's yaml can be edited while it runs, or switch it off (utils/job_chain/plan.py).

There is nothing else to operate. A chain ends when its work does, or when it can't go on (a full disk, a spent
continuation budget); `scancel -u $USER` takes it down; and the next launch starts a new pool that picks up whatever
the studies' artifacts show unfinished, as a relaunch of campaign_runner does with its own studies. The two do
not share studies: one started by either is refused by the other. One chain at a time. Settings:
config/harness/hardware.yaml, the section of the cluster the chain runs on (pace / hpg).
"""

from argparse import ArgumentParser
from datetime import datetime
import os
import signal
import sys

import torch

import campaign_runner as cr
from utils.job_chain import plan
from utils.job_chain.config import CLUSTERS, load_pool_config
from utils.job_chain.store import Pool, pool_root
from utils.job_chain.worker import Worker
from utils.paths import cluster, paths
from utils.utils import TZ_CENTRAL, load_json


def _start() -> Pool:
    """(the session started by hand) A new pool over config/campaign_queue.yaml, its first study started: the
    entries are all validated here, as campaign_runner validates them at its launch; the later ones are started by
    the chain as it gets to them, off the queue as it reads then."""
    if int(os.environ.get("SLURM_RESTART_COUNT") or 0) > 0:
        raise SystemExit("this job has been requeued: a chain is started by hand, once -- started again here, it would "
                         "be a second pool beside whatever the first left running.")
    entries = cr._queue_entries()
    for entry in entries:
        cr._load_study_config(*entry)
    if not entries:
        raise SystemExit("no studies to run: list campaigns in config/campaign_queue.yaml, each with a study "
                         "switched on (active: true) under config/campaigns/CAMP/")
    pool = plan.prepare(datetime.now(TZ_CENTRAL).strftime("pool-%Y%m%d-%H%M%S"), *entries[0],
                        load_pool_config().continuation_budget, os.environ["SLURM_JOB_ID"])
    print(f"job_chain: pool '{pool.pool_id}', started with '{cr._entry_name(*entries[0])}': {pool.dpath}", flush=True)
    return pool

def _join(pool_id: str) -> Pool:
    """(a session the chain submitted) The pool it was submitted for -- once this session's GPUs have been held to
    those of every campaign the pool has started a study of (campaign_runner._check_gpus: with `allow-mixed-gpus`
    off, a session on another GPU type or count is no session of the chain's)."""
    pool = Pool(pool_root(paths["root"]) / pool_id)
    for camp_name in dict.fromkeys(entry["campaign"] for entry in load_json(pool.fpath_queue)["studies"]):
        cr._check_gpus(camp_name)
    return pool

def main() -> None:
    parser = ArgumentParser(prog="python -m job_chain_runner")
    parser.add_argument("--pool", help="(set by the chain on the jobs it submits) the pool this session joins")
    args = parser.parse_args()
    if cluster not in CLUSTERS:
        raise SystemExit(f"python -m job_chain_runner runs on PACE ICE or HiPerGator only (this cluster: {cluster}).")
    if torch.cuda.device_count() == 0:
        raise SystemExit("a job chain session needs a GPU; none is visible.")
    w = Worker(_start() if args.pool is None else _join(args.pool))
    signal.signal(signal.SIGUSR1, w.on_signal)  # the allocation's end-of-time warning (sbatch --signal=B:USR1@...)
    signal.signal(signal.SIGTERM, w.on_signal)  # a cancellation (scancel), or the time limit itself
    code = w.run()
    # the worker is done: a warning repeated from here on must not turn its exit into a death by signal
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    sys.exit(code)


if __name__ == "__main__":
    main()
