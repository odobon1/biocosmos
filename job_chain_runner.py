"""
The job chain (PACE ICE only): config/campaign_queue.yaml's campaigns run by a pool of Slurm sessions -- single- or
multi-GPU, and not necessarily all on the same number of GPUs -- that share the work through files, add sessions up
to the configured target, and replace themselves when their allocations end -- instead of by one
`python -m campaign_runner` in one allocation (README: "Job chain"; utils/job_chain/). One command, run inside a GPU
allocation, as campaign_runner is:

    python -m job_chain_runner

It starts a chain: a new pool, pool-<YYYYmmdd-HHMMSS>, over the campaign queue, with this process as its first
session. Every later session is a job the chain submits itself (utils/job_chain/worker.sbatch), which runs
`python -m job_chain_runner --pool <id>` to join that pool: --pool is the chain's own flag, not an operator's.
The queue and the campaigns' yamls are read as campaign_runner reads them -- live: campaigns are run in queue
order, entries added to the queue while the chain runs are picked up, and a campaign's yaml can be edited while it
runs (utils/job_chain/plan.py).

There is nothing else to operate. A chain ends when its work does, or when it can't go on (a full disk, a spent
continuation budget); `scancel -u $USER` takes it down; and the next launch starts a new pool that picks up whatever
the campaigns' artifacts show unfinished, as a relaunch of campaign_runner does with its own campaigns. The two do
not share campaigns: one started by either is refused by the other. One chain at a time. Settings:
config/job_chain.yaml.
"""

from argparse import ArgumentParser
from datetime import datetime
import os
import signal
import sys

import torch

import campaign_runner as cr
from utils.job_chain import plan
from utils.job_chain.config import load_pool_config
from utils.job_chain.store import Pool, pool_root
from utils.job_chain.worker import Worker
from utils.paths import cluster, paths


def _start() -> Pool:
    """(the session started by hand) A new pool over config/campaign_queue.yaml, its first campaign started: the
    entries are all validated here, as campaign_runner validates them at its launch; the later ones are started by
    the chain as it gets to them, off the queue as it reads then."""
    if int(os.environ.get("SLURM_RESTART_COUNT") or 0) > 0:
        raise SystemExit("this job has been requeued: a chain is started by hand, once -- started again here, it would "
                         "be a second pool beside whatever the first left running.")
    specs = cr._load_queue()
    for spec in specs:
        cr._validate_queue_entry(spec)
    if not specs:
        raise SystemExit("no campaigns: list them in config/campaign_queue.yaml")
    pool = plan.prepare(datetime.now().strftime("pool-%Y%m%d-%H%M%S"), specs[0].partition(".")[2],
                        load_pool_config().continuation_budget, os.environ["SLURM_JOB_ID"])
    print(f"job_chain: pool '{pool.pool_id}', started with '{specs[0]}': {pool.dpath}", flush=True)
    return pool

def _join(pool_id: str) -> Pool:
    """(a session the chain submitted) The pool it was submitted for."""
    return Pool(pool_root(paths["root"]) / pool_id)

def main() -> None:
    parser = ArgumentParser(prog="python -m job_chain_runner")
    parser.add_argument("--pool", help="(set by the chain on the jobs it submits) the pool this session joins")
    args = parser.parse_args()
    if cluster != "ice-slurm":
        raise SystemExit(f"python -m job_chain_runner runs on PACE ICE only (this cluster: {cluster}). Use python -m campaign_runner.")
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
