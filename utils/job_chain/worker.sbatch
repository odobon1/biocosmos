#!/bin/bash
# One session the job chain adds or replaces itself with. Submitted by utils/job_chain/sched.py (Scheduler.submit),
# which passes every Slurm setting on the sbatch command line, from the cluster's section of
# config/harness/hardware.yaml -- there are deliberately no #SBATCH lines here. Arguments: <repo root> <pool id>.
#
# It does what the script the first session is started with by hand does -- load the shell setup, activate the conda
# env, run the runner from the repo root -- plus what a job submitted from inside another job needs. That job is
# submitted --export=NONE, so nothing of the submitting session's allocation reaches it (no CUDA_VISIBLE_DEVICES, DDP
# ranks or SBATCH_* of the parent): its environment is built here, Slurm's clients included (the chain and each
# trial's startup find them on PATH). --pool tells the runner which pool to join instead of starting a new one.
pwd; hostname; date
source ~/.bashrc
conda activate biocosmos
export PATH="/opt/slurm/current/bin:/opt/slurm/bin:$PATH"  # Slurm's clients: PACE ICE's dir, then HiPerGator's (whichever exists)
cd "$1" || exit 1
# Idle-GPU diagnostics (tools/babysit_gpus.py): dumps every rank's stacks into this log if the job hangs with
# the GPUs idle, before the cluster's idle-GPU watchdog kills it. The subshell orphans it to init BEFORE the
# exec below makes the runner this shell's pid -- a plain `&` would leave it a child of the runner, whose
# per-trial teardown SIGKILLs all its descendants (campaign_runner._reap_subtree). Slurm's cgroup still ends
# it with the job.
( python -m tools.babysit_gpus & )
# exec: the runner becomes the batch shell, the process Slurm's walltime warning (--signal=B:USR1@...) is sent to
exec python -m job_chain_runner --pool "$2"
