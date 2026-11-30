"""
One attempt at one trial, in a process of its own:  python -m utils.job_chain.driver <cfg.json> <result.json>

A pool worker (utils.job_chain.worker) supervises; this process launches. It runs the trial through the campaign
runner's own launcher (campaign_runner._run_trial_subprocess: torchrun -> campaign_trial_runner, stderr captured,
the whole descendant subtree reaped on the way out) and reports how the attempt ended by its exit code, which is
what utils.stop defines for a runner: 0 the trial process finished, 75 it checkpointed and stopped on request, 74
storage is full, anything else a crash -- logged and counted as the runner logs and counts one, with its cause and
stderr left in <result.json> for the worker's retry accounting. Kept apart from the worker so that the reaping, and
the launcher's signal handling, are confined to the trial's own process tree: the worker's scheduler clients and
post-trial render are not in it.
"""

import signal
import subprocess
import sys
import traceback

import campaign_runner as cr
from utils import stop
from utils.utils import load_json, save_json


@stop.exit_protocol()  # a full disk under this process's own writes (the crash log) leaves as exit 74 too
def main() -> None:
    fpath_cfg, fpath_result = sys.argv[1:]
    cfg_dict = load_json(fpath_cfg)
    dpath_phase = cr._dpath_phase(cfg_dict["campaign"], cfg_dict["study"], cfg_dict["phase"])
    dpath_trial = cr._dpath_trial(dpath_phase, cfg_dict["dataset"], cfg_dict["arm"], cfg_dict["coord"], cfg_dict["seed"])
    cr._enable_child_subreaper()
    signal.signal(signal.SIGTERM, cr._raise_interrupt)  # the worker ending the attempt: the subtree is reaped first
    try:
        cr._run_trial_subprocess(cfg_dict)
    except Exception as e:
        halt = cr._halt_code(e)
        if halt == stop.EXIT_STORAGE:
            try:
                cr._log_crash(dpath_trial, e)  # best effort: it has the same disk to land on
            except OSError:
                pass
        if halt is not None:
            sys.exit(halt)
        cr._log_crash(dpath_trial, e)
        kind = cr._classify_crash(e)
        cr._bump_crash_counts(dpath_trial, dpath_phase, kind)
        stderr = e.stderr if isinstance(e, subprocess.CalledProcessError) and e.stderr else traceback.format_exc()
        save_json({"kind": kind, "stderr": stderr}, fpath_result)
        sys.exit(1)


if __name__ == "__main__":
    main()
