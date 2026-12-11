"""
Internal module used by campaign_runner to execute a single trial config.
"""

from argparse import ArgumentParser
import faulthandler
import json
import signal

from train import run_training
from utils.config import get_config_train
from utils.stop import exit_protocol

# SIGUSR2 -> dump every thread's stack to stderr (lands in the slurm log). Registered in each rank so a
# hung trial can be diagnosed from outside (tools/babysit_gpus.py, or `kill -USR2 <pid>` by hand) --
# faulthandler is C-level, so the dump works even when the GIL is held by a deadlocked thread.
faulthandler.register(signal.SIGUSR2, all_threads=True)


def _parse_args() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument("--cfg-json", required=True, help="Trial config as JSON string")
    return parser


@exit_protocol()  # a requested stop / a full disk leave as their own marker + exit code, not as a crash
def main() -> None:
    parser = _parse_args()
    args = parser.parse_args()

    cfg_dict = json.loads(args.cfg_json)
    cfg = get_config_train(cfg_dict=cfg_dict)
    run_training(cfg)


if __name__ == "__main__":
    main()
