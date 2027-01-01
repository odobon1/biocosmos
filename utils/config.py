import torch
from dataclasses import dataclass, field, asdict, InitVar
from copy import deepcopy
import math
import yaml
from decimal import Decimal

from utils.utils import load_json, load_split
from utils.paths import paths
from utils.hardware import compute_dataloader_workers_prefetch

import pdb


def load_aliases_config_dict() -> dict:
    """config/harness/aliases.yaml, its config.param / config.param-value tables completed for loss2. The file lists
    no loss.loss2.* entry: a loss2 param goes by its loss1 twin's alias with a '2' appended (loss.loss1.targ: Targ
    gives loss.loss2.targ: Targ2) and its values by the twin's value aliases, each where the twin has one."""
    with open(paths["config"] / "harness" / "aliases.yaml") as f:
        aliases = yaml.safe_load(f)
    param, param_value = aliases["config"]["param"], aliases["config"]["param-value"]
    listed = sorted({key for table in (param, param_value) for key in table if key.startswith("loss.loss2.")})
    if listed:
        raise ValueError(f"aliases.yaml lists {listed}: a loss.loss2.* alias is derived from its loss.loss1.* twin's, not listed")
    for key, alias in list(param.items()):
        if key.startswith("loss.loss1."):
            param[key.replace("loss.loss1.", "loss.loss2.", 1)] = f"{alias}2"
    for key, table in list(param_value.items()):
        if key.startswith("loss.loss1."):
            param_value[key.replace("loss.loss1.", "loss.loss2.", 1)] = dict(table)
    return aliases

# Aliases used when building arm / coord names from `ablation-arms` / `hpo-coords` keys/values (an arm's derived
# name for an unnamed item and its combo-list name components; every coord's name): keys map through CFG_PARAM_ALIASES and
# values through CFG_PARAM_VALUE_ALIASES (per original key), falling back to
# CFG_UNIVERSAL_VALUE_ALIASES (key-independent) when no per-key alias exists; anything without
# an alias passes through verbatim. Read once at import from config/harness/aliases.yaml; a campaign names
# its studies' arm / coord dirs from its own FROZEN copy instead (campaign_runner._alias_tables), so they can
# never shift mid-campaign.
_CFG_ALIASES = load_aliases_config_dict()["config"]
CFG_PARAM_ALIASES = _CFG_ALIASES["param"]
CFG_PARAM_VALUE_ALIASES = _CFG_ALIASES["param-value"]
CFG_UNIVERSAL_VALUE_ALIASES = _CFG_ALIASES["universal-value"]
# config file stem -> the cfg key its contents live under (config/harness/aliases.yaml's config.file), the
# prefix every dot-path reaches them through; an unlisted file's key is its stem (cfg_key)
CFG_FILE_ALIASES = _CFG_ALIASES["file"]
# eval regime key -> the name it is reported under (config/harness/aliases.yaml's eval-regimes); a regime
# without an alias passes through verbatim. Read live like CFG_FILE_ALIASES rather than from a campaign's
# frozen copy: these are display labels only, so relabelling one re-renders an existing campaign under it.
CFG_EVAL_REGIME_ALIASES = load_aliases_config_dict()["eval-regimes"]

# Every eval regime a trial can score, in reporting order (utils.eval maps each to the gallery its scores
# are computed against x the rollup over that gallery's classes). `native` is always scored;
# config/harness/reporting.yaml's `eval` block toggles the rest.
EVAL_REGIMES = ("native", "native-macro", "joint", "joint-macro")

def eval_regimes(cfg_reporting: dict) -> dict:
    """The eval regimes in play, {regime key: reported name}, in EVAL_REGIMES order: `native`, always in,
    plus every regime reporting.yaml's `eval` switches on. The KEY names the regime's scores subtree and
    every per-regime artifact file/dir; the name is CFG_EVAL_REGIME_ALIASES' display label."""
    return {
        key: CFG_EVAL_REGIME_ALIASES.get(key, key)
        for key in EVAL_REGIMES
        if key == "native" or cfg_reporting["eval"][key]
    }

def fmt_name_value(v) -> str:
    """Format an override value for an arm / coord name and for the axis labels of the arm's hpo2d tables, once
    name_value has put its alias in its place where it has one. Floats read like the YAML that declares
    them: any nonzero float below 1e-2 in magnitude (or one Python itself renders in scientific notation)
    is written '<shortest mantissa, with a decimal point>e<exponent, no zero-padding>' -- 0.0002 -> '2.0e-4',
    7e-06 -> '7.0e-6', 1.131e-4 -> '1.131e-4'. Python alone switches to scientific notation only below
    1e-4, which would put '0.0002' next to '2.0e-5' in a sweep of one param; larger floats keep their
    plain rendering ('0.3', '0.05'). A value with a CFG_PARAM_VALUE_ALIASES entry never reaches a name --
    name_value substitutes the alias string first, which passes through unchanged."""
    if isinstance(v, float) and v != 0.0 and (abs(v) < 1e-2 or "e" in repr(v)):
        sign, digits, exp = Decimal(repr(v)).as_tuple()  # repr: the shortest round-trip digits
        mant = f"{digits[0]}.{''.join(map(str, digits[1:])) or '0'}"
        return f"{'-' if sign else ''}{mant}e{exp + len(digits) - 1}"
    return str(v)

def freeze_aliases(aliases: dict) -> dict:
    """The alias tables in json-safe form for a frozen config snapshot: config.param-value's per-key tables and
    config.universal-value are keyed by override VALUES -- floats/ints (lr.init, general.batch-size), bools/null
    (universal-value) -- and json object keys are strings, so a plain dump would silently stringify them.
    The reloaded tables would then no longer match the values they alias: every aliased arm / coord name
    shifts on the campaign's first from-disk read, and the plan diff takes the renames for removals +
    additions (completed trials deleted and rerun). Held as [value, alias] pair lists on disk instead;
    thaw_aliases rebuilds the dicts."""
    cfg = aliases["config"]
    return {**aliases, "config": {
        **cfg,
        "param-value": {param: [[v, a] for v, a in table.items()] for param, table in cfg["param-value"].items()},
        "universal-value": [[v, a] for v, a in cfg["universal-value"].items()],
    }}

def thaw_aliases(aliases: dict) -> dict:
    """Inverse of freeze_aliases: the pair-list tables back to dicts, non-string keys intact."""
    cfg = aliases["config"]
    return {**aliases, "config": {
        **cfg,
        "param-value": {param: dict(pairs) for param, pairs in cfg["param-value"].items()},
        "universal-value": dict(cfg["universal-value"]),
    }}

def name_value(k: str, v, param_value: dict = CFG_PARAM_VALUE_ALIASES, universal: dict = CFG_UNIVERSAL_VALUE_ALIASES) -> str:
    """Override `k`'s value `v` as names spell it -- an arm / coord name's component (campaign_runner._alias_pair)
    and the axis labels of the arm's hpo2d tables (utils.report._render_hpo2d_tables), so the two always read alike:
    its `param-value` alias (per key), else the `universal-value` alias of a bool / null, else the value formatted
    (fmt_name_value), e.g. ('general.batch-size', 2048) -> '2k', ('lr.init', 2.0e-5) -> '2e-5', ('lr.init', 7.0e-6) ->
    '7.0e-6'. The tables default to the live ones; a campaign names its dirs, and labels its hpo2d tables, from
    its frozen copy."""
    if v in param_value.get(k, {}):
        v = param_value[k][v]
    # identity guard: dict lookup uses ==, and True == 1 / False == 0 would alias numeric values
    elif v is None or isinstance(v, bool):
        v = universal[v]
    return fmt_name_value(v)

def regime_path(dpath, regime_key: str, stem: str, suffix: str):
    """Where eval regime `regime_key`'s artifact file `stem` + `suffix` lives under `dpath`: native, the
    primary regime, at dpath/<stem><suffix>; every secondary regime under
    dpath/secondary/<stem>_REGIME<suffix>, REGIME the key (scores_joint-macro.json)."""
    if regime_key == "native":
        return dpath / f"{stem}{suffix}"
    return dpath / "secondary" / f"{stem}_{regime_key}{suffix}"

def field_kwargs(cfg_dict: dict) -> dict:
    """A config dict's top-level keys as dataclass field names. A config dict -- a yaml's contents, a trial's
    assembled config, config.json -- spells every key with dashes (n-trials-screen), which no Python attribute can
    carry: every config dataclass is built through here, and reads its fields with underscores in their place
    (cfg.n_trials_screen). Nested keys are dict keys either side and stay as the yaml spells them. A key with an
    underscore is no config key, and is refused rather than read as its dashed twin."""
    underscored = sorted(key for key in cfg_dict if "_" in key)
    if underscored:
        raise ValueError(f"config keys are spelled with dashes, not underscores: {underscored}")
    return {key.replace("-", "_"): value for key, value in cfg_dict.items()}

def yaml_keys(fields: dict) -> dict:
    """field_kwargs' way back: a config dataclass' field names (dataclasses.asdict's keys, a call's keyword
    arguments) as the keys a config dict spells them with (n_trials_screen -> n-trials-screen)."""
    return {name.replace("_", "-"): value for name, value in fields.items()}

def cfg_key(stem: str) -> str:
    """The cfg key a config file's contents live under: its config.file alias, else its stem."""
    return CFG_FILE_ALIASES.get(stem, stem)

def canonical_key_path(key_path: str) -> str:
    """A dot-path config key in its cfg-key spelling: a leading config file stem replaced by its cfg_key
    (hardware.mixed-prec -> hw.mixed-prec, optimizer.wd -> opt.wd), so a file's fields are addressable under
    either spelling while every consumer -- the dict walk, the alias / inert tables, arm and coord names,
    overrides.json -- sees one. Anything else passes through verbatim."""
    first, sep, rest = key_path.partition(".")
    return cfg_key(first) + sep + rest

def override_key(key: str, aliases: dict | None = None) -> str:
    """An override key of a campaign's / study's yaml (baseline-overrides, ablation-arms, hpo-coords) in its cfg-key
    spelling. The key may be written as a config.param alias, which stands for the param it names (Targ ->
    loss.loss1.targ); any other key is a dot-path (canonical_key_path). Resolved as the yaml is read, so everything
    downstream -- the dict walk, the names, overrides.json, the disjointness / inert checks -- sees the dot-path
    alone. `aliases`: the campaign's alias tables -- its FROZEN copy once it has launched, so a later aliases.yaml
    edit never changes what the keys of its yamls stand for, as with its arm / coord names
    (campaign_runner._alias_tables) -- else the live ones loaded at import. An alias two params share names
    neither, and is refused as a key."""
    param_aliases = CFG_PARAM_ALIASES if aliases is None else aliases["config"]["param"]
    params = [param for param, alias in param_aliases.items() if alias == key]
    if len(params) > 1:
        raise ValueError(f"override key '{key}' is the alias of {len(params)} params ({', '.join(params)}): write the param's own key")
    return canonical_key_path(params[0] if params else key)

def inject_snapshots(cfg_dict: dict, cfg_snapshot: dict) -> None:
    """Lay every sibling snapshot of a frozen campaign config onto a trial's config dict (`train` is
    the base config itself, not a sibling)."""
    for stem in ("hardware", "htargs"):  # the overridable ones, under their cfg key
        cfg_dict[cfg_key(stem)] = cfg_snapshot[stem]
    # study-global: no arm / coord sweeps them. dev.yaml lands under `dev-overrides`: it is the override
    # set operational.dev switches on, not a config section of its own
    cfg_dict["manifold-viz"] = cfg_snapshot["manifold_viz"]
    cfg_dict["model-specific"] = cfg_snapshot["model_specific"]
    cfg_dict["dataset-specific"] = cfg_snapshot["dataset_specific"]
    cfg_dict["reporting"] = cfg_snapshot["reporting"]
    cfg_dict["dev-overrides"] = cfg_snapshot["dev"]
    # the baseline overrides the snapshot was cut with (its campaign's, its study's): part of every section above
    # already, and carried along so that they are checked for inert ones with the arm's and the coord's
    # (get_config_train)
    cfg_dict["baseline-overrides"] = cfg_snapshot["baseline_overrides"]
    # the snapshot's live params, laid out as the trial's config is -- `train`'s at the root, a sibling's under the
    # key it is injected under above: the ones a coord's config.json is not held to (TrainConfig.live)
    live = cfg_snapshot["live"]
    cfg_dict["live"] = {**live.get("train", {}),
                        **{key: live[stem] for stem, key in (("hardware", "hw"), ("htargs", "ht"), ("manifold_viz", "manifold-viz"))
                           if stem in live}}


# OpenCLIP's default train preprocessor (open_clip.transform.AugmentationCfg: scale (0.9, 1.0), every
# photometric aug off); the config `general.aug-type: openclip` selects it (config/train/general.yaml). OpenAI published no
# training-aug config of its own -- only the inference transform, the CLIP paper giving a random square
# crop as the sole augmentation -- so these concrete values are OpenCLIP's
def _aug_cfg_openclip() -> dict:
    return {
        "rrcrop": {  # Random resized crop
            "scale-min": 0.9,  # Down-scale wrt area, scale randomly picked from [scale-min, 1.0]; OpenCLIP default: [0.9, 1.0]
        },
        "hflip": False,  # (True) Horizontal flip w/ 50% probability
        "cjit": {  # Color jitter
            "brightness": 0.0,
            "contrast": 0.0,
            "saturation": 0.0,
            "hue": 0.0,
            "prob": 0.0,
        },
        "sharpness": {  # (1.0, inf); Sharpness range = [1.0 / factor, factor]; =1.0 --> no change, <1.0 --> reduces sharpness, >1.0 --> increases sharpness
            "factor": 1.0, 
            "prob": 0.0
        },
        "gblur": {  # Gaussian blur
            "kernel-size": 1,  # [odd int]
            "sigma": {
                "min": 0.0, 
                "max": 1.0
            },
            "prob": 0.0,
        },
    }

def _aug_cfg_light() -> dict:
    return {
        "rrcrop": {
            "scale-min": 0.9,
        },
        "hflip": True,
        "cjit": {
            "brightness": 0.0,
            "contrast": 0.0,
            "saturation": 0.0,
            "hue": 0.0,
            "prob": 0.0,
        },
        "sharpness": {"factor": 1.0, "prob": 0.0},
        "gblur": {
            "kernel-size": 1,
            "sigma": {"min": 0.0, "max": 1.0},
            "prob": 0.0,
        },
    }

@dataclass
class TrainConfig:

    campaign: str
    study: str
    phase: str  # the study phase whose tree the trial writes to: 'screen' | 'refine' | 'trainval' (campaign_runner)
    arm: str
    coord: str
    seed: int | None
    dataset: str

    # the config files, each whole under its cfg key (config/harness/aliases.yaml's config.file alias, else its stem)
    general: dict  # general.yaml: {n-epochs, chain-floor, n-chkpts, batch-size, aug-type, img-norm, text-template} --
    # img-norm {base, dataset}, whose image normalization stats the model runs under: the base model's own, or the
    # dataset's over the partition trained on -> self.norm_stats; aug-type {openclip, light}, which augmentation
    # config the trial trains under -> self.aug_cfg
    split: dict  # split.yaml: {split, train-pt}
    model: dict  # model.yaml: {arch, dropout, freeze}
    operational: dict  # operational.yaml: {dev, kill-thresh, del-base-eval-cache, allow-commit-change} -- dev {true, false}, (true) lay
    # config/train/dev.yaml's overrides over the config and force the dev split; kill-thresh {null, (0.0, 1.0)}, the fraction of
    # the run at which a trial that has not beaten its base eval is killed; del-base-eval-cache {null, campaign, trial}, when the
    # campaign runner deletes base_eval_cache/; allow-commit-change {true, false}, whether the runners resume a campaign
    # under another commit than the one it runs at (campaign_runner._check_commit)
    opt: dict  # optimizer.yaml
    lr: dict  # lr_schedule.yaml
    loss: dict
    fosa: dict  # fosa.yaml, active under loss.bce.fosa
    ht: dict  # htargs.yaml

    reporting: dict  # reporting.yaml contents (get_config_train reads it live when not supplied)

    manifold_viz: dict | None = None  # manifold_viz.yaml contents; resolved from the yaml when not supplied
    idx_seed: int = 0  # index of this trial's seed within the study seed sweep
    idx_trial: int | None = None  # 1-based position of this trial in the study launch order
    n_trials_total: int | None = None  # total planned trials in the study matrix
    chkpt_stop: int | None = None  # trainval phase: stop training once this checkpoint index (0..n_chkpts, the pick's
    # refine-selected one) is reached instead of running to example_volume; the LR schedule keeps its full horizon.
    # Index 0 is the base eval (the pretrained model, a selection candidate like any other): the trial trains not at
    # all and delivers the base weights (train.py's _deliver_base_model)

    hw: dict = field(default_factory=dict)  # hardware.yaml contents; study trials freeze it into the baseline, otherwise loaded live (converted to HardwareConfig in __post_init__)
    live: dict = field(default_factory=dict)  # study trials: the params of this config that are LIVE -- the snapshot's `live` group, laid out as this config is (inject_snapshots) -- which may read differently from one trial of a coord to the next

    def __post_init__(self):

        # general.yaml's fields, under the names the checks below read them by
        n_epochs, n_chkpts, chain_floor, batch_size, img_norm, aug_type = (
            self.general[key] for key in ("n-epochs", "n-chkpts", "chain-floor", "batch-size", "img-norm", "aug-type"))

        if self.dataset not in ("cub", "leps"):
            raise ValueError(f"Unknown dataset: '{self.dataset}', must be one of {{cub, leps}}")

        if self.split["train-pt"] not in ("train", "trainval"):
            raise ValueError(f"Unknown split.train-pt: '{self.split['train-pt']}', must be one of {{train, trainval}}")

        split = load_split(self.dataset, self.split["split"])
        size_train = len(split.get_data(self.split["train-pt"]))

        if img_norm not in ("base", "dataset"):
            raise ValueError(f"Unknown general.img-norm: '{img_norm}', must be one of {{base, dataset}}")
        # dataset-wise image normalization: the trained-on partition's per-channel RGB {mean, std}, as split
        # generation computed them (models.VLMWrapper normalizes with these in place of the base model's own)
        if img_norm == "dataset":
            self.norm_stats = split.norm_stats[self.split["train-pt"]]

        # bool guard: True/False are ints; a null n_epochs / n_chkpts reaches here only when it skipped
        # dataset-specific resolution (get_config_train / apply_dataset_specific_defaults)
        if isinstance(n_epochs, bool) or not isinstance(n_epochs, int):
            raise ValueError(f"general.n-epochs must be an int, got {n_epochs!r}")
        if n_epochs <= 0:
            raise ValueError(f"general.n-epochs must be greater than 0, got {n_epochs}")
        if isinstance(n_chkpts, bool) or not isinstance(n_chkpts, int):
            raise ValueError(f"general.n-chkpts must be an int, got {n_chkpts!r}")

        if chain_floor is not None and chain_floor <= 0:
            raise ValueError(f"general.chain-floor must be greater than 0 or null, got {chain_floor}")
        # chain-shuffle: when the train set is smaller than chain_floor, each dataloader pass chains
        # this many full shuffled permutations of it (ChainShuffleDistributedSampler)
        if chain_floor is not None and size_train < chain_floor:
            self.chain_perms = math.ceil(chain_floor / size_train)  # E_chain_nom
        else:
            self.chain_perms = None
        examps_pass_nom = size_train * (self.chain_perms or 1)  # X_chain_nom
        if batch_size > examps_pass_nom:
            raise ValueError(
                f"general.batch-size {batch_size} exceeds epoch size {examps_pass_nom} "
                f"(train set size {size_train} x {self.chain_perms or 1} chained permutations)"
            )
        # examples a pass actually consumes, batch-aligned (X_chain): without chain-shuffle drop_last
        # discards the remainder; with chain-shuffle a pass is a window of one continuous permutation
        # stream, so the remainder isn't dropped -- it leads the next pass (ChainShuffleDistributedSampler)
        self.examps_per_pass = examps_pass_nom - examps_pass_nom % batch_size
        # epochs' worth of examples credited per pass: E_chain
        self.epochs_per_pass = math.ceil(self.examps_per_pass / size_train)
        # examples per credited epoch: without chain-shuffle an epoch is one batch-truncated pass
        # (dropped examples don't count toward duration, so n_epochs never bleeds into an extra pass);
        # with chain-shuffle epochs stay nominal train-set permutations
        self.examps_per_epoch = self.examps_per_pass if self.chain_perms is None else size_train
        # epochs specify duration; everything downstream still drives on examples
        self.example_volume = n_epochs * self.examps_per_epoch
        self.n_passes = math.ceil(self.example_volume / self.examps_per_pass)

        if n_chkpts <= 0:
            raise ValueError(f"general.n-chkpts must be greater than 0, got {n_chkpts}")
        # the mean-curve plots tick whole epochs, so the checkpoints must land on them: every epoch checkpointed
        # (n_chkpts a multiple of n_epochs) or every checkpoint on an epoch (n_epochs a multiple of n_chkpts)
        if n_chkpts % n_epochs and n_epochs % n_chkpts:
            raise ValueError(f"general.n-chkpts ({n_chkpts}) and general.n-epochs ({n_epochs}) must divide one another, got neither")
        if self.chkpt_stop is not None and not 0 <= self.chkpt_stop <= n_chkpts:
            raise ValueError(f"chkpt-stop must be a checkpoint index in 0..general.n-chkpts ({n_chkpts}), got {self.chkpt_stop}")
        # example interval between checkpoint/eval thresholds; example_volume is data-derived so it need
        # not divide evenly -- the trainer skips the last mid-train threshold and the final eval covers
        # it at example_volume
        self.chkpt_interval = self.example_volume // n_chkpts
        if self.chkpt_interval == 0:
            raise ValueError(f"general.n-chkpts ({n_chkpts}) exceeds example_volume ({self.example_volume})")

        for key, val in (
            ("lr.init", self.lr["init"]),
            ("opt.wd", self.opt["wd"]),
            ("loss.logits.scalars.lr-factor", self.loss["logits"]["scalars"]["lr-factor"]),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(
                    f"{key} must be numeric, got {val!r} -- note YAML parses scientific notation "
                    f"without a decimal point (e.g. 1e-6) as a string; write 1.0e-6"
                )

        for key, val in (
            ("opt.wd-excl.text-vocab", self.opt["wd-excl"]["text-vocab"]),
            ("opt.wd-excl.siglip.pooling-query", self.opt["wd-excl"]["siglip"]["pooling-query"]),
        ):
            if not isinstance(val, bool):
                raise ValueError(f"{key} must be a bool, got {val!r}")

        lr_warmup = self.lr["warmup"]
        if not 0.0 <= lr_warmup < 1.0:
            raise ValueError(
                f"lr.warmup must be a fraction of example_volume in [0.0, 1.0), got {lr_warmup}"
            )

        if self.reporting["plot-every"] not in ("trial", "chkpt"):
            raise ValueError(f"reporting.plot-every must be 'trial' or 'chkpt', got {self.reporting['plot-every']!r}")

        # native is always in play, so it carries no toggle; a typo here would otherwise drop a whole
        # eval regime from the study's artifacts without a word
        if set(self.reporting["eval"]) != set(EVAL_REGIMES) - {"native"}:
            raise ValueError(
                f"reporting.eval must toggle exactly {sorted(set(EVAL_REGIMES) - {'native'})} "
                f"(native is always in play), got {sorted(self.reporting['eval'])}"
            )

        del_base_eval_cache = self.operational["del-base-eval-cache"]
        if del_base_eval_cache not in (None, "campaign", "trial"):
            raise ValueError(f"operational.del-base-eval-cache must be null, 'campaign' or 'trial', got {del_base_eval_cache!r}")

        kill_thresh = self.operational["kill-thresh"]
        if kill_thresh is not None and not 0.0 < kill_thresh < 1.0:
            raise ValueError(f"operational.kill-thresh must be null or a fraction in (0.0, 1.0), got {kill_thresh!r}")

        if self.model["arch"]["siglip"]["vis-proj-head"] is None and self.model["dropout"]["siglip"]["proj-head"] > 0.0:
            raise ValueError(
                "model.dropout.siglip.proj-head > 0 requires model.arch.siglip.vis-proj-head to be 'linear' or 'mlp' "
                "(projection-head dropout needs a projection head)"
            )

        if self.ht["kernel"] not in ("bm", "laplace", "ou"):
            raise ValueError(f"Unknown ht.kernel: '{self.ht['kernel']}', must be one of {{bm, laplace, ou}}")

        htarg_beta = self.ht["exp"]["beta"]
        if isinstance(htarg_beta, bool) or not isinstance(htarg_beta, (int, float)) or htarg_beta <= 0:
            raise ValueError(f"ht.exp.beta must be a positive number, got {htarg_beta!r}")

        lambda_ = self.loss["blend"]["lambda"]
        if not 0.0 <= lambda_ <= 1.0:
            raise ValueError(f"loss.blend.lambda out of bounds: {lambda_}, must be between 0.0 and 1.0")
        # the live target specs: loss1 carries weight 1 - lambda, loss2 weight lambda (utils.loss.targ_specs)
        live_targs = [cfg_targ["targ"] for w, cfg_targ in ((1.0 - lambda_, self.loss["loss1"]), (lambda_, self.loss["loss2"])) if w != 0.0]

        if self.ht["shuffle"]:
            if not {"tax", "phylo"} & set(live_targs):
                raise ValueError(
                    "ht.shuffle=True requires a live tax or phylo target: "
                    "loss.loss1.targ 'tax' / 'phylo' under loss.blend.lambda != 1.0, or loss.loss2.targ 'tax' / 'phylo' under loss.blend.lambda != 0.0"
                )
            if self.seed is None:
                raise ValueError("ht.shuffle=True requires a non-null seed (the shuffle permutation is derived from it and must match across DDP ranks)")

        if self.loss["crit"] not in ("xnce", "bce", "bif-bce"):
            raise ValueError(f"Unknown loss.crit: '{self.loss['crit']}', must be one of {{xnce, bce, bif-bce}}")

        if self.loss["sim"] not in ("cos", "geo"):
            raise ValueError(f"Unknown loss.sim: '{self.loss['sim']}', must be one of {{cos, geo}}")

        for name, cfg_targ in (("loss.loss1", self.loss["loss1"]), ("loss.loss2", self.loss["loss2"])):
            if cfg_targ["targ"] not in ("sp", "mp", "tax", "phylo"):
                raise ValueError(f"Unknown {name}.targ: '{cfg_targ['targ']}', must be one of {{sp, mp, tax, phylo}}")

        # a blend of two identical target distributions is that distribution: lambda would do nothing. Under InfoNCE
        # the same targ type still blends two distributions when the specs' tsm differ
        if 0.0 < lambda_ < 1.0 and self.loss["loss1"]["targ"] == self.loss["loss2"]["targ"] and (
            self.loss["crit"] != "xnce" or self.loss["loss1"]["xnce"]["tsm"] == self.loss["loss2"]["xnce"]["tsm"]
        ):
            raise ValueError(
                f"loss.loss1 and loss.loss2 specify the same target distribution (targ '{self.loss['loss1']['targ']}') under loss.blend.lambda "
                f"{lambda_}: the blend is that target itself, so loss.blend.lambda is inert"
            )

        if self.loss["blend"]["type"] not in ("targ", "loss"):
            raise ValueError(f"Unknown loss.blend.type: '{self.loss['blend']['type']}', must be one of {{targ, loss}}")
        if not isinstance(self.loss["unitless"], bool):
            raise ValueError(f"loss.unitless must be a bool, got {self.loss['unitless']!r}")
        if not isinstance(self.loss["logits"]["scalars"]["shared"], bool):
            raise ValueError(f"loss.logits.scalars.shared must be a bool, got {self.loss['logits']['scalars']['shared']!r}")

        if self.loss["logits"]["bce"]["center"] not in (None, "sim", "grad-proj", "grad-proj2"):
            raise ValueError(f"Unknown loss.logits.bce.center: '{self.loss['logits']['bce']['center']}', must be one of {{null, sim, grad-proj, grad-proj2}}")

        fosa_on = self.loss["bce"]["fosa"]
        if not isinstance(fosa_on, bool):
            raise ValueError(f"loss.bce.fosa must be a bool, got {fosa_on!r}")

        bias_init = self.loss["logits"]["scalars"]["bce"]["bias"]["init"]
        if bias_init == "pos-prevalence":
            if self.loss["crit"] not in ("bce", "bif-bce"):
                raise ValueError(f"loss.logits.scalars.bce.bias.init: pos-prevalence requires a BCE-family crit (bce, bif-bce), got '{self.loss['crit']}'")
        elif bias_init is not None and (isinstance(bias_init, bool) or not isinstance(bias_init, (int, float))):
            raise ValueError(f"Unknown loss.logits.scalars.bce.bias.init: {bias_init!r}, must be one of {{null, pos-prevalence, [float]}}")

        # class-imbalance weighting: each method is on at a non-zero param, and at most one may be
        cls_imb = self.loss["wting"]["cls-imb"]
        if cls_imb["inv-freq-gamma"] != 0.0 and cls_imb["class-bal-beta"] != 0.0:
            raise ValueError(
                f"loss.wting.cls-imb.inv-freq-gamma ({cls_imb['inv-freq-gamma']}) and loss.wting.cls-imb.class-bal-beta "
                f"({cls_imb['class-bal-beta']}) are both non-zero: the class-imbalance methods are mutually exclusive, "
                "set the other's param to 0.0"
            )

        if fosa_on:
            fosa = self.fosa
            if _resolve_model_family(self.model["arch"]["model-type"]) != "siglip" or self.loss["crit"] != "bce" or self.loss["sim"] != "cos":
                raise ValueError("loss.bce.fosa requires a SigLIP model, loss.crit: bce and loss.sim: cos")
            if len(live_targs) != 1:
                raise ValueError("loss.bce.fosa requires one live target (loss.blend.lambda: 0 or 1)")
            if cls_imb_on(self.loss) or self.loss["wting"]["focal-gamma"] != 0.0 or self.loss["wting"]["bce"]["dsmr"]:
                raise ValueError("loss.bce.fosa does not support class-imbalance, focal or DSMR weighting")
            if self.loss["unitless"] or self.loss["logits"]["bce"]["center"] is not None:
                raise ValueError("loss.bce.fosa requires loss.unitless: false and loss.logits.bce.center: null")
            if bias_init == "pos-prevalence":
                raise ValueError("loss.bce.fosa uses memberships as mask positions, so bias.init: pos-prevalence does not apply")
            if fosa["sim-type"] not in ("dot", "cos", "wtd-cos", "mass-scaled", "rms-scaled"):
                raise ValueError(f"Unknown fosa.sim-type: {fosa['sim-type']!r}, must be one of "
                                 "{dot, cos, wtd-cos, mass-scaled, rms-scaled}")
            if fosa["loss-weighting"] not in (None, "mass", "rms"):
                raise ValueError(f"Unknown fosa.loss-weighting: {fosa['loss-weighting']!r}, must be one of {{null, mass, rms}}")
            if not isinstance(fosa["orth"], bool):
                raise ValueError(f"fosa.orth must be a bool, got {fosa['orth']!r}")
            for key in ("sharpness", "offset-root", "offset-tips"):
                value = fosa[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"fosa.{key} must be a finite number, got {value!r}")
            if fosa["sharpness"] <= 0:
                raise ValueError("fosa.sharpness must be positive")
            root, tips = fosa["offset-root"], fosa["offset-tips"]
            if root + tips >= 1:
                raise ValueError("fosa.offset-root and offset-tips must sum to less than 1")

        vicreg_var = self.loss["vicreg"]["var"]
        if isinstance(vicreg_var["lambda"], bool) or not isinstance(vicreg_var["lambda"], (int, float)) or not 0.0 <= vicreg_var["lambda"] < math.inf:
            raise ValueError(f"loss.vicreg.var.lambda must be a finite number >= 0.0, got {vicreg_var['lambda']!r}")
        if vicreg_var["lambda"] != 0.0 and (isinstance(vicreg_var["c"], bool) or not isinstance(vicreg_var["c"], (int, float)) or not 0.0 < vicreg_var["c"] <= 1.0):
            raise ValueError(f"loss.vicreg.var.c must be a fraction in (0.0, 1.0], got {vicreg_var['c']!r}")
        vicreg_decorr = self.loss["vicreg"]["decorr"]
        lambda_factor = vicreg_decorr["lambda-factor"]
        if isinstance(lambda_factor, bool) or not isinstance(lambda_factor, (int, float)) or not 0.0 <= lambda_factor < math.inf:
            raise ValueError(f"loss.vicreg.decorr.lambda-factor must be a finite number >= 0.0, got {lambda_factor!r}")
        if vicreg_var["lambda"] != 0.0 and lambda_factor != 0.0 and vicreg_decorr["type"] not in ("cov", "corr"):
            raise ValueError(f"Unknown loss.vicreg.decorr.type: {vicreg_decorr['type']!r}, must be one of {{cov, corr}}")

        block_resid = self.loss["xnce"]["block-res"]
        if block_resid not in (None, "alpha-res", "alpha-ires", "alpha-ures", "full-res", "full-ures"):
            raise ValueError(
                f"loss.xnce.block-res must be one of {{null, alpha-res, alpha-ires, alpha-ures, full-res, full-ures}}, got {block_resid!r}"
            )
        if block_resid is not None:
            # utils.loss.infonce_block_resid removes each loss term's residual from the plain cross-entropy's
            # gradient (the scale's alone, or the whole model's) where it is reliably known -- a two-level row's
            # closed form, a graded row's from the projection's verified active sets; a row left unresolved keeps
            # its ordinary gradient (utils.loss.infonce_train_resid): the terms must carry no weight the residual's derivation
            # doesn't account for. A target that never leaves the band (softmax-mapped under sm-scale pinned /
            # pinned1) is accepted: every row then reports feasible and nothing is applied, a control
            if self.loss["crit"] != "xnce":
                raise ValueError(f"loss.xnce.block-res requires loss.crit: xnce, got '{self.loss['crit']}'")
            if cls_imb_on(self.loss) or self.loss["wting"]["focal-gamma"] != 0.0:
                raise ValueError(
                    "loss.xnce.block-res is not implemented alongside class-imbalance weighting "
                    f"(loss.wting.cls-imb.inv-freq-gamma: {cls_imb['inv-freq-gamma']}, loss.wting.cls-imb.class-bal-beta: "
                    f"{cls_imb['class-bal-beta']}) or focal loss "
                    f"(loss.wting.focal-gamma: {self.loss['wting']['focal-gamma']}): the residual it removes is the "
                    "unweighted cross-entropy's"
                )

        # the augmentation config the `aug-type` switch selects: OpenCLIP's defaults, or the light preset
        if aug_type == "openclip":
            self.aug_cfg = _aug_cfg_openclip()
        elif aug_type == "light":
            self.aug_cfg = _aug_cfg_light()
        else:
            raise ValueError(f"Unknown general.aug-type: '{aug_type}', must be one of {{openclip, light}}")

        # an aug block whose prob is 0.0 is inert -> dropped from the working config; downstream keys off presence
        if self.aug_cfg["cjit"]["prob"] == 0.0:
            del self.aug_cfg["cjit"]
        if self.aug_cfg["sharpness"]["prob"] == 0.0:
            del self.aug_cfg["sharpness"]
        if self.aug_cfg["gblur"]["prob"] == 0.0:
            del self.aug_cfg["gblur"]

        # focal toggle: gamma 0.0 disables -> key dropped from the working config; downstream keys off presence
        if self.loss["wting"]["focal-gamma"] == 0.0:
            del self.loss["wting"]["focal-gamma"]

        self.hw = HardwareConfig(**field_kwargs(self.hw))
        self.use_img_cache = self.hw.use_img_cache
        self.n_workers, self.prefetch_factor, slurm_alloc = compute_dataloader_workers_prefetch(
            batch_size=batch_size,
            model_type=self.model["arch"]["model-type"],
            max_n_workers_gpu=self.hw.max_n_workers_gpu,
            prefetch_factor=self.hw.prefetch_factor,
        )
        self.n_gpus = slurm_alloc["n_gpus"]
        self.n_cpus = slurm_alloc["n_cpus"]
        self.ram = slurm_alloc["ram"]

        # FOSA uses its own square tile size. Other losses keep their row-block heights.
        # None selects the full BxB path for the active family.
        if fosa_on:
            crit_family = "fosa"
        else:
            crit_family = "xnce" if self.loss["crit"] == "xnce" else "bce"
        self.loss_chunk_size = self.hw.loss_chunk_size[crit_family]
        if self.loss_chunk_size is not None:
            if crit_family == "fosa" and self.loss_chunk_size >= batch_size:
                raise ValueError(
                    f"hardware.loss-chunk-size.fosa ({self.loss_chunk_size}) must be smaller than "
                    f"general.batch-size ({batch_size}) for square tiling. Use null for dense FOSA."
                )
            # center: sim needs the full-batch sim mean IN-GRAPH per tile; the tiled path recovers it
            # exactly only through the cos-sim mean factorization mean(sim) = mean(img) . mean(txt)
            # (see utils/loss.py) -- geo sims have no such closed form. BCE family only: InfoNCE never
            # reads loss.logits.bce
            if crit_family == "bce" and self.loss["logits"]["bce"]["center"] == "sim" and self.loss["sim"] != "cos":
                raise ValueError(
                    f"loss.logits.bce.center: sim requires loss.sim: cos under hardware.loss-chunk-size.bce "
                    f"(got loss.sim: {self.loss['sim']}): the tiled loss reproduces full-batch sim-centering "
                    f"exactly only via the cos mean factorization; use center: grad-proj/grad-proj2 or "
                    f"disable chunking"
                )
            world_size = max(1, self.n_gpus)  # one rank per GPU (torchrun --nproc-per-node=auto)
            if batch_size % (world_size * self.loss_chunk_size) != 0:
                raise ValueError(
                    f"general.batch-size ({batch_size}) must be an exact multiple of world_size ({world_size}) "
                    f"x hardware.loss-chunk-size.{crit_family} ({self.loss_chunk_size}): the chunked loss shards the "
                    f"BxB rows into equal per-rank bands of whole C-row blocks"
                )

        self.device = torch.device("cuda")

    @classmethod
    def has_field(cls, name_field):
        return name_field in cls.__dataclass_fields__


def cls_imb_on(loss: dict) -> bool:
    """Whether a `loss` config block weights for class imbalance: either method's param is non-zero
    (loss.wting.cls-imb.inv-freq-gamma / class-bal-beta; 0.0 disables a method)."""
    cls_imb = loss["wting"]["cls-imb"]
    return cls_imb["inv-freq-gamma"] != 0.0 or cls_imb["class-bal-beta"] != 0.0

def targ_dependent_loss(loss: dict) -> bool:
    """
    Whether anything sets a loss blend apart from the target blend (utils.loss.Criterion), given a `loss`
    config block: a loss factor that reads the term's own target -- without one the loss is affine in the
    target, so the two blends coincide in value and gradients (focal-gamma 0.0 is dropped from the
    working config) -- or separate logit scalars, each term then scored on its own logits. So: whether
    loss.blend.type is read at all, under two live targets.

    Shared by inert_params and the config.json metadata cleaning (utils.train.ArtifactManager
    .save_metadata_coord), which have to agree: the first decides whether a study may override
    loss.blend.type, the second whether the trial's recorded config keeps it. Each factor is gated on the
    criterion that reads it -- DSMR is BCE-only, targ-mass-neut bifurcated-only, block-res
    InfoNCE-only -- since a criterion's own toggle sets nothing apart where it is never read.
    """
    crit = loss["crit"]
    return (
        loss["unitless"] or "focal-gamma" in loss["wting"] or not loss["logits"]["scalars"]["shared"]
        or (crit != "xnce" and loss["wting"]["bce"]["dsmr"])
        or (crit == "bif-bce" and loss["bce"]["targ-mass-neut"])
        # the residual blocked per term is its own target's (utils.loss.infonce_block_resid), and p* is not
        # linear in the target: a loss blend blocks two residuals where its target blend blocks one
        or (crit == "xnce" and loss["xnce"]["block-res"] is not None)
    )

def inert_params(cfg: TrainConfig) -> dict[str, str]:
    """The params the effective config never reads -- the 'Inert iff' annotations of config/train/'s
    model.yaml, optimizer.yaml, loss.yaml, fosa.yaml and htargs.yaml -- as {dot-path prefix: the setting that makes it so};
    a prefix covers its whole subtree. A prefix two rules render inert keeps the first-listed reason."""
    is_siglip = "siglip" in cfg.model["arch"]["model-type"].lower()
    lambda_ = cfg.loss["blend"]["lambda"]
    crit = cfg.loss["crit"]
    # the live target specs: loss1 carries weight 1 - lambda, loss2 weight lambda (utils.loss.targ_specs)
    live_targs = [cfg_targ["targ"] for w, cfg_targ in ((1.0 - lambda_, cfg.loss["loss1"]), (lambda_, cfg.loss["loss2"])) if w != 0.0]
    targ_dep = targ_dependent_loss(cfg.loss)
    rules = [
        ("model.arch.clip", is_siglip, "model.arch.model-type is a SigLIP model"),
        ("model.arch.siglip", not is_siglip, "model.arch.model-type is a CLIP model"),
        ("model.dropout.siglip", not is_siglip, "model.arch.model-type is a CLIP model"),
        ("model.dropout.siglip.proj-head", cfg.model["arch"]["siglip"]["vis-proj-head"] is None, "model.arch.siglip.vis-proj-head is null"),
        ("opt.wd-excl", cfg.opt["wd"] == 0.0, "opt.wd is 0.0"),
        ("opt.wd-excl.siglip", not is_siglip, "model.arch.model-type is a CLIP model"),
        ("ht", not {"tax", "phylo"} & set(live_targs), "no live target is tax or phylo"),
        ("ht.exp", cfg.ht["kernel"] == "bm", "ht.kernel is bm"),
        ("loss.loss1", lambda_ == 1.0, "loss.blend.lambda is 1.0"),
        ("loss.loss2", lambda_ == 0.0, "loss.blend.lambda is 0.0"),
        ("loss.blend.type", lambda_ in (0.0, 1.0), f"loss.blend.lambda is {lambda_} (a lone target)"),
        ("loss.blend.type", not targ_dep,
         "no target-dependent loss factor is live (loss.unitless, focal, DSMR, targ-mass-neut, block-res) on "
         "shared logit scalars: the blend types coincide"),
        ("loss.logits.scalars.shared", lambda_ in (0.0, 1.0), f"loss.blend.lambda is {lambda_} (a lone target)"),
        ("loss.logits.scalars.shared", cfg.loss["blend"]["type"] == "targ", "loss.blend.type is targ (one loss on one set of logits)"),
        ("loss.xnce", crit != "xnce", f"loss.crit is {crit}"),
        ("loss.bce", crit == "xnce", "loss.crit is xnce"),
        ("loss.bce.fosa", crit != "bce", f"loss.crit is {crit}"),
        ("loss.bce.fosa", not is_siglip, "model.arch.model-type is a CLIP model"),
        ("fosa", not cfg.loss["bce"]["fosa"], "loss.bce.fosa is false"),
        ("loss.bce.targ-mass-neut", crit != "bif-bce", f"loss.crit is {crit}"),
        ("loss.bce.targ-mass-neut", all(targ == "sp" for targ in live_targs), "every live target is sp (row mass already 1)"),
        ("loss.wting.bce", crit == "xnce", "loss.crit is xnce"),
        ("loss.wting.cls-imb.norm", not cls_imb_on(cfg.loss),
         "loss.wting.cls-imb.inv-freq-gamma and loss.wting.cls-imb.class-bal-beta are both 0.0"),
        ("loss.wting.cls-imb.norm", cfg.loss["unitless"], "loss.unitless is true (its rescale cancels the per-batch normalizer)"),
        ("loss.logits.bce", crit == "xnce", "loss.crit is xnce (sigmoid/BCE-path logit params)"),
        ("loss.logits.scalars.bce", crit == "xnce", "loss.crit is xnce (sigmoid/BCE-path logit params)"),
        # CLIP + bias.init null: logit_bias is a fixed 0.0 buffer (models.py), never learnable
        ("loss.logits.scalars.bce.bias.freeze", not is_siglip and cfg.loss["logits"]["scalars"]["bce"]["bias"]["init"] is None,
         "the CLIP logit bias is a fixed 0.0 buffer under loss.logits.scalars.bce.bias.init: null"),
        ("loss.vicreg.var.c", cfg.loss["vicreg"]["var"]["lambda"] == 0.0, "loss.vicreg.var.lambda is 0.0"),
        # lambda_decorr = var.lambda * decorr.lambda-factor: the variance penalty's switch is the decorrelation penalty's too
        ("loss.vicreg.decorr", cfg.loss["vicreg"]["var"]["lambda"] == 0.0, "loss.vicreg.var.lambda is 0.0"),
        ("loss.vicreg.decorr.type", cfg.loss["vicreg"]["decorr"]["lambda-factor"] == 0.0, "loss.vicreg.decorr.lambda-factor is 0.0"),
    ]
    for key in ("loss1", "loss2"):
        cfg_targ = cfg.loss[key]
        rules += [
            (f"loss.{key}.xnce", crit != "xnce", f"loss.crit is {crit}"),
            (f"loss.{key}.xnce.tsm.sm-scale", cfg_targ["xnce"]["tsm"]["type"] == "linear",
             f"loss.{key}.xnce.tsm.type is linear"),
        ]

    inert = {}
    for prefix, cond, reason in rules:
        if cond:
            inert.setdefault(prefix, reason)
    return inert

def _check_overrides_live(cfg: TrainConfig, overrides: dict) -> None:
    """Refuse overrides (dot-path keys) of params the effective config renders inert -- an arm's or a coord's, which
    would advertise a setting the trial never reads, and a baseline override (the campaign's, the study's) alike:
    whatever its value, one equal to the value it replaces included. Only the params inert_params has a rule for
    can be inert: an override of any other config file's (hardware, reporting, manifold-viz, ...) always passes.
    Each hit is reported with its outermost cause (the shortest covering inert_params prefix). Keys are matched in
    their cfg-key spelling (canonical_key_path), as apply_overrides applies them."""
    inert = inert_params(cfg)
    hits = {}
    for key in overrides:
        key_c = canonical_key_path(key)
        covering = [prefix for prefix in inert if key_c == prefix or key_c.startswith(prefix + ".")]
        if covering:
            hits[key] = inert[min(covering, key=len)]
    if hits:
        raise ValueError(
            "inert override(s), never read under this config: "
            + "; ".join(f"{key} ({reason})" for key, reason in hits.items())
        )

def apply_dev_overrides(cfg_dict: dict, dev_config: dict | None = None) -> dict:
    """With operational.yaml's `dev` on, lays config/train/dev.yaml over the config -- its keys are dot-paths
    into this config (e.g. lr.warmup) -- and forces the dev split. Inert with `dev` off."""
    if not cfg_dict["operational"]["dev"]:
        return dict(cfg_dict)
    if dev_config is None:  # load live when no snapshot supplied; study trials pass the frozen snapshot
        dev_config = load_dev_config_dict()
    cfg_dict = apply_overrides(cfg_dict, dev_config)
    cfg_dict["split"]["split"] = "dev"  # forced after the overrides: a dev run always uses the dev split
    return cfg_dict

def _field_path(cfg_dict: dict, key_path: str, what: str = "override key") -> list[str]:
    """The declared config field a dot-path addresses, as the keys that lead to it from `cfg_dict`.

    Every segment must already be declared: overrides replace declared fields, never create them.
    A typo'd or stale key (a renamed param still swept in a study's `ablation-arms` / `hpo-coords`)
    would otherwise land silently in a field nothing reads, and the study runs the baseline value
    under an arm / coord name advertising the override. The path is walked in its cfg-key spelling
    (canonical_key_path), so a sibling file's fields are reachable under its stem or its alias alike.
    A field's own name may hold dots -- model_specific.yaml's and dev.yaml's keys are dot-paths themselves, so
    model_specific.clip.opt.wd names the field `opt.wd` under `clip` -- so each step takes the longest run of
    segments that names a declared field. `what`: what the dot-path is, for the error (a live param's:
    live_group).
    """
    keys = [key for key in canonical_key_path(key_path).split(".") if key]
    if not keys:
        raise ValueError(f"Invalid dot-style {what}: '{key_path}'")

    path, cursor, depth = [], cfg_dict, 0
    while depth < len(keys):
        ends = [end for end in range(len(keys), depth, -1)
                if isinstance(cursor, dict) and ".".join(keys[depth:end]) in cursor]
        if not ends:
            raise ValueError(
                f"Unknown {what} '{key_path}': '{'.'.join(keys[:depth + 1])}' is not a config field."
            )
        key, depth = ".".join(keys[depth:ends[0]]), ends[0]
        path.append(key)
        cursor = cursor[key]
    return path

def _set_by_dot_path(cfg_dict: dict, key_path: str, value) -> None:
    """Overwrite an existing config field addressed by dot-path (_field_path: every segment must already be
    declared)."""
    *parents, key = _field_path(cfg_dict, key_path)
    cursor = cfg_dict
    for parent in parents:
        cursor = cursor[parent]
    cursor[key] = deepcopy(value)

def apply_overrides(cfg_dict: dict, overrides: dict | None) -> dict:
    if not overrides:
        return deepcopy(cfg_dict)

    merged = deepcopy(cfg_dict)
    for key_path, value in overrides.items():
        _set_by_dot_path(merged, key_path, value)

    return merged

def apply_baseline_overrides(cfg_snapshot: dict, overrides: dict) -> dict:
    """A frozen config snapshot with a `baseline-overrides` set laid over it: a campaign's
    (config/campaigns/CAMP/_baseline_overrides.yaml) over the config files' values, a study's over its campaign's
    snapshot. The keys are dot-paths, addressed as an arm's or a coord's are, and reach every config file the
    snapshot holds, each under its stem or its config.file alias (general.batch-size, model.arch.model-type,
    hw.mixed-prec, reporting.eval.joint, manifold_viz.n-seeds, dataset_specific.cub.general.n-epochs,
    model_specific.clip.opt.wd, dev.general.n-epochs) -- each set in the section it addresses (_set_by_dot_path: a key
    that addresses no declared field raises). The set goes on record under `baseline_overrides`, over what the
    snapshot records already (a study's over its campaign's), so every trial built from the snapshot is checked
    for inert ones (inject_snapshots, get_config_train).
    dev.yaml's overrides are then folded into `train` afresh: every trial's config has them laid over it
    (get_config_train), so with `operational.dev` on they hold against a baseline override here as there. They
    can't be folded out again, so a set that switches `operational.dev` off over a snapshot that has it on is
    refused.
    A LIVE param (the snapshot's `live` group: live_group) is no baseline override's to set -- it is whatever its
    config file reads at each trial's launch, for every campaign alike -- so a key that addresses one is refused;
    and the live params leave here as they came, dev.yaml's overrides not folded into them."""
    cfg_snapshot = deepcopy(cfg_snapshot)
    dev_folded = cfg_snapshot["train"]["operational"]["dev"]
    siblings = {cfg_key(stem): stem for stem in cfg_snapshot if stem not in ("train", "baseline_overrides", "live")}
    cfg_dict = {**cfg_snapshot["train"], **{key: cfg_snapshot[stem] for key, stem in siblings.items()}}
    for key_path, value in overrides.items():
        if _in_live(cfg_snapshot["live"], _snapshot_path(cfg_snapshot, key_path)):
            raise ValueError(f"baseline override '{key_path}' sets a live param (config/harness/live.yaml): a live param "
                             f"is read off its config file at every trial's launch, and takes no baseline override")
        _set_by_dot_path(cfg_dict, key_path, value)
    for key, stem in siblings.items():
        cfg_snapshot[stem] = cfg_dict.pop(key)
    if dev_folded and not cfg_dict["operational"]["dev"]:
        raise ValueError("operational.dev can't be switched off by a baseline override: dev.yaml's overrides are "
                         "already folded into the config it is laid over")
    cfg_snapshot["train"] = apply_dev_overrides(cfg_dict, cfg_snapshot["dev"])
    cfg_snapshot["baseline_overrides"] = {**cfg_snapshot["baseline_overrides"], **overrides}
    _lay(cfg_snapshot, cfg_snapshot["live"])
    return cfg_snapshot


# ---- frozen / live: the two groups of a config snapshot ----
#
# A campaign's config snapshot (artifacts/CAMP/camp_baseline_config.json; a study's, study_baseline_config.json, is
# cut from it) holds every config param in ONE of two groups, each nested as the snapshot's sections are
# ({train, hardware, manifold_viz, ...}: campaign_runner._load_or_build_campaign_config):
#
#     {"frozen": {"train": {...}, "hardware": {...}, ..., "aliases": {...}, "baseline_overrides": {...}},
#      "live":   {"train": {"operational": {"allow-commit-change": false}}}}
#
# frozen: fixed at the campaign's first launch -- an edit of the config files never reaches it. live: the params
# config/harness/live.yaml listed at that launch (load_live_params) -- re-read off the config files before every
# trial (campaign_runner._refresh_live), the group on disk rewritten whenever one reads differently, so the file
# always shows the config in force. Which params are live is itself fixed at the campaign's first launch: the
# snapshot's own split, param by param (a listed section: every param it then held), is the campaign's, whatever
# live.yaml reads later.
# In memory a snapshot is ONE config -- the sections whole, live params in their places -- with the live group kept
# beside them under `live` (load_snapshot); split_snapshot is its form on disk.

def load_live_params() -> list[str]:
    """config/harness/live.yaml's `live` list (a blank list parses to None -> []): the params a campaign launched
    now reads live, as dot-paths written the way an override key is."""
    with open(paths["config"] / "harness" / "live.yaml") as f:
        return yaml.safe_load(f)["live"] or []

def _snapshot_path(cfg_snapshot: dict, key_path: str, what: str = "override key") -> list[str]:
    """Where the config field a dot-path addresses sits in a snapshot: the keys that lead to it, its section's stem
    first -- `train` for a field of the training config's files, a sibling section for one addressed under that
    section's cfg key (_field_path)."""
    siblings = {cfg_key(stem): stem for stem in cfg_snapshot if stem not in ("train", "baseline_overrides", "live")}
    path = _field_path({**cfg_snapshot["train"], **{key: cfg_snapshot[stem] for key, stem in siblings.items()}}, key_path, what)
    return ["train", *path] if path[0] in cfg_snapshot["train"] else [siblings[path[0]], *path[1:]]

def live_group(sections: dict, live_params: list[str]) -> dict:
    """The `live` group of a snapshot built from `sections` -- the config files as read, each whole under its stem:
    the params `live_params` names (load_live_params), each with its value there, nested as the sections are. A
    dot-path that names a section rather than a param stands for every param under it."""
    group = {}
    for key_path in live_params:
        *parents, key = _snapshot_path(sections, key_path, "live param")
        cursor, section = group, sections
        for parent in parents:
            cursor, section = cursor.setdefault(parent, {}), section[parent]
        cursor[key] = deepcopy(section[key])
    return group

def _in_live(live: dict, path: list[str]) -> bool:
    """Whether the snapshot position `path` (_snapshot_path) is a live param, lies under one or holds one."""
    for key in path:
        if key not in live:
            return False
        live = live[key]
        if not (isinstance(live, dict) and live):
            return True
    return True

def _pick(tree: dict, shape: dict) -> dict:
    """`tree`'s values at the positions `shape` -- a live group -- holds a param at."""
    return {key: _pick(tree[key], sub) if isinstance(sub, dict) and sub else deepcopy(tree[key])
            for key, sub in shape.items()}

def _lay(tree: dict, group: dict) -> None:
    """Put a live group's params in their places in `tree`, in place."""
    for key, sub in group.items():
        if isinstance(sub, dict) and sub:
            if not isinstance(tree.get(key), dict):
                tree[key] = {}
            _lay(tree[key], sub)
        else:
            tree[key] = deepcopy(sub)

def without_live(tree: dict, live: dict) -> dict:
    """A copy of `tree` less the params the live group `live` holds (those of them `tree` has)."""
    tree = deepcopy(tree)
    def drop(tree, shape):
        for key, sub in shape.items():
            if key in tree:
                if isinstance(sub, dict) and sub and isinstance(tree[key], dict):
                    drop(tree[key], sub)
                else:
                    del tree[key]
    drop(tree, live)
    return tree

def split_snapshot(cfg_snapshot: dict) -> dict:
    """A config snapshot as it is held on disk: {frozen: its sections less the live params, live: its live group}."""
    live = cfg_snapshot["live"]
    return {"frozen": without_live({stem: section for stem, section in cfg_snapshot.items() if stem != "live"}, live),
            "live": live}

def load_snapshot(fpath) -> dict:
    """A config snapshot off disk (a campaign's camp_baseline_config.json, a study's study_baseline_config.json) as
    ONE config: its frozen group with its live group's params back in their places -- as they were last re-read
    (campaign_runner._refresh_live): the config in force -- and the live group itself under `live`. The alias
    tables are as on disk (thaw_aliases)."""
    on_disk = load_json(fpath)
    cfg_snapshot = on_disk["frozen"]
    _lay(cfg_snapshot, on_disk["live"])
    return {**cfg_snapshot, "live": on_disk["live"]}

def reread_live(cfg_snapshot: dict, sections: dict) -> dict | None:
    """`cfg_snapshot` with its live params as `sections` -- the config files holding them, as they read now -- have
    them: a new snapshot, or None when none of them reads differently. A live param its file no longer declares
    raises (KeyError)."""
    live = _pick(sections, cfg_snapshot["live"])
    if live == cfg_snapshot["live"]:
        return None
    cfg_snapshot = deepcopy(cfg_snapshot)
    _lay(cfg_snapshot, live)
    cfg_snapshot["live"] = live
    return cfg_snapshot

def load_train_config_dict() -> dict:
    """The base training config, assembled from config/train/ and config/harness/. Its shape is what every
    dot-path override addresses: every file lands whole under its cfg key (its config/harness/aliases.yaml
    config.file alias, else its stem) -- general.yaml under `general`, split.yaml
    under `split`, model.yaml under `model`, operational.yaml under `operational`, optimizer.yaml and
    lr_schedule.yaml under their aliases `opt` and `lr`, fosa.yaml under `fosa`, loss.yaml under `loss` (its per-target `loss1` /
    `loss2` blocks included, so they are addressed as loss.loss1.* / loss.loss2.*)."""
    def _load(fpath):
        with open(fpath) as f:
            return yaml.safe_load(f)

    dpath, dpath_harness = paths["config"] / "train", paths["config"] / "harness"
    return {cfg_key(fpath.stem): _load(fpath)
            for fpath in (dpath / "general.yaml", dpath_harness / "split.yaml", dpath / "model.yaml",
                          dpath_harness / "operational.yaml", dpath / "optimizer.yaml", dpath / "lr_schedule.yaml",
                          dpath / "loss.yaml", dpath / "fosa.yaml")}

def load_reporting_config_dict() -> dict:
    with open(paths["config"] / "harness" / "reporting.yaml") as f:
        return yaml.safe_load(f)

def load_dev_config_dict() -> dict:
    with open(paths["config"] / "train" / "dev.yaml") as f:
        return yaml.safe_load(f)

def load_htargs_config_dict() -> dict:
    with open(paths["config"] / "train" / "htargs.yaml") as f:
        return yaml.safe_load(f)

def load_model_specific_config_dict() -> dict:
    with open(paths["config"] / "train" / "model_specific.yaml") as f:
        return yaml.safe_load(f)

def _resolve_model_family(model_type: str) -> str:
    model_type_lower = model_type.lower()
    if "siglip" in model_type_lower:
        return "siglip"
    if "clip" in model_type_lower:
        return "clip"
    raise ValueError(
        f"Could not resolve model family for model-type '{model_type}'. "
        "Expected a CLIP or SigLIP model type."
    )

def _get_by_dot_path(cfg_dict: dict, key_path: str):
    """Read an existing config field addressed by dot-path. Every segment must already be declared --
    the same contract as _set_by_dot_path, so a stale key in a defaults file fails loudly."""
    keys = canonical_key_path(key_path).split(".")
    cursor = cfg_dict
    for depth, key in enumerate(keys):
        if not isinstance(cursor, dict) or key not in cursor:
            raise ValueError(
                f"Unknown config key '{key_path}': '{'.'.join(keys[:depth + 1])}' is not a config field."
            )
        cursor = cursor[key]
    return cursor

def apply_model_specific_defaults(cfg_dict: dict, model_specific_config: dict | None = None) -> dict:
    """Fills the params config/train/model_specific.yaml declares for the trial's model family
    (clip / siglip), each ONLY if null. Its keys are dot-paths into this config (opt.wd, loss.crit, ...),
    so a value set in the config proper wins and a family default only ever fills a hole."""
    cfg_out = deepcopy(cfg_dict)
    family = _resolve_model_family(cfg_out["model"]["arch"]["model-type"])
    if model_specific_config is None:  # load live when no snapshot supplied; study trials pass the frozen snapshot
        model_specific_config = load_model_specific_config_dict()
    family_defaults = model_specific_config.get(family)
    if not isinstance(family_defaults, dict):
        raise ValueError(f"Missing model hyperparameter defaults for family '{family}'.")

    for key_path, value in family_defaults.items():
        if _get_by_dot_path(cfg_out, key_path) is None:
            _set_by_dot_path(cfg_out, key_path, value)
    return cfg_out

def load_dataset_specific_config_dict() -> dict:
    with open(paths["config"] / "train" / "dataset_specific.yaml") as f:
        return yaml.safe_load(f)

def apply_dataset_specific_defaults(cfg_dict: dict, dataset_specific_config: dict | None = None) -> dict:
    """Fills general.n-epochs / general.n-chkpts, each only if null, from the trial's dataset entry in
    config/train/dataset_specific.yaml, whose keys are dot-paths into this config as model_specific.yaml's are."""
    cfg_out = deepcopy(cfg_dict)
    keys = [key for key in ("general.n-epochs", "general.n-chkpts") if _get_by_dot_path(cfg_out, key) is None]
    if not keys:
        return cfg_out
    if dataset_specific_config is None:  # load live when no snapshot supplied; study trials pass the frozen snapshot
        dataset_specific_config = load_dataset_specific_config_dict()
    for key in keys:
        _set_by_dot_path(cfg_out, key, dataset_specific_config[cfg_out["dataset"]][key])
    return cfg_out

def get_config_train(cfg_dict: dict) -> TrainConfig:
    overrides = cfg_dict.pop("_overrides", None)  # study trials: the merged arm + coord overrides
    baseline_overrides = cfg_dict.pop("baseline-overrides", {})  # study trials: the campaign's + the study's, already part of the config (inject_snapshots)
    model_specific = cfg_dict.pop("model-specific", None)  # study trials inject the frozen snapshot; otherwise read live
    dataset_specific = cfg_dict.pop("dataset-specific", None)  # ditto
    dev_overrides = cfg_dict.pop("dev-overrides", None)  # ditto (config/train/dev.yaml, read only when `dev` is on)
    cfg_dict = apply_dev_overrides(cfg_dict, dev_overrides)
    cfg_dict = apply_model_specific_defaults(cfg_dict, model_specific)
    cfg_dict = apply_dataset_specific_defaults(cfg_dict, dataset_specific)
    # ht is a swept dimension (ht.* dot-paths in ablation-arms / hpo-coords), so it has to be in place
    # BEFORE the overrides land on it; study trials inject the frozen snapshot, otherwise load live
    cfg_dict.setdefault("ht", load_htargs_config_dict())
    if overrides is not None:
        cfg_dict = apply_overrides(cfg_dict, overrides)
    # study trials freeze these into the baseline and inject them per trial; otherwise load live
    cfg_dict.setdefault("hw", load_hardware_config_dict())
    cfg_dict.setdefault("reporting", load_reporting_config_dict())
    cfg = TrainConfig(**field_kwargs(cfg_dict))
    if overrides is not None:
        _check_overrides_live(cfg, {**baseline_overrides, **overrides})  # all four levels, against the config they add up to
    # study trials inject the frozen snapshot; otherwise load live. Either way it goes through
    # ManifoldVizConfig so the injected dict is validated too (not just the live yaml).
    cfg_manifold_viz = cfg.manifold_viz if cfg.manifold_viz is not None else load_manifold_viz_config_dict()
    cfg.manifold_viz = yaml_keys(asdict(ManifoldVizConfig(**field_kwargs(cfg_manifold_viz))))
    return cfg


@dataclass
class HardwareConfig:

    mixed_prec: bool  # bf16 autocast mixed precision for training and validation (bf16 needs no GradScaler)
    act_chkpt: bool
    loss_chunk_size: dict  # bce / xnce row height or fosa square side length. None selects dense loss.
    cudnn_benchmark: bool  # torch.backends.cudnn.benchmark
    prefetch_factor: int
    max_n_workers_gpu: int | None
    pin_memory: bool  # dataloader pinned host RAM for faster host -> GPU copies
    persistent_workers: dict  # {train: bool, eval: bool}; keep dataloader workers alive across epochs
    dataloader_timeout: int  # seconds a batch fetch may block before the DataLoader raises (0 = wait forever); a stuck fetch then crashes the trial -- retried from checkpoint -- instead of idling the GPUs until the cluster watchdog kills the job
    use_img_cache: bool  # read images from the prebuilt pack (tools/build_img_cache.py), staged to node-local scratch, instead of per-example files on the shared FS
    eval: dict  # {map-chunk-size: {img2img, cross-modal}, tsne-chunk-log2: int} -- mAP sim-matrix chunking + t-SNE GPU-buffer tiling (buffer = 2^X fp32)
    ram_poll_interval: float  # seconds between cgroup RAM polls by the peak-RAM tracker (utils/hardware.py)
    pg_timeout: int  # NCCL PG watchdog timeout in seconds; passed to setup_ddp
    max_retries: int  # campaign runner: consecutive no-progress trial retries before giving up
    hpg: dict  # HiPerGator's section: {allow-mixed-gpus} -- whether the runners resume a campaign on another GPU type or count than it has run on (campaign_runner._check_gpus)
    pace: dict  # PACE ICE's section: likewise

    def __post_init__(self):
        for crit_family in ("bce", "xnce", "fosa"):
            c = self.loss_chunk_size[crit_family]
            if c is not None and not (type(c) is int and c > 0 and (c & (c - 1)) == 0):
                raise ValueError(f"hardware.loss-chunk-size.{crit_family} must be null or a positive power of 2; got {c!r}")


# config/harness/hardware.yaml's per-cluster sections, by cluster (utils.paths.cluster)
CLUSTER_SECTIONS = {"ice-slurm": "pace", "hipergator": "hpg"}

def load_hardware_config_dict() -> dict:
    """config/harness/hardware.yaml, less the job chain's settings (each cluster section's `job-chain`): those are a
    chain's, read by its workers (utils.job_chain.config.load_pool_config), and no part of a campaign's config."""
    with open(paths["config"] / "harness" / "hardware.yaml") as f:
        hardware = yaml.safe_load(f)
    for section in CLUSTER_SECTIONS.values():
        del hardware[section]["job-chain"]
    return hardware

def get_config_hardware():
    return HardwareConfig(**field_kwargs(load_hardware_config_dict()))


# per-dataset manifold-viz scatter marker size (leps has many points -> smaller markers)
DATASET2MARKER_SIZE = {
    "cub": 7,
    "leps": 1,
}


@dataclass
class ManifoldVizConfig:
    """manifold_viz.yaml contents -- the whole manifold-viz subsystem: which trials run it (the
    n-seeds/n-seeds-offset seed window), which evals' raw embeddings outlive the post-trial render
    (store_cache), which panel groups are emitted and for which evals (stills), the per-method params, and
    colors."""

    n_seeds: int
    n_seeds_offset: int
    store_cache: str | None  # {all, best, None}
    gif: dict
    bg_color: str | None
    plot_2panel: bool
    plot_7panel: bool
    plot_6panel: bool
    stills: str
    
    tsne: dict = field(default_factory=dict)
    umap: dict = field(default_factory=dict)
    orient: dict = field(default_factory=dict)
    color: dict = field(default_factory=dict)

    def __post_init__(self):
        # window of seeds (per arm/coord/dataset group) that get manifold viz: idx_seed in
        # [n_seeds_offset, n_seeds_offset + n_seeds). n_seeds 0 disables the subsystem; a window past the
        # end of the study's seed sweep is legal and simply selects nothing (see train.py's gate).
        if self.n_seeds < 0:
            raise ValueError(f"n-seeds must be >= 0, got {self.n_seeds}")

        if self.n_seeds_offset < 0:
            raise ValueError(f"n-seeds-offset must be >= 0, got {self.n_seeds_offset}")

        if self.store_cache not in ("all", "best", None):
            raise ValueError(f"store-cache must be 'all', 'best' or null, got {self.store_cache!r}")

        if self.stills not in ("all", "marked"):
            raise ValueError(f"stills must be 'all' or 'marked', got {self.stills!r}")

        if self.umap["n-neighbors"] < 2:
            raise ValueError(f"umap.n-neighbors must be >= 2, got {self.umap['n-neighbors']}")

        if not 0.0 <= self.umap["min-dist"] < 1.0:
            raise ValueError(f"umap.min-dist must be in [0.0, 1.0), got {self.umap['min-dist']}")

        if not 0.0 < self.orient["ema-tau"] <= 1.0:
            raise ValueError(f"orient.ema-tau must be in (0.0, 1.0], got {self.orient['ema-tau']}")


def load_manifold_viz_config_dict() -> dict:
    """config/harness/manifold_viz.yaml as it reads now -- the whole ManifoldVizConfig, what is computed and cached
    and how it is drawn alike. Frozen with the campaign: a study's trials and renders read it off the study's
    snapshot, and only a re-render by hand (tools.regen_manifold_viz without `snapshot`) reads the live file."""
    with open(paths["config"] / "harness" / "manifold_viz.yaml") as f:
        return yaml.safe_load(f)

@dataclass
class StatsConfig:
    """stats.yaml contents -- study stats-artifact rendering settings (stats tables + metrics workbooks).
    Render-time only: read live at each render (trial completion / tools.regen_stats), never frozen
    into campaign baselines, so edits apply to the next re-render of any study."""

    spread_type: str  # {std, ste}
    bold_high: bool
    ordered: bool
    heatmap: bool  # (True) shade score cells by value over a fixed 0 -> 100 range
    supp_scores: dict  # {primitive: bool, n-shot: bool}; supplemental score columns appended right of the composite columns
    overrides: bool  # (True) append the "Arm Overrides" / "Coord Overrides" config tables to each xlsx sheet
    dpi: int  # raster resolution of every stats png (chkpt_means, the score / convergence / logit-scale tables and plots, the coord strips, the logit-scale convergence plots)

    def __post_init__(self):

        if self.spread_type not in ("std", "ste"):
            raise ValueError(f"Unknown stats spread-type: '{self.spread_type}', must be one of {{std, ste}}")

        if set(self.supp_scores) != {"primitive", "n-shot"}:
            raise ValueError(f"stats supp-scores must have exactly the keys {{primitive, n-shot}}, got {sorted(self.supp_scores)}")


def load_stats_config_dict() -> dict:
    with open(paths["config"] / "render" / "stats.yaml") as f:
        return yaml.safe_load(f)

def get_config_stats():
    return StatsConfig(**field_kwargs(load_stats_config_dict()))


def load_learning_curves_config_dict() -> dict:
    """learning_curves.yaml contents -- the trial learning-curve figures' render settings (report.plot_metrics). Render-time
    only, like stats.yaml: read live at each render (trial checkpoints / tools.regen_learning_curves), never frozen."""
    with open(paths["config"] / "render" / "learning_curves.yaml") as f:
        return yaml.safe_load(f)


def load_strat_dist_config_dict() -> dict:
    """strat_dist.yaml contents -- the split figures' render settings, per dataset
    (preprocessing.common.split_gen.generate_figures). Read live at each render: split generation and
    tools.regen_split_figs."""
    with open(paths["config"] / "render" / "strat_dist.yaml") as f:
        return yaml.safe_load(f)


def load_zip_config_dict() -> dict:
    with open(paths["config"] / "render" / "zip.yaml") as f:
        return yaml.safe_load(f)


CAMP_BASELINE_OVERRIDES_FNAME = "_baseline_overrides.yaml"  # under config/campaigns/CAMP/: the campaign's own, not a study

def parse_baseline_overrides(entries: list, aliases: dict | None = None) -> dict:
    """A `baseline-overrides` list -- a study yaml's, or its campaign's (load_camp_baseline_overrides) -- as the
    {key: value} mapping it amounts to, the keys in their cfg-key spelling (override_key, under `aliases`). Baseline overrides
    are not a matrix dimension: the list is flat like hpo-coords', one override key per entry, but each assigned ONE
    value -- it takes scalars only (a dict would be a combo group and a list a combo list) -- and a key is listed
    once."""
    for entry in entries:
        if not (isinstance(entry, dict) and len(entry) == 1):
            raise ValueError(
                f"each baseline-overrides entry must be ONE override key assigned its value "
                f"(e.g. `- loss.crit: bce`), got {entry!r}"
            )
    nested = sorted(k for entry in entries for k, v in entry.items() if isinstance(v, (dict, list)))
    if nested:
        raise ValueError(
            f"baseline-overrides takes scalar values -- no combo groups or combo lists: {nested}. "
            f"It applies to every trial, so it has nothing to vary over; sweep in ablation-arms / hpo-coords instead."
        )
    overrides = [(override_key(k, aliases), v) for entry in entries for k, v in entry.items()]
    keys = [k for k, _ in overrides]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        raise ValueError(f"baseline-overrides lists {repeated} more than once; each variable takes one entry.")
    return dict(overrides)

def load_camp_baseline_overrides(camp_name: str, aliases: dict | None = None) -> dict:
    """A campaign's own baseline overrides -- config/campaigns/CAMP/_baseline_overrides.yaml's `baseline-overrides`
    list, written as a study's is -- as the {key: value} mapping it amounts to (parse_baseline_overrides), its keys
    read under `aliases`: the alias tables the campaign is about to freeze."""
    with open(paths["config"] / "campaigns" / camp_name / CAMP_BASELINE_OVERRIDES_FNAME) as f:
        return parse_baseline_overrides(yaml.safe_load(f)["baseline-overrides"], aliases)


@dataclass
class StudyConfig:
    """config/campaigns/CAMP/STUDY.yaml contents -- one study's trial matrix (see campaign_runner): its arms
    (ablation-arms) x coords (hpo-coords) x datasets, run for n-trials-screen seeds each in the screening phase,
    then each arm's best coord per dataset topped up to n-trials-refine seeds in the refine phase (null: no refine
    phase), then -- with trainval -- each of those picks retrained on the trainval partition up to its
    refine-selected checkpoint, n-trials-refine runs over the phase's own seeds (the trainval phase). baseline-overrides is a flat set of
    overrides laid over the campaign's baseline config into the study's own, which every trial of the study is
    built from (campaign_runner._load_or_build_study_config) -- nameless: arm / coord names read as if it were
    empty -- listed as hpo-coords is, one override key per entry, but each assigned ONE value; held here as the
    {key: value} mapping the list amounts to (parse_baseline_overrides).
    Override keys are dot-paths into the trial config (utils.config.load_train_config_dict's shape: every
    file's fields under its stem or its config.file alias) or the config.param aliases that stand for them,
    rewritten here to their cfg-key spelling (override_key) -- under `aliases`, the alias tables of the study's
    campaign (its frozen copy once it has launched; None: the live ones). active is the study's on/off switch: (false) it stays under its
    campaign's config dir but is not run -- the runners skip it, and stop launching its trials when it is switched
    off while it runs (campaign_runner._switched_off)."""

    active: bool
    n_trials_screen: int
    n_trials_refine: int | None
    trainval: bool
    datasets: list
    baseline_overrides: list  # the yaml's list of single-key entries; the {key: value} mapping from __post_init__ on
    ablation_arms: list
    hpo_coords: list
    aliases: InitVar[dict | None] = None

    def __post_init__(self, aliases):

        # a strict bool: the runners read the switch two ways -- off the raw yaml (`active: false`, short of
        # validating the file: campaign_runner._switched_off) and off this config -- and a falsy non-bool (a blank
        # `active:`, 0) would read as on to the one and off to the other
        if not isinstance(self.active, bool):
            raise ValueError(f"active must be true or false, got {self.active!r}")

        self.baseline_overrides = parse_baseline_overrides(self.baseline_overrides, aliases)

        if self.n_trials_refine is not None and self.n_trials_screen > self.n_trials_refine:
            raise ValueError(
                f"n-trials-screen ({self.n_trials_screen}) exceeds n-trials-refine ({self.n_trials_refine}): the refine phase "
                f"tops each pick up FROM its n-trials-screen screening trials TO n-trials-refine, so n-trials-refine must be "
                f">= n-trials-screen (or null to skip the refine phase)"
            )

        if self.trainval and self.n_trials_refine is None:
            raise ValueError(
                "trainval: true requires a refine phase (n-trials-refine set): the trainval phase trains each refine pick "
                "up to its refine-selected checkpoint"
            )

        # hpo-coords is a flat list of sweep variables, one per entry: a single override key assigned the list of
        # values it is swept over (a one-value list pins it). Every variable is crossed with every other, so the
        # coords always form a full grid -- an entry carries no name, and never ties two keys' values together
        for variable in self.hpo_coords:
            if not (isinstance(variable, dict) and len(variable) == 1):
                raise ValueError(
                    f"each hpo-coords entry must be ONE override key assigned the list of values it is swept over "
                    f"(e.g. `- lr.init: [2.0e-5, 2.0e-4]`), got {variable!r}"
                )
            (key, values), = variable.items()
            if not (isinstance(values, list) and values):
                raise ValueError(
                    f"hpo-coords variable '{key}' must be assigned a non-empty list of values (a one-value list pins it), "
                    f"got {values!r}"
                )

        # one spelling per key from here on (hardware.x -> hw.x, a param alias -> the key it stands for), so the
        # names, overrides.json, the disjointness / inert checks and the alias tables never see the same field
        # under two keys
        def canonical_items(combo_groups):
            return [[{k if k == "name" else override_key(k, aliases): v for k, v in item.items()} for item in group]
                    for group in combo_groups]
        self.ablation_arms = canonical_items(self.ablation_arms)
        self.hpo_coords = [{override_key(k, aliases): values for k, values in variable.items()} for variable in self.hpo_coords]

        keys = [k for variable in self.hpo_coords for k in variable]
        repeated = sorted({k for k in keys if keys.count(k) > 1})
        if repeated:
            raise ValueError(f"hpo-coords lists {repeated} more than once; each variable takes one entry.")


@dataclass
class GenSplitConfig:

    seed: int
    split: str

    cub: dict
    leps: dict

    size_dev: int

    nst_names: list
    nst_seps: list

    def __post_init__(self):

        if self.size_dev <= 0:
            raise ValueError(f"size-dev must be greater than 0, got {self.size_dev}")

        if len(self.nst_names) != len(self.nst_seps) + 1:
            raise ValueError(
                f"len(nst-names) ({len(self.nst_names)}) != "
                f"len(nst-seps) + 1 ({len(self.nst_seps)})"
            )


def get_config_splits():
    with open(paths["config"] / "preprocessing" / "split_gen.yaml") as f:
        cfg_dict = yaml.safe_load(f)
    cfg = GenSplitConfig(**field_kwargs(cfg_dict))
    return cfg
