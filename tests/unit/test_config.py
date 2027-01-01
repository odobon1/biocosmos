import pytest

from utils import config
from utils.utils import save_json
from utils.config import StudyConfig, GenSplitConfig, ManifoldVizConfig, StatsConfig, TrainConfig
from utils.config import apply_overrides
from utils.config import field_kwargs, yaml_keys
from utils.config import get_config_train, inert_params, _check_overrides_live
from utils.config import apply_model_specific_defaults
from utils.config import apply_dataset_specific_defaults


def _loss_cfg(lambda_=0.0, **overrides):
    """The dummy's minimal `loss` block (loss.yaml's schema, the sections __post_init__ reads)."""
    cfg = {
        "crit": "bce", "sim": "cos", "blend": {"lambda": lambda_, "type": "targ"}, "unitless": False,
        "xnce": {"block-res": None},
        "bce": {"fosa": False},
        "wting": {"cls-imb": {"inv-freq-gamma": 0.0, "class-bal-beta": 0.0}, "focal-gamma": 0.0},
        "logits": {"scalars": {"shared": True, "lr-factor": 1.0, "scale": {"init": None}, "bce": {"bias": {"init": None, "freeze": False}}}, "bce": {"center": None}},
        "vicreg": {"var": {"lambda": 0.0, "c": 0.5}, "decorr": {"lambda-factor": 0.0, "type": "cov"}},
    }
    cfg.update(overrides)
    return cfg


def make_train_config_dummy(**overrides):
    config = {
        "campaign": "campaign",
        "study": "study",
        "phase": "screen",
        "arm": "exp",
        "coord": "base",
        "seed": 7,
        "dataset": "cub",
        "split": {"split": "main7", "train-pt": "train"},
        "general": {"n-epochs": 1, "n-chkpts": 10, "batch-size": 8, "chain-floor": None, "aug-type": "openclip", "img-norm": "base",
                    "text-template": {"train": "train", "eval": "sci"}},
        "ht": {"kernel": "laplace", "exp": {"beta": 1.0}, "shuffle": False},
        "reporting": {
            "logging": False,
            "plot-every": "trial",
            "eval": {"native-macro": False, "joint": False, "joint-macro": True},
        },
        "operational": {"dev": False, "kill-thresh": None, "del-base-eval-cache": None},
        "model": {
            "arch": {"model-type": "clip-vitb16", "clip": {"non-causal": False}, "siglip": {"vis-proj-head": None}},
            "dropout": {"patch-dropout": 0.0, "siglip": {"proj-head": 0.0, "stoch-depth": None}},
            "freeze": {"text": False, "image": True},
        },
        "loss": _loss_cfg(),
        "fosa": {"sharpness": 20.0, "offset-root": 0.0, "offset-tips": 0.0, "sim-type": "dot", "loss-weighting": None, "orth": True},
        "lr": {"init": 1.0e-5, "decay-factor": 1.0e-3, "warmup": 0.02},
        "opt": {
            "wd": 0.0,
            "wd-excl": {"text-vocab": True, "siglip": {"pooling-query": True}},
            "beta1": 0.9,
            "beta2": 0.95,
            "eps": 1.0e-6,
        },
        "hw": {
            "mixed-prec": True,
            "act-chkpt": False,
            "loss-chunk-size": {"bce": None, "xnce": None, "fosa": None},
            "cudnn-benchmark": False,
            "prefetch-factor": 4,
            "max-n-workers-gpu": None,
            "pin-memory": True,
            "persistent-workers": {"train": True, "eval": True},
            "dataloader-timeout": 600,
            "use-img-cache": False,
            "eval": {"map-chunk-size": {"img2img": 512, "cross-modal": 512}, "tsne-chunk-log2": 28},
            "ram-poll-interval": 1.0,
            "pg-timeout": 300,
            "max-retries": 2,
            "hpg": {"allow-mixed-gpus": False},
            "pace": {"allow-mixed-gpus": False},
        },
    }
    # loss1 / loss2 are blocks of `loss` now, arch / dropout / freeze blocks of `model`, and general.yaml's fields
    # a block of their own (`general`), but all stay kwargs here so callers read unchanged
    targs = {k: overrides.pop(k) for k in ("loss1", "loss2") if k in overrides}
    model = {k: overrides.pop(k) for k in ("arch", "dropout", "freeze") if k in overrides}
    general = {k: overrides.pop(k) for k in ("n_epochs", "n_chkpts", "batch_size", "chain_floor", "aug_type", "img_norm", "text_template") if k in overrides}
    config.update(yaml_keys(overrides))
    config["general"] = {**config["general"], **yaml_keys(general)}
    config["loss"] = {**config["loss"], "loss1": {"targ": "sp"}, "loss2": {"targ": "sp"}, **targs}
    config["model"] = {**config["model"], **model}
    return config


def patch_hw(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "utils.config.compute_dataloader_workers_prefetch",
        lambda *args, **kwargs: (2, 2, {"n_gpus": 1, "n_cpus": 4, "ram": 32}),
    )


def test_train_config_rejects_head_dropout_without_proj_head(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="requires model.arch.siglip.vis-proj-head"):
        TrainConfig(**field_kwargs(make_train_config_dummy(
            arch={"model-type": "siglip-vitb16", "clip": {"non-causal": False}, "siglip": {"vis-proj-head": None}},
            dropout={"patch-dropout": 0.0, "siglip": {"proj-head": 0.3, "stoch-depth": None}},
        )))


def test_train_config_accepts_freezing_both_encoders(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(freeze={"text": True, "image": True})))
    assert cfg.model["freeze"] == {"text": True, "image": True}


def test_train_config_rejects_invalid_secondary_lambda(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="loss.blend.lambda out of bounds"):
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=_loss_cfg(lambda_=1.5))))


def test_train_config_rejects_non_int_n_epochs(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="n-epochs must be an int"):
        TrainConfig(**field_kwargs(make_train_config_dummy(n_epochs=2.5)))

    # a null that skipped dataset-specific resolution (TrainConfig built without get_config_train)
    with pytest.raises(ValueError, match="n-epochs must be an int"):
        TrainConfig(**field_kwargs(make_train_config_dummy(n_epochs=None)))


def test_train_config_rejects_chkpts_and_epochs_that_do_not_divide(monkeypatch: pytest.MonkeyPatch) -> None:
    # the mean-curve plots tick whole epochs, so every epoch is checkpointed or every checkpoint sits on an epoch
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="must divide one another"):
        TrainConfig(**field_kwargs(make_train_config_dummy(n_epochs=3, n_chkpts=2)))
    for n_epochs, n_chkpts in ((3, 6), (6, 3), (5, 5)):
        TrainConfig(**field_kwargs(make_train_config_dummy(n_epochs=n_epochs, n_chkpts=n_chkpts)))


def test_train_config_rejects_non_int_n_chkpts(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="n-chkpts must be an int"):
        TrainConfig(**field_kwargs(make_train_config_dummy(n_chkpts=2.5)))

    # a null that skipped dataset-specific resolution (TrainConfig built without get_config_train)
    with pytest.raises(ValueError, match="n-chkpts must be an int"):
        TrainConfig(**field_kwargs(make_train_config_dummy(n_chkpts=None)))


def make_manifold_viz_config_dummy(**overrides):
    config = {
        "n-seeds": 1,
        "n-seeds-offset": 0,
        "store-cache": "all",
        "gif": {"frame-dur": {"short": 1500, "long": 3000}},
        "bg-color": None,
        "plot-2panel": True,
        "plot-7panel": True,
        "plot-6panel": True,
        "stills": "marked",
        "umap": {"n-neighbors": 15, "min-dist": 0.1, "n-iter": None},
        "orient": {"ema-tau": 0.5},
    }
    config.update(yaml_keys(overrides))
    return config


def test_manifold_viz_config_rejects_negative_n_seeds() -> None:
    with pytest.raises(ValueError, match="n-seeds must be >= 0"):
        ManifoldVizConfig(**field_kwargs(make_manifold_viz_config_dummy(n_seeds=-1)))


def test_manifold_viz_config_rejects_negative_n_seeds_offset() -> None:
    with pytest.raises(ValueError, match="n-seeds-offset must be >= 0"):
        ManifoldVizConfig(**field_kwargs(make_manifold_viz_config_dummy(n_seeds_offset=-1)))


def test_manifold_viz_config_rejects_invalid_store_cache() -> None:
    with pytest.raises(ValueError, match="store-cache must be 'all', 'best' or null"):
        ManifoldVizConfig(**field_kwargs(make_manifold_viz_config_dummy(store_cache="marked")))
    for store_cache in ("all", "best", None):
        ManifoldVizConfig(**field_kwargs(make_manifold_viz_config_dummy(store_cache=store_cache)))


def test_manifold_viz_config_rejects_invalid_stills() -> None:
    with pytest.raises(ValueError, match="stills must be 'all' or 'marked'"):
        ManifoldVizConfig(**field_kwargs(make_manifold_viz_config_dummy(stills="best")))


def test_manifold_viz_config_rejects_too_few_umap_neighbors() -> None:
    with pytest.raises(ValueError, match="umap.n-neighbors must be >= 2"):
        ManifoldVizConfig(**field_kwargs(make_manifold_viz_config_dummy(umap={"n-neighbors": 1, "min-dist": 0.1, "n-iter": None})))


def test_manifold_viz_config_rejects_out_of_range_umap_min_dist() -> None:
    with pytest.raises(ValueError, match=r"umap.min-dist must be in \[0.0, 1.0\)"):
        ManifoldVizConfig(**field_kwargs(make_manifold_viz_config_dummy(umap={"n-neighbors": 15, "min-dist": 1.0, "n-iter": None})))


def test_manifold_viz_config_rejects_out_of_range_ema_tau() -> None:
    with pytest.raises(ValueError, match=r"orient.ema-tau must be in \(0.0, 1.0\]"):
        ManifoldVizConfig(**field_kwargs(make_manifold_viz_config_dummy(orient={"ema-tau": 0.0})))


def test_train_config_rejects_yaml_string_scientific_notation(monkeypatch: pytest.MonkeyPatch) -> None:
    # YAML parses "1e-6" (no decimal point in the mantissa) as a STRING; a swept lr.init like
    # that must fail at config time, not deep inside AdamW
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="lr.init must be numeric"):
        TrainConfig(**field_kwargs(make_train_config_dummy(lr={"init": "1e-6", "decay-factor": 1.0e-3, "warmup": 0.02})))


def test_train_config_rejects_warmup_out_of_range(monkeypatch: pytest.MonkeyPatch) -> None:
    # lr.warmup is a fraction of example_volume -- a stale absolute example count must fail loudly
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="lr.warmup must be a fraction of example_volume"):
        TrainConfig(**field_kwargs(make_train_config_dummy(lr={"init": 1.0e-5, "decay-factor": 1.0e-3, "warmup": 200_000})))


def test_train_config_rejects_unknown_plot_every(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg_dict = make_train_config_dummy()
    cfg_dict["reporting"]["plot-every"] = "epoch"
    with pytest.raises(ValueError, match="reporting.plot-every must be 'trial' or 'chkpt'"):
        TrainConfig(**field_kwargs(cfg_dict))


def test_train_config_rejects_unknown_eval_regime_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    # native carries no toggle (it is always in play) and a typo'd regime would otherwise silently
    # drop that regime from every artifact of the study
    patch_hw(monkeypatch)

    cfg_dict = make_train_config_dummy()
    cfg_dict["reporting"]["eval"]["joint_marco"] = cfg_dict["reporting"]["eval"].pop("joint-macro")
    with pytest.raises(ValueError, match="reporting.eval must toggle exactly"):
        TrainConfig(**field_kwargs(cfg_dict))


def test_eval_regimes_is_native_plus_the_toggles_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # keys in EVAL_REGIMES order regardless of the yaml's; names from aliases.yaml's eval-regimes,
    # anything unlisted verbatim
    patch_hw(monkeypatch)
    monkeypatch.setattr(config, "CFG_EVAL_REGIME_ALIASES", {"native": "Standard", "joint-macro": "GZSL"})

    cfg = TrainConfig(**field_kwargs(make_train_config_dummy()))
    assert config.eval_regimes(cfg.reporting) == {"native": "Standard", "joint-macro": "GZSL"}

    cfg.reporting["eval"] = {"joint-macro": False, "joint": True, "native-macro": True}
    assert config.eval_regimes(cfg.reporting) == {"native": "Standard", "native-macro": "native-macro", "joint": "joint"}


def test_regime_path_puts_native_plain_and_the_rest_under_secondary(tmp_path) -> None:
    assert config.regime_path(tmp_path, "native", "metrics", ".json") == tmp_path / "metrics.json"
    assert config.regime_path(tmp_path, "joint-macro", "metrics", ".json") == tmp_path / "secondary" / "metrics_joint-macro.json"


def test_train_config_rejects_unknown_del_base_eval_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg_dict = make_train_config_dummy()
    cfg_dict["operational"]["del-base-eval-cache"] = "always"
    with pytest.raises(ValueError, match="operational.del-base-eval-cache must be null, 'campaign' or 'trial'"):
        TrainConfig(**field_kwargs(cfg_dict))


def test_train_config_rejects_kill_thresh_out_of_range(monkeypatch: pytest.MonkeyPatch) -> None:
    # kill-thresh is a fraction of the run strictly inside (0, 1); null turns the kill check off
    patch_hw(monkeypatch)

    for kill_thresh in (0.0, 1.0, -0.1, 1.5):
        cfg_dict = make_train_config_dummy()
        cfg_dict["operational"]["kill-thresh"] = kill_thresh
        with pytest.raises(ValueError, match="operational.kill-thresh must be null or a fraction in"):
            TrainConfig(**field_kwargs(cfg_dict))
    cfg_dict = make_train_config_dummy()
    cfg_dict["operational"]["kill-thresh"] = 0.25
    assert TrainConfig(**field_kwargs(cfg_dict)).operational["kill-thresh"] == 0.25


def test_train_config_rejects_htarg_shuffle_without_hierarchical_target(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="requires a live tax or phylo target"):
        TrainConfig(**field_kwargs(make_train_config_dummy(ht={"kernel": "laplace", "exp": {"beta": 1.0}, "shuffle": True})))


@pytest.mark.parametrize("targ", ["tax", "phylo"])
def test_train_config_accepts_htarg_shuffle_with_secondary_hierarchical_target(monkeypatch: pytest.MonkeyPatch, targ: str) -> None:
    patch_hw(monkeypatch)

    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(
        ht={"kernel": "laplace", "exp": {"beta": 1.0}, "shuffle": True},
        loss=_loss_cfg(lambda_=0.3),
        loss2={"targ": targ},
    )))

    assert cfg.ht["shuffle"] is True


def test_train_config_rejects_htarg_shuffle_with_null_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="requires a non-null seed"):
        TrainConfig(**field_kwargs(make_train_config_dummy(
            ht={"kernel": "laplace", "exp": {"beta": 1.0}, "shuffle": True},
            seed=None,
            loss1={"targ": "phylo"},
        )))


def test_train_config_rejects_unknown_htarg_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match=r"Unknown ht\.kernel"):
        TrainConfig(**field_kwargs(make_train_config_dummy(ht={"kernel": "rbf", "exp": {"beta": 1.0}, "shuffle": False})))


def test_train_config_rejects_nonpositive_htarg_beta(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match=r"ht\.exp\.beta must be a positive number"):
        TrainConfig(**field_kwargs(make_train_config_dummy(ht={"kernel": "laplace", "exp": {"beta": 0.0}, "shuffle": False})))


def test_train_config_rejects_unknown_img_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="Unknown general.img-norm: 'default'"):
        TrainConfig(**field_kwargs(make_train_config_dummy(img_norm="default")))


def test_train_config_aug_type_selects_the_augmentation_config(monkeypatch: pytest.MonkeyPatch) -> None:
    # each `aug-type` value resolves to its own preset, and a block whose prob is 0.0 is inert and dropped
    patch_hw(monkeypatch)

    def preset(scale_min: float) -> dict:
        return {
            "rrcrop": {"scale-min": scale_min},
            "hflip": False,
            "cjit": {"brightness": 0.1, "contrast": 0.2, "saturation": 0.1, "hue": 0.01, "prob": 0.8},
            "sharpness": {"factor": 1.333, "prob": 0.0},
            "gblur": {"kernel-size": 3, "sigma": {"min": 0.0, "max": 1.0}, "prob": 0.0},
        }

    monkeypatch.setattr("utils.config._aug_cfg_openclip", lambda: preset(0.1))
    monkeypatch.setattr("utils.config._aug_cfg_light", lambda: preset(0.2))
    for aug_type, scale_min in (("openclip", 0.1), ("light", 0.2)):
        cfg = TrainConfig(**field_kwargs(make_train_config_dummy(aug_type=aug_type)))
        assert cfg.aug_cfg == {"rrcrop": {"scale-min": scale_min}, "hflip": False, "cjit": preset(scale_min)["cjit"]}


def test_train_config_img_norm_dataset_reads_the_trained_on_partitions_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)
    norm_stats = {pt: {"mean": (0.1 * i,) * 3, "std": (0.2 * i,) * 3} for i, pt in enumerate(("train", "trainval", "whole"), 1)}

    class FakeSplit:
        def __init__(self):
            self.norm_stats = norm_stats

        def get_data(self, partition):
            return [None] * 64

    monkeypatch.setattr("utils.config.load_split", lambda dataset, split: FakeSplit())

    for train_pt in ("train", "trainval"):
        cfg = TrainConfig(**field_kwargs(make_train_config_dummy(img_norm="dataset", split={"split": "main7", "train-pt": train_pt})))
        assert cfg.norm_stats == norm_stats[train_pt]
    # base: the base model's own stats are used, nothing is read from the split
    assert not hasattr(TrainConfig(**field_kwargs(make_train_config_dummy())), "norm_stats")


def test_train_config_populates_runtime_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg = TrainConfig(**field_kwargs(make_train_config_dummy()))

    assert cfg.n_workers == 2
    assert cfg.prefetch_factor == 2
    assert cfg.n_gpus == 1
    assert str(cfg.device) == "cuda"


def test_train_config_reads_hw_from_cfg_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    # hw comes from cfg_dict (frozen baseline / hw.* override), not re-read live from hardware.yaml
    patch_hw(monkeypatch)

    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(hw={
        "mixed-prec": False,
        "act-chkpt": True,
        "loss-chunk-size": {"bce": None, "xnce": None, "fosa": None},
        "cudnn-benchmark": True,
        "prefetch-factor": 8,
        "max-n-workers-gpu": 3,
        "pin-memory": False,
        "persistent-workers": {"train": False, "eval": False},
        "dataloader-timeout": 0,
        "use-img-cache": False,
        "eval": {"map-chunk-size": {"img2img": 1024, "cross-modal": 1024}, "tsne-chunk-log2": 30},
        "ram-poll-interval": 0.5,
        "pg-timeout": 300,
        "max-retries": 2,
        "hpg": {"allow-mixed-gpus": False},
        "pace": {"allow-mixed-gpus": False},
    })))

    assert cfg.use_img_cache is False
    assert cfg.hw.mixed_prec is False
    assert cfg.hw.act_chkpt is True
    assert cfg.hw.prefetch_factor == 8
    assert cfg.hw.max_n_workers_gpu == 3
    assert cfg.hw.pin_memory is False
    assert cfg.hw.eval["tsne-chunk-log2"] == 30
    assert cfg.hw.ram_poll_interval == 0.5


def test_apply_overrides_dot_path_sets_single_nested_field() -> None:
    base = {
        "loss1": {
            "targ": "sp",
            "sim": "cos",
        }
    }
    overrides = {
        "loss1.targ": "mp",
    }

    out = apply_overrides(base, overrides)

    assert out["loss1"]["targ"] == "mp"
    assert out["loss1"]["sim"] == "cos"


def test_apply_overrides_dot_path_navigates_nested_dict() -> None:
    base = {
        "loss1": {
            "targ": "sp",
            "sim": "cos",
        }
    }
    overrides = {
        "loss1.targ": "phylo",
    }

    out = apply_overrides(base, overrides)

    assert out["loss1"]["targ"] == "phylo"
    assert out["loss1"]["sim"] == "cos"


def test_apply_overrides_dot_path_preserves_sibling_keys() -> None:
    base = {
        "opt": {
            "lr": {
                "init": 1.0e-5,
                "decay-factor": 1.0e-3,
                "warmup": 100,
            }
        }
    }
    overrides = {
        "opt.lr.decay-factor": 1.0e-2,
    }

    out = apply_overrides(base, overrides)

    assert out["opt"]["lr"]["init"] == 1.0e-5
    assert out["opt"]["lr"]["warmup"] == 100
    assert out["opt"]["lr"]["decay-factor"] == 1.0e-2


def test_apply_overrides_rejects_undeclared_leaf() -> None:
    base = {"opt": {"wd": 0.2, "lr": {"init": 1.0e-5}}}

    with pytest.raises(ValueError, match=r"opt\.l2_reg"):
        apply_overrides(base, {"opt.l2_reg": 0.0})


def test_apply_overrides_rejects_undeclared_section() -> None:
    base = {"loss1": {"targ": "mp", "crit": "xnce"}}

    with pytest.raises(ValueError, match=r"loss1\.xnce"):
        apply_overrides(base, {"loss1.xnce.targ_mass_preservation": True})


def test_apply_overrides_rejects_path_through_scalar() -> None:
    base = {"opt": {"lr": {"init": 1.0e-5}}}

    with pytest.raises(ValueError, match=r"opt\.lr\.init\.foo"):
        apply_overrides(base, {"opt.lr.init.foo": 1})


def test_apply_overrides_allows_declared_null_field() -> None:
    base = {"opt": {"wd": None, "beta2": None}}

    out = apply_overrides(base, {"opt.wd": 0.1})

    assert out["opt"]["wd"] == 0.1
    assert out["opt"]["beta2"] is None


def test_apply_overrides_reaches_a_sibling_file_under_its_stem_or_alias() -> None:
    # a sibling config file's fields are addressed under its file stem or its config.file alias alike
    # (hardware/hw, htargs/ht, optimizer/opt, lr_schedule/lr): the stem is mapped to the alias, the cfg key
    base = make_train_config_dummy()
    out = apply_overrides(base, {"hardware.mixed-prec": False, "htargs.kernel": "bm", "optimizer.wd": 0.3, "lr_schedule.init": 2.0e-6})
    assert (out["hw"]["mixed-prec"], out["ht"]["kernel"], out["opt"]["wd"], out["lr"]["init"]) == (False, "bm", 0.3, 2.0e-6)
    out = apply_overrides(base, {"hw.mixed-prec": False, "ht.kernel": "bm", "opt.wd": 0.3, "lr.init": 2.0e-6})
    assert (out["hw"]["mixed-prec"], out["ht"]["kernel"], out["opt"]["wd"], out["lr"]["init"]) == (False, "bm", 0.3, 2.0e-6)
    # a file without an alias is reached under its stem only -- general.yaml's fields like any other file's
    out = apply_overrides(base, {"model.arch.model-type": "siglip-vitb16", "split.train-pt": "trainval", "operational.kill-thresh": 0.5, "general.batch-size": 16})
    assert out["model"]["arch"]["model-type"] == "siglip-vitb16" and out["split"]["train-pt"] == "trainval"
    assert out["operational"]["kill-thresh"] == 0.5 and out["general"]["batch-size"] == 16


def test_apply_overrides_rejects_a_sibling_file_field_unprefixed() -> None:
    # model.yaml's blocks are not top-level config: arch.model-type addresses nothing, model.arch.model-type does
    base = make_train_config_dummy()
    for key in ("arch.model-type", "dropout.patch-dropout", "freeze.image", "train-pt", "kill-thresh", "batch-size"):
        with pytest.raises(ValueError, match=f"Unknown override key '{key}'"):
            apply_overrides(base, {key: 0})


def test_model_specific_defaults_resolve_siglip_nulls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "utils.config.load_model_specific_config_dict",
        lambda: {
            "siglip": {"opt.wd": 0.0, "opt.beta2": 0.95},
            "clip": {"opt.wd": 0.2, "opt.beta2": 0.98},
        },
    )

    cfg_in = make_train_config_dummy(
        arch={"model-type": "siglip-vitb16", "clip": {"non-causal": False}},
        opt={"wd": None, "beta1": 0.9, "beta2": None, "eps": 1.0e-6},
    )

    out = apply_model_specific_defaults(cfg_in)

    assert out["opt"]["wd"] == 0.0
    assert out["opt"]["beta2"] == 0.95


def test_model_specific_defaults_preserve_explicit_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "utils.config.load_model_specific_config_dict",
        lambda: {
            "siglip": {"opt.wd": 0.0, "opt.beta2": 0.95},
            "clip": {"opt.wd": 0.2, "opt.beta2": 0.98},
        },
    )

    cfg_in = make_train_config_dummy(
        arch={"model-type": "clip-vitb16", "clip": {"non-causal": False}},
        opt={"wd": 0.11, "beta1": 0.9, "beta2": 0.77, "eps": 1.0e-6},
    )

    out = apply_model_specific_defaults(cfg_in)

    assert out["opt"]["wd"] == 0.11
    assert out["opt"]["beta2"] == 0.77


def test_model_specific_defaults_resolve_partial_null(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "utils.config.load_model_specific_config_dict",
        lambda: {
            "siglip": {"opt.wd": 0.0, "opt.beta2": 0.95},
            "clip": {"opt.wd": 0.2, "opt.beta2": 0.98},
        },
    )

    cfg_in = make_train_config_dummy(
        arch={"model-type": "clip-vitb16", "clip": {"non-causal": False}},
        opt={"wd": None, "beta1": 0.9, "beta2": 0.7, "eps": 1.0e-6},
    )

    out = apply_model_specific_defaults(cfg_in)

    assert out["opt"]["wd"] == 0.2
    assert out["opt"]["beta2"] == 0.7


def test_model_specific_defaults_unknown_model_type_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "utils.config.load_model_specific_config_dict",
        lambda: {
            "siglip": {"opt.wd": 0.0, "opt.beta2": 0.95},
            "clip": {"opt.wd": 0.2, "opt.beta2": 0.98},
        },
    )

    cfg_in = make_train_config_dummy(
        arch={"model-type": "mystery_model", "clip": {"non-causal": False}},
        opt={"wd": None, "beta1": 0.9, "beta2": None, "eps": 1.0e-6},
    )

    with pytest.raises(ValueError, match="Could not resolve model family"):
        apply_model_specific_defaults(cfg_in)


def test_model_specific_defaults_use_passed_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    # a study trial passes the frozen snapshot; the live model_specific.yaml must not be read
    def _boom():
        raise AssertionError("model_specific.yaml must not be read when a snapshot is passed")
    monkeypatch.setattr("utils.config.load_model_specific_config_dict", _boom)

    cfg_in = make_train_config_dummy(
        arch={"model-type": "clip-vitb16", "clip": {"non-causal": False}},
        opt={"wd": None, "beta1": 0.9, "beta2": None, "eps": 1.0e-6},
    )

    snapshot = {"siglip": {"opt.wd": 0.0, "opt.beta2": 0.95}, "clip": {"opt.wd": 0.2, "opt.beta2": 0.98}}
    out = apply_model_specific_defaults(cfg_in, snapshot)

    assert out["opt"]["wd"] == 0.2
    assert out["opt"]["beta2"] == 0.98


def test_model_specific_defaults_fill_any_dot_path(monkeypatch: pytest.MonkeyPatch) -> None:
    # the defaults file keys are dot-paths into the config, so a family can default anything declared
    # there -- loss.crit among them (clip -> xnce, siglip -> bce)
    monkeypatch.setattr(
        "utils.config.load_model_specific_config_dict",
        lambda: {"siglip": {"loss.crit": "bce"}, "clip": {"loss.crit": "xnce"}},
    )
    for model_type, crit in (("clip-vitb16", "xnce"), ("siglip-vitb16", "bce")):
        cfg_in = make_train_config_dummy(arch={"model-type": model_type, "clip": {"non-causal": False}})
        cfg_in["loss"]["crit"] = None
        assert apply_model_specific_defaults(cfg_in)["loss"]["crit"] == crit
    # a crit set in the config proper wins over the family default
    cfg_in = make_train_config_dummy(arch={"model-type": "clip-vitb16", "clip": {"non-causal": False}})
    cfg_in["loss"]["crit"] = "bif-bce"
    assert apply_model_specific_defaults(cfg_in)["loss"]["crit"] == "bif-bce"
    # a stale key in the defaults file fails loudly rather than landing in a field nothing reads
    monkeypatch.setattr("utils.config.load_model_specific_config_dict",
                        lambda: {"clip": {"loss.nonesuch": 1}, "siglip": {}})
    with pytest.raises(ValueError, match="Unknown config key 'loss.nonesuch'"):
        apply_model_specific_defaults(make_train_config_dummy(
            arch={"model-type": "clip-vitb16", "clip": {"non-causal": False}}))


def test_dataset_specific_defaults_resolve_null_n_epochs_and_n_chkpts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "utils.config.load_dataset_specific_config_dict",
        lambda: {"cub": {"general.n-epochs": 100, "general.n-chkpts": 50}, "leps": {"general.n-epochs": 20, "general.n-chkpts": 10}},
    )

    out = apply_dataset_specific_defaults(make_train_config_dummy(n_epochs=None, n_chkpts=None, dataset="cub"))
    assert (out["general"]["n-epochs"], out["general"]["n-chkpts"]) == (100, 50)
    out = apply_dataset_specific_defaults(make_train_config_dummy(n_epochs=None, n_chkpts=None, dataset="leps"))
    assert (out["general"]["n-epochs"], out["general"]["n-chkpts"]) == (20, 10)


def test_dataset_specific_defaults_resolve_each_key_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    # only the null key is filled; a set key keeps its value even though the yaml is read for the other
    monkeypatch.setattr(
        "utils.config.load_dataset_specific_config_dict",
        lambda: {"cub": {"general.n-epochs": 100, "general.n-chkpts": 50}},
    )

    out = apply_dataset_specific_defaults(make_train_config_dummy(n_epochs=7, n_chkpts=None, dataset="cub"))
    assert (out["general"]["n-epochs"], out["general"]["n-chkpts"]) == (7, 50)
    out = apply_dataset_specific_defaults(make_train_config_dummy(n_epochs=None, n_chkpts=3, dataset="cub"))
    assert (out["general"]["n-epochs"], out["general"]["n-chkpts"]) == (100, 3)


def test_dataset_specific_defaults_leave_set_keys_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    # non-null n_epochs and n-chkpts: the dataset-specific defaults are not consulted (the yaml isn't even read)
    def _boom():
        raise AssertionError("dataset_specific.yaml must not be read when n-epochs and n-chkpts are set")
    monkeypatch.setattr("utils.config.load_dataset_specific_config_dict", _boom)

    out = apply_dataset_specific_defaults(make_train_config_dummy(n_epochs=7, n_chkpts=3))
    assert (out["general"]["n-epochs"], out["general"]["n-chkpts"]) == (7, 3)


def test_dataset_specific_defaults_use_passed_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    # a study trial passes the frozen snapshot; the live dataset_specific.yaml must not be read
    def _boom():
        raise AssertionError("dataset_specific.yaml must not be read when a snapshot is passed")
    monkeypatch.setattr("utils.config.load_dataset_specific_config_dict", _boom)

    snapshot = {"cub": {"general.n-epochs": 100, "general.n-chkpts": 50}}
    out = apply_dataset_specific_defaults(make_train_config_dummy(n_epochs=None, n_chkpts=None, dataset="cub"), snapshot)

    assert (out["general"]["n-epochs"], out["general"]["n-chkpts"]) == (100, 50)


# cub main7 train split has 5_549 examples (the dummy's dataset/split)
def test_train_config_chain_floor_null_disables_chaining(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg = TrainConfig(**field_kwargs(make_train_config_dummy()))

    assert cfg.chain_perms is None
    assert cfg.examps_per_pass == 5_544  # 693 batches of 8 (drop_last trims the 5-example remainder)
    assert cfg.examps_per_epoch == 5_544  # no chaining: an epoch is one batch-truncated pass
    assert cfg.example_volume == 5_544  # n_epochs 1 x examps_per_epoch
    assert cfg.epochs_per_pass == 1
    assert cfg.n_passes == 1


def test_train_config_truncated_volume_prevents_extra_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    # batch_size 32 doesn't divide the 5_549-example train set: drop_last trims each pass to 5_536,
    # and dropped examples don't count toward example_volume, so 5 epochs = exactly 5 passes
    patch_hw(monkeypatch)

    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(n_epochs=5, batch_size=32)))

    assert cfg.examps_per_pass == 5_536  # 173 batches of 32
    assert cfg.examps_per_epoch == 5_536
    assert cfg.example_volume == 27_680  # 5 x 5_536
    assert cfg.n_passes == 5  # no bleed into a 6th pass


def test_train_config_chain_floor_below_train_set_disables_chaining(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(chain_floor=1_000)))

    assert cfg.chain_perms is None


def test_train_config_chain_floor_chains_permutations(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(chain_floor=100_000, n_epochs=202, n_chkpts=2)))  # n_chkpts a divisor of n_epochs

    assert cfg.chain_perms == 19  # E_chain_nom = ceil(100_000 / 5_549)
    assert cfg.examps_per_pass == 105_424  # X_chain = 19 x 5_549 batch-aligned (the 7-example tail carries into the next pass)
    assert cfg.epochs_per_pass == 19  # E_chain: the 7-example carry (< 5_549) doesn't shift a permutation out of the window
    assert cfg.examps_per_epoch == 5_549  # chained: epochs stay nominal train-set permutations
    assert cfg.example_volume == 1_120_898  # 202 x 5_549
    assert cfg.n_passes == 11  # ceil(1_120_898 / 105_424)


def test_train_config_chaining_credits_epochs_touched_by_truncated_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    # batch_size > train set size: batch alignment cuts more than a full permutation off the
    # nominal window (105_431 -> 98_304 consumed; the 7_127-example tail > 5_549 leads the next
    # pass), so the pass credits only the permutations' worth it actually consumes:
    # ceil(98_304 / 5_549) = 18 < chain_perms 19
    patch_hw(monkeypatch)

    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(chain_floor=100_000, batch_size=8_192)))

    assert cfg.chain_perms == 19
    assert cfg.examps_per_pass == 98_304  # 12 batches of 8_192
    assert cfg.epochs_per_pass == 18


def test_train_config_rejects_batch_size_above_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="exceeds epoch size"):
        TrainConfig(**field_kwargs(make_train_config_dummy(batch_size=8_192)))

    with pytest.raises(ValueError, match="exceeds epoch size"):
        TrainConfig(**field_kwargs(make_train_config_dummy(chain_floor=6_000, batch_size=16_384)))  # 2 perms = 11_098


def test_train_config_rejects_nonpositive_chain_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="chain-floor must be greater than 0"):
        TrainConfig(**field_kwargs(make_train_config_dummy(chain_floor=0)))


def test_train_config_rejects_batch_size_indivisible_by_loss_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg_dict = make_train_config_dummy(batch_size=24)
    cfg_dict["hw"]["loss-chunk-size"]["bce"] = 16  # 24 % (1 * 16) != 0; ragged band unsupported

    with pytest.raises(ValueError, match="must be an exact multiple of world_size"):
        TrainConfig(**field_kwargs(cfg_dict))


def test_train_config_rejects_batch_size_indivisible_by_world_size_x_loss_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    # divisible by the chunk alone but not by world_size x chunk: the BxB rows must split into
    # world_size equal bands of whole chunks (world_size = the alloc's GPU count, one rank per GPU)
    monkeypatch.setattr(
        "utils.config.compute_dataloader_workers_prefetch",
        lambda *args, **kwargs: (2, 2, {"n_gpus": 2, "n_cpus": 4, "ram": 32}),
    )

    cfg_dict = make_train_config_dummy(batch_size=16)
    cfg_dict["hw"]["loss-chunk-size"]["bce"] = 16  # 16 % (2 * 16) != 0

    with pytest.raises(ValueError, match="must be an exact multiple of world_size"):
        TrainConfig(**field_kwargs(cfg_dict))


def test_train_config_accepts_batch_size_divisible_by_loss_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg_dict = make_train_config_dummy(batch_size=32)
    cfg_dict["hw"]["loss-chunk-size"]["bce"] = 16  # 32 % 16 == 0

    cfg = TrainConfig(**field_kwargs(cfg_dict))
    assert cfg.loss_chunk_size == 16


def test_train_config_loss_chunk_size_is_the_criterions_own(monkeypatch: pytest.MonkeyPatch) -> None:
    # hardware.loss-chunk-size.{bce, xnce}: a trial reads its own criterion's entry -- bce covers the BCE family
    # (bce / bif-bce) -- and the other never reaches it
    patch_hw(monkeypatch)

    for crit, chunk in (("bce", 8), ("bif-bce", 8), ("xnce", 4)):
        cfg_dict = make_train_config_dummy()  # batch_size 8
        cfg_dict["loss"]["crit"] = crit
        cfg_dict["loss"]["loss1"]["targ"] = "mp"
        cfg_dict["hw"]["loss-chunk-size"] = {"bce": 8, "xnce": 4, "fosa": 16}
        assert TrainConfig(**field_kwargs(cfg_dict)).loss_chunk_size == chunk

    # ... its validations included: an entry the batch size could not band-shard over is no error under the other family
    for crit, chunks in (("bce", {"bce": None, "xnce": 16}), ("xnce", {"bce": 16, "xnce": None})):
        cfg_dict = make_train_config_dummy()  # batch_size 8: 8 % 16 != 0
        cfg_dict["loss"]["crit"] = crit
        cfg_dict["loss"]["loss1"]["targ"] = "mp"
        cfg_dict["hw"]["loss-chunk-size"] = {**chunks, "fosa": 16}
        assert TrainConfig(**field_kwargs(cfg_dict)).loss_chunk_size is None


def test_train_config_rejects_batch_size_indivisible_by_infonce_loss_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg_dict = make_train_config_dummy(batch_size=24)
    cfg_dict["loss"]["crit"] = "xnce"
    cfg_dict["loss"]["loss1"]["targ"] = "mp"
    cfg_dict["hw"]["loss-chunk-size"]["xnce"] = 16  # 24 % (1 * 16) != 0

    with pytest.raises(ValueError, match=r"world_size \(1\) x hardware\.loss-chunk-size\.xnce \(16\)"):
        TrainConfig(**field_kwargs(cfg_dict))


def test_train_config_rejects_loss_chunk_size_not_a_power_of_2(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    for crit_family in ("bce", "xnce"):
        cfg_dict = make_train_config_dummy()
        cfg_dict["hw"]["loss-chunk-size"][crit_family] = 6
        with pytest.raises(ValueError, match=rf"hardware\.loss-chunk-size\.{crit_family} must be null or a positive power of 2"):
            TrainConfig(**field_kwargs(cfg_dict))


def test_train_config_rejects_unknown_center(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    cfg_dict = make_train_config_dummy()
    cfg_dict["loss"]["logits"]["bce"]["center"] = "grad_proje"
    with pytest.raises(ValueError, match="Unknown loss.logits.bce.center"):
        TrainConfig(**field_kwargs(cfg_dict))


@pytest.fixture
def stub_config_inputs(monkeypatch):
    patch_hw(monkeypatch)

    class Split:
        def get_data(self, partition):
            return range(32)

    monkeypatch.setattr(config, "load_split", lambda dataset, split: Split())


def test_train_config_accepts_pos_prevalence_bias_init(stub_config_inputs) -> None:
    for crit in ("bce", "bif-bce"):
        cfg_dict = make_train_config_dummy()
        cfg_dict["loss"]["crit"] = crit
        cfg_dict["loss"]["logits"]["scalars"]["bce"]["bias"]["init"] = "pos-prevalence"

        cfg = TrainConfig(**field_kwargs(cfg_dict))
        assert cfg.loss["logits"]["scalars"]["bce"]["bias"]["init"] == "pos-prevalence"


def test_train_config_rejects_pos_prevalence_bias_init_with_infonce(stub_config_inputs) -> None:
    # the prevalence is defined by the BCE-family criterion's weighting; the bias is inert under InfoNCE anyway
    cfg_dict = make_train_config_dummy()
    cfg_dict["loss"]["crit"] = "xnce"
    cfg_dict["loss"]["logits"]["scalars"]["bce"]["bias"]["init"] = "pos-prevalence"
    with pytest.raises(ValueError, match="loss.logits.scalars.bce.bias.init: pos-prevalence requires a BCE-family crit"):
        TrainConfig(**field_kwargs(cfg_dict))


def test_train_config_rejects_unknown_bias_init(stub_config_inputs) -> None:
    cfg_dict = make_train_config_dummy()
    cfg_dict["loss"]["logits"]["scalars"]["bce"]["bias"]["init"] = "pos_prevalance"
    with pytest.raises(ValueError, match="Unknown loss.logits.scalars.bce.bias.init"):
        TrainConfig(**field_kwargs(cfg_dict))


def _block_resid_cfg(lambda_=0.0, blend_type="targ", block="alpha-res", **loss_overrides):
    # an InfoNCE loss with loss.xnce.block-res on (utils.loss.infonce_block_resid)
    loss = _loss_cfg(crit="xnce", lambda_=lambda_, **loss_overrides)
    loss["xnce"]["block-res"] = block
    loss["blend"]["type"] = blend_type
    return loss


def _linear_targ(targ):
    return {"targ": targ, "xnce": {"tsm": {"type": "linear", "sm-scale": "pinned"}}}


def _softmax_targ(targ, sm_scale):
    return {"targ": targ, "xnce": {"tsm": {"type": "softmax", "sm-scale": sm_scale}}}


def test_train_config_block_res_takes_any_infonce_target(monkeypatch: pytest.MonkeyPatch) -> None:
    # the residual utils.loss.infonce_block_resid removes is each term's own target's (utils.loss.infonce_train_resid):
    # a hard binary one's in closed form; a graded one -- the linear tsm on tax / phylo, a softmax tsm, the target
    # blend of two live specs -- is accepted, its rows outside the band skipped at run time and its rows inside it
    # (every row under sm-scale pinned / pinned1) reported feasible: no target shape is refused
    patch_hw(monkeypatch)
    targs = {"loss1": _linear_targ("sp"), "loss2": _linear_targ("mp")}

    for block in ("alpha-res", "alpha-ires", "alpha-ures", "full-res", "full-ures"):
        assert TrainConfig(**field_kwargs(make_train_config_dummy(loss=_block_resid_cfg(block=block), **targs))).loss["xnce"]["block-res"] == block
    for blend_type in ("loss", "targ"):  # two live targets: one term per spec, or the one term on their blend
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=_block_resid_cfg(lambda_=0.3, blend_type=blend_type), **targs)))
    TrainConfig(**field_kwargs(make_train_config_dummy(loss=_block_resid_cfg(), loss1=_linear_targ("phylo"), loss2=_linear_targ("mp"))))
    for sm_scale in ("pinned", "pinned1", "pinned4", 10.0):
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=_block_resid_cfg(), loss1=_softmax_targ("phylo", sm_scale), loss2=_linear_targ("sp"))))
    TrainConfig(**field_kwargs(make_train_config_dummy(
        loss=_block_resid_cfg(lambda_=0.3, blend_type="targ"), loss1=_softmax_targ("phylo", "pinned"), loss2=_softmax_targ("mp", "pinned1"),
    )))
    TrainConfig(**field_kwargs(make_train_config_dummy(
        loss=_block_resid_cfg(lambda_=0.3, blend_type="loss"), loss1=_softmax_targ("phylo", "pinned"), loss2=_linear_targ("mp"),
    )))


def test_inert_params_block_res_makes_blend_type_live(monkeypatch: pytest.MonkeyPatch) -> None:
    # block-res blocks each term's OWN target's residual (utils.loss.infonce_block_resid), and p* is
    # not linear in the target -- a target-dependent loss factor, so it sets the two
    # blend types apart. Left out of targ_dependent_loss, the sp + mp loss blend the feature supports is
    # unreachable from a study: loss.yaml's blend.type is targ, so getting to it needs an override, and
    # that override would be refused as inert
    patch_hw(monkeypatch)
    targs = {"loss1": _linear_targ("sp"), "loss2": _linear_targ("mp")}

    off = TrainConfig(**field_kwargs(make_train_config_dummy(loss=_loss_cfg(crit="xnce", lambda_=0.3), **targs)))
    assert inert_params(off)["loss.blend.type"].startswith("no target-dependent loss factor is live")

    on = TrainConfig(**field_kwargs(make_train_config_dummy(loss=_block_resid_cfg(lambda_=0.3, blend_type="loss"), **targs)))
    assert "loss.blend.type" not in inert_params(on)
    _check_overrides_live(on, {"loss.blend.type": "loss", "loss.xnce.block-res": "alpha-res"})


def test_train_config_block_res_requires_an_unweighted_infonce_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    # the decomposition is the plain cross-entropy's: class-imbalance and focal weights scale the scale
    # gradient the residual was derived against, and the BCE family has no such decomposition at all
    patch_hw(monkeypatch)
    targs = {"loss1": _linear_targ("mp"), "loss2": _linear_targ("sp")}

    with pytest.raises(ValueError, match="requires loss.crit: xnce"):
        loss = _block_resid_cfg()
        loss["crit"] = "bce"
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=loss, **targs)))
    for key in ("inv-freq-gamma", "class-bal-beta"):
        with pytest.raises(ValueError, match="not implemented alongside class-imbalance weighting"):
            loss = _block_resid_cfg()
            loss["wting"]["cls-imb"][key] = 0.5
            TrainConfig(**field_kwargs(make_train_config_dummy(loss=loss, **targs)))
    with pytest.raises(ValueError, match="not implemented alongside class-imbalance weighting"):
        loss = _block_resid_cfg()
        loss["wting"]["focal-gamma"] = 2.0
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=loss, **targs)))
    # full-ires is not a value: under ires the similarities carry no residual gradient, so it would be alpha-ires
    for block in (True, "true", "alpha", "res", "alpha_sres", "full-ires"):
        with pytest.raises(ValueError, match="loss.xnce.block-res must be one of"):
            TrainConfig(**field_kwargs(make_train_config_dummy(loss=_block_resid_cfg(block=block), **targs)))


def test_train_config_rejects_identical_target_distributions_under_a_live_blend(monkeypatch: pytest.MonkeyPatch) -> None:
    # a blend of two identical target distributions is that distribution: loss.blend.lambda would do nothing
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match="same target distribution"):
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=_loss_cfg(lambda_=0.3), loss1={"targ": "mp"}, loss2={"targ": "mp"})))
    # under InfoNCE the same targ type still blends two distributions when the specs' tsm differ
    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(
        loss=_loss_cfg(crit="xnce", lambda_=0.3),
        loss1={"targ": "mp", "xnce": {"tsm": {"type": "linear", "sm-scale": "pinned"}}},
        loss2={"targ": "mp", "xnce": {"tsm": {"type": "softmax", "sm-scale": "pinned"}}},
    )))
    assert cfg.loss["blend"]["lambda"] == 0.3
    with pytest.raises(ValueError, match="same target distribution"):
        TrainConfig(**field_kwargs(make_train_config_dummy(
            loss=_loss_cfg(crit="xnce", lambda_=0.3),
            loss1={"targ": "mp", "xnce": {"tsm": {"type": "linear", "sm-scale": "pinned"}}},
            loss2={"targ": "mp", "xnce": {"tsm": {"type": "linear", "sm-scale": "pinned"}}},
        )))
    # the endpoints have one live target: nothing to blend, no error
    assert TrainConfig(**field_kwargs(make_train_config_dummy(loss=_loss_cfg(lambda_=1.0), loss1={"targ": "mp"}, loss2={"targ": "mp"}))).loss["blend"]["lambda"] == 1.0


def test_train_config_rejects_invalid_blend_type_and_unitless(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    loss = _loss_cfg()
    loss["blend"]["type"] = "grad"
    with pytest.raises(ValueError, match="Unknown loss.blend.type"):
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=loss)))
    with pytest.raises(ValueError, match="loss.unitless must be a bool"):
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=_loss_cfg(unitless="yes"))))
    loss = _loss_cfg()
    loss["logits"]["scalars"]["shared"] = "no"
    with pytest.raises(ValueError, match="loss.logits.scalars.shared must be a bool"):
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=loss)))
    loss = _loss_cfg(unitless=True)
    loss["blend"]["type"] = "loss"
    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(loss=loss)))
    assert (cfg.loss["blend"]["type"], cfg.loss["unitless"]) == ("loss", True)


@pytest.mark.parametrize("key, wd_excl", [
    ("opt.wd-excl.text-vocab", {"text-vocab": "flase", "siglip": {"pooling-query": True}}),
    ("opt.wd-excl.siglip.pooling-query", {"text-vocab": True, "siglip": {"pooling-query": 0}}),
])
def test_train_config_rejects_non_bool_wd_excl(monkeypatch: pytest.MonkeyPatch, key, wd_excl) -> None:
    # a misspelled toggle parses as a string, which the optimizer grouping would read as true
    patch_hw(monkeypatch)

    opt = {"wd": 0.2, "wd-excl": wd_excl, "beta1": 0.9, "beta2": 0.98, "eps": 1.0e-6}
    with pytest.raises(ValueError, match=f"{key} must be a bool"):
        TrainConfig(**field_kwargs(make_train_config_dummy(opt=opt)))


def test_train_config_rejects_sim_center_with_geo_under_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    # center: sim under the tiled loss needs the cos mean factorization for an exact global sim mean
    patch_hw(monkeypatch)

    cfg_dict = make_train_config_dummy(loss=_loss_cfg(  # batch_size 8
        sim="geo", logits={"scalars": {"shared": True, "lr-factor": 1.0, "scale": {"init": None}, "bce": {"bias": {"init": None, "freeze": False}}}, "bce": {"center": "sim"}}))
    cfg_dict["hw"]["loss-chunk-size"]["bce"] = 8

    with pytest.raises(ValueError, match="center: sim requires loss.sim: cos"):
        TrainConfig(**field_kwargs(cfg_dict))


def test_train_config_rejects_sim_center_with_geo_under_chunking_bif(monkeypatch: pytest.MonkeyPatch) -> None:
    # bif-bce configs now reach the chunking validations (chunking no longer nulled for them)
    patch_hw(monkeypatch)

    cfg_dict = make_train_config_dummy(loss=_loss_cfg(  # batch_size 8
        crit="bif-bce", sim="geo", logits={"scalars": {"shared": True, "lr-factor": 1.0, "scale": {"init": None}, "bce": {"bias": {"init": None, "freeze": False}}}, "bce": {"center": "sim"}}))
    cfg_dict["hw"]["loss-chunk-size"]["bce"] = 8

    with pytest.raises(ValueError, match="center: sim requires loss.sim: cos"):
        TrainConfig(**field_kwargs(cfg_dict))


def test_train_config_accepts_sim_center_with_geo_under_infonce_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    # loss.logits.bce is inert under InfoNCE, whose tiled loss never centers: no cos requirement there
    patch_hw(monkeypatch)

    cfg_dict = make_train_config_dummy(loss=_loss_cfg(  # batch_size 8
        crit="xnce", sim="geo", logits={"scalars": {"shared": True, "lr-factor": 1.0, "scale": {"init": None}, "bce": {"bias": {"init": None, "freeze": False}}}, "bce": {"center": "sim"}}))
    cfg_dict["loss"]["loss1"]["targ"] = "mp"
    cfg_dict["hw"]["loss-chunk-size"]["xnce"] = 8

    assert TrainConfig(**field_kwargs(cfg_dict)).loss_chunk_size == 8


def _full_loss_cfg(crit="bce", inv_freq_gamma=0.0, class_bal_beta=0.0, lambda_=0.0, unitless=False):
    # loss.yaml's schema in full: the dummy's minimal block lacks the sections the inert rules read
    return {
        "crit": crit, "sim": "cos", "blend": {"lambda": lambda_, "type": "targ"}, "unitless": unitless,
        "xnce": {"block-res": None},
        "bce": {"fosa": False, "targ-mass-neut": False},
        "wting": {
            "cls-imb": {"inv-freq-gamma": inv_freq_gamma, "class-bal-beta": class_bal_beta, "norm": False},
            "focal-gamma": 0.0,
            "bce": {"dsmr": False},
        },
        "logits": {"scalars": {"shared": True, "lr-factor": 1.0, "scale": {"init": None, "freeze": False, "clamp": False},
                               "bce": {"bias": {"init": None, "freeze": False}}},
                   "bce": {"center": None}},
        "vicreg": {"var": {"lambda": 0.0, "c": 0.5}, "decorr": {"lambda-factor": 0.0, "type": "cov"}},
    }


def _full_targ_cfg(targ="mp", tsm_type="softmax"):
    return {"targ": targ, "xnce": {"tsm": {"type": tsm_type, "sm-scale": "pinned"}}}


@pytest.fixture
def fosa_cfg(stub_config_inputs):
    cfg = make_train_config_dummy(loss=_full_loss_cfg(), loss1=_full_targ_cfg("phylo"), loss2=_full_targ_cfg("mp"))
    cfg["model"]["arch"]["model-type"] = "siglip-vitb16"
    cfg["loss"]["bce"]["fosa"] = True
    return cfg


@pytest.mark.parametrize("size, lambda_, bias", [(None, 0.0, None), (4, 1.0, 0.0), (2, 0.0, -1.0)])
def test_fosa_dense_or_tiled_with_one_target(fosa_cfg, size, lambda_, bias):
    # Ordinary BCE's row size is deliberately too large for this batch. FOSA ignores it.
    fosa_cfg["hw"]["loss-chunk-size"].update(bce=16, fosa=size)
    fosa_cfg["loss"]["blend"]["lambda"] = lambda_
    fosa_cfg["loss"]["logits"]["scalars"]["bce"]["bias"] = {"init": bias, "freeze": bias == 0.0}
    fosa_cfg["_overrides"] = {"fosa.offset-root": 0.2, "fosa.sharpness": 16}
    cfg = get_config_train(fosa_cfg)
    assert cfg.loss_chunk_size == cfg.hw.loss_chunk_size["fosa"] == size
    assert cfg.loss["bce"]["fosa"] is True
    assert cfg.fosa == {"offset-root": 0.2, "offset-tips": 0.0, "sharpness": 16, "sim-type": "dot", "loss-weighting": None, "orth": True}
    assert cfg.loss["logits"]["scalars"]["bce"]["bias"] == {"init": bias, "freeze": bias == 0.0}


@pytest.mark.parametrize("sim", ["dot", "cos", "wtd-cos", "mass-scaled", "rms-scaled"])
@pytest.mark.parametrize("weighting", [None, "mass", "rms"])
@pytest.mark.parametrize("orth", [True, False])
def test_fosa_scoring_options_are_independent_overrides(fosa_cfg, sim, weighting, orth):
    fosa_cfg["loss"]["bce"]["fosa"] = False
    fosa_cfg["_overrides"] = {"loss.bce.fosa": True, "fosa.sim-type": sim, "fosa.loss-weighting": weighting,
                              "fosa.orth": orth, "loss.loss1.targ": "sp"}
    cfg = get_config_train(fosa_cfg)
    assert cfg.fosa["sim-type"] == sim and cfg.fosa["loss-weighting"] == weighting
    assert cfg.fosa["orth"] is orth
    assert "loss.bce.targ-mass-neut" in inert_params(cfg)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("init", [None, 0.0, -1.0])
@pytest.mark.parametrize("freeze", [False, True])
def test_fosa_toggle_preserves_bce_bias_settings(fosa_cfg, enabled, init, freeze):
    fosa_cfg["loss"]["logits"]["scalars"]["bce"]["bias"] = {"init": init, "freeze": freeze}
    fosa_cfg["_overrides"] = {"loss.bce.fosa": enabled}
    cfg = get_config_train(fosa_cfg)
    assert cfg.loss["logits"]["scalars"]["bce"]["bias"] == {"init": init, "freeze": freeze}


@pytest.mark.parametrize("key, value, expected", [
    ("init", 0.0, {"init": 0.0, "freeze": False}),
    ("freeze", True, {"init": None, "freeze": True}),
])
def test_fosa_bias_overrides_are_independent(fosa_cfg, key, value, expected):
    fosa_cfg["_overrides"] = {f"loss.logits.scalars.bce.bias.{key}": value}
    cfg = get_config_train(fosa_cfg)
    assert cfg.loss["logits"]["scalars"]["bce"]["bias"] == expected


@pytest.mark.parametrize("orth", [True, False])
def test_fosa_rejects_pos_prevalence_bias_init(fosa_cfg, orth):
    fosa_cfg["_overrides"] = {"fosa.orth": orth, "loss.logits.scalars.bce.bias.init": "pos-prevalence"}
    with pytest.raises(ValueError, match=r"loss\.bce\.fosa.*pos-prevalence"):
        get_config_train(fosa_cfg)


@pytest.mark.parametrize("key, value", [
    ("model.arch.model-type", "clip-vitb16"), ("loss.crit", "bif-bce"), ("loss.crit", "xnce"), ("loss.sim", "geo"),
    ("loss.blend.lambda", 0.4), ("loss.unitless", True), ("loss.logits.bce.center", "sim"),
    ("loss.wting.cls-imb.inv-freq-gamma", 0.5),
    ("loss.wting.cls-imb.class-bal-beta", 0.9), ("loss.wting.focal-gamma", 2.0), ("loss.wting.bce.dsmr", True),
    ("fosa.sim-type", "geo"), ("fosa.sim-type", None), ("fosa.sim-type", False),
    ("fosa.loss-weighting", "null"), ("fosa.loss-weighting", "weighted"), ("fosa.loss-weighting", True),
    ("fosa.orth", 0), ("fosa.orth", 1), ("fosa.orth", "false"), ("fosa.orth", None),
    ("loss.bce.fosa", 1), ("fosa.sharpness", 0), ("fosa.sharpness", float("inf")),
    ("fosa.offset-tips", True), ("fosa.offset-tips", float("nan")),
])
def test_fosa_rejects_invalid_settings(fosa_cfg, key, value):
    with pytest.raises(ValueError, match="fosa"):
        TrainConfig(**field_kwargs(apply_overrides(fosa_cfg, {key: value})))


@pytest.mark.parametrize("size", [0, -2, True, 1.5, 3, "4", 8, 16])
def test_fosa_rejects_invalid_tile_size(fosa_cfg, size):
    fosa_cfg["hw"]["loss-chunk-size"]["fosa"] = size
    with pytest.raises(ValueError, match="loss-chunk-size.fosa"):
        TrainConfig(**field_kwargs(fosa_cfg))


def test_fosa_requires_whole_tiles_per_rank(fosa_cfg, monkeypatch):
    monkeypatch.setattr("utils.config.compute_dataloader_workers_prefetch",
                        lambda **kw: (2, 2, {"n_gpus": 2, "n_cpus": 4, "ram": 32}))
    fosa_cfg["general"]["batch-size"] = 12
    fosa_cfg["hw"]["loss-chunk-size"]["fosa"] = 4
    with pytest.raises(ValueError, match="world_size .* x hardware.loss-chunk-size.fosa"):
        TrainConfig(**field_kwargs(fosa_cfg))


def test_fosa_offsets_must_leave_a_positive_interval(fosa_cfg):
    fosa_cfg["fosa"].update({"offset-root": 0.25, "offset-tips": 0.75})
    with pytest.raises(ValueError, match="sum to less than 1"):
        TrainConfig(**field_kwargs(fosa_cfg))


def test_fosa_accepts_negative_offsets(fosa_cfg):
    fosa_cfg["fosa"].update({"offset-root": -0.1, "offset-tips": -0.25})
    cfg = TrainConfig(**field_kwargs(fosa_cfg))
    assert (cfg.fosa["offset-root"], cfg.fosa["offset-tips"]) == (-0.1, -0.25)


def test_fosa_overrides_are_inert_when_disabled(fosa_cfg):
    fosa_cfg["loss"]["bce"]["fosa"] = False
    cfg = TrainConfig(**field_kwargs(fosa_cfg))
    _check_overrides_live(cfg, {"loss.bce.fosa": False})
    for name in ("sharpness", "offset-root", "offset-tips", "sim-type", "loss-weighting", "orth"):
        with pytest.raises(ValueError, match="loss.bce.fosa is false"):
            _check_overrides_live(cfg, {f"fosa.{name}": 0.2})


def test_get_config_train_rejects_inert_override(monkeypatch: pytest.MonkeyPatch) -> None:
    # loss.loss1.targ mp under loss.blend.lambda 0.0 leaves no live tax / phylo target, so an ht.kernel override is never read:
    # refused even when it restates the baseline's own value -- the value is beside the point -- while the
    # live override alongside it (loss.loss1.targ) goes unmentioned
    patch_hw(monkeypatch)
    cfg_dict = make_train_config_dummy(loss=_full_loss_cfg(), loss1=_full_targ_cfg("mp"), loss2=_full_targ_cfg("phylo"))
    cfg_dict["_overrides"] = {"loss.loss1.targ": "mp", "ht.kernel": cfg_dict["ht"]["kernel"]}

    with pytest.raises(ValueError, match=r"inert override\(s\).*ht\.kernel \(no live target is tax or phylo\)") as excinfo:
        get_config_train(cfg_dict)
    assert "loss.loss1.targ" not in str(excinfo.value)


@pytest.mark.parametrize("live", [{"loss.loss1.targ": "phylo"}, {"loss.blend.lambda": 0.3, "loss.loss2.targ": "phylo"},
                                  {"loss.loss1.targ": "tax"}, {"loss.blend.lambda": 0.3, "loss.loss2.targ": "tax"}])
def test_get_config_train_accepts_override_a_live_hierarchical_target_reads(monkeypatch: pytest.MonkeyPatch, live) -> None:
    patch_hw(monkeypatch)
    cfg_dict = make_train_config_dummy(loss=_full_loss_cfg(), loss1=_full_targ_cfg("mp"), loss2=_full_targ_cfg("phylo"))
    cfg_dict["_overrides"] = {**live, "ht.kernel": "bm"}

    assert get_config_train(cfg_dict).ht["kernel"] == "bm"


def test_get_config_train_inert_override_names_outermost_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    # loss.loss2.xnce.tsm.type is inert both through loss.crit (bce) and through loss.blend.lambda 0.0 (all of loss2):
    # the enclosing cause is the one reported; every inert key is listed
    patch_hw(monkeypatch)
    cfg_dict = make_train_config_dummy(loss=_full_loss_cfg(), loss1=_full_targ_cfg(), loss2=_full_targ_cfg())
    cfg_dict["_overrides"] = {"loss.loss2.xnce.tsm.type": "linear", "loss.loss2.targ": "phylo"}

    with pytest.raises(ValueError) as excinfo:
        get_config_train(cfg_dict)
    msg = str(excinfo.value)
    assert "loss.loss2.xnce.tsm.type (loss.blend.lambda is 0.0)" in msg
    assert "loss.loss2.targ (loss.blend.lambda is 0.0)" in msg


def test_train_config_lets_either_family_train_under_either_criterion(monkeypatch: pytest.MonkeyPatch) -> None:
    # loss.crit's family default (clip -> xnce, siglip -> bce) is a default, not a constraint: a pretrained
    # model can be held fixed across a softmax-vs-sigmoid comparison. What makes that safe is that the logit
    # bias follows the CRITERION (models.py) -- InfoNCE never carries one, a BCE-family loss always does -- so
    # neither crossing puts a pretrained bias under a row softmax or a bias-free head under a sigmoid
    patch_hw(monkeypatch)
    for model_type in ("clip-vitb16", "bioclip", "siglip-vitb16"):
        arch = {"model-type": model_type, "clip": {"non-causal": False}, "siglip": {"vis-proj-head": None}}
        for crit in ("xnce", "bce", "bif-bce"):
            assert TrainConfig(**field_kwargs(make_train_config_dummy(arch=arch, loss=_loss_cfg(crit=crit)))).loss["crit"] == crit


def test_inert_params_clip_lone_bce_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)
    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(crit="bce"), loss1=_full_targ_cfg("mp"), loss2=_full_targ_cfg())))

    inert = inert_params(cfg)
    assert {
        "model.arch.siglip", "model.dropout.siglip", "ht", "loss.loss2",
        "loss.loss1.xnce", "loss.bce.targ-mass-neut", "loss.bce.fosa", "fosa",
        "loss.wting.cls-imb.norm", "loss.logits.scalars.bce.bias.freeze",  # CLIP's fixed 0.0 bias buffer
    } <= inert.keys()
    assert inert["loss.bce.targ-mass-neut"] == "loss.crit is bce"
    assert "loss.loss1" not in inert
    # live: the family's own block, the toggles themselves, the BCE-path logit params under a BCE crit
    _check_overrides_live(cfg, {
        "model.arch.clip.non-causal": True, "model.dropout.patch-dropout": 0.1, "loss.blend.lambda": 0.0, "loss.loss1.targ": "sp",
        "loss.wting.cls-imb.inv-freq-gamma": 0.0, "loss.wting.cls-imb.class-bal-beta": 0.0, "loss.wting.focal-gamma": 0.0,
        "loss.wting.bce.dsmr": False,
        "loss.logits.bce.center": None, "loss.logits.scalars.bce.bias.init": None, "general.aug-type": "light",
    })


def test_inert_params_siglip_infonce_blend(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)
    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(
        arch={"model-type": "siglip-vitb16", "clip": {"non-causal": False}, "siglip": {"vis-proj-head": None}},
        ht={"kernel": "bm", "exp": {"beta": 1.0}, "shuffle": False},
        loss=_full_loss_cfg(crit="xnce", inv_freq_gamma=0.5, lambda_=0.3),
        loss1=_full_targ_cfg("phylo", tsm_type="softmax"),
        loss2=_full_targ_cfg("mp", tsm_type="linear"),
    )))

    inert = inert_params(cfg)
    assert {
        "model.arch.clip", "model.dropout.siglip.proj-head", "ht.exp",
        "loss.bce", "loss.wting.bce", "loss.logits.bce", "loss.logits.scalars.bce", "loss.loss2.xnce.tsm.sm-scale",
    } <= inert.keys()
    assert inert["loss.loss2.xnce.tsm.sm-scale"] == "loss.loss2.xnce.tsm.type is linear"
    assert not {"loss1", "loss2", "loss.loss1.xnce", "loss.loss2.xnce", "loss.wting.cls-imb.norm", "ht"} & inert.keys()
    _check_overrides_live(cfg, {
        "model.dropout.siglip.stoch-depth": 0.1, "ht.kernel": "bm", "ht.shuffle": False, "loss.blend.lambda": 0.5,
        "loss.loss1.xnce.tsm.sm-scale": "pinned1", "loss.wting.cls-imb.inv-freq-gamma": 1.0, "loss.wting.cls-imb.norm": True,
        "loss.loss2.targ": "mp", "loss.loss2.xnce.tsm.type": "softmax", "loss.wting.cls-imb.class-bal-beta": 0.0,
    })


def test_inert_params_wd_excl_needs_a_weight_decay_and_its_pooling_query_a_siglip_model(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    def cfg(model_type, wd):
        return TrainConfig(**field_kwargs(make_train_config_dummy(
            arch={"model-type": model_type, "clip": {"non-causal": False}, "siglip": {"vis-proj-head": None}},
            opt={"wd": wd, "wd-excl": {"text-vocab": True, "siglip": {"pooling-query": True}}, "beta1": 0.9, "beta2": 0.98, "eps": 1.0e-6},
            loss=_full_loss_cfg(), loss1=_full_targ_cfg(), loss2=_full_targ_cfg(),
        )))

    # a SigLIP model under a weight decay reads both toggles
    siglip = cfg("siglip-vitb16", 0.2)
    assert not {"opt.wd-excl", "opt.wd-excl.siglip"} & inert_params(siglip).keys()
    _check_overrides_live(siglip, {"opt.wd-excl.text-vocab": False, "opt.wd-excl.siglip.pooling-query": False})

    # a CLIP model has no pooling query
    clip = cfg("clip-vitb16", 0.2)
    inert = inert_params(clip)
    assert "opt.wd-excl" not in inert and inert["opt.wd-excl.siglip"] == "model.arch.model-type is a CLIP model"
    _check_overrides_live(clip, {"opt.wd-excl.text-vocab": False})
    with pytest.raises(ValueError, match=r"opt.wd-excl.siglip.pooling-query \(model.arch.model-type is a CLIP model\)"):
        _check_overrides_live(clip, {"opt.wd-excl.siglip.pooling-query": False})

    # no weight decay: the whole block is never read, and that is the cause reported for either toggle
    off = cfg("siglip-vitb16", 0.0)
    assert inert_params(off)["opt.wd-excl"] == "opt.wd is 0.0"
    for key in ("opt.wd-excl.text-vocab", "optimizer.wd-excl.siglip.pooling-query"):
        with pytest.raises(ValueError, match=rf"{key} \(opt.wd is 0.0\)"):
            _check_overrides_live(off, {key: False})


@pytest.mark.parametrize("targ, reason", [("sp", "every live target is sp (row mass already 1)"), ("mp", None)])
def test_inert_params_targ_mass_neut_under_bif_bce(monkeypatch: pytest.MonkeyPatch, targ, reason) -> None:
    patch_hw(monkeypatch)
    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(crit="bif-bce"), loss1=_full_targ_cfg(targ), loss2=_full_targ_cfg())))

    assert inert_params(cfg).get("loss.bce.targ-mass-neut") == reason


def test_inert_params_targ_mass_neut_live_when_any_live_target_has_mass(monkeypatch: pytest.MonkeyPatch) -> None:
    # sp + mp blended: the blend's rows carry mass > 1 wherever mp does, so neutralization reads
    patch_hw(monkeypatch)
    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(crit="bif-bce", lambda_=0.3), loss1=_full_targ_cfg("sp"), loss2=_full_targ_cfg("mp"))))

    assert "loss.bce.targ-mass-neut" not in inert_params(cfg)


def test_inert_params_linear_tsm_makes_sm_scale_inert(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)
    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(crit="xnce"), loss1=_full_targ_cfg(tsm_type="linear"), loss2=_full_targ_cfg())))

    inert = inert_params(cfg)
    assert inert["loss.loss1.xnce.tsm.sm-scale"] == "loss.loss1.xnce.tsm.type is linear"
    assert "loss.loss1.xnce" not in inert


def test_inert_params_blend_type_needs_two_targets_and_a_target_dependent_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    # the loss is affine in the target: a loss blend differs from the target blend only through a loss factor
    # that reads the target -- unitless, focal, DSMR, targ-mass-neut -- and only with two live targets
    patch_hw(monkeypatch)
    targs = {"loss1": _full_targ_cfg("mp"), "loss2": _full_targ_cfg("phylo")}

    lone = TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(unitless=True), **targs)))
    assert inert_params(lone)["loss.blend.type"] == "loss.blend.lambda is 0.0 (a lone target)"

    plain = TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(lambda_=0.3), **targs)))
    assert inert_params(plain)["loss.blend.type"].startswith("no target-dependent loss factor is live")

    unit, focal, dsmr = _full_loss_cfg(lambda_=0.3, unitless=True), _full_loss_cfg(lambda_=0.3), _full_loss_cfg(lambda_=0.3)
    focal["wting"]["focal-gamma"] = 2.0
    dsmr["wting"]["bce"]["dsmr"] = True
    for loss in (unit, focal, dsmr):
        assert "loss.blend.type" not in inert_params(TrainConfig(**field_kwargs(make_train_config_dummy(loss=loss, **targs))))
    # DSMR is BCE-only and targ-mass-neut bif-bce-only: neither counts where the criterion never reads it
    loss = _full_loss_cfg(crit="xnce", lambda_=0.3)
    loss["wting"]["bce"]["dsmr"] = loss["bce"]["targ-mass-neut"] = True
    assert "loss.blend.type" in inert_params(TrainConfig(**field_kwargs(make_train_config_dummy(loss=loss, **targs))))
    loss = _full_loss_cfg(crit="bif-bce", lambda_=0.3)
    loss["bce"]["targ-mass-neut"] = True
    assert "loss.blend.type" not in inert_params(TrainConfig(**field_kwargs(make_train_config_dummy(loss=loss, **targs))))


def test_inert_params_separate_logit_scalars_need_a_live_loss_blend(monkeypatch: pytest.MonkeyPatch) -> None:
    # loss.logits.scalars.shared separates the scalars of a loss blend's two terms: a target blend or a lone target is one
    # loss on one set of logits. Separate scalars in turn set the blend types apart with no target-dependent factor on
    patch_hw(monkeypatch)
    targs = {"loss1": _full_targ_cfg("mp"), "loss2": _full_targ_cfg("phylo")}

    def inert(lambda_, blend_type, shared):
        loss = _full_loss_cfg(lambda_=lambda_)
        loss["blend"]["type"], loss["logits"]["scalars"]["shared"] = blend_type, shared
        return inert_params(TrainConfig(**field_kwargs(make_train_config_dummy(loss=loss, **targs))))

    assert inert(0.0, "loss", False)["loss.logits.scalars.shared"] == "loss.blend.lambda is 0.0 (a lone target)"
    assert inert(0.3, "targ", False)["loss.logits.scalars.shared"] == "loss.blend.type is targ (one loss on one set of logits)"
    live = inert(0.3, "loss", False)
    assert "loss.logits.scalars.shared" not in live and "loss.blend.type" not in live
    assert "loss.logits.scalars.shared" not in inert(0.3, "loss", True)  # live, though the blend type it needs is not:
    assert "loss.blend.type" in inert(0.3, "loss", True)         # shared scalars, no target-dependent factor


def test_inert_params_unitless_cancels_cls_imb_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    # L / L.detach() cancels any per-batch scalar on a loss term, cls-imb.norm's weight-mean division included
    patch_hw(monkeypatch)
    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(
        loss=_full_loss_cfg(inv_freq_gamma=0.5, unitless=True), loss1=_full_targ_cfg("mp"), loss2=_full_targ_cfg())))

    assert inert_params(cfg)["loss.wting.cls-imb.norm"].startswith("loss.unitless is true")


@pytest.mark.parametrize("on", [{"inv_freq_gamma": 0.5}, {"class_bal_beta": 0.9}])
def test_inert_params_cls_imb_norm_needs_a_method_on(monkeypatch: pytest.MonkeyPatch, on) -> None:
    # a method is on at a non-zero param: with both at 0.0 there are no class-imbalance weights to normalize
    patch_hw(monkeypatch)
    targs = {"loss1": _full_targ_cfg("mp"), "loss2": _full_targ_cfg()}

    off = TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(), **targs)))
    assert inert_params(off)["loss.wting.cls-imb.norm"].endswith("are both 0.0")
    assert "loss.wting.cls-imb.norm" not in inert_params(TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(**on), **targs))))


def test_train_config_rejects_both_cls_imb_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    # inverse-frequency and class-balanced weighting are alternatives: one on (or neither) is a config, both is not
    patch_hw(monkeypatch)
    targs = {"loss1": _full_targ_cfg("mp"), "loss2": _full_targ_cfg()}

    for on in ({}, {"inv_freq_gamma": 0.5}, {"class_bal_beta": 0.9}):
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(**on), **targs)))
    with pytest.raises(ValueError, match="inv-freq-gamma .* and loss.wting.cls-imb.class-bal-beta .* are both non-zero"):
        TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(inv_freq_gamma=0.5, class_bal_beta=0.9), **targs)))


def _vicreg_cfg(lambda_, c, factor=0.0, type_decorr="cov"):
    vicreg = {"var": {"lambda": lambda_, "c": c}, "decorr": {"lambda-factor": factor, "type": type_decorr}}
    return make_train_config_dummy(loss={**_full_loss_cfg(), "vicreg": vicreg},
                                   loss1=_full_targ_cfg("mp"), loss2=_full_targ_cfg())


@pytest.mark.parametrize("lambda_", [-0.1, True, "0.5", None, float("inf"), float("nan")])
def test_train_config_rejects_invalid_vicreg_var_lambda(monkeypatch: pytest.MonkeyPatch, lambda_) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match=r"loss\.vicreg\.var\.lambda must be a finite number"):
        TrainConfig(**field_kwargs(_vicreg_cfg(lambda_, 0.5)))


@pytest.mark.parametrize("c", [0.0, -0.5, 1.5, True, "0.5", None, float("nan")])
def test_train_config_holds_vicreg_var_c_to_a_fraction_only_under_a_live_penalty(monkeypatch: pytest.MonkeyPatch, c) -> None:
    # c is a fraction of the isotropic std, read only while the penalty is on (lambda != 0.0)
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match=r"loss\.vicreg\.var\.c must be a fraction"):
        TrainConfig(**field_kwargs(_vicreg_cfg(0.25, c)))
    TrainConfig(**field_kwargs(_vicreg_cfg(0.0, c)))


def test_train_config_accepts_a_vicreg_var_lambda_past_one(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_hw(monkeypatch)

    for lambda_, c in ((0.25, 0.5), (3, 1.0), (40.0, 0.01)):
        cfg = TrainConfig(**field_kwargs(_vicreg_cfg(lambda_, c)))
        assert cfg.loss["vicreg"]["var"] == {"lambda": lambda_, "c": c}


def test_inert_params_vicreg_var_c_needs_the_penalty_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # lambda 0.0 switches the variance penalty off: its hinge threshold is then never read, the switch itself always is
    patch_hw(monkeypatch)

    off = TrainConfig(**field_kwargs(_vicreg_cfg(0.0, 0.5)))
    assert inert_params(off)["loss.vicreg.var.c"] == "loss.vicreg.var.lambda is 0.0"
    _check_overrides_live(off, {"loss.vicreg.var.lambda": 0.0})
    with pytest.raises(ValueError, match=r"inert override\(s\).*loss\.vicreg\.var\.c \(loss\.vicreg\.var\.lambda is 0\.0\)"):
        _check_overrides_live(off, {"loss.vicreg.var.c": 0.3})

    on = TrainConfig(**field_kwargs(_vicreg_cfg(0.25, 0.5)))
    assert "loss.vicreg.var.c" not in inert_params(on)
    _check_overrides_live(on, {"loss.vicreg.var.lambda": 0.25, "loss.vicreg.var.c": 0.3})


@pytest.mark.parametrize("factor", [-0.1, True, "0.5", None, float("inf"), float("nan")])
def test_train_config_rejects_invalid_vicreg_decorr_lambda_factor(monkeypatch: pytest.MonkeyPatch, factor) -> None:
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match=r"loss\.vicreg\.decorr\.lambda-factor must be a finite number"):
        TrainConfig(**field_kwargs(_vicreg_cfg(0.25, 0.5, factor)))


def test_train_config_holds_vicreg_decorr_type_to_its_options_only_under_a_live_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    # the type is read only while the decorrelation penalty is on: var.lambda and decorr.lambda-factor both non-zero
    patch_hw(monkeypatch)

    with pytest.raises(ValueError, match=r"Unknown loss\.vicreg\.decorr\.type: 'gram'"):
        TrainConfig(**field_kwargs(_vicreg_cfg(0.25, 0.5, 0.1, "gram")))
    TrainConfig(**field_kwargs(_vicreg_cfg(0.0, 0.5, 0.1, "gram")))
    TrainConfig(**field_kwargs(_vicreg_cfg(0.25, 0.5, 0.0, "gram")))
    for type_decorr in ("cov", "corr"):
        cfg = TrainConfig(**field_kwargs(_vicreg_cfg(0.25, 0.5, 3, type_decorr)))
        assert cfg.loss["vicreg"]["decorr"] == {"lambda-factor": 3, "type": type_decorr}


def test_inert_params_vicreg_decorr_needs_the_variance_penalty_on_and_its_type_a_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    # lambda_decorr = var.lambda * decorr.lambda-factor: var.lambda 0.0 leaves the whole decorr block unread, the
    # factor at 0.0 its type alone -- the factor itself is the penalty's own switch, read whenever var.lambda is on
    patch_hw(monkeypatch)

    var_off = TrainConfig(**field_kwargs(_vicreg_cfg(0.0, 0.5, 0.1)))
    assert inert_params(var_off)["loss.vicreg.decorr"] == "loss.vicreg.var.lambda is 0.0"
    for key, value in (("loss.vicreg.decorr.lambda-factor", 0.1), ("loss.vicreg.decorr.type", "corr")):
        with pytest.raises(ValueError, match=r"inert override\(s\).*loss\.vicreg\.decorr\.\S+ \(loss\.vicreg\.var\.lambda is 0\.0\)"):
            _check_overrides_live(var_off, {key: value})

    factor_off = TrainConfig(**field_kwargs(_vicreg_cfg(0.25, 0.5, 0.0)))
    inert = inert_params(factor_off)
    assert "loss.vicreg.decorr" not in inert
    assert inert["loss.vicreg.decorr.type"] == "loss.vicreg.decorr.lambda-factor is 0.0"
    _check_overrides_live(factor_off, {"loss.vicreg.decorr.lambda-factor": 0.0})
    with pytest.raises(ValueError, match=r"inert override\(s\).*loss\.vicreg\.decorr\.type \(loss\.vicreg\.decorr\.lambda-factor is 0\.0\)"):
        _check_overrides_live(factor_off, {"loss.vicreg.decorr.type": "corr"})

    on = TrainConfig(**field_kwargs(_vicreg_cfg(0.25, 0.5, 0.1)))
    assert not {"loss.vicreg.decorr", "loss.vicreg.decorr.type"} & set(inert_params(on))
    _check_overrides_live(on, {"loss.vicreg.decorr.lambda-factor": 0.1, "loss.vicreg.decorr.type": "corr"})


def test_inert_params_loss1_inert_at_lambda_one(monkeypatch: pytest.MonkeyPatch) -> None:
    # lambda 1.0 leaves loss2's target alone: the primary spec is never read, and only its target counts for ht
    patch_hw(monkeypatch)
    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(loss=_full_loss_cfg(lambda_=1.0), loss1=_full_targ_cfg("phylo"), loss2=_full_targ_cfg("mp"))))

    inert = inert_params(cfg)
    assert inert["loss.loss1"] == "loss.blend.lambda is 1.0"
    assert inert["ht"] == "no live target is tax or phylo"
    assert "loss.loss2" not in inert


def test_inert_params_tax_target_reads_the_htarg_params(monkeypatch: pytest.MonkeyPatch) -> None:
    # a lone tax target reads ht.kernel, ht.shuffle and, under an exp-decay kernel, ht.exp.beta, as a phylo target does
    patch_hw(monkeypatch)
    cfg = TrainConfig(**field_kwargs(make_train_config_dummy(
        ht={"kernel": "ou", "exp": {"beta": 1.0}, "shuffle": False},
        loss=_full_loss_cfg(), loss1=_full_targ_cfg("tax"), loss2=_full_targ_cfg("mp"),
    )))

    assert not {"ht", "ht.exp"} & inert_params(cfg).keys()
    _check_overrides_live(cfg, {"ht.kernel": "laplace", "ht.exp.beta": 2.0, "ht.shuffle": False})


def _make_stats_config_dummy(**overrides):
    config = {
        "spread-type": "std",
        "bold-high": True,
        "ordered": True,
        "heatmap": False,
        "supp-scores": {"primitive": False, "n-shot": False},
        "overrides": False,
        "dpi": 150,
    }
    config.update(yaml_keys(overrides))
    return config


def test_stats_config_rejects_invalid_spread_type() -> None:
    with pytest.raises(ValueError, match="spread-type"):
        StatsConfig(**field_kwargs(_make_stats_config_dummy(spread_type="var")))


def test_stats_config_rejects_unknown_supp_scores_keys() -> None:
    with pytest.raises(ValueError, match="supp-scores"):
        StatsConfig(**field_kwargs(_make_stats_config_dummy(supp_scores={"primitive": False, "nshot": False})))


def _make_study_config_dummy(**overrides):
    config = {
        "active": True,
        "n-trials-screen": 1,
        "n-trials-refine": 5,
        "trainval": False,
        "datasets": ["cub"],
        "baseline-overrides": [],
        "ablation-arms": [[{"loss.loss1.targ": "sp", "name": "sp"}]],
        "hpo-coords": [],
    }
    config.update(yaml_keys(overrides))
    return config


@pytest.mark.parametrize("active", [None, 0, 1, "false", "true"])
def test_study_config_active_takes_a_bool_only(active) -> None:
    # the runners read the switch off the raw yaml too (`active: false`), so a falsy non-bool can't be let through to
    # read as off here and as on there
    with pytest.raises(ValueError, match="active must be true or false"):
        StudyConfig(**field_kwargs(_make_study_config_dummy(active=active)))
    assert StudyConfig(**field_kwargs(_make_study_config_dummy(active=False))).active is False


def test_study_config_rejects_screen_exceeding_refine() -> None:
    # the refine phase tops each pick up FROM its screening trials TO n-trials-refine, so it can't be fewer
    with pytest.raises(ValueError, match="n-trials-screen"):
        StudyConfig(**field_kwargs(_make_study_config_dummy(n_trials_screen=3, n_trials_refine=2)))


def test_study_config_accepts_equal_or_null_refine() -> None:
    assert StudyConfig(**field_kwargs(_make_study_config_dummy(n_trials_screen=3, n_trials_refine=3))).n_trials_refine == 3
    assert StudyConfig(**field_kwargs(_make_study_config_dummy(n_trials_screen=3, n_trials_refine=None))).n_trials_refine is None


def test_study_config_trainval_requires_refine() -> None:
    # the trainval phase trains the refine picks up to their refine-selected checkpoints: nothing to train without refine
    with pytest.raises(ValueError, match="trainval"):
        StudyConfig(**field_kwargs(_make_study_config_dummy(trainval=True, n_trials_refine=None)))
    assert StudyConfig(**field_kwargs(_make_study_config_dummy(trainval=True, n_trials_refine=5))).trainval is True


def test_study_config_baseline_overrides_take_one_value_per_entry() -> None:
    # baseline-overrides is listed as hpo-coords is -- a flat list, ONE override key per entry -- but applies to
    # every trial, so it has nothing to vary over: each key takes one scalar value (a dict value would be a combo
    # group, a list value a combo list), no entry ties two keys together, no mapping in the list's place, and no
    # key is listed twice (under either spelling); an empty list is none. Read back as the {key: value} mapping
    # the list amounts to, in the yaml's order
    for bad in ({"loss": {"crit": "bce"}}, {"general.batch-size": [512, 1_024]}):
        with pytest.raises(ValueError, match="baseline-overrides takes scalar values"):
            StudyConfig(**field_kwargs(_make_study_config_dummy(baseline_overrides=[bad])))
    for bad in ([{"general.batch-size": 1_024, "general.aug-type": "light"}], [[{"general.batch-size": 1_024}]], [{}], {"general.batch-size": 1_024}):
        with pytest.raises(ValueError, match="each baseline-overrides entry must be ONE override key"):
            StudyConfig(**field_kwargs(_make_study_config_dummy(baseline_overrides=bad)))
    with pytest.raises(ValueError, match=r"baseline-overrides lists \['hw.mixed-prec'\] more than once"):
        StudyConfig(**field_kwargs(_make_study_config_dummy(baseline_overrides=[{"hw.mixed-prec": True}, {"hardware.mixed-prec": False}])))
    assert StudyConfig(**field_kwargs(_make_study_config_dummy(baseline_overrides=[]))).baseline_overrides == {}
    cfg = StudyConfig(**field_kwargs(_make_study_config_dummy(baseline_overrides=[{"general.batch-size": 1_024}, {"general.aug-type": "light"}, {"opt.wd": None}])))
    assert list(cfg.baseline_overrides.items()) == [("general.batch-size", 1_024), ("general.aug-type", "light"), ("opt.wd", None)]


def test_study_config_hpo_coords_take_one_variable_per_entry() -> None:
    # hpo-coords is a flat list of sweep variables: each entry ONE override key assigned the non-empty list of
    # values it takes (a one-value list pins it), so the coords are always a full grid -- no scalar value, no
    # entry tying two keys together (a named item included), no combo group, no variable listed twice (under
    # either spelling of its key); an empty list is the no-sweep study
    for bad in ({"lr.init": [2.0e-5], "opt.wd": [0.1]}, {"name": "a", "lr.init": [2.0e-5]}, [{"lr.init": [2.0e-5]}], {}):
        with pytest.raises(ValueError, match="each hpo-coords entry must be ONE override key"):
            StudyConfig(**field_kwargs(_make_study_config_dummy(hpo_coords=[bad])))
    for bad in (2.0e-5, [], None):
        with pytest.raises(ValueError, match="hpo-coords variable 'lr.init' must be assigned a non-empty list"):
            StudyConfig(**field_kwargs(_make_study_config_dummy(hpo_coords=[{"lr.init": bad}])))
    with pytest.raises(ValueError, match=r"hpo-coords lists \['lr.init'\] more than once"):
        StudyConfig(**field_kwargs(_make_study_config_dummy(hpo_coords=[{"lr.init": [2.0e-5]}, {"lr_schedule.init": [2.0e-4]}])))
    assert StudyConfig(**field_kwargs(_make_study_config_dummy(hpo_coords=[]))).hpo_coords == []
    assert StudyConfig(**field_kwargs(_make_study_config_dummy(
        hpo_coords=[{"lr.init": [2.0e-5, 2.0e-4]}, {"opt.wd": [0.1]}]))).hpo_coords == [{"lr.init": [2.0e-5, 2.0e-4]}, {"opt.wd": [0.1]}]


def test_study_config_canonicalizes_override_keys() -> None:
    # a key written under a config file's stem is rewritten to its config.file alias (hardware.x -> hw.x) in
    # every override set, so the names, overrides.json and the alias / inert tables never see two spellings;
    # keys under the alias and unaliased stems (general.yaml's among them) pass through, as does an item's name
    cfg = StudyConfig(**field_kwargs(_make_study_config_dummy(
        baseline_overrides=[{"hardware.mixed-prec": True}, {"ht.shuffle": False}, {"general.batch-size": 512}],
        ablation_arms=[[{"optimizer.wd": 0.1, "model.arch.model-type": "siglip-vitb16", "name": "sig"}, {"opt.wd": 0.2}]],
        hpo_coords=[{"lr_schedule.init": [1.0e-5, 2.0e-5]}],
    )))
    assert cfg.baseline_overrides == {"hw.mixed-prec": True, "ht.shuffle": False, "general.batch-size": 512}
    assert cfg.ablation_arms == [[{"opt.wd": 0.1, "model.arch.model-type": "siglip-vitb16", "name": "sig"}, {"opt.wd": 0.2}]]
    assert cfg.hpo_coords == [{"lr.init": [1.0e-5, 2.0e-5]}]


def test_study_and_campaign_yamls_take_a_param_alias_as_an_override_key(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # an override key may be written as its config.param alias, the name component the param goes by: read as the
    # dot-path it stands for in every override set -- a study's three and its campaign's baseline overrides -- so
    # nothing downstream sees the alias; the param listed under both spellings is still listed twice, and an alias
    # two params share stands for neither. The aliases are those of the tables handed in (the campaign's): the live
    # ones stand in only where none are, and an alias of theirs alone is no key of the campaign's
    aliases = {"config": {"param": {
        "loss.loss1.targ": "T1", "lr.init": "Rate", "hw.mixed-prec": "MP", "opt.wd": "Dup", "opt.beta2": "Dup"}}}
    monkeypatch.setattr(config, "CFG_PARAM_ALIASES", {"general.n-epochs": "Rate", "opt.eps": "Live"})

    cfg = StudyConfig(**field_kwargs(_make_study_config_dummy(
        baseline_overrides=[{"T1": "sp"}, {"general.batch-size": 512}],
        ablation_arms=[[{"MP": True, "name": "amp"}, {"hardware.mixed-prec": False}]],
        hpo_coords=[{"Rate": [1.0e-5, 2.0e-5]}, {"Live": [1.0e-6]}],
    )), aliases=aliases)
    assert cfg.baseline_overrides == {"loss.loss1.targ": "sp", "general.batch-size": 512}
    assert cfg.ablation_arms == [[{"hw.mixed-prec": True, "name": "amp"}, {"hw.mixed-prec": False}]]
    assert cfg.hpo_coords == [{"lr.init": [1.0e-5, 2.0e-5]}, {"Live": [1.0e-6]}]
    assert StudyConfig(**field_kwargs(_make_study_config_dummy(hpo_coords=[{"Rate": [1, 2]}, {"Live": [1.0e-6]}]))).hpo_coords == [
        {"general.n-epochs": [1, 2]}, {"opt.eps": [1.0e-6]}]

    with pytest.raises(ValueError, match=r"baseline-overrides lists \['loss.loss1.targ'\] more than once"):
        StudyConfig(**field_kwargs(_make_study_config_dummy(baseline_overrides=[{"T1": "sp"}, {"loss.loss1.targ": "mp"}])), aliases=aliases)
    with pytest.raises(ValueError, match=r"override key 'Dup' is the alias of 2 params \(opt.wd, opt.beta2\)"):
        StudyConfig(**field_kwargs(_make_study_config_dummy(hpo_coords=[{"Dup": [0.1]}])), aliases=aliases)

    monkeypatch.setattr(config, "paths", {"config": tmp_path})
    fpath = tmp_path / "campaigns" / "camp" / "_baseline_overrides.yaml"
    fpath.parent.mkdir(parents=True)
    fpath.write_text("baseline-overrides:\n  - T1: sp\n  - Rate: 1.0e-5\n")
    assert config.load_camp_baseline_overrides("camp", aliases) == {"loss.loss1.targ": "sp", "lr.init": 1.0e-5}


def test_load_aliases_config_dict_derives_loss2s_aliases_from_loss1s(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # aliases.yaml lists no loss.loss2.* entry: a loss2 param takes its loss1 twin's key alias with a '2' appended and
    # the twin's value aliases, each only where the twin has one; every other entry reads as written, and a
    # loss.loss2.* entry listed in either table is refused
    monkeypatch.setattr(config, "paths", {"config": tmp_path})
    fpath = tmp_path / "harness" / "aliases.yaml"
    fpath.parent.mkdir()
    text = ("config:\n  param:\n    loss.loss1.a: A\n    loss.loss1.b.c: BC\n    lr.init: Rate\n"
            "  param-value:\n    loss.loss1.a:\n      x: X\n    loss.loss1.d:\n      1.0e-5: small\n    lr.init:\n      2: two\n"
            "  universal-value:\n    true: T\n")

    fpath.write_text(text)
    cfg = config.load_aliases_config_dict()["config"]
    assert cfg["param"] == {"loss.loss1.a": "A", "loss.loss1.b.c": "BC", "lr.init": "Rate", "loss.loss2.a": "A2", "loss.loss2.b.c": "BC2"}
    assert cfg["param-value"] == {"loss.loss1.a": {"x": "X"}, "loss.loss1.d": {1.0e-5: "small"}, "lr.init": {2: "two"},
                                  "loss.loss2.a": {"x": "X"}, "loss.loss2.d": {1.0e-5: "small"}}
    assert cfg["universal-value"] == {True: "T"}

    in_param = text.replace("  param-value:", "    loss.loss2.a: Other\n  param-value:")
    in_param_value = text.replace("  universal-value:", "    loss.loss2.a:\n      x: Y\n  universal-value:")
    for listed in (in_param, in_param_value):
        fpath.write_text(listed)
        with pytest.raises(ValueError, match=r"aliases.yaml lists \['loss.loss2.a'\]"):
            config.load_aliases_config_dict()


def test_the_hardware_config_is_hardware_yaml_less_the_job_chains_settings(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # config/harness/hardware.yaml holds the hardware params and, per cluster, a section of that cluster's settings:
    # its params like any other (allow-mixed-gpus) and the job chain's, which are no part of a campaign's config --
    # the hardware config, what a campaign freezes and HardwareConfig is built from, is the file less those
    monkeypatch.setattr(config, "paths", {"config": tmp_path})
    monkeypatch.setattr(config, "CLUSTER_SECTIONS", {"cluster-a": "sec-a", "cluster-b": "sec-b"})
    (tmp_path / "harness").mkdir()
    (tmp_path / "harness" / "hardware.yaml").write_text(
        "mixed-prec: true\nmax-retries: 3\n"
        "sec-a: {allow-mixed-gpus: true, job-chain: {max-jobs: 1}}\n"
        "sec-b: {allow-mixed-gpus: false, job-chain: {max-jobs: 2}}\n")

    assert config.load_hardware_config_dict() == {"mixed-prec": True, "max-retries": 3, "sec-a": {"allow-mixed-gpus": True},
                                                  "sec-b": {"allow-mixed-gpus": False}}


def test_load_camp_baseline_overrides_reads_the_campaigns_list_as_a_studys(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # config/campaigns/CAMP/_baseline_overrides.yaml holds a `baseline-overrides` list written as a study yaml's:
    # read back as the same {key: value} mapping, keys in their cfg-key spelling, and held to the same rules
    monkeypatch.setattr(config, "paths", {"config": tmp_path})
    fpath = tmp_path / "campaigns" / "camp" / "_baseline_overrides.yaml"
    fpath.parent.mkdir(parents=True)

    fpath.write_text("baseline-overrides:\n  - hardware.mixed-prec: false\n  - general.batch-size: 512\n")
    assert config.load_camp_baseline_overrides("camp") == {"hw.mixed-prec": False, "general.batch-size": 512}
    fpath.write_text("baseline-overrides: []\n")
    assert config.load_camp_baseline_overrides("camp") == {}
    fpath.write_text("baseline-overrides:\n  - general.batch-size: [512, 1024]\n")
    with pytest.raises(ValueError, match="baseline-overrides takes scalar values"):
        config.load_camp_baseline_overrides("camp")


def _snapshot(dev: bool = False) -> dict:
    """A stand-in frozen config snapshot: `train`, and one section per other config file -- model_specific's and
    dev's keys dot-paths of their own, as in the files -- with no baseline overrides on record, and no live params."""
    return {
        "train": {"general": {"n-epochs": 1, "batch-size": 2}, "opt": {"wd": 0.1, "beta2": 0.9}, "lr": {"warmup": 0.1}, "split": {"split": "s"},
                  "operational": {"dev": dev}},
        "hardware": {"mixed-prec": True, "act-chkpt": True},
        "htargs": {"kernel": "k0", "shuffle": False},
        "reporting": {"logging": True, "eval": {"joint": False}},
        "manifold_viz": {"n-seeds": 1},
        "model_specific": {"clip": {"opt.wd": 0.2, "opt.beta2": 0.98}},
        "dataset_specific": {"cub": {"general.n-epochs": 100}},
        "dev": {"general.batch-size": 3, "lr.warmup": 0.0},
        "baseline_overrides": {},
        "live": {},
    }


def test_apply_baseline_overrides_sets_each_key_in_the_section_it_addresses() -> None:
    # a baseline override reaches every config file the snapshot holds: general.yaml's fields and its sibling files'
    # land in `train`, any other file's in its own section -- addressed under the file's stem or its alias, a field
    # whose own name is a dot-path (model_specific's, dev's) included -- and nothing else moves. The set goes on
    # record; the snapshot handed in is left as it was
    snapshot = _snapshot()
    overrides = {"general.n-epochs": 9, "opt.wd": 0.5, "hw.mixed-prec": False, "ht.kernel": "k9", "reporting.eval.joint": True,
                 "manifold_viz.n-seeds": 4, "model_specific.clip.opt.wd": 0.3, "dataset_specific.cub.general.n-epochs": 7, "dev.lr.warmup": 0.5}

    out = config.apply_baseline_overrides(snapshot, overrides)

    assert out == {
        "train": {"general": {"n-epochs": 9, "batch-size": 2}, "opt": {"wd": 0.5, "beta2": 0.9}, "lr": {"warmup": 0.1}, "split": {"split": "s"},
                  "operational": {"dev": False}},
        "hardware": {"mixed-prec": False, "act-chkpt": True},
        "htargs": {"kernel": "k9", "shuffle": False},
        "reporting": {"logging": True, "eval": {"joint": True}},
        "manifold_viz": {"n-seeds": 4},
        "model_specific": {"clip": {"opt.wd": 0.3, "opt.beta2": 0.98}},
        "dataset_specific": {"cub": {"general.n-epochs": 7}},
        "dev": {"general.batch-size": 3, "lr.warmup": 0.5},
        "baseline_overrides": overrides,
        "live": {},
    }
    assert snapshot == _snapshot()
    assert config.apply_baseline_overrides(snapshot, {"hardware.mixed-prec": False})["hardware"]["mixed-prec"] is False  # the stem, as the alias
    assert config.apply_baseline_overrides(snapshot, {}) == snapshot


def test_apply_baseline_overrides_reaches_only_declared_fields() -> None:
    # an override replaces a declared field, whichever config file holds it: one that addresses none raises -- an
    # undeclared field of any section, a sibling file's field left unprefixed, and the record of the overrides
    # itself, which is no config file
    for key in ("opt.l2-reg", "hw.mixed-precision", "ht.kernels", "reporting.loging", "model_specific.clip.opt.momentum",
                "dataset_specific.leps.general.n-epochs", "mixed-prec", "n-epochs", "baseline_overrides.general.n-epochs"):
        with pytest.raises(ValueError, match=f"Unknown override key '{key}'"):
            config.apply_baseline_overrides(_snapshot(), {key: 0})


def test_apply_baseline_overrides_lays_a_studys_set_over_its_campaigns() -> None:
    # a study's baseline overrides are laid over the snapshot its campaign's went into: where both set a param the
    # study's value holds, and the record is the campaign's set with the study's laid over it -- every baseline
    # override in play for the study's trials
    camp = config.apply_baseline_overrides(_snapshot(), {"general.n-epochs": 9, "hw.mixed-prec": False})
    study = config.apply_baseline_overrides(camp, {"general.n-epochs": 5, "reporting.logging": False})

    assert (study["train"]["general"]["n-epochs"], study["hardware"]["mixed-prec"], study["reporting"]["logging"]) == (5, False, False)
    assert study["baseline_overrides"] == {"general.n-epochs": 5, "hw.mixed-prec": False, "reporting.logging": False}
    assert camp["baseline_overrides"] == {"general.n-epochs": 9, "hw.mixed-prec": False} and camp["train"]["general"]["n-epochs"] == 9


def test_apply_baseline_overrides_leaves_the_dev_overrides_on_top() -> None:
    # with operational.dev on, dev.yaml's overrides are laid over every trial's config (get_config_train): the
    # snapshot shows a baseline override of a param they set the way the trial will see it -- dev's value, and the
    # dev split -- while one they don't set holds. A baseline override that switches dev on brings them in too, and
    # one of dev.yaml's own values goes into the fold; switching dev off over a snapshot they are folded into is
    # refused, since they can't be folded out again
    out = config.apply_baseline_overrides(_snapshot(dev=True), {"general.batch-size": 8, "general.n-epochs": 9})
    assert (out["train"]["general"]["batch-size"], out["train"]["general"]["n-epochs"], out["train"]["split"]["split"]) == (3, 9, "dev")

    out = config.apply_baseline_overrides(_snapshot(dev=False), {"operational.dev": True})
    assert (out["train"]["general"]["batch-size"], out["train"]["lr"]["warmup"], out["train"]["split"]["split"]) == (3, 0.0, "dev")
    out = config.apply_baseline_overrides(_snapshot(dev=False), {"general.batch-size": 8})
    assert (out["train"]["general"]["batch-size"], out["train"]["split"]["split"]) == (8, "s")
    out = config.apply_baseline_overrides(_snapshot(dev=True), {"dev.general.batch-size": 5})
    assert out["train"]["general"]["batch-size"] == 5

    with pytest.raises(ValueError, match="operational.dev can't be switched off by a baseline override"):
        config.apply_baseline_overrides(_snapshot(dev=True), {"operational.dev": False})


def _live_snapshot(*live_params: str) -> dict:
    """The stand-in snapshot with `live_params` its live params, at the values it holds."""
    snapshot = _snapshot()
    return {**snapshot, "live": config.live_group(snapshot, list(live_params))}


def test_live_group_holds_the_listed_params_at_their_file_values() -> None:
    # config/harness/live.yaml lists params as dot-paths written the way an override key is: the live group holds
    # each at the value its config file has, nested as the snapshot's sections are -- a field of general.yaml or its
    # sibling files under `train`, any other file's under its own section, a dot-path that names a section standing
    # for every param under it. A path that addresses no config field raises
    sections = _snapshot()
    group = config.live_group(sections, ["general.n-epochs", "hw.mixed-prec", "reporting.eval", "model_specific.clip.opt.wd", "lr"])

    assert group == {"train": {"general": {"n-epochs": 1}, "lr": {"warmup": 0.1}}, "hardware": {"mixed-prec": True},
                     "reporting": {"eval": {"joint": False}}, "model_specific": {"clip": {"opt.wd": 0.2}}}
    assert config.live_group(sections, []) == {} and sections == _snapshot()
    for key in ("hw.mixed-precision", "n-epochs", "live.train"):
        with pytest.raises(ValueError, match=f"Unknown live param '{key}'"):
            config.live_group(sections, [key])


def test_a_snapshot_is_held_on_disk_as_its_frozen_and_its_live_params(tmp_path) -> None:
    # on disk a snapshot is {frozen, live}: every param in exactly one of the two groups, both nested as the
    # sections are -- and read back it is one config again, the live params in their places, with the live group
    # alongside to say which they are
    snapshot = _live_snapshot("general.n-epochs", "hw.mixed-prec", "reporting.eval")

    on_disk = config.split_snapshot(snapshot)

    assert list(on_disk) == ["frozen", "live"]
    assert on_disk["live"] == {"train": {"general": {"n-epochs": 1}}, "hardware": {"mixed-prec": True}, "reporting": {"eval": {"joint": False}}}
    assert on_disk["frozen"]["train"]["general"] == {"batch-size": 2} and on_disk["frozen"]["hardware"] == {"act-chkpt": True}
    assert on_disk["frozen"]["reporting"] == {"logging": True, "eval": {}} and "live" not in on_disk["frozen"]
    assert on_disk["frozen"]["htargs"] == snapshot["htargs"]  # a section with no live param is frozen whole
    save_json(on_disk, tmp_path / "snapshot.json")
    assert config.load_snapshot(tmp_path / "snapshot.json") == snapshot


def test_reread_live_takes_the_live_params_as_their_files_read_now() -> None:
    # the live params are re-read off the config files that hold them; the frozen ones are not, whatever those
    # files read by now. Nothing to take up when none of them reads differently, and a live param its file no
    # longer declares raises: the caller keeps the values in force
    snapshot = _live_snapshot("general.n-epochs", "hw.mixed-prec")
    files = {"train": {"general": {"n-epochs": 7, "batch-size": 64}}, "hardware": {"mixed-prec": True, "act-chkpt": False}}

    out = config.reread_live(snapshot, files)

    assert out["train"]["general"] == {"n-epochs": 7, "batch-size": 2} and out["hardware"] == {"mixed-prec": True, "act-chkpt": True}
    assert out["live"] == {"train": {"general": {"n-epochs": 7}}, "hardware": {"mixed-prec": True}}
    assert snapshot == _live_snapshot("general.n-epochs", "hw.mixed-prec")  # a new snapshot: the one handed in is left as it was
    assert config.reread_live(out, files) is None
    with pytest.raises(KeyError):
        config.reread_live(snapshot, {"train": {"general": {"batch-size": 64}}, "hardware": files["hardware"]})


def test_apply_baseline_overrides_refuses_a_live_param() -> None:
    # a live param's value is its config file's, re-read as the campaign runs: a baseline override would be undone
    # by the next re-read, so one that sets a live param -- the param itself, one under a live section, or a
    # section that holds one -- is refused. The frozen params are overridden as ever, and the live group goes
    # through as it is: a study's snapshot has its campaign's live params
    snapshot = _live_snapshot("general.n-epochs", "reporting.eval")
    for key in ("general.n-epochs", "reporting.eval.joint", "reporting.eval", "general"):
        with pytest.raises(ValueError, match=f"baseline override '{key}' sets a live param"):
            config.apply_baseline_overrides(snapshot, {key: 0})

    out = config.apply_baseline_overrides(snapshot, {"general.batch-size": 8, "reporting.logging": False})
    assert out["train"]["general"] == {"n-epochs": 1, "batch-size": 8} and out["reporting"] == {"logging": False, "eval": {"joint": False}}
    assert out["live"] == snapshot["live"]


def test_without_live_drops_the_live_params_a_config_has() -> None:
    # two configs are compared less their live params (a coord's config.json: utils.train.ArtifactManager.save_metadata_coord):
    # the live group's params are dropped where the config has them, and it is no matter where it doesn't
    live = {"general": {"n-epochs": 1}, "hw": {"mixed-prec": True}, "lr": {"warmup": 0.1}}
    cfg_dict = {"general": {"n-epochs": 9, "batch-size": 2}, "hw": {"mixed-prec": False}, "opt": {"wd": 0.1}}

    assert config.without_live(cfg_dict, live) == {"general": {"batch-size": 2}, "hw": {}, "opt": {"wd": 0.1}}
    assert cfg_dict["general"] == {"n-epochs": 9, "batch-size": 2}  # a copy


def test_apply_overrides_reaches_a_field_whose_own_name_is_a_dot_path() -> None:
    # model_specific.yaml's and dev.yaml's keys are dot-paths themselves: a path names such a field by its whole
    # name, under the section that holds it, while a nested field of the same spelling elsewhere is still walked to
    base = {"clip": {"opt.wd": 0.2, "loss.crit": "xnce"}, "opt": {"wd": 0.1}}

    out = apply_overrides(base, {"clip.opt.wd": 0.3, "opt.wd": 0.5})

    assert out == {"clip": {"opt.wd": 0.3, "loss.crit": "xnce"}, "opt": {"wd": 0.5}}
    with pytest.raises(ValueError, match=r"Unknown override key 'clip\.opt\.beta2': 'clip\.opt' is not a config field"):
        apply_overrides(base, {"clip.opt.beta2": 0.9})


def test_get_config_train_checks_baseline_overrides_for_inert_ones_with_the_arms_and_coords(monkeypatch: pytest.MonkeyPatch) -> None:
    # the campaign's and the study's baseline overrides are part of the config a trial is built from already, so
    # only their keys ride along (`baseline-overrides`) -- held to the rule the arm's and coord's are, against the
    # config all four levels add up to: an ht.kernel baseline override is never read under an arm that leaves no
    # live tax / phylo target, and is read under one that sets one. An override of a config file no inert rule covers
    # (hardware, reporting) is never refused
    patch_hw(monkeypatch)

    def cfg_dict(targ: str) -> dict:
        cfg_dict = make_train_config_dummy(loss=_full_loss_cfg(), loss1=_full_targ_cfg("mp"), loss2=_full_targ_cfg("phylo"))
        cfg_dict["baseline-overrides"] = {"ht.kernel": cfg_dict["ht"]["kernel"], "hw.mixed-prec": True, "reporting.logging": False}
        cfg_dict["_overrides"] = {"loss.loss1.targ": targ}
        return cfg_dict

    with pytest.raises(ValueError, match=r"inert override\(s\).*ht\.kernel \(no live target is tax or phylo\)") as excinfo:
        get_config_train(cfg_dict("mp"))
    assert not any(key in str(excinfo.value) for key in ("hw.mixed-prec", "reporting.logging", "loss.loss1.targ"))
    assert get_config_train(cfg_dict("phylo")).loss["loss1"]["targ"] == "phylo"


def test_train_config_rejects_chkpt_stop_out_of_range(monkeypatch: pytest.MonkeyPatch) -> None:
    # chkpt_stop is a checkpoint index, 0..n_chkpts (the dummy's n_chkpts is 10); null runs to example_volume
    patch_hw(monkeypatch)

    for chkpt_stop in (-1, 11):
        with pytest.raises(ValueError, match="chkpt-stop"):
            TrainConfig(**field_kwargs(make_train_config_dummy(chkpt_stop=chkpt_stop)))
    assert TrainConfig(**field_kwargs(make_train_config_dummy(chkpt_stop=10))).chkpt_stop == 10
    # 0 is the base eval: the trial trains not at all and delivers the pretrained weights (train.py)
    assert TrainConfig(**field_kwargs(make_train_config_dummy(chkpt_stop=0))).chkpt_stop == 0
    assert TrainConfig(**field_kwargs(make_train_config_dummy())).chkpt_stop is None
