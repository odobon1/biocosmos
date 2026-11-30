import pytest

from utils.config import get_config_hardware, get_config_train, load_train_config_dict


@pytest.mark.integration
def test_get_config_hardware_loads_yaml() -> None:
    cfg = get_config_hardware()

    assert hasattr(cfg, "mixed_prec")
    assert hasattr(cfg, "act_chkpt")


@pytest.mark.integration
def test_get_config_train_loads_repo_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "utils.config.compute_dataloader_workers_prefetch",
        lambda *args, **kwargs: (2, 2, {"n_gpus": 1, "n_cpus": 4, "ram": 32}),
    )

    cfg_dict = load_train_config_dict()
    cfg_dict.update({"campaign": "test", "study": "test", "phase": "screen", "arm": "test", "coord": "test", "seed": 42, "dataset": "cub"})

    cfg = get_config_train(cfg_dict)

    assert cfg.hw
    # the shipped default model-type is clip-vitb16 -> clip's model-specific opt defaults resolve
    assert cfg.opt["wd"] == 0.2
    assert cfg.opt["beta2"] == 0.98


@pytest.mark.integration
def test_get_config_train_resolves_clip_model_opt_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "utils.config.compute_dataloader_workers_prefetch",
        lambda *args, **kwargs: (2, 2, {"n_gpus": 1, "n_cpus": 4, "ram": 32}),
    )

    cfg_dict = load_train_config_dict()
    cfg_dict.update({"campaign": "test", "study": "test", "phase": "screen", "arm": "test", "coord": "test", "seed": 42, "dataset": "cub"})
    cfg_dict["model"]["arch"]["model-type"] = "clip-vitb16"
    cfg_dict["opt"]["wd"] = None
    cfg_dict["opt"]["beta2"] = None

    cfg = get_config_train(cfg_dict=cfg_dict)

    assert cfg.opt["wd"] == 0.2
    assert cfg.opt["beta2"] == 0.98
