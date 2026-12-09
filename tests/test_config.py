from pathlib import Path

import pytest

from phishbench.config import CONFIGS_DIR, load_config

EXPECTED_CONFIGS = ["data", "logreg", "xgboost", "distilbert", "llm"]


@pytest.mark.parametrize("name", EXPECTED_CONFIGS)
def test_configs_load(name: str) -> None:
    config = load_config(name)
    assert isinstance(config, dict)
    assert config


def test_split_ratios_sum_to_one() -> None:
    split = load_config("data")["split"]
    assert split["train"] + split["val"] + split["test"] == pytest.approx(1.0)


def test_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("does-not-exist")


def test_configs_dir_exists() -> None:
    assert Path(CONFIGS_DIR).is_dir()
