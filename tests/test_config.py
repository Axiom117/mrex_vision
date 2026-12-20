import copy
from pathlib import Path
from typing import Any

import pytest

from mrex_vision.config import (
    ConfigError,
    expand_env,
    load_config,
    validate_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "vision.default.yaml"


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def test_default_config_is_valid():
    config = load_config(DEFAULT_CONFIG)
    assert config["cameras"]["ccd"]["source"]["kind"] == "basler"
    assert config["pipelines"]["embryo"]["detector"]["backend"] == "yolo_obb"


@pytest.mark.parametrize("profile", ["production", "rehearsal", "test"])
def test_profiles_are_valid_overlays(profile):
    base = load_config(DEFAULT_CONFIG)
    merged = _deep_merge(base, _partial_yaml(profile))
    validate_config(merged)


def _partial_yaml(profile: str) -> dict[str, Any]:
    import yaml

    path = REPO_ROOT / "configs" / "profiles" / f"{profile}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_validate_config_rejects_unknown_backend():
    config = copy.deepcopy(load_config(DEFAULT_CONFIG))
    config["pipelines"]["embryo"]["detector"]["backend"] = "hog"
    with pytest.raises(ConfigError, match="config validation failed"):
        validate_config(config)


def test_default_config_ignores_non_target_embryo_labels():
    detector = load_config(DEFAULT_CONFIG)["pipelines"]["embryo"]["detector"]
    assert detector["ignored_labels"] == ["Embryo_shriveled"]
    assert detector["reject_overlapping"] is True


def test_validate_config_rejects_duplicate_ignored_labels():
    config = copy.deepcopy(load_config(DEFAULT_CONFIG))
    config["pipelines"]["embryo"]["detector"]["ignored_labels"] = ["Embryo", "Embryo"]
    with pytest.raises(ConfigError, match="config validation failed"):
        validate_config(config)


def test_validate_config_rejects_missing_section():
    config = copy.deepcopy(load_config(DEFAULT_CONFIG))
    del config["cameras"]["mechanism"]
    with pytest.raises(ConfigError, match="config validation failed"):
        validate_config(config)


def test_expand_env_resolves_placeholders(monkeypatch):
    monkeypatch.setenv("MREX_TEST_DIR", "/tmp/mrex")
    expanded = expand_env({"path": "${MREX_TEST_DIR}/model.pt", "items": ["${MREX_TEST_DIR}", 1]})
    assert expanded == {"path": "/tmp/mrex/model.pt", "items": ["/tmp/mrex", 1]}


def test_expand_env_rejects_missing_variable(monkeypatch):
    monkeypatch.delenv("MREX_MISSING_VAR", raising=False)
    with pytest.raises(ConfigError, match="MREX_MISSING_VAR"):
        expand_env({"path": "${MREX_MISSING_VAR}/x"})


def test_load_config_expands_when_requested(monkeypatch):
    monkeypatch.setenv("MREX_MODEL_DIR", "/opt/mrex/models")
    config = load_config(DEFAULT_CONFIG, expand=True)
    assert config["pipelines"]["embryo"]["detector"]["weights"] == "/opt/mrex/models/embryo_obb.pt"
