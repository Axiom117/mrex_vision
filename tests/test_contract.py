"""Contract and plugin lifecycle tests (skipped when mrex-contracts is absent)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _manifest() -> dict:
    return yaml.safe_load((REPO_ROOT / "manifest.yaml").read_text(encoding="utf-8"))


def test_manifest_declares_required_fields():
    manifest = _manifest()
    assert manifest["manifest_version"] == "1.0"
    assert manifest["plugin_id"] == "execution.vision"
    assert manifest["domain"] == "execution"
    assert manifest["runtime"] == "python_inproc"
    assert manifest["entry"] == "mrex_vision.plugin:VisionPlugin"
    assert re.fullmatch(r"\d+\.\d+\.\d+", manifest["contract_version"])
    assert manifest["contract_version"].startswith("0.1.")
    assert set(manifest["profiles"]) == {"production", "rehearsal", "test"}
    assert manifest["capabilities"]
    assert (REPO_ROOT / manifest["config_schema"]).is_file()


class _FakeContext:
    def __init__(self, config: dict) -> None:
        self.plugin_id = "execution.vision"
        self.config = config
        self.contracts_dir = REPO_ROOT


def test_plugin_implements_iplugin_protocol():
    mrex_contracts = pytest.importorskip("mrex_contracts")
    from mrex_vision.plugin import VisionPlugin

    assert isinstance(VisionPlugin(), mrex_contracts.IPlugin)


def test_plugin_lifecycle_is_idempotent():
    pytest.importorskip("mrex_contracts")
    from mrex_vision.config import load_config
    from mrex_vision.plugin import VisionPlugin

    config = load_config(REPO_ROOT / "configs" / "vision.default.yaml")
    plugin = VisionPlugin()
    plugin.initialize(_FakeContext(config))
    assert not plugin.health_check().is_healthy

    plugin.start()
    assert plugin.health_check().is_healthy

    plugin.stop()
    plugin.stop()
    assert not plugin.health_check().is_healthy


def test_plugin_rejects_invalid_config():
    pytest.importorskip("mrex_contracts")
    from mrex_vision.config import ConfigError
    from mrex_vision.plugin import VisionPlugin

    plugin = VisionPlugin()
    with pytest.raises(ConfigError):
        plugin.initialize(_FakeContext({"cameras": {}, "pipelines": {}}))
    status = plugin.health_check()
    assert status.code == "config_invalid"
    assert not status.is_healthy
