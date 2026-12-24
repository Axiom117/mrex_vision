import ast
from pathlib import Path

import numpy as np

from mrex_vision import __version__
from mrex_vision.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = REPO_ROOT / "src" / "mrex_vision"
FORBIDDEN_IN_CORE_AND_PIPELINES = {"cv2", "torch", "ultralytics", "pypylon"}


def test_version_is_semver():
    parts = __version__.split(".")
    assert len(parts) == 3 and all(part.isdigit() for part in parts)


def test_cli_info(capsys):
    assert main(["info"]) == 0
    output = capsys.readouterr().out
    assert "mrex_vision" in output
    assert "embryo" in output


def test_cli_check_config_accepts_default(capsys):
    default_config = REPO_ROOT / "configs" / "vision.default.yaml"
    assert main(["check-config", str(default_config)]) == 0
    assert capsys.readouterr().out.strip() == "ok"


def test_cli_check_config_rejects_invalid(tmp_path, capsys):
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("cameras: {}\n", encoding="utf-8")
    assert main(["check-config", str(invalid)]) == 1
    assert "invalid" in capsys.readouterr().err


def test_core_and_pipelines_do_not_import_third_party_vision_libraries():
    for layer in ("core", "pipelines"):
        for path in (PACKAGE_ROOT / layer).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                imported: list[str] = []
                if isinstance(node, ast.Import):
                    imported = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported = [node.module.split(".")[0]]
                forbidden = FORBIDDEN_IN_CORE_AND_PIPELINES.intersection(imported)
                assert not forbidden, f"{path} imports forbidden libraries: {sorted(forbidden)}"


def test_cli_run_embryo_camera_stops_after_frames(tmp_path, monkeypatch, capsys):
    from mrex_vision.backends import sources
    from mrex_vision.backends.detection import yolo_obb
    from mrex_vision.core.types import ImageFrame

    class _FakeSource:
        fps = 10.0

        def __init__(self, config):
            self.config = config
            self.opened = False
            self.closed = False
            self._seq = 0

        def open(self):
            self.opened = True

        def read(self):
            seq = self._seq
            self._seq += 1
            return ImageFrame(
                image=np.zeros((8, 8, 3), dtype=np.uint8), timestamp_ns=seq, seq=seq
            )

        def close(self):
            self.closed = True

    class _FakeDetector:
        class_names = {0: "Embryo"}

        def __init__(self, weights, **kwargs):
            self.weights = weights

        def detect(self, frame):
            return []

    created = {}

    def fake_create_source(source_config, **kwargs):
        created["config"] = dict(source_config)
        created["source"] = _FakeSource(source_config)
        return created["source"]

    monkeypatch.setattr(sources, "create_source", fake_create_source)
    monkeypatch.setattr(yolo_obb, "YoloObbDetector", _FakeDetector)

    code = main(
        [
            "run",
            "embryo",
            "--camera",
            "--weights",
            str(tmp_path / "model.pt"),
            "--frames",
            "2",
        ]
    )
    assert code == 0
    assert created["config"] == {"kind": "basler", "exposure_us": 10000, "gain": 0.0}
    assert created["source"].opened and created["source"].closed
    output = capsys.readouterr().out
    assert "frame 0" in output
    assert "frame 1" in output
    assert "frame 2" not in output
