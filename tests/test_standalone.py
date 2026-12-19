import ast
from pathlib import Path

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
