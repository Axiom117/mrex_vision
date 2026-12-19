"""Configuration loading, environment expansion and JSON Schema validation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ConfigError(ValueError):
    """Raised when a vision configuration cannot be loaded or validated."""


def default_schema_path() -> Path:
    """Locate ``configs/vision.schema.json`` (override with ``MREX_VISION_SCHEMA``)."""
    override = os.environ.get("MREX_VISION_SCHEMA")
    if override:
        return Path(override)
    candidate = Path(__file__).resolve().parents[2] / "configs" / "vision.schema.json"
    if candidate.is_file():
        return candidate
    raise ConfigError("cannot locate configs/vision.schema.json; set MREX_VISION_SCHEMA")


def expand_env(value: Any) -> Any:
    """Recursively replace ``${VAR}`` placeholders with environment values."""

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise ConfigError(f"environment variable '{name}' is not set")
        return os.environ[name]

    if isinstance(value, str):
        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, Mapping):
        return {key: expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env(item) for item in value]
    if isinstance(value, tuple):
        return tuple(expand_env(item) for item in value)
    return value


def load_config_file(path: str | Path) -> dict[str, Any]:
    import yaml

    config_path = Path(path)
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read config '{config_path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config '{config_path}' must contain a mapping")
    return data


def validate_config(config: Mapping[str, Any], schema_path: str | Path | None = None) -> None:
    """Validate ``config`` against the module's JSON Schema."""
    import json

    from jsonschema import Draft202012Validator, SchemaError

    path = Path(schema_path) if schema_path is not None else default_schema_path()
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
    except (OSError, ValueError, SchemaError) as exc:
        raise ConfigError(f"invalid config schema '{path}': {exc}") from exc

    validator = Draft202012Validator(schema)
    problems = sorted(validator.iter_errors(dict(config)), key=lambda err: list(err.absolute_path))
    if problems:
        details = "; ".join(
            f"{'/'.join(str(part) for part in err.absolute_path) or '<root>'}: {err.message}"
            for err in problems
        )
        raise ConfigError(f"config validation failed: {details}")


def load_config(
    path: str | Path,
    *,
    schema_path: str | Path | None = None,
    expand: bool = False,
) -> dict[str, Any]:
    """Load and validate a config document, optionally expanding ``${VAR}``."""
    config = load_config_file(path)
    if expand:
        config = expand_env(config)
    validate_config(config, schema_path)
    return config
