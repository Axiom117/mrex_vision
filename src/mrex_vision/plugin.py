"""L1 plugin entry point for the ``execution.vision`` module."""

from __future__ import annotations

from typing import Any, Mapping

from mrex_contracts import HealthState, HealthStatus, KernelContext

from . import __version__
from .config import ConfigError, validate_config


class VisionPlugin:
    """Lifecycle shell for the vision plugin.

    ``initialize`` validates the plugin-scoped configuration; ``start`` and
    ``stop`` toggle the running flag. Camera workers and pipeline wiring are
    added in the later implementation phases (see 6.6).
    """

    def __init__(self) -> None:
        self._context: KernelContext | None = None
        self._config: dict[str, Any] = {}
        self._running = False
        self._last_error: tuple[str, str] | None = None

    @property
    def version(self) -> str:
        return __version__

    @property
    def config(self) -> Mapping[str, Any]:
        return self._config

    def initialize(self, context: KernelContext) -> None:
        self._running = False
        self._context = context
        self._last_error = None
        self._config = dict(context.config)
        try:
            validate_config(self._config)
        except ConfigError as exc:
            self._last_error = ("config_invalid", str(exc))
            raise

    def start(self) -> None:
        if self._context is None:
            raise RuntimeError("VisionPlugin.start() called before initialize()")
        self._running = True

    def stop(self) -> None:
        self._running = False

    def health_check(self) -> HealthStatus:
        if self._last_error is not None:
            code, message = self._last_error
            return HealthStatus.faulted(code, message)
        if not self._running:
            return HealthStatus(
                HealthState.DEGRADED,
                "not_started",
                "plugin is initialized but not started",
            )
        return HealthStatus.ok()
