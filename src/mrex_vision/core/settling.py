"""Settling (alignment hold) state machine for the magnetic-lock workflow."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class SettleState(str, Enum):
    ALIGNING = "aligning"
    HOLDING = "holding"
    SETTLED = "settled"


@dataclass(frozen=True)
class SettleConfig:
    tolerance_deg: float = 1.0
    hold_s: float = 0.5
    max_missing_s: float = 0.15

    def __post_init__(self) -> None:
        if self.tolerance_deg <= 0.0:
            raise ValueError("tolerance_deg must be positive")
        if self.hold_s <= 0.0:
            raise ValueError("hold_s must be positive")
        if self.max_missing_s <= 0.0:
            raise ValueError("max_missing_s must be positive")


@dataclass(frozen=True)
class SettleResult:
    """Outcome of one :meth:`SettlingMonitor.update` call.

    ``settled`` is ``True`` only on the transition into ``SETTLED`` so the
    caller can publish the ``vision.target_settled`` event once per trial.
    """

    state: SettleState
    hold_elapsed_s: float
    settled: bool


class SettlingMonitor:
    """Tracks whether an alignment error stays inside tolerance long enough.

    Feed one sample per camera frame. ``error_deg=None`` means no pose was
    measured on that frame. ``SETTLED`` is latched until :meth:`reset`.
    """

    def __init__(self, config: SettleConfig | None = None) -> None:
        self._config = config or SettleConfig()
        self._state = SettleState.ALIGNING
        self._hold_started_s: float | None = None
        self._last_pose_s: float | None = None

    @property
    def config(self) -> SettleConfig:
        return self._config

    @property
    def state(self) -> SettleState:
        return self._state

    def reset(self) -> None:
        self._state = SettleState.ALIGNING
        self._hold_started_s = None
        self._last_pose_s = None

    def update(self, timestamp_s: float, error_deg: float | None) -> SettleResult:
        if self._state is SettleState.SETTLED:
            return SettleResult(self._state, self._config.hold_s, False)

        if error_deg is None:
            if (
                self._state is SettleState.HOLDING
                and self._last_pose_s is not None
                and timestamp_s - self._last_pose_s > self._config.max_missing_s
            ):
                self._state = SettleState.ALIGNING
                self._hold_started_s = None
            return SettleResult(self._state, self._hold_elapsed(timestamp_s), False)

        self._last_pose_s = timestamp_s
        if abs(error_deg) <= self._config.tolerance_deg:
            if self._state is not SettleState.HOLDING or self._hold_started_s is None:
                self._state = SettleState.HOLDING
                self._hold_started_s = timestamp_s
            elapsed = max(0.0, timestamp_s - self._hold_started_s)
            if elapsed >= self._config.hold_s:
                self._state = SettleState.SETTLED
                return SettleResult(self._state, self._config.hold_s, True)
            return SettleResult(self._state, elapsed, False)

        self._state = SettleState.ALIGNING
        self._hold_started_s = None
        return SettleResult(self._state, 0.0, False)

    def _hold_elapsed(self, timestamp_s: float) -> float:
        if self._hold_started_s is None:
            return 0.0
        return max(0.0, timestamp_s - self._hold_started_s)
