import pytest

from mrex_vision.core.settling import SettleConfig, SettlingMonitor, SettleState


def make_monitor() -> SettlingMonitor:
    return SettlingMonitor(SettleConfig(tolerance_deg=1.0, hold_s=0.5, max_missing_s=0.15))


def test_hold_then_settle_and_latch():
    monitor = make_monitor()

    result = monitor.update(0.0, 2.0)
    assert result.state is SettleState.ALIGNING
    assert not result.settled

    result = monitor.update(0.1, 0.4)
    assert result.state is SettleState.HOLDING
    assert result.hold_elapsed_s == pytest.approx(0.0)
    assert not result.settled

    result = monitor.update(0.3, -0.2)
    assert result.state is SettleState.HOLDING
    assert result.hold_elapsed_s == pytest.approx(0.2)

    result = monitor.update(0.6, 0.0)
    assert result.state is SettleState.SETTLED
    assert result.settled

    result = monitor.update(0.8, 50.0)
    assert result.state is SettleState.SETTLED
    assert not result.settled

    monitor.reset()
    assert monitor.state is SettleState.ALIGNING


def test_error_outside_tolerance_resets_hold():
    monitor = make_monitor()
    monitor.update(0.0, 0.1)
    assert monitor.state is SettleState.HOLDING
    result = monitor.update(0.2, 1.5)
    assert result.state is SettleState.ALIGNING
    assert result.hold_elapsed_s == 0.0

    result = monitor.update(0.3, 0.5)
    assert result.state is SettleState.HOLDING
    assert result.hold_elapsed_s == pytest.approx(0.0)


def test_missing_pose_beyond_timeout_resets_hold():
    monitor = make_monitor()
    monitor.update(0.0, 0.2)
    result = monitor.update(0.1, None)
    assert result.state is SettleState.HOLDING
    result = monitor.update(0.2, None)
    assert result.state is SettleState.ALIGNING


def test_tolerance_boundary_is_inclusive():
    monitor = make_monitor()
    assert monitor.update(0.0, 1.0).state is SettleState.HOLDING


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tolerance_deg": 0.0},
        {"hold_s": 0.0},
        {"max_missing_s": -0.1},
    ],
)
def test_invalid_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SettleConfig(**kwargs)
