import sys
import types

import numpy as np
import pytest

from mrex_vision.backends.sources.basler_pylon import BaslerPylonSource


class _FakeNode:
    def __init__(self, value):
        self._value = value
        self.fail_on_set = False

    def SetValue(self, value):
        if self.fail_on_set:
            raise RuntimeError(f"rejected value {value!r}")
        self._value = value

    def GetValue(self):
        return self._value


class _FakeTimeoutException(Exception):
    pass


class _FakeGrabResult:
    def __init__(self, array, *, succeeded=True, error_code=0, error_description=""):
        self._array = array
        self._succeeded = succeeded
        self.ErrorCode = error_code
        self.ErrorDescription = error_description
        self.released = False

    def GrabSucceeded(self):
        return self._succeeded

    def Release(self):
        self.released = True


class _FakeImage:
    def __init__(self, array):
        self._array = array

    def GetArray(self):
        return self._array


class _FakeConverter:
    def __init__(self):
        self.OutputPixelFormat = None
        self.OutputBitAlignment = None

    def Convert(self, result):
        return _FakeImage(result._array)


class _FakeCamera:
    def __init__(self, results=(), *, fps=25.0):
        self.ExposureAuto = _FakeNode("Continuous")
        self.ExposureTime = _FakeNode(5000.0)
        self.GainAuto = _FakeNode("Continuous")
        self.Gain = _FakeNode(1.0)
        self.ResultingFrameRate = _FakeNode(fps)
        self.opened = False
        self.grabbing = False
        self.grab_strategy = None
        self.retrieve_calls = []
        self.results = list(results)
        self.pylon = None

    def Open(self):
        self.opened = True

    def Close(self):
        self.opened = False

    def IsOpen(self):
        return self.opened

    def StartGrabbing(self, strategy):
        self.grabbing = True
        self.grab_strategy = strategy

    def StopGrabbing(self):
        self.grabbing = False

    def IsGrabbing(self):
        return self.grabbing

    def RetrieveResult(self, timeout_ms, handling):
        self.retrieve_calls.append((timeout_ms, handling))
        if not self.results:
            raise self.pylon.TimeoutException("no frame")
        return self.results.pop(0)


def _install_fake_pylon(monkeypatch, cameras):
    module = types.ModuleType("pypylon.pylon")
    devices = [f"device-{index}" for index in range(len(cameras))]
    by_device = dict(zip(devices, cameras))

    class _Factory:
        def EnumerateDevices(self):
            return list(devices)

        def CreateDevice(self, device):
            return device

    factory = _Factory()

    class TlFactory:
        @staticmethod
        def GetInstance():
            return factory

    module.TlFactory = TlFactory
    module.InstantCamera = lambda device: by_device[device]
    module.ImageFormatConverter = _FakeConverter
    module.PixelType_BGR8packed = "BGR8packed"
    module.OutputBitAlignment_MsbAligned = "MsbAligned"
    module.GrabStrategy_LatestImageOnly = "LatestImageOnly"
    module.TimeoutHandling_ThrowException = "ThrowException"
    module.TimeoutException = _FakeTimeoutException
    for camera in cameras:
        camera.pylon = module
    package = types.ModuleType("pypylon")
    package.pylon = module
    monkeypatch.setitem(sys.modules, "pypylon", package)
    monkeypatch.setitem(sys.modules, "pypylon.pylon", module)
    return module


def test_basler_source_opens_configures_and_reads_bgr_frames(monkeypatch):
    first = np.full((4, 5, 3), 10, dtype=np.uint8)
    second = np.full((4, 5, 3), 20, dtype=np.uint8)
    results = [_FakeGrabResult(first), _FakeGrabResult(second)]
    camera = _FakeCamera(results, fps=25.0)
    _install_fake_pylon(monkeypatch, [camera])

    source = BaslerPylonSource(camera_index=0, exposure_us=10000.0, gain=0.0, camera_id=7)
    source.open()
    try:
        assert camera.opened and camera.grabbing
        assert camera.grab_strategy == "LatestImageOnly"
        assert camera.ExposureAuto.GetValue() == "Off"
        assert camera.ExposureTime.GetValue() == 10000.0
        assert camera.GainAuto.GetValue() == "Off"
        assert camera.Gain.GetValue() == 0.0
        assert source.fps == 25.0

        frame = source.read()
        assert frame is not None
        assert frame.seq == 0
        assert frame.camera_id == 7
        assert frame.image.shape == (4, 5, 3)
        assert frame.timestamp_ns > 0
        assert results[0].released
        first[:] = 255
        assert frame.image[0, 0, 0] == 10

        second_frame = source.read()
        assert second_frame is not None
        assert second_frame.seq == 1
        assert second_frame.timestamp_ns >= frame.timestamp_ns
    finally:
        source.close()
    assert not camera.grabbing
    assert not camera.opened


def test_basler_source_keeps_auto_settings_when_not_configured(monkeypatch):
    camera = _FakeCamera()
    _install_fake_pylon(monkeypatch, [camera])

    source = BaslerPylonSource()
    source.open()
    try:
        assert camera.ExposureAuto.GetValue() == "Continuous"
        assert camera.ExposureTime.GetValue() == 5000.0
        assert camera.GainAuto.GetValue() == "Continuous"
        assert camera.Gain.GetValue() == 1.0
    finally:
        source.close()


def test_basler_source_selects_device_by_index(monkeypatch):
    first = _FakeCamera()
    second = _FakeCamera()
    _install_fake_pylon(monkeypatch, [first, second])

    source = BaslerPylonSource(camera_index=1)
    source.open()
    try:
        assert second.opened
        assert not first.opened
    finally:
        source.close()


def test_basler_source_timeout_raises_timeout_error(monkeypatch):
    camera = _FakeCamera()
    _install_fake_pylon(monkeypatch, [camera])

    source = BaslerPylonSource(timeout_ms=250.0)
    source.open()
    try:
        with pytest.raises(TimeoutError, match="250 ms"):
            source.read()
        assert camera.retrieve_calls == [(250.0, "ThrowException")]
    finally:
        source.close()


def test_basler_source_reports_grab_failure(monkeypatch):
    result = _FakeGrabResult(
        np.zeros((2, 2, 3), dtype=np.uint8),
        succeeded=False,
        error_code=123,
        error_description="lost trigger",
    )
    camera = _FakeCamera([result])
    _install_fake_pylon(monkeypatch, [camera])

    source = BaslerPylonSource()
    source.open()
    try:
        with pytest.raises(RuntimeError, match="123 lost trigger"):
            source.read()
        assert result.released
    finally:
        source.close()


def test_basler_source_reports_missing_camera(monkeypatch):
    _install_fake_pylon(monkeypatch, [])
    with pytest.raises(FileNotFoundError, match="no Basler camera found"):
        BaslerPylonSource().open()


def test_basler_source_rejects_out_of_range_index(monkeypatch):
    _install_fake_pylon(monkeypatch, [_FakeCamera()])
    with pytest.raises(FileNotFoundError, match="index 1 out of range"):
        BaslerPylonSource(camera_index=1).open()


def test_basler_source_closes_camera_when_settings_fail(monkeypatch):
    camera = _FakeCamera()
    camera.ExposureTime.fail_on_set = True
    _install_fake_pylon(monkeypatch, [camera])

    with pytest.raises(RuntimeError, match="ExposureTime"):
        BaslerPylonSource(exposure_us=10000.0).open()
    assert not camera.opened


def test_basler_source_requires_open():
    with pytest.raises(RuntimeError, match="before open"):
        BaslerPylonSource().read()


def test_basler_source_requires_pypylon(monkeypatch):
    monkeypatch.setitem(sys.modules, "pypylon", None)
    monkeypatch.setitem(sys.modules, "pypylon.pylon", None)
    with pytest.raises(RuntimeError, match="uv sync --extra camera"):
        BaslerPylonSource().open()


@pytest.mark.parametrize(
    "kwargs",
    [{"camera_index": -1}, {"exposure_us": 0.0}, {"gain": -1.0}, {"timeout_ms": 0.0}],
)
def test_basler_source_validates_arguments(kwargs):
    with pytest.raises(ValueError):
        BaslerPylonSource(**kwargs)
