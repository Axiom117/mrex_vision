"""Basler camera ``FrameSource`` backed by Basler Pylon (``pypylon``).

``pypylon`` and the Pylon runtime are imported lazily in :meth:`BaslerPylonSource.open`,
so the module can be imported on machines without a Basler camera or the Pylon SDK.
Frames are converted to 3-channel BGR (Ultralytics/OpenCV convention) and copied
out of the grab buffer before the result is released.
"""

from __future__ import annotations

import time
from typing import Any

from ...core.types import ImageFrame

_DEFAULT_FPS = 30.0
_DEFAULT_TIMEOUT_MS = 5000.0


class BaslerPylonSource:
    """Grab frames from a Basler camera through Pylon.

    ``camera_index`` selects the device in Pylon enumeration order. ``exposure_us``
    and ``gain`` are applied once after opening; passing either disables the
    matching auto mode first.
    """

    def __init__(
        self,
        *,
        camera_index: int = 0,
        exposure_us: float | None = None,
        gain: float | None = None,
        timeout_ms: float = _DEFAULT_TIMEOUT_MS,
        camera_id: int = 0,
    ) -> None:
        if camera_index < 0:
            raise ValueError("camera_index must be non-negative")
        if exposure_us is not None and exposure_us <= 0.0:
            raise ValueError("exposure_us must be positive")
        if gain is not None and gain < 0.0:
            raise ValueError("gain must be non-negative")
        if timeout_ms <= 0.0:
            raise ValueError("timeout_ms must be positive")
        self._camera_index = int(camera_index)
        self._exposure_us = None if exposure_us is None else float(exposure_us)
        self._gain = None if gain is None else float(gain)
        self._timeout_ms = float(timeout_ms)
        self._camera_id = int(camera_id)
        self._pylon: Any | None = None
        self._camera: Any | None = None
        self._converter: Any | None = None
        self._seq = 0
        self._fps = _DEFAULT_FPS

    @property
    def fps(self) -> float:
        """Acquisition frame rate (resulting camera frame rate when known)."""
        return self._fps

    def open(self) -> None:
        try:
            from pypylon import pylon
        except ImportError as exc:
            raise RuntimeError(
                "pypylon is required for the Basler camera source; "
                "install the camera extra with 'uv sync --extra camera'"
            ) from exc

        factory = pylon.TlFactory.GetInstance()
        devices = factory.EnumerateDevices()
        if not devices:
            raise FileNotFoundError("no Basler camera found")
        if self._camera_index >= len(devices):
            raise FileNotFoundError(
                f"Basler camera index {self._camera_index} out of range: "
                f"{len(devices)} device(s) found"
            )

        camera = pylon.InstantCamera(factory.CreateDevice(devices[self._camera_index]))
        camera.Open()
        try:
            self._configure(camera)
            camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
            self._fps = _resulting_fps(camera)
        except Exception:
            if camera.IsOpen():
                camera.Close()
            raise

        converter = pylon.ImageFormatConverter()
        converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
        self._pylon = pylon
        self._camera = camera
        self._converter = converter
        self._seq = 0

    def read(self) -> ImageFrame | None:
        if self._camera is None or self._pylon is None or self._converter is None:
            raise RuntimeError("BaslerPylonSource.read() called before open()")
        try:
            result = self._camera.RetrieveResult(
                self._timeout_ms, self._pylon.TimeoutHandling_ThrowException
            )
        except self._pylon.TimeoutException as exc:
            raise TimeoutError(
                f"timed out after {self._timeout_ms:.0f} ms waiting for a frame"
            ) from exc
        try:
            if not result.GrabSucceeded():
                raise RuntimeError(
                    f"camera grab failed: {result.ErrorCode} {result.ErrorDescription}"
                )
            image = self._converter.Convert(result)
            array = image.GetArray().copy()
        finally:
            result.Release()
        seq = self._seq
        self._seq += 1
        return ImageFrame(
            image=array,
            timestamp_ns=time.monotonic_ns(),
            seq=seq,
            camera_id=self._camera_id,
        )

    def close(self) -> None:
        camera = self._camera
        self._camera = None
        self._converter = None
        self._pylon = None
        if camera is None:
            return
        try:
            if camera.IsGrabbing():
                camera.StopGrabbing()
        finally:
            if camera.IsOpen():
                camera.Close()

    def _configure(self, camera: Any) -> None:
        if self._exposure_us is not None:
            _set_node(camera, "ExposureAuto", "Off")
            _set_node(camera, "ExposureTime", self._exposure_us)
        if self._gain is not None:
            _set_node(camera, "GainAuto", "Off")
            _set_node(camera, "Gain", self._gain)


def _set_node(camera: Any, name: str, value: Any) -> None:
    try:
        getattr(camera, name).SetValue(value)
    except Exception as exc:
        raise RuntimeError(f"cannot set camera {name} to {value!r}: {exc}") from exc


def _resulting_fps(camera: Any) -> float:
    try:
        fps = float(camera.ResultingFrameRate.GetValue())
    except Exception:
        return _DEFAULT_FPS
    return fps if fps > 0.0 else _DEFAULT_FPS
