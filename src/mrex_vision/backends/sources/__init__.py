"""FrameSource implementations: basler_pylon, uvc_video, video_file, image_dir."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .basler_pylon import BaslerPylonSource
from .video_file import VideoFileSource

__all__ = ["BaslerPylonSource", "VideoFileSource", "create_source"]


def create_source(source_config: Mapping[str, Any], *, camera_id: int = 0) -> Any:
    """Build a ``FrameSource`` from a validated ``cameras.<id>.source`` config."""
    kind = source_config.get("kind")
    if kind == "basler":
        return BaslerPylonSource(
            camera_index=int(source_config.get("index", 0)),
            exposure_us=source_config.get("exposure_us"),
            gain=source_config.get("gain"),
            camera_id=camera_id,
        )
    if kind == "video_file":
        return VideoFileSource(str(source_config["path"]), camera_id=camera_id)
    raise NotImplementedError(f"frame source kind '{kind}' is not implemented")
