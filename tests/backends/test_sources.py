import pytest

from mrex_vision.backends.sources import BaslerPylonSource, VideoFileSource, create_source


def test_create_source_builds_video_file(tmp_path):
    source = create_source(
        {"kind": "video_file", "path": str(tmp_path / "clip.mp4")}, camera_id=2
    )
    assert isinstance(source, VideoFileSource)


def test_create_source_builds_basler():
    source = create_source(
        {"kind": "basler", "index": 1, "exposure_us": 10000.0, "gain": 0.0}
    )
    assert isinstance(source, BaslerPylonSource)


def test_create_source_rejects_unimplemented_kind():
    with pytest.raises(NotImplementedError, match="uvc_video"):
        create_source({"kind": "uvc_video"})
