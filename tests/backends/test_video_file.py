import pytest

from mrex_vision.backends.sources.video_file import VideoFileSource


@pytest.fixture
def sample_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("MJPG video writer unavailable")
    try:
        for value in (10, 60, 120):
            frame = np.full((48, 64, 3), value, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_video_file_source_reads_frames_until_eof(sample_video):
    source = VideoFileSource(sample_video)
    source.open()
    try:
        frames = []
        while True:
            frame = source.read()
            if frame is None:
                break
            frames.append(frame)
        assert source.read() is None
    finally:
        source.close()

    assert [frame.seq for frame in frames] == [0, 1, 2]
    assert all(frame.width == 64 and frame.height == 48 for frame in frames)
    assert all(frame.timestamp_ns >= 0 for frame in frames)
    assert frames[1].timestamp_ns >= frames[0].timestamp_ns


def test_video_file_source_rejects_missing_file(tmp_path):
    source = VideoFileSource(tmp_path / "missing.mp4")
    with pytest.raises(FileNotFoundError, match="missing.mp4"):
        source.open()


def test_video_file_source_requires_open():
    source = VideoFileSource("unused.mp4")
    with pytest.raises(RuntimeError, match="before open"):
        source.read()
