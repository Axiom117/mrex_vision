import numpy as np
import pytest

from mrex_vision.core.calibration import CameraCalibration


def make_calibration() -> CameraCalibration:
    return CameraCalibration(
        camera_id="ccd",
        image_width=1920,
        image_height=1200,
        fx=1600.0,
        fy=1601.0,
        cx=960.0,
        cy=600.0,
        distortion=(-0.5, -2.8, -0.01, 0.03, -0.12),
        reprojection_error_px=0.31,
    )


def test_roundtrip_and_digest_are_stable(tmp_path):
    calibration = make_calibration()
    restored = CameraCalibration.from_dict(calibration.to_dict())
    assert restored == calibration
    assert restored.digest() == calibration.digest()

    path = tmp_path / "calibration.json"
    calibration.save(path)
    loaded = CameraCalibration.load(path)
    assert loaded == calibration
    np.testing.assert_allclose(loaded.camera_matrix, calibration.camera_matrix)
    np.testing.assert_allclose(loaded.distortion_coefficients, calibration.distortion)


def test_digest_changes_with_content():
    first = make_calibration()
    second = CameraCalibration(
        camera_id="ccd",
        image_width=1920,
        image_height=1200,
        fx=1601.0,
        fy=1600.0,
        cx=960.0,
        cy=600.0,
        distortion=first.distortion,
        reprojection_error_px=first.reprojection_error_px,
    )
    assert first.digest() != second.digest()


@pytest.mark.parametrize(
    "overrides",
    [
        {"camera_id": ""},
        {"image_width": 0},
        {"fx": 0.0},
        {"fy": float("nan")},
        {"cx": float("inf")},
        {"distortion": (0.0, float("nan"))},
        {"reprojection_error_px": -0.1},
    ],
)
def test_invalid_calibration_is_rejected(overrides):
    params = {**make_calibration().__dict__}
    params.update(overrides)
    with pytest.raises(ValueError):
        CameraCalibration(**params)


def test_from_dict_rejects_bad_matrix_shape():
    document = make_calibration().to_dict()
    document["camera_matrix"] = [[1.0, 0.0], [0.0, 1.0]]
    with pytest.raises(ValueError, match="camera_matrix"):
        CameraCalibration.from_dict(document)


def test_from_dict_rejects_unknown_format_version():
    document = make_calibration().to_dict()
    document["format_version"] = 99
    with pytest.raises(ValueError, match="format_version"):
        CameraCalibration.from_dict(document)
