import os

import pytest

from camera.camera_simulator import resolve_capture_source, resolve_video_path


def test_video_source_uses_configured_video_path():
    assert resolve_capture_source(
        "video", "/videos/sample.mp4", "/dev/video0"
    ) == ("video", "/videos/sample.mp4")


def test_camera_source_uses_configured_device():
    assert resolve_capture_source(
        "camera", "/videos/sample.mp4", "/dev/video0"
    ) == ("camera", "/dev/video0")


def test_camera_source_is_case_and_whitespace_insensitive():
    assert resolve_capture_source(
        " Camera ", "/videos/sample.mp4", "/dev/video0"
    ) == ("camera", "/dev/video0")


def test_unknown_camera_source_is_rejected():
    with pytest.raises(ValueError, match="CAMERA_SOURCE"):
        resolve_capture_source(
            "webcam", "/videos/sample.mp4", "/dev/video0"
        )


def test_video_path_defaults_to_obra1_in_package_data():
    data_dir = "/package/share/camera/data"

    assert resolve_video_path(None, data_dir) == os.path.join(
        data_dir, "OBRA1.mp4"
    )


def test_video_path_resolves_filename_in_package_data():
    data_dir = "/package/share/camera/data"

    assert resolve_video_path("TEST1.mp4", data_dir) == os.path.join(
        data_dir, "TEST1.mp4"
    )


def test_video_path_preserves_absolute_path():
    video_path = os.path.abspath(os.path.join(os.sep, "videos", "TEST1.mp4"))

    assert resolve_video_path(video_path, "/package/share/camera/data") == (
        video_path
    )
