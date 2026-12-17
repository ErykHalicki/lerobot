import pytest

from lerobot.cameras.zed.configuration_zed import ZedCameraConfig, capture_size


def test_a_non_native_size_is_captured_at_the_smallest_native_one_covering_it():
    assert capture_size(672, 376) == (672, 376)
    assert capture_size(640, 360) == (672, 376)
    assert capture_size(1000, 500) == (1280, 720)
    ZedCameraConfig(side="left", width=640, height=360)
    with pytest.raises(ValueError):
        ZedCameraConfig(side="left", width=4000, height=2000)
