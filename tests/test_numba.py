# The Numba version (slicing_numba.py) must give exactly the same images as slicing.py.
# These tests are skipped on a computer without Numba.

import nrrd
import numpy as np
import pytest

import Ex0
from make_planes import random_planes, rotating_planes
from slicing import extract_slice, four_points

numba = pytest.importorskip("numba")

from slicing_numba import NumbaVolume

TYPES = ["u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8", ">u2"]


def coordinate_volume(shape, dtype=np.uint32):
    # Every voxel has a different value (32 bits), so any difference shows.
    return np.arange(1, np.prod(shape) + 1).astype(dtype).reshape(shape, order="F")


def assert_same_images(volume, planes, smooth=False):
    fast = NumbaVolume(volume)
    for points in planes:
        expected = extract_slice(volume, *four_points(points), smooth=smooth)
        image = fast.extract_slice(*four_points(points), smooth=smooth)
        assert image.dtype == expected.dtype.newbyteorder("=")
        assert np.array_equal(image, expected)


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("dtype", TYPES)
def test_every_voxel_type(dtype, smooth):
    volume = np.random.default_rng(0).integers(0, 100, (40, 50, 30)).astype(dtype)
    if volume.dtype.kind != "u":
        volume -= 50  # negative values too
    assert_same_images(volume, random_planes(volume.shape, 30, 2), smooth)


@pytest.mark.parametrize("smooth", [False, True])
def test_biggest_values(smooth):
    # The maximum of 32 bits must not change, and must not become negative.
    volume = np.full((20, 20, 20), np.iinfo(np.uint32).max, dtype=np.uint32)
    assert_same_images(volume, random_planes(volume.shape, 10, 3), smooth)


@pytest.mark.parametrize("smooth", [False, True])
def test_random_and_rotating_planes(smooth):
    volume = coordinate_volume((40, 50, 30))
    planes = random_planes(volume.shape, 200, 0)
    for axis in range(3):
        planes += rotating_planes(volume.shape, 36, axis)
    assert_same_images(volume, planes, smooth)


@pytest.mark.parametrize("smooth", [False, True])
def test_big_images(smooth):
    volume = coordinate_volume((256, 256, 130))
    assert_same_images(volume, rotating_planes(volume.shape, 8, 1) + random_planes(volume.shape, 8, 5), smooth)


def test_one_core_gives_the_same_image():
    volume = coordinate_volume((60, 60, 60))
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        assert_same_images(volume, random_planes(volume.shape, 10, 4))
    finally:
        numba.set_num_threads(before)


def test_volume_not_stored_with_x_first():
    volume = np.ascontiguousarray(coordinate_volume((40, 50, 30)))
    assert_same_images(volume, random_planes(volume.shape, 10, 7))


def test_read_only_volume():
    volume = coordinate_volume((20, 20, 20))
    volume.flags.writeable = False
    assert_same_images(volume, random_planes(volume.shape, 5, 1))


def test_bad_shape_and_unknown_type_are_rejected():
    with pytest.raises(ValueError, match="not equal"):
        NumbaVolume(coordinate_volume((10, 10, 10))).extract_slice([0, 0, 0], [0, 0, 0], [5, 0, 0], [0, 7, 0])
    with pytest.raises(ValueError, match="does not support"):
        NumbaVolume(np.zeros((4, 4, 4), dtype=np.complex128))


def test_ex0_gives_the_same_video_with_numba(tmp_path):
    volume = coordinate_volume((32, 32, 32), np.uint16)
    nrrd.write(str(tmp_path / "v.nrrd"), volume, index_order="F")
    header = "Number of Points (3 or 4),x1,y1,z1,x2,y2,z2,x3,y3,z3,x4,y4,z4\n"
    (tmp_path / "p.csv").write_text(header + "3,15,2,8,2,28,8,28,28,8,,,\n4,2,2,8,28,2,8,2,28,8,28,28,8\n")
    files = [str(tmp_path / "v.nrrd"), str(tmp_path / "p.csv")]
    Ex0.main(files + [str(tmp_path / "numpy.mp4"), "--numpy"])
    Ex0.main(files + [str(tmp_path / "numba.mp4"), "--numba"])
    assert (tmp_path / "numpy.mp4").read_bytes() == (tmp_path / "numba.mp4").read_bytes()
