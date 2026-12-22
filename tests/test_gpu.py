# The CUDA version (slicing_gpu.py) must give exactly the same images as slicing.py.
# These tests are skipped on a computer without CuPy or without an NVIDIA card.

import nrrd
import numpy as np
import pytest

import Ex0
from make_planes import random_planes, rotating_planes
from slicing import extract_slice, four_points

cp = pytest.importorskip("cupy")
if not cp.cuda.is_available():
    pytest.skip("no NVIDIA card", allow_module_level=True)

from slicing_gpu import GpuVolume


def coordinate_volume(shape, dtype=np.uint32):
    # Every voxel has a different value (32 bits), so any difference shows.
    values = np.arange(1, np.prod(shape) + 1).astype(dtype)
    return values.reshape(shape, order="F")


def assert_same_images(volume, planes, smooth=False):
    on_card = GpuVolume(volume)
    for points in planes:
        expected = extract_slice(volume, *four_points(points), smooth=smooth)
        image = on_card.extract_slice(*four_points(points), smooth=smooth)
        assert image.dtype == expected.dtype.newbyteorder("=")  # same type, byte order of the PC
        assert np.array_equal(image, expected)


@pytest.mark.parametrize("seed", range(4))
def test_random_planes(seed):
    volume = coordinate_volume((40, 50, 30))
    assert_same_images(volume, random_planes(volume.shape, 100, seed))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_rotating_planes(axis):
    volume = coordinate_volume((40, 50, 30))
    assert_same_images(volume, rotating_planes(volume.shape, 36, axis))


def test_big_images():
    # Long rows and many blocks of threads, like the real scans.
    volume = coordinate_volume((256, 256, 130))
    assert_same_images(volume, rotating_planes(volume.shape, 10, 1) + random_planes(volume.shape, 10, 5))


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i2", "u4", "i4", ">u2"])
def test_smooth_every_voxel_type(dtype):
    # Random values: the mix of 8 voxels is different for every pixel.
    volume = np.random.default_rng(0).integers(0, 100, (40, 50, 30)).astype(dtype)
    if volume.dtype.kind == "i":
        volume -= 50  # negative values too
    assert_same_images(volume, random_planes(volume.shape, 30, 2), smooth=True)


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i2", "u4", "i4", ">u2"])
def test_every_voxel_type(dtype):
    # ">u2": a file can store the bytes in the other order.
    volume = coordinate_volume((20, 30, 25), np.dtype(dtype))
    assert_same_images(volume, random_planes(volume.shape, 10, 1))


def test_volume_not_stored_with_x_first():
    volume = np.ascontiguousarray(coordinate_volume((40, 50, 30)))
    assert_same_images(volume, random_planes(volume.shape, 10, 7))


def test_plane_completely_outside_is_all_black():
    volume = coordinate_volume((40, 40, 40))
    image = GpuVolume(volume).extract_slice([100, 5, 5], [100, 30, 5], [130, 5, 5], [130, 30, 5])
    assert np.all(image == 0)


def test_bad_shape_is_rejected():
    with pytest.raises(ValueError, match="not equal"):
        GpuVolume(coordinate_volume((10, 10, 10))).extract_slice([0, 0, 0], [0, 0, 0], [5, 0, 0], [0, 7, 0])


def test_unknown_voxel_type_is_rejected():
    with pytest.raises(ValueError, match="does not support"):
        GpuVolume(np.zeros((4, 4, 4), dtype=np.complex128))


def test_ex0_gives_the_same_video_with_gpu(tmp_path):
    volume = coordinate_volume((32, 32, 32), np.uint16)
    nrrd.write(str(tmp_path / "v.nrrd"), volume, index_order="F")
    header = "Number of Points (3 or 4),x1,y1,z1,x2,y2,z2,x3,y3,z3,x4,y4,z4\n"
    (tmp_path / "p.csv").write_text(header + "3,15,2,8,2,28,8,28,28,8,,,\n4,2,2,8,28,2,8,2,28,8,28,28,8\n")
    files = [str(tmp_path / "v.nrrd"), str(tmp_path / "p.csv")]
    Ex0.main(files + [str(tmp_path / "cpu.mp4"), "--numpy"])
    Ex0.main(files + [str(tmp_path / "gpu.mp4"), "--gpu"])
    assert (tmp_path / "cpu.mp4").read_bytes() == (tmp_path / "gpu.mp4").read_bytes()
