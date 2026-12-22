# Trilinear interpolation (smooth=True). In a volume where the value grows regularly
# (M = 100x + 10y + z), the mix of the 8 voxels must give exactly the value of the point.

import numpy as np
import pytest

from make_planes import random_planes
from slicing import extract_slice, four_points

x, y, z = np.meshgrid(np.arange(30), np.arange(30), np.arange(30), indexing="ij")
RAMP = (100.0 * x + 10.0 * y + z)


def test_value_between_voxels_on_a_ramp():
    # Flat square at z = 7.25, rows at x = 6.5, 7.5 ..., columns at y = 5, 6 ...
    image = extract_slice(RAMP, [5.5, 5, 7.25], [5.5, 20, 7.25], [15.5, 5, 7.25], [15.5, 20, 7.25], smooth=True)
    rows, cols = np.indices(image.shape)
    assert np.allclose(image, 100 * (rows + 6.5) + 10 * (cols + 5) + 7.25)


def test_on_the_voxels_smooth_is_the_same_as_nearest():
    # Also reaches the last voxel of the volume, which has no next voxel.
    volume = np.random.default_rng(0).integers(0, 256, (30, 30, 30), dtype=np.uint8)
    points = [0, 0, 29], [0, 29, 29], [29, 0, 29], [29, 29, 29]
    assert np.array_equal(extract_slice(volume, *points, smooth=True), extract_slice(volume, *points))


@pytest.mark.parametrize("seed", range(3))
def test_smooth_stays_between_the_smallest_and_biggest_voxel(seed):
    # Same black parts as the nearest version, and never a value that is not in the volume range.
    volume = np.random.default_rng(seed).integers(50, 200, (30, 30, 30), dtype=np.uint8)
    for points in random_planes(volume.shape, 20, seed):
        smooth = extract_slice(volume, *four_points(points), smooth=True)
        nearest = extract_slice(volume, *four_points(points))
        assert np.array_equal(smooth == 0, nearest == 0)
        assert smooth.max(initial=0) < 200 and smooth[smooth > 0].min(initial=50) >= 50


def test_half_goes_up():
    volume = np.zeros((10, 10, 10), dtype=np.uint8)
    volume[:, :, 5] = 1  # half way between 0 and 1 at z = 4.5
    image = extract_slice(volume, [0, 0, 4.5], [0, 9, 4.5], [9, 0, 4.5], [9, 9, 4.5], smooth=True)
    assert np.all(image == 1)
