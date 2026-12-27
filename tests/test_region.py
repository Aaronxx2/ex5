# The region that grows from one voxel (region.py).

import numpy as np
import pytest

pytest.importorskip("numba")

from region import before_the_jump, cubic_cm, find, grow, usual_value


def slow_grow(volume, voxel, value, tolerance, passage):
    # The same steps with NumPy only, layer by layer: slow, but easy to read.
    def neighbors(mask, outside):
        padded = np.pad(mask, 1, constant_values=outside)
        return [np.roll(padded, step, axis)[1:-1, 1:-1, 1:-1] for axis in range(3) for step in (1, -1)]

    allowed = np.abs(volume - value) <= tolerance
    mask = allowed
    for _ in range(passage):
        mask = mask & np.all(neighbors(mask, True), axis=0)
    left = np.argwhere(mask)
    left = left[np.all(np.abs(left - voxel) <= passage + 2, axis=1)]
    if len(left) == 0:
        return None
    region = np.zeros_like(mask)
    region[tuple(left[np.argmin(np.sum((left - voxel) ** 2, axis=1))])] = True
    while True:
        bigger = region | (mask & np.any(neighbors(region, False), axis=0))
        if np.array_equal(bigger, region):
            break
        region = bigger
    for _ in range(passage):
        region = region | (allowed & np.any(neighbors(region, False), axis=0))
    return region


def ball(shape, center, radius):
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1)
    return np.linalg.norm(grid - np.array(center), axis=-1) <= radius


@pytest.mark.parametrize("dtype, order", [(np.uint8, "F"), (np.int16, "C"), (">i2", "F"), (np.float32, "F")])
@pytest.mark.parametrize("passage", [0, 1, 2])
def test_same_region_as_the_slow_version(dtype, order, passage):
    rng = np.random.default_rng(passage)
    found = 0
    for _ in range(8):
        # Smooth noise: big spots that touch each other.
        volume = rng.random((14, 24, 19))
        for axis in range(3):
            volume = sum(np.roll(volume, step, axis) for step in (-2, -1, 0, 1, 2)) / 5
        volume = np.array((volume - volume.min()) / np.ptp(volume) * 200, dtype=dtype, order=order)
        voxel = tuple(int(rng.integers(0, n)) for n in volume.shape)
        value = usual_value(volume, voxel, 45)
        region, slow = grow(volume, voxel, value, 45, passage), slow_grow(volume, voxel, value, 45, passage)
        assert (region is None) == (slow is None)
        if region:
            found += 1
            assert np.array_equal(region.mask, slow)
            assert region.count == slow.sum()
    assert found >= 3


def test_volume_of_a_ball():
    shape = (60, 60, 60)
    volume = np.where(ball(shape, (30, 30, 30), 20), 100, 0).astype(np.uint8)
    region = grow(volume, (25, 30, 33), 100, 30)
    assert cubic_cm(region, [1, 1, 1.3]) == pytest.approx(4 / 3 * np.pi * 20 ** 3 * 1.3 / 1000, rel=0.02)
    assert usual_value(volume, (25, 30, 33), 30) == 100
    assert usual_value(volume, (30, 30, 49), 60) == pytest.approx(100, abs=3)  # on the edge: not the black around


def test_does_not_go_through_a_thin_passage():
    # Two balls with a thin bar between them, like the brain and the skin.
    shape = (90, 40, 40)
    first, second = ball(shape, (20, 20, 20), 14), ball(shape, (68, 20, 20), 14)
    solid = first | second
    solid[20:68, 18:22, 18:22] = True  # 4 x 4 voxels
    volume = np.where(solid, 100, 0).astype(np.uint8)
    assert np.array_equal(grow(volume, (20, 20, 20), 100, 30, passage=0).mask, solid)
    region = grow(volume, (20, 20, 20), 100, 30, passage=3).mask.astype(bool)
    assert np.sum(region & second) == 0
    assert np.sum(region & first) > 0.97 * first.sum()


def test_nothing_thick_enough_here():
    volume = np.zeros((20, 20, 20), dtype=np.uint8)
    volume[10, 10, 10] = 250
    assert grow(volume, (10, 10, 10), 250, 3, passage=2) is None


def test_click_on_the_edge_of_the_object_and_of_the_volume():
    volume = np.where(ball((40, 40, 40), (0, 20, 20), 12), 100, 0).astype(np.uint8)  # cut by the edge
    region = grow(volume, (0, 20, 20), 100, 40)
    assert region.count > 0.97 * np.count_nonzero(volume)
    assert np.array_equal(grow(volume, (0, 20, 10), 100, 40).mask, region.mask)


def test_finds_the_tolerance_before_the_region_goes_through_the_wall():
    # A ball (values around 100) in a shell (50 to 60) in a skin (100) in the air (0), with noise.
    shape, center = (70, 70, 70), (35, 35, 35)
    volume = np.zeros(shape)
    for radius, value in ((32, 100), (26, 55), (21, 100)):
        volume[ball(shape, center, radius)] = value
    volume = (volume + np.random.default_rng(0).normal(0, 3, shape)).clip(0, 255).astype(np.uint8)
    inside = ball(shape, center, 21)
    for voxel in ((35, 35, 35), (25, 40, 30), (35, 35, 52)):
        region = find(volume, voxel, 80)
        assert region.count == pytest.approx(inside.sum(), rel=0.03)
        assert np.mean(region.mask[inside]) > 0.97
        assert region.tolerance < 50
    # With a tolerance chosen by hand, too big: the ball, the shell and the skin.
    assert grow(volume, (35, 35, 35), 100, 70).count > 3 * inside.sum()


def test_never_takes_the_background():
    volume = np.where(ball((50, 50, 50), (25, 25, 25), 12), 60, 0).astype(np.uint8)
    region = find(volume, (25, 25, 25), 80, passage=1)
    # Taking off the layers and putting them back can make the tips of the ball round.
    assert region.count == pytest.approx(np.count_nonzero(volume), rel=0.01)
    assert not np.any(region.mask[volume == 0])


@pytest.mark.parametrize("counts, expected", [
    ([981, 1254, 1344, 1392, 2321, 2550], 3),   # the brain, then the skin
    ([7, 64, 1351, 1378, 1392, 2392], 4),       # first an island that joins the brain
    ([500, 501, 502, 560, 2000, 2100], 2),      # starts to leak before the jump
    ([100, 110, 120], 2),                       # grows slowly: no wall
    ([800], 0),
])
def test_before_the_jump(counts, expected):
    assert before_the_jump(counts) == expected
