# The region that grows from one voxel (region.py).

import numpy as np
import pytest

pytest.importorskip("numba")

import check_region
from region import best_passage, cubic_cm, dark_limit, find, find_dark, find_whole, first_piece, grow, is_bright, touches_edge

BALLS = check_region.make_balls()
REAL_BALL = check_region.distances()[1] <= check_region.RADIUS


@pytest.mark.parametrize("name", BALLS)
def test_ball_of_known_volume(name):
    # Different grays, noise, or a skin around: always the volume of the formula 4/3 x pi x r^3,
    # and the right voxels, from any click in the ball.
    for voxel in check_region.clicks(5, seed=1):
        region = find(BALLS[name], voxel)
        assert cubic_cm(region, check_region.SPACING) == pytest.approx(check_region.TRUTH, rel=0.01)
        assert np.mean(region.mask[REAL_BALL]) > 0.99  # nothing is missing
        assert np.sum(region.mask[~REAL_BALL]) < 0.01 * REAL_BALL.sum()  # nothing outside


def test_click_on_the_last_voxel_of_the_ball():
    # The farthest voxels of the ball have almost only black around them.
    volume = BALLS["cubes of all grays"]
    distance = np.where(REAL_BALL, check_region.distances()[1], 0)
    for voxel in np.argwhere(distance >= np.sort(distance.ravel())[-4]):
        assert cubic_cm(find(volume, voxel), check_region.SPACING) == pytest.approx(check_region.TRUTH, rel=0.01)


def test_dark_ball_in_a_bright_volume():
    volume = 255 - BALLS["two grays"]
    region = find(volume, (49, 50, 38))
    assert not region.bright
    assert cubic_cm(region, check_region.SPACING) == pytest.approx(check_region.TRUTH, rel=0.01)


def slow_grow(volume, voxel, limit, passage):
    # The same steps with NumPy only, layer by layer: slow, but easy to read.
    def neighbors(mask, outside):
        padded = np.pad(mask, 1, constant_values=outside)
        return [np.roll(padded, step, axis)[1:-1, 1:-1, 1:-1] for axis in range(3) for step in (1, -1)]

    def touching(mask, start):
        piece = np.zeros_like(mask)
        piece[tuple(start)] = True
        while True:
            bigger = piece | (mask & np.any(neighbors(piece, False), axis=0))
            if np.array_equal(bigger, piece):
                return piece
            piece = bigger

    allowed = (volume >= limit) == is_bright(volume, voxel, limit)
    allowed = allowed | np.all(neighbors(allowed, False), axis=0)
    mask = allowed
    for _ in range(passage):
        mask = mask & np.all(neighbors(mask, True), axis=0)
    near = [start for start in np.argwhere(mask) if np.all(np.abs(start - voxel) <= passage + 2)]
    if not near:
        return None
    region = max((touching(mask, start) for start in near), key=np.sum)
    for _ in range(passage):
        region = region | (allowed & np.any(neighbors(region, False), axis=0))
    return region


@pytest.mark.parametrize("dtype, order", [(np.uint8, "F"), (np.int16, "C"), (">i2", "F"), (np.float32, "F")])
@pytest.mark.parametrize("passage", [0, 1, 2])
def test_same_region_as_the_slow_version(dtype, order, passage):
    rng = np.random.default_rng(passage)
    found = 0
    for _ in range(6):
        # Smooth noise: big spots that touch each other.
        volume = rng.random((14, 24, 19))
        for axis in range(3):
            volume = sum(np.roll(volume, step, axis) for step in (-2, -1, 0, 1, 2)) / 5
        volume = np.array((volume - volume.min()) / np.ptp(volume) * 200, dtype=dtype, order=order)
        voxel = tuple(int(rng.integers(0, n)) for n in volume.shape)
        region, slow = grow(volume, voxel, 100, passage), slow_grow(volume, voxel, 100, passage)
        assert (region is None) == (slow is None)
        if region:
            found += 1
            assert region.count == slow.sum()
            assert np.array_equal(region.mask, slow) or passage  # two pieces of the same size: any of them
    assert found >= 3


def test_dark_limit_is_between_the_two_groups():
    rng = np.random.default_rng(0)
    volume = np.where(rng.random((40, 40, 40)) < 0.3, rng.normal(120, 10, (40, 40, 40)), rng.normal(20, 5, (40, 40, 40)))
    volume[0, 0, :20] = 5000  # a few very bright voxels change nothing
    assert 40 < dark_limit(volume) < 90
    assert find(np.zeros((9, 9, 9), dtype=np.uint8), (4, 4, 4)).count == 729  # only one gray


@pytest.mark.parametrize("counts, losses, expected", [
    ([3272, 3126, 2960, 2784, 2365, 1043, 986, 936, 880], [0, .01, 0, 0, .02, .82, 0, 0, 0], 5),  # the head
    ([3047, 3040, 3002, 2900, 2776, 2526, 2274, 1812, 1140], [0] * 9, 0),  # a small ball: only gets smaller
    ([3327, 1221, 4], [0, .43, 99], 0),  # the croissant falls to pieces
    ([199, 199, 87, 87, 87], [0, 0, .84, 0, 0], 2),  # a ball in a skin
    ([800], [0], 0),
])
def test_number_of_layers(counts, losses, expected):
    assert best_passage(counts, losses) == expected


@pytest.mark.parametrize("radius", [3, 4, 5, 7, 9, 12, 16])
def test_small_balls_are_not_eaten(radius):
    grid = np.stack(np.meshgrid(*[np.arange(40)] * 3, indexing="ij"), axis=-1)
    ball = np.linalg.norm(grid - [20, 19.4, 18.7], axis=-1) <= radius
    region = find(np.where(ball, 200, 40).astype(np.uint8), (20, 19, 19))
    assert np.array_equal(region.mask, ball)


def test_nothing_is_left_after_too_many_layers():
    assert grow(BALLS["one gray"], (49, 50, 38), 50, 8).count > 0
    small = np.zeros((20, 20, 20), dtype=np.uint8)
    small[9:12, 9:12, 9:12] = 200
    assert grow(small, (10, 10, 10), 100, 0).count == 27
    assert grow(small, (10, 10, 10), 100, 4) is None


def test_object_cut_by_the_edge_of_the_volume():
    volume = BALLS["two grays"][49:]  # half of the ball
    region = find(volume, (0, 50, 38))
    assert region.count == pytest.approx(REAL_BALL[49:].sum(), rel=0.01)


@pytest.mark.parametrize("width", check_region.CLOTS)
def test_clot_in_a_vessel(width):
    # The clot has the gray of the body, and a stalk holds it to the wall.
    volume, clot = check_region.make_clot(width, seed=width)
    for voxel in check_region.clot_clicks(width, 5, seed=1):
        assert touches_edge(find_whole(volume, voxel).mask)  # one limit for the whole scan is not enough
        region = find(volume, voxel)
        assert not region.bright and region.limit == pytest.approx(230, abs=35)  # between the clot (60) and the blood (400)
        assert region.count == pytest.approx(clot.sum(), rel=0.07)
        assert np.sum(region.mask[~clot]) < 0.07 * clot.sum()


def test_clot_near_the_wall():
    volume, clot = check_region.make_clot(5, off=7)
    for x in (52, 56, 60):
        assert find(volume, (x, 50, 38)).count == pytest.approx(clot.sum(), rel=0.1)


def test_the_piece_under_the_click_and_not_the_biggest_one():
    # The click is on a small object. A big one is 2 voxels away, but nothing joins them.
    allowed = np.zeros((20, 20, 20), dtype=np.uint8, order="F")
    allowed[4:9, 8:13, 8:13] = 1
    allowed[10:] = 1
    piece = first_piece(allowed.copy(order="F"), allowed, (8, 10, 10), 1)
    assert piece.sum() == 125 and piece[8, 10, 10]
    # The layers took off the voxel of the click: walk to what is left of the same object.
    left = allowed.copy(order="F")
    left[7:9] = 0
    assert first_piece(left, allowed, (8, 10, 10), 1).sum() == 75
    assert first_piece(left, allowed, (2, 2, 2), 1) is None  # nothing dark near this click


def test_clot_glued_to_the_wall():
    # Same gray as the wall and no blood between them: nothing can separate them. The answer must
    # stay the big region that everybody sees is wrong, and never a small volume that looks right.
    volume, _ = check_region.make_clot(8, off=9)
    voxel = (57, 50, 38)
    assert find_dark(volume, voxel) is None
    assert find(volume, voxel).count == find_whole(volume, voxel).count > 100_000


def test_no_small_object_in_the_noise():
    # The body is only noise: a click there gives the whole body, like before.
    volume, _ = check_region.make_clot(7)
    for voxel in ((20, 50, 38), (49, 85, 30), (75, 70, 50), (30, 25, 60)):
        assert find_dark(volume, voxel) is None
    assert find_dark(np.zeros((9, 9, 9), dtype=np.uint8), (4, 4, 4)) is None


def test_the_program_prints_the_errors(capsys, tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    check_region.main(["--clicks", "1", "--image", str(tmp_path / "balls.png")])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 + len(BALLS) + len(check_region.CLOTS) and "113.1 cm3" in lines[0]
    assert (tmp_path / "balls.png").exists()
