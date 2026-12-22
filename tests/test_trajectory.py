# The movements of trajectory.py: every plane goes through the pivot, and the angles and
# distances between two planes are exactly the ones asked, in real millimeters.

import nrrd
import numpy as np
import pytest

import trajectory
from Ex0 import read_planes
from slicing import check_shape, extract_slice, four_points
from trajectory import (View, axis_and_angle, corners, path, rotation, start_turn, steps, sweep,
                        turn_around, view_from_points)

SPACING = np.array([1.0, 1.0, 1.3])  # voxels like the ones of MRHead
PIVOT = np.array([20.0, 14.0, 11.0])


def normal_in_mm(points):
    # Direction the plane faces, found again from its corners only.
    a1, a2, b, c = [np.array(p) * SPACING for p in four_points(points)]
    normal = np.cross(a2 - a1, b - a1)
    return normal / np.linalg.norm(normal)


def angle_between(n1, n2):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(n1, n2)), np.dot(n1, n2)))


def test_rotation_right_hand_rule():
    assert np.allclose(rotation([0, 0, 1], 90) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(rotation([0, 0, 5], 90) @ [1, 0, 0], [0, 1, 0])  # any length of axis


@pytest.mark.parametrize("angle", [0, 1e-4, 30, 90, 179, 180])
def test_axis_and_angle_is_the_opposite_of_rotation(angle):
    for axis in ([1, 0, 0], [0, 1, 0], [1, -2, 3], [-1, -1, 0.1]):
        R = rotation(axis, angle)
        assert np.allclose(rotation(*axis_and_angle(R)), R, atol=1e-6)


@pytest.mark.parametrize("axis", ["x", "y", "vertical", "horizontal"])
def test_turn_has_the_exact_angle_and_goes_through_the_pivot(axis):
    view = View(PIVOT, start_turn("z"), 40)
    planes = [corners(v, SPACING) for v in turn_around(view, axis, 0, 90, 7.5)]
    assert len(planes) == 13
    first = normal_in_mm(planes[0])
    for i, points in enumerate(planes):
        check_shape(*four_points(points))
        normal = normal_in_mm(points)
        assert angle_between(first, normal) == pytest.approx(7.5 * i, abs=1e-6)
        assert abs(np.dot(normal, (points[0] - PIVOT) * SPACING)) < 1e-9  # the pivot is on the plane


def test_45_degrees_in_mm_is_not_45_degrees_in_voxels():
    # The reason to compute in mm: the same corners read as voxels give another angle.
    view = View(PIVOT, start_turn("x"), 40)
    points = corners(turn_around(view, "y", 45, 45, 1)[0], SPACING)
    right = points[2] - points[0]
    assert abs(right[2] * 1.3) == pytest.approx(abs(right[0]))  # 45 degrees in mm
    assert np.degrees(np.arctan2(abs(right[0]), abs(right[2]))) == pytest.approx(52.43, abs=0.01)


def test_turn_around_the_center_of_a_sphere_gives_the_same_disk():
    # A real ball of 12 mm in voxels that are not cubes: at every angle the cut is a disk
    # of radius 12 mm. Its area is the number of pixels x the size of a pixel in mm.
    shape = (40, 40, 32)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), axis=-1)
    middle = (np.array(shape) - 1) / 2
    ball = (np.linalg.norm((grid - middle) * SPACING, axis=-1) <= 12).astype(np.uint8)
    for view in turn_around(View(middle, start_turn("z", pitch=20), 36), "vertical", 0, 175, 25):
        a1, a2, b, c, dab, dbc = check_shape(*four_points(corners(view, SPACING)))
        pixel_area = (36 / dab) * (36 / dbc)
        area = extract_slice(ball, a1, a2, b, c).sum() * pixel_area
        assert area == pytest.approx(np.pi * 12 ** 2, rel=0.05)


def test_sweep_has_the_exact_distance():
    view = View(PIVOT, start_turn("z", yaw=30, pitch=10), 40)
    views = sweep(view, -6, 6, 1.5, SPACING)
    assert len(views) == 9
    for i, v in enumerate(views):
        moved = (v.center - PIVOT) * SPACING
        assert np.allclose(moved, (-6 + 1.5 * i) * view.turn[:, 2])
        assert np.array_equal(v.turn, view.turn)


def test_steps():
    assert np.allclose(steps(0, 1, 0.1), np.arange(11) / 10)  # 1 is included in spite of the rounding
    assert np.allclose(steps(10, 0, 4), [10, 6, 2])
    assert np.allclose(steps(5, 5, 1), [5])
    with pytest.raises(ValueError, match="step"):
        steps(0, 10, 0)


def test_path_goes_through_every_key_and_never_jumps():
    keys = [View(PIVOT, start_turn("z"), 30.0),
            View(PIVOT + 5, start_turn("z", yaw=80, pitch=-40, roll=15), 40.0),
            View(PIVOT - 3, start_turn("x"), 25.0)]
    views = path(keys, 20)
    assert len(views) == 41
    for i, key in zip((0, 20, 40), keys):
        assert np.allclose(views[i].center, key.center)
        assert np.allclose(views[i].turn, key.turn)
        assert views[i].size == pytest.approx(key.size)
    total = [axis_and_angle(b.turn @ a.turn.T)[1] for a, b in zip(keys, keys[1:])]
    for i, (a, b) in enumerate(zip(views, views[1:])):
        assert np.allclose(b.turn.T @ b.turn, np.eye(3))  # still a rotation
        # The fastest moment of the movement is 1.5 times the average speed.
        assert axis_and_angle(b.turn @ a.turn.T)[1] <= 1.5 * total[i // 20] / 20 + 1e-6


def test_path_needs_two_keys():
    with pytest.raises(ValueError, match="at least 2"):
        path([View(PIVOT, start_turn("z"), 30.0)], 10)


def write_volume(tmp_path, header):
    nrrd_path = tmp_path / "volume.nrrd"
    nrrd.write(str(nrrd_path), np.zeros((40, 30, 24), dtype=np.uint8), header, index_order="F")
    return nrrd_path


@pytest.mark.parametrize("header, expected", [
    ({"space dimension": 3, "space directions": [[0, 1, 0], [0, 0, -2], [1.3, 0, 0]]}, [1, 2, 1.3]),
    ({"spacings": [0.5, 0.5, 3]}, [0.5, 0.5, 3]),
    ({}, [1, 1, 1]),
])
def test_read_spacing(tmp_path, header, expected):
    assert np.allclose(trajectory.read_spacing(write_volume(tmp_path, header)), expected)


def test_commands_write_csv_files_for_ex0(tmp_path):
    volume = str(write_volume(tmp_path, {"spacings": [1, 1, 1.3]}))
    turn, moved, smooth = [tmp_path / name for name in ("turn.csv", "sweep.csv", "path.csv")]
    trajectory.main(["turn", volume, str(turn), "--pivot", "10", "12", "9", "--stop", "90", "--step", "45"])
    trajectory.main(["sweep", volume, str(moved), "--start", "-5", "--stop", "5", "--step", "1"])
    # The planes of a turn can be the keys of a path.
    trajectory.main(["path", volume, str(smooth), "--keys", str(turn), "--frames", "10"])
    assert [len(read_planes(p)) for p in (turn, moved, smooth)] == [3, 11, 21]
    for csv_path in (turn, moved, smooth):
        for row_number, points in read_planes(csv_path):
            check_shape(*four_points(points))
    keys, views = [[p for r, p in read_planes(f)] for f in (turn, smooth)]
    assert np.allclose(views[10], keys[1], atol=1e-4)


def test_key_plane_that_is_not_a_square_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="square"):
        view_from_points([[0, 0, 0], [10, 0, 0], [0, 20, 0], [10, 20, 0]], np.ones(3))
    with pytest.raises(ValueError, match="square"):
        view_from_points([[5, 0, 0], [0, 10, 0], [10, 10, 0]], np.ones(3))
