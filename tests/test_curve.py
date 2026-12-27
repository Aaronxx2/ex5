# The planes that follow a curve, and the unrolled image (curve.py).

import csv

import nrrd
import numpy as np
import pytest
from PIL import Image

import curve
from Ex0 import read_planes
from slicing import check_shape, extract_slice, four_points
from trajectory import corners, turned, yaw_pitch_roll

SPACING = np.array([1, 1, 1.3])
MIDDLE = np.array([40.0, 38, 26])  # in mm


def arc(radius=24, count=7, first=20, last=160):
    # Points on a piece of circle in the plane of x and z, in voxels.
    angles = np.radians(np.linspace(first, last, count))
    return (MIDDLE + radius * np.stack([np.cos(angles), 0 * angles, 0.8 * np.sin(angles)], axis=1)) / SPACING


@pytest.fixture(scope="module")
def tube():
    # A bent tube of radius 4 mm around the curve, in a volume where the voxels are not cubes.
    points = arc()
    line = curve.walk(points, SPACING, 0.25)[0]
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in (80, 60, 50)], indexing="ij"), axis=-1) * SPACING
    distance = np.min([np.linalg.norm(grid - p, axis=-1) for p in line[::2]], axis=0)
    return np.asfortranarray(np.where(distance <= 4, 200, 0).astype(np.uint8)), points


def test_curve_goes_through_the_points_and_the_steps_are_equal():
    points = arc()
    positions, directions, total = curve.walk(points, SPACING, 0.5)
    for point in points[:-1] * SPACING:
        assert np.min(np.linalg.norm(positions - point, axis=1)) < 0.26  # half a step
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    assert np.allclose(steps, 0.5, atol=0.002)
    assert np.allclose(np.linalg.norm(directions, axis=1), 1)
    assert np.allclose(directions[1:-1], (positions[2:] - positions[:-2]) / 1.0, atol=0.01)
    assert total == pytest.approx(0.5 * (len(positions) - 1), abs=0.5)


def test_length_of_a_circle_and_of_a_line():
    angles = np.radians(np.linspace(0, 180, 13))
    circle = 50 * np.stack([np.cos(angles), np.sin(angles), 0 * angles], axis=1)
    assert curve.walk(circle, np.ones(3), 1)[2] == pytest.approx(50 * np.pi, rel=0.002)
    positions, directions, total = curve.walk([[0, 0, 0], [3, 0, 0], [3, 0, 10]][::2], SPACING, 1)
    assert total == pytest.approx(np.linalg.norm([3, 13]))  # 10 voxels of 1.3 mm
    assert np.allclose(directions, np.array([3, 0, 13]) / total)


def test_planes_are_across_the_curve_and_never_spin():
    points = arc() + np.array([0, 1, 0]) * np.linspace(0, 12, 7)[:, None]  # not in one plane
    positions, directions, _ = curve.walk(points, SPACING, 1)
    views = curve.follow(points, SPACING, 1, 30)
    assert len(views) == len(positions)
    for view, position, direction in zip(views, positions, directions):
        assert np.allclose(view.center * SPACING, position)
        assert abs(view.turn[:, 2] @ direction) == pytest.approx(1)
        assert np.allclose(view.turn.T @ view.turn, np.eye(3))
        assert np.linalg.det(view.turn) == pytest.approx(1)
    for before, after in zip(views, views[1:]):
        # The turn between two images is only the turn of the curve: nothing around its own direction.
        turn = after.turn @ before.turn.T
        around = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]]) / 2
        assert abs(around @ before.turn[:, 2]) < 1e-9


def test_a_bent_tube_is_always_a_disk_of_the_same_size(tube):
    volume, points = tube
    for view in curve.follow(points, SPACING, 6, 24)[1:-1]:
        image = extract_slice(volume, *four_points(corners(view, SPACING)), smooth=True) > 100
        rows, cols = np.nonzero(image)
        dab, dbc = check_shape(*four_points(corners(view, SPACING)))[4:]
        height, width = 24 / dab, 24 / dbc  # size of a pixel in mm
        assert image.sum() * height * width == pytest.approx(np.pi * 16, rel=0.12)
        assert (rows.mean() + 1) * height == pytest.approx(12, abs=0.6)  # in the middle of the image
        assert cols.mean() * width == pytest.approx(12, abs=0.6)


@pytest.mark.parametrize("angle", [0, 45, 90])
def test_the_unrolled_tube_is_a_straight_band(tube, angle):
    volume, points = tube
    image, pixel = curve.unroll(volume, points, SPACING, 24, angle)
    total = curve.walk(points, SPACING, 1)[2]
    assert pixel == 1 and image.shape == (25, int(total) + 1) and image.dtype == volume.dtype
    band = image > 100
    assert np.all(band[12])  # the curve is the row in the middle
    assert np.all(np.abs(band[:, 2:-2].sum(axis=0) - 8) <= 1)  # 8 mm everywhere
    assert np.all(np.abs(np.argmax(band[:, 2:-2], axis=0) - 8) <= 1)


@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1, 0], [0, 6, 3, 1, 5, 2, 4], [3, 2, 4, 1, 5, 0, 6], [2, 5, 0, 6, 3, 1, 4]])
def test_points_clicked_in_any_order_make_the_same_curve(order):
    # The croissant of demo/croissant_points.csv, and a flatter curve where the voxels are not cubes.
    croissant = [[165, 262, 62], [222, 262, 105], [262, 262, 170], [276, 262, 250], [262, 262, 330], [222, 262, 395], [165, 262, 438]]
    for points, spacing in ((croissant, np.full(3, 0.37)), (arc().tolist(), SPACING)):
        found = []
        for i in order:
            found.insert(curve.best_place(found, points[i], spacing), points[i])
        assert found == points or found == points[::-1]


def test_bad_curves():
    with pytest.raises(ValueError, match="at least 2 points"):
        curve.walk([[1, 2, 3]], SPACING, 1)
    with pytest.raises(ValueError, match="are the same"):
        curve.walk([[1, 2, 3], [1, 2, 3], [4, 5, 6]], SPACING, 1)
    with pytest.raises(ValueError, match="bigger than 0"):
        curve.walk([[1, 2, 3], [4, 5, 6]], SPACING, 0)


def test_command_writes_planes_for_ex0_and_the_image(tube, tmp_path, capsys):
    volume, points = tube
    nrrd.write(str(tmp_path / "v.nrrd"), volume, {"spacings": SPACING}, index_order="F")
    with open(tmp_path / "points.csv", "w", newline="") as file:
        csv.writer(file).writerows([["x", "y", "z"], *points])
    curve.main([str(tmp_path / name) for name in ("v.nrrd", "points.csv", "planes.csv")]
               + ["--size", "24", "--step", "2", "--image", str(tmp_path / "u.png")])
    planes = read_planes(tmp_path / "planes.csv")
    views = curve.follow(points, SPACING, 2, 24)
    assert len(planes) == len(views)
    assert np.allclose(planes[3][1], corners(views[3], SPACING), atol=1e-5)
    assert Image.open(tmp_path / "u.png").size[1] == 25
    assert "Curve of" in capsys.readouterr().out
    (tmp_path / "points.csv").write_text("x,y,z\n1,2\n")
    with pytest.raises(ValueError, match="x,y,z"):
        curve.read_points(tmp_path / "points.csv")


@pytest.mark.parametrize("yaw, pitch, roll", [(0, 0, 0), (30, 20, -50), (-170, 80, 100), (90, -45, 179), (40, 90, 0), (-60, -90, 0)])
def test_angles_of_a_turn(yaw, pitch, roll):
    right, down = np.array([0, 0, -1.0]), np.array([0, 1.0, 0])
    turn = turned(right, down, yaw, pitch, roll)
    assert np.allclose(yaw_pitch_roll(right, down, turn), (yaw, pitch, roll), atol=1e-4)
    assert np.allclose(turned(right, down, *yaw_pitch_roll(right, down, turn)), turn)
