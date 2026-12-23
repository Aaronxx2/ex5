# The sides of the patient (orientation.py), in every way a volume can be stored.

from itertools import permutations, product

import nrrd
import numpy as np
import pytest

from orientation import along, letters, plane_line, read_directions, slice_image, three_slices

MRHEAD = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])  # x to the back, y to the feet, z to the right
EVERY_WAY = [np.eye(3)[list(axes)] * np.array(signs)[:, None]
             for axes in permutations(range(3)) for signs in product((1, -1), repeat=3)]


def write(tmp_path, **header):
    nrrd.write(str(tmp_path / "v.nrrd"), np.zeros((4, 4, 4), dtype=np.uint8), header, index_order="F")
    return tmp_path / "v.nrrd"


def test_directions_of_a_file(tmp_path):
    vectors = np.array([[0, 1, 0], [0, 0, -1], [-1.3, 0, 0]])
    path = write(tmp_path, **{"space": "left-posterior-superior", "space directions": vectors})
    assert np.allclose(read_directions(path), MRHEAD)
    # The same numbers in the other usual space: left and right, front and back are exchanged.
    path = write(tmp_path, **{"space": "right-anterior-superior", "space directions": vectors})
    assert np.allclose(read_directions(path), MRHEAD * [-1, -1, 1])


def test_file_without_directions(tmp_path):
    assert read_directions(write(tmp_path, spacings=[1, 1, 1.3])) is None
    assert letters([1, 0, 0], None) == ""
    assert [cut.name for cut in three_slices(None)] == ["Facing x", "Facing y", "Facing z"]


def test_letters():
    assert [letters(axis, MRHEAD) for axis in np.eye(3)] == ["P", "I", "R"]
    assert [letters(-axis, MRHEAD) for axis in np.eye(3)] == ["A", "S", "L"]
    assert letters([1, 0.1, 0], MRHEAD) == "P"  # almost straight
    assert letters([1, 0.9, 0], MRHEAD) == "PI"  # between two sides: the nearest first


@pytest.mark.parametrize("directions", EVERY_WAY)
def test_slices_are_turned_like_in_a_medical_viewer(directions):
    # Each voxel contains its distance to the left, to the back or to the head of the patient.
    shape = (4, 5, 6)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), axis=-1)
    left, back, head = np.moveaxis(grid @ directions, -1, 0)
    pivot = np.array([1, 2, 3])
    axial, coronal, sagittal = three_slices(directions)
    for cut, volume, axis in [(axial, left, 1), (axial, back, 0), (coronal, left, 1), (coronal, -head, 0),
                              (sagittal, back, 1), (sagittal, -head, 0)]:
        # It grows by 1 at each column (axis 1) or row (axis 0), and only there.
        image = slice_image(volume, pivot, cut)
        assert np.all(np.diff(image, axis=axis) == 1)
        assert np.all(np.diff(image, axis=1 - axis) == 0)
    # The three slices go through the pivot, at the place given by along().
    spot = np.zeros(shape)
    spot[tuple(pivot)] = 1
    for cut in (axial, coronal, sagittal):
        image = slice_image(spot, pivot, cut)
        assert image.sum() == 1
        assert image[along(cut.down, pivot[cut.down[0]], shape), along(cut.right, pivot[cut.right[0]], shape)] == 1


def test_oblique_volume_uses_the_nearest_sides():
    angle = np.radians(20)
    turn = np.array([[np.cos(angle), np.sin(angle), 0], [-np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    assert three_slices(turn) == three_slices(np.eye(3))


@pytest.mark.parametrize("directions", EVERY_WAY[::5])
def test_line_of_a_plane_on_a_slice(directions):
    shape, spacing = (40, 50, 60), np.array([1, 0.8, 1.3])
    rng = np.random.default_rng(1)
    for _ in range(20):
        point, pivot, normal = rng.uniform(5, 35, 3), rng.uniform(5, 35, 3), rng.normal(size=3)
        for cut in three_slices(directions):
            start, direction = plane_line(point, normal, pivot, cut, shape, spacing)
            for step in (-10, 0, 25):
                # Back to a voxel: it must be on the slice and on the plane.
                place = pivot.copy()
                for value, arrow in zip(start + step * direction, (cut.right, cut.down)):
                    place[arrow[0]] = along(arrow, value / spacing[arrow[0]], shape)
                assert ((place - point) * spacing) @ normal == pytest.approx(0, abs=1e-6)
    assert plane_line(point, np.eye(3)[cut.through[0]], pivot, cut, shape, spacing) is None  # parallel
