# Where the left, the front and the head of the patient are in a volume, and the three
# usual slices of a medical viewer: axial (horizontal), coronal (front), sagittal (side).
#
# An "arrow" is (axis of the volume, 1 or -1): (2, -1) goes along z, backward.

from collections import namedtuple
from itertools import permutations

import numpy as np

from Ex0 import read_header

# The file says which space its directions use. Here: (left, posterior, superior) of the patient.
SPACES = {
    "left-posterior-superior": (1, 1, 1), "lps": (1, 1, 1),
    "right-anterior-superior": (-1, -1, 1), "ras": (-1, -1, 1),
    "left-anterior-superior": (1, -1, 1), "las": (1, -1, 1),
}
# L left, R right, P posterior (back), A anterior (front), S superior (head), I inferior (feet).
LETTERS = ("LR", "PA", "SI")

# right, down: the arrows of the image. through: the arrow of the mouse wheel.
Slice = namedtuple("Slice", "name right down through")


def read_directions(nrrd_path):
    # Row i: where the axis i of the volume goes, as (left, posterior, superior), length 1.
    # None when the file does not say it.
    header = read_header(nrrd_path)
    signs = SPACES.get(str(header.get("space", "")).lower())
    if signs is None or header.get("space directions") is None:
        return None
    directions = np.array(header["space directions"], dtype=float)
    lengths = np.linalg.norm(directions, axis=-1)
    if directions.shape != (3, 3) or not np.all(np.isfinite(lengths)) or np.any(lengths == 0):
        return None
    return directions / lengths[:, None] * signs


def letters(direction, directions):
    # The side of the patient in this direction (in mm along x, y, z): "L", or "LA" between two sides.
    if directions is None:
        return ""
    patient = np.asarray(direction) @ directions
    patient = patient / np.linalg.norm(patient)
    # A side counts when the direction is more than 22.5 degrees away from the other sides.
    order = [k for k in np.argsort(-np.abs(patient), kind="stable") if abs(patient[k]) > 0.383]
    return "".join(LETTERS[k][0 if patient[k] > 0 else 1] for k in order)


def three_slices(directions):
    # The three slices, turned like in a medical viewer: the left of the patient is on the
    # right of the image (the patient is in front of us), the head or the front is up.
    if directions is None:
        return [Slice("Facing x", (2, 1), (1, 1), (0, 1)), Slice("Facing y", (2, 1), (0, 1), (1, 1)),
                Slice("Facing z", (0, 1), (1, 1), (2, 1))]
    # The axis of the volume that is the nearest to each axis of the patient.
    axes = max(permutations(range(3)), key=lambda axes: sum(abs(directions[axis, k]) for k, axis in enumerate(axes)))
    left, back, head = [(axis, 1 if directions[axis, k] > 0 else -1) for k, axis in enumerate(axes)]
    front, feet = (back[0], -back[1]), (head[0], -head[1])
    return [Slice("Axial (horizontal)", left, back, head), Slice("Coronal (front)", left, feet, front),
            Slice("Sagittal (side)", back, feet, left)]


def slice_image(volume, pivot, cut):
    # The voxels of a slice that goes through the pivot (nearest layer, .5 goes up).
    # No need for slicing.py: the slice follows the axes of the volume.
    axis = cut.through[0]
    index = [slice(None)] * 3
    index[axis] = min(max(int(np.floor(pivot[axis] + 0.5)), 0), volume.shape[axis] - 1)
    image = volume[tuple(index)]
    if cut.down[0] > cut.right[0]:
        image = image.T
    return image[::cut.down[1], ::cut.right[1]]


def along(arrow, value, shape):
    # From a voxel index to a column (or row) of the image, and also from a column to a voxel index.
    axis, sign = arrow
    return value if sign > 0 else shape[axis] - 1 - value


def plane_line(point, normal, pivot, cut, shape, spacing):
    # Where a plane crosses the slice, in mm on the image: (a point of the line, its direction).
    # point is in voxels and normal in mm. None when the plane is parallel to the slice.
    normal = normal / np.linalg.norm(normal)
    n = np.array([normal[axis] * sign for axis, sign in (cut.right, cut.down)])
    size = np.hypot(*n)
    if size < 1e-3:
        return None
    axis = cut.through[0]
    away = (pivot[axis] - point[axis]) * spacing[axis] * normal[axis]
    start = np.array([along(arrow, point[arrow[0]], shape) * spacing[arrow[0]] for arrow in (cut.right, cut.down)])
    return start - n * away / size ** 2, np.array([-n[1], n[0]]) / size
