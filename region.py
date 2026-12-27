# Finds a region from one voxel: all the voxels of about the same value that touch each other
# (region growing). It gives the volume of a part of the scan in cm3, for example the brain.
# Needs: python -m pip install -r requirements-numba.txt
#
# The simple version goes too far: in the head, a few voxels are enough to go from the brain
# to the skin. So the region can't go through a thin passage:
#   1. keep the voxels of about the same value
#   2. take off `passage` layers of voxels: the thin passages disappear
#   3. from the chosen voxel, keep what touches it
#   4. put the layers back, only on the voxels of step 1
# "About the same value" is found alone (see find), and the user can change it.

from collections import namedtuple

import numpy as np
from numba import njit, prange

# mask: 1 in the region and 0 outside, same shape as the volume. count: number of voxels inside.
# value, tolerance: the values of the region are between value - tolerance and value + tolerance.
Region = namedtuple("Region", "mask count value tolerance")


# In these functions x is the inside loop, because x is first in memory (like a NRRD file).

@njit(parallel=True, cache=True)
def between(volume, low, high):
    sx, sy, sz = volume.shape
    mask = np.empty((sz, sy, sx), dtype=np.uint8).T
    for z in prange(sz):
        for y in range(sy):
            for x in range(sx):
                mask[x, y, z] = low <= volume[x, y, z] <= high
    return mask


@njit(parallel=True, cache=True)
def shrink(mask):
    # Takes off one layer: keeps the voxels whose 6 neighbors are also in the mask.
    # What is outside the volume does not count: a neck cut by the edge of the scan goes on.
    sx, sy, sz = mask.shape
    out = np.empty((sz, sy, sx), dtype=np.uint8).T
    for z in prange(sz):
        for y in range(sy):
            for x in range(sx):
                out[x, y, z] = (mask[x, y, z]
                                and (x == 0 or mask[x - 1, y, z]) and (x == sx - 1 or mask[x + 1, y, z])
                                and (y == 0 or mask[x, y - 1, z]) and (y == sy - 1 or mask[x, y + 1, z])
                                and (z == 0 or mask[x, y, z - 1]) and (z == sz - 1 or mask[x, y, z + 1]))
    return out


@njit(parallel=True, cache=True)
def widen(mask, allowed):
    # Adds one layer, only on the allowed voxels.
    sx, sy, sz = mask.shape
    out = np.empty((sz, sy, sx), dtype=np.uint8).T
    for z in prange(sz):
        for y in range(sy):
            for x in range(sx):
                out[x, y, z] = mask[x, y, z] or (allowed[x, y, z] and (
                    (x > 0 and mask[x - 1, y, z]) or (x < sx - 1 and mask[x + 1, y, z])
                    or (y > 0 and mask[x, y - 1, z]) or (y < sy - 1 and mask[x, y + 1, z])
                    or (z > 0 and mask[x, y, z - 1]) or (z < sz - 1 and mask[x, y, z + 1])) != 0)
    return out


@njit(cache=True)
def touching(mask, x, y, z, limit):
    # What touches the voxel (x, y, z), like the paint bucket of a drawing program, in 3D.
    # It fills a whole line along x at once, then looks at the 4 lines next to it.
    # `todo` is the list of the voxels where a line still has to be filled.
    # It stops after `limit` voxels.
    sx, sy, sz = mask.shape
    out = np.zeros((sz, sy, sx), dtype=np.uint8).T
    todo = [(x, y, z)]
    count = 0
    while todo and count < limit:
        x, y, z = todo.pop()
        if out[x, y, z]:
            continue
        first = last = x
        while first > 0 and mask[first - 1, y, z]:
            first -= 1
        while last < sx - 1 and mask[last + 1, y, z]:
            last += 1
        out[first:last + 1, y, z] = 1
        count += last + 1 - first
        for j, k in ((y - 1, z), (y + 1, z), (y, z - 1), (y, z + 1)):
            if 0 <= j < sy and 0 <= k < sz:
                for i in range(first, last + 1):
                    # One voxel per line is enough: the first one that touches our line.
                    if mask[i, j, k] and not out[i, j, k] and (i == first or not mask[i - 1, j, k]):
                        todo.append((i, j, k))
    return out


def around(volume, voxel, distance):
    # The small box of voxels around a voxel, and its first voxel.
    first = np.maximum(np.array(voxel) - distance, 0)
    return volume[tuple(slice(a, v + distance + 1) for a, v in zip(first, voxel))], first


def usual_value(volume, voxel, tolerance):
    # The value to look for. One voxel alone has too much noise, and a part of the body is never
    # all the same gray: from the value of the click, go to the mean of the voxels around that
    # look like it, a few times. In the brain, it ends between the gray matter and the white one.
    value = around(volume, voxel, 1)[0].mean()
    box = around(volume, voxel, 15)[0].astype(float)
    for _ in range(5):
        near = box[np.abs(box - value) <= tolerance]
        if near.size == 0:
            break
        value = near.mean()
    return float(value)


def ready(volume):
    # Numba needs the byte order of the PC, and x first in memory. No copy for a NRRD file.
    return np.asfortranarray(volume.astype(volume.dtype.newbyteorder("="), copy=False))


def grow(volume, voxel, value, tolerance, passage=3, limit=None):
    # The region of `voxel`: the values between value - tolerance and value + tolerance.
    # passage: number of layers of step 2. limit: stop after about this number of voxels.
    # Returns None when there is nothing thick enough there.
    volume = ready(volume)
    allowed = between(volume, value - tolerance, value + tolerance)
    mask = allowed
    for _ in range(passage):
        mask = shrink(mask)
    # The chosen voxel can be in the layers we took off: start from the nearest one that is left.
    box, first = around(mask, voxel, passage + 2)
    left = np.argwhere(box) + first
    if len(left) == 0:
        return None
    start = left[np.argmin(np.sum((left - voxel) ** 2, axis=1))]
    mask = touching(mask, *(int(i) for i in start), limit or volume.size)
    for _ in range(passage):
        mask = widen(mask, allowed)
    return Region(mask, int(np.count_nonzero(mask)), value, tolerance)


def find(volume, voxel, most, passage=3):
    # The same, but it chooses the tolerance alone, up to `most`. With a bigger and bigger
    # tolerance the region grows slowly, and suddenly jumps when it goes through a wall (from the
    # brain to the skin, or from the croissant to the air). The good one is just before.
    volume = ready(volume)
    value = usual_value(volume, voxel, most / 2)
    tolerances, counts = [], []
    for tolerance in np.linspace(most / 4, most, 14).tolist():
        region = grow(volume, voxel, value, tolerance, passage, limit=volume.size // 2)
        if region and region.count >= volume.size // 2:
            break  # more than half of the scan: this is the background
        if region:
            tolerances.append(tolerance)
            counts.append(region.count)
    if not counts:
        return None
    return grow(volume, voxel, value, tolerances[before_the_jump(counts)], passage)


def before_the_jump(counts):
    # Which size is the last one before the biggest jump (the last of all when there is no jump).
    # Less than 20% more is not a jump. 10 times more is not one either: it is a very small
    # island that joins the rest of the same part.
    jumps = [after - before if 1.2 * before < after < 10 * before else 0 for before, after in zip(counts, counts[1:])]
    if not any(jumps):
        return len(counts) - 1
    i = int(np.argmax(jumps))
    # The region can start to leak a little before. Then it grows faster and faster: go back.
    growth = [after / before - 1 for before, after in zip(counts, counts[1:])]
    while i >= 2 and growth[i - 1] > max(growth[i - 2], 0.01):
        i -= 1
    return i


def cubic_cm(region, spacing):
    return region.count * float(np.prod(spacing)) / 1000
