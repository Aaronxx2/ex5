# Finds a whole object from one voxel (the brain, for example), and gives its volume in cm3.
# Needs: python -m pip install -r requirements-numba.txt
#
#   1. a limit cuts the volume in two: what is bright and what is dark
#   2. take off a few layers of the bright voxels: the thin passages to other objects disappear
#   3. from the chosen voxel, keep what touches it
#   4. put the layers back, only on the bright voxels
#
# So the object can have many different grays inside: it stops at the dark wall around it.
# The limit and the number of layers are found alone, and the user can change them.
# From a dark voxel it is the same with bright and dark exchanged.
#
# One limit for the whole scan is not enough for a small dark object inside a bright one: a blood clot
# is darker than the blood, but brighter than the air. The region then runs to the edge of the scan, and
# we search again, only around the click (see find_dark).
#
# check_region.py measures the errors on balls and clots of known volume.

from collections import namedtuple

import numpy as np
from numba import njit, prange

MOST_LAYERS = 8  # an object that needs more is not separated by its shape
BOX = 50  # find_dark looks at this number of voxels on each side of the click
MORE_LAYERS = 3  # find_dark puts back more layers than it took off: the corners, and a part of the stalk

# mask: 1 in the region and 0 outside, same shape as the volume. count: number of voxels inside.
# limit: between bright and dark. bright: is the region the bright side? passage: number of layers.
Region = namedtuple("Region", "mask count limit bright passage")


# In these functions x is the inside loop, because x is first in memory (like a NRRD file).

@njit(parallel=True, cache=True)
def one_side(volume, limit, bright):
    sx, sy, sz = volume.shape
    mask = np.empty((sz, sy, sx), dtype=np.uint8).T
    for z in prange(sz):
        for y in range(sy):
            for x in range(sx):
                mask[x, y, z] = (volume[x, y, z] >= limit) == bright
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
def touching(mask, out, x, y, z):
    # What touches the voxel (x, y, z), like the paint bucket of a drawing program, in 3D.
    # It fills a whole line along x at once, then looks at the 4 lines next to it.
    # `todo` is the list of the voxels where a line still has to be filled.
    # It writes 1 in `out` and returns the number of voxels.
    sx, sy, sz = mask.shape
    count = 0
    todo = [(x, y, z)]
    while todo:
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
    return count


@njit(parallel=True, cache=True)
def fill_specks(mask):
    # A voxel with its 6 neighbors in the mask is only noise: put it in the mask too.
    sx, sy, sz = mask.shape
    out = np.empty((sz, sy, sx), dtype=np.uint8).T
    for z in prange(sz):
        for y in range(sy):
            for x in range(sx):
                out[x, y, z] = mask[x, y, z]
                if not mask[x, y, z] and 0 < x < sx - 1 and 0 < y < sy - 1 and 0 < z < sz - 1:
                    out[x, y, z] = (mask[x - 1, y, z] + mask[x + 1, y, z] + mask[x, y - 1, z]
                                    + mask[x, y + 1, z] + mask[x, y, z - 1] + mask[x, y, z + 1]) == 6
    return out


def biggest_piece(mask, voxel, distance):
    # The biggest piece of the mask that has a voxel near this one: not a crumb that is a little nearer.
    box, first = around(mask, voxel, distance)
    seen, best, size, pieces = np.zeros_like(mask), None, 0, 0
    for start in (np.argwhere(box) + first).tolist():
        if not seen[tuple(start)]:
            count = touching(mask, seen, *start)
            pieces += 1
            if count > size:
                best, size = start, count
    if pieces < 2:
        return seen if pieces else None
    piece = np.zeros_like(mask)
    touching(mask, piece, *best)
    return piece


@njit(parallel=True, cache=True)
def count_lost(left, before, piece):
    # Voxels that are still there and were in the region before, but not in the piece we keep.
    sx, sy, sz = left.shape
    count = 0
    for z in prange(sz):
        for y in range(sy):
            for x in range(sx):
                count += left[x, y, z] and before[x, y, z] and not piece[x, y, z]
    return count


def around(volume, voxel, distance):
    # The small box of voxels around a voxel, and its first voxel.
    first = np.maximum(np.array(voxel) - distance, 0)
    return volume[tuple(slice(a, v + distance + 1) for a, v in zip(first, voxel))], first


def ready(volume):
    # Numba needs the byte order of the PC, and x first in memory. No copy for a NRRD file.
    return np.asfortranarray(volume.astype(volume.dtype.newbyteorder("="), copy=False))


def dark_limit(volume):
    # The value between the dark voxels and the bright ones (Otsu's method): it tries 255 limits
    # and takes the one where the two groups are the farthest from each other.
    sample = volume.ravel(order="K")[::max(1, volume.size // 1_000_000)].astype(float)
    inside = sample[sample > sample.min()]
    if inside.size == 0:
        return float(sample.min())  # only one value
    # A few very bright voxels (the fat in a head) must not pull the limit up.
    sample = np.minimum(sample, np.percentile(inside, 99.5))
    counts, edges = np.histogram(sample, 256)
    middles = (edges[1:] + edges[:-1]) / 2
    dark, total = np.cumsum(counts)[:-1], counts.sum()
    dark_sum, whole_sum = np.cumsum(counts * middles)[:-1], np.sum(counts * middles)
    gap = whole_sum / total * dark - dark_sum  # how far the dark group is from the mean
    score = gap ** 2 / (dark * (total - dark))
    # When there is nothing between the groups, many limits are as good: take the one in the middle.
    return float(np.mean(edges[1:-1][score >= score.max() * (1 - 1e-9)]))


def is_bright(volume, voxel, limit):
    # Dark only when the voxel and what is around it are dark: a dark voxel in a bright object is
    # noise, and a bright voxel with dark ones around is on the edge of a bright object.
    return bool(volume[tuple(voxel)] >= limit or around(volume, voxel, 1)[0].mean() >= limit)


def pieces(volume, voxel, limit):
    # The region of the voxel with 0, 1, 2... layers taken off, until nothing is left:
    # (region, lost). lost: how big is what has just come off, compared to what we keep.
    volume, bright = ready(volume), is_bright(volume, voxel, limit)
    allowed = left = fill_specks(one_side(volume, limit, bright))
    before = None
    for passage in range(MOST_LAYERS + 1):
        if passage:
            left = shrink(left)
        # The chosen voxel can be in the layers we took off: look a little around it.
        piece = biggest_piece(left, voxel, passage + 2)
        if piece is None:
            return
        # Another object that was in the region before, and that does not touch it any more.
        lost = 0 if before is None else count_lost(left, before, piece) / np.count_nonzero(piece)
        mask = piece
        for _ in range(passage):
            mask = widen(mask, allowed)
        yield Region(mask, int(np.count_nonzero(mask)), limit, bright, passage), lost
        before = mask


def grow(volume, voxel, limit, passage):
    # The region with this limit and this number of layers. None when nothing is left there.
    return next((region for region, _ in pieces(volume, voxel, limit) if region.passage == passage), None)


def find(volume, voxel):
    # The same, but it chooses the limit and the number of layers alone.
    region = find_whole(volume, voxel)
    if region and touches_edge(region.mask):
        return find_dark(volume, voxel) or region
    return region


def find_whole(volume, voxel):
    # With one limit for the whole scan.
    counts, losses, before, best = [], [], None, None
    for region, lost in pieces(volume, voxel, dark_limit(volume)):
        counts.append(region.count)
        losses.append(lost)
        # We must see the next size to know that a region is good. Keep only the best one: in a
        # big volume all of them would fill the memory.
        if best_passage(counts, losses) == region.passage - 1:
            best = before
        before = region
    return best or before


def best_passage(counts, losses):
    # With 0, 1, 2... layers taken off. The good number is the one where the biggest other object
    # comes off, and after which the region stays almost the same. When nothing comes off, the
    # object is alone. When the region goes on falling to pieces, the object itself is made of
    # thin layers (the croissant). In both cases: do not take off anything.
    best, biggest = 0, 0.05  # less than 5% is a crumb
    for passage in range(1, len(counts) - 1):
        if losses[passage] > biggest and counts[passage + 1] > 0.8 * counts[passage]:
            best, biggest = passage, losses[passage]
    return best


# -- A small dark object inside a bright one, like a clot in a vessel
#
# The idea is from Mori et al., "Recognition of bronchus in three-dimensional X-ray CT images", ICPR 1996:
# raise the limit until the region suddenly leaks out of the object, and stop just before.

def touches_edge(mask):
    return bool(mask[[0, -1]].any() or mask[:, [0, -1]].any() or mask[:, :, [0, -1]].any())


def first_piece(left, allowed, voxel, passage):
    # The piece of `left` that we meet first when we walk from the click, only on the allowed voxels.
    # Not the biggest one near the click: next to a small clot, this is the wall of the vessel.
    distance = passage + 4
    box, first = around(allowed, voxel, distance)
    box, goal = np.asfortranarray(box), around(left, voxel, distance)[0]
    starts = np.argwhere(box)
    if len(starts) == 0:
        return None
    steps = np.abs(starts + first - voxel).sum(axis=1)
    if steps.min() > 2:
        return None
    walked = np.zeros_like(box)
    walked[tuple(starts[steps.argmin()])] = 1
    for _ in range(distance):
        met = np.argwhere(walked & goal)
        if len(met):
            piece = np.zeros_like(left)
            touching(left, piece, *(met[0] + first).tolist())
            return piece
        walked = widen(walked, box)
    return None


def dark_piece(box, voxel, limit, passage, more=0):
    # The dark region with this limit and this number of layers: (mask or None, does it leak?).
    allowed = left = fill_specks(one_side(box, float(limit), False))
    for _ in range(passage):
        left = shrink(left)
    piece = first_piece(left, allowed, voxel, passage)
    if piece is None:
        return None, False
    leaks = touches_edge(piece)
    for _ in range(passage + more):
        piece = widen(piece, allowed)
    return piece, leaks


def before_the_leak(box, voxel, passage):
    # The highest limit without a leak: (region, limit). Each step cuts the interval in two.
    region, low, high = None, float(around(box, voxel, 1)[0].min()), float(np.percentile(box, 99))
    for _ in range(9):
        limit = (low + high) / 2
        piece, leaks = dark_piece(box, voxel, limit, passage)
        if leaks:
            high = limit
        else:
            low = limit
            region = region if piece is None else piece
    return region, low


def gray_inside(box, mask):
    middle = shrink(mask)  # without the edge, where the grays are mixed
    return float(np.median(box[middle > 0] if middle.any() else box[mask > 0]))


def bright_around(box, mask):
    # The bright side of what is 3 or 4 voxels around the region (the blood, and not the wall), and
    # its share of all that is there.
    everywhere = np.ones_like(mask)
    near = widen(widen(mask, everywhere), everywhere)
    far = widen(widen(near, everywhere), everywhere)
    values = box[(far > 0) & (near == 0)]
    bright = values[values >= (gray_inside(box, mask) + np.percentile(values, 90)) / 2]
    return bright, len(bright) / len(values)


def is_clear(box, mask):
    # A real object, and not a dark spot in the noise: it is really inside something brighter, and the
    # step between the two is much bigger than the noise.
    bright, share = bright_around(box, mask)
    return share > 0.7 and np.median(bright) - gray_inside(box, mask) > 5 * bright.std()


def find_dark(volume, voxel):
    # The dark object under the click, or None. The limit is in the middle, between its gray and the
    # gray around it. We take off as few layers as possible: 1, or more when it still leaks.
    volume = ready(volume)
    box, first = around(volume, voxel, BOX)
    box, voxel = np.asfortranarray(box), tuple(int(v - f) for v, f in zip(voxel, first))
    click = float(np.median(around(box, voxel, 1)[0]))
    for passage in (1, 2, 3):
        region, leak = before_the_leak(box, voxel, passage)
        if region is None:
            continue
        # Just before the leak the region already goes along the wall: read the gray around it a little sooner.
        clean, leaks = dark_piece(box, voxel, click + 0.9 * (leak - click), passage)
        bright = bright_around(box, region if clean is None or leaks else clean)[0]
        limit = (gray_inside(box, region) + float(np.median(bright))) / 2
        region, leaks = dark_piece(box, voxel, limit, passage, MORE_LAYERS)
        if region is not None and not leaks:
            if not is_clear(box, region):
                return None
            mask = np.zeros_like(volume, dtype=np.uint8)
            mask[tuple(slice(f, f + n) for f, n in zip(first, box.shape))] = region
            return Region(mask, int(np.count_nonzero(mask)), limit, False, passage)
    return None


def cubic_cm(region, spacing):
    return region.count * float(np.prod(spacing)) / 1000
