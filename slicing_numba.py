# The cut of slicing.py on all the cores of the processor, with Numba.
# Needs: python -m pip install -r requirements-numba.txt
#
# This is the loop version (tests/slow_slicing.py) again, one pixel at a time. Python alone
# is too slow for it (about 2 s for a big cut), but Numba translates the function to machine code
# the first time it is called, and gives the rows of the image to all the cores.

import math

import numpy as np
from numba import get_num_threads, njit, prange

from slicing import TINY, check_shape, image_size


@njit(cache=True)
def read_smooth(volume, px, py, pz):
    # Trilinear interpolation, same steps as read_smooth in slicing.py.
    sx, sy, sz = volume.shape
    ix, iy, iz = int(px), int(py), int(pz)
    fx, fy, fz = px - ix, py - iy, pz - iz
    jx, jy, jz = min(ix + 1, sx - 1), min(iy + 1, sy - 1), min(iz + 1, sz - 1)

    def mix_x(y, z):
        left = float(volume[ix, y, z])
        return left + fx * (float(volume[jx, y, z]) - left)

    top, bottom = mix_x(iy, iz), mix_x(iy, jz)
    top = top + fy * (mix_x(jy, iz) - top)
    bottom = bottom + fy * (mix_x(jy, jz) - bottom)
    return top + fz * (bottom - top)


# cache=True keeps the machine code in __pycache__, for the next time the program runs.
@njit(parallel=True, cache=True)
def fill_image(E, volume, a1, a2, v_ab, v_ac, dab, dbc, smooth, whole):
    # Writes the cut in E, which is full of 0. whole: the voxels are integers.
    height, width = E.shape
    sx, sy, sz = volume.shape

    # prange: the rows are shared between the cores. Two rows never write the same pixel.
    for y in prange(height):
        # Start and end of the row (the last step is shorter, see slicing.py).
        step = min(y + 1.0, dab)
        x0, y0, z0 = a1[0] + step * v_ab[0], a1[1] + step * v_ab[1], a1[2] + step * v_ab[2]
        dx = (a2[0] + step * v_ac[0]) - x0
        dy = (a2[1] + step * v_ac[1]) - y0
        dz = (a2[2] + step * v_ac[2]) - z0
        d12 = min(math.sqrt(dx * dx + dy * dy + dz * dz), dbc)
        dx, dy, dz = dx / d12, dy / d12, dz / d12
        shift = dbc / 2 - d12 / 2  # the row is centered in the image

        for x1 in range(int(math.floor(d12 + TINY)) + 1):
            # The point of this pixel. Outside the volume, E stays 0 (black).
            px, py, pz = x0 + x1 * dx, y0 + x1 * dy, z0 + x1 * dz
            if not (0 <= px <= sx - 1 and 0 <= py <= sy - 1 and 0 <= pz <= sz - 1):
                continue
            x = int(shift + x1)
            if x >= width:
                continue
            if smooth:
                value = read_smooth(volume, px, py, pz)
                E[y, x] = math.floor(value + 0.5) if whole else value
            else:
                E[y, x] = volume[int(px + 0.5), int(py + 0.5), int(pz + 0.5)]  # .5 goes up


def device_name():
    return f"Numba, {get_num_threads()} threads"


class NumbaVolume:
    # Same use as GpuVolume in slicing_gpu.py.

    def __init__(self, volume):
        if volume.dtype.kind not in "iuf" or volume.dtype.itemsize not in (1, 2, 4, 8) or volume.dtype == np.float16:
            raise ValueError(f"The Numba version does not support voxels of type {volume.dtype}.")
        # Numba needs the byte order of the PC. x first in memory, like a NRRD file: no copy then.
        self.volume = np.asfortranarray(volume.astype(volume.dtype.newbyteorder("="), copy=False))

    def extract_slice(self, a1, a2, b, c, smooth=False):
        # Same image as slicing.extract_slice.
        a1, a2, b, c, dab, dbc = check_shape(a1, a2, b, c)
        E = np.zeros(image_size(dab, dbc), dtype=self.volume.dtype)
        fill_image(E, self.volume, a1, a2, (b - a1) / dab, (c - a2) / dab, float(dab), float(dbc),
                   smooth, self.volume.dtype.kind in "iu")
        return E
