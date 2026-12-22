# The cut of slicing.py on an NVIDIA graphics card, with a CUDA kernel.
# Needs CuPy: python -m pip install -r requirements-gpu.txt
#
# The kernel is the loop version (tests/slow_slicing.py) without its two loops:
# the card runs one thread per pixel (y, x1), and they all run at the same time.
# CuPy only sends the data to the card, compiles the kernel and starts it.

import cupy as cp
import numpy as np

from slicing import TINY, check_shape, image_size

# VOXEL is the type of a voxel, given at compile time.
# The decimal numbers are double (64 bits), like in NumPy: float is faster but changes some pixels.
KERNEL = """
// Trilinear interpolation, same steps as read_smooth in slicing.py.
__device__ double read_smooth(const VOXEL* volume, long long sx, long long sy, long long sz,
                              double px, double py, double pz)
{
    long long ix = (long long)px, iy = (long long)py, iz = (long long)pz;
    double fx = px - ix, fy = py - iy, fz = pz - iz;
    long long jx = min(ix + 1, sx - 1), jy = min(iy + 1, sy - 1), jz = min(iz + 1, sz - 1);

    long long ys[4] = {iy, jy, iy, jy}, zs[4] = {iz, iz, jz, jz};
    double v[4];  // the 8 voxels mixed along x
    for (int k = 0; k < 4; k++) {
        const VOXEL* row = volume + sx * (ys[k] + sy * zs[k]);
        double left = row[ix];
        v[k] = left + fx * (row[jx] - left);
    }
    double top = v[0] + fy * (v[1] - v[0]);
    double bottom = v[2] + fy * (v[3] - v[2]);
    return floor(top + fz * (bottom - top) + 0.5);
}

extern "C" __global__ void cut(
    const VOXEL* volume, int sx, int sy, int sz,
    VOXEL* E, int height, int width,
    double a1x, double a1y, double a1z, double a2x, double a2y, double a2z,
    double abx, double aby, double abz,  // v_ab, step of 1 along the side a1 -> b
    double acx, double acy, double acz,  // v_ac, step of 1 along the side a2 -> c
    double dab, double dbc, double tiny, int smooth)
{
    // Each thread computes one pixel: row y, position x1 along the row.
    int x1 = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x1 >= width || y >= height) return;

    // Start and end of the row (the last step is shorter, see slicing.py).
    double step = y + 1;
    if (step > dab) step = dab;
    double sx1 = a1x + step * abx, sy1 = a1y + step * aby, sz1 = a1z + step * abz;
    double dx = (a2x + step * acx) - sx1;
    double dy = (a2y + step * acy) - sy1;
    double dz = (a2z + step * acz) - sz1;

    double d12 = sqrt(dx * dx + dy * dy + dz * dz);
    if (d12 > dbc) d12 = dbc;
    if (x1 > floor(d12 + tiny)) return;  // after the end of the row

    // The point of this pixel. Outside the volume, E stays 0 (black).
    double px = sx1 + x1 * (dx / d12);
    double py = sy1 + x1 * (dy / d12);
    double pz = sz1 + x1 * (dz / d12);
    if (!(px >= 0 && py >= 0 && pz >= 0 && px <= sx - 1 && py <= sy - 1 && pz <= sz - 1)) return;

    int x = (int)((dbc / 2 - d12 / 2) + x1);  // the row is centered in the image
    if (x >= width) return;
    long long pixel = (long long)y * width + x;

    if (smooth) {
        E[pixel] = (VOXEL)read_smooth(volume, sx, sy, sz, px, py, pz);
        return;
    }
    // Nearest voxel, .5 goes up. x is first in memory, like in the NRRD file.
    long long ix = (long long)(px + 0.5);
    long long iy = (long long)(py + 0.5);
    long long iz = (long long)(pz + 0.5);
    E[pixel] = volume[ix + sx * (iy + sy * iz)];
}
"""

BLOCK = (32, 8)  # threads are started in blocks of 32 columns x 8 rows

C_TYPES = {"u1": "unsigned char", "i1": "signed char", "u2": "unsigned short", "i2": "short",
           "u4": "unsigned int", "i4": "int"}


def card_name():
    return cp.cuda.runtime.getDeviceProperties(0)["name"].decode()


class GpuVolume:
    # A volume copied once to the card, then cut as many times as needed.

    def __init__(self, volume):
        if not cp.cuda.is_available():
            raise ValueError("No NVIDIA graphics card found.")
        voxel = C_TYPES.get(volume.dtype.str[1:])
        if voxel is None:
            raise ValueError(f"The GPU version does not support voxels of type {volume.dtype}.")
        self.shape = volume.shape
        self.dtype = volume.dtype.newbyteorder("=")  # the card needs the byte order of the PC
        self.voxels = cp.asarray(volume.ravel(order="F").astype(self.dtype, copy=False))
        # fmad=false: no multiply and add in one step, which rounds differently from NumPy.
        self.kernel = cp.RawKernel(KERNEL, "cut", options=(f"-DVOXEL={voxel}", "--fmad=false"))

    def cut_on_gpu(self, a1, a2, b, c, smooth=False):
        # Same image as slicing.extract_slice, left in the memory of the card.
        a1, a2, b, c, dab, dbc = check_shape(a1, a2, b, c)
        v_ab = (b - a1) / dab
        v_ac = (c - a2) / dab
        height, width = image_size(dab, dbc)

        E = cp.zeros((height, width), dtype=self.dtype)
        numbers = [np.float64(v) for v in (*a1, *a2, *v_ab, *v_ac, dab, dbc, TINY)]
        sizes = [np.int32(s) for s in self.shape]
        blocks = (-(-width // BLOCK[0]), -(-height // BLOCK[1]))  # rounded up
        self.kernel(blocks, BLOCK, (self.voxels, *sizes, E, np.int32(height), np.int32(width), *numbers, np.int32(smooth)))
        return E

    def extract_slice(self, a1, a2, b, c, smooth=False):
        # Same as slicing.extract_slice: the image comes back as a NumPy array.
        return cp.asnumpy(self.cut_on_gpu(a1, a2, b, c, smooth))
