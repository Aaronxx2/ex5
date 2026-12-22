# The cut of slicing.py on an NVIDIA graphics card, with a CUDA kernel.
# Needs CuPy: python -m pip install -r requirements-gpu.txt
#
# This is the loop version (tests/slow_slicing.py) without its two loops:
#   1. the kernel find_rows runs one thread per row: where the row starts, its step, its length;
#   2. the kernel cut runs one thread per pixel (y, x1), and reads the voxel.
# The first one is only there for the speed: a row has the same start for its 700 pixels.
# CuPy only sends the data to the card, compiles the kernel and starts it.

import cupy as cp
import cupyx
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

struct Row {
    double start[3];  // the point of x1 = 0
    double step[3];   // dp, from one pixel to the next
    double last;      // last x1 of the row
    double shift;     // the row is centered in the image: column = shift + x1
};

extern "C" __global__ void find_rows(
    Row* rows, int height,
    double a1x, double a1y, double a1z, double a2x, double a2y, double a2z,
    double abx, double aby, double abz,  // v_ab, step of 1 along the side a1 -> b
    double acx, double acy, double acz,  // v_ac, step of 1 along the side a2 -> c
    double dab, double dbc, double tiny)
{
    // Each thread computes one row.
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= height) return;

    // Start and end of the row (the last step is shorter, see slicing.py).
    double step = y + 1;
    if (step > dab) step = dab;
    double x = a1x + step * abx, yy = a1y + step * aby, z = a1z + step * abz;
    double dx = (a2x + step * acx) - x;
    double dy = (a2y + step * acy) - yy;
    double dz = (a2z + step * acz) - z;

    double d12 = sqrt(dx * dx + dy * dy + dz * dz);
    if (d12 > dbc) d12 = dbc;
    rows[y] = {{x, yy, z}, {dx / d12, dy / d12, dz / d12}, floor(d12 + tiny), dbc / 2 - d12 / 2};
}

extern "C" __global__ void cut(
    const VOXEL* volume, int sx, int sy, int sz,
    VOXEL* E, int height, int width, const Row* rows, int smooth)
{
    // Each thread computes one pixel: row y, position x1 along the row.
    int x1 = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x1 >= width || y >= height) return;
    const Row& row = rows[y];
    if (x1 > row.last) return;  // after the end of the row

    // The point of this pixel. Outside the volume, E stays 0 (black).
    double px = row.start[0] + x1 * row.step[0];
    double py = row.start[1] + x1 * row.step[1];
    double pz = row.start[2] + x1 * row.step[2];
    if (!(px >= 0 && py >= 0 && pz >= 0 && px <= sx - 1 && py <= sy - 1 && pz <= sz - 1)) return;

    int x = (int)(row.shift + x1);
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

BLOCK = (32, 8)  # cut: threads are started in blocks of 32 columns x 8 rows
ROW_BLOCK = 64  # find_rows: blocks of 64 rows
ROW_NUMBERS = 8  # a Row is 8 doubles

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
        module = cp.RawModule(code=KERNEL, options=(f"-DVOXEL={voxel}", "--fmad=false"))
        self.find_rows, self.cut = module.get_function("find_rows"), module.get_function("cut")
        self.buffer = cupyx.empty_pinned(0, np.uint8)

    def cut_on_gpu(self, a1, a2, b, c, smooth=False):
        # Same image as slicing.extract_slice, left in the memory of the card.
        a1, a2, b, c, dab, dbc = check_shape(a1, a2, b, c)
        v_ab = (b - a1) / dab
        v_ac = (c - a2) / dab
        height, width = image_size(dab, dbc)

        numbers = [np.float64(v) for v in (*a1, *a2, *v_ab, *v_ac, dab, dbc, TINY)]
        rows = cp.empty((height, ROW_NUMBERS), dtype=np.float64)
        self.find_rows((-(-height // ROW_BLOCK),), (ROW_BLOCK,), (rows, np.int32(height), *numbers))

        # The card does its work in order: find_rows is finished when cut starts.
        E = cp.zeros((height, width), dtype=self.dtype)
        sizes = [np.int32(s) for s in self.shape]
        blocks = (-(-width // BLOCK[0]), -(-height // BLOCK[1]))  # rounded up
        self.cut(blocks, BLOCK, (self.voxels, *sizes, E, np.int32(height), np.int32(width), rows, np.int32(smooth)))
        return E

    def extract_slice(self, a1, a2, b, c, smooth=False):
        # Same as slicing.extract_slice: the image comes back as a NumPy array.
        E = self.cut_on_gpu(a1, a2, b, c, smooth)
        # The card copies faster to pinned memory (that Windows can't move). One buffer is kept
        # for all the cuts, so the image is copied out of it: the next cut must not change it.
        if self.buffer.size < E.nbytes:
            self.buffer = cupyx.empty_pinned(E.nbytes, np.uint8)
        image = self.buffer[:E.nbytes].view(E.dtype).reshape(E.shape)
        return cp.asnumpy(E, out=image).copy()
