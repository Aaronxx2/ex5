# Chooses which version of the cut to use: NumPy, Numba (all the cores) or CUDA (NVIDIA card).
# They all give the same images. Numba and CuPy are imported only when they are needed.

import sys

from slicing import extract_slice

# About how many pixels NumPy computes in a second, measured on a 500^3 volume (docs/EXPERIMENT.md).
NUMPY_SPEED = 15e6
NUMPY_SMOOTH_SPEED = 3.5e6


class NumpyVolume:
    # Same use as GpuVolume and NumbaVolume, with only NumPy: slower, but it always works.
    def __init__(self, volume):
        self.volume = volume

    def extract_slice(self, *points, smooth=False):
        return extract_slice(self.volume, *points, smooth=smooth)


def open_version(volume, version):
    # version: "numpy", "numba" or "gpu". Returns (volume ready to cut, name of the version).
    if version == "numpy":
        return NumpyVolume(volume), "NumPy"
    try:
        if version == "gpu":
            from slicing_gpu import GpuVolume as FastVolume, card_name as name
        else:
            from slicing_numba import NumbaVolume as FastVolume, device_name as name
    except ImportError:
        raise ValueError(f"more packages are needed: python -m pip install -r requirements-{version}.txt")
    cutter = FastVolume(volume)
    cutter.extract_slice([0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0])  # the first cut compiles the code
    return cutter, name()


def open_fastest(volume, cpu=False):
    # The NVIDIA card, else Numba, else NumPy. cpu=True: not the card.
    for version, name in [("gpu", "The graphics card"), ("numba", "Numba")][1 if cpu else 0:]:
        try:
            return open_version(volume, version)
        except Exception as error:
            # Package not installed, no card, not enough memory, type of voxel not supported...
            print(f"{name} is not used: {error}", file=sys.stderr)
    return open_version(volume, "numpy")


def numpy_is_enough(pixels, smooth):
    # pixels: all the images together. Numba and CUDA need almost 1 s to start,
    # so when NumPy needs less than that for all the cuts, it finishes first.
    return pixels / (NUMPY_SMOOTH_SPEED if smooth else NUMPY_SPEED) < 1
