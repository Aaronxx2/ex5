import argparse
import platform
import time

import numpy as np

from make_planes import random_planes, rotating_planes
from slicing import extract_slice, four_points


def measure(cut, planes):
    # Cuts per second, only the computation (no file reading, no video).
    start = time.perf_counter()
    for points in planes:
        cut(*four_points(points))
    return len(planes) / (time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description="Measure how many cuts per second slicing.py computes.")
    parser.add_argument("--size", type=int, default=500, help="the volume is size^3 bytes (default 500)")
    parser.add_argument("--count", type=int, default=200, help="number of cuts per test (default 200)")
    parser.add_argument("--gpu", action="store_true", help="also measure the CUDA version (needs CuPy)")
    parser.add_argument("--numba", action="store_true", help="also measure the Numba version")
    parser.add_argument("--smooth", action="store_true", help="mix the 8 voxels around each point")
    args = parser.parse_args()

    # Random bytes, stored with x first like a volume read from a NRRD file.
    shape = (args.size, args.size, args.size)
    rng = np.random.default_rng(0)
    volume = np.asfortranarray(rng.integers(0, 256, shape, dtype=np.uint8))
    print(f"Volume {shape} uint8, {platform.processor() or platform.machine()}, Python {platform.python_version()}")

    cuts = [("NumPy", lambda *points: extract_slice(volume, *points, smooth=args.smooth))]
    if args.numba:
        from slicing_numba import NumbaVolume, device_name
        print(device_name())
        on_cores = NumbaVolume(volume)
        cuts.append(("Numba", lambda *points: on_cores.extract_slice(*points, smooth=args.smooth)))
    if args.gpu:
        import cupy as cp
        from slicing_gpu import GpuVolume, card_name
        start = time.perf_counter()
        on_card = GpuVolume(volume)
        cp.cuda.Device().synchronize()  # the card works in the background: wait for the end
        print(f"{card_name()}, volume copied in {time.perf_counter() - start:.3f} s")
        # The time of the CUDA version includes the copy of each image back to the PC.
        cuts.append(("CUDA", lambda *points: on_card.extract_slice(*points, smooth=args.smooth)))

    tests = [
        ("big squares turning around the center (worst case)", rotating_planes(shape, args.count, 1)),
        ("random triangles and trapezoids", random_planes(shape, args.count, 0)),
    ]
    for name, planes in tests:
        for version, cut in cuts:
            cut(*four_points(planes[0]))  # first call not counted
            print(f"{name}, {version}: {measure(cut, planes):.1f} cuts per second")


if __name__ == "__main__":
    main()
