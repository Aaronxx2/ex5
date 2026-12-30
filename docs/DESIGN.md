# Design of the algorithm

This document explains how a cut is computed, and every choice we had to make because the pseudo-code does not say it. The code is in `slicing.py`.

## 1. From the files to the video

```
Ex0.py
  load_volume()   NRRD file -> 3D array M[x][y][z]
  read_rows()     CSV file  -> list of (row number, 3 or 4 points, error)
  check_rows()    check_shape() for every row, before writing anything
  open_fastest()  chooses NumPy, Numba or CUDA                (versions.py)
  extract_slice() for every row: the image E                  (slicing.py)
  to_frame()      E -> gray levels 0..255 (read in a table), centered in a fixed size frame
  error_frame()   for a plane that is not valid: the row number and the reason
  save_video()    frames -> MP4 (temporary file, renamed at the end)
```

The README has the diagrams of the files and of this path.

## 2. Coordinates

The points are **voxel indices**: `(10, 20, 30)` is the voxel `M[10][20][30]`. They are not millimeters.

The NRRD file is read with x as the first index (`index_order="F"`), like in the file.

In MRHead a voxel is 1 × 1 × 1.3 mm. The algorithm works on indices, so a cut along the third axis looks a little squashed compared to the real head. We keep it this way: the exercise defines the volume as a matrix of indices.

## 3. The shape

```
            a1 ------- a2           small base (one point for a triangle: a1 = a2 = a)
           /             \
          /   row y       \         row y goes from the point on a1 -> b
         /  ............   \        to the point on a2 -> c
        /                   \
       b ------------------- c      big base
```

- A triangle `(a, b, c)` is handled as the trapezoid `(a, a, b, c)`. One code for both.
- In the CSV a trapezoid is written side by side, `a1, b, a2, c`, like the professor's example (with the order `a1, a2, b, c` its row 5 would have sides of 300 and 400 instead of 502.5 and 502.5). `four_points` in `slicing.py` puts the points in the order `a1, a2, b, c` used by the cut.
- The sides `a1 -> b` and `a2 -> c` have the same length `dab`. The big base `b c` has length `dbc`.

## 4. The cut, step by step

This is the professor's algorithm. The words in *italics* are our additions, explained in section 5.

1. `dab = dist(a1, b)`, `dbc = dist(b, c)`.
2. `v_ab = (b - a1) / dab`, `v_ac = (c - a2) / dab`: one step of length 1 along each side.
3. The image E has `ceil(dab)` rows and `floor(dbc) + 1` columns, filled with 0.
4. For each row `y = 0, 1, ...`:
   1. *`step = min(y + 1, dab)`*, then `a1' = a1 + step * v_ab` and `a2' = a2 + step * v_ac`.
   2. `d12 = dist(a1', a2')`, *at most `dbc`*. `dp = (a2' - a1') / d12`.
   3. For `x1 = 0, 1, ..., floor(d12)`:
      - `p = a1' + x1 * dp`
      - if `p` is inside the volume, `v` = the voxel nearest to `p`, otherwise `v = 0`
      - `x = int(dbc / 2 - d12 / 2 + x1)`: the row is centered
      - `E[y][x] = v`

## 5. Choices the pseudo-code leaves open

| Question | Our choice | Why |
|---|---|---|
| Read a point between voxels | nearest voxel, `floor(p + 0.5)`: .5 always goes up | simple and fast; `round()` in NumPy sends .5 to the even number, which is harder to explain |
| Inside the volume | every coordinate between 0 and size − 1 | these are the centers of the first and last voxels |
| First row | one step after `a1` (the pseudo-code moves before reading) | we keep the pseudo-code; so `a` itself is never read |
| Last row | `ceil(dab)` steps would go past `b` and `c` by less than 1: the last step is shortened to stop at `b` and `c` | otherwise the last row is wider than the base and goes out of the image |
| Image size | `ceil(dab)` rows, `floor(dbc) + 1` columns | `x1` goes up to `floor(d12)` included, so a full row needs one more column than `dbc` |
| Rounding errors | before `ceil` and `floor`, a length within `1e-9` of an integer is that integer; `d12` is never bigger than `dbc` | a square of side 48 gave `48.00000000000001` and an extra column out of the image (found by the sphere test) |
| Position of a point | always from the start point: `a1 + step * v_ab`, `a1' + x1 * dp` | adding `v_ab` many times adds up rounding errors |
| Value type | E has the type of the volume | 16 and 32-bit values are not changed |

### Checks before the cut

The cut is computed only for a valid shape. Otherwise `check_shape` gives the reason, and `Ex0.py` writes it in an error frame with the CSV row number.

| Check | Why |
|---|---|
| no `nan` or `inf` | Python reads `"nan"` as a number |
| `dab >= EPS` and `dbc >= EPS` | a length of 0 means no row or no base, and a division by 0 |
| `abs(dist(a1,b) - dist(a2,c)) < EPS` | `v_ac` is divided by `dab`: with unequal sides, `a2` does not reach `c` |
| triangle: `c` not on the line `a -> b` | `a=(0,0,0), b=(10,0,0), c=(-10,0,0)` has equal sides but is flat |
| trapezoid: `dist(a1,a2) <= dist(b,c)` | asked by the exercise |
| trapezoid: `a1, a2, b` not on one line, and `c` on their plane (within EPS) | otherwise there is no plane |
| trapezoid: `a2` on the line through `a1` parallel to `b -> c` (within EPS) | equal sides are not enough: with bases that are not parallel, the image is deformed |
| trapezoid: `a1 -> a2` and `b -> c` in the same direction | otherwise the sides cross (two points swapped), and the second half of the image is mirrored |
| `dab` and `dbc` at most 4096 | the diagonal of the biggest volume (1023³) is 1771; a much bigger shape is a mistake, and could fill the memory |

A parallelogram is accepted: its sides are equal and its bases are parallel. The movements of section 9 need it.

`EPS = 0.001` comes from the exercise.

### A property to know: triangles are stretched

Each row moves by 1 **along the side**, not straight down. When the sides are tilted, two rows are closer than 1 voxel. So the image of a triangle is stretched vertically by `dab / height`, where `height` is the distance from `a` to the base. A circle in the volume looks like an ellipse in the image. A rectangle (sides perpendicular to the bases) is not stretched. This is how the algorithm works; we do not change it.

## 6. The fast version

The first version (now `tests/slow_slicing.py`) does one pixel at a time in Python. It gave about 1 cut per second on MRHead, far from the 30 required.

`slicing.py` does exactly the same steps, but on whole arrays with NumPy:

1. All the rows at once: `step` is an array of `height` numbers, so `a1'`, `a2'`, `d12` and `dp` are arrays of rows.
2. All the pixels at once: `p = a1' + x1 * dp` for every row and every `x1`, one coordinate (x, y, z) at a time. Each is a `height × width` array.
3. A boolean array `read` keeps the pixels that are in their row (`x1 <= floor(d12)`) and inside the volume.
4. The voxels are read all together. When the volume has x first in memory (NRRD), each voxel is found with one number, `x + sx * (y + sy * z)`, which is almost 2 times faster than `M[x, y, z]` with three arrays (measured: 3.9 ms instead of 6.8 ms for the biggest cut).

The formulas are the same, in the same order, so the two versions give exactly the same images: `tests/test_fast_matches_slow.py` checks it on many planes.

Memory: three `height × width` arrays of float64. For the biggest cut of a 500³ volume (a square through the whole volume, about 500 × 710 pixels) this is about 8.5 MB.

## 7. The video

- **Gray scale**: one scale for the whole video, from 0 (black) to the maximum of the volume (white). The same value has the same gray in every frame. The cost: MRHead has a few very bright voxels (max 279, while 99.9% of the voxels are 152 or less), so the video is rather dark.
- **Frame size**: a video has one size. Each image is centered on a black frame as big as the biggest image of the CSV, rounded up to a multiple of 16 (video encoders work on blocks of 16 pixels).
- **Planes that are not valid**: they get a black frame with the row number and the reason, at their place in the video. So one wrong row does not lose the others, and frame N is always plane N. In matala 1 the program stopped.
- **Other errors** (missing file, no header, crash while writing): the program stops. The video is written to `name.tmp.mp4` and renamed at the end, so an error never leaves a broken video and never replaces an old one.
- `--fps` is the playback speed of the video only. It has nothing to do with the speed of the cuts.

## 8. The fast versions: Numba and CUDA

### Numba, on all the cores

`slicing_numba.py` is the first loop version again: a loop over the rows, a loop over the pixels. Numba translates it to machine code, so the loop is no longer slow, and `prange` shares the rows between the cores. Two rows never write the same pixel.

- It is much faster than NumPy even on one core: each pixel is finished before the next one, so there are no big arrays between the steps.
- The operations are done in the same order as in `slicing.py`, in 64 bits and without the option `fastmath`, so the images are exactly the same.
- The machine code is kept in `__pycache__`: the first cut takes about 1 s the first time the program runs, and 0.4 s the next times.
- Why not Rust or C++: about the same idea, but the user would need a compiler or a file made for their system. Numba is one `pip install`.
- Why not only threads with NumPy: in our test it gave 2.4 times on big cuts, and was slower than NumPy alone on small ones.

### Which one is used

Numba and CUDA need about 0.8 s to start, so on a small job NumPy finishes first. `Ex0.py` knows the size of every image before the first cut: it estimates the time of NumPy from the number of pixels (15 million per second, 3.5 million for the smooth cut, measured on the croissant). Under 1 s it keeps NumPy. Else it takes the card, or Numba when there is no card. A slower computer makes the estimate too short, but then we only lose the gain of a few seconds. The viewer always takes the fastest, because it cuts again at each move of the mouse.

### CUDA, on an NVIDIA card

`slicing_gpu.py` contains two kernels in C: the loop version without its two loops.

1. `find_rows` runs one thread per row: where the row starts, its step `dp`, its length, and its column in the image.
2. `cut` runs one thread per pixel: it reads its row, computes its point and reads the voxel.

Two threads never write the same place, so they do not have to wait for each other. The card does its work in order, so all the rows are ready when `cut` starts. One kernel would be enough, but then each pixel would compute its whole row again (see EXPERIMENT.md).

- The volume is copied once to the card. For each cut, only the points go to the card and only the image comes back, through a buffer of pinned memory, which the card copies faster.
- The checks of the shape stay in Python (`check_shape`), so both versions reject the same shapes. They use plain numbers and not NumPy arrays: for 4 points it is 10 times faster.
- `--fmad=false`: by default the compiler does `a * b + c` in one step, with one rounding instead of two. It is more precise, but different from NumPy. Without it, and with 64-bit numbers, the images are exactly the same.

**Trilinear interpolation** (`--smooth`): the 8 voxels around the point are mixed along x (4 values), then y (2 values), then z (1 value). It was too slow with NumPy (12 cuts per second on 500³), Numba and the card make it possible live.

## 9. The movements

`trajectory.py` describes a plane by its center, its size, and a rotation matrix whose columns are the directions right, down and forward.

- **Everything is in mm.** In MRHead a voxel is 1 × 1 × 1.3 mm. A plane at 45° in the head is at about 52° when it is counted in voxels. So the turns are computed in mm, and only the 4 corners are changed to voxel indices at the end. A rectangle in mm becomes a parallelogram in voxels: its opposite sides are still equal, so the professor's algorithm accepts it.
- **Turn**: the matrix is multiplied by a rotation around the axis (Rodrigues' formula). The center does not move, so every plane goes through the pivot.
- **Path**: between two key planes, there is always one axis and one angle that go from the first direction to the second. The plane turns around this axis little by little, with `t²(3 - 2t)` to start and stop slowly.
- The pixels of a cut are 1 voxel wide, not 1 mm. The viewer and its videos stretch the image to the real proportions; `Ex0.py` does not, it keeps the pixels of the professor's algorithm. A CSV opened in the viewer is shown like in `Ex0.py`, because the code is the same (`make_frame`).

## 10. The sides of the patient

A NRRD file can store the axes in any order and direction. In MRHead x goes to the back, y to the feet and z to the right. The header says it: `space` (for example left-posterior-superior) and `space directions` (one vector per axis). `orientation.py` reads them, so nothing is written by hand for one file.

- **Letters**: a direction of the image is changed from the axes of the volume to left / posterior / superior. A side is written when it counts for more than sin(22.5°), so a tilted plane can have two letters ("AR").
- **Three slices**: for each side of the patient we take the nearest axis of the volume, then turn the image like in medical viewers. These slices follow the axes, so they are read directly in the array, without the algorithm of section 4.
- **Line of the plane**: where the chosen plane crosses a slice, computed from the point and the normal of the plane, in mm.
- **The chosen plane** starts like the slice of the same name, so the left is on the same side in the whole window. Before, it started from the axes of the file, and it was the mirror of the coronal and axial slices. The commands of `trajectory.py` (`--view x`, `y`, `z`) still use the axes of the file.
- **Measure**: each point of an image is first changed to a position in the volume, in mm. The distance is computed there, so it is right on every image, also on the frames of a CSV, where a pixel is one voxel and not one mm.

## 11. Following a curve

`curve.py` starts from a few points chosen by the user.

- **The order of the points** is not the order of the clicks. A new point goes where it makes the shortest detour, like a new stop in a trip: before the first point, after the last one, or between two of them. It can be wrong on a shape that comes back close to itself.
- **The curve** is a natural cubic spline, computed in mm: it goes through all the points, without corners. Then we walk on it with equal steps, so the video has a constant speed.
- **The planes** are perpendicular to the direction of the curve. This is not enough: a plane can still turn around this direction, and the image would spin. So each plane is the one before, turned as little as possible. The first one is the nearest of the three usual slices, so the head is up.
- The result is a list of planes like the others, so `Ex0.py` cuts it with the professor's algorithm.
- **The unrolled image**: on each plane we read only one line that goes through the curve, and put these lines side by side. The curve becomes the straight row in the middle. This is called "curved planar reformation" in medicine. The lengths along the curve are right. Far from it they are not: the outside of a bend is made shorter, and the inside longer.
- **Turning the plane with the mouse** (section 10, orange line): the angle of the mouse around the pivot is an angle in mm on the slice, so the plane turns by the same angle around the axis that goes through this slice. The three sliders are computed again from the matrix (`yaw_pitch_roll`), always from the start of the drag, so the rounding does not add up.

## 12. The regions

`region.py` finds a whole object from one voxel: the brain, for example.

1. **A limit between dark and bright.** It comes from the whole scan, with Otsu's method: try 255 limits, keep the one where the two groups of voxels are the farthest from each other. The object can have many grays inside, it only has to be brighter than the wall around it.
2. **Take off layers of voxels.** The brain touches the skin by small bridges. When we take off a few layers, the bridges disappear before the brain does.
3. **Keep what touches the click**, then **put the layers back**, only on bright voxels. The edges come back, the bridges do not.

- **How many layers?** We try from 0 to 8, and look at what comes off. At 5 layers in MRHead, a big piece (the skin and the muscles) comes off at once: the volume goes from 3 076 to 1 357 cm³, and then stays almost the same. For an object alone nothing comes off: 0 layers. The croissant falls to pieces because its layers are thin: 0 layers too.
- A bright click takes the bright side, a dark click the dark side. So a click in the black middle of the brain gives the ventricles.
- A dark voxel with 6 bright neighbors is noise, and is counted with them.

**The first version was wrong.** It took the voxels of about the same value as the click. It gave a good image of the brain, but balls of known volume showed the error: with two grays it took only half of the ball, and with noise almost nothing. It looked for a color, not for an object.

**A small dark object inside a bright one.** A blood clot is darker than the blood, but brighter than the air. One limit for the whole scan falls between the air and the body, so the region takes everything, up to the edge of the scan. When this happens, `find_dark` searches again, only in the 50 voxels around the click. The idea is the one of Mori et al. for the bronchi (*Recognition of bronchus in three-dimensional X-ray CT images*, ICPR 1996): raise the limit until the region suddenly leaks, and stop just before.

1. Find the highest limit without a leak, with one layer off. Each step cuts the interval in two, so 9 steps are enough.
2. Read the gray inside the region, and the bright gray around it (the blood, not the wall). The limit goes in the middle of the two.
3. If it leaks with this limit, start again with 2 layers off, then 3.
4. Put the layers back, and 3 more: we took off the corners and the stalk that holds the clot.
5. Answer only if the object is clear: more than 70% of what is around it is brighter, and the step of gray is more than 5 times the noise. If not, the big region stays, and everybody sees that it is wrong.

Mori's paper is about bright walls around dark air, and it raises the limit little by little. Steps 2 to 5 are ours. We take the piece that touches the click, not the biggest one near it: next to a small clot, the biggest one is the wall of the vessel.

**Limits** (measured, see EXPERIMENT.md): the wall must be darker than about half of the object. If it is not, the region goes through it. A very wide bridge to another object is partly counted. A clot glued to the wall has the same gray as the wall, and can't be found alone. After a click on such an object, moving a slider uses the limit for the whole scan again, without the 3 more layers: the volume changes by a few percent. The user sees the result and can move the two sliders.

## 13. Ideas we did not keep

| Idea | Why not |
|---|---|
| Plane equation `ax + by + cz + d = 0`, keep the voxels where `z` is an integer (my first idea) | gives a list of points, not an image; misses most of the plane when it is tilted; fails when `c = 0` |
| float32 instead of float64 | a little faster, but the rounding would no longer be exactly the same as the reference version |
