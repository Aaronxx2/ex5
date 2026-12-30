# Software Requirements Specification

## 1. Introduction

The program cuts a 3D volume (an MRI scan, for example) along a plane and saves the cut as an image. Given a list of planes, it saves one image per plane in a video.

It also makes lists of planes that follow a movement, and has a viewer to choose them live, to open a list of planes, and to measure distances and volumes.

It does not edit the volume or do any medical analysis.

The first version was written for Ex1. Ex5 improves it: FR-11 to FR-26 are new.

References: the exercise text (Ex1, Intro2SE), the lectures of 21 and 25 October 2026.

### Terms

- **Volume (M)**: a 3D grid of integer values. `M[x][y][z]` is one voxel.
- **Shape**: a triangle or trapezoid, given by 3 or 4 points, that defines the plane and the part of it to cut.
- **Image (E)**: the 2D result of the cut.
- **EPS**: tolerance for comparing lengths, `0.001`.

## 2. Overall description

**Users**: a student or the professor, who explores a volume in the viewer, or runs the program from the command line and watches the video in a player like VLC.

**Environment**: Python 3.10 or newer on Windows, Linux or macOS, with the packages of `requirements.txt`, and of `requirements-gui.txt` for the viewer.

**Inputs**

1. **NRRD file**: a 3D volume of unsigned integers (8, 16 or 32 bits). Each dimension is between 1 and 1023.
2. **CSV file**: one plane per row, with this header:
   `Number of Points (3 or 4),x1,y1,z1,x2,y2,z2,x3,y3,z3,x4,y4,z4`
   A triangle is `a, b, c` and the last three cells are empty. A trapezoid is `a1, b, a2, c`: the side `a1 -> b`, then the side `a2 -> c`.
3. **Output path** of the MP4 file.

Coordinates are voxel indices, not millimeters. Points may be outside the volume.

### Use case UC-01: make a video from a list of planes

Actor: the user.

1. The user runs `python Ex0.py file.nrrd file.csv file.mp4`, or opens the CSV in the viewer and saves the MP4.
2. The system reads the volume and the CSV, and checks every shape.
3. The system computes the cut of each shape, in the CSV order.
4. The system writes the video, one frame per row, and prints the number of frames and the speed of the cuts.

Alternative 2a: a file is missing, or the CSV has no header or no plane. The system prints the error and stops. No video is written, and an old file with the same name is kept.

Alternative 2b: a row is wrong, or its shape is not valid. The system prints a warning with the row number, puts an error frame in the video for this row, and continues with the next one.

## 3. Requirements

### Functional

| ID | Requirement | Source |
|---|---|---|
| FR-1 | The system shall read a 3D NRRD volume of unsigned 8, 16 or 32-bit integers, with x as the first index. | Assignment |
| FR-2 | The system shall accept a triangle `(a, b, c)` only if `abs(dist(a,b) - dist(a,c)) < EPS` and the 3 points are not on one line. | Assignment, line check is my choice |
| FR-3 | The system shall accept a trapezoid `(a1, a2, b, c)` only if `abs(dist(a1,b) - dist(a2,c)) < EPS`, `dist(a1,a2) <= dist(b,c)`, the 4 points are on one plane, and the bases are parallel and in the same direction (within EPS). | Assignment, the check of the bases is my choice |
| FR-4 | The system shall compute the image E with the professor's row-by-row algorithm. | Assignment |
| FR-5 | A position outside the volume shall give the value 0 (black). A position is inside if every coordinate is between 0 and size − 1. | Assignment, border is my choice |
| FR-6 | A position shall be rounded to the nearest voxel; exactly .5 rounds up. | My choice |
| FR-7 | The image shall keep the values and the type of the volume. | My choice |
| FR-8 | The system shall write one video frame per CSV row, in the same order. | Assignment |
| FR-9 | All the frames of a video shall use the same gray scale (0 black, maximum of the volume white). | My choice |
| FR-10 | Each frame shall have the same size; a smaller image is centered on a black background. | My choice (a video needs one size) |
| FR-11 | The system shall compute the cuts on an NVIDIA card with CUDA when asked, with exactly the same images as on the processor. | Improvement given by the professor |
| FR-12 | When asked, the system shall mix the 8 voxels around each position (trilinear interpolation) instead of FR-6. | My choice |
| FR-13 | The system shall make the planes of a turn around a chosen point, from a first to a last angle with a given step. The angles are real ones: they use the size of the voxels in mm. | My choice |
| FR-14 | The system shall make the planes of a straight movement, and of a smooth path through key planes. | My choice |
| FR-15 | The viewer shall show the cut live with its real proportions and its place in 3D, let the user choose the pivot with a click, and save the movement as CSV (FR-8) and MP4. | My choice |
| FR-16 | Without an NVIDIA card, everything except FR-11 shall work on the processor. | My choice |
| FR-17 | When asked, the system shall compute the cuts on all the cores of the processor, with exactly the same images as FR-4. | My choice |
| FR-18 | When the user does not choose, the system shall take NumPy for a small job, else the card, else Numba, and print which one. A version that is missing or fails to start shall be replaced by the next one; a version asked by the user shall not. | My choice |
| FR-19 | The viewer shall open a CSV of planes, show the frame of each row and its place in 3D, and save the same video as `Ex0.py`. | My choice |
| FR-20 | The viewer shall show the axial, coronal and sagittal slices at the pivot at the same time, and moving the pivot on one of them shall move the others and the chosen plane. | My choice, usual in medical viewers |
| FR-21 | When the file gives the directions of its axes, the viewer shall write the sides of the patient (L, R, A, P, S, I) around each image, with the left of the patient on the right of the axial and coronal slices. When it does not, it shall write nothing. The chosen plane shall start with the same sides as the slice of the same name. | My choice, usual in medical viewers |
| FR-22 | The viewer shall give the distance in mm between two clicks on an image, and the voxel and the value under the mouse. | My choice, usual in medical viewers |
| FR-23 | From at least 2 points, the system shall make planes that follow a smooth curve through them, at equal distances in mm, each one perpendicular to the curve, without turning around it. It shall also make one image of the curve made straight. | My choice, used in medicine for vessels |
| FR-24 | On the three slices, dragging the line of the chosen plane shall turn the plane around the pivot by the angle of the mouse. | My choice, usual in medical viewers |
| FR-25 | From one click, the viewer shall find the whole object under it, up to the darker wall around it, without going through thin passages, show it in color and give its volume in cm³. On a ball of known volume the error shall be under 1%. The user can change the limit and the thickness of the passages. | My choice |
| FR-26 | From one click on a small dark object inside a brighter one (a clot in a vessel), the viewer shall find this object alone. On a clot of known volume, held to the wall by a thin stalk, the error shall be under 7%. When nothing separates the object from the wall, the viewer shall not give a small volume that looks right. | My choice, with the idea of Mori et al. (1996) |

### Errors

| ID | Requirement |
|---|---|
| ER-1 | A missing file, or a file that is not a volume, shall stop the program with a clear message of one line. |
| ER-2 | A wrong CSV row (wrong number of points, empty cell, text, nan, inf) shall give an error frame with the row number and the reason, and a warning. The other rows shall be cut. |
| ER-3 | A shape that breaks FR-2 or FR-3 (coincident points, unequal sides, bases not parallel, crossed sides, flat or bent shape), or with a side or a base over 4096 voxels, shall give the same error frame and warning. |
| ER-4 | After an error that stops the program (ER-1, no header, no plane, error while writing), no video shall be written, and an existing file with the same name shall not change. |
| ER-5 | Empty lines and comments (`# ...`) in the CSV shall be skipped, and the row number of an error shall be the line in the file. |

### Non-functional

| ID | Requirement |
|---|---|
| NFR-1 | The system shall compute at least 30 cuts per second (required), 100 if possible, on a 500×500×500 volume of bytes. Only the cuts are measured, not the file reading or the video writing. |
| NFR-2 | The speed report shall give the computer, the number of cuts and the kind of planes. |
| NFR-3 | The code shall keep the checks, the cut, the CSV reading and the video writing in separate functions. |
| NFR-4 | Installation shall need only `pip`: `requirements.txt` to make videos, `requirements-gui.txt` for the viewer. |
| NFR-5 | The window of the viewer shall fit on a screen of 1280 × 720. |

## 4. Traceability

| Requirement | Tests (folder `tests/`) |
|---|---|
| FR-1 | `test_ex0.py::test_nrrd_types_are_read_with_x_first` |
| FR-2, FR-3, ER-3 | `test_bad_input.py::test_bad_shapes_are_rejected`, `test_good_4_point_shapes_are_accepted`, `test_almost_isosceles_is_accepted`, `test_just_not_isosceles_is_rejected` |
| FR-4 | `test_coordinates.py` (all), `test_sphere.py` (all), `test_fast_matches_slow.py` |
| FR-5 | `test_coordinates.py::test_outside_volume_is_black`, `test_plane_completely_outside_is_all_black`, `test_bad_input.py::test_negative_coordinates_are_allowed` |
| FR-6 | `test_coordinates.py::test_rounding_half_goes_up` |
| FR-7 | `test_coordinates.py::test_values_keep_their_type` |
| FR-8 | `test_ex0.py::test_one_frame_per_row`, `test_bad_input.py::test_rows_keep_their_order` |
| FR-9, FR-10 | `test_ex0.py::test_same_value_same_gray_in_every_frame`, `test_small_image_is_in_the_middle_of_a_black_frame`, and by watching the videos |
| FR-11 | `test_gpu.py` (all) |
| FR-12 | `test_smooth.py` (all), `test_gpu.py::test_smooth_every_voxel_type` |
| FR-13 | `test_trajectory.py::test_turn_has_the_exact_angle_and_goes_through_the_pivot`, `test_45_degrees_in_mm_is_not_45_degrees_in_voxels`, `test_turn_around_the_center_of_a_sphere_gives_the_same_disk` |
| FR-14 | `test_trajectory.py::test_sweep_has_the_exact_distance`, `test_path_goes_through_every_key_and_never_jumps` |
| FR-15 | `test_viewer.py` (all), and by using it |
| FR-16 | `test_viewer.py` runs on the processor, `test_without_card_and_numba_the_viewer_uses_numpy` |
| FR-17 | `test_numba.py` (all) |
| FR-18 | `test_versions.py` (all) |
| FR-19 | `test_viewer.py::test_imported_csv_gives_the_same_video_as_ex0`, `test_imported_csv_on_the_screen_and_back`, `test_a_wrong_csv_changes_nothing`, `test_csv_shape_is_at_the_right_place_in_3d` |
| FR-20 | `test_viewer.py::test_three_views_follow_the_pivot`, `test_click_on_a_slice_moves_everything`, `test_three_views_with_a_csv`, `test_three_views_can_be_closed_and_opened_again` |
| FR-21 | `test_orientation.py` (all), `test_viewer.py::test_letters_follow_the_plane`, `test_left_and_right_are_the_same_on_the_big_image_and_on_the_slices` |
| FR-22 | `test_viewer.py::test_measure_in_mm`, `test_measure_on_a_csv_uses_the_size_of_the_voxels`, `test_value_under_the_mouse` |
| FR-23 | `test_curve.py` (all), `test_viewer.py::test_curve_with_clicks`, `test_points_of_a_curve_from_a_csv` |
| FR-24 | `test_viewer.py::test_dragging_the_orange_line_turns_the_plane`, `test_turning_starts_from_the_image_of_a_movement`, `test_the_plane_of_a_csv_does_not_turn`, `test_curve.py::test_angles_of_a_turn` |
| FR-25 | `test_region.py` (all), `test_viewer.py::test_region_with_a_click`, `test_region_with_numbers_chosen_by_hand` |
| FR-26 | `test_region.py::test_clot_in_a_vessel`, `test_clot_near_the_wall`, `test_the_piece_under_the_click_and_not_the_biggest_one`, `test_clot_glued_to_the_wall`, `test_no_small_object_in_the_noise` |
| ER-1 | `test_ex0.py::test_missing_file_gives_an_error`, `test_a_file_that_is_not_a_volume_gives_a_clear_error`, `test_every_program_says_it_in_one_line` |
| ER-2, ER-3 | `test_ex0.py::test_bad_planes_get_an_error_frame_and_the_others_are_cut`, `test_only_bad_planes_still_make_a_video`, `test_professor_example` |
| ER-2 | `test_bad_input.py::test_bad_rows_give_the_row_number`, `test_nan_and_inf_are_rejected`, `test_empty_csv` |
| ER-4 | `test_ex0.py::test_bad_csv_file_stops_and_keeps_an_old_video`, `test_error_while_writing_leaves_no_half_video` |
| ER-5 | `test_bad_input.py::test_comments_and_empty_lines_are_skipped`, `test_error_after_an_empty_line_gives_the_real_line` |
| NFR-1, NFR-2 | `benchmark.py`, results in [docs/EXPERIMENT.md](docs/EXPERIMENT.md) |
| NFR-5 | `test_viewer.py::test_the_window_fits_on_a_small_screen` |
