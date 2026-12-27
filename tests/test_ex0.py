# The demo program: python Ex0.py file.nrrd file.csv file.mp4
# These tests write real NRRD, CSV and MP4 files in a temporary folder.

import subprocess
import sys
from pathlib import Path

import imageio.v2 as imageio
import nrrd
import numpy as np
import pytest

import Ex0

HEADER = "Number of Points (3 or 4),x1,y1,z1,x2,y2,z2,x3,y3,z3,x4,y4,z4\n"


def write_files(tmp_path, rows, dtype=np.uint8):
    volume = (np.arange(16 * 16 * 16) % 200 + 1).astype(dtype).reshape((16, 16, 16), order="F")
    nrrd_path = tmp_path / "volume.nrrd"
    nrrd.write(str(nrrd_path), volume, index_order="F")
    csv_path = tmp_path / "planes.csv"
    csv_path.write_text(HEADER + "".join(row + "\n" for row in rows), encoding="utf-8")
    return volume, nrrd_path, csv_path


def count_frames(mp4_path):
    with imageio.get_reader(mp4_path) as video:
        return sum(1 for frame in video)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32])
def test_nrrd_types_are_read_with_x_first(tmp_path, dtype):
    # Write a real NRRD file of each type and read it back.
    volume = np.zeros((6, 7, 8), dtype=dtype)
    volume[1, 2, 3] = np.iinfo(dtype).max  # different sizes: a wrong axis order would show
    path = tmp_path / "v.nrrd"
    nrrd.write(str(path), volume, index_order="F")
    loaded = Ex0.load_volume(path)
    assert loaded.shape == (6, 7, 8)
    assert loaded.dtype == dtype
    assert loaded[1, 2, 3] == np.iinfo(dtype).max


def test_missing_file_gives_an_error(tmp_path):
    with pytest.raises(OSError):
        Ex0.main([str(tmp_path / "missing.nrrd"), str(tmp_path / "planes.csv"), str(tmp_path / "out.mp4")])


@pytest.mark.parametrize("content", ["empty", "text", "cut in the middle"])
def test_a_file_that_is_not_a_volume_gives_a_clear_error(tmp_path, content):
    volume, nrrd_path, csv_path = write_files(tmp_path, ["3,8,2,8,2,13,8,14,13,8,,,"])
    whole = nrrd_path.read_bytes()
    nrrd_path.write_bytes({"empty": b"", "text": b"hello\n", "cut in the middle": whole[:len(whole) - 20]}[content])
    with pytest.raises(ValueError, match="volume.nrrd is not a volume that can be read"):
        Ex0.main([str(nrrd_path), str(csv_path), str(tmp_path / "out.mp4")])
    assert not (tmp_path / "out.mp4").exists()


@pytest.mark.parametrize("command", [
    "Ex0.py bad.nrrd planes.csv out.mp4",
    "trajectory.py turn bad.nrrd out.csv --pivot 1 1 1 --axis y --start 0 --stop 10 --step 5",
    "curve.py bad.nrrd points.csv out.csv",
    "make_planes.py bad.nrrd out.csv",
])
def test_every_program_says_it_in_one_line(tmp_path, command):
    (tmp_path / "bad.nrrd").write_text("hello\n")
    (tmp_path / "planes.csv").write_text(HEADER + "3,8,2,8,2,13,8,14,13,8,,,\n")
    (tmp_path / "points.csv").write_text("x,y,z\n1,1,1\n5,5,5\n")
    program, *words = command.split()
    done = subprocess.run([sys.executable, str(Path(Ex0.__file__).with_name(program)), *words],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 1
    assert done.stderr.startswith("Error: bad.nrrd is not a volume") and len(done.stderr.splitlines()) == 1


def test_one_frame_per_row(tmp_path):
    rows = ["3,8,2,8,2,13,8,14,13,8,,,", "4,2,2,8,13,2,8,2,13,8,13,13,8", "3,8,2,8,2,13,8,14,13,8,,,"]
    volume, nrrd_path, csv_path = write_files(tmp_path, rows)
    mp4_path = tmp_path / "out.mp4"
    Ex0.main([str(nrrd_path), str(csv_path), str(mp4_path)])
    assert count_frames(mp4_path) == 3


def read_frames(mp4_path):
    with imageio.get_reader(mp4_path) as video:
        return [frame[..., 0] for frame in video]


def test_bad_planes_get_an_error_frame_and_the_others_are_cut(tmp_path, capsys):
    good = "4,2,2,8,13,2,8,2,13,8,13,13,8"
    rows = [good, "3,0,0,0,10,0,0,0,12,0,,,", good, "3,1,2,3,abc,5,6,7,8,9,,,", good]
    volume, nrrd_path, csv_path = write_files(tmp_path, rows)
    Ex0.main([str(nrrd_path), str(csv_path), str(tmp_path / "out.mp4")])
    frames = read_frames(tmp_path / "out.mp4")
    assert len(frames) == 5  # one frame per row, in the same order
    for i in (2, 4):  # the good frames are the same, before and after an error
        assert np.abs(frames[i].astype(int) - frames[0]).max() < 30  # MP4 compression
    for i in (1, 3):  # white text around the middle, larger than the 12 x 12 image
        assert np.count_nonzero(frames[i] > 128) > 300
        assert np.count_nonzero(frames[i][:, :120] > 128) > 0
    printed = capsys.readouterr()
    assert "CSV row 3: Sides are not equal" in printed.err and "CSV row 5: invalid row" in printed.err
    assert "2 of the 5 planes are not valid" in printed.out


def test_only_bad_planes_still_make_a_video(tmp_path):
    volume, nrrd_path, csv_path = write_files(tmp_path, ["3,0,0,0,10,0,0,0,12,0,,,", "5,,,,,,,,,,,,"])
    Ex0.main([str(nrrd_path), str(csv_path), str(tmp_path / "out.mp4")])
    assert count_frames(tmp_path / "out.mp4") == 2


@pytest.mark.parametrize("frame_height, frame_width", [(240, 320), (512, 720), (2000, 240)])
def test_error_text_fits_in_the_frame(frame_height, frame_width):
    message = "Shape too big: dist(a1,b) = 5103.01 and dist(b,c) = 10199 (maximum 4096 voxels). " * 2
    frame = Ex0.error_frame(1234, message, frame_height, max(320, frame_width))
    assert frame.shape == (frame_height, max(320, frame_width)) and frame.max() == 255
    assert frame[[0, -1]].max() == 0 and frame[:, [0, -1]].max() == 0  # nothing touches the border


def test_professor_example(tmp_path):
    # Its row 4 is not isosceles: 4 frames, the third one is an error frame.
    volume, nrrd_path, csv_path = write_files(tmp_path, [])
    example = Path(Ex0.__file__).with_name("professor_example.csv")
    Ex0.main([str(nrrd_path), str(example), str(tmp_path / "out.mp4")])
    frames = read_frames(tmp_path / "out.mp4")
    assert len(frames) == 4
    assert np.count_nonzero(frames[2] > 200) > 300


@pytest.mark.parametrize("content", ["", HEADER, "3,8,2,8,2,13,8,14,13,8,,,\n", "a,b\n1,2\n"])
def test_bad_csv_file_stops_and_keeps_an_old_video(tmp_path, content):
    # Empty file, no plane, no header, other header: nothing can be read in this file.
    volume, nrrd_path, csv_path = write_files(tmp_path, [])
    csv_path.write_text(content, encoding="utf-8")
    mp4_path = tmp_path / "out.mp4"
    mp4_path.write_bytes(b"old video")
    with pytest.raises(ValueError):
        Ex0.main([str(nrrd_path), str(csv_path), str(mp4_path)])
    assert mp4_path.read_bytes() == b"old video"


@pytest.mark.parametrize("before_the_error", [0, 1, 30])
def test_error_while_writing_leaves_no_half_video(tmp_path, before_the_error):
    def frames():
        for i in range(before_the_error):
            yield np.zeros((16, 16), dtype=np.uint8)
        raise MemoryError
    mp4_path = tmp_path / "out.mp4"
    mp4_path.write_bytes(b"old video")
    with pytest.raises(MemoryError):
        Ex0.save_video(mp4_path, frames(), 10)
    assert mp4_path.read_bytes() == b"old video"
    assert list(tmp_path.glob("*.tmp.mp4")) == []


def test_same_value_same_gray_in_every_frame():
    # The gray scale comes from the volume, not from each image (FR-9):
    # 100 is the same gray in an image with values up to 200 and in one with only 100.
    bright = Ex0.to_frame(np.array([[100, 200]], dtype=np.uint16), 0, 200, 16, 16)
    dark = Ex0.to_frame(np.array([[100, 100]], dtype=np.uint16), 0, 200, 16, 16)
    assert bright.dtype == np.uint8
    assert bright[7, 7] == dark[7, 7] == 127  # 100 / 200 * 255
    assert bright[7, 8] == 255


def test_small_image_is_in_the_middle_of_a_black_frame():
    # Every frame has the same size, the image is centered on black (FR-10).
    frame = Ex0.to_frame(np.full((2, 4), 50, dtype=np.uint8), 0, 50, 16, 16)
    assert frame.shape == (16, 16)
    assert np.all(frame[7:9, 6:10] == 255)
    assert np.count_nonzero(frame) == 8


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i2", ">i2", "u4", "f4"])
def test_gray_table_gives_the_same_gray_as_the_formula(dtype):
    # Every value of 16 bits (of 8 bits for the small types), negative ones too.
    image = np.arange(65536, dtype=np.uint16).view(np.int16).reshape(256, 256).astype(dtype)
    for low, high in [(0, 255.0), (-5.0, 279.0), (-32768.0, 32767.0), (0, 1)]:
        expected = np.clip((image - low) / (high - low) * 255, 0, 255).astype(np.uint8)
        assert np.array_equal(Ex0.to_frame(image, low, high, 256, 256), expected)
