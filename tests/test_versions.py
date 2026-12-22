# Which version of the cut Ex0.py takes when the user does not choose one.

import nrrd
import numpy as np
import pytest

import Ex0
import versions

HEADER = "Number of Points (3 or 4),x1,y1,z1,x2,y2,z2,x3,y3,z3,x4,y4,z4\n"


@pytest.fixture
def files(tmp_path):
    volume = np.arange(20 ** 3, dtype=np.uint16).reshape((20, 20, 20), order="F")
    nrrd.write(str(tmp_path / "v.nrrd"), volume, index_order="F")
    (tmp_path / "p.csv").write_text(HEADER + "4,2,2,8,18,2,8,2,18,8,18,18,8\n")
    return [str(tmp_path / name) for name in ("v.nrrd", "p.csv", "out.mp4")]


def test_small_job_uses_numpy_and_big_job_does_not():
    assert versions.numpy_is_enough(100 * 270 * 270, smooth=False)  # planes_100.csv on MRHead
    assert not versions.numpy_is_enough(100 * 500 * 700, smooth=False)  # 100 big cuts of a 500^3 volume
    assert not versions.numpy_is_enough(100 * 270 * 270, smooth=True)


def test_small_job_does_not_load_the_fast_versions(files, capsys, monkeypatch):
    monkeypatch.setattr(Ex0, "open_fastest", lambda volume: pytest.fail("not needed"))
    Ex0.main(files)
    assert "Cuts with: NumPy" in capsys.readouterr().out


def test_big_job_uses_the_fastest_version(files, capsys, monkeypatch):
    monkeypatch.setattr(Ex0, "numpy_is_enough", lambda pixels, smooth: False)
    monkeypatch.setattr(Ex0, "open_fastest", lambda volume: (versions.NumpyVolume(volume), "the fastest"))
    Ex0.main(files)
    assert "Cuts with: the fastest" in capsys.readouterr().out


def test_when_the_card_fails_the_next_version_is_used(monkeypatch, capsys):
    def open_version(volume, version):
        if version == "gpu":
            raise RuntimeError("out of memory")
        return None, version
    monkeypatch.setattr(versions, "open_version", open_version)
    assert versions.open_fastest(None)[1] == "numba"
    assert "The graphics card is not used: out of memory" in capsys.readouterr().err


def test_a_version_that_is_asked_but_missing_is_an_error(files, monkeypatch):
    # The user asked for it: do not take another one without saying it.
    def open_version(volume, version):
        raise ValueError("more packages are needed")
    monkeypatch.setattr(Ex0, "open_version", open_version)
    with pytest.raises(ValueError, match="--gpu: more packages are needed"):
        Ex0.main(files + ["--gpu"])
