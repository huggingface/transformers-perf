from tperf.ab import run as ab_run
from tperf.common import kernels_pin


def checkout(tmp_path, lo="0.18.2", hi="0.19.0"):
    f = tmp_path / "tf/src/transformers/utils/import_utils.py"
    f.parent.mkdir(parents=True)
    f.write_text(f'X = 1\nKERNELS_MIN_VERSION = "{lo}"\nKERNELS_MAX_VERSION = "{hi}"\n')
    return tmp_path / "tf"


def test_the_range_is_read_from_the_checkout(tmp_path):
    assert kernels_pin.wanted(checkout(tmp_path)) == ("0.18.2", "0.19.0")
    assert kernels_pin.wanted(tmp_path / "nowhere") is None


def test_in_range_is_half_open():
    assert kernels_pin.in_range("0.18.2", "0.18.2", "0.19.0")
    assert kernels_pin.in_range("0.18.9", "0.18.2", "0.19.0")
    assert not kernels_pin.in_range("0.19.0", "0.18.2", "0.19.0")
    assert not kernels_pin.in_range("0.19.1", "0.18.2", "0.19.0")
    assert not kernels_pin.in_range(None, "0.18.2", "0.19.0")


def test_the_venvs_kernels_in_range_needs_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(kernels_pin, "installed", lambda: "0.18.5")
    monkeypatch.setattr(kernels_pin.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert kernels_pin.pin(checkout(tmp_path), tmp_path / "cache") == ""


def test_out_of_range_installs_the_minimum_once(tmp_path, monkeypatch):
    monkeypatch.setattr(kernels_pin, "installed", lambda: "0.19.1")
    calls = []

    def pip(args, check, stdout):
        calls.append(args)
        target = tmp_path / "cache/0.18.2"
        (target / "kernels-0.18.2.dist-info").mkdir(parents=True)

    monkeypatch.setattr(kernels_pin.subprocess, "run", pip)
    tf = checkout(tmp_path)
    assert kernels_pin.pin(tf, tmp_path / "cache") == str(tmp_path / "cache/0.18.2")
    assert kernels_pin.pin(tf, tmp_path / "cache") == str(tmp_path / "cache/0.18.2")  # cached
    assert len(calls) == 1 and "kernels==0.18.2" in calls[0] and "--no-deps" in calls[0]


def test_a_side_path_skips_an_empty_kernels_dir():
    assert ab_run.side_path("/ab/src", "", "/ab/base/src") == "/ab/src:/ab/base/src"
    assert ab_run.side_path("/ab/src", "/opt/bench/kernels/0.18.2", "/ab/base/src") == (
        "/ab/src:/opt/bench/kernels/0.18.2:/ab/base/src"
    )
