import gzip
import json

from tperf.common.firefox_profile import FILENAME, write_profile


def test_native_frames_and_sample_weights_survive_export(tmp_path):
    root, rust = "load (load.py:1)", "encode (libtokenizers.so)"
    folded = tmp_path / "python.folded"
    folded.write_text(f"{root};{rust} 2\n{root} 1\n")
    output = tmp_path / FILENAME
    write_profile(folded, output, rate=200)
    with gzip.open(output, "rt") as source:
        profile = json.load(source)
    thread = profile["threads"][0]
    assert profile["meta"]["interval"] == 5
    assert thread["stringTable"] == [root, rust]
    assert thread["stackTable"]["data"] == [[None, 0], [0, 1]]
    assert thread["samples"]["data"] == [[1, 0, None], [1, 5, None], [0, 10, None]]
    category_col = thread["frameTable"]["schema"]["category"]
    rust_category = thread["frameTable"]["data"][1][category_col]
    assert profile["meta"]["categories"][rust_category]["name"] == "tokenizers (Rust)"
