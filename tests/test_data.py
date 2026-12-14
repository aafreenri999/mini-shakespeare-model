import urllib.request
from pathlib import Path

import pytest

from data import CharDataset, download_data


def test_char_dataset_split_and_batches(tmp_path: Path) -> None:
    sample_path = tmp_path / "sample.txt"
    sample_path.write_text("To be, or not to be, that is the question.\n" * 20, encoding="utf-8")

    ds = CharDataset(path=sample_path, train_split=0.9)
    total_len = len(sample_path.read_text(encoding="utf-8"))
    assert len(ds.train_data) == int(0.9 * total_len)
    assert len(ds.val_data) == total_len - len(ds.train_data)
    assert ds.decode(ds.encode("To be")) == "To be"

    x, y = ds.get_batch("train", block_size=16, batch_size=4)
    assert x.shape == (4, 16)
    assert y.shape == (4, 16)
    assert (x[:, 1:] == y[:, :-1]).all()


def test_download_data_cleans_up_partial_file_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "data" / "input.txt"

    def fake_urlretrieve(_url: str, filename: Path) -> None:
        Path(filename).write_text("partial", encoding="utf-8")
        raise OSError("network interrupted")

    monkeypatch.setattr(urllib.request, "urlretrieve", fake_urlretrieve)

    with pytest.raises(OSError, match="network interrupted"):
        download_data(target)

    assert not target.exists()
    assert not target.with_suffix(".txt.tmp").exists()
