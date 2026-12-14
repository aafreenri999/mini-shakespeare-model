import math
from pathlib import Path

import pytest

import eval as eval_mod
import train


def test_compute_bpb() -> None:
    # For ASCII char-level (1 token == 1 byte), bpb == val_loss / ln(2)
    bpb = eval_mod.compute_bpb(val_loss=math.log(2.0), num_tokens=100, num_bytes=100)
    assert bpb == pytest.approx(1.0)


def test_eval_end_to_end_and_log_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("To be, or not to be, that is the question.\n" * 60, encoding="utf-8")
    ckpt_path = tmp_path / "ckpt.pt"
    log_path = tmp_path / "metrics.jsonl"

    train.main([
        "--data-path", str(corpus),
        "--ckpt-path", str(ckpt_path),
        "--log-path", str(log_path),
        "--batch-size", "4",
        "--block-size", "16",
        "--n-layer", "1",
        "--n-head", "2",
        "--n-embd", "16",
        "--max-iters", "4",
        "--eval-interval", "2",
        "--eval-iters", "2",
        "--warmup-iters", "1",
        "--device", "cpu",
        "--seed", "1",
    ])
    capsys.readouterr()

    eval_mod.main([
        "--ckpt-path", str(ckpt_path),
        "--data-path", str(corpus),
        "--batch-size", "4",
        "--log-path", str(log_path),
        "--device", "cpu",
    ])
    out = capsys.readouterr().out
    assert "val_loss=" in out
    assert "perplexity=" in out
    assert "bpb=" in out
    assert "Log (" in out
