import json
from pathlib import Path

import pytest
import torch

import generate
import train


def test_get_lr_warmup_and_cosine_decay() -> None:
    kwargs = {"max_lr": 1e-3, "min_lr": 1e-4, "warmup_iters": 10, "lr_decay_iters": 100}
    assert train.get_lr(0, **kwargs) == pytest.approx(1e-4)
    assert train.get_lr(9, **kwargs) == pytest.approx(1e-3)
    assert train.get_lr(55, **kwargs) == pytest.approx(5.5e-4)
    assert train.get_lr(100, **kwargs) == pytest.approx(1e-4)


def test_train_resume_and_generate_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus.txt"
    sample = "ROMEO: O, she doth teach the torches to burn bright!\n" * 40
    corpus.write_text(sample, encoding="utf-8")
    ckpt_path = tmp_path / "ckpt.pt"
    log_path = tmp_path / "metrics.jsonl"

    common_args = [
        "--data-path", str(corpus),
        "--ckpt-path", str(ckpt_path),
        "--log-path", str(log_path),
        "--batch-size", "4",
        "--block-size", "16",
        "--n-layer", "1",
        "--n-head", "2",
        "--n-embd", "16",
        "--eval-interval", "2",
        "--eval-iters", "2",
        "--warmup-iters", "2",
        "--device", "cpu",
        "--seed", "42",
    ]

    train.main([*common_args, "--max-iters", "4"])
    assert ckpt_path.exists()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert "optimizer_state_dict" in ckpt
    assert ckpt["step"] <= 4

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) >= 2
    assert {"step", "train_loss", "val_loss", "lr", "elapsed_s"} <= set(records[0])

    # Resume for 2 more steps
    train.main([*common_args, "--max-iters", "6", "--resume"])

    # Generate with prompt file and multiple samples
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("ROMEO:", encoding="utf-8")
    capsys.readouterr()
    generate.main([
        "--ckpt-path", str(ckpt_path),
        "--prompt-file", str(prompt_file),
        "--num-samples", "2",
        "--max-new-tokens", "20",
        "--device", "cpu",
        "--seed", "7",
    ])
    output = capsys.readouterr().out
    assert output.count("ROMEO:") == 2
    assert "-" * 40 in output

    # Unknown prompt characters raise ValueError
    with pytest.raises(ValueError, match="not in vocabulary"):
        generate.main(["--ckpt-path", str(ckpt_path), "--prompt", "§", "--device", "cpu"])
