from pathlib import Path

import pytest
import torch

import chat
import train
from model import GPT, GPTConfig


def _create_tiny_ckpt(tmp_path: Path) -> Path:
    data_file = tmp_path / "tiny.txt"
    data_file.write_text(("ROMEO:\nTo be or not to be.\n\nJULIET:\nGood night.\n\n") * 40)
    ckpt_path = tmp_path / "ckpt.pt"
    train.main(
        [
            "--data-path",
            str(data_file),
            "--ckpt-path",
            str(ckpt_path),
            "--max-iters",
            "2",
            "--eval-interval",
            "2",
            "--eval-iters",
            "1",
            "--batch-size",
            "4",
            "--block-size",
            "32",
            "--n-layer",
            "1",
            "--n-head",
            "2",
            "--n-embd",
            "16",
            "--device",
            "cpu",
            "--seed",
            "0",
        ]
    )
    return ckpt_path


def test_generate_stream_matches_generate() -> None:
    cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    model = GPT(cfg)
    model.eval()
    idx = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    torch.manual_seed(123)
    full = model.generate(idx, max_new_tokens=20, temperature=0.8, top_k=10, top_p=0.9)

    torch.manual_seed(123)
    streamed = list(
        model.generate_stream(idx, max_new_tokens=20, temperature=0.8, top_k=10, top_p=0.9)
    )
    rebuilt = torch.cat([idx, *streamed], dim=1)
    assert torch.equal(full, rebuilt)


def test_format_prompt_dialogue_and_raw() -> None:
    history = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "ROMEO:\nGood morrow."},
    ]
    dialogue = chat.format_prompt(history, "How now?", mode="Dialogue", persona="JULIET")
    assert "YOU:\nHello" in dialogue
    assert "ROMEO:\nGood morrow." in dialogue
    assert dialogue.endswith("YOU:\nHow now?\n\nJULIET:\n")

    raw = chat.format_prompt(history, "JULIET:\n", mode="Raw", persona="ROMEO")
    assert raw == "JULIET:\n"

    block = chat._format_raw_block("  leading space\nnext line")
    assert block == "```text\n  leading space\nnext line\n```"


def test_chat_engine_streams_and_sanitizes(tmp_path: Path) -> None:
    ckpt_path = _create_tiny_ckpt(tmp_path)
    engine = chat.ChatEngine(ckpt_path, device_name="cpu")
    assert "params" in engine.model_summary()

    # Include out-of-vocab digits and a long prompt to exercise sanitization + truncation.
    outputs = list(
        engine.stream_reply(
            history=[],
            user_message="12345 " + ("To be or not to be. " * 10),
            mode="Dialogue",
            persona="ROMEO",
            max_new_tokens=16,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            stop_at_next_speaker=False,
        )
    )
    assert len(outputs) > 0
    reply, status = outputs[-1]
    assert len(reply) == 16
    assert "Stripped out-of-vocab chars" in status
    assert "Prompt trimmed" in status


def test_chat_engine_missing_ckpt(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="python train.py"):
        chat.ChatEngine(tmp_path / "missing.pt", device_name="cpu")


def test_build_demo_when_gradio_installed(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    ckpt_path = _create_tiny_ckpt(tmp_path)
    engine = chat.ChatEngine(ckpt_path, device_name="cpu")
    demo = chat.build_demo(engine)
    assert demo is not None
