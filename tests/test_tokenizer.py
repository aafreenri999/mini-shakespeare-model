import pytest

from tokenizer import CharTokenizer, build_tokenizer, tokenizer_from_checkpoint


def test_char_tokenizer_round_trip_and_unknown_char() -> None:
    tok = CharTokenizer.from_text("hello world")
    assert tok.vocab_size == len(set("hello world"))
    ids = tok.encode("hello")
    assert tok.decode(ids) == "hello"

    with pytest.raises(ValueError, match="not in vocabulary"):
        tok.encode("hello!")


def test_tokenizer_from_checkpoint_backwards_compatible() -> None:
    tok = CharTokenizer.from_text("abc")
    # Stage 1/2 checkpoints had stoi/itos without a "tokenizer" key
    legacy_ckpt = {"stoi": tok.stoi, "itos": tok.itos}
    restored = tokenizer_from_checkpoint(legacy_ckpt)
    assert restored.name == "char"
    assert restored.encode("cab") == tok.encode("cab")

    meta_ckpt = tok.to_metadata()
    assert meta_ckpt["tokenizer"] == "char"
    assert tokenizer_from_checkpoint(meta_ckpt).decode([0, 1, 2]) == tok.decode([0, 1, 2])


def test_build_tokenizer_invalid_kind() -> None:
    with pytest.raises(ValueError, match="Unsupported tokenizer"):
        build_tokenizer("wordpiece", text="abc")
