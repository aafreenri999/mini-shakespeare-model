from typing import Any, Protocol


class Tokenizer(Protocol):
    name: str
    vocab_size: int

    def encode(self, text: str) -> list[int]: ...

    def decode(self, tokens: list[int]) -> str: ...

    def to_metadata(self) -> dict[str, Any]: ...


class CharTokenizer:
    name = "char"

    def __init__(self, stoi: dict[str, int], itos: dict[int, str] | None = None):
        self.stoi = dict(stoi)
        self.itos = dict(itos) if itos is not None else {i: ch for ch, i in stoi.items()}
        self.vocab_size = len(self.stoi)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        return cls(stoi=stoi, itos=itos)

    def encode(self, text: str) -> list[int]:
        unknown = sorted({ch for ch in text if ch not in self.stoi})
        if unknown:
            raise ValueError(f"Text contains characters not in vocabulary: {unknown}")
        return [self.stoi[ch] for ch in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.itos[i] for i in tokens)

    def to_metadata(self) -> dict[str, Any]:
        return {"tokenizer": self.name, "stoi": self.stoi, "itos": self.itos}


class BPETokenizer:
    name = "bpe"

    def __init__(self, encoding_name: str = "gpt2"):
        try:
            import tiktoken
        except ImportError as exc:
            raise ImportError(
                "tiktoken is required for --tokenizer bpe. Install it with: pip install tiktoken"
            ) from exc
        self.encoding_name = encoding_name
        self._enc = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self._enc.n_vocab

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text, allowed_special=set())

    def decode(self, tokens: list[int]) -> str:
        return self._enc.decode(tokens)

    def to_metadata(self) -> dict[str, Any]:
        return {"tokenizer": self.name, "encoding": self.encoding_name}


def build_tokenizer(kind: str = "char", text: str | None = None) -> Tokenizer:
    if kind == "char":
        if text is None:
            raise ValueError("text is required to build a CharTokenizer")
        return CharTokenizer.from_text(text)
    if kind == "bpe":
        return BPETokenizer()
    raise ValueError(f"Unsupported tokenizer kind: {kind!r} (expected 'char' or 'bpe')")


def tokenizer_from_checkpoint(ckpt: dict[str, Any]) -> Tokenizer:
    kind = ckpt.get("tokenizer", "char")
    if kind == "char":
        return CharTokenizer(stoi=ckpt["stoi"], itos=ckpt.get("itos"))
    if kind == "bpe":
        return BPETokenizer(encoding_name=ckpt.get("encoding", "gpt2"))
    raise ValueError(f"Unsupported tokenizer in checkpoint: {kind!r}")
