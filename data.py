import os
import urllib.request
from pathlib import Path

import torch

from tokenizer import CharTokenizer, Tokenizer, build_tokenizer

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = Path("data/input.txt")


def download_data(path: Path = DATA_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Tiny Shakespeare to {path}...")
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        try:
            urllib.request.urlretrieve(DATA_URL, tmp_path)
            os.replace(tmp_path, path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
    return path


class TextDataset:
    def __init__(
        self,
        path: Path = DATA_PATH,
        train_split: float = 0.9,
        tokenizer: Tokenizer | str = "char",
    ):
        path = download_data(path)
        text = path.read_text(encoding="utf-8")

        if isinstance(tokenizer, str):
            self.tokenizer = build_tokenizer(tokenizer, text=text)
        else:
            self.tokenizer = tokenizer

        self.vocab_size = self.tokenizer.vocab_size
        if isinstance(self.tokenizer, CharTokenizer):
            self.stoi = self.tokenizer.stoi
            self.itos = self.tokenizer.itos
        else:
            self.stoi = {}
            self.itos = {}

        split_idx = int(train_split * len(text))
        train_text = text[:split_idx]
        val_text = text[split_idx:]
        self.train_data = torch.tensor(self.encode(train_text), dtype=torch.long)
        self.val_data = torch.tensor(self.encode(val_text), dtype=torch.long)
        self.val_bytes = len(val_text.encode("utf-8"))

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens)

    def get_batch(
        self,
        split: str,
        block_size: int = 256,
        batch_size: int = 64,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.train_data if split == "train" else self.val_data
        ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([data[i : i + block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
        return x.to(device), y.to(device)


CharDataset = TextDataset

_default_dataset: TextDataset | None = None


def get_batch(
    split: str,
    block_size: int = 256,
    batch_size: int = 64,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    global _default_dataset
    if _default_dataset is None:
        _default_dataset = TextDataset()
    return _default_dataset.get_batch(split, block_size, batch_size, device)


if __name__ == "__main__":
    ds = TextDataset()
    print(f"Dataset ready at {DATA_PATH}")
    print(
        f"Vocab size: {ds.vocab_size} | "
        f"Train tokens: {len(ds.train_data):,} | "
        f"Val tokens: {len(ds.val_data):,}"
    )
