import argparse
import json
import math
from pathlib import Path

import torch

from data import DATA_PATH, TextDataset
from model import GPT, GPTConfig
from tokenizer import tokenizer_from_checkpoint
from train import get_amp_context, get_device


@torch.no_grad()
def evaluate_split(
    model: GPT,
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool = True,
) -> float:
    model.eval()
    amp_ctx, _ = get_amp_context(device, use_amp=use_amp)

    n_windows = (len(data) - 1) // block_size
    if len(data) < 2:
        raise ValueError(f"Validation split too short ({len(data)} tokens) to evaluate")

    total_loss = 0.0
    total_tokens = 0
    for start in range(0, n_windows, batch_size):
        end = min(start + batch_size, n_windows)
        offsets = [i * block_size for i in range(start, end)]
        x = torch.stack([data[o : o + block_size] for o in offsets]).to(device)
        y = torch.stack([data[o + 1 : o + 1 + block_size] for o in offsets]).to(device)
        with amp_ctx:
            _, loss = model(x, y)
        n_tok = x.numel()
        total_loss += loss.item() * n_tok
        total_tokens += n_tok

    rem_start = n_windows * block_size
    if rem_start < len(data) - 1:
        x = data[rem_start:-1].unsqueeze(0).to(device)
        y = data[rem_start + 1 :].unsqueeze(0).to(device)
        with amp_ctx:
            _, loss = model(x, y)
        n_tok = x.numel()
        total_loss += loss.item() * n_tok
        total_tokens += n_tok

    return total_loss / total_tokens


def compute_bpb(val_loss: float, num_tokens: int, num_bytes: int) -> float:
    return (val_loss * num_tokens) / (math.log(2.0) * num_bytes)


def summarize_log(log_path: Path) -> dict[str, float | int]:
    records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"Log file {log_path} is empty")
    best = min(records, key=lambda r: r["val_loss"])
    last = records[-1]
    return {
        "entries": len(records),
        "best_step": int(best["step"]),
        "best_val_loss": float(best["val_loss"]),
        "final_step": int(last["step"]),
        "final_train_loss": float(last["train_loss"]),
        "final_val_loss": float(last["val_loss"]),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained checkpoint (val loss, perplexity, bits-per-byte)"
    )
    parser.add_argument("--ckpt-path", type=str, default="ckpt.pt")
    parser.add_argument("--data-path", type=str, default=str(DATA_PATH))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--log-path", type=str, default=None, help="Optional JSONL log to summarize"
    )
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = get_device(args.device)
    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=True)

    config = GPTConfig(**ckpt["config"])
    tokenizer = tokenizer_from_checkpoint(ckpt)
    dataset = TextDataset(path=Path(args.data_path), tokenizer=tokenizer)

    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    val_loss = evaluate_split(
        model,
        dataset.val_data,
        block_size=config.block_size,
        batch_size=args.batch_size,
        device=device,
        use_amp=not args.no_amp,
    )
    ppl = math.exp(val_loss)
    bpb = compute_bpb(val_loss, len(dataset.val_data), dataset.val_bytes)

    print(
        f"Checkpoint: {args.ckpt_path} | tokenizer={tokenizer.name} | "
        f"step={ckpt.get('step', 'n/a')}"
    )
    print(f"val_loss={val_loss:.4f} | perplexity={ppl:.2f} | bpb={bpb:.4f}")

    if args.log_path is not None:
        summary = summarize_log(Path(args.log_path))
        print(
            f"Log ({summary['entries']} evals): best val_loss={summary['best_val_loss']:.4f} "
            f"@ step {summary['best_step']} | final val_loss={summary['final_val_loss']:.4f} "
            f"@ step {summary['final_step']}"
        )


if __name__ == "__main__":
    main()
