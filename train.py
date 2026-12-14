import argparse
from dataclasses import asdict
import os
from pathlib import Path
import time

import torch

from data import CharDataset
from model import GPT, GPTConfig


def get_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def estimate_loss(
    model: GPT,
    dataset: CharDataset,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    losses = {}
    for split in ("train", "val"):
        split_losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = dataset.get_batch(split, block_size, batch_size, device)
            _, loss = model(x, y)
            split_losses[k] = loss.item()
        losses[split] = split_losses.mean().item()
    model.train()
    return losses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a mini character-level GPT on Tiny Shakespeare")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-iters", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=200)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ckpt-path", type=str, default="ckpt.pt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = get_device(args.device)

    dataset = CharDataset()
    config = GPTConfig(
        vocab_size=dataset.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Training on {device} | {n_params / 1e6:.2f}M parameters | vocab size {dataset.vocab_size}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_val_loss = float("inf")
    t0 = time.time()

    for step in range(args.max_iters):
        xb, yb = dataset.get_batch("train", config.block_size, args.batch_size, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        is_eval_step = (step + 1) % args.eval_interval == 0 or step == 0 or step == args.max_iters - 1
        if is_eval_step:
            losses = estimate_loss(
                model, dataset, config.block_size, args.batch_size, args.eval_iters, device
            )
            elapsed = time.time() - t0
            print(
                f"step {step + 1:5d}/{args.max_iters} | "
                f"train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | "
                f"{elapsed:.1f}s"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                ckpt_path = Path(args.ckpt_path)
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
                try:
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "config": asdict(config),
                            "stoi": dataset.stoi,
                            "itos": dataset.itos,
                            "step": step + 1,
                            "val_loss": best_val_loss,
                        },
                        tmp_path,
                    )
                    os.replace(tmp_path, ckpt_path)
                except BaseException:
                    if tmp_path.exists():
                        tmp_path.unlink()
                    raise
                print(f"Saved best checkpoint to {args.ckpt_path} (val loss {best_val_loss:.4f})")


if __name__ == "__main__":
    main()
