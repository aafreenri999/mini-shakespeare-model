import argparse
import contextlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from data import DATA_PATH, TextDataset
from model import GPT, GPTConfig
from tokenizer import tokenizer_from_checkpoint


def get_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_lr(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_iters: int,
    lr_decay_iters: int,
) -> float:
    if warmup_iters > 0 and step < warmup_iters:
        return max_lr * (step + 1) / warmup_iters
    if step >= lr_decay_iters or lr_decay_iters <= warmup_iters:
        return min_lr if step >= lr_decay_iters else max_lr
    decay_ratio = (step - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def get_amp_context(
    device: torch.device, use_amp: bool
) -> tuple[contextlib.AbstractContextManager, bool]:
    if not use_amp or device.type != "cuda":
        return contextlib.nullcontext(), False
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype), dtype == torch.float16


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    dataset: TextDataset,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: torch.device,
    amp_ctx: contextlib.AbstractContextManager | None = None,
) -> dict[str, float]:
    model.eval()
    ctx = amp_ctx if amp_ctx is not None else contextlib.nullcontext()
    losses = {}
    for split in ("train", "val"):
        split_losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = dataset.get_batch(split, block_size, batch_size, device)
            with ctx:
                _, loss = model(x, y)
            split_losses[k] = loss.item()
        losses[split] = split_losses.mean().item()
    model.train()
    return losses


def save_checkpoint(
    ckpt_path: Path,
    raw_model: GPT,
    optimizer: torch.optim.Optimizer,
    config: GPTConfig,
    dataset: TextDataset,
    step: int,
    val_loss: float,
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    payload = {
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": asdict(config),
        "step": step,
        "val_loss": val_loss,
        **dataset.tokenizer.to_metadata(),
    }
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, ckpt_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a mini character-level or BPE GPT on Tiny Shakespeare"
    )
    parser.add_argument("--data-path", type=str, default=str(DATA_PATH))
    parser.add_argument("--tokenizer", choices=("char", "bpe"), default="char")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--min-lr",
        type=float,
        default=None,
        help="Minimum LR for cosine decay (defaults to 0.1 * --lr)",
    )
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-iters", type=int, default=5000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=200)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ckpt-path", type=str, default="ckpt.pt")
    parser.add_argument("--resume", action="store_true", help="Resume training from --ckpt-path")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision on CUDA")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile on the model")
    parser.add_argument("--log-path", type=str, default=None, help="Optional JSONL metrics log")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = get_device(args.device)

    ckpt_path = Path(args.ckpt_path)
    start_step = 0
    best_val_loss = float("inf")
    ckpt: dict | None = None

    if args.resume:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        tokenizer = tokenizer_from_checkpoint(ckpt)
        dataset = TextDataset(path=Path(args.data_path), tokenizer=tokenizer)
        config = GPTConfig(**ckpt["config"])
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("val_loss", float("inf")))
    else:
        dataset = TextDataset(path=Path(args.data_path), tokenizer=args.tokenizer)
        config = GPTConfig(
            vocab_size=dataset.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
        )

    raw_model = GPT(config).to(device)
    optimizer = raw_model.configure_optimizers(
        weight_decay=args.weight_decay,
        learning_rate=args.lr,
        device_type=device.type,
    )

    if ckpt is not None:
        raw_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            fused_flags = [g.get("fused", False) for g in optimizer.param_groups]
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            for g, fused in zip(optimizer.param_groups, fused_flags):
                if "fused" in g:
                    g["fused"] = fused
        print(f"Resumed from {ckpt_path} at step {start_step} (best val loss {best_val_loss:.4f})")

    model: torch.nn.Module = torch.compile(raw_model) if args.compile else raw_model
    amp_ctx, use_scaler = get_amp_context(device, use_amp=not args.no_amp)
    scaler = None
    if use_scaler:
        grad_scaler_cls = getattr(torch.amp, "GradScaler", None)
        scaler = (
            grad_scaler_cls("cuda", enabled=True)
            if grad_scaler_cls is not None
            else torch.cuda.amp.GradScaler(enabled=True)
        )

    n_params = sum(p.numel() for p in raw_model.parameters())
    print(
        f"Training on {device} | {n_params / 1e6:.2f}M parameters | "
        f"tokenizer={dataset.tokenizer.name} | vocab size {dataset.vocab_size}"
    )

    log_path = Path(args.log_path) if args.log_path else None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    min_lr = args.min_lr if args.min_lr is not None else args.lr * 0.1
    t0 = time.time()
    for step in range(start_step, args.max_iters):
        lr = get_lr(step, args.lr, min_lr, args.warmup_iters, args.max_iters)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        xb, yb = dataset.get_batch("train", config.block_size, args.batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            _, loss = model(xb, yb)

        if scaler is not None:
            scaler.scale(loss).backward()
            if args.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            optimizer.step()

        is_eval_step = (
            (step + 1) % args.eval_interval == 0
            or step == start_step
            or step == args.max_iters - 1
        )
        if is_eval_step:
            losses = estimate_loss(
                model, dataset, config.block_size, args.batch_size, args.eval_iters, device, amp_ctx
            )
            elapsed = time.time() - t0
            print(
                f"step {step + 1:5d}/{args.max_iters} | "
                f"train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | "
                f"lr {lr:.2e} | "
                f"{elapsed:.1f}s"
            )
            if log_path is not None:
                record = {
                    "step": step + 1,
                    "train_loss": losses["train"],
                    "val_loss": losses["val"],
                    "lr": lr,
                    "elapsed_s": round(elapsed, 3),
                }
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(
                    ckpt_path, raw_model, optimizer, config, dataset, step + 1, best_val_loss
                )
                print(f"Saved best checkpoint to {ckpt_path} (val loss {best_val_loss:.4f})")


if __name__ == "__main__":
    main()
