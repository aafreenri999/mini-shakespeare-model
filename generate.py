import argparse
from pathlib import Path

import torch

from model import GPT, GPTConfig
from tokenizer import tokenizer_from_checkpoint
from train import get_device


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Shakespeare text from a trained checkpoint"
    )
    parser.add_argument("--ckpt-path", type=str, default="ckpt.pt")
    parser.add_argument("--prompt", type=str, default="\n")
    parser.add_argument("--prompt-file", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--no-cache", action="store_true", help="Disable KV-cache during decoding")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = get_device(args.device)
    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=True)

    config = GPTConfig(**ckpt["config"])
    tokenizer = tokenizer_from_checkpoint(ckpt)

    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if args.prompt_file is not None:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    else:
        prompt = args.prompt
    prompt = prompt or "\n"

    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=device)
    top_k = args.top_k if args.top_k > 0 else None

    for i in range(args.num_samples):
        out = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=top_k,
            top_p=args.top_p,
            use_cache=not args.no_cache,
        )
        print(tokenizer.decode(out[0].tolist()))
        if i + 1 < args.num_samples:
            print("-" * 40)


if __name__ == "__main__":
    main()
