import argparse

import torch

from model import GPT, GPTConfig
from train import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Shakespeare text from a trained checkpoint")
    parser.add_argument("--ckpt-path", type=str, default="ckpt.pt")
    parser.add_argument("--prompt", type=str, default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = get_device(args.device)
    ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)

    config = GPTConfig(**ckpt["config"])
    stoi: dict[str, int] = ckpt["stoi"]
    itos: dict[int, str] = ckpt["itos"]

    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    prompt = args.prompt or "\n"
    unknown = sorted({ch for ch in prompt if ch not in stoi})
    if unknown:
        raise ValueError(f"Prompt contains characters not in vocabulary: {unknown}")

    idx = torch.tensor([[stoi[ch] for ch in prompt]], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
    )
    print("".join(itos[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
