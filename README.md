# mini-shakespeare-model

Minimal character-level GPT-style transformer trained on Tiny Shakespeare using PyTorch.

## Setup

```bash
pip install -r requirements.txt
```

For linting and tests:

```bash
pip install -r requirements-dev.txt
```

## Usage

1. **Download data** (optional — `train.py` auto-downloads if `data/input.txt` is missing):

```bash
python data.py
```

2. **Train**:

```bash
python train.py
```

Defaults: `batch_size=64`, `block_size=256`, `n_layer=6`, `n_head=6`, `n_embd=384`, `dropout=0.2`, `lr=3e-4` (with linear warmup + cosine decay to `3e-5`), `weight_decay=0.1`, `max_iters=5000`, CUDA mixed precision (`bfloat16`/`float16`) enabled automatically when a GPU is available. Best checkpoint (lowest validation loss) is saved atomically to `ckpt.pt`.

Useful flags:
- `--resume` — resume training from `--ckpt-path` (restores model, optimizer, step, and best val loss).
- `--log-path train_log.jsonl` — append per-eval JSONL metrics (`step`, `train_loss`, `val_loss`, `lr`, `elapsed_s`).
- `--compile` — enable `torch.compile` on the model.
- `--no-amp` — disable CUDA mixed precision.

For a quick CPU smoke test:

```bash
python train.py --max-iters 50 --eval-interval 25 --eval-iters 10 --batch-size 16 --block-size 64 --n-layer 2 --n-head 2 --n-embd 64
```

3. **Generate**:

```bash
python generate.py --prompt "ROMEO:" --max-new-tokens 500 --temperature 0.8 --top-k 40 --num-samples 2
```

Use `--prompt-file path/to/prompt.txt` to seed from a file instead of `--prompt`.

## Development

```bash
ruff check .
pytest
```
