# mini-shakespeare-model

Minimal character-level GPT-style transformer trained on Tiny Shakespeare using PyTorch.

## Setup

```bash
pip install -r requirements.txt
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

Defaults: `batch_size=64`, `block_size=256`, `n_layer=6`, `n_head=6`, `n_embd=384`, `dropout=0.2`, `lr=3e-4`, `max_iters=5000`. Best checkpoint (lowest validation loss) is saved to `ckpt.pt`.

For a quick CPU smoke test:

```bash
python train.py --max-iters 50 --eval-interval 25 --eval-iters 10 --batch-size 16 --block-size 64 --n-layer 2 --n-head 2 --n-embd 64
```

3. **Generate**:

```bash
python generate.py --prompt "ROMEO:" --max-new-tokens 500 --temperature 0.8 --top-k 40
```
