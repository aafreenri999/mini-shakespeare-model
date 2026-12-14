# mini-shakespeare-model

Minimal GPT-style transformer trained on Tiny Shakespeare using PyTorch (character-level by default, with optional GPT-2 BPE tokenization via `tiktoken`).

## Setup

```bash
pip install -r requirements.txt
```

Optional BPE tokenization and Gradio chatbot UI:

```bash
pip install tiktoken   # for --tokenizer bpe
pip install gradio     # for chat.py interactive UI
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
python train.py --log-path train_log.jsonl
```

Defaults: `tokenizer=char`, `batch_size=64`, `block_size=256`, `n_layer=6`, `n_head=6`, `n_embd=384`, `dropout=0.2`, `lr=3e-4` (linear warmup + cosine decay to `0.1 * lr`), `weight_decay=0.1`, `max_iters=5000`, CUDA mixed precision (`bfloat16`/`float16`) enabled automatically when a GPU is available. Best checkpoint (lowest validation loss) is saved atomically to `ckpt.pt`.

Useful flags:
- `--tokenizer {char,bpe}` — character-level (default) or GPT-2 BPE (`tiktoken`).
- `--resume` — resume training from `--ckpt-path` (restores model, optimizer, step, and best val loss).
- `--log-path train_log.jsonl` — append per-eval JSONL metrics (`step`, `train_loss`, `val_loss`, `lr`, `elapsed_s`).
- `--compile` — enable `torch.compile` on the model.
- `--no-amp` — disable CUDA mixed precision.

For a quick CPU smoke test:

```bash
python train.py --max-iters 50 --eval-interval 25 --eval-iters 10 --batch-size 16 --block-size 64 --n-layer 2 --n-head 2 --n-embd 64
```

3. **Evaluate**:

```bash
python eval.py --ckpt-path ckpt.pt --log-path train_log.jsonl
```

Reports full-validation-split loss, perplexity, and bits-per-byte (BPB) so `char` and `bpe` checkpoints can be compared directly.

4. **Generate**:

```bash
python generate.py --prompt "ROMEO:" --max-new-tokens 500 --temperature 0.8 --top-k 40 --top-p 0.9 --num-samples 2
```

Use `--prompt-file path/to/prompt.txt` to seed from a file, or `--no-cache` to disable KV-cache decoding.

5. **Interactive Chatbot UI (Gradio)**:

```bash
python chat.py --ckpt-path ckpt.pt --port 7860
```

Supports streaming generation with KV-cache, Dialogue mode (Shakespeare play-script framing with selectable character personas) and Raw completion mode, plus live `temperature`, `top-k`, `top-p`, and `max_new_tokens` controls.

## Benchmark (Tesla T4, 5,000 iters, char-level)

Default 10.77M-parameter config (`batch_size=64`, `block_size=256`, `n_layer=6`, `n_head=6`, `n_embd=384`, FP16 AMP on NVIDIA Tesla T4, 52.8 min total):

| Metric | Value |
| --- | --- |
| Best checkpoint step | 4,000 |
| Full val loss | 1.4795 |
| Perplexity | 4.39 |
| Bits per byte (BPB) | 2.1345 |

Sample (`--prompt "ROMEO:" --temperature 0.8 --top-k 40 --top-p 0.9 --seed 42`):

```text
ROMEO:
The king is the news of the duke is love;
And then I will acquaintance the rock.

JULIET:
And where is my deep in thy bed?

Nurse:
Then have made thy heart in thy blood,
And have not wind thy house of God, thou art a subjects' day,
Whose manner way a beggar of night in thy head?
O, let us see thy sight and blood weep a prisoner.
```

## Development

```bash
ruff check .
pytest
```
