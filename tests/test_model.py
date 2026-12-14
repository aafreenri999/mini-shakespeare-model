import pytest
import torch

from model import GPT, GPTConfig


def make_model(vocab_size: int = 32, block_size: int = 16) -> GPT:
    torch.manual_seed(0)
    cfg = GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=2,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )
    return GPT(cfg)


def test_forward_shapes_and_loss() -> None:
    model = make_model(vocab_size=20, block_size=12)
    idx = torch.randint(0, 20, (3, 8))
    targets = torch.randint(0, 20, (3, 8))

    logits, loss = model(idx, targets)
    assert logits.shape == (3, 8, 20)
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)

    logits_no_target, none_loss = model(idx)
    assert logits_no_target.shape == (3, 8, 20)
    assert none_loss is None


def test_forward_rejects_sequence_longer_than_block_size() -> None:
    model = make_model(vocab_size=16, block_size=8)
    idx = torch.randint(0, 16, (1, 9))
    with pytest.raises(ValueError, match="exceeds block_size"):
        model(idx)


def test_causal_masking_blocks_future_tokens() -> None:
    model = make_model(vocab_size=20, block_size=12)
    model.eval()
    idx_a = torch.tensor([[1, 2, 3, 4, 5, 6]])
    idx_b = torch.tensor([[1, 2, 3, 19, 18, 17]])

    with torch.no_grad():
        logits_a, _ = model(idx_a)
        logits_b, _ = model(idx_b)

    assert torch.allclose(logits_a[:, :3, :], logits_b[:, :3, :], atol=1e-6)
    assert not torch.allclose(logits_a[:, 3:, :], logits_b[:, 3:, :], atol=1e-5)


def test_weight_tying_and_configure_optimizers() -> None:
    model = make_model()
    assert model.wte.weight is model.lm_head.weight

    optimizer = model.configure_optimizers(weight_decay=0.1, learning_rate=3e-4)
    assert len(optimizer.param_groups) == 2
    decay_group, nodecay_group = optimizer.param_groups
    assert decay_group["weight_decay"] == 0.1
    assert nodecay_group["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in nodecay_group["params"])

    grouped_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert len(grouped_ids) == len(set(grouped_ids))
    assert set(grouped_ids) == {id(p) for p in model.parameters() if p.requires_grad}


def test_generate_length_and_greedy_determinism() -> None:
    model = make_model(vocab_size=16, block_size=8)
    model.eval()
    seed_idx = torch.tensor([[0, 1, 2]])

    out1 = model.generate(seed_idx, max_new_tokens=10, temperature=0.0)
    out2 = model.generate(seed_idx, max_new_tokens=10, temperature=0.0)
    assert out1.shape == (1, 13)
    assert torch.equal(out1, out2)

    out_topk = model.generate(seed_idx, max_new_tokens=6, temperature=0.8, top_k=4)
    assert out_topk.shape == (1, 9)

    out_topp = model.generate(seed_idx, max_new_tokens=6, temperature=0.8, top_p=0.9)
    assert out_topp.shape == (1, 9)


def test_kv_cache_matches_uncached_generation_within_and_beyond_block_size() -> None:
    model = make_model(vocab_size=16, block_size=8)
    model.eval()
    seed_idx = torch.tensor([[1, 3, 5]])

    # Generate 10 tokens so total length (13) crosses block_size (8)
    cached = model.generate(seed_idx, max_new_tokens=10, temperature=0.0, use_cache=True)
    uncached = model.generate(seed_idx, max_new_tokens=10, temperature=0.0, use_cache=False)
    assert torch.equal(cached, uncached)
