"""Unit tests verifying single-shift alignment (t -> t+1, MTP t -> t+2) and -100 masking."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fluqxo_moe.arch import FluqxoMoEModel, estimate_model_stats, get_preset
from fluqxo_moe.train_tpu import (
    IGNORE_INDEX,
    compute_single_shift_losses,
    init_train_state,
    make_train_step,
    restore_orbax_checkpoint,
    save_orbax_checkpoint,
    update_auxiliary_loss_free_biases,
)


def test_single_shift_lm_and_mtp_alignment() -> None:
    """Prove main head predicts t+1 and MTP head predicts t+2 with exact single shift."""
    vocab = 8
    # Sequence of length 5: tokens [1, 2, 3, 4, 5]
    labels = jnp.asarray([[1, 2, 3, 4, 5]], dtype=jnp.int32)

    # Construct sharp logits where position t predicts t+1:
    # logits[0, 0] -> 2, logits[0, 1] -> 3, logits[0, 2] -> 4, logits[0, 3] -> 5
    logits = jnp.full((1, 5, vocab), -20.0, dtype=jnp.float32)
    for t, target in enumerate([2, 3, 4, 5]):
        logits = logits.at[0, t, target].set(20.0)

    # Construct sharp MTP logits (length T-1 = 4) where position t predicts t+2:
    # mtp_logits[0, 0] -> 3, mtp_logits[0, 1] -> 4, mtp_logits[0, 2] -> 5
    mtp_logits = jnp.full((1, 4, vocab), -20.0, dtype=jnp.float32)
    for t, target in enumerate([3, 4, 5]):
        mtp_logits = mtp_logits.at[0, t, target].set(20.0)

    losses = compute_single_shift_losses(
        logits=logits,
        labels=labels,
        mtp_logits=mtp_logits,
        mtp_loss_weight=0.5,
    )
    assert float(losses["lm_loss"]) < 1e-5, f"Expected near-zero LM loss, got {losses['lm_loss']}"
    assert float(losses["mtp_loss"]) < 1e-5, f"Expected near-zero MTP loss, got {losses['mtp_loss']}"
    assert float(losses["lm_valid_tokens"]) == 4.0
    assert float(losses["mtp_valid_tokens"]) == 3.0

    # Verify that zero-shift logits (predicting t instead of t+1) yield high loss
    wrong_logits = jnp.full((1, 5, vocab), -20.0, dtype=jnp.float32)
    for t, same_tok in enumerate([1, 2, 3, 4, 5]):
        wrong_logits = wrong_logits.at[0, t, same_tok].set(20.0)
    wrong_losses = compute_single_shift_losses(logits=wrong_logits, labels=labels)
    assert float(wrong_losses["lm_loss"]) > 10.0, "Zero-shift logits must incur high loss"


def test_ignore_index_minus_100_masking() -> None:
    """Prove -100 labels are completely ignored in both value and gradient."""
    vocab = 8
    labels = jnp.asarray([[1, IGNORE_INDEX, IGNORE_INDEX, 4, 5]], dtype=jnp.int32)
    logits = jax.random.normal(jax.random.PRNGKey(0), (1, 5, vocab), dtype=jnp.float32)
    mtp_logits = jax.random.normal(jax.random.PRNGKey(1), (1, 4, vocab), dtype=jnp.float32)

    def loss_fn(lg, mlg):
        return compute_single_shift_losses(lg, labels, mlg, mtp_loss_weight=0.3)["loss"]

    base_loss, (grad_lg, grad_mlg) = jax.value_and_grad(loss_fn, argnums=(0, 1))(logits, mtp_logits)

    # shift_labels = labels[:, 1:] = [-100, -100, 4, 5] -> positions 0 and 1 in logits are masked
    assert float(jnp.max(jnp.abs(grad_lg[:, 0, :]))) == 0.0
    assert float(jnp.max(jnp.abs(grad_lg[:, 1, :]))) == 0.0
    # Final position (index 4) has no t+1 target, so gradient must also be zero
    assert float(jnp.max(jnp.abs(grad_lg[:, 4, :]))) == 0.0
    # Active positions (2 and 3) must carry non-zero gradients
    assert float(jnp.max(jnp.abs(grad_lg[:, 2, :]))) > 0.0
    assert float(jnp.max(jnp.abs(grad_lg[:, 3, :]))) > 0.0

    # mtp_shift_labels = labels[:, 2:] = [-100, 4, 5] -> position 0 in mtp_logits is masked
    assert float(jnp.max(jnp.abs(grad_mlg[:, 0, :]))) == 0.0
    assert float(jnp.max(jnp.abs(grad_mlg[:, 1, :]))) > 0.0

    # Perturbing logits at masked positions must not alter the scalar loss
    perturbed_logits = logits.at[:, 0, :].set(999.0).at[:, 1, :].set(-999.0)
    perturbed_loss = loss_fn(perturbed_logits, mtp_logits)
    assert np.isclose(float(base_loss), float(perturbed_loss), atol=1e-6)


def test_auxiliary_loss_free_bias_direction() -> None:
    """Underloaded experts get positive bias delta; overloaded experts get negative delta."""
    cfg = get_preset("smoke_tpu")
    # Target load = top_k / n_routed_experts = 2 / 8 = 0.25
    router_state = {"layer_1": {"moe": {"expert_bias": jnp.zeros((cfg.n_routed_experts,))}}}
    loads = {"layer_1": jnp.asarray([0.05, 0.50, 0.25, 0.10, 0.40, 0.25, 0.20, 0.25])}

    updated = update_auxiliary_loss_free_biases(router_state, loads, cfg)
    bias = updated["layer_1"]["moe"]["expert_bias"]
    assert float(bias[0]) > 0.0, "Underloaded expert should receive positive bias"
    assert float(bias[1]) < 0.0, "Overloaded expert should receive negative bias"
    assert float(bias[2]) == 0.0, "Exactly balanced expert should receive zero delta"


def test_smoke_model_forward_param_parity_and_orbax_resume() -> None:
    """Verify Flax init param count parity, single train step, and Orbax round-trip."""
    cfg = get_preset("smoke_tpu")
    state, optimizer = init_train_state(cfg, seed=11, seq_len=16, total_steps=4)

    actual_params = sum(leaf.size for leaf in jax.tree_util.tree_leaves(state["params"]))
    estimated = estimate_model_stats(cfg)["total_params"]
    rel_err = abs(actual_params - estimated) / actual_params
    assert rel_err < 0.01, f"Param count mismatch: actual={actual_params}, est={estimated}"

    step_fn = make_train_step(cfg, optimizer)
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, cfg.vocab_size, size=(2, 16)), dtype=jnp.int32)
    labels = tokens.at[:, :3].set(IGNORE_INDEX)
    next_state, metrics = step_fn(state, tokens, labels)
    assert jnp.isfinite(metrics["loss"])

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = save_orbax_checkpoint(tmpdir, next_state, step=int(next_state["step"]))
        restored = restore_orbax_checkpoint(ckpt_path, next_state)
        for a, b in zip(
            jax.tree_util.tree_leaves(next_state["params"]),
            jax.tree_util.tree_leaves(restored["params"]),
        ):
            assert float(jnp.max(jnp.abs(a - b))) == 0.0
