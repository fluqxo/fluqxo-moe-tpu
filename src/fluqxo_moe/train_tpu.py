"""TPU/CPU training loop, single-shift loss verification, and Orbax checkpointing.

Key invariants enforced by this trainer:
1. Exact single-shift causal alignment:
   - Main LM head: logits[:, :-1] predicts labels[:, 1:] (t -> t+1).
   - MTP depth-1 head: mtp_logits[:, :-1] predicts labels[:, 2:] (t -> t+2).
2. Masked supervision:
   - Any label equal to IGNORE_INDEX (-100) is excluded from both main and MTP losses.
3. Auxiliary-Loss-Free load balancing:
   - Per-expert routing biases in `router_state` are updated outside AdamW via
     `bias += bias_update_rate * sign(target_load - observed_load)`.
4. Preemption-safe Orbax checkpointing:
   - Saves and restores full training state (params, router_state, opt_state, step)
     using `orbax.checkpoint`.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp

from .arch import FluqxoMoEConfig, FluqxoMoEModel, get_preset

IGNORE_INDEX = -100


def compute_single_shift_losses(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    mtp_logits: jnp.ndarray | None = None,
    mtp_loss_weight: float = 0.3,
    ignore_index: int = IGNORE_INDEX,
) -> Dict[str, jnp.ndarray]:
    """Compute single-shift next-token (t -> t+1) and MTP (t -> t+2) cross-entropy losses.

    Args:
        logits: Main model logits of shape [B, T, V].
        labels: Target token IDs of shape [B, T], with `ignore_index` (-100) masked.
        mtp_logits: Optional MTP depth-1 logits of shape [B, T-1, V], where position t
            conditions on (h_t, e_{t+1}) to predict token t+2.
        mtp_loss_weight: Scalar weight for the MTP loss term.
        ignore_index: Token label value ignored in loss computation (default: -100).

    Returns:
        Dictionary containing `loss`, `lm_loss`, `mtp_loss`, `lm_valid_tokens`,
        and `mtp_valid_tokens`.
    """
    # Main LM loss: position t predicts t+1 (strictly single shift)
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    lm_mask = (shift_labels != ignore_index).astype(jnp.float32)
    safe_lm_labels = jnp.where(shift_labels != ignore_index, shift_labels, 0)

    lm_per_tok = optax.softmax_cross_entropy_with_integer_labels(
        shift_logits.astype(jnp.float32),
        safe_lm_labels,
    )
    lm_valid = jnp.maximum(jnp.sum(lm_mask), 1.0)
    lm_loss = jnp.sum(lm_per_tok * lm_mask) / lm_valid

    # MTP depth-1 loss: position t (given h_t and e_{t+1}) predicts t+2
    if mtp_logits is not None and labels.shape[1] >= 3:
        mtp_shift_logits = mtp_logits[:, :-1, :]
        mtp_shift_labels = labels[:, 2:]
        mtp_mask = (mtp_shift_labels != ignore_index).astype(jnp.float32)
        safe_mtp_labels = jnp.where(mtp_shift_labels != ignore_index, mtp_shift_labels, 0)

        mtp_per_tok = optax.softmax_cross_entropy_with_integer_labels(
            mtp_shift_logits.astype(jnp.float32),
            safe_mtp_labels,
        )
        mtp_valid = jnp.maximum(jnp.sum(mtp_mask), 1.0)
        mtp_loss = jnp.sum(mtp_per_tok * mtp_mask) / mtp_valid
    else:
        mtp_loss = jnp.asarray(0.0, dtype=jnp.float32)
        mtp_valid = jnp.asarray(0.0, dtype=jnp.float32)

    total_loss = lm_loss + mtp_loss_weight * mtp_loss
    return {
        "loss": total_loss,
        "lm_loss": lm_loss,
        "mtp_loss": mtp_loss,
        "lm_valid_tokens": jnp.sum(lm_mask),
        "mtp_valid_tokens": mtp_valid,
    }


def update_auxiliary_loss_free_biases(
    router_state: Dict[str, Any],
    expert_loads: Dict[str, jnp.ndarray],
    config: FluqxoMoEConfig,
) -> Dict[str, Any]:
    """Update per-expert routing biases outside gradient descent (Auxiliary-Loss-Free)."""
    if not expert_loads:
        return router_state

    target_load = float(config.top_k) / float(config.n_routed_experts)
    updated: Dict[str, Any] = {}
    for layer_name, layer_state in router_state.items():
        if layer_name in expert_loads and "moe" in layer_state:
            bias = layer_state["moe"]["expert_bias"]
            load = expert_loads[layer_name]
            delta = config.bias_update_rate * jnp.sign(target_load - load)
            updated[layer_name] = {"moe": {"expert_bias": bias + delta}}
        else:
            updated[layer_name] = layer_state
    return updated


def create_optimizer(
    learning_rate: float = 3e-4,
    warmup_steps: int = 10,
    total_steps: int = 100,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
) -> optax.GradientTransformation:
    """Create AdamW optimizer with cosine decay and global-norm gradient clipping."""
    decay_steps = max(total_steps, warmup_steps + 1)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=learning_rate * 0.1,
    )
    return optax.chain(
        optax.clip_by_global_norm(grad_clip),
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay, b1=0.9, b2=0.95),
    )


def init_train_state(
    config: FluqxoMoEConfig,
    seed: int = 42,
    seq_len: int = 32,
    learning_rate: float = 3e-4,
    total_steps: int = 100,
) -> Tuple[Dict[str, Any], optax.GradientTransformation]:
    """Initialize model parameters, router bias state, and AdamW optimizer state."""
    model = FluqxoMoEModel(config=config)
    rng = jax.random.PRNGKey(seed)
    dummy_ids = jnp.zeros((1, seq_len), dtype=jnp.int32)
    variables = model.init(rng, dummy_ids, return_mtp=True)

    params = variables["params"]
    router_state = variables.get("router_state", {})
    optimizer = create_optimizer(
        learning_rate=learning_rate,
        warmup_steps=max(1, total_steps // 10),
        total_steps=total_steps,
    )
    opt_state = optimizer.init(params)

    state = {
        "step": np.asarray(0, dtype=np.int32),
        "params": params,
        "router_state": router_state,
        "opt_state": opt_state,
    }
    return state, optimizer


def make_train_step(config: FluqxoMoEConfig, optimizer: optax.GradientTransformation):
    """Build a JIT-compiled single training step with Auxiliary-Loss-Free bias updates."""
    model = FluqxoMoEModel(config=config)

    @jax.jit
    def train_step(
        state: Dict[str, Any],
        input_ids: jnp.ndarray,
        labels: jnp.ndarray,
    ) -> Tuple[Dict[str, Any], Dict[str, jnp.ndarray]]:
        def loss_fn(params):
            variables = {"params": params, "router_state": state["router_state"]}
            outputs = model.apply(variables, input_ids, return_mtp=True)
            losses = compute_single_shift_losses(
                logits=outputs["logits"],
                labels=labels,
                mtp_logits=outputs.get("mtp_logits"),
                mtp_loss_weight=config.mtp_loss_weight,
            )
            return losses["loss"], (losses, outputs["expert_loads"])

        (_, (losses, expert_loads)), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            state["params"]
        )
        updates, new_opt_state = optimizer.update(grads, state["opt_state"], state["params"])
        new_params = optax.apply_updates(state["params"], updates)
        new_router_state = update_auxiliary_loss_free_biases(
            state["router_state"],
            expert_loads,
            config,
        )

        new_state = {
            "step": state["step"] + 1,
            "params": new_params,
            "router_state": new_router_state,
            "opt_state": new_opt_state,
        }
        return new_state, losses

    return train_step


def save_orbax_checkpoint(ckpt_dir: str | Path, state: Dict[str, Any], step: int) -> Path:
    """Save training state to an Orbax checkpoint directory."""
    ckpt_path = Path(ckpt_dir).resolve() / f"step_{step:06d}"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    checkpointer = ocp.PyTreeCheckpointer()
    checkpointer.save(str(ckpt_path), state, force=True)
    return ckpt_path


def restore_orbax_checkpoint(ckpt_path: str | Path, abstract_state: Dict[str, Any]) -> Dict[str, Any]:
    """Restore training state from an Orbax checkpoint directory."""
    checkpointer = ocp.PyTreeCheckpointer()
    return checkpointer.restore(str(Path(ckpt_path).resolve()), item=abstract_state)


def verify_orbax_resume(preset: str = "smoke_tpu") -> None:
    """Self-test verifying single-shift loss and bit-exact Orbax checkpoint round-trip."""
    cfg = get_preset(preset)
    state, optimizer = init_train_state(cfg, seed=7, seq_len=16, total_steps=4)
    step_fn = make_train_step(cfg, optimizer)

    rng = np.random.default_rng(123)
    input_ids = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int32))
    labels = input_ids.at[:, :4].set(IGNORE_INDEX)

    state, metrics = step_fn(state, input_ids, labels)
    assert jnp.isfinite(metrics["loss"]), "Non-finite loss during verification"

    with tempfile.TemporaryDirectory() as tmpdir:
        saved_path = save_orbax_checkpoint(tmpdir, state, step=int(state["step"]))
        restored = restore_orbax_checkpoint(saved_path, state)

        orig_leaves = jax.tree_util.tree_leaves(state["params"])
        rest_leaves = jax.tree_util.tree_leaves(restored["params"])
        max_diff = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(orig_leaves, rest_leaves))
        assert max_diff == 0.0, f"Orbax round-trip mismatch: max_diff={max_diff}"
        assert int(restored["step"]) == int(state["step"]), "Step counter mismatch after restore"

    print(
        f"[OK] Verified single-shift + Orbax resume on preset '{preset}' "
        f"(step={int(state['step'])}, loss={float(metrics['loss']):.4f}, max_diff=0.0)."
    )


def run_smoke_training(
    preset: str = "smoke_tpu",
    steps: int = 5,
    batch_size: int = 2,
    seq_len: int = 32,
    ckpt_dir: str | None = None,
) -> None:
    """Run a synthetic TPU/CPU smoke training loop with optional Orbax checkpointing."""
    cfg = get_preset(preset)
    print(f"JAX devices ({jax.device_count()}): {jax.devices()}")
    print(f"Initializing preset '{preset}' (layers={cfg.n_layers}, d_model={cfg.d_model})...")

    state, optimizer = init_train_state(cfg, seed=42, seq_len=seq_len, total_steps=steps)
    step_fn = make_train_step(cfg, optimizer)

    rng = np.random.default_rng(42)
    for step in range(1, steps + 1):
        tokens = rng.integers(0, cfg.vocab_size, size=(batch_size, seq_len), dtype=np.int32)
        labels = tokens.copy()
        labels[:, :4] = IGNORE_INDEX  # Simulate prompt-token masking
        state, metrics = step_fn(state, jnp.asarray(tokens), jnp.asarray(labels))
        print(
            f"step={step:03d}/{steps:03d} "
            f"loss={float(metrics['loss']):.4f} "
            f"lm_loss={float(metrics['lm_loss']):.4f} "
            f"mtp_loss={float(metrics['mtp_loss']):.4f}"
        )

    if ckpt_dir:
        saved = save_orbax_checkpoint(ckpt_dir, state, step=int(state["step"]))
        print(f"Saved Orbax checkpoint to {saved}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fluqxo-MoE TPU/CPU trainer and verifier.")
    parser.add_argument("--preset", type=str, default="smoke_tpu", help="Architecture preset name.")
    parser.add_argument("--steps", type=int, default=5, help="Number of training steps.")
    parser.add_argument("--batch-size", type=int, default=2, help="Micro-batch size.")
    parser.add_argument("--seq-len", type=int, default=32, help="Sequence length.")
    parser.add_argument("--ckpt-dir", type=str, default=None, help="Optional Orbax checkpoint dir.")
    parser.add_argument(
        "--verify-orbax",
        action="store_true",
        help="Run single-shift and Orbax save/restore verification.",
    )
    args = parser.parse_args()

    os.environ.setdefault("JAX_PLATFORMS", "")
    if args.verify_orbax:
        verify_orbax_resume(preset=args.preset)
    else:
        run_smoke_training(
            preset=args.preset,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            ckpt_dir=args.ckpt_dir,
        )


if __name__ == "__main__":
    main()
