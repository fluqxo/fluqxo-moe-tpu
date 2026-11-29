"""Sparse Hybrid Mixture-of-Experts (MoE) architecture in JAX/Flax for Cloud TPUs.

Key architectural components:
- 3:1 Hybrid Multi-Head Latent Attention (MLA): low-rank KV compression across
  all layers, alternating 3 sliding-window MLA layers with 1 global full-context
  MLA layer for >95% KV cache reduction at 256K-1M context lengths.
- Fine-Grained MoE (~20% active parameters): shared experts + routed SwiGLU
  experts using static-shape JAX/XLA gather/scatter friendly computation.
- Auxiliary-Loss-Free load balancing: per-expert routing bias updated outside
  gradient descent via load-imbalance sign updates (zero interference with the
  primary cross-entropy objective).
- Multi-Token Prediction (MTP): depth-1 speculative/representation head
  predicting token t+2 from hidden state h_t and embedding e_{t+1}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class FluqxoMoEConfig:
    """Configuration for Fluqxo Sparse Hybrid MoE models."""

    name: str
    vocab_size: int = 65536
    d_model: int = 2560
    n_layers: int = 32
    first_k_dense_replace: int = 1
    n_heads: int = 32
    d_head: int = 128
    q_lora_rank: int = 512
    kv_lora_rank: int = 256
    qk_rope_head_dim: int = 64
    sliding_window: int = 4096
    hybrid_global_every: int = 4
    dense_ffn_dim: int = 6912
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    top_k: int = 8
    expert_ffn_dim: int = 896
    mtp_depth: int = 1
    mtp_loss_weight: float = 0.3
    max_seq_len: int = 262144
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = False
    bias_update_rate: float = 1e-3
    dtype: Any = jnp.bfloat16
    param_dtype: Any = jnp.float32

    def is_global_layer(self, layer_idx: int) -> bool:
        """Return True for global full-context MLA layers (3:1 hybrid ratio)."""
        return (layer_idx + 1) % self.hybrid_global_every == 0

    def is_moe_layer(self, layer_idx: int) -> bool:
        """Return True if layer uses Sparse Fine-Grained MoE instead of dense FFN."""
        return layer_idx >= self.first_k_dense_replace and self.n_routed_experts > 0


PRESETS: Dict[str, FluqxoMoEConfig] = {
    "smoke_tpu": FluqxoMoEConfig(
        name="smoke_tpu",
        vocab_size=4096,
        d_model=256,
        n_layers=4,
        first_k_dense_replace=1,
        n_heads=4,
        d_head=64,
        q_lora_rank=128,
        kv_lora_rank=64,
        qk_rope_head_dim=32,
        sliding_window=256,
        hybrid_global_every=4,
        dense_ffn_dim=512,
        n_routed_experts=8,
        n_shared_experts=1,
        top_k=2,
        expert_ffn_dim=192,
        mtp_depth=1,
        max_seq_len=1024,
        tie_embeddings=True,
        dtype=jnp.float32,
        param_dtype=jnp.float32,
    ),
    "pilot_1b_moe": FluqxoMoEConfig(
        name="pilot_1b_moe",
        vocab_size=65536,
        d_model=1024,
        n_layers=16,
        first_k_dense_replace=1,
        n_heads=16,
        d_head=64,
        q_lora_rank=256,
        kv_lora_rank=128,
        qk_rope_head_dim=32,
        sliding_window=4096,
        hybrid_global_every=4,
        dense_ffn_dim=2816,
        n_routed_experts=64,
        n_shared_experts=2,
        top_k=6,
        expert_ffn_dim=384,
        mtp_depth=1,
        max_seq_len=262144,
        tie_embeddings=True,
    ),
    "trc_cycle1_15b": FluqxoMoEConfig(
        name="trc_cycle1_15b",
        vocab_size=65536,
        d_model=2560,
        n_layers=32,
        first_k_dense_replace=1,
        n_heads=32,
        d_head=128,
        q_lora_rank=512,
        kv_lora_rank=256,
        qk_rope_head_dim=64,
        sliding_window=4096,
        hybrid_global_every=4,
        dense_ffn_dim=6912,
        n_routed_experts=64,
        n_shared_experts=2,
        top_k=8,
        expert_ffn_dim=896,
        mtp_depth=1,
        max_seq_len=262144,
        tie_embeddings=False,
    ),
    "trc_cycle2_32b": FluqxoMoEConfig(
        name="trc_cycle2_32b",
        vocab_size=65536,
        d_model=3072,
        n_layers=40,
        first_k_dense_replace=1,
        n_heads=32,
        d_head=128,
        q_lora_rank=768,
        kv_lora_rank=384,
        qk_rope_head_dim=64,
        sliding_window=4096,
        hybrid_global_every=4,
        dense_ffn_dim=8192,
        n_routed_experts=64,
        n_shared_experts=2,
        top_k=8,
        expert_ffn_dim=1280,
        mtp_depth=1,
        max_seq_len=1048576,
        tie_embeddings=False,
    ),
}


def get_preset(name: str) -> FluqxoMoEConfig:
    """Fetch a named architecture preset."""
    if name not in PRESETS:
        available = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown preset '{name}'. Available presets: {available}")
    return PRESETS[name]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    eps: float = 1e-6
    dtype: Any = jnp.bfloat16
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x_f32 = x.astype(jnp.float32)
        rms = jnp.sqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + self.eps)
        scale = self.param(
            "scale",
            nn.initializers.ones,
            (x.shape[-1],),
            self.param_dtype,
        )
        return (x_f32 / rms).astype(self.dtype) * scale.astype(self.dtype)


def _apply_rope(x: jnp.ndarray, theta: float = 1_000_000.0) -> jnp.ndarray:
    """Apply rotary positional embeddings to the last dimension of x [B, T, H, D]."""
    seq_len = x.shape[1]
    dim = x.shape[-1]
    half = dim // 2
    freqs = 1.0 / (theta ** (jnp.arange(0, half, dtype=jnp.float32) / half))
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    angles = jnp.einsum("t,d->td", positions, freqs)
    cos = jnp.cos(angles)[None, :, None, :].astype(x.dtype)
    sin = jnp.sin(angles)[None, :, None, :].astype(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    rotated = jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return rotated


class SwiGLUFFN(nn.Module):
    """Dense SwiGLU Feed-Forward Network."""

    d_model: int
    hidden_dim: int
    dtype: Any = jnp.bfloat16
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        gate = nn.Dense(
            self.hidden_dim,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            name="gate_proj",
        )(x)
        up = nn.Dense(
            self.hidden_dim,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            name="up_proj",
        )(x)
        hidden = nn.silu(gate) * up
        return nn.Dense(
            self.d_model,
            use_bias=False,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            name="down_proj",
        )(hidden)


class HybridMLAAttention(nn.Module):
    """Multi-Head Latent Attention (MLA) with optional sliding-window causal mask."""

    config: FluqxoMoEConfig
    is_global: bool

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        cfg = self.config
        batch, seq_len, _ = x.shape
        q_dim = cfg.d_head + cfg.qk_rope_head_dim

        # Low-rank query projection
        q_latent = nn.Dense(
            cfg.q_lora_rank,
            use_bias=False,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            name="q_a_proj",
        )(x)
        q_latent = RMSNorm(cfg.rms_norm_eps, cfg.dtype, cfg.param_dtype, name="q_a_norm")(q_latent)
        q_full = nn.Dense(
            cfg.n_heads * q_dim,
            use_bias=False,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            name="q_b_proj",
        )(q_latent)
        q_full = q_full.reshape(batch, seq_len, cfg.n_heads, q_dim)
        q_nope, q_rope = jnp.split(q_full, [cfg.d_head], axis=-1)
        q_rope = _apply_rope(q_rope, cfg.rope_theta)
        q = jnp.concatenate([q_nope, q_rope], axis=-1)

        # Low-rank compressed KV latent + decoupled RoPE key
        kv_with_rope = nn.Dense(
            cfg.kv_lora_rank + cfg.qk_rope_head_dim,
            use_bias=False,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            name="kv_a_proj_with_mqa",
        )(x)
        kv_latent, k_rope = jnp.split(kv_with_rope, [cfg.kv_lora_rank], axis=-1)
        kv_latent = RMSNorm(cfg.rms_norm_eps, cfg.dtype, cfg.param_dtype, name="kv_a_norm")(kv_latent)

        kv_up = nn.Dense(
            cfg.n_heads * (cfg.d_head * 2),
            use_bias=False,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            name="kv_b_proj",
        )(kv_latent)
        kv_up = kv_up.reshape(batch, seq_len, cfg.n_heads, cfg.d_head * 2)
        k_nope, v = jnp.split(kv_up, [cfg.d_head], axis=-1)

        k_rope = _apply_rope(k_rope[:, :, None, :], cfg.rope_theta)
        k_rope = jnp.broadcast_to(k_rope, (batch, seq_len, cfg.n_heads, cfg.qk_rope_head_dim))
        k = jnp.concatenate([k_nope, k_rope], axis=-1)

        scale = jnp.asarray(1.0 / (q_dim ** 0.5), dtype=jnp.float32)
        attn_logits = jnp.einsum("bthd,bshd->bhts", q.astype(jnp.float32), k.astype(jnp.float32)) * scale

        q_idx = jnp.arange(seq_len)[:, None]
        k_idx = jnp.arange(seq_len)[None, :]
        causal_mask = k_idx <= q_idx
        if not self.is_global:
            window_mask = (q_idx - k_idx) < cfg.sliding_window
            mask = causal_mask & window_mask
        else:
            mask = causal_mask

        attn_logits = jnp.where(mask[None, None, :, :], attn_logits, jnp.asarray(-1e9, dtype=jnp.float32))
        attn_weights = jax.nn.softmax(attn_logits, axis=-1).astype(cfg.dtype)
        context = jnp.einsum("bhts,bshd->bthd", attn_weights, v)
        context = context.reshape(batch, seq_len, cfg.n_heads * cfg.d_head)

        return nn.Dense(
            cfg.d_model,
            use_bias=False,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            name="o_proj",
        )(context)


class AuxiliaryLossFreeMoE(nn.Module):
    """Fine-Grained MoE with shared experts and Auxiliary-Loss-Free bias routing."""

    config: FluqxoMoEConfig

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        cfg = self.config
        batch, seq_len, d_model = x.shape
        n_tokens = batch * seq_len
        x_flat = x.reshape(n_tokens, d_model)

        # Router logits + non-differentiable load-balancing bias (stored in router_state)
        router_logits = nn.Dense(
            cfg.n_routed_experts,
            use_bias=False,
            dtype=jnp.float32,
            param_dtype=cfg.param_dtype,
            name="router",
        )(x_flat.astype(jnp.float32))

        expert_bias = self.variable(
            "router_state",
            "expert_bias",
            jnp.zeros,
            (cfg.n_routed_experts,),
            jnp.float32,
        )

        # Sigmoid affinity for DeepSeek-V3-style Auxiliary-Loss-Free routing
        scores = jax.nn.sigmoid(router_logits)
        biased_scores = scores + jax.lax.stop_gradient(expert_bias.value)[None, :]
        _, topk_idx = jax.lax.top_k(biased_scores, cfg.top_k)

        # Gather unbiased scores for top-k weighting and normalize
        topk_weights = jnp.take_along_axis(scores, topk_idx, axis=-1)
        topk_weights = topk_weights / (jnp.sum(topk_weights, axis=-1, keepdims=True) + 1e-9)
        topk_weights = topk_weights.astype(cfg.dtype)

        # Expert load fraction for out-of-band bias update
        one_hot_loads = jax.nn.one_hot(topk_idx, cfg.n_routed_experts, dtype=jnp.float32)
        expert_load = jnp.mean(jnp.sum(one_hot_loads, axis=1), axis=0)  # [E]

        # Expert parameter tensors [E, D, H] / [E, H, D]
        init_fn = nn.initializers.lecun_normal()
        w_gate = self.param(
            "w_gate",
            init_fn,
            (cfg.n_routed_experts, d_model, cfg.expert_ffn_dim),
            cfg.param_dtype,
        ).astype(cfg.dtype)
        w_up = self.param(
            "w_up",
            init_fn,
            (cfg.n_routed_experts, d_model, cfg.expert_ffn_dim),
            cfg.param_dtype,
        ).astype(cfg.dtype)
        w_down = self.param(
            "w_down",
            init_fn,
            (cfg.n_routed_experts, cfg.expert_ffn_dim, d_model),
            cfg.param_dtype,
        ).astype(cfg.dtype)

        # Static-shape sparse gather over top-k experts (XLA/TPU friendly)
        sel_gate = jnp.take(w_gate, topk_idx, axis=0)  # [N, K, D, H]
        sel_up = jnp.take(w_up, topk_idx, axis=0)      # [N, K, D, H]
        sel_down = jnp.take(w_down, topk_idx, axis=0)  # [N, K, H, D]

        gate_act = jnp.einsum("nd,nkdh->nkh", x_flat, sel_gate)
        up_act = jnp.einsum("nd,nkdh->nkh", x_flat, sel_up)
        expert_hidden = nn.silu(gate_act) * up_act
        expert_out = jnp.einsum("nkh,nkhd->nkd", expert_hidden, sel_down)
        routed_out = jnp.einsum("nk,nkd->nd", topk_weights, expert_out)

        # Always-active shared experts
        if cfg.n_shared_experts > 0:
            shared_out = SwiGLUFFN(
                d_model=d_model,
                hidden_dim=cfg.n_shared_experts * cfg.expert_ffn_dim,
                dtype=cfg.dtype,
                param_dtype=cfg.param_dtype,
                name="shared_experts",
            )(x_flat)
            out = routed_out + shared_out
        else:
            out = routed_out

        return out.reshape(batch, seq_len, d_model), expert_load


class TransformerBlock(nn.Module):
    """Single Sparse Hybrid MoE Transformer block."""

    config: FluqxoMoEConfig
    layer_idx: int

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        cfg = self.config
        h = RMSNorm(cfg.rms_norm_eps, cfg.dtype, cfg.param_dtype, name="attn_norm")(x)
        x = x + HybridMLAAttention(
            config=cfg,
            is_global=cfg.is_global_layer(self.layer_idx),
            name="mla_attn",
        )(h)

        h2 = RMSNorm(cfg.rms_norm_eps, cfg.dtype, cfg.param_dtype, name="ffn_norm")(x)
        if cfg.is_moe_layer(self.layer_idx):
            ffn_out, expert_load = AuxiliaryLossFreeMoE(config=cfg, name="moe")(h2)
        else:
            ffn_out = SwiGLUFFN(
                d_model=cfg.d_model,
                hidden_dim=cfg.dense_ffn_dim,
                dtype=cfg.dtype,
                param_dtype=cfg.param_dtype,
                name="dense_ffn",
            )(h2)
            expert_load = None
        return x + ffn_out, expert_load


class MTPModule(nn.Module):
    """Multi-Token Prediction (depth-1) module predicting t+2 from (h_t, e_{t+1})."""

    config: FluqxoMoEConfig

    @nn.compact
    def __call__(self, hidden_t: jnp.ndarray, embed_t1: jnp.ndarray) -> jnp.ndarray:
        cfg = self.config
        h_norm = RMSNorm(cfg.rms_norm_eps, cfg.dtype, cfg.param_dtype, name="mtp_h_norm")(hidden_t)
        e_norm = RMSNorm(cfg.rms_norm_eps, cfg.dtype, cfg.param_dtype, name="mtp_e_norm")(embed_t1)
        fused = jnp.concatenate([h_norm, e_norm], axis=-1)
        proj = nn.Dense(
            cfg.d_model,
            use_bias=False,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            name="mtp_proj",
        )(fused)
        out = proj + SwiGLUFFN(
            d_model=cfg.d_model,
            hidden_dim=cfg.dense_ffn_dim,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            name="mtp_ffn",
        )(RMSNorm(cfg.rms_norm_eps, cfg.dtype, cfg.param_dtype, name="mtp_ffn_norm")(proj))
        return RMSNorm(cfg.rms_norm_eps, cfg.dtype, cfg.param_dtype, name="mtp_out_norm")(out)


class FluqxoMoEModel(nn.Module):
    """Fluqxo Sparse Hybrid MoE causal language model with optional MTP head."""

    config: FluqxoMoEConfig

    @nn.compact
    def __call__(
        self,
        input_ids: jnp.ndarray,
        return_mtp: bool = True,
    ) -> Dict[str, Any]:
        cfg = self.config
        embed = nn.Embed(
            num_embeddings=cfg.vocab_size,
            features=cfg.d_model,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            name="embed_tokens",
        )
        token_embeds = embed(input_ids)
        x = token_embeds

        expert_loads: Dict[str, jnp.ndarray] = {}
        for idx in range(cfg.n_layers):
            x, load = TransformerBlock(config=cfg, layer_idx=idx, name=f"layer_{idx}")(x)
            if load is not None:
                expert_loads[f"layer_{idx}"] = load

        final_hidden = RMSNorm(cfg.rms_norm_eps, cfg.dtype, cfg.param_dtype, name="final_norm")(x)

        if cfg.tie_embeddings:
            lm_head_weight = embed.embedding.astype(cfg.dtype)
            logits = jnp.einsum("btd,vd->btv", final_hidden, lm_head_weight).astype(jnp.float32)
        else:
            lm_head = nn.Dense(
                cfg.vocab_size,
                use_bias=False,
                dtype=cfg.dtype,
                param_dtype=cfg.param_dtype,
                name="lm_head",
            )
            logits = lm_head(final_hidden).astype(jnp.float32)

        outputs: Dict[str, Any] = {
            "logits": logits,
            "expert_loads": expert_loads,
        }

        if return_mtp and cfg.mtp_depth >= 1 and input_ids.shape[1] >= 2:
            # Align hidden state at t with next-token embedding at t+1 to predict t+2
            mtp_hidden = MTPModule(config=cfg, name="mtp_head")(
                final_hidden[:, :-1, :],
                token_embeds[:, 1:, :],
            )
            if cfg.tie_embeddings:
                mtp_logits = jnp.einsum("btd,vd->btv", mtp_hidden, lm_head_weight).astype(jnp.float32)
            else:
                mtp_logits = lm_head(mtp_hidden).astype(jnp.float32)
            outputs["mtp_logits"] = mtp_logits

        return outputs


def compute_kv_cache_bytes(
    config: FluqxoMoEConfig,
    seq_len: int,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
) -> Dict[str, float]:
    """Compute Hybrid 3:1 MLA KV cache size vs. standard MHA baseline."""
    n_global = sum(1 for i in range(config.n_layers) if config.is_global_layer(i))
    n_sliding = config.n_layers - n_global

    latent_dim = config.kv_lora_rank + config.qk_rope_head_dim
    global_bytes = batch_size * n_global * seq_len * latent_dim * bytes_per_elem
    sliding_tokens = min(seq_len, config.sliding_window)
    sliding_bytes = batch_size * n_sliding * sliding_tokens * latent_dim * bytes_per_elem
    mla_hybrid_bytes = global_bytes + sliding_bytes

    # Standard MHA stores full K and V for all heads and all layers across seq_len
    mha_bytes = batch_size * config.n_layers * seq_len * (2 * config.n_heads * config.d_head) * bytes_per_elem
    reduction_pct = (1.0 - (mla_hybrid_bytes / mha_bytes)) * 100.0 if mha_bytes > 0 else 0.0

    return {
        "mla_hybrid_bytes": float(mla_hybrid_bytes),
        "mha_baseline_bytes": float(mha_bytes),
        "reduction_pct": float(reduction_pct),
    }


def estimate_model_stats(config: FluqxoMoEConfig) -> Dict[str, Any]:
    """Analytically compute total/active parameter counts, FLOPs/token, and KV cache."""
    embed_params = config.vocab_size * config.d_model
    lm_head_params = 0 if config.tie_embeddings else config.vocab_size * config.d_model

    # MLA attention params per layer
    q_dim = config.d_head + config.qk_rope_head_dim
    attn_params_per_layer = (
        config.d_model * config.q_lora_rank
        + config.q_lora_rank * (config.n_heads * q_dim)
        + config.d_model * (config.kv_lora_rank + config.qk_rope_head_dim)
        + config.kv_lora_rank * (config.n_heads * config.d_head * 2)
        + (config.n_heads * config.d_head) * config.d_model
        + config.q_lora_rank
        + config.kv_lora_rank
        + 2 * config.d_model  # attn_norm + ffn_norm
    )

    dense_ffn_params = 3 * config.d_model * config.dense_ffn_dim
    single_expert_params = 3 * config.d_model * config.expert_ffn_dim
    router_params = config.d_model * config.n_routed_experts

    n_moe_layers = sum(1 for i in range(config.n_layers) if config.is_moe_layer(i))
    n_dense_layers = config.n_layers - n_moe_layers

    total_moe_ffn = n_moe_layers * (
        router_params + (config.n_routed_experts + config.n_shared_experts) * single_expert_params
    )
    active_moe_ffn = n_moe_layers * (
        router_params + (config.top_k + config.n_shared_experts) * single_expert_params
    )

    mtp_params = 0
    if config.mtp_depth >= 1:
        mtp_params = (2 * config.d_model) * config.d_model + dense_ffn_params + 4 * config.d_model

    total_params = (
        embed_params
        + lm_head_params
        + config.n_layers * attn_params_per_layer
        + n_dense_layers * dense_ffn_params
        + total_moe_ffn
        + mtp_params
        + config.d_model
    )

    # Active params per token (forward/backward dense equivalent, excluding unrouted experts)
    active_params = (
        embed_params
        + lm_head_params
        + config.n_layers * attn_params_per_layer
        + n_dense_layers * dense_ffn_params
        + active_moe_ffn
        + mtp_params
        + config.d_model
    )

    # Approximate training FLOPs per token: 6 * active_non_embedding_params
    active_non_embed = active_params - embed_params
    train_flops_per_token = 6.0 * active_non_embed

    kv_256k = compute_kv_cache_bytes(config, seq_len=262_144)
    kv_1m = compute_kv_cache_bytes(config, seq_len=1_048_576)

    return {
        "name": config.name,
        "total_params": int(total_params),
        "active_params": int(active_params),
        "active_ratio_pct": (active_params / total_params) * 100.0,
        "train_flops_per_token": train_flops_per_token,
        "kv_256k_gib": kv_256k["mla_hybrid_bytes"] / (1024 ** 3),
        "kv_256k_mha_gib": kv_256k["mha_baseline_bytes"] / (1024 ** 3),
        "kv_256k_reduction_pct": kv_256k["reduction_pct"],
        "kv_1m_gib": kv_1m["mla_hybrid_bytes"] / (1024 ** 3),
        "kv_1m_mha_gib": kv_1m["mha_baseline_bytes"] / (1024 ** 3),
        "kv_1m_reduction_pct": kv_1m["reduction_pct"],
    }
