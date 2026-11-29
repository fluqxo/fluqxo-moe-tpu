# Architecture Specification — Fluqxo Sparse Hybrid MoE

Fluqxo-MoE is a Sparse Hybrid Mixture-of-Experts Transformer designed natively in **JAX/Flax** for **Google Cloud TPUs** (v4 / v5e / v5p / v6e). The architecture optimizes **capability per active FLOP** and **long-context KV-cache efficiency** for Brazilian Portuguese (PT-BR), software engineering, and verifiable CLI reasoning.

---

## 1. Core Architectural Pillars

### 1.1 Fine-Grained MoE (~20% Active Parameters)
- **Dense Warmup Layer:** Layer 0 uses a standard dense SwiGLU FFN (`first_k_dense_replace=1`) to stabilize early token representations and gradient norms.
- **Fine-Grained Experts:** Subsequent layers combine **2 always-active shared experts** with **64 fine-grained routed SwiGLU experts**, activating `top_k=6` (`pilot_1b_moe`) or `top_k=8` (`trc_cycle1_15b`, `trc_cycle2_32b`) per token.
- **Target Sparsity:** ~19–21% active parameters per token, yielding ~5x higher parameter capacity per active FLOP than a dense Transformer of equal compute budget.
- **Static-Shape XLA Execution:** All routing tensors maintain static shapes for clean XLA compilation on TPU pods without host-device synchronization stalls.

### 1.2 3:1 Hybrid Multi-Head Latent Attention (MLA)
- **Low-Rank KV Compression:** Every attention layer compresses keys and values into a compact latent vector `c_KV` of dimension `kv_lora_rank` alongside a decoupled rotary key component of dimension `qk_rope_head_dim`.
- **3:1 Hybrid Schedule:** Three out of every four layers apply **sliding-window MLA** (`window=4096`), while every fourth layer (`(layer_idx + 1) % 4 == 0`) applies **global full-context MLA**.
- **KV Cache Savings (>95% at 256K–1M):** Combining low-rank MLA latents with the 3:1 sliding-to-global ratio cuts BF16 KV cache memory by **98.0%–99.0%** compared to standard Multi-Head Attention:
  - `trc_cycle1_15b` @ 256K: **1.31 GiB** (vs. 128.0 GiB MHA, **-99.0%**)
  - `trc_cycle1_15b` @ 1M: **5.06 GiB** (vs. 512.0 GiB MHA, **-99.0%**)
  - `trc_cycle2_32b` @ 256K: **2.29 GiB** (vs. 160.0 GiB MHA, **-98.6%**)
  - `trc_cycle2_32b` @ 1M: **8.85 GiB** (vs. 640.0 GiB MHA, **-98.6%**)

### 1.3 Auxiliary-Loss-Free Load Balancing
Traditional MoE auxiliary losses introduce a competing gradient term that degrades language modeling perplexity. Following the Auxiliary-Loss-Free paradigm:
- Each MoE layer maintains a non-differentiable per-expert bias vector `expert_bias` inside Flax's `router_state` collection.
- Routing uses sigmoid affinity scores plus `stop_gradient(expert_bias)` for top-k selection, while token combination weights are computed strictly from unbiased affinities.
- After each optimizer step, `expert_bias` is updated out-of-band:
  ```
  expert_bias <- expert_bias + gamma * sign(target_load - observed_load)
  ```
  preserving zero gradient interference with the primary cross-entropy loss.

### 1.4 Multi-Token Prediction (MTP, Depth 1)
- During training, an auxiliary MTP module fuses the normalized final hidden state `h_t` with the normalized embedding `e_{t+1}` and shares the output `lm_head` to predict token `t+2`.
- Exact alignment invariants (unit-tested in `tests/test_single_shift.py`):
  - Main LM head: `logits[:, :-1]` -> `labels[:, 1:]` (`t -> t+1`, single shift).
  - MTP depth-1 head: `mtp_logits[:, :-1]` -> `labels[:, 2:]` (`t -> t+2`).
  - Masked supervision: positions with `label == -100` are excluded from both losses and gradients.
- At inference time, the MTP head can be dropped for zero overhead or reused for single-step speculative decoding.

---

## 2. Long-Context Curriculum (4K -> 256K -> 1M)

1. **Stage 1 — Base Pre-Training (4K–8K):** High-throughput pre-training on packed `uint16` shards with `rope_theta = 1e6`.
2. **Stage 2 — Mid-Training Context Extension (32K -> 256K):** Continued pre-training on long-document code repositories, technical manuals, and books using YaRN / NTK-aware RoPE base scaling on global MLA layers.
3. **Stage 3 — Ultra-Long Extension (256K -> 1M, Cycle 2):** Targeted extension on `trc_cycle2_32b` leveraging the 8.85 GiB @ 1M KV footprint so a full 1M-token context fits comfortably in a single TPU chip's HBM during evaluation.

---

## 3. Modular Vision Tower Roadmap

To support multimodal technical workflows (diagrams, terminal screenshots, PDF documents) without compromising text-only pre-training efficiency:
- **Decoupled Backbone:** The text MoE backbone is trained and frozen/stabilized first under Apache-2.0.
- **Late-Fusion Vision Adapter:** A modular open-weight ViT/SigLIP-family vision encoder is attached via a lightweight 2-layer SwiGLU MLP projector that maps visual patch tokens into the text `d_model` embedding space.
- **Native Compatibility:** Visual tokens enter the same 3:1 Hybrid MLA attention stack and routed MoE layers without modifying the core JAX/Flax model graph.

---

## 4. Cloud TPU Execution & Fault Tolerance

- **Mixed Precision:** Master weights and AdamW optimizer moments in `float32`; activations and matrix multiplications in `bfloat16` (`float32` logits for numerical stability).
- **Checkpointing:** Preemption-safe `orbax-checkpoint` serialization storing `params`, `router_state` (expert biases), `opt_state`, and `step` counter for bit-exact resumption on preemptible TPU slices.
- **Sharding Plan:** Data Parallelism (DP) + FSDP over model weights + Expert Parallelism (EP) across TPU pod slices using JAX `NamedSharding` and `pjit`.
