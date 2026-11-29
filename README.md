# Fluqxo-MoE-TPU

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/JAX%2FFlax-Cloud%20TPU-orange.svg)](https://jax.readthedocs.io/)

**Open-research Sparse Hybrid Mixture-of-Experts (MoE) in JAX/Flax for Google Cloud TPUs, focused on active-FLOP efficiency, Brazilian Portuguese (PT-BR), software engineering, and verifiable CLI reasoning.**

- **Organization:** [Fluqxo](https://fluqxo.com.br)
- **Hugging Face:** [https://huggingface.co/Fluqxo](https://huggingface.co/Fluqxo)
- **Contact:** [contato@fluqxo.com.br](mailto:contato@fluqxo.com.br)
- **License:** Apache-2.0

---

## 1. Research Overview

Fluqxo conducts open research on compute-efficient language models engineered specifically for **capability per active FLOP** on **Google Cloud TPUs**. Our technical focus spans three underserved intersections:

1. **High-Efficiency Brazilian Portuguese (PT-BR):** Reducing morphological fertility and token fragmentation on PT-BR technical and general text while preserving strong English and multilingual transfer.
2. **Software Engineering & Long-Context Code:** Scaling to 256K–1M context windows with minimal HBM KV-cache footprint for multi-file repository reasoning.
3. **Verifiable CLI & Tool-Use Reasoning:** Training and evaluating terminal agents with deterministic, execution-verified rewards rather than opaque preference proxies.

Core architectural pillars implemented in [`src/fluqxo_moe/arch.py`](src/fluqxo_moe/arch.py) (see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full details):

- **Fine-Grained MoE (~20% Active Parameters):** 64 routed SwiGLU experts + 2 always-active shared experts (with a dense warmup layer 0), activating `top_k=6` or `top_k=8` experts per token for ~5x parameter capacity per active FLOP.
- **3:1 Hybrid Multi-Head Latent Attention (MLA):** Low-rank KV compression across all layers, alternating 3 sliding-window MLA layers (`window=4096`) with 1 global full-context MLA layer — cutting BF16 KV cache by **>95% (98.0%–99.0%)** at 256K–1M context lengths.
- **Auxiliary-Loss-Free Load Balancing:** Per-expert routing biases maintained in `router_state` and updated outside AdamW (`bias += gamma * sign(target_load - observed_load)`), preventing auxiliary-loss gradient interference with next-token prediction.
- **Multi-Token Prediction (MTP, Depth 1):** Predicts token `t+2` conditioned on `(h_t, e_{t+1})` with shared output embeddings for denser training signal and native speculative decoding.

---

## 2. Architecture Presets

Run `python3 scripts/inspect_presets.py` to reproduce the exact parameter, FLOP, and KV-cache table below:

| Preset | Total Params | Active Params | Active % | Train FLOPs/tok | KV @256K (BF16) | KV @1M (BF16) | KV Savings vs. MHA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `smoke_tpu` | 6.78M | 4.12M | 60.8% | 18.44M | 0.05 GiB (vs 1.0) | 0.19 GiB (vs 4.0) | **-95.3%** |
| `pilot_1b_moe` | 1.29B | 263.17M | **20.4%** | 1.18B | 0.33 GiB (vs 16.0) | 1.26 GiB (vs 64.0) | **-98.0%** |
| `trc_cycle1_15b` | 15.11B | 3.16B | **20.9%** | 17.98B | 1.31 GiB (vs 128.0) | 5.06 GiB (vs 512.0) | **-99.0%** |
| `trc_cycle2_32b` | 31.91B | 6.15B | **19.3%** | 35.68B | 2.29 GiB (vs 160.0) | 8.85 GiB (vs 640.0) | **-98.6%** |

---

## 3. Prior Work: AKIE-350M Pilot & Empirical Motivation for Sparse MoE

Before scaling to Sparse Hybrid MoE, Fluqxo executed a transparent, end-to-end dense pilot (**AKIE-350M**, 366.8M parameters) to validate our tokenization, single-shift training invariants, and Cloud TPU execution pipeline:

- **Pre-Training & CPT:** 6.0B tokens of base pre-training followed by 3.51B tokens of continued pre-training (CPT).
- **TPU v5e Validation Run (Colab):** Completed a 730-step full-SFT verification run (BF16 compute, FP32 optimizer states, 4,096 context window, single-shift masked supervision) in ~31.4 minutes including validation and checkpoint verification.
- **Measured Convergence vs. Capacity Ceiling:**
  - Supervised validation cross-entropy improved monotonically from **4.1435 NLL (PPL 63.02)** at step 0 to **3.1399 NLL (PPL 23.10)** at step 730, confirming structural protocol convergence and pipeline portability on TPU.
  - At the same time, downstream probes documented a clear **sub-1B dense capacity ceiling**: reserved factual recall reached 34–35/300 while zero-shot coding (`HumanEval`: 0/164) and multi-constraint instruction/tool execution remained bounded by dense parameter capacity.
- **Why Sparse MoE on Cloud TPUs:** Scaling dense models to 15B–32B parameters is prohibitively expensive per token, whereas our 15.1B (`~3.16B` active) and 31.9B (`~6.15B` active) Sparse Hybrid MoE presets unlock 15B–32B knowledge capacity at 3B–6B active-compute cost, directly addressing the empirical bottleneck observed in AKIE-350M.

---

## 4. Quickstart Reproduction (3 Commands)

All verification and smoke runs work identically on **Cloud TPU** and **CPU**:

```bash
# 1. Install dependencies (for Cloud TPU, install jax[tpu] per official JAX TPU docs)
pip install -r requirements.txt

# 2. Verify exact single-shift (t -> t+1, MTP t -> t+2), -100 masking, and Orbax checkpoint resume
pytest -v tests/test_single_shift.py && PYTHONPATH=src python3 -m fluqxo_moe.train_tpu --preset smoke_tpu --verify-orbax

# 3. Run an end-to-end TPU/CPU smoke training loop and inspect all presets
PYTHONPATH=src python3 -m fluqxo_moe.train_tpu --preset smoke_tpu --steps 5 && python3 scripts/inspect_presets.py
```

### Additional Reproducible Utilities
- **Tokenizer efficiency benchmark (PT-BR & code):** `python3 scripts/benchmark_tokenizer.py` (supports `--spm-model` or `--hf-tokenizer`, with a clean UTF-8 byte baseline fallback).
- **Streaming open-data sharding to GCS/local:** `python3 scripts/stream_tokenize_gcs.py --dry-run --output-uri ./tmp_shards` (writes `uint16` shards + `manifest.json` with `xxh3_128` deduplication and SHA-256 checksums).

---

## 5. Repository Structure

```text
fluqxo-moe-tpu/
├── LICENSE                      # Apache License 2.0
├── README.md                    # Project overview, presets, prior work, and reproduction
├── CITATION.cff                 # Academic citation metadata
├── requirements.txt             # Python dependencies
├── src/fluqxo_moe/
│   ├── __init__.py
│   ├── arch.py                  # Sparse Hybrid MoE (3:1 MLA + Aux-Loss-Free + MTP) in JAX/Flax
│   └── train_tpu.py             # TPU/CPU trainer, single-shift loss, Orbax checkpointing/resume
├── scripts/
│   ├── inspect_presets.py       # Parameter, FLOP, and @256K/@1M KV-cache table
│   ├── benchmark_tokenizer.py   # Reproducible PT-BR & code tokenizer benchmark
│   └── stream_tokenize_gcs.py   # HF streaming -> xxhash dedup -> uint16 shards -> GCS manifest
├── tests/
│   └── test_single_shift.py     # Unit tests for single-shift, MTP t+2, -100 mask, Orbax resume
└── docs/
    ├── ARCHITECTURE.md          # Detailed architecture, 256K->1M scaling, modular Vision Tower
    └── DATA_MIX_PUBLIC.md       # 100% open pre-training data mix manifesto and licenses
```

---

## 6. Open-Research Commitment & Acknowledgments

- **Open Release:** All code, training recipes, tokenizer evaluation scripts, architecture presets, and resulting open-research checkpoints trained on public data are committed to open release under **Apache-2.0** on GitHub and [Hugging Face (`Fluqxo`)](https://huggingface.co/Fluqxo), accompanied by transparent technical reports.
- **Data Provenance:** Planned pre-training relies exclusively on license-verified open corpora documented in [`docs/DATA_MIX_PUBLIC.md`](docs/DATA_MIX_PUBLIC.md).
- **Google TPU Research Cloud (TRC):** This repository serves as the open technical foundation for Fluqxo's application to the **Google TPU Research Cloud (TRC)** program. If supported by TRC, all publications, model cards, and artifacts trained with TRC compute will explicitly acknowledge Cloud TPUs provided by Google's TPU Research Cloud (TRC).
