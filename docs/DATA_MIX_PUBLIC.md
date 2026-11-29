# Public Pre-Training Data Mix Manifesto (TRC Open Research)

This document specifies the **100% open, license-verified data mixture** planned for Fluqxo-MoE pre-training and mid-training under the Google TPU Research Cloud (TRC) program.

No proprietary corpora, private evaluation holdouts, or unverified scraped archives are included in this pipeline. Every shard produced by `scripts/stream_tokenize_gcs.py` records its source dataset, license identifier, deduplication counts, and SHA-256 digest in `manifest.json`.

---

## 1. Target Pre-Training Mix

| Domain | Target Share | Planned Open Sources | License | Primary Purpose |
|---|---:|---|---|---|
| **Brazilian Portuguese (PT-BR) Web & Reference** | 25% | FineWeb-2 (`por_Latn`), Wikipedia PT, Wikimedia / Wikibooks PT, Domínio Público (BR) | ODC-By-1.0 / CC-BY-SA-4.0 / Public Domain | High-fluency PT-BR morphology, Brazilian technical/cultural grounding, reduced tokenizer fertility |
| **English & Multilingual Educational Web** | 30% | FineWeb-Edu, DCLM-Baseline (filtered), Wikipedia EN | ODC-By-1.0 / CC-BY-4.0 / CC-BY-SA-4.0 | Broad factual world knowledge, cross-lingual transfer, scientific prose |
| **Permissive Open-Source Code** | 25% | The Stack v2 (permissive subset: MIT, Apache-2.0, BSD-2/3-Clause), StarCoderData (permissive) | Permissive OSS (MIT / Apache-2.0 / BSD) | Software engineering, multi-file repositories, Python/JS/TS/Rust/C/Shell |
| **Mathematics & Formal Reasoning** | 12% | FineMath, OpenWebMath, Proof-Pile-2 (open subsets), Cosmopedia (STEM) | ODC-By-1.0 / Apache-2.0 / CC-BY-4.0 | Step-by-step symbolic reasoning, quantitative problem solving |
| **Verifiable CLI, Docs & Systems Manuals** | 8% | Linux `man-pages`, GNU Coreutils / Bash / Git docs, RFCs, open DevOps documentation | MIT / BSD / GFDL / IETF Trust | Grounded terminal syntax, flags, exit codes, and verifiable CLI reasoning |

---

## 2. Data Governance & Deduplication Pipeline

All pre-training shards are generated reproducibly via `scripts/stream_tokenize_gcs.py`:

1. **Streaming Ingestion:** Reads directly from public Hugging Face dataset repositories (`streaming=True`) without storing raw unverified dumps.
2. **Exact & Normalized Deduplication:** Computes 128-bit `xxh3_128` digests over whitespace-normalized UTF-8 text to remove exact duplicates before tokenization.
3. **Tokenization to `uint16` Shards:** Encodes documents with a 65,536-vocabulary PT-BR/code-optimized SentencePiece tokenizer (all IDs strictly in `[0, 65535]`), appending explicit EOS boundaries.
4. **Verifiable Manifest:** Emits a `manifest.json` per bucket prefix in Google Cloud Storage (`gs://...`) recording:
   - Source dataset ID, subset, split, and declared license
   - Document counts (`docs_seen`, `docs_kept`, `docs_deduped`)
   - Per-shard token count, byte length, and `SHA-256` checksum

---

## 3. Contamination Prevention

- Standard public benchmarks (e.g., HumanEval, MBPP, GSM8K, MMLU-PT) are explicitly excluded from training mixtures and checked via n-gram overlap filtering before mid-training.
- All post-training / verifiable CLI reward environments will use clean, sandboxed execution containers with deterministic unit-test verifiers.
