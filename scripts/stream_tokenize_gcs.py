#!/usr/bin/env python3
"""Streaming open-dataset tokenization pipeline: HF -> xxhash dedup -> uint16 shards -> GCS/local.

Writes fixed-size `uint16` token shards alongside a verifiable `manifest.json`
recording dataset provenance, license metadata, deduplication statistics, and
SHA-256 shard checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List

import numpy as np
import xxhash


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def _open_binary_writer(uri: str):
    if uri.startswith("gs://"):
        import fsspec

        return fsspec.open(uri, "wb")
    path = Path(uri)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("wb")


def _write_json(uri: str, payload: Dict[str, Any]) -> None:
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with _open_binary_writer(uri) as fh:
        fh.write(raw)


def _iter_source_documents(args: argparse.Namespace) -> Iterable[str]:
    if args.dry_run:
        yield from [
            "Open research in sparse Mixture-of-Experts models enables efficient TPU pre-training.",
            "A modelagem de linguagem em português brasileiro requer tokenização eficiente.",
            "Open research in sparse Mixture-of-Experts models enables efficient TPU pre-training.",
            "def add(a: int, b: int) -> int:\n    return a + b\n",
        ]
        return

    from datasets import load_dataset

    ds = load_dataset(
        args.dataset,
        args.subset,
        split=args.split,
        streaming=True,
    )
    for idx, row in enumerate(ds):
        if args.max_docs and idx >= args.max_docs:
            break
        text = row.get(args.text_field, "")
        if isinstance(text, str) and text.strip():
            yield text


def _load_tokenizer(args: argparse.Namespace) -> tuple[Callable[[str], List[int]], int]:
    if args.spm_model:
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=args.spm_model)
        return lambda s: sp.encode(s, out_type=int), int(sp.eos_id())

    # UTF-8 byte tokenizer fallback for dry-run / testing (fits cleanly in uint16)
    return lambda s: list(s.encode("utf-8")), 0


def flush_shard(
    output_prefix: str,
    shard_idx: int,
    tokens: List[int],
) -> Dict[str, Any]:
    arr = np.asarray(tokens, dtype=np.uint16)
    raw = arr.tobytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    shard_name = f"shard_{shard_idx:05d}.bin"
    shard_uri = f"{output_prefix.rstrip('/')}/{shard_name}"

    with _open_binary_writer(shard_uri) as fh:
        fh.write(raw)

    return {
        "shard": shard_name,
        "uri": shard_uri,
        "dtype": "uint16",
        "num_tokens": int(arr.size),
        "num_bytes": len(raw),
        "sha256": sha256,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream open HF dataset -> xxhash dedup -> uint16 shards + manifest.json."
    )
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu", help="HF dataset ID.")
    parser.add_argument("--subset", type=str, default=None, help="Optional HF dataset config/subset.")
    parser.add_argument("--split", type=str, default="train", help="Dataset split.")
    parser.add_argument("--text-field", type=str, default="text", help="Text column name.")
    parser.add_argument("--license", type=str, default="ODC-By-1.0", help="Declared dataset license.")
    parser.add_argument("--spm-model", type=str, default=None, help="SentencePiece .model path.")
    parser.add_argument("--shard-tokens", type=int, default=10_000_000, help="Tokens per uint16 shard.")
    parser.add_argument("--max-docs", type=int, default=0, help="Optional document cap (0 = unlimited).")
    parser.add_argument(
        "--output-uri",
        type=str,
        required=True,
        help="Destination directory or gs://bucket/prefix URI.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with built-in synthetic public samples (no network required).",
    )
    args = parser.parse_args()

    encode_fn, eos_id = _load_tokenizer(args)
    seen_hashes: set[str] = set()
    buffer: List[int] = []
    shards: List[Dict[str, Any]] = []

    docs_seen = 0
    docs_kept = 0
    docs_deduped = 0
    total_tokens = 0
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    for raw_text in _iter_source_documents(args):
        docs_seen += 1
        norm = _normalize_text(raw_text)
        digest = xxhash.xxh3_128_hexdigest(norm.encode("utf-8"))
        if digest in seen_hashes:
            docs_deduped += 1
            continue
        seen_hashes.add(digest)
        docs_kept += 1

        ids = encode_fn(raw_text)
        if any(tok < 0 or tok > 65535 for tok in ids):
            raise ValueError("Token ID exceeds uint16 range (0..65535).")
        buffer.extend(ids)
        buffer.append(eos_id)

        while len(buffer) >= args.shard_tokens:
            chunk = buffer[: args.shard_tokens]
            buffer = buffer[args.shard_tokens :]
            info = flush_shard(args.output_uri, len(shards), chunk)
            shards.append(info)
            total_tokens += info["num_tokens"]

    if buffer:
        info = flush_shard(args.output_uri, len(shards), buffer)
        shards.append(info)
        total_tokens += info["num_tokens"]

    manifest = {
        "schema_version": "1.0",
        "created_at_utc": started_at,
        "source": {
            "dataset": "synthetic_dry_run" if args.dry_run else args.dataset,
            "subset": args.subset,
            "split": args.split,
            "license": args.license,
        },
        "dedup": {
            "algorithm": "xxh3_128",
            "docs_seen": docs_seen,
            "docs_kept": docs_kept,
            "docs_deduped": docs_deduped,
        },
        "tokenization": {
            "dtype": "uint16",
            "eos_id": eos_id,
            "total_tokens": total_tokens,
            "num_shards": len(shards),
        },
        "shards": shards,
    }
    manifest_uri = f"{args.output_uri.rstrip('/')}/manifest.json"
    _write_json(manifest_uri, manifest)
    print(
        f"[OK] Wrote {len(shards)} shard(s), {total_tokens} tokens "
        f"(kept {docs_kept}/{docs_seen} docs, deduped {docs_deduped}) -> {manifest_uri}"
    )


if __name__ == "__main__":
    main()
