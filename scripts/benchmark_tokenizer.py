#!/usr/bin/env python3
"""Reproducible tokenizer efficiency benchmark for PT-BR prose and software/CLI code.

Measures:
- bytes/token (UTF-8 bytes per token; higher indicates better compression)
- tokens/100 words (fertility proxy; lower indicates less fragmentation)

Uses clean, self-contained synthetic public-domain benchmark samples so results
are 100% reproducible without proprietary corpora or private evaluation data.
"""

from __future__ import annotations

import argparse
import re
from typing import Callable, Dict, List, Sequence

SAMPLES: Dict[str, List[str]] = {
    "pt_br_general": [
        (
            "A pesquisa aberta em modelos de linguagem eficientes exige transparência "
            "metodológica, reprodutibilidade computacional e avaliação rigorosa em "
            "português brasileiro, respeitando acentuação, morfologia verbal e "
            "construções sintáticas naturais do idioma."
        ),
        (
            "No planejamento de infraestrutura científica em nuvem, o equilíbrio entre "
            "largura de banda de memória, tamanho do cache de chaves e valores e custo "
            "por FLOP ativo determina a viabilidade de treinar arquiteturas esparsas "
            "com contexto longo."
        ),
        (
            "Quando uma equipe publica código sob licença Apache-2.0, qualquer "
            "pesquisador pode auditar o deslocamento de rótulos, reproduzir os "
            "experimentos em TPU e propor melhorias verificáveis."
        ),
    ],
    "code_and_cli": [
        (
            "def compute_checksum(path: Path) -> str:\n"
            "    h = hashlib.sha256()\n"
            "    with path.open('rb') as f:\n"
            "        for chunk in iter(lambda: f.read(65536), b''):\n"
            "            h.update(chunk)\n"
            "    return h.hexdigest()\n"
        ),
        (
            "pytest -q tests/test_single_shift.py && "
            "python3 scripts/inspect_presets.py | tee preset_report.md\n"
            "git status --short --branch && git diff --stat HEAD\n"
        ),
        (
            "SELECT region, COUNT(*) AS runs, AVG(loss) AS mean_loss\n"
            "FROM tpu_experiments\n"
            "WHERE status = 'completed' AND active_ratio <= 0.25\n"
            "GROUP BY region\n"
            "ORDER BY mean_loss ASC;\n"
        ),
    ],
}


def _word_count(text: str) -> int:
    return max(len(re.findall(r"\S+", text)), 1)


def _load_encoder(args: argparse.Namespace) -> tuple[str, Callable[[str], Sequence[int]]]:
    if args.spm_model:
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=args.spm_model)
        return f"sentencepiece:{args.spm_model}", lambda s: sp.encode(s, out_type=int)

    if args.hf_tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.hf_tokenizer)
        return f"hf:{args.hf_tokenizer}", lambda s: tok.encode(s, add_special_tokens=False)

    # Built-in clean UTF-8 byte baseline when no external tokenizer is supplied
    return "utf8-byte-baseline", lambda s: list(s.encode("utf-8"))


def evaluate_domain(
    texts: Sequence[str],
    encode_fn: Callable[[str], Sequence[int]],
) -> Dict[str, float]:
    total_bytes = 0
    total_words = 0
    total_tokens = 0
    for text in texts:
        total_bytes += len(text.encode("utf-8"))
        total_words += _word_count(text)
        total_tokens += len(encode_fn(text))

    bytes_per_token = total_bytes / max(total_tokens, 1)
    tokens_per_100_words = (total_tokens / max(total_words, 1)) * 100.0
    return {
        "total_bytes": float(total_bytes),
        "total_words": float(total_words),
        "total_tokens": float(total_tokens),
        "bytes_per_token": bytes_per_token,
        "tokens_per_100_words": tokens_per_100_words,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure bytes/token and tokens/100 words on clean PT-BR and code samples."
    )
    parser.add_argument("--spm-model", type=str, default=None, help="Path to SentencePiece .model file.")
    parser.add_argument("--hf-tokenizer", type=str, default=None, help="Hugging Face tokenizer repo ID.")
    args = parser.parse_args()

    label, encode_fn = _load_encoder(args)
    print(f"Tokenizer: {label}")
    print("| Domain | Bytes | Words | Tokens | Bytes/Token | Tokens/100 Words |")
    print("|---|---:|---:|---:|---:|---:|")

    all_texts: List[str] = []
    for domain, texts in SAMPLES.items():
        all_texts.extend(texts)
        m = evaluate_domain(texts, encode_fn)
        print(
            f"| {domain} | {int(m['total_bytes'])} | {int(m['total_words'])} | "
            f"{int(m['total_tokens'])} | {m['bytes_per_token']:.2f} | {m['tokens_per_100_words']:.1f} |"
        )

    overall = evaluate_domain(all_texts, encode_fn)
    print(
        f"| overall | {int(overall['total_bytes'])} | {int(overall['total_words'])} | "
        f"{int(overall['total_tokens'])} | {overall['bytes_per_token']:.2f} | "
        f"{overall['tokens_per_100_words']:.1f} |"
    )


if __name__ == "__main__":
    main()
