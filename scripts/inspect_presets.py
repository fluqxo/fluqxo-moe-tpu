#!/usr/bin/env python3
"""Inspect Fluqxo-MoE architecture presets: parameters, FLOPs/token, and KV cache."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fluqxo_moe.arch import PRESETS, estimate_model_stats


def _fmt_count(n: float) -> str:
    if n >= 1e12:
        return f"{n / 1e12:.2f}T"
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    return f"{n:.0f}"


def main() -> None:
    headers = [
        "Preset",
        "Total Params",
        "Active Params",
        "Active %",
        "Train FLOPs/tok",
        "KV @256K (BF16)",
        "KV @1M (BF16)",
        "KV Savings",
    ]
    rows = []
    for preset_name, cfg in PRESETS.items():
        s = estimate_model_stats(cfg)
        rows.append(
            [
                preset_name,
                _fmt_count(s["total_params"]),
                _fmt_count(s["active_params"]),
                f"{s['active_ratio_pct']:.1f}%",
                _fmt_count(s["train_flops_per_token"]),
                f"{s['kv_256k_gib']:.2f} GiB (vs {s['kv_256k_mha_gib']:.1f})",
                f"{s['kv_1m_gib']:.2f} GiB (vs {s['kv_1m_mha_gib']:.1f})",
                f"-{s['kv_256k_reduction_pct']:.1f}%",
            ]
        )

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    print("| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |")
    print(sep)
    for row in rows:
        print("| " + " | ".join(row[i].ljust(widths[i]) for i, _ in enumerate(headers)) + " |")


if __name__ == "__main__":
    main()
