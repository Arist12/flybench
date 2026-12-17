#!/usr/bin/env python3
"""Render out/summary.json (from analyze.py) into a markdown report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fmt(x, spec="{:.3g}"):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, float)):
        return spec.format(x)
    return str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(HERE.parent / "out" / "summary.json"))
    ap.add_argument("--out", default=str(HERE.parent / "out" / "report.md"))
    a = ap.parse_args()
    s = json.loads(Path(a.summary).read_text())
    table = s["table"]
    lines = ["# FlyDSL live-kernel CI — backtest", ""]
    for key, rows in table.items():
        lines.append(f"## {key}")
        lines.append("")
        lines.append("| release | compile_ok | compile_s | calls | failed | worst | host_us | kernel_us | A/A % | vgpr | spills | instrs | llvm opt warnings |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for v, r in rows.items():
            lines.append(
                f"| {v} | {fmt(r.get('compile_ok'))} | {fmt(r.get('compile_s'), '{:.2f}')} | "
                f"{fmt(r.get('calls_checked'), '{:d}')} | {fmt(r.get('calls_failed'), '{:d}')} | "
                f"{fmt(r.get('worst'), '{:.3g}')} | {fmt(r.get('host_us_median'), '{:.1f}')} | "
                f"{fmt(r.get('kernel_us_a'), '{:.1f}')} | {fmt(r.get('kernel_us_aa_pct'), '{:.2f}')} | "
                f"{fmt(r.get('vgprs'))} | {fmt(r.get('spills'))} | {fmt(r.get('instrs'))} | "
                f"{len(r.get('llvm_option_warnings') or [])} |")
        lines.append("")
    lines.append("## Flags")
    lines.append("")
    for f in s.get("flags", []):
        if f.get("flagged"):
            lines.append(f"- **{f['regression']}** @ {f['version']} — {f['signal']}: {f['evidence']}")
    lines.append("")
    lines.append("## Thresholds")
    lines.append("")
    for k, v in (s.get("thresholds") or {}).items():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    Path(a.out).write_text("\n".join(lines))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
