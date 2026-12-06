#!/usr/bin/env python3
"""受控长度失衡探针（机制验证，不是在册语料的正式结果）。

快照种子里 5 条标定片恰好都是 18 窗，按原盘等权与按窗等权在权重上完全等价。
任务前提强调真实标定片“长短悬殊”。本探针只对【同一批已注册序列】取不等长
前缀（保留各自真实节奏，不新造任何速率），孤立出“每盘窗数不同”这一变量，
观察两种加权在 LODO 下两项指标的差异方向与量级。

用法：python -I analysis/probe_length_imbalance.py
输出：analysis/length_imbalance_probe.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ANALYSIS_DIR = Path("/workspace/analysis")
sys.path.insert(0, str(ANALYSIS_DIR))

import run_study as rs  # noqa: E402

LENGTH_MAPS = {
    "snapshot_equal_18": [18, 18, 18, 18, 18],
    "mild_disparity": [18, 16, 14, 12, 10],
    "severe_disparity": [18, 15, 12, 9, 6],
    "one_long_dominant": [18, 10, 10, 10, 10],
    "two_long_dominant": [18, 18, 10, 10, 10],
}


def main() -> None:
    corpus = rs.load_corpus()
    elig = rs.load_eligibility()
    out = {"note": "对在册 5 条序列取不等长前缀的受控探针；速率数据全部来自 seed.py，未伪造。",
           "length_unit": "rate_windows_per_disc", "scenarios": {}}
    for name, lengths in LENGTH_MAPS.items():
        if len(lengths) != len(corpus):
            raise ValueError(name)
        truncated = [
            {"code": r["code"], "rate_words_sec": r["rate_words_sec"][:L]}
            for r, L in zip(corpus, lengths)
        ]
        study = rs.lodo_study(truncated, elig)
        w = study["metrics"]["window_equal"]
        d = study["metrics"]["disc_equal"]
        dd = study["metrics"]["delta_disc_minus_window"]
        out["scenarios"][name] = {
            "lengths": lengths,
            "window_equal": {
                "mean_of_per_disc_mae_wps": w["mean_of_per_disc_mae_wps"],
                "max_per_disc_mae_wps": w["max_per_disc_mae_wps"],
                "worst_disc": w["worst_disc"],
                "per_disc_mae_wps": w["per_disc_mae_wps"],
            },
            "disc_equal": {
                "mean_of_per_disc_mae_wps": d["mean_of_per_disc_mae_wps"],
                "max_per_disc_mae_wps": d["max_per_disc_mae_wps"],
                "worst_disc": d["worst_disc"],
                "per_disc_mae_wps": d["per_disc_mae_wps"],
            },
            "delta_disc_minus_window": {
                "mean_mae_wps": dd["mean_mae_wps"],
                "max_mae_wps": dd["max_mae_wps"],
            },
        }
    (ANALYSIS_DIR / "length_imbalance_probe.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'scenario':22s} {'Δmean(D-W)':>12s} {'Δmax(D-W)':>12s}")
    for name, s in out["scenarios"].items():
        dd = s["delta_disc_minus_window"]
        print(f"{name:22s} {dd['mean_mae_wps']:+12.6f} {dd['max_mae_wps']:+12.6f}")
    print("写出:", ANALYSIS_DIR / "length_imbalance_probe.json")


if __name__ == "__main__":
    main()
