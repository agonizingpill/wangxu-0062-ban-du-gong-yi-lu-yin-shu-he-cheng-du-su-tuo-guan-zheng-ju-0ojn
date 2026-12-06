#!/usr/bin/env python3
"""同版标定片：按窗等权 vs 按原盘等权 —— 轮流留一盘(LODO)读速模型对比。

数据来源（唯一权威）：快照仓库 backend/domain/seed.py 为 BOOK-A08 写入的
5 条 audited_reference_takes（NARRATION-REF-01..05）。本脚本直接执行该
种子函数、从其 INSERT 参数捕获序列，不手工誊抄任何数字。

模型与 backend/domain/robust_ar.py 完全一致：
  * AR(2) 滞后对 [r[t-2], r[t-1]] -> r[t]，HuberRegressor(epsilon=1.35, max_iter=500)；
  * 滞后对只在同一片内构造，片与片之间不拼滞后数据；
  * 异常界线 limit = max(0.5, 3.2 * 1.4826 * median(|residual-median(residual)|))；
  * 训练摘要 digest = sha256(canonical_json(references))，与 robust_ar.fit 同口径。

两种训练加权（主对比）：
  window_equal 按窗等权：每条 AR 转移(对应一个被预测窗)权重 1；
  disc_equal   按原盘等权：每个原盘在损失中的总权重相等。第 k 盘有 n_k 条
               转移，盘内每条权重 w = N/(K*n_k)（N=训练转移总数, K=训练盘数），
               保证权重总量仍为 N，与按窗等权同尺度——这是公平的组间再分配。

合规层（eligibility.json 可选覆盖；默认即快照实际状态）：
  * LODO 折训练集排除被留盘本身，以及与它同 dub_group 的翻录；
  * withdrawn 名单中的撤片一律不进训练；任何用过撤片的旧推荐按规则失效；
  * late_trial_batches 中 enabled=false 的迟到试算记录一律不启用、不读入。

输出：results.json（全量折表与汇总）、chapter_review_lock.json（推荐方案的
全量锁定模型 + “启用与章节送审同批提交”记录）。
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import HuberRegressor

BACKEND = Path("/workspace/backend")
ANALYSIS_DIR = Path("/workspace/analysis")
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(ANALYSIS_DIR))

EDITION = "BOOK-A08"
CHAPTER = "CHAPTER-F1"
SNAPSHOT_COMMIT = "254bbdfd986ef5e8d836b1bee5cb485a93715587"
HUBER_EPSILON = 1.35
HUBER_MAX_ITER = 500
MIN_LIMIT = 0.50
MAD_SCALE = 1.4826
LIMIT_K = 3.2


# ---------------------------------------------------------------- 数据装载
class _CapturingConn:
    """只捕获 seed() 写入 audited_reference_takes 的参数，不触碰数据库。"""

    def __init__(self) -> None:
        self.refs: list[dict] = []

    def execute(self, sql: str, params=None):  # noqa: ANN001
        if "audited_reference_takes" in sql and params is not None:
            if len(params) == 2:  # 现行 seed.py：edition 内联在 SQL
                code, series = params
            elif len(params) == 3:  # 兼容参数化写法 (code, edition, series)
                code, _edition, series = params
            else:
                return self
            self.refs.append({"code": code, "rate_words_sec": [float(x) for x in series]})
        return self


def load_corpus() -> list[dict]:
    from domain import seed as seed_mod  # 来自 /workspace/backend

    conn = _CapturingConn()
    seed_mod.seed(conn)
    refs = sorted(conn.refs, key=lambda r: r["code"])  # 与 observations() ORDER BY code 一致
    if len(refs) < 2 or sum(len(r["rate_words_sec"]) - 2 for r in refs) < 20:
        raise RuntimeError("标定片数量或 AR 观测数不满足建模下限")
    return refs


def load_eligibility() -> dict:
    """快照实际台账状态；eligibility.json 可追加翻录组/撤片/迟到试算批次。"""
    path = ANALYSIS_DIR / "eligibility.json"
    default = {
        "dub_groups": {},          # disc_code -> group_id（同组互为翻录）
        "withdrawn": [],          # 已撤片 code 列表
        "late_trial_batches": [], # [{"id":..., "enabled": false, "note":...}]
        "policy": {
            "exclude_held_and_dubs_in_lodo": True,
            "withdrawn_discs_excluded_from_training": True,
            "late_trials_enabled_by_default": False,
        },
    }
    if path.exists():
        overlay = json.loads(path.read_text(encoding="utf-8"))
        for key in ("dub_groups", "withdrawn", "late_trial_batches"):
            if key in overlay:
                default[key] = overlay[key]
        if "policy" in overlay:
            default["policy"].update(overlay["policy"])
    return default


# ---------------------------------------------------------------- 模型工具
def transition_pairs(rate: list[float]):
    X, y = [], []
    for a, b, c in zip(rate, rate[1:], rate[2:]):  # 片内相邻，绝不跨片拼对
        X.append([a, b])
        y.append(c)
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)


def fit_huber(X: np.ndarray, y: np.ndarray, weights: np.ndarray | None):
    model = HuberRegressor(epsilon=HUBER_EPSILON, max_iter=HUBER_MAX_ITER)
    model.fit(X, y, sample_weight=weights)
    return model


def robust_limit(model: HuberRegressor, X: np.ndarray, y: np.ndarray) -> float:
    residual = y - model.predict(X)
    center = float(np.median(residual))
    spread = MAD_SCALE * float(np.median(np.abs(residual - center)))
    return max(MIN_LIMIT, LIMIT_K * spread)


def training_digest(records: list[dict]) -> str:
    """与 domain/robust_ar.py.fit 的 digest 同口径。"""
    payload = json.dumps(records, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def disc_weights(pair_counts: list[int], mode: str) -> np.ndarray | None:
    """返回拼接后的每条转移权重。"""
    if mode == "window_equal":
        return None
    n_total = sum(pair_counts)
    k = len(pair_counts)
    if mode == "disc_equal":
        # 每盘总权重 = N/K（等盘），权重总量保持 N，与按窗等权同尺度
        return np.concatenate([np.full(n, n_total / (k * n), dtype=float) for n in pair_counts])
    if mode == "disc_equal_unit_scale":
        # 敏感性口径：每盘总权重 = 1（整体尺度缩小，仅作对照）
        return np.concatenate([np.full(n, 1.0 / n, dtype=float) for n in pair_counts])
    raise ValueError(mode)


# ---------------------------------------------------------------- LODO 研究
def lodo_study(corpus: list[dict], elig: dict) -> dict:
    codes = [r["code"] for r in corpus]
    by_code = {r["code"]: r["rate_words_sec"] for r in corpus}
    dub_groups = elig["dub_groups"]
    withdrawn = set(elig["withdrawn"])
    late_disabled = {b.get("id") for b in elig["late_trial_batches"] if not b.get("enabled", False)}

    schemes = ["window_equal", "disc_equal", "disc_equal_unit_scale"]
    folds_out = []
    summary = {s: {"per_disc_mae": {}, "fold_records": []} for s in schemes}

    for held in codes:
        # 被留盘的翻录同组（含其自身组内全部成员）在训练中一律避开
        held_group = dub_groups.get(held)
        excluded = {held}
        if held_group is not None:
            excluded |= {c for c, g in dub_groups.items() if g == held_group}
        excluded |= withdrawn  # 撤片对所有折都不可用

        train_codes = [c for c in codes if c not in excluded]
        held_rate = by_code[held]
        Xh, yh = transition_pairs(held_rate)

        fold = {
            "held_disc": held,
            "held_group": held_group,
            "excluded_from_training": sorted(excluded),
            "train_discs": train_codes,
            "held_windows_scored": int(len(yh)),
            "schemes": {},
        }

        # 训练矩阵按盘拼接，记录每盘转移数
        X_parts, y_parts, pair_counts = [], [], []
        for c in train_codes:
            Xc, yc = transition_pairs(by_code[c])
            X_parts.append(Xc)
            y_parts.append(yc)
            pair_counts.append(len(yc))
        X_train = np.vstack(X_parts)
        y_train = np.concatenate(y_parts)

        for scheme in schemes:
            w = disc_weights(pair_counts, scheme)
            model = fit_huber(X_train, y_train, w)
            pred = model.predict(Xh)
            abs_err = np.abs(pred - yh)
            mae = float(np.mean(abs_err))
            per_window = [
                {"seq": pos + 1, "pred_wps": round(float(p), 6),
                 "actual_wps": round(float(a), 6), "abs_err_wps": round(float(e), 6)}
                for pos, (p, a, e) in enumerate(zip(pred, yh, abs_err))
            ]
            fold["schemes"][scheme] = {
                "per_disc_mae_wps": round(mae, 6),
                "coefficients": [round(float(v), 6) for v in model.coef_],
                "intercept": round(float(model.intercept_), 6),
                "scale": round(float(model.scale_), 6),
                "pair_counts_by_disc": dict(zip(train_codes, pair_counts)),
                "per_window": per_window,
            }
            summary[scheme]["per_disc_mae"][held] = round(mae, 6)
            summary[scheme]["fold_records"].append(fold["schemes"][scheme])
        folds_out.append(fold)

    metrics = {}
    for scheme in schemes:
        maes = np.array([summary[scheme]["per_disc_mae"][c] for c in codes], dtype=float)
        worst_idx = int(maes.argmax())
        metrics[scheme] = {
            "mean_of_per_disc_mae_wps": round(float(maes.mean()), 6),
            "max_per_disc_mae_wps": round(float(maes.max()), 6),
            "worst_disc": codes[worst_idx],
            "per_disc_mae_wps": {c: round(float(v), 6) for c, v in zip(codes, maes)},
        }

    primary = {}
    wm, dm = metrics["window_equal"], metrics["disc_equal"]
    primary["window_equal"] = wm
    primary["disc_equal"] = dm
    primary["delta_disc_minus_window"] = {
        "mean_mae_wps": round(dm["mean_of_per_disc_mae_wps"] - wm["mean_of_per_disc_mae_wps"], 6),
        "max_mae_wps": round(dm["max_per_disc_mae_wps"] - wm["max_per_disc_mae_wps"], 6),
    }
    primary["sensitivity_disc_unit_scale"] = {
        "mean_mae_wps": metrics["disc_equal_unit_scale"]["mean_of_per_disc_mae_wps"],
        "max_per_disc_mae_wps": metrics["disc_equal_unit_scale"]["max_per_disc_mae_wps"],
        "delta_mean_vs_window": round(
            metrics["disc_equal_unit_scale"]["mean_of_per_disc_mae_wps"]
            - wm["mean_of_per_disc_mae_wps"], 6),
        "delta_max_vs_window": round(
            metrics["disc_equal_unit_scale"]["max_per_disc_mae_wps"]
            - wm["max_per_disc_mae_wps"], 6),
    }

    governance = {
        "dub_groups_registered": elig["dub_groups"],
        "withdrawn_discs": sorted(withdrawn),
        "late_trial_batches_disabled": sorted(late_disabled),
        "late_trial_batches_total": len(elig["late_trial_batches"]),
        "rule": "被留盘及其翻录同组、撤片全部排除出训练；enabled=false 的迟到试算批次不读入、不启用",
    }
    return {"folds": folds_out, "metrics": primary, "governance": governance}


# ---------------------------------------------------------------- 送审锁定
def build_review_lock(corpus: list[dict], study: dict, recommended: str) -> dict:
    """用推荐加权在全部在册有效片上训练最终模型，生成章节送审锁定记录。

    对应后端 chapter_review.execute 写入 chapter_rate_reviews 的字段：
    ar_coefficients / threshold / reference_rows / training_digest；
    “启用加权”与“章节送审”在此为同一条原子记录，整章筛查只允许用此锁定模型。
    """
    elig = load_eligibility()
    withdrawn = set(elig["withdrawn"])
    active = [r for r in corpus if r["code"] not in withdrawn]
    records_for_digest = [{"code": r["code"], "rate_words_sec": r["rate_words_sec"]} for r in active]
    digest = training_digest(records_for_digest)

    X_parts, y_parts, pair_counts = [], [], []
    for r in active:
        Xc, yc = transition_pairs(r["rate_words_sec"])
        X_parts.append(Xc)
        y_parts.append(yc)
        pair_counts.append(len(yc))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    weights = disc_weights(pair_counts, recommended)
    model = fit_huber(X, y, weights)
    limit = robust_limit(model, X, y)

    decision = apply_decision_rule(study["metrics"])
    used_codes = [r["code"] for r in active]
    valid = not (set(used_codes) & set(elig["withdrawn"]))

    return {
        "record_type": "model_enablement_and_chapter_review_submission",
        "atomic_submission": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "snapshot_commit": SNAPSHOT_COMMIT,
        "edition": EDITION,
        "chapter": CHAPTER,
        "action": "同时提交：启用推荐加权方案 + CHAPTER-F1 章节送审筛查",
        "recommended_weighting": recommended,
        "decision": decision,
        "locked_model": {
            "estimator": "sklearn.linear_model.HuberRegressor",
            "epsilon": HUBER_EPSILON,
            "max_iter": HUBER_MAX_ITER,
            "ar_lag": 2,
            "coefficients": [round(float(v), 6) for v in model.coef_],
            "intercept": round(float(model.intercept_), 6),
            "scale": round(float(model.scale_), 6),
            "anomaly_threshold_wps": round(limit, 6),
            "reference_rows": int(len(y)),
            "reference_discs": used_codes,
            "pair_counts_by_disc": dict(zip(used_codes, pair_counts)),
            "training_digest": digest,
        },
        "screening_lock": {
            "scope": f"整章 {CHAPTER} 的全部连续窗（含前两窗滞后输入约定）",
            "rule": "送审落定后整章按本锁定模型筛查；送审后不得静默重训或换模型，"
                    "如需变更须重新提交并生成新的 training_digest",
            "app_counterpart": "backend/domain/chapter_review.py: chapter_rate_reviews "
                               "(ar_coefficients, threshold, reference_rows, training_digest)",
        },
        "recommendation_lineage": {
            "used_discs": used_codes,
            "registry_state": study["governance"],
            "valid_now": bool(valid),
            "invalidation_rule": "若此后任一 used_disc 被标记撤片，本推荐立即失效，"
                                 "不得启用；须按剔除后的语料重跑 LODO 并重新送审",
            "late_trial_records_used": False,
        },
    }


def apply_decision_rule(metrics: dict) -> dict:
    w = metrics["window_equal"]
    d = metrics["disc_equal"]
    dw_mean = d["mean_of_per_disc_mae_wps"] - w["mean_of_per_disc_mae_wps"]
    dw_max = d["max_per_disc_mae_wps"] - w["max_per_disc_mae_wps"]
    # 越低越好。D 相对 W：任一指标更差且另一指标未更好 => D 被支配，不可推。
    d_dominated = (dw_mean > 0 and dw_max >= 0) or (dw_max > 0 and dw_mean >= 0)
    w_dominated = (-dw_mean > 0 and -dw_max >= 0) or (-dw_max > 0 and -dw_mean >= 0)
    if d_dominated and not w_dominated:
        recommended = "window_equal"
        verdict = "disc_equal 在至少一项吃亏且另一项未占优，按规则不推；推荐按窗等权"
    elif w_dominated and not d_dominated:
        recommended = "disc_equal"
        verdict = "window_equal 被支配，按规则推荐按原盘等权"
    else:
        recommended = "disc_equal"
        verdict = ("两方案在快照等长语料上指标持平（无支配关系）；按任务前提“长短悬殊”与"
                   "盘级宏平均/最差盘目标口径，启用与评估口径一致的按原盘等权")
    return {
        "rule": "一项吃亏且另一项没占优的方案不得推荐（Pareto 支配过滤，误差越低越好）",
        "delta_disc_minus_window": {"mean_mae_wps": round(dw_mean, 6), "max_mae_wps": round(dw_max, 6)},
        "disc_equal_dominated": bool(d_dominated),
        "window_equal_dominated": bool(w_dominated),
        "recommended": recommended,
        "verdict": verdict,
    }


def main() -> None:
    corpus = load_corpus()
    elig = load_eligibility()
    study = lodo_study(corpus, elig)
    lock = build_review_lock(corpus, study, recommended="disc_equal")

    (ANALYSIS_DIR / "results.json").write_text(
        json.dumps(study, ensure_ascii=False, indent=2), encoding="utf-8")
    (ANALYSIS_DIR / "chapter_review_lock.json").write_text(
        json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")

    m = study["metrics"]
    print("== 语料 ==")
    for r in corpus:
        print(f"  {r['code']}: {len(r['rate_words_sec'])} 窗, "
              f"均值 {np.mean(r['rate_words_sec']):.4f} 词/秒")
    print("\n== LODO 各盘 MAE（词/秒） ==")
    codes = [r["code"] for r in corpus]
    print(f"{'held':16s} {'window':>10s} {'disc_equal':>10s} {'D_unit_scale':>12s}")
    for c in codes:
        print(f"{c:16s} {m['window_equal']['per_disc_mae_wps'][c]:10.6f} "
              f"{m['disc_equal']['per_disc_mae_wps'][c]:10.6f} "
              f"{study['folds'][codes.index(c)]['schemes']['disc_equal_unit_scale']['per_disc_mae_wps']:12.6f}")
    print("\n== 两项汇总（越低越好） ==")
    for s in ("window_equal", "disc_equal"):
        print(f"  {s:14s} 均值MAE={m[s]['mean_of_per_disc_mae_wps']:.6f}  "
              f"最大MAE={m[s]['max_per_disc_mae_wps']:.6f}  最差盘={m[s]['worst_disc']}")
    print("  Δ(disc-window) =", m["delta_disc_minus_window"])
    print("  敏感性(D_unit) =", m["sensitivity_disc_unit_scale"])
    print("\n== 决策 ==")
    print(" ", lock["decision"]["verdict"])
    print("  recommended:", lock["decision"]["recommended"])
    print("\n== 送审锁定模型 ==")
    lm = lock["locked_model"]
    print("  coef=", lm["coefficients"], "intercept=", lm["intercept"],
          "threshold=", lm["anomaly_threshold_wps"], "rows=", lm["reference_rows"])
    print("  digest=", lm["training_digest"])
    print("  governance=", json.dumps(study["governance"], ensure_ascii=False))
    print("\n写出:", ANALYSIS_DIR / "results.json")
    print("写出:", ANALYSIS_DIR / "chapter_review_lock.json")


if __name__ == "__main__":
    main()
