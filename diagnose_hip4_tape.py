"""一键诊断 HIP-4 24h 行情磁带与纸面日志：
1) 磁带健康度（场次、markPx 间隔、盘口推送间隔、recv_ts - exchange_ts 偏移、60s TWAP 采样质量）
2) 无偏概率校准（Student-t vs Normal vs Market Mid；按 tau_bucket 与 10 概率桶拆解）
3) 影子信号去重拆解（每场×每桶首次信号 + 每场首次信号按点差分桶）
4) 统一回放消融矩阵（复用 outcome_paper_export.run_unified_replay_backtest，对比 recv_ts vs ts、无 halt、点差上限与 tau 窗口）
"""

import argparse
import contextlib
import io
import json
import math
import sqlite3
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from outcome_hip4_engine import StrategyConfig, compute_twap_quality
from outcome_paper_export import (
    run_unified_replay_backtest,
    validate_replay_db,
)

TAU_ORDER = ["600s+", "300-600s", "180-300s", "60-180s", "0-60s"]


# ============================================================
# 1. 基础指标函数
# ============================================================

def calc_brier(probs: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probs - outcomes) ** 2)) if len(probs) else float("nan")


def calc_log_loss(probs: np.ndarray, outcomes: np.ndarray) -> float:
    if len(probs) == 0:
        return float("nan")
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(outcomes * np.log(p) + (1.0 - outcomes) * np.log(1.0 - p)))


def calc_ece(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= edges[i]) & (probs <= edges[i + 1] if i == n_bins - 1 else probs < edges[i + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(outcomes[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def parse_spread_grid(spec: str) -> List[Optional[float]]:
    items: List[Optional[float]] = []
    for raw in (spec or "").split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok in ("none", "null", "off"):
            items.append(None)
        else:
            items.append(float(tok))
    return items


# ============================================================
# 2. 模块 A：SQLite 磁带健康度与时间轴偏移体检
# ============================================================

def inspect_tape_health(db_path: str) -> dict:
    conn = sqlite3.connect(db_path)
    try:
        book_cols = {r[1] for r in conn.execute("PRAGMA table_info(book_snapshots)").fetchall()}
        m_df = pd.read_sql_query(
            "SELECT outcome_id, underlying, strike, expiry_ts, settled_twap, outcome_up "
            "FROM markets ORDER BY expiry_ts ASC",
            conn,
        )
        mark_df = pd.read_sql_query(
            "SELECT ts, underlying, mark_px FROM mark_ticks ORDER BY id ASC",
            conn,
        )
        sel_recv = "recv_ts" if "recv_ts" in book_cols else "NULL AS recv_ts"
        sel_exch = "exchange_ts" if "exchange_ts" in book_cols else "NULL AS exchange_ts"
        sel_src = "source" if "source" in book_cols else "'ws' AS source"
        book_df = pd.read_sql_query(
            f"SELECT outcome_id, ts, {sel_recv}, {sel_exch}, {sel_src} FROM book_snapshots ORDER BY outcome_id, id ASC",
            conn,
        )
    finally:
        conn.close()

    settled_m = m_df.dropna(subset=["outcome_up"]).copy()
    has_recv_values = bool(book_df["recv_ts"].notna().any()) if not book_df.empty else False

    ws_b = book_df[book_df["source"].fillna("ws").str.lower() == "ws"].copy()
    ws_dt = ws_b.groupby("outcome_id")["ts"].diff().dropna()
    clock_offset_ms = pd.Series(dtype=float)
    if not ws_b.empty and ws_b["recv_ts"].notna().any():
        ref_exch = ws_b["exchange_ts"].fillna(ws_b["ts"])
        clock_offset_ms = ((ws_b["recv_ts"] - ref_exch) * 1000.0).dropna()

    mark_dt = mark_df.groupby("underlying")["ts"].diff().dropna() if not mark_df.empty else pd.Series(dtype=float)

    twap_ticks, twap_gaps, pre_anchors = [], [], []
    if not settled_m.empty and not mark_df.empty:
        for u, m_sub in settled_m.groupby("underlying"):
            u_marks = mark_df[mark_df["underlying"] == u]
            ts_arr = u_marks["ts"].to_numpy(dtype=float)
            px_arr = u_marks["mark_px"].to_numpy(dtype=float)
            for _, row in m_sub.iterrows():
                exp_ts = float(row["expiry_ts"])
                lo = int(np.searchsorted(ts_arr, exp_ts - 120.0, side="left"))
                hi = int(np.searchsorted(ts_arr, exp_ts + 1.0, side="right"))
                ticks = list(zip(ts_arr[lo:hi], px_arr[lo:hi]))
                q = compute_twap_quality(ticks, exp_ts - 60.0, exp_ts)
                twap_ticks.append(int(q["twap_tick_count"]))
                if q["twap_max_gap_sec"] is not None:
                    twap_gaps.append(float(q["twap_max_gap_sec"]))
                pre_anchors.append(int(q["twap_has_pre_anchor"]))

    def _quantiles(series: pd.Series, digits: int = 3) -> dict:
        if series.empty:
            return {"count": 0}
        return {
            "count": int(len(series)),
            "min": round(float(series.min()), digits),
            "p50": round(float(series.median()), digits),
            "p90": round(float(series.quantile(0.90)), digits),
            "p95": round(float(series.quantile(0.95)), digits),
            "max": round(float(series.max()), digits),
        }

    return {
        "db_path": str(Path(db_path).resolve()),
        "markets_total": int(len(m_df)),
        "markets_settled": int(len(settled_m)),
        "outcome_up_count": int((settled_m["outcome_up"] == 1).sum()) if not settled_m.empty else 0,
        "outcome_down_count": int((settled_m["outcome_up"] == 0).sum()) if not settled_m.empty else 0,
        "mark_ticks_total": int(len(mark_df)),
        "book_snapshots_total": int(len(book_df)),
        "book_snapshots_by_source": {
            str(k): int(v) for k, v in book_df["source"].fillna("ws").value_counts().items()
        } if not book_df.empty else {},
        "has_recv_ts_column": ("recv_ts" in book_cols),
        "has_recv_ts_values": has_recv_values,
        "ws_recv_minus_exch_ms": _quantiles(clock_offset_ms, digits=1),
        "ws_book_cadence_sec": _quantiles(ws_dt, digits=3),
        "mark_tick_cadence_sec": _quantiles(mark_dt, digits=3),
        "twap_quality": {
            "markets_checked": len(twap_ticks),
            "tick_count_min": min(twap_ticks) if twap_ticks else None,
            "tick_count_mean": round(float(np.mean(twap_ticks)), 2) if twap_ticks else None,
            "max_gap_p50_sec": round(float(np.median(twap_gaps)), 2) if twap_gaps else None,
            "max_gap_max_sec": round(float(np.max(twap_gaps)), 2) if twap_gaps else None,
            "markets_gap_gt_3s": int(sum(1 for g in twap_gaps if g > 3.0)),
            "pre_anchor_rate_pct": round(float(np.mean(pre_anchors)) * 100.0, 2) if pre_anchors else None,
        },
    }


# ============================================================
# 3. 模块 B & C：无偏概率校准与影子信号分析
# ============================================================

def _load_outcomes_for_join(db_path: str, outcomes_csv: Optional[Path]) -> pd.DataFrame:
    if outcomes_csv is not None and outcomes_csv.exists():
        df = pd.read_csv(outcomes_csv, encoding="utf-8-sig")
        df["outcome_id"] = df["outcome_id"].astype(str)
        return df[["outcome_id", "outcome_up", "settled_twap"]].dropna(subset=["outcome_up"])
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(
            "SELECT outcome_id, outcome_up, settled_twap FROM markets WHERE outcome_up IS NOT NULL",
            conn,
        )
    finally:
        conn.close()
    df["outcome_id"] = df["outcome_id"].astype(str)
    return df


def analyze_decisions_and_calibration(
    db_path: str,
    decisions_csv: Path,
    outcomes_csv: Optional[Path],
    fee_rate: float = 0.0007,
) -> dict:
    dec = pd.read_csv(decisions_csv, encoding="utf-8-sig")
    out = _load_outcomes_for_join(db_path, outcomes_csv)
    dec["outcome_id"] = dec["outcome_id"].astype(str)
    merged = dec.merge(out, on="outcome_id", how="inner")

    if merged.empty:
        return {"error": "decisions.csv 与已结算场次无交集"}

    # --- B. 无偏校准（仅取 PERIODIC + TAU_BUCKET，避免信号选择偏差） ---
    unbiased = merged[merged["sample_trigger"].isin(["PERIODIC", "TAU_BUCKET"])].copy()
    for col in ("p_up", "p_up_normal", "up_bid", "up_ask", "outcome_up"):
        if col in unbiased.columns:
            unbiased[col] = pd.to_numeric(unbiased[col], errors="coerce")
    unbiased["mkt_mid"] = (unbiased["up_bid"] + unbiased["up_ask"]) / 2.0
    if "up_spread" in unbiased.columns:
        unbiased["up_spread"] = pd.to_numeric(unbiased["up_spread"], errors="coerce")
    else:
        unbiased["up_spread"] = unbiased["up_ask"] - unbiased["up_bid"]

    ub_valid = unbiased.dropna(subset=["p_up", "p_up_normal", "mkt_mid", "outcome_up"]).copy()
    overall_cal: Dict[str, dict] = {}
    if not ub_valid.empty:
        y_all = ub_valid["outcome_up"].to_numpy(dtype=float)
        for label, col in (("student_t", "p_up"), ("normal", "p_up_normal"), ("market_mid", "mkt_mid")):
            p_all = ub_valid[col].to_numpy(dtype=float)
            overall_cal[label] = {
                "brier": round(calc_brier(p_all, y_all), 5),
                "log_loss": round(calc_log_loss(p_all, y_all), 5),
                "ece": round(calc_ece(p_all, y_all), 5),
            }

    tau_cal_rows = []
    for tb in TAU_ORDER:
        sub = ub_valid[ub_valid["tau_bucket"] == tb]
        if sub.empty:
            continue
        y = sub["outcome_up"].to_numpy(dtype=float)
        bt = calc_brier(sub["p_up"].to_numpy(dtype=float), y)
        bn = calc_brier(sub["p_up_normal"].to_numpy(dtype=float), y)
        bm = calc_brier(sub["mkt_mid"].to_numpy(dtype=float), y)
        tau_cal_rows.append({
            "tau_bucket": tb,
            "n_rows": int(len(sub)),
            "n_markets": int(sub["outcome_id"].nunique()),
            "brier_student_t": round(bt, 5),
            "brier_normal": round(bn, 5),
            "brier_market_mid": round(bm, 5),
            "brier_diff_t_minus_mid": round(bt - bm, 5),
            "mean_spread": round(float(sub["up_spread"].mean()), 5),
            "median_spread": round(float(sub["up_spread"].median()), 5),
        })

    edges = np.linspace(0.0, 1.0, 11)
    cal_bin_rows = []
    for i in range(10):
        lo, hi = edges[i], edges[i + 1]
        mt = (ub_valid["p_up"] >= lo) & (ub_valid["p_up"] <= hi if i == 9 else ub_valid["p_up"] < hi)
        mm = (ub_valid["mkt_mid"] >= lo) & (ub_valid["mkt_mid"] <= hi if i == 9 else ub_valid["mkt_mid"] < hi)
        cal_bin_rows.append({
            "bin": f"[{lo:.1f},{hi:.1f}{']' if i == 9 else ')'}",
            "n_student_t": int(mt.sum()),
            "pred_student_t": round(float(ub_valid.loc[mt, "p_up"].mean()), 4) if mt.sum() else np.nan,
            "obs_student_t": round(float(ub_valid.loc[mt, "outcome_up"].mean()), 4) if mt.sum() else np.nan,
            "n_market_mid": int(mm.sum()),
            "pred_market_mid": round(float(ub_valid.loc[mm, "mkt_mid"].mean()), 4) if mm.sum() else np.nan,
            "obs_market_mid": round(float(ub_valid.loc[mm, "outcome_up"].mean()), 4) if mm.sum() else np.nan,
        })

    # --- C. 影子信号去重拆解 ---
    shadow_tau_rows = []
    shadow_spread_rows = []
    if "shadow_would_trade" in merged.columns:
        sh = merged[pd.to_numeric(merged["shadow_would_trade"], errors="coerce") == 1].sort_values(
            ["outcome_id", "ts_utc"]
        ).copy()
        for col in ("shadow_ask", "shadow_edge", "shadow_spread", "p_up", "outcome_up"):
            if col in sh.columns:
                sh[col] = pd.to_numeric(sh[col], errors="coerce")

        if not sh.empty:
            sh["won"] = np.where(
                ((sh["shadow_side"] == "UP") & (sh["outcome_up"] == 1))
                | ((sh["shadow_side"] == "DOWN") & (sh["outcome_up"] == 0)),
                1, 0,
            )
            sh["shadow_fair"] = np.where(sh["shadow_side"] == "UP", sh["p_up"], 1.0 - sh["p_up"])
            sh["unit_share_pnl"] = np.where(sh["won"] == 1, (1.0 - fee_rate) - sh["shadow_ask"], -sh["shadow_ask"])
            sh["roi_per_1usdc"] = np.where(sh["won"] == 1, (1.0 - fee_rate) / sh["shadow_ask"] - 1.0, -1.0)

            sh_by_tb = sh.groupby(["outcome_id", "tau_bucket"], as_index=False).first()
            for tb in TAU_ORDER:
                sub = sh_by_tb[sh_by_tb["tau_bucket"] == tb]
                if sub.empty:
                    continue
                shadow_tau_rows.append({
                    "tau_bucket": tb,
                    "n_markets": int(len(sub)),
                    "wins": int(sub["won"].sum()),
                    "win_rate_pct": round(float(sub["won"].mean()) * 100.0, 2),
                    "avg_fair_pct": round(float(sub["shadow_fair"].mean()) * 100.0, 2),
                    "avg_ask": round(float(sub["shadow_ask"].mean()), 4),
                    "avg_exp_edge": round(float(sub["shadow_edge"].mean()), 4),
                    "avg_real_edge": round(float(sub["unit_share_pnl"].mean()), 4),
                    "avg_spread": round(float(sub["shadow_spread"].mean()), 4),
                    "flat_25_pnl": round(float(sub["roi_per_1usdc"].sum()) * 25.0, 2),
                })

            sh_first_mkt = sh.groupby("outcome_id", as_index=False).first()
            sh_first_mkt["spread_bin"] = pd.cut(
                sh_first_mkt["shadow_spread"],
                bins=[-0.01, 0.025, 0.035, 0.05, 1.0],
                labels=["<=0.025", "0.025-0.035", "0.035-0.05", ">0.05"],
            )
            for sb, sub in sh_first_mkt.groupby("spread_bin", observed=False):
                if sub.empty:
                    continue
                shadow_spread_rows.append({
                    "spread_bin": str(sb),
                    "n_markets": int(len(sub)),
                    "wins": int(sub["won"].sum()),
                    "win_rate_pct": round(float(sub["won"].mean()) * 100.0, 2),
                    "avg_fair_pct": round(float(sub["shadow_fair"].mean()) * 100.0, 2),
                    "avg_ask": round(float(sub["shadow_ask"].mean()), 4),
                    "avg_real_edge": round(float(sub["unit_share_pnl"].mean()), 4),
                    "flat_25_pnl": round(float(sub["roi_per_1usdc"].sum()) * 25.0, 2),
                })

    return {
        "unbiased_sample_rows": int(len(ub_valid)),
        "unbiased_sample_markets": int(ub_valid["outcome_id"].nunique()) if not ub_valid.empty else 0,
        "overall_calibration": overall_cal,
        "calibration_by_tau": pd.DataFrame(tau_cal_rows),
        "calibration_bins": pd.DataFrame(cal_bin_rows),
        "shadow_by_tau": pd.DataFrame(shadow_tau_rows),
        "shadow_by_spread": pd.DataFrame(shadow_spread_rows),
    }


# ============================================================
# 4. 模块 D：复用统一回放引擎跑消融矩阵
# ============================================================

def run_replay_ablation(
    db_path: str,
    base_cfg: StrategyConfig,
    latency_ms: int,
    max_slippage: float,
    stale_book_ms: float,
    spread_grid: List[Optional[float]],
    book_time_basis: str = "auto",
    include_ts_comparison: bool = True,
) -> pd.DataFrame:
    specs: List[Tuple[str, StrategyConfig, str]] = [
        (f"Baseline (dd={base_cfg.daily_drawdown_limit:.0%}, {book_time_basis})", replace(base_cfg), book_time_basis),
    ]
    if include_ts_comparison and book_time_basis != "ts":
        specs.append((f"Legacy ts-basis (dd={base_cfg.daily_drawdown_limit:.0%}, ts)", replace(base_cfg), "ts"))

    no_halt_base = replace(base_cfg, daily_drawdown_limit=1.0)
    for sp in spread_grid:
        if sp is None:
            specs.append((f"No-Halt Full ({book_time_basis})", replace(no_halt_base, max_entry_spread=None), book_time_basis))
            if include_ts_comparison and book_time_basis != "ts":
                specs.append(("No-Halt Legacy ts-basis (ts)", replace(no_halt_base, max_entry_spread=None), "ts"))
        else:
            specs.append((f"No-Halt Spread<={sp:g}", replace(no_halt_base, max_entry_spread=sp), book_time_basis))

    specs.extend([
        ("No-Halt Only Early (tau>=600s)", replace(no_halt_base, min_tau_sec=600.0, max_tau_sec=870.0), book_time_basis),
        ("No-Halt Only tau<=600s", replace(no_halt_base, min_tau_sec=8.0, max_tau_sec=600.0), book_time_basis),
        ("No-Halt Only tau<=300s", replace(no_halt_base, min_tau_sec=8.0, max_tau_sec=300.0), book_time_basis),
        ("No-Halt Fee Stress (1.0%)", replace(no_halt_base, settlement_fee_rate=0.01), book_time_basis),
    ])

    rows = []
    with tempfile.TemporaryDirectory(prefix="hip4_ablation_") as tmpdir:
        for idx, (label, cfg_i, basis_i) in enumerate(specs):
            sub_dir = Path(tmpdir) / f"s_{idx:02d}"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ok, summary = run_unified_replay_backtest(
                    db_path=db_path,
                    cfg=cfg_i,
                    latency_ms=latency_ms,
                    max_slippage=max_slippage,
                    stale_book_ms=stale_book_ms,
                    decision_sample_sec=30.0,
                    near_edge_margin=0.015,
                    out_dir_arg=str(sub_dir),
                    out_root_arg="",
                    subdir_by_run_id=False,
                    book_time_basis=basis_i,
                )
            if not ok or summary is None:
                continue

            trades_path = sub_dir / "bt_trades.csv"
            tdf = pd.read_csv(trades_path, encoding="utf-8-sig") if trades_path.exists() else pd.DataFrame()
            if not tdf.empty:
                pnls = pd.to_numeric(tdf["pnl_usdc"], errors="coerce").dropna()
                costs = pd.to_numeric(tdf["cost_usdc"], errors="coerce").dropna()
                gw = float(pnls[pnls > 0].sum())
                gl = float(abs(pnls[pnls < 0].sum()))
                pf = gw / gl if gl > 0 else float("inf")
                std = float(pnls.std(ddof=1)) if len(pnls) > 1 else 0.0
                sharpe = (float(pnls.mean()) / std * math.sqrt(len(pnls))) if std > 1e-9 else 0.0
                tot_cost = float(costs.sum())
                roi_cost = (float(pnls.sum()) / tot_cost * 100.0) if tot_cost > 0 else 0.0
            else:
                pf, sharpe, tot_cost, roi_cost = float("nan"), 0.0, 0.0, 0.0

            rows.append({
                "scenario": label,
                "basis_used": summary["exec_params"].get("book_time_basis_used", basis_i),
                "n_trades": int(summary["settled_trades"]),
                "win_rate_pct": float(summary["win_rate_pct"]),
                "net_pnl_usdc": round(float(summary["final_equity"]) - float(summary["initial_equity"]), 4),
                "total_cost_usdc": round(tot_cost, 2),
                "roi_on_cost_pct": round(roi_cost, 2),
                "profit_factor": round(pf, 3) if not math.isnan(pf) else np.nan,
                "sample_sharpe": round(sharpe, 3),
                "reserved_mdd_pct": float(summary["max_drawdown_pct"]),
                "shadow_mdd_pct": float(summary["shadow_max_drawdown_pct"]),
                "halted": bool(summary["halted_by_drawdown"]),
                "rej_slip": int(summary["order_status_breakdown"].get("REJECTED:SLIPPAGE_EXCEEDED", 0)),
            })

    return pd.DataFrame(rows)


# ============================================================
# 5. 可选可视化导出
# ============================================================

def render_diagnostic_charts(out_dir: Path, cal_res: Optional[dict], abl_df: pd.DataFrame):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[Diag] 跳过绘图 (matplotlib 不可用: {exc})")
        return

    if cal_res and isinstance(cal_res.get("calibration_by_tau"), pd.DataFrame) and not cal_res["calibration_by_tau"].empty:
        tau_df = cal_res["calibration_by_tau"]
        bins_df = cal_res["calibration_bins"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=140)

        ax1.plot([0, 1], [0, 1], ls="--", color="#666", lw=1.1, label="Perfect (y=x)")
        vt = bins_df.dropna(subset=["pred_student_t", "obs_student_t"])
        vm = bins_df.dropna(subset=["pred_market_mid", "obs_market_mid"])
        ov = cal_res.get("overall_calibration", {})
        t_lbl = f"Student-t (Brier={ov.get('student_t', {}).get('brier', 'nan')})"
        m_lbl = f"Market Mid (Brier={ov.get('market_mid', {}).get('brier', 'nan')})"
        ax1.plot(vt["pred_student_t"], vt["obs_student_t"], marker="o", lw=2.0, color="#1a73e8", label=t_lbl)
        ax1.plot(vm["pred_market_mid"], vm["obs_market_mid"], marker="s", lw=1.6, ls=":", color="#ea4335", label=m_lbl)
        ax1.set_title("Unbiased Calibration (PERIODIC + TAU_BUCKET)", fontweight="bold")
        ax1.set_xlabel("Predicted UP Probability")
        ax1.set_ylabel("Observed UP Rate")
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.grid(alpha=0.25)
        ax1.legend(loc="upper left", fontsize=8.5)

        xp = np.arange(len(tau_df))
        ax2_r = ax2.twinx()
        brier_adv = (-tau_df["brier_diff_t_minus_mid"]) * 1000.0
        mean_sp = tau_df["mean_spread"] * 100.0
        ax2.bar(xp - 0.18, brier_adv, width=0.35, color="#34a853", alpha=0.85, label="Model Brier Adv vs Mid (x1e-3)")
        ax2_r.bar(xp + 0.18, mean_sp, width=0.35, color="#fbbc04", alpha=0.85, label="Mean Spread (%)")
        ax2.set_xticks(xp)
        ax2.set_xticklabels(tau_df["tau_bucket"])
        ax2.set_ylabel("Brier Advantage (x 0.001)", color="#1e8e3e")
        ax2_r.set_ylabel("Mean Spread (%)", color="#b06000")
        ax2.set_title("Pricing Advantage vs Spread Across Tau", fontweight="bold")
        ax2.grid(axis="y", alpha=0.25)
        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2_r.get_legend_handles_labels()
        ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)

        fig.tight_layout()
        fig.savefig(out_dir / "diag_calibration.png", dpi=140)
        plt.close(fig)

    if not abl_df.empty:
        fig, ax = plt.subplots(figsize=(11, max(4.2, 0.45 * len(abl_df))), dpi=140)
        y_pos = np.arange(len(abl_df))
        pnls = abl_df["net_pnl_usdc"].to_numpy(dtype=float)
        colors = ["#34a853" if v >= 0 else "#ea4335" for v in pnls]
        ax.barh(y_pos, pnls, color=colors, alpha=0.85)
        ax.axvline(0.0, color="#333", lw=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(abl_df["scenario"], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Net PnL (USDC)")
        ax.set_title("HIP-4 Tape Replay Ablation Matrix", fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        for i, (v, n_t, wr) in enumerate(zip(pnls, abl_df["n_trades"], abl_df["win_rate_pct"])):
            ax.text(
                v + (3.0 if v >= 0 else -3.0),
                i,
                f"{v:+.1f} (n={n_t}, {wr:.1f}%)",
                va="center",
                ha="left" if v >= 0 else "right",
                fontsize=8,
            )
        fig.tight_layout()
        fig.savefig(out_dir / "diag_ablation.png", dpi=140)
        plt.close(fig)


# ============================================================
# 6. 主入口
# ============================================================

def run_diagnosis(
    db_path: str,
    out_dir: str,
    decisions_path: str = "",
    outcomes_path: str = "",
    book_time_basis: str = "auto",
    latency_ms: int = 300,
    max_slippage: float = 0.008,
    stale_book_ms: float = 5000.0,
    settlement_fee: float = 0.0007,
    equity: float = 1000.0,
    spread_grid_spec: str = "none,0.04,0.03,0.025",
    make_plots: bool = True,
) -> dict:
    conn, _ = validate_replay_db(db_path)
    if conn is None:
        raise ValueError(f"无效或未结算的磁带数据库: {db_path}")
    conn.close()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    db_dir = Path(db_path).resolve().parent

    dec_file = Path(decisions_path) if decisions_path else (db_dir / "decisions.csv")
    out_file = Path(outcomes_path) if outcomes_path else (db_dir / "market_outcomes.csv")

    health = inspect_tape_health(db_path)
    with open(out_path / "tape_health.json", "w", encoding="utf-8") as f:
        json.dump(health, f, ensure_ascii=False, indent=2)

    cal_res = None
    if dec_file.exists():
        cal_res = analyze_decisions_and_calibration(
            db_path,
            dec_file,
            out_file if out_file.exists() else None,
            fee_rate=settlement_fee,
        )
        for key, fname in (
            ("calibration_by_tau", "calibration_by_tau.csv"),
            ("calibration_bins", "calibration_bins.csv"),
            ("shadow_by_tau", "shadow_by_tau.csv"),
            ("shadow_by_spread", "shadow_by_spread.csv"),
        ):
            df_item = cal_res.get(key)
            if isinstance(df_item, pd.DataFrame) and not df_item.empty:
                df_item.to_csv(out_path / fname, index=False, encoding="utf-8-sig")

    base_cfg = StrategyConfig(initial_equity=equity, settlement_fee_rate=settlement_fee)
    spread_grid = parse_spread_grid(spread_grid_spec)
    abl_df = run_replay_ablation(
        db_path=db_path,
        base_cfg=base_cfg,
        latency_ms=latency_ms,
        max_slippage=max_slippage,
        stale_book_ms=stale_book_ms,
        spread_grid=spread_grid,
        book_time_basis=book_time_basis,
        include_ts_comparison=bool(health["has_recv_ts_values"]),
    )
    if not abl_df.empty:
        abl_df.to_csv(out_path / "ablation_matrix.csv", index=False, encoding="utf-8-sig")

    if make_plots:
        render_diagnostic_charts(out_path, cal_res, abl_df)

    summary = {
        "tape_health": health,
        "calibration_summary": {
            "unbiased_sample_rows": cal_res.get("unbiased_sample_rows", 0),
            "unbiased_sample_markets": cal_res.get("unbiased_sample_markets", 0),
            "overall_calibration": cal_res.get("overall_calibration", {}),
        } if cal_res else None,
        "ablation_rows": abl_df.to_dict(orient="records") if not abl_df.empty else [],
        "output_dir": str(out_path.resolve()),
    }
    with open(out_path / "diag_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n================ HIP-4 24h 磁带一键诊断报告 ================")
    print(
        f"磁带规模: {health['markets_settled']}/{health['markets_total']} 已结算场次 | "
        f"markTicks={health['mark_ticks_total']} | bookSnapshots={health['book_snapshots_total']}"
    )
    off = health["ws_recv_minus_exch_ms"]
    cad = health["ws_book_cadence_sec"]
    tq = health["twap_quality"]
    if off.get("count"):
        print(
            f"时间轴偏移 (recv_ts - exchange_ts): p50={off['p50']}ms, p95={off['p95']}ms, max={off['max']}ms | "
            f"WS盘口间隔 p50={cad.get('p50')}s"
        )
    print(
        f"60s TWAP 质量: 最小tick={tq['tick_count_min']}, 均tick={tq['tick_count_mean']}, "
        f"最大断档={tq['max_gap_max_sec']}s (>3s场次={tq['markets_gap_gt_3s']})"
    )
    if cal_res and cal_res.get("overall_calibration"):
        print(
            f"\n--- 无偏概率校准 (n={cal_res['unbiased_sample_rows']} 抽样 / {cal_res['unbiased_sample_markets']} 场) ---"
        )
        for k, v in cal_res["overall_calibration"].items():
            print(f"  {k:12s} | Brier={v['brier']:.5f} | LogLoss={v['log_loss']:.5f} | ECE={v['ece']:.5f}")
        if not cal_res["calibration_by_tau"].empty:
            print(cal_res["calibration_by_tau"].to_string(index=False))
        if not cal_res["shadow_by_tau"].empty:
            print("\n--- 去重影子信号 (按 tau 桶首次) ---")
            print(cal_res["shadow_by_tau"].to_string(index=False))
    if not abl_df.empty:
        print("\n--- 统一回放消融矩阵 ---")
        print(abl_df.to_string(index=False))
    print(f"\n[Diag] 全部报告已输出至: {out_path.resolve()}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="HIP-4 磁带健康度、无偏校准与统一回放消融一键诊断脚本")
    parser.add_argument("--db", required=True, help="SQLite 行情磁带路径")
    parser.add_argument("--decisions", default="", help="可选 decisions.csv 路径（默认自动查 --db 同目录）")
    parser.add_argument("--outcomes", default="", help="可选 market_outcomes.csv 路径（默认自动查 --db 同目录）")
    parser.add_argument("--out-dir", default="diag_reports", help="诊断报告与图表输出目录")
    parser.add_argument("--book-time-basis", choices=["auto", "recv_ts", "ts"], default="auto")
    parser.add_argument("--latency-ms", type=int, default=300)
    parser.add_argument("--max-slippage", type=float, default=0.008)
    parser.add_argument("--stale-book-ms", type=float, default=5000.0)
    parser.add_argument("--settlement-fee", type=float, default=0.0007)
    parser.add_argument("--equity", type=float, default=1000.0)
    parser.add_argument("--spread-grid", default="none,0.04,0.03,0.025", help="逗号分隔点差网格，如 none,0.04,0.03,0.025")
    parser.add_argument("--no-plots", action="store_true", help="跳过生成 PNG 图表")
    args = parser.parse_args()

    run_diagnosis(
        db_path=args.db,
        out_dir=args.out_dir,
        decisions_path=args.decisions,
        outcomes_path=args.outcomes,
        book_time_basis=args.book_time_basis,
        latency_ms=args.latency_ms,
        max_slippage=args.max_slippage,
        stale_book_ms=args.stale_book_ms,
        settlement_fee=args.settlement_fee,
        equity=args.equity,
        spread_grid_spec=args.spread_grid,
        make_plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()