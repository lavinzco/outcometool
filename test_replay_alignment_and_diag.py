import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import diagnose_hip4_tape as diag
import outcome_hip4_engine as engine
import outcome_paper_export as paper_export
from market_data import BookEvent, MarkEvent, MarketTapeWriter
from outcome_hip4_engine import OutcomeMarket, StrategyConfig, compute_strict_twap


def make_market(oid: str = "990", strike: float = 78000.0, expiry_ts: float = 1_800_000_900.0) -> OutcomeMarket:
    oid_int = int(oid)
    return OutcomeMarket(
        outcome_id=oid,
        name=f"BTC-15m-{oid}",
        underlying="BTC",
        strike=strike,
        expiry_ts=expiry_ts,
        period="15m",
        fee_scale=1.0,
        yes_coin=f"#{oid}0",
        no_coin=f"#{oid}1",
        yes_asset_id=100_000_000 + oid_int * 10,
        no_asset_id=100_000_000 + oid_int * 10 + 1,
        raw_description=f"class:priceBinary|underlying:BTC|expiry:20260503-0600|targetPrice:{strike}|period:15m",
    )


class TestEmptyMarketsWarnThrottle(unittest.TestCase):
    def setUp(self):
        engine._last_empty_markets_warn.clear()
        engine._outcome_period_cache.clear()

    def test_same_empty_state_throttled_for_300s_and_resets_when_active_found(self):
        """相同空盘状态 300s 内只打一次；周期计数变化、超 300s、或发现活跃盘后再次变空都会重新打印。"""
        base_ts = 1_800_000_000.0
        empty_payload_1 = {
            "feeScale": "1.0",
            "outcomes": [
                {
                    "outcome": "1",
                    "name": "BTC-1d",
                    "description": "class:priceBinary|underlying:BTC|expiry:20270503-0600|targetPrice:78000|period:1d",
                }
            ],
        }
        empty_payload_2 = {
            "feeScale": "1.0",
            "outcomes": [
                {
                    "outcome": "1",
                    "name": "BTC-1d",
                    "description": "class:priceBinary|underlying:BTC|expiry:20270503-0600|targetPrice:78000|period:1d",
                },
                {
                    "outcome": "2",
                    "name": "BTC-1d-b",
                    "description": "class:priceBinary|underlying:BTC|expiry:20270504-0600|targetPrice:79000|period:1d",
                },
            ],
        }
        active_payload = {
            "feeScale": "1.0",
            "outcomes": [
                {
                    "outcome": "3",
                    "name": "BTC-15m",
                    "description": "class:priceBinary|underlying:BTC|expiry:20270503-0615|targetPrice:78000|period:15m",
                }
            ],
        }

        class FakeResp:
            def __init__(self, data):
                self._data = data

            def raise_for_status(self):
                pass

            def json(self):
                return self._data

        def call_fetch(payload, now_ts):
            buf = io.StringIO()
            with patch.object(engine.requests, "post", return_value=FakeResp(payload)):
                with contextlib.redirect_stdout(buf):
                    res = engine.fetch_outcome_markets("mainnet", period="15m", underlying="BTC", now_ts=now_ts)
            return res, buf.getvalue()

        # 1) 首次空盘 -> 打印
        res1, out1 = call_fetch(empty_payload_1, base_ts)
        self.assertEqual(len(res1), 0)
        self.assertIn("[Markets]", out1)

        # 2) 20 秒后状态完全相同 -> 被节流静音
        _, out2 = call_fetch(empty_payload_1, base_ts + 20.0)
        self.assertEqual(out2, "")

        # 3) 301 秒后状态相同但超节流窗 -> 再次打印
        _, out3 = call_fetch(empty_payload_1, base_ts + 301.0)
        self.assertIn("[Markets]", out3)

        # 4) 10 秒后 count_text 变化 (1d=1 -> 1d=2) -> 立即打印
        _, out4 = call_fetch(empty_payload_2, base_ts + 311.0)
        self.assertIn("1d=2", out4)

        # 5) 发现活跃 15m 盘口 -> 清空节流记录，随后再次空盘时立即打印
        res5, out5 = call_fetch(active_payload, base_ts + 320.0)
        self.assertEqual(len(res5), 1)
        self.assertEqual(out5, "")

        _, out6 = call_fetch(empty_payload_2, base_ts + 325.0)
        self.assertIn("[Markets]", out6)


class TestBookTimeBasisAndRestSkip(unittest.TestCase):
    def test_auto_aligns_recv_ts_and_skips_rest_trigger_while_legacy_db_falls_back(self):
        """验证：auto 优先用 recv_ts 对齐 mark_ticks.ts、跳过 rest 触发、并正确在旧表降级到 ts。"""
        with tempfile.TemporaryDirectory() as td:
            db_new = str(Path(td) / "new_tape.sqlite")
            expiry = 1_800_000_900.0
            m = make_market("991", strike=78000.0, expiry_ts=expiry)

            writer = MarketTapeWriter(db_new, commit_batch=1)
            writer.upsert_market(m)

            # 构造 400ms 偏移场景：
            # markPx 在 t0 - 0.1s 仍为 78000（无信号），在 t0 + 0.2s 暴涨至 78900（强 UP 信号）
            # WS 盘口：exchange_ts = t0（早于暴涨），recv_ts = t0 + 0.4s（晚于暴涨）
            # 同时在 t0 - 10s 放一条 source='rest' 的强优势快照，验证 rest 绝不会触发下单
            t0 = expiry - 200.0
            writer.write_mark(MarkEvent("BTC", 78900.0, recv_ts=t0 - 15.0))
            writer.write_mark(MarkEvent("BTC", 78000.0, recv_ts=t0 - 0.1))
            writer.write_mark(MarkEvent("BTC", 78900.0, recv_ts=t0 + 0.2))
            writer.write_mark(MarkEvent("BTC", 78950.0, recv_ts=expiry - 30.0))

            writer.write_book(
                BookEvent(
                    "991", "#9910", [(0.48, 200.0)], [(0.50, 200.0)],
                    recv_ts=t0 - 10.0, exchange_ts=t0 - 10.0, source="rest", tape_ts=t0 - 10.0,
                )
            )
            writer.write_book(
                BookEvent(
                    "991", "#9910", [(0.50, 200.0)], [(0.52, 200.0)],
                    recv_ts=t0 + 0.4, exchange_ts=t0, source="ws", tape_ts=t0,
                )
            )
            writer.settle_expired_markets(compute_strict_twap, now_ts=expiry + 5.0)
            writer.close()

            cfg = StrategyConfig(initial_equity=1000.0)
            out_auto = Path(td) / "bt_auto"
            out_ts = Path(td) / "bt_ts"

            # 1) book_time_basis='auto' -> 使用 recv_ts=t0+0.4s，看到 78900 触发 1 笔成交（且非 rest 触发）
            ok_a, sum_a = paper_export.run_unified_replay_backtest(
                db_new, cfg, latency_ms=0, max_slippage=0.008, stale_book_ms=5000.0,
                decision_sample_sec=30.0, near_edge_margin=0.015,
                out_dir_arg=str(out_auto), out_root_arg="", subdir_by_run_id=False,
                book_time_basis="auto",
            )
            self.assertTrue(ok_a)
            self.assertEqual(sum_a["exec_params"]["book_time_basis_used"], "recv_ts")
            self.assertEqual(sum_a["settled_trades"], 1)

            # 2) book_time_basis='ts' -> 用 exchange_ts=t0，当时 mark=78000 无优势，成交 0 笔
            ok_t, sum_t = paper_export.run_unified_replay_backtest(
                db_new, cfg, latency_ms=0, max_slippage=0.008, stale_book_ms=5000.0,
                decision_sample_sec=30.0, near_edge_margin=0.015,
                out_dir_arg=str(out_ts), out_root_arg="", subdir_by_run_id=False,
                book_time_basis="ts",
            )
            self.assertTrue(ok_t)
            self.assertEqual(sum_t["exec_params"]["book_time_basis_used"], "ts")
            self.assertEqual(sum_t["settled_trades"], 0)

            # 3) 旧 schema SQLite（无 recv_ts/exchange_ts/source 列）自动降级到 ts 且不报错
            db_legacy = str(Path(td) / "legacy.sqlite")
            conn = sqlite3.connect(db_legacy)
            conn.executescript(
                """
                CREATE TABLE markets (
                    outcome_id TEXT PRIMARY KEY, name TEXT, underlying TEXT, strike REAL,
                    expiry_ts REAL, period TEXT, fee_scale REAL, yes_coin TEXT,
                    raw_description TEXT, settled_twap REAL, outcome_up INTEGER
                );
                CREATE TABLE book_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                    outcome_id TEXT NOT NULL, bids_json TEXT NOT NULL, asks_json TEXT NOT NULL
                );
                CREATE TABLE mark_ticks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                    underlying TEXT NOT NULL, mark_px REAL NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                ("992", "BTC-15m-992", "BTC", 78000.0, expiry, "15m", 1.0, "#9920", "desc", 78950.0, 1),
            )
            conn.execute("INSERT INTO mark_ticks (ts, underlying, mark_px) VALUES (?,?,?)", (t0 - 1.0, "BTC", 78900.0))
            conn.execute("INSERT INTO mark_ticks (ts, underlying, mark_px) VALUES (?,?,?)", (expiry - 30.0, "BTC", 78950.0))
            conn.execute(
                "INSERT INTO book_snapshots (ts, outcome_id, bids_json, asks_json) VALUES (?,?,?,?)",
                (t0, "992", json.dumps([[0.50, 200.0]]), json.dumps([[0.52, 200.0]])),
            )
            conn.commit()
            conn.close()

            out_leg = Path(td) / "bt_legacy"
            ok_l, sum_l = paper_export.run_unified_replay_backtest(
                db_legacy, cfg, latency_ms=0, max_slippage=0.008, stale_book_ms=5000.0,
                decision_sample_sec=30.0, near_edge_margin=0.015,
                out_dir_arg=str(out_leg), out_root_arg="", subdir_by_run_id=False,
                book_time_basis="auto",
            )
            self.assertTrue(ok_l)
            self.assertEqual(sum_l["exec_params"]["book_time_basis_used"], "ts")
            self.assertEqual(sum_l["settled_trades"], 1)


class TestDiagnoseTapeEndToEnd(unittest.TestCase):
    def test_diagnose_script_runs_end_to_end_on_synthetic_tape(self):
        """验证 diagnose_hip4_tape.run_diagnosis 能完整产出 health / calibration / ablation 文件。"""
        with tempfile.TemporaryDirectory() as td:
            db_path = str(Path(td) / "diag_test.sqlite")
            bt_dir = Path(td) / "bt_seed"
            diag_dir = Path(td) / "diag_out"
            expiry = 1_800_000_900.0
            m = make_market("995", strike=78000.0, expiry_ts=expiry)

            writer = MarketTapeWriter(db_path, commit_batch=1)
            writer.upsert_market(m)
            for dt_back in (750.0, 500.0, 250.0, 120.0, 65.0, 40.0, 20.0, 5.0):
                writer.write_mark(MarkEvent("BTC", 78700.0, recv_ts=expiry - dt_back))
            for tau in (700.0, 450.0, 220.0, 100.0, 30.0):
                ex = expiry - tau
                writer.write_book(
                    BookEvent(
                        "995", "#9950", [(0.50, 200.0)], [(0.52, 200.0)],
                        recv_ts=ex + 0.4, exchange_ts=ex, source="ws", tape_ts=ex,
                    )
                )
            writer.settle_expired_markets(compute_strict_twap, now_ts=expiry + 5.0)
            writer.close()

            ok, _ = paper_export.run_unified_replay_backtest(
                db_path, StrategyConfig(), latency_ms=0, max_slippage=0.008, stale_book_ms=5000.0,
                decision_sample_sec=30.0, near_edge_margin=0.015,
                out_dir_arg=str(bt_dir), out_root_arg="", subdir_by_run_id=False,
            )
            self.assertTrue(ok)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = diag.run_diagnosis(
                    db_path=db_path,
                    out_dir=str(diag_dir),
                    decisions_path=str(bt_dir / "decisions.csv"),
                    outcomes_path=str(bt_dir / "market_outcomes.csv"),
                    spread_grid_spec="none,0.03",
                    make_plots=False,
                )

            self.assertEqual(res["tape_health"]["markets_settled"], 1)
            self.assertAlmostEqual(res["tape_health"]["ws_recv_minus_exch_ms"]["p50"], 400.0, places=1)
            self.assertTrue((diag_dir / "tape_health.json").exists())
            self.assertTrue((diag_dir / "ablation_matrix.csv").exists())
            self.assertTrue((diag_dir / "diag_summary.json").exists())
            self.assertTrue((diag_dir / "calibration_by_tau.csv").exists())


if __name__ == "__main__":
    unittest.main()