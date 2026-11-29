import asyncio
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import market_data
import outcome_paper_export as paper_export
from market_data import BookEvent, LiveMarketFeed, MarkEvent, MarketTapeWriter, is_normal_ws_expired
from outcome_hip4_engine import (
    HIP4AsianBinaryStrategy,
    OutcomeMarket,
    StrategyConfig,
    compute_strict_twap,
    compute_twap_quality,
    parse_book_levels,
)


def make_market(oid: str = "980", strike: float = 78000.0, expiry_ts: float = 1_800_000_900.0) -> OutcomeMarket:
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


class TestShadowSignalsAndSpreadFilter(unittest.TestCase):
    def test_shadow_signal_recorded_under_max_trades_and_halt(self):
        """即使命中 MAX_TRADES_REACHED 或 HALTED_DRAWDOWN，仍记录纯模型+盘口影子信号并标出双边点差。"""
        expiry = 1_800_000_900.0
        m = make_market("981", strike=78000.0, expiry_ts=expiry)
        strat = HIP4AsianBinaryStrategy(StrategyConfig(initial_equity=1000.0))

        strat.record_fill("981")
        dec_quota = strat.evaluate_with_audit(
            market=m,
            ts=expiry - 45.0,
            mark_px=78500.0,
            ann_vol=0.35,
            yes_bids=[(0.50, 100.0)],
            yes_asks=[(0.53, 100.0)],
            book_ts=expiry - 45.0,
            acc_twap=78400.0,
            equity=970.0,
            peak_equity=1000.0,
        )
        self.assertFalse(dec_quota.should_trade)
        self.assertEqual(dec_quota.filter_reason, "MAX_TRADES_REACHED")
        self.assertTrue(dec_quota.shadow_would_trade)
        self.assertEqual(dec_quota.shadow_side, "UP")
        self.assertAlmostEqual(dec_quota.up_spread, 0.03, places=5)
        self.assertAlmostEqual(dec_quota.shadow_spread, 0.03, places=5)
        self.assertEqual(dec_quota.shadow_filter_reason, "SIGNAL_TRIGGERED")

        strat.sync_drawdown_state(910.0, 1000.0, ts=expiry - 40.0)
        self.assertTrue(strat.halted)
        dec_halt = strat.evaluate_with_audit(
            market=m,
            ts=expiry - 35.0,
            mark_px=78500.0,
            ann_vol=0.35,
            yes_bids=[(0.50, 100.0)],
            yes_asks=[(0.53, 100.0)],
            book_ts=expiry - 35.0,
            acc_twap=78400.0,
            equity=910.0,
            peak_equity=1000.0,
        )
        self.assertFalse(dec_halt.should_trade)
        self.assertEqual(dec_halt.filter_reason, "HALTED_DRAWDOWN")
        self.assertTrue(dec_halt.shadow_would_trade)

    def test_optional_max_entry_spread_defaults_off_and_filters_when_enabled(self):
        """默认 max_entry_spread=None 不改变交易行为；显式开启时宽点差返回 SPREAD_TOO_WIDE。"""
        expiry = 1_800_000_900.0
        m = make_market("982", strike=78000.0, expiry_ts=expiry)
        bids = [(0.48, 100.0)]
        asks = [(0.52, 100.0)]  # spread = 0.04

        strat_default = HIP4AsianBinaryStrategy(StrategyConfig())
        self.assertIsNone(strat_default.cfg.max_entry_spread)
        dec_default = strat_default.evaluate_with_audit(
            m, expiry - 200.0, 78900.0, 0.40, bids, asks, expiry - 200.0, None, 1000.0, 1000.0
        )
        self.assertTrue(dec_default.should_trade)

        strat_strict = HIP4AsianBinaryStrategy(StrategyConfig(max_entry_spread=0.03))
        dec_strict = strat_strict.evaluate_with_audit(
            m, expiry - 200.0, 78900.0, 0.40, bids, asks, expiry - 200.0, None, 1000.0, 1000.0
        )
        self.assertFalse(dec_strict.should_trade)
        self.assertEqual(dec_strict.filter_reason, "SPREAD_TOO_WIDE")
        self.assertFalse(dec_strict.shadow_would_trade)
        self.assertEqual(dec_strict.shadow_filter_reason, "SPREAD_TOO_WIDE")


class TestTwapQualityAndWsReconnect(unittest.TestCase):
    def test_compute_twap_quality_detects_gaps_and_pre_anchor(self):
        expiry = 1_800_000_900.0
        start = expiry - 60.0
        ticks = [
            (start - 2.0, 78000.0),
            (start + 10.0, 78010.0),
            (start + 45.0, 78020.0),  # 35s gap
            (expiry, 79000.0),        # 到期瞬时权重 0，不计入
        ]
        q = compute_twap_quality(ticks, start, expiry)
        self.assertEqual(q["twap_tick_count"], 2)
        self.assertAlmostEqual(q["twap_max_gap_sec"], 35.0, places=2)
        self.assertEqual(q["twap_has_pre_anchor"], 1)

        q_empty = compute_twap_quality([], start, expiry)
        self.assertEqual(q_empty["twap_tick_count"], 0)
        self.assertAlmostEqual(q_empty["twap_max_gap_sec"], 60.0, places=2)
        self.assertEqual(q_empty["twap_has_pre_anchor"], 0)

    def test_ws_1000_expired_uses_fast_reconnect_delay(self):
        """1000 (OK) Expired 走 0.5s 快速重连，普通异常走 3.0s 退避。"""
        self.assertTrue(is_normal_ws_expired(RuntimeError("received 1000 (OK) Expired; then sent 1000 (OK) Expired")))
        self.assertFalse(is_normal_ws_expired(ConnectionError("IncompleteRead")))

        sleep_delays = []

        class DropWS:
            def __init__(self, exc):
                self.exc = exc

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def send(self, payload):
                pass

            async def recv(self):
                raise self.exc

        excs = [
            RuntimeError("received 1000 (OK) Expired"),
            ConnectionError("broken pipe"),
        ]
        idx = [0]

        def fake_ws_connect(url, **kw):
            e = excs[min(idx[0], len(excs) - 1)]
            idx[0] += 1
            return DropWS(e)

        async def fake_sleep(sec):
            sleep_delays.append(sec)

        feed = LiveMarketFeed(
            network="mainnet",
            underlying="BTC",
            period="15m",
            ws_url="wss://fake.local/ws",
            reconnect_delay_sec=3.0,
            expired_reconnect_delay_sec=0.5,
            fetch_markets_fn=lambda *a: [],
            fetch_l2_book_fn=lambda *a: None,
            parse_book_fn=parse_book_levels,
            compute_twap_fn=compute_strict_twap,
            ws_connect=fake_ws_connect,
        )

        with patch.object(market_data.asyncio, "sleep", side_effect=fake_sleep):
            asyncio.run(feed.run(stop_ts=9e12, should_stop=lambda: len(sleep_delays) >= 2))

        self.assertEqual(sleep_delays, [0.5, 3.0])


class TestReplayExportsShadowAndTwapQuality(unittest.TestCase):
    def test_backtest_exports_shadow_signals_twap_quality_and_bookkeeping_consistent(self):
        """验证回放同时导出 SHADOW_SIGNAL（0-300s/Mid）、TWAP 质量列及账务一致性标记。"""
        with tempfile.TemporaryDirectory() as td:
            db_path = str(Path(td) / "obs.sqlite")
            out_dir = Path(td) / "bt_out"
            expiry = 1_800_000_900.0
            m = make_market("985", strike=78000.0, expiry_ts=expiry)

            writer = MarketTapeWriter(db_path, commit_batch=1)
            writer.upsert_market(m)
            writer.write_mark(MarkEvent("BTC", 78900.0, recv_ts=expiry - 720.0))
            writer.write_mark(MarkEvent("BTC", 78920.0, recv_ts=expiry - 65.0))
            writer.write_mark(MarkEvent("BTC", 78940.0, recv_ts=expiry - 40.0))
            writer.write_mark(MarkEvent("BTC", 78960.0, recv_ts=expiry - 20.0))
            writer.write_mark(MarkEvent("BTC", 78980.0, recv_ts=expiry - 5.0))

            t_early = expiry - 700.0
            writer.write_book(BookEvent("985", "#9850", [(0.50, 200.0)], [(0.52, 200.0)], t_early, t_early, "ws", t_early))
            for tau in (400.0, 390.0, 120.0, 110.0, 30.0, 20.0):
                t = expiry - tau
                writer.write_book(BookEvent("985", "#9850", [(0.50, 200.0)], [(0.52, 200.0)], t, t, "ws", t))

            writer.settle_expired_markets(compute_strict_twap, now_ts=expiry + 5.0)
            writer.close()

            ok, summary = paper_export.run_unified_replay_backtest(
                db_path=db_path,
                cfg=StrategyConfig(initial_equity=1000.0),
                latency_ms=0,
                max_slippage=0.008,
                stale_book_ms=5000.0,
                decision_sample_sec=30.0,
                near_edge_margin=0.015,
                out_dir_arg=str(out_dir),
                out_root_arg="",
                subdir_by_run_id=False,
            )
            self.assertTrue(ok)
            self.assertTrue(summary["bookkeeping_consistent"])
            self.assertEqual(summary["filled_orders_total"], 1)
            self.assertEqual(summary["settled_trades"], 1)
            self.assertGreaterEqual(summary["shadow_signal_counts_by_tau"].get("0-60s", 0), 1)
            self.assertGreaterEqual(summary["shadow_signal_counts_by_tau"].get("60-180s", 0), 1)

            with open(out_dir / "decisions.csv", encoding="utf-8-sig") as f:
                dec_rows = list(csv.DictReader(f))
            shadow_rows = [r for r in dec_rows if r["sample_trigger"] == "SHADOW_SIGNAL"]
            self.assertGreaterEqual(len(shadow_rows), 2)
            self.assertEqual(shadow_rows[0]["shadow_would_trade"], "1")
            self.assertEqual(shadow_rows[0]["up_spread"], "0.02")

            with open(out_dir / "market_outcomes.csv", encoding="utf-8-sig") as f:
                out_rows = list(csv.DictReader(f))
            self.assertEqual(out_rows[0]["twap_tick_count"], "3")
            self.assertEqual(out_rows[0]["twap_has_pre_anchor"], "1")
            self.assertEqual(float(out_rows[0]["twap_max_gap_sec"]), 20.0)

            with open(out_dir / "bt_trades.csv", encoding="utf-8-sig") as f:
                trade_rows = list(csv.DictReader(f))
            self.assertEqual(trade_rows[0]["twap_tick_count"], "3")


if __name__ == "__main__":
    unittest.main()
