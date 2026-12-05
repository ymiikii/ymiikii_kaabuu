"""エンジンの約定ルールを合成データで確認するテスト (python -m pytest -q)"""
import numpy as np
import pandas as pd
import pytest

from backtest import Config, Strategy, run
from backtest.data import repair


def bars(closes, opens=None, highs=None, lows=None, vol=1_000_000, start="2024-01-01"):
    idx = pd.bdate_range(start, periods=len(closes))
    c = pd.Series(closes, idx, dtype=float)
    o = pd.Series(opens if opens is not None else closes, idx, dtype=float)
    h = pd.Series(highs if highs is not None else np.maximum(o, c) * 1.01, idx, dtype=float)
    lo = pd.Series(lows if lows is not None else np.minimum(o, c) * 0.99, idx, dtype=float)
    return pd.DataFrame({"Open": o, "High": h, "Low": lo, "Close": c, "Volume": vol})


class OnDays(Strategy):
    """指定した日番号で買い/売りシグナルを出すだけのテスト用ストラテジー"""
    name = "test"
    params = {"buy": [], "sell": []}

    def signals(self, df):
        n = np.arange(len(df))
        return pd.DataFrame({"entry": np.isin(n, self.p.buy), "exit": np.isin(n, self.p.sell)},
                            index=df.index)


CFG = dict(initial_cash=1_000_000, max_positions=1, position_size=1.0, slippage=0.0,
           max_volume_pct=None)


def test_next_open_execution_and_lot():
    closes = [100, 100, 100, 110, 120, 130]
    opens = [100, 100, 105, 108, 118, 128]
    df = bars(closes, opens)
    res = run({"A": df}, OnDays(buy=[1], sell=[3]), Config(**CFG))
    t = res.trades.iloc[0]
    assert t.entry_price == 105            # 日1のシグナル → 日2の始値
    assert t.exit_price == 118             # 日3のシグナル → 日4の始値
    assert t.shares % 100 == 0 and t.shares == 9500   # 100万円 / 105円 → 9500株
    assert t.exit_reason == "売りシグナル"


def test_stop_loss_intraday_and_gap():
    closes = [100] * 3 + [95, 80, 80]
    lows = [99, 99, 99, 91, 79, 79]
    opens = [100, 100, 100, 99, 85, 80]
    df = bars(closes, opens, lows=lows)
    s = OnDays(buy=[1], stop_loss=0.08)
    t = run({"A": df}, s, Config(**CFG)).trades.iloc[0]
    assert t.exit_reason == "損切り"
    assert t.exit_price == pytest.approx(92)   # 日3の安値91で逆指値92に約定

    opens2 = [100, 100, 100, 99, 85, 80]
    lows2 = [99, 99, 99, 93, 79, 79]           # 日3は届かず、日4は寄りで窓下げ
    t2 = run({"A": bars(closes, opens2, lows=lows2)}, s, Config(**CFG)).trades.iloc[0]
    assert t2.exit_price == pytest.approx(85)  # 窓を開けたら始値で約定


def test_limit_up_lock_blocks_buy():
    closes = [100, 100, 130, 130]
    opens = [100, 100, 130, 131]
    highs = [101, 101, 130, 132]
    lows = [99, 99, 130, 129]
    res = run({"A": bars(closes, opens, highs, lows)}, OnDays(buy=[1]), Config(**CFG))
    assert len(res.trades) == 0 or res.trades.iloc[0].entry_date != res.equity.index[2].date()
    assert res.extra["skipped"]["張り付き"] == 1


def test_max_positions_and_score_priority():
    class Mixed(Strategy):
        name = "mixed"

        def signals(self, d):
            e = pd.Series(False, d.index)
            e.iloc[1] = True
            sc = 2.0 if d is prices["B"] else 1.0
            return pd.DataFrame({"entry": e, "exit": False, "score": sc}, index=d.index)

    prices = {"A": bars([100] * 6), "B": bars([100] * 6)}
    res = run(prices, Mixed(), Config(**CFG))
    assert list(res.trades.code) == ["B"]        # スコアの高い方だけ買う
    assert res.extra["skipped"]["枠不足"] == 1


def test_no_lookahead_equity_accounting():
    closes = [100, 100, 100, 120, 120]
    res = run({"A": bars(closes)}, OnDays(buy=[1]), Config(**CFG))
    eq = res.equity["equity"]
    assert eq.iloc[1] == 1_000_000                 # シグナル日はまだ現金
    assert eq.iloc[-1] == pytest.approx(1_000_000 + 10_000 * 20)


def test_repair_spike_and_unadjusted_split():
    idx = pd.bdate_range("2024-01-01", periods=30)
    c = pd.Series(1000.0, idx)
    c.iloc[10:12] = 100.0                          # 2日だけ桁違い
    d = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 100.0,
                      "Stock Splits": 0.0})
    assert len(repair(d)) == 28

    c2 = pd.Series([1000.0] * 15 + [500.0] * 15, idx)   # 1:2分割が未調整
    d2 = pd.DataFrame({"Open": c2, "High": c2, "Low": c2, "Close": c2, "Volume": 100.0,
                       "Stock Splits": 0.0})
    d2.loc[idx[15], "Stock Splits"] = 2.0
    r = repair(d2)
    assert r["Close"].iloc[0] == 500 and r["Volume"].iloc[0] == 200


def test_repair_unrecorded_split():
    idx = pd.bdate_range("2024-01-01", periods=30)
    c = pd.Series([1440.0] * 15 + [143.0] * 15, idx)    # 分割情報なしの1:10
    d = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 100.0})
    r = repair(d)
    assert r["Close"].iloc[0] == pytest.approx(144) and r["Volume"].iloc[0] == 1000


def test_next_close_entry():
    closes = [100, 100, 104, 110, 120]
    opens = [100, 100, 102, 108, 118]
    res = run({"A": bars(closes, opens)}, OnDays(buy=[1], sell=[3]),
              Config(**CFG, entry_timing="next_close"))
    t = res.trades.iloc[0]
    assert t.entry_price == 104 and str(t.entry_date) == str(res.equity.index[2].date())
    assert t.exit_price == 118


def test_same_close_entry():
    closes = [100, 100, 104, 110, 120]
    opens = [100, 100, 102, 108, 118]
    res = run({"A": bars(closes, opens)}, OnDays(buy=[1], sell=[3]),
              Config(**CFG, entry_timing="same_close"))
    t = res.trades.iloc[0]
    assert t.entry_price == 100 and str(t.entry_date) == str(res.equity.index[1].date())
    assert t.exit_price == 118
