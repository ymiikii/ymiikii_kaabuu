"""ma_deviation_confirm の「t0 から N 日以内」「1回の t0 につき1回」を合成データで確認"""
import numpy as np
import pandas as pd

from backtest.features import dividend_adjusted_close
from backtest.strategies.ma_deviation_confirm import MADeviationConfirm


def frame(closes, market=None):
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    c = pd.Series(closes, idx, dtype=float)
    df = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1e6})
    if market is not None:
        df["MarketDev"] = pd.Series(market, idx, dtype=float)
    return df


def sig(df, **kw):
    s = MADeviationConfirm(ma=3, threshold=-0.20, **kw).signals(df)
    return list(np.flatnonzero(s["entry"].to_numpy()))


# ma=3: 日3に 100→70 で乖離率 70/90-1 = -22% → t0 = 3
BASE = [100, 100, 100, 70, 70, 70, 70, 70, 70, 70]


def test_baseline_buys_on_t0():
    assert sig(frame(BASE)) == [3]


def test_market_condition_within_window():
    mk = [0, 0, 0, 0, 0, -0.1, 0, 0, 0, -0.1]     # 市場条件は日5と日9
    assert sig(frame(BASE, mk), confirm="market", window=0) == []     # t0 当日のみ → 不成立
    assert sig(frame(BASE, mk), confirm="market", window=1) == []     # 日4まで → 不成立
    assert sig(frame(BASE, mk), confirm="market", window=2) == [5]    # 日5 = t0+2 は含む
    # 日9 も条件成立だが、同じ t0 では2回目は買わない
    assert sig(frame(BASE, mk), confirm="market", window=10) == [5]


def test_market_condition_on_t0_counts():
    mk = [0, 0, 0, -0.1, -0.1, -0.1, 0, 0, 0, 0]
    assert sig(frame(BASE, mk), confirm="market", window=0) == [3]
    assert sig(frame(BASE, mk), confirm="market", window=5) == [3]


def test_condition_before_t0_does_not_count():
    mk = [-0.1, -0.1, -0.1, 0, 0, 0, 0, 0, 0, 0]
    assert sig(frame(BASE, mk), confirm="market", window=5) == []


def test_new_t0_allows_new_buy():
    closes = BASE[:6] + [100, 100, 100, 60, 60, 60]     # 日9 に2回目の t0
    mk = [-0.1] * len(closes)
    assert sig(frame(closes, mk), confirm="market", window=5) == [3, 9]


def test_rebound_from_min_since_t0():
    # t0=3 (dev -22%)、日4 で 60 (dev 60/66.7-1=-10%? → ma=3 なので計算で確認)
    closes = [100, 100, 100, 70, 63, 63, 66, 70, 75, 80]
    df = frame(closes)
    c = df["Close"]
    dev = c / c.rolling(3).mean() - 1
    s = sig(df, confirm="rebound", window=10, rebound=0.05)
    assert len(s) == 1
    k = s[0]
    assert dev.iloc[k] - dev.iloc[3:k + 1].min() >= 0.05
    assert all(dev.iloc[j] - dev.iloc[3:j + 1].min() < 0.05 for j in range(3, k))


def test_combined_requires_same_day():
    closes = [100, 100, 100, 70, 63, 63, 66, 70, 75, 80]
    mk = [0, 0, 0, -0.1, 0, 0, 0, 0, 0, 0]
    assert sig(frame(closes, mk), confirm="market+rebound", window=10, rebound=0.05) == []
    s = sig(frame(closes, mk), confirm="market+rebound", window=10, rebound=0.05,
            market_sticky=True)
    assert s == sig(frame(closes), confirm="rebound", window=10, rebound=0.05)


def test_dividend_adjusted_close():
    idx = pd.bdate_range("2024-07-01", periods=4)
    c = pd.Series([100.0, 100.0, 98.0, 98.0], idx)
    adj = dividend_adjusted_close(c, pd.Series({idx[2]: 2.0}))
    assert np.allclose(adj.to_numpy(), [98, 98, 98, 98])
