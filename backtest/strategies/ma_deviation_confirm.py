"""25日移動平均乖離率 -20% 割れの後に「第2シグナル」を待って買う逆張り

t0 = 終値の25日移動平均乖離率が threshold(既定 -20%)を上から下に抜けた日。
t0 から window 営業日以内(t0 当日を含む。window=0 なら t0 当日のみ)に第2条件が成立した
最初の日の終値でシグナル → 翌営業日の寄りで買う。1回の t0 につき買いシグナルは1回まで。
待機中に新しい t0 が来たら、そこから数え直す(古い t0 の待機は打ち切り)。

第2条件(confirm):
  none     : 条件なし。t0 当日に買いシグナル(= ma_deviation の threshold 割れ初日と同じ)
  topix    : TOPIX乖離率(TopixDev列。配当調整済み1306の25日乖離率)<= market_threshold
  market   : 市場乖離率(MarketDev列。時価総額1000億円以上の全銘柄の25日乖離率の中央値)<= market_threshold
  rebound  : 乖離率が t0 以降の最安値から rebound 以上改善(dev - t0以降の最小dev >= rebound)
  topix+rebound / market+rebound : 両方が同じ日に成立
market_sticky=True にすると、組み合わせ時の市場側条件を「t0 から当日までに一度でも成立」に緩める
列は backtest/features.py の market_deviation / topix_etf_dividends / add_series で作る。
売り: 損切り -10% / 利確 +30% のみ
"""
import numpy as np
import pandas as pd

from backtest.strategy import Strategy

COLS = {"topix": "TopixDev", "market": "MarketDev"}


class MADeviationConfirm(Strategy):
    name = "ma_deviation_confirm"
    params = {
        "ma": 25,
        "threshold": -0.20,
        "confirm": "none",
        "window": 0,
        "market_threshold": -0.05,
        "rebound": 0.02,
        "market_sticky": False,
        "stop_loss": 0.10,
        "take_profit": 0.30,
        "trailing_stop": None,
        "max_hold_days": None,
    }

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]
        dev = c / c.rolling(self.p.ma).mean() - 1
        below = dev <= self.p.threshold
        t0 = below & ~below.shift(1, fill_value=False)

        n = len(df)
        grp = t0.cumsum()                                   # 何番目の t0 の後か(0 = まだ無し)
        pos = pd.Series(np.arange(n), index=df.index)
        since = pos - pos.where(t0).ffill()                 # t0 からの営業日数(t0 当日 = 0)
        within = (grp > 0) & (since <= self.p.window)

        parts = [p for p in str(self.p.confirm or "none").split("+") if p and p != "none"]
        cond = pd.Series(True, index=df.index)
        for p in parts:
            if p == "rebound":
                dmin = dev.where(grp > 0).groupby(grp).cummin()
                cond &= (dev - dmin >= self.p.rebound).fillna(False)
            elif p in COLS:
                col = COLS[p]
                if col not in df:
                    raise ValueError(f"confirm={p} には {col} 列が必要です")
                m = (df[col] <= self.p.market_threshold).fillna(False)
                if self.p.market_sticky and len(parts) > 1:
                    m = m.astype(int).groupby(grp).cummax().astype(bool)
                cond &= m
            else:
                raise ValueError(f"未知の confirm: {p}")

        hit = within & cond
        first = hit & (hit.astype(int).groupby(grp).cumsum() == 1)
        return pd.DataFrame({
            "entry": first,
            "exit": False,
            "score": -dev,          # 乖離が大きいものを優先(既存と同じ)
        }, index=df.index)
