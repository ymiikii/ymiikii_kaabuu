"""25日移動平均乖離率 + 日次下落の加速(仮説の検証用)

仮説: 下落の底は、日次の下落が著しく加速した後に起こる(例: -3% → -6% → -10%)

加速の定義(すべて当日終値で確定 → 翌営業日の寄りで買う)
  r0, r1, r2 = 当日・前日・前々日の前日比騰落率
  加速 = r2 <= -first かつ r1 <= accel × r2 かつ r0 <= accel × r1 かつ r0 <= -last
        (下落率が毎日 accel 倍以上に拡大し、当日の下落が last 以上)

mode
  cross       : 乖離率 threshold を上から下に抜けた初日に買う(基準。加速条件なし)
  accel       : 乖離率 <= threshold の日に加速が出たら買う(乖離率の状態+加速)
  cross_accel : 乖離率を抜けた初日 かつ その日が加速の日だけ買う
  cross_noacc : 乖離率を抜けた初日 かつ 加速でない日だけ買う(対照)
"""
import pandas as pd

from backtest.strategy import Strategy


def acceleration(c: pd.Series, accel: float = 1.5, first: float = 0.01, last: float = 0.05) -> pd.Series:
    r0 = c / c.shift(1) - 1
    r1, r2 = r0.shift(1), r0.shift(2)
    return ((r2 <= -first) & (r1 <= accel * r2) & (r0 <= accel * r1) & (r0 <= -last)).fillna(False)


class MADeviationAccel(Strategy):
    name = "ma_deviation_accel"
    params = {
        "ma": 25,
        "threshold": -0.20,
        "mode": "cross",
        "accel": 1.5,
        "first": 0.01,
        "last": 0.05,
        "stop_loss": 0.10,
        "take_profit": 0.30,
        "trailing_stop": None,
        "max_hold_days": None,
    }

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        c = df["Close"]
        dev = c / c.rolling(p.ma).mean() - 1
        below = dev <= p.threshold
        cross = below & ~below.shift(1, fill_value=False)
        acc = acceleration(c, p.accel, p.first, p.last)
        entry = {"cross": cross, "accel": below & acc, "cross_accel": cross & acc,
                 "cross_noacc": cross & ~acc}[p.mode]
        return pd.DataFrame({"entry": entry, "exit": False, "score": -dev}, index=df.index)
