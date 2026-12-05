"""25日移動平均乖離率の逆張り(売られすぎで買い)

買い: 終値の25日移動平均乖離率が threshold(既定 -35%)を下回った日(上から下へ抜けた初日)
      sector_threshold を指定すると「業種乖離率(SectorDev列)も sector_threshold 以下」を
      同時に満たした初日に買う(--sector-dev で列を追加)。個別の悪材料による下げを除き、
      業種ごと崩れている局面で業種の下げが十分進んでから買うため
      signal_price="low" にすると、当日の安値で乖離率が threshold に達したかで判定する
      (移動平均は当日終値を含む。--entry-timing same_close と組み合わせて当日引けで買う用)
売り: 損切り -10% / 利確 +20% のみ(売りシグナルなし)
"""
import pandas as pd

from backtest.strategy import Strategy


class MADeviation(Strategy):
    name = "ma_deviation"
    params = {
        "ma": 25,
        "threshold": -0.35,
        "stop_loss": 0.10,
        "take_profit": 0.20,
        "trailing_stop": None,
        "max_hold_days": None,
        "signal_price": "close",    # close=終値で判定 / low=安値で判定
        "sector_threshold": None,   # 例: -0.10 (業種乖離率 -10% 以下のときだけ買う)
    }

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]
        ma = c.rolling(self.p.ma).mean()
        dev = c / ma - 1
        px = df["Low"] if self.p.signal_price == "low" else c
        below = px / ma - 1 <= self.p.threshold
        if self.p.sector_threshold is not None:
            if "SectorDev" not in df:
                raise ValueError("sector_threshold を使うには --sector-dev を指定してください")
            below &= (df["SectorDev"] <= self.p.sector_threshold).fillna(False)
        return pd.DataFrame({
            "entry": below & ~below.shift(1, fill_value=False),
            "exit": False,
            "score": -dev,          # 乖離が大きいものを優先
        }, index=df.index)
