"""25日移動平均乖離率の逆張り(売られすぎで買い)

買い: 終値の25日移動平均乖離率が threshold(既定 -35%)を下回った日(上から下へ抜けた初日)
      sector_threshold を指定すると「業種乖離率(SectorDev列)も sector_threshold 以下」を
      同時に満たした初日に買う(--sector-dev で列を追加)。個別の悪材料による下げを除き、
      業種ごと崩れている局面で業種の下げが十分進んでから買うため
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
        "sector_threshold": None,   # 例: -0.10 (業種乖離率 -10% 以下のときだけ買う)
    }

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]
        dev = c / c.rolling(self.p.ma).mean() - 1
        below = dev < self.p.threshold
        if self.p.sector_threshold is not None:
            if "SectorDev" not in df:
                raise ValueError("sector_threshold を使うには --sector-dev を指定してください")
            below &= (df["SectorDev"] <= self.p.sector_threshold).fillna(False)
        return pd.DataFrame({
            "entry": below & ~below.shift(1, fill_value=False),
            "exit": False,
            "score": -dev,          # 乖離が大きいものを優先
        }, index=df.index)
