"""25日移動平均乖離率の逆張り(売られすぎで買い)

買い: 終値の25日移動平均乖離率が threshold(既定 -35%)を下回った日(上から下へ抜けた初日)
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
    }

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["Close"]
        dev = c / c.rolling(self.p.ma).mean() - 1
        below = dev < self.p.threshold
        return pd.DataFrame({
            "entry": below & ~below.shift(1, fill_value=False),
            "exit": False,
            "score": -dev,          # 乖離が大きいものを優先
        }, index=df.index)
