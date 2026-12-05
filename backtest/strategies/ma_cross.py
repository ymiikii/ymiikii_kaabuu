"""移動平均のゴールデンクロスで買い、デッドクロスで売る(動作確認用のシンプルな例)"""
import pandas as pd

from backtest.strategy import Strategy


class MACross(Strategy):
    name = "ma_cross"
    params = {"fast": 25, "slow": 75, "min_turnover": 1e8, "stop_loss": 0.10}

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        c, v = df["Close"], df["Volume"]
        f, s = c.rolling(self.p.fast).mean(), c.rolling(self.p.slow).mean()
        above = f > s
        liquid = (c * v).rolling(20).mean() >= self.p.min_turnover
        return pd.DataFrame({
            "entry": above & ~above.shift(1, fill_value=False) & liquid,
            "exit": ~above & above.shift(1, fill_value=False),
            "score": (c / c.shift(60) - 1).fillna(-9),
        })
