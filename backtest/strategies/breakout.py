"""breakout_screener.py の「トレンドテンプレート + 節目ブレイク」を売買ルール化したもの

買い: トレンドテンプレート成立 かつ 終値が直近lookback日高値(当日除く)を
      0〜near 上抜け かつ 出来高が50日平均の vol_mult 倍以上 かつ 売買代金が min_turnover 以上
売り: 終値が exit_ma 日移動平均を下回る / 損切り / トレーリング
優先度: RS生スコア (2×3か月 + 6か月 + 9か月 + 12か月 リターン)
"""
import pandas as pd

from backtest.strategy import Strategy


class Breakout(Strategy):
    name = "breakout"
    params = {
        "lookback": 60,
        "near": 0.05,
        "vol_mult": 1.5,
        "min_turnover": 3e8,      # 50日平均売買代金(円)
        "use_trend": True,
        "exit_ma": 50,
        "stop_loss": 0.08,
        "trailing_stop": 0.20,
        "take_profit": None,
        "max_hold_days": None,
    }

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        c, h, lo, v = df["Close"], df["High"], df["Low"], df["Volume"]
        ma50 = c.rolling(50).mean()
        ma150 = c.rolling(150).mean()
        ma200 = c.rolling(200).mean()
        hi52 = h.rolling(252, min_periods=210).max()
        lo52 = lo.rolling(252, min_periods=210).min()
        trend = ((c > ma150) & (ma150 > ma200) & (c > ma50) & (ma200 > ma200.shift(21))
                 & (c >= lo52 * 1.30) & (c >= hi52 * 0.75))

        pivot = h.rolling(p.lookback).max().shift(1)
        gap = c / pivot - 1
        vr = v / v.rolling(50).mean().shift(1)
        turnover = (c * v).rolling(50).mean()
        entry = (gap > 0) & (gap <= p.near) & (vr >= p.vol_mult) & (turnover >= p.min_turnover)
        if p.use_trend:
            entry &= trend

        exit_ = c < c.rolling(p.exit_ma).mean()

        def ret(n):
            return c / c.shift(n) - 1
        score = 2 * ret(63) + ret(126) + ret(189) + ret(252)
        return pd.DataFrame({"entry": entry, "exit": exit_, "score": score.fillna(-9)})
