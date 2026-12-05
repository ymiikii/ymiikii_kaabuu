"""自作ロジック用のテンプレート

このファイルをコピーして書き換え、次のように実行します:
  python run_backtest.py --strategy my_strategy --codes 7203,6758,9984 --start 2018-01-01
  python run_backtest.py --strategy path/to/your_file.py --universe data_j.xls

ルール:
  - signals() は 1銘柄の日足 (Open, High, Low, Close, Volume) を受け取る
  - 返す DataFrame の列: entry(bool), exit(bool), score(任意・大きいほど優先)
  - その日の終値までの情報だけで判定する(shift(-1) など未来を見る処理は禁止)
  - 約定は翌営業日の始値。損切り等は params の stop_loss などで指定
"""
import pandas as pd

from backtest.strategy import Strategy


class MyStrategy(Strategy):
    name = "my_strategy"
    params = {
        # --- 自由に追加・変更してください(--param 名前=値 で上書き可) ---
        "rsi_period": 14,
        "rsi_buy": 30,          # RSIがこれを下から上抜けたら買い
        "rsi_sell": 70,         # RSIがこれを上回ったら売り
        "trend_ma": 200,        # 終値がこの移動平均より上のときだけ買う
        "min_turnover": 1e8,    # 20日平均売買代金(円)
        # --- リスク管理(None で無効) ---
        "stop_loss": 0.07,
        "take_profit": None,
        "trailing_stop": None,
        "max_hold_days": 20,
    }

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        c, v = df["Close"], df["Volume"]

        delta = c.diff()
        up = delta.clip(lower=0).ewm(alpha=1 / p.rsi_period, adjust=False).mean()
        dn = (-delta.clip(upper=0)).ewm(alpha=1 / p.rsi_period, adjust=False).mean()
        rsi = 100 - 100 / (1 + up / dn)

        uptrend = c > c.rolling(p.trend_ma).mean()
        liquid = (c * v).rolling(20).mean() >= p.min_turnover
        cross_up = (rsi > p.rsi_buy) & (rsi.shift(1) <= p.rsi_buy)

        return pd.DataFrame({
            "entry": cross_up & uptrend & liquid,
            "exit": rsi > p.rsi_sell,
            "score": -rsi,              # 売られ過ぎの度合いが大きい順に優先
        })
