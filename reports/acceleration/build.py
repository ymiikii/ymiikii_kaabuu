"""全銘柄の日次データから、加速パターンと将来の値動きを計算して保存"""
import sys; sys.path.insert(0, "/home/user/ymiikii_kaabuu")
import numpy as np, pandas as pd
from backtest import data
uni = data.load_universe("data_j.xls")
prices = data.get_prices(uni["コード"].tolist(), "2008-11-07")
sh = data.get_shares(list(prices))
rows = []
H = 20
for c, d in prices.items():
    if c not in sh or len(d) < 60:
        continue
    o, h, l, cl = d.Open, d.High, d.Low, d.Close
    r = cl / cl.shift(1) - 1
    ma = cl.rolling(25, min_periods=20).mean()
    f = pd.DataFrame({
        "code": c, "r0": r, "r1": r.shift(1), "r2": r.shift(2),
        "dev": cl / ma - 1, "cap": cl * sh[c], "low": l, "close": cl,
        "next_open": o.shift(-1),
        # 将来: 翌日〜20日後の最安値・最高値、5/10/20日後の終値
        "fmin_low": l[::-1].rolling(H, min_periods=1).min()[::-1].shift(-1),
        "ret5": cl.shift(-5) / cl - 1, "ret10": cl.shift(-10) / cl - 1, "ret20": cl.shift(-20) / cl - 1,
    })
    f = f.loc["2010-01-01":]
    f = f[(f.cap >= 1e11) & (f.r0 <= -0.03)]          # 当日 -3% 以下の下落日だけ残す(集計対象)
    rows.append(f)
df = pd.concat(rows)
df.index.name = "date"
df = df.reset_index()
# 将来20日が揃っていないものは除外(2026年11月以降)
df = df.dropna(subset=["ret20", "fmin_low", "r1", "r2"])
# 底の判定
df["is_bottom"] = df.fmin_low >= df.low                      # 当日安値が翌20日間で割られない
df["near_bottom"] = df.fmin_low >= df.low * 0.97             # 割れても3%以内
df["further_dd"] = df.fmin_low / df.close - 1                # 当日終値からの追加下落(最大)
df["cum3"] = (1 + df.r0) * (1 + df.r1) * (1 + df.r2) - 1
df.to_pickle("/tmp/claude-0/s/709330790282/scratchpad/accel/events.pkl")
print(len(df), "events,", df.code.nunique(), "codes")
