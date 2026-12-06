import sys; sys.path.insert(0, "/home/user/ymiikii_kaabuu")
import pandas as pd
from backtest import data, engine
from backtest.strategies.ma_deviation_accel import MADeviationAccel
uni = data.load_universe("data_j.xls")
prices = data.get_prices(uni["コード"].tolist(), "2008-11-07")
sh = data.get_shares(list(prices))
prices = {c: d.assign(MarketCap=d["Close"]*sh[c]) for c, d in prices.items() if c in sh}
pats = [("基準(乖離率-20%割れ初日)", dict(mode="cross")),
        ("割れ初日 かつ 加速", dict(mode="cross_accel")),
        ("割れ初日 かつ 非加速(対照)", dict(mode="cross_noacc")),
        ("乖離率-20%以下で加速(当日-5%以下)", dict(mode="accel", last=0.05)),
        ("乖離率-20%以下で加速(当日-10%以下)", dict(mode="accel", last=0.10)),
        ("乖離率-20%以下で加速(2倍ずつ・当日-10%以下)", dict(mode="accel", accel=2.0, last=0.10))]
rows = []
for limited in (True, False):
    cfg = engine.Config(initial_cash=1e7 if limited else 1e15, fixed_amount=1e6,
                        max_positions=10 if limited else 10**6, max_volume_pct=None,
                        slippage=0.001, start="2010-01-01", min_market_cap=1e11)
    for name, p in pats:
        res = engine.run(prices, MADeviationAccel(**p), cfg)
        t = res.trades; w, l = t[t.pnl > 0], t[t.pnl <= 0]
        y = pd.to_datetime(t.entry_date)
        top3 = t.groupby(y.dt.to_period("M")).pnl.sum().sort_values(ascending=False).head(3).sum()
        eq = res.equity.equity
        rows.append({"資金制約": "あり(1000万/10銘柄)" if limited else "なし(全シグナル)", "ルール": name,
            "総利益(万円)": round(t.pnl.sum()/1e4), "回数": len(t), "勝率%": round(len(w)/len(t)*100, 1),
            "PF": round(w.pnl.sum()/-l.pnl.sum(), 2) if len(l) else None,
            "最大DD%": round((eq/eq.cummax()-1).min()*100, 1) if limited else None,
            "エントリー日数": y.nunique(), "上位3か月の利益(万円)": round(top3/1e4),
            "上位3か月を除く総利益(万円)": round((t.pnl.sum()-top3)/1e4)})
        print(rows[-1], file=sys.stderr, flush=True)
out = pd.DataFrame(rows); pd.set_option("display.width", 250)
print(out.to_string())
out.to_csv("/home/user/ymiikii_kaabuu/reports/acceleration_backtest.csv", index=False, encoding="utf-8-sig")
