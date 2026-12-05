"""成績指標の計算"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 245   # 東証の年間営業日の目安


def series_stats(eq: pd.Series) -> dict:
    eq = eq.dropna()
    if len(eq) < 2:
        return {}
    r = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    total = eq.iloc[-1] / eq.iloc[0] - 1
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if years > 0 and eq.iloc[-1] > 0 else np.nan
    dd = eq / eq.cummax() - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    down = r[r < 0].std() * np.sqrt(TRADING_DAYS)
    sharpe = r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else np.nan
    sortino = r.mean() * TRADING_DAYS / down if down > 0 else np.nan
    mdd = dd.min()
    # 最長のドローダウン期間(高値更新までの営業日数)
    under = (dd < 0).astype(int)
    runs = under.groupby((under == 0).cumsum()).sum()
    return {
        "期間": f"{eq.index[0].date()} 〜 {eq.index[-1].date()}",
        "総リターン%": round(total * 100, 2),
        "CAGR%": round(cagr * 100, 2),
        "最大ドローダウン%": round(mdd * 100, 2),
        "最長DD期間(営業日)": int(runs.max()) if len(runs) else 0,
        "年率ボラティリティ%": round(vol * 100, 2),
        "シャープレシオ": round(sharpe, 2),
        "ソルティノレシオ": round(sortino, 2),
        "カルマーレシオ": round(cagr / abs(mdd), 2) if mdd < 0 else np.nan,
    }


def trade_stats(tr: pd.DataFrame) -> dict:
    if tr is None or len(tr) == 0:
        return {"取引回数": 0}
    win = tr[tr["pnl"] > 0]
    loss = tr[tr["pnl"] <= 0]
    pf = win["pnl"].sum() / -loss["pnl"].sum() if loss["pnl"].sum() < 0 else np.inf
    avg_w = win["return_pct"].mean() if len(win) else 0.0
    avg_l = loss["return_pct"].mean() if len(loss) else 0.0
    return {
        "取引回数": int(len(tr)),
        "勝率%": round(len(win) / len(tr) * 100, 1),
        "平均損益%": round(tr["return_pct"].mean(), 2),
        "平均利益%": round(avg_w, 2),
        "平均損失%": round(avg_l, 2),
        "損益比(平均利益/平均損失)": round(avg_w / -avg_l, 2) if avg_l < 0 else np.nan,
        "プロフィットファクター": round(pf, 2),
        "期待値(円/回)": round(tr["pnl"].mean(), 0),
        "最大利益%": round(tr["return_pct"].max(), 2),
        "最大損失%": round(tr["return_pct"].min(), 2),
        "平均保有日数": round(tr["hold_days"].mean(), 1),
        "最大連敗": _max_streak(tr["pnl"] <= 0),
        "決済理由": tr["exit_reason"].value_counts().to_dict(),
    }


def _max_streak(b: pd.Series) -> int:
    best = cur = 0
    for v in b:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def yearly_returns(eq: pd.Series) -> pd.Series:
    y = eq.groupby(eq.index.year).last()
    first = eq.iloc[0]
    prev = pd.Series([first] + list(y.iloc[:-1]), index=y.index)
    return (y / prev - 1) * 100


def summarize(result, benchmark: pd.Series | None = None) -> dict:
    eq = result.equity["equity"]
    out = {"ストラテジー": result.strategy}
    out.update(series_stats(eq))
    out["平均保有銘柄数"] = round(result.equity["positions"].mean(), 2)
    out["投資比率%(平均)"] = round((result.equity["market_value"] / eq).mean() * 100, 1)
    out.update(trade_stats(result.trades))
    out["見送り件数"] = result.extra.get("skipped", {})
    if benchmark is not None and len(benchmark):
        b = benchmark.reindex(eq.index).ffill().dropna()
        bs = series_stats(b)
        out["ベンチマーク"] = {k: v for k, v in bs.items() if k != "期間"}
    return out
