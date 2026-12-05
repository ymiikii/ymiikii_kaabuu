"""複数銘柄から作る補助指標(各銘柄の日足に列として追加する)"""
from __future__ import annotations

import pandas as pd


def add_sector_deviation(prices: dict[str, pd.DataFrame], sectors: dict[str, str],
                         ma: int = 25, min_cap: float | None = None,
                         col: str = "SectorDev") -> dict[str, pd.DataFrame]:
    """業種乖離率 = 同じ33業種の銘柄の「ma日移動平均乖離率」の中央値(自分も含む)。
    min_cap を指定すると、その日の推定時価総額(MarketCap列)が下限以上の銘柄だけで計算。
    業種全体が売られている局面か、個別の悪材料かを見分ける用途"""
    C = pd.DataFrame({c: d["Close"] for c, d in prices.items()}).sort_index()
    dev = C / C.rolling(ma, min_periods=int(ma * 0.8)).mean() - 1
    if min_cap:
        mc = pd.DataFrame({c: d["MarketCap"] for c, d in prices.items() if "MarketCap" in d})
        dev = dev.where(mc.reindex_like(dev) >= min_cap)
    sec = pd.Series({c: sectors.get(c) for c in C.columns}).dropna()
    med = {s: dev[list(cols)].median(axis=1) for s, cols in sec.groupby(sec).groups.items()}
    out = {}
    for c, d in prices.items():
        s = sectors.get(c)
        out[c] = d.assign(**{col: med[s].reindex(d.index)}) if s in med else d
    return out
