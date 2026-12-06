"""複数銘柄から作る補助指標(各銘柄の日足に列として追加する)"""
from __future__ import annotations

import os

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


# ---------------- 市場全体の乖離率(第2シグナル用) ----------------
def market_deviation(prices: dict[str, pd.DataFrame], ma: int = 25,
                     min_cap: float | None = None) -> pd.Series:
    """市場乖離率 = その日の全銘柄(min_cap 指定時は推定時価総額が下限以上の銘柄)の
    ma日移動平均乖離率の中央値。業種では分けない。
    注意: ユニバースは現在の上場銘柄だけなので、過去ほど銘柄数が少ない(生存者バイアス)"""
    C = pd.DataFrame({c: d["Close"] for c, d in prices.items()}).sort_index()
    dev = C / C.rolling(ma, min_periods=int(ma * 0.8)).mean() - 1
    if min_cap:
        mc = pd.DataFrame({c: d["MarketCap"] for c, d in prices.items() if "MarketCap" in d})
        dev = dev.where(mc.reindex_like(dev) >= min_cap)
    return dev.median(axis=1)


def dividend_adjusted_close(close: pd.Series, dividends: pd.Series) -> pd.Series:
    """配当落ち日(dividends の index、金額は close と同じ単位)の前日終値に対する配当の比率で
    それより前の終値を引き下げる(Yahoo の Adj Close と同じ後方調整)"""
    close = close.sort_index()
    factor = pd.Series(1.0, index=close.index)
    for day, amt in dividends.items():
        prev = close.loc[close.index < day]
        if not len(prev) or not amt or day > close.index[-1]:
            continue
        f = 1 - float(amt) / float(prev.iloc[-1])
        factor.loc[close.index < day] *= f
    return close * factor


def topix_etf_dividends(close: pd.Series, cache_dir: str = "data_cache",
                        refresh: bool = False) -> pd.DataFrame:
    """1306(TOPIX連動ETF)の分配金を「権利落ち日・金額(close と同じ単位)」で返す。

    - 金額: yfinance の Ticker('1306.T').dividends(2013年以降のみ)。
      2013〜2015年分は分割(2026-03-30 の 1:10)が未調整なので 1/10 にする
      (2016年以降は調整済み。repair() 後の株価は全期間で実際の1/10の単位)。
      2012年以前は Yahoo に記録がないので、2013年以降の分配利回りの中央値 × 権利落ち前日終値で推定
    - 日付: 1306 の決算日(=権利確定日)は毎年 7/10(休日なら前営業日)。
      Yahoo の日付は確定日なので、権利落ち日 = 確定日の2営業日前(2019-07-16 の T+2 移行前)/
      1営業日前(移行後)に直す
    結果は cache_dir/1306_dividends.csv に保存し、次回はそれを使う"""
    path = os.path.join(cache_dir, "1306_dividends.csv")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path, parse_dates=["ex_date"])
    import yfinance as yf

    raw = yf.Ticker("1306.T").dividends
    raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
    days = close.sort_index().index
    rows = []
    for y in range(days[0].year, days[-1].year + 1):
        rec = days[days <= pd.Timestamp(f"{y}-07-10")]
        if not len(rec) or rec[-1].year != y:
            continue
        rec = rec[-1]
        lag = 2 if rec < pd.Timestamp("2019-07-16") else 1
        pos = days.get_loc(rec) - lag
        if pos <= 0 or pos >= len(days):
            continue
        ex = days[pos]
        amt = raw[raw.index.year == y]
        if len(amt):
            v = float(amt.iloc[0]) / (10 if y <= 2015 else 1)
            src = "yfinance" + ("(1/10換算)" if y <= 2015 else "")
        else:
            v, src = None, "推定"
        rows.append({"year": y, "ex_date": ex, "amount": v, "source": src,
                     "prev_close": float(close.loc[close.index < ex].iloc[-1])})
    df = pd.DataFrame(rows)
    known = df["amount"].notna()
    med_yield = (df.loc[known, "amount"] / df.loc[known, "prev_close"]).median()
    df.loc[~known, "amount"] = df.loc[~known, "prev_close"] * med_yield
    df["yield"] = df["amount"] / df["prev_close"]
    os.makedirs(cache_dir, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def add_series(prices: dict[str, pd.DataFrame], series: pd.Series,
               col: str) -> dict[str, pd.DataFrame]:
    """全銘柄に共通の日次系列(市場乖離率など)を列として追加する"""
    return {c: d.assign(**{col: series.reindex(d.index)}) for c, d in prices.items()}
