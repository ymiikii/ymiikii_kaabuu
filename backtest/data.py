"""株価データの取得とキャッシュ(Yahoo Finance / 東証銘柄は「コード.T」)

- 取得した日足は data_cache/ に銘柄ごとに保存し、次回からは差分だけ取得します
- 価格は株式分割調整済み・配当は未調整 (yfinance の auto_adjust=False の Open/High/Low/Close)
- CSV を自前で用意する場合は load_csv_dir() を使ってください
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

COLS = ["Open", "High", "Low", "Close", "Volume"]
CACHE_DIR = "data_cache"
SPLIT_FACTORS = [2, 3, 4, 5, 10, 20, 100, 0.5, 0.2, 0.1]   # 未記録の分割の判定に使う比率


# ---------------- 銘柄ユニバース ----------------
def load_universe(path: str, markets: list[str] | None = None) -> pd.DataFrame:
    """JPX の上場銘柄一覧(data_j.xls)から内国株式を読み込む。
    markets: ["プライム", "スタンダード"] のように部分一致で市場を絞る"""
    if path.lower().endswith((".xls", ".xlsx")):
        df = pd.read_excel(path, dtype={"コード": str})
    else:
        df = pd.read_csv(path, dtype={"コード": str})
    col = "市場・商品区分"
    df = df[df[col].astype(str).str.contains("内国株式", na=False)]
    if markets:
        df = df[df[col].astype(str).apply(lambda s: any(m in s for m in markets))]
    df["コード"] = df["コード"].astype(str).str.strip()
    keep = [c for c in ("コード", "銘柄名", col, "33業種区分") if c in df.columns]
    return df[keep].reset_index(drop=True)


# ---------------- 価格取得 ----------------
def _ticker(code: str) -> str:
    return code if ("." in code or code.startswith("^")) else f"{code}.T"


def _clean(d: pd.DataFrame) -> pd.DataFrame:
    d = d[[c for c in COLS + ["Stock Splits"] if c in d.columns]].copy()
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    d = d[(d["Close"] > 0) & (d["Open"] > 0)]
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d["Volume"] = d["Volume"].fillna(0)
    return d


def _download(codes: list[str], start, end, batch: int = 100) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    out = {}
    for i in range(0, len(codes), batch):
        chunk = codes[i:i + batch]
        tickers = [_ticker(c) for c in chunk]
        for attempt in range(3):
            try:
                data = yf.download(tickers, start=start, end=end, group_by="ticker",
                                   auto_adjust=False, actions=True, threads=True,
                                   progress=False)
                break
            except Exception as e:  # ネットワーク・レート制限
                print(f"  download error ({attempt + 1}/3): {e}")
                time.sleep(5 * (attempt + 1))
        else:
            continue
        for c, t in zip(chunk, tickers):
            try:
                d = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                d = _clean(d)
                if len(d):
                    out[c] = d
            except Exception:
                pass
        if len(codes) > batch:
            print(f"  prices {min(i + batch, len(codes))}/{len(codes)}")
    return out


def get_prices(codes: list[str], start: str, end: str | None = None,
               cache_dir: str = CACHE_DIR, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """日足を {コード: DataFrame} で返す。キャッシュがあれば不足分だけ取得"""
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, "_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    # 終値の確定前(当日)を避けるため、昨日までを「最新」とみなす
    want_last = min(end_ts, pd.Timestamp.today().normalize() - pd.Timedelta(days=1))

    cached, full, update = {}, [], {}
    for c in codes:
        p = os.path.join(cache_dir, f"{c}.pkl")
        m = meta.get(c)
        if refresh or not os.path.exists(p) or not m or pd.Timestamp(m["start"]) > start_ts:
            full.append(c)
            continue
        d = pd.read_pickle(p)
        cached[c] = d
        if pd.Timestamp(m["fetched_to"]) < want_last - pd.Timedelta(days=3):
            update.setdefault(m["fetched_to"], []).append(c)

    end_arg = (end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    if full:
        print(f"価格を取得: {len(full)} 銘柄 ({start}〜)")
        got = _download(full, start, end_arg)
        for c in full:
            if c in got:
                cached[c] = got[c]
                got[c].to_pickle(os.path.join(cache_dir, f"{c}.pkl"))
            meta[c] = {"start": str(start_ts.date()), "fetched_to": str(want_last.date())}
    for last, cs in update.items():
        s = (pd.Timestamp(last) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        print(f"価格を差分更新: {len(cs)} 銘柄 ({s}〜)")
        got = _download(cs, s, end_arg)
        for c in cs:
            if c in got:
                d = pd.concat([cached[c], got[c]])
                d = d[~d.index.duplicated(keep="last")].sort_index()
                cached[c] = d
                d.to_pickle(os.path.join(cache_dir, f"{c}.pkl"))
            meta[c]["fetched_to"] = str(want_last.date())
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    out = {}
    for c, d in cached.items():
        d = repair(d)
        d = d.loc[(d.index >= start_ts) & (d.index <= end_ts)]
        if len(d):
            out[c] = d
    missing = [c for c in codes if c not in out]
    if missing:
        print(f"データなし: {len(missing)} 銘柄 (例: {missing[:10]})")
    return out


def repair(d: pd.DataFrame, spike: float = 2.5) -> pd.DataFrame:
    """Yahoo のデータでときどき起きる不具合を補正して OHLCV だけを返す
    1) 数日だけ未調整値などが混ざって前後と桁違い(前後11日の中央値から spike 倍以上)
       → その日を除外(売買停止扱い)
    2) 分割日なのに過去の株価が未調整のまま段差が残っている → 分割比率で過去分を調整"""
    d = d.copy()
    d[COLS] = d[COLS].astype(float)
    med = d["Close"].rolling(11, center=True, min_periods=3).median()
    ratio = d["Close"] / med
    d = d[~((ratio > spike) | (ratio < 1 / spike))]
    if "Stock Splits" in d.columns:
        sp = d["Stock Splits"].fillna(0)
        for day, f in sp[sp > 0].items():
            before = d.index < day
            if f == 1 or not before.any() or before.all():
                continue
            jump = d["Close"][~before].iloc[0] / d["Close"][before].iloc[-1]
            if 0.6 / f < jump < 1.6 / f:          # 分割の段差がそのまま残っている
                d.loc[before, ["Open", "High", "Low", "Close"]] /= f
                d.loc[before, "Volume"] *= f
    # 3) 分割情報が無いのに1日で値幅制限上ありえない段差(0.55倍以下/1.9倍以上)が続く
    #    → 典型的な分割比率に近ければ未記録の分割とみなして調整
    for _ in range(10):
        r = d["Close"] / d["Close"].shift(1)
        jumps = r[(r <= 0.55) | (r >= 1.9)]
        fixed = False
        for day, x in jumps.items():
            f = 1 / x
            k = min(SPLIT_FACTORS, key=lambda k: abs(np.log(f / k)))
            if abs(np.log(f / k)) < np.log(1.15):
                before = d.index < day
                d.loc[before, ["Open", "High", "Low", "Close"]] /= k
                d.loc[before, "Volume"] *= k
                fixed = True
                break
        if not fixed:
            break
    return d[COLS]


def load_csv_dir(path: str) -> dict[str, pd.DataFrame]:
    """自前のCSV (ファイル名=コード.csv、列: Date,Open,High,Low,Close,Volume) を読む"""
    out = {}
    for fn in sorted(os.listdir(path)):
        if fn.lower().endswith(".csv"):
            d = pd.read_csv(os.path.join(path, fn), index_col=0, parse_dates=True)
            d.columns = [c.strip().capitalize() for c in d.columns]
            out[os.path.splitext(fn)[0]] = repair(_clean(d))
    return out


def to_panel(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """{コード: 日足} → {列名: 日付×コードの表}"""
    idx = sorted(set().union(*[d.index for d in prices.values()])) if prices else []
    idx = pd.DatetimeIndex(idx)
    return {col: pd.DataFrame({c: d[col] for c, d in prices.items()}).reindex(idx)
            for col in COLS}


def is_limit_locked(o, h, lo) -> np.ndarray:
    """寄りから引けまで値段が1つ(始値=高値=安値)= ストップ高/安張り付きの目安"""
    return (o == h) & (h == lo)


def get_shares(codes: list[str], cache_dir: str = CACHE_DIR, workers: int = 4,
               stale_days: int = 30) -> dict[str, float]:
    """発行済株式数(現在値)を Yahoo から取得して {コード: 株数} で返す。
    data_cache/shares.json に保存し、stale_days 以内のものは再取得しない。
    分割調整済みの株価 × 現在の株式数 で過去の時価総額をおおまかに推定する用途"""
    import datetime as dt
    from concurrent.futures import ThreadPoolExecutor

    import yfinance as yf

    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "shares.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    today = dt.date.today()

    def fresh(c):
        v = cache.get(c)
        return v is not None and (today - dt.date.fromisoformat(v[1])).days <= stale_days

    def one(c):
        for attempt in range(3):
            try:
                s = yf.Ticker(_ticker(c)).fast_info["shares"]
                return c, float(s) if s else None
            except Exception as e:
                if "Too Many Requests" in str(e) or "RateLimit" in type(e).__name__:
                    time.sleep(30 * (attempt + 1))
                    continue
                return c, None
        return c, None

    todo = [c for c in codes if not fresh(c)]
    if todo:
        print(f"発行済株式数を取得: {len(todo)} 銘柄")
    for i in range(0, len(todo), 200):
        with ThreadPoolExecutor(workers) as ex:
            for c, s in ex.map(one, todo[i:i + 200]):
                cache[c] = [s, today.isoformat()]
        with open(path, "w") as f:
            json.dump(cache, f)
        print(f"  shares {min(i + 200, len(todo))}/{len(todo)}")
    return {c: cache[c][0] for c in codes if c in cache and cache[c][0]}
