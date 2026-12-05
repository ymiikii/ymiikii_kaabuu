#!/usr/bin/env python3
"""
東証銘柄の「節目(直近高値)接近・ブレイク」スクリーナー
ミネルヴィニ流 (トレンドテンプレート + VCP的な収縮) の簡易版

準備:
  pip install yfinance pandas numpy xlrd openpyxl
  JPX公式の上場銘柄一覧(data_j.xls)をダウンロードして同じフォルダに置く
  https://www.jpx.co.jp/markets/statistics-equities/misc/01.html

実行例:
  python breakout_screener.py --universe data_j.xls
  python breakout_screener.py --universe data_j.xls --trend --min-cap 50000000000
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")


# ---- VCPスコア設定(合計100点)。配点と閾値はここで調整できます ----
SCORE = {
    "w_depth": 30, "depth_best": 0.30, "depth_worst": 1.00,   # 収縮率(区間3÷区間1)
    "w_mono": 15,                                              # 区間1>2>3の単調な縮小
    "w_vol": 25, "vol_best": 0.60, "vol_worst": 1.10,         # 出来高比(直近10日÷50日)
    "w_tight": 15, "tight_best": 0.50, "tight_worst": 1.00,   # 日中値幅比(直近10日÷その前50日)
    "w_near": 15,                                              # 節目までの近さ
}


def _lin(x, best, worst):
    """小さいほど良い指標を 0〜1 に変換(best以下=1, worst以上=0)"""
    if x is None or pd.isna(x):
        return 0.0
    return float(np.clip((worst - x) / (worst - best), 0, 1))


def segments(df):
    """直近60営業日を20日×3区間に分け、各区間の値幅率(%)を返す(古い順)"""
    out = []
    for k in (3, 2, 1):
        s = df.iloc[len(df) - 20 * k: len(df) - 20 * (k - 1)]
        out.append((s["High"].max() - s["Low"].min()) / s["High"].max() * 100)
    return out


def vcp_score(seg, vol_ratio, tight, gap, status, near):
    """収縮・出来高・値動き・節目の近さを100点満点で採点。(合計, 内訳, 収縮率)"""
    P = SCORE
    ratio = seg[2] / seg[0] if seg[0] > 0 else np.nan
    mono = int(seg[0] > seg[1]) + int(seg[1] > seg[2])
    if status == "ブレイク":
        near_f = 1.0
    elif status == "接近":
        near_f = float(np.clip(1 - (-gap) / near, 0, 1))
    else:
        near_f = 0.0
    pts = {
        "点_収縮": P["w_depth"] * _lin(ratio, P["depth_best"], P["depth_worst"]),
        "点_単調": P["w_mono"] * mono / 2,
        "点_出来高": P["w_vol"] * _lin(vol_ratio, P["vol_best"], P["vol_worst"]),
        "点_値動き": P["w_tight"] * _lin(tight, P["tight_best"], P["tight_worst"]),
        "点_節目": P["w_near"] * near_f,
    }
    return int(round(sum(pts.values()))), {k: round(v, 1) for k, v in pts.items()}, ratio


def find_universe(path):
    """指定ファイルが無ければ data_j* / *.xls* を自動で探す"""
    import glob
    import os
    if os.path.exists(path):
        return path
    cands = sorted(glob.glob("data_j*") + glob.glob("*.xls") + glob.glob("*.xlsx"))
    if cands:
        print(f"{path} が見つからないため {cands[0]} を使います")
        return cands[0]
    raise SystemExit(
        f"銘柄一覧が見つかりません: {path}\n"
        f"リポジトリ直下のファイル: {sorted(os.listdir('.'))}"
    )


def load_universe(path):
    """JPXの銘柄一覧から内国株式のコード・銘柄名を取得"""
    path = find_universe(path)
    if path.lower().endswith((".xls", ".xlsx")):
        df = pd.read_excel(path, dtype={"コード": str})
    else:
        df = pd.read_csv(path, dtype={"コード": str})
    if "市場・商品区分" not in df.columns or "コード" not in df.columns:
        raise SystemExit(f"銘柄一覧の列名が想定と違います: {list(df.columns)}")
    df = df[df["市場・商品区分"].str.contains("内国株式", na=False)]
    df["コード"] = df["コード"].str.strip()
    if "33業種区分" in df.columns:
        df["業種"] = df["33業種区分"].astype(str).str.strip().replace({"-": np.nan, "nan": np.nan})
    else:
        df["業種"] = np.nan
    return df[["コード", "銘柄名", "業種"]].reset_index(drop=True)


def download_prices(codes, batch=100):
    """Yahoo Financeから2年分の日足を取得 {code: DataFrame}(RSの12か月計算に必要)"""
    out = {}
    for i in range(0, len(codes), batch):
        chunk = codes[i:i + batch]
        tickers = [f"{c}.T" for c in chunk]
        try:
            data = yf.download(
                tickers, period="2y", group_by="ticker",
                auto_adjust=False, threads=True, progress=False,
            )
        except Exception as e:
            print(f"download error: {e}")
            continue
        for c, t in zip(chunk, tickers):
            try:
                d = data[t].dropna(subset=["Close"])
                if len(d) > 0:
                    out[c] = d
            except Exception:
                pass
        print(f"  prices {min(i + batch, len(codes))}/{len(codes)}")
    return out


def rs_raw(df):
    """RSスコア = 2×3か月 + 1×6か月 + 1×9か月 + 1×12か月 のリターン(調整後終値)
    履歴が12か月に満たない銘柄はNaN"""
    if "Adj Close" not in df.columns:
        return np.nan
    s = df["Adj Close"].dropna()
    if len(s) < 2:
        return np.nan
    last, cur = s.index[-1], s.iloc[-1]
    rets = []
    for m in (3, 6, 9, 12):
        t = last - pd.DateOffset(months=m)
        if s.index[0] > t:
            return np.nan
        base = s.asof(t)
        if pd.isna(base) or base <= 0:
            return np.nan
        rets.append(cur / base - 1)
    r3, r6, r9, r12 = rets
    return 2 * r3 + r6 + r9 + r12


def rs_history(prices, days=60):
    """全銘柄の RS(1〜99) を直近days営業日分まとめて計算(調整後終値)。
    戻り値: (RSの表[行=日付、列=コード。履歴不足はNaN], 生スコアの表)"""
    adj = pd.DataFrame({c: d["Adj Close"] for c, d in prices.items()
                        if "Adj Close" in d.columns})
    adj = adj[~adj.index.duplicated(keep="last")].sort_index().ffill()
    D = adj.index[-days:]
    cur = adj.loc[D]

    def ret(m):
        T = D - pd.DateOffset(months=m)
        base = adj.reindex(T, method="ffill")
        base.index = D
        return cur / base - 1

    score = 2 * ret(3) + ret(6) + ret(9) + ret(12)
    rs = (score.rank(axis=1, pct=True) * 99).round().clip(1, 99)
    return rs, score


def analyze(df, lookback, near):
    """価格条件の判定。条件外ならNone"""
    df = df.tail(252)
    if len(df) < 210:
        return None
    c, h, lo, v = df["Close"], df["High"], df["Low"], df["Volume"]
    close = c.iloc[-1]

    # --- トレンドテンプレート(簡易) ---
    ma50 = c.rolling(50).mean().iloc[-1]
    ma150 = c.rolling(150).mean().iloc[-1]
    ma200s = c.rolling(200).mean()
    ma200, ma200_prev = ma200s.iloc[-1], ma200s.iloc[-22]
    hi52, lo52 = h.max(), lo.min()
    trend_ok = bool(
        close > ma150 > ma200 and close > ma50
        and ma200 > ma200_prev
        and close >= lo52 * 1.30
        and close >= hi52 * 0.75
    )

    # --- 節目(直近lookback日の高値。当日は除く) ---
    pivot = h.iloc[-(lookback + 1):-1].max()
    gap = close / pivot - 1  # 負なら節目の下
    vol_avg = v.iloc[-51:-1].mean()
    vol_ratio = v.iloc[-1] / vol_avg if vol_avg > 0 else np.nan

    if 0 < gap <= near and vol_ratio >= 1.5:
        status = "ブレイク"
    elif -near <= gap <= 0:
        status = "接近"
    elif gap > near:
        status = "伸びすぎ"
    else:
        return None

    # --- VCP的な収縮・出来高・値動き(数値化してスコアにする) ---
    seg = segments(df)
    v50 = v.iloc[-51:-1].mean()
    vol10 = v.iloc[-11:-1].mean() / v50 if v50 > 0 else np.nan   # 当日を除く直近10日
    dr = (h - lo) / c                                            # 日中値幅率
    t_prev = dr.iloc[-61:-11].mean()
    tight = dr.iloc[-11:-1].mean() / t_prev if t_prev > 0 else np.nan
    score, pts, ratio = vcp_score(seg, vol10, tight, gap, status, near)

    out = {
        "現在値": round(close, 1),
        "節目": round(pivot, 1),
        "あと%": round(gap * 100, 1),
        "出来高倍率": round(vol_ratio, 1),
        "状態": status,
        "トレンドOK": trend_ok,
        "値幅1%": round(seg[0], 1),
        "値幅2%": round(seg[1], 1),
        "値幅3%": round(seg[2], 1),
        "収縮率": round(ratio, 2) if not np.isnan(ratio) else np.nan,
        "出来高比": round(vol10, 2) if not np.isnan(vol10) else np.nan,
        "スコア": score,
        "売買代金(50日平均)": c.iloc[-50:].mul(v.iloc[-50:]).mean(),
    }
    out.update(pts)
    return out


def explain_stock(code, name, df, rs_val, a, cap):
    """指定銘柄が、カードの各条件を満たしたか/満たさなかったかを1行ずつログに出す"""
    ok = lambda b_: "✓" if b_ else "✗"
    print(f"\n===== 診断: {code} {name} =====")
    if df is None:
        print("  株価を取得できませんでした(Yahoo側にデータがない、または取得失敗)")
        return
    d = df.tail(252)
    if len(d) < 210:
        print(f"  株価の履歴が短すぎます({len(d)}営業日)。判定には約210営業日が必要です")
        return
    c, h, lo, v = d["Close"], d["High"], d["Low"], d["Volume"]
    close = c.iloc[-1]
    print(f"  最終日: {d.index[-1]:%Y-%m-%d} 終値 {close:,.1f}")

    # 1) RS
    if pd.isna(rs_val):
        print("  [1] RS: 算出できません(上場から12か月未満など) ✗")
    else:
        print(f"  [1] RS {rs_val:.0f}(基準 {a.min_rs:.0f}以上) {ok(rs_val >= a.min_rs)}")

    # 2) トレンドテンプレート
    ma50, ma150 = c.rolling(50).mean().iloc[-1], c.rolling(150).mean().iloc[-1]
    ma200s = c.rolling(200).mean()
    ma200, ma200p = ma200s.iloc[-1], ma200s.iloc[-22]
    hi52, lo52 = h.max(), lo.min()
    conds = [
        (f"終値 > 150日線 > 200日線 ({close:,.0f} / {ma150:,.0f} / {ma200:,.0f})", close > ma150 > ma200),
        (f"終値 > 50日線 ({close:,.0f} / {ma50:,.0f})", close > ma50),
        (f"200日線が1か月前より上 ({ma200:,.0f} / {ma200p:,.0f})", ma200 > ma200p),
        (f"52週安値の1.3倍以上 (安値比 {close / lo52 - 1:+.1%})", close >= lo52 * 1.30),
        (f"52週高値の75%以上 (高値比 {close / hi52 - 1:+.1%})", close >= hi52 * 0.75),
    ]
    req = "必須" if a.trend else "参考(--trend未指定)"
    print(f"  [2] トレンドテンプレート({req})")
    for txt, b_ in conds:
        print(f"      {ok(b_)} {txt}")

    # 3) 売買代金
    val = c.iloc[-50:].mul(v.iloc[-50:]).mean()
    print(f"  [3] 売買代金(50日平均) {val / 1e8:,.1f}億円(基準 {a.min_value / 1e8:,.1f}億円以上) {ok(val >= a.min_value)}")

    # 4) 節目との位置
    pivot = h.iloc[-(a.lookback + 1):-1].max()
    gap = close / pivot - 1
    v50 = v.iloc[-51:-1].mean()
    vr = v.iloc[-1] / v50 if v50 > 0 else float("nan")
    print(f"  [4] 節目(直近{a.lookback}日高値) {pivot:,.1f} / 終値との差 {gap:+.1%} / 当日出来高 {vr:.1f}倍")
    if 0 < gap <= a.near and vr >= 1.5:
        st, why = "ブレイク", ""
    elif -a.near <= gap <= 0:
        st, why = "接近", ""
    elif gap > a.near:
        st, why = "伸びすぎ", ""
    elif gap > 0:
        st, why = None, f"節目を上抜けたが、当日出来高が基準(1.5倍)未満({vr:.1f}倍)のため『ブレイク』と認められず対象外"
    else:
        st, why = None, f"節目より{a.near:.0%}を超えて下にあるため対象外(差 {gap:+.1%})"
    print(f"      判定: {st if st else '対象外 ✗'}" + (f"  ← {why}" if why else ""))

    # 5) 時価総額・スコア
    if cap is None:
        print("  [5] 時価総額: 未取得(キャッシュなし)")
    else:
        print(f"  [5] 時価総額 {cap / 1e8:,.0f}億円(基準 {a.min_cap / 1e8:,.0f}億円以上) {ok(cap >= a.min_cap)}")
    r = analyze(df, a.lookback, a.near)
    if r is not None:
        print(f"  [6] スコア {r['スコア']}(下限 {a.min_score:.0f}) {ok(r['スコア'] >= a.min_score)}"
              f" / 収縮率 {r['収縮率']} / 出来高比 {r['出来高比']}")
    fails = []
    if not pd.isna(rs_val) and rs_val < a.min_rs: fails.append("RS")
    if a.trend and not all(b_ for _, b_ in conds): fails.append("トレンドテンプレート")
    if val < a.min_value: fails.append("売買代金")
    if st is None: fails.append("節目との位置")
    if cap is not None and cap < a.min_cap: fails.append("時価総額")
    if r is not None and r["スコア"] < a.min_score: fails.append("スコア下限")
    print("  → 結論: " + ("すべての条件を満たしています(カードに出るはず)" if not fails
                       else "満たさなかった条件: " + "、".join(fails)))


def trend_and_value(df):
    """トレンドテンプレートの成否と売買代金(50日平均)。analyze内の判定と同じ式"""
    d = df.tail(252)
    if len(d) < 210:
        return False, 0.0
    c, h, lo, v = d["Close"], d["High"], d["Low"], d["Volume"]
    close = c.iloc[-1]
    ma50, ma150 = c.rolling(50).mean().iloc[-1], c.rolling(150).mean().iloc[-1]
    m200 = c.rolling(200).mean()
    ok = bool(close > ma150 > m200.iloc[-1] and close > ma50
              and m200.iloc[-1] > m200.iloc[-22]
              and close >= lo.min() * 1.30 and close >= h.max() * 0.75)
    return ok, float(c.iloc[-50:].mul(v.iloc[-50:]).mean())


def past_breakout(df, lookback, near, days):
    """直近days営業日のうち一度でも『ブレイク』判定(節目超 かつ 節目から+near以内 かつ
    当日出来高が50日平均の1.5倍以上)となった日があれば、情報を返す。なければNone。
    dist = 現在の終値から直近lookback日高値までの上昇率(%)(高値圏にいれば0に近い)"""
    d = df.tail(252)
    if len(d) < lookback + 51:
        return None
    h, c, v = d["High"], d["Close"], d["Volume"]
    pivot = h.rolling(lookback).max().shift(1)       # 当日を除く直近lookback日の高値
    gap = c / pivot - 1
    vr = v / v.rolling(50).mean().shift(1)           # 当日出来高 ÷ 直前50日平均
    hit = ((gap > 0) & (gap <= near) & (vr >= 1.5)).iloc[-days:]
    if not hit.any():
        return None
    high = h.iloc[-lookback:].max()
    return {"date": hit[hit].index[-1], "dist": (high / c.iloc[-1] - 1) * 100}


def get_cap(code, prices, cap_cache, budget):
    """保存済みの時価総額を返す。無ければ取得(1回の実行で最大budget['max']件、制限中は取得しない)"""
    if code in cap_cache:
        return cap_cache[code]
    cap_cache[code] = np.nan
    if budget["n"] < budget["max"] and time.time() >= _RL["until"]:
        budget["n"] += 1
        try:
            cap_cache[code] = market_cap(code, prices[code]["Close"].iloc[-1])
        except RateLimited:
            _RL["until"] = time.time() + 60
        time.sleep(0.3)
    return cap_cache[code]


_errors = []


def _note(code, what, e):
    if len(_errors) < 5:
        _errors.append(f"{code} {what}: {type(e).__name__}: {e}")


class RateLimited(Exception):
    """Yahoo Financeのアクセス制限(Too Many Requests)"""


_RL = {"until": 0.0}   # この時刻までは追加の取得を控える(制限を受けた直後の休止)


def _is_rl(e):
    return "RateLimit" in type(e).__name__ or "Too Many Requests" in str(e)


def market_cap(code, price):
    """時価総額(円)。fast_info → 発行済株式数×株価 → info の順に試す。
    取得失敗はNaN、アクセス制限を受けたときはRateLimitedを送出"""
    t = yf.Ticker(f"{code}.T")
    cap = np.nan
    try:
        fi = t.fast_info
        for key in ("market_cap", "marketCap"):
            try:
                v = fi[key]
                if v and v > 0:
                    cap = float(v)
                    break
            except Exception as e:
                if _is_rl(e):
                    raise
        if np.isnan(cap):
            sh = fi["shares"]
            if sh and sh > 0:
                cap = float(sh) * float(price)
    except Exception as e:
        if _is_rl(e):
            raise RateLimited() from e
        _note(code, "fast_info", e)
    if np.isnan(cap):
        try:
            v = t.info.get("marketCap")
            if v and v > 0:
                cap = float(v)
        except Exception as e:
            if _is_rl(e):
                raise RateLimited() from e
            _note(code, "info", e)
    return cap


def fundamentals(code, price, cap_hint=None):
    """時価総額と直近四半期の営業利益前年同期比(取得できない場合はNaN)。
    cap_hint(保存済みの時価総額)があれば、時価総額は再取得しない。
    アクセス制限を受けたら60秒間は取得を控える"""
    cap = cap_hint if cap_hint is not None and not pd.isna(cap_hint) else np.nan
    if np.isnan(cap) and time.time() >= _RL["until"]:
        try:
            cap = market_cap(code, price)
        except RateLimited:
            _RL["until"] = time.time() + 60
    growth = np.nan
    if time.time() >= _RL["until"]:
        try:
            q = yf.Ticker(f"{code}.T").quarterly_income_stmt
            if "Operating Income" in q.index and q.shape[1] >= 5:
                row = q.loc["Operating Income"].dropna()
                if len(row) >= 5 and row.iloc[4] > 0:
                    growth = (row.iloc[0] / row.iloc[4] - 1) * 100
        except Exception as e:
            if _is_rl(e):
                _RL["until"] = time.time() + 60
            else:
                _note(code, "income", e)
    return cap, growth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--universe", required=True, help="JPX銘柄一覧(data_j.xls)")
    p.add_argument("--min-cap", type=float, default=50e9, help="最低時価総額(円)")
    p.add_argument("--lookback", type=int, default=60, help="節目を決める日数")
    p.add_argument("--near", type=float, default=0.05, help="節目からの許容幅")
    p.add_argument("--trend", action="store_true", help="トレンドテンプレート必須")
    p.add_argument("--min-value", type=float, default=2e8,
                   help="売買代金(50日平均)の下限(円)")
    p.add_argument("--min-rs", type=float, default=70, help="RSの下限(1-99)")
    p.add_argument("--keep-unknown-cap", action="store_true",
                   help="時価総額を取得できなかった銘柄も残す")
    p.add_argument("--min-score", type=float, default=0, help="スコアの下限(0-100)")
    p.add_argument("--break-days", type=int, default=10, help="過去ブレイクを調べる営業日数(2週間=10)")
    p.add_argument("--dev-n", type=int, default=10, help="25日線乖離率ワーストの表示件数")
    p.add_argument("--dev-min-cap", type=float, default=300e9,
                   help="25日線乖離率ワーストの対象とする最低時価総額(円)")
    p.add_argument("--explain", default="",
                   help="診断する銘柄コード(カンマ区切り。例: 6532,7203)")
    p.add_argument("--no-sector", action="store_true", help="セクターRSを計算しない")
    p.add_argument("--sector-min-cap", type=float, default=30e9,
                   help="セクターRSの対象とする最低時価総額(円)")
    p.add_argument("--sector-min-n", type=int, default=5,
                   help="業種の構成銘柄がこの数未満なら除外")
    p.add_argument("--cap-cache", default="market_caps.json", help="時価総額キャッシュ")
    p.add_argument("--cap-refresh", type=int, default=300,
                   help="1回の実行で更新する古いキャッシュの件数")
    p.add_argument("--cap-time-limit", type=float, default=45,
                   help="時価総額取得の制限時間(分)")
    p.add_argument("--leader-rs", type=float, default=95,
                   help="末尾のリストに載せるRSの下限(時価総額は--min-capと共通)")
    p.add_argument("--out", default="breakout_list.csv")
    p.add_argument("--html", default=None, help="スマホ表示用HTMLの出力先")
    a = p.parse_args()

    uni = load_universe(a.universe)
    names = dict(zip(uni["コード"], uni["銘柄名"]))
    print(f"対象 {len(uni)} 銘柄 / 株価取得中...")
    prices = download_prices(list(uni["コード"]))
    print(f"株価を取得できた銘柄: {len(prices)} / {len(uni)}")

    # RS: 全銘柄のスコアをパーセンタイル順位に変換(1〜99)
    rs_hist, score_df = rs_history(prices, 120)
    raw_last = score_df.iloc[-1]
    rs = rs_hist.iloc[-1].dropna()
    print(f"RSを算出できた銘柄: {len(rs)} / {len(prices)}")

    # セクターRS(東証33業種): 時価総額キャッシュを更新し、業種内中央値を業種間で順位付け
    sector = None
    cap_seed = {}
    sector_of = dict(zip(uni["コード"], uni["業種"]))
    if a.no_sector or uni["業種"].notna().sum() == 0:
        print("セクターRSをスキップします(--no-sector または業種区分なし)")
    else:
        caps = load_caps(a.cap_cache)
        caps = update_caps(caps, list(prices), prices, a.cap_cache,
                           stale_days=30, refresh_max=a.cap_refresh,
                           time_limit_min=a.cap_time_limit)
        cap_seed = {c: v[0] for c, v in caps.items() if v and v[0] is not None}
        sec_rs, sec_med, members, excluded = sector_rs_history(
            score_df, sector_of, cap_seed, a.sector_min_cap, a.sector_min_n)
        if sec_rs is None:
            print("セクターRS: 対象業種がありません(時価総額の取得状況を確認してください)")
        else:
            order = list(sec_rs.iloc[-1].dropna().index)
            order.sort(key=lambda k: (-sec_rs[k].iloc[-1], -sec_med[k].iloc[-1]))
            sector = {
                "rs": sec_rs, "order": order,
                "members": {k: len(v) for k, v in members.items()},
                "top": sector_top_stocks(members, rs_hist, score_df, names),
                "excluded": excluded,
                "coverage": (len(cap_seed), len(prices)),
                "min_cap": a.sector_min_cap, "min_n": a.sector_min_n,
            }
            sec_rs.to_csv(a.out.replace(".csv", "_sector.csv"), encoding="utf-8-sig")
            print(f"セクターRS: {len(order)}業種 / 除外(構成{a.sector_min_n}社未満): "
                  f"{[k for k, _ in excluded]}")

    for code in [x.strip() for x in a.explain.split(",") if x.strip()]:
        explain_stock(code, names.get(code, ""), prices.get(code), rs.get(code, np.nan),
                      a, cap_seed.get(code))

    # 1次: 価格条件・RSで絞る(時価総額取得は重いので後回し)
    rows = []
    for code, df in prices.items():
        if code not in rs.index or rs[code] < a.min_rs:
            continue
        r = analyze(df, a.lookback, a.near)
        if r is None:
            continue
        r["RS"] = int(rs[code])
        h = rs_hist[code]
        for lab, k in (("RS_30日前", 31), ("RS_60日前", 61), ("RS_90日前", 91)):
            v = h.iloc[-k] if len(h) >= k else np.nan   # 営業日ベース(k-1営業日前)
            r[lab] = int(v) if not pd.isna(v) else np.nan
        if r["スコア"] < a.min_score:
            continue
        if a.trend and not r["トレンドOK"]:
            continue
        if r["売買代金(50日平均)"] < a.min_value:
            continue
        r.update({"コード": code, "銘柄名": names.get(code, "")})
        rows.append(r)
    print(f"RS{a.min_rs:.0f}以上かつ価格条件を通過: {len(rows)} 銘柄 / 時価総額・業績を取得中...")

    # 2次: 時価総額・営業利益の伸び
    final = []
    cap_unknown = small = cap_filled = 0
    cap_cache = dict(cap_seed)
    for r in rows:
        hint = cap_seed.get(r["コード"])
        cap, g = fundamentals(r["コード"], r["現在値"], hint)
        if hint is not None:
            cap_filled += 1   # 保存済みの時価総額を使用(再取得しない)
        cap_cache[r["コード"]] = cap
        time.sleep(0.3)  # 負荷を抑える
        if np.isnan(cap):
            cap_unknown += 1
            if not a.keep_unknown_cap:
                continue
            r["時価総額(億円)"] = np.nan
        elif cap < a.min_cap:
            small += 1
            continue
        else:
            r["時価総額(億円)"] = round(cap / 1e8)
        r["営業利益YoY%"] = round(g, 1) if not np.isnan(g) else np.nan
        final.append(r)
    if cap_filled:
        print(f"保存済みの時価総額を使用: {cap_filled}件")
    print(f"時価総額が基準未満で除外: {small} / 時価総額を取得できず: {cap_unknown}"
          + ("(残した)" if a.keep_unknown_cap else "(除外した)"))
    for e in _errors:
        print("  取得エラー例:", e)

    # RS上位 × 時価総額 のリスト(価格条件は問わず、全銘柄が対象)
    top = rs[rs >= a.leader_rs]
    print(f"RS{a.leader_rs:.0f}以上: {len(top)} 銘柄 / 時価総額を確認中...")
    leaders, l_unknown = [], 0
    for code in top.index:
        if code not in cap_cache:
            cap_cache[code] = np.nan
            if time.time() >= _RL["until"]:
                try:
                    cap_cache[code] = market_cap(code, prices[code]["Close"].iloc[-1])
                except RateLimited:
                    _RL["until"] = time.time() + 60
                time.sleep(0.3)
        cap = cap_cache[code]
        if np.isnan(cap):
            l_unknown += 1
            if not a.keep_unknown_cap:
                continue
        elif cap < a.min_cap:
            continue
        leaders.append((code, names.get(code, ""), rs[code], raw_last.get(code, np.nan)))
    leaders.sort(key=lambda x: (-x[2], -(x[3] if not pd.isna(x[3]) else -1e9)))
    leaders = [(c, n) for c, n, _, _ in leaders]
    title = f"RS{a.leader_rs:.0f}以上 × 時価総額{a.min_cap / 1e8:,.0f}億円以上"
    print(f"{title}: {len(leaders)} 銘柄(時価総額を取得できず: {l_unknown})")
    for c, n in leaders:
        print(f"  {c} {n}")
    lead = {"title": title, "items": leaders, "unknown": 0 if a.keep_unknown_cap else l_unknown}

    # --- 過去ブレイク: 直近break_days営業日に一度でもブレイク判定(RS・トレンド・売買代金・時価総額はカードと同じ条件) ---
    budget = {"n": 0, "max": 150}
    past = []
    for code, df in prices.items():
        if code not in rs.index or rs[code] < a.min_rs:
            continue
        pb = past_breakout(df, a.lookback, a.near, a.break_days)
        if pb is None:
            continue
        ok_trend, val = trend_and_value(df)
        if (a.trend and not ok_trend) or val < a.min_value:
            continue
        cap = get_cap(code, prices, cap_cache, budget)
        if np.isnan(cap):
            if not a.keep_unknown_cap:
                continue
        elif cap < a.min_cap:
            continue
        past.append((code, names.get(code, ""), pb["dist"], pb["date"]))
    past.sort(key=lambda x: x[2])
    print(f"過去ブレイク(直近{a.break_days}営業日): {len(past)} 銘柄")
    for c, n, d_, dt_ in past:
        print(f"  {c} {n} 高値まで{d_:+.1f}% (ブレイク日 {dt_:%m/%d})")

    # --- 25日移動平均乖離率ワースト ---
    devs = sorted((df["Close"].iloc[-1] / df["Close"].iloc[-25:].mean() - 1, code)
                  for code, df in prices.items() if len(df) >= 25)
    dev_items = []
    for d_, code in devs:
        if len(dev_items) >= a.dev_n or pd.isna(d_):
            break
        cap = get_cap(code, prices, cap_cache, budget)
        if np.isnan(cap):
            if not a.keep_unknown_cap:
                continue
        elif cap < a.dev_min_cap:
            continue
        dev_items.append((code, names.get(code, ""), d_ * 100))
    print(f"25日移動平均乖離率ワースト{a.dev_n}(時価総額{a.dev_min_cap / 1e8:,.0f}億円以上)")
    for c, n, d_ in dev_items:
        print(f"  {c} {n} {d_:+.1f}%")
    extra = {"past": past, "break_days": a.break_days,
             "dev": {"items": dev_items, "n": a.dev_n, "min_cap": a.dev_min_cap}}

    if not final:
        print("該当なし")
        if a.html:
            write_html(pd.DataFrame(), a.html, prices, a.lookback, rs_hist, lead, sector,
                       cap_excluded=0 if a.keep_unknown_cap else cap_unknown, extra=extra)
        return
    res = pd.DataFrame(final)
    res["_o"] = res["状態"].map({"ブレイク": 0, "接近": 1, "伸びすぎ": 2})
    res = res.sort_values(["_o", "スコア"], ascending=[True, False])
    cols = ["コード", "銘柄名", "状態", "スコア", "RS", "RS_30日前", "RS_60日前",
            "RS_90日前", "現在値", "節目", "あと%",
            "値幅1%", "値幅2%", "値幅3%", "収縮率", "出来高比", "出来高倍率",
            "営業利益YoY%", "時価総額(億円)", "トレンドOK",
            "点_収縮", "点_単調", "点_出来高", "点_値動き", "点_節目"]
    res = res[cols]
    res.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(res.drop(columns=[c for c in res.columns if c.startswith("点_")]).to_string(index=False))
    print(f"\n{len(res)} 件 -> {a.out}")
    if a.html:
        write_html(res, a.html, prices, a.lookback, rs_hist, lead, sector,
               cap_excluded=0 if a.keep_unknown_cap else cap_unknown, extra=extra)


def make_chart(df, lookback, bars=120):
    """日足チャート(ローソク足+MA50/150/200+節目+出来高)をPNG(base64)で返す。
    日本語フォント不要にするため、画像内の文字は英数字のみ。失敗時はNone"""
    try:
        import base64
        import io
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        d = df.copy()
        for n in (50, 150, 200):
            d[f"MA{n}"] = d["Close"].rolling(n).mean()
        pivot = d["High"].iloc[-(lookback + 1):-1].max()
        s = d.tail(bars).reset_index(drop=True)
        dates = d.tail(bars).index
        x = np.arange(len(s))
        up = (s["Close"] >= s["Open"]).values
        col = np.where(up, "#d32f2f", "#1565c0")

        fig, (ax, axv) = plt.subplots(
            2, 1, figsize=(6, 4.2), dpi=110, sharex=True,
            gridspec_kw={"height_ratios": [3.3, 1], "hspace": 0.06},
            facecolor="white",
        )
        ax.set_facecolor("white")
        ax.vlines(x, s["Low"], s["High"], colors=col, linewidth=0.7)
        body = (s["Close"] - s["Open"]).abs().clip(lower=s["Close"] * 1e-4)
        ax.bar(x, body, bottom=np.minimum(s["Open"], s["Close"]),
               color=col, width=0.7)
        for n, c in ((50, "#f9a825"), (150, "#8e24aa"), (200, "#455a64")):
            ax.plot(x, s[f"MA{n}"], color=c, lw=1.2, label=f"MA{n}")
        ax.axhline(pivot, color="#2e7d32", ls="--", lw=1)
        n = len(s)
        segv = segments(d)
        for (lo_i, hi_i), v, bc in zip(((n - 60, n - 40), (n - 40, n - 20), (n - 20, n)),
                                        segv, ("#90caf9", "#64b5f6", "#1e88e5")):
            ax.axvspan(lo_i - 0.5, hi_i - 0.5, color=bc, alpha=0.16)
            axv.axvspan(lo_i - 0.5, hi_i - 0.5, color=bc, alpha=0.16)
            ax.text((lo_i + hi_i) / 2 - 0.5, 0.985, f"{v:.0f}%",
                    transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=9, fontweight="bold", color="#0d47a1")
        axv.axvspan(n - 11.5, n - 1.5, color="#2e7d32", alpha=0.20)
        axv.text(n - 6.5, 0.93, "10d", transform=axv.get_xaxis_transform(),
                 ha="center", va="top", fontsize=7, color="#1b5e20")
        ax.text(len(s) - 1, pivot, "Pivot", color="#2e7d32", fontsize=8,
                ha="right", va="bottom")
        lows = pd.concat([s["Low"], s["MA200"]]).min()
        ax.set_ylim(lows * 0.97, s["High"].max() * 1.04)
        ax.legend(loc="upper left", fontsize=7, frameon=False, ncol=3)
        ax.yaxis.tick_right()
        ax.tick_params(labelsize=7, labelbottom=False, length=2)
        ax.grid(alpha=0.25)
        axv.bar(x, s["Volume"], color=col, width=0.7, alpha=0.8)
        axv.set_yticks([])
        ticks = np.linspace(0, len(s) - 1, 5).astype(int)
        axv.set_xticks(ticks)
        axv.set_xticklabels([dates[t].strftime("%y/%m") for t in ticks], fontsize=7)
        axv.tick_params(length=2)
        ax.set_xlim(-1, len(s) + 1)
        for sp in ("top", "left"):
            ax.spines[sp].set_visible(False)
            axv.spines[sp].set_visible(False)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white", bbox_inches="tight")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception as e:
        print(f"  チャート作成失敗: {type(e).__name__}: {e}")
        return None


def load_caps(path):
    """時価総額キャッシュ {コード: [時価総額(円)またはNone, 取得日]}"""
    import json
    import os
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"時価総額キャッシュを読めません({e})。作り直します")
    return {}


def save_caps(path, caps):
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump(caps, f, ensure_ascii=False)


def update_caps(caps, codes, prices, path, stale_days=30, refresh_max=300,
                time_limit_min=45, workers=2):
    """未取得・前回失敗の銘柄は必ず取得、古いもの(stale_days超)は1回につきrefresh_max件まで更新。
    Yahooのアクセス制限を受けたら待機して再試行し、続く場合は中断(取得できた分は保存)。
    time_limit_min を超えたら中断(次回の実行で続きを取得)"""
    import datetime as dt
    import time as _t
    from concurrent.futures import ThreadPoolExecutor
    today = dt.date.today()

    def age(c):
        try:
            return (today - dt.date.fromisoformat(caps[c][1])).days
        except Exception:
            return 10 ** 6

    missing = [c for c in codes if c not in caps
               or (caps[c][0] is None and age(c) >= 1)]
    stale = sorted([c for c in codes if c in caps and caps[c][0] is not None
                    and age(c) > stale_days], key=age, reverse=True)[:refresh_max]
    queue = missing + stale
    total = len(queue)
    print(f"時価総額: キャッシュ済み {len(codes) - len(missing)} / {len(codes)}、"
          f"今回取得 {total}件(未取得{len(missing)}+更新{len(stale)})")

    def one(c):
        try:
            return c, market_cap(c, prices[c]["Close"].iloc[-1]), False
        except RateLimited:
            return c, np.nan, True

    start, done, streak, last_print = _t.time(), 0, 0, 0
    while queue:
        if _t.time() - start > time_limit_min * 60:
            print(f"  取得を中断しました(制限{time_limit_min}分)。残りは次回に取得します")
            break
        chunk, queue = queue[:20], queue[20:]
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(one, chunk))
        limited = [c for c, _, rl in res if rl]
        for c, cap, rl in res:
            if not rl:   # 制限で取れなかったものは記録しない(次回また試す)
                caps[c] = [None if pd.isna(cap) else float(cap), today.isoformat()]
        done += len(chunk) - len(limited)
        if limited:
            streak += 1
            if streak >= 3:
                print("  Yahooのアクセス制限が続くため中断します。残りは次回以降に取得します")
                break
            wait = 60 * streak
            print(f"  アクセス制限を検知。{wait}秒待機して再試行します")
            queue = limited + queue
            _t.sleep(wait)
        else:
            streak = 0
            _t.sleep(0.5)
        if done - last_print >= 100:
            last_print = done
            save_caps(path, caps)
            print(f"  時価総額取得 {done}/{total}")
    save_caps(path, caps)
    print(f"時価総額の取得: 今回 {done}/{total}件")
    return caps


def sector_rs_history(score_df, sector_of, cap_of, min_cap, min_n):
    """業種別RS。銘柄スコア(2×3か月+6+9+12)の業種内中央値を、業種間で順位付け(1〜99)。
    時価総額min_cap以上の銘柄のみ対象。構成銘柄がmin_n未満の業種は除外。
    戻り値: (業種RS表, 業種の中央値スコア表, {業種: 構成銘柄リスト}, 除外業種[(業種, 社数)])"""
    members = {}
    for code in score_df.columns:
        sec, cap = sector_of.get(code), cap_of.get(code)
        if isinstance(sec, str) and cap is not None and cap >= min_cap:
            members.setdefault(sec, []).append(code)
    use = {k: v for k, v in members.items() if len(v) >= min_n}
    excluded = sorted((k, len(v)) for k, v in members.items() if len(v) < min_n)
    if not use:
        return None, None, {}, excluded
    med = pd.DataFrame({k: score_df[v].median(axis=1, skipna=True) for k, v in use.items()})
    cnt = pd.DataFrame({k: score_df[v].notna().sum(axis=1) for k, v in use.items()})
    med = med.where(cnt >= min_n)
    rs = (med.rank(axis=1, pct=True) * 99).round().clip(1, 99)
    return rs, med, use, excluded


def sector_top_stocks(members, rs_hist, score_df, names, top_n=5):
    """各業種の構成銘柄(外れ値も除外しない)から、最新RSの上位top_n銘柄を返す"""
    out = {}
    last = score_df.iloc[-1]
    for sec, codes in members.items():
        rows = []
        for c in codes:
            if c not in rs_hist.columns or pd.isna(rs_hist[c].iloc[-1]):
                continue
            h = rs_hist[c]
            vals = [h.iloc[-k] if len(h) >= k else np.nan for k in (1, 31, 61, 91)]
            rows.append((c, names.get(c, ""), vals,
                         last.get(c, np.nan)))
        rows.sort(key=lambda x: (-x[2][0], -(x[3] if not pd.isna(x[3]) else -1e9)))
        out[sec] = rows[:top_n]
    return out


SEC_COLORS = ["#d81b60", "#1e88e5", "#43a047", "#fb8c00", "#8e24aa"]


def make_sector_svg(sec_rs, order):
    """33業種のRS推移を1枚のSVGに描く。文字はHTMLと同じ扱いなのでフォント設定は不要"""
    T = len(sec_rs)
    W, H, ml, mr, mt, mb = 460, 360, 26, 120, 10, 22
    pw, ph = W - ml - mr, H - mt - mb

    def X(i):
        return ml + i / max(T - 1, 1) * pw

    def Y(v):
        return mt + (100 - v) / 100 * ph

    def path(series):
        segs, cur = [], []
        for i, v in enumerate(series.values):
            if pd.isna(v):
                if len(cur) > 1:
                    segs.append(cur)
                cur = []
            else:
                cur.append(f"{X(i):.1f},{Y(v):.1f}")
        if len(cur) > 1:
            segs.append(cur)
        return segs

    top5, bot3 = order[:5], order[-3:]
    g = []
    for v in (0, 20, 40, 60, 80, 100):
        g.append(f'<line class="gl" x1="{ml}" x2="{ml + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="ax" x="{ml - 4}" y="{Y(v) + 3:.1f}" text-anchor="end">{v}</text>')
    for k in (0, 30, 60, 90, T - 1):
        i = T - 1 - k if k < T - 1 else 0
        if k in (30, 60, 90):
            g.append(f'<line class="gl" x1="{X(i):.1f}" x2="{X(i):.1f}" y1="{mt}" y2="{mt + ph}"/>')
        g.append(f'<text class="ax" x="{X(i):.1f}" y="{H - 6}" text-anchor="middle">'
                 f'{sec_rs.index[i]:%m/%d}</text>')
    g.append(f'<line class="p70" x1="{ml}" x2="{ml + pw}" y1="{Y(70):.1f}" y2="{Y(70):.1f}"/>'
             f'<text class="ax" x="{ml + 3}" y="{Y(70) - 3:.1f}">RS70</text>')
    for sec in order:
        if sec in top5 or sec in bot3:
            continue
        for seg in path(sec_rs[sec]):
            g.append(f'<polyline class="gray" points="{" ".join(seg)}"/>')
    for sec in bot3:
        for seg in path(sec_rs[sec]):
            g.append(f'<polyline class="bot" points="{" ".join(seg)}"/>')
    for sec, col in zip(top5, SEC_COLORS):
        for seg in path(sec_rs[sec]):
            g.append(f'<polyline class="top" stroke="{col}" points="{" ".join(seg)}"/>')

    # 右端ラベル(重なり回避)
    labs = [(sec, col) for sec, col in zip(top5, SEC_COLORS)] + [(sec, "#78909c") for sec in bot3]
    pts = [(Y(sec_rs[sec].iloc[-1]), sec, col) for sec, col in labs if not pd.isna(sec_rs[sec].iloc[-1])]
    pts.sort()
    ys = []
    for y, _, _ in pts:
        ys.append(max(y, (ys[-1] + 15) if ys else mt + 7))
    if ys and ys[-1] > mt + ph:
        shift = ys[-1] - (mt + ph)
        ys = [y - shift for y in ys]
    import html as _h
    for (y0, sec, col), y in zip(pts, ys):
        v = int(sec_rs[sec].iloc[-1])
        g.append(f'<line x1="{ml + pw}" x2="{ml + pw + 6}" y1="{y0:.1f}" y2="{y:.1f}" '
                 f'stroke="{col}" stroke-width="1"/>'
                 f'<text x="{ml + pw + 8}" y="{y + 4:.1f}" '
                 f'style="fill:{col};font-weight:{700 if col != "#78909c" else 400}">'
                 f'{_h.escape(sec)} {v}</text>')
    return f'<svg class="sv" viewBox="0 0 {W} {H}" role="img">{"".join(g)}</svg>'


def make_rs_chart(series):
    """RSの推移(直近60営業日)をPNG(base64)で返す。画像内は英数字のみ"""
    try:
        import base64
        import io
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        s = series.dropna()
        if len(s) < 2:
            return None
        x = np.arange(len(s))
        fig, ax = plt.subplots(figsize=(6, 1.9), dpi=110, facecolor="white")
        ax.set_facecolor("white")
        ax.plot(x, s.values, color="#1565c0", lw=1.6)
        ax.fill_between(x, s.values, 0, color="#1565c0", alpha=0.08)
        for k in (0, 30, 60, 90):
            if len(s) > k:
                px, py = len(s) - 1 - k, s.iloc[-1 - k]
                ax.plot(px, py, "o", color="#1565c0", ms=4)
                ax.annotate(f"{int(py)}", (px, py), textcoords="offset points",
                            xytext=(-4 if k == 0 else 0, 6),
                            ha="right" if k == 0 else "center",
                            fontsize=7, color="#0d47a1")
        ax.axhline(70, color="#888", ls="--", lw=1)
        ax.text(0, 71, "RS70", fontsize=7, color="#666", va="bottom")
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlim(0, len(s) - 1 + 0.5)
        ax.set_title(f"RS ({len(s)} days)   latest {int(s.iloc[-1])}",
                     fontsize=8, loc="left")
        ticks = np.linspace(0, len(s) - 1, 5).astype(int)
        ax.set_xticks(ticks)
        ax.set_xticklabels([s.index[t].strftime("%m/%d") for t in ticks], fontsize=7)
        ax.yaxis.tick_right()
        ax.tick_params(labelsize=7, length=2)
        ax.grid(alpha=0.25)
        for sp in ("top", "left"):
            ax.spines[sp].set_visible(False)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white", bbox_inches="tight")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception as e:
        print(f"  RSチャート作成失敗: {type(e).__name__}: {e}")
        return None


def _num(v, fmt="{:.1f}", dash="-"):
    if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
        return dash
    return fmt.format(v)


PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>節目接近リスト</title>
<style>
:root { --bg:#fff; --fg:#111; --sub:#666; --card:#f6f7f9; --line:#e3e5e8; --blue:#1565c0; --gline:#d5d9de; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#111; --fg:#eee; --sub:#9aa0a6; --card:#1c1d20; --line:#2c2e33; --blue:#64b5f6; --gline:#3d4148; }
}
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--fg); margin:0; padding:12px;
  font-family:-apple-system,"Hiragino Sans",sans-serif; max-width:680px; margin:0 auto; }
h1 { font-size:18px; margin:4px 0; }
.note { font-size:12px; color:var(--sub); margin:4px 0; }
.legend { display:flex; gap:12px; flex-wrap:wrap; font-size:11px; color:var(--sub); margin:8px 0; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:4px; vertical-align:-1px; }
.bar { display:flex; gap:6px; margin:10px 0; }
.bar button { flex:1; padding:8px 0; border:1px solid var(--line); background:var(--card);
  color:var(--fg); border-radius:8px; font-size:13px; }
.bar button.on { background:var(--blue); color:#fff; border-color:var(--blue); }
.card { background:var(--card); border-radius:12px; padding:12px; margin-bottom:10px; cursor:pointer; }
.r1 { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
.nm { font-size:16px; font-weight:700; }
.cd { font-size:12px; font-weight:400; color:var(--sub); margin-left:6px; }
.st { font-size:13px; margin-top:4px; }
.st.near { color:#2e7d32; } .st.brk { color:#c62828; } .st.ext { color:var(--sub); }
@media (prefers-color-scheme: dark) { .st.near { color:#81c784; } .st.brk { color:#ef9a9a; } }
.sc { min-width:62px; text-align:center; border-radius:10px; padding:5px 8px 3px; }
.sc b { display:block; font-size:24px; line-height:1.1; }
.sc small { font-size:10px; opacity:.85; }
.sc.hi { background:#2e7d32; color:#fff; } .sc.mid { background:#f9a825; color:#222; }
.sc.lo { background:#9e9e9e; color:#fff; }
.r2 { display:flex; align-items:flex-end; gap:12px; margin-top:10px; }
.sp { display:flex; align-items:flex-end; gap:3px; height:36px; width:48px; flex:none; }
.sp i { display:block; width:13px; background:var(--blue); border-radius:2px 2px 0 0; opacity:.9; }
.tx { font-size:13px; flex:none; } .tx .sub { font-size:12px; color:var(--sub); margin-top:2px; }
.vol { flex:1; min-width:0; font-size:13px; }
.vol .vt.g { color:#2e7d32; } .vol .vt.r { color:#c62828; }
@media (prefers-color-scheme: dark) { .vol .vt.g { color:#81c784; } .vol .vt.r { color:#ef9a9a; } }
.vb { height:6px; background:var(--line); border-radius:3px; margin-top:5px; overflow:hidden; }
.vb i { display:block; height:100%; background:#757575; }
.vb.g i { background:#2e7d32; } .vb.r i { background:#c62828; }
.rsr { display:flex; margin-top:10px; background:var(--bg); border-radius:8px; overflow:hidden; }
.rsr div { flex:1; text-align:center; padding:5px 0; border-left:1px solid var(--line); }
.rsr div:first-child { border-left:0; }
.rsr small { display:block; font-size:10px; color:var(--sub); }
.rsr b { font-size:15px; }
.sec { margin-top:14px; margin-bottom:6px; }
.cs { margin-top:22px; } .cs h2 { font-size:15px; margin:0 0 6px; } .sec h2 { font-size:15px; margin:0 0 6px; }
.sv { width:100%; height:auto; display:block; margin-top:8px; }
.sv text { fill:var(--fg); font-size:12px; font-family:-apple-system,"Hiragino Sans",sans-serif; }
.sv .ax { fill:var(--sub); font-size:10.5px; }
.sv .gl { stroke:var(--line); stroke-width:1; }
.sv .p70 { stroke:#888; stroke-width:1; stroke-dasharray:3 3; }
.sv .gray { fill:none; stroke:var(--gline); stroke-width:1; }
.sv .bot { fill:none; stroke:#78909c; stroke-width:1.5; stroke-dasharray:4 3; }
.sv .top { fill:none; stroke-width:2.4; stroke-linejoin:round; }
table.st { width:100%; border-collapse:collapse; font-size:13px; margin-top:6px; }
.st > thead > tr > th { color:var(--sub); font-weight:400; font-size:11px; padding:6px 2px; text-align:center; }
.st > tbody > tr.sr > td { padding:9px 2px; border-bottom:1px solid var(--line); text-align:center; cursor:pointer; }
.st > tbody > tr.sr > td:nth-child(2), .st > thead > tr > th:nth-child(2) { text-align:left; }
.st > tbody > tr.sr.on > td { background:var(--card); }
.st small { color:var(--sub); font-size:10px; margin-left:3px; }
.st .dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }
.st .nmx::before { content:"▸ "; color:var(--sub); } .st tr.on .nmx::before { content:"▾ "; }
.st > tbody > tr.sd { display:none; } .st > tbody > tr.sd.open { display:table-row; }
.st > tbody > tr.sd > td { padding:0 0 10px; background:var(--card); }
table.mini { width:100%; border-collapse:collapse; font-size:12px; }
.mini th { color:var(--sub); font-weight:400; font-size:10px; padding:6px 3px 3px; text-align:center; }
.mini td { padding:5px 3px; text-align:center; border:0; }
.mini th:nth-child(1), .mini th:nth-child(2), .mini td:nth-child(1), .mini td:nth-child(2) { text-align:left; }
.mini td:nth-child(1) { color:var(--sub); padding-left:8px; }
.mini td:nth-child(3) { font-weight:700; }
.pbl, .devl { margin-top:22px; } .pbl h2, .devl h2 { font-size:15px; margin:0 0 6px; }
.pb { border-bottom:1px solid var(--line); cursor:pointer; }
.pr, .devl .it { display:flex; gap:10px; align-items:baseline; padding:9px 4px; font-size:14px; }
.pr .c, .devl .c { width:52px; color:var(--sub); flex:none; }
.pr .n { flex:1; min-width:0; } .pr .n::before { content:"▸ "; color:var(--sub); }
.pb.open .pr .n::before { content:"▾ "; }
.pr .g, .devl .g { flex:none; font-variant-numeric:tabular-nums; }
.devl .n { flex:1; min-width:0; } .devl .g.neg { color:#c62828; font-weight:700; }
@media (prefers-color-scheme: dark) { .devl .g.neg { color:#ef9a9a; } }
.pb.open .ch { display:block; margin:0 0 10px; }
.lead { margin-top:18px; }
.lead h2 { font-size:15px; margin:0 0 6px; }
.lead .it { display:flex; gap:10px; padding:7px 4px; border-bottom:1px solid var(--line); font-size:14px; }
.lead .c { width:52px; color:var(--sub); flex:none; }
.r3 { display:flex; flex-wrap:wrap; gap:4px 12px; margin-top:10px; font-size:12px; color:var(--sub); }
.hint { margin-left:auto; }
.hint::before { content:"▸ "; } .card.open .hint::before { content:"▾ "; }
.ch { display:none; margin-top:10px; }
.card.open .ch { display:block; }
.ch img { width:100%; height:auto; background:#fff; border-radius:8px; margin-bottom:6px; display:block; }
</style></head><body>
<h1>株式スクリーナー</h1>
<p class="note">更新: __TIME__ JST / 個人の検証用であり売買の推奨ではありません</p>
__BODY__
<script>
function tg(el){ el.classList.toggle('open'); }
function tgs(tr){ tr.classList.toggle('on'); tr.nextElementSibling.classList.toggle('open'); }
function srt(k,b){
  document.querySelectorAll('.bar button').forEach(x=>x.classList.remove('on'));
  b.classList.add('on');
  const L=document.getElementById('list'); const cs=[...L.children];
  cs.sort((a,b)=> k==='idx' ? a.dataset.idx-b.dataset.idx
        : (b.dataset[k]-a.dataset[k]) || (a.dataset.idx-b.dataset.idx));
  cs.forEach(c=>L.appendChild(c));
}
</script>
</body></html>"""


def sector_html(sec):
    """セクターRS: 全業種の推移図 + ランキング表(業種をタップすると上位5銘柄)"""
    import html as _h
    rs, order = sec["rs"], sec["order"]
    T = len(rs)

    def val(df_or_row, k):
        v = df_or_row.iloc[-k] if len(df_or_row) >= k else np.nan
        return "-" if pd.isna(v) else f"{int(v)}"

    rows = []
    for rank, name in enumerate(order, 1):
        col = SEC_COLORS[rank - 1] if rank <= 5 else ("#78909c" if rank > len(order) - 3 else None)
        dot = f'<span class="dot" style="background:{col}"></span>' if col else '<span class="dot"></span>'
        s = rs[name]
        mini = "".join(
            f"<tr><td>{_h.escape(c)}</td><td>{_h.escape(str(n))}</td>"
            + "".join(f"<td>{'-' if pd.isna(v) else int(v)}</td>" for v in vals)
            + "</tr>"
            for c, n, vals, _ in sec["top"].get(name, [])
        ) or '<tr><td colspan="6">対象銘柄なし</td></tr>'
        rows.append(
            f'<tr class="sr" onclick="tgs(this)"><td>{rank}</td>'
            f'<td>{dot}<span class="nmx">{_h.escape(name)}</span>'
            f'<small>({sec["members"].get(name, 0)}社)</small></td>'
            f'<td><b>{val(s, 1)}</b></td><td>{val(s, 31)}</td><td>{val(s, 61)}</td><td>{val(s, 91)}</td></tr>'
            f'<tr class="sd"><td colspan="6"><table class="mini"><thead><tr><th>コード</th><th>銘柄名</th>'
            f'<th>最新</th><th>30日前</th><th>60日前</th><th>90日前</th></tr></thead>'
            f'<tbody>{mini}</tbody></table></td></tr>')
    cov = sec["coverage"]
    warn = ""
    if cov[1] and cov[0] / cov[1] < 0.9:
        warn = ('<p class="note" style="color:#c62828">※時価総額を取得できた銘柄が少ないため、'
                '業種別RSは参考値です(取得できた分が増えるにつれ、日々精度が上がります)</p>')
    ex = ""
    if sec["excluded"]:
        ex = ("構成銘柄が少ないため除外: "
              + "、".join(f"{_h.escape(k)}({n}社)" for k, n in sec["excluded"]) + "。")
    return f"""
<div class="sec"><h2>セクター別RS (東証33業種)</h2>
<p class="note">直近{T}営業日 / 時価総額{sec['min_cap'] / 1e8:,.0f}億円以上の銘柄のスコア中央値を業種間で順位付け。
実線=上位5業種、破線=下位3業種。{ex}時価総額を取得済み: {cov[0]:,}/{cov[1]:,}銘柄</p>
{warn}{make_sector_svg(rs, order)}
<p class="note">業種をタップすると、その業種のRS上位5銘柄を表示します</p>
<table class="st"><thead><tr><th>順位</th><th>業種</th><th>最新</th><th>30日前</th><th>60日前</th><th>90日前</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>"""


def past_html(past, prices, lookback, days):
    """過去ブレイク: 銘柄コード・銘柄・高値までの%。タップで日足チャート(RSチャートなし)"""
    import html as _h
    rows = []
    for code, name, dist, _dt in past:
        im = make_chart(prices[code], lookback) if prices is not None and code in prices else None
        chart = (f'<img src="data:image/png;base64,{im}" alt="chart">' if im
                 else "<p class='note'>チャートを取得できませんでした</p>")
        rows.append(
            f'<div class="pb" onclick="tg(this)"><div class="pr">'
            f'<span class="c">{_h.escape(str(code))}</span>'
            f'<span class="n">{_h.escape(str(name))}</span>'
            f'<span class="g">高値まで {dist:+.1f}%</span></div>'
            f'<div class="ch">{chart}</div></div>')
    return (f'<div class="pbl"><h2>過去ブレイク (直近{days}営業日、{len(past)}件)</h2>'
            f'<p class="note">直近{days}営業日のうち一度でも「ブレイク」判定(節目を上抜け・出来高が50日平均の1.5倍以上)'
            f'となった銘柄。RSや時価総額などの条件はカードと同じです。'
            f'%は現在の終値から直近{lookback}日高値までの上昇率です。タップで日足チャートを表示します</p>'
            f'{"".join(rows) or "<p>該当なし</p>"}</div>')


def dev_html(dev):
    """25日移動平均乖離率ワースト: 銘柄コード・銘柄名・乖離率"""
    import html as _h
    rows = "".join(
        f'<div class="it"><span class="c">{_h.escape(str(c))}</span>'
        f'<span class="n">{_h.escape(str(n))}</span>'
        f'<span class="g neg">{d:+.1f}%</span></div>' for c, n, d in dev["items"])
    return (f'<div class="devl"><h2>25日移動平均乖離率 ワースト{dev["n"]} '
            f'(時価総額{dev["min_cap"] / 1e8:,.0f}億円以上)</h2>'
            f'<p class="note">乖離率 = (終値 ÷ 25日移動平均 − 1)。マイナスが大きいほど平均から下に離れています</p>'
            f'{rows or "<p>該当なし</p>"}</div>')


def write_html(res, path, prices=None, lookback=60, rs_hist=None, leaders=None, sector=None,
               cap_excluded=0, extra=None):
    """iPhone向けのカード型HTMLを書き出す。カードをタップすると日足・RSチャートが開く"""
    import datetime as dt
    import html as _h
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))

    if len(res) == 0:
        body = "<p>該当なし</p>"
    else:
        cards = []
        for idx, (_, r) in enumerate(res.iterrows()):
            sc, rs_v = int(r["スコア"]), int(r["RS"])
            tier = "hi" if sc >= 75 else ("mid" if sc >= 50 else "lo")
            st = r["状態"]
            stc = {"ブレイク": "brk", "伸びすぎ": "ext"}.get(st, "near")
            gap = r["あと%"]
            gtxt = f"あと {gap:+.1f}%" if gap <= 0 else f"節目超 {gap:+.1f}%"
            if st == "ブレイク":
                gtxt += f" / 当日出来高 {_num(r['出来高倍率'])}倍"
            segs = [r["値幅1%"], r["値幅2%"], r["値幅3%"]]
            bars = "".join(
                f'<i style="height:{max(3, min((0 if pd.isna(v) else v) / 25, 1) * 34):.0f}px"></i>'
                for v in segs)
            vr = r["出来高比"]
            vcls = "" if pd.isna(vr) else ("g" if vr < 0.75 else ("r" if vr >= 1.0 else ""))
            vw = 0 if pd.isna(vr) else min(vr, 1.5) / 1.5 * 100
            rsr = "".join(
                f"<div><small>{lab}</small><b>{_num(r[col], '{:.0f}')}</b></div>"
                for lab, col in (("今日", "RS"), ("30日前", "RS_30日前"),
                                 ("60日前", "RS_60日前"), ("90日前", "RS_90日前")))
            yoy = r["営業利益YoY%"]
            cap = r["時価総額(億円)"]
            imgs = ""
            if prices is not None and r["コード"] in prices:
                im = make_chart(prices[r["コード"]], lookback)
                imgs += (f'<img src="data:image/png;base64,{im}" alt="chart">' if im
                         else "<p class='note'>チャートを取得できませんでした</p>")
            if rs_hist is not None and r["コード"] in rs_hist.columns:
                im2 = make_rs_chart(rs_hist[r["コード"]])
                if im2:
                    imgs += f'<img src="data:image/png;base64,{im2}" alt="RS">'
            cards.append(f"""
<div class="card" data-idx="{idx}" data-score="{sc}" data-rs="{rs_v}" onclick="tg(this)">
 <div class="r1"><div>
   <div class="nm">{_h.escape(str(r['銘柄名']))}<span class="cd">{_h.escape(str(r['コード']))}</span></div>
   <div class="st {stc}">{_h.escape(st)} &nbsp;RS {rs_v} &nbsp;{gtxt}</div></div>
   <div class="sc {tier}"><b>{sc}</b><small>スコア</small></div></div>
 <div class="r2"><div class="sp">{bars}</div>
   <div class="tx"><div>値幅 {_num(segs[0], '{:.0f}')}→{_num(segs[1], '{:.0f}')}→{_num(segs[2], '{:.0f}')}%</div>
     <div class="sub">収縮率 {_num(r['収縮率'], '{:.2f}')}</div></div>
   <div class="vol"><div class="vt {vcls}">出来高比 {_num(vr, '{:.2f}')}</div>
     <div class="vb {vcls}"><i style="width:{vw:.0f}%"></i></div></div></div>
 <div class="rsr">{rsr}</div>
 <div class="r3"><span>営業利益YoY {_num(yoy, '{:+.1f}%')}</span>
   <span>時価総額 {_num(cap, '{:,.0f}億')}</span>
   <span>トレンド {'○' if r['トレンドOK'] else '×'}</span>
   <span class="hint">タップでチャート</span></div>
 <div class="ch">{imgs}</div>
</div>""")
        body = (
            '<div class="legend"><span><i style="background:#2e7d32"></i>スコア75以上</span>'
            '<span><i style="background:#f9a825"></i>50〜74</span>'
            '<span><i style="background:#9e9e9e"></i>49以下</span>'
            '<span>棒=値幅(古→新) / 出来高比=直近10日÷50日</span></div>'
            '<div class="bar"><button class="on" onclick="srt(\'idx\',this)">状態順</button>'
            '<button onclick="srt(\'score\',this)">スコア順</button>'
            '<button onclick="srt(\'rs\',this)">RS順</button></div>'
            f'<div id="list">{"".join(cards)}</div>')

    # 表示順: 1.業種別RS → 2.節目接近・ブレイクのカード → 3.RS上位リスト
    warn_c = ""
    if cap_excluded:
        warn_c = (f'<p class="note" style="color:#c62828">※時価総額を取得できず除外した銘柄が'
                  f'{cap_excluded}件あります(Yahooのアクセス制限など)。翌日以降に取得できた分から表示されます</p>')
    cards_part = (f'<div class="cs"><h2>節目接近・ブレイク銘柄 ({len(res)}件)</h2>{warn_c}{body}</div>')
    lead_part = ""
    if leaders is not None:
        items = "".join(
            f'<div class="it"><span class="c">{_h.escape(str(c))}</span>'
            f'<span>{_h.escape(str(n))}</span></div>' for c, n in leaders["items"])
        unk = leaders.get("unknown", 0)
        warn_l = (f'<p class="note" style="color:#c62828">※時価総額を取得できず除外した銘柄が{unk}件あります</p>'
                  if unk else "")
        lead_part = (f'<div class="lead"><h2>{_h.escape(leaders["title"])} '
                     f'({len(leaders["items"])}件)</h2>{warn_l}{items or "<p>該当なし</p>"}</div>')
    sector_part = sector_html(sector) if sector is not None else ""
    extra = extra or {}
    past_part = (past_html(extra["past"], prices, lookback, extra["break_days"])
                 if "past" in extra else "")
    dev_part = dev_html(extra["dev"]) if "dev" in extra else ""
    # 表示順: 1.業種別RS 2.カード 3.過去ブレイク 4.RSランキング 5.25日線乖離率ワースト
    body = sector_part + cards_part + past_part + lead_part + dev_part

    page = (PAGE.replace("__COUNT__", str(len(res)))
                .replace("__TIME__", f"{now:%Y-%m-%d %H:%M}")
                .replace("__BODY__", body))
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"HTML -> {path}")


if __name__ == "__main__":
    main()
