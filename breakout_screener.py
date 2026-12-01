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
    return df[["コード", "銘柄名"]].reset_index(drop=True)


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
    戻り値: (RSの表[行=日付、列=コード。履歴不足はNaN], 最終日の生スコア)"""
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
    return rs, score.iloc[-1]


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


_errors = []


def _note(code, what, e):
    if len(_errors) < 5:
        _errors.append(f"{code} {what}: {type(e).__name__}: {e}")


def market_cap(code, price):
    """時価総額(円)。fast_info → 発行済株式数×株価 → info の順に試す。失敗時はNaN"""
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
            except Exception:
                pass
        if np.isnan(cap):
            sh = fi["shares"]
            if sh and sh > 0:
                cap = float(sh) * float(price)
    except Exception as e:
        _note(code, "fast_info", e)
    if np.isnan(cap):
        try:
            v = t.info.get("marketCap")
            if v and v > 0:
                cap = float(v)
        except Exception as e:
            _note(code, "info", e)
    return cap


def fundamentals(code, price):
    """時価総額と直近四半期の営業利益前年同期比(取得できない場合はNaN)"""
    cap = market_cap(code, price)
    growth = np.nan
    try:
        q = yf.Ticker(f"{code}.T").quarterly_income_stmt
        if "Operating Income" in q.index and q.shape[1] >= 5:
            row = q.loc["Operating Income"].dropna()
            if len(row) >= 5 and row.iloc[4] > 0:
                growth = (row.iloc[0] / row.iloc[4] - 1) * 100
    except Exception as e:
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
    rs_hist, raw_last = rs_history(prices, 120)
    rs = rs_hist.iloc[-1].dropna()
    print(f"RSを算出できた銘柄: {len(rs)} / {len(prices)}")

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
    cap_unknown = small = 0
    cap_cache = {}
    for r in rows:
        cap, g = fundamentals(r["コード"], r["現在値"])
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
            cap_cache[code] = market_cap(code, prices[code]["Close"].iloc[-1])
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
    lead = {"title": title, "items": leaders}

    if not final:
        print("該当なし")
        if a.html:
            write_html(pd.DataFrame(), a.html, leaders=lead)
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
        write_html(res, a.html, prices, a.lookback, rs_hist, lead)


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
:root { --bg:#fff; --fg:#111; --sub:#666; --card:#f6f7f9; --line:#e3e5e8; --blue:#1565c0; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#111; --fg:#eee; --sub:#9aa0a6; --card:#1c1d20; --line:#2c2e33; --blue:#64b5f6; }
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
<h1>節目接近リスト (__COUNT__件)</h1>
<p class="note">更新: __TIME__ JST / 個人の検証用であり売買の推奨ではありません</p>
__BODY__
<script>
function tg(el){ el.classList.toggle('open'); }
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


def write_html(res, path, prices=None, lookback=60, rs_hist=None, leaders=None):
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

    if leaders is not None:
        items = "".join(
            f'<div class="it"><span class="c">{_h.escape(str(c))}</span>'
            f'<span>{_h.escape(str(n))}</span></div>' for c, n in leaders["items"])
        body += (f'<div class="lead"><h2>{_h.escape(leaders["title"])} '
                 f'({len(leaders["items"])}件)</h2>{items or "<p>該当なし</p>"}</div>')

    page = (PAGE.replace("__COUNT__", str(len(res)))
                .replace("__TIME__", f"{now:%Y-%m-%d %H:%M}")
                .replace("__BODY__", body))
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"HTML -> {path}")


if __name__ == "__main__":
    main()
