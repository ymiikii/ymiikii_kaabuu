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

    # --- VCP的な収縮: 直近60日を20日×3区間に分け、値幅が縮んでいるか ---
    seg = []
    for k in (3, 2, 1):
        s = df.iloc[-20 * k: len(df) - 20 * (k - 1)]
        seg.append((s["High"].max() - s["Low"].min()) / s["High"].max())
    contraction = seg[0] > seg[1] > seg[2]

    return {
        "現在値": round(close, 1),
        "節目": round(pivot, 1),
        "あと%": round(gap * 100, 1),
        "出来高倍率": round(vol_ratio, 1),
        "状態": status,
        "トレンドOK": trend_ok,
        "収縮": contraction,
        "売買代金(50日平均)": c.iloc[-50:].mul(v.iloc[-50:]).mean(),
    }


_errors = []


def _note(code, what, e):
    if len(_errors) < 5:
        _errors.append(f"{code} {what}: {type(e).__name__}: {e}")


def fundamentals(code, price):
    """時価総額と直近四半期の営業利益前年同期比(取得できない場合はNaN)"""
    t = yf.Ticker(f"{code}.T")
    cap, growth = np.nan, np.nan

    # 時価総額: fast_info → 発行済株式数×株価 → info の順に試す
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

    # 営業利益の前年同期比
    try:
        q = t.quarterly_income_stmt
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
    p.add_argument("--out", default="breakout_list.csv")
    p.add_argument("--html", default=None, help="スマホ表示用HTMLの出力先")
    a = p.parse_args()

    uni = load_universe(a.universe)
    names = dict(zip(uni["コード"], uni["銘柄名"]))
    print(f"対象 {len(uni)} 銘柄 / 株価取得中...")
    prices = download_prices(list(uni["コード"]))
    print(f"株価を取得できた銘柄: {len(prices)} / {len(uni)}")

    # RS: 全銘柄のスコアをパーセンタイル順位に変換(1〜99)
    raw = pd.Series({c: rs_raw(d) for c, d in prices.items()}).dropna()
    rs = (raw.rank(pct=True) * 99).round().clip(1, 99)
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
    for r in rows:
        cap, g = fundamentals(r["コード"], r["現在値"])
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

    if not final:
        print("該当なし")
        if a.html:
            write_html(pd.DataFrame(), a.html)
        return
    res = pd.DataFrame(final)
    res["_o"] = res["状態"].map({"ブレイク": 0, "接近": 1, "伸びすぎ": 2})
    res = res.sort_values(["_o", "RS"], ascending=[True, False])
    cols = ["コード", "銘柄名", "状態", "RS", "現在値", "節目", "あと%", "出来高倍率",
            "営業利益YoY%", "時価総額(億円)", "収縮", "トレンドOK"]
    res = res[cols]
    res.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(res.to_string(index=False))
    print(f"\n{len(res)} 件 -> {a.out}")
    if a.html:
        write_html(res, a.html)


def write_html(res, path):
    """iPhoneのSafariで見やすいHTMLを書き出す"""
    import datetime as dt
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    table = res.to_html(index=False, border=0, na_rep="-", escape=True)
    html = f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>節目接近リスト</title>
<style>
:root {{ --bg:#fff; --fg:#111; --line:#ddd; --head:#f3f3f3; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --bg:#111; --fg:#eee; --line:#333; --head:#222; }}
}}
body {{ background:var(--bg); color:var(--fg); margin:12px;
  font-family:-apple-system,"Hiragino Sans",sans-serif; }}
h1 {{ font-size:18px; }}
.note {{ font-size:12px; opacity:.7; }}
.wrap {{ overflow-x:auto; }}
table {{ border-collapse:collapse; font-size:13px; white-space:nowrap; }}
th,td {{ padding:6px 8px; border-bottom:1px solid var(--line); text-align:right; }}
th {{ background:var(--head); position:sticky; top:0; }}
td:nth-child(1),td:nth-child(2),td:nth-child(3),
th:nth-child(1),th:nth-child(2),th:nth-child(3) {{ text-align:left; }}
</style></head><body>
<h1>節目接近リスト ({len(res)}件)</h1>
<p class="note">更新: {now:%Y-%m-%d %H:%M} JST / 個人の検証用であり売買の推奨ではありません</p>
<div class="wrap">{table}</div>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML -> {path}")


if __name__ == "__main__":
    main()
