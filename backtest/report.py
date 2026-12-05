"""結果の保存(CSV / JSON / HTMLレポート)"""
from __future__ import annotations

import base64
import html
import io
import json
import os

import numpy as np
import pandas as pd

from .metrics import yearly_returns


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (np.isnan(o) or np.isinf(o)) else float(o)
    return o


def _chart(eq: pd.Series, bench: pd.Series | None) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "<p>(matplotlib が無いためグラフは省略)</p>"
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(eq.index, eq / eq.iloc[0] * 100, label="Strategy", color="#1e88e5", lw=1.4)
    if bench is not None and len(bench):
        b = bench.reindex(eq.index).ffill().dropna()
        if len(b):
            a1.plot(b.index, b / b.iloc[0] * 100, label="Benchmark", color="#9e9e9e", lw=1.0)
    a1.set_ylabel("Index (start=100)")
    a1.legend(loc="upper left")
    a1.grid(alpha=0.3)
    dd = (eq / eq.cummax() - 1) * 100
    a2.fill_between(dd.index, dd, 0, color="#e53935", alpha=0.4)
    a2.set_ylabel("Drawdown %")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _table(d: dict) -> str:
    rows = []
    for k, v in d.items():
        if isinstance(v, dict):
            v = ", ".join(f"{a}: {b}" for a, b in v.items())
        rows.append(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>")
    return "<table class='kv'>" + "".join(rows) + "</table>"


def save(result, summary: dict, out_dir: str, benchmark: pd.Series | None = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    result.equity.to_csv(os.path.join(out_dir, "equity.csv"), encoding="utf-8-sig")
    result.trades.to_csv(os.path.join(out_dir, "trades.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(summary), f, ensure_ascii=False, indent=2, default=str)

    eq = result.equity["equity"]
    yr = yearly_returns(eq).round(2).to_frame("Strategy%")
    if benchmark is not None and len(benchmark):
        b = benchmark.reindex(eq.index).ffill().dropna()
        if len(b):
            yr["Benchmark%"] = yearly_returns(b).round(2)
    bench_part = summary.get("ベンチマーク")
    main = {k: v for k, v in summary.items() if k not in ("ベンチマーク", "ストラテジー")}
    tr = result.trades
    tr_html = (tr.tail(300).iloc[::-1].to_html(index=False, classes="tr", border=0)
               if len(tr) else "<p>取引なし</p>")
    by_code = ""
    if len(tr):
        g = (tr.groupby(["code", "name"])
               .agg(回数=("pnl", "size"), 損益=("pnl", "sum"), 平均損益pct=("return_pct", "mean"))
               .sort_values("損益", ascending=False).round(2))
        by_code = ("<h2>銘柄別損益(上位/下位10)</h2>"
                   + pd.concat([g.head(10), g.tail(10)]).drop_duplicates()
                       .to_html(classes="tr", border=0))

    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<title>Backtest report</title><style>
body{{font-family:system-ui,'Hiragino Sans','Noto Sans JP',sans-serif;margin:24px;color:#222}}
h1{{font-size:20px}} h2{{font-size:16px;margin-top:28px;border-bottom:1px solid #ddd}}
table{{border-collapse:collapse;font-size:13px}} th,td{{padding:4px 10px;border-bottom:1px solid #eee;text-align:right}}
table.kv th{{text-align:left;background:#fafafa}} table.kv td{{text-align:left}}
img{{max-width:100%}} .flex{{display:flex;gap:32px;flex-wrap:wrap}}
.note{{color:#666;font-size:12px}}
</style></head><body>
<h1>バックテスト結果</h1>
<p class="note">{html.escape(result.strategy)}</p>
{_chart(eq, benchmark)}
<div class="flex"><div><h2>成績</h2>{_table(main)}</div>
<div>{"<h2>ベンチマーク</h2>" + _table(bench_part) if bench_part else ""}
<h2>年別リターン</h2>{yr.to_html(border=0)}</div></div>
{by_code}
<h2>取引一覧(新しい順・最大300件)</h2>{tr_html}
<p class="note">注意: 現在上場している銘柄のみで検証すると、上場廃止銘柄が含まれないため成績が良く出やすくなります(生存者バイアス)。
価格は分割調整済み・配当なし。手数料={result.config.commission_rate}, スリッページ={result.config.slippage}。</p>
</body></html>"""
    path = os.path.join(out_dir, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path
