#!/usr/bin/env python3
"""日本株の売買ロジックをバックテストする

実行例:
  # 少数銘柄で動作確認
  python run_backtest.py --strategy ma_cross --codes 7203,6758,9984,8306,6861 --start 2018-01-01

  # スクリーナーのブレイク条件をプライム市場全体で検証(初回は価格取得に時間がかかります)
  python run_backtest.py --strategy breakout --universe data_j.xls --market プライム --start 2016-01-01

  # パラメータや資金管理を変える
  python run_backtest.py --strategy breakout --universe data_j.xls --market プライム \\
      --param stop_loss=0.06 --param lookback=40 --max-positions 5 --position-size 0.2

  # 自作ロジック(ファイルパス指定も可)
  python run_backtest.py --strategy backtest/strategies/my_strategy.py --codes 7203,6758

結果は results/<ストラテジー名>_<日時>/ に report.html, trades.csv, equity.csv, summary.json
"""
import argparse
import datetime as dt
import importlib
import importlib.util
import inspect
import json
import os
import sys
import warnings

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backtest import data, engine, metrics, report  # noqa: E402
from backtest.strategy import Strategy  # noqa: E402

warnings.filterwarnings("ignore")


def load_strategy(spec: str):
    if spec.endswith(".py") or os.sep in spec:
        sp = importlib.util.spec_from_file_location("user_strategy", spec)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
    else:
        mod = importlib.import_module(f"backtest.strategies.{spec}")
    classes = [c for _, c in inspect.getmembers(mod, inspect.isclass)
               if issubclass(c, Strategy) and c is not Strategy and c.__module__ == mod.__name__]
    if not classes:
        raise SystemExit(f"{spec} に Strategy のサブクラスが見つかりません")
    return classes[0]


def parse_params(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--param は 名前=値 で指定してください: {it}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="日本株バックテスト")
    ap.add_argument("--strategy", default="breakout",
                    help="backtest/strategies/ 内のファイル名、または .py のパス")
    ap.add_argument("--param", action="append", help="ストラテジーのパラメータ上書き 名前=値")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--codes", help="カンマ区切りの銘柄コード (例: 7203,6758)")
    g.add_argument("--universe", help="JPXの銘柄一覧 data_j.xls")
    g.add_argument("--csv-dir", help="自前CSVのフォルダ (コード.csv)")
    ap.add_argument("--market", action="append",
                    help="--universe 使用時の市場絞り込み (プライム/スタンダード/グロース)。複数可")
    ap.add_argument("--limit", type=int, help="ユニバースの先頭N銘柄だけ使う(お試し用)")
    ap.add_argument("--start", default="2018-01-01", help="検証開始日")
    ap.add_argument("--end", default=None, help="検証終了日(既定: 最新)")
    ap.add_argument("--warmup-days", type=int, default=420,
                    help="指標計算のため開始日より前に取得する日数(暦日)")
    ap.add_argument("--cash", type=float, default=10_000_000)
    ap.add_argument("--max-positions", type=int, default=10)
    ap.add_argument("--position-size", type=float, default=0.10)
    ap.add_argument("--lot", type=int, default=100)
    ap.add_argument("--commission", type=float, default=0.0, help="手数料率 (0.001=0.1%%)")
    ap.add_argument("--commission-min", type=float, default=0.0)
    ap.add_argument("--slippage", type=float, default=0.001)
    ap.add_argument("--max-volume-pct", type=float, default=0.05,
                    help="当日出来高に対する発注上限 (0で無制限)")
    ap.add_argument("--min-cap", type=float, default=None,
                    help="買いシグナル日の推定時価総額の下限(円)。例: 1e11 = 1000億円。"
                         "推定値 = 現在の発行済株式数 × その日の株価(分割調整済み)")
    ap.add_argument("--fixed-amount", type=float, default=None,
                    help="1回あたり固定金額で買う(円)。--all-signals 時の既定は100万円")
    ap.add_argument("--all-signals", action="store_true",
                    help="資金・保有数の制約なしで全シグナルを売買(ルール自体の損益を見る用)")
    ap.add_argument("--sector-dev", action="store_true",
                    help="業種乖離率(SectorDev列)を追加。--universe 使用時のみ。"
                         "--min-cap があればその条件を満たす銘柄だけで計算")
    ap.add_argument("--entry-timing", choices=["next_open", "next_close", "same_close"],
                    default="next_open",
                    help="買いの約定: 翌営業日の寄り(既定) / 翌営業日の引け / シグナル当日の引け")
    ap.add_argument("--benchmark", default="1306", help="比較対象 (既定: TOPIX連動ETF 1306)")
    ap.add_argument("--refresh", action="store_true", help="キャッシュを使わず再取得")
    ap.add_argument("--out", default=None, help="出力フォルダ")
    a = ap.parse_args(argv)

    cls = load_strategy(a.strategy)
    strat = cls(**parse_params(a.param))
    print(f"ストラテジー: {strat.describe()}")

    fetch_start = (pd.Timestamp(a.start) - pd.Timedelta(days=a.warmup_days)).strftime("%Y-%m-%d")
    names = {}
    if a.csv_dir:
        prices = data.load_csv_dir(a.csv_dir)
    else:
        if a.codes:
            codes = [c.strip() for c in a.codes.split(",") if c.strip()]
        else:
            uni = data.load_universe(a.universe or "data_j.xls", a.market)
            if a.limit:
                uni = uni.head(a.limit)
            codes = uni["コード"].tolist()
            names = dict(zip(uni["コード"], uni["銘柄名"]))
            sectors = dict(zip(uni["コード"], uni["33業種区分"]))
        print(f"対象: {len(codes)} 銘柄")
        prices = data.get_prices(codes, fetch_start, a.end, refresh=a.refresh)
    if not prices:
        raise SystemExit("価格データがありません")

    if a.min_cap:
        shares = data.get_shares(list(prices))
        for c in list(prices):
            if c in shares:
                prices[c] = prices[c].assign(MarketCap=prices[c]["Close"] * shares[c])
        print(f"時価総額の推定に使える銘柄: {len(shares)}/{len(prices)}")
    if a.sector_dev:
        if not a.universe:
            raise SystemExit("--sector-dev は --universe と一緒に指定してください")
        from backtest.features import add_sector_deviation
        prices = add_sector_deviation(prices, sectors, min_cap=a.min_cap)
    if a.all_signals:
        a.cash, a.max_positions = 1e15, 10 ** 6
        a.fixed_amount = a.fixed_amount or 1_000_000
        a.max_volume_pct = 0

    cfg = engine.Config(initial_cash=a.cash, max_positions=a.max_positions,
                        position_size=a.position_size, lot_size=a.lot,
                        commission_rate=a.commission, commission_min=a.commission_min,
                        slippage=a.slippage, max_volume_pct=a.max_volume_pct or None,
                        start=a.start, fixed_amount=a.fixed_amount, min_market_cap=a.min_cap,
                        entry_timing=a.entry_timing)
    res = engine.run(prices, strat, cfg, names)

    bench = None
    if a.benchmark:
        b = data.get_prices([a.benchmark], fetch_start, a.end)
        if a.benchmark in b:
            bench = b[a.benchmark]["Close"]
    summ = metrics.summarize(res, bench)

    out = a.out or os.path.join(
        "results", f"{strat.name}_{dt.datetime.now():%Y%m%d_%H%M%S}")
    path = report.save(res, summ, out, bench)
    print(json.dumps(report._jsonable(summ), ensure_ascii=False, indent=2, default=str))
    print(f"\nレポート -> {path}")
    return res, summ


if __name__ == "__main__":
    main()
