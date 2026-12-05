"""ポートフォリオ型のバックテストエンジン

約定ルール(先読みを防ぐため):
  1. 当日の終値でシグナルを判定し、注文は「翌営業日の始値」で約定
     (entry_timing="next_close" なら翌営業日の終値、"same_close" ならシグナル当日の終値で買い。
      損切り等の判定は買った翌日から)
  2. 損切り/利確/トレーリングは保有中の日中値動き(High/Low)で判定。
     寄りで既に逆指値を越えていれば始値で約定(窓開けを考慮)。
     同じ日に損切りと利確の両方に届いた場合は損切りを優先(保守的)
  3. 買いは単元株(既定100株)単位。資金不足・0単元なら見送り
  4. 始値=高値=安値(張り付き)の日は、上昇張り付きの買い・下落張り付きの売りは約定しない
  5. 期末に残った建玉は最終日の終値で決済
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import to_panel
from .strategy import Strategy


@dataclass
class Config:
    initial_cash: float = 10_000_000      # 初期資金(円)
    max_positions: int = 10               # 同時保有の上限
    position_size: float = 0.10           # 1銘柄あたり、時価評価額に対する比率
    lot_size: int = 100                   # 単元株数
    commission_rate: float = 0.0          # 売買手数料(約定代金に対する比率)
    commission_min: float = 0.0           # 1約定あたりの最低手数料(円)
    slippage: float = 0.001               # 約定価格を不利な方向にずらす比率(0.001=0.1%)
    max_volume_pct: float | None = 0.05   # 当日出来高に対する発注株数の上限(Noneで無制限)
    start: str | None = None              # シグナル判定を始める日(これより前は指標計算の助走)
    fixed_amount: float | None = None     # 指定すると1銘柄あたり毎回この金額で買う(複利なし)
    min_market_cap: float | None = None   # 買いシグナル日の推定時価総額(MarketCap列)の下限
    entry_timing: str = "next_open"       # 買いの約定: next_open=翌営業日の寄り / next_close=翌営業日の引け
                                          #   same_close=シグナル当日の引け(引け直前に判定できる条件向け)


@dataclass
class Result:
    equity: pd.DataFrame          # 日次: cash, market_value, equity, positions
    trades: pd.DataFrame          # 1行=1往復の取引
    config: Config
    strategy: str
    benchmark: pd.Series | None = None
    extra: dict = field(default_factory=dict)


def _fee(cfg: Config, amount: float) -> float:
    if cfg.commission_rate <= 0 and cfg.commission_min <= 0:
        return 0.0
    return max(amount * cfg.commission_rate, cfg.commission_min)


def run(prices: dict[str, pd.DataFrame], strategy: Strategy, cfg: Config | None = None,
        names: dict[str, str] | None = None) -> Result:
    cfg = cfg or Config()
    names = names or {}

    # ---- シグナルを銘柄ごとに計算し、日付×銘柄の表に並べる ----
    ent, ext, scr = {}, {}, {}
    for c, d in prices.items():
        s = strategy.signals(d)
        if s is None or len(s) == 0:
            continue
        s = s.reindex(d.index)
        ent[c] = s["entry"].fillna(False).astype(bool)
        if cfg.min_market_cap:
            mc = d["MarketCap"] if "MarketCap" in d else pd.Series(np.nan, d.index)
            ent[c] &= (mc >= cfg.min_market_cap).fillna(False)
        ext[c] = s["exit"].fillna(False).astype(bool) if "exit" in s else pd.Series(False, d.index)
        scr[c] = s["score"].astype(float) if "score" in s else pd.Series(0.0, d.index)

    panel = to_panel(prices)
    dates = panel["Close"].index
    codes = list(panel["Close"].columns)
    O, H, L, C, V = (panel[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    E = pd.DataFrame(ent).reindex(index=dates, columns=codes).fillna(False).to_numpy(bool)
    X = pd.DataFrame(ext).reindex(index=dates, columns=codes).fillna(False).to_numpy(bool)
    S = pd.DataFrame(scr).reindex(index=dates, columns=codes).to_numpy(float)
    S = np.where(np.isnan(S), -np.inf, S)
    Cff = pd.DataFrame(C).ffill().to_numpy(float)   # 売買停止日の評価用

    start_i = 0
    if cfg.start:
        start_i = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(cfg.start))))

    sl, tp, ts, mh = (strategy.stop_loss, strategy.take_profit,
                      strategy.trailing_stop, strategy.max_hold_days)

    cash = float(cfg.initial_cash)
    pos: dict[int, dict] = {}          # 列番号 → 建玉
    pend_buy: list[int] = []           # 翌日寄りで買う列
    pend_sell: dict[int, str] = {}     # 翌日寄りで売る列 → 理由
    trades, eq_rows = [], []
    skipped = {"資金不足/0単元": 0, "張り付き": 0, "枠不足": 0}

    def close_pos(j, i, px, reason):
        nonlocal cash
        p = pos.pop(j)
        amt = px * p["shares"]
        fee = _fee(cfg, amt)
        cash += amt - fee
        cost = p["entry_px"] * p["shares"] + p["entry_fee"]
        pnl = amt - fee - cost
        trades.append({
            "code": codes[j], "name": names.get(codes[j], ""),
            "entry_date": dates[p["entry_i"]].date(), "entry_price": round(p["entry_px"], 2),
            "exit_date": dates[i].date(), "exit_price": round(px, 2),
            "shares": p["shares"], "pnl": round(pnl, 0),
            "return_pct": round(pnl / cost * 100, 2),
            "hold_days": i - p["entry_i"], "exit_reason": reason,
            "mfe_pct": round((p["peak"] / p["entry_px"] - 1) * 100, 2),
            "mae_pct": round((p["trough"] / p["entry_px"] - 1) * 100, 2),
        })

    at_close = cfg.entry_timing in ("next_close", "same_close")
    if cfg.entry_timing not in ("next_open", "next_close", "same_close"):
        raise ValueError(f"entry_timing は next_open / next_close / same_close: {cfg.entry_timing}")

    def buy_pending(i, prev_equity):
        """pend_buy を約定させる。寄り(next_open)なら始値、引け(next_close/same_close)なら終値"""
        nonlocal cash, pend_buy
        for j in pend_buy:
            o, h, lo, c = O[i, j], H[i, j], L[i, j], C[i, j]
            base = c if at_close else o
            if np.isnan(base) or j in pos:
                continue
            if o == h == lo and i > 0 and o > Cff[i - 1, j]:
                skipped["張り付き"] += 1
                continue                                    # ストップ高張り付き → 買えない
            if at_close and c == h and h > lo and i > 0 and c >= Cff[i - 1, j] * 1.15:
                skipped["張り付き"] += 1
                continue                                    # 大幅高で高値引け(ストップ高の目安)→ 買えない
            px = base * (1 + cfg.slippage)
            budget = cfg.fixed_amount if cfg.fixed_amount else prev_equity * cfg.position_size
            budget = min(budget, cash)
            shares = math.floor(budget / px / cfg.lot_size) * cfg.lot_size
            if cfg.max_volume_pct and V[i, j] > 0:
                cap = math.floor(V[i, j] * cfg.max_volume_pct / cfg.lot_size) * cfg.lot_size
                shares = min(shares, cap)
            while shares > 0 and px * shares + _fee(cfg, px * shares) > cash:
                shares -= cfg.lot_size
            if shares <= 0:
                skipped["資金不足/0単元"] += 1
                continue
            fee = _fee(cfg, px * shares)
            cash -= px * shares + fee
            pos[j] = {"entry_i": i, "entry_px": px, "shares": shares, "entry_fee": fee,
                      "peak": px, "trough": px, "high": px if at_close else max(o, px)}
        pend_buy = []

    for i in range(start_i, len(dates)):
        prev_equity = eq_rows[-1]["equity"] if eq_rows else cash

        # ---- 1) 寄り付き: 売り → 買い ----
        for j, reason in list(pend_sell.items()):
            o, h, lo = O[i, j], H[i, j], L[i, j]
            if np.isnan(o):
                continue                                    # 売買停止 → 翌日に持ち越し
            if o == h == lo and i > 0 and o < Cff[i - 1, j]:
                continue                                    # ストップ安張り付き → 売れない
            close_pos(j, i, o * (1 - cfg.slippage), reason)
            del pend_sell[j]

        if not at_close:
            buy_pending(i, prev_equity)

        # ---- 2) ザラ場: 損切り・利確・トレーリング ----
        for j in list(pos):
            p = pos[j]
            o, h, lo = O[i, j], H[i, j], L[i, j]
            if np.isnan(o):
                continue
            ep = p["entry_px"]
            stops = []
            if sl is not None:
                stops.append((ep * (1 - sl), "損切り"))
            if ts is not None:
                stops.append((p["high"] * (1 - ts), "トレーリング"))
            stop_px, stop_r = max(stops) if stops else (None, None)
            fill = None
            if stop_px is not None and (o <= stop_px or lo <= stop_px):
                fill = (min(o, stop_px) * (1 - cfg.slippage), stop_r)
            elif tp is not None and (o >= ep * (1 + tp) or h >= ep * (1 + tp)):
                fill = (max(o, ep * (1 + tp)) * (1 - cfg.slippage), "利確")
            p["peak"] = max(p["peak"], h)
            p["trough"] = min(p["trough"], lo)
            if fill:
                pend_sell.pop(j, None)
                close_pos(j, i, *fill)
                continue
            p["high"] = max(p["high"], h)

        # ---- 3) 大引け: 引け買いの約定 → シグナル判定(翌日の注文を作る) ----
        if cfg.entry_timing == "next_close":
            buy_pending(i, prev_equity)
        for j, p in pos.items():
            if j in pend_sell:
                continue
            if X[i, j]:
                pend_sell[j] = "売りシグナル"
            elif mh is not None and i - p["entry_i"] >= mh:
                pend_sell[j] = "保有期限"

        free = cfg.max_positions - (len(pos) - len(pend_sell))
        cand = [j for j in np.flatnonzero(E[i]) if j not in pos and not np.isnan(C[i, j])]
        if cand:
            cand.sort(key=lambda j: S[i, j], reverse=True)
            pend_buy = cand[:max(free, 0)]
            skipped["枠不足"] += max(len(cand) - max(free, 0), 0)
            if cfg.entry_timing == "same_close":
                buy_pending(i, prev_equity)             # シグナル当日の引けで約定

        mv = sum(Cff[i, j] * p["shares"] for j, p in pos.items())
        eq_rows.append({"date": dates[i], "cash": cash, "market_value": mv,
                        "equity": cash + mv, "positions": len(pos)})

    # ---- 期末決済 ----
    last = len(dates) - 1
    for j in list(pos):
        close_pos(j, last, Cff[last, j], "期末決済")
    if eq_rows:
        eq_rows[-1].update(cash=cash, market_value=0.0, equity=cash, positions=0)

    equity = pd.DataFrame(eq_rows).set_index("date")
    tr = pd.DataFrame(trades)
    if len(tr):
        tr = tr.sort_values(["entry_date", "code"]).reset_index(drop=True)
    return Result(equity=equity, trades=tr, config=cfg, strategy=strategy.describe(),
                  extra={"skipped": skipped})
