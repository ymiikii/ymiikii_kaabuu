"""25日移動平均乖離率 -20% 割れ + 当日下落率 / 出来高倍率(仮説の検証用)

ma_deviation_confirm(MADeviationConfirm)の買いシグナルに、t0 当日の
「当日下落率」と「出来高倍率」の条件・優先順位を足したもの。
既定値(flow_ret=None, flow_vr=None, vr_cap=None, score="dev", reentry=False)では
MADeviationConfirm と同じシグナルになる。

定義(すべて当日終値で確定 → 翌営業日の寄りで買うので先読みなし)
  ret = 終値 / 前日終値 - 1                        (当日下落率)
  vr  = 当日出来高 / 当日を除く過去 vr_n 日の出来高の中央値(出来高0は欠損扱い、上限 vr_clip)

追加パラメータ
  flow_ret  : t0 に ret <= flow_ret を要求(例 -0.07)。None で使わない
  flow_vr   : t0 に vr >= flow_vr を要求(例 2.0)。None で使わない
              両方指定すると AND(ret 条件 かつ vr 条件)
  flow_invert: True なら上の条件の否定(= NOT(ret<=x かつ vr>=k))で買う(対照群)
  vr_cap    : vr >= vr_cap の t0 は買わない(極端な大商いの除外)。None で使わない
  score     : 同じ日に候補が多いときの優先順位
              dev = -乖離率(既定) / ret = -ret(下落が大きい順) /
              vr = vr(大商い順) / -vr = -vr(閑散順)。欠損(NaN)は最後尾
  reentry   : True なら「損切り後の買い直し」を許す(下記)
  re_ret, re_vr: 買い直しの条件 ret <= re_ret かつ vr >= re_vr

買い直し(reentry=True)
  t0 のシグナルで翌寄りに買ったと仮定して(実際にエンジンが枠不足で買えたかは
  ストラテジー側では分からないので「買えた」とみなす近似)、損切り(-stop_loss)が
  利確より先に起きたかを日中の高安で判定する。損切りされた日以降、t0 から続く
  「乖離率 <= threshold」の期間中に ret <= re_ret かつ vr >= re_vr の日が出たら、
  その日の終値でシグナル → 翌寄りで買う。1回の t0 期間につき最大1回。
  損切り価格は 始値×(1+slippage)×(1-stop_loss) で近似(slippage は 0.001 固定)。
"""
import numpy as np
import pandas as pd

from backtest.strategies.ma_deviation_confirm import MADeviationConfirm

SLIP = 0.001


def flow_features(df: pd.DataFrame, n: int = 20, clip: float = 20.0):
    """当日下落率 ret と出来高倍率 vr(当日を除く過去 n 日の中央値比)"""
    c = df["Close"]
    v = df["Volume"].astype(float).replace(0, np.nan)
    ret = c / c.shift(1) - 1
    vmed = v.shift(1).rolling(n, min_periods=int(n * 0.8)).median()
    vr = (df["Volume"].astype(float) / vmed).clip(upper=clip)
    return ret, vr


class MADeviationFlow(MADeviationConfirm):
    name = "ma_deviation_flow"
    params = {
        **MADeviationConfirm.params,
        "flow_ret": None,
        "flow_vr": None,
        "flow_invert": False,
        "vr_cap": None,
        "score": "dev",
        "vr_n": 20,
        "vr_clip": 20.0,
        "reentry": False,
        "re_ret": -0.05,
        "re_vr": 2.0,
    }

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        # 1) 元のシグナル(t0 判定 + confirm)を「t0 に追加条件をかけた hit」で作り直す
        base = super().signals(df)
        c = df["Close"]
        dev = c / c.rolling(p.ma).mean() - 1
        ret, vr = flow_features(df, int(p.vr_n), float(p.vr_clip))

        entry = base["entry"].astype(bool)
        if p.flow_ret is not None or p.flow_vr is not None:
            cond = pd.Series(True, index=df.index)
            if p.flow_ret is not None:
                cond &= (ret <= p.flow_ret).fillna(False)
            if p.flow_vr is not None:
                cond &= (vr >= p.flow_vr).fillna(False)
            entry &= ~cond if p.flow_invert else cond
        if p.vr_cap is not None:
            entry &= ~(vr >= p.vr_cap).fillna(False)

        if p.reentry:
            entry |= self._reentry(df, dev, ret, vr, entry)

        sc = {"dev": -dev, "ret": -ret, "vr": vr, "-vr": -vr}
        if p.score not in sc:
            raise ValueError(f"未知の score: {p.score}")
        return pd.DataFrame({"entry": entry, "exit": False,
                             "score": sc[p.score]}, index=df.index)

    def _reentry(self, df, dev, ret, vr, entry):
        p = self.p
        O, H, L = (df[k].to_numpy(float) for k in ("Open", "High", "Low"))
        below = (dev <= p.threshold).to_numpy()
        trig = ((ret <= p.re_ret) & (vr >= p.re_vr)).fillna(False).to_numpy()
        ent = entry.to_numpy()
        n = len(df)
        out = np.zeros(n, bool)
        i = 0
        while i < n:
            if not ent[i] or i + 1 >= n or np.isnan(O[i + 1]):
                i += 1
                continue
            # i で元のシグナル → i+1 の寄りで買ったとみなす
            ep = O[i + 1] * (1 + SLIP)
            sl_px, tp_px = ep * (1 - p.stop_loss), ep * (1 + p.take_profit)
            k, stop = i + 1, None
            while k < n:
                if np.isnan(O[k]):
                    k += 1
                    continue
                if O[k] <= sl_px or L[k] <= sl_px:
                    stop = k
                    break
                if O[k] >= tp_px or H[k] >= tp_px:
                    break
                k += 1
            if stop is None:
                i += 1
                continue
            # t0 期間 = 元シグナル日 i から below が続く区間。損切り日 stop 以降で最初の trig
            j = i + 1
            while j < n and below[j]:
                if j >= stop and trig[j]:
                    out[j] = True
                    break
                j += 1
            i += 1
        return pd.Series(out & ~ent, index=df.index)
